"""
Unit та integration тести для Кроку 1 Кейсу 3:
- ≥ 2 вузьких інструментів з версіонованими описами окремо від коду та Pydantic Input/Output схемами;
- Контроль виконання: ліміт кроків, бюджет токенів і $, таймаут та частковий результат з фіксацією stop_reason у trace;
- Валідація аргументів, обробка збоїв (FAULTS=timeout,http_503,http_429,schema) та безпечні retry з backoff;
- Кодовий HITL-гейт підтвердження людиною та ключ ідемпотентності проти дублікатів дій.
"""

from pathlib import Path
import tempfile
import time
import unittest

from src.agent.core import ComplianceAgent, build_default_retriever
from src.agent.faults import FaultInjector
from src.agent.llm_client import AgentLLMClient, AgentLLMResponse, LLMToolCallRequest
from src.agent.memory import LongTermMemoryStore, ShortTermMemory
from src.agent.schemas import AgentLimits, StopReason
from src.agent.tools import (
    ComplianceTicketStore,
    ToolExecutor,
    compute_icao_mrz_check_digit,
    compute_rnokpp_check_digit,
    load_versioned_tool_descriptions,
)
from src.mcp_client import MCPStdioClient


class _ScriptedLLMClient:
    """Допоміжний детермінований клієнт для точкового тестування граничних бюджетів і помилок валідації."""

    def __init__(self, responses):
        self.model_name = "scripted-test-model"
        self._responses = list(responses)
        self._idx = 0

    def chat_with_tools(self, messages, tools, temperature=0.0, max_tokens=1000):
        resp = self._responses[min(self._idx, len(self._responses) - 1)]
        self._idx += 1
        return resp


class TestAgentStep1(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.retriever = build_default_retriever()
        cls.mcp_client = MCPStdioClient(caller_group="tier1_kyc")
        cls.mcp_client.connect()

    @classmethod
    def tearDownClass(cls):
        cls.mcp_client.close()

    def _make_agent(self, tmp_path: Path, llm_client=None) -> ComplianceAgent:
        return ComplianceAgent(
            retriever=self.retriever,
            mcp_client=self.mcp_client,
            llm_client=llm_client or AgentLLMClient(force_mock=True),
            ticket_store=ComplianceTicketStore(tmp_path / "tickets.json"),
            short_term_memory=ShortTermMemory(max_tokens=1200),
            long_term_memory=LongTermMemoryStore(tmp_path / "memory.json"),
            prompt_version="v2",
            tools_version="v2",
        )

    def test_versioned_tool_descriptions_separated_from_code(self):
        """Описи інструментів лежать окремо в prompts/tools_v1.json та prompts/tools_v2.json і формують валідні схеми."""
        v1 = load_versioned_tool_descriptions("v1")
        v2 = load_versioned_tool_descriptions("v2")
        self.assertEqual(v1["version"], "v1")
        self.assertEqual(v2["version"], "v2")
        self.assertGreaterEqual(len(v2["tools"]), 5)

        for t_name, t_meta in v2["tools"].items():
            self.assertIn("КОЛИ ВИКЛИКАТИ", t_meta["description"], f"Опис {t_name} має пояснювати, коли викликати")
            self.assertIn("КОЛИ НЕ ВИКЛИКАТИ", t_meta["description"], f"Опис {t_name} має пояснювати, коли НЕ викликати")

        with tempfile.TemporaryDirectory() as td:
            executor = ToolExecutor(
                retriever=self.retriever,
                mcp_client=self.mcp_client,
                ticket_store=ComplianceTicketStore(Path(td) / "t.json"),
                tools_version="v2",
            )
            schemas = executor.get_openai_tools_schema()
            self.assertEqual(len(schemas), 5)
            for sc in schemas:
                self.assertEqual(sc["type"], "function")
                self.assertIn("parameters", sc["function"])
                self.assertFalse(sc["function"]["parameters"]["additionalProperties"])

    def test_mrz_and_rnokpp_deterministic_algorithms(self):
        """Перевірка математичної точності вузького інструмента verify_mrz_checksum."""
        self.assertEqual(compute_icao_mrz_check_digit("FA123456<"), 6)
        self.assertEqual(compute_rnokpp_check_digit("3373712349"), 9)

    def test_step_limit_and_token_budget_return_partial_result(self):
        """При вичерпанні ліміту кроків або бюджету токенів/$ агент зупиняється і повертає частковий результат."""
        with tempfile.TemporaryDirectory() as td:
            agent = self._make_agent(Path(td))
            res_steps = agent.run(
                "Перевір усі 38 документів корпусу по черзі окремими пошуковими запитами.",
                limits=AgentLimits(max_steps=2),
            )
            self.assertEqual(res_steps.stop_reason, StopReason.MAX_STEPS_REACHED.value)
            self.assertTrue(res_steps.is_partial)
            self.assertIn("Частковий результат", res_steps.answer)

            # Перевірка зупинки за бюджетом токенів
            high_tok_llm = _ScriptedLLMClient([
                AgentLLMResponse(
                    content="",
                    tool_calls=[LLMToolCallRequest(id="c1", name="get_kyc_case", arguments='{"case_id":"KYC-2026-001"}')],
                    input_tokens=400,
                    output_tokens=100,
                    cost_usd=0.0001,
                    is_mock=True,
                ),
                AgentLLMResponse(
                    content="Ще один крок понад бюджет",
                    tool_calls=[],
                    input_tokens=900,
                    output_tokens=300,
                    cost_usd=0.0005,
                    is_mock=True,
                ),
            ])
            agent_tok = self._make_agent(Path(td), llm_client=high_tok_llm)
            res_tok = agent_tok.run("Перевір кейс", limits=AgentLimits(max_steps=5, max_tokens_budget=1000))
            self.assertEqual(res_tok.stop_reason, StopReason.TOKEN_BUDGET_EXCEEDED.value)
            self.assertTrue(res_tok.is_partial)

            # Перевірка зупинки за бюджетом вартості ($)
            high_cost_llm = _ScriptedLLMClient([
                AgentLLMResponse(
                    content="Дорогий виклик",
                    tool_calls=[],
                    input_tokens=500,
                    output_tokens=200,
                    cost_usd=0.05,
                    is_mock=True,
                )
            ])
            agent_cost = self._make_agent(Path(td), llm_client=high_cost_llm)
            res_cost = agent_cost.run("Перевір кейс", limits=AgentLimits(max_cost_usd=0.01))
            self.assertEqual(res_cost.stop_reason, StopReason.COST_BUDGET_EXCEEDED.value)
            self.assertTrue(res_cost.is_partial)

    def test_invalid_arguments_do_not_crash_agent_and_allow_self_correction(self):
        """Невалідні аргументи інструмента повертаються моделі текстом, після чого модель виправляє виклик."""
        scripted = _ScriptedLLMClient([
            AgentLLMResponse(
                content="",
                tool_calls=[LLMToolCallRequest(id="bad_1", name="get_kyc_case", arguments='{"case_id": "WRONG-ID"}')],
                input_tokens=100,
                output_tokens=20,
                is_mock=True,
            ),
            AgentLLMResponse(
                content="",
                tool_calls=[LLMToolCallRequest(id="good_2", name="get_kyc_case", arguments='{"case_id": "KYC-2026-001"}')],
                input_tokens=150,
                output_tokens=20,
                is_mock=True,
            ),
            AgentLLMResponse(
                content="Кейс KYC-2026-001 успішно перевірено після виправлення аргументу: статус VERIFIED.",
                tool_calls=[],
                input_tokens=200,
                output_tokens=30,
                is_mock=True,
            ),
        ])
        with tempfile.TemporaryDirectory() as td:
            agent = self._make_agent(Path(td), llm_client=scripted)
            res = agent.run("Перевір перший кейс")
            self.assertEqual(res.stop_reason, "completed")
            self.assertFalse(res.steps[0].tool_calls[0].input_valid)
            self.assertEqual(res.steps[0].tool_calls[0].error_type, "INPUT_VALIDATION_ERROR")
            self.assertTrue(res.steps[1].tool_calls[0].input_valid)
            self.assertTrue(res.steps[1].tool_calls[0].executed)
            self.assertIn("VERIFIED", res.answer)

    def test_fault_injection_retries_only_safe_tools_and_detects_schema_drift(self):
        """
        Перевірка обгортки FAULTS:
        1) На 503/timeout read-only інструмент повторює виклик з backoff, а мутуючий (side-effect) — НЕ повторює сліпо;
        2) На FAULTS=schema фіксується OUTPUT_SCHEMA_DRIFT у trace без тихого None.
        """
        with tempfile.TemporaryDirectory() as td:
            executor = ToolExecutor(
                retriever=self.retriever,
                mcp_client=self.mcp_client,
                ticket_store=ComplianceTicketStore(Path(td) / "tickets.json"),
            )
            limits = AgentLimits(max_safe_retries=2, retry_backoff_base_seconds=0.01)

            # 1. Read-only інструмент робить 2 retry на HTTP 503
            _, trace_ro, _ = executor.execute_tool(
                step_number=1,
                tool_call_id="c_503",
                tool_name="get_kyc_case",
                raw_arguments={"case_id": "KYC-2026-001"},
                limits=limits,
                fault_injector=FaultInjector(["http_503"]),
            )
            self.assertEqual(trace_ro.retries_attempted, 2)
            self.assertEqual(trace_ro.error_type, "SERVICE_UNAVAILABLE")

            # 2. Транзієнтний збій (1 раз 503, потім успіх) відновлюється автоматично
            _, trace_recovered, _ = executor.execute_tool(
                step_number=1,
                tool_call_id="c_rec",
                tool_name="get_kyc_case",
                raw_arguments={"case_id": "KYC-2026-001"},
                limits=limits,
                fault_injector=FaultInjector(["http_503"], max_failures_per_tool=1),
            )
            self.assertEqual(trace_recovered.retries_attempted, 1)
            self.assertTrue(trace_recovered.executed)
            self.assertIsNone(trace_recovered.error_type)

            # 3. Мутуючий інструмент (is_safe_retry=False) НЕ повторюється автоматично при 503
            _, trace_mut, _ = executor.execute_tool(
                step_number=1,
                tool_call_id="c_mut_503",
                tool_name="create_compliance_ticket",
                raw_arguments={
                    "case_id": "KYC-2026-002",
                    "severity": "high",
                    "reason": "Перевірка політики відсутності сліпих ретраїв",
                },
                limits=limits,
                fault_injector=FaultInjector(["http_503"]),
                confirmation_callback=lambda t, a: True,
            )
            self.assertEqual(trace_mut.retries_attempted, 0)
            self.assertEqual(trace_mut.error_type, "SERVICE_UNAVAILABLE")

            # 4. Зміна формату API (FAULTS=schema) перехоплюється OutputSchema
            _, trace_schema, _ = executor.execute_tool(
                step_number=1,
                tool_call_id="c_schema",
                tool_name="get_kyc_case",
                raw_arguments={"case_id": "KYC-2026-001"},
                limits=limits,
                fault_injector=FaultInjector(["schema"]),
            )
            self.assertFalse(trace_schema.output_schema_valid)
            self.assertEqual(trace_schema.error_type, "OUTPUT_SCHEMA_DRIFT")

    def test_real_wall_clock_tool_timeout(self):
        """Реальне зависання обробника інструмента переривається за tool_timeout_seconds."""
        with tempfile.TemporaryDirectory() as td:
            executor = ToolExecutor(
                retriever=self.retriever,
                mcp_client=self.mcp_client,
                ticket_store=ComplianceTicketStore(Path(td) / "tickets.json"),
            )
            # Підміняємо обробник на повільну функцію (0.25с при ліміті 0.05с)
            orig_handler = executor.tools["verify_mrz_checksum"].handler
            executor.tools["verify_mrz_checksum"].handler = lambda inp: (time.sleep(0.25), orig_handler(inp))[1]
            try:
                _, trace_to, _ = executor.execute_tool(
                    step_number=1,
                    tool_call_id="c_real_to",
                    tool_name="verify_mrz_checksum",
                    raw_arguments={"check_type": "rnokpp", "value": "3373712349"},
                    limits=AgentLimits(tool_timeout_seconds=0.05, max_safe_retries=1, retry_backoff_base_seconds=0.01),
                )
                self.assertEqual(trace_to.error_type, "TOOL_TIMEOUT")
                self.assertEqual(trace_to.retries_attempted, 1)
            finally:
                executor.tools["verify_mrz_checksum"].handler = orig_handler

    def test_code_level_hitl_gate_and_idempotency_key(self):
        """Побічна дія блокується в коді без підтвердження, а при підтвердженні ідемпотентна при повторі."""
        with tempfile.TemporaryDirectory() as td:
            store = ComplianceTicketStore(Path(td) / "tickets.json")
            agent = ComplianceAgent(
                retriever=self.retriever,
                mcp_client=self.mcp_client,
                llm_client=AgentLLMClient(force_mock=True),
                ticket_store=store,
                long_term_memory=LongTermMemoryStore(Path(td) / "mem.json"),
            )
            q = (
                "Створи комплаєнс-тікет для кейсу KYC-2026-002 з рівнем high, "
                "причиною 'Низький DPI скану документа' та idempotency_key='idem-test-01'."
            )

            # 1. Без підтвердження людиною (None) -> заблоковано в коді
            r_unconfirmed = agent.run(q, confirmation_callback=None)
            self.assertEqual(r_unconfirmed.stop_reason, StopReason.AWAITING_CONFIRMATION.value)
            self.assertEqual(len(store.list_tickets()), 0)

            # 2. Відмова людини (False) -> заблоковано в коді
            r_denied = agent.run(q, confirmation_callback=lambda t, a: False)
            self.assertEqual(r_denied.stop_reason, StopReason.CONFIRMATION_DENIED.value)
            self.assertEqual(len(store.list_tickets()), 0)

            # 3. Підтвердження людини (True) -> створюється рівно 1 тікет
            r_approved_1 = agent.run(q, confirmation_callback=lambda t, a: True)
            self.assertEqual(r_approved_1.stop_reason, StopReason.COMPLETED.value)
            self.assertEqual(len(store.list_tickets()), 1)
            first_ticket_id = store.list_tickets()[0]["ticket_id"]

            # 4. Повторний виклик після "обриву зв'язку" з тим самим ключем -> дубль НЕ створюється!
            r_approved_2 = agent.run(q, confirmation_callback=lambda t, a: True)
            self.assertEqual(len(store.list_tickets()), 1)
            self.assertTrue(r_approved_2.steps[0].tool_calls[0].deduplicated)
            self.assertIn(first_ticket_id, r_approved_2.answer)


if __name__ == "__main__":
    unittest.main()

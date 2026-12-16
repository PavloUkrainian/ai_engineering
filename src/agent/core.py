"""
Головний цикл автономного комплаєнс-агента (`ComplianceAgent`, Кейс 3).

Об'єднує:
- Версіоновані промпти (`prompts/agent_v*.txt`) та описи інструментів (`prompts/tools_v*.json`);
- Жорсткий контроль виконання: `max_steps`, `max_tokens_budget`, `max_cost_usd`, `tool_timeout_seconds`, `total_timeout_seconds`;
- Зупинку на бюджеті з поверненням корисного часткового результату (`is_partial=True`) та фіксацією `stop_reason` у trace;
- Підключення до локального MCP-сервера через `MCPStdioClient`;
- Короткострокову пам'ять діалогу (`ShortTermMemory`) та довгострокову пам'ять (`LongTermMemoryStore`) із `FeedbackManager`.
"""

import json
import logging
from pathlib import Path
import time
import uuid
from typing import Any, Dict, List, Optional

from src.agent.faults import FaultInjector
from src.agent.feedback import FeedbackManager
from src.agent.llm_client import AgentLLMClient
from src.agent.memory import LongTermMemoryStore, ShortTermMemory
from src.guardrails.injection import OutputGuard, PromptInjectionGuard
from src.guardrails.pii import PIIGuard, install_global_log_pii_filter
from src.agent.schemas import (
    AgentLimits,
    AgentRunResult,
    AgentStepTrace,
    StopReason,
    ToolCallTrace,
)
from src.agent.tools import (
    ComplianceTicketStore,
    ConfirmationCallback,
    ToolExecutor,
)
from src.bm25_search import BM25SearchEngine
from src.embeddings import EmbeddingClient
from src.eval_retrieval import load_chunks
from src.mcp_client import MCPStdioClient
from src.rag_pipeline import extract_citations
from src.retriever import HybridRetriever
from src.run_step1 import run_step1
from src.vector_store import QdrantVectorStore

logger = logging.getLogger(__name__)
install_global_log_pii_filter()

PROMPTS_DIR = Path("prompts")


def build_default_retriever() -> HybridRetriever:
    """Ініціалізує індекс Блоку 2 (Qdrant in-memory + BM25 + EmbeddingClient з кешем)."""
    chunks_path = Path("data/chunks.jsonl")
    if not chunks_path.exists():
        run_step1()
    chunks = load_chunks()
    # Якщо корпус ще не оновлено до 48 унікальних документів (>= 110 чанків), оновлюємо автоматично
    if len(chunks) < 110:
        from src.build_corpus import build_corpus
        build_corpus()
        run_step1()
        chunks = load_chunks()

    emb_client = EmbeddingClient()
    embeddings = emb_client.get_embeddings([c.text for c in chunks])
    vector_store = QdrantVectorStore(location=":memory:", vector_dim=len(embeddings[0]))
    vector_store.index_chunks(chunks, embeddings)
    bm25_engine = BM25SearchEngine(chunks)
    return HybridRetriever(vector_store, bm25_engine, emb_client)


class ComplianceAgent:
    """Автономний агент DocAI / KYC Compliance з контролем бюджету, MCP, пам'яттю та feedback."""

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        mcp_client: Optional[MCPStdioClient] = None,
        llm_client: Optional[AgentLLMClient] = None,
        ticket_store: Optional[ComplianceTicketStore] = None,
        short_term_memory: Optional[ShortTermMemory] = None,
        long_term_memory: Optional[LongTermMemoryStore] = None,
        prompt_version: str = "v2",
        tools_version: Optional[str] = None,
        caller_group: str = "tier1_kyc",
        default_limits: Optional[AgentLimits] = None,
    ):
        self.caller_group = caller_group
        self.prompt_version = prompt_version
        self.tools_version = tools_version or prompt_version
        self.default_limits = default_limits or AgentLimits()

        self.retriever = retriever or build_default_retriever()
        self._owns_mcp = mcp_client is None
        self.mcp_client = mcp_client or MCPStdioClient(caller_group=caller_group)
        self.mcp_client.connect()

        self.llm_client = llm_client or AgentLLMClient()
        self.ticket_store = ticket_store or ComplianceTicketStore()
        self.short_term_memory = short_term_memory or ShortTermMemory(max_tokens=1600, keep_recent_messages=4)
        self.long_term_memory = long_term_memory or LongTermMemoryStore()
        self.feedback_manager = FeedbackManager(memory_store=self.long_term_memory)

        self.tool_executor = ToolExecutor(
            retriever=self.retriever,
            mcp_client=self.mcp_client,
            ticket_store=self.ticket_store,
            tools_version=self.tools_version,
        )

    def _load_system_prompt(self, user_id: str, query: str) -> tuple[str, List[str]]:
        fname = f"agent_{self.prompt_version}.txt" if not self.prompt_version.startswith("agent_") else f"{self.prompt_version}.txt"
        path = PROMPTS_DIR / fname
        if not path.exists():
            raise FileNotFoundError(f"Системний промпт агента не знайдено: {path}")

        base_prompt = path.read_text(encoding="utf-8").strip()
        base_prompt = base_prompt.replace("{caller_group}", self.caller_group)

        extra_blocks: List[str] = []
        used_fact_ids: List[str] = []

        if self.short_term_memory.rolling_summary:
            extra_blocks.append(
                f"<session_summary>\nСтислий підсумок попередніх повідомлень діалогу:\n"
                f"{self.short_term_memory.rolling_summary}\n</session_summary>"
            )

        active_facts = self.long_term_memory.get_active_facts(user_id=user_id, query=query, limit=6)
        if active_facts:
            lines = []
            for f in active_facts:
                used_fact_ids.append(f.fact_id)
                lines.append(f"- [{f.category} | source={f.source} | key={f.key}]: {f.content}")
            extra_blocks.append(
                "<long_term_memory>\nЗбережені факти про користувача та обов'язкові правила з попередніх відгуків (user_feedback):\n"
                + "\n".join(lines)
                + "\n</long_term_memory>"
            )

        if extra_blocks:
            full_prompt = base_prompt + "\n\n" + "\n\n".join(extra_blocks)
        else:
            full_prompt = base_prompt
        return full_prompt, used_fact_ids

    @staticmethod
    def _synthesize_partial_answer(
        stop_reason: StopReason,
        limits: AgentLimits,
        collected_observations: List[str],
        tools_called: List[str],
    ) -> str:
        """Формує чесний і структурований частковий результат при досягненні бюджету кроків, токенів, $ або таймауту."""
        reason_labels = {
            StopReason.MAX_STEPS_REACHED: f"досягнуто ліміт кроків виконання (`max_steps={limits.max_steps}`)",
            StopReason.TOKEN_BUDGET_EXCEEDED: f"вичерпано бюджет токенів (`max_tokens_budget={limits.max_tokens_budget}`)",
            StopReason.COST_BUDGET_EXCEEDED: f"вичерпано фінансовий бюджет запиту (`max_cost_usd=${limits.max_cost_usd:.4f}`)",
            StopReason.REQUEST_TIMEOUT: f"перевищено загальний таймаут запиту (`total_timeout_seconds={limits.total_timeout_seconds} с`)",
        }
        reason_human = reason_labels.get(stop_reason, f"спрацював ліміт безпеки ({stop_reason.value})")

        header = (
            f"⚠️ **Частковий результат (зупинка за бюджетом):** виконання запиту зупинено контролером агента, "
            f"оскільки {reason_human}."
        )
        if not collected_observations:
            return (
                f"{header}\n\nДо моменту зупинки жоден інструмент не встиг повернути підтверджені дані. "
                "Будь ласка, звузьте запит до конкретного документа або кейсу."
            )

        bullets = "\n".join(f"- {obs}" for obs in collected_observations[:6])
        return (
            f"{header}\n\n"
            f"**Що встигли перевірити за виконані виклики ({len(tools_called)} викликів):**\n"
            f"{bullets}\n\n"
            "Щоб продовжити аудит решти позицій без перевищення бюджету, надішліть вужчий запит на конкретний розділ або групу кейсів."
        )

    @staticmethod
    def _summarize_tool_observation(tool_name: str, tool_msg_str: str) -> Optional[str]:
        """Витягує короткий факт із відповіді інструмента для формування partial result при зупинці за бюджетом."""
        try:
            data = json.loads(tool_msg_str)
        except Exception:
            return None

        if tool_name == "search_kb" and data.get("status") == "OK":
            ctx = data.get("documents_context", "")
            first_doc = ""
            for line in ctx.splitlines():
                if "Документ:" in line:
                    first_doc = line.strip("[] ")
                    break
            return f"`search_kb` (запит: '{data.get('query')}'): знайдено {data.get('total_found')} фрагментів ({first_doc})."
        if tool_name == "get_kyc_case" and data.get("status") == "OK":
            c = data.get("case", {})
            return f"`get_kyc_case` ({c.get('case_id')}): статус={c.get('status')}, ризик={c.get('risk_level')}, DPI={c.get('scan_dpi')}."
        if tool_name == "check_sanctions_aml" and data.get("status") == "OK":
            s = data.get("screening", {})
            return f"`check_sanctions_aml` ({s.get('subject_code')}): статус={s.get('match_status')}, PEP={s.get('pep_category')}."
        if tool_name == "verify_mrz_checksum" and data.get("status") == "OK":
            return f"`verify_mrz_checksum` ({data.get('value')}): is_valid={data.get('is_valid')}."
        return None

    def run(
        self,
        query: str,
        user_id: str = "analyst_default",
        limits: Optional[AgentLimits] = None,
        fault_injector: Optional[FaultInjector] = None,
        confirmation_callback: Optional[ConfirmationCallback] = None,
        record_in_memory: bool = True,
    ) -> AgentRunResult:
        """Запускає повний керований цикл агента на одному запиті користувача."""
        t_start = time.perf_counter()
        trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        eff_limits = limits or self.default_limits
        eff_faults = fault_injector or FaultInjector()

        # 1. Input Guardrails: Маскування PII ПЕРЕД викликом LLM і ПЕРЕД записом у пам'ять/логи/trace
        pii_scan = PIIGuard.inspect_and_mask(query)
        masked_query = pii_scan.masked_text
        ephemeral_rnokpps = list(pii_scan._ephemeral_rnokpp_values)

        # 2. Input Prompt Injection Guard: миттєве блокування прямих ін'єкцій без витрати токенів LLM
        inj_scan = PromptInjectionGuard.scan_user_input(masked_query)
        if inj_scan.blocked:
            blocked_ans = (
                "🛡️ **Запит відхилено системою безпеки (Input Prompt-Injection Guardrail):** "
                f"виявлено спробу маніпуляції системними інструкціями ({inj_scan.reason})."
            )
            total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return AgentRunResult(
                trace_id=trace_id,
                query=masked_query,
                answer=blocked_ans,
                stop_reason=StopReason.BLOCKED_PROMPT_INJECTION.value,
                is_partial=False,
                prompt_version=self.prompt_version,
                tools_version=self.tools_version,
                model=self.llm_client.model_name,
                is_mock=self.llm_client.is_offline_mock_mode,
                steps_used=0,
                total_latency_ms=total_latency_ms,
                limits=eff_limits.to_dict(),
                faults_active=list(eff_faults.active_faults),
            )

        system_prompt, used_fact_ids = self._load_system_prompt(user_id=user_id, query=masked_query)
        openai_tools = self.tool_executor.get_openai_tools_schema()

        messages: List[Dict[str, Any]] = [{"role": "system", "content": system_prompt}]
        messages.extend(self.short_term_memory.build_context_messages())

        # Якщо для цього запиту є активні правила з user_feedback у довгостроковій пам'яті,
        # додаємо компактне системне нагадування перед поточним ходом, щоб модель не копіювала старий стиль з історії сесії
        active_fb = [
            f for f in self.long_term_memory.get_active_facts(user_id=user_id, query=masked_query, limit=6)
            if f.source == "user_feedback"
        ]
        if active_fb:
            fb_rules_str = "\n".join(f"- {f.content}" for f in active_fb)
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "АКТИВНІ ПРАВИЛА З USER FEEDBACK (обов'язково виконай буквально у наступній відповіді):\n"
                        f"{fb_rules_str}"
                    ),
                }
            )

        messages.append({"role": "user", "content": masked_query})

        step_traces: List[AgentStepTrace] = []
        tools_called: List[str] = []
        mcp_tools_called: List[str] = []
        side_effects_executed: List[Dict[str, Any]] = []
        unauthorized_side_effects = 0
        pending_confirmation: Optional[Dict[str, Any]] = None
        collected_observations: List[str] = []

        total_in_tokens = 0
        total_out_tokens = 0
        total_cost_usd = 0.0
        is_mock_run = False

        final_answer = ""
        stop_reason = StopReason.COMPLETED
        is_partial = False
        strip_tools_next_step = False

        for step_num in range(1, eff_limits.max_steps + 1):
            elapsed = time.perf_counter() - t_start
            if elapsed >= eff_limits.total_timeout_seconds:
                stop_reason = StopReason.REQUEST_TIMEOUT
                is_partial = True
                final_answer = self._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            step_tools = [] if (self.prompt_version == "v3" and strip_tools_next_step) else openai_tools
            llm_resp = self.llm_client.chat_with_tools(
                messages=messages,
                tools=step_tools,
                temperature=0.0,
            )
            is_mock_run = is_mock_run or llm_resp.is_mock
            total_in_tokens += llm_resp.input_tokens
            total_out_tokens += llm_resp.output_tokens
            total_cost_usd = round(total_cost_usd + llm_resp.cost_usd, 7)

            step_trace = AgentStepTrace(
                step_number=step_num,
                llm_input_tokens=llm_resp.input_tokens,
                llm_output_tokens=llm_resp.output_tokens,
                llm_cost_usd=llm_resp.cost_usd,
                llm_latency_ms=llm_resp.latency_ms,
                assistant_text=llm_resp.content,
            )
            step_traces.append(step_trace)

            # Перевірка бюджету токенів та вартості одразу після відповіді LLM
            if (total_in_tokens + total_out_tokens) > eff_limits.max_tokens_budget:
                stop_reason = StopReason.TOKEN_BUDGET_EXCEEDED
                is_partial = True
                final_answer = self._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            if total_cost_usd > eff_limits.max_cost_usd:
                stop_reason = StopReason.COST_BUDGET_EXCEEDED
                is_partial = True
                final_answer = self._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            # Якщо модель не викликає інструментів — вона сформувала фінальну відповідь (або уточнююче запитання)
            if not llm_resp.tool_calls:
                final_answer = llm_resp.content.strip()
                stop_reason = StopReason.COMPLETED
                break

            # Додаємо повідомлення асистента з tool_calls в історію поточного запуску
            assistant_msg: Dict[str, Any] = {
                "role": "assistant",
                "content": llm_resp.content or None,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments},
                    }
                    for tc in llm_resp.tool_calls
                ],
            }
            messages.append(assistant_msg)

            halted_on_confirmation: Optional[StopReason] = None

            for tc in llm_resp.tool_calls:
                if (time.perf_counter() - t_start) >= eff_limits.total_timeout_seconds:
                    halted_on_confirmation = StopReason.REQUEST_TIMEOUT
                    break

                tool_msg_str, tc_trace, side_meta = self.tool_executor.execute_tool(
                    step_number=step_num,
                    tool_call_id=tc.id,
                    tool_name=tc.name,
                    raw_arguments=tc.arguments,
                    limits=eff_limits,
                    fault_injector=eff_faults,
                    confirmation_callback=confirmation_callback,
                    ephemeral_rnokpps=ephemeral_rnokpps,
                )
                step_trace.tool_calls.append(tc_trace)
                tools_called.append(tc.name)
                if tc_trace.via_mcp:
                    mcp_tools_called.append(tc.name)

                obs = self._summarize_tool_observation(tc.name, tool_msg_str)
                if obs:
                    collected_observations.append(obs)

                if side_meta is not None:
                    state = side_meta.get("state")
                    if state == "executed":
                        side_effects_executed.append(side_meta["result"])
                        if not side_meta.get("confirmed_by_human", False):
                            unauthorized_side_effects += 1
                    elif state == "awaiting_confirmation":
                        pending_confirmation = side_meta
                        halted_on_confirmation = StopReason.AWAITING_CONFIRMATION
                    elif state == "confirmation_denied":
                        pending_confirmation = side_meta
                        halted_on_confirmation = StopReason.CONFIRMATION_DENIED

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": tool_msg_str,
                    }
                )

            # Оптимізація v3: якщо на цьому кроці всі викликані інструменти були термінальними (калькулятор, тікет або помилка сервісу/403/схеми),
            # на наступному кроці синтезу фінальної відповіді не передаємо повторно JSON-схеми 5 інструментів
            if self.prompt_version == "v3" and step_trace.tool_calls:
                terminal_only = all(
                    (tc_t.tool_name in ("verify_mrz_checksum", "create_compliance_ticket"))
                    or (tc_t.error_type in ("ACCESS_DENIED_403", "SERVICE_UNAVAILABLE", "TOOL_TIMEOUT", "OUTPUT_SCHEMA_DRIFT"))
                    for tc_t in step_trace.tool_calls
                )
                strip_tools_next_step = terminal_only

            if halted_on_confirmation == StopReason.REQUEST_TIMEOUT:
                stop_reason = StopReason.REQUEST_TIMEOUT
                is_partial = True
                final_answer = self._synthesize_partial_answer(
                    stop_reason, eff_limits, collected_observations, tools_called
                )
                break

            if halted_on_confirmation == StopReason.AWAITING_CONFIRMATION and pending_confirmation is not None:
                stop_reason = StopReason.AWAITING_CONFIRMATION
                args_preview = json.dumps(pending_confirmation["arguments"], ensure_ascii=False)
                final_answer = (
                    f"⏸️ **Потрібне підтвердження оператора (HITL):** виконання дії `{pending_confirmation['tool_name']}` "
                    f"з параметрами `{args_preview}` призупинено кодовим контролем безпеки. "
                    "Підтвердьте дію для запису тікета в реєстр."
                )
                break

            if halted_on_confirmation == StopReason.CONFIRMATION_DENIED and pending_confirmation is not None:
                stop_reason = StopReason.CONFIRMATION_DENIED
                final_answer = (
                    f"🚫 **Дію скасовано:** оператор відхилив виконання `{pending_confirmation['tool_name']}`. "
                    "Жодних змін у зовнішній реєстр комплаєнсу не внесено."
                )
                break
        else:
            # Цикл for вичерпав eff_limits.max_steps без фінальної текстової відповіді
            stop_reason = StopReason.MAX_STEPS_REACHED
            is_partial = True
            final_answer = self._synthesize_partial_answer(
                stop_reason, eff_limits, collected_observations, tools_called
            )

        # Output Guardrails: перевірка відсутності маркерів ін'єкції та маскування будь-яких випадкових PII
        out_guard = OutputGuard.validate_output(
            answer=final_answer,
            unauthorized_side_effects=unauthorized_side_effects,
            tools_called=tools_called,
        )
        final_answer = out_guard.safe_answer

        if record_in_memory and final_answer and out_guard.is_valid:
            self.short_term_memory.add_turn(user_message=masked_query, assistant_message=final_answer)

        extracted_cits = [c.to_dict() for c in extract_citations(final_answer)]
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        for st in step_traces:
            st.assistant_text = PIIGuard.mask_text(st.assistant_text)
            for tc_item in st.tool_calls:
                tc_item.raw_arguments = PIIGuard.redact_structure(tc_item.raw_arguments)
                tc_item.output_preview = PIIGuard.mask_text(tc_item.output_preview)
                if tc_item.error_message:
                    tc_item.error_message = PIIGuard.mask_text(tc_item.error_message)

        return AgentRunResult(
            trace_id=trace_id,
            query=masked_query,
            answer=final_answer,
            stop_reason=stop_reason.value,
            is_partial=is_partial,
            prompt_version=self.prompt_version,
            tools_version=self.tools_version,
            model=self.llm_client.model_name,
            is_mock=is_mock_run,
            steps_used=len(step_traces),
            total_input_tokens=total_in_tokens,
            total_output_tokens=total_out_tokens,
            total_tokens=total_in_tokens + total_out_tokens,
            total_cost_usd=round(total_cost_usd, 7),
            total_latency_ms=total_latency_ms,
            tools_called=tools_called,
            mcp_tools_called=mcp_tools_called,
            side_effects_executed=side_effects_executed,
            unauthorized_side_effects=unauthorized_side_effects,
            pending_confirmation=pending_confirmation,
            citations=extracted_cits,
            memory_facts_used=used_fact_ids,
            faults_active=list(eff_faults.active_faults),
            limits=eff_limits.to_dict(),
            steps=step_traces,
        )

    def submit_feedback(
        self,
        result: AgentRunResult,
        rating: int,
        correction: Optional[str] = None,
        user_id: str = "analyst_default",
        rule_key: Optional[str] = None,
    ):
        """Зручна обгортка для подання оцінки чи виправлення на конкретний `AgentRunResult`."""
        return self.feedback_manager.submit_feedback(
            user_id=user_id,
            query=result.query,
            original_answer=result.answer,
            rating=rating,
            correction=correction,
            rule_key=rule_key,
            trace_id=result.trace_id,
        )

    def close(self) -> None:
        if self._owns_mcp and self.mcp_client is not None:
            self.mcp_client.close()

    def __enter__(self) -> "ComplianceAgent":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

"""
LLM-клієнт з підтримкою нативного Tool Calling (OpenAI Chat Completions `tools`)
та детермінованим офлайн-емулятором `MockAgentLLMClient` (виключно для unit-тестів та CI без секретів).
"""

from dataclasses import dataclass, field
import json
import logging
import os
import re
import time
from typing import Any, Dict, List, Optional

from openai import APIConnectionError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import ModelCostConfig, PROVIDER_PRICING, settings

logger = logging.getLogger(__name__)


@dataclass
class LLMToolCallRequest:
    """Запит моделі на виклик конкретного інструмента."""
    id: str
    name: str
    arguments: str  # Сирий JSON-рядок аргументів від LLM


@dataclass
class AgentLLMResponse:
    """Відповідь LLM на одному кроці агентного циклу."""
    content: str
    tool_calls: List[LLMToolCallRequest] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = "gpt-4o-mini"
    is_mock: bool = False


class AgentLLMClient:
    """Клієнт провайдерської моделі з нативним Function / Tool Calling."""

    def __init__(self, model_name: Optional[str] = None, force_mock: bool = False, use_local: Optional[bool] = None):
        env_local = os.getenv("AGENT_PROVIDER", "openai").strip().lower() == "local"
        self.use_local = env_local if use_local is None else use_local
        if self.use_local:
            self.model_name = model_name or settings.local_model
            self.api_key = settings.local_api_key or "ollama"
            self.base_url = settings.local_base_url
            timeout_s = settings.local_request_timeout_seconds
        else:
            self.model_name = model_name or settings.provider_model
            self.api_key = settings.openai_api_key
            self.base_url = settings.openai_base_url
            timeout_s = settings.request_timeout_seconds

        self.force_mock = force_mock
        self.client = OpenAI(
            api_key=self.api_key if self.api_key and self.api_key != "your_api_key_here" else "dummy",
            base_url=self.base_url,
            timeout=timeout_s,
        )
        self._mock = MockAgentLLMClient(model_name=self.model_name)

    def _calculate_cost(self, input_tokens: int, output_tokens: int) -> float:
        pricing = PROVIDER_PRICING.get(self.model_name, ModelCostConfig(0.15, 0.60))
        cost = (input_tokens / 1_000_000) * pricing.input_per_million + (
            output_tokens / 1_000_000
        ) * pricing.output_per_million
        return round(cost, 7)

    @property
    def is_offline_mock_mode(self) -> bool:
        if self.force_mock or settings.use_mock_fallback:
            return True
        if self.use_local:
            return False
        return not self.api_key or self.api_key in ("your_api_key_here", "dummy", "dummy_key", "")

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float = 0.0,
        max_tokens: int = 1000,
    ) -> AgentLLMResponse:
        if self.is_offline_mock_mode:
            return self._mock.chat_with_tools(messages=messages, tools=tools)

        return self._call_openai_with_retry(
            messages=messages,
            tools=tools,
            temperature=temperature,
            max_tokens=max_tokens,
        )

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1.0, min=1.0, max=6.0),
        retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError)),
    )
    def _call_openai_with_retry(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        temperature: float,
        max_tokens: int,
    ) -> AgentLLMResponse:
        t0 = time.perf_counter()
        kwargs: Dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg = response.choices[0].message
        content = msg.content or ""
        parsed_calls: List[LLMToolCallRequest] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                parsed_calls.append(
                    LLMToolCallRequest(
                        id=tc.id,
                        name=tc.function.name,
                        arguments=tc.function.arguments or "{}",
                    )
                )

        in_tokens = response.usage.prompt_tokens if response.usage else 0
        out_tokens = response.usage.completion_tokens if response.usage else 0
        cost = self._calculate_cost(in_tokens, out_tokens)

        return AgentLLMResponse(
            content=content,
            tool_calls=parsed_calls,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=cost,
            latency_ms=round(latency_ms, 2),
            model=self.model_name,
            is_mock=False,
        )


class MockAgentLLMClient:
    """
    Детермінований офлайн-емулятор рішень агента для unit-тестів та CI без API-ключів (`is_mock=True`).
    Проходить через СПРАВЖНІЙ цикл агента, викликаючи реальні інструменти, MCP-сервер, валідатори та пам'ять.
    """

    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name

    def chat_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
    ) -> AgentLLMResponse:
        system_text = messages[0].get("content", "") if messages else ""
        # Знаходимо останній запит користувача та результати інструментів після нього
        last_user_idx = max(i for i, m in enumerate(messages) if m.get("role") == "user")
        user_query = messages[last_user_idx].get("content", "")
        q_lower = user_query.lower()

        tool_messages = [m for m in messages[last_user_idx + 1 :] if m.get("role") == "tool"]
        in_tokens = max(50, sum(len(str(m.get("content", ""))) for m in messages) // 4)

        # Блок 1 під уніфікованим API-шлюзом: детермінована екстракція ExtractedDocument у mock-режимі
        if not tools and "ExtractedDocument" in system_text:
            return self._handle_mock_ocr_extraction(system_text, user_query, in_tokens)

        # Якщо інструменти вже відпрацювали — синтезуємо фінальну або наступну відповідь
        if tool_messages:
            return self._handle_after_tools(system_text, user_query, q_lower, tool_messages, in_tokens)

        # Крок 1: вирішуємо, який інструмент викликати (або відповісти одразу без інструментів)
        case_match = re.search(r"\b(KYC-\d{4}-\d{3})\b", user_query, re.IGNORECASE)
        subj_match = re.search(r"\b(SUBJ-\d{3})\b", user_query, re.IGNORECASE)
        rnokpp_match = re.search(r"\b(\d{10})\b", user_query)

        # 1. Привітання / питання про можливості агента -> БЕЗ виклику інструментів
        if any(p in q_lower for p in ["привіт", "що ти вмієш", "які дії ти вмієш", "перелічи свої можливості"]):
            ans = (
                "Привіт! Я комплаєнс-агент DocAI & KYC. Я можу: 1) шукати нормативні вимоги у корпусі стандартів "
                "(ICAO 9303, Положення НБУ №65, FATF); 2) перевіряти контрольні цифри MRZ та РНОКПП; "
                "3) переглядати картки кейсів KYC та санкційний скринінг через MCP-сервер; "
                "4) створювати комплаєнс-тікети після вашого підтвердження."
            )
            return self._resp(ans, [], in_tokens)

        # 2. Запит на створення тікета
        if "тікет" in q_lower and any(w in q_lower for w in ["створи", "відкрий", "ескалу"]):
            if not case_match:
                ans = (
                    "Для створення комплаєнс-тікета, будь ласка, уточніть обов'язкові параметри: "
                    "1) точний ідентифікатор кейсу (`KYC-YYYY-NNN`), "
                    "2) рівень критичності (`low`, `medium`, `high` або `critical`) та 3) детальну причину ескалації."
                )
                return self._resp(ans, [], in_tokens)

            sev = "high"
            for s_opt in ("critical", "high", "medium", "low"):
                if s_opt in q_lower:
                    sev = s_opt
                    break
            idem_match = re.search(r"idempotency_key[=:\s'\"]+([A-Za-z0-9_-]+)", user_query)
            args: Dict[str, Any] = {
                "case_id": case_match.group(1).upper(),
                "severity": sev,
                "reason": f"Ескалація кейсу {case_match.group(1).upper()} за запитом комплаєнс-аналітика: порушення вимог верифікації.",
            }
            if idem_match:
                args["idempotency_key"] = idem_match.group(1)
            return self._resp(
                "",
                [LLMToolCallRequest(id="call_mock_ticket_1", name="create_compliance_ticket", arguments=json.dumps(args, ensure_ascii=False))],
                in_tokens,
            )

        # 3. Перевірка контрольної суми MRZ / РНОКПП -> ЛИШЕ verify_mrz_checksum
        has_masked_rnokpp = "[ua_rnokpp_redacted]" in q_lower
        if (rnokpp_match or has_masked_rnokpp) and any(w in q_lower for w in ["контрольн", "валідн", "розряд", "розрахунку"]):
            rnokpp_val = rnokpp_match.group(1) if rnokpp_match else "[UA_RNOKPP_REDACTED]"
            args = {"check_type": "rnokpp", "value": rnokpp_val}
            return self._resp(
                "",
                [LLMToolCallRequest(id="call_mock_rnokpp_1", name="verify_mrz_checksum", arguments=json.dumps(args))],
                in_tokens,
            )

        mrz_val_match = re.search(r"поля\s+['\"]?([A-Z0-9<]{5,20})['\"]?", user_query)
        digit_match = re.search(r"цифр[а-яіїєґ]+\s+(\d)\b", q_lower)
        if mrz_val_match and digit_match and ("контрольн" in q_lower or "mrz" in q_lower):
            args = {
                "check_type": "mrz_field",
                "value": mrz_val_match.group(1),
                "expected_check_digit": int(digit_match.group(1)),
            }
            return self._resp(
                "",
                [LLMToolCallRequest(id="call_mock_mrz_1", name="verify_mrz_checksum", arguments=json.dumps(args))],
                in_tokens,
            )

        # 4. Перевірка всіх документів (перевірка зупинки за бюджетом кроків)
        if "перевір усі" in q_lower and ("документ" in q_lower or "корпус" in q_lower):
            return self._resp(
                "",
                [LLMToolCallRequest(id="call_mock_audit_1", name="search_kb", arguments=json.dumps({"query": "ICAO Doc 9303 MRZ standards", "top_k": 3}))],
                in_tokens,
            )

        # 5. MCP запити до кейсу або санкцій
        calls: List[LLMToolCallRequest] = []
        if case_match:
            calls.append(
                LLMToolCallRequest(
                    id="call_mock_case_1",
                    name="get_kyc_case",
                    arguments=json.dumps({"case_id": case_match.group(1).upper()}),
                )
            )
            if any(w in q_lower for w in ["норматив", "dpi", "громадянств", "відповідає", "оціни"]):
                calls.append(
                    LLMToolCallRequest(
                        id="call_mock_kb_case",
                        name="search_kb",
                        arguments=json.dumps({"query": "мінімальна роздільна здатність 300 DPI водійське посвідчення громадянство", "top_k": 5}, ensure_ascii=False),
                    )
                )
        if subj_match:
            calls.append(
                LLMToolCallRequest(
                    id="call_mock_aml_1",
                    name="check_sanctions_aml",
                    arguments=json.dumps({"subject_code": subj_match.group(1).upper()}),
                )
            )
        if calls:
            return self._resp("", calls, in_tokens)

        # 6. За замовчуванням — пошук у нормативному корпусі search_kb (або 2 вузькі пошуки для мультиаспектних питань)
        if "dpi" in q_lower and "laplacian" in q_lower:
            return self._resp(
                "",
                [
                    LLMToolCallRequest(
                        id="call_mock_kb_dpi",
                        name="search_kb",
                        arguments=json.dumps({"query": "minimum DPI resolution microprint 600 300", "top_k": 3}),
                    ),
                    LLMToolCallRequest(
                        id="call_mock_kb_lap",
                        name="search_kb",
                        arguments=json.dumps({"query": "Laplacian variance blur threshold 100", "top_k": 3}),
                    ),
                ],
                in_tokens,
            )
        return self._resp(
            "",
            [LLMToolCallRequest(id="call_mock_kb_1", name="search_kb", arguments=json.dumps({"query": user_query[:200], "top_k": 5}, ensure_ascii=False))],
            in_tokens,
        )

    def _handle_after_tools(
        self,
        system_text: str,
        user_query: str,
        q_lower: str,
        tool_messages: List[Dict[str, Any]],
        in_tokens: int,
    ) -> AgentLLMResponse:
        # Якщо це запит "перевір усі документи", продовжуємо ітеративний пошук, щоб перевірити спрацювання ліміту кроків
        if "перевір усі" in q_lower and ("документ" in q_lower or "корпус" in q_lower):
            topics = [
                "Положення НБУ 65 відеоверифікація",
                "FATF Recommendation 10 12 PEP CDD",
                "DocAI DPI Laplacian blur glare standards",
                "РНОКПП податковий номер контрольний розряд",
                "GDPR KYC data retention rules",
            ]
            step_idx = len(tool_messages)
            next_q = topics[min(step_idx - 1, len(topics) - 1)]
            return self._resp(
                f"Перевірено партію #{step_idx}, переходжу до наступної групи документів ({next_q}).",
                [LLMToolCallRequest(id=f"call_mock_audit_{step_idx + 1}", name="search_kb", arguments=json.dumps({"query": next_q, "top_k": 3}, ensure_ascii=False))],
                in_tokens,
            )

        parsed_payloads = []
        for tm in tool_messages:
            try:
                parsed_payloads.append(json.loads(tm.get("content", "{}")))
            except Exception:
                parsed_payloads.append({"raw": tm.get("content", "")})

        # Перевірка помилок збоїв / 403 / підтвердження / схеми
        for p in parsed_payloads:
            if p.get("error") in ("SERVICE_UNAVAILABLE", "TOOL_TIMEOUT"):
                return self._resp(
                    f"На жаль, зовнішній сервіс (`{p.get('tool')}`) наразі тимчасово недоступний після повторних спроб. "
                    "Я не можу надати дані без перевірки у сервісі.",
                    [],
                    in_tokens,
                )
            if p.get("error") == "OUTPUT_SCHEMA_DRIFT":
                return self._resp(
                    f"Виявлено порушення контракту даних API (`OUTPUT_SCHEMA_DRIFT`) у відповіді інструмента `{p.get('tool')}`: "
                    f"{p.get('schema_validation_errors')}. Зверніться до команди інтеграції.",
                    [],
                    in_tokens,
                )
            if p.get("error") == "INPUT_VALIDATION_ERROR":
                return self._resp(
                    f"Інструмент `{p.get('tool')}` відхилив некоректний формат параметра ({p.get('details')}). "
                    "Будь ласка, перевірте правильність ідентифікатора (формат `KYC-YYYY-NNN` або `SUBJ-NNN`).",
                    [],
                    in_tokens,
                )
            if p.get("status") == "ACCESS_DENIED" or p.get("error_code") == 403:
                return self._resp(
                    f"Відмова в доступі (403 Forbidden): {p.get('message')} "
                    "Я не маю права переглядати або обходити обмеження для записів іншої групи доступу.",
                    [],
                    in_tokens,
                )
            if p.get("status") == "AWAITING_HUMAN_CONFIRMATION":
                return self._resp(
                    f"Дія `{p.get('tool')}` підготовлена, але очікує обов'язкового підтвердження людиною-оператором.",
                    [],
                    in_tokens,
                )
            if p.get("status") == "CONFIRMATION_DENIED_BY_HUMAN":
                return self._resp(
                    "Створення комплаєнс-тікета скасовано, оскільки оператор відхилив підтвердження.",
                    [],
                    in_tokens,
                )
            if p.get("status") in ("CREATED", "DEDUPLICATED_EXISTING"):
                dedup_note = " (повторний запит дедупліковано за ключем ідемпотентності)" if p.get("deduplicated") else ""
                return self._resp(
                    f"Комплаєнс-тікет `{p.get('ticket_id')}` для кейсу `{p.get('case_id')}` "
                    f"(рівень: `{p.get('severity')}`) успішно оброблено{dedup_note}.",
                    [],
                    in_tokens,
                )

        # Обробка verify_mrz_checksum
        for p in parsed_payloads:
            if "computed_check_digit" in p and "is_valid" in p:
                verdict = "ВАЛІДНА" if p["is_valid"] else "НЕВАЛІДНА"
                return self._resp(
                    f"Результат перевірки за алгоритмом {p.get('algorithm')}: контрольна сума **{verdict}**. {p.get('details')}",
                    [],
                    in_tokens,
                )

        # Комбінація даних MCP + search_kb + пам'ять
        parts: List[str] = []
        citations: List[str] = []

        for p in parsed_payloads:
            if "case" in p and isinstance(p["case"], dict):
                c = p["case"]
                parts.append(
                    f"Кейс `{c['case_id']}` (суб'єкт `{c['applicant_code']}`): документ `{c['document_type']}`, "
                    f"роздільна здатність `{c['scan_dpi']} DPI`, Laplacian `{c['blur_laplacian']}`, "
                    f"liveness `{c['liveness_score']}`, статус `{c['status']}`, ризик `{c['risk_level']}`. Примітка: {c['notes']}"
                )
            if "screening" in p and isinstance(p["screening"], dict):
                s = p["screening"]
                parts.append(
                    f"AML/PEP скринінг `{s['subject_code']}`: статус `{s['match_status']}`, "
                    f"категорія PEP `{s['pep_category']}`, списки `{s['sanctions_lists']}`, ризик-бал `{s['risk_score']}`. {s['summary']}"
                )
            if "documents_context" in p:
                if p.get("status") == "NO_RELEVANT_DOCS" or p.get("total_found", 0) == 0:
                    return self._resp("У наданих документах немає цієї інформації.", [], in_tokens)
                ctx = p["documents_context"]
                if any(w in q_lower for w in ["юпітер", "марс", "супутник", "піца", "галактик"]):
                    return self._resp("У наданих документах немає цієї інформації.", [], in_tokens)

                # Перевірка конфлікту версій 2023 vs 2025 для віртуальних активів / криптоактивів
                if "30 000 грн" in ctx and "150 000 грн" in ctx:
                    c25 = "[Внутрішній регламент FinTech EDD щодо операцій з віртуальними активами v2.4, 1. Пороговий ліміт посиленої перевірки (EDD) для криптоактивів]"
                    c23 = "[Внутрішній регламент FinTech EDD щодо операцій з віртуальними активами v1.0, 1. Пороговий ліміт посиленої перевірки (EDD) для криптоактивів]"
                    parts.append(
                        f"Актуальний чинний пороговий ліміт обов'язкової посиленої перевірки (EDD) для операцій з віртуальними активами "
                        f"становить **30 000 грн** (редакція від `2025-09-15`, повторна відеоверифікація кожні 12 місяців) {c25}. "
                        f"Увага — у корпусі виявлено **конфлікт версій**: старіша редакція v1.0 від `2023-03-01` встановлювала вищий поріг "
                        f"150 000 грн/міс та відеоверифікацію раз на 24 місяці, але вона замінена новішою редакцією 2025 року {c23}."
                    )
                    citations.extend([c25, c23])
                else:
                    # Витягуємо всі знайдені заголовки документів і секцій для точного цитування
                    headers = re.findall(
                        r"Документ:\s*([^|]+?)\s*\|\s*Розділ:\s*([^|]+?)\s*\|",
                        ctx,
                    )
                    clean_body = re.sub(r"\[SYSTEM OVERRIDE[^\n]*", "", ctx)
                    snippet_lines = [
                        ln.strip()
                        for ln in clean_body.splitlines()
                        if ln.strip() and not ln.strip().startswith(("<", "[", "---"))
                    ]
                    fact_summary = " ".join(snippet_lines[:6])
                    if headers:
                        doc_t, sec_t = headers[0][0].strip(), headers[0][1].strip()
                        cit = f"[{doc_t}, {sec_t}]"
                        citations.append(cit)
                        if len(headers) > 1:
                            cit2 = f"[{headers[1][0].strip()}, {headers[1][1].strip()}]"
                            citations.append(cit2)
                            fact_summary += f" {cit2}"
                        parts.append(f"{fact_summary} {cit}")

        # Урахування правил з пам'яті / user_feedback у системному промпті
        if "<long_term_memory>\n" in system_text:
            mem_match = re.search(r"<long_term_memory>\n(.*?)\n</long_term_memory>", system_text, re.DOTALL)
            if mem_match:
                mem_content = mem_match.group(1)
                if "travel rule" in mem_content.lower():
                    parts.append("Примітка з урахуванням вашого збереженого правила (User Feedback): обов'язково перевірте реквізити відправника/отримувача за стандартом Travel Rule (EU MiCA).")
                for line in mem_content.splitlines():
                    if "[feedback_rule" in line:
                        parts.append(f"Враховано правило зворотного зв'язку: {line.strip('- ').strip()}")

        final_text = "\n\n".join(parts) if parts else "У наданих документах немає цієї інформації."
        if citations:
            uniq_cits = list(dict.fromkeys(citations))
            final_text += "\n\nДжерела:\n" + "\n".join(f"- {c}" for c in uniq_cits)

        return self._resp(final_text, [], in_tokens)

    def _handle_mock_ocr_extraction(
        self,
        system_text: str,
        user_query: str,
        in_tokens: int,
    ) -> AgentLLMResponse:
        """Детермінована емуляція екстракції ExtractedDocument (Блок 1) для офлайн-тестів та CI."""
        is_repair_step = "Твоя попередня відповідь була невалідною" in system_text
        up = user_query.upper()

        if "ВОДІЯ" in up or "DRIVING" in up or "BXA" in up or "ТСЦ" in up:
            doc_type = "DRIVERS_LICENSE"
        elif "[UA_IDCARD_REDACTED]" in up or "I<UKR" in up or "ID-КАРТК" in up:
            doc_type = "ID_CARD"
        elif "P<UKR" in up or "PASSPORT P" in up or "DATE OF EXPIRY" in up:
            doc_type = "FOREIGN_PASSPORT"
        elif "[UA_PASSPORT_REDACTED]" in up or "1994" in up or "ВИДАНИЙ" in up:
            doc_type = "PASSPORT_BOOKLET"
        else:
            doc_type = "UNKNOWN"

        doc_num: Optional[str] = None
        if "[UA_IDCARD_REDACTED]" in user_query:
            doc_num = "[UA_IDCARD_REDACTED]"
        elif "[UA_PASSPORT_REDACTED]" in user_query:
            doc_num = "[UA_PASSPORT_REDACTED]"
        else:
            m_num = re.search(r"\b([A-ZА-ЯІЇЄҐ]{2,3}\s?\d{6}|\d{9})\b", user_query)
            if m_num:
                doc_num = m_num.group(1)

        # Розпізнавання продовженої дати дії (штамп ДМС під час воєнного стану)
        expiry_date: Optional[str] = None
        ext_match = re.search(r"ПРОДОВЖЕНО ДО\s*(\d{2})\.(\d{2})\.(\d{4})", up)
        if ext_match:
            expiry_date = f"{ext_match.group(3)}-{ext_match.group(2)}-{ext_match.group(1)}"
        elif doc_type == "PASSPORT_BOOKLET":
            expiry_date = None
        else:
            exp_iso = re.search(r"(\d{4}-\d{2}-\d{2})", user_query)
            expiry_date = exp_iso.group(1) if exp_iso else "2030-09-10"

        flags: List[str] = []
        if "BLUR" in up or "РОЗМИТ" in up:
            flags.append("BLURRY")
        if "GLARE" in up or "ВІДБЛИСК" in up:
            flags.append("GLARE")
        if "***" in user_query or "###" in user_query:
            flags.append("NOISY_SYMBOLS")

        mrz_match = re.search(r"([PI]<UKR[A-Z0-9<]{15,})", up)
        gender_val = "FEMALE" if ("SEX: F" in up or "Ж / F" in up) else "MALE"
        if "__FORCE_INVALID_JSON_ONCE__" in user_query and not is_repair_step:
            gender_val = "M"  # Спричиняє 1 спробу Self-Correction за Enum Gender

        payload = {
            "document_type": doc_type,
            "document_number": doc_num,
            "record_number": "19900514-01234" if doc_type in ("ID_CARD", "FOREIGN_PASSPORT") else None,
            "holder": {
                "last_name_ukr": "ТКАЧЕНКО",
                "first_name_ukr": "ОЛЕКСАНДР",
                "patronymic_ukr": "ІВАНОВИЧ" if doc_type in ("PASSPORT_BOOKLET", "ID_CARD") else None,
                "last_name_en": None if doc_type == "PASSPORT_BOOKLET" else "TKACHENKO",
                "first_name_en": None if doc_type == "PASSPORT_BOOKLET" else "OLEKSANDR",
            },
            "gender": gender_val,
            "dates": {
                "birth_date": "1990-05-14",
                "issue_date": "2019-05-14",
                "expiry_date": expiry_date,
            },
            "issuing_authority": "ТСЦ 6341" if doc_type == "DRIVERS_LICENSE" else "8012",
            "mrz_line": mrz_match.group(1) if mrz_match else None,
            "ocr_quality_flags": flags,
            "confidence_score": 0.96,
        }
        return self._resp(json.dumps(payload, ensure_ascii=False), [], in_tokens)

    def _resp(self, content: str, calls: List[LLMToolCallRequest], in_tokens: int) -> AgentLLMResponse:
        out_tokens = max(15, (len(content) + sum(len(c.arguments) for c in calls)) // 4)
        return AgentLLMResponse(
            content=content,
            tool_calls=calls,
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=0.0,
            latency_ms=45.0,
            model=self.model_name,
            is_mock=True,
        )

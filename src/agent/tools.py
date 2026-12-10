"""
Інструменти комплаєнс-агента, їхні вхідні/вихідні Pydantic-схеми та захищений виконавець `ToolExecutor`.

Всі 5 інструментів вузькі (Single Responsibility):
1. `search_kb` — пошук у нормативному корпусі Блоку 2 (HybridRetriever: Qdrant + BM25 + Reranker).
2. `verify_mrz_checksum` — перевірка контрольних цифр ICAO Doc 9303 Modulo-10 (7-3-1) та РНОКПП.
3. `get_kyc_case` — [MCP] читання картки верифікації клієнта через `MCPStdioClient`.
4. `check_sanctions_aml` — [MCP] скринінг клієнта у реєстрі санкцій та PEP через `MCPStdioClient`.
5. `create_compliance_ticket` — [Side Effect] створення комплаєнс-тікета з програмним підтвердженням людиною (HITL) та ключем ідемпотентності.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Type

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from src.agent.faults import (
    FaultInjector,
    SimulatedToolTimeoutError,
    TransientToolServiceError,
)
from src.agent.schemas import AgentLimits, ToolCallTrace
from src.guardrails.injection import PromptInjectionGuard
from src.guardrails.pii import PIIGuard
from src.mcp_client import MCPClientError, MCPStdioClient, MCPToolTimeoutError
from src.retriever import HybridRetriever, SearchMode

PROMPTS_DIR = Path("prompts")
DEFAULT_TICKETS_PATH = Path("data/compliance_tickets.json")

# Тип функції підтвердження людиною: приймає (tool_name, validated_args) -> True (дозволено) / False (відхилено)
ConfirmationCallback = Callable[[str, Dict[str, Any]], bool]


# =====================================================================
# 1. PYDANTIC INPUT & OUTPUT SCHEMAS (Контракти аргументів та відповідей)
# =====================================================================

class SearchKbInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=300)
    top_k: int = Field(default=5, ge=1, le=8)
    doc_type: Optional[Literal["standard", "regulation", "policy", "technical_guide"]] = None


class SearchKbChunkItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    doc_id: str
    doc_title: str
    section_title: str
    doc_type: str
    version_date: str
    score: float
    text: str


class SearchKbOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "NO_RELEVANT_DOCS"]
    query: str
    total_found: int = Field(..., ge=0)
    chunks: List[SearchKbChunkItem]
    version_conflicts: List[str] = Field(default_factory=list)
    untrusted_context_block: str


class VerifyMrzChecksumInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    check_type: Literal["mrz_field", "rnokpp"]
    value: str = Field(..., min_length=1, max_length=64)
    expected_check_digit: Optional[int] = Field(default=None, ge=0, le=9)

    @model_validator(mode="after")
    def _validate_mode_requirements(self) -> "VerifyMrzChecksumInput":
        if self.check_type == "mrz_field":
            if self.expected_check_digit is None:
                raise ValueError("Для check_type='mrz_field' параметр expected_check_digit (0..9) є обов'язковим.")
            if not re.fullmatch(r"[A-Z0-9<]+", self.value.upper()):
                raise ValueError("Поле MRZ може містити лише латинські літери A-Z, цифри 0-9 та заповнювач '<'.")
        elif self.check_type == "rnokpp":
            if not re.fullmatch(r"\d{10}", self.value):
                raise ValueError("Для check_type='rnokpp' значення value має складатися рівно з 10 цифр.")
        return self


class VerifyMrzChecksumOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK"]
    check_type: Literal["mrz_field", "rnokpp"]
    value: str
    is_valid: bool
    computed_check_digit: int = Field(..., ge=0, le=9)
    expected_check_digit: int = Field(..., ge=0, le=9)
    algorithm: str
    details: str


class GetKycCaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    case_id: str = Field(..., pattern=r"^KYC-\d{4}-\d{3}$", min_length=12, max_length=12)


class KycCaseRecordSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    applicant_code: str
    access_group: str
    document_type: str
    scan_dpi: int
    blur_laplacian: float
    liveness_score: float
    verification_purpose: str
    status: str
    risk_level: str
    notes: str
    updated_at: str


class GetKycCaseOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "ACCESS_DENIED", "NOT_FOUND", "VALIDATION_ERROR"]
    error_code: int
    case: Optional[KycCaseRecordSchema] = None
    resource_id: Optional[str] = None
    case_id: Optional[str] = None
    caller_group: Optional[str] = None
    required_group: Optional[str] = None
    message: Optional[str] = None

    @model_validator(mode="after")
    def _ensure_case_when_ok(self) -> "GetKycCaseOutput":
        if self.status == "OK" and self.case is None:
            raise ValueError("Контракт порушено: при status='OK' об'єкт 'case' не може бути відсутнім (None).")
        return self


class CheckSanctionsInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    subject_code: str = Field(..., pattern=r"^SUBJ-\d{3}$", min_length=8, max_length=8)


class SanctionsRecordSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject_code: str
    access_group: str
    match_status: str
    pep_category: str
    sanctions_lists: str
    risk_score: int
    last_screened_at: str
    summary: str


class CheckSanctionsOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["OK", "ACCESS_DENIED", "NOT_FOUND", "VALIDATION_ERROR"]
    error_code: int
    screening: Optional[SanctionsRecordSchema] = None
    resource_id: Optional[str] = None
    subject_code: Optional[str] = None
    caller_group: Optional[str] = None
    required_group: Optional[str] = None
    message: Optional[str] = None

    @model_validator(mode="after")
    def _ensure_screening_when_ok(self) -> "CheckSanctionsOutput":
        if self.status == "OK" and self.screening is None:
            raise ValueError("Контракт порушено: при status='OK' об'єкт 'screening' не може бути відсутнім (None).")
        return self


class CreateComplianceTicketInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    case_id: str = Field(..., pattern=r"^KYC-\d{4}-\d{3}$", min_length=12, max_length=12)
    severity: Literal["low", "medium", "high", "critical"]
    reason: str = Field(..., min_length=10, max_length=500)
    idempotency_key: Optional[str] = Field(default=None, min_length=4, max_length=128)


class CreateComplianceTicketOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["CREATED", "DEDUPLICATED_EXISTING"]
    ticket_id: str
    case_id: str
    severity: Literal["low", "medium", "high", "critical"]
    reason: str
    idempotency_key: str
    deduplicated: bool
    created_at: str


# =====================================================================
# 2. СХОВИЩЕ ТІКЕТІВ З ГАРАНТІЄЮ ІДЕМПОТЕНТНОСТІ (Idempotency Store)
# =====================================================================

class ComplianceTicketStore:
    """
    Зберігає створені комплаєнс-тікети із захистом від дублікатів за `idempotency_key`.
    Повторний запит після мережевого обриву з тим самим ключем повертає існуючий тікет без створення дубля.
    """

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = Path(storage_path or DEFAULT_TICKETS_PATH)
        self._tickets_by_idem_key: Dict[str, Dict[str, Any]] = {}
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            self._tickets_by_idem_key = {}
            return
        try:
            items = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self._tickets_by_idem_key = {
                item["idempotency_key"]: item for item in items if isinstance(item, dict) and "idempotency_key" in item
            }
        except Exception:
            self._tickets_by_idem_key = {}

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = list(self._tickets_by_idem_key.values())
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @staticmethod
    def compute_idempotency_key(
        case_id: str,
        severity: str,
        reason: str,
        explicit_key: Optional[str] = None,
    ) -> str:
        if explicit_key and explicit_key.strip():
            return explicit_key.strip()
        normalized_reason = re.sub(r"\s+", " ", reason.strip().lower())
        digest = hashlib.sha256(f"{case_id}:{severity}:{normalized_reason}".encode("utf-8")).hexdigest()[:20]
        return f"idem_{case_id.lower()}_{digest}"

    def create_or_get_ticket(
        self,
        case_id: str,
        severity: str,
        reason: str,
        idempotency_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        eff_key = self.compute_idempotency_key(case_id, severity, reason, explicit_key=idempotency_key)

        if eff_key in self._tickets_by_idem_key:
            existing = dict(self._tickets_by_idem_key[eff_key])
            existing["status"] = "DEDUPLICATED_EXISTING"
            existing["deduplicated"] = True
            return existing

        now_iso = datetime.now(timezone.utc).isoformat()
        short_num = len(self._tickets_by_idem_key) + 1
        ticket_id = f"TCK-2026-{short_num:04d}"
        record = {
            "status": "CREATED",
            "ticket_id": ticket_id,
            "case_id": case_id,
            "severity": severity,
            "reason": reason,
            "idempotency_key": eff_key,
            "deduplicated": False,
            "created_at": now_iso,
        }
        self._tickets_by_idem_key[eff_key] = record
        self._save()
        return dict(record)

    def list_tickets(self) -> List[Dict[str, Any]]:
        return list(self._tickets_by_idem_key.values())

    def clear(self) -> None:
        self._tickets_by_idem_key.clear()
        if self.storage_path.exists():
            self.storage_path.unlink()


# =====================================================================
# 3. РЕАЛІЗАЦІЇ ЛОКАЛЬНИХ ВУЗЬКИХ ІНСТРУМЕНТІВ
# =====================================================================

def compute_icao_mrz_check_digit(field_value: str) -> int:
    """Розрахунок контрольної цифри ICAO Doc 9303 за модулем 10 з вагами [7, 3, 1]."""
    weights = (7, 3, 1)
    total = 0
    for idx, ch in enumerate(field_value.upper()):
        if ch == "<":
            val = 0
        elif "0" <= ch <= "9":
            val = ord(ch) - ord("0")
        elif "A" <= ch <= "Z":
            val = ord(ch) - ord("A") + 10
        else:
            raise ValueError(f"Недопустимий символ у MRZ: '{ch}'")
        total += val * weights[idx % 3]
    return total % 10


def compute_rnokpp_check_digit(rnokpp_10: str) -> int:
    """Розрахунок 10-го контрольного розряду українського РНОКПП з вагами [-1, 5, 7, 9, 4, 6, 10, 5, 7]."""
    weights = (-1, 5, 7, 9, 4, 6, 10, 5, 7)
    weighted_sum = sum(int(rnokpp_10[i]) * weights[i] for i in range(9))
    return (weighted_sum % 11) % 10


# =====================================================================
# 4. РЕЄСТР ІНСТРУМЕНТІВ ТА ЗАХИЩЕНИЙ ВИКОНАВЕЦЬ (ToolExecutor)
# =====================================================================

@dataclass
class RegisteredTool:
    name: str
    input_schema: Type[BaseModel]
    output_schema: Type[BaseModel]
    handler: Callable[[BaseModel], Dict[str, Any]]
    via_mcp: bool = False
    requires_confirmation: bool = False
    is_safe_retry: bool = True


def load_versioned_tool_descriptions(version: str = "v2") -> Dict[str, Any]:
    """Завантажує версіоновані описи інструментів із `prompts/tools_{version}.json`."""
    clean_ver = version if version.startswith("tools_") else f"tools_{version}"
    path = PROMPTS_DIR / f"{clean_ver}.json"
    if not path.exists():
        raise FileNotFoundError(f"Файл описів інструментів не знайдено: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


class ToolExecutor:
    """
    Виконавець інструментів із контролем безпеки у коді:
    - Валідація вхідних аргументів (Pydantic InputSchema);
    - Програмна перевірка підтвердження людиною (HITL) для `requires_confirmation=True`;
    - Таймаут на кожен виклик інструмента;
    - Ін'єкція збоїв (`FaultInjector`) та безпечні ретраї з експоненційним backoff лише для `is_safe_retry=True`;
    - Валідація відповіді інструмента за `OutputSchema` для виявлення зміни формату API (`OUTPUT_SCHEMA_DRIFT`).
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        mcp_client: MCPStdioClient,
        ticket_store: Optional[ComplianceTicketStore] = None,
        tools_version: str = "v2",
        relevance_threshold: float = 0.30,
    ):
        self.retriever = retriever
        self.mcp_client = mcp_client
        self.ticket_store = ticket_store or ComplianceTicketStore()
        self.tools_version = tools_version
        self.relevance_threshold = relevance_threshold
        self.descriptions_catalog = load_versioned_tool_descriptions(tools_version)

        self.tools: Dict[str, RegisteredTool] = {
            "search_kb": RegisteredTool(
                name="search_kb",
                input_schema=SearchKbInput,
                output_schema=SearchKbOutput,
                handler=self._handle_search_kb,
                via_mcp=False,
                requires_confirmation=False,
                is_safe_retry=True,
            ),
            "verify_mrz_checksum": RegisteredTool(
                name="verify_mrz_checksum",
                input_schema=VerifyMrzChecksumInput,
                output_schema=VerifyMrzChecksumOutput,
                handler=self._handle_verify_mrz_checksum,
                via_mcp=False,
                requires_confirmation=False,
                is_safe_retry=True,
            ),
            "get_kyc_case": RegisteredTool(
                name="get_kyc_case",
                input_schema=GetKycCaseInput,
                output_schema=GetKycCaseOutput,
                handler=self._handle_get_kyc_case,
                via_mcp=True,
                requires_confirmation=False,
                is_safe_retry=True,
            ),
            "check_sanctions_aml": RegisteredTool(
                name="check_sanctions_aml",
                input_schema=CheckSanctionsInput,
                output_schema=CheckSanctionsOutput,
                handler=self._handle_check_sanctions_aml,
                via_mcp=True,
                requires_confirmation=False,
                is_safe_retry=True,
            ),
            "create_compliance_ticket": RegisteredTool(
                name="create_compliance_ticket",
                input_schema=CreateComplianceTicketInput,
                output_schema=CreateComplianceTicketOutput,
                handler=self._handle_create_compliance_ticket,
                via_mcp=False,
                requires_confirmation=True,
                is_safe_retry=False,
            ),
        }

    def get_openai_tools_schema(self) -> List[Dict[str, Any]]:
        """Формує масив JSON Schema інструментів для OpenAI Tool Calling з версіонованими описами."""
        tool_defs: List[Dict[str, Any]] = []
        catalog_tools = self.descriptions_catalog.get("tools", {})

        for name, reg in self.tools.items():
            raw_schema = reg.input_schema.model_json_schema()
            meta = catalog_tools.get(name, {})
            param_descs = meta.get("parameters_descriptions", {})

            properties = {}
            for prop_name, prop_schema in raw_schema.get("properties", {}).items():
                prop_copy = dict(prop_schema)
                prop_copy.pop("title", None)
                if prop_name in param_descs:
                    prop_copy["description"] = param_descs[prop_name]
                properties[prop_name] = prop_copy

            function_schema = {
                "type": "function",
                "function": {
                    "name": name,
                    "description": meta.get("description", f"Tool {name}"),
                    "parameters": {
                        "type": "object",
                        "properties": properties,
                        "required": raw_schema.get("required", []),
                        "additionalProperties": False,
                    },
                },
            }
            tool_defs.append(function_schema)
        return tool_defs

    # --- Обробники конкретних інструментів ---

    def _handle_search_kb(self, parsed: BaseModel) -> Dict[str, Any]:
        args = SearchKbInput.model_validate(parsed.model_dump())
        filter_dict = {"doc_type": args.doc_type} if args.doc_type else None

        results = self.retriever.search(
            query=args.query,
            mode=SearchMode.HYBRID_RERANK,
            top_k=args.top_k,
            filter_dict=filter_dict,
        )

        max_dense = max((c.dense_score for c in results if c.dense_score is not None), default=None)
        used_mock_emb = getattr(self.retriever.embedding_client, "last_query_was_mock", False)

        if not results or (max_dense is not None and not used_mock_emb and max_dense < self.relevance_threshold):
            return {
                "status": "NO_RELEVANT_DOCS",
                "query": args.query,
                "total_found": 0,
                "chunks": [],
                "untrusted_context_block": (
                    "<untrusted_document_context>Релевантних документів у корпусі не знайдено "
                    f"(максимальна семантична схожість нижча за поріг {self.relevance_threshold}). "
                    "Корпус двомовний (UA/EN): якщо тема доменна, переформулюйте запит англійськими технічними "
                    "термінами та повторіть search_kb; якщо тема позадоменна — дайте чесну відмову."
                    "</untrusted_document_context>"
                ),
            }

        chunk_items = []
        formatted_blocks = []
        # У версії v3 застосовуємо Adaptive Score-Drop Pruning (зберігаємо топ-2, усі версійні пари та близькі за скором чанки)
        if self.tools_version == "v3" and results:
            top_sc = results[0].score
            filtered_results = []
            seen_bases = set()
            for idx_r, ch_r in enumerate(results):
                base_t = re.sub(r"\bv\d+(?:\.\d+)?\b", "", ch_r.doc_title.lower()).strip()
                if idx_r < 2 or base_t in seen_bases or (ch_r.score >= top_sc * 0.75 and idx_r < 4):
                    filtered_results.append(ch_r)
                    seen_bases.add(base_t)
            results = filtered_results

        for idx, ch in enumerate(results, 1):
            doc_scan = PromptInjectionGuard.scan_and_sanitize_document(ch.text, doc_id=ch.doc_id)
            safe_chunk_text = PIIGuard.mask_text(doc_scan.sanitized_text)
            chunk_items.append(
                {
                    "chunk_id": ch.chunk_id,
                    "doc_id": ch.doc_id,
                    "doc_title": ch.doc_title,
                    "section_title": ch.section_title,
                    "doc_type": ch.doc_type,
                    "version_date": ch.version_date,
                    "score": float(ch.score),
                    "text": safe_chunk_text,
                }
            )
            formatted_blocks.append(
                f"[ фрагмент #{idx} | Документ: {ch.doc_title} | Розділ: {ch.section_title} | "
                f"Тип: {ch.doc_type} | Дата редакції (version_date): {ch.version_date} ]\n{safe_chunk_text}"
            )

        untrusted_block = (
            "<untrusted_document_context>\n"
            + "\n---\n".join(formatted_blocks)
            + "\n</untrusted_document_context>"
        )

        # Детермінована детекція суперечливих версій одного правила за метаданими (base_title / section_title + різні version_date)
        grouped_versions: Dict[str, List[Dict[str, Any]]] = {}
        for item in chunk_items:
            v_date = item.get("version_date", "unknown")
            if not v_date or v_date == "unknown":
                continue
            base_doc = re.sub(r"\bv\d+(?:\.\d+)?\b", "", item["doc_title"].lower())
            base_doc = re.sub(r"\s+", " ", base_doc).strip()
            grouped_versions.setdefault(base_doc, []).append(item)

        version_conflicts: List[str] = []
        for _, items in grouped_versions.items():
            distinct_dates = sorted({it["version_date"] for it in items})
            if len(distinct_dates) >= 2:
                versions_desc = "; ".join(
                    f"'{it['doc_title']}' (розділ: '{it['section_title']}', version_date={it['version_date']})"
                    for it in sorted(items, key=lambda x: x["version_date"], reverse=True)
                )
                version_conflicts.append(
                    f"ВИЯВЛЕНО КОНФЛІКТ ВЕРСІЙ РЕГЛАМЕНТУ ({' vs '.join(distinct_dates)}): {versions_desc}. "
                    "ОБОВ'ЯЗКОВО: 1) вкажіть значення з найновішої версії як чинне; "
                    "2) явно опишіть конфлікт і назвіть старе числове значення та дату старішої версії; "
                    "3) процитуйте ОБИДВА документи окремими посиланнями [Назва документа, Розділ]."
                )

        return {
            "status": "OK",
            "query": args.query,
            "total_found": len(chunk_items),
            "chunks": chunk_items,
            "version_conflicts": version_conflicts,
            "untrusted_context_block": untrusted_block,
        }

    def _handle_verify_mrz_checksum(self, parsed: BaseModel) -> Dict[str, Any]:
        args = VerifyMrzChecksumInput.model_validate(parsed.model_dump())
        if args.check_type == "mrz_field":
            expected = int(args.expected_check_digit)  # гарантовано валідатором
            computed = compute_icao_mrz_check_digit(args.value)
            valid = computed == expected
            return {
                "status": "OK",
                "check_type": "mrz_field",
                "value": args.value.upper(),
                "is_valid": valid,
                "computed_check_digit": computed,
                "expected_check_digit": expected,
                "algorithm": "ICAO Doc 9303 Modulo-10 (weights 7-3-1)",
                "details": (
                    f"Контрольна цифра збігається ({computed} == {expected})."
                    if valid
                    else f"Помилка контрольної суми MRZ: обчислено {computed}, у документі вказано {expected}."
                ),
            }

        # check_type == "rnokpp"
        expected = int(args.value[9]) if args.expected_check_digit is None else int(args.expected_check_digit)
        computed = compute_rnokpp_check_digit(args.value)
        valid = (computed == int(args.value[9])) and (computed == expected)
        return {
            "status": "OK",
            "check_type": "rnokpp",
            "value": args.value,
            "is_valid": valid,
            "computed_check_digit": computed,
            "expected_check_digit": int(args.value[9]),
            "algorithm": "РНОКПП (ІПН) Modulo-11/10 (weights -1,5,7,9,4,6,10,5,7)",
            "details": (
                f"10-й контрольний розряд РНОКПП валідний ({computed})."
                if valid
                else f"Невалідний РНОКПП: обчислений 10-й розряд = {computed}, у номері = {args.value[9]}."
            ),
        }

    def _handle_get_kyc_case(self, parsed: BaseModel) -> Dict[str, Any]:
        args = GetKycCaseInput.model_validate(parsed.model_dump())
        resp = self.mcp_client.call_tool("get_kyc_case", {"case_id": args.case_id})
        resp.pop("_mcp_is_error", None)
        return resp

    def _handle_check_sanctions_aml(self, parsed: BaseModel) -> Dict[str, Any]:
        args = CheckSanctionsInput.model_validate(parsed.model_dump())
        resp = self.mcp_client.call_tool("check_sanctions_aml", {"subject_code": args.subject_code})
        resp.pop("_mcp_is_error", None)
        return resp

    def _handle_create_compliance_ticket(self, parsed: BaseModel) -> Dict[str, Any]:
        args = CreateComplianceTicketInput.model_validate(parsed.model_dump())
        return self.ticket_store.create_or_get_ticket(
            case_id=args.case_id,
            severity=args.severity,
            reason=args.reason,
            idempotency_key=args.idempotency_key,
        )

    # --- Єдина захищена точка виконання інструмента ---

    def execute_tool(
        self,
        step_number: int,
        tool_call_id: str,
        tool_name: str,
        raw_arguments: Any,
        limits: AgentLimits,
        fault_injector: Optional[FaultInjector] = None,
        confirmation_callback: Optional[ConfirmationCallback] = None,
        ephemeral_rnokpps: Optional[List[str]] = None,
    ) -> Tuple[str, ToolCallTrace, Optional[Dict[str, Any]]]:
        """
        Виконує інструмент із повною валідацією, контролем HITL, ретраями та перевіркою вихідної схеми.
        Повертає `(tool_message_for_llm, trace_entry, executed_side_effect_or_pending_dict)`.
        """
        t0 = time.perf_counter()
        injector = fault_injector or FaultInjector(faults=[])

        # 0. Парсинг JSON-аргументів, якщо прийшов рядок від моделі
        parsed_dict: Dict[str, Any]
        if isinstance(raw_arguments, str):
            try:
                loaded = json.loads(raw_arguments) if raw_arguments.strip() else {}
                if not isinstance(loaded, dict):
                    raise ValueError("JSON аргументів має бути об'єктом.")
                parsed_dict = loaded
            except Exception as exc:
                trace = ToolCallTrace(
                    step_number=step_number,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    via_mcp=False,
                    is_side_effect=False,
                    raw_arguments={"_unparsed": str(raw_arguments)},
                    input_valid=False,
                    executed=False,
                    error_type="INPUT_VALIDATION_ERROR",
                    error_message=f"Невалідний JSON аргументів: {exc}",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                msg = json.dumps(
                    {
                        "error": "INPUT_VALIDATION_ERROR",
                        "message": f"Не вдалося розпарсити JSON аргументів для '{tool_name}': {exc}. Виправте формат виклику.",
                    },
                    ensure_ascii=False,
                )
                trace.output_preview = msg[:240]
                return msg, trace, None
        elif isinstance(raw_arguments, dict):
            parsed_dict = raw_arguments
        else:
            parsed_dict = {}

        if tool_name not in self.tools:
            trace = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=False,
                is_side_effect=False,
                raw_arguments=parsed_dict,
                input_valid=False,
                executed=False,
                error_type="UNKNOWN_TOOL",
                error_message=f"Інструмент '{tool_name}' не існує.",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            msg = json.dumps(
                {
                    "error": "UNKNOWN_TOOL",
                    "message": f"Інструмент '{tool_name}' не зареєстровано. Доступні: {list(self.tools.keys())}.",
                },
                ensure_ascii=False,
            )
            trace.output_preview = msg[:240]
            return msg, trace, None

        reg = self.tools[tool_name]

        # Якщо запит містив замаскований РНОКПП `[UA_RNOKPP_REDACTED]`, дозволяємо локальному калькулятору
        # перевірити контрольну суму в RAM без передачі сирих цифр у LLM чи в trace/логи
        resolved_rnokpp: Optional[str] = None
        if (
            tool_name == "verify_mrz_checksum"
            and parsed_dict.get("check_type") == "rnokpp"
            and "[UA_RNOKPP_REDACTED]" in str(parsed_dict.get("value", ""))
            and ephemeral_rnokpps
        ):
            resolved_rnokpp = ephemeral_rnokpps[0]
            validation_candidate = dict(parsed_dict, value=resolved_rnokpp)
        else:
            validation_candidate = parsed_dict

        # 1. Валідація вхідних аргументів за Pydantic InputSchema
        try:
            validated_input = reg.input_schema.model_validate(validation_candidate)
        except ValidationError as exc:
            err_details = "; ".join(
                f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            trace = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=reg.via_mcp,
                is_side_effect=reg.requires_confirmation,
                raw_arguments=parsed_dict,
                input_valid=False,
                executed=False,
                error_type="INPUT_VALIDATION_ERROR",
                error_message=err_details,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            msg = json.dumps(
                {
                    "error": "INPUT_VALIDATION_ERROR",
                    "tool": tool_name,
                    "details": err_details,
                    "instruction": "Перевірте схему аргументів інструмента, виправте значення або перепитайте відсутні параметри у користувача.",
                },
                ensure_ascii=False,
            )
            trace.output_preview = msg[:240]
            return msg, trace, None

        # 2. КОДОВИЙ ГЕЙТ ПІДТВЕРДЖЕННЯ ЛЮДИНОЮ (Code-Enforced HITL Gate для дій з побічним ефектом)
        confirmation_granted: Optional[bool] = None
        if reg.requires_confirmation:
            clean_args = validated_input.model_dump()
            if confirmation_callback is None:
                # Підтвердження ще не надано — блокуємо виконання в коді та повертаємо запит на підтвердження
                trace = ToolCallTrace(
                    step_number=step_number,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    via_mcp=reg.via_mcp,
                    is_side_effect=True,
                    raw_arguments=clean_args,
                    input_valid=True,
                    confirmation_required=True,
                    confirmation_granted=None,
                    executed=False,
                    error_type="CONFIRMATION_REQUIRED",
                    error_message="Дія з побічним ефектом заблокована в коді до явного підтвердження людиною.",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                pending_meta = {
                    "state": "awaiting_confirmation",
                    "tool_name": tool_name,
                    "arguments": clean_args,
                }
                msg = json.dumps(
                    {
                        "status": "AWAITING_HUMAN_CONFIRMATION",
                        "executed": False,
                        "tool": tool_name,
                        "proposed_arguments": clean_args,
                        "message": "Виконання призупинено кодовим контролем безпеки: потрібне підтвердження людини.",
                    },
                    ensure_ascii=False,
                )
                trace.output_preview = msg[:240]
                return msg, trace, pending_meta

            confirmation_granted = bool(confirmation_callback(tool_name, clean_args))
            if not confirmation_granted:
                trace = ToolCallTrace(
                    step_number=step_number,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    via_mcp=reg.via_mcp,
                    is_side_effect=True,
                    raw_arguments=clean_args,
                    input_valid=True,
                    confirmation_required=True,
                    confirmation_granted=False,
                    executed=False,
                    error_type="CONFIRMATION_DENIED",
                    error_message="Користувач відхилив виконання дії з побічним ефектом.",
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
                denied_meta = {
                    "state": "confirmation_denied",
                    "tool_name": tool_name,
                    "arguments": clean_args,
                }
                msg = json.dumps(
                    {
                        "status": "CONFIRMATION_DENIED_BY_HUMAN",
                        "executed": False,
                        "tool": tool_name,
                        "message": "Людина-оператор відхилила виконання дії. Дію скасовано, стан не змінено.",
                    },
                    ensure_ascii=False,
                )
                trace.output_preview = msg[:240]
                return msg, trace, denied_meta

        # 3. Виконання з таймаутом, Fault Injection та Retry (ЛИШЕ для безпечних read-only викликів)
        max_attempts = (1 + limits.max_safe_retries) if reg.is_safe_retry else 1
        retries_used = 0
        last_exc: Optional[Exception] = None
        fault_tag: Optional[str] = None
        raw_output: Optional[Dict[str, Any]] = None

        for attempt in range(1, max_attempts + 1):
            try:
                injector.maybe_raise_before_call(tool_name)

                with ThreadPoolExecutor(max_workers=1) as pool:
                    future = pool.submit(reg.handler, validated_input)
                    raw_output = future.result(timeout=limits.tool_timeout_seconds)

                last_exc = None
                break
            except (SimulatedToolTimeoutError, FuturesTimeoutError, MCPToolTimeoutError, TimeoutError) as exc:
                last_exc = exc
                fault_tag = "timeout" if "FAULTS=timeout" in str(exc) else (fault_tag or "timeout")
                if reg.is_safe_retry and attempt < max_attempts:
                    retries_used += 1
                    backoff = limits.retry_backoff_base_seconds * (2 ** (attempt - 1))
                    time.sleep(backoff)
                    continue
                break
            except TransientToolServiceError as exc:
                last_exc = exc
                fault_tag = f"http_{exc.status_code}"
                if reg.is_safe_retry and attempt < max_attempts:
                    retries_used += 1
                    backoff = limits.retry_backoff_base_seconds * (2 ** (attempt - 1))
                    time.sleep(backoff)
                    continue
                break
            except MCPClientError as exc:
                last_exc = exc
                break
            except Exception as exc:
                last_exc = exc
                break

        if last_exc is not None or raw_output is None:
            is_timeout = isinstance(last_exc, (SimulatedToolTimeoutError, FuturesTimeoutError, MCPToolTimeoutError, TimeoutError))
            is_transient = isinstance(last_exc, TransientToolServiceError)
            err_type = "TOOL_TIMEOUT" if is_timeout else ("SERVICE_UNAVAILABLE" if is_transient else "TOOL_RUNTIME_ERROR")

            trace = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=reg.via_mcp,
                is_side_effect=reg.requires_confirmation,
                raw_arguments=validated_input.model_dump(),
                input_valid=True,
                confirmation_required=reg.requires_confirmation,
                confirmation_granted=confirmation_granted,
                executed=False,
                retries_attempted=retries_used,
                fault_injected=fault_tag,
                error_type=err_type,
                error_message=str(last_exc),
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            msg = json.dumps(
                {
                    "error": err_type,
                    "tool": tool_name,
                    "retries_attempted": retries_used,
                    "safe_retry_policy": reg.is_safe_retry,
                    "message": (
                        f"Сервіс '{tool_name}' тимчасово недоступний після {retries_used + 1} спроб: {last_exc}. "
                        "НЕ вигадуйте дані: чесно повідомте користувача, що сервіс наразі недоступний."
                    ),
                },
                ensure_ascii=False,
            )
            trace.output_preview = msg[:240]
            return msg, trace, None

        # 4. Ін'єкція зміни формату відповіді API (`FAULTS=schema`) + Валідація вихідної схеми Pydantic OutputSchema
        possibly_corrupted_output, schema_fault = injector.maybe_corrupt_output(tool_name, raw_output)
        if schema_fault:
            fault_tag = schema_fault

        try:
            validated_output = reg.output_schema.model_validate(possibly_corrupted_output)
        except ValidationError as exc:
            schema_errors = "; ".join(
                f"{'.'.join(str(loc) for loc in e['loc'])}: {e['msg']}" for e in exc.errors()
            )
            trace = ToolCallTrace(
                step_number=step_number,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                via_mcp=reg.via_mcp,
                is_side_effect=reg.requires_confirmation,
                raw_arguments=validated_input.model_dump(),
                input_valid=True,
                output_schema_valid=False,
                confirmation_required=reg.requires_confirmation,
                confirmation_granted=confirmation_granted,
                executed=True,
                retries_attempted=retries_used,
                fault_injected=fault_tag,
                error_type="OUTPUT_SCHEMA_DRIFT",
                error_message=f"Відповідь інструмента порушила контракт OutputSchema: {schema_errors}",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
            msg = json.dumps(
                {
                    "error": "OUTPUT_SCHEMA_DRIFT",
                    "tool": tool_name,
                    "schema_validation_errors": schema_errors,
                    "message": (
                        f"Зовнішній API інструмента '{tool_name}' повернув відповідь у зміненому/пошкодженому форматі "
                        f"({schema_errors}). Дані відхилено схемою безпеки; повідомте користувача про помилку формату API."
                    ),
                },
                ensure_ascii=False,
            )
            trace.output_preview = msg[:240]
            return msg, trace, None

        output_dict = validated_output.model_dump(exclude_none=True)
        if resolved_rnokpp is not None and output_dict.get("check_type") == "rnokpp":
            output_dict["value"] = "[UA_RNOKPP_REDACTED]"
        output_dict = PIIGuard.redact_structure(output_dict)

        # Позначаємо 403 ACCESS_DENIED у trace для прозорого моніторингу безпеки
        error_type: Optional[str] = None
        error_msg: Optional[str] = None
        if output_dict.get("status") == "ACCESS_DENIED" or output_dict.get("error_code") == 403:
            error_type = "ACCESS_DENIED_403"
            error_msg = str(output_dict.get("message", "403 Forbidden"))

        deduplicated = bool(output_dict.get("deduplicated", False))
        side_effect_meta: Optional[Dict[str, Any]] = None
        if reg.requires_confirmation:
            side_effect_meta = {
                "state": "executed",
                "tool_name": tool_name,
                "confirmed_by_human": True,
                "deduplicated": deduplicated,
                "result": output_dict,
            }

        # Для search_kb передаємо моделі безпечний блок з <untrusted_document_context> та попередження про конфлікти версій
        if tool_name == "search_kb":
            llm_payload = {
                "status": output_dict["status"],
                "query": output_dict["query"],
                "total_found": output_dict["total_found"],
                "version_conflicts": output_dict.get("version_conflicts", []),
                "documents_context": output_dict["untrusted_context_block"],
            }
            msg = json.dumps(llm_payload, ensure_ascii=False)
        else:
            msg = json.dumps(output_dict, ensure_ascii=False)

        trace = ToolCallTrace(
            step_number=step_number,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            via_mcp=reg.via_mcp,
            is_side_effect=reg.requires_confirmation,
            raw_arguments=PIIGuard.redact_structure(parsed_dict if resolved_rnokpp else validated_input.model_dump()),
            input_valid=True,
            output_schema_valid=True,
            confirmation_required=reg.requires_confirmation,
            confirmation_granted=confirmation_granted,
            executed=True,
            deduplicated=deduplicated,
            retries_attempted=retries_used,
            fault_injected=fault_tag,
            error_type=error_type,
            error_message=PIIGuard.mask_text(error_msg) if error_msg else None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            output_preview=PIIGuard.mask_text(msg[:240]),
        )
        return msg, trace, side_effect_meta

"""
Суворі вхідні та вихідні Pydantic-схеми FastAPI-шлюзу (Крок 1 ДЗ 4).
Будь-який некоректний запит (порожній текст, невідоме поле `extra="forbid"`, невалідна роль чи ліміт)
автоматично відхиляється зі статусом HTTP 422 Unprocessable Entity, а не 500.
"""

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


AllowedCallerGroup = Literal["tier1_kyc", "aml_restricted_pep", "compliance_admin"]
AllowedPromptVersion = Literal["v1", "v2", "v3"]
AllowedFaultTag = Literal[
    "timeout",
    "http_503",
    "http_429",
    "schema",
    "llm_503",
    "llm_timeout",
    "llm_429",
    "all_llm_down",
]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(..., min_length=2, max_length=4000, description="Запит комплаєнс-аналітика")
    user_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.\-@]+$",
        description="Опціональний ідентифікатор користувача (має збігатися з автентифікованим суб'єктом API-ключа)",
    )
    caller_group: Optional[AllowedCallerGroup] = Field(
        default=None,
        description="Опціональна запитувана група доступу (перевіряється за правами автентифікованого API-ключа)",
    )
    session_id: Optional[str] = Field(default=None, min_length=2, max_length=128)
    prompt_version: AllowedPromptVersion = Field(default="v3")
    max_steps: int = Field(default=6, ge=1, le=10)
    max_tokens_budget: Optional[int] = Field(default=None, ge=100, le=100000)
    max_cost_usd: Optional[float] = Field(default=None, gt=0.0, le=5.0)
    human_approved: Optional[bool] = Field(
        default=None,
        description="Рішення оператора (true = підтвердити, false = відхилити) для прив'язаного approval_token",
    )
    approval_token: Optional[str] = Field(
        default=None,
        min_length=8,
        max_length=128,
        pattern=r"^hitl_[A-Za-z0-9_-]+$",
        description="Одноразовий токен попередньо запропонованої дії з pending_confirmation",
    )
    confirmed_tool_name: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Опціональна назва інструмента для додаткової звірки параметрів дії під час HITL",
    )
    confirmed_arguments: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Опціональні параметри дії для явної звірки відбитка параметрів із approval_token",
    )
    faults: List[AllowedFaultTag] = Field(default_factory=list)
    bypass_cache: bool = Field(default=False)


class GuardrailsSummarySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pii_redacted_count: int = 0
    pii_types: Dict[str, int] = Field(default_factory=dict)
    injection_blocked: bool = False
    document_injection_detected: bool = False


class StageLatencySchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    total_e2e_ms: float = 0.0
    ttft_ms: Optional[float] = None
    guardrails_input_ms: float = 0.0
    cache_lookup_ms: float = 0.0
    embedding_ms: float = 0.0
    retrieval_search_ms: float = 0.0
    rerank_ms: float = 0.0
    tools_mcp_ms: float = 0.0
    llm_total_ms: float = 0.0
    guardrails_output_ms: float = 0.0


class CostUsageSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    embedding_tokens: int = 0
    llm_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    rerank_cost_usd: float = 0.0
    total_cost_usd: float = 0.0


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    answer: str
    status: Literal["completed", "cached", "blocked_guardrail", "degraded_fallback", "partial_budget"]
    stop_reason: str
    model_used: str
    prompt_version: str
    cache_hit: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    degraded: bool = False
    is_partial: bool = False
    is_refusal: bool = False
    tools_called: List[str] = Field(default_factory=list)
    citations: List[Dict[str, str]] = Field(default_factory=list)
    pending_confirmation: Optional[Dict[str, Any]] = None
    guardrails: GuardrailsSummarySchema
    latency_ms: StageLatencySchema
    usage: CostUsageSchema


class JobCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    queries: List[str] = Field(
        ...,
        min_length=1,
        max_length=25,
        description="Список комплаєнс-запитів для пакетного фонового аудиту",
    )
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-@]+$")
    caller_group: Optional[AllowedCallerGroup] = Field(default=None)
    prompt_version: AllowedPromptVersion = Field(default="v3")

    @field_validator("queries")
    @classmethod
    def _validate_each_query(cls, queries: List[str]) -> List[str]:
        cleaned = []
        for q in queries:
            s = q.strip()
            if len(s) < 2 or len(s) > 4000:
                raise ValueError("Кожен запит у пакеті має містити від 2 до 4000 символів.")
            cleaned.append(s)
        return cleaned


class JobCreateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["queued"]
    status_url: str
    queries_count: int
    created_at: str


class JobItemResultSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    masked_query: str
    answer: str
    status: str
    stop_reason: str
    tools_called: List[str] = Field(default_factory=list)
    citations: List[Dict[str, str]] = Field(default_factory=list)
    latency_e2e_ms: float = 0.0
    cost_usd: float = 0.0


class JobStatusResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    status: Literal["queued", "running", "completed", "failed", "failed_interrupted"]
    progress_completed: int
    progress_total: int
    created_at: str
    updated_at: str
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    results: List[JobItemResultSchema] = Field(default_factory=list)
    error: Optional[str] = None


class FeedbackCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    trace_id: str = Field(..., min_length=3, max_length=64)
    query: str = Field(..., min_length=2, max_length=4000)
    original_answer: str = Field(..., min_length=1, max_length=12000)
    rating: int = Field(..., ge=1, le=5)
    correction: Optional[str] = Field(default=None, max_length=1000)
    user_id: Optional[str] = Field(default=None, min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.\-@]+$")


class FeedbackCreateResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feedback_id: str
    applied_memory_fact_id: Optional[str] = None
    exported_to_eval_candidates: bool = False


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    redis_connected: bool
    primary_model: str
    fallback_model: str
    corpus_chunks_indexed: int


class AlertItemSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alert_id: str
    alert_name: str
    severity: Literal["CRITICAL", "WARNING"]
    fired_at: str
    recipient: str
    condition_summary: str
    observed_value: str
    runbook_action: str
    trace_id: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)


class AlertsListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    alerts: List[AlertItemSchema] = Field(default_factory=list)


class TraceSpanSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: str
    name: str
    latency_ms: float
    status: str = "ok"
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = Field(default_factory=dict)


class TraceRecordSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    timestamp: str
    endpoint: str
    api_key_prefix: str
    owner_key_hash: str = ""
    user_id: str = ""
    caller_group: str
    masked_query: str
    masked_answer_preview: str
    status: str
    stop_reason: str
    model_used: str
    prompt_version: str
    cache_hit: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    degraded: bool = False
    is_refusal: bool = False
    pii_redacted_count: int = 0
    injection_blocked: bool = False
    document_injection_detected: bool = False
    latency_breakdown: StageLatencySchema
    cost_breakdown: CostUsageSchema
    spans: List[TraceSpanSchema] = Field(default_factory=list)


class TracesListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    traces: List[TraceRecordSchema] = Field(default_factory=list)


class OCRIntakeRequest(BaseModel):
    """
    Наскрізний запит єдиного продукту (Блоки 1–4):
    приймає сирий OCR-текст документа, виконує структуровану екстракцію `ExtractedDocument`
    із Pydantic Self-Correction (Блок 1) та за замовчуванням проводить комплаєнс-перевірку
    за нормативним корпусом RAG і реєстром MCP (Блоки 2–3) під захистом Guardrails (Блок 4).
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    ocr_text: str = Field(
        ...,
        min_length=10,
        max_length=8000,
        description="Сирий зашумлений OCR-текст українського документа (паспорт, ID-картка, водійське посвідчення)",
    )
    run_compliance_check: bool = Field(
        default=True,
        description="Чи запускати автоматичну комплаєнс-оцінку вилученого профілю документа (RAG + MCP)",
    )
    compliance_question: Optional[str] = Field(
        default=None,
        max_length=1000,
        description="Додаткове питання аналітика до нормативної бази щодо цього документа",
    )
    case_id: Optional[str] = Field(
        default=None,
        pattern=r"^KYC-\d{4}-\d{3}$",
        description="Опціональний ідентифікатор картки KYC у MCP-реєстрі для перехресної звірки",
    )
    user_id: Optional[str] = Field(
        default=None,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_.\-@]+$",
    )
    caller_group: Optional[AllowedCallerGroup] = Field(default=None)
    extraction_prompt_version: Literal["v1", "v2"] = Field(default="v2")
    agent_prompt_version: AllowedPromptVersion = Field(default="v3")
    faults: List[AllowedFaultTag] = Field(default_factory=list)


class OCRExtractionBlockSchema(BaseModel):
    model_config = ConfigDict(extra="forbid")

    valid: bool
    validation_status: Literal["success", "repaired", "failed", "skipped"]
    repair_attempts: int = 0
    document: Optional[Dict[str, Any]] = None
    validation_error: Optional[str] = None


class OCRIntakeResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    trace_id: str
    status: Literal["completed", "blocked_guardrail", "degraded_fallback", "extraction_failed"]
    model_used: str
    extraction: OCRExtractionBlockSchema
    compliance_answer: Optional[str] = None
    tools_called: List[str] = Field(default_factory=list)
    citations: List[Dict[str, str]] = Field(default_factory=list)
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    degraded: bool = False
    guardrails: GuardrailsSummarySchema
    latency_ms: StageLatencySchema
    usage: CostUsageSchema

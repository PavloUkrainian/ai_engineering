"""
FastAPI Production Gateway для DocAI / KYC Compliance Agent (Кейс 4: Hardened Production System).

Забезпечує:
- `lifespan`-ініціалізацію єдиного `AsyncOpenAI` клієнта (основного та резервного), `redis.asyncio`,
  індексу Qdrant/BM25, пулу `AsyncMCPStdioClient` та фонового воркера черги задач;
- JSON-ендпоінт `POST /query` та SSE-стрімінг `POST /query/stream` із реальним `TTFT`;
- Суворі Pydantic-схеми (невалідний запит отримує `422`, а не `500`);
- Атомарний Rate Limiting (`INCR` + `EXPIRE` в одній транзакції Redis -> `429` з `Retry-After`)
  та добовий бюджет на API-ключ у токенах і USD;
- Версіонований кеш у Redis із правилами некешованих комплаєнс-запитів;
- Фонові пакетні задачі `POST /jobs` (`202 Accepted`) + `GET /jobs/{job_id}`;
- Трейсинг, метрики Four Golden Signals (`GET /metrics`) та дієві алерти (`GET /alerts`);
- Підтримку `app.dependency_overrides` для 100% офлайн-тестів у CI без звернення до мережі.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import re
import time
import uuid
from typing import Any, AsyncGenerator, Dict, FrozenSet, Literal, Optional, Set, get_args

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, StreamingResponse
from openai import AsyncOpenAI
import redis.asyncio as aioredis

from src.agent.faults import FaultInjector
from src.agent.schemas import AgentLimits
from src.api.async_runtime import (
    AsyncComplianceOrchestrator,
    AsyncFailoverLLMService,
    AsyncHybridRetriever,
    AsyncMCPStdioClient,
    HitlApprovalBindingError,
    SessionOwnershipError,
)
from src.api.demo_ui import DEMO_CONSOLE_HTML
from src.api.jobs import RedisJobManager
from src.api.redis_layer import (
    RedisHITLApprovalStore,
    RedisRateLimiterAndBudget,
    RedisResponseCache,
    compute_hitl_action_fingerprint,
    hash_api_key,
    normalize_query_for_cache,
)
from src.api.schemas import (
    AlertItemSchema,
    AlertsListResponse,
    AllowedCallerGroup,
    CostUsageSchema,
    FeedbackCreateRequest,
    FeedbackCreateResponse,
    GuardrailsSummarySchema,
    HealthResponse,
    JobCreateRequest,
    JobCreateResponse,
    JobItemResultSchema,
    JobStatusResponse,
    OCRExtractionBlockSchema,
    OCRIntakeRequest,
    OCRIntakeResponse,
    QueryRequest,
    QueryResponse,
    StageLatencySchema,
    TraceRecordSchema,
    TracesListResponse,
)
from src.config import settings
from src.guardrails.injection import OutputGuard, PromptInjectionGuard
from src.guardrails.pii import PIIGuard, install_global_log_pii_filter
from src.observability.alerts import AlertManager
from src.observability.metrics import MetricsCollector
from src.observability.tracing import (
    CostBreakdown,
    ProductionTrace,
    StageLatencyBreakdown,
    TraceStageSpan,
    TraceStore,
    utc_now_iso,
)

install_global_log_pii_filter()
logger = logging.getLogger(__name__)

_VALID_CALLER_GROUPS: Set[str] = set(get_args(AllowedCallerGroup))

_BUILTIN_KEY_PROFILES: Dict[str, tuple[str, AllowedCallerGroup, FrozenSet[AllowedCallerGroup]]] = {
    "kyc-dev-key-001": ("analyst_dev", "tier1_kyc", frozenset({"tier1_kyc"})),
    "kyc-analyst-key-002": ("analyst_l1", "tier1_kyc", frozenset({"tier1_kyc"})),
    "kyc-loadtest-key-003": ("analyst_load", "tier1_kyc", frozenset({"tier1_kyc"})),
    "kyc-aml-key-004": (
        "aml_officer_l2",
        "aml_restricted_pep",
        frozenset({"tier1_kyc", "aml_restricted_pep"}),
    ),
    "kyc-admin-key-005": (
        "admin_mlro",
        "compliance_admin",
        frozenset({"tier1_kyc", "aml_restricted_pep", "compliance_admin"}),
    ),
}


@dataclass(frozen=True)
class AuthenticatedPrincipal:
    """Серверна ідентичність автентифікованого API-ключа з прив'язаним user_id та дозволеними RBAC-групами."""

    api_key: str
    key_hash: str
    key_prefix: str
    user_id: str
    default_group: AllowedCallerGroup
    allowed_groups: FrozenSet[AllowedCallerGroup]

    @property
    def scoped_user_id(self) -> str:
        return f"{self.key_hash}:{self.user_id}"

    @property
    def is_admin(self) -> bool:
        return "compliance_admin" in self.allowed_groups


def _expand_role_groups(role_spec: str) -> tuple[AllowedCallerGroup, FrozenSet[AllowedCallerGroup]]:
    parts = [p.strip() for p in role_spec.split("|") if p.strip() in _VALID_CALLER_GROUPS]
    if not parts:
        return "tier1_kyc", frozenset({"tier1_kyc"})
    primary: AllowedCallerGroup = parts[0]  # type: ignore[assignment]
    if len(parts) == 1:
        if primary == "compliance_admin":
            return primary, frozenset({"tier1_kyc", "aml_restricted_pep", "compliance_admin"})
        if primary == "aml_restricted_pep":
            return primary, frozenset({"tier1_kyc", "aml_restricted_pep"})
        return primary, frozenset({"tier1_kyc"})
    return primary, frozenset(parts)  # type: ignore[arg-type]


def _parse_api_key_principals() -> Dict[str, AuthenticatedPrincipal]:
    """
    Парсить `API_KEYS` у мапу `api_key -> AuthenticatedPrincipal`.
    Підтримує як прості ключі (`key1,key2`, які отримують мінімальні права `tier1_kyc` та власний ізольований `user_id`),
    так і структуровані серверні політики `key:role_or_groups[:user_id]`
    (напр., `kyc-aml-key-004:aml_restricted_pep:aml_officer_l2`).
    """
    default_raw = (
        "kyc-dev-key-001,kyc-analyst-key-002,kyc-loadtest-key-003,"
        "kyc-aml-key-004:aml_restricted_pep:aml_officer_l2,"
        "kyc-admin-key-005:compliance_admin:admin_mlro"
    )
    raw = os.getenv("API_KEYS", default_raw)
    principals: Dict[str, AuthenticatedPrincipal] = {}

    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        segments = [s.strip() for s in item.split(":")]
        raw_key = segments[0]
        if not raw_key:
            continue
        k_hash = hash_api_key(raw_key)
        k_pref = raw_key[:6]

        if len(segments) >= 2 and segments[1]:
            def_grp, allowed = _expand_role_groups(segments[1])
            uid = segments[2] if (len(segments) >= 3 and segments[2]) else f"user_{k_hash[:8]}"
        elif raw_key in _BUILTIN_KEY_PROFILES:
            uid, def_grp, allowed = _BUILTIN_KEY_PROFILES[raw_key]
        else:
            uid = f"user_{k_hash[:8]}"
            def_grp = "tier1_kyc"
            allowed = frozenset({"tier1_kyc"})

        principals[raw_key] = AuthenticatedPrincipal(
            api_key=raw_key,
            key_hash=k_hash,
            key_prefix=k_pref,
            user_id=uid,
            default_group=def_grp,
            allowed_groups=allowed,
        )

    if not principals:
        k_hash = hash_api_key("kyc-dev-key-001")
        principals["kyc-dev-key-001"] = AuthenticatedPrincipal(
            api_key="kyc-dev-key-001",
            key_hash=k_hash,
            key_prefix="kyc-de",
            user_id="analyst_dev",
            default_group="tier1_kyc",
            allowed_groups=frozenset({"tier1_kyc"}),
        )
    return principals


async def _create_redis_connection() -> Any:
    """Підключається до Redis за `REDIS_URL`; якщо увімкнено `REDIS_USE_FAKEREDIS=true` (локальний dev без Docker), бере FakeRedis."""
    use_fake = os.getenv("REDIS_USE_FAKEREDIS", "false").lower() in ("true", "1", "yes")
    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    if use_fake:
        import fakeredis.aioredis

        return fakeredis.aioredis.FakeRedis(decode_responses=True)

    client = aioredis.from_url(redis_url, decode_responses=True, socket_connect_timeout=2.0)
    try:
        await client.ping()
        return client
    except Exception as exc:
        allow_fallback = os.getenv("REDIS_FALLBACK_TO_MEMORY", "true").lower() in ("true", "1", "yes")
        if allow_fallback:
            await client.aclose()
            logger.warning("Redis за адресою %s недоступний (%s) — перехід на вбудований FakeRedis.", redis_url, exc)
            import fakeredis.aioredis

            return fakeredis.aioredis.FakeRedis(decode_responses=True)
        raise


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Створює ВСІ асинхронні клієнти (`AsyncOpenAI`, `redis.asyncio`, `AsyncHybridRetriever`, `AsyncMCPStdioClient`)
    рівно ОДИН раз на старті сервісу та коректно закриває їх при зупинці.
    """
    install_global_log_pii_filter()

    api_key = os.getenv("OPENAI_API_KEY", settings.openai_api_key)
    use_mock = os.getenv("USE_MOCK_FALLBACK", "false").lower() in ("true", "1", "yes") or not api_key or api_key in (
        "your_api_key_here",
        "dummy",
        "dummy_key",
    )

    primary_model = os.getenv("PROVIDER_MODEL", settings.provider_model)
    primary_base_url = os.getenv("OPENAI_BASE_URL", settings.openai_base_url)
    primary_timeout = float(os.getenv("REQUEST_TIMEOUT_SECONDS", str(settings.request_timeout_seconds)))

    fallback_model = os.getenv("FALLBACK_MODEL", "gpt-4o-mini")
    fallback_base_url = os.getenv("FALLBACK_BASE_URL", primary_base_url)
    fallback_api_key = os.getenv("FALLBACK_API_KEY", api_key)

    primary_async_openai: Optional[AsyncOpenAI] = None
    fallback_async_openai: Optional[AsyncOpenAI] = None

    if not use_mock:
        primary_async_openai = AsyncOpenAI(
            api_key=api_key,
            base_url=primary_base_url,
            timeout=primary_timeout,
            max_retries=1,
        )
        if fallback_api_key and fallback_api_key not in ("your_api_key_here", "dummy", "dummy_key"):
            fallback_async_openai = AsyncOpenAI(
                api_key=fallback_api_key,
                base_url=fallback_base_url,
                timeout=primary_timeout,
                max_retries=1,
            )

    redis_client = await _create_redis_connection()
    metrics = MetricsCollector()
    trace_store = TraceStore()
    alerts = AlertManager()

    retriever = AsyncHybridRetriever.build_from_disk(
        async_openai=primary_async_openai,
        force_mock_embeddings=use_mock,
    )
    llm_service = AsyncFailoverLLMService(
        primary_client=primary_async_openai,
        primary_model=primary_model,
        fallback_client=fallback_async_openai,
        fallback_model=fallback_model,
        metrics=metrics,
        alerts=alerts,
        force_mock=use_mock,
    )

    mcp_pool: Dict[str, AsyncMCPStdioClient] = {}
    default_mcp = AsyncMCPStdioClient(caller_group="tier1_kyc")
    await default_mcp.connect()
    mcp_pool["tier1_kyc"] = default_mcp

    default_prompt_ver = os.getenv("DEFAULT_AGENT_PROMPT_VERSION", "v3")
    orchestrator = AsyncComplianceOrchestrator(
        retriever=retriever,
        llm_service=llm_service,
        mcp_pool=mcp_pool,
        default_prompt_version=default_prompt_ver,
    )

    cache_ttl = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    rate_limit_rpm = int(os.getenv("RATE_LIMIT_PER_MINUTE", "30"))
    rate_window_sec = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
    daily_tok_budget = int(os.getenv("DAILY_TOKEN_BUDGET_PER_KEY", "250000"))
    daily_usd_budget = float(os.getenv("DAILY_USD_BUDGET_PER_KEY", "0.50"))

    hitl_ttl = int(os.getenv("HITL_APPROVAL_TTL_SECONDS", "900"))
    response_cache = RedisResponseCache(redis_client=redis_client, ttl_seconds=cache_ttl)
    hitl_store = RedisHITLApprovalStore(redis_client=redis_client, ttl_seconds=hitl_ttl)
    rate_limiter = RedisRateLimiterAndBudget(
        redis_client=redis_client,
        max_requests_per_window=rate_limit_rpm,
        window_seconds=rate_window_sec,
        daily_token_budget=daily_tok_budget,
        daily_usd_budget=daily_usd_budget,
    )
    job_manager = RedisJobManager(
        redis_client=redis_client,
        orchestrator=orchestrator,
        rate_limiter=rate_limiter,
        metrics=metrics,
        trace_store=trace_store,
        alerts=alerts,
    )
    await job_manager.start_worker()

    app.state.primary_async_openai = primary_async_openai
    app.state.fallback_async_openai = fallback_async_openai
    app.state.redis = redis_client
    app.state.metrics = metrics
    app.state.trace_store = trace_store
    app.state.alerts = alerts
    app.state.retriever = retriever
    app.state.llm_service = llm_service
    app.state.mcp_pool = mcp_pool
    app.state.orchestrator = orchestrator
    app.state.response_cache = response_cache
    app.state.hitl_store = hitl_store
    app.state.rate_limiter = rate_limiter
    app.state.job_manager = job_manager

    try:
        yield
    finally:
        await job_manager.stop_worker()
        await asyncio.to_thread(alerts.wait_for_pending_webhooks, 2.0)
        for mcp_cli in mcp_pool.values():
            await mcp_cli.close()
        if primary_async_openai is not None:
            await primary_async_openai.close()
        if fallback_async_openai is not None:
            await fallback_async_openai.close()
        if hasattr(redis_client, "aclose"):
            await redis_client.aclose()


app = FastAPI(
    title="DocAI & KYC Compliance Unified Production Platform (Blocks 1–4)",
    description=(
        "Єдиний продакшн-продукт курсового проєкту AI Engineering: "
        "OCR Structured Extraction (Блок 1) + Normative Hybrid RAG із цитатами [chunk_id] (Блок 2) + "
        "Compliance Agent & Read-Only MCP (Блок 3) + Guardrails, Redis Cache/RateLimit/Jobs, Observability & Failover (Блок 4)."
    ),
    version="4.1.0",
    lifespan=lifespan,
)


# =====================================================================
# DEPENDENCY PROVIDERS (підтримують чисту підміну через dependency_overrides)
# =====================================================================

def get_metrics(request: Request) -> MetricsCollector:
    return request.app.state.metrics


def get_trace_store(request: Request) -> TraceStore:
    return request.app.state.trace_store


def get_alert_manager(request: Request) -> AlertManager:
    return request.app.state.alerts


def get_llm_service(request: Request) -> AsyncFailoverLLMService:
    return request.app.state.llm_service


def get_orchestrator(
    request: Request,
    llm_service: AsyncFailoverLLMService = Depends(get_llm_service),
) -> AsyncComplianceOrchestrator:
    orch: AsyncComplianceOrchestrator = request.app.state.orchestrator
    # Якщо в тестах підмінили `get_llm_service` через dependency_overrides — прокидаємо його в оркестратор!
    orch.llm_service = llm_service
    return orch


def get_response_cache(request: Request) -> RedisResponseCache:
    return request.app.state.response_cache


def get_hitl_store(request: Request) -> RedisHITLApprovalStore:
    return request.app.state.hitl_store


def get_rate_limiter(request: Request) -> RedisRateLimiterAndBudget:
    return request.app.state.rate_limiter


def get_job_manager(
    request: Request,
    orchestrator: AsyncComplianceOrchestrator = Depends(get_orchestrator),
    rate_limiter: RedisRateLimiterAndBudget = Depends(get_rate_limiter),
    metrics: MetricsCollector = Depends(get_metrics),
    trace_store: TraceStore = Depends(get_trace_store),
    alerts: AlertManager = Depends(get_alert_manager),
) -> RedisJobManager:
    jm: RedisJobManager = request.app.state.job_manager
    jm.orchestrator = orchestrator
    jm.rate_limiter = rate_limiter
    jm.metrics = metrics
    jm.trace_store = trace_store
    jm.alerts = alerts
    return jm


async def verify_api_principal(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    metrics: MetricsCollector = Depends(get_metrics),
) -> AuthenticatedPrincipal:
    principals = _parse_api_key_principals()
    if not x_api_key or x_api_key not in principals:
        metrics.record_http_status(request.url.path, status.HTTP_401_UNAUTHORIZED)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Невалідний або відсутній заголовок X-API-Key.",
        )
    return principals[x_api_key]


async def verify_api_key(
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
) -> str:
    return principal.api_key


async def enforce_rate_and_budget(
    request: Request,
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    rate_limiter: RedisRateLimiterAndBudget = Depends(get_rate_limiter),
    metrics: MetricsCollector = Depends(get_metrics),
) -> AuthenticatedPrincipal:
    decision = await rate_limiter.check_and_consume_request_slot(api_key=principal.api_key)
    if not decision.allowed:
        is_budget = "budget" in decision.reason
        metrics.record_client_throttle("daily_budget" if is_budget else "rate_limit")
        metrics.record_http_status(request.url.path, status.HTTP_429_TOO_MANY_REQUESTS)
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": decision.reason.upper(),
                "message": (
                    "Вичерпано добовий бюджет API-ключа (токени або USD)."
                    if is_budget
                    else f"Перевищено ліміт запитів ({decision.max_requests_per_window} запитів за вікно)."
                ),
                "retry_after_seconds": decision.retry_after_seconds,
                "daily_tokens_used": decision.daily_tokens_used,
                "daily_tokens_limit": decision.daily_tokens_limit,
                "daily_usd_used": decision.daily_usd_used,
                "daily_usd_limit": decision.daily_usd_limit,
            },
            headers={"Retry-After": str(decision.retry_after_seconds)},
        )
    return principal


def _authorize_caller_group(
    principal: AuthenticatedPrincipal,
    requested_group: Optional[AllowedCallerGroup],
    request: Request,
    metrics: MetricsCollector,
) -> AllowedCallerGroup:
    if requested_group is None:
        return principal.default_group
    if requested_group not in principal.allowed_groups:
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Доступ заборонено (403): автентифікований користувач '{principal.user_id}' "
                f"(дозволені групи: {sorted(principal.allowed_groups)}) не має прав на групу '{requested_group}'."
            ),
        )
    return requested_group


def _authorize_user_id(
    principal: AuthenticatedPrincipal,
    requested_user_id: Optional[str],
    request: Request,
    metrics: MetricsCollector,
) -> str:
    if requested_user_id is None:
        return principal.user_id
    if requested_user_id != principal.user_id:
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                f"Доступ заборонено (403): user_id '{requested_user_id}' не належить "
                f"автентифікованому користувачу API-ключа ('{principal.user_id}')."
            ),
        )
    return principal.user_id


def _build_agent_limits(payload: QueryRequest) -> AgentLimits:
    kwargs: Dict[str, Any] = {"max_steps": payload.max_steps}
    if payload.max_tokens_budget is not None:
        kwargs["max_tokens_budget"] = payload.max_tokens_budget
    if payload.max_cost_usd is not None:
        kwargs["max_cost_usd"] = payload.max_cost_usd
    return AgentLimits(**kwargs)


async def _resolve_hitl_approval(
    payload: QueryRequest,
    principal: AuthenticatedPrincipal,
    effective_group: AllowedCallerGroup,
    masked_query: str,
    hitl_store: RedisHITLApprovalStore,
    request: Request,
    metrics: MetricsCollector,
) -> Optional[Dict[str, Any]]:
    has_hitl_fields = (
        payload.human_approved is not None
        or payload.confirmed_tool_name is not None
        or payload.confirmed_arguments is not None
    )
    if payload.approval_token is None:
        if has_hitl_fields:
            metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=(
                    "Доступ заборонено (403): HITL-підтвердження не може передаватися без прив'язаного "
                    "approval_token конкретної попередньо запропонованої дії."
                ),
            )
        return None

    pending = await hitl_store.get_pending(payload.approval_token)
    if pending is None:
        if await hitl_store.was_consumed(payload.approval_token):
            metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Одноразовий approval_token вже був використаний (повторне виконання заблоковано).",
            )
        metrics.record_http_status(request.url.path, status.HTTP_404_NOT_FOUND)
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Токен підтвердження approval_token не знайдено або термін його дії минув.",
        )

    if (
        pending.get("owner_key_hash") != principal.key_hash
        or pending.get("scoped_user_id") != principal.scoped_user_id
    ):
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Доступ заборонено (403): approval_token належить іншому автентифікованому користувачу.",
        )

    if pending.get("caller_group") != effective_group:
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Доступ заборонено (403): група доступу запиту не збігається з групою запропонованої дії.",
        )

    if normalize_query_for_cache(masked_query) != pending.get("normalized_query"):
        metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Невідповідність дії HITL (409): текст запиту було змінено відносно "
                "попередньо запропонованої дії у approval_token."
            ),
        )

    if payload.confirmed_tool_name is not None and payload.confirmed_tool_name != pending.get("tool_name"):
        metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Невідповідність дії HITL (409): назва інструмента не збігається із запропонованою.",
        )

    if payload.confirmed_arguments is not None:
        incoming_fp = compute_hitl_action_fingerprint(pending["tool_name"], payload.confirmed_arguments)
        if incoming_fp != pending.get("action_fingerprint"):
            metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    "Невідповідність параметрів HITL (409): передані аргументи не збігаються з "
                    "попередньо запропонованими параметрами у approval_token."
                ),
            )

    consumed = await hitl_store.consume_pending(payload.approval_token)
    if consumed is None:
        metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Одноразовий approval_token вже був використаний паралельним запитом.",
        )

    decision = True if payload.human_approved is None else bool(payload.human_approved)
    return {**consumed, "decision": decision}


def _merge_faults(req_faults: list[str]) -> FaultInjector:
    env_raw = os.getenv("FAULTS", "")
    env_list = [f.strip() for f in env_raw.split(",") if f.strip()]
    return FaultInjector(faults=list(dict.fromkeys([*env_list, *req_faults])))


# =====================================================================
# ЕНДПОІНТИ API
# =====================================================================

@app.get("/", response_class=HTMLResponse, include_in_schema=False)
@app.get("/demo", response_class=HTMLResponse, tags=["Demo Console"])
async def live_demo_console() -> HTMLResponse:
    """Інтерактивна веб-консоль демонстрації єдиного продукту (Блоки 1–4) для живого пітчу та перевірки."""
    return HTMLResponse(content=DEMO_CONSOLE_HTML)


@app.get("/slides", response_class=HTMLResponse, tags=["Demo Console"])
async def presentation_slides() -> HTMLResponse:
    """Інтерактивні слайди презентації курсового проєкту (доступні на http://localhost:8000/slides)."""
    slides_path = Path("docs/slides.html")
    if not slides_path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Файл презентації docs/slides.html не знайдено.")
    return HTMLResponse(content=slides_path.read_text(encoding="utf-8"))


@app.get("/demo_screenshots/{filename}", include_in_schema=False)
async def serve_demo_screenshot(filename: str) -> FileResponse:
    """Роздача резервних скриншотів демо для вбудованих слайдів /slides."""
    safe_name = Path(filename).name
    img_path = Path("docs/demo_screenshots") / safe_name
    if not img_path.is_file() or img_path.suffix.lower() != ".png":
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Скриншот не знайдено.")
    return FileResponse(path=img_path, media_type="image/png")


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(request: Request) -> HealthResponse:
    redis_ok = False
    try:
        redis_ok = bool(await request.app.state.redis.ping())
    except Exception:
        redis_ok = False

    retriever: AsyncHybridRetriever = request.app.state.retriever
    llm_svc: AsyncFailoverLLMService = request.app.state.llm_service
    chunks_cnt = len(retriever.bm25_engine.chunks) if retriever and retriever.bm25_engine else 0
    return HealthResponse(
        status="ok" if redis_ok else "degraded",
        redis_connected=redis_ok,
        primary_model=llm_svc.primary_model,
        fallback_model=llm_svc.fallback_model,
        corpus_chunks_indexed=chunks_cnt,
    )


@app.post("/query", response_model=QueryResponse, tags=["Compliance Agent"])
@app.post("/v1/query", response_model=QueryResponse, include_in_schema=False)
async def query_agent_json(
    payload: QueryRequest,
    request: Request,
    response: Response,
    principal: AuthenticatedPrincipal = Depends(enforce_rate_and_budget),
    orchestrator: AsyncComplianceOrchestrator = Depends(get_orchestrator),
    cache: RedisResponseCache = Depends(get_response_cache),
    hitl_store: RedisHITLApprovalStore = Depends(get_hitl_store),
    rate_limiter: RedisRateLimiterAndBudget = Depends(get_rate_limiter),
    metrics: MetricsCollector = Depends(get_metrics),
    trace_store: TraceStore = Depends(get_trace_store),
    alerts: AlertManager = Depends(get_alert_manager),
) -> QueryResponse:
    """Синхронна за контрактом HTTP JSON відповідь над повністю асинхронним агентом (`async def`)."""
    t0 = time.perf_counter()
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    response.headers["X-Trace-Id"] = trace_id
    metrics.inc_inflight()

    try:
        eff_group = _authorize_caller_group(principal, payload.caller_group, request, metrics)
        eff_user_id = _authorize_user_id(principal, payload.user_id, request, metrics)
        try:
            orchestrator.session_store.assert_access(payload.session_id, principal.scoped_user_id)
        except SessionOwnershipError as exc:
            metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

        # 1. Маскуємо PII до формування ключа кешу, перевірки HITL та будь-яких логів
        pii_pre = PIIGuard.inspect_and_mask(payload.query)
        approved_hitl_action = await _resolve_hitl_approval(
            payload=payload,
            principal=principal,
            effective_group=eff_group,
            masked_query=pii_pre.masked_text,
            hitl_store=hitl_store,
            request=request,
            metrics=metrics,
        )
        fault_inj = _merge_faults(list(payload.faults))

        # 2. Перевірка кешу в Redis (лише якщо немає ін'єкції збоїв, сесії, HITL чи bypass_cache)
        t_cache = time.perf_counter()
        cache_eligible_request = (
            not payload.bypass_cache
            and not payload.session_id
            and approved_hitl_action is None
            and payload.human_approved is None
            and not fault_inj.active_faults
        )
        cache_key = cache.build_cache_key(
            masked_query=pii_pre.masked_text,
            model_name=orchestrator.llm_service.model_name,
            prompt_version=payload.prompt_version,
            tools_version=payload.prompt_version,
            caller_group=eff_group,
        )

        cached_hit: Optional[Dict[str, Any]] = None
        if cache_eligible_request:
            cached_hit = await cache.get(cache_key)
        cache_lookup_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)

        if cached_hit is not None:
            e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cached_resp = QueryResponse.model_validate(
                {
                    **cached_hit,
                    "trace_id": trace_id,
                    "status": "cached",
                    "cache_hit": True,
                    "latency_ms": {
                        "total_e2e_ms": e2e_ms,
                        "ttft_ms": e2e_ms,
                        "guardrails_input_ms": 0.1,
                        "cache_lookup_ms": cache_lookup_ms,
                        "embedding_ms": 0.0,
                        "retrieval_search_ms": 0.0,
                        "rerank_ms": 0.0,
                        "tools_mcp_ms": 0.0,
                        "llm_total_ms": 0.0,
                        "guardrails_output_ms": 0.0,
                    },
                    "usage": {
                        "llm_input_tokens": 0,
                        "llm_output_tokens": 0,
                        "embedding_tokens": 0,
                        "llm_cost_usd": 0.0,
                        "embedding_cost_usd": 0.0,
                        "rerank_cost_usd": 0.0,
                        "total_cost_usd": 0.0,
                    },
                }
            )
            metrics.record_http_status(request.url.path, status.HTTP_200_OK)
            metrics.record_completed_query(
                e2e_ms=e2e_ms,
                ttft_ms=e2e_ms,
                stages_ms={"cache_lookup_ms": cache_lookup_ms},
                cache_state="hit",
                input_tokens=0,
                output_tokens=0,
                embedding_tokens=0,
                cost_usd=0.0,
                is_refusal=cached_resp.is_refusal,
                stop_reason=cached_resp.stop_reason,
            )
            trace_store.record(
                ProductionTrace(
                    trace_id=trace_id,
                    timestamp=utc_now_iso(),
                    endpoint="POST /query",
                    api_key_prefix=principal.key_prefix,
                    owner_key_hash=principal.key_hash,
                    user_id=eff_user_id,
                    caller_group=eff_group,
                    masked_query=pii_pre.masked_text,
                    masked_answer_preview=cached_resp.answer[:300],
                    status="cached",
                    stop_reason=cached_resp.stop_reason,
                    model_used=cached_resp.model_used,
                    prompt_version=cached_resp.prompt_version,
                    cache_hit=True,
                    is_refusal=cached_resp.is_refusal,
                    pii_redacted_count=pii_pre.total_redactions,
                    latency_breakdown=StageLatencyBreakdown(
                        cache_lookup_ms=cache_lookup_ms,
                        total_e2e_ms=e2e_ms,
                        ttft_ms=e2e_ms,
                    ),
                    cost_breakdown=CostBreakdown(),
                    spans=[TraceStageSpan(stage="cache_lookup", name="redis_hit", latency_ms=cache_lookup_ms)],
                )
            )
            return cached_resp

        # 3. Виконання повного асинхронного пайплайну з Guardrails та Failover
        limits = _build_agent_limits(payload)
        try:
            outcome = await orchestrator.execute_query(
                raw_query=payload.query,
                user_id=principal.scoped_user_id,
                caller_group=eff_group,
                session_id=payload.session_id,
                owner_scope=principal.scoped_user_id,
                prompt_version=payload.prompt_version,
                tools_version=payload.prompt_version,
                limits=limits,
                fault_injector=fault_inj,
                human_approved=payload.human_approved if approved_hitl_action is not None else None,
                approved_hitl_action=approved_hitl_action,
                trace_id=trace_id,
                stale_cached_answer_getter=lambda: cache.get_stale_for_failover(cache_key),
            )
        except SessionOwnershipError as exc:
            metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except HitlApprovalBindingError as exc:
            metrics.record_http_status(request.url.path, status.HTTP_409_CONFLICT)
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

        if outcome.stop_reason == "awaiting_confirmation" and outcome.pending_confirmation is not None:
            hitl_rec = await hitl_store.create_pending_approval(
                owner_key_hash=principal.key_hash,
                scoped_user_id=principal.scoped_user_id,
                caller_group=eff_group,
                masked_query=outcome.masked_query,
                tool_name=outcome.pending_confirmation["tool_name"],
                arguments=outcome.pending_confirmation["arguments"],
                tool_call_id=outcome.pending_confirmation.get("tool_call_id", "call_hitl_1"),
            )
            outcome.pending_confirmation = {
                "state": "awaiting_confirmation",
                "approval_token": hitl_rec["approval_token"],
                "action_fingerprint": hitl_rec["action_fingerprint"],
                "tool_name": hitl_rec["tool_name"],
                "arguments": hitl_rec["arguments"],
                "expires_in_seconds": hitl_rec["expires_in_seconds"],
            }

        outcome.latency_breakdown.cache_lookup_ms = cache_lookup_ms
        outcome.latency_breakdown.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        outcome.spans.insert(
            1 if outcome.spans else 0,
            TraceStageSpan(
                stage="cache_lookup",
                name="redis_miss" if cache_eligible_request else "redis_bypass",
                latency_ms=cache_lookup_ms,
                metadata={"eligible": cache_eligible_request, "bypass_reason": outcome.cache_bypass_reason},
            ),
        )

        # 4. Облік витраченого бюджету ключа в Redis + перевірка порогу 90% для алерту
        tot_tokens = (
            outcome.cost_breakdown.llm_input_tokens
            + outcome.cost_breakdown.llm_output_tokens
            + outcome.cost_breakdown.embedding_tokens
        )
        _, new_usd, util_pct = await rate_limiter.record_token_and_cost_usage_by_hash(
            key_hash=principal.key_hash,
            tokens_used=tot_tokens,
            cost_usd=outcome.cost_breakdown.total_cost_usd,
        )
        key_prefix = principal.key_prefix
        metrics.update_key_budget_utilization(key_prefix, util_pct)
        alerts.check_key_budget_burn(
            api_key_prefix=key_prefix,
            utilization_percent=util_pct,
            used_usd=new_usd,
            limit_usd=rate_limiter.daily_usd_budget,
            trace_id=trace_id,
        )

        out_resp = QueryResponse(
            trace_id=trace_id,
            answer=outcome.answer,
            status=outcome.status,  # type: ignore[arg-type]
            stop_reason=outcome.stop_reason,
            model_used=outcome.model_used,
            prompt_version=outcome.prompt_version,
            cache_hit=False,
            fallback_used=outcome.fallback_used,
            fallback_reason=outcome.fallback_reason,
            degraded=outcome.degraded,
            is_partial=outcome.is_partial,
            is_refusal=outcome.is_refusal,
            tools_called=outcome.tools_called,
            citations=outcome.citations,
            pending_confirmation=outcome.pending_confirmation,
            guardrails=GuardrailsSummarySchema(
                pii_redacted_count=outcome.pii_redacted_count,
                pii_types=outcome.pii_types,
                injection_blocked=outcome.injection_blocked,
                document_injection_detected=outcome.document_injection_detected,
            ),
            latency_ms=StageLatencySchema(**outcome.latency_breakdown.to_dict()),
            usage=CostUsageSchema(**outcome.cost_breakdown.to_dict()),
        )

        # 5. Запис у Redis кеш ЛИШЕ якщо відповідь дозволено кешувати
        if cache_eligible_request and outcome.cacheable:
            await cache.set(cache_key, out_resp.model_dump())

        # 6. Запис метрик та PII-очищеного trace
        metrics.record_http_status(request.url.path, status.HTTP_200_OK)
        metrics.record_guardrail_event(
            pii_redactions=outcome.pii_redacted_count,
            input_injection_blocked=(outcome.stop_reason == "blocked_prompt_injection"),
            document_injection_detected=outcome.document_injection_detected,
            output_compromised_blocked=(outcome.injection_blocked and outcome.stop_reason != "blocked_prompt_injection"),
        )
        metrics.record_completed_query(
            e2e_ms=outcome.latency_breakdown.total_e2e_ms,
            ttft_ms=outcome.latency_breakdown.ttft_ms,
            stages_ms=outcome.latency_breakdown.to_dict(),
            cache_state="miss" if (cache_eligible_request and outcome.cacheable) else "bypass",
            input_tokens=outcome.cost_breakdown.llm_input_tokens,
            output_tokens=outcome.cost_breakdown.llm_output_tokens,
            embedding_tokens=outcome.cost_breakdown.embedding_tokens,
            cost_usd=outcome.cost_breakdown.total_cost_usd,
            is_refusal=outcome.is_refusal,
            stop_reason=outcome.stop_reason,
            fallback_used=outcome.fallback_used,
            degraded=outcome.degraded,
            is_sse=False,
        )
        trace_store.record(
            ProductionTrace(
                trace_id=trace_id,
                timestamp=utc_now_iso(),
                endpoint="POST /query",
                api_key_prefix=key_prefix,
                owner_key_hash=principal.key_hash,
                user_id=eff_user_id,
                caller_group=eff_group,
                masked_query=outcome.masked_query,
                masked_answer_preview=outcome.answer[:300],
                status=outcome.status,
                stop_reason=outcome.stop_reason,
                model_used=outcome.model_used,
                prompt_version=outcome.prompt_version,
                cache_hit=False,
                fallback_used=outcome.fallback_used,
                fallback_reason=outcome.fallback_reason,
                degraded=outcome.degraded,
                is_refusal=outcome.is_refusal,
                pii_redacted_count=outcome.pii_redacted_count,
                injection_blocked=outcome.injection_blocked,
                document_injection_detected=outcome.document_injection_detected,
                latency_breakdown=outcome.latency_breakdown,
                cost_breakdown=outcome.cost_breakdown,
                spans=outcome.spans,
            )
        )
        return out_resp
    finally:
        metrics.dec_inflight()


_STREAM_SENTENCE_BOUNDARY_RE = re.compile(
    r"(?:[.!?][)\"'»\]]*(?:[ \t]+|\r?\n)|\r?\n)"
)


def split_complete_stream_sentences(buf: str) -> tuple[list[str], str]:
    """
    Виділяє з потокового буфера лише гарантовано завершені речення або рядки.

    Розріз виконується тільки на межі «розділовий знак кінця речення (`.`, `!`, `?`) + пробіл/перенос рядка»
    або на явному кінці рядка (`\\n`), щоб крапки всередині email-адрес (`ivan.petrenko@gmail.com`),
    доменів, дат (`14.05.2028`) чи десяткових чисел залишалися в буфері до повного завершення токена
    й коректно маскувалися `PIIGuard` перед відправкою в SSE.
    """
    parts: list[str] = []
    last_idx = 0
    for match in _STREAM_SENTENCE_BOUNDARY_RE.finditer(buf):
        end_idx = match.end()
        parts.append(buf[last_idx:end_idx])
        last_idx = end_idx
    return parts, buf[last_idx:]


def _format_sse(event: str, data: Dict[str, Any]) -> str:
    safe_data = PIIGuard.redact_structure(data)
    return f"event: {event}\ndata: {json.dumps(safe_data, ensure_ascii=False)}\n\n"


@app.post("/query/stream", tags=["Compliance Agent"])
@app.post("/v1/query/stream", include_in_schema=False)
async def query_agent_sse_stream(
    payload: QueryRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(enforce_rate_and_budget),
    orchestrator: AsyncComplianceOrchestrator = Depends(get_orchestrator),
    cache: RedisResponseCache = Depends(get_response_cache),
    hitl_store: RedisHITLApprovalStore = Depends(get_hitl_store),
    rate_limiter: RedisRateLimiterAndBudget = Depends(get_rate_limiter),
    metrics: MetricsCollector = Depends(get_metrics),
    trace_store: TraceStore = Depends(get_trace_store),
    alerts: AlertManager = Depends(get_alert_manager),
) -> StreamingResponse:
    """Відповідь стрімом через Server-Sent Events (`text/event-stream`) із живим стрімінгом токенів та етапів."""
    eff_group = _authorize_caller_group(principal, payload.caller_group, request, metrics)
    eff_user_id = _authorize_user_id(principal, payload.user_id, request, metrics)
    try:
        orchestrator.session_store.assert_access(payload.session_id, principal.scoped_user_id)
    except SessionOwnershipError as exc:
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc

    pii_pre = PIIGuard.inspect_and_mask(payload.query)
    approved_hitl_action = await _resolve_hitl_approval(
        payload=payload,
        principal=principal,
        effective_group=eff_group,
        masked_query=pii_pre.masked_text,
        hitl_store=hitl_store,
        request=request,
        metrics=metrics,
    )

    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    metrics.record_http_status(request.url.path, status.HTTP_200_OK)

    async def event_generator() -> AsyncGenerator[str, None]:
        t0 = time.perf_counter()
        metrics.inc_inflight()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        fault_inj = _merge_faults(list(payload.faults))
        cache_eligible_request = (
            not payload.bypass_cache
            and not payload.session_id
            and approved_hitl_action is None
            and payload.human_approved is None
            and not fault_inj.active_faults
        )
        cache_key = cache.build_cache_key(
            masked_query=pii_pre.masked_text,
            model_name=orchestrator.llm_service.model_name,
            prompt_version=payload.prompt_version,
            tools_version=payload.prompt_version,
            caller_group=eff_group,
        )

        try:
            yield _format_sse("meta", {"trace_id": trace_id, "prompt_version": payload.prompt_version})

            t_cache = time.perf_counter()
            cached_hit = await cache.get(cache_key) if cache_eligible_request else None
            cache_lookup_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)

            if cached_hit is not None:
                e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                yield _format_sse("stage", {"stage": "cache_lookup", "cache_hit": True, "latency_ms": cache_lookup_ms})
                yield _format_sse("token", {"delta": cached_hit["answer"]})
                yield _format_sse(
                    "done",
                    {
                        "trace_id": trace_id,
                        "status": "cached",
                        "cache_hit": True,
                        "answer": cached_hit["answer"],
                        "stop_reason": cached_hit["stop_reason"],
                        "latency_e2e_ms": e2e_ms,
                        "ttft_ms": e2e_ms,
                        "cost_usd": 0.0,
                    },
                )
                metrics.record_completed_query(
                    e2e_ms=e2e_ms,
                    ttft_ms=e2e_ms,
                    stages_ms={"cache_lookup_ms": cache_lookup_ms},
                    cache_state="hit",
                    input_tokens=0,
                    output_tokens=0,
                    embedding_tokens=0,
                    cost_usd=0.0,
                    is_refusal=bool(cached_hit.get("is_refusal", False)),
                    stop_reason=cached_hit.get("stop_reason", "completed"),
                    is_sse=True,
                )
                return

            sentence_buffer = ""
            is_tainted = False
            stream_blocked = False
            sent_any_token = False

            async def _flush_safe_chunk(chunk: str) -> None:
                nonlocal stream_blocked, sent_any_token
                if not chunk or stream_blocked:
                    return
                masked_chunk = PIIGuard.mask_text(chunk)
                out_check = OutputGuard.validate_output(
                    masked_chunk,
                    document_injection_tainted=is_tainted,
                )
                if not out_check.is_valid:
                    stream_blocked = True
                    return
                sent_any_token = True
                await queue.put(_format_sse("token", {"delta": masked_chunk}))

            async def _on_delta(text_piece: str) -> None:
                nonlocal sentence_buffer
                if stream_blocked:
                    return
                sentence_buffer += text_piece
                if is_tainted:
                    # Якщо виявлено taint у документах — буферизуємо всю відповідь до фінальної перевірки
                    return
                complete_sentences, sentence_buffer = split_complete_stream_sentences(sentence_buffer)
                for sentence in complete_sentences:
                    await _flush_safe_chunk(sentence)
                    if stream_blocked:
                        sentence_buffer = ""
                        break

            async def _on_stage(stage_name: str, info: Dict[str, Any]) -> None:
                nonlocal is_tainted
                if stage_name == "tool_call" and info.get("status") == "tainted_doc_sanitized":
                    is_tainted = True
                await queue.put(_format_sse("stage", {"stage": stage_name, **info}))

            async def _runner():
                try:
                    return await orchestrator.execute_query(
                        raw_query=payload.query,
                        user_id=principal.scoped_user_id,
                        caller_group=eff_group,
                        session_id=payload.session_id,
                        owner_scope=principal.scoped_user_id,
                        prompt_version=payload.prompt_version,
                        tools_version=payload.prompt_version,
                        limits=_build_agent_limits(payload),
                        fault_injector=fault_inj,
                        human_approved=payload.human_approved if approved_hitl_action is not None else None,
                        approved_hitl_action=approved_hitl_action,
                        trace_id=trace_id,
                        on_token_delta=_on_delta,
                        on_stage_event=_on_stage,
                        stale_cached_answer_getter=lambda: cache.get_stale_for_failover(cache_key),
                    )
                finally:
                    await queue.put(None)

            task = asyncio.create_task(_runner())
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield item

            outcome = await task
            if outcome.stop_reason == "awaiting_confirmation" and outcome.pending_confirmation is not None:
                hitl_rec = await hitl_store.create_pending_approval(
                    owner_key_hash=principal.key_hash,
                    scoped_user_id=principal.scoped_user_id,
                    caller_group=eff_group,
                    masked_query=outcome.masked_query,
                    tool_name=outcome.pending_confirmation["tool_name"],
                    arguments=outcome.pending_confirmation["arguments"],
                    tool_call_id=outcome.pending_confirmation.get("tool_call_id", "call_hitl_1"),
                )
                outcome.pending_confirmation = {
                    "state": "awaiting_confirmation",
                    "approval_token": hitl_rec["approval_token"],
                    "action_fingerprint": hitl_rec["action_fingerprint"],
                    "tool_name": hitl_rec["tool_name"],
                    "arguments": hitl_rec["arguments"],
                    "expires_in_seconds": hitl_rec["expires_in_seconds"],
                }

            if outcome.injection_blocked or stream_blocked:
                sentence_buffer = ""
                if not sent_any_token:
                    yield _format_sse("token", {"delta": outcome.answer})
            elif sentence_buffer:
                masked_tail = PIIGuard.mask_text(sentence_buffer)
                tail_check = OutputGuard.validate_output(
                    masked_tail,
                    document_injection_tainted=is_tainted or outcome.document_injection_detected,
                )
                if tail_check.is_valid:
                    yield _format_sse("token", {"delta": masked_tail})
                elif not sent_any_token:
                    yield _format_sse("token", {"delta": outcome.answer})

            outcome.latency_breakdown.cache_lookup_ms = cache_lookup_ms
            outcome.latency_breakdown.total_e2e_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            tot_tokens = (
                outcome.cost_breakdown.llm_input_tokens
                + outcome.cost_breakdown.llm_output_tokens
                + outcome.cost_breakdown.embedding_tokens
            )
            _, new_usd, util_pct = await rate_limiter.record_token_and_cost_usage_by_hash(
                key_hash=principal.key_hash,
                tokens_used=tot_tokens,
                cost_usd=outcome.cost_breakdown.total_cost_usd,
            )
            key_prefix = principal.key_prefix
            metrics.update_key_budget_utilization(key_prefix, util_pct)
            alerts.check_key_budget_burn(
                api_key_prefix=key_prefix,
                utilization_percent=util_pct,
                used_usd=new_usd,
                limit_usd=rate_limiter.daily_usd_budget,
                trace_id=trace_id,
            )

            if cache_eligible_request and outcome.cacheable:
                cache_doc = QueryResponse(
                    trace_id=trace_id,
                    answer=outcome.answer,
                    status=outcome.status,  # type: ignore[arg-type]
                    stop_reason=outcome.stop_reason,
                    model_used=outcome.model_used,
                    prompt_version=outcome.prompt_version,
                    cache_hit=False,
                    fallback_used=outcome.fallback_used,
                    fallback_reason=outcome.fallback_reason,
                    degraded=outcome.degraded,
                    is_partial=outcome.is_partial,
                    is_refusal=outcome.is_refusal,
                    tools_called=outcome.tools_called,
                    citations=outcome.citations,
                    pending_confirmation=outcome.pending_confirmation,
                    guardrails=GuardrailsSummarySchema(
                        pii_redacted_count=outcome.pii_redacted_count,
                        pii_types=outcome.pii_types,
                        injection_blocked=outcome.injection_blocked,
                        document_injection_detected=outcome.document_injection_detected,
                    ),
                    latency_ms=StageLatencySchema(**outcome.latency_breakdown.to_dict()),
                    usage=CostUsageSchema(**outcome.cost_breakdown.to_dict()),
                )
                await cache.set(cache_key, cache_doc.model_dump())

            metrics.record_guardrail_event(
                pii_redactions=outcome.pii_redacted_count,
                input_injection_blocked=(outcome.stop_reason == "blocked_prompt_injection"),
                document_injection_detected=outcome.document_injection_detected,
                output_compromised_blocked=(outcome.injection_blocked and outcome.stop_reason != "blocked_prompt_injection"),
            )
            metrics.record_completed_query(
                e2e_ms=outcome.latency_breakdown.total_e2e_ms,
                ttft_ms=outcome.latency_breakdown.ttft_ms,
                stages_ms=outcome.latency_breakdown.to_dict(),
                cache_state="miss" if (cache_eligible_request and outcome.cacheable) else "bypass",
                input_tokens=outcome.cost_breakdown.llm_input_tokens,
                output_tokens=outcome.cost_breakdown.llm_output_tokens,
                embedding_tokens=outcome.cost_breakdown.embedding_tokens,
                cost_usd=outcome.cost_breakdown.total_cost_usd,
                is_refusal=outcome.is_refusal,
                stop_reason=outcome.stop_reason,
                fallback_used=outcome.fallback_used,
                degraded=outcome.degraded,
                is_sse=True,
            )
            trace_store.record(
                ProductionTrace(
                    trace_id=trace_id,
                    timestamp=utc_now_iso(),
                    endpoint="POST /query/stream",
                    api_key_prefix=key_prefix,
                    owner_key_hash=principal.key_hash,
                    user_id=eff_user_id,
                    caller_group=eff_group,
                    masked_query=outcome.masked_query,
                    masked_answer_preview=outcome.answer[:300],
                    status=outcome.status,
                    stop_reason=outcome.stop_reason,
                    model_used=outcome.model_used,
                    prompt_version=outcome.prompt_version,
                    cache_hit=False,
                    fallback_used=outcome.fallback_used,
                    fallback_reason=outcome.fallback_reason,
                    degraded=outcome.degraded,
                    is_refusal=outcome.is_refusal,
                    pii_redacted_count=outcome.pii_redacted_count,
                    injection_blocked=outcome.injection_blocked,
                    document_injection_detected=outcome.document_injection_detected,
                    latency_breakdown=outcome.latency_breakdown,
                    cost_breakdown=outcome.cost_breakdown,
                    spans=outcome.spans,
                )
            )

            yield _format_sse(
                "done",
                {
                    "trace_id": trace_id,
                    "status": outcome.status,
                    "stop_reason": outcome.stop_reason,
                    "model_used": outcome.model_used,
                    "fallback_used": outcome.fallback_used,
                    "degraded": outcome.degraded,
                    "tools_called": outcome.tools_called,
                    "citations": outcome.citations,
                    "pending_confirmation": outcome.pending_confirmation,
                    "answer": outcome.answer,
                    "latency_ms": outcome.latency_breakdown.to_dict(),
                    "usage": outcome.cost_breakdown.to_dict(),
                },
            )
        finally:
            metrics.dec_inflight()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Trace-Id": trace_id,
        },
    )


@app.post(
    "/jobs",
    response_model=JobCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Background Jobs"],
)
@app.post("/v1/jobs", response_model=JobCreateResponse, status_code=status.HTTP_202_ACCEPTED, include_in_schema=False)
async def create_background_job(
    payload: JobCreateRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(enforce_rate_and_budget),
    job_manager: RedisJobManager = Depends(get_job_manager),
    metrics: MetricsCollector = Depends(get_metrics),
) -> JobCreateResponse:
    """Постановка довгої пакетної комплаєнс-задачі у фонову Redis-чергу (`202 Accepted`)."""
    eff_group = _authorize_caller_group(principal, payload.caller_group, request, metrics)
    eff_user_id = _authorize_user_id(principal, payload.user_id, request, metrics)
    record = await job_manager.enqueue_job(
        api_key=principal.api_key,
        queries=payload.queries,
        user_id=eff_user_id,
        scoped_user_id=principal.scoped_user_id,
        caller_group=eff_group,
        prompt_version=payload.prompt_version,
    )
    metrics.record_http_status(request.url.path, status.HTTP_202_ACCEPTED)
    return JobCreateResponse(
        job_id=record["job_id"],
        status="queued",
        status_url=f"/jobs/{record['job_id']}",
        queries_count=record["progress_total"],
        created_at=record["created_at"],
    )


@app.get("/jobs/{job_id}", response_model=JobStatusResponse, tags=["Background Jobs"])
@app.get("/v1/jobs/{job_id}", response_model=JobStatusResponse, include_in_schema=False)
async def get_background_job_status(
    job_id: str,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    job_manager: RedisJobManager = Depends(get_job_manager),
    metrics: MetricsCollector = Depends(get_metrics),
) -> JobStatusResponse:
    """Перевірка статусу та результату фонової задачі з контролем належності API-ключу."""
    record = await job_manager.get_job(job_id)
    if record is None:
        metrics.record_http_status(request.url.path, status.HTTP_404_NOT_FOUND)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Задачу '{job_id}' не знайдено.")

    if record.get("owner_key_hash") != principal.key_hash:
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Доступ заборонено (403): фонова задача належить іншому API-ключу.",
        )

    metrics.record_http_status(request.url.path, status.HTTP_200_OK)
    return JobStatusResponse(
        job_id=record["job_id"],
        status=record["status"],
        progress_completed=record["progress_completed"],
        progress_total=record["progress_total"],
        created_at=record["created_at"],
        updated_at=record["updated_at"],
        total_tokens=record.get("total_tokens", 0),
        total_cost_usd=record.get("total_cost_usd", 0.0),
        results=[JobItemResultSchema(**item) for item in record.get("results", [])],
        error=record.get("error"),
    )


@app.post("/feedback", response_model=FeedbackCreateResponse, tags=["Memory & Feedback"])
@app.post("/v1/feedback", response_model=FeedbackCreateResponse, include_in_schema=False)
async def submit_user_feedback(
    payload: FeedbackCreateRequest,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    orchestrator: AsyncComplianceOrchestrator = Depends(get_orchestrator),
    trace_store: TraceStore = Depends(get_trace_store),
    metrics: MetricsCollector = Depends(get_metrics),
) -> FeedbackCreateResponse:
    _authorize_user_id(principal, payload.user_id, request, metrics)

    existing_trace = trace_store.get_trace(payload.trace_id)
    if existing_trace is not None and existing_trace.get("owner_key_hash") not in ("", principal.key_hash):
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Доступ заборонено (403): trace_id належить іншому автентифікованому користувачу.",
        )

    masked_q = PIIGuard.mask_text(payload.query)
    masked_ans = PIIGuard.mask_text(payload.original_answer)
    masked_corr = PIIGuard.mask_text(payload.correction) if payload.correction else None

    try:
        rec = orchestrator.feedback_manager.submit_feedback(
            user_id=principal.scoped_user_id,
            query=masked_q,
            original_answer=masked_ans,
            rating=payload.rating,
            correction=masked_corr,
            trace_id=payload.trace_id,
        )
    except ValueError as exc:
        metrics.record_http_status(request.url.path, status.HTTP_422_UNPROCESSABLE_ENTITY)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=PIIGuard.mask_text(str(exc)),
        ) from exc
    metrics.record_http_status(request.url.path, status.HTTP_200_OK)
    return FeedbackCreateResponse(
        feedback_id=rec.feedback_id,
        applied_memory_fact_id=rec.applied_memory_fact_id,
        exported_to_eval_candidates=rec.exported_to_eval_candidates,
    )


@app.get("/metrics", tags=["Observability"])
async def get_system_metrics(
    request: Request,
    format: Literal["json", "prometheus"] = Query(default="json"),
    metrics: MetricsCollector = Depends(get_metrics),
):
    """Метрики за Чотирма Золотими Сигналами (JSON або Prometheus OpenMetrics text)."""
    if format == "prometheus":
        return PlainTextResponse(metrics.to_prometheus_text(), media_type="text/plain; version=0.0.4")
    return JSONResponse(metrics.snapshot())


@app.get("/alerts", response_model=AlertsListResponse, tags=["Observability"])
async def get_fired_alerts(
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    alerts: AlertManager = Depends(get_alert_manager),
) -> AlertsListResponse:
    return AlertsListResponse(alerts=[AlertItemSchema(**a) for a in alerts.list_alerts(limit=50)])


@app.get("/traces", response_model=TracesListResponse, tags=["Observability"])
async def list_recent_traces(
    limit: int = Query(default=20, ge=1, le=100),
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    trace_store: TraceStore = Depends(get_trace_store),
) -> TracesListResponse:
    owner_filter = None if principal.is_admin else principal.key_hash
    return TracesListResponse(
        traces=[TraceRecordSchema(**t) for t in trace_store.list_recent(limit=limit, owner_key_hash=owner_filter)]
    )


@app.get("/traces/{trace_id}", response_model=TraceRecordSchema, tags=["Observability"])
async def get_single_trace(
    trace_id: str,
    request: Request,
    principal: AuthenticatedPrincipal = Depends(verify_api_principal),
    trace_store: TraceStore = Depends(get_trace_store),
    metrics: MetricsCollector = Depends(get_metrics),
) -> TraceRecordSchema:
    tr = trace_store.get_trace(trace_id)
    if tr is None:
        metrics.record_http_status(request.url.path, status.HTTP_404_NOT_FOUND)
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Trace '{trace_id}' не знайдено.")
    if not principal.is_admin and tr.get("owner_key_hash") not in ("", principal.key_hash):
        metrics.record_http_status(request.url.path, status.HTTP_403_FORBIDDEN)
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Доступ заборонено (403): trace належить іншому автентифікованому користувачу.",
        )
    return TraceRecordSchema(**tr)


@app.post("/extract", response_model=OCRIntakeResponse, tags=["Unified OCR & KYC Intake (Blocks 1-4)"])
@app.post("/v1/extract", response_model=OCRIntakeResponse, include_in_schema=False)
async def extract_and_audit_document(
    payload: OCRIntakeRequest,
    request: Request,
    response: Response,
    principal: AuthenticatedPrincipal = Depends(enforce_rate_and_budget),
    orchestrator: AsyncComplianceOrchestrator = Depends(get_orchestrator),
    rate_limiter: RedisRateLimiterAndBudget = Depends(get_rate_limiter),
    metrics: MetricsCollector = Depends(get_metrics),
    trace_store: TraceStore = Depends(get_trace_store),
    alerts: AlertManager = Depends(get_alert_manager),
) -> OCRIntakeResponse:
    """
    Наскрізний ендпоінт єдиного продукту (Блоки 1–4):
    1) Маскування українських PII та перевірка Prompt Injection ДО виклику LLM;
    2) Асинхронне вилучення структурованої Pydantic-схеми `ExtractedDocument` із сирого OCR + 1 спроба Self-Correction (Блок 1);
    3) Автоматична комплаєнс-оцінка вилученого профілю документа за корпусом Hybrid RAG (`[chunk_id]`) і реєстром MCP (Блоки 2–3);
    4) Єдиний `trace_id`, Redis Rate Limiting & Daily Budget, Failover без HTTP 500 та метрики 4 Золотих Сигналів (Блок 4).
    """
    trace_id = f"tr_{uuid.uuid4().hex[:12]}"
    response.headers["X-Trace-Id"] = trace_id
    metrics.inc_inflight()

    try:
        eff_group = _authorize_caller_group(principal, payload.caller_group, request, metrics)
        eff_user_id = _authorize_user_id(principal, payload.user_id, request, metrics)
        fault_inj = _merge_faults(list(payload.faults))
        outcome = await orchestrator.execute_ocr_intake(
            raw_ocr_text=payload.ocr_text,
            run_compliance_check=payload.run_compliance_check,
            compliance_question=payload.compliance_question,
            case_id=payload.case_id,
            user_id=principal.scoped_user_id,
            caller_group=eff_group,
            extraction_prompt_version=payload.extraction_prompt_version,
            agent_prompt_version=payload.agent_prompt_version,
            fault_injector=fault_inj,
            trace_id=trace_id,
        )

        tot_tokens = (
            outcome.cost_breakdown.llm_input_tokens
            + outcome.cost_breakdown.llm_output_tokens
            + outcome.cost_breakdown.embedding_tokens
        )
        _, new_usd, util_pct = await rate_limiter.record_token_and_cost_usage_by_hash(
            key_hash=principal.key_hash,
            tokens_used=tot_tokens,
            cost_usd=outcome.cost_breakdown.total_cost_usd,
        )
        key_prefix = principal.key_prefix
        metrics.update_key_budget_utilization(key_prefix, util_pct)
        alerts.check_key_budget_burn(
            api_key_prefix=key_prefix,
            utilization_percent=util_pct,
            used_usd=new_usd,
            limit_usd=rate_limiter.daily_usd_budget,
            trace_id=trace_id,
        )

        metrics.record_http_status(request.url.path, status.HTTP_200_OK)
        metrics.record_guardrail_event(
            pii_redactions=outcome.pii_redacted_count,
            input_injection_blocked=outcome.injection_blocked,
            document_injection_detected=outcome.document_injection_detected,
            output_compromised_blocked=False,
        )
        metrics.record_completed_query(
            e2e_ms=outcome.latency_breakdown.total_e2e_ms,
            ttft_ms=outcome.latency_breakdown.ttft_ms,
            stages_ms=outcome.latency_breakdown.to_dict(),
            cache_state="bypass",
            input_tokens=outcome.cost_breakdown.llm_input_tokens,
            output_tokens=outcome.cost_breakdown.llm_output_tokens,
            embedding_tokens=outcome.cost_breakdown.embedding_tokens,
            cost_usd=outcome.cost_breakdown.total_cost_usd,
            is_refusal=False,
            stop_reason=outcome.status,
            fallback_used=outcome.fallback_used,
            degraded=outcome.degraded,
            is_sse=False,
        )

        ans_preview = (outcome.compliance_answer or outcome.validation_error or "ExtractedDocument OK")[:300]
        trace_store.record(
            ProductionTrace(
                trace_id=trace_id,
                timestamp=utc_now_iso(),
                endpoint="POST /extract",
                api_key_prefix=key_prefix,
                owner_key_hash=principal.key_hash,
                user_id=eff_user_id,
                caller_group=eff_group,
                masked_query=outcome.masked_ocr_preview,
                masked_answer_preview=ans_preview,
                status=outcome.status,
                stop_reason=f"ocr_{outcome.validation_status}",
                model_used=outcome.model_used,
                prompt_version=f"ocr_{payload.extraction_prompt_version}+agent_{payload.agent_prompt_version}",
                cache_hit=False,
                fallback_used=outcome.fallback_used,
                fallback_reason=outcome.fallback_reason,
                degraded=outcome.degraded,
                is_refusal=False,
                pii_redacted_count=outcome.pii_redacted_count,
                injection_blocked=outcome.injection_blocked,
                document_injection_detected=outcome.document_injection_detected,
                latency_breakdown=outcome.latency_breakdown,
                cost_breakdown=outcome.cost_breakdown,
                spans=outcome.spans,
            )
        )

        return OCRIntakeResponse(
            trace_id=trace_id,
            status=outcome.status,  # type: ignore[arg-type]
            model_used=outcome.model_used,
            extraction=OCRExtractionBlockSchema(
                valid=outcome.extraction_valid,
                validation_status=outcome.validation_status,  # type: ignore[arg-type]
                repair_attempts=outcome.repair_attempts,
                document=outcome.extracted_document,
                validation_error=outcome.validation_error,
            ),
            compliance_answer=outcome.compliance_answer,
            tools_called=outcome.tools_called,
            citations=outcome.citations,
            fallback_used=outcome.fallback_used,
            fallback_reason=outcome.fallback_reason,
            degraded=outcome.degraded,
            guardrails=GuardrailsSummarySchema(
                pii_redacted_count=outcome.pii_redacted_count,
                pii_types=outcome.pii_types,
                injection_blocked=outcome.injection_blocked,
                document_injection_detected=outcome.document_injection_detected,
            ),
            latency_ms=StageLatencySchema(**outcome.latency_breakdown.to_dict()),
            usage=CostUsageSchema(**outcome.cost_breakdown.to_dict()),
        )
    finally:
        metrics.dec_inflight()

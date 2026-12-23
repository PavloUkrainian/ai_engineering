"""
Структурований JSON-трейсинг зі спільним `trace_id` та розкладанням затримки і вартості по етапах (Крок 4 ДЗ 4):
- Етапи: `guardrails_input`, `cache_lookup`, `retrieval` (`embedding_ms`, `search_ms`, `rerank_ms`),
  `llm_call` (`ttft_ms`, `latency_ms`, токени, USD, failover), `tool_execution`, `guardrails_output`.
- Кожен запис проходить обов'язкову PII-санітизацію `PIIGuard.redact_structure` ПЕРЕД збереженням у пам'ять чи на диск.
"""

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import threading
from typing import Any, Deque, Dict, List, Optional

from src.guardrails.pii import PIIGuard

logger = logging.getLogger(__name__)

DEFAULT_TRACE_LOG_PATH = Path("logs/traces.jsonl")


@dataclass
class TraceStageSpan:
    """Окремий етап виконання запиту всередині `ProductionTrace`."""
    stage: str  # guardrails_input | cache_lookup | retrieval | llm_call | tool_execution | guardrails_output
    name: str
    latency_ms: float
    status: str = "ok"
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class StageLatencyBreakdown:
    """Агрегований розклад затримки запиту по підсистемах (ms)."""
    guardrails_input_ms: float = 0.0
    cache_lookup_ms: float = 0.0
    embedding_ms: float = 0.0
    retrieval_search_ms: float = 0.0
    rerank_ms: float = 0.0
    tools_mcp_ms: float = 0.0
    llm_total_ms: float = 0.0
    ttft_ms: Optional[float] = None
    guardrails_output_ms: float = 0.0
    total_e2e_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CostBreakdown:
    """Детальна вартість запиту за компонентами (USD) з реального `usage`."""
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    embedding_tokens: int = 0
    llm_cost_usd: float = 0.0
    embedding_cost_usd: float = 0.0
    rerank_cost_usd: float = 0.0
    total_cost_usd: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ProductionTrace:
    """Повний продакшн-trace одного запиту API з єдиним `trace_id`."""
    trace_id: str
    timestamp: str
    endpoint: str
    api_key_prefix: str
    caller_group: str
    masked_query: str
    masked_answer_preview: str
    status: str  # completed | cached | blocked_guardrail | degraded_fallback | partial_budget | error
    stop_reason: str
    model_used: str
    prompt_version: str
    owner_key_hash: str = ""
    user_id: str = ""
    cache_hit: bool = False
    fallback_used: bool = False
    fallback_reason: Optional[str] = None
    degraded: bool = False
    is_refusal: bool = False
    pii_redacted_count: int = 0
    injection_blocked: bool = False
    document_injection_detected: bool = False
    latency_breakdown: StageLatencyBreakdown = field(default_factory=StageLatencyBreakdown)
    cost_breakdown: CostBreakdown = field(default_factory=CostBreakdown)
    spans: List[TraceStageSpan] = field(default_factory=list)

    def to_sanitized_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        return PIIGuard.redact_structure(raw)


class TraceStore:
    """Сховище структурованих JSONL-трас із кільцевим буфером у пам'яті та гарантією відсутності PII."""

    def __init__(self, log_path: Optional[Path] = DEFAULT_TRACE_LOG_PATH, max_recent: int = 500):
        self.log_path = Path(log_path) if log_path is not None else None
        self._recent: Deque[Dict[str, Any]] = deque(maxlen=max_recent)
        self._by_id: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()

    def record(self, trace: ProductionTrace) -> Dict[str, Any]:
        sanitized = trace.to_sanitized_dict()
        with self._lock:
            if len(self._recent) == self._recent.maxlen and self._recent:
                oldest = self._recent[0]
                self._by_id.pop(oldest.get("trace_id", ""), None)
            self._recent.append(sanitized)
            self._by_id[trace.trace_id] = sanitized

            if self.log_path is not None:
                try:
                    self.log_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(sanitized, ensure_ascii=False) + "\n")
                except Exception as exc:
                    logger.warning("Не вдалося записати trace у файл: %s", exc)
        return sanitized

    def get_trace(self, trace_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            return self._by_id.get(trace_id)

    def list_recent(self, limit: int = 20, owner_key_hash: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._recent)
        if owner_key_hash is not None:
            items = [t for t in items if t.get("owner_key_hash") == owner_key_hash]
        return list(reversed(items[-limit:]))


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

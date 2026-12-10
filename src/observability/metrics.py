"""
Збір метрик за Чотирма Золотими Сигналами (Four Golden Signals — Крок 4 ДЗ 4):
1. Latency (Затримка): E2E та TTFT (mean, p50, p95, p99), затримки по етапах (guardrails, embedding, search, rerank, llm, tools).
2. Traffic (Трафік): запити по ендпоінтах, SSE-стріми, фонові задачі, cache hit/miss/bypass, токени та USD.
3. Errors (Помилки): 429/5xx провайдера, активації fallback, блоки guardrails (PII/injection/output), частка відповідей «не знаю».
4. Saturation (Насичення): активні конкурентні запити, глибина черги фонових задач, утилізація денного бюджету ключів, зупинки за бюджетом кроків/токенів.
"""

from collections import deque
import math
import threading
from typing import Any, Deque, Dict, List, Optional


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    if len(sorted_v) == 1:
        return round(sorted_v[0], 2)
    rank = (pct / 100.0) * (len(sorted_v) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    weight = rank - low
    val = sorted_v[low] * (1.0 - weight) + sorted_v[high] * weight
    return round(val, 2)


def _summary_stats(values: List[float]) -> Dict[str, float]:
    if not values:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "mean_ms": round(sum(values) / len(values), 2),
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "p99_ms": _percentile(values, 99.0),
        "max_ms": round(max(values), 2),
    }


class MetricsCollector:
    """Потокобезпечний агрегатор метрик Four Golden Signals з експортом у JSON та Prometheus."""

    def __init__(self, max_samples: int = 2000, max_concurrency_target: int = 20):
        self._lock = threading.Lock()
        self.max_concurrency_target = max_concurrency_target

        # 1. Latency samples
        self._e2e_ms: Deque[float] = deque(maxlen=max_samples)
        self._ttft_ms: Deque[float] = deque(maxlen=max_samples)
        self._stage_samples: Dict[str, Deque[float]] = {
            "guardrails_input": deque(maxlen=max_samples),
            "cache_lookup": deque(maxlen=max_samples),
            "embedding": deque(maxlen=max_samples),
            "retrieval_search": deque(maxlen=max_samples),
            "rerank": deque(maxlen=max_samples),
            "tools_mcp": deque(maxlen=max_samples),
            "llm_total": deque(maxlen=max_samples),
            "guardrails_output": deque(maxlen=max_samples),
        }

        # 2. Traffic counters
        self.requests_total: int = 0
        self.requests_by_endpoint: Dict[str, int] = {}
        self.sse_streams_total: int = 0
        self.jobs_submitted_total: int = 0
        self.jobs_completed_total: int = 0
        self.jobs_failed_total: int = 0
        self.cache_hits_total: int = 0
        self.cache_misses_total: int = 0
        self.cache_bypassed_total: int = 0
        self.llm_input_tokens_total: int = 0
        self.llm_output_tokens_total: int = 0
        self.embedding_tokens_total: int = 0
        self.total_cost_usd: float = 0.0

        # 3. Error & quality signal counters
        self.http_status_total: Dict[str, int] = {}
        self.provider_429_total: int = 0
        self.provider_5xx_total: int = 0
        self.provider_timeout_total: int = 0
        self.fallback_activations_total: int = 0
        self.degraded_responses_total: int = 0
        self.guardrail_blocks_by_type: Dict[str, int] = {
            "input_injection": 0,
            "document_injection": 0,
            "output_compromised": 0,
        }
        self.pii_masked_requests_total: int = 0
        self.pii_entities_redacted_total: int = 0
        self.answered_queries_total: int = 0
        self.refusal_responses_total: int = 0  # Відповіді «Не знаю / У наданих документах немає цієї інформації»

        # 4. Saturation gauges & counters
        self.inflight_requests: int = 0
        self.max_inflight_observed: int = 0
        self.job_queue_depth: int = 0
        self.jobs_running: int = 0
        self.client_rate_limited_429_total: int = 0
        self.client_budget_exceeded_429_total: int = 0
        self.agent_budget_stops_by_reason: Dict[str, int] = {}
        self.key_budget_utilization_pct: Dict[str, float] = {}

    def inc_inflight(self) -> None:
        with self._lock:
            self.inflight_requests += 1
            if self.inflight_requests > self.max_inflight_observed:
                self.max_inflight_observed = self.inflight_requests

    def dec_inflight(self) -> None:
        with self._lock:
            self.inflight_requests = max(0, self.inflight_requests - 1)

    def set_job_saturation(self, queue_depth: int, running: int) -> None:
        with self._lock:
            self.job_queue_depth = max(0, queue_depth)
            self.jobs_running = max(0, running)

    def record_http_status(self, endpoint: str, status_code: int) -> None:
        with self._lock:
            self.requests_total += 1
            self.requests_by_endpoint[endpoint] = self.requests_by_endpoint.get(endpoint, 0) + 1
            code_key = str(status_code)
            self.http_status_total[code_key] = self.http_status_total.get(code_key, 0) + 1

    def record_client_throttle(self, reason: str) -> None:
        with self._lock:
            if reason == "daily_budget":
                self.client_budget_exceeded_429_total += 1
            else:
                self.client_rate_limited_429_total += 1

    def update_key_budget_utilization(self, key_prefix: str, utilization_pct: float) -> None:
        with self._lock:
            self.key_budget_utilization_pct[key_prefix] = round(max(0.0, utilization_pct), 2)

    def record_provider_error(self, error_kind: str) -> None:
        """error_kind: '429' | '5xx' | 'timeout'."""
        with self._lock:
            if error_kind == "429":
                self.provider_429_total += 1
            elif error_kind == "timeout":
                self.provider_timeout_total += 1
            else:
                self.provider_5xx_total += 1

    def record_guardrail_event(
        self,
        pii_redactions: int = 0,
        input_injection_blocked: bool = False,
        document_injection_detected: bool = False,
        output_compromised_blocked: bool = False,
    ) -> None:
        with self._lock:
            if pii_redactions > 0:
                self.pii_masked_requests_total += 1
                self.pii_entities_redacted_total += pii_redactions
            if input_injection_blocked:
                self.guardrail_blocks_by_type["input_injection"] += 1
            if document_injection_detected:
                self.guardrail_blocks_by_type["document_injection"] += 1
            if output_compromised_blocked:
                self.guardrail_blocks_by_type["output_compromised"] += 1

    def record_completed_query(
        self,
        e2e_ms: float,
        ttft_ms: Optional[float],
        stages_ms: Dict[str, float],
        cache_state: str,  # 'hit' | 'miss' | 'bypass'
        input_tokens: int,
        output_tokens: int,
        embedding_tokens: int,
        cost_usd: float,
        is_refusal: bool,
        stop_reason: str,
        fallback_used: bool = False,
        degraded: bool = False,
        is_sse: bool = False,
    ) -> None:
        with self._lock:
            self._e2e_ms.append(e2e_ms)
            if ttft_ms is not None and ttft_ms > 0:
                self._ttft_ms.append(ttft_ms)
            for st_key, buf in self._stage_samples.items():
                val = stages_ms.get(f"{st_key}_ms", stages_ms.get(st_key, 0.0))
                if val is not None:
                    buf.append(float(val))

            if is_sse:
                self.sse_streams_total += 1

            if cache_state == "hit":
                self.cache_hits_total += 1
            elif cache_state == "miss":
                self.cache_misses_total += 1
            else:
                self.cache_bypassed_total += 1

            self.llm_input_tokens_total += input_tokens
            self.llm_output_tokens_total += output_tokens
            self.embedding_tokens_total += embedding_tokens
            self.total_cost_usd = round(self.total_cost_usd + cost_usd, 7)

            self.answered_queries_total += 1
            if is_refusal:
                self.refusal_responses_total += 1

            if fallback_used:
                self.fallback_activations_total += 1
            if degraded:
                self.degraded_responses_total += 1

            if stop_reason in (
                "max_steps_reached",
                "token_budget_exceeded",
                "cost_budget_exceeded",
                "request_timeout",
            ):
                self.agent_budget_stops_by_reason[stop_reason] = (
                    self.agent_budget_stops_by_reason.get(stop_reason, 0) + 1
                )

    def snapshot(self) -> Dict[str, Any]:
        """Повертає структурований зріз метрик за Чотирма Золотими Сигналами."""
        with self._lock:
            cache_eligible = self.cache_hits_total + self.cache_misses_total
            cache_hit_rate = round((self.cache_hits_total / cache_eligible * 100.0), 1) if cache_eligible > 0 else 0.0
            refusal_rate = (
                round((self.refusal_responses_total / self.answered_queries_total * 100.0), 1)
                if self.answered_queries_total > 0
                else 0.0
            )
            max_budget_util = max(self.key_budget_utilization_pct.values(), default=0.0)
            guardrail_blocks_total = sum(self.guardrail_blocks_by_type.values())

            stages_stats = {
                stage_name: _summary_stats(list(samples))
                for stage_name, samples in self._stage_samples.items()
            }

            return {
                "latency": {
                    "e2e": _summary_stats(list(self._e2e_ms)),
                    "ttft": _summary_stats(list(self._ttft_ms)),
                    "stages": stages_stats,
                },
                "traffic": {
                    "requests_total": self.requests_total,
                    "requests_by_endpoint": dict(self.requests_by_endpoint),
                    "sse_streams_total": self.sse_streams_total,
                    "jobs_submitted_total": self.jobs_submitted_total,
                    "jobs_completed_total": self.jobs_completed_total,
                    "cache": {
                        "hits_total": self.cache_hits_total,
                        "misses_total": self.cache_misses_total,
                        "bypassed_total": self.cache_bypassed_total,
                        "hit_rate_percent": cache_hit_rate,
                    },
                    "tokens": {
                        "llm_input_tokens_total": self.llm_input_tokens_total,
                        "llm_output_tokens_total": self.llm_output_tokens_total,
                        "embedding_tokens_total": self.embedding_tokens_total,
                    },
                    "total_cost_usd": round(self.total_cost_usd, 6),
                },
                "errors": {
                    "http_status_total": dict(self.http_status_total),
                    "provider_429_total": self.provider_429_total,
                    "provider_5xx_total": self.provider_5xx_total,
                    "provider_timeout_total": self.provider_timeout_total,
                    "fallback_activations_total": self.fallback_activations_total,
                    "degraded_responses_total": self.degraded_responses_total,
                    "guardrail_blocks_total": guardrail_blocks_total,
                    "guardrail_blocks_by_type": dict(self.guardrail_blocks_by_type),
                    "pii_masked_requests_total": self.pii_masked_requests_total,
                    "pii_entities_redacted_total": self.pii_entities_redacted_total,
                    "refusal_responses_total": self.refusal_responses_total,
                    "refusal_rate_percent": refusal_rate,
                    "jobs_failed_total": self.jobs_failed_total,
                },
                "saturation": {
                    "inflight_requests": self.inflight_requests,
                    "max_inflight_observed": self.max_inflight_observed,
                    "concurrency_utilization_percent": round(
                        (self.inflight_requests / max(1, self.max_concurrency_target)) * 100.0, 1
                    ),
                    "job_queue_depth": self.job_queue_depth,
                    "jobs_running": self.jobs_running,
                    "client_rate_limited_429_total": self.client_rate_limited_429_total,
                    "client_budget_exceeded_429_total": self.client_budget_exceeded_429_total,
                    "agent_budget_stops_by_reason": dict(self.agent_budget_stops_by_reason),
                    "max_key_daily_budget_utilization_percent": max_budget_util,
                    "key_daily_budget_utilization_percent": dict(self.key_budget_utilization_pct),
                },
            }

    def to_prometheus_text(self) -> str:
        """Експорт чотирьох сигналів у текстовому форматі Prometheus / OpenMetrics."""
        snap = self.snapshot()
        lat = snap["latency"]
        trf = snap["traffic"]
        err = snap["errors"]
        sat = snap["saturation"]

        lines = [
            "# HELP kyc_e2e_latency_p50_ms End-to-end request latency p50 in ms",
            "# TYPE kyc_e2e_latency_p50_ms gauge",
            f"kyc_e2e_latency_p50_ms {lat['e2e']['p50_ms']}",
            "# HELP kyc_e2e_latency_p99_ms End-to-end request latency p99 in ms",
            "# TYPE kyc_e2e_latency_p99_ms gauge",
            f"kyc_e2e_latency_p99_ms {lat['e2e']['p99_ms']}",
            "# HELP kyc_ttft_p50_ms Time to first token p50 in ms",
            "# TYPE kyc_ttft_p50_ms gauge",
            f"kyc_ttft_p50_ms {lat['ttft']['p50_ms']}",
            "# HELP kyc_ttft_p99_ms Time to first token p99 in ms",
            "# TYPE kyc_ttft_p99_ms gauge",
            f"kyc_ttft_p99_ms {lat['ttft']['p99_ms']}",
            "# HELP kyc_requests_total Total HTTP requests processed",
            "# TYPE kyc_requests_total counter",
            f"kyc_requests_total {trf['requests_total']}",
            "# HELP kyc_cache_hits_total Total Redis response cache hits",
            "# TYPE kyc_cache_hits_total counter",
            f"kyc_cache_hits_total {trf['cache']['hits_total']}",
            "# HELP kyc_total_cost_usd Cumulative LLM and embeddings cost in USD",
            "# TYPE kyc_total_cost_usd counter",
            f"kyc_total_cost_usd {trf['total_cost_usd']}",
            "# HELP kyc_provider_errors_total Upstream LLM provider errors by kind",
            "# TYPE kyc_provider_errors_total counter",
            f'kyc_provider_errors_total{{kind="429"}} {err["provider_429_total"]}',
            f'kyc_provider_errors_total{{kind="5xx"}} {err["provider_5xx_total"]}',
            f'kyc_provider_errors_total{{kind="timeout"}} {err["provider_timeout_total"]}',
            "# HELP kyc_fallback_activations_total Failover switches to backup LLM or degraded mode",
            "# TYPE kyc_fallback_activations_total counter",
            f"kyc_fallback_activations_total {err['fallback_activations_total']}",
            "# HELP kyc_guardrail_blocks_total Guardrail blocks by type",
            "# TYPE kyc_guardrail_blocks_total counter",
            f'kyc_guardrail_blocks_total{{type="input_injection"}} {err["guardrail_blocks_by_type"]["input_injection"]}',
            f'kyc_guardrail_blocks_total{{type="document_injection"}} {err["guardrail_blocks_by_type"]["document_injection"]}',
            f'kyc_guardrail_blocks_total{{type="output_compromised"}} {err["guardrail_blocks_by_type"]["output_compromised"]}',
            "# HELP kyc_refusal_rate_percent Share of 'I do not know' responses in percent",
            "# TYPE kyc_refusal_rate_percent gauge",
            f"kyc_refusal_rate_percent {err['refusal_rate_percent']}",
            "# HELP kyc_inflight_requests Current concurrent in-flight API requests",
            "# TYPE kyc_inflight_requests gauge",
            f"kyc_inflight_requests {sat['inflight_requests']}",
            "# HELP kyc_job_queue_depth Pending background jobs in Redis queue",
            "# TYPE kyc_job_queue_depth gauge",
            f"kyc_job_queue_depth {sat['job_queue_depth']}",
            "# HELP kyc_max_key_daily_budget_utilization_percent Highest API key daily budget utilization %",
            "# TYPE kyc_max_key_daily_budget_utilization_percent gauge",
            f"kyc_max_key_daily_budget_utilization_percent {sat['max_key_daily_budget_utilization_percent']}",
        ]
        return "\n".join(lines) + "\n"

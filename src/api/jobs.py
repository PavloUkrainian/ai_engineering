"""
Персистентна черга довгих фонових задач у Redis + асинхронний Worker (`POST /jobs` -> 202, `GET /jobs/{id}`).

Чому обрано Redis-backed Queue + Worker замість FastAPI `BackgroundTasks`:
- `BackgroundTasks` зберігає задачі виключно в оперативній пам'яті HTTP-воркера: при перезапуску контейнера
  (`docker compose restart`, деплої нової версії або OOM) усі задачі в черзі й у процесі виконання безслідно зникають,
  а `GET /jobs/{id}` повертає 404.
- Черга у Redis (`kyc_jobs:queue` + стан `kyc_jobs:state:{id}` + множина активних `kyc_jobs:running`) переживає перезапуск API:
  1) Задачі у статусі `queued` залишаються в списку Redis (AOF) і автоматично підхоплюються воркером після рестарту.
  2) Задачі, які були у статусі `running` безпосередньо в момент аварійного рестарту процесу, виявляються під час
     стартової процедури `recover_interrupted_jobs()` і переводяться у прозорий статус `failed_interrupted`
     (або безпечно перепоставляються в чергу, оскільки фонові пакетні аудити не виконують мутацій без HITL).
"""

import asyncio
import json
import logging
import uuid
from typing import Any, Dict, List, Optional

from src.api.async_runtime import AsyncComplianceOrchestrator
from src.api.redis_layer import RedisRateLimiterAndBudget, hash_api_key
from src.guardrails.pii import PIIGuard
from src.observability.metrics import MetricsCollector
from src.observability.tracing import ProductionTrace, TraceStore, utc_now_iso

logger = logging.getLogger(__name__)


class RedisJobManager:
    """Менеджер фонових пакетних задач у Redis із вбудованим async worker та відновленням після рестарту."""

    QUEUE_KEY = "kyc_jobs:queue"
    RUNNING_SET_KEY = "kyc_jobs:running"
    STATE_PREFIX = "kyc_jobs:state:"

    def __init__(
        self,
        redis_client: Any,
        orchestrator: AsyncComplianceOrchestrator,
        rate_limiter: Optional[RedisRateLimiterAndBudget] = None,
        metrics: Optional[MetricsCollector] = None,
        trace_store: Optional[TraceStore] = None,
        job_ttl_seconds: int = 86400,
        poll_interval_seconds: float = 0.05,
    ):
        self.redis = redis_client
        self.orchestrator = orchestrator
        self.rate_limiter = rate_limiter
        self.metrics = metrics
        self.trace_store = trace_store
        self.job_ttl_seconds = job_ttl_seconds
        self.poll_interval_seconds = poll_interval_seconds
        self._worker_task: Optional[asyncio.Task] = None
        self._stop_event = asyncio.Event()

    def _state_key(self, job_id: str) -> str:
        return f"{self.STATE_PREFIX}{job_id}"

    async def recover_interrupted_jobs(self) -> int:
        """
        Викликається при старті сервера (`lifespan`): знаходить задачі, що залишились у `kyc_jobs:running`
        після раптового перезапуску процесу, і переводить їх у чесний стан `failed_interrupted`.
        Задачі у `kyc_jobs:queue` при цьому зберігаються і будуть оброблені штатно.
        """
        orphaned_ids = await self.redis.smembers(self.RUNNING_SET_KEY)
        recovered = 0
        for raw_id in orphaned_ids:
            job_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
            raw_state = await self.redis.get(self._state_key(job_id))
            if raw_state:
                state = json.loads(raw_state)
                if state.get("status") == "running":
                    state["status"] = "failed_interrupted"
                    state["updated_at"] = utc_now_iso()
                    state["error"] = (
                        "Виконання задачі перервано перезапуском сервера під час обробки. "
                        "Частково оброблені результати збережено; ви можете безпечно повторити задачу."
                    )
                    await self.redis.set(
                        self._state_key(job_id),
                        json.dumps(PIIGuard.redact_structure(state), ensure_ascii=False),
                        ex=self.job_ttl_seconds,
                    )
                    recovered += 1
            await self.redis.srem(self.RUNNING_SET_KEY, job_id)
        await self._sync_saturation_metrics()
        return recovered

    async def start_worker(self) -> None:
        await self.recover_interrupted_jobs()
        self._stop_event.clear()
        if self._worker_task is None or self._worker_task.done():
            self._worker_task = asyncio.create_task(self._worker_loop(), name="kyc-redis-job-worker")

    async def stop_worker(self) -> None:
        self._stop_event.set()
        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None

    async def _sync_saturation_metrics(self) -> None:
        if self.metrics is None:
            return
        try:
            q_len = int(await self.redis.llen(self.QUEUE_KEY))
            run_len = int(await self.redis.scard(self.RUNNING_SET_KEY))
            self.metrics.set_job_saturation(queue_depth=q_len, running=run_len)
        except Exception:
            pass

    async def enqueue_job(
        self,
        api_key: str,
        queries: List[str],
        user_id: str,
        caller_group: str,
        prompt_version: str,
    ) -> Dict[str, Any]:
        job_id = f"job_{uuid.uuid4().hex[:12]}"
        now_iso = utc_now_iso()
        masked_queries = [PIIGuard.mask_text(q) for q in queries]

        record = {
            "job_id": job_id,
            "owner_key_hash": hash_api_key(api_key),
            "api_key_prefix": api_key[:6],
            "status": "queued",
            "progress_completed": 0,
            "progress_total": len(masked_queries),
            "created_at": now_iso,
            "updated_at": now_iso,
            "user_id": user_id,
            "caller_group": caller_group,
            "prompt_version": prompt_version,
            "masked_queries": masked_queries,
            "total_tokens": 0,
            "total_cost_usd": 0.0,
            "results": [],
            "error": None,
        }

        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(self._state_key(job_id), json.dumps(record, ensure_ascii=False), ex=self.job_ttl_seconds)
            pipe.rpush(self.QUEUE_KEY, job_id)
            await pipe.execute()

        if self.metrics is not None:
            self.metrics.jobs_submitted_total += 1
        await self._sync_saturation_metrics()
        return record

    async def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        raw = await self.redis.get(self._state_key(job_id))
        if not raw:
            return None
        return json.loads(raw)

    async def process_one_from_queue(self, api_key_for_accounting: Optional[str] = None) -> bool:
        """Бере одну задачу з Redis-черги і виконує її повністю. Повертає True, якщо задачу оброблено."""
        raw_id = await self.redis.lpop(self.QUEUE_KEY)
        if not raw_id:
            return False

        job_id = raw_id.decode("utf-8") if isinstance(raw_id, bytes) else str(raw_id)
        raw_state = await self.redis.get(self._state_key(job_id))
        if not raw_state:
            await self._sync_saturation_metrics()
            return False

        state = json.loads(raw_state)
        state["status"] = "running"
        state["updated_at"] = utc_now_iso()
        await self.redis.sadd(self.RUNNING_SET_KEY, job_id)
        await self.redis.set(self._state_key(job_id), json.dumps(state, ensure_ascii=False), ex=self.job_ttl_seconds)
        await self._sync_saturation_metrics()

        try:
            for q_text in state.get("masked_queries", []):
                outcome = await self.orchestrator.execute_query(
                    raw_query=q_text,
                    user_id=state.get("user_id", "analyst_default"),
                    caller_group=state.get("caller_group", "tier1_kyc"),
                    prompt_version=state.get("prompt_version", "v3"),
                    human_approved=None,  # Фонові задачі ніколи не мають автоматичного дозволу на побічні дії!
                )

                if self.trace_store is not None:
                    self.trace_store.record(
                        ProductionTrace(
                            trace_id=outcome.trace_id,
                            timestamp=utc_now_iso(),
                            endpoint="JOB /jobs",
                            api_key_prefix=state.get("api_key_prefix", "job"),
                            caller_group=state.get("caller_group", "tier1_kyc"),
                            masked_query=outcome.masked_query,
                            masked_answer_preview=outcome.answer[:300],
                            status=outcome.status,
                            stop_reason=outcome.stop_reason,
                            model_used=outcome.model_used,
                            prompt_version=outcome.prompt_version,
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

                item_toks = (
                    outcome.cost_breakdown.llm_input_tokens
                    + outcome.cost_breakdown.llm_output_tokens
                    + outcome.cost_breakdown.embedding_tokens
                )
                state["total_tokens"] += item_toks
                state["total_cost_usd"] = round(state["total_cost_usd"] + outcome.cost_breakdown.total_cost_usd, 7)
                state["progress_completed"] += 1
                state["results"].append(
                    {
                        "trace_id": outcome.trace_id,
                        "masked_query": outcome.masked_query,
                        "answer": outcome.answer,
                        "status": outcome.status,
                        "stop_reason": outcome.stop_reason,
                        "tools_called": outcome.tools_called,
                        "citations": outcome.citations,
                        "latency_e2e_ms": outcome.latency_breakdown.total_e2e_ms,
                        "cost_usd": outcome.cost_breakdown.total_cost_usd,
                    }
                )
                state["updated_at"] = utc_now_iso()
                await self.redis.set(
                    self._state_key(job_id),
                    json.dumps(PIIGuard.redact_structure(state), ensure_ascii=False),
                    ex=self.job_ttl_seconds,
                )

            state["status"] = "completed"
            state["updated_at"] = utc_now_iso()
            await self.redis.set(
                self._state_key(job_id),
                json.dumps(PIIGuard.redact_structure(state), ensure_ascii=False),
                ex=self.job_ttl_seconds,
            )
            if self.metrics is not None:
                self.metrics.jobs_completed_total += 1
        except Exception as exc:
            logger.exception("Помилка виконання фонової задачі %s: %s", job_id, exc)
            state["status"] = "failed"
            state["error"] = PIIGuard.mask_text(str(exc))
            state["updated_at"] = utc_now_iso()
            await self.redis.set(
                self._state_key(job_id),
                json.dumps(PIIGuard.redact_structure(state), ensure_ascii=False),
                ex=self.job_ttl_seconds,
            )
            if self.metrics is not None:
                self.metrics.jobs_failed_total += 1
        finally:
            await self.redis.srem(self.RUNNING_SET_KEY, job_id)
            await self._sync_saturation_metrics()

        return True

    async def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                processed = await self.process_one_from_queue()
                if not processed:
                    await asyncio.sleep(self.poll_interval_seconds)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                logger.warning("Помилка циклу фонового воркера: %s", exc)
                await asyncio.sleep(0.25)

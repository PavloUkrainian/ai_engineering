"""
Шар Redis для продакшн-шлюзу (Крок 1 ДЗ 4):
1. `RedisResponseCache`:
   - Ключ кешу враховує УСЕ, від чого залежить відповідь:
     `(normalized_masked_query, model_name, prompt_version, tools_version, prompt_and_tools_content_sha256, caller_group, corpus_hash)`.
   - Має явний `TTL` (`CACHE_TTL_SECONDS`, за замовчуванням 3600 с).
   - Помилки, деградації, блоки guardrails, побічні дії та live-дані реєстру KYC/санкцій НІКОЛИ не кешуються.
   - Зберігає лише замасковані від PII структури (`PIIGuard.redact_structure`).
2. `RedisRateLimiterAndBudget`:
   - Ліміт запитів на API-ключ за вікно часу: `INCR` та `EXPIRE` виконуються **в одній атомарній транзакції Redis (`MULTI`/`EXEC`)**.
   - При перевищенні повертає рішення для `HTTP 429` із точним `Retry-After` у секундах.
   - Добовий бюджет на API-ключ одночасно у **токенах** (`DAILY_TOKEN_BUDGET_PER_KEY`) та у **грошах USD** (`DAILY_USD_BUDGET_PER_KEY`),
     спільний для синхронних HTTP-запитів (`/query`, `/query/stream`, `/extract`) та фонових задач (`/jobs`).
3. `RedisHITLApprovalStore`:
   - Одноразові токени підтвердження дії людиною (`approval_token` з TTL), криптографічно прив'язані до власника ключа,
     користувача, імені інструмента та канонічного SHA-256 відбитка запропонованих параметрів дії.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
import time
from typing import Any, Dict, Optional, Tuple
import uuid

from src.guardrails.pii import PIIGuard


def normalize_query_for_cache(masked_query: str) -> str:
    """Нормалізує запит (нижній регістр, схлопування пробілів та кінцевої пунктуації) для стабільного ключа кешу."""
    lowered = masked_query.strip().lower()
    collapsed = re.sub(r"\s+", " ", lowered)
    return collapsed.rstrip(" ?!.")


def compute_prompt_and_corpus_fingerprint(prompt_version: str, tools_version: str) -> str:
    """
    Обчислює SHA-256 від вмісту файлів промпту, описів інструментів та маніфесту корпусу.
    Гарантує автоматичну інвалідацію кешу після будь-якої правки тексту промпту чи оновлення корпусу!
    """
    hasher = hashlib.sha256()
    hasher.update(f"p_ver={prompt_version}|t_ver={tools_version}|".encode("utf-8"))

    p_path = Path("prompts") / (f"agent_{prompt_version}.txt" if not prompt_version.startswith("agent_") else f"{prompt_version}.txt")
    t_path = Path("prompts") / (f"tools_{tools_version}.json" if not tools_version.startswith("tools_") else f"{tools_version}.json")
    m_path = Path("data/manifest.json")

    for fp in (p_path, t_path, m_path):
        if fp.exists():
            hasher.update(fp.read_bytes())
        else:
            hasher.update(b"missing")
    return hasher.hexdigest()[:16]


def hash_api_key(api_key: str) -> str:
    """Незворотний хеш API-ключа для ключів у Redis (щоб сирі ключі ніколи не світилися в `KEYS *`)."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()[:16]


class RedisResponseCache:
    """Версіонований кеш відповідей у Redis з TTL та резервним stale-ключем для failover."""

    def __init__(
        self,
        redis_client: Any,
        ttl_seconds: int = 3600,
        stale_failover_ttl_seconds: int = 86400,
        namespace: str = "kyc_cache",
    ):
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.stale_failover_ttl_seconds = stale_failover_ttl_seconds
        self.namespace = namespace

    def build_cache_key(
        self,
        masked_query: str,
        model_name: str,
        prompt_version: str,
        tools_version: str,
        caller_group: str,
        prompt_content_override: Optional[str] = None,
    ) -> str:
        norm_q = normalize_query_for_cache(masked_query)
        if prompt_content_override is not None:
            fp = hashlib.sha256(prompt_content_override.encode("utf-8")).hexdigest()[:16]
        else:
            fp = compute_prompt_and_corpus_fingerprint(prompt_version, tools_version)

        raw_descriptor = json.dumps(
            {
                "q": norm_q,
                "model": model_name.strip().lower(),
                "prompt_ver": prompt_version,
                "tools_ver": tools_version,
                "fingerprint": fp,
                "group": caller_group,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        digest = hashlib.sha256(raw_descriptor.encode("utf-8")).hexdigest()[:28]
        return f"{self.namespace}:v1:{model_name}:{prompt_version}:{fp}:{caller_group}:{digest}"

    async def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        raw = await self.redis.get(cache_key)
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    async def get_stale_for_failover(self, cache_key: str) -> Optional[Dict[str, Any]]:
        raw = await self.redis.get(f"{cache_key}:stale")
        if not raw:
            return None
        try:
            return json.loads(raw)
        except Exception:
            return None

    async def set(self, cache_key: str, payload: Dict[str, Any], ttl_seconds: Optional[int] = None) -> None:
        """Зберігає ЛИШЕ успішні відповіді без PII з обов'язковим TTL."""
        if payload.get("status") not in ("completed", "cached"):
            return
        if payload.get("degraded") or payload.get("is_partial"):
            return

        eff_ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        safe_payload = PIIGuard.redact_structure(payload)
        serialized = json.dumps(safe_payload, ensure_ascii=False)

        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.set(cache_key, serialized, ex=eff_ttl)
            pipe.set(f"{cache_key}:stale", serialized, ex=max(eff_ttl, self.stale_failover_ttl_seconds))
            await pipe.execute()


@dataclass
class RateAndBudgetDecision:
    allowed: bool
    reason: str = "ok"  # ok | rate_limit_exceeded | daily_token_budget_exceeded | daily_usd_budget_exceeded
    retry_after_seconds: int = 0
    requests_in_window: int = 0
    max_requests_per_window: int = 0
    daily_tokens_used: int = 0
    daily_tokens_limit: int = 0
    daily_usd_used: float = 0.0
    daily_usd_limit: float = 0.0
    budget_utilization_percent: float = 0.0


class RedisRateLimiterAndBudget:
    """
    Атомарний Rate Limiter (`INCR` + `EXPIRE` в одній транзакції `MULTI`/`EXEC`)
    та добовий бюджет на API-ключ у токенах і USD.
    """

    def __init__(
        self,
        redis_client: Any,
        max_requests_per_window: int = 20,
        window_seconds: int = 60,
        daily_token_budget: int = 250_000,
        daily_usd_budget: float = 0.50,
    ):
        self.redis = redis_client
        self.max_requests_per_window = max_requests_per_window
        self.window_seconds = window_seconds
        self.daily_token_budget = daily_token_budget
        self.daily_usd_budget = daily_usd_budget

    @staticmethod
    def _seconds_until_utc_midnight(now_dt: Optional[datetime] = None) -> int:
        now = now_dt or datetime.now(timezone.utc)
        tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return max(1, int((tomorrow - now).total_seconds()))

    async def check_daily_budget_by_hash(
        self,
        key_hash: str,
        now_epoch: Optional[float] = None,
    ) -> RateAndBudgetDecision:
        """
        Перевіряє лише добовий бюджет (токени + USD) за `key_hash` без списання слота rate-limit.
        Використовується як при вхідному HTTP-запиті, так і перед кожним елементом фонової задачі `/jobs`.
        """
        now_ts = now_epoch if now_epoch is not None else time.time()
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        day_str = now_dt.strftime("%Y-%m-%d")

        tok_key = f"kyc_budget:tokens:{key_hash}:{day_str}"
        usd_key = f"kyc_budget:micro_usd:{key_hash}:{day_str}"

        raw_tok, raw_micro_usd = await self.redis.mget(tok_key, usd_key)
        used_tokens = int(raw_tok) if raw_tok is not None else 0
        used_usd = (int(raw_micro_usd) / 1_000_000.0) if raw_micro_usd is not None else 0.0

        tok_pct = (used_tokens / max(1, self.daily_token_budget)) * 100.0
        usd_pct = (used_usd / max(0.000001, self.daily_usd_budget)) * 100.0
        util_pct = round(max(tok_pct, usd_pct), 2)
        ttl_midnight = self._seconds_until_utc_midnight(now_dt)

        if used_tokens >= self.daily_token_budget:
            return RateAndBudgetDecision(
                allowed=False,
                reason="daily_token_budget_exceeded",
                retry_after_seconds=ttl_midnight,
                max_requests_per_window=self.max_requests_per_window,
                daily_tokens_used=used_tokens,
                daily_tokens_limit=self.daily_token_budget,
                daily_usd_used=round(used_usd, 6),
                daily_usd_limit=self.daily_usd_budget,
                budget_utilization_percent=util_pct,
            )

        if used_usd >= self.daily_usd_budget:
            return RateAndBudgetDecision(
                allowed=False,
                reason="daily_usd_budget_exceeded",
                retry_after_seconds=ttl_midnight,
                max_requests_per_window=self.max_requests_per_window,
                daily_tokens_used=used_tokens,
                daily_tokens_limit=self.daily_token_budget,
                daily_usd_used=round(used_usd, 6),
                daily_usd_limit=self.daily_usd_budget,
                budget_utilization_percent=util_pct,
            )

        return RateAndBudgetDecision(
            allowed=True,
            reason="ok",
            retry_after_seconds=0,
            max_requests_per_window=self.max_requests_per_window,
            daily_tokens_used=used_tokens,
            daily_tokens_limit=self.daily_token_budget,
            daily_usd_used=round(used_usd, 6),
            daily_usd_limit=self.daily_usd_budget,
            budget_utilization_percent=util_pct,
        )

    async def check_and_consume_request_slot(
        self,
        api_key: str,
        now_epoch: Optional[float] = None,
    ) -> RateAndBudgetDecision:
        """
        Перевіряє добовий бюджет (токени + USD) та атомарно інкрементує лічильник запитів вікна
        (`INCR` + `EXPIRE` в одній транзакції Redis).
        """
        now_ts = now_epoch if now_epoch is not None else time.time()
        key_hash = hash_api_key(api_key)

        # 1. Перевіряємо використаний за добу бюджет
        budget_decision = await self.check_daily_budget_by_hash(key_hash=key_hash, now_epoch=now_ts)
        if not budget_decision.allowed:
            return budget_decision

        # 2. Атомарний Rate Limit: INCR і EXPIRE в ОДНІЙ транзакції Redis (MULTI / EXEC)
        window_bucket = int(now_ts // self.window_seconds)
        rl_key = f"kyc_rl:{key_hash}:{window_bucket}"
        remaining_in_window = max(1, int(self.window_seconds - (now_ts % self.window_seconds)))

        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.incr(rl_key)
            pipe.expire(rl_key, self.window_seconds)
            tx_res = await pipe.execute()

        req_count = int(tx_res[0])
        if req_count > self.max_requests_per_window:
            return RateAndBudgetDecision(
                allowed=False,
                reason="rate_limit_exceeded",
                retry_after_seconds=remaining_in_window,
                requests_in_window=req_count,
                max_requests_per_window=self.max_requests_per_window,
                daily_tokens_used=budget_decision.daily_tokens_used,
                daily_tokens_limit=self.daily_token_budget,
                daily_usd_used=budget_decision.daily_usd_used,
                daily_usd_limit=self.daily_usd_budget,
                budget_utilization_percent=budget_decision.budget_utilization_percent,
            )

        return RateAndBudgetDecision(
            allowed=True,
            reason="ok",
            retry_after_seconds=0,
            requests_in_window=req_count,
            max_requests_per_window=self.max_requests_per_window,
            daily_tokens_used=budget_decision.daily_tokens_used,
            daily_tokens_limit=self.daily_token_budget,
            daily_usd_used=budget_decision.daily_usd_used,
            daily_usd_limit=self.daily_usd_budget,
            budget_utilization_percent=budget_decision.budget_utilization_percent,
        )

    async def record_token_and_cost_usage_by_hash(
        self,
        key_hash: str,
        tokens_used: int,
        cost_usd: float,
        now_epoch: Optional[float] = None,
    ) -> Tuple[int, float, float]:
        """
        Атомарно списує фактичні токени та вартість у мікродоларах із добового бюджету `key_hash` у Redis.
        Повертає `(new_tokens_used, new_usd_used, utilization_percent)`.
        """
        now_ts = now_epoch if now_epoch is not None else time.time()
        now_dt = datetime.fromtimestamp(now_ts, tz=timezone.utc)
        day_str = now_dt.strftime("%Y-%m-%d")

        tok_key = f"kyc_budget:tokens:{key_hash}:{day_str}"
        usd_key = f"kyc_budget:micro_usd:{key_hash}:{day_str}"
        micro_usd_delta = max(0, int(round(cost_usd * 1_000_000)))
        ttl_seconds = 86400 + 3600

        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.incrby(tok_key, max(0, int(tokens_used)))
            pipe.expire(tok_key, ttl_seconds)
            pipe.incrby(usd_key, micro_usd_delta)
            pipe.expire(usd_key, ttl_seconds)
            tx_res = await pipe.execute()

        new_tokens = int(tx_res[0])
        new_usd = round(int(tx_res[2]) / 1_000_000.0, 6)
        tok_pct = (new_tokens / max(1, self.daily_token_budget)) * 100.0
        usd_pct = (new_usd / max(0.000001, self.daily_usd_budget)) * 100.0
        util_pct = round(max(tok_pct, usd_pct), 2)
        return new_tokens, new_usd, util_pct

    async def record_token_and_cost_usage(
        self,
        api_key: str,
        tokens_used: int,
        cost_usd: float,
        now_epoch: Optional[float] = None,
    ) -> Tuple[int, float, float]:
        """Атомарно списує фактичні токени та вартість із добового бюджету API-ключа в Redis."""
        return await self.record_token_and_cost_usage_by_hash(
            key_hash=hash_api_key(api_key),
            tokens_used=tokens_used,
            cost_usd=cost_usd,
            now_epoch=now_epoch,
        )


def compute_hitl_action_fingerprint(tool_name: str, arguments: Dict[str, Any]) -> str:
    """Канонічний SHA-256 відбиток конкретної запропонованої дії та її параметрів."""
    safe_args = PIIGuard.redact_structure(arguments)
    canonical = json.dumps(
        {"tool_name": tool_name.strip(), "arguments": safe_args},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class RedisHITLApprovalStore:
    """
    Сховище одноразових токенів підтвердження дій людиною (HITL) у Redis з TTL.
    Прив'язує дозвіл оператора до конкретного користувача (`owner_key_hash` + `scoped_user_id`),
    конкретного інструмента (`tool_name`), точних запропонованих аргументів (`action_fingerprint`)
    та початкового запиту (`normalized_query`).
    """

    PREFIX = "kyc_hitl:pending:"
    CONSUMED_PREFIX = "kyc_hitl:consumed:"

    def __init__(self, redis_client: Any, ttl_seconds: int = 900):
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds

    def _pending_key(self, token: str) -> str:
        return f"{self.PREFIX}{token}"

    def _consumed_key(self, token: str) -> str:
        return f"{self.CONSUMED_PREFIX}{token}"

    async def create_pending_approval(
        self,
        owner_key_hash: str,
        scoped_user_id: str,
        caller_group: str,
        masked_query: str,
        tool_name: str,
        arguments: Dict[str, Any],
        tool_call_id: str = "call_hitl_1",
    ) -> Dict[str, Any]:
        token = f"hitl_{uuid.uuid4().hex[:24]}"
        safe_args = PIIGuard.redact_structure(arguments)
        fingerprint = compute_hitl_action_fingerprint(tool_name, safe_args)
        norm_q = normalize_query_for_cache(masked_query)
        now_iso = datetime.now(timezone.utc).isoformat()

        record = {
            "approval_token": token,
            "owner_key_hash": owner_key_hash,
            "scoped_user_id": scoped_user_id,
            "caller_group": caller_group,
            "normalized_query": norm_q,
            "masked_query": masked_query,
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "arguments": safe_args,
            "action_fingerprint": fingerprint,
            "created_at": now_iso,
            "expires_in_seconds": self.ttl_seconds,
        }
        await self.redis.set(
            self._pending_key(token),
            json.dumps(record, ensure_ascii=False),
            ex=self.ttl_seconds,
        )
        return record

    async def get_pending(self, token: str) -> Optional[Dict[str, Any]]:
        raw = await self.redis.get(self._pending_key(token))
        if not raw:
            return None
        return json.loads(raw)

    async def was_consumed(self, token: str) -> bool:
        return bool(await self.redis.exists(self._consumed_key(token)))

    async def consume_pending(self, token: str) -> Optional[Dict[str, Any]]:
        """Атомарно вилучає токен очікування і позначає його як уже використаний (захист від replay)."""
        p_key = self._pending_key(token)
        c_key = self._consumed_key(token)
        async with self.redis.pipeline(transaction=True) as pipe:
            pipe.get(p_key)
            pipe.delete(p_key)
            tx_res = await pipe.execute()
        raw = tx_res[0]
        if not raw or int(tx_res[1]) == 0:
            return None
        await self.redis.set(c_key, "1", ex=self.ttl_seconds)
        return json.loads(raw)

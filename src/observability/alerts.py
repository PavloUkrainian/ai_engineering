"""
Підсистема дієвих алертів (Actionable Alerting — Крок 4 ДЗ 4).

Замість «шумних» алертів на кожну поодиноку помилку реалізовано високосигнальний алерт із
ковзним вікном, мінімальним порогом вибірки та анти-спам cooldown:

1. `PrimaryLLMProviderDegraded` (`CRITICAL`):
   - Умова: за останні 5 хвилин (`window_seconds=300`) виконано >= `min_samples` (за замовчуванням 3) звернень до LLM,
     і частка збоїв основної моделі (`5xx`, `timeout`, `429`), що спричинили перехід на fallback/деградацію,
     становить >= `failure_rate_threshold` (`25%`), АБО зафіксовано >= 3 послідовних збоїв основної моделі поспіль.
   - Кому приходить: черговому інженеру AI Platform / SRE (`#fintech-kyc-alerts` / PagerDuty `docai-kyc-gateway`).
   - Що робити (Runbook): конкретні 3 кроки діагностики та перемикання circuit-breaker / квоти провайдера.
2. `ApiKeyDailyBudgetBurnCritical` (`WARNING`):
   - Умова: конкретний API-ключ вичерпав >= `90%` свого добового бюджету (USD або токенів).
   - Кому приходить: FinOps / власнику інтеграції для превентивного підняття квоти або зупинки циклу клієнта до 429.
"""

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple

from src.guardrails.pii import PIIGuard

logger = logging.getLogger(__name__)

DEFAULT_ALERTS_LOG_PATH = Path("logs/alerts.jsonl")


@dataclass
class AlertEvent:
    alert_id: str
    alert_name: str
    severity: str  # CRITICAL | WARNING
    fired_at: str
    recipient: str
    condition_summary: str
    observed_value: str
    runbook_action: str
    trace_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return PIIGuard.redact_structure(asdict(self))


class AlertManager:
    """Детектор дієвих алертів із ковзним вікном та захистом від повторного спаму (cooldown)."""

    def __init__(
        self,
        log_path: Optional[Path] = DEFAULT_ALERTS_LOG_PATH,
        window_seconds: float = 300.0,
        min_samples: int = 3,
        failure_rate_threshold: float = 0.25,
        consecutive_failures_threshold: int = 3,
        cooldown_seconds: float = 300.0,
        budget_warn_percent: float = 90.0,
        webhook_url: Optional[str] = None,
        webhook_timeout_seconds: float = 3.0,
        webhook_sync: bool = False,
    ):
        self.log_path = Path(log_path) if log_path is not None else None
        self.window_seconds = window_seconds
        self.min_samples = min_samples
        self.failure_rate_threshold = failure_rate_threshold
        self.consecutive_failures_threshold = consecutive_failures_threshold
        self.cooldown_seconds = cooldown_seconds
        self.budget_warn_percent = budget_warn_percent
        env_webhook = os.getenv("ALERT_WEBHOOK_URL", "").strip()
        self.webhook_url: Optional[str] = webhook_url if webhook_url is not None else (env_webhook or None)
        self.webhook_timeout_seconds = webhook_timeout_seconds
        self.webhook_sync = webhook_sync

        self._lock = threading.Lock()
        # Елементи вікна: (monotonic_ts, primary_failed_bool, error_reason)
        self._llm_outcomes: Deque[Tuple[float, bool, str]] = deque(maxlen=500)
        self._consecutive_primary_failures: int = 0
        self._last_fired_by_rule: Dict[str, float] = {}
        self._fired_alerts: List[AlertEvent] = []

    def _can_fire(self, dedup_key: str, now_mono: float) -> bool:
        last_ts = self._last_fired_by_rule.get(dedup_key)
        if last_ts is None:
            return True
        return (now_mono - last_ts) >= self.cooldown_seconds

    def _deliver_webhook(self, event: AlertEvent, payload: Dict[str, Any]) -> None:
        if not self.webhook_url:
            return
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.webhook_url,
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.webhook_timeout_seconds) as resp:
                status_code = getattr(resp, "status", resp.getcode())
                event.details["webhook_delivery"] = {
                    "delivered": 200 <= status_code < 300,
                    "status_code": status_code,
                    "url": self.webhook_url,
                }
                logger.info("Webhook-алерт %s доставлено (%s): HTTP %s", event.alert_id, self.webhook_url, status_code)
        except Exception as exc:
            event.details["webhook_delivery"] = {
                "delivered": False,
                "error": str(exc),
                "url": self.webhook_url,
            }
            logger.warning("Не вдалося доставити webhook-алерт %s на %s: %s", event.alert_id, self.webhook_url, exc)

    def _emit_alert(self, event: AlertEvent, dedup_key: str, now_mono: float) -> AlertEvent:
        self._last_fired_by_rule[dedup_key] = now_mono
        self._fired_alerts.append(event)

        payload = event.to_dict()
        logger.error(
            "🚨 [ALERT FIRED] %s (%s) -> %s | %s | Action: %s",
            event.alert_name,
            event.severity,
            event.recipient,
            event.observed_value,
            event.runbook_action,
        )
        if self.log_path is not None:
            try:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            except Exception as exc:
                logger.warning("Не вдалося записати алерт у лог-файл: %s", exc)
        if self.webhook_url:
            if self.webhook_sync:
                self._deliver_webhook(event, payload)
            else:
                threading.Thread(
                    target=self._deliver_webhook,
                    args=(event, payload),
                    daemon=True,
                ).start()
        return event

    def record_llm_outcome(
        self,
        primary_failed: bool,
        reason: str = "ok",
        trace_id: Optional[str] = None,
        fallback_succeeded: bool = False,
    ) -> Optional[AlertEvent]:
        """Реєструє результат звернення до основного LLM-провайдера та за потреби генерує дієвий алерт."""
        now_mono = time.monotonic()
        with self._lock:
            self._llm_outcomes.append((now_mono, primary_failed, reason))
            if primary_failed:
                self._consecutive_primary_failures += 1
            else:
                self._consecutive_primary_failures = 0

            # Очищення подій поза 5-хвилинним ковзним вікном
            cutoff = now_mono - self.window_seconds
            while self._llm_outcomes and self._llm_outcomes[0][0] < cutoff:
                self._llm_outcomes.popleft()

            total_in_window = len(self._llm_outcomes)
            failed_in_window = sum(1 for _, failed, _ in self._llm_outcomes if failed)
            fail_rate = (failed_in_window / total_in_window) if total_in_window > 0 else 0.0

            rate_breached = total_in_window >= self.min_samples and fail_rate >= self.failure_rate_threshold
            streak_breached = self._consecutive_primary_failures >= self.consecutive_failures_threshold

            if not primary_failed or (not rate_breached and not streak_breached):
                return None

            dedup_key = "PrimaryLLMProviderDegraded"
            if not self._can_fire(dedup_key, now_mono):
                return None

            reasons_counts: Dict[str, int] = {}
            for _, failed, r_str in self._llm_outcomes:
                if failed:
                    reasons_counts[r_str] = reasons_counts.get(r_str, 0) + 1

            alert = AlertEvent(
                alert_id=f"alrt_{uuid.uuid4().hex[:10]}",
                alert_name="PrimaryLLMProviderDegraded",
                severity="CRITICAL",
                fired_at=datetime.now(timezone.utc).isoformat(),
                recipient="PagerDuty: docai-kyc-oncall / Slack: #fintech-kyc-alerts",
                condition_summary=(
                    f"Частка збоїв основної LLM за {int(self.window_seconds)} с >= "
                    f"{int(self.failure_rate_threshold * 100)}% (min_samples={self.min_samples}) "
                    f"або >= {self.consecutive_failures_threshold} послідовних відмов"
                ),
                observed_value=(
                    f"failed={failed_in_window}/{total_in_window} ({fail_rate * 100:.1f}%), "
                    f"consecutive_failures={self._consecutive_primary_failures}, last_reason={reason}"
                ),
                runbook_action=(
                    "1) Перевірте GET /metrics (provider_5xx_total vs provider_429_total) та статус OpenAI API; "
                    "2) Якщо триває інцидент провайдера (>10 хв), увімкніть PRIMARY_CIRCUIT_OPEN=true у конфігурації "
                    "для прямого маршруту на FALLBACK_MODEL без очікування таймауту основної моделі; "
                    "3) Якщо домінує 429 — підвищте ліміт організації або зменште RATE_LIMIT_PER_MINUTE шумного ключа."
                ),
                trace_id=trace_id,
                details={
                    "window_seconds": self.window_seconds,
                    "total_calls_in_window": total_in_window,
                    "failed_calls_in_window": failed_in_window,
                    "failure_rate_percent": round(fail_rate * 100.0, 1),
                    "consecutive_primary_failures": self._consecutive_primary_failures,
                    "failure_reasons": reasons_counts,
                    "fallback_succeeded_on_trigger": fallback_succeeded,
                },
            )
            return self._emit_alert(alert, dedup_key=dedup_key, now_mono=now_mono)

    def check_key_budget_burn(
        self,
        api_key_prefix: str,
        utilization_percent: float,
        used_usd: float,
        limit_usd: float,
        trace_id: Optional[str] = None,
    ) -> Optional[AlertEvent]:
        """Алерт попередження про вичерпання >= 90% добового бюджету конкретного API-ключа."""
        if utilization_percent < self.budget_warn_percent:
            return None

        now_mono = time.monotonic()
        today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        dedup_key = f"ApiKeyDailyBudgetBurnCritical:{api_key_prefix}:{today_str}"

        with self._lock:
            if not self._can_fire(dedup_key, now_mono):
                return None

            alert = AlertEvent(
                alert_id=f"alrt_{uuid.uuid4().hex[:10]}",
                alert_name="ApiKeyDailyBudgetBurnCritical",
                severity="WARNING",
                fired_at=datetime.now(timezone.utc).isoformat(),
                recipient="Slack: #fintech-finops-alerts / API Key Owner",
                condition_summary=f"Використано >= {self.budget_warn_percent:.0f}% добового бюджету API-ключа",
                observed_value=(
                    f"key={api_key_prefix}*** використала {utilization_percent:.1f}% "
                    f"(${used_usd:.4f} із ${limit_usd:.4f} за добу {today_str})"
                ),
                runbook_action=(
                    "1) Перевірте логи trace за api_key_prefix на наявність нескінченного retry-циклу у клієнта; "
                    "2) За легітимного пікового навантаження погодьте тимчасове підвищення DAILY_BUDGET_USD."
                ),
                trace_id=trace_id,
                details={
                    "api_key_prefix": api_key_prefix,
                    "utilization_percent": round(utilization_percent, 2),
                    "used_usd": round(used_usd, 6),
                    "limit_usd": round(limit_usd, 6),
                },
            )
            return self._emit_alert(alert, dedup_key=dedup_key, now_mono=now_mono)

    def list_alerts(self, limit: int = 50) -> List[Dict[str, Any]]:
        with self._lock:
            items = [a.to_dict() for a in self._fired_alerts[-limit:]]
        return list(reversed(items))

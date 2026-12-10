"""
Пакет Observability (Крок 4 ДЗ 4):
- Структурований JSON-трейсинг зі спільним `trace_id`, розкладанням затримки та вартості по етапах;
- Метрики за Чотирма Золотими Сигналами (Latency, Traffic, Errors, Saturation) + Prometheus експорт;
- Дієві алерти з ковзним вікном, анти-спам cooldown та інструкцією реагування (Runbook).
"""

from src.observability.alerts import AlertEvent, AlertManager
from src.observability.metrics import MetricsCollector
from src.observability.tracing import (
    CostBreakdown,
    ProductionTrace,
    StageLatencyBreakdown,
    TraceStageSpan,
    TraceStore,
    utc_now_iso,
)

__all__ = [
    "AlertEvent",
    "AlertManager",
    "MetricsCollector",
    "CostBreakdown",
    "ProductionTrace",
    "StageLatencyBreakdown",
    "TraceStageSpan",
    "TraceStore",
    "utc_now_iso",
]

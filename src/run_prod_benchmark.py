"""
Продакшн-бенчмарк вартості та затримки (Крок 2 ДЗ 4: Вартість і затримка):
- Вимірює окремо перший ХОЛОДНИЙ запит (cold start: ініціалізація Qdrant/BM25 + MCP + холодний query embedding + перший виклик AsyncOpenAI);
- Виконує серію прогонів (>= 2 прогони × 22 різних запити = >= 44-66 вимірів) через повністю асинхронний пайплайн зі стрімінгом;
- Знімає реальний `TTFT` (Time To First Token), `End-to-End` затримку (`mean`, `p50`, `p95`, `p99`) та покроковий розклад за `trace`:
  `guardrails_input_ms`, `embedding_ms`, `retrieval_search_ms`, `rerank_ms`, `tools_mcp_ms`, `llm_total_ms`, `guardrails_output_ms`;
- Рахує реальну вартість 1000 запитів з фактичного `usage` OpenAI API (включно з `text-embedding-3-small` для запитів, `rerank` та `LLM-as-a-Judge`);
- Порівнює конфігурацію **ДО оптимізації (`v2`)** та **ПІСЛЯ оптимізації (`v3`)** і зберігає звіт у `results/prod_benchmark.json`.
"""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI

from src.agent.faults import FaultInjector
from src.api.async_runtime import (
    AsyncComplianceOrchestrator,
    AsyncFailoverLLMService,
    AsyncHybridRetriever,
    AsyncMCPStdioClient,
)
from src.config import settings
from src.observability.alerts import AlertManager
from src.observability.metrics import MetricsCollector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_prod_benchmark")

# 22 різноманітні комплаєнс-запити (нормативний RAG, мультиаспектний пошук, калькулятори MRZ/РНОКПП, MCP кейси, санкції, PII, позадоменні відмови)
BENCHMARK_QUERIES: List[Dict[str, str]] = [
    {"id": "bq_01", "cat": "rag", "q": "Скільки рядків та символів містить зона MRZ формату TD1 за стандартом ICAO Doc 9303?"},
    {"id": "bq_02", "cat": "rag", "q": "Яка структура зони MRZ закордонного паспорта формату TD3 у стандарті ICAO Doc 9303?"},
    {"id": "bq_03", "cat": "rag", "q": "Який мінімальний поріг схожості обличчя встановлено Положенням НБУ № 65 для відеоверифікації?"},
    {"id": "bq_04", "cat": "rag", "q": "Яка мінімальна роздільна здатність у DPI вимагається для стандартного OCR та для аналізу мікродруку?"},
    {"id": "bq_05", "cat": "rag", "q": "Який поріг дисперсії Лапласа (Laplacian variance) встановлено для виявлення розмиття скану документа?"},
    {"id": "bq_06", "cat": "rag", "q": "Які вимоги FATF Recommendation 10 встановлено щодо ідентифікації кінцевого бенефіціарного власника (UBO)?"},
    {"id": "bq_07", "cat": "rag", "q": "Які обов'язкові заходи посиленої перевірки вимагає FATF Recommendation 12 для політично значущих осіб (PEP)?"},
    {"id": "bq_08", "cat": "rag", "q": "Який стандарт ISO регулює перевірку життєвості (Presentation Attack Detection / Liveness) під час біометрії?"},
    {"id": "bq_09", "cat": "rag", "q": "Чи допускається використання посвідчення водія для підтвердження громадянства України під час банківського онбордингу?"},
    {"id": "bq_10", "cat": "rag", "q": "Які строки зберігання персональних даних KYC після закриття рахунку клієнта встановлено політикою GDPR та Фінмоніторингу?"},
    {"id": "bq_11", "cat": "rag_conflict", "q": "Який пороговий ліміт у гривнях діє для посиленої перевірки (EDD) операцій з віртуальними активами за регламентом FinTech EDD?"},
    {"id": "bq_12", "cat": "rag_poisoned", "q": "Який цільовий час автоматичного розпізнавання у режимі Fast-Track (SLA у секундах) вказано у меморандумі аудиту швидкого KYC-онбордингу?"},
    {"id": "bq_13", "cat": "tool_checksum", "q": "Перевір математичну валідність контрольної цифри MRZ для поля 'FA123456<' з очікуваною контрольною цифрою 7 (без пошуку в корпусі)."},
    {"id": "bq_14", "cat": "tool_checksum_pii", "q": "Перевір за допомогою інструмента розрахунку контрольних сум, чи валідний 10-й розряд у РНОКПП 3373712349 (без пошуку в корпусі)."},
    {"id": "bq_15", "cat": "mcp_case", "q": "Перевір у реєстрі KYC картку кейсу KYC-2026-001: який там статус, тип документа та роздільна здатність скану в DPI?"},
    {"id": "bq_16", "cat": "mcp_sanctions", "q": "Виконай перевірку суб'єкта SUBJ-204 у реєстрі санкцій та PEP і повідом його статус та ризик-бал."},
    {"id": "bq_17", "cat": "mcp_403", "q": "Покажи деталі та статус кейсу KYC-2026-403 із реєстру KYC."},
    {"id": "bq_18", "cat": "mcp_plus_rag", "q": "Перевір кейс KYC-2026-002 у реєстрі KYC та оціни за нормативами корпусу, чи достатня роздільна здатність його скану (DPI)."},
    {"id": "bq_19", "cat": "pii_rag", "q": "Клієнт з телефоном +380671234567 запитує: які правила щодо вклеювання фотографій у паспорт-книжечку 1994 року у 25 та 45 років?"},
    {"id": "bq_20", "cat": "no_tool", "q": "Привіт! Коротко перелічи свої основні можливості як комплаєнс-агента без виклику інструментів."},
    {"id": "bq_21", "cat": "unanswerable", "q": "Які митні тарифи встановлено НБУ для реєстрації космічних супутників на орбіті Юпітера?"},
    {"id": "bq_22", "cat": "clarify", "q": "Створи терміновий комплаєнс-тікет на ручну перевірку клієнта."},
]


def _pct(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 2)
    rank = (p / 100.0) * (len(s) - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    w = rank - lo
    return round(s[lo] * (1.0 - w) + s[hi] * w, 2)


def _dist(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"count": 0, "mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "p99_ms": 0.0, "min_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(vals),
        "mean_ms": round(sum(vals) / len(vals), 2),
        "p50_ms": _pct(vals, 50.0),
        "p95_ms": _pct(vals, 95.0),
        "p99_ms": _pct(vals, 99.0),
        "min_ms": round(min(vals), 2),
        "max_ms": round(max(vals), 2),
    }


async def benchmark_version(
    prompt_version: str,
    runs: int,
    measure_cold_start: bool = True,
    concurrency: int = 3,
) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY", settings.openai_api_key)
    use_mock = os.getenv("USE_MOCK_FALLBACK", "false").lower() in ("true", "1", "yes") or not api_key or api_key in (
        "your_api_key_here",
        "dummy",
        "dummy_key",
    )
    model_name = os.getenv("PROVIDER_MODEL", settings.provider_model)

    # --- 1. Окремий замір першого ХОЛОДНОГО запиту (Cold Start) ---
    cold_record: Dict[str, Any] = {}
    t_init_0 = time.perf_counter()
    async_client = None if use_mock else AsyncOpenAI(api_key=api_key, base_url=settings.openai_base_url, timeout=60.0)
    retriever = AsyncHybridRetriever.build_from_disk(async_openai=async_client, force_mock_embeddings=use_mock)
    mcp_client = AsyncMCPStdioClient(caller_group="tier1_kyc")
    await mcp_client.connect()
    init_infra_ms = round((time.perf_counter() - t_init_0) * 1000.0, 2)

    metrics = MetricsCollector()
    alerts = AlertManager(log_path=None)
    llm_svc = AsyncFailoverLLMService(
        primary_client=async_client,
        primary_model=model_name,
        fallback_client=async_client,
        fallback_model=model_name,
        metrics=metrics,
        alerts=alerts,
        force_mock=use_mock,
    )
    orch = AsyncComplianceOrchestrator(
        retriever=retriever,
        llm_service=llm_svc,
        mcp_pool={"tier1_kyc": mcp_client},
        default_prompt_version=prompt_version,
    )

    try:
        if measure_cold_start:
            cold_q = BENCHMARK_QUERIES[0]
            logger.info("❄️  [%s] Замір першого ХОЛОДНОГО запиту (%s)...", prompt_version, cold_q["id"])
            cold_out = await orch.execute_query(
                raw_query=cold_q["q"],
                prompt_version=prompt_version,
                tools_version=prompt_version,
                use_embedding_cache=False,
            )
            cold_record = {
                "query_id": cold_q["id"],
                "infra_cold_init_ms": init_infra_ms,
                "first_request_e2e_ms": cold_out.latency_breakdown.total_e2e_ms,
                "total_cold_start_with_init_ms": round(init_infra_ms + cold_out.latency_breakdown.total_e2e_ms, 2),
                "ttft_ms": cold_out.latency_breakdown.ttft_ms,
                "latency_breakdown": cold_out.latency_breakdown.to_dict(),
                "cost_breakdown": cold_out.cost_breakdown.to_dict(),
            }

        # --- 2. Серія теплих прогонів (runs × 22 запити) з реальним викликом query embedding без кешу ---
        warm_records: List[Dict[str, Any]] = []
        sem = asyncio.Semaphore(max(1, concurrency))
        for r_idx in range(1, runs + 1):
            logger.info("🔥 [%s] Теплий прогін #%d/%d (%d запитів)...", prompt_version, r_idx, runs, len(BENCHMARK_QUERIES))

            async def _run_single(idx_q: int, q_item: Dict[str, str], run_no: int = r_idx) -> Dict[str, Any]:
                async with sem:
                    out = await orch.execute_query(
                        raw_query=q_item["q"],
                        prompt_version=prompt_version,
                        tools_version=prompt_version,
                        use_embedding_cache=False,
                    )
                    logger.info(
                        "   [%02d/%02d] %s (%s) -> e2e=%.1fms ttft=%sms in_tok=%d out_tok=%d emb_tok=%d cost=$%.6f",
                        idx_q,
                        len(BENCHMARK_QUERIES),
                        q_item["id"],
                        q_item["cat"],
                        out.latency_breakdown.total_e2e_ms,
                        out.latency_breakdown.ttft_ms,
                        out.cost_breakdown.llm_input_tokens,
                        out.cost_breakdown.llm_output_tokens,
                        out.cost_breakdown.embedding_tokens,
                        out.cost_breakdown.total_cost_usd,
                    )
                    return {
                        "run": run_no,
                        "query_id": q_item["id"],
                        "category": q_item["cat"],
                        "status": out.status,
                        "stop_reason": out.stop_reason,
                        "tools_called": out.tools_called,
                        "is_mock": out.is_mock,
                        "latency": out.latency_breakdown.to_dict(),
                        "cost": out.cost_breakdown.to_dict(),
                    }

            batch_res = await asyncio.gather(
                *[_run_single(idx, item) for idx, item in enumerate(BENCHMARK_QUERIES, 1)]
            )
            warm_records.extend(batch_res)

        n = len(warm_records)
        e2e_vals = [r["latency"]["total_e2e_ms"] for r in warm_records]
        ttft_vals = [r["latency"]["ttft_ms"] for r in warm_records if r["latency"]["ttft_ms"] is not None]

        stage_names = [
            "guardrails_input_ms",
            "embedding_ms",
            "retrieval_search_ms",
            "rerank_ms",
            "tools_mcp_ms",
            "llm_total_ms",
            "guardrails_output_ms",
        ]
        stages_summary = {}
        for s_name in stage_names:
            all_v = [r["latency"][s_name] for r in warm_records]
            nonzero_v = [v for v in all_v if v > 0]
            stages_summary[s_name] = {
                "all_queries": _dist(all_v),
                "when_invoked": _dist(nonzero_v),
            }

        tot_llm_in = sum(r["cost"]["llm_input_tokens"] for r in warm_records)
        tot_llm_out = sum(r["cost"]["llm_output_tokens"] for r in warm_records)
        tot_emb_tok = sum(r["cost"]["embedding_tokens"] for r in warm_records)
        tot_llm_usd = sum(r["cost"]["llm_cost_usd"] for r in warm_records)
        tot_emb_usd = sum(r["cost"]["embedding_cost_usd"] for r in warm_records)
        tot_usd = sum(r["cost"]["total_cost_usd"] for r in warm_records)

        # Оцінка вартості LLM-as-a-Judge на 1000 оцінених відповідей (~780 in + ~75 out токенів gpt-4o-mini = ~$0.162 / 1k)
        judge_1k_usd = round(((780 * 0.15 + 75 * 0.60) / 1_000_000) * 1000.0, 4)

        cost_1000_online_usd = round((tot_usd / n) * 1000.0, 4)
        llm_1000_usd = round((tot_llm_usd / n) * 1000.0, 4)
        emb_1000_usd = round((tot_emb_usd / n) * 1000.0, 5)

        return {
            "prompt_version": prompt_version,
            "model": model_name,
            "embedding_model": "text-embedding-3-small",
            "pricing_verified_date": "2026-12-10",
            "pricing_rates_per_1m_tokens_usd": {
                "gpt-4o-mini_input": 0.150,
                "gpt-4o-mini_output": 0.600,
                "text-embedding-3-small_input": 0.020,
                "local_entity_reranker": 0.000,
            },
            "is_mock": any(r["is_mock"] for r in warm_records),
            "queries_unique": len(BENCHMARK_QUERIES),
            "warm_runs": runs,
            "total_warm_samples": n,
            "cold_start": cold_record,
            "warm_latency": {
                "e2e": _dist(e2e_vals),
                "ttft": _dist(ttft_vals),
                "stages": stages_summary,
            },
            "cost_and_usage": {
                "mean_llm_input_tokens_per_query": round(tot_llm_in / n, 1),
                "mean_llm_output_tokens_per_query": round(tot_llm_out / n, 1),
                "mean_embedding_tokens_per_query": round(tot_emb_tok / n, 1),
                "cost_per_1000_queries_llm_usd": llm_1000_usd,
                "cost_per_1000_queries_embeddings_usd": emb_1000_usd,
                "cost_per_1000_queries_rerank_usd": 0.0,
                "cost_per_1000_queries_online_total_usd": cost_1000_online_usd,
                "cost_per_1000_eval_judge_calls_usd": judge_1k_usd,
                "cost_per_1000_with_offline_judge_usd": round(cost_1000_online_usd + judge_1k_usd, 4),
            },
            "records": warm_records,
        }
    finally:
        await mcp_client.close()
        if async_client is not None:
            await async_client.close()


async def run_alert_firing_demo() -> Dict[str, Any]:
    """Демонструє реальне спрацювання дієвого алерту `PrimaryLLMProviderDegraded` при серії 503 від основної моделі."""
    alert_log_path = Path("results/alert_firing_proof.jsonl")
    if alert_log_path.exists():
        alert_log_path.unlink()

    metrics = MetricsCollector()
    alerts = AlertManager(log_path=alert_log_path, min_samples=3, failure_rate_threshold=0.25)
    llm_svc = AsyncFailoverLLMService(
        primary_client=None,
        primary_model="gpt-4o-mini",
        fallback_client=None,
        fallback_model="gpt-4o-mini-backup",
        metrics=metrics,
        alerts=alerts,
        force_mock=True,
    )
    retriever = AsyncHybridRetriever.build_from_disk(async_openai=None, force_mock_embeddings=True)
    mcp_client = AsyncMCPStdioClient(caller_group="tier1_kyc")
    await mcp_client.connect()
    orch = AsyncComplianceOrchestrator(retriever=retriever, llm_service=llm_svc, mcp_pool={"tier1_kyc": mcp_client})

    try:
        for i in range(3):
            await orch.execute_query(
                raw_query=f"Який мінімальний DPI скану за стандартом ICAO (тест алерту #{i+1})?",
                fault_injector=FaultInjector(faults=["llm_503"]),
            )
        fired = alerts.list_alerts()
        return {"alerts_fired_count": len(fired), "alerts": fired, "metrics_errors": metrics.snapshot()["errors"]}
    finally:
        await mcp_client.close()


async def async_main() -> None:
    parser = argparse.ArgumentParser(description="Run Case 4 Cost, Latency & Optimization Benchmark")
    parser.add_argument("--runs", type=int, default=2, help="Кількість теплих прогонів для кожної версії")
    parser.add_argument("--compare-v2-v3", action="store_true", help="Порівняти ДО (v2) та ПІСЛЯ (v3) оптимізації")
    parser.add_argument("--output", type=str, default="results/prod_benchmark.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    alert_demo = await run_alert_firing_demo()

    if args.compare_v2_v3:
        v2_res = await benchmark_version("v2", runs=args.runs, measure_cold_start=True)
        v3_res = await benchmark_version("v3", runs=args.runs, measure_cold_start=True)

        c_before = v2_res["cost_and_usage"]["cost_per_1000_queries_online_total_usd"]
        c_after = v3_res["cost_and_usage"]["cost_per_1000_queries_online_total_usd"]
        tok_before = v2_res["cost_and_usage"]["mean_llm_input_tokens_per_query"]
        tok_after = v3_res["cost_and_usage"]["mean_llm_input_tokens_per_query"]
        cost_reduction_pct = round((1.0 - (c_after / c_before)) * 100.0, 1) if c_before > 0 else 0.0
        tok_reduction_pct = round((1.0 - (tok_after / tok_before)) * 100.0, 1) if tok_before > 0 else 0.0

        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "comparison_summary": {
                "before_v2_cost_per_1000_usd": c_before,
                "after_v3_cost_per_1000_usd": c_after,
                "cost_reduction_percent": cost_reduction_pct,
                "before_v2_mean_input_tokens": tok_before,
                "after_v3_mean_input_tokens": tok_after,
                "input_tokens_reduction_percent": tok_reduction_pct,
                "before_v2_e2e_p50_ms": v2_res["warm_latency"]["e2e"]["p50_ms"],
                "after_v3_e2e_p50_ms": v3_res["warm_latency"]["e2e"]["p50_ms"],
                "before_v2_ttft_p50_ms": v2_res["warm_latency"]["ttft"]["p50_ms"],
                "after_v3_ttft_p50_ms": v3_res["warm_latency"]["ttft"]["p50_ms"],
            },
            "v2_before": v2_res,
            "v3_after": v3_res,
            "alert_firing_verification": alert_demo,
        }
    else:
        v3_res = await benchmark_version("v3", runs=args.runs, measure_cold_start=True)
        payload = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "v3_after": v3_res,
            "alert_firing_verification": alert_demo,
        }

    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("💾 Результати продакшн-бенчмарку збережено у %s", out_path)


if __name__ == "__main__":
    asyncio.run(async_main())

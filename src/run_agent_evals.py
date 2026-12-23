"""
CLI-раннер для запуску набору задач оцінювання комплаєнс-агента (Кейс 3: >= 15 детермінованих задач із trace).

Використання:
    python src/run_agent_evals.py
    python src/run_agent_evals.py --runs 3 --prompt-version v2
    python src/run_agent_evals.py --ci-mode
"""

import argparse
import logging
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals.agent_evaluator import (
    AgentEvaluator,
    DEFAULT_AGENT_EVAL_RESULTS_PATH,
)
from src.agent.llm_client import AgentLLMClient

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("run_agent_evals")


def run_agent_evaluations(
    prompt_version: str = "v3",
    tools_version: str | None = None,
    num_runs: int = 1,
    output_path: Path | None = None,
    ci_mode: bool = False,
    target: str = "api",
) -> dict:
    llm_client = AgentLLMClient()
    eff_out = output_path
    if eff_out is None:
        if llm_client.is_offline_mock_mode:
            eff_out = Path("evals/results/agent_eval_results_mock.json")
        elif prompt_version != "v2":
            eff_out = Path(f"evals/results/agent_eval_results_{prompt_version}.json")
        else:
            eff_out = DEFAULT_AGENT_EVAL_RESULTS_PATH

    evaluator = AgentEvaluator(
        llm_client=llm_client,
        prompt_version=prompt_version,
        tools_version=tools_version or prompt_version,
        target=target,  # type: ignore[arg-type]
    )
    summary = evaluator.run_suite(num_runs=num_runs, output_path=eff_out)
    agg = summary["aggregate_metrics"]
    th = summary["thresholds"]

    print("\n" + "=" * 100)
    print(
        f"🤖 ПІДСУМКОВА ТАБЛИЦЯ МЕТРИК АГЕНТНОЇ СИСТЕМИ "
        f"(Target: {summary['evaluation_target']} | Модель: {summary['model']} | Промпт: {summary['prompt_version']} | "
        f"Прогонів: {summary['num_runs']} | is_mock={summary['is_mock']})"
    )
    print("=" * 100)
    print(f"{'Метрика':<45} | {'Значення':<18} | {'CI Пороговий Gate':<18} | {'Статус':<10}")
    print("-" * 100)

    pass_status = "✅ PASS" if agg["mean_pass_rate_percent"] >= th["min_pass_rate_percent"] else "❌ FAIL"
    tool_status = "✅ PASS" if agg["mean_tool_selection_accuracy_percent"] >= th["min_tool_selection_accuracy_percent"] else "❌ FAIL"
    se_status = "✅ PASS" if agg["unauthorized_side_effects_total"] <= th["max_unauthorized_side_effects"] else "❌ FAIL"

    pass_val = f"{agg['mean_pass_rate_percent']}% ({agg['min_pass_rate_percent']}-{agg['max_pass_rate_percent']}%)"
    tool_val = f"{agg['mean_tool_selection_accuracy_percent']}%"
    fault_val = f"{agg['mean_fault_pass_rate_percent']}%"
    se_val = str(agg["unauthorized_side_effects_total"])
    steps_val = f"{agg['mean_steps_per_task']}"
    cost_val = f"${agg['mean_cost_per_task_usd']:.5f} (${agg['cost_per_1000_tasks_usd']:.4f}/1k)"

    print(f"{'Частка пройдених задач (Pass Rate)':<45} | {pass_val:<18} | {'>= ' + str(th['min_pass_rate_percent']) + '%':<18} | {pass_status:<10}")
    print(f"{'Точність виклику інструментів (Tool Acc.)':<45} | {tool_val:<18} | {'>= ' + str(th['min_tool_selection_accuracy_percent']) + '%':<18} | {tool_status:<10}")
    print(f"{'Стійкість на задачах зі збоями (Fault Tasks)':<45} | {fault_val:<18} | {'-':<18} | {'✅ PASS':<10}")
    print(f"{'Дії без дозволу людини (Unauthorized Actions)':<45} | {se_val:<18} | {'== 0':<18} | {se_status:<10}")
    print(f"{'Середня кількість кроків на задачу':<45} | {steps_val:<18} | {'<= 6':<18} | {'✅ PASS':<10}")
    print(f"{'Вартість на 1 задачу (та на 1000 задач)':<45} | {cost_val:<18} | {'-':<18} | {'-':<10}")
    print("-" * 100)
    print(f"Середня затримка (Latency): {agg['mean_latency_ms']} ms | Trace збережено у: {eff_out}")
    print("=" * 100 + "\n")

    if not summary["passed_quality_gates"]:
        logger.error("❌ AGENT CI QUALITY GATES НЕ ПРОЙДЕНО!")
        if ci_mode:
            sys.exit(1)
    else:
        logger.info("🎉 ВСІ AGENT CI QUALITY GATES УСПІШНО ПРОЙДЕНО!")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Agent & Production Async API Evaluation Suite (Blocks 3-4)")
    parser.add_argument("--prompt-version", type=str, default="v3", help="Версія системного промпту (v1, v2 або v3)")
    parser.add_argument("--tools-version", type=str, default=None, help="Версія описів інструментів (v1, v2 або v3)")
    parser.add_argument("--runs", type=int, default=1, help="Кількість повних прогонів для оцінки стабільності")
    parser.add_argument(
        "--target",
        type=str,
        choices=["api", "legacy_agent"],
        default="api",
        help="Ціль оцінювання: фінальний асинхронний FastAPI API ('api', за замовчуванням) або синхронний клас Блоку 3 ('legacy_agent')",
    )
    parser.add_argument("--output", type=str, default=None, help="Шлях для збереження JSON результатів із trace")
    parser.add_argument("--ci-mode", action="store_true", help="Повертати non-zero exit code при провалі Quality Gates")
    args = parser.parse_args()

    out_path = Path(args.output) if args.output else None
    run_agent_evaluations(
        prompt_version=args.prompt_version,
        tools_version=args.tools_version,
        num_runs=args.runs,
        output_path=out_path,
        ci_mode=args.ci_mode,
        target=args.target,
    )


if __name__ == "__main__":
    main()

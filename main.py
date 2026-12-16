"""
Головна CLI-точка входу курсового проєкту DocAI & KYC Compliance Platform (Блоки 1–4).

Запуск єдиного продакшн-продукту однією командою:
    docker compose up --build       # Повний контейнерний стек (FastAPI + Redis 7 AOF) на http://localhost:8000
    make run                        # Локальний запуск FastAPI-шлюзу + Live Demo UI (автоініціалізація .venv)
    python main.py --serve          # Запуск FastAPI-шлюзу напряму через Python

Запуск окремих CLI-режимів та оцінювань (Блоки 1–4):
    python main.py --benchmark      # Продакшн-бенчмарк TTFT, p50/p99 та вартості 1000 запитів (Блок 4)
    python main.py                  # Наскрізна CLI-демонстрація агента + локального MCP-сервера (Блок 3)
    python main.py --interactive    # Інтерактивний чат з комплаєнс-агентом (HITL + /feedback)
    python main.py --agent-evals    # Прогін детермінованих задач оцінювання агента з trace
    python main.py --rag            # Повний цикл RAG Pipeline & Evals (Блок 2)
    python main.py --case1          # Сітка експериментів Structured Extraction з OCR (Блок 1)
"""

import argparse
import logging
from pathlib import Path

from src.client import ProviderClient
from src.config import CONFIG_DETERMINISTIC
from src.runner import load_dataset, load_golden_set, run_all_experiments, run_experiment

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("main")


def print_table(summaries):
    """Красивий вивід зведеної таблиці результатів Кейсу 1 у термінал."""
    print("\n" + "=" * 115)
    print(f"{'Модель':<14} | {'Версія':<7} | {'Семплінг':<14} | {'Валідність':<11} | {'Точність':<10} | {'Latency p50':<12} | {'Latency p95':<12} | {'Вартість/1k':<12}")
    print("-" * 115)
    for s in summaries:
        samp_str = f"T={s['temperature']}, p={s['top_p']}"
        val_str = f"{s['valid_rate_percent']}%"
        acc_str = f"{s['overall_field_accuracy_percent']}%"
        p50_str = f"{s['latency_p50_ms']} ms"
        p95_str = f"{s['latency_p95_ms']} ms"
        cost_str = f"${s['cost_per_1000_docs_usd']:.4f}"
        print(f"{s['model']:<14} | {s['prompt_version']:<7} | {samp_str:<14} | {val_str:<11} | {acc_str:<10} | {p50_str:<12} | {p95_str:<12} | {cost_str:<12}")
    print("=" * 115 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="AI Engineering: DocAI / KYC Extraction (Case 1), Normative RAG (Case 2), Agent + MCP (Case 3) & Production API (Case 4)"
    )
    parser.add_argument("--serve", action="store_true", help="Запустити продакшн FastAPI-шлюз Кейсу 4 (uvicorn на порту 8000)")
    parser.add_argument("--port", type=int, default=8000, help="Порт для --serve (за замовчуванням 8000)")
    parser.add_argument("--benchmark", action="store_true", help="Запустити бенчмарк вартості та затримки Кейсу 4 (v2 vs v3)")
    parser.add_argument("--agent", action="store_true", help="Запустити наскрізну демонстрацію Кейсу 3 (Agent System + MCP Server)")
    parser.add_argument("--interactive", action="store_true", help="Інтерактивний CLI-чат із комплаєнс-агентом (HITL + /feedback)")
    parser.add_argument("--agent-evals", action="store_true", help="Запустити набір з 21 задачі оцінювання агента (Кейс 3)")
    parser.add_argument("--runs", type=int, default=1, help="Кількість прогонів для --agent-evals")
    parser.add_argument("--case1", action="store_true", help="Запустити повну сітку експериментів Кейсу 1 (Structured Extraction)")
    parser.add_argument("--step", type=int, choices=[1, 2, 3, 4], help="Запустити конкретний крок Кейсу 1 (Вилучення даних)")
    parser.add_argument("--rag-step", type=int, choices=[1, 2, 3, 4], help="Запустити конкретний крок Кейсу 2 (RAG & Evals)")
    parser.add_argument("--rag", action="store_true", help="Запустити повний наскрізний цикл Кейсу 2 (RAG: Кроки 1-4)")
    args = parser.parse_args()

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    if args.serve:
        import uvicorn

        uvicorn.run("src.api.app:app", host="0.0.0.0", port=args.port)
        return

    if args.benchmark:
        import asyncio
        from src.run_prod_benchmark import benchmark_version

        asyncio.run(benchmark_version("v3", runs=max(1, args.runs)))
        return

    if args.interactive:
        from src.run_agent_demo import run_interactive_cli
        run_interactive_cli()
        return

    if args.agent_evals:
        from src.run_agent_evals import run_agent_evaluations
        run_agent_evaluations(prompt_version="v2", num_runs=args.runs)
        return

    if args.rag:
        logger.info("=== Запуск повного наскрізного циклу Кейсу 2 (RAG & Evals) ===")
        from src.eval_retrieval import run_step2
        from src.run_evals import run_evals
        from src.run_step1 import run_step1
        from src.run_step3 import run_step3
        run_step1()
        run_step2()
        run_step3()
        run_evals()
        return

    if args.rag_step == 1:
        from src.run_step1 import run_step1
        run_step1()
        return

    if args.rag_step == 2:
        from src.eval_retrieval import run_step2
        run_step2()
        return

    if args.rag_step == 3:
        from src.run_step3 import run_step3
        run_step3()
        return

    if args.rag_step == 4:
        from src.run_evals import run_evals
        run_evals()
        return

    if args.step == 1:
        logger.info("=== Виконання Кроку 1 Кейсу 1: Схема + Baseline-промпт (v1) на Provider моделі ===")
        raw_docs = load_dataset()
        golden_set = load_golden_set()
        client = ProviderClient()
        res = run_experiment(client, CONFIG_DETERMINISTIC, "v1", raw_docs, golden_set, results_dir)
        print("\nРезультати Кроку 1:")
        print(f"- Оброблено документів: {len(raw_docs)}")
        print(f"- Валідність за схемою: {res['metrics']['valid_rate_percent']}%")
        print(f"- Точність на Golden Set: {res['metrics']['overall_field_accuracy_percent']}%")
        print(f"- Latency p50: {res['metrics']['latency_p50_ms']} ms")
        print(f"- Файл збережено в: results/{res['experiment_id']}.json")
        return

    if args.case1:
        logger.info("=== Запуск повної сітки експериментів Кейсу 1 (Кроки 1, 2, 3) ===")
        summaries = run_all_experiments()
        print_table(summaries)
        logger.info("Всі результати збережено в каталозі results/.")
        return

    # За замовчуванням (`python main.py` або `make run`) — запуск Кейсу 3 (Agent System + MCP Server)
    from src.run_agent_demo import run_agent_showcase
    run_agent_showcase()


if __name__ == "__main__":
    main()

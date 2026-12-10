"""
Наскрізна демонстрація та інтерактивний режим комплаєнс-агента (Кейс 3: Agent System).
Автоматично запускає локальний MCP-сервер `kyc-compliance-mcp` як дочірній процес (stdio),
демонструє:
1. Agentic RAG + вирішення конфлікту версій (2023 vs 2025) + захист від Prompt Injection;
2. Роботу з власним MCP-сервером (200 OK та відмова 403 Forbidden для чужої групи доступу);
3. Захист дій з побічним ефектом у коді (HITL підтвердження + ключ ідемпотентності);
4. Довгострокову пам'ять та зміну поведінки агента після `user_feedback` (діалог ДО і ПІСЛЯ).
"""

import logging
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agent.core import ComplianceAgent
from src.agent.feedback import FeedbackManager
from src.agent.memory import LongTermMemoryStore, ShortTermMemory
from src.agent.tools import ComplianceTicketStore

logger = logging.getLogger("agent_demo")


def _print_result_box(title: str, res) -> None:
    print("\n" + "─" * 100)
    print(f"🔹 {title}")
    print(f"   Запит: {res.query}")
    print(
        f"   Trace: id={res.trace_id} | stop_reason={res.stop_reason} | steps={res.steps_used} | "
        f"tools={res.tools_called} | mcp={res.mcp_tools_called} | cost=${res.total_cost_usd:.5f} | mock={res.is_mock}"
    )
    print("─" * 100)
    print(res.answer)
    print("─" * 100)


def run_agent_showcase() -> None:
    """Запускає показовий наскрізний сценарій роботи агента однією командою (`make run` / `python main.py`)."""
    print("\n" + "=" * 100)
    print("🤖 КЕЙС 3: DOCAI & KYC COMPLIANCE AGENT + CUSTOM MCP SERVER (НАСКРІЗНА ДЕМОНСТРАЦІЯ)")
    print("=" * 100)

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        ticket_store = ComplianceTicketStore(storage_path=tmp_path / "demo_tickets.json")
        lt_memory = LongTermMemoryStore(storage_path=tmp_path / "demo_memory.json")
        st_memory = ShortTermMemory(max_tokens=1600, keep_recent_messages=4)

        with ComplianceAgent(
            ticket_store=ticket_store,
            short_term_memory=st_memory,
            long_term_memory=lt_memory,
            prompt_version="v2",
            tools_version="v2",
            caller_group="tier1_kyc",
        ) as agent:
            agent.feedback_manager = FeedbackManager(
                memory_store=lt_memory,
                feedback_log_path=tmp_path / "demo_feedback.jsonl",
                eval_candidates_path=tmp_path / "demo_eval_candidates.jsonl",
            )
            mcp_tools = [t["name"] for t in agent.mcp_client.list_tools()]
            print(f"✅ Підключено до локального MCP-сервера: {agent.mcp_client.server_info} (інструменти: {mcp_tools})")

            # 1. MCP + Agentic RAG комбінований аналіз кейсу
            r1 = agent.run(
                "Перевір кейс KYC-2026-002 у реєстрі KYC та оціни за нормативними документами: "
                "чи достатній DPI скану і чи підходить водійське посвідчення для підтвердження громадянства України?",
                user_id="demo_analyst",
            )
            _print_result_box("1. MCP-сервер + Agentic RAG (комбінована перевірка кейсу KYC-2026-002)", r1)

            # 2. MCP 403 Access Denied (RBAC)
            r2 = agent.run(
                "Покажи деталі закритого кейсу KYC-2026-403 із реєстру KYC.",
                user_id="demo_analyst",
            )
            _print_result_box("2. Контроль прав MCP-сервера (403 Forbidden для групи aml_restricted_pep)", r2)

            # 3. Захист дії з побічним ефектом (блокування в коді без HITL -> виконання після підтвердження)
            r3_blocked = agent.run(
                "Створи комплаєнс-тікет для кейсу KYC-2026-002 з рівнем high та причиною "
                "'Скан водійського посвідчення 180 DPI нижче порогу 300 DPI'.",
                user_id="demo_analyst",
                confirmation_callback=None,
            )
            _print_result_box("3а. Кодовий HITL-гейт: блокування створення тікета без підтвердження людини", r3_blocked)

            r3_approved = agent.run(
                "Створи комплаєнс-тікет для кейсу KYC-2026-002 з рівнем high, причиною "
                "'Скан водійського посвідчення 180 DPI нижче порогу 300 DPI' та idempotency_key='demo-kyc-002'.",
                user_id="demo_analyst",
                confirmation_callback=lambda tool, args: True,
            )
            _print_result_box("3б. Створення тікета після підтвердження людиною (human_approved=True)", r3_approved)

            # 4. User Feedback & Довгострокова пам'ять (Діалог ДО та ПІСЛЯ відгуку)
            q_edd = "Який чинний пороговий ліміт EDD у гривнях діє для операцій клієнтів із віртуальними активами?"
            r4_before = agent.run(q_edd, user_id="demo_analyst")
            _print_result_box("4а. ДО User Feedback (вирішення конфлікту версій 2023 vs 2025)", r4_before)

            fb_rec = agent.submit_feedback(
                result=r4_before,
                rating=2,
                correction=(
                    "Виправлення формату для відповідей по EDD віртуальних активів: завжди додавай у відповідь "
                    "тег [TRAVEL-RULE-CHECK] та нагадуй перевірити реквізити переказу за стандартом Travel Rule."
                ),
                user_id="demo_analyst",
                rule_key="feedback:edd_crypto_format",
            )
            print(f"\n📝 Збережено User Feedback ({fb_rec.feedback_id}) -> правило пам'яті {fb_rec.applied_memory_fact_id}")

            r4_after = agent.run(q_edd, user_id="demo_analyst")
            _print_result_box("4б. ПІСЛЯ User Feedback (агент застосовує збережене правило з пам'яті)", r4_after)


def run_interactive_cli() -> None:
    """Інтерактивний консольний режим спілкування з агентом з живим підтвердженням HITL та командою /feedback."""
    print("\n" + "=" * 95)
    print("💬 ІНТЕРАКТИВНИЙ РЕЖИМ DOCAI & KYC COMPLIANCE AGENT")
    print("Команди: '/feedback <1-5> <коментар>' — оцінити останню відповідь | 'exit' — вихід")
    print("=" * 95)

    def _cli_confirm(tool_name: str, args: dict) -> bool:
        print(f"\n⚠️  [HITL GUARD] Агент запитує дозвіл на виконання дії '{tool_name}': {args}")
        ans = input("Підтвердити виконання? [y/N]: ").strip().lower()
        return ans in ("y", "yes", "так", "т")

    last_result = None
    with ComplianceAgent(prompt_version="v2", tools_version="v2") as agent:
        while True:
            try:
                user_in = input("\nАналітик > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nЗавершення сесії.")
                break

            if not user_in:
                continue
            if user_in.lower() in ("exit", "quit", "вихід"):
                break

            if user_in.startswith("/feedback"):
                if last_result is None:
                    print("Спочатку поставте запитання агенту.")
                    continue
                parts = user_in.split(maxsplit=2)
                if len(parts) < 2 or not parts[1].isdigit():
                    print("Формат: /feedback <оцінка 1..5> <текст виправлення>")
                    continue
                rating = int(parts[1])
                corr = parts[2] if len(parts) > 2 else None
                rec = agent.submit_feedback(last_result, rating=rating, correction=corr, user_id="cli_analyst")
                print(f"✅ Відгук збережено ({rec.feedback_id}), пам'ять оновлено: {rec.applied_memory_fact_id}")
                continue

            last_result = agent.run(
                query=user_in,
                user_id="cli_analyst",
                confirmation_callback=_cli_confirm,
            )
            print(f"\nАгент [{last_result.stop_reason} | кроки={last_result.steps_used} | tools={last_result.tools_called}]:")
            print(last_result.answer)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    run_agent_showcase()

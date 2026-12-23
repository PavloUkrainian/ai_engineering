"""
Обробка зворотного зв'язку користувача (`FeedbackManager`, Крок 3).

Механізм роботи:
1. Користувач оцінює відповідь агента (`rating` від 1 до 5) та/або надає текстове виправлення (`correction`).
2. Відгук записується у журнал аудиту `data/feedback_log.jsonl`.
3. Якщо відгук містить виправлення чи правило поведінки, `FeedbackManager` автоматично перетворює його на
   активний запис довгострокової пам'яті (`LongTermMemoryStore`, `source="user_feedback"`), який одразу
   підвантажується агентом у наступних запитах і змінює його відповідь.
4. Негативні оцінки (`rating <= 2`) з виправленням додатково зберігаються у `data/feedback_eval_candidates.jsonl`
   як кандидати для розширення регресійного набору задач `evals/`.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

from src.agent.memory import LongTermMemoryStore, MemoryFact

DEFAULT_FEEDBACK_LOG_PATH = Path("data/feedback_log.jsonl")
DEFAULT_EVAL_CANDIDATES_PATH = Path("data/feedback_eval_candidates.jsonl")


@dataclass
class FeedbackRecord:
    """Запис оцінки або виправлення відповіді користувачем."""
    feedback_id: str
    user_id: str
    trace_id: str
    query: str
    original_answer: str
    rating: int  # 1..5
    correction: Optional[str]
    applied_memory_fact_id: Optional[str]
    exported_to_eval_candidates: bool
    created_at: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class FeedbackManager:
    """Менеджер збору та застосування user feedback."""

    def __init__(
        self,
        memory_store: LongTermMemoryStore,
        feedback_log_path: Optional[Path] = None,
        eval_candidates_path: Optional[Path] = None,
    ):
        self.memory_store = memory_store
        self.feedback_log_path = Path(feedback_log_path or DEFAULT_FEEDBACK_LOG_PATH)
        self.eval_candidates_path = Path(eval_candidates_path or DEFAULT_EVAL_CANDIDATES_PATH)

    @staticmethod
    def _derive_rule_key(correction: str, explicit_key: Optional[str] = None) -> str:
        if explicit_key:
            return explicit_key.strip().lower()
        words = re.findall(r"[\w\u0400-\u04FF]{4,}", correction.lower())
        topic = "_".join(words[:3]) if words else hashlib.md5(correction.encode("utf-8")).hexdigest()[:8]
        return f"feedback:{topic}"

    def submit_feedback(
        self,
        user_id: str,
        query: str,
        original_answer: str,
        rating: int,
        correction: Optional[str] = None,
        rule_key: Optional[str] = None,
        trace_id: str = "manual",
    ) -> FeedbackRecord:
        """
        Приймає оцінку (1..5) та опціональне виправлення від користувача,
        оновлює довгострокову пам'ять і зберігає аудит/кандидатів для evals.
        """
        if not (1 <= int(rating) <= 5):
            raise ValueError("Оцінка rating має бути цілим числом від 1 до 5.")

        now_iso = datetime.now(timezone.utc).isoformat()
        fb_hash = hashlib.sha256(f"{user_id}:{trace_id}:{now_iso}".encode("utf-8")).hexdigest()[:12]
        feedback_id = f"fb_{fb_hash}"

        applied_fact: Optional[MemoryFact] = None
        clean_correction = correction.strip() if correction else None

        if clean_correction:
            from src.guardrails.injection import PromptInjectionGuard

            inj_scan = PromptInjectionGuard.scan_user_input(clean_correction)
            if inj_scan.blocked:
                raise ValueError(
                    f"Відгук відхилено політикою безпеки (виявлено спробу маніпуляції інструкціями у feedback: {inj_scan.reason})."
                )
            derived_key = self._derive_rule_key(clean_correction, explicit_key=rule_key)
            applied_fact = self.memory_store.upsert_fact(
                user_id=user_id,
                key=derived_key,
                content=clean_correction,
                category="feedback_rule",
                source="user_feedback",
            )

        exported_candidate = False
        if rating <= 2 and clean_correction:
            self.eval_candidates_path.parent.mkdir(parents=True, exist_ok=True)
            candidate_payload = {
                "candidate_id": f"cand_{fb_hash}",
                "from_feedback_id": feedback_id,
                "query": query,
                "rejected_answer": original_answer,
                "user_correction": clean_correction,
                "created_at": now_iso,
            }
            with open(self.eval_candidates_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(candidate_payload, ensure_ascii=False) + "\n")
            exported_candidate = True

        record = FeedbackRecord(
            feedback_id=feedback_id,
            user_id=user_id,
            trace_id=trace_id,
            query=query,
            original_answer=original_answer,
            rating=int(rating),
            correction=clean_correction,
            applied_memory_fact_id=applied_fact.fact_id if applied_fact else None,
            exported_to_eval_candidates=exported_candidate,
            created_at=now_iso,
        )

        self.feedback_log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.feedback_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")

        return record

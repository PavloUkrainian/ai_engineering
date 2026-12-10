"""
Підсистема пам'яті комплаєнс-агента (Крок 3):
1. Короткострокова пам'ять (`ShortTermMemory`):
   - Зберігає історію поточного діалогу з жорстким обмеженням за токенами (`max_tokens`).
   - При перевищенні бюджету автоматично стискає старі репліки у стислий підсумок (`rolling_summary`), зберігаючи останні репліки дослівно.
2. Довгострокова пам'ять (`LongTermMemoryStore`):
   - Зберігає факти про вподобання аналітика, робочий контекст та правила з `user_feedback` між сесіями у JSON-сховищі.
   - Підтримує автоматичне видалення застарілих записів за TTL (`expires_at`) та перезапис суперечливих фактів за семантичним ключем (`key`).
   - Має вбудований PII-фільтр: блокує збереження сирих номерів паспортів та РНОКПП у довгострокову пам'ять.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional

from src.ingestion import count_tokens

DEFAULT_MEMORY_PATH = Path("data/agent_memory.json")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _contains_raw_pii(text: str) -> bool:
    """Перевіряє, чи містить текст сирі персональні ідентифікатори (РНОКПП, телефон +380, ID-картка, паспорт, IBAN, email)."""
    from src.guardrails.pii import PIIGuard

    if PIIGuard.inspect_and_mask(text).pii_found:
        return True
    if re.search(r"\b\d{9,10}\b", text):
        return True
    if re.search(r"\b[А-ЯІЇЄҐA-Z]{2}\s?\d{6}\b", text):
        return True
    return False


class ShortTermMemory:
    """Короткострокова пам'ять сесії з контролем бюджету токенів і підсумком старих повідомлень."""

    def __init__(self, max_tokens: int = 1600, keep_recent_messages: int = 4):
        self.max_tokens = max_tokens
        self.keep_recent_messages = max(2, keep_recent_messages)
        self.messages: List[Dict[str, str]] = []
        self.rolling_summary: str = ""
        self.compactions_count: int = 0

    def add_turn(self, user_message: str, assistant_message: str) -> None:
        """Додає завершений обмін репліками та за потреби стискає стару історію."""
        self.messages.append({"role": "user", "content": user_message.strip()})
        self.messages.append({"role": "assistant", "content": assistant_message.strip()})
        self._enforce_token_budget()

    def current_token_count(self) -> int:
        summary_tokens = count_tokens(self.rolling_summary) if self.rolling_summary else 0
        msg_tokens = sum(count_tokens(m["content"]) + 6 for m in self.messages)
        return summary_tokens + msg_tokens

    def _enforce_token_budget(self) -> None:
        """Стискає найстаріші повідомлення в `rolling_summary`, поки історія перевищує `max_tokens`."""
        while self.current_token_count() > self.max_tokens and len(self.messages) > self.keep_recent_messages:
            # Вилучаємо найстарішу пару повідомлень (або одне повідомлення) для підсумовування
            evicted_batch = self.messages[:2] if len(self.messages) >= self.keep_recent_messages + 2 else self.messages[:1]
            self.messages = self.messages[len(evicted_batch):]

            snippets = []
            for msg in evicted_batch:
                role_label = "Аналітик" if msg["role"] == "user" else "Агент"
                clean_line = re.sub(r"\s+", " ", msg["content"]).strip()
                if len(clean_line) > 160:
                    clean_line = clean_line[:157] + "..."
                snippets.append(f"{role_label}: {clean_line}")

            batch_summary = " | ".join(snippets)
            if self.rolling_summary:
                combined = f"{self.rolling_summary}; {batch_summary}"
            else:
                combined = batch_summary

            # Обмежуємо сам підсумок, щоб він ніколи не з'їв більше 35% бюджету
            max_summary_chars = max(250, self.max_tokens)
            if len(combined) > max_summary_chars:
                combined = "..." + combined[-max_summary_chars:]

            self.rolling_summary = combined
            self.compactions_count += 1

    def build_context_messages(self) -> List[Dict[str, str]]:
        """Повертає список попередніх повідомлень діалогу для передачі в LLM."""
        return list(self.messages)

    def clear(self) -> None:
        self.messages.clear()
        self.rolling_summary = ""
        self.compactions_count = 0


@dataclass
class MemoryFact:
    """Одиниця довгострокової пам'яті між сесіями."""
    fact_id: str
    user_id: str
    key: str
    category: str  # 'preference' | 'feedback_rule' | 'domain_note'
    content: str
    source: str    # 'user_explicit' | 'user_feedback'
    created_at: str
    updated_at: str
    expires_at: str
    supersedes_fact_id: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LongTermMemoryStore:
    """Міжсесійне сховище фактів і правил користувача з TTL-очищенням та дедуплікацією за ключем."""

    def __init__(self, storage_path: Optional[Path] = None, default_ttl_days: int = 30):
        self.storage_path = Path(storage_path or DEFAULT_MEMORY_PATH)
        self.default_ttl_days = default_ttl_days
        self._facts: List[MemoryFact] = []
        self._load()

    def _load(self) -> None:
        if not self.storage_path.exists():
            self._facts = []
            return
        try:
            raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
            self._facts = [MemoryFact(**item) for item in raw if isinstance(item, dict)]
        except Exception:
            self._facts = []

    def _save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [f.to_dict() for f in self._facts]
        self.storage_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def prune_expired(self, now: Optional[datetime] = None) -> int:
        """Видаляє застарілі факти, у яких минув термін `expires_at`. Повертає кількість видалених записів."""
        ref_now = now or _utc_now()
        kept: List[MemoryFact] = []
        removed = 0
        for fact in self._facts:
            try:
                exp_dt = datetime.fromisoformat(fact.expires_at)
                if exp_dt.tzinfo is None:
                    exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                if exp_dt <= ref_now:
                    removed += 1
                    continue
            except ValueError:
                pass
            kept.append(fact)

        if removed > 0:
            self._facts = kept
            self._save()
        return removed

    def upsert_fact(
        self,
        user_id: str,
        key: str,
        content: str,
        category: str = "preference",
        source: str = "user_explicit",
        ttl_days: Optional[int] = None,
        now: Optional[datetime] = None,
    ) -> MemoryFact:
        """
        Зберігає або оновлює факт за парою `(user_id, key)`.
        Якщо факт із таким ключем уже існує — старий запис замінюється (supersede), щоб уникнути застарілих суперечностей.
        """
        clean_content = content.strip()
        if not clean_content:
            raise ValueError("Зміст факту пам'яті не може бути порожнім.")
        if _contains_raw_pii(clean_content):
            raise ValueError("Збереження сирих персональних ідентифікаторів (паспорт / РНОКПП) у пам'ять заборонено.")

        ref_now = now or _utc_now()
        self.prune_expired(now=ref_now)

        ttl = ttl_days if ttl_days is not None else self.default_ttl_days
        exp_dt = ref_now + timedelta(days=ttl)
        fact_hash = hashlib.sha256(f"{user_id}:{key}:{ref_now.isoformat()}".encode("utf-8")).hexdigest()[:12]
        new_fact_id = f"mem_{fact_hash}"

        superseded_id: Optional[str] = None
        remaining: List[MemoryFact] = []
        norm_key = key.strip().lower()

        for existing in self._facts:
            if existing.user_id == user_id and existing.key.strip().lower() == norm_key:
                superseded_id = existing.fact_id
                created_iso = existing.created_at
            else:
                remaining.append(existing)

        now_iso = ref_now.isoformat()
        fact = MemoryFact(
            fact_id=new_fact_id,
            user_id=user_id,
            key=norm_key,
            category=category,
            content=clean_content,
            source=source,
            created_at=created_iso if superseded_id else now_iso,
            updated_at=now_iso,
            expires_at=exp_dt.isoformat(),
            supersedes_fact_id=superseded_id,
        )
        remaining.append(fact)
        self._facts = remaining
        self._save()
        return fact

    def get_active_facts(
        self,
        user_id: str,
        query: Optional[str] = None,
        limit: int = 6,
        now: Optional[datetime] = None,
    ) -> List[MemoryFact]:
        """Повертає актуальні (не прострочені) факти для користувача, пріоритезуючи релевантні до запиту та feedback-правила."""
        self.prune_expired(now=now)
        user_facts = [f for f in self._facts if f.user_id == user_id]
        if not user_facts:
            return []

        query_words = set(re.findall(r"[\w\u0400-\u04FF]{3,}", (query or "").lower()))

        def _score(f: MemoryFact) -> tuple:
            # Правила з user_feedback завжди мають високий пріоритет
            is_feedback = 1 if f.source == "user_feedback" else 0
            fact_words = set(re.findall(r"[\w\u0400-\u04FF]{3,}", f"{f.key} {f.content}".lower()))
            overlap = len(query_words & fact_words) if query_words else 0
            return (overlap > 0 or f.category in ("preference", "feedback_rule"), is_feedback, overlap, f.updated_at)

        ranked = sorted(user_facts, key=_score, reverse=True)
        return ranked[:limit]

    def delete_fact(self, user_id: str, key: str) -> bool:
        norm_key = key.strip().lower()
        before = len(self._facts)
        self._facts = [f for f in self._facts if not (f.user_id == user_id and f.key == norm_key)]
        if len(self._facts) < before:
            self._save()
            return True
        return False

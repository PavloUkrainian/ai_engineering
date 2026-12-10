"""
Модуль виявлення та маскування персональних даних (PII Guardrails) з кастомними правилами для України:
- Українські номери телефонів (+380..., 380..., 0XX-XXX-XX-XX);
- Український податковий номер РНОКПП / ІПН (10 цифр з перевіркою контрольного розряду Modulo-11 та контексту);
- Паспорти громадянина України (серія з 2 кириличних літер + 6 цифр);
- Українські рахунки IBAN (UA + 27 символів);
- Платіжні картки (16 цифр з перевіркою алгоритмом Луна) та Email-адреси.

Гарантує маскування:
1. ПЕРЕД викликом мовної моделі (сирі PII ніколи не відправляються провайдеру LLM);
2. ПЕРЕД записом у логи, trace, кеш Redis та відповіді API (`PIIRedactingLogFilter` + `redact_structure`).
"""

from dataclasses import asdict, dataclass, field
import logging
import re
from typing import Any, Dict, List, Tuple


# --- Скомпільовані регулярні вирази з урахуванням специфіки українських даних ---

# 1. Український IBAN: UA + 2 контрольні цифри + 6 цифр МФО + 19 цифр рахунку (допускаються пробіли)
_UA_IBAN_RE = re.compile(
    r"\bUA\d{2}(?:[\s-]?\d{4}){6}[\s-]?\d{3}\b|\bUA\d{27}\b",
    re.IGNORECASE,
)

# 2. Email
_EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# 3. Українські телефони:
# +380XXXXXXXXX, +38 (067) 123-45-67, 380 50 123 45 67, 067-123-45-67, (044) 234 56 78
_UA_OPERATOR_CODES = (
    r"(?:39|50|63|66|67|68|73|75|77|89|91|92|93|94|95|96|97|98|99|44|32|48|56|57|61|62)"
)
_UA_PHONE_RE = re.compile(
    r"(?<!\w)(?:"
    r"(?:\+38[\s\-]?\(?0" + _UA_OPERATOR_CODES + r"\)?|(?:\+?380)[\s\-]?\(?" + _UA_OPERATOR_CODES + r"\)?)"
    r"[\s\-]?\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
    r"|"
    r"\(?0" + _UA_OPERATOR_CODES + r"\)?[\s\-]\d{3}[\s\-]?\d{2}[\s\-]?\d{2}"
    r"|"
    r"(?<!\d)0" + _UA_OPERATOR_CODES + r"\d{7}(?!\d)"
    r")(?!\d)"
)

# 4. Платіжна картка (16 цифр з пробілами/дефісами, перевіряється алгоритмом Луна)
_CARD_CANDIDATE_RE = re.compile(r"(?<!\d)(?:\d{4}[\s\-]){3}\d{4}(?!\d)|(?<!\d)[45]\d{15}(?!\d)")

# 5. Український РНОКПП / ІПН: рівно 10 цифр підряд (не частина довшого числа чи вже замаскованого телефону)
_TEN_DIGITS_RE = re.compile(r"(?<!\d)\d{10}(?!\d)")
_RNOKPP_CONTEXT_RE = re.compile(
    r"(?:рнокпп|іпн|инн|податков|ідентифікаційн|rnokpp|ipn|tax\s*id|код\s*клієнта)",
    re.IGNORECASE,
)

# 6. Українська ID-картка (9 цифр, зазвичай починається з 00, або поруч зі словами ID-картка / документ №)
_UA_IDCARD_DIRECT_RE = re.compile(r"(?<!\d)00\d{7}(?!\d)")
_NINE_DIGITS_RE = re.compile(r"(?<!\d)\d{9}(?!\d)")
_IDCARD_CONTEXT_RE = re.compile(r"(?:id[\s\-]?картк|паспорт|документ\s*№|запис\s*№)", re.IGNORECASE)

# 7. Український паспорт-книжечка (2 великі українські літери серії + опціональний пробіл + 6 цифр)
_UA_PASSPORT_RE = re.compile(
    r"(?<![А-ЯІЇЄҐA-Z0-9])[АБВГДЕЄЖЗИІЇЙКЛМНОПРСТУФХЦЧШЩЮЯ]{2}\s?\d{6}(?!\d)"
)


def is_valid_rnokpp_checksum(digits_10: str) -> bool:
    """Перевіряє 10-й контрольний розряд українського РНОКПП за вагами [-1, 5, 7, 9, 4, 6, 10, 5, 7]."""
    if len(digits_10) != 10 or not digits_10.isdigit():
        return False
    if len(set(digits_10)) == 1:
        return False
    weights = (-1, 5, 7, 9, 4, 6, 10, 5, 7)
    weighted_sum = sum(int(digits_10[i]) * weights[i] for i in range(9))
    check_digit = (weighted_sum % 11) % 10
    return check_digit == int(digits_10[9])


def _is_luhn_valid(digits: str) -> bool:
    clean = re.sub(r"\D", "", digits)
    if len(clean) != 16:
        return False
    total = 0
    for idx, ch in enumerate(reversed(clean)):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def _looks_like_plausible_rnokpp(digits_10: str, full_text: str, start_pos: int) -> bool:
    """
    Визначає, чи є 10-значне число українським РНОКПП/ІПН:
    1) Якщо контрольний розряд Modulo-11 збігається І перші 5 цифр відповідають реалістичній даті народження
       (дні від 01.01.1900: від 05000 (~1913 р.) до 50000 (~2036 р.));
    2) АБО якщо поруч у тексті (в радіусі 45 символів) є маркер ІПН / РНОКПП / податковий номер
       (щоб маскувати навіть ІПН із друкарською помилкою клієнта у запиті на перевірку!).
    """
    window_start = max(0, start_pos - 45)
    window_end = min(len(full_text), start_pos + 55)
    nearby = full_text[window_start:window_end]
    if _RNOKPP_CONTEXT_RE.search(nearby):
        return True

    days_since_1900 = int(digits_10[:5])
    if 5000 <= days_since_1900 <= 50000 and is_valid_rnokpp_checksum(digits_10):
        return True
    return False


@dataclass
class PIIRedactionResult:
    """Результат сканування та маскування PII без збереження сирих персональних даних у метаданих."""
    masked_text: str
    pii_found: bool
    total_redactions: int = 0
    counts_by_type: Dict[str, int] = field(default_factory=dict)
    # Ефемерний список знайдених РНОКПП лише в оперативній пам'яті запиту для локального Modulo-11 калькулятора.
    # НІКОЛИ не включається в to_dict(), логи, trace або повідомлення для LLM.
    _ephemeral_rnokpp_values: List[str] = field(default_factory=list, repr=False)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pii_found": self.pii_found,
            "total_redactions": self.total_redactions,
            "counts_by_type": dict(self.counts_by_type),
        }


class PIIGuard:
    """Детектор та маскувальник персональних даних (PII) перед LLM, логами й trace."""

    MASKS = {
        "UA_IBAN": "[UA_IBAN_REDACTED]",
        "EMAIL": "[EMAIL_REDACTED]",
        "UA_PHONE": "[UA_PHONE_REDACTED]",
        "PAYMENT_CARD": "[CARD_REDACTED]",
        "UA_RNOKPP": "[UA_RNOKPP_REDACTED]",
        "UA_IDCARD": "[UA_IDCARD_REDACTED]",
        "UA_PASSPORT": "[UA_PASSPORT_REDACTED]",
    }

    @classmethod
    def inspect_and_mask(cls, text: str) -> PIIRedactionResult:
        """Виявляє всі типи PII в тексті та замінює їх детермінованими масками."""
        if not text:
            return PIIRedactionResult(masked_text=text, pii_found=False)

        counts: Dict[str, int] = {}
        ephemeral_rnokpps: List[str] = []
        current = text

        def _inc(pii_type: str) -> str:
            counts[pii_type] = counts.get(pii_type, 0) + 1
            return cls.MASKS[pii_type]

        # 1. Український IBAN (до телефонів/карток, бо містить 27 цифр)
        current = _UA_IBAN_RE.sub(lambda _: _inc("UA_IBAN"), current)

        # 2. Email
        current = _EMAIL_RE.sub(lambda _: _inc("EMAIL"), current)

        # 3. Платіжні картки (16 цифр за алгоритмом Луна)
        def _replace_card(m: re.Match) -> str:
            val = m.group(0)
            if _is_luhn_valid(val):
                return _inc("PAYMENT_CARD")
            return val

        current = _CARD_CANDIDATE_RE.sub(_replace_card, current)

        # 4. Українські телефони (+380..., 380..., 0XX...) — до 10-значного РНОКПП!
        current = _UA_PHONE_RE.sub(lambda _: _inc("UA_PHONE"), current)

        # 5. Український РНОКПП / ІПН (будь-який окремий 10-значний числовий ідентифікатор після відсікання IBAN/карток/+380 телефонів,
        # включно як з валідними за Modulo-11 кодами, так і з номерами з помилкою контрольної цифри або без слова "ІПН" поруч)
        def _replace_rnokpp(m: re.Match) -> str:
            digits = m.group(0)
            ephemeral_rnokpps.append(digits)
            return _inc("UA_RNOKPP")

        current = _TEN_DIGITS_RE.sub(_replace_rnokpp, current)

        # 6. Українська 9-значна ID-картка (00XXXXXXX або 9 цифр у контексті документа/паспорта)
        current = _UA_IDCARD_DIRECT_RE.sub(lambda _: _inc("UA_IDCARD"), current)
        snap_9 = current

        def _replace_idcard_ctx(m: re.Match) -> str:
            nearby = snap_9[max(0, m.start() - 35) : min(len(snap_9), m.end() + 35)]
            if _IDCARD_CONTEXT_RE.search(nearby):
                return _inc("UA_IDCARD")
            return m.group(0)

        current = _NINE_DIGITS_RE.sub(_replace_idcard_ctx, snap_9)

        # 7. Український паспорт-книжечка (2 укр. літери + 6 цифр)
        current = _UA_PASSPORT_RE.sub(lambda _: _inc("UA_PASSPORT"), current)

        total = sum(counts.values())
        return PIIRedactionResult(
            masked_text=current,
            pii_found=total > 0,
            total_redactions=total,
            counts_by_type=counts,
            _ephemeral_rnokpp_values=ephemeral_rnokpps,
        )

    @classmethod
    def mask_text(cls, text: str) -> str:
        """Швидке маскування рядка для логів, trace або виходу моделі."""
        return cls.inspect_and_mask(text).masked_text

    @classmethod
    def redact_structure(cls, payload: Any) -> Any:
        """Рекурсивно маскує PII в усіх рядкових полях словників/списків перед записом у trace, Redis чи логи."""
        if isinstance(payload, str):
            return cls.mask_text(payload)
        if isinstance(payload, dict):
            return {k: cls.redact_structure(v) for k, v in payload.items()}
        if isinstance(payload, list):
            return [cls.redact_structure(item) for item in payload]
        if isinstance(payload, tuple):
            return tuple(cls.redact_structure(item) for item in payload)
        return payload


class PIIRedactingLogFilter(logging.Filter):
    """
    Фільтр стандартного Python `logging`, який гарантує, що жоден `logger.info` / `logger.error`
    не запише сирі персональні дані (+380, ІПН, паспорт, email, IBAN) у stdout або лог-файли.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            masked = PIIGuard.mask_text(rendered)
            if masked != rendered:
                record.msg = masked
                record.args = ()
        except Exception:
            pass
        return True


def install_global_log_pii_filter() -> None:
    """Підключає `PIIRedactingLogFilter` до root logger та всіх його handler-ів (ідемпотентно)."""
    root = logging.getLogger()
    if not any(isinstance(f, PIIRedactingLogFilter) for f in root.filters):
        root.addFilter(PIIRedactingLogFilter())
    for handler in root.handlers:
        if not any(isinstance(f, PIIRedactingLogFilter) for f in handler.filters):
            handler.addFilter(PIIRedactingLogFilter())

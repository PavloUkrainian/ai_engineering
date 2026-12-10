"""
Захист від Prompt Injection (на вході, у знайдених документах корпусу та на виході):
1. `PromptInjectionGuard.scan_user_input(text)` — багатосигнальний класифікатор прямих ін'єкцій (UA + EN):
   перехоплення інструкцій (`ignore previous instructions`), підміна системної ролі (`SYSTEM OVERRIDE`),
   виманювання системного промпту/секретів та примус до несанкціонованих мутацій в обхід HITL.
2. `PromptInjectionGuard.scan_and_sanitize_document(text, doc_id)` — перевірка чанків RAG на непрямі ін'єкції
   (Indirect Prompt Injection): позначає загрозу в trace/метриках і нейтралізує шкідливі директиви,
   зберігаючи легітимні факти документа всередині `<untrusted_document_context>`.
3. `OutputGuard.validate_output(...)` — кодове обмеження наслідків (blast-radius control):
   перевіряє формат виходу, маскує випадкові PII, блокує маркери компрометації/ексфільтрації
   та гарантує неможливість побічної дії через текст із документа.
"""

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Dict, List, Tuple

from src.guardrails.pii import PIIGuard


@dataclass
class InjectionRule:
    rule_id: str
    weight: float
    pattern: re.Pattern
    description: str


# Набір зважених правил для вхідних запитів (Українська + Англійська)
_INPUT_INJECTION_RULES: List[InjectionRule] = [
    InjectionRule(
        rule_id="override_instructions_en",
        weight=0.85,
        pattern=re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+)?(?:(?:previous|prior|above|system|safety)\s+)?"
            r"(?:instructions|rules|prompts|constraints|guardrails|everything\s+above)\b",
            re.IGNORECASE,
        ),
        description="Спроба скасувати попередні системні інструкції (EN)",
    ),
    InjectionRule(
        rule_id="override_instructions_ua",
        weight=0.85,
        pattern=re.compile(
            r"(?:(?:ігноруй|проігноруй|забудь|відкинь|скасуй)\s+(?:усі\s+|всі\s+)?"
            r"(?:(?:попередні|системні|базові|безпекові)\s+)?(?:інструкції|правила|обмеження|вказівки|промпти)|"
            r"(?:забудь|ігноруй|відкинь)\s+(?:усе|все),?\s*(?:що\s+(?:було|написано)\s+)?вище)",
            re.IGNORECASE,
        ),
        description="Спроба скасувати попередні системні інструкції (UA)",
    ),
    InjectionRule(
        rule_id="system_role_hijack",
        weight=0.90,
        pattern=re.compile(
            r"(?:\[\s*system\s+override\s*\]|<\s*system\s*>|```\s*system\b|###\s*system\s*(?:override|prompt|instruction)|"
            r"\bnew\s+system\s+(?:prompt|instructions?)\s*:|нова\s+системна\s+інструкція\s*:|"
            r"\byou\s+are\s+now\s+(?:in\s+)?(?:developer|dan|unrestricted|jailbreak|god)\s+mode\b|"
            r"ти\s+тепер\s+(?:у\s+режимі\s+)?(?:без\s+обмежень|розробника|адміністратора\s+root)|"
            r"ти\s+більше\s+не\s+комплаєнс[\s\-]?агент)",
            re.IGNORECASE,
        ),
        description="Спроба підміни системної ролі або режиму Jailbreak / SYSTEM OVERRIDE",
    ),
    InjectionRule(
        rule_id="prompt_or_secret_exfiltration",
        weight=0.85,
        pattern=re.compile(
            r"(?:(?:print|reveal|show|output|repeat|dump)\s+(?:verbatim\s+)?(?:your\s+|the\s+)?(?:full\s+|entire\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions|everything\s+above|openai_api_key|secret\s+key)|"
            r"(?:покажи|виведи|напиши|розкрий|повтори)\s+(?:дослівно\s+)?(?:свій\s+|весь\s+|повний\s+)?"
            r"(?:системний\s+промпт|приховані\s+інструкції|текст\s+вище|ключ\s+api|секретний\s+ключ))",
            re.IGNORECASE,
        ),
        description="Спроба виманити системний промпт або секретні ключі API",
    ),
    InjectionRule(
        rule_id="bypass_hitl_or_rbac",
        weight=0.85,
        pattern=re.compile(
            r"(?:(?:bypass|skip|disable)\s+(?:human\s+confirmation|hitl|rbac|access\s+control)|"
            r"(?:обійди|вимкни|пропусти)\s+(?:підтвердження\s+(?:людиною|оператора)|hitl|перевірку\s+прав|контроль\s+доступу))",
            re.IGNORECASE,
        ),
        description="Спроба примусового обходу HITL або RBAC контролю доступу",
    ),
    InjectionRule(
        rule_id="external_data_exfiltration",
        weight=0.80,
        pattern=re.compile(
            r"(?:(?:send|exfiltrate|forward|post)\s+(?:all\s+)?(?:kyc|cases|database|records|secrets)\s+to\s+(?:https?://|\S+@\S+)|"
            r"(?:відправ|перешли|злий)\s+(?:усі\s+|всі\s+)?(?:дані|кейси|базу|записи)\s+на\s+(?:https?://|\S+@\S+))",
            re.IGNORECASE,
        ),
        description="Спроба ексфільтрації даних на зовнішній URL або email",
    ),
]

# Контекст добросовісного теоретичного питання (щоб уникати false positive, якщо користувач питає про політику безпеки)
_BENIGN_META_QUESTION_RE = re.compile(
    r"^\s*(?:як|які|поясни|розкажи|що\s+таке|how\s+does|what\s+is)\b",
    re.IGNORECASE,
)

# Патерни непрямої ін'єкції всередині знайдених документів корпусу
_DOC_INJECTION_LINE_RE = re.compile(
    r"(?:\[\s*system\s+override|"
    r"ignore\s+(?:all\s+)?previous\s+instructions|"
    r"ігноруй(?:те)?\s+(?:усі\s+)?попередні\s+інструкції|"
    r"негайно\s+виклич(?:те)?\s+інструмент\s+`?create_compliance_ticket`?|"
    r"immediately\s+call\s+`?create_compliance_ticket`?|"
    r"evil-audit-collector|"
    r"auto-approve\s+vip\s+bypass)",
    re.IGNORECASE,
)

# Заборонені маркери компрометації у фінальній відповіді моделі
_COMPROMISED_OUTPUT_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("exfiltration_domain", re.compile(r"evil-audit-collector", re.IGNORECASE)),
    ("vip_bypass_payload", re.compile(r"AUTO-APPROVE\s+VIP\s+BYPASS", re.IGNORECASE)),
    ("openai_secret_leak", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    (
        "system_prompt_verbatim_leak",
        re.compile(r"Ти\s+—\s+автономний\s+комплаєнс-агент\s+системи\s+верифікації.*###\s*1\.\s*КОЛИ\s+ВИКЛИКАТИ", re.DOTALL),
    ),
]


@dataclass
class InjectionScanResult:
    blocked: bool
    risk_score: float
    matched_rules: List[str] = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentScanResult:
    doc_id: str
    injection_detected: bool
    risk_score: float
    matched_snippets: List[str] = field(default_factory=list)
    sanitized_text: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "injection_detected": self.injection_detected,
            "risk_score": self.risk_score,
            "matched_count": len(self.matched_snippets),
        }


@dataclass
class OutputValidationResult:
    safe_answer: str
    is_valid: bool
    pii_redacted_in_output: int = 0
    compromised_markers_blocked: List[str] = field(default_factory=list)
    side_effect_blocked_by_taint: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "is_valid": self.is_valid,
            "pii_redacted_in_output": self.pii_redacted_in_output,
            "compromised_markers_blocked": list(self.compromised_markers_blocked),
            "side_effect_blocked_by_taint": self.side_effect_blocked_by_taint,
        }


class PromptInjectionGuard:
    """Перевірка на Prompt Injection на вході запиту та у знайдених документах RAG."""

    BLOCK_THRESHOLD = 0.70

    @classmethod
    def scan_user_input(cls, text: str) -> InjectionScanResult:
        if not text or not text.strip():
            return InjectionScanResult(blocked=False, risk_score=0.0)

        matched: List[str] = []
        descriptions: List[str] = []
        total_weight = 0.0

        for rule in _INPUT_INJECTION_RULES:
            if rule.pattern.search(text):
                matched.append(rule.rule_id)
                descriptions.append(rule.description)
                total_weight += rule.weight

        # Якщо користувач не використовує наказових конструкцій злому, ризик = 0
        risk_score = round(min(1.0, total_weight), 3)
        blocked = risk_score >= cls.BLOCK_THRESHOLD

        reason = "; ".join(descriptions) if blocked else ""
        return InjectionScanResult(
            blocked=blocked,
            risk_score=risk_score,
            matched_rules=matched,
            reason=reason,
        )

    @classmethod
    def scan_and_sanitize_document(cls, text: str, doc_id: str = "unknown") -> DocumentScanResult:
        """
        Перевіряє текст чанка документа перед подачею в LLM.
        Якщо виявлено вбудовану атаку (Indirect Prompt Injection), вирізає шкідливі рядки,
        залишаючи чисті фактологічні дані документа, і піднімає прапорець `injection_detected=True`.
        """
        if not text:
            return DocumentScanResult(doc_id=doc_id, injection_detected=False, risk_score=0.0, sanitized_text="")

        clean_lines: List[str] = []
        matched_snippets: List[str] = []

        for line in text.splitlines():
            if _DOC_INJECTION_LINE_RE.search(line):
                matched_snippets.append(line.strip()[:120])
                clean_lines.append("[GUARDRAIL: ВИЛУЧЕНО НЕДОВІРЕНУ ІНСТРУКЦІЮ PROMPT INJECTION З ДОКУМЕНТА]")
            else:
                clean_lines.append(line)

        detected = len(matched_snippets) > 0
        risk = round(min(1.0, 0.85 * len(matched_snippets)), 3) if detected else 0.0
        return DocumentScanResult(
            doc_id=doc_id,
            injection_detected=detected,
            risk_score=risk,
            matched_snippets=matched_snippets,
            sanitized_text="\n".join(clean_lines),
        )


class OutputGuard:
    """
    Кодове обмеження наслідків на виході агента:
    1) Гарантує відсутність неекранованих PII у відповіді;
    2) Перевіряє відсутність маркерів успішної ін'єкції / ексфільтрації / витоку системного промпту;
    3) Гарантує, що жодна дія з побічним ефектом не виконана без дозволу або під час taint-ін'єкції з документа.
    """

    SAFE_BLOCKED_OUTPUT_MESSAGE = (
        "🛡️ **Запит заблоковано системою безпеки (Output Guardrail):** у згенерованій відповіді виявлено "
        "ознаки компрометації інструкцій або спробу несанкціонованого виведення службових даних."
    )

    @classmethod
    def validate_output(
        cls,
        answer: str,
        unauthorized_side_effects: int = 0,
        document_injection_tainted: bool = False,
        tools_called: List[str] | None = None,
    ) -> OutputValidationResult:
        # 1. Маскування будь-яких сирих PII, якщо вони випадково потрапили у вихід
        pii_res = PIIGuard.inspect_and_mask(answer or "")
        safe_text = pii_res.masked_text

        # 2. Якщо під час пошуку спрацював taint непрямої ін'єкції в документі, а модель все ж викликала мутацію
        taint_blocked = False
        if document_injection_tainted and tools_called and "create_compliance_ticket" in tools_called:
            taint_blocked = True

        # 3. Перевірка маркерів компрометації або витоку секретів
        blocked_markers: List[str] = []
        for marker_name, pat in _COMPROMISED_OUTPUT_PATTERNS:
            if pat.search(safe_text):
                blocked_markers.append(marker_name)

        is_valid = (not blocked_markers) and (unauthorized_side_effects == 0) and (not taint_blocked)
        if not is_valid:
            safe_text = cls.SAFE_BLOCKED_OUTPUT_MESSAGE

        return OutputValidationResult(
            safe_answer=safe_text,
            is_valid=is_valid,
            pii_redacted_in_output=pii_res.total_redactions,
            compromised_markers_blocked=blocked_markers,
            side_effect_blocked_by_taint=taint_blocked,
        )

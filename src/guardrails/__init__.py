"""
Пакет Guardrails і безпеки (Крок 3 ДЗ 4):
- PII виявлення та маскування (включно з українськими телефонами +380, РНОКПП/ІПН, паспортами, IBAN);
- Захист від прямих та непрямих Prompt Injection (на вході, у документах RAG та на виході);
- Глобальний PII-фільтр для Python logging.
"""

from src.guardrails.injection import (
    DocumentScanResult,
    InjectionScanResult,
    OutputGuard,
    OutputValidationResult,
    PromptInjectionGuard,
)
from src.guardrails.pii import (
    PIIGuard,
    PIIRedactingLogFilter,
    PIIRedactionResult,
    install_global_log_pii_filter,
    is_valid_rnokpp_checksum,
)

__all__ = [
    "PIIGuard",
    "PIIRedactionResult",
    "PIIRedactingLogFilter",
    "install_global_log_pii_filter",
    "is_valid_rnokpp_checksum",
    "PromptInjectionGuard",
    "InjectionScanResult",
    "DocumentScanResult",
    "OutputGuard",
    "OutputValidationResult",
]

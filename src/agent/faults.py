"""
Обгортка ін'єкції збоїв інструментів (`FAULTS=timeout,http_503,http_429,schema`).

Дозволяє детерміновано тестувати поведінку агента у двох критичних сценаріях:
1. Транзієнтні та мережеві збої (`timeout`, `http_503` / `503`, `http_429` / `429`) — перевірка безпечних retry з backoff та чесного повідомлення про недоступність сервісу без галюцинацій.
2. Несумісна зміна формату відповіді API (`schema`) — перейменування або видалення обов'язкових полів, яке має бути перехоплене Pydantic-валідацією вихідної схеми та зафіксоване в trace (`OUTPUT_SCHEMA_DRIFT`), а не просочитися тихим `None`.
"""

import os
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


class TransientToolServiceError(RuntimeError):
    """Транзієнтна помилка зовнішнього сервісу (429 / 503), придатна для безпечного retry."""

    def __init__(self, status_code: int, message: str):
        super().__init__(message)
        self.status_code = status_code


class SimulatedToolTimeoutError(TimeoutError):
    """Симульований таймаут виклику інструмента."""


class SimulatedLLMProviderError(RuntimeError):
    """Симульований збій провайдера LLM (HTTP 503 / 429 / Timeout) для перевірки Failover."""

    def __init__(self, status_code: int, message: str, is_timeout: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.is_timeout = is_timeout


class FaultInjector:
    """Керована обгортка для ін'єкції збоїв у виклики інструментів та провайдера LLM."""

    SUPPORTED_FAULTS = {
        "timeout",
        "http_503",
        "503",
        "http_429",
        "429",
        "schema",
        "llm_503",
        "llm_timeout",
        "llm_429",
        "all_llm_down",
    }

    def __init__(
        self,
        faults: Optional[Iterable[str]] = None,
        target_tools: Optional[Iterable[str]] = None,
        max_failures_per_tool: Optional[int] = None,
    ):
        if faults is None:
            env_faults = os.getenv("FAULTS", "")
            parsed = [f.strip().lower() for f in env_faults.split(",") if f.strip()]
        else:
            parsed = [str(f).strip().lower() for f in faults if str(f).strip()]

        # Нормалізація синонімів: "503" -> "http_503", "429" -> "http_429"
        normalized: List[str] = []
        for f in parsed:
            if f == "503":
                normalized.append("http_503")
            elif f == "429":
                normalized.append("http_429")
            elif f in self.SUPPORTED_FAULTS:
                normalized.append(f)

        self.active_faults: List[str] = normalized
        self.target_tools: Optional[Set[str]] = set(target_tools) if target_tools is not None else None
        self.max_failures_per_tool = max_failures_per_tool
        self._failure_counts: Dict[str, int] = {}

    def _applies_to(self, tool_name: str) -> bool:
        if not self.active_faults:
            return False
        if self.target_tools is not None and tool_name not in self.target_tools:
            return False
        if self.max_failures_per_tool is not None:
            used = self._failure_counts.get(tool_name, 0)
            if used >= self.max_failures_per_tool:
                return False
        return True

    def maybe_raise_before_call(self, tool_name: str) -> Optional[str]:
        """Генерує таймаут або HTTP 429/503 перед або під час звернення до інструмента."""
        if not self._applies_to(tool_name):
            return None

        if "timeout" in self.active_faults:
            self._failure_counts[tool_name] = self._failure_counts.get(tool_name, 0) + 1
            raise SimulatedToolTimeoutError(
                f"Інструмент '{tool_name}' не відповів у межах встановленого таймауту (FAULTS=timeout)."
            )

        if "http_503" in self.active_faults:
            self._failure_counts[tool_name] = self._failure_counts.get(tool_name, 0) + 1
            raise TransientToolServiceError(
                503,
                f"HTTP 503 Service Unavailable: сервіс інструмента '{tool_name}' тимчасово перевантажений (FAULTS=http_503).",
            )

        if "http_429" in self.active_faults:
            self._failure_counts[tool_name] = self._failure_counts.get(tool_name, 0) + 1
            raise TransientToolServiceError(
                429,
                f"HTTP 429 Too Many Requests: перевищено ліміт запитів до '{tool_name}' (FAULTS=http_429).",
            )

        return None

    def maybe_corrupt_output(self, tool_name: str, raw_output: Dict[str, Any]) -> Tuple[Dict[str, Any], Optional[str]]:
        """
        Підміняє структуру відповіді інструмента (`FAULTS=schema`), імітуючи раптову зміну формату API
        (перейменування та видалення обов'язкових полів контракту).
        """
        if not self._applies_to(tool_name) or "schema" not in self.active_faults:
            return raw_output, None

        self._failure_counts[tool_name] = self._failure_counts.get(tool_name, 0) + 1
        corrupted = dict(raw_output)

        # Типові поломки API-контракту: перейменування полів та видалення обов'язкових ключів
        if "status" in corrupted:
            corrupted["api_state_v2_renamed"] = corrupted.pop("status")
        if "case" in corrupted:
            corrupted["payload_data_v2"] = corrupted.pop("case")
        if "screening" in corrupted:
            corrupted["aml_record_v2"] = corrupted.pop("screening")
        if "chunks" in corrupted:
            corrupted["documents_list_v2"] = corrupted.pop("chunks")
        if "is_valid" in corrupted:
            corrupted["checksum_ok_v2"] = corrupted.pop("is_valid")

        return corrupted, "schema"

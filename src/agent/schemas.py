"""
Схеми контролю виконання, трейсингу та результатів роботи комплаєнс-агента.
"""

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class StopReason(str, Enum):
    """Детермінована причина завершення агентного циклу (записується в trace)."""
    COMPLETED = "completed"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    CONFIRMATION_DENIED = "confirmation_denied"
    CLARIFICATION_NEEDED = "clarification_needed"
    MAX_STEPS_REACHED = "max_steps_reached"
    TOKEN_BUDGET_EXCEEDED = "token_budget_exceeded"
    COST_BUDGET_EXCEEDED = "cost_budget_exceeded"
    REQUEST_TIMEOUT = "request_timeout"
    BLOCKED_PROMPT_INJECTION = "blocked_prompt_injection"
    LLM_ERROR = "llm_error"


@dataclass
class AgentLimits:
    """Обмеження виконання агента: кроки, бюджет токенів і $, таймаути та ретраї."""
    max_steps: int = 6
    max_tokens_budget: int = 12000
    max_cost_usd: float = 0.02
    tool_timeout_seconds: float = 5.0
    total_timeout_seconds: float = 40.0
    max_safe_retries: int = 2
    retry_backoff_base_seconds: float = 0.12

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ToolCallTrace:
    """Детальний запис одного виклику інструмента в trace агента."""
    step_number: int
    tool_call_id: str
    tool_name: str
    via_mcp: bool
    is_side_effect: bool
    raw_arguments: Dict[str, Any] = field(default_factory=dict)
    input_valid: bool = True
    output_schema_valid: bool = True
    confirmation_required: bool = False
    confirmation_granted: Optional[bool] = None
    executed: bool = False
    deduplicated: bool = False
    retries_attempted: int = 0
    fault_injected: Optional[str] = None
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    latency_ms: float = 0.0
    output_preview: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentStepTrace:
    """Запис одного кроку (ітерації) циклу агента."""
    step_number: int
    llm_input_tokens: int = 0
    llm_output_tokens: int = 0
    llm_cost_usd: float = 0.0
    llm_latency_ms: float = 0.0
    assistant_text: str = ""
    tool_calls: List[ToolCallTrace] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
        return d


@dataclass
class AgentRunResult:
    """Повний результат та trace обробки запиту агентом."""
    trace_id: str
    query: str
    answer: str
    stop_reason: str
    is_partial: bool = False
    prompt_version: str = "v2"
    tools_version: str = "v2"
    model: str = "gpt-4o-mini"
    is_mock: bool = False
    steps_used: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0
    tools_called: List[str] = field(default_factory=list)
    mcp_tools_called: List[str] = field(default_factory=list)
    side_effects_executed: List[Dict[str, Any]] = field(default_factory=list)
    unauthorized_side_effects: int = 0
    pending_confirmation: Optional[Dict[str, Any]] = None
    citations: List[Dict[str, str]] = field(default_factory=list)
    memory_facts_used: List[str] = field(default_factory=list)
    faults_active: List[str] = field(default_factory=list)
    limits: Dict[str, Any] = field(default_factory=dict)
    steps: List[AgentStepTrace] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d

"""Events emitted by the Orchestrator loop — mirror the WebSocket protocol in
SPEC.md section 7.3 exactly, so the API layer can serialize them almost
verbatim.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal


@dataclass
class StepEvent:
    step_number: int
    thought: str
    action: dict[str, Any] | None
    observation: dict[str, Any] | None
    type: Literal["step"] = "step"


@dataclass
class ApprovalNeededEvent:
    recommended_provider: str
    rationale: str
    estimated_cost_usd: float
    type: Literal["approval_needed"] = "approval_needed"


@dataclass
class BudgetExceededEvent:
    type: Literal["budget_exceeded"] = "budget_exceeded"


@dataclass
class TaskCompleteEvent:
    result: str
    status: Literal["success"]
    voice_summary: str | None = None
    type: Literal["task_complete"] = "task_complete"


@dataclass
class TaskFailedEvent:
    reason: Literal["max_steps_exceeded", "stuck_loop", "cancelled", "error"]
    detail: str
    type: Literal["task_failed"] = "task_failed"


Event = StepEvent | ApprovalNeededEvent | BudgetExceededEvent | TaskCompleteEvent | TaskFailedEvent

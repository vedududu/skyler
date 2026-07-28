from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel


class TaskCreate(BaseModel):
    goal: str
    offline: bool = False
    max_steps: int | None = None
    source: Literal["text", "voice"] = "text"


class TaskCreateResponse(BaseModel):
    task_id: uuid.UUID


class TaskStepOut(BaseModel):
    step_number: int
    thought: str | None
    action_json: dict[str, Any] | None
    observation_json: dict[str, Any] | None
    provider_used: str | None
    created_at: datetime


class TaskOut(BaseModel):
    id: uuid.UUID
    goal: str
    status: str
    offline: bool
    source: str
    result: str | None
    voice_summary: str | None
    failure_reason: str | None
    created_at: datetime
    completed_at: datetime | None
    steps: list[TaskStepOut] = []


class SemanticFactOut(BaseModel):
    id: uuid.UUID
    fact_text: str
    confidence: float
    created_at: datetime
    last_confirmed_at: datetime


class EpisodeOut(BaseModel):
    id: uuid.UUID
    task_id: uuid.UUID | None
    summary: str
    created_at: datetime


class BudgetOut(BaseModel):
    daily_spent_usd: float
    daily_cap_usd: float
    monthly_spent_usd: float
    monthly_cap_usd: float


class HealthOut(BaseModel):
    status: Literal["ok", "degraded"]
    postgres: bool
    local_llm: bool

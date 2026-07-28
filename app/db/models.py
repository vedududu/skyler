"""SQLAlchemy models — see SPEC.md section 8 (Storage & Data Model).

Table set: tasks, task_steps (working memory), episodes (episodic memory),
semantic_facts (semantic memory), escalations (feeds the budget tracker).
"""
from __future__ import annotations

import enum
import uuid
from datetime import datetime

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

EMBEDDING_DIM = 768  # matches the sentence-embedding model used by the Memory Manager


class Base(DeclarativeBase):
    pass


class TaskStatus(str, enum.Enum):
    pending = "pending"
    running = "running"
    awaiting_approval = "awaiting_approval"
    success = "success"
    failed = "failed"
    cancelled = "cancelled"


class TaskSource(str, enum.Enum):
    text = "text"
    voice = "voice"


class FailureReason(str, enum.Enum):
    max_steps_exceeded = "max_steps_exceeded"
    stuck_loop = "stuck_loop"
    cancelled = "cancelled"
    error = "error"


class Task(Base):
    __tablename__ = "tasks"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    goal: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[TaskStatus] = mapped_column(Enum(TaskStatus), default=TaskStatus.pending, nullable=False)
    offline: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    source: Mapped[TaskSource] = mapped_column(Enum(TaskSource), default=TaskSource.text, nullable=False)
    max_steps: Mapped[int | None] = mapped_column(Integer, nullable=True)
    result: Mapped[str | None] = mapped_column(Text, nullable=True)
    voice_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    failure_reason: Mapped[FailureReason | None] = mapped_column(Enum(FailureReason), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    steps: Mapped[list["TaskStep"]] = relationship(back_populates="task", order_by="TaskStep.step_number")
    escalations: Mapped[list["Escalation"]] = relationship(back_populates="task")


class TaskStep(Base):
    """Working memory: the current task's reasoning trace, checkpointed every step
    so a crash mid-task doesn't lose progress (SPEC.md section 4)."""

    __tablename__ = "task_steps"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False)
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    thought: Mapped[str | None] = mapped_column(Text, nullable=True)
    action_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    observation_json: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    provider_used: Mapped[str | None] = mapped_column(String(32), nullable=True)  # "local" | "claude" | "gpt"
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    task: Mapped["Task"] = relationship(back_populates="steps")


class Episode(Base):
    """Episodic memory: summaries of past completed tasks."""

    __tablename__ = "episodes"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class SemanticFact(Base):
    """Semantic memory: durable facts about the user/domain, prioritized in prompt injection."""

    __tablename__ = "semantic_facts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    fact_text: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(EMBEDDING_DIM), nullable=False)
    source_task_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True
    )
    confidence: Mapped[float] = mapped_column(Float, default=1.0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    last_confirmed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Escalation(Base):
    """Feeds the budget tracker (SPEC.md section 3.3)."""

    __tablename__ = "escalations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False)
    step_number: Mapped[int] = mapped_column(Integer, nullable=False)
    recommended_provider: Mapped[str] = mapped_column(String(32), nullable=False)
    chosen_provider: Mapped[str | None] = mapped_column(String(32), nullable=True)
    approved: Mapped[bool | None] = mapped_column(Boolean, nullable=True)  # null while awaiting_approval
    cost_usd: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    task: Mapped["Task"] = relationship(back_populates="escalations")

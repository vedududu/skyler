"""initial schema

Revision ID: 0001
Revises:
Create Date: 2026-07-28
"""
from __future__ import annotations

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, UUID

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

EMBEDDING_DIM = 768

task_status = sa.Enum("pending", "running", "awaiting_approval", "success", "failed", "cancelled", name="taskstatus")
task_source = sa.Enum("text", "voice", name="tasksource")
failure_reason = sa.Enum("max_steps_exceeded", "stuck_loop", "cancelled", "error", name="failurereason")


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "tasks",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("goal", sa.Text, nullable=False),
        sa.Column("status", task_status, nullable=False, server_default="pending"),
        sa.Column("offline", sa.Boolean, nullable=False, server_default=sa.false()),
        sa.Column("source", task_source, nullable=False, server_default="text"),
        sa.Column("max_steps", sa.Integer, nullable=True),
        sa.Column("result", sa.Text, nullable=True),
        sa.Column("voice_summary", sa.Text, nullable=True),
        sa.Column("failure_reason", failure_reason, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("completed_at", sa.DateTime(timezone=True), nullable=True),
    )

    op.create_table(
        "task_steps",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("task_id", UUID(as_uuid=True), sa.ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        sa.Column("step_number", sa.Integer, nullable=False),
        sa.Column("thought", sa.Text, nullable=True),
        sa.Column("action_json", JSONB, nullable=True),
        sa.Column("observation_json", JSONB, nullable=True),
        sa.Column("provider_used", sa.String(32), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_task_steps_task_id", "task_steps", ["task_id"])

    op.create_table(
        "episodes",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("task_id", UUID(as_uuid=True), sa.ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True),
        sa.Column("summary", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "semantic_facts",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("fact_text", sa.Text, nullable=False),
        sa.Column("embedding", Vector(EMBEDDING_DIM), nullable=False),
        sa.Column("source_task_id", UUID(as_uuid=True), sa.ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True),
        sa.Column("confidence", sa.Float, nullable=False, server_default="1.0"),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
        sa.Column("last_confirmed_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    op.create_table(
        "escalations",
        sa.Column("id", UUID(as_uuid=True), primary_key=True),
        sa.Column("task_id", UUID(as_uuid=True), sa.ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False),
        sa.Column("step_number", sa.Integer, nullable=False),
        sa.Column("recommended_provider", sa.String(32), nullable=False),
        sa.Column("chosen_provider", sa.String(32), nullable=True),
        sa.Column("approved", sa.Boolean, nullable=True),
        sa.Column("cost_usd", sa.Float, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_escalations_task_id", "escalations", ["task_id"])

    # ivfflat indexes for approximate nearest-neighbor search; require ANALYZE after data is loaded
    op.execute("CREATE INDEX ix_episodes_embedding ON episodes USING ivfflat (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX ix_semantic_facts_embedding ON semantic_facts USING ivfflat (embedding vector_cosine_ops)")


def downgrade() -> None:
    op.drop_table("escalations")
    op.drop_table("semantic_facts")
    op.drop_table("episodes")
    op.drop_table("task_steps")
    op.drop_table("tasks")
    failure_reason.drop(op.get_bind(), checkfirst=True)
    task_source.drop(op.get_bind(), checkfirst=True)
    task_status.drop(op.get_bind(), checkfirst=True)
    op.execute("DROP EXTENSION IF EXISTS vector")

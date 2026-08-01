"""replace ivfflat vector indexes with hnsw

An ivfflat index learns its partition centroids from the rows present when it
is built. 0001 created these on empty tables, which produces an index with no
usable lists — and a query that uses it then returns *zero rows* rather than
falling back to a scan. Memory retrieval (SPEC.md 4) silently returned nothing
as a result: no facts or episodes in the task-start context, and an always-empty
memory_recall tool.

It also degraded invisibly. While a table was tiny the planner preferred a
sequential scan and retrieval appeared to work; once it grew enough to favour
the index, recall silently dropped to nothing.

HNSW has no training step, so it builds correctly on an empty table and stays
correct as rows are inserted — which is the property this schema needs, since
the tables are always empty at migration time.

Revision ID: 0002
Revises: 0001
Create Date: 2026-08-01
"""
from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_episodes_embedding")
    op.execute("DROP INDEX IF EXISTS ix_semantic_facts_embedding")
    op.execute("CREATE INDEX ix_episodes_embedding ON episodes USING hnsw (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX ix_semantic_facts_embedding ON semantic_facts USING hnsw (embedding vector_cosine_ops)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS ix_episodes_embedding")
    op.execute("DROP INDEX IF EXISTS ix_semantic_facts_embedding")
    op.execute("CREATE INDEX ix_episodes_embedding ON episodes USING ivfflat (embedding vector_cosine_ops)")
    op.execute("CREATE INDEX ix_semantic_facts_embedding ON semantic_facts USING ivfflat (embedding vector_cosine_ops)")

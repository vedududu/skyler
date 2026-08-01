"""SPEC.md section 8 — the rolling window purges raw traces only; the distilled
long-term memory (episodes, semantic_facts) must survive it.
"""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

from sqlalchemy import func, select

from app.db.models import Episode, SemanticFact, Task, TaskStep
from app.db.retention import purge_expired_task_steps


async def test_purges_only_traces_past_the_window(session_factory):
    async with session_factory() as session:
        task = Task(goal="test goal")
        session.add(task)
        await session.commit()

        now = datetime.now(UTC)
        session.add_all(
            [
                TaskStep(task_id=task.id, step_number=1, created_at=now - timedelta(days=91)),
                TaskStep(task_id=task.id, step_number=2, created_at=now - timedelta(days=89)),
                Episode(task_id=task.id, summary="old episode", embedding=[0.0] * 768,
                        created_at=now - timedelta(days=200)),
                SemanticFact(fact_text="old fact", embedding=[0.0] * 768,
                             created_at=now - timedelta(days=200)),
            ]
        )
        await session.commit()

        deleted = await purge_expired_task_steps(session, retention_days=90)

        assert deleted == 1
        remaining = (await session.execute(select(TaskStep.step_number))).scalars().all()
        assert remaining == [2]
        assert (await session.execute(select(func.count()).select_from(Episode))).scalar() == 1
        assert (await session.execute(select(func.count()).select_from(SemanticFact))).scalar() == 1

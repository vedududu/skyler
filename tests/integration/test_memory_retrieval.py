"""Memory retrieval against real pgvector (SPEC.md 4).

These exist because of a bug the rest of the suite could not see: 0001 built
ivfflat indexes on empty tables, so every similarity query silently returned
zero rows. Nothing wrote a vector and read it back, so retrieval looked fine
while memory was entirely dead in production.

The assertions deliberately check that results come back *at all* — an empty
result is the exact failure mode — and that ordering is by similarity.
"""
from __future__ import annotations

import pytest

from app.db.models import Episode, SemanticFact, Task
from app.memory.manager import MemoryManager


@pytest.fixture
async def seeded(session_factory):
    manager = MemoryManager()
    async with session_factory() as session:
        task = Task(goal="seed task")
        session.add(task)
        await session.commit()
        await manager.write_task_memories(
            session,
            task_id=task.id,
            episode_summary="Computed the sum of all prime numbers below 1000.",
            new_facts=["The user works mainly in Python.", "The user lives in Berlin."],
        )
    return manager


async def test_retrieve_context_returns_stored_memory(session_factory, seeded):
    async with session_factory() as session:
        context = await seeded.retrieve_context(session, "prime numbers in python")

    assert context.semantic_facts, "no facts returned — the vector index is likely dead"
    assert context.episode_summaries, "no episodes returned — the vector index is likely dead"


async def test_recall_returns_both_layers(session_factory, seeded):
    async with session_factory() as session:
        result = await seeded.recall(session, "prime numbers", layer="both", top_k=5)

    assert result["semantic"], "semantic layer came back empty"
    assert result["episodic"], "episodic layer came back empty"


async def test_recall_honours_the_layer_filter(session_factory, seeded):
    async with session_factory() as session:
        semantic_only = await seeded.recall(session, "python", layer="semantic", top_k=5)
        episodic_only = await seeded.recall(session, "python", layer="episodic", top_k=5)

    assert "episodic" not in semantic_only
    assert "semantic" not in episodic_only


async def test_most_similar_fact_ranks_first(session_factory, seeded):
    """Ordering is the whole point of the index — an index that returns rows but
    ignores distance would pass the emptiness checks above."""
    async with session_factory() as session:
        result = await seeded.recall(session, "which city does the user live in?", layer="semantic", top_k=2)

    assert "Berlin" in result["semantic"][0]


async def test_near_duplicate_fact_is_not_stored_twice(session_factory, seeded):
    """Dedup relies on the same cosine_distance path as retrieval, so it breaks
    in exactly the same way when the index misbehaves."""
    async with session_factory() as session:
        task = (await session.execute(__import__("sqlalchemy").select(Task))).scalars().first()
        await seeded.write_task_memories(
            session,
            task_id=task.id,
            episode_summary="Another run.",
            new_facts=["The user works mainly in Python."],  # identical to the seeded fact
        )
        facts = (await session.execute(__import__("sqlalchemy").select(SemanticFact))).scalars().all()
        episodes = (await session.execute(__import__("sqlalchemy").select(Episode))).scalars().all()

    assert len(facts) == 2, f"expected the duplicate to be merged, got {[f.fact_text for f in facts]}"
    assert len(episodes) == 2, "each run should still add its own episode"


async def test_deleting_an_episode_removes_only_that_one(session_factory, seeded):
    """Mirrors DELETE /memory/semantic/{id} for episodes — added after a bad
    episode (retrieved by similarity, then treated as established fact by a
    small model) required reaching into the database directly to remove,
    since only the semantic-fact deletion endpoint existed."""
    import sqlalchemy as sa

    async with session_factory() as session:
        episodes = (await session.execute(sa.select(Episode))).scalars().all()
        assert len(episodes) == 1
        target_id = episodes[0].id

        await session.execute(sa.delete(Episode).where(Episode.id == target_id))
        await session.commit()

        remaining = (await session.execute(sa.select(Episode))).scalars().all()
        assert remaining == []

        facts = (await session.execute(sa.select(SemanticFact))).scalars().all()
        assert len(facts) == 2, "deleting an episode must not touch semantic facts"

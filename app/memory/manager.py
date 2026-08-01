"""Memory Manager — SPEC.md section 4.

Three layers, all in Postgres+pgvector:
  - working memory   -> app.db.models.TaskStep (owned by the Orchestrator, not here)
  - episodic memory  -> Episode
  - semantic memory  -> SemanticFact, prioritized over episodic when both
                         compete for limited context window space

Facts are only ever written at task completion (see write_task_memories),
never mid-task — this is deliberate (SPEC.md 5.3): it keeps unverified
intermediate guesses out of long-term memory.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Episode, SemanticFact
from app.memory.embeddings import embed

# Cosine distance below which a new fact is considered a duplicate of an
# existing one (pgvector cosine_distance: 0 = identical, 2 = opposite).
DEDUP_DISTANCE_THRESHOLD = 0.08


@dataclass
class MemoryContext:
    semantic_facts: list[str]
    episode_summaries: list[str]

    def as_prompt_block(self) -> str:
        """Semantic facts are listed first/prioritized, per SPEC.md section 4."""
        lines: list[str] = []
        if self.semantic_facts:
            lines.append("Known facts:")
            lines.extend(f"- {fact}" for fact in self.semantic_facts)
        if self.episode_summaries:
            # Retrieval is by text similarity, so a past episode about a
            # *different* subject can surface here just for sharing phrasing
            # with the current goal (e.g. a past "does country X have prime
            # ministers?" episode surfacing for a different country). Without
            # this caveat a small model tends to treat retrieved episodes as
            # general rules and misapply a conclusion that was only ever true
            # for the earlier, different case.
            lines.append(
                "Relevant past tasks — each of these was about one specific subject "
                "(a particular country, person, or item), not a general rule. Find "
                "the subject named in each summary below, and compare it to the "
                "subject of the current goal. If they are not the same subject, "
                "this memory does not apply — ignore its conclusion completely and "
                "answer the current goal from your own general knowledge instead:"
            )
            lines.extend(f"- {summary}" for summary in self.episode_summaries)
        return "\n".join(lines)


class MemoryManager:
    async def retrieve_context(
        self, session: AsyncSession, query: str, top_k_facts: int = 5, top_k_episodes: int = 3
    ) -> MemoryContext:
        query_embedding = await embed(query)

        facts_stmt = (
            select(SemanticFact)
            .order_by(SemanticFact.embedding.cosine_distance(query_embedding))
            .limit(top_k_facts)
        )
        facts = (await session.execute(facts_stmt)).scalars().all()

        episodes_stmt = (
            select(Episode)
            .order_by(Episode.embedding.cosine_distance(query_embedding))
            .limit(top_k_episodes)
        )
        episodes = (await session.execute(episodes_stmt)).scalars().all()

        return MemoryContext(
            semantic_facts=[f.fact_text for f in facts],
            episode_summaries=[e.summary for e in episodes],
        )

    async def recall(
        self, session: AsyncSession, query: str, layer: str = "both", top_k: int = 5
    ) -> dict[str, list[str]]:
        """Backs the `memory_recall` tool — on-demand mid-task lookup beyond the
        automatic retrieval done at task start."""
        query_embedding = await embed(query)
        result: dict[str, list[str]] = {}

        if layer in ("semantic", "both"):
            stmt = (
                select(SemanticFact)
                .order_by(SemanticFact.embedding.cosine_distance(query_embedding))
                .limit(top_k)
            )
            result["semantic"] = [f.fact_text for f in (await session.execute(stmt)).scalars().all()]

        if layer in ("episodic", "both"):
            stmt = (
                select(Episode)
                .order_by(Episode.embedding.cosine_distance(query_embedding))
                .limit(top_k)
            )
            result["episodic"] = [e.summary for e in (await session.execute(stmt)).scalars().all()]

        return result

    async def write_task_memories(
        self,
        session: AsyncSession,
        task_id: uuid.UUID,
        episode_summary: str,
        new_facts: list[str],
    ) -> None:
        """Called once at task completion (SPEC.md 4, 5.3)."""
        episode = Episode(task_id=task_id, summary=episode_summary, embedding=await embed(episode_summary))
        session.add(episode)

        for fact_text in new_facts:
            fact_embedding = await embed(fact_text)
            dup_stmt = (
                select(SemanticFact)
                .order_by(SemanticFact.embedding.cosine_distance(fact_embedding))
                .limit(1)
            )
            existing = (await session.execute(dup_stmt)).scalar_one_or_none()

            if existing is not None:
                distance_stmt = select(
                    SemanticFact.embedding.cosine_distance(fact_embedding)
                ).where(SemanticFact.id == existing.id)
                distance = (await session.execute(distance_stmt)).scalar_one()
                if distance is not None and distance < DEDUP_DISTANCE_THRESHOLD:
                    existing.last_confirmed_at = datetime.now(UTC)
                    continue

            session.add(
                SemanticFact(fact_text=fact_text, embedding=fact_embedding, source_task_id=task_id)
            )

        await session.commit()

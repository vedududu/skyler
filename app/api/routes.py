from __future__ import annotations

import uuid

import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.api.auth import require_api_key
from app.api.schemas import (
    BudgetOut,
    EpisodeOut,
    HealthOut,
    SemanticFactOut,
    TaskCreate,
    TaskCreateResponse,
    TaskOut,
)
from app.config import get_settings
from app.db.models import Episode, SemanticFact, Task
from app.db.session import get_session
from app.dependencies import get_budget_tracker

router = APIRouter(dependencies=[Depends(require_api_key)])


@router.post("/tasks", response_model=TaskCreateResponse)
async def create_task(payload: TaskCreate, session: AsyncSession = Depends(get_session)) -> TaskCreateResponse:
    task = Task(
        goal=payload.goal,
        offline=payload.offline,
        max_steps=payload.max_steps,
        source=payload.source,
    )
    session.add(task)
    await session.commit()
    await session.refresh(task)
    return TaskCreateResponse(task_id=task.id)


@router.get("/tasks/{task_id}", response_model=TaskOut)
async def get_task(task_id: uuid.UUID, session: AsyncSession = Depends(get_session)) -> Task:
    stmt = select(Task).options(selectinload(Task.steps)).where(Task.id == task_id)
    task = (await session.execute(stmt)).scalar_one_or_none()
    if task is None:
        raise HTTPException(404, "No such task")
    return task


@router.get("/tasks", response_model=list[TaskOut])
async def list_tasks(limit: int = 50, session: AsyncSession = Depends(get_session)) -> list[Task]:
    stmt = (
        select(Task)
        .options(selectinload(Task.steps))
        .order_by(Task.created_at.desc())
        .limit(limit)
    )
    tasks = (await session.execute(stmt)).scalars().all()
    return list(tasks)


@router.get("/memory/semantic", response_model=list[SemanticFactOut])
async def list_semantic_facts(limit: int = 100, session: AsyncSession = Depends(get_session)):
    stmt = select(SemanticFact).order_by(SemanticFact.last_confirmed_at.desc()).limit(limit)
    return (await session.execute(stmt)).scalars().all()


@router.delete("/memory/semantic/{fact_id}", status_code=204)
async def delete_semantic_fact(fact_id: uuid.UUID, session: AsyncSession = Depends(get_session)) -> None:
    await session.execute(delete(SemanticFact).where(SemanticFact.id == fact_id))
    await session.commit()


@router.get("/memory/episodic", response_model=list[EpisodeOut])
async def list_episodes(limit: int = 100, session: AsyncSession = Depends(get_session)):
    stmt = select(Episode).order_by(Episode.created_at.desc()).limit(limit)
    return (await session.execute(stmt)).scalars().all()


@router.delete("/memory/episodic/{episode_id}", status_code=204)
async def delete_episode(episode_id: uuid.UUID, session: AsyncSession = Depends(get_session)) -> None:
    """Symmetric with DELETE /memory/semantic/{id} (SPEC.md 7.2 only specifies
    the semantic one, but episodes need the same escape hatch: a wrong episode
    summary is retrieved by similarity like any other, and a small model tends
    to treat it as established fact rather than one specific past instance —
    which previously required reaching into the database directly to fix."""
    await session.execute(delete(Episode).where(Episode.id == episode_id))
    await session.commit()


@router.get("/budget", response_model=BudgetOut)
async def get_budget(session: AsyncSession = Depends(get_session)) -> BudgetOut:
    settings = get_settings()
    tracker = get_budget_tracker()
    return BudgetOut(
        daily_spent_usd=await tracker.spent_today_usd(session),
        daily_cap_usd=settings.daily_budget_usd,
        monthly_spent_usd=await tracker.spent_this_month_usd(session),
        monthly_cap_usd=settings.monthly_budget_usd,
    )


@router.get("/health", response_model=HealthOut)
async def health(session: AsyncSession = Depends(get_session)) -> HealthOut:
    postgres_ok = True
    try:
        await session.execute(select(1))
    except Exception:
        postgres_ok = False

    local_llm_ok = True
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{get_settings().local_llm_base_url}/health")
            local_llm_ok = resp.status_code == 200
    except httpx.HTTPError:
        local_llm_ok = False

    status = "ok" if postgres_ok and local_llm_ok else "degraded"
    return HealthOut(status=status, postgres=postgres_ok, local_llm=local_llm_ok)

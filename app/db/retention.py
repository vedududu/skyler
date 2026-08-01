"""Trace retention (SPEC.md section 8).

Only `task_steps` — the raw step-by-step trace — is subject to the rolling
window. `episodes` and `semantic_facts` are the distilled long-term memory and
are kept indefinitely, so purging raw traces bounds disk growth on modest
hardware without costing Skyler anything it has actually learned.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import TaskStep

logger = logging.getLogger(__name__)

PURGE_INTERVAL_SECONDS = 24 * 60 * 60

SessionFactory = Callable[[], AsyncSession]


async def purge_expired_task_steps(session: AsyncSession, retention_days: int) -> int:
    cutoff = datetime.now(UTC) - timedelta(days=retention_days)
    result = await session.execute(delete(TaskStep).where(TaskStep.created_at < cutoff))
    await session.commit()
    return result.rowcount


async def run_retention_job(session_factory: SessionFactory) -> None:
    """Purges on startup, then daily. A failed pass must not kill the loop —
    a transient DB error would otherwise silently disable retention for the
    lifetime of the process, and disk growth is exactly what this prevents.
    """
    while True:
        retention_days = get_settings().trace_retention_days
        try:
            async with session_factory() as session:
                deleted = await purge_expired_task_steps(session, retention_days)
            logger.info("Trace retention: purged %d task_steps older than %d days", deleted, retention_days)
        except Exception:
            logger.exception("Trace retention pass failed; retrying next interval")

        await asyncio.sleep(PURGE_INTERVAL_SECONDS)

"""Budget tracker — SPEC.md section 3.3. A daily/monthly $ cap on cloud
escalation spend that overrides even a user's approval: if the cap is hit,
Skyler refuses further escalation and the task proceeds local-only.
"""
from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.models import Escalation


class BudgetTracker:
    async def spent_today_usd(self, session: AsyncSession) -> float:
        start_of_day = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        return await self._sum_since(session, start_of_day)

    async def spent_this_month_usd(self, session: AsyncSession) -> float:
        start_of_month = datetime.now(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        return await self._sum_since(session, start_of_month)

    async def _sum_since(self, session: AsyncSession, since: datetime) -> float:
        stmt = select(func.coalesce(func.sum(Escalation.cost_usd), 0.0)).where(
            Escalation.created_at >= since, Escalation.approved.is_(True)
        )
        return float((await session.execute(stmt)).scalar_one())

    async def has_budget(self, session: AsyncSession) -> bool:
        settings = get_settings()
        daily = await self.spent_today_usd(session)
        monthly = await self.spent_this_month_usd(session)
        return daily < settings.daily_budget_usd and monthly < settings.monthly_budget_usd

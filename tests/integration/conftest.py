"""Integration tests exercise the real Task/TaskStep/Escalation persistence
(so crash-resumability and the escalation/budget bookkeeping are genuinely
verified), but fake out the LLM, tools, and memory manager (SPEC.md section
10: "mocked-LLM integration tests... don't depend on actual model quality").

They need a real Postgres+pgvector instance — set TEST_DATABASE_URL to run
them, e.g.:
    TEST_DATABASE_URL=postgresql+asyncpg://skyler:pw@localhost:5432/skyler_test
Skipped otherwise (there is no Postgres in this scaffolding environment).
"""
from __future__ import annotations

import os

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.db.models import Base

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL, reason="set TEST_DATABASE_URL to run integration tests against a real Postgres+pgvector"
)


@pytest.fixture
async def session_factory():
    engine = create_async_engine(TEST_DATABASE_URL)
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)

    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
    await engine.dispose()

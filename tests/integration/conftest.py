"""Integration tests exercise the real Task/TaskStep/Escalation persistence
(so crash-resumability and the escalation/budget bookkeeping are genuinely
verified), but fake out the LLM, tools, and memory manager (SPEC.md section
10: "mocked-LLM integration tests... don't depend on actual model quality").

They need a real Postgres+pgvector instance — set TEST_DATABASE_URL to run
them, e.g.:
    TEST_DATABASE_URL=postgresql+asyncpg://skyler:pw@localhost:5432/skyler_test
Skipped otherwise (there is no Postgres in this scaffolding environment).

Point it at a throwaway database: teardown drops everything.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def _alembic_config() -> Config:
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.set_main_option("script_location", str(PROJECT_ROOT / "migrations"))
    config.set_main_option("sqlalchemy.url", TEST_DATABASE_URL)
    return config


@pytest.fixture
async def session_factory():
    # The skip lives in the fixture, not a module-level `pytestmark`: pytest only
    # honours `pytestmark` in test modules, so in a conftest it silently does
    # nothing and every test errors on a None database URL instead of skipping.
    if not TEST_DATABASE_URL:
        pytest.skip("set TEST_DATABASE_URL to run integration tests against a real Postgres+pgvector")

    # Build the schema with the real migrations rather than metadata.create_all:
    # the pgvector indexes exist *only* in the migrations, and a schema without
    # them just sequentially scans, which always returns correct results. That
    # difference is what hid a dead-index bug — retrieval silently returned
    # nothing in production while this suite stayed green.
    #
    # Run off-thread: env.py calls asyncio.run(), which cannot be re-entered
    # from inside the running loop this async fixture already occupies.
    config = _alembic_config()
    await asyncio.to_thread(command.upgrade, config, "head")

    engine = create_async_engine(TEST_DATABASE_URL)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    yield factory

    await engine.dispose()
    await asyncio.to_thread(command.downgrade, config, "base")

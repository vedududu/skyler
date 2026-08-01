from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes import router as rest_router
from app.api.websocket import router as ws_router
from app.config import get_settings
from app.db.retention import run_retention_job
from app.db.session import SessionLocal


def _configure_logging() -> None:
    """Python's default root logger is WARNING with no handlers, so anything the
    app logs below that vanishes — which left the retention job and other
    background work with no observable evidence they ran at all."""
    logging.basicConfig(
        level=get_settings().log_level.upper(),
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        force=True,  # uvicorn installs its own handlers first; override them
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    _configure_logging()
    retention_task = asyncio.create_task(run_retention_job(SessionLocal))
    yield
    retention_task.cancel()
    with suppress(asyncio.CancelledError):
        await retention_task


app = FastAPI(title="Skyler", version="0.1.0", lifespan=lifespan)
app.include_router(rest_router)
app.include_router(ws_router)

_VIEWER_HTML_PATH = Path(__file__).resolve().parent.parent / "static" / "viewer.html"


@app.get("/viewer", response_class=HTMLResponse, include_in_schema=False)
async def viewer() -> str:
    """A minimal same-origin dev page for driving a task and watching it run
    live over the WebSocket -- not part of the API contract, just a
    convenience for manual testing without needing curl/websocket-client."""
    return _VIEWER_HTML_PATH.read_text(encoding="utf-8")


def run() -> None:
    import uvicorn

    settings = get_settings()
    uvicorn.run("app.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    run()

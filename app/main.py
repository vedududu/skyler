from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from app.api.routes import router as rest_router
from app.api.websocket import router as ws_router
from app.config import get_settings

app = FastAPI(title="Skyler", version="0.1.0")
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

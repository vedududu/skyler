"""WebSocket protocol — SPEC.md section 7.3. One connection carries the whole
task lifecycle: streaming step events, the approval handshake, and
cancellation all share this single channel (text client or voice daemon
alike — the protocol doesn't distinguish).
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import asdict

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.api.auth import require_api_key_ws
from app.db.session import SessionLocal
from app.dependencies import get_budget_tracker, get_llm_router, get_memory_manager, get_tool_registry
from app.orchestrator.runner import TaskRunner

logger = logging.getLogger(__name__)
router = APIRouter()


@router.websocket("/ws/tasks/{task_id}")
async def task_websocket(websocket: WebSocket, task_id: uuid.UUID) -> None:
    if not await require_api_key_ws(websocket):
        await websocket.close(code=4401)
        return
    await websocket.accept()

    runner = TaskRunner(
        task_id=task_id,
        session_factory=SessionLocal,
        llm_router=get_llm_router(),
        tool_registry=get_tool_registry(),
        memory_manager=get_memory_manager(),
        budget_tracker=get_budget_tracker(),
    )

    async def receive_loop() -> None:
        try:
            while True:
                data = await websocket.receive_json()
                msg_type = data.get("type")
                if msg_type == "approve":
                    runner.submit_approval(True, data.get("provider"))
                elif msg_type == "deny":
                    runner.submit_approval(False)
                elif msg_type == "cancel":
                    runner.cancel()
        except WebSocketDisconnect:
            runner.cancel()

    receiver_task = asyncio.create_task(receive_loop())
    try:
        async for event in runner.run():
            try:
                await websocket.send_json(asdict(event))
            except (WebSocketDisconnect, RuntimeError):
                break
    except Exception as exc:
        # Anything unexpected (unknown task_id, a missing dependency, a bug in a
        # tool/backend) must still reach the client as a clean task_failed event
        # rather than crashing the ASGI connection with a raw stack trace.
        logger.exception("Unhandled error while running task %s", task_id)
        try:
            await websocket.send_json({"type": "task_failed", "reason": "error", "detail": str(exc)})
        except (WebSocketDisconnect, RuntimeError):
            pass
    finally:
        receiver_task.cancel()
        try:
            await websocket.close()
        except RuntimeError:
            pass

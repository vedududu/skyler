from __future__ import annotations

from typing import Any, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.manager import MemoryManager
from app.tools.base import Tool
from app.tools.schemas import MEMORY_RECALL_SCHEMA


class MemoryRecallTool(Tool):
    name = "memory_recall"
    schema = MEMORY_RECALL_SCHEMA

    def __init__(self, session_factory: Callable[[], AsyncSession], memory_manager: MemoryManager) -> None:
        self._session_factory = session_factory
        self._memory = memory_manager

    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        query = args["query"]
        layer = args.get("layer", "both")
        top_k = args.get("top_k", 5)

        async with self._session_factory() as session:
            return await self._memory.recall(session, query, layer, top_k)

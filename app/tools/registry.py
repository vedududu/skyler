from __future__ import annotations

from typing import Any, Callable

from sqlalchemy.ext.asyncio import AsyncSession

from app.memory.manager import MemoryManager
from app.tools.base import Tool
from app.tools.code_execution import CodeExecutionTool
from app.tools.fetch_page import FetchPageTool
from app.tools.memory_recall import MemoryRecallTool
from app.tools.schemas import ONLINE_ONLY_TOOLS, schemas_for_task
from app.tools.web_search import WebSearchTool


class ToolRegistry:
    """Holds tool instances and dispatches calls by name (SPEC.md section 5)."""

    def __init__(self, session_factory: Callable[[], AsyncSession], memory_manager: MemoryManager) -> None:
        self._tools: dict[str, Tool] = {
            "web_search": WebSearchTool(),
            "fetch_page": FetchPageTool(),
            "code_execution": CodeExecutionTool(),
            "memory_recall": MemoryRecallTool(session_factory, memory_manager),
        }

    def schemas_for_task(self, *, offline: bool) -> list[dict[str, Any]]:
        return schemas_for_task(offline=offline)

    def cancel_running(self) -> None:
        """Ask every tool holding in-flight work to abandon it (SPEC.md 6.5).
        Only code_execution has anything to cancel today; the rest are short
        network or database calls that finish on their own."""
        for tool in self._tools.values():
            cancel = getattr(tool, "cancel_running", None)
            if cancel is not None:
                cancel()

    async def dispatch(self, name: str, args: dict[str, Any], *, offline: bool) -> dict[str, Any]:
        if offline and name in ONLINE_ONLY_TOOLS:
            # Defense-in-depth: grammar/schema shouldn't offer these tools at all when
            # offline, but reject explicitly rather than attempting network I/O.
            return {"error": "tool_unavailable_offline", "detail": f"{name} is disabled in offline mode"}

        tool = self._tools.get(name)
        if tool is None:
            return {"error": "unknown_tool", "detail": f"No such tool: {name}"}

        return await tool.execute(args)

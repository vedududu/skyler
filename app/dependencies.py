"""Process-wide singletons shared across requests. A single-user, single-process
deployment (SPEC.md 7.1) means simple module-level singletons are sufficient —
no per-request dependency injection container needed.
"""
from __future__ import annotations

from functools import lru_cache

from app.db.session import SessionLocal
from app.llm.router import LLMRouter
from app.memory.manager import MemoryManager
from app.orchestrator.budget import BudgetTracker
from app.tools.registry import ToolRegistry


@lru_cache
def get_llm_router() -> LLMRouter:
    return LLMRouter()


@lru_cache
def get_memory_manager() -> MemoryManager:
    return MemoryManager()


@lru_cache
def get_budget_tracker() -> BudgetTracker:
    return BudgetTracker()


@lru_cache
def get_tool_registry() -> ToolRegistry:
    return ToolRegistry(SessionLocal, get_memory_manager())

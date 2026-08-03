"""Canonical tool JSON Schemas — SPEC.md section 5.

Defined once here; the LLM router translates these into each backend's native
calling convention (GBNF grammar for local llama.cpp, native tool-use format
for Claude/GPT) rather than each tool owning its own per-backend definition.
"""
from __future__ import annotations

from typing import Any

WEB_SEARCH_SCHEMA: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Search the web for current information. Only available when online "
        "(not registered at all in offline mode)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

FETCH_PAGE_SCHEMA: dict[str, Any] = {
    "name": "fetch_page",
    "description": (
        "Open one URL from a web_search result and read its text. web_search only "
        "returns short snippets; when the answer isn't in a snippet, fetch the most "
        "promising result's URL with this. Always pass `query` describing what you "
        "are looking for — long pages are truncated to the passage matching it. "
        "Only available when online (not registered at all in offline mode)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {"type": "string", "description": "Absolute http(s) URL, normally taken from a web_search result"},
            "query": {
                "type": "string",
                "description": "What you're looking for on the page; selects which passage is returned",
            },
            "max_chars": {"type": "integer", "default": 4000, "minimum": 500, "maximum": 8000},
        },
        "required": ["url"],
        "additionalProperties": False,
    },
}

CODE_EXECUTION_SCHEMA: dict[str, Any] = {
    "name": "code_execution",
    "description": (
        "Execute code in an isolated sandbox and return stdout/stderr/exit code. "
        "No network access. Supports python, javascript, and bash."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "language": {"type": "string", "enum": ["python", "javascript", "bash"]},
            "code": {"type": "string"},
            "timeout_seconds": {"type": "integer", "default": 10, "minimum": 1, "maximum": 60},
        },
        "required": ["language", "code"],
        "additionalProperties": False,
    },
}

MEMORY_RECALL_SCHEMA: dict[str, Any] = {
    "name": "memory_recall",
    "description": "Search long-term memory for relevant facts or past task episodes.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "layer": {"type": "string", "enum": ["semantic", "episodic", "both"], "default": "both"},
            "top_k": {"type": "integer", "default": 5},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
}

ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    WEB_SEARCH_SCHEMA,
    FETCH_PAGE_SCHEMA,
    CODE_EXECUTION_SCHEMA,
    MEMORY_RECALL_SCHEMA,
]

# Both reach the network, so both are withheld offline (SPEC.md 5.1 / 5.4 / 6.6).
ONLINE_ONLY_TOOLS = frozenset({"web_search", "fetch_page"})


def schemas_for_task(*, offline: bool) -> list[dict[str, Any]]:
    """Network tools are not registered at all when offline (SPEC.md 5.1 / 5.4 / 6.6)."""
    if offline:
        return [s for s in ALL_TOOL_SCHEMAS if s["name"] not in ONLINE_ONLY_TOOLS]
    return list(ALL_TOOL_SCHEMAS)

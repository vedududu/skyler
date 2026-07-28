"""Runaway-loop detection — SPEC.md section 6.3. Two independent safety nets:
a repeated-action detector (catches a stuck loop early) and a hard step cap
(catches novel-but-unproductive actions that evade the former).
"""
from __future__ import annotations

import json
from typing import Any


class RepeatedActionDetector:
    def __init__(self, threshold: int) -> None:
        self._threshold = threshold
        self._last_signature: str | None = None
        self._repeat_count = 0

    @staticmethod
    def _signature(tool_name: str, arguments: dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"

    def would_be_stuck(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Checked *before* executing a proposed action: would executing it make
        this the `threshold`-th consecutive repeat? Lets the caller intercept and
        escalate instead of dispatching a redundant tool call."""
        signature = self._signature(tool_name, arguments)
        prospective_count = self._repeat_count + 1 if signature == self._last_signature else 1
        return prospective_count >= self._threshold

    def record(self, tool_name: str, arguments: dict[str, Any]) -> None:
        """Call after actually executing an action to update the running count."""
        signature = self._signature(tool_name, arguments)
        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature = signature
            self._repeat_count = 1

    def reset(self) -> None:
        self._last_signature = None
        self._repeat_count = 0

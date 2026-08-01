"""Runaway-loop detection — SPEC.md section 6.3. Two independent safety nets:
a repeated-action detector (catches a stuck loop early) and a hard step cap
(catches novel-but-unproductive actions that evade the former).
"""
from __future__ import annotations

import json
from typing import Any


class RepeatedActionDetector:
    """Catches two shapes of stuck loop.

    The obvious one is the identical action repeated verbatim. The one that
    actually shows up in practice is a model that keeps calling the same tool
    with *slightly* varied arguments and keeps getting the same useless answer
    back — retrying memory_recall with reworded queries against an empty store,
    for instance. Matching only on exact arguments walks straight past that and
    burns the whole step budget, so SPEC.md 6.3's "without a materially
    different observation" is tracked as its own signal.
    """

    def __init__(self, threshold: int) -> None:
        self._threshold = threshold
        self._last_signature: str | None = None
        self._repeat_count = 0
        self._last_tool: str | None = None
        self._last_observation: str | None = None
        self._no_progress_count = 0

    @staticmethod
    def _signature(tool_name: str, arguments: dict[str, Any]) -> str:
        return f"{tool_name}:{json.dumps(arguments, sort_keys=True)}"

    @staticmethod
    def _observation_key(observation: dict[str, Any] | None) -> str:
        return json.dumps(observation, sort_keys=True, default=str)

    def would_be_stuck(self, tool_name: str, arguments: dict[str, Any]) -> bool:
        """Checked *before* executing a proposed action: would executing it make
        this the `threshold`-th consecutive unproductive step? Lets the caller
        intercept and escalate instead of dispatching a redundant tool call."""
        signature = self._signature(tool_name, arguments)
        identical = self._repeat_count + 1 if signature == self._last_signature else 1
        if identical >= self._threshold:
            return True

        # Same tool that has been returning an unchanging observation. The
        # arguments may differ every time; what makes it a loop is that nothing
        # the model does is moving the result.
        if tool_name == self._last_tool:
            return self._no_progress_count + 1 >= self._threshold
        return False

    def record(
        self, tool_name: str, arguments: dict[str, Any], observation: dict[str, Any] | None = None
    ) -> None:
        """Call after actually executing an action to update the running counts."""
        signature = self._signature(tool_name, arguments)
        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._last_signature = signature
            self._repeat_count = 1

        # Counts consecutive steps where this tool returned an unchanged result.
        # A caller that doesn't supply the observation gets the benefit of the
        # doubt (count 0, no evidence either way) — guessing would turn ordinary
        # repeated tool use into a false stuck.
        observation_key = self._observation_key(observation) if observation is not None else None
        if observation_key is None:
            self._no_progress_count = 0
        elif tool_name == self._last_tool and observation_key == self._last_observation:
            self._no_progress_count += 1
        else:
            self._no_progress_count = 1
        self._last_tool = tool_name
        self._last_observation = observation_key

    def reset(self) -> None:
        self._last_signature = None
        self._repeat_count = 0
        self._last_tool = None
        self._last_observation = None
        self._no_progress_count = 0

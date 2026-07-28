"""Tool base class and dispatch-level error handling — SPEC.md section 6.1/6.2.

A tool's `execute` should only raise for genuine dispatcher-level failures
(network unreachable, Docker daemon down) — those get retried with backoff.
Anything that is a normal-but-unsuccessful *result* (a failed search, a
non-zero exit code from executed code) must be returned as data, not raised,
so the agent can reason about it as an observation rather than the task
crashing.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

import jsonschema
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)


class ToolDispatchError(Exception):
    """A transient, retryable failure in calling the tool itself (not the tool's result)."""


class ToolValidationError(Exception):
    """Arguments didn't match the tool's schema — not retried, returned as an observation."""


class Tool(ABC):
    name: str
    schema: dict[str, Any]

    @abstractmethod
    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        """Perform the tool action. Raise ToolDispatchError for transient failures."""

    def validate(self, args: dict[str, Any]) -> None:
        try:
            jsonschema.validate(args, self.schema["parameters"])
        except jsonschema.ValidationError as exc:
            raise ToolValidationError(str(exc)) from exc

    @retry(
        retry=retry_if_exception_type(ToolDispatchError),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=4),
        reraise=True,
    )
    async def _run_with_retry(self, args: dict[str, Any]) -> dict[str, Any]:
        return await self._run(args)

    async def execute(self, args: dict[str, Any]) -> dict[str, Any]:
        """Validate, then run with exponential backoff (1s/2s/4s, max 3 attempts)
        on transient failures. On exhausted retries, returns an error observation
        instead of raising, so the agent's next Thought step can reason about it."""
        try:
            self.validate(args)
        except ToolValidationError as exc:
            return {"error": "invalid_tool_call", "detail": str(exc)}

        try:
            return await self._run_with_retry(args)
        except ToolDispatchError as exc:
            logger.warning("tool %s exhausted retries: %s", self.name, exc)
            return {"error": f"{self.name}_unavailable", "detail": str(exc)}

"""Common types shared by the local and cloud LLM backends, so the
Orchestrator never has to know which one actually served a given step
(SPEC.md section 3: the LLM Router abstracts local vs. cloud behind one
interface, translating the canonical tool schema into each backend's own
calling convention).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ChatMessage:
    role: Role
    content: str
    tool_call_id: str | None = None  # set on role="tool" replies
    name: str | None = None  # tool name, set on role="tool" replies


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass
class LLMResponse:
    thought: str
    tool_call: ToolCall | None
    final_answer: str | None
    usage: Usage = field(default_factory=Usage)
    provider: str = "local"


class LLMBackend:
    async def step(
        self, messages: list[ChatMessage], tool_schemas: list[dict[str, Any]]
    ) -> LLMResponse:
        raise NotImplementedError

    async def complete_json(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        """A one-off structured completion shaped by the caller's own schema,
        outside the ReAct thought/action envelope.

        `step()` constrains every response to that envelope, which is right
        during the loop but makes it impossible to ask the model for any other
        JSON shape — the end-of-task memory extraction (SPEC.md 4) needs
        `{episode_summary, facts}`, which `step()` can never produce.
        """
        raise NotImplementedError

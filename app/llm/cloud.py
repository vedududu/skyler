"""Cloud backends — Claude and GPT, used only for approval-gated escalation
(SPEC.md 3.2). Native provider tool-use APIs are trusted to produce valid
calls, so no grammar constraint is needed here (unlike the local backend).

Both backends are given a synthetic `final_answer` tool alongside the real
tool schemas, so "the model is done" is expressed the same way (a tool call)
regardless of which backend answered — this keeps the Orchestrator's loop
logic backend-agnostic.
"""
from __future__ import annotations

import json
from typing import Any

import anthropic
import openai

from app.config import get_secrets, get_settings
from app.llm.action_schema import FINAL_ANSWER_TOOL_NAME
from app.llm.base import ChatMessage, LLMBackend, LLMResponse, ToolCall, Usage
from app.tools.base import ToolDispatchError

_FINAL_ANSWER_SCHEMA: dict[str, Any] = {
    "name": FINAL_ANSWER_TOOL_NAME,
    "description": "Call this when the task is complete, with the final answer for the user.",
    "parameters": {
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
    },
}


class AnthropicBackend(LLMBackend):
    provider = "claude"

    async def step(
        self, messages: list[ChatMessage], tool_schemas: list[dict[str, Any]]
    ) -> LLMResponse:
        settings = get_settings()
        api_key = get_secrets().anthropic_api_key
        if not api_key:
            raise ToolDispatchError("Anthropic API key not configured")

        client = anthropic.AsyncAnthropic(api_key=api_key)
        system = "\n".join(m.content for m in messages if m.role == "system") or None
        chat_messages = _to_anthropic_messages(messages)
        tools = [_to_anthropic_tool(s) for s in [*tool_schemas, _FINAL_ANSWER_SCHEMA]]

        try:
            response = await client.messages.create(
                model=settings.anthropic_model,
                max_tokens=2048,
                system=system,
                messages=chat_messages,
                tools=tools,
            )
        except anthropic.APIConnectionError as exc:
            raise ToolDispatchError(f"Anthropic unreachable: {exc}") from exc
        except anthropic.RateLimitError as exc:
            raise ToolDispatchError(f"Anthropic rate limited: {exc}") from exc
        except anthropic.APIStatusError as exc:
            if exc.status_code >= 500:
                raise ToolDispatchError(f"Anthropic server error: {exc}") from exc
            raise

        thought = "".join(b.text for b in response.content if b.type == "text")
        tool_use = next((b for b in response.content if b.type == "tool_use"), None)
        usage = Usage(response.usage.input_tokens, response.usage.output_tokens)

        if tool_use is None:
            return LLMResponse(thought=thought, tool_call=None, final_answer=thought, usage=usage, provider=self.provider)
        if tool_use.name == FINAL_ANSWER_TOOL_NAME:
            return LLMResponse(
                thought=thought, tool_call=None, final_answer=tool_use.input["answer"], usage=usage, provider=self.provider
            )
        return LLMResponse(
            thought=thought,
            tool_call=ToolCall(id=tool_use.id, name=tool_use.name, arguments=tool_use.input),
            final_answer=None,
            usage=usage,
            provider=self.provider,
        )


class OpenAIBackend(LLMBackend):
    provider = "gpt"

    async def step(
        self, messages: list[ChatMessage], tool_schemas: list[dict[str, Any]]
    ) -> LLMResponse:
        settings = get_settings()
        api_key = get_secrets().openai_api_key
        if not api_key:
            raise ToolDispatchError("OpenAI API key not configured")

        client = openai.AsyncOpenAI(api_key=api_key)
        tools = [_to_openai_tool(s) for s in [*tool_schemas, _FINAL_ANSWER_SCHEMA]]

        try:
            response = await client.chat.completions.create(
                model=settings.openai_model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                tools=tools,
                tool_choice="auto",
            )
        except openai.APIConnectionError as exc:
            raise ToolDispatchError(f"OpenAI unreachable: {exc}") from exc
        except openai.RateLimitError as exc:
            raise ToolDispatchError(f"OpenAI rate limited: {exc}") from exc
        except openai.APIStatusError as exc:
            if exc.status_code >= 500:
                raise ToolDispatchError(f"OpenAI server error: {exc}") from exc
            raise

        message = response.choices[0].message
        usage = Usage(response.usage.prompt_tokens, response.usage.completion_tokens)
        thought = message.content or ""

        if not message.tool_calls:
            return LLMResponse(thought=thought, tool_call=None, final_answer=thought, usage=usage, provider=self.provider)

        call = message.tool_calls[0]
        arguments = json.loads(call.function.arguments)
        if call.function.name == FINAL_ANSWER_TOOL_NAME:
            return LLMResponse(
                thought=thought, tool_call=None, final_answer=arguments["answer"], usage=usage, provider=self.provider
            )
        return LLMResponse(
            thought=thought,
            tool_call=ToolCall(id=call.id, name=call.function.name, arguments=arguments),
            final_answer=None,
            usage=usage,
            provider=self.provider,
        )


def _to_anthropic_messages(messages: list[ChatMessage]) -> list[dict[str, Any]]:
    return [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]


def _to_anthropic_tool(schema: dict[str, Any]) -> dict[str, Any]:
    return {"name": schema["name"], "description": schema["description"], "input_schema": schema["parameters"]}


def _to_openai_tool(schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": schema["name"],
            "description": schema["description"],
            "parameters": schema["parameters"],
        },
    }

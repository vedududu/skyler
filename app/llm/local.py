"""Local backend — llama.cpp server (llama-server), OpenAI-compatible endpoint,
CPU inference (SPEC.md 3.1). No CUDA GPU on the target hardware, so this is
Qwen2.5-7B-Instruct Q4_K_M via llama.cpp, not vLLM.
"""
from __future__ import annotations

import json
import uuid
from typing import Any

import httpx

from app.config import get_settings
from app.llm.action_schema import FINAL_ANSWER_TOOL_NAME, build_action_envelope_schema
from app.llm.base import ChatMessage, LLMBackend, LLMResponse, ToolCall, Usage
from app.tools.base import ToolDispatchError


class LocalLLMBackend(LLMBackend):
    provider = "local"

    async def step(
        self, messages: list[ChatMessage], tool_schemas: list[dict[str, Any]]
    ) -> LLMResponse:
        envelope_schema = build_action_envelope_schema(tool_schemas)
        body = await self._post(messages, envelope_schema, schema_name="react_action")

        content = body["choices"][0]["message"]["content"]
        parsed = json.loads(content)  # grammar-constrained: guaranteed valid JSON matching the schema

        usage = body.get("usage", {})
        return _to_llm_response(parsed, usage, provider=self.provider)

    async def complete_json(
        self, messages: list[ChatMessage], schema: dict[str, Any]
    ) -> tuple[dict[str, Any], Usage]:
        body = await self._post(messages, schema, schema_name="structured_output")

        parsed = json.loads(body["choices"][0]["message"]["content"])
        usage = body.get("usage", {})
        return parsed, Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))

    async def _post(
        self, messages: list[ChatMessage], schema: dict[str, Any], *, schema_name: str
    ) -> dict[str, Any]:
        settings = get_settings()
        payload = {
            "model": settings.local_model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "schema": schema, "strict": True},
            },
        }

        try:
            async with httpx.AsyncClient(timeout=settings.local_llm_timeout_seconds) as client:
                response = await client.post(
                    f"{settings.local_llm_base_url}/v1/chat/completions", json=payload
                )
        except httpx.TimeoutException as exc:
            raise ToolDispatchError(f"local LLM request timed out: {exc}") from exc
        except httpx.NetworkError as exc:
            raise ToolDispatchError(f"local LLM unreachable: {exc}") from exc

        if response.status_code >= 500:
            raise ToolDispatchError(f"local LLM server error ({response.status_code})")
        response.raise_for_status()

        return response.json()


def _to_llm_response(parsed: dict[str, Any], usage: dict[str, Any], *, provider: str) -> LLMResponse:
    thought = parsed["thought"]
    action = parsed["action"]

    if action["tool"] == FINAL_ANSWER_TOOL_NAME:
        return LLMResponse(
            thought=thought,
            tool_call=None,
            final_answer=action["arguments"]["answer"],
            usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
            provider=provider,
        )

    return LLMResponse(
        thought=thought,
        tool_call=ToolCall(id=str(uuid.uuid4()), name=action["tool"], arguments=action["arguments"]),
        final_answer=None,
        usage=Usage(usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)),
        provider=provider,
    )

"""Builds the JSON Schema 'envelope' the local model must fill in each ReAct
step: a thought plus exactly one action (a tool call, or a final answer).

This is what gets grammar-constrained via llama-server's structured-output
support (SPEC.md 3.1) so the 7B model physically cannot emit invalid JSON —
constrained decoding, chosen over free-text ReAct parsing or relying on the
model's native (unreliable at this size) function-calling format.
"""
from __future__ import annotations

from typing import Any

FINAL_ANSWER_TOOL_NAME = "final_answer"

_FINAL_ANSWER_VARIANT: dict[str, Any] = {
    "type": "object",
    "properties": {
        "tool": {"const": FINAL_ANSWER_TOOL_NAME},
        "arguments": {
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": False,
        },
    },
    "required": ["tool", "arguments"],
    "additionalProperties": False,
}


def build_action_envelope_schema(tool_schemas: list[dict[str, Any]]) -> dict[str, Any]:
    variants = [
        {
            "type": "object",
            "properties": {
                "tool": {"const": schema["name"]},
                "arguments": schema["parameters"],
            },
            "required": ["tool", "arguments"],
            "additionalProperties": False,
        }
        for schema in tool_schemas
    ]
    variants.append(_FINAL_ANSWER_VARIANT)

    return {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "description": "Brief reasoning about the next step"},
            "action": {"oneOf": variants},
        },
        "required": ["thought", "action"],
        "additionalProperties": False,
    }

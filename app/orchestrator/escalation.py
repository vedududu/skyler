"""Escalation advisor — SPEC.md section 3.2. Decides *which* cloud provider to
recommend when escalation is warranted; the decision to actually call a cloud
model always still goes through the human approval gate in runner.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.llm.base import ToolCall
from app.llm.router import PROVIDER_CLAUDE, PROVIDER_GPT

# Tool-heavy / code-heavy steps lean Claude (strong tool-use + coding);
# everything else (broad-knowledge, long-context recall) leans GPT. This is a
# simple, explainable heuristic — the rationale is shown to the user in the
# approval prompt precisely so a bad recommendation is easy to override.
_CLAUDE_LEANING_TOOLS = {"code_execution"}


@dataclass
class EscalationRecommendation:
    provider: str
    rationale: str


def recommend_provider(last_tool_call: ToolCall | None, stuck_reason: str) -> EscalationRecommendation:
    if last_tool_call is not None and last_tool_call.name in _CLAUDE_LEANING_TOOLS:
        return EscalationRecommendation(
            provider=PROVIDER_CLAUDE,
            rationale=f"Task involves {last_tool_call.name}; Claude tends to be stronger at tool-use/coding tasks.",
        )
    return EscalationRecommendation(
        provider=PROVIDER_GPT,
        rationale=f"Local model {stuck_reason}; escalating to a larger model for broader reasoning.",
    )

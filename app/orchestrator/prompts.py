from __future__ import annotations

from app.memory.manager import MemoryContext

_BASE_INSTRUCTIONS = (
    "You are Skyler, an autonomous task-planning agent. You work step by step: "
    "each turn, think briefly then either call exactly one tool or give a final answer. "
    "Only give a final answer once the goal is genuinely satisfied. "
    "If a tool call's result doesn't look like what you expected (an error, empty "
    "output, or anything else surprising), that means your last attempt had a bug — "
    "change your approach on the next try. Never repeat the exact same tool call with "
    "the exact same arguments; if it didn't work once, it won't work again unchanged. "
    "code_execution only returns what your code explicitly prints to stdout — a bare "
    "expression like `result` produces no output on its own, so always use print(...) "
    "to see a value. "
    "Every code_execution call runs in a brand-new sandbox with nothing carried over: "
    "variables, files, and imports from an earlier call do not exist. Each snippet must "
    "be self-contained and print what you need to know. "
    "There is no tool for saving to memory, and you do not need one — anything durable "
    "from this task is stored automatically once it finishes. memory_recall only reads "
    "what was saved by *earlier* tasks, so it cannot confirm something you were just "
    "told. If the user asks you to remember something, simply acknowledge it and finish."
)

_OFFLINE_NOTE = (
    "You are running in OFFLINE mode: web search and escalation to a cloud model are "
    "not available. If the goal truly cannot be completed without them, say so plainly "
    "in your final answer instead of guessing."
)


def build_system_prompt(goal: str, memory_context: MemoryContext, *, offline: bool) -> str:
    parts = [_BASE_INSTRUCTIONS]
    if offline:
        parts.append(_OFFLINE_NOTE)
    memory_block = memory_context.as_prompt_block()
    if memory_block:
        parts.append(memory_block)
    parts.append(f"Goal: {goal}")
    return "\n\n".join(parts)


_VOICE_SUMMARY_INSTRUCTIONS = (
    "Rewrite the following task result as a short, warm, conversational spoken reply "
    "(1-3 sentences) for a voice assistant named Skyler. Don't read out raw data "
    "structures or step-by-step reasoning, just the natural-language upshot."
)


def build_voice_summary_prompt(result: str) -> str:
    return f"{_VOICE_SUMMARY_INSTRUCTIONS}\n\nTask result:\n{result}"


_MEMORY_EXTRACTION_INSTRUCTIONS = (
    "Summarize this completed task in 1-2 sentences (for episodic memory), and list any "
    "durable facts about the user or domain worth remembering long-term (for semantic "
    "memory). A durable fact is something still true and useful in a *later, unrelated* "
    "task — a preference, a setting, a stable detail about the user or their environment. "
    "One-off results of this particular task are not durable facts. If there are none, "
    "return an empty list."
)

# Shapes the response directly (see LLMBackend.complete_json) rather than only
# asking for JSON in prose: the local model answers under a constrained decoder,
# so the schema is what actually guarantees these fields come back.
MEMORY_EXTRACTION_SCHEMA = {
    "type": "object",
    "properties": {
        "episode_summary": {
            "type": "string",
            "description": "1-2 sentence summary of what this task did and how it turned out",
        },
        "facts": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Durable facts worth recalling in future unrelated tasks; empty if none",
        },
    },
    "required": ["episode_summary", "facts"],
    "additionalProperties": False,
}


def build_memory_extraction_prompt(goal: str, result: str) -> str:
    return f"{_MEMORY_EXTRACTION_INSTRUCTIONS}\n\nGoal: {goal}\nResult: {result}"

import pytest

from app.orchestrator.grounding import (
    GROUNDING_CHECK_ACTION,
    GroundingGate,
    looks_like_factual_recall,
)


@pytest.mark.parametrize("goal", [
    "name the PMs of India alphabetically",
    "List all the countries in the European Union",
    "who was the first person to walk on the moon",
    "when did the Berlin Wall fall",
    "what year was the Eiffel Tower completed",
])
def test_recall_goals_are_detected(goal):
    assert looks_like_factual_recall(goal)


@pytest.mark.parametrize("goal", [
    # The motivating counter-example: factual-sounding, but derivable.
    "compute the sum of primes below 1000",
    "calculate the 20th Fibonacci number",
    "list the files in my project directory",
    "name the functions defined in this codebase",
    "remember that I prefer dark mode",
    "write a haiku about autumn",
])
def test_computed_and_local_goals_are_not_detected(goal):
    assert not looks_like_factual_recall(goal)


def test_gate_stays_shut_for_non_recall_goals():
    gate = GroundingGate("compute the sum of primes below 1000", offline=True)
    assert gate.correction_for_final_answer() is None


def test_gate_fires_once_on_ungrounded_recall():
    gate = GroundingGate("name the PMs of India alphabetically", offline=True)

    first = gate.correction_for_final_answer()
    assert first is not None
    assert "offline" in first

    # Never twice: one second look, not a self-doubt loop.
    assert gate.correction_for_final_answer() is None


def test_offline_correction_demands_an_answer_and_forbids_tools():
    """Both halves are load-bearing, and each was lost once while fixing the
    other: a wording that only forbade refusal sent the model tool-hunting on a
    loop, and one that only forbade tools let it answer with the caveat alone.
    """
    gate = GroundingGate("name the first three presidents of the United States", offline=True)
    correction = gate.correction_for_final_answer()

    # Must answer rather than refuse...
    assert "next message must be the final answer" in correction
    assert "not acceptable" in correction
    # ...must not go looking for a source that cannot exist offline...
    assert "Do not call any tool" in correction
    # ...and must still hedge, or this trades over-refusal back for the
    # unhedged confabulation the gate exists to stop.
    assert "could not verify" in correction


def test_online_correction_directs_to_search():
    gate = GroundingGate("who was the first person to walk on the moon", offline=False)
    correction = gate.correction_for_final_answer()
    assert correction is not None
    assert "web_search" in correction


def test_successful_search_grounds_the_answer():
    gate = GroundingGate("who was the first person to walk on the moon", offline=False)
    gate.record_tool_use("web_search", {"results": [{"title": "Apollo 11"}]})
    assert gate.correction_for_final_answer() is None


def test_failed_search_does_not_ground_the_answer():
    gate = GroundingGate("who was the first person to walk on the moon", offline=False)
    gate.record_tool_use("web_search", {"error": "network_unreachable"})
    assert gate.correction_for_final_answer() is not None


def test_unrelated_tool_does_not_ground_the_answer():
    gate = GroundingGate("name the PMs of India alphabetically", offline=True)
    gate.record_tool_use("some_other_tool", {"ok": True})
    assert gate.correction_for_final_answer() is not None


def test_memory_recall_does_not_ground_world_knowledge():
    """Observed live: the model answered "the PMs of India" after a
    memory_recall that returned only user preferences and a summary of the
    earlier run that made the names up. A successful call is not a source."""
    gate = GroundingGate("name the PMs of India alphabetically", offline=True)
    gate.record_tool_use("memory_recall", {
        "semantic": ["prefers_concise_answers"],
        "episodic": ["The task was to list the prime ministers of India."],
    })
    assert gate.correction_for_final_answer() is not None


def test_code_execution_cannot_launder_recall_into_evidence():
    """Observed live: asked for the first three US presidents offline, the model
    ran `print(['George Washington', 'John Adams', 'Thomas Jefferson'][:3])` and
    the sandbox dutifully echoed it back. Running your own recall is not a
    lookup — the sandbox has no network."""
    gate = GroundingGate("name the first three presidents of the United States", offline=True)
    gate.record_tool_use("code_execution", {
        "stdout": "['George Washington', 'John Adams', 'Thomas Jefferson']",
        "exit_code": 0,
    })
    assert gate.correction_for_final_answer() is not None


def test_offline_recall_always_gets_one_pushback():
    """web_search is the only grounding source and it is never available
    offline, so an offline factual-recall answer is hedged by construction."""
    gate = GroundingGate("name the PMs of India alphabetically", offline=True)
    gate.record_tool_use("memory_recall", {"semantic": ["..."]})
    gate.record_tool_use("code_execution", {"stdout": "...", "exit_code": 0})
    assert gate.correction_for_final_answer() is not None


def test_replayed_grounding_check_does_not_refire_after_resume():
    """A task that crashed after the gate fired must not be gated again, or
    repeated crashes would keep it from ever finishing."""
    gate = GroundingGate("name the PMs of India alphabetically", offline=True)
    gate.record_tool_use(GROUNDING_CHECK_ACTION, {"ungrounded_final_answer": True})
    assert gate.correction_for_final_answer() is None


def test_replayed_search_grounds_after_resume():
    gate = GroundingGate("who was the first person to walk on the moon", offline=False)
    gate.record_tool_use("web_search", {"results": ["..."]})
    assert gate.correction_for_final_answer() is None

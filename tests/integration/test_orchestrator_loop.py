"""Drives TaskRunner with a scripted fake LLM/tools/memory (SPEC.md section 10)
to deterministically verify loop-safety and escalation logic, independent of
actual model quality. Requires a real Postgres+pgvector (see conftest.py) —
real Task/TaskStep/Escalation persistence is exactly what's under test.
"""
from __future__ import annotations

import asyncio
import uuid

import pytest
from sqlalchemy import select

from app.config import get_settings
from app.db.models import Escalation, Task, TaskStatus, TaskStep
from app.llm.base import ChatMessage, LLMResponse, ToolCall, Usage
from app.memory.manager import MemoryContext
from app.orchestrator.events import (
    ApprovalNeededEvent,
    StepEvent,
    TaskCompleteEvent,
    TaskFailedEvent,
)
from app.orchestrator.grounding import GROUNDING_CHECK_ACTION
from app.orchestrator.runner import TaskRunner
from app.tools.base import ToolDispatchError


class FakeBackend:
    def __init__(self, responses: list[LLMResponse], extraction: dict | None = None):
        self._responses = list(responses)
        self._extraction = extraction if extraction is not None else {"episode_summary": "did a thing", "facts": []}
        self.message_counts: list[int] = []  # len(messages) seen on each step() call
        self.tool_names_offered: list[list[str]] = []  # per step() call, for the grounding gate

    async def step(self, messages, tool_schemas):
        self.message_counts.append(len(messages))
        self.tool_names_offered.append([s["name"] for s in tool_schemas])
        if len(self._responses) > 1:
            return self._responses.pop(0)
        return self._responses[0]  # keep returning the last one if exhausted

    async def complete_json(self, messages, schema):
        return self._extraction, Usage(10, 10)


class FakeLLMRouter:
    def __init__(self, local: FakeBackend, cloud: FakeBackend | None = None):
        self._backends = {"local": local}
        if cloud is not None:
            self._backends["claude"] = cloud
            self._backends["gpt"] = cloud

    def backend_for(self, provider):
        return self._backends[provider]

    def estimate_cost_usd(self, provider, estimated_prompt_tokens, estimated_completion_tokens=300):
        return 0.02

    def actual_cost_usd(self, provider, usage):
        return 0.03


class FakeToolRegistry:
    def __init__(self, dispatch_delay: float = 0.0):
        self._dispatch_delay = dispatch_delay
        self.cancel_calls = 0

    def schemas_for_task(self, *, offline):
        # Non-empty so "which tools were offered on this step" is observable —
        # the grounding gate withholds them for one step (SPEC.md 6.8).
        schemas = [{"name": "memory_recall", "parameters": {"type": "object", "properties": {}}}]
        if not offline:
            schemas.append({"name": "web_search", "parameters": {"type": "object", "properties": {}}})
        return schemas

    async def dispatch(self, name, args, *, offline):
        if self._dispatch_delay:
            await asyncio.sleep(self._dispatch_delay)
        return {"ok": True}

    def cancel_running(self):
        self.cancel_calls += 1


class FakeMemoryManager:
    def __init__(self):
        self.written: list[tuple[str, list[str]]] = []

    async def retrieve_context(self, session, query, top_k_facts=5, top_k_episodes=3):
        return MemoryContext(semantic_facts=[], episode_summaries=[])

    async def write_task_memories(self, session, task_id, episode_summary, new_facts):
        self.written.append((episode_summary, new_facts))


class FakeBudgetTracker:
    def __init__(self, has_budget: bool = True):
        self._has_budget = has_budget

    async def has_budget(self, session):
        return self._has_budget


async def _make_task(session_factory, *, goal: str = "test goal", **kwargs) -> uuid.UUID:
    async with session_factory() as session:
        task = Task(goal=goal, **kwargs)
        session.add(task)
        await session.commit()
        return task.id


def _final_answer_response(answer: str) -> LLMResponse:
    return LLMResponse(thought="done", tool_call=None, final_answer=answer, usage=Usage(10, 10), provider="local")


async def _collect(runner) -> list:
    return [event async for event in runner.run()]


def _tool_call_response(name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        thought="working",
        tool_call=ToolCall(id=str(uuid.uuid4()), name=name, arguments=args),
        final_answer=None,
        usage=Usage(10, 10),
        provider="local",
    )


async def test_completes_with_final_answer(session_factory):
    task_id = await _make_task(session_factory)
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend([_final_answer_response("42")])),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert isinstance(events[-1], TaskCompleteEvent)
    assert events[-1].result == "42"

    async with session_factory() as session:
        task = await session.get(Task, task_id)
        assert task.status == TaskStatus.success


async def test_prompt_context_is_capped_not_unbounded(session_factory, monkeypatch):
    """Every step used to be replayed into the prompt forever, so prompt size —
    and per-token cost, since attention scales with context length — grew
    without bound across a long task. Measured live: 15.4 tok/s at 197 prompt
    tokens down to 11.3 tok/s at 553. max_context_steps bounds it."""
    monkeypatch.setattr(get_settings(), "max_context_steps", 3)
    # Distinct results per call so the loop-safety "same tool, unchanging
    # observation" detector (correctly) doesn't read this as a stuck loop —
    # FakeToolRegistry otherwise returns one constant observation forever.
    monkeypatch.setattr(get_settings(), "repeated_action_threshold", 100)

    task_id = await _make_task(session_factory, max_steps=10)
    responses = [_tool_call_response("web_search", {"query": f"q{i}"}) for i in range(8)]
    responses.append(_final_answer_response("done"))
    backend = FakeBackend(responses)
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(backend),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    [event async for event in runner.run()]

    # Message count must climb while still within the window, then plateau —
    # not keep growing one step at a time all the way to the final call.
    counts = backend.message_counts
    assert counts[0] < counts[-1], f"expected some early growth, got {counts}"
    assert counts[-1] == counts[-2] == counts[-3], f"prompt kept growing unbounded: {counts}"


async def test_extracted_facts_reach_semantic_memory(session_factory):
    """Regression: memory extraction used to go through step(), which forces the
    ReAct thought/action envelope, so the {episode_summary, facts} shape could
    never come back — every task silently stored zero facts and a crude
    "goal -> result" summary instead."""
    task_id = await _make_task(session_factory)
    extraction = {"episode_summary": "Computed a sum of primes.", "facts": ["The user works in Python."]}
    memory = FakeMemoryManager()
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend([_final_answer_response("76127")], extraction=extraction)),
        FakeToolRegistry(), memory, FakeBudgetTracker(),
    )

    [event async for event in runner.run()]

    assert memory.written == [("Computed a sum of primes.", ["The user works in Python."])]


async def test_memory_extraction_failure_still_completes_the_task(session_factory):
    """Extraction runs after the user already has their answer, so a failure
    there must degrade to a fallback summary, never fail the task."""
    class _FailingExtraction(FakeBackend):
        async def complete_json(self, messages, schema):
            raise ToolDispatchError("local LLM unreachable")

    task_id = await _make_task(session_factory)
    memory = FakeMemoryManager()
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(_FailingExtraction([_final_answer_response("42")])),
        FakeToolRegistry(), memory, FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert isinstance(events[-1], TaskCompleteEvent)
    summary, facts = memory.written[0]
    assert "test goal" in summary and facts == []


async def test_max_steps_exceeded(session_factory):
    task_id = await _make_task(session_factory, max_steps=2)
    # A different query each time so the repeated-action detector never fires;
    # only the hard step cap should end this task.
    responses = [_tool_call_response("web_search", {"query": f"q{i}"}) for i in range(5)]
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend(responses)),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert isinstance(events[-1], TaskFailedEvent)
    assert events[-1].reason == "max_steps_exceeded"


async def test_cancellation_stops_the_loop(session_factory):
    task_id = await _make_task(session_factory)
    responses = [_tool_call_response("web_search", {"query": f"q{i}"}) for i in range(50)]
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend(responses)),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    collected = []
    async for event in runner.run():
        collected.append(event)
        if len(collected) == 2:
            runner.cancel()

    assert isinstance(collected[-1], TaskFailedEvent)
    assert collected[-1].reason == "cancelled"


async def test_cancel_interrupts_an_in_flight_tool_call(session_factory):
    """SPEC.md 6.5 — cancel is accepted mid-tool-execution. Checking a flag only
    between steps means a cancel waits out the current LLM call plus tool call,
    which on CPU inference is tens of seconds of ignoring the user."""
    task_id = await _make_task(session_factory)
    tools = FakeToolRegistry(dispatch_delay=30.0)  # would hang the step if not interrupted
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend([_tool_call_response("code_execution", {"language": "python", "code": "x"})])),
        tools, FakeMemoryManager(), FakeBudgetTracker(),
    )

    async def cancel_soon():
        await asyncio.sleep(0.2)
        runner.cancel()

    asyncio.create_task(cancel_soon())
    events = await asyncio.wait_for(
        _collect(runner), timeout=10.0  # must finish well before the 30s dispatch
    )

    assert isinstance(events[-1], TaskFailedEvent)
    assert events[-1].reason == "cancelled"
    assert tools.cancel_calls == 1, "cancel did not reach the tools to kill in-flight work"


async def test_cancel_marks_the_task_cancelled_in_the_database(session_factory):
    task_id = await _make_task(session_factory)
    tools = FakeToolRegistry(dispatch_delay=30.0)
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend([_tool_call_response("code_execution", {"language": "python", "code": "x"})])),
        tools, FakeMemoryManager(), FakeBudgetTracker(),
    )

    async def cancel_soon():
        await asyncio.sleep(0.2)
        runner.cancel()

    asyncio.create_task(cancel_soon())
    await asyncio.wait_for(_collect(runner), timeout=10.0)

    async with session_factory() as session:
        task = await session.get(Task, task_id)
        assert task.status == TaskStatus.cancelled


async def test_stuck_loop_escalates_and_approval_switches_provider(session_factory, monkeypatch):
    settings = get_settings()
    monkeypatch.setattr(settings, "repeated_action_threshold", 2)

    task_id = await _make_task(session_factory)
    stuck = _tool_call_response("code_execution", {"language": "python", "code": "x"})
    local = FakeBackend([stuck, stuck, stuck])
    cloud = FakeBackend([_final_answer_response("fixed by cloud")])
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(local, cloud),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    collected = []
    async for event in runner.run():
        collected.append(event)
        if isinstance(event, ApprovalNeededEvent):
            assert event.recommended_provider == "claude"  # code_execution leans Claude
            runner.submit_approval(True, "claude")

    assert isinstance(collected[-1], TaskCompleteEvent)
    assert collected[-1].result == "fixed by cloud"

    async with session_factory() as session:
        stmt = select(Escalation).where(Escalation.task_id == task_id)
        escalation = (await session.execute(stmt)).scalar_one()
        assert escalation.approved is True
        assert escalation.chosen_provider == "claude"
        assert escalation.cost_usd == 0.03


async def test_budget_exceeded_skips_approval_and_stays_local(session_factory):
    task_id = await _make_task(session_factory, max_steps=3)
    stuck = _tool_call_response("code_execution", {"language": "python", "code": "x"})
    runner = TaskRunner(
        task_id, session_factory,
        FakeLLMRouter(FakeBackend([stuck, stuck, stuck])),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(has_budget=False),
    )

    events = [event async for event in runner.run()]

    assert not any(isinstance(e, ApprovalNeededEvent) for e in events)
    assert isinstance(events[-1], TaskFailedEvent)
    assert events[-1].reason == "max_steps_exceeded"


# --- Grounding gate (SPEC.md 6.8) -------------------------------------------
# Regression cover for a real failure: asked offline to name India's PMs, the
# local model invented names and the loop accepted them without a murmur.

_RECALL_GOAL = "name the PMs of India alphabetically"


async def test_ungrounded_factual_answer_is_handed_back_once(session_factory):
    task_id = await _make_task(session_factory, goal=_RECALL_GOAL, offline=True)
    backend = FakeBackend([
        _final_answer_response("Gandhi, Nehru; V P Singh; V P Singh"),
        # What the offline pushback asks for: a hedged partial answer. Not a
        # bare "I could not verify this offline" — that refusal is the failure
        # mode the correction wording exists to rule out (SPEC.md 6.8).
        _final_answer_response(
            "Indira Gandhi, Jawaharlal Nehru, V P Singh — I could not verify "
            "this offline, and the list may be incomplete."
        ),
    ])
    runner = TaskRunner(
        task_id, session_factory, FakeLLMRouter(backend),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    checks = [e for e in events if isinstance(e, StepEvent) and e.action["tool"] == GROUNDING_CHECK_ACTION]
    assert len(checks) == 1
    assert checks[0].observation["ungrounded_final_answer"] is True

    # The task still finishes, on the revised answer rather than the invented one.
    assert isinstance(events[-1], TaskCompleteEvent)
    assert events[-1].result.startswith("Indira Gandhi, Jawaharlal Nehru, V P Singh")
    assert "could not verify this offline" in events[-1].result

    # And the pushback is in the persisted trace, not just the event stream.
    async with session_factory() as session:
        steps = (await session.execute(
            select(TaskStep).where(TaskStep.task_id == task_id).order_by(TaskStep.step_number)
        )).scalars().all()
        assert [s.action_json["tool"] for s in steps] == [GROUNDING_CHECK_ACTION]


async def test_offline_pushback_withholds_tools_for_exactly_one_step(session_factory):
    """Told "do not call any tool", the model called one anyway — live, it
    looped on memory_recall until the step budget ran out. So the step after an
    offline pushback is offered no tools at all: `build_action_envelope_schema`
    then leaves final_answer as the only action the grammar admits.
    """
    task_id = await _make_task(session_factory, goal=_RECALL_GOAL, offline=True)
    backend = FakeBackend([
        _final_answer_response("Gandhi, Nehru; V P Singh; V P Singh"),
        _final_answer_response("Nehru, Shastri — unverified offline."),
    ])
    runner = TaskRunner(
        task_id, session_factory, FakeLLMRouter(backend),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert isinstance(events[-1], TaskCompleteEvent)
    # Step 1 saw the normal offline toolset; step 2 — the retry — saw nothing.
    assert backend.tool_names_offered[0] == ["memory_recall"]
    assert backend.tool_names_offered[1] == []


async def test_online_pushback_keeps_tools_so_the_model_can_search(session_factory):
    """The mirror of the test above: online the correction asks for a
    web_search, so withholding the tools would make it impossible to comply."""
    task_id = await _make_task(session_factory, goal=_RECALL_GOAL, offline=False)
    backend = FakeBackend([
        _final_answer_response("Gandhi, Nehru; V P Singh; V P Singh"),
        _tool_call_response("web_search", {"query": "prime ministers of india"}),
        _final_answer_response("Nehru, Shastri, Gandhi, ..."),
    ])
    runner = TaskRunner(
        task_id, session_factory, FakeLLMRouter(backend),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert isinstance(events[-1], TaskCompleteEvent)
    assert "web_search" in backend.tool_names_offered[1]


async def test_searched_answer_is_accepted_without_pushback(session_factory):
    task_id = await _make_task(session_factory, goal=_RECALL_GOAL)
    backend = FakeBackend([
        _tool_call_response("web_search", {"query": "prime ministers of india"}),
        _final_answer_response("Nehru, Shastri, Gandhi, ..."),
    ])
    runner = TaskRunner(
        task_id, session_factory, FakeLLMRouter(backend),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert not any(
        isinstance(e, StepEvent) and e.action["tool"] == GROUNDING_CHECK_ACTION for e in events
    )
    assert isinstance(events[-1], TaskCompleteEvent)


async def test_non_recall_goal_is_never_gated(session_factory):
    """The gate must not touch tasks that were already working — this goal is
    factual-sounding but derivable, and Qwen answers it correctly today."""
    task_id = await _make_task(
        session_factory, goal="compute the sum of primes below 1000", offline=True
    )
    runner = TaskRunner(
        task_id, session_factory, FakeLLMRouter(FakeBackend([_final_answer_response("76127")])),
        FakeToolRegistry(), FakeMemoryManager(), FakeBudgetTracker(),
    )

    events = [event async for event in runner.run()]

    assert not any(
        isinstance(e, StepEvent) and e.action["tool"] == GROUNDING_CHECK_ACTION for e in events
    )
    assert isinstance(events[-1], TaskCompleteEvent)
    assert events[-1].result == "76127"

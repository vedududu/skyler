"""Drives TaskRunner with a scripted fake LLM/tools/memory (SPEC.md section 10)
to deterministically verify loop-safety and escalation logic, independent of
actual model quality. Requires a real Postgres+pgvector (see conftest.py) —
real Task/TaskStep/Escalation persistence is exactly what's under test.
"""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import select

from app.config import get_settings
from app.db.models import Escalation, Task, TaskStatus
from app.llm.base import ChatMessage, LLMResponse, ToolCall, Usage
from app.memory.manager import MemoryContext
from app.orchestrator.events import ApprovalNeededEvent, TaskCompleteEvent, TaskFailedEvent
from app.orchestrator.runner import TaskRunner
from app.tools.base import ToolDispatchError


class FakeBackend:
    def __init__(self, responses: list[LLMResponse], extraction: dict | None = None):
        self._responses = list(responses)
        self._extraction = extraction if extraction is not None else {"episode_summary": "did a thing", "facts": []}

    async def step(self, messages, tool_schemas):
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
    def schemas_for_task(self, *, offline):
        return []

    async def dispatch(self, name, args, *, offline):
        return {"ok": True}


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


async def _make_task(session_factory, **kwargs) -> uuid.UUID:
    async with session_factory() as session:
        task = Task(goal="test goal", **kwargs)
        session.add(task)
        await session.commit()
        return task.id


def _final_answer_response(answer: str) -> LLMResponse:
    return LLMResponse(thought="done", tool_call=None, final_answer=answer, usage=Usage(10, 10), provider="local")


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

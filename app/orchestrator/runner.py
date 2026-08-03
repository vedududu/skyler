"""The ReAct loop itself — SPEC.md sections 2, 3, 6. One TaskRunner drives one
task from wherever it left off (fresh, or resumed from persisted TaskStep
rows after a crash) through to completion, failure, or cancellation.

Escalation is handled inline: when the repeated-action detector says the
*next* action would make this a stuck loop, we pause *before* executing it,
ask for approval, and if granted, ask the cloud model for a fresh action for
this same step instead — so nothing is executed twice.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.config import get_settings
from app.db.models import Escalation, FailureReason, Task, TaskSource, TaskStatus, TaskStep
from app.llm.base import ChatMessage, LLMResponse, ToolCall
from app.llm.router import PROVIDER_LOCAL, LLMRouter
from app.memory.manager import MemoryManager
from app.orchestrator.budget import BudgetTracker
from app.orchestrator.escalation import recommend_provider
from app.orchestrator.events import (
    ApprovalNeededEvent,
    BudgetExceededEvent,
    Event,
    StepEvent,
    TaskCompleteEvent,
    TaskFailedEvent,
)
from app.orchestrator.grounding import GROUNDING_CHECK_ACTION, GroundingGate
from app.orchestrator.loop_safety import RepeatedActionDetector
from app.orchestrator.prompts import (
    MEMORY_EXTRACTION_SCHEMA,
    build_memory_extraction_prompt,
    build_system_prompt,
    build_voice_summary_prompt,
)
from app.tools.base import ToolDispatchError
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)
SessionFactory = Callable[[], AsyncSession]


class _TaskCancelled(Exception):
    """Raised internally when cancel() fires while awaiting an LLM or tool call."""


class TaskRunner:
    def __init__(
        self,
        task_id: uuid.UUID,
        session_factory: SessionFactory,
        llm_router: LLMRouter,
        tool_registry: ToolRegistry,
        memory_manager: MemoryManager,
        budget_tracker: BudgetTracker,
    ) -> None:
        self._task_id = task_id
        self._session_factory = session_factory
        self._llm_router = llm_router
        self._tools = tool_registry
        self._memory = memory_manager
        self._budget = budget_tracker

        self._cancelled = False
        self._cancel_event = asyncio.Event()
        self._approval_future: asyncio.Future[tuple[bool, str | None]] | None = None
        self._escalation_result: LLMResponse | None = None

    def cancel(self) -> None:
        """SPEC.md 6.5 — accepted at any point, including mid-tool-execution.

        Checking a flag between steps isn't enough: one step here is an LLM call
        plus a tool call, which on CPU inference is tens of seconds. A cancel
        that only takes effect at the next step boundary leaves the user talking
        to something that keeps working long after they told it to stop.
        """
        self._cancelled = True
        self._cancel_event.set()
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.cancel()
        # Kill any sandbox container still running; nothing else reaps it.
        cancel_tools = getattr(self._tools, "cancel_running", None)
        if cancel_tools is not None:
            cancel_tools()

    async def _interruptible(self, coro):
        """Await `coro`, abandoning it the moment cancel() fires.

        The abandoned awaitable is cancelled rather than left running, so a
        cancelled task stops consuming the LLM server and Docker immediately.
        """
        work = asyncio.ensure_future(coro)
        waiter = asyncio.ensure_future(self._cancel_event.wait())
        try:
            done, _ = await asyncio.wait({work, waiter}, return_when=asyncio.FIRST_COMPLETED)
            if work in done:
                return work.result()
            raise _TaskCancelled
        finally:
            for pending in (work, waiter):
                if not pending.done():
                    pending.cancel()

    def submit_approval(self, approved: bool, provider: str | None = None) -> None:
        if self._approval_future is not None and not self._approval_future.done():
            self._approval_future.set_result((approved, provider))

    async def run(self) -> AsyncIterator[Event]:
        """Thin safety-net wrapper around _run_inner(): any exception the inner
        loop doesn't already handle itself (a missing optional dependency, an
        unexpected bug in a tool/backend) must still surface as a clean
        task_failed event and mark the DB row failed — not crash the caller
        (e.g. the WebSocket connection) with a raw traceback and leave the task
        stuck at status=running forever."""
        try:
            async for event in self._run_inner():
                yield event
        except Exception as exc:
            logger.exception("Unexpected error running task %s", self._task_id)
            async with self._session_factory() as session:
                await self._mark_task(session, TaskStatus.failed, failure_reason=FailureReason.error)
            yield TaskFailedEvent(reason="error", detail=str(exc))

    async def _run_inner(self) -> AsyncIterator[Event]:
        settings = get_settings()

        async with self._session_factory() as session:
            # Eager-load steps explicitly: a plain session.get() + lazy attribute
            # access would raise MissingGreenlet under AsyncSession.
            stmt = select(Task).options(selectinload(Task.steps)).where(Task.id == self._task_id)
            task = (await session.execute(stmt)).scalar_one_or_none()
            if task is None:
                raise ValueError(f"Unknown task_id: {self._task_id}")

            existing_steps = list(task.steps)
            step_number = existing_steps[-1].step_number + 1 if existing_steps else 1
            max_steps = task.max_steps or settings.max_steps

            memory_context = await self._memory.retrieve_context(session, task.goal)
            system_prompt = build_system_prompt(task.goal, memory_context, offline=task.offline)

            # One block of messages per step, replayed (crash resume) or live.
            # The prompt actually sent to the model is rebuilt from only the
            # last max_context_steps blocks each turn (see _bounded_messages) —
            # kept separate from this full list so a long task's prompt size
            # stays flat instead of growing every step. The full trace still
            # lives in task_steps regardless, so resumability is unaffected by
            # what the model currently sees.
            step_blocks: list[list[ChatMessage]] = [
                block for step in existing_steps if (block := _replay_step_messages(step))
            ]

            goal, offline, source = task.goal, task.offline, task.source

            # Built here, inside the session, because it reads the replayed
            # steps: after the commit below they're expired, and touching them
            # would lazy-load into the same MissingGreenlet this method already
            # eager-loads to avoid. Replayed tool calls have to count, or a task
            # resumed after its search would be told it never searched.
            grounding = GroundingGate(goal, offline=offline)
            for step in existing_steps:
                if step.action_json:
                    grounding.record_tool_use(
                        step.action_json.get("tool", ""), step.observation_json
                    )

            task.status = TaskStatus.running
            await session.commit()

        detector = RepeatedActionDetector(settings.repeated_action_threshold)
        tool_schemas = self._tools.schemas_for_task(offline=offline)

        # Set for exactly one step after an offline grounding pushback; see the
        # comment where it's raised for why asking nicely wasn't enough.
        force_final_answer = False

        while True:
            if self._cancelled:
                async for event in self._finish_cancelled():
                    yield event
                return

            if step_number > max_steps:
                async with self._session_factory() as session:
                    await self._mark_task(session, TaskStatus.failed, failure_reason=FailureReason.max_steps_exceeded)
                yield TaskFailedEvent(reason="max_steps_exceeded", detail=f"Exceeded {max_steps} steps")
                return

            messages = _bounded_messages(system_prompt, step_blocks, settings.max_context_steps)
            # No schemas means the action envelope offers only final_answer, so
            # this is spent by the call itself whatever comes back.
            step_tools = [] if force_final_answer else tool_schemas
            force_final_answer = False
            try:
                response = await self._interruptible(
                    self._llm_router.backend_for(PROVIDER_LOCAL).step(messages, step_tools)
                )
            except _TaskCancelled:
                async for event in self._finish_cancelled():
                    yield event
                return
            except ToolDispatchError as exc:
                async with self._session_factory() as session:
                    await self._mark_task(session, TaskStatus.failed, failure_reason=FailureReason.error)
                yield TaskFailedEvent(reason="error", detail=str(exc))
                return

            if response.final_answer is not None:
                # SPEC.md 6.8: a factual-recall answer with no source behind it
                # gets handed back once for a second look. Costs a step, fires
                # at most once per task, and never blocks the retry's answer.
                correction = grounding.correction_for_final_answer()
                if correction is not None:
                    observation = {"ungrounded_final_answer": True, "guidance": correction}
                    check_call = ToolCall(id=str(uuid.uuid4()), name=GROUNDING_CHECK_ACTION, arguments={})
                    async with self._session_factory() as session:
                        await self._persist_step(session, step_number, response, check_call, observation)
                    step_blocks.append([
                        ChatMessage(role="assistant", content=response.final_answer),
                        ChatMessage(role="user", content=correction),
                    ])
                    # The offline correction says "do not call any tool" — and
                    # the model does anyway. Measured live on "name the first
                    # three presidents": it answered the pushback with
                    # memory_recall, then again, then again, never answering
                    # until the step budget ran out. Withholding the schemas
                    # settles it in the grammar instead of in the prose: with
                    # no tools in the envelope, final_answer is the only action
                    # that can be emitted (app/llm/action_schema.py), so the
                    # next step is an answer by construction. Online the
                    # correction asks for a web_search, so tools stay offered.
                    force_final_answer = offline
                    yield StepEvent(
                        step_number=step_number,
                        thought=response.thought,
                        action={"tool": GROUNDING_CHECK_ACTION, "arguments": {}},
                        observation=observation,
                    )
                    step_number += 1
                    continue

                async for event in self._complete_task(goal, offline, source, response.final_answer):
                    yield event
                return

            tool_call = response.tool_call
            assert tool_call is not None

            if detector.would_be_stuck(tool_call.name, tool_call.arguments):
                async for event in self._try_escalate(
                    session_factory=self._session_factory,
                    step_number=step_number,
                    tool_call=tool_call,
                    messages=_bounded_messages(system_prompt, step_blocks, settings.max_context_steps),
                    tool_schemas=tool_schemas,
                ):
                    yield event
                detector.reset()
                escalated = self._escalation_result
                self._escalation_result = None
                if escalated is not None:
                    response = escalated
                    if response.final_answer is not None:
                        async for event in self._complete_task(goal, offline, source, response.final_answer):
                            yield event
                        return
                    tool_call = response.tool_call
                    assert tool_call is not None

            try:
                observation = await self._interruptible(
                    self._tools.dispatch(tool_call.name, tool_call.arguments, offline=offline)
                )
            except _TaskCancelled:
                async for event in self._finish_cancelled():
                    yield event
                return
            detector.record(tool_call.name, tool_call.arguments, observation)
            grounding.record_tool_use(tool_call.name, observation)

            async with self._session_factory() as session:
                await self._persist_step(session, step_number, response, tool_call, observation)

            step_blocks.append([
                ChatMessage(role="assistant", content=_format_action(tool_call)),
                ChatMessage(role="tool", content=json.dumps(observation), name=tool_call.name),
            ])

            yield StepEvent(
                step_number=step_number,
                thought=response.thought,
                action={"tool": tool_call.name, "arguments": tool_call.arguments},
                observation=observation,
            )
            step_number += 1

    async def _try_escalate(
        self,
        *,
        session_factory: SessionFactory,
        step_number: int,
        tool_call: ToolCall,
        messages: list[ChatMessage],
        tool_schemas: list[dict],
    ) -> AsyncIterator[Event]:
        """Yields ApprovalNeededEvent/BudgetExceededEvent as they happen, and
        leaves the outcome in self._escalation_result (a fresh cloud
        LLMResponse if approved and completed, else None) for the caller to
        read once this generator is exhausted.

        This has to be a generator rather than a plain function returning a
        value: the ApprovalNeededEvent must actually reach the client (over
        the WebSocket) *before* we start waiting on their response, otherwise
        nothing could ever approve it — buffering events until the whole
        escalation resolves would deadlock.
        """
        settings = get_settings()
        self._escalation_result = None

        async with session_factory() as session:
            if not await self._budget.has_budget(session):
                yield BudgetExceededEvent()
                return

        recommendation = recommend_provider(tool_call, "got stuck repeating the same action")
        estimated_cost = self._llm_router.estimate_cost_usd(recommendation.provider, estimated_prompt_tokens=2000)

        async with session_factory() as session:
            escalation = Escalation(
                task_id=self._task_id,
                step_number=step_number,
                recommended_provider=recommendation.provider,
                chosen_provider=None,
                approved=None,
            )
            session.add(escalation)
            await session.commit()
            escalation_id = escalation.id

        # Future must exist before the event goes out, or a fast client's
        # approval could arrive while there's nothing listening for it.
        self._approval_future = asyncio.get_event_loop().create_future()
        yield ApprovalNeededEvent(
            recommended_provider=recommendation.provider,
            rationale=recommendation.rationale,
            estimated_cost_usd=estimated_cost,
        )

        try:
            approved, chosen_provider = await asyncio.wait_for(
                self._approval_future, timeout=settings.approval_timeout_seconds
            )
        except (TimeoutError, asyncio.CancelledError):
            approved, chosen_provider = False, None
        finally:
            self._approval_future = None

        chosen_provider = chosen_provider or recommendation.provider

        async with session_factory() as session:
            escalation = await session.get(Escalation, escalation_id)
            escalation.approved = approved
            escalation.chosen_provider = chosen_provider if approved else None
            await session.commit()

        if not approved:
            return

        try:
            cloud_response = await self._llm_router.backend_for(chosen_provider).step(messages, tool_schemas)
        except ToolDispatchError:
            return  # cloud call itself failed transiently; fall back to local's action

        cost = self._llm_router.actual_cost_usd(chosen_provider, cloud_response.usage)
        async with session_factory() as session:
            escalation = await session.get(Escalation, escalation_id)
            escalation.cost_usd = cost
            await session.commit()

        self._escalation_result = cloud_response

    async def _finish_cancelled(self) -> AsyncIterator[Event]:
        """Partial trace is already persisted step-by-step, so cancelling just
        marks the task — nothing is discarded (SPEC.md 6.5)."""
        async with self._session_factory() as session:
            await self._mark_task(session, TaskStatus.cancelled, failure_reason=FailureReason.cancelled)
        yield TaskFailedEvent(reason="cancelled", detail="Task cancelled by user")

    async def _complete_task(
        self, goal: str, offline: bool, source: TaskSource, result: str
    ) -> AsyncIterator[Event]:
        voice_summary = None
        if source == TaskSource.voice:
            voice_summary = await self._generate_voice_summary(result)

        async with self._session_factory() as session:
            await self._write_memories(session, goal, result)
            await self._mark_task(session, TaskStatus.success, result=result, voice_summary=voice_summary)

        yield TaskCompleteEvent(result=result, status="success", voice_summary=voice_summary)

    async def _generate_voice_summary(self, result: str) -> str:
        messages = [ChatMessage(role="user", content=build_voice_summary_prompt(result))]
        response = await self._llm_router.backend_for(PROVIDER_LOCAL).step(messages, tool_schemas=[])
        return response.final_answer or response.thought or result

    async def _write_memories(self, session: AsyncSession, goal: str, result: str) -> None:
        """Extraction runs against the local model regardless of who finished the
        task: it's a cheap summarization job, and billing an escalated cloud call
        for it would spend budget outside the approval the user actually gave.
        """
        messages = [ChatMessage(role="user", content=build_memory_extraction_prompt(goal, result))]
        parsed: dict = {}
        try:
            parsed, _usage = await self._llm_router.backend_for(PROVIDER_LOCAL).complete_json(
                messages, MEMORY_EXTRACTION_SCHEMA
            )
        except (ToolDispatchError, json.JSONDecodeError, KeyError, NotImplementedError):
            # Never fail the task over memory extraction — it runs after the user
            # already has their answer. But log it: this silently degrading to
            # "no facts, ever" is exactly how semantic memory stayed empty
            # across every task before, with nothing in the logs to show for it.
            logger.warning("Memory extraction failed for task %s; storing fallback summary", self._task_id, exc_info=True)

        summary = parsed.get("episode_summary") or f"{goal} -> {result[:200]}"
        facts = [f.strip() for f in parsed.get("facts", []) if isinstance(f, str) and f.strip()]

        await self._memory.write_task_memories(
            session, task_id=self._task_id, episode_summary=summary, new_facts=facts
        )

    async def _persist_step(
        self,
        session: AsyncSession,
        step_number: int,
        response: LLMResponse,
        tool_call: ToolCall,
        observation: dict,
    ) -> None:
        session.add(
            TaskStep(
                task_id=self._task_id,
                step_number=step_number,
                thought=response.thought,
                action_json={"tool": tool_call.name, "arguments": tool_call.arguments},
                observation_json=observation,
                provider_used=response.provider,
            )
        )
        await session.commit()

    async def _mark_task(
        self,
        session: AsyncSession,
        status: TaskStatus,
        *,
        failure_reason: FailureReason | None = None,
        result: str | None = None,
        voice_summary: str | None = None,
    ) -> None:
        task = await session.get(Task, self._task_id)
        if task is None:
            return  # e.g. run() failed before the task_id was even confirmed to exist
        task.status = status
        task.failure_reason = failure_reason
        task.result = result
        task.voice_summary = voice_summary
        task.completed_at = datetime.now(UTC)
        await session.commit()


def _bounded_messages(
    system_prompt: str, step_blocks: list[list[ChatMessage]], max_context_steps: int
) -> list[ChatMessage]:
    """The prompt actually sent this turn: system prompt + only the most recent
    step_blocks. Rebuilt fresh every call rather than mutating a persistent
    list, so prompt size — and per-token inference cost, since attention scales
    with context length — stays flat across a long task instead of climbing
    every step. Measured live before this existed: 15.4 tok/s at 197 prompt
    tokens, down to 11.3 tok/s at 553.
    """
    messages: list[ChatMessage] = [ChatMessage(role="system", content=system_prompt)]
    omitted = max(0, len(step_blocks) - max_context_steps)
    if omitted:
        messages.append(ChatMessage(
            role="system",
            content=f"({omitted} earlier step(s) omitted from context to save time; "
                     "they are not lost, just not shown here.)",
        ))
    for block in step_blocks[omitted:]:
        messages.extend(block)
    return messages


def _format_action(tool_call: ToolCall) -> str:
    return json.dumps({"tool": tool_call.name, "arguments": tool_call.arguments})


def _replay_step_messages(step: TaskStep) -> list[ChatMessage]:
    if step.action_json is None:
        return []
    messages = [ChatMessage(role="assistant", content=json.dumps(step.action_json))]
    if step.observation_json is not None:
        messages.append(
            ChatMessage(role="tool", content=json.dumps(step.observation_json), name=step.action_json.get("tool"))
        )
    return messages

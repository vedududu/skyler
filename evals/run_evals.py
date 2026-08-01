"""Task eval suite (SPEC.md section 10.3).

Runs a small curated set of realistic tasks against a *live* Skyler instance
and the real local model, to catch regressions in actual agent capability that
unit and mocked-LLM integration tests can't see. Deliberately not part of the
CI test suite: CPU inference at ~5-10 tok/s makes a full pass take minutes, so
this is run on-demand or nightly.

Escalation approval is always denied here — the point is to measure what the
local model can do on its own, and an unattended run would otherwise stall for
the full approval timeout before auto-denying anyway.

Usage:
    python evals/run_evals.py --base-url http://localhost:8000
API key is read from the OS keyring, or SKYLER_SECRET_API_KEY.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import httpx
import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_secrets  # noqa: E402

TASKS_PATH = Path(__file__).resolve().parent / "tasks.json"


@dataclass
class EvalResult:
    task_id: str
    passed: bool
    detail: str
    steps: int


async def _drive_task(base_url: str, api_key: str, task: dict, timeout: float) -> tuple[str, list]:
    """Creates the task, drives it over the WebSocket to completion, and returns
    (final_status, events)."""
    headers = {"Authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(base_url=base_url, headers=headers, timeout=30.0) as client:
        # Cap the run at the expected step budget (plus a little headroom to tell
        # "slightly over" apart from "runaway"). Without this the task inherits
        # the global 25-step default, and a search task whose context grows with
        # every result can spend hours failing an expectation of 8.
        expected_steps = task["expect"].get("max_steps")
        response = await client.post("/tasks", json={
            "goal": task["goal"],
            "offline": task.get("offline", False),
            "max_steps": expected_steps + 2 if expected_steps else None,
        })
        response.raise_for_status()
        task_id = response.json()["task_id"]

    ws_url = base_url.replace("http://", "ws://").replace("https://", "wss://")
    events: list[dict] = []
    final_status = "no_terminal_event"

    async with websockets.connect(f"{ws_url}/ws/tasks/{task_id}?api_key={api_key}") as socket:
        while True:
            raw = await asyncio.wait_for(socket.recv(), timeout=timeout)
            event = json.loads(raw)
            events.append(event)

            if event["type"] == "approval_needed":
                await socket.send(json.dumps({"type": "deny"}))
            elif event["type"] == "task_complete":
                final_status = event["status"]
                break
            elif event["type"] in ("task_failed", "budget_exceeded"):
                final_status = event.get("reason", event["type"])
                break

    return final_status, events


def _check(task: dict, final_status: str, events: list[dict]) -> EvalResult:
    expect = task["expect"]
    steps = [e for e in events if e["type"] == "step"]
    failures = []

    if final_status != expect["status"]:
        failures.append(f"status={final_status}, expected {expect['status']}")

    result_text = next(
        (e.get("result", "") for e in events if e["type"] == "task_complete"), ""
    ).lower()
    for needle in expect.get("result_contains", []):
        if needle.lower() not in result_text:
            failures.append(f"result missing {needle!r}")

    # Natural language has many ways to say the same thing, and pinning a single
    # phrasing fails a correct answer for cosmetic reasons.
    alternatives = expect.get("result_contains_any", [])
    if alternatives and not any(n.lower() in result_text for n in alternatives):
        failures.append(f"result matched none of {alternatives}")

    tools_called = {e["action"]["tool"] for e in steps if e.get("action")}
    for tool in expect.get("tools_used", []):
        # Answering straight from memory is a better outcome than re-deriving,
        # so a tool expectation only binds when the agent actually took steps.
        if steps and tool not in tools_called:
            failures.append(f"never called {tool}")

    if "max_steps" in expect and len(steps) > expect["max_steps"]:
        failures.append(f"took {len(steps)} steps, expected <= {expect['max_steps']}")

    return EvalResult(
        task_id=task["id"],
        passed=not failures,
        detail="; ".join(failures) or "ok",
        steps=len(steps),
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=900.0, help="per-event timeout in seconds")
    parser.add_argument("--only", help="run a single task by id")
    args = parser.parse_args()

    api_key = get_secrets().api_key
    if not api_key:
        print("No API key found (keyring service=skyler, key=api_key). Run scripts/setup_secrets.py.")
        return 2

    tasks = json.loads(TASKS_PATH.read_text(encoding="utf-8"))
    if args.only:
        tasks = [t for t in tasks if t["id"] == args.only]
        if not tasks:
            print(f"No task with id {args.only!r}")
            return 2

    results = []
    for task in tasks:
        print(f"running {task['id']}...", flush=True)
        try:
            final_status, events = await _drive_task(args.base_url, api_key, task, args.timeout)
            results.append(_check(task, final_status, events))
        except (TimeoutError, httpx.HTTPError, OSError) as exc:
            results.append(EvalResult(task["id"], False, f"{type(exc).__name__}: {exc}", 0))

    print()
    for result in results:
        print(f"{'PASS' if result.passed else 'FAIL'}  {result.task_id:<32} {result.steps:>2} steps  {result.detail}")

    passed = sum(r.passed for r in results)
    print(f"\n{passed}/{len(results)} passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))

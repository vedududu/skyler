# Skyler

A local-first autonomous agent that plans, uses tools, and is built to refuse
to make things up.

Give it a goal in plain English. It works in a ReAct loop — think, pick a tool,
observe the result, repeat — until it can answer or explain why it can't.
Everything that matters runs on your own hardware: a quantized 7B model through
llama.cpp, Postgres + pgvector for memory, and a self-hosted SearXNG for web
search. No account, no search API key, and nothing leaves the machine unless you
explicitly approve an escalation to a cloud model.

The full design document is [SPEC.md](SPEC.md).

---

## Architecture

```mermaid
flowchart LR
    client["Client<br/>(viewer / WebSocket)"] --> api["FastAPI<br/>REST + WebSocket"]
    api --> runner["TaskRunner<br/>ReAct loop"]

    runner --> llm["LLM router"]
    llm --> local["llama.cpp<br/>Qwen2.5-7B Q4_K_M"]
    llm -.->|approval-gated| cloud["Claude / GPT<br/>escalation only"]

    runner --> tools["Tool registry"]
    tools --> search["SearXNG<br/>self-hosted"]
    tools --> fetch["fetch_page"]
    tools --> sandbox["Docker sandbox<br/>--network none"]

    runner --> memory["MemoryManager"]
    memory --> pg[("Postgres + pgvector<br/>facts · episodes · steps")]
```

Four containers, started together by one script: `fastapi-app`, `llama-server`,
`postgres`, `searxng`. The sandbox image is built once and spawned on demand as
ephemeral containers through the Docker socket.

## The loop

Each step, the model gets a system prompt (instructions, its tool manual, and
retrieved memory), plus a bounded replay of recent steps. It responds with a
grammar-constrained JSON action, which the runner dispatches and records. Every
step is persisted, so a task survives a crash and resumes where it left off.

The model never sees a free-form completion path — the local backend compiles a
GBNF grammar from the tool schemas, so a malformed action is not representable
rather than merely rejected after the fact.

## Tools

| Tool | What it does | Availability |
|---|---|---|
| `web_search` | Ranked snippets from self-hosted SearXNG | online tasks only |
| `fetch_page` | Opens a result and extracts readable text | online tasks only |
| `code_execution` | Runs python/js/bash in an ephemeral container, no network | always |
| `memory_recall` | Vector search over stored facts and past episodes | always |
| `final_answer` | Ends the task with a result | always |

Offline tasks don't get the web tools registered at all — they aren't in the
grammar, so the model cannot emit a call it isn't allowed to make.

## Safety rails

Most of the engineering here is in what stops the agent misbehaving, not in the
happy path.

- **Grounding gate** ([`app/orchestrator/grounding.py`](app/orchestrator/grounding.py)) —
  a factual-recall answer must either be backed by a tool observation from this
  task, or be visibly hedged about the parts that aren't. It can't judge truth;
  it enforces the weaker, checkable property. Written after the model invented a
  list of prime ministers with total confidence, and a 14B model was measured
  doing the same thing — so a bigger model isn't the fix.
- **Repeated-action detector** — catches the agent re-issuing the same call with
  reworded arguments instead of making progress.
- **Step cap** and a **bounded prompt replay**, so late steps in a long task
  don't get progressively slower for no benefit.
- **Output token ceiling** with a wall-clock backstop above it, so a runaway
  generation is bounded by the thing that's actually unbounded (tokens) rather
  than only by the symptom (time).
- **Approval-gated escalation** — reaching for a cloud model always requires a
  human `approve` over the WebSocket, with a recommended provider and a stated
  rationale you can override.
- **Budget caps** — daily and monthly USD ceilings tracked against estimated
  escalation cost.
- **Sandbox isolation** — `--network none`, standard library only, ephemeral.
- **Fail-closed auth** — an unconfigured deployment returns 503 rather than
  silently accepting every request.
- **Secrets in the OS keyring**, bridged into the container at start time. No
  plaintext secret is committed or written to a tracked file.

## Quick start

Requirements: Docker Desktop, Python 3.11+, ~5 GB of disk for the model, and a
CPU with cores to spare. There is no GPU path — this targets commodity hardware.

**1. Download the model** into `models/` (see [models/README.md](models/README.md)):

```
qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf
qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf
```

**2. Create the virtualenv:**

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Windows
# .venv/bin/pip install -e ".[dev]"     # Linux/macOS
```

**3. Store secrets in the OS keyring** (once):

```bash
python scripts/setup_secrets.py
```

Prompts for an API key you invent, a Postgres password, and optional
Anthropic/OpenAI keys. Leave the cloud keys blank to disable escalation.

**4. Start everything:**

```powershell
scripts\run.ps1     # Windows
```

```bash
scripts/run.sh      # Linux/macOS
```

The script starts Docker if it isn't running, bridges secrets into
`.env.runtime`, builds, and waits until each service actually serves before
returning — llama-server gets the longest budget, since it memory-maps the
model on every start.

**5. Open the viewer** at <http://127.0.0.1:8000/viewer>, paste your API key,
and give it a goal. Steps stream in live.

## API

Every request needs `Authorization: Bearer <your-key>`.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/tasks` | Create a task (`goal`, `offline`, `max_steps`) |
| `GET` | `/tasks/{id}` | Task with its full step history |
| `GET` | `/tasks` | Recent tasks |
| `WS` | `/ws/tasks/{id}` | Run it — streams steps, carries approval and cancel |
| `GET` | `/memory/semantic` · `/memory/episodic` | Inspect stored memory |
| `DELETE` | `/memory/semantic/{id}` · `/memory/episodic/{id}` | Forget something |
| `GET` | `/budget` | Spend against the daily/monthly caps |
| `GET` | `/health` | Postgres and local-LLM reachability |

Creating a task doesn't run it — connect the WebSocket to drive it. That single
channel carries the step stream, the approval handshake, and cancellation.

Interactive docs at <http://127.0.0.1:8000/docs>.

## Configuration

Non-secret settings are `SKYLER_`-prefixed environment variables, defined with
defaults in [`app/config.py`](app/config.py). The ones worth knowing:

| Setting | Default | What it controls |
|---|---|---|
| `max_steps` | `25` | Hard cap on steps per task |
| `max_context_steps` | `8` | Recent steps replayed into the prompt |
| `local_max_output_tokens` | `1100` | Output ceiling per completion |
| `local_llm_timeout_seconds` | `420` | Wall-clock backstop above that ceiling |
| `repeated_action_threshold` | `5` | Identical actions before the loop is broken |
| `approval_timeout_seconds` | `900` | How long an escalation waits for a human |
| `daily_budget_usd` | `5.0` | Cloud spend cap |

Each of these has a comment in `config.py` explaining the number and, where it
was tuned against real behaviour, the measurement behind it.

## Testing

```bash
pytest tests/unit            # fast, no services needed
pytest tests/integration     # needs TEST_DATABASE_URL pointing at a test DB
```

Integration tests skip silently without `TEST_DATABASE_URL`, so a green run
without it does not mean they passed.

The eval suite runs curated tasks against a **live** instance and the real local
model, to catch capability regressions that mocked-LLM tests can't see:

```bash
python evals/run_evals.py --base-url http://localhost:8000
```

It's deliberately outside CI — CPU inference makes a pass take minutes.
Escalation is always denied there, so it measures what the local model can do
on its own.

## Status and known limitations

This is a working system, honestly described:

- **CPU inference is slow.** Expect roughly 2–4 tokens/sec on a 7B Q4 model, so
  a step takes 60–120s and a multi-step task runs for several minutes. This is
  the dominant constraint on everything above.
- **Long online tasks can still time out.** When the agent takes a detour, the
  context grows, generation slows, and a late step can hit the wall-clock
  backstop. Reducing wasted steps is the active area of work.
- **llama-server runs 4 slots on a shared thread pool**, so concurrent tasks
  divide throughput and can push each other into that timeout.
- **Voice is specified but not implemented.** [SPEC.md](SPEC.md) section 12
  describes it and `pyproject.toml` carries the optional dependencies; there is
  no code yet.
- **Single-user by design.** One shared bearer token, no multi-tenancy.

## Repo layout

```
app/
  api/            REST routes, WebSocket protocol, bearer auth
  llm/            local + cloud backends, router, action grammar
  memory/         embeddings, semantic/episodic manager
  orchestrator/   the ReAct loop, grounding, loop safety, budget, escalation
  tools/          web_search, fetch_page, code_execution, memory_recall
  db/             SQLAlchemy models, session, retention job
evals/            live-instance capability suite
sandbox/          image for ephemeral code-execution containers
scripts/          run.ps1 / run.sh, secret setup, env bridging
tests/            unit + integration
```

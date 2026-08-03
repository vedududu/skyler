# Skyler — Autonomous ReAct Task-Planning Agent

## 1. Overview

Skyler is a single-user, locally-hosted autonomous agent that plans and executes multi-step tasks using a ReAct (Reason + Act) loop. It runs primarily offline on a local quantized LLM, and can escalate individual tasks to a cloud LLM (Claude or GPT) for harder reasoning — but only with explicit user approval per escalation. It exposes its capabilities over a FastAPI + WebSocket interface, persists long-term memory (semantic facts, episodic task history) in Postgres, executes untrusted code and web searches as sandboxed tools, and can be interacted with entirely by voice via a wake word ("Hey Skyler").

**Target hardware:** Intel i5 CPU, integrated Iris graphics, no CUDA GPU. All local inference (LLM, STT, TTS, wake word) is CPU-bound; this is a first-class constraint, not an afterthought.

**Deployment shape:** Docker Compose for the backend services, single machine, LAN-accessible with API-key auth. A separate lightweight voice daemon process runs on the same machine with direct mic/speaker access.

---

## 2. Architecture

```
   ┌─────────────────┐        ┌───────────────────────────────────────────┐
   │  Voice Daemon    │        │              FastAPI App                  │
   │  - openWakeWord  │◄──WS──►│  - WebSocket /ws/tasks (stream+control)   │
   │  - whisper.cpp   │        │  - REST: task CRUD, memory inspection,    │
   │  - Piper TTS     │        │    budget/config endpoints                │
   │  - mic/speaker   │        │  - API key auth middleware                │
   └─────────────────┘        └───────────────┬───────────────────────────┘
                                              │
                              ┌───────────────▼───────────────────────────┐
                              │            Orchestrator                   │
                              │  - ReAct loop (thought/action/observation) │
                              │  - Step cap + repeated-action detector     │
                              │  - Escalation advisor (complexity + │
                              │    provider recommendation)                │
                              │  - Budget tracker                          │
                              └───┬───────────┬───────────┬────────────┬───┘
                                  │           │           │            │
                          ┌───────▼───┐ ┌─────▼─────┐ ┌───▼──────┐ ┌───▼────────┐
                          │  LLM       │ │  Tool     │ │  Memory  │ │  Trace     │
                          │  Router    │ │  Registry │ │  Manager │ │  Logger    │
                          └─┬────────┬─┘ └─┬───┬───┬─┘ └────┬─────┘ └─────┬──────┘
                            │        │     │   │   │        │             │
                    ┌───────▼┐  ┌────▼───┐ │   │   │  ┌─────▼──────────────▼───┐
                    │ local  │  │ cloud  │ │   │   │  │      Postgres +         │
                    │ llama. │  │ Claude/│ │   │   │  │      pgvector            │
                    │ cpp    │  │ GPT API│ │   │   │  │  (state, memory, traces)│
                    └────────┘  └────────┘ │   │   │  └─────────────────────────┘
                                           │   │   │
                                  ┌────────▼┐ ┌▼───▼────────┐
                                  │ web_    │ │ code_        │
                                  │ search  │ │ execution    │
                                  │(SearXNG)│ │ (Docker sbx) │
                                  └─────────┘ └──────────────┘
```

### Components

- **Voice Daemon** — a separate local process (not inside Docker, needs direct hardware audio access) that owns the microphone/speaker, does wake-word detection, speech-to-text, and text-to-speech, and talks to the FastAPI backend as an ordinary WebSocket client. It is one interface among others (text/WebSocket clients work identically); the backend has no knowledge that a given task originated from voice versus text, aside from a `source: "voice"` tag used to decide whether to also produce a spoken-friendly response summary (§12).
- **FastAPI app** — thin transport layer. All task lifecycle happens over one WebSocket connection per task, from whichever client (voice daemon or otherwise) opened it.
- **Orchestrator** — the ReAct loop itself, plus loop-safety logic (step cap, repeated-action detection), escalation decision-making, and budget enforcement.
- **LLM Router** — abstracts local vs. cloud model calls behind one interface; translates the canonical tool schema into each backend's calling convention.
- **Tool Registry** — holds tool definitions (schema + implementation) and dispatches calls with retry/timeout logic.
- **Memory Manager** — reads/writes working, episodic, and semantic memory; handles embedding + retrieval for semantic recall.
- **Trace Logger** — writes structured step-by-step logs to Postgres for every task.

---

## 3. LLM Strategy

### 3.1 Local model

- **Model:** Qwen2.5-7B-Instruct, GGUF, Q4_K_M quantization.
- **Engine:** llama.cpp (via `llama-cpp-python` server or `llama-server`), CPU inference. No vLLM (requires CUDA).
- **Structured tool calls:** grammar-constrained decoding via GBNF grammars derived from each tool's JSON Schema. This forces syntactically valid tool-call JSON at generation time rather than relying on the model to self-format correctly, which matters more on a 7B CPU model than on a larger cloud model.
- **Expected throughput:** roughly 5–10 tok/s on the target hardware. The spec assumes this is slow; UI/UX (streaming over WebSocket, voice acknowledgments) is designed around showing/speaking partial progress rather than waiting for full completion.

### 3.2 Cloud escalation

- **Providers:** Anthropic Claude and OpenAI GPT, both configurable. Native provider function-calling is used for cloud models (no grammar constraint needed — their tool-use APIs are reliable).
- **Trigger:** the Orchestrator's escalation advisor watches for:
  - Repeated-action loop detected (see §6.3) without progress.
  - Local model reports low self-assessed confidence, or fails to produce a valid next action after retry.
  - An upfront complexity heuristic (task description length/structure, or the local model's own assessment) flags the task as likely beyond a 7B model's ability before the loop even starts.
- **Human approval gate (hard requirement):** Skyler never calls a cloud LLM without explicit per-escalation user approval.
  1. Orchestrator decides escalation is warranted.
  2. It also decides *which provider* it recommends (Claude vs. GPT) based on task shape — e.g. code-heavy/tool-use-heavy tasks lean Claude, long-context or broad-knowledge tasks may lean GPT — and includes a one-line rationale.
  3. An `approval_needed` message is pushed on the task's WebSocket: proposed provider + rationale + estimated token cost. If the task originated by voice, the voice daemon additionally speaks the ask (§12.5).
  4. Task state becomes `awaiting_approval`. The loop blocks — no cloud call, no further local steps that would depend on the escalation.
  5. User responds `approve` (optionally overriding the suggested provider) or `deny`, via text over the socket or by voice.
  6. **On timeout (default 15 min, configurable) with no response: auto-deny.** The task resumes using only the local model and whatever it can accomplish; this is surfaced in the final result as "completed with local model only — cloud escalation timed out."
  7. On approve: the specific step (not the whole task) is retried against the chosen cloud model, with the accumulated working-memory trace as context.

### 3.3 Budget control

- Every cloud call's actual token usage × provider pricing is logged and summed in Postgres.
- Configurable daily and monthly $ caps (config file, defaults e.g. $5/day, $50/month).
- If a cap is hit, Skyler refuses further escalation **even if the user would approve** — the approval prompt itself is replaced with a `budget_exceeded` notice, and the task proceeds local-only.
- Running spend is queryable via `GET /budget`.

---

## 4. Memory Architecture

Three layers, all backed by Postgres + pgvector:

| Layer | Scope | Lifetime | Storage |
|---|---|---|---|
| **Working memory** | Current task's reasoning trace (thoughts, actions, observations) | Duration of one task run, checkpointed after every step | `task_steps` table, keyed by `task_id` — survives process restart, so a crash mid-task doesn't lose progress |
| **Episodic memory** | Summaries of past completed tasks | Indefinite (subject to trace retention policy, see §8) | `episodes` table: task goal, outcome, summary embedding |
| **Semantic memory** | Durable facts learned about the user/domain | Indefinite, explicit priority in prompt injection | `semantic_facts` table: fact text, embedding, source task, confidence, last-confirmed timestamp |

- **Retrieval:** at the start of each task, the Memory Manager embeds the task goal and retrieves top-K semantic facts and top-K similar past episodes (cosine similarity via pgvector), injected into the system prompt. Semantic facts are prioritized over episodic summaries when both compete for limited context window space (important given the local model's smaller context).
- **Writing:** at task completion, the Orchestrator asks the model (local or cloud, whichever finished the task) to propose new/updated semantic facts and an episodic summary; these are written after a de-duplication check against existing facts (embedding similarity threshold) to avoid unbounded fact growth.
- **Working memory is functionally required** by the ReAct loop regardless of the "semantic-only" framing initially discussed — it's what makes the loop resumable across crashes/restarts, not merely a convenience.

---

## 5. Tool Schemas

All tools are defined once in a canonical JSON Schema form, translated per-backend (GBNF grammar for local llama.cpp, native tool-use format for Claude/GPT).

### 5.1 `web_search`

```json
{
  "name": "web_search",
  "description": "Search the web for current information. Only available when online (not in offline mode).",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "description": "Search query"},
      "max_results": {"type": "integer", "default": 5, "minimum": 1, "maximum": 10}
    },
    "required": ["query"]
  }
}
```
- **Backend:** self-hosted SearXNG (switched from the originally planned Brave Search API, which requires a card on file even for its free tier — SearXNG needs no account, API key, or card, just a local container).
- **Result shape:** list of `{title, url, snippet, published_date?}`.
- **Failure modes:** network timeout, rate limit (429), no results. See §6.1 for retry policy. On exhausted retries, returns an observation: `{"error": "web_search_unavailable", "detail": "..."}` rather than raising — the agent reasons about it like any other observation.
- **Offline mode:** tool is not registered at all when `offline=true`; if the model attempts to call it anyway (grammar shouldn't allow this, but as defense-in-depth) the dispatcher returns an immediate `tool_unavailable_offline` error observation without attempting network I/O.
- **Not sufficient on its own.** Snippets are short and frequently do not contain the answer, so `web_search` alone leaves the agent looking at a results page it cannot click through. Measured: asked for the first three PMs of India, none of the five returned snippets contained any of the three names, and the model reported that the results "confirmed" its own fabrication. `fetch_page` (§5.4) is the click-through, and the §6.8 online correction directs the model through both in sequence.

### 5.4 `fetch_page`

```json
{
  "name": "fetch_page",
  "description": "Open one URL from a web_search result and read its text.",
  "parameters": {
    "type": "object",
    "properties": {
      "url": {"type": "string"},
      "query": {"type": "string", "description": "What you're looking for; selects which passage is returned"},
      "max_chars": {"type": "integer", "default": 6000, "minimum": 500, "maximum": 20000}
    },
    "required": ["url"]
  }
}
```
- **Result shape:** `{url, title, text, truncated, total_chars}`.
- **Extraction:** stdlib `html.parser`, no new dependency. Three things carry it, each added after the simpler version was measured failing on the motivating page:
  - **Main-content isolation.** Only the article body is kept (`<main>`/`<article>`/`role=main`/`id=mw-content-text`, ranked so an inner container wins over an outer one). Necessary because MediaWiki's `id="content"` still wraps the title bar and 48-language selector.
  - **Boilerplate class stripping** (navbox, infobox, reflist, toc, …), matched on whole class tokens. Navboxes are `<table>`s, so they survive cell-joining as single enormous lines dense with exactly the terms a factual query uses, and outscore the answer table.
  - **Table rows kept as one line**, cells joined with ` | `, with block tags *inside* a cell suppressed — MediaWiki wraps cell contents in `<div>`, which otherwise shatters each row into one-word lines indistinguishable from a nav list.
- **Relevance window:** pages are far larger than the context budget (the motivating page is ~18k chars of article text against an 8192-token context), and the answer is rarely at the top, so returning the head of the document is not viable. With `query`, the returned passage is the `max_chars` window maximising IDF-weighted term matches, tie-broken toward *centring* the matches — an earliest-window tie-break puts the match on the last line and drops everything after it, which is fatal on exactly the list pages this tool is for. Without `query`, falls back to the head.
- **SSRF guard (required, not hardening):** URLs come from a model reading untrusted search results, and this process has the Docker socket mounted (§9). Every hop — including each redirect, followed manually for this reason — is rejected unless the scheme is http/https and the hostname resolves to a public address. Blocks loopback, RFC1918, the Docker bridge, and the `169.254.169.254` metadata endpoint.
- **Other limits:** 2MB body cap (streamed), 3 redirects, 15s timeout, and only `text/html`, `text/plain`, `application/xhtml+xml`, `application/json` content types — anything else returns `unsupported_content_type` rather than mojibake the model would try to reason about.
- **Offline mode:** same as `web_search` — not registered at all, and rejected by the dispatcher as defense-in-depth.

### 5.2 `code_execution`

```json
{
  "name": "code_execution",
  "description": "Execute code in an isolated sandbox and return stdout/stderr/exit code. No network access. Supports python, javascript, and bash.",
  "parameters": {
    "type": "object",
    "properties": {
      "language": {"type": "string", "enum": ["python", "javascript", "bash"]},
      "code": {"type": "string"},
      "timeout_seconds": {"type": "integer", "default": 10, "minimum": 1, "maximum": 60}
    },
    "required": ["language", "code"]
  }
}
```
- **Sandbox:** ephemeral Docker container per execution.
  - No network (`--network none`).
  - Read-only root filesystem, single writable `/scratch` tmpfs mount (size-capped, e.g. 64MB).
  - CPU/memory limits (`--cpus`, `--memory`) and wall-clock timeout enforced both by the container runtime and a supervising watchdog that kills the container if the timeout is exceeded.
  - One combined multi-language sandbox image (`python3`, `node`, `bash` installed), built as part of Docker Compose.
  - Container is destroyed after every execution; nothing persists between calls except what the agent explicitly captures in the tool result.
- **Result shape:** `{stdout, stderr, exit_code, timed_out: bool}`. Non-zero exit or `timed_out=true` is not treated as a tool failure requiring retry — it's a valid observation the agent reasons about (e.g., "fix the bug and retry" is the agent's job, not the dispatcher's).
- **True dispatcher failures** (Docker daemon unreachable, image missing) *do* go through the retry policy in §6.1.

### 5.3 `memory_recall` (internal tool, exposed to the model)

```json
{
  "name": "memory_recall",
  "description": "Search long-term memory for relevant facts or past task episodes.",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string"},
      "layer": {"type": "string", "enum": ["semantic", "episodic", "both"], "default": "both"},
      "top_k": {"type": "integer", "default": 5}
    },
    "required": ["query"]
  }
}
```
Automatic retrieval happens at task start (§4), but this tool lets the agent pull additional memory mid-task if the initial context wasn't enough. `memory_write` is intentionally **not** exposed as a mid-task tool — facts are only committed at task completion via the dedicated summarization step, to avoid the agent polluting long-term memory with unverified intermediate guesses.

### 5.4 `request_escalation` (internal control-flow action, not a user-facing tool)

Not called directly by the model — triggered by the Orchestrator's escalation advisor (§3.2). Modeled as a tool for consistency in the trace log (`action: request_escalation`, `observation: approved/denied/timed_out`).

---

## 6. Error Handling

### 6.1 Transient tool failures (network calls: web_search, cloud LLM API)

- Exponential backoff: 1s → 2s → 4s, max 3 attempts.
- On final failure: surfaced to the agent as a structured error observation (not an exception that crashes the task). The agent's next Thought step reasons about the failure and picks an alternative approach.

### 6.2 Malformed / invalid LLM output

- **Local model:** prevented at the source via GBNF grammar-constrained decoding — the model physically cannot emit a tool call that doesn't match the schema. Residual risk: valid JSON but semantically wrong (e.g. calling a tool that doesn't exist, wrong enum value) — dispatcher validates against the schema again before execution and returns an `invalid_tool_call` observation if it slips through, rather than crashing.
- **Cloud models:** native tool-use APIs are trusted to produce valid calls; the same post-validation check runs regardless as defense-in-depth.

### 6.3 Runaway loop detection

Two independent safety nets, checked every step:
1. **Repeated-action detector:** if the same `(tool_name, args)` pair (or semantically near-identical thought) fires 3 times consecutively without a materially different observation, the loop halts early with a distinct `stuck_loop` failure reason and triggers the escalation advisor (a stuck local model is exactly the case escalation exists for).
2. **Hard step cap:** absolute ceiling (default 25 steps) regardless of the above, in case novel-but-unproductive actions evade the repeated-action check. Task ends with `max_steps_exceeded`.

### 6.4 Approval flow edge cases

- No response within timeout → auto-deny, continue local-only (§3.2).
- User denies → Orchestrator does not retry escalation for that same step again; it instructs the local model to attempt an alternative approach or report partial completion.
- WebSocket disconnects while `awaiting_approval` → task state persists in Postgres; reconnecting to the same `task_id` resumes and re-sends the pending `approval_needed` message (approval timeout clock is based on wall-clock time from the original request, not reconnect time).
- **Voice approval ambiguity:** if the STT transcription of a yes/no answer is ambiguous (doesn't clearly match an approve/deny grammar), Skyler re-asks once ("Sorry, was that a yes or no?") before falling back to treating it as "no response" for timeout purposes.

### 6.5 Cancellation

- `cancel` message accepted on the task's WebSocket at any point, including mid-tool-execution. Voice equivalent: saying the wake word followed by a cancel phrase ("Skyler, stop") maps to the same `cancel` message.
- If a `code_execution` tool call is in flight, its Docker container is force-killed (`docker kill`) immediately.
- Partial working-memory trace up to the cancellation point is persisted and marked `cancelled` — not silently discarded — so the user can inspect how far it got.

### 6.6 Offline/connectivity edge cases

- Offline is an **explicit flag** on task creation (`offline: true`), not auto-detected. If `offline=true`:
  - `web_search` and cloud escalation are not registered as available tools/actions for that task at all.
  - If the task genuinely requires one of them to make progress, the local model is expected to say so explicitly in its final answer (e.g., "cannot verify current information without web search, which is disabled") rather than the system failing the task outright.
- If `offline=false` but the network is actually down, individual tool calls fail via the normal retry-then-observation path (§6.1) — no special-cased connectivity pre-check.
- Voice interaction (wake word, STT, TTS) works identically offline or online, since all three run locally regardless of task connectivity.

### 6.7 Resource exhaustion in generated code

Fully handled by the sandbox's own limits (§5.2): CPU/memory caps + timeout + watchdog kill. This is treated as a normal tool result (`timed_out: true`), not a system error.

### 6.8 Ungrounded factual recall

Asked offline to "name the PMs of India alphabetically", the local model invented names and the loop accepted them. Measured against the same prompt, a 14B model (Phi-4) recalled far more real entries but still fabricated two of sixteen — so this is a property of the class of model, not of its size, and is handled in the orchestrator rather than by scaling the model.

- A **grounding gate** classifies the goal once, up front, as factual recall or not. The test is a conservative regex (`app/orchestrator/grounding.py`), not an LLM call: at ~6 tok/s a classifier would tax every task to decide something this narrow, so the patterns are tuned to miss ambiguous phrasing rather than over-trigger. Computation ("compute the sum of primes below 1000") and questions about the user's own files explicitly do not qualify.
- If the goal is factual recall and the model offers a final answer with **no successful `web_search` observation** anywhere in the task, the answer is handed back once with the absence of a source made explicit. Online, it is told to search; offline — where §6.6 leaves no lookup available — it is told to answer anyway from its own knowledge, omitting anything it is unsure genuinely exists, and to close by noting it could not verify the answer offline.
- The offline pushback has to hold two lines at once, and each was lost while fixing the other. It must forbid **refusing** — told merely to "keep only what you are certain of and say you could not verify it", the model answered "I could not verify this offline" to *name the first three US presidents*, which it plainly knows. And it must forbid **tool-hunting** — told not to call a tool, it called one anyway, looping on `memory_recall` until the step budget ran out. Trading confabulation for a refusal, or for a loop, is not a fix; the target is a partial answer that is visibly hedged.
- Only the first of those is left to wording. The second is **enforced in the grammar**: the step following an offline pushback is offered *no tool schemas at all*, so the action envelope (§3.1) admits only `final_answer` and the model cannot emit a tool call even if it tries. The instruction not to call a tool is kept in the text anyway, so the constraint reads as intended rather than as an inexplicable dead end. This applies offline only — online the correction asks for a `web_search`, so withholding the schemas would make the instruction impossible to follow.
- `web_search` and `fetch_page` (§5.4) are the **only** grounding sources. The other two tools were both observed laundering the model's own recall into apparent evidence, unprompted, on the first attempt:
  - `memory_recall` returns real data, but semantic memory holds facts about the user and episodic memory holds past task summaries — neither contains world knowledge. Asked for "the PMs of India" it returned `prefers_concise_answers` plus a summary of the earlier run that fabricated the list.
  - `code_execution` runs in a sandbox with no network (§5.2), so it can derive but never look up. Asked for the first three US presidents it ran `print(['George Washington', 'John Adams', 'Thomas Jefferson'][:3])` — recalled names, hardcoded, executed, and returned as "output".
- A consequence worth stating plainly: **offline, a factual-recall answer can never be grounded**, so it always draws the one pushback. That is intended. With no lookup available, "say what you're sure of and flag the rest" is the only honest answer there is.
- The gate fires **at most once per task**, and never rejects the revised answer. Litigating the retry would trade a confabulation loop for a self-doubt loop and burn a step budget that is already tight on local hardware.
- A failed tool call does not count as grounding: a search that errored leaves the model exactly as unsourced as before it tried.
- The pushback is persisted as a normal step with `action_json.tool = "grounding_check"`, so it appears in the trace and, on crash-resume, tells the gate it has already fired. `grounding_check` is never registered in the ToolRegistry — the model cannot call it.

This enforces a checkable property (a factual answer is sourced, or is visibly hedged), not truth. Nothing here verifies that a grounded answer is actually correct.

---

## 7. FastAPI / WebSocket Interface

### 7.1 Auth & network

- Server binds to `0.0.0.0` (LAN-accessible), not just localhost.
- All endpoints (REST and WebSocket handshake) require an API key via `Authorization: Bearer <key>` header (WebSocket: passed as a query param or subprotocol header at connect time, validated before upgrade).
- Single static API key for v1 (single-user system) stored via OS keyring (§9), not multi-user auth. The voice daemon holds the same key, since it's just another local client.

### 7.2 REST endpoints

- `POST /tasks` — create a task. Body: `{goal: string, offline: bool = false, max_steps?: int, source?: "text"|"voice"}`. Returns `{task_id}`. Client then connects to the WebSocket to drive/observe it.
- `GET /tasks/{task_id}` — current status + full trace (for polling/inspection without holding a socket open).
- `GET /tasks` — list recent tasks.
- `GET /memory/semantic` / `GET /memory/episodic` — inspect stored memory (debugging/transparency).
- `DELETE /memory/semantic/{id}` — manually remove a bad fact.
- `GET /budget` — current spend vs. caps.
- `GET /health` — liveness (checks Postgres + local llama.cpp server reachability).

### 7.3 WebSocket protocol — `/ws/tasks/{task_id}`

Server → client messages:
- `{"type": "step", "thought": "...", "action": {...}, "observation": {...}, "step_number": N}`
- `{"type": "approval_needed", "recommended_provider": "claude", "rationale": "...", "estimated_cost_usd": 0.02}`
- `{"type": "budget_exceeded"}`
- `{"type": "task_complete", "result": "...", "voice_summary": "...", "status": "success"}`
- `{"type": "task_failed", "reason": "max_steps_exceeded" | "stuck_loop" | "cancelled" | "error", "detail": "..."}`

Client → server messages:
- `{"type": "approve", "provider": "claude"}` / `{"type": "deny"}`
- `{"type": "cancel"}`

One WebSocket connection carries the entire task lifecycle — streaming progress and the approval handshake share the same channel, so there's no separate polling loop needed for a "seamless" experience, whether the client is a text UI or the voice daemon.

`voice_summary` on `task_complete` is a short, conversational rendering of the result (see §12.6), populated whenever `source: "voice"` was set at task creation; text clients can ignore it.

---

## 8. Storage & Data Model (Postgres + pgvector)

Core tables:
- `tasks (id, goal, status, offline, source, created_at, completed_at, result, failure_reason)`
- `task_steps (id, task_id, step_number, thought, action_json, observation_json, provider_used, created_at)` — this **is** working memory; resumable after a crash by reloading all steps for a `task_id`.
- `episodes (id, task_id, summary, embedding, created_at)`
- `semantic_facts (id, fact_text, embedding, source_task_id, confidence, created_at, last_confirmed_at)`
- `escalations (id, task_id, step_number, recommended_provider, chosen_provider, approved: bool, cost_usd, created_at)` — feeds the budget tracker.

**Trace retention:** rolling 90-day window on `task_steps` (raw step-by-step detail), auto-purged by a scheduled job. `episodes` and `semantic_facts` (the distilled summaries) are retained indefinitely regardless of the raw-trace purge — this keeps disk growth bounded on modest hardware while preserving the long-term memory value.

---

## 9. Deployment

Docker Compose, backend services:

```
services:
  fastapi-app     # Skyler orchestrator + API
  llama-server    # llama.cpp server hosting Qwen2.5-7B-Instruct Q4_K_M
  postgres        # postgres + pgvector extension
  searxng         # self-hosted metasearch backing the web_search tool
  # code-exec sandbox containers are spawned on-demand by fastapi-app via the Docker socket,
  # not a long-running compose service
```

The **voice daemon runs natively on the host**, outside Docker — it needs direct access to the machine's microphone and speaker, which containerizing would complicate for no benefit on a single-machine deployment. It connects to `fastapi-app` over the same LAN WebSocket/REST interface as any other client.

- `fastapi-app` needs access to the host's Docker socket (mounted) to spawn ephemeral sandbox containers for `code_execution`.
- **Secrets:** Anthropic/OpenAI API keys, the Postgres credential, and the shared API key used by the voice daemon are stored in the OS keyring (via the `keyring` Python library) rather than a plaintext `.env` — read at startup, never logged, never written to the trace tables.
- Given the CPU-only host, resource allocation matters: `llama-server` should get the bulk of available CPU cores; Postgres and FastAPI are lightweight by comparison, and the voice daemon's wake-word model is deliberately tiny (§12.1) to leave headroom for `llama-server`. Compose resource limits should reflect this (e.g. explicit `cpus:` allocation favoring the LLM container).

---

## 10. Testing & Evaluation

Three layers:
1. **Unit tests** — one per tool wrapper (`web_search`, `code_execution`, `memory_recall`), mocking the external API/Docker call, verifying schema validation and error-path behavior (§6.1, 6.2). Voice components get their own unit tests: wake-word detector against a small labeled audio fixture set (true positives/negatives), STT accuracy against known reference clips, TTS output sanity (non-empty audio, expected duration range).
2. **Mocked-LLM integration tests** — drive the Orchestrator loop with a fake LLM that returns scripted tool calls, to deterministically test: step-cap termination, repeated-action detection, approval-gate flow (approve/deny/timeout), cancellation mid-step, budget-cap enforcement. These don't depend on actual model quality and run fast in CI.
3. **Task eval suite** — a small curated set of realistic benchmark tasks (e.g., "find the current price of X and summarize," "write and run a script that parses this CSV and reports Y") run against the real local model periodically, to catch regressions in actual agent capability that unit/integration tests can't see. Not run on every commit given CPU inference speed — run on-demand or nightly. Includes a handful of end-to-end voice scenarios (scripted audio input → expected transcription → expected task → expected spoken response) run manually/periodically rather than in CI, since they depend on live audio hardware.

---

## 11. Out of Scope for v1

- Multi-user / multi-tenant support (explicitly single-user by design).
- A graphical UI — text/WebSocket API and voice are the interfaces for v1; a visual UI could be layered on top later without changing this spec.
- Automatic hardware benchmarking to pick model size (fixed to Qwen2.5-7B-Instruct Q4_K_M for v1; revisit if throughput proves unworkable in practice).
- Mid-task `memory_write` (facts are only committed at task completion, see §5.3).
- Multi-language voice support (wake word, STT, and TTS are English-only for v1).
- Speaker identification/verification (Skyler responds to the wake word from anyone, doesn't authenticate who's speaking — acceptable given single-user local deployment, but worth flagging if the room isn't private).

---

## 12. Voice Interaction

### 12.1 Components

- **Wake word:** openWakeWord, custom-trained/configured for "Hey Skyler," running continuously as a small ONNX model with low CPU footprint — deliberately lightweight so it doesn't compete with `llama-server` for CPU while idle.
- **Speech-to-text:** whisper.cpp, tiny or base model (chosen for CPU speed on target hardware), invoked only on captured utterances after wake-word trigger — not run continuously.
- **Text-to-speech:** Piper TTS, offline neural voice, CPU-fast; a specific voice is selected as Skyler's persona (configurable in voice daemon config).
- **Voice Daemon:** a standalone process on the host machine owning all of the above plus mic/speaker I/O, and holding one persistent WebSocket connection (or opening one per task) to the FastAPI backend using the same API key as any other client.

### 12.2 Listening modes

Two modes, live-toggleable:
- **Always-on wake-word listening (default):** mic stays open; only the tiny wake-word model runs until "Hey Skyler" is detected, at which point full STT activates for the follow-up utterance.
- **Push-to-talk:** no passive wake-word listening; a configurable global hotkey starts/stops recording directly into STT, bypassing wake-word detection entirely.
- **Toggle:** switchable either by a spoken command ("Skyler, switch to push-to-talk" / "switch to wake word mode") or by a hotkey — recognized by a small command-phrase matcher in the voice daemon that intercepts control phrases *before* anything is sent to the backend as a task. This same matcher handles other local control phrases like "Skyler, stop"/"cancel" and mute.

### 12.3 Conversation flow

1. Wake word detected (or push-to-talk pressed) → recording starts.
2. Voice activity detection (VAD) or hotkey release ends the recording.
3. whisper.cpp transcribes the utterance.
4. Voice daemon's command matcher checks for local control phrases (mode switch, cancel, mute); otherwise the transcription is sent as a new task goal via `POST /tasks {goal, source: "voice"}`, followed by opening the task's WebSocket.
5. Skyler speaks a brief acknowledgment ("On it") immediately, per the "silent by default" verbosity choice — no step-by-step narration.
6. On `task_complete`/`task_failed`, the daemon speaks the `voice_summary` (§12.6) via Piper.
7. **Follow-up window:** after speaking, the daemon stays in active-listening (not just wake-word) mode for ~10–15 seconds of trailing silence, allowing a follow-up command without repeating "Hey Skyler." If the window elapses with no speech, it reverts to whichever base listening mode (wake-word or push-to-talk) was active.

### 12.4 Barge-in / interruption

- During TTS playback, the wake-word detector keeps running in parallel (it's cheap enough not to meaningfully compete with playback or `llama-server`).
- Detecting "Hey Skyler" (or any speech, while in the post-response follow-up window) during playback immediately halts TTS output and begins a new capture — mirroring interrupting a person mid-sentence.
- No explicit acoustic echo cancellation is required to make this robust, since openWakeWord's job is only to detect the specific wake phrase, not transcribe arbitrary speech over playback; false triggers from the daemon's own TTS output are mitigated by pausing wake-word detection for the first ~300ms of playback (to skip the acknowledgment chime/phrase) and, longer-term, by tuning the detection threshold against recorded samples of Skyler's own voice.

### 12.5 Voice approval flow

- When `approval_needed` arrives on the WebSocket for a voice-originated task, the daemon speaks a rendering of it, e.g.: *"This task would go faster with Claude — estimated cost 2 cents. Should I proceed?"*
- The subsequent utterance is captured and transcribed; a small yes/no grammar match maps it to `{"type": "approve", "provider": "claude"}` or `{"type": "deny"}`.
- Ambiguous transcription → one re-ask ("Sorry, was that a yes or no?"), then falls back to the standard approval timeout (§6.4) if still unresolved.
- The underlying approve/deny/timeout/budget-cap logic is identical regardless of whether the response arrives via voice or text — voice is purely an additional I/O surface on the same protocol.

### 12.6 Response style & persona

- Tone: warm and conversational, per the chosen persona — Skyler's spoken responses read as natural sentences, not the raw task result JSON.
- Verbosity: silent by default beyond a short acknowledgment and the final result; step-by-step reasoning is never spoken, only written to the trace. Saying "Skyler, what are you doing?" mid-task is a recognized control phrase that triggers a one-off spoken status update (current step's short description) without turning on full narration.
- **Voice summary generation:** at task completion, if `source: "voice"`, the Orchestrator asks the model to render a short (1–3 sentence), conversational version of the result — distinct from the full `result` field used by text clients — populating `voice_summary` on the `task_complete` message. This keeps the spoken answer quick even when the underlying task result is long (e.g., a big search summary or code output).

### 12.7 Privacy / mute

- Explicit mute is available as both a hotkey and a control phrase, stopping all listening (including wake-word detection) until unmuted — for times no listening at all is wanted, independent of the always-on/push-to-talk mode setting.
- Audio is processed entirely locally (wake word, STT, TTS) — no raw audio ever leaves the machine, including for voice-originated tasks that are later escalated to a cloud LLM (only the *transcribed text* task goal reaches the cloud API, never audio).

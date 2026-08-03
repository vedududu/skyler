"""Application configuration.

Non-secret settings come from environment variables (see .env.example).
Secrets (API keys, DB password) are pulled from the OS keyring at startup,
per SPEC.md section 9 — never a plaintext .env for those values.
"""
from __future__ import annotations

import os
from functools import lru_cache

import keyring
from pydantic_settings import BaseSettings, SettingsConfigDict

KEYRING_SERVICE = "skyler"
_ENV_PREFIX = "SKYLER_SECRET_"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="SKYLER_", extra="ignore")

    # Network
    host: str = "0.0.0.0"
    port: int = 8000

    # Postgres (host/port/db/user are not secret; password comes from keyring)
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "skyler"
    postgres_user: str = "skyler"

    # Local LLM (llama.cpp server, OpenAI-compatible endpoint)
    local_llm_base_url: str = "http://localhost:8080"
    local_model_name: str = "qwen2.5-7b-instruct-q4_k_m"

    # Self-hosted SearXNG for web_search (SPEC.md 5.1) — no account/API key/card,
    # unlike the originally planned Brave Search API.
    searxng_base_url: str = "http://localhost:8081"

    # Cloud LLMs (escalation only, approval-gated — SPEC.md 3.2)
    anthropic_model: str = "claude-sonnet-5"
    openai_model: str = "gpt-5"
    # $ per 1K tokens, (prompt, completion) — used by the budget tracker to estimate
    # and record escalation cost. Update to match current provider pricing.
    anthropic_price_per_1k: tuple[float, float] = (0.003, 0.015)
    openai_price_per_1k: tuple[float, float] = (0.0025, 0.010)

    # Orchestrator safety nets
    max_steps: int = 25
    repeated_action_threshold: int = 5
    approval_timeout_seconds: int = 900  # 15 min, per SPEC.md 3.2

    # How many recent steps get replayed into the LLM prompt. Every step is
    # still persisted in full to task_steps (that's working memory / crash
    # resumability, SPEC.md 4) — this only bounds what's re-sent to the model
    # each turn. Left unbounded, prompt size grows with every step, and a
    # transformer's per-token cost grows with context length, so late steps in
    # a long task get progressively slower for no benefit: the repeated-action
    # detector tracks its own state independent of the prompt, so it still
    # catches loops even when their earlier occurrences have scrolled out.
    max_context_steps: int = 8

    # Wall clock for one local completion, covering prompt prefill as well as
    # generation. Raised from 120s after `fetch_page` (SPEC.md 5.4) started
    # putting real page text into observations: on the target CPU-only hardware
    # a few thousand extra prompt tokens push prefill past two minutes, and the
    # old ceiling turned "this step is slow" into `task_failed` — the worst
    # outcome available, since the agent had by then fetched the right page.
    # Generous on purpose; the step cap and repeated-action detector are what
    # bound a runaway task, not this.
    local_llm_timeout_seconds: float = 300.0

    # Budget caps (USD)
    daily_budget_usd: float = 5.0
    monthly_budget_usd: float = 50.0

    # Trace retention
    trace_retention_days: int = 90

    # Logging. Without an explicit setup Python's root logger sits at WARNING with
    # no handlers, so every logger.info in the app is dropped — including the
    # retention job's only record that it ran.
    log_level: str = "INFO"

    # Tool config
    code_exec_timeout_seconds: int = 10
    code_exec_cpus: float = 1.0
    code_exec_memory_mb: int = 256
    sandbox_image: str = "skyler-sandbox:latest"


def _keyring_get(key: str) -> str | None:
    """Reads from the OS keyring when running natively (e.g. the voice daemon
    on the host). Inside the fastapi-app container there is no host keyring to
    reach, so scripts/run.{sh,ps1} resolve secrets from the host keyring once
    and bridge them in as SKYLER_SECRET_* env vars — checked first here so the
    same code path works either way without the secret ever living in a
    committed .env file.
    """
    env_value = os.environ.get(f"{_ENV_PREFIX}{key.upper()}")
    if env_value:
        return env_value
    return keyring.get_password(KEYRING_SERVICE, key)


class Secrets:
    """Lazily-loaded secrets from the OS keyring. Never logged, never persisted to trace tables."""

    @property
    def anthropic_api_key(self) -> str | None:
        return _keyring_get("anthropic_api_key")

    @property
    def openai_api_key(self) -> str | None:
        return _keyring_get("openai_api_key")

    @property
    def postgres_password(self) -> str | None:
        return _keyring_get("postgres_password")

    @property
    def api_key(self) -> str | None:
        """Shared bearer key required on every FastAPI request (REST + WebSocket)."""
        return _keyring_get("api_key")


def set_secret(key: str, value: str) -> None:
    keyring.set_password(KEYRING_SERVICE, key, value)


@lru_cache
def get_settings() -> Settings:
    return Settings()


@lru_cache
def get_secrets() -> Secrets:
    return Secrets()

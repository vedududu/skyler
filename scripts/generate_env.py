"""Reads secrets from the OS keyring and writes a gitignored `.env.runtime`
file that docker-compose uses (via --env-file) to bridge them into the
fastapi-app container as SKYLER_SECRET_* env vars, and to interpolate
POSTGRES_PASSWORD into docker-compose.yml.

Run natively on the host before `docker compose up` (see scripts/run.ps1 /
run.sh, which do this automatically). The keyring remains the source of
truth — this file is regenerated every run, never hand-edited or committed.
"""
from __future__ import annotations

import secrets
from pathlib import Path

import keyring

from app.config import KEYRING_SERVICE

OUTPUT_PATH = Path(__file__).resolve().parent.parent / ".env.runtime"

SECRET_KEYS = [
    "api_key",
    "postgres_password",
    "anthropic_api_key",
    "openai_api_key",
]


def _ensure_searxng_secret() -> str:
    """SearXNG needs a session-signing key. Unlike the other secrets there's
    nothing for the user to paste in, so generate one on first run and keep it
    in the keyring — a literal in the committed settings.yml would be public.
    """
    secret = keyring.get_password(KEYRING_SERVICE, "searxng_secret")
    if not secret:
        secret = secrets.token_hex(32)
        keyring.set_password(KEYRING_SERVICE, "searxng_secret", secret)
        print("Generated a new SearXNG secret key and stored it in the OS keyring.")
    return secret


def main() -> None:
    lines = []
    for key in SECRET_KEYS:
        value = keyring.get_password(KEYRING_SERVICE, key) or ""
        lines.append(f"SKYLER_SECRET_{key.upper()}={value}")

    postgres_password = keyring.get_password(KEYRING_SERVICE, "postgres_password") or ""
    lines.append(f"POSTGRES_PASSWORD={postgres_password}")
    lines.append(f"SEARXNG_SECRET={_ensure_searxng_secret()}")

    OUTPUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUTPUT_PATH} ({len(lines)} vars)")


if __name__ == "__main__":
    main()

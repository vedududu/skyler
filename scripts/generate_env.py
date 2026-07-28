"""Reads secrets from the OS keyring and writes a gitignored `.env.runtime`
file that docker-compose uses (via --env-file) to bridge them into the
fastapi-app container as SKYLER_SECRET_* env vars, and to interpolate
POSTGRES_PASSWORD into docker-compose.yml.

Run natively on the host before `docker compose up` (see scripts/run.ps1 /
run.sh, which do this automatically). The keyring remains the source of
truth — this file is regenerated every run, never hand-edited or committed.
"""
from __future__ import annotations

from pathlib import Path

import keyring

from app.config import KEYRING_SERVICE

OUTPUT_PATH = Path(__file__).resolve().parent.parent / ".env.runtime"

SECRET_KEYS = [
    "api_key",
    "postgres_password",
    "brave_search_api_key",
    "anthropic_api_key",
    "openai_api_key",
]


def main() -> None:
    lines = []
    for key in SECRET_KEYS:
        value = keyring.get_password(KEYRING_SERVICE, key) or ""
        lines.append(f"SKYLER_SECRET_{key.upper()}={value}")

    postgres_password = keyring.get_password(KEYRING_SERVICE, "postgres_password") or ""
    lines.append(f"POSTGRES_PASSWORD={postgres_password}")

    OUTPUT_PATH.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUTPUT_PATH} ({len(lines)} vars)")


if __name__ == "__main__":
    main()

"""One-time setup: store Skyler's secrets in the OS keyring (SPEC.md section 9).

Run natively on the host (not inside a container):
    python scripts/setup_secrets.py
"""
from __future__ import annotations

import getpass

import keyring

from app.config import KEYRING_SERVICE

SECRET_KEYS = [
    ("api_key", "Shared bearer API key clients must send (generate a random string)"),
    ("postgres_password", "Postgres password"),
    ("anthropic_api_key", "Anthropic API key (leave blank to skip Claude escalation)"),
    ("openai_api_key", "OpenAI API key (leave blank to skip GPT escalation)"),
]
# web_search runs against a self-hosted SearXNG instance (see docker-compose.yml) —
# no API key needed, unlike the originally planned Brave Search API.


def main() -> None:
    for key, prompt in SECRET_KEYS:
        existing = keyring.get_password(KEYRING_SERVICE, key)
        marker = " [already set, press Enter to keep]" if existing else ""
        value = getpass.getpass(f"{prompt}{marker}: ")
        if value:
            keyring.set_password(KEYRING_SERVICE, key, value)
        elif not existing:
            print(f"  skipped {key} (not set)")


if __name__ == "__main__":
    main()

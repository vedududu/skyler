# Bridges secrets from the OS keyring into .env.runtime, then starts the stack.
# Run scripts/setup_secrets.py once first to populate the keyring.
$ErrorActionPreference = "Stop"
python scripts/generate_env.py
docker compose --env-file .env.runtime up --build

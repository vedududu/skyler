# Multi-language sandbox image for the code_execution tool (SPEC.md 5.2).
# Rebuilt as part of docker compose build; contains no secrets, no network
# access at runtime (--network none is set by the tool, not here).
FROM debian:bookworm-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        nodejs \
        bash \
    && rm -rf /var/lib/apt/lists/*

# Non-root user; combined with read_only root fs + tmpfs /scratch (mounted by
# the tool at run time) this keeps generated code from touching anything durable.
RUN useradd -m -u 1000 sandbox
USER sandbox
WORKDIR /scratch

"""SPEC.md section 5.2 — ephemeral, network-disabled Docker sandbox per execution.

A non-zero exit code or a timeout is a normal *result* the agent reasons about
(the agent's job is to fix its own bug and retry), not a dispatcher failure.
Only genuine infrastructure problems (Docker daemon unreachable, image
missing) raise ToolDispatchError and go through the retry-with-backoff path.
"""
from __future__ import annotations

import asyncio
import base64
import shlex
import uuid
from typing import Any

import docker
from docker.errors import APIError, DockerException, ImageNotFound
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

from app.config import get_settings
from app.tools.base import Tool, ToolDispatchError
from app.tools.schemas import CODE_EXECUTION_SCHEMA

_LANGUAGE_COMMANDS: dict[str, list[str]] = {
    "python": ["python3"],
    "javascript": ["node"],
    "bash": ["bash"],
}
_LANGUAGE_EXTENSIONS = {"python": "py", "javascript": "js", "bash": "sh"}


class CodeExecutionTool(Tool):
    name = "code_execution"
    schema = CODE_EXECUTION_SCHEMA

    def __init__(self) -> None:
        self._client: docker.DockerClient | None
        self._init_error: Exception | None
        try:
            self._client = docker.from_env()
            self._init_error = None
        except DockerException as exc:
            self._client = None
            self._init_error = exc

    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise ToolDispatchError(f"Docker daemon unreachable: {self._init_error}")

        settings = get_settings()
        language = args["language"]
        code = args["code"]
        timeout = args.get("timeout_seconds", settings.code_exec_timeout_seconds)
        return await asyncio.to_thread(self._run_sync, language, code, timeout)

    def _run_sync(self, language: str, code: str, timeout: int) -> dict[str, Any]:
        settings = get_settings()
        ext = _LANGUAGE_EXTENSIONS[language]
        filename = f"/scratch/snippet_{uuid.uuid4().hex}.{ext}"
        run_command = _LANGUAGE_COMMANDS[language] + [filename]

        # Ship the snippet in via base64 through the container's own entrypoint,
        # writing only into the tmpfs /scratch mount — avoids a host bind-mount
        # of untrusted content into the sandbox.
        encoded = base64.b64encode(code.encode()).decode()
        shell_cmd = (
            f"echo {encoded} | base64 -d > {filename} && "
            f"{' '.join(shlex.quote(c) for c in run_command)}"
        )

        try:
            container = self._client.containers.run(
                settings.sandbox_image,
                ["bash", "-c", shell_cmd],
                detach=True,
                network_disabled=True,
                read_only=True,
                # uid/gid/mode matter here: a bare tmpfs mount defaults to root
                # ownership, and the sandbox image runs as a non-root user (see
                # sandbox/Dockerfile) — without this the container can't write
                # its own snippet file into /scratch at all.
                tmpfs={"/scratch": "size=64m,uid=1000,gid=1000,mode=1770"},
                mem_limit=f"{settings.code_exec_memory_mb}m",
                nano_cpus=int(settings.code_exec_cpus * 1e9),
            )
        except ImageNotFound as exc:
            raise ToolDispatchError(f"Sandbox image not found: {exc}") from exc
        except APIError as exc:
            raise ToolDispatchError(f"Docker run failed: {exc}") from exc

        timed_out = False
        exit_code = -1
        try:
            result = container.wait(timeout=timeout)
            exit_code = result.get("StatusCode", -1)
        except (ReadTimeout, RequestsConnectionError, APIError):
            # The transport decides which of these a wait-timeout surfaces as, and
            # it differs by platform: a Unix socket raises ReadTimeout, but a
            # Windows named pipe wraps the same timeout in a ConnectionError. Both
            # mean the container outlived its deadline, and the kill below is
            # best-effort regardless, so they're handled identically.
            timed_out = True
            try:
                container.kill()
            except APIError:
                pass

        try:
            stdout = container.logs(stdout=True, stderr=False).decode(errors="replace")
            stderr = container.logs(stdout=False, stderr=True).decode(errors="replace")
        except APIError:
            stdout, stderr = "", ""
        finally:
            try:
                container.remove(force=True)
            except APIError:
                pass

        return {"stdout": stdout, "stderr": stderr, "exit_code": exit_code, "timed_out": timed_out}

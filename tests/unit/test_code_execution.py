import asyncio
import time
from unittest.mock import MagicMock

import pytest
from docker.errors import APIError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ReadTimeout

from app.tools.code_execution import CodeExecutionTool


class _FakeContainer:
    def __init__(self, exit_code=0, stdout=b"ok\n", stderr=b"", raise_on_wait=None):
        self._exit_code = exit_code
        self._stdout = stdout
        self._stderr = stderr
        self._raise_on_wait = raise_on_wait
        self.killed = False
        self.removed = False

    def wait(self, timeout=None):
        if self._raise_on_wait:
            raise self._raise_on_wait
        return {"StatusCode": self._exit_code}

    def logs(self, stdout=True, stderr=True):
        return self._stdout if stdout else self._stderr

    def kill(self):
        self.killed = True

    def remove(self, force=True):
        self.removed = True


def _tool_with_fake_client(container: _FakeContainer, run_side_effect=None):
    fake_client = MagicMock()
    if run_side_effect:
        fake_client.containers.run.side_effect = run_side_effect
    else:
        fake_client.containers.run.return_value = container
    # Inject rather than bypass __init__: the tool tracks in-flight containers,
    # and a half-constructed instance would miss that state entirely.
    return CodeExecutionTool(client=fake_client)


async def test_successful_execution_returns_stdout_and_exit_code():
    container = _FakeContainer(exit_code=0, stdout=b"hello\n")
    tool = _tool_with_fake_client(container)

    result = await tool.execute({"language": "python", "code": "print('hello')"})

    assert result == {"stdout": "hello\n", "stderr": "", "exit_code": 0, "timed_out": False}
    assert container.removed


async def test_nonzero_exit_is_a_normal_result_not_a_dispatch_failure():
    container = _FakeContainer(exit_code=1, stdout=b"", stderr=b"Traceback...\n")
    tool = _tool_with_fake_client(container)

    result = await tool.execute({"language": "python", "code": "raise ValueError()"})

    assert result["exit_code"] == 1
    assert "error" not in result  # not treated as a tool-dispatch error


@pytest.mark.parametrize(
    "wait_error",
    # Which exception a wait-timeout surfaces as depends on the transport, and
    # that differs by platform: Unix socket -> ReadTimeout, Windows named pipe ->
    # ConnectionError. Testing only the former let a crash on Windows ship.
    [ReadTimeout("timed out"), RequestsConnectionError("Read timed out.")],
    ids=["unix-socket", "windows-npipe"],
)
async def test_timeout_kills_container_and_reports_timed_out(wait_error):
    container = _FakeContainer(raise_on_wait=wait_error)
    tool = _tool_with_fake_client(container)

    result = await tool.execute({"language": "python", "code": "while True: pass", "timeout_seconds": 1})

    assert result["timed_out"] is True
    assert container.killed
    assert container.removed


async def test_docker_daemon_unreachable_is_retried_then_returns_error_observation():
    tool = _tool_with_fake_client(container=None, run_side_effect=APIError("daemon down"))

    result = await tool.execute({"language": "python", "code": "print(1)"})

    assert result["error"] == "code_execution_unavailable"


async def test_invalid_language_is_a_validation_error():
    tool = _tool_with_fake_client(_FakeContainer())
    result = await tool.execute({"language": "ruby", "code": "puts 1"})
    assert result["error"] == "invalid_tool_call"


async def test_cancel_running_kills_in_flight_container():
    """SPEC.md 6.5 — cancelling a task must force-kill a sandbox that is still
    executing, not wait for the user's code to finish on its own."""

    class _SlowContainer(_FakeContainer):
        def wait(self, timeout=None):
            # Block until the test kills us, mimicking long-running code.
            for _ in range(200):
                if self.killed:
                    break
                time.sleep(0.01)
            return {"StatusCode": 137 if self.killed else 0}

    container = _SlowContainer()
    tool = _tool_with_fake_client(container)

    execution = asyncio.create_task(tool.execute({"language": "python", "code": "while True: pass"}))
    await asyncio.sleep(0.1)  # let it reach container.wait()
    tool.cancel_running()
    result = await execution

    assert container.killed, "in-flight container was not killed on cancel"
    assert container.removed
    assert "error" not in result


async def test_cancel_running_is_safe_when_nothing_is_executing():
    tool = _tool_with_fake_client(_FakeContainer())
    tool.cancel_running()  # must not raise


async def test_finished_container_is_no_longer_cancellable():
    """Bookkeeping check: a completed execution must drop out of the in-flight
    set, or a later cancel would try to kill an already-removed container."""
    container = _FakeContainer(exit_code=0, stdout=b"done\n")
    tool = _tool_with_fake_client(container)

    await tool.execute({"language": "python", "code": "print('done')"})
    container.killed = False
    tool.cancel_running()

    assert not container.killed

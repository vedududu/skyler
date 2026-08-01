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
    tool = CodeExecutionTool.__new__(CodeExecutionTool)  # bypass __init__'s real docker.from_env()
    fake_client = MagicMock()
    if run_side_effect:
        fake_client.containers.run.side_effect = run_side_effect
    else:
        fake_client.containers.run.return_value = container
    tool._client = fake_client
    tool._init_error = None
    return tool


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

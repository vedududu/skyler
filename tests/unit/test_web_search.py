from unittest.mock import MagicMock

import httpx
import pytest

from app.tools.web_search import WebSearchTool


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict | None = None):
        self.status_code = status_code
        self._payload = payload or {}

    def json(self):
        return self._payload


class _FakeAsyncClient:
    def __init__(self, responses):
        self._responses = list(responses)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, *args, **kwargs):
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture(autouse=True)
def _fake_settings(monkeypatch):
    monkeypatch.setattr(
        "app.tools.web_search.get_settings", lambda: MagicMock(searxng_base_url="http://searxng:8080")
    )


async def test_successful_search_returns_results(monkeypatch):
    payload = {"results": [{"title": "T", "url": "http://x", "content": "snippet"}]}
    client = _FakeAsyncClient([_FakeResponse(200, payload)])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    tool = WebSearchTool()
    result = await tool.execute({"query": "test"})

    assert result["results"][0]["title"] == "T"


async def test_missing_query_is_a_validation_error_not_a_crash(monkeypatch):
    tool = WebSearchTool()
    result = await tool.execute({})
    assert result["error"] == "invalid_tool_call"


async def test_server_error_retries_then_returns_error_observation(monkeypatch):
    # 3 attempts, all 500 -> exhausted retries -> error observation, not an exception
    client = _FakeAsyncClient([_FakeResponse(500), _FakeResponse(500), _FakeResponse(500)])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    tool = WebSearchTool()
    result = await tool.execute({"query": "test"})

    assert result["error"] == "web_search_unavailable"


async def test_misconfiguration_does_not_retry(monkeypatch):
    calls = {"count": 0}

    class _CountingClient(_FakeAsyncClient):
        async def get(self, *args, **kwargs):
            calls["count"] += 1
            return await super().get(*args, **kwargs)

    client = _CountingClient([_FakeResponse(404)])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    tool = WebSearchTool()
    result = await tool.execute({"query": "test"})

    assert result["error"] == "web_search_unavailable"
    assert calls["count"] == 1  # a 4xx here means misconfiguration, not transient, no retry

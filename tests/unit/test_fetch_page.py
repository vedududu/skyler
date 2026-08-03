import httpx
import pytest

from app.tools.fetch_page import (
    FetchPageTool,
    UnsafeURLError,
    _assert_public_http_url,
    _relevant_window,
    _TextExtractor,
)


def _resolves_to(monkeypatch, ip: str) -> None:
    monkeypatch.setattr(
        "app.tools.fetch_page.socket.getaddrinfo",
        lambda host, port: [(2, 1, 6, "", (ip, port))],
    )


class _FakeStream:
    """Stands in for `client.stream(...)`, which is an async context manager."""

    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *exc):
        return False


class _FakeResponse:
    def __init__(self, status_code=200, headers=None, body=b"", url="http://example.com/"):
        self.status_code = status_code
        self.headers = headers or {"content-type": "text/html"}
        self._body = body
        self.url = url
        self.is_redirect = 300 <= status_code < 400

    async def aiter_bytes(self):
        yield self._body

    @property
    def text(self):
        return self._content.decode()


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.requested_urls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def stream(self, _method, url, **kwargs):
        self.requested_urls.append(url)
        return _FakeStream(self._responses.pop(0))


@pytest.fixture
def public_dns(monkeypatch):
    _resolves_to(monkeypatch, "93.184.216.34")


# --- SSRF guard -------------------------------------------------------------
# This process has the Docker socket mounted and the URL comes from a model
# reading untrusted search results, so these are the load-bearing tests.


@pytest.mark.parametrize("ip", [
    "127.0.0.1",        # loopback
    "169.254.169.254",  # cloud metadata endpoint
    "10.0.0.5",         # RFC1918
    "192.168.1.1",
    "172.17.0.1",       # the docker bridge the sibling containers sit on
])
def test_private_addresses_are_rejected(monkeypatch, ip):
    _resolves_to(monkeypatch, ip)
    with pytest.raises(UnsafeURLError, match="non-public"):
        _assert_public_http_url("http://totally-normal-looking.com/")


def test_public_address_is_allowed(public_dns):
    _assert_public_http_url("https://en.wikipedia.org/wiki/X")


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://x.com/", "gopher://x/"])
def test_non_http_schemes_are_rejected(url):
    with pytest.raises(UnsafeURLError, match="only http/https"):
        _assert_public_http_url(url)


async def test_unsafe_url_returns_observation_not_exception(monkeypatch):
    _resolves_to(monkeypatch, "127.0.0.1")
    result = await FetchPageTool().execute({"url": "http://localhost-ish.com/"})
    assert result["error"] == "unsafe_url"


async def test_redirect_to_private_address_is_caught(monkeypatch):
    """A public URL that 302s inward must not slip past the guard."""
    hosts = {"evil.com": "93.184.216.34", "metadata.internal": "169.254.169.254"}
    monkeypatch.setattr(
        "app.tools.fetch_page.socket.getaddrinfo",
        lambda host, port: [(2, 1, 6, "", (hosts[host], port))],
    )
    client = _FakeClient([
        _FakeResponse(302, {"location": "http://metadata.internal/creds"}),
    ])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    result = await FetchPageTool().execute({"url": "http://evil.com/"})
    assert result["error"] == "unsafe_url"
    assert "169.254.169.254" in result["detail"]


# --- extraction -------------------------------------------------------------


def test_script_and_style_are_stripped():
    parser = _TextExtractor()
    parser.feed("<html><head><title>T</title></head><body>"
                "<script>var x = 'boo';</script><style>p{color:red}</style>"
                "<p>Real text</p></body></html>")
    text = parser.text()
    assert "Real text" in text
    assert "boo" not in text and "color:red" not in text
    assert parser.title == "T"


def test_table_rows_survive_as_separate_lines():
    """The motivating page keeps its answer in a table, not in prose."""
    parser = _TextExtractor()
    parser.feed("<table><tr><td>1</td><td>Jawaharlal Nehru</td></tr>"
                "<tr><td>2</td><td>Gulzarilal Nanda</td></tr></table>")
    lines = parser.text().split("\n")
    assert any("Nehru" in line for line in lines)
    assert any("Nanda" in line for line in lines)


# --- relevance window -------------------------------------------------------


def test_short_text_is_returned_whole():
    text, truncated = _relevant_window("short page", "anything", 6000)
    assert text == "short page"
    assert truncated is False


def test_window_finds_the_answer_far_down_a_long_page():
    """The exact failure that motivated the tool: head-truncation loses it."""
    filler = "\n".join(f"irrelevant boilerplate line {i}" for i in range(400))
    answer = "1 Jawaharlal Nehru\n2 Gulzarilal Nanda\n3 Lal Bahadur Shastri"
    page = f"{filler}\n{answer}\n{filler}"

    window, truncated = _relevant_window(page, "first prime ministers India Nehru", 1000)

    assert truncated is True
    assert "Nehru" in window and "Nanda" in window and "Shastri" in window
    # And confirm the naive approach really would have failed:
    assert "Shastri" not in page[:1000]


def test_lead_is_kept_alongside_a_distant_match():
    """The lead often carries the answer even when it shares no words with the
    query, so it is never traded away for the keyword-selected passage."""
    lead = "This page summarises the office. Nehru was succeeded by Shastri."
    filler = "\n".join(f"filler line {i}" for i in range(300))
    page = f"{lead}\n{filler}\nSPECIALTOKEN appears only here"

    window, truncated = _relevant_window(page, "SPECIALTOKEN", 1200)

    assert truncated is True
    assert "Nehru was succeeded by Shastri" in window  # the lead survived
    assert "SPECIALTOKEN" in window                    # so did the match
    assert "[…]" in window                             # and the gap is marked


def test_match_inside_the_lead_returns_one_contiguous_run():
    page = "alpha SPECIALTOKEN beta\n" + "\n".join(f"filler {i}" for i in range(300))
    window, _ = _relevant_window(page, "SPECIALTOKEN", 800)
    assert "SPECIALTOKEN" in window
    assert "[…]" not in window


def test_no_query_falls_back_to_head_of_page():
    page = "A" * 100 + "\n" + "B" * 5000
    window, truncated = _relevant_window(page, None, 200)
    assert truncated is True
    assert window.startswith("A")


def test_query_matching_nothing_falls_back_to_head():
    page = "\n".join(f"line {i}" for i in range(2000))
    window, truncated = _relevant_window(page, "zzzzz qqqqq", 200)
    assert truncated is True
    assert window.startswith("line 0")


# --- fetch behaviour --------------------------------------------------------


async def test_successful_fetch_returns_text(monkeypatch, public_dns):
    body = b"<html><head><title>List</title></head><body><p>Nehru was first.</p></body></html>"
    client = _FakeClient([_FakeResponse(200, {"content-type": "text/html; charset=utf-8"}, body)])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    result = await FetchPageTool().execute({"url": "https://example.com/", "query": "Nehru"})

    assert result["title"] == "List"
    assert "Nehru was first." in result["text"]
    assert result["truncated"] is False


async def test_pdf_is_rejected_rather_than_returned_as_mojibake(monkeypatch, public_dns):
    client = _FakeClient([_FakeResponse(200, {"content-type": "application/pdf"}, b"%PDF-1.4\x00\x01")])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    result = await FetchPageTool().execute({"url": "https://example.com/x.pdf"})
    assert result["error"] == "unsupported_content_type"


async def test_404_is_an_observation_not_a_retry(monkeypatch, public_dns):
    client = _FakeClient([_FakeResponse(404, body=b"nope")])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    result = await FetchPageTool().execute({"url": "https://example.com/missing"})
    assert result["error"] == "fetch_failed"
    assert len(client.requested_urls) == 1  # not retried


async def test_timeout_is_retried_then_returns_error_observation(monkeypatch, public_dns):
    class _TimingOutClient(_FakeClient):
        def stream(self, _method, url, **kwargs):
            self.requested_urls.append(url)
            raise httpx.TimeoutException("too slow")

    client = _TimingOutClient([])
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client)

    result = await FetchPageTool().execute({"url": "https://example.com/"})

    assert result["error"] == "fetch_page_unavailable"
    assert len(client.requested_urls) == 3  # base.py retry policy


async def test_bad_arguments_are_rejected_by_schema():
    result = await FetchPageTool().execute({"url": "https://example.com/", "bogus": 1})
    assert result["error"] == "invalid_tool_call"

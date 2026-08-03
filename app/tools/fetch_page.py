"""Open one search result and read it — SPEC.md section 5.4.

Motivated by a measured failure of `web_search` alone. Asked online for the
first three PMs of India, the model searched, got five results back, and
announced they "confirmed" its own fabricated list. They did not: SearXNG
returns `{title, url, snippet}`, and not one of the five snippets contained the
names. The Wikipedia result *did* have the answer — in a table 22% of the way
down a page nobody ever opened.

So `web_search` is a results page the agent can see but never click through.
This tool is the click: give it a URL, get the readable text of that page.

Two things here are load-bearing rather than incidental:

- **The relevance window** (`query`). The page above is 29k characters of text,
  where the three names span chars 6.3k-11.7k. Returning the head of the page
  under any context-safe budget cuts off two of the three — the tool would
  fetch the right page and still fail the question that motivated it. With a
  query, the returned window is the passage that best matches it, which is
  what a person does with ctrl-F rather than reading from the top.
- **The SSRF guard.** URLs here are chosen by the model from untrusted search
  results, and this process runs with the Docker socket mounted (§9). A fetch
  of `http://169.254.169.254/` or `http://localhost:2375/containers/json` is a
  plausible thing for a confused 7B to emit and an outright container escape if
  it lands, so every hop is resolved and rejected unless it is a public address.
"""
from __future__ import annotations

import ipaddress
import math
import re
import socket
from html.parser import HTMLParser
from typing import Any
from urllib.parse import urlparse

import httpx

from app.tools.base import Tool, ToolDispatchError
from app.tools.schemas import FETCH_PAGE_SCHEMA

# Read bodies in chunks and stop here. A 10MB HTML page is not going to become a
# useful observation, and streaming means we never hold the whole thing.
_MAX_BODY_BYTES = 2_000_000

# Redirects are followed by hand rather than by httpx: each hop needs the same
# address check as the original URL, or a public URL that 302s to
# 169.254.169.254 walks straight past the guard.
_MAX_REDIRECTS = 3

# Content this tool can turn into text. Anything else (PDF, image, zip) would
# arrive as mojibake that the model would then try to reason about.
_READABLE_TYPES = ("text/html", "text/plain", "application/xhtml+xml", "application/json")

_UA = "Mozilla/5.0 (compatible; Skyler/0.1; +local-agent)"


class UnsafeURLError(Exception):
    """URL is malformed, non-HTTP, or resolves to a non-public address."""


def _assert_public_http_url(url: str) -> None:
    """Reject anything that isn't plain HTTP(S) to a public IP address.

    Resolves the hostname and checks every address it maps to, because the name
    is what the model supplies but the address is what actually gets connected
    to — `localtest.me` and friends are public names pointing at 127.0.0.1.
    """
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise UnsafeURLError(f"only http/https URLs can be fetched, got {parsed.scheme!r}")
    if not parsed.hostname:
        raise UnsafeURLError("URL has no host")

    try:
        addrinfo = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise UnsafeURLError(f"could not resolve {parsed.hostname}: {exc}") from exc

    for family, _type, _proto, _canon, sockaddr in addrinfo:
        ip = ipaddress.ip_address(sockaddr[0])
        if not ip.is_global or ip.is_multicast:
            # Covers loopback, RFC1918, link-local (169.254.169.254 cloud
            # metadata), and the Docker bridge the sibling containers sit on.
            raise UnsafeURLError(f"{parsed.hostname} resolves to non-public address {ip}")


class _TextExtractor(HTMLParser):
    """Tags to text, keeping block boundaries as newlines.

    Deliberately not BeautifulSoup/readability: those are real dependencies for
    a job the stdlib does adequately here, and "adequately" is the bar — the
    consumer is a 7B model reading a keyword-selected window, not a renderer.
    Table cells become their own lines, which is what makes a Wikipedia list
    table survive as readable rows.
    """

    # <head> is deliberately absent: its only useful content is <title>, which is
    # captured below, and everything else in it is either void or already listed.
    _SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "form"}
    # Elements have no end tag, so they must not be counted when tracking how
    # deep we are inside a skipped subtree.
    _VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link",
             "meta", "param", "source", "track", "wbr"}
    # Boilerplate containers, dropped wholesale by class name. Scoring cannot win
    # this fight on its own: MediaWiki navboxes are built from <table>, so they
    # survive cell-joining as single enormous lines dense with exactly the terms
    # a factual query uses ("India", "prime minister"), and outscore the answer
    # table every time. These class names are MediaWiki's, which is worth the
    # specificity — Wikipedia is where this tool is pointed most — and cost
    # nothing on sites that don't use them.
    _BOILERPLATE_CLASSES = (
        "navbox", "sidebar", "infobox", "vertical-navbox", "metadata",
        "mw-editsection", "reflist", "catlinks", "toc", "hatnote", "navigation-only",
        "mw-jump-link", "portal", "noprint", "shortdescription", "mw-indicators",
    )
    _BLOCK = {"p", "div", "tr", "li", "br", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article"}
    # Cells join their row with a separator instead of each becoming its own
    # line. This is what lets a table row survive as one dense line
    # ("3 | Lal Bahadur Shastri | 9 June 1964 | ...") instead of a scatter of
    # one-word lines indistinguishable from a navigation box — which is exactly
    # how the relevance window ended up selecting Wikipedia's "See also" links
    # over the answer table on the page that motivated this tool.
    _CELL = {"td", "th"}
    # The article body, if the page marks one. Everything outside it — site
    # header, search box, Wikipedia's 48-language sidebar, category footer — is
    # chrome that no query should ever select over the content.
    #
    # This is what the relevance window could not fix by itself, and the reason
    # is worth stating: on the motivating page the answer rows read
    # "Lal Bahadur Shastri | 59 years 251 days | 9 June 1964 | ...", which
    # contains *none* of the terms in "first three prime ministers of India in
    # order". The query words appear in the page's headings and chrome instead,
    # so keyword scoring reliably picked the chrome. No weighting scheme fixes
    # that; narrowing what can be selected does.
    # Ranked, because these nest and the outer ones are too generous: MediaWiki's
    # `id="content"` wrapper still contains the page title bar and the
    # 48-language selector, while `id="mw-content-text"` inside it is the article
    # proper. A later, higher-ranked container re-anchors the region.
    _MAIN_TAGS = {"main": 1, "article": 1}
    _MAIN_IDS = {
        "mw-content-text": 2,
        "bodycontent": 2,
        "content": 1,
        "main": 1,
        "main-content": 1,
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0
        # Depth of open <td>/<th>. Block tags nested inside a cell must not
        # break the line: Wikipedia wraps cell contents in <div>/<p>, so
        # honouring those splits every table row back into the one-word
        # fragments this class exists to avoid producing.
        self._cell_depth = 0
        # Slice of `_parts` covered by the main-content element, if the page has
        # one. Recorded rather than filtered so a page without one still yields
        # the whole document.
        self._main_depth = 0
        self._main_rank = 0
        self._main_start: int | None = None
        self._main_end: int | None = None
        self.title: str | None = None
        self._in_title = False

    @classmethod
    def _is_boilerplate(cls, classes: list[str]) -> bool:
        """Match whole class tokens, never substrings.

        Substring matching looked equivalent and silently emptied every page:
        MediaWiki puts `vector-toc-available` on <body>, which contains "toc",
        so the entire document was dropped as boilerplate and the tool returned
        `empty_page` for everything.
        """
        return any(
            token == name or token.startswith(f"{name}-")
            for token in classes
            for name in cls._BOILERPLATE_CLASSES
        )

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "title":
            # Checked before the skip logic: <title> lives inside <head>, and is
            # the one thing in there worth keeping.
            self._in_title = True
            return
        if self._skip_depth:
            # Inside a dropped subtree: just track nesting until it closes.
            if tag not in self._VOID:
                self._skip_depth += 1
            return

        classes = next((v or "" for k, v in attrs if k == "class"), "").lower().split()
        if tag in self._SKIP or self._is_boilerplate(classes):
            if tag not in self._VOID:
                self._skip_depth = 1
            return

        # Track the main-content subtree, re-anchoring onto a more specific
        # container if one opens inside the current one.
        element_id = next((v or "" for k, v in attrs if k == "id"), "").lower()
        role = next((v or "" for k, v in attrs if k == "role"), "").lower()
        rank = max(
            self._MAIN_TAGS.get(tag, 0),
            self._MAIN_IDS.get(element_id, 0),
            1 if role == "main" else 0,
        )
        if rank > self._main_rank and (self._main_depth or self._main_end is None):
            self._main_rank = rank
            self._main_depth = 1
            self._main_start = len(self._parts)
            self._main_end = None
        elif self._main_depth:
            self._main_depth += 1

        if tag in self._CELL:
            self._cell_depth += 1
            self._parts.append(" | ")
        elif tag == "tr":
            self._parts.append("\n")
        elif tag in self._BLOCK and not self._cell_depth:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self._in_title = False
            return
        if self._skip_depth:
            if tag not in self._VOID:
                self._skip_depth -= 1
            return

        if self._main_depth:
            self._main_depth -= 1
            if self._main_depth == 0:
                self._main_end = len(self._parts)

        if tag in self._CELL and self._cell_depth:
            self._cell_depth -= 1
        elif tag == "tr":
            self._parts.append("\n")
        elif tag in self._BLOCK and not self._cell_depth:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._in_title and self.title is None and data.strip():
            self.title = data.strip()
        if not self._skip_depth and data.strip():
            self._parts.append(data)

    def text(self) -> str:
        parts = self._parts
        if self._main_start is not None:
            main = parts[self._main_start:self._main_end or len(parts)]
            # Guard against a page whose "main" element is a decorative wrapper
            # holding almost nothing; falling back beats returning an empty page.
            if len("".join(main).strip()) > 200:
                parts = main
        joined = "".join(parts)
        joined = re.sub(r"[ \t\r\f\v]+", " ", joined)
        joined = re.sub(r" ?\n ?", "\n", joined)
        joined = re.sub(r"\n{2,}", "\n", joined)
        # Tidy the cell separators left by empty cells and row edges.
        joined = re.sub(r"(?:\| ){2,}", "| ", joined)
        joined = re.sub(r"^\s*\|\s*|\s*\|\s*$", "", joined, flags=re.MULTILINE)
        return joined.strip()


# How much of the budget the lead gets when a query also selects a passage.
# The lead is not a consolation prize: on a reference page it is the summary,
# and it was measured carrying the answer ("Nehru was succeeded by Lal Bahadur
# Shastri") while every keyword-selected window on the same page missed it —
# because the rows that answer the question contain none of the query's words.
# Keyword relevance cannot find a passage that doesn't share vocabulary with the
# query, so the lead is included unconditionally rather than bet against.
_LEAD_FRACTION = 0.4


def _relevant_window(text: str, query: str | None, max_chars: int) -> tuple[str, bool]:
    """Return the passage(s) of `text` worth showing, and whether anything was cut.

    Without a query this is the head of the document. With one it is the lead
    plus the best-matching passage from further down, joined by an elision
    marker — see `_LEAD_FRACTION` for why both, rather than the match alone.
    """
    if len(text) <= max_chars:
        return text, False

    terms = {t for t in re.findall(r"\w+", (query or "").lower()) if len(t) > 2}
    if not terms:
        return text[:max_chars], True

    lines = text.split("\n")
    line_words = [set(re.findall(r"\w+", line.lower())) for line in lines]

    # Weight each query term by how *rare* it is on this page (an IDF), rather
    # than counting matches equally. Measured on the motivating page: counting
    # equally sent the window to the navigation sidebar and "See also" list,
    # where "india", "prime" and "minister" occur in nearly every line, and
    # returned 6k characters of link soup. The distinguishing term is "nehru" —
    # rare on the page, and only on the rows that actually answer the question.
    line_count = len(lines) or 1
    # Smoothed so the weight is always positive: a term on every line still
    # counts for a little (as a tiebreaker), and a zero total keeps its meaning
    # of "nothing matched at all" for the fallback below.
    weights = {
        term: math.log(1 + line_count / (1 + sum(term in words for words in line_words)))
        for term in terms
    }

    # Score each line by its matched terms' weights, then slide a max_chars-wide
    # window over the lines and keep the best-scoring one.
    scores = [
        sum(weights[term] for term in terms & words) for words in line_words
    ]
    lengths = [len(line) + 1 for line in lines]

    # Reserve the lead, then select the matching passage from what's left.
    #
    # Whole lines only. Cutting the lead by character count instead was tried,
    # to stop a lead paragraph longer than the whole lead budget (1548 chars on
    # the motivating page) from being skipped entirely — but measured worse
    # end-to-end: the half-paragraph ate budget that the matched passage needed,
    # and the page's three answer names went from 3-of-3 present to 1-of-3.
    lead_budget = int(max_chars * _LEAD_FRACTION)
    lead_end, used = 0, 0
    while lead_end < len(lines) and used + lengths[lead_end] <= lead_budget:
        used += lengths[lead_end]
        lead_end += 1
    window_budget = max_chars - used

    # Prefix sums of the score, and of score weighted by line index, so any
    # window's total and its centre of mass are both O(1) to evaluate below.
    total = [0] * (len(lines) + 1)
    weighted = [0] * (len(lines) + 1)
    for i, score in enumerate(scores):
        total[i + 1] = total[i] + score
        weighted[i + 1] = weighted[i] + score * i

    candidates: list[tuple[int, int, int]] = []  # (score, start, end)
    end, width = 0, 0
    for start in range(len(lines)):
        while end < len(lines) and width + lengths[end] <= window_budget:
            width += lengths[end]
            end += 1
        candidates.append((total[end] - total[start], start, end))
        if end == start:  # single line longer than the budget; step past it
            end += 1
        else:
            width -= lengths[start]

    best_score = max(score for score, _, _ in candidates)
    if best_score <= 0:
        return text[:max_chars], True

    # Among equally-scoring windows, take the one that best *centres* its
    # matches. Without this, ties break toward the earliest window, which puts
    # the match on the last line and drops everything after it — fatal on the
    # kind of page this tool exists for, where matching "Nehru" in a table of
    # prime ministers is only useful if the rows below it come too.
    def _off_centre(candidate: tuple[int, int, int]) -> float:
        score, start, end = candidate
        centre_of_mass = (weighted[end] - weighted[start]) / score
        return abs(centre_of_mass - (start + end - 1) / 2)

    _, best_start, best_end = min(
        (c for c in candidates if c[0] == best_score), key=_off_centre
    )

    # Slice by the windows' own line bounds, never by a second character cut: a
    # trim to max_chars would chop the passage the window was selected for.
    if best_start <= lead_end:
        # The match is in or adjacent to the lead — return one contiguous run
        # rather than a lead and a passage separated by nothing.
        return "\n".join(lines[:max(best_end, lead_end)]).strip(), True

    lead = "\n".join(lines[:lead_end]).strip()
    passage = "\n".join(lines[best_start:best_end]).strip()
    return f"{lead}\n[…]\n{passage}", True


class FetchPageTool(Tool):
    """Downloads one URL and returns its readable text (SPEC.md 5.4)."""

    name = "fetch_page"
    schema = FETCH_PAGE_SCHEMA

    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        url = args["url"]
        query = args.get("query")
        # 2500 rather than something roomier because the budget here is CPU
        # prefill, not context size: a 6000-char observation (~1500 tokens) on
        # top of the running transcript pushed the next local call past its 120s
        # timeout on the target hardware and failed the task outright (SPEC.md
        # 3.1, 9). The relevance window is what makes the smaller budget viable.
        max_chars = args.get("max_chars", 4000)

        try:
            response = await self._get_following_redirects(url)
        except UnsafeURLError as exc:
            # Not retryable and not a dispatch failure — the model picked a URL
            # it may not pick again, so hand it back as a normal observation.
            return {"error": "unsafe_url", "detail": str(exc)}
        except httpx.TimeoutException as exc:
            raise ToolDispatchError(f"fetch of {url} timed out: {exc}") from exc
        except httpx.NetworkError as exc:
            raise ToolDispatchError(f"{url} unreachable: {exc}") from exc

        if response.status_code >= 500:
            raise ToolDispatchError(f"{url} returned {response.status_code}")
        if response.status_code != 200:
            return {"error": "fetch_failed", "detail": f"{url} returned {response.status_code}"}

        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type and not any(content_type.startswith(t) for t in _READABLE_TYPES):
            return {"error": "unsupported_content_type", "detail": f"{url} is {content_type}, not readable text"}

        body = response.text
        if content_type.startswith("text/plain") or content_type.startswith("application/json"):
            title, text = None, body.strip()
        else:
            parser = _TextExtractor()
            parser.feed(body)
            title, text = parser.title, parser.text()

        if not text:
            return {"error": "empty_page", "detail": f"{url} had no extractable text"}

        window, truncated = _relevant_window(text, query, max_chars)
        return {
            "url": str(response.url),
            "title": title,
            "text": window,
            "truncated": truncated,
            "total_chars": len(text),
        }

    async def _get_following_redirects(self, url: str) -> httpx.Response:
        """Follow redirects manually so every hop gets the address check."""
        async with httpx.AsyncClient(timeout=15.0, follow_redirects=False) as client:
            for _ in range(_MAX_REDIRECTS + 1):
                _assert_public_http_url(url)
                async with client.stream("GET", url, headers={"User-Agent": _UA}) as response:
                    if response.is_redirect and (location := response.headers.get("location")):
                        url = str(httpx.URL(url).join(location))
                        continue
                    chunks, total = [], 0
                    async for chunk in response.aiter_bytes():
                        total += len(chunk)
                        if total > _MAX_BODY_BYTES:
                            break
                        chunks.append(chunk)
                    response._content = b"".join(chunks)
                    return response
        raise UnsafeURLError(f"too many redirects (>{_MAX_REDIRECTS})")

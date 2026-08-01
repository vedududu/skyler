from __future__ import annotations

from typing import Any

import httpx

from app.config import get_settings
from app.tools.base import Tool, ToolDispatchError
from app.tools.schemas import WEB_SEARCH_SCHEMA


class WebSearchTool(Tool):
    """Backed by a self-hosted SearXNG instance (SPEC.md 5.1) — no account,
    API key, or card required, unlike the originally planned Brave Search API.
    """

    name = "web_search"
    schema = WEB_SEARCH_SCHEMA

    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        base_url = get_settings().searxng_base_url
        query = args["query"]
        max_results = args.get("max_results", 5)

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    f"{base_url}/search",
                    params={"q": query, "format": "json"},
                    headers={"Accept": "application/json"},
                )
        except httpx.TimeoutException as exc:
            raise ToolDispatchError(f"SearXNG request timed out: {exc}") from exc
        except httpx.NetworkError as exc:
            raise ToolDispatchError(f"SearXNG unreachable: {exc}") from exc

        if response.status_code >= 500:
            raise ToolDispatchError(f"SearXNG server error ({response.status_code})")
        if response.status_code != 200:
            # A 4xx here means misconfiguration (e.g. JSON format not enabled in
            # searxng/settings.yml) — not transient, don't retry.
            return {"error": "web_search_unavailable", "detail": f"SearXNG returned {response.status_code}"}

        data = response.json()
        results = [
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "snippet": item.get("content"),
                "published_date": item.get("publishedDate"),
            }
            for item in data.get("results", [])[:max_results]
        ]
        return {"results": results}

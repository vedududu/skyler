from __future__ import annotations

from typing import Any

import httpx

from app.config import get_secrets
from app.tools.base import Tool, ToolDispatchError
from app.tools.schemas import WEB_SEARCH_SCHEMA

BRAVE_SEARCH_URL = "https://api.search.brave.com/res/v1/web/search"


class WebSearchTool(Tool):
    name = "web_search"
    schema = WEB_SEARCH_SCHEMA

    async def _run(self, args: dict[str, Any]) -> dict[str, Any]:
        api_key = get_secrets().brave_search_api_key
        if not api_key:
            # Not a transient failure — misconfiguration. Surface directly, don't retry.
            return {"error": "web_search_unavailable", "detail": "Brave Search API key not configured"}

        query = args["query"]
        max_results = args.get("max_results", 5)

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                response = await client.get(
                    BRAVE_SEARCH_URL,
                    params={"q": query, "count": max_results},
                    headers={"Accept": "application/json", "X-Subscription-Token": api_key},
                )
        except httpx.TimeoutException as exc:
            raise ToolDispatchError(f"Brave Search request timed out: {exc}") from exc
        except httpx.NetworkError as exc:
            raise ToolDispatchError(f"Brave Search network error: {exc}") from exc

        if response.status_code == 429:
            raise ToolDispatchError("Brave Search rate limited (429)")
        if response.status_code >= 500:
            raise ToolDispatchError(f"Brave Search server error ({response.status_code})")
        if response.status_code != 200:
            # 4xx other than 429 (e.g. bad key) is not transient — don't retry.
            return {
                "error": "web_search_unavailable",
                "detail": f"Brave Search returned {response.status_code}",
            }

        data = response.json()
        results = [
            {
                "title": item.get("title"),
                "url": item.get("url"),
                "snippet": item.get("description"),
                "published_date": item.get("age"),
            }
            for item in data.get("web", {}).get("results", [])[:max_results]
        ]
        return {"results": results}

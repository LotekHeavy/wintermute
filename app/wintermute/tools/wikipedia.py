"""Wikipedia search and summary tool via official Wikimedia REST API."""

from __future__ import annotations

from typing import Any
from urllib.parse import quote

import httpx

_ALLOWED_LANGS = {"de", "en", "fr", "it"}
_USER_AGENT = "Wintermute/1.0 (+https://wintermute.heavy.ch)"


async def query_wikipedia(
    query: str,
    lang: str = "de",
    limit: int = 3,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Search Wikipedia and fetch the summary of the top matching article."""
    clean_query = query.strip()
    if not clean_query:
        return {"ok": False, "error": "Provide a non-empty search query."}

    resolved_lang = lang.strip().lower()
    if resolved_lang not in _ALLOWED_LANGS:
        resolved_lang = "de"

    headers = {"User-Agent": _USER_AGENT, "Accept": "application/json"}
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0, headers=headers)

    try:
        search_resp = await client.get(
            f"https://{resolved_lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": clean_query,
                "srlimit": max(1, min(5, int(limit))),
                "format": "json",
                "utf8": 1,
            },
            headers=headers,
        )
        search_resp.raise_for_status()
        search_data = search_resp.json()
        hits = ((search_data.get("query") or {}).get("search")) or []
        if not hits:
            return {
                "ok": True,
                "lang": resolved_lang,
                "query": clean_query,
                "found": False,
                "other_matches": [],
            }

        top_title = str(hits[0].get("title") or "")
        encoded_title = quote(top_title.replace(" ", "_"), safe="")
        summary_resp = await client.get(
            f"https://{resolved_lang}.wikipedia.org/api/rest_v1/page/summary/{encoded_title}",
            headers=headers,
        )
        summary_resp.raise_for_status()
        summary = summary_resp.json()

        page_url = (
            ((summary.get("content_urls") or {}).get("desktop") or {}).get("page")
            or f"https://{resolved_lang}.wikipedia.org/wiki/{encoded_title}"
        )
        extract = str(summary.get("extract") or "").strip()[:1800]

        return {
            "ok": True,
            "lang": resolved_lang,
            "query": clean_query,
            "found": True,
            "title": str(summary.get("title") or top_title),
            "description": str(summary.get("description") or ""),
            "extract": extract,
            "url": page_url,
            "other_matches": [str(h.get("title") or "") for h in hits[1:] if h.get("title")],
        }
    finally:
        if owns_client:
            await client.aclose()

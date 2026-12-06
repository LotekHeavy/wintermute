"""Swiss Federal Administration press releases tool (News Service Bund / newsd.admin.ch)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

_API_URL = "https://www.newsd.admin.ch/v1/search"
_ALLOWED_LANGS = {"de", "fr", "it", "en"}
_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36",
    "Accept": "application/json",
}


def _to_iso_bound(date_str: str, end_of_day: bool = False) -> str:
    clean = date_str.strip()
    if "T" in clean:
        return clean
    suffix = "T23:59:59Z" if end_of_day else "T00:00:00Z"
    return f"{clean[:10]}{suffix}"


async def query_swiss_gov_news(
    query: str | None = None,
    days_back: int = 30,
    start_date: str | None = None,
    end_date: str | None = None,
    lang: str = "de",
    limit: int = 6,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Search official press releases of the Swiss Federal Administration (Bundesrat / Bund)."""
    resolved_lang = lang.strip().lower()
    if resolved_lang not in _ALLOWED_LANGS:
        resolved_lang = "de"

    now_utc = datetime.now(timezone.utc)
    clamped_days = max(1, min(365, int(days_back)))
    resolved_end = (
        _to_iso_bound(end_date, end_of_day=True)
        if end_date and end_date.strip()
        else now_utc.strftime("%Y-%m-%dT23:59:59Z")
    )
    resolved_start = (
        _to_iso_bound(start_date, end_of_day=False)
        if start_date and start_date.strip()
        else (now_utc - timedelta(days=clamped_days)).strftime("%Y-%m-%dT00:00:00Z")
    )

    clamped_limit = max(1, min(15, int(limit)))
    params: dict[str, Any] = {
        "languages": resolved_lang,
        "limit": clamped_limit,
        "offset": 0,
        "newsCategoryIDs": "medienmitteilung",
        "start_date": resolved_start,
        "end_date": resolved_end,
    }
    if query and query.strip():
        params["query"] = query.strip()

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0, headers=_HEADERS)

    try:
        resp = await client.get(_API_URL, params=params, headers=_HEADERS)
        resp.raise_for_status()
        raw = resp.json()
    finally:
        if owns_client:
            await client.aclose()

    items_out: list[dict[str, Any]] = []
    for item in raw.get("items") or []:
        meta = (item.get("content") or {}).get("metadata") or {}
        title = str(item.get("title") or meta.get("title") or meta.get("metaTitle") or "").strip()
        desc = str(
            item.get("description")
            or meta.get("description")
            or meta.get("metaDescription")
            or ""
        ).strip()
        if len(desc) > 350:
            desc = desc[:347].rstrip() + "..."

        pub_date = str(item.get("publishDate") or meta.get("announcementDate") or "")[:10]
        slug = str(meta.get("slug") or "").strip().lstrip("/")
        url = f"https://www.news.admin.ch/{resolved_lang}/newnsb/{slug}" if slug else ""

        publishers: list[str] = []
        for pub in item.get("publishers") or []:
            if isinstance(pub, dict):
                pub_name = str(pub.get("name") or pub.get("shortName") or "").strip()
                if pub_name:
                    publishers.append(pub_name)
            elif isinstance(pub, str) and pub.strip():
                publishers.append(pub.strip())

        items_out.append(
            {
                "id": str(item.get("id") or ""),
                "date": pub_date,
                "title": title,
                "description": desc,
                "publishers": publishers,
                "location": str(item.get("location") or meta.get("newsLocation") or ""),
                "url": url,
            }
        )

    return {
        "ok": True,
        "query": query or "",
        "lang": resolved_lang,
        "start_date": resolved_start[:10],
        "end_date": resolved_end[:10],
        "items": items_out,
    }

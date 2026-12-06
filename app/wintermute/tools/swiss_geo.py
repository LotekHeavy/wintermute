"""Swiss geodata & map lookup tool via api3.geo.admin.ch (swisstopo)."""

from __future__ import annotations

import re
from typing import Any

import httpx

_API_BASE = "https://api3.geo.admin.ch/rest/services/api"
_TAG_RE = re.compile(r"<[^>]+>")


def _strip_html(raw: str | None) -> str:
    if not raw:
        return ""
    return _TAG_RE.sub("", str(raw)).strip()


async def get_swiss_height(
    easting: float,
    northing: float,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query exact elevation (m ü. M.) for Swiss LV95 coordinates."""
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)
    try:
        resp = await client.get(
            f"{_API_BASE}/height",
            params={"easting": easting, "northing": northing},
        )
        resp.raise_for_status()
        data = resp.json()
    finally:
        if owns_client:
            await client.aclose()

    height_val = data.get("height")
    try:
        elevation = round(float(height_val), 1) if height_val is not None else None
    except (TypeError, ValueError):
        elevation = None

    return {
        "ok": True,
        "easting": easting,
        "northing": northing,
        "elevation_m": elevation,
        "map_url": f"https://map.geo.admin.ch/#/map?center={easting},{northing}&z=8&crosshair=marker",
    }


async def search_swiss_geo(
    query: str,
    limit: int = 5,
    include_height: bool = True,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Search Swiss places, addresses, mountains, and lakes via geo.admin.ch."""
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)
    try:
        resp = await client.get(
            f"{_API_BASE}/SearchServer",
            params={
                "searchText": query.strip(),
                "type": "locations",
                "sr": 2056,
                "limit": max(1, min(10, int(limit))),
            },
        )
        resp.raise_for_status()
        raw = resp.json()

        results_out: list[dict[str, Any]] = []
        for item in raw.get("results") or []:
            attrs = item.get("attrs") or {}
            # In geo.admin.ch LV95 SearchServer, y is easting (~2.6e6) and x is northing (~1.2e6)
            easting = attrs.get("y")
            northing = attrs.get("x")
            entry: dict[str, Any] = {
                "label": _strip_html(attrs.get("label")),
                "detail": str(attrs.get("detail") or ""),
                "origin": str(attrs.get("origin") or ""),
                "lat": attrs.get("lat"),
                "lon": attrs.get("lon"),
                "easting": easting,
                "northing": northing,
            }
            if easting is not None and northing is not None:
                entry["map_url"] = (
                    f"https://map.geo.admin.ch/#/map?center={easting},{northing}&z=8&crosshair=marker"
                )
            results_out.append(entry)

        if (
            include_height
            and results_out
            and results_out[0].get("easting") is not None
            and results_out[0].get("northing") is not None
        ):
            try:
                h_res = await get_swiss_height(
                    float(results_out[0]["easting"]),
                    float(results_out[0]["northing"]),
                    client=client,
                )
                if h_res.get("elevation_m") is not None:
                    results_out[0]["elevation_m"] = h_res["elevation_m"]
            except Exception:
                pass
    finally:
        if owns_client:
            await client.aclose()

    return {
        "ok": True,
        "query": query,
        "results": results_out,
    }


async def query_swiss_geo(
    query: str | None = None,
    easting: float | None = None,
    northing: float | None = None,
    limit: int = 5,
    include_height: bool = True,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Dispatch Swiss geo query to SearchServer or LV95 height lookup."""
    if query and query.strip():
        return await search_swiss_geo(
            query=query,
            limit=limit,
            include_height=include_height,
            client=client,
        )
    if easting is not None and northing is not None:
        return await get_swiss_height(
            easting=float(easting), northing=float(northing), client=client
        )
    return {
        "ok": False,
        "error": "Provide 'query' (address, place, mountain) or 'easting' + 'northing' (LV95).",
    }

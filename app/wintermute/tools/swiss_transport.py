"""Swiss public transport (SBB / ZVV / ÖV) client via transport.opendata.ch."""

from __future__ import annotations

from typing import Any

import httpx

_API_BASE = "https://transport.opendata.ch/v1"


def _fmt_time(iso_str: str | None) -> str:
    if not iso_str:
        return ""
    # e.g. '2026-12-06T08:04:00+0100' -> '08:04'
    if "T" in iso_str and len(iso_str) >= 16:
        return iso_str.split("T", 1)[1][:5]
    return iso_str


async def fetch_connections(
    from_station: str,
    to_station: str,
    via: str | None = None,
    date: str | None = None,
    time: str | None = None,
    is_arrival_time: bool = False,
    limit: int = 4,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query public transport connections between two Swiss locations."""
    params: dict[str, Any] = {
        "from": from_station.strip(),
        "to": to_station.strip(),
        "limit": max(1, min(6, int(limit))),
    }
    if via and via.strip():
        params["via[]"] = via.strip()
    if date and date.strip():
        params["date"] = date.strip()
    if time and time.strip():
        params["time"] = time.strip()
    if is_arrival_time:
        params["isArrivalTime"] = 1

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)
    try:
        resp = await client.get(f"{_API_BASE}/connections", params=params)
        resp.raise_for_status()
        raw = resp.json()
    finally:
        if owns_client:
            await client.aclose()

    connections_out: list[dict[str, Any]] = []
    for conn in raw.get("connections") or []:
        dep = conn.get("from") or {}
        arr = conn.get("to") or {}
        sections_out: list[dict[str, Any]] = []
        for sec in conn.get("sections") or []:
            journey = sec.get("journey")
            s_dep = sec.get("departure") or {}
            s_arr = sec.get("arrival") or {}
            if journey:
                line = f"{journey.get('category', '')}{journey.get('number', '')}".strip()
                sections_out.append(
                    {
                        "line": line or str(journey.get("name", "")),
                        "to": journey.get("to", ""),
                        "from": (s_dep.get("station") or {}).get("name", ""),
                        "departure": _fmt_time(s_dep.get("departure")),
                        "platform": s_dep.get("platform") or "",
                        "arrival_station": (s_arr.get("station") or {}).get("name", ""),
                        "arrival": _fmt_time(s_arr.get("arrival")),
                    }
                )
            elif sec.get("walk"):
                dur = (sec.get("walk") or {}).get("duration")
                sections_out.append({"walk_seconds": dur})

        connections_out.append(
            {
                "from": (dep.get("station") or {}).get("name", from_station),
                "to": (arr.get("station") or {}).get("name", to_station),
                "departure": _fmt_time(dep.get("departure")),
                "arrival": _fmt_time(arr.get("arrival")),
                "duration": conn.get("duration", ""),
                "transfers": conn.get("transfers", 0),
                "platform": dep.get("platform") or "",
                "delay_minutes": dep.get("delay") or 0,
                "products": conn.get("products") or [],
                "sections": sections_out,
            }
        )

    return {
        "ok": True,
        "query": {"from": from_station, "to": to_station},
        "connections": connections_out,
    }


async def fetch_stationboard(
    station: str,
    limit: int = 8,
    datetime_str: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query live departure board for a Swiss train/tram/bus station."""
    params: dict[str, Any] = {
        "station": station.strip(),
        "limit": max(1, min(15, int(limit))),
    }
    if datetime_str and datetime_str.strip():
        params["datetime"] = datetime_str.strip()

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)
    try:
        resp = await client.get(f"{_API_BASE}/stationboard", params=params)
        resp.raise_for_status()
        raw = resp.json()
    finally:
        if owns_client:
            await client.aclose()

    station_obj = raw.get("station") or {}
    departures_out: list[dict[str, Any]] = []
    for item in raw.get("stationboard") or []:
        stop = item.get("stop") or {}
        line = f"{item.get('category', '')}{item.get('number', '')}".strip()
        departures_out.append(
            {
                "line": line or str(item.get("name", "")),
                "to": item.get("to", ""),
                "departure": _fmt_time(stop.get("departure")),
                "platform": stop.get("platform") or "",
                "delay_minutes": stop.get("delay") or 0,
                "operator": item.get("operator") or "",
            }
        )

    return {
        "ok": True,
        "station": station_obj.get("name", station),
        "departures": departures_out,
    }


async def query_swiss_transport(
    from_station: str | None = None,
    to_station: str | None = None,
    station: str | None = None,
    via: str | None = None,
    date: str | None = None,
    time: str | None = None,
    is_arrival_time: bool = False,
    limit: int | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Dispatch Swiss ÖV query to connections or stationboard."""
    if from_station and to_station:
        return await fetch_connections(
            from_station=from_station,
            to_station=to_station,
            via=via,
            date=date,
            time=time,
            is_arrival_time=is_arrival_time,
            limit=limit or 4,
            client=client,
        )
    if station:
        dt = f"{date} {time}".strip() if (date or time) else None
        return await fetch_stationboard(
            station=station,
            limit=limit or 8,
            datetime_str=dt,
            client=client,
        )
    return {
        "ok": False,
        "error": "Provide either 'from_station' + 'to_station' for connections, or 'station' for departures.",
    }

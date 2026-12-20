"""User location model, cached reverse geocoding, and runtime prompt formatting."""

from __future__ import annotations

import time
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

LocationSource = Literal["browser_gps", "ip_geoip", "manual", "prompt_fallback"]

_REVERSE_GEOCODE_TTL_SECONDS = 3600.0
_REVERSE_GEOCODE_MAX_ENTRIES = 512
_REVERSE_GEOCODE_CACHE: dict[tuple[float, float], tuple[float, dict[str, str | None]]] = {}


class UserLocation(BaseModel):
    """Normalized user location from browser GPS, MaxMind GeoIP, or manual override."""

    source: LocationSource
    label: str | None = None
    city: str | None = None
    region: str | None = None
    country: str | None = None
    country_code: str | None = None
    postal_code: str | None = None
    latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    longitude: float | None = Field(default=None, ge=-180.0, le=180.0)
    accuracy_m: float | None = Field(default=None, ge=0.0)
    timezone: str | None = None

    def display_name(self) -> str:
        """Return a concise human-readable location label."""
        if self.label and self.label.strip():
            return self.label.strip()
        parts: list[str] = []
        if self.postal_code and self.city:
            parts.append(f"{self.postal_code} {self.city}")
        elif self.city:
            parts.append(self.city)
        if self.region and self.region != self.city:
            parts.append(self.region)
        if self.country:
            parts.append(self.country)
        elif self.country_code:
            parts.append(self.country_code.upper())
        if parts:
            return ", ".join(parts)
        if self.latitude is not None and self.longitude is not None:
            return f"{self.latitude:.4f}, {self.longitude:.4f}"
        return "Unknown"


def clear_reverse_geocode_cache() -> None:
    """Clear the in-memory reverse geocoding cache (useful in tests)."""
    _REVERSE_GEOCODE_CACHE.clear()


def _extract_nominatim_fields(payload: dict[str, Any]) -> dict[str, str | None]:
    addr = payload.get("address")
    if not isinstance(addr, dict):
        return {}
    city = (
        addr.get("city")
        or addr.get("town")
        or addr.get("village")
        or addr.get("municipality")
        or addr.get("hamlet")
    )
    region = addr.get("state") or addr.get("county")
    postal_code = addr.get("postcode")
    country = addr.get("country")
    cc_raw = addr.get("country_code")
    country_code = str(cc_raw).upper() if cc_raw else None
    return {
        "city": str(city) if city else None,
        "region": str(region) if region else None,
        "postal_code": str(postal_code) if postal_code else None,
        "country": str(country) if country else None,
        "country_code": country_code,
    }


async def reverse_geocode(
    lat: float,
    lon: float,
    user_agent: str = "Wintermute/1.0 (+https://wintermute.heavy.ch)",
    client: httpx.AsyncClient | None = None,
) -> dict[str, str | None]:
    """Reverse-geocode coordinates via Nominatim with a 1-hour in-memory TTL cache."""
    cache_key = (round(lat, 3), round(lon, 3))
    now = time.monotonic()
    cached = _REVERSE_GEOCODE_CACHE.get(cache_key)
    if cached is not None:
        ts, value = cached
        if now - ts < _REVERSE_GEOCODE_TTL_SECONDS:
            return dict(value)
        _REVERSE_GEOCODE_CACHE.pop(cache_key, None)

    params = {
        "lat": f"{lat:.6f}",
        "lon": f"{lon:.6f}",
        "format": "jsonv2",
        "accept-language": "de",
        "zoom": "14",
    }
    headers = {"User-Agent": user_agent.strip() or "Wintermute/1.0"}

    try:
        if client is not None:
            resp = await client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params=params,
                headers=headers,
            )
        else:
            async with httpx.AsyncClient(timeout=4.0, follow_redirects=True) as own_client:
                resp = await own_client.get(
                    "https://nominatim.openstreetmap.org/reverse",
                    params=params,
                    headers=headers,
                )
        resp.raise_for_status()
        parsed = _extract_nominatim_fields(resp.json())
    except Exception:
        return {}

    if len(_REVERSE_GEOCODE_CACHE) >= _REVERSE_GEOCODE_MAX_ENTRIES:
        oldest_key = next(iter(_REVERSE_GEOCODE_CACHE))
        _REVERSE_GEOCODE_CACHE.pop(oldest_key, None)
    _REVERSE_GEOCODE_CACHE[cache_key] = (now, parsed)
    return dict(parsed)


async def enrich_user_location(
    location: UserLocation | None,
    user_agent: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> UserLocation | None:
    """Enrich coordinate-only locations (e.g. browser GPS) with city/region/country."""
    if location is None:
        return None
    if (
        location.latitude is not None
        and location.longitude is not None
        and not location.city
        and not location.label
    ):
        resolved = await reverse_geocode(
            location.latitude,
            location.longitude,
            user_agent=user_agent or "Wintermute/1.0 (+https://wintermute.heavy.ch)",
            client=client,
        )
        if resolved:
            return location.model_copy(
                update={
                    "city": resolved.get("city") or location.city,
                    "region": resolved.get("region") or location.region,
                    "postal_code": resolved.get("postal_code") or location.postal_code,
                    "country": resolved.get("country") or location.country,
                    "country_code": resolved.get("country_code") or location.country_code,
                }
            )
    return location


def format_location_context(location: UserLocation | None) -> str:
    """Format the runtime location directive for the LLM system prompt."""
    if location is None:
        return (
            "User location: not automatically detected (no live GPS or IP location). "
            "If a location is needed for tools, fall back to any location stated in "
            "[User Instructions] or system prompt, or ask the user."
        )

    source_labels: dict[LocationSource, str] = {
        "browser_gps": "live browser GPS",
        "ip_geoip": "IP geolocation",
        "manual": "user-specified",
        "prompt_fallback": "system prompt fallback",
    }
    src_desc = source_labels.get(location.source, location.source)
    details: list[str] = [location.display_name()]

    if location.latitude is not None and location.longitude is not None:
        coords = f"coords: {location.latitude:.4f}, {location.longitude:.4f}"
        if location.source == "browser_gps" and location.accuracy_m is not None:
            coords += f", ±{round(location.accuracy_m)}m"
        details.append(coords)

    if location.timezone:
        details.append(f"tz: {location.timezone}")

    summary = " | ".join(details)
    return (
        f"User location ({src_desc}): {summary}. "
        "Use this location for location-dependent tools (weather, transport, local search, etc.) "
        "unless the user explicitly names another place, and override any differing static fallback "
        "location in the system prompt."
    )

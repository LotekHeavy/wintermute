"""Tests for UserLocation, reverse geocoding, core prompt injection, and coordinate weather."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.location import (
    UserLocation,
    clear_reverse_geocode_cache,
    enrich_user_location,
    format_location_context,
    reverse_geocode,
)
from wintermute.tools import local_tools


def test_format_location_context_all_sources() -> None:
    gps = UserLocation(
        source="browser_gps",
        city="Bern",
        region="Bern",
        country="Switzerland",
        latitude=46.948,
        longitude=7.4474,
        accuracy_m=24.6,
    )
    gps_txt = format_location_context(gps)
    assert "live browser GPS" in gps_txt
    assert "Bern, Switzerland" in gps_txt
    assert "46.9480, 7.4474" in gps_txt
    assert "±25m" in gps_txt

    ip_loc = UserLocation(
        source="ip_geoip",
        city="Basel",
        country="Switzerland",
        country_code="CH",
        timezone="Europe/Zurich",
    )
    ip_txt = format_location_context(ip_loc)
    assert "IP geolocation" in ip_txt
    assert "Basel, Switzerland" in ip_txt
    assert "tz: Europe/Zurich" in ip_txt

    manual = UserLocation(source="manual", label="Genf")
    assert "user-specified" in format_location_context(manual)
    assert "Genf" in format_location_context(manual)

    fallback = format_location_context(None)
    assert "not automatically detected" in fallback
    assert "[User Instructions]" in fallback


@pytest.mark.asyncio
async def test_reverse_geocode_caches_and_handles_errors() -> None:
    clear_reverse_geocode_cache()
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(
            200,
            json={
                "address": {
                    "village": "Zumikon",
                    "state": "Zürich",
                    "postcode": "8126",
                    "country": "Schweiz",
                    "country_code": "ch",
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        first = await reverse_geocode(47.3312, 8.6234, client=client)
        second = await reverse_geocode(47.3314, 8.6231, client=client)  # same 3-decimal bucket

    assert calls == 1
    assert first["city"] == "Zumikon"
    assert first["postal_code"] == "8126"
    assert first["country_code"] == "CH"
    assert second == first

    # Network/HTTP failure must degrade gracefully to {}
    clear_reverse_geocode_cache()

    def _fail_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(503)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_fail_handler)) as fail_client:
        enriched = await enrich_user_location(
            UserLocation(source="browser_gps", latitude=47.33, longitude=8.62),
            client=fail_client,
        )
    assert enriched is not None
    assert enriched.city is None
    assert enriched.latitude == 47.33


@pytest.mark.asyncio
async def test_prepare_turn_uses_dynamic_location(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    loc = UserLocation(
        source="ip_geoip",
        city="Lugano",
        region="Ticino",
        country="Switzerland",
        country_code="CH",
        latitude=46.0037,
        longitude=8.9511,
    )
    prepared = await core.prepare_turn(
        messages=[{"role": "user", "content": "Wie ist das Wetter?"}],
        user_location=loc,
    )
    sys_msg = prepared.messages[0]["content"]
    assert "Lugano, Ticino, Switzerland" in sys_msg
    assert "Default location: Zumikon" not in sys_msg


@pytest.mark.asyncio
async def test_fetch_weather_with_direct_coordinates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "current": {
                    "temperature_2m": 18.5,
                    "apparent_temperature": 18.0,
                    "wind_speed_10m": 9.2,
                    "weather_code": 1,
                },
                "daily": {
                    "time": ["2026-12-20"],
                    "temperature_2m_max": [19.0],
                    "temperature_2m_min": [10.0],
                    "weather_code": [1],
                },
            },
        )

    real_async_client = httpx.AsyncClient

    def _mock_client(*_args, **_kwargs) -> httpx.AsyncClient:
        return real_async_client(transport=httpx.MockTransport(_handler))

    monkeypatch.setattr(local_tools.httpx, "AsyncClient", _mock_client)

    res = await local_tools.fetch_weather(
        location="Bern", latitude=46.948, longitude=7.4474
    )
    assert res["ok"] is True
    assert res["location"] == "Bern"
    assert res["temperature_c"] == 18.5
    assert len(seen_urls) == 1
    assert "api.open-meteo.com/v1/forecast" in seen_urls[0]

    err = await local_tools.fetch_weather()
    assert err["ok"] is False

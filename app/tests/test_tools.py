"""Unit tests for local autonomous tools, security guards, and agent loop."""

from __future__ import annotations

from pathlib import Path

import pytest

import httpx
from wintermute.client import ChatChunk, StreamStats
from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.tools.local_tools import (
    ToolRegistry,
    fetch_weather,
    get_system_metrics,
    python_calc,
)
from wintermute.tools.rss import RSSFeedManager, parse_feed_xml
from wintermute.tools.web_search import FetchedPage, _validate_http_url
from wintermute.tools.youtube import (
    extract_youtube_video_id,
    fetch_youtube_content,
    is_youtube_url,
)


def test_python_calc_safe_and_blocks_unsafe() -> None:
    assert python_calc("123 * 456") == "56088"
    assert float(python_calc("sqrt(144) + round(3.6)")) == 16.0

    with pytest.raises(ValueError):
        python_calc("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        python_calc("2 ** 5000")


def test_get_system_metrics_returns_cpu_and_ram() -> None:
    metrics = get_system_metrics()
    assert metrics["cpu_threads"] >= 1
    assert "total_gb" in metrics["ram"]


@pytest.mark.asyncio
async def test_run_agent_turn_executes_tool_call_and_synthesizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    calls = 0
    statuses: list[str] = []
    deltas: list[str] = []

    async def _fake_stream_chat(messages, decision, tools=None, **kwargs):
        nonlocal calls
        calls += 1
        stats = StreamStats(ttft_ms=15.0, total_ms=30.0, completion_tokens=15, tokens_per_second=100.0)
        if calls == 1:
            yield ChatChunk(
                finish_reason="tool_calls",
                stats=stats,
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "python_calc",
                            "arguments": '{"expression": "21 * 2"}',
                        },
                    }
                ],
            )
            return
        yield ChatChunk(content="Das Ergebnis ")
        yield ChatChunk(content="ist 42.")
        yield ChatChunk(finish_reason="stop", stats=stats)

    monkeypatch.setattr(core.llm, "stream_chat", _fake_stream_chat)

    res = await core.run_agent_turn(
        messages=[{"role": "user", "content": "Berechne 21 * 2"}],
        enable_tools=True,
        on_status=statuses.append,
        on_content_delta=deltas.append,
    )
    assert calls == 2
    assert len(res.tool_events) == 1
    assert res.tool_events[0].name == "python_calc"
    assert res.content == "Das Ergebnis ist 42."
    assert deltas == ["Das Ergebnis ", "ist 42."]
    assert any("python_calc" in s for s in statuses)
    assert any("STREAMING OUTPUT" in s for s in statuses)


def test_validate_http_url_adds_https_and_blocks_file_scheme() -> None:
    assert _validate_http_url("mymilkyway.ch") == "https://mymilkyway.ch"
    assert _validate_http_url("https://example.com/a") == "https://example.com/a"
    with pytest.raises(ValueError):
        _validate_http_url("file:///etc/passwd")


@pytest.mark.asyncio
async def test_store_web_use_browser_calls_playwright_fetcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    async def _fake_browser_fetch(url, **kwargs):
        return FetchedPage(
            url="https://mymilkyway.ch/",
            title="MyMilkyWay SPA",
            text="Astrophotography gallery loaded via JS.",
        )

    monkeypatch.setattr(
        "wintermute.rag.web_ingest.fetch_url_with_browser", _fake_browser_fetch
    )
    monkeypatch.setattr(
        core.embedder,
        "embed_texts",
        lambda texts, use_gpu=False: [[0.01] * 384 for _ in texts],
    )

    res = await core.store_web("mymilkyway.ch", use_browser=True)
    assert res.title == "MyMilkyWay SPA"
    assert res.chunks_added >= 1
    assert Path(res.archive_path).is_file()


def test_youtube_url_and_video_id_extraction() -> None:
    playlist_url = "https://www.youtube.com/watch?v=-z0TfOjTAeU&list=RDkMwst12OSfA&index=14"
    assert is_youtube_url(playlist_url) is True
    assert extract_youtube_video_id(playlist_url) == "-z0TfOjTAeU"
    assert extract_youtube_video_id("https://youtu.be/-z0TfOjTAeU") == "-z0TfOjTAeU"
    assert extract_youtube_video_id("https://www.youtube.com/shorts/abc12345678") == "abc12345678"
    assert is_youtube_url("https://example.com/watch?v=123") is False
    assert extract_youtube_video_id("https://example.com/watch?v=123") is None


@pytest.mark.asyncio
async def test_fetch_youtube_content_with_transcript_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _fake_oembed(canonical_url: str, timeout: float):
        return ("Test Video Title", "Test Channel")

    monkeypatch.setattr("wintermute.tools.youtube._fetch_oembed_metadata", _fake_oembed)
    monkeypatch.setattr(
        "wintermute.tools.youtube._fetch_transcript_sync",
        lambda vid, langs: [{"start": 65.0, "text": "Hallo Wintermute"}],
    )

    page = await fetch_youtube_content(
        "https://www.youtube.com/watch?v=-z0TfOjTAeU&list=RDkMwst12OSfA&index=14"
    )
    assert page.title == "Test Video Title"
    assert page.url == "https://www.youtube.com/watch?v=-z0TfOjTAeU"
    assert "Channel: Test Channel" in page.text
    assert "[01:05] Hallo Wintermute" in page.text

    # No-transcript fallback
    monkeypatch.setattr(
        "wintermute.tools.youtube._fetch_transcript_sync",
        lambda vid, langs: [],
    )
    page_empty = await fetch_youtube_content("https://youtu.be/-z0TfOjTAeU")
    assert "[No transcript/captions available for this video]" in page_empty.text


@pytest.mark.asyncio
async def test_prepare_turn_injects_live_runtime_datetime(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    prepared = await core.prepare_turn(
        messages=[{"role": "user", "content": "Was für Uhrzeit haben wir?"}]
    )
    sys_msg = prepared.messages[0]["content"]
    assert "[Runtime Context] Local date/time:" in sys_msg
    assert "User location: not automatically detected" in sys_msg


def test_rss_feed_manager_and_xml_parser(tmp_path: Path) -> None:
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Sky News World</title>
      <item>
        <title>Breaking Global Update</title>
        <link>https://news.sky.com/story/123</link>
        <pubDate>Fri, 05 Dec 2026 00:10:00 +0000</pubDate>
        <description>&lt;p&gt;Summary &lt;b&gt;text&lt;/b&gt;&lt;/p&gt;</description>
      </item>
    </channel></rss>"""
    items = parse_feed_xml(rss_xml, limit=5)
    assert len(items) == 1
    assert items[0]["title"] == "Breaking Global Update"
    assert items[0]["summary"] == "Summary text"

    mgr = RSSFeedManager(tmp_path / "rss_feeds.json")
    mgr.add_feed("skynews", "https://feeds.skynews.com/feeds/rss/world.xml")
    assert len(mgr.list_feeds()) == 1
    assert mgr.delete_feed("skynews") is True
    assert mgr.list_feeds() == []


@pytest.mark.asyncio
async def test_fetch_weather_open_meteo_mocked(monkeypatch: pytest.MonkeyPatch) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        if "geocoding-api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={"results": [{"name": "Zumikon", "country_code": "CH", "latitude": 47.33, "longitude": 8.62}]},
            )
        if "api.open-meteo.com" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "current": {"temperature_2m": 3.5, "apparent_temperature": 1.2, "wind_speed_10m": 12.0, "weather_code": 2},
                    "daily": {"time": ["2026-12-05"], "temperature_2m_max": [6.0], "temperature_2m_min": [0.5], "weather_code": [2]},
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    orig_client = httpx.AsyncClient

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_client(*args, **kwargs)

    monkeypatch.setattr("wintermute.tools.local_tools.httpx.AsyncClient", _mock_client)
    wx = await fetch_weather("Zumikon, Switzerland")
    assert wx["ok"] is True
    assert wx["location"] == "Zumikon, CH"
    assert wx["temperature_c"] == 3.5
    assert wx["condition"] == "Partly cloudy"


@pytest.mark.asyncio
async def test_no_local_fs_or_shell_tools_exposed(tmp_path: Path) -> None:
    import json

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    registry = ToolRegistry(core)

    names = {t["function"]["name"] for t in registry.openai_tools()}
    assert names == {
        "get_system_metrics",
        "search_local_rag",
        "web_search",
        "fetch_webpage",
        "python_calc",
        "call_external_mcp",
        "ingest_web_resources",
        "get_weather",
        "fetch_rss_feeds",
        "swiss_transport",
        "swiss_geo",
        "wikipedia",
        "swiss_directory",
        "swiss_gov_news",
    }

    settings_with_zefix = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
        zefix_api_username="u",
        zefix_api_password="p",
    )
    core_with_zefix = WintermuteCore(settings=settings_with_zefix)
    names_with_zefix = {
        t["function"]["name"] for t in ToolRegistry(core_with_zefix).openai_tools()
    }
    assert "swiss_company" in names_with_zefix

    for removed in ("list_local_dir", "read_local_file", "write_sandbox_file"):
        res = json.loads(await registry.execute(removed, {"path": "."}))
        assert "Unknown tool" in res.get("error", "")


@pytest.mark.asyncio
async def test_run_agent_turn_truncates_oversized_tool_output_and_compacts_rss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
        llama_ctx_size=16384,
        llama_parallel=2,
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    core.rss.add_feed("feed1", "https://example.com/1.xml")
    core.rss.add_feed("feed2", "https://example.com/2.xml")

    huge_items = [
        {
            "title": f"Item {i}",
            "link": f"https://example.com/{i}",
            "published": "2026-12-05",
            "summary": "S" * 300,
        }
        for i in range(25)
    ]

    async def _fake_fetch_saved(feed_name=None, limit=25):
        return {
            "ok": True,
            "feeds": [
                {"name": "feed1", "url": "https://example.com/1.xml", "items": huge_items[:limit]},
                {"name": "feed2", "url": "https://example.com/2.xml", "items": huge_items[:limit]},
            ],
        }

    monkeypatch.setattr(core.rss, "fetch_saved", _fake_fetch_saved)
    registry = ToolRegistry(core)
    rss_json = await registry.execute("fetch_rss_feeds", {"limit": 25})
    parsed = json.loads(rss_json)
    assert len(parsed["feeds"][0]["items"]) == 8
    assert len(parsed["feeds"][0]["items"][0]["summary"]) == 140

    # Also verify run_agent_turn truncates oversized tool output to fit slot_ctx
    seen_tool_lengths: list[int] = []

    async def _fake_stream_chat(messages, decision, **kwargs):
        if not any(m.get("role") == "tool" for m in messages):
            yield ChatChunk(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "web_search", "arguments": '{"query": "test"}'},
                    }
                ]
            )
            return
        for m in messages:
            if m.get("role") == "tool":
                seen_tool_lengths.append(len(str(m.get("content", ""))))
        yield ChatChunk(content="OK", stats=StreamStats(10.0, 20.0, 1, 50.0))

    async def _huge_execute(self, name, arguments):
        return "X" * 30000

    monkeypatch.setattr(core.llm, "stream_chat", _fake_stream_chat)
    monkeypatch.setattr(ToolRegistry, "execute", _huge_execute)

    res = await core.run_agent_turn(
        messages=[{"role": "user", "content": "was gibt es neues?"}],
        web_mode="off",
        enable_tools=True,
    )
    assert res.content == "OK"
    assert seen_tool_lengths and seen_tool_lengths[0] <= 12100


@pytest.mark.asyncio
async def test_swiss_transport_connections_and_stationboard_mocked() -> None:
    from wintermute.tools.swiss_transport import query_swiss_transport

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/connections"):
            return httpx.Response(
                200,
                json={
                    "connections": [
                        {
                            "from": {
                                "station": {"name": "Zürich HB"},
                                "departure": "2026-12-06T08:04:00+0100",
                                "platform": "31",
                                "delay": 0,
                            },
                            "to": {
                                "station": {"name": "Bern"},
                                "arrival": "2026-12-06T09:00:00+0100",
                            },
                            "duration": "00d00:56:00",
                            "transfers": 0,
                            "products": ["IC 1"],
                            "sections": [
                                {
                                    "journey": {
                                        "category": "IC",
                                        "number": "1",
                                        "to": "Genève-Aéroport",
                                    },
                                    "departure": {
                                        "station": {"name": "Zürich HB"},
                                        "departure": "2026-12-06T08:04:00+0100",
                                        "platform": "31",
                                    },
                                    "arrival": {
                                        "station": {"name": "Bern"},
                                        "arrival": "2026-12-06T09:00:00+0100",
                                    },
                                }
                            ],
                        }
                    ]
                },
            )
        if request.url.path.endswith("/stationboard"):
            return httpx.Response(
                200,
                json={
                    "station": {"name": "Zumikon"},
                    "stationboard": [
                        {
                            "category": "S",
                            "number": "18",
                            "to": "Zürich Stadelhofen",
                            "operator": "FB",
                            "stop": {
                                "departure": "2026-12-06T08:12:00+0100",
                                "platform": "1",
                                "delay": 2,
                            },
                        }
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        conn_res = await query_swiss_transport(
            from_station="Zürich HB", to_station="Bern", client=client
        )
        assert conn_res["ok"] is True
        assert len(conn_res["connections"]) == 1
        assert conn_res["connections"][0]["departure"] == "08:04"
        assert conn_res["connections"][0]["arrival"] == "09:00"
        assert conn_res["connections"][0]["platform"] == "31"

        sb_res = await query_swiss_transport(station="Zumikon", client=client)
        assert sb_res["ok"] is True
        assert sb_res["station"] == "Zumikon"
        assert sb_res["departures"][0]["line"] == "S18"
        assert sb_res["departures"][0]["delay_minutes"] == 2

        err_res = await query_swiss_transport(client=client)
        assert err_res["ok"] is False


@pytest.mark.asyncio
async def test_swiss_geo_search_and_height_mocked() -> None:
    from wintermute.tools.swiss_geo import query_swiss_geo

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/SearchServer"):
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "attrs": {
                                "label": "<b>Zumikon</b> (ZH)",
                                "detail": "zumikon zh",
                                "origin": "gg25",
                                "lat": 47.331,
                                "lon": 8.622,
                                "x": 1242950.0,
                                "y": 2689400.0,
                            }
                        }
                    ]
                },
            )
        if request.url.path.endswith("/height"):
            return httpx.Response(200, json={"height": "620.4"})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await query_swiss_geo(query="Zumikon", client=client)
        assert res["ok"] is True
        assert res["results"][0]["label"] == "Zumikon (ZH)"
        assert res["results"][0]["elevation_m"] == 620.4
        assert "map.geo.admin.ch" in res["results"][0]["map_url"]

        h_res = await query_swiss_geo(easting=2689400.0, northing=1242950.0, client=client)
        assert h_res["ok"] is True
        assert h_res["elevation_m"] == 620.4


@pytest.mark.asyncio
async def test_wikipedia_search_and_summary_mocked() -> None:
    from wintermute.tools.wikipedia import query_wikipedia

    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/w/api.php"):
            return httpx.Response(
                200,
                json={
                    "query": {
                        "search": [
                            {"title": "Zumikon"},
                            {"title": "Forchbahn"},
                        ]
                    }
                },
            )
        if "/api/rest_v1/page/summary/" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "title": "Zumikon",
                    "description": "Gemeinde im Kanton Zürich, Schweiz",
                    "extract": "Zumikon ist eine politische Gemeinde im Bezirk Meilen.",
                    "content_urls": {
                        "desktop": {"page": "https://de.wikipedia.org/wiki/Zumikon"}
                    },
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await query_wikipedia(query="Zumikon", lang="de", client=client)
        assert res["ok"] is True
        assert res["found"] is True
        assert res["title"] == "Zumikon"
        assert "Bezirk Meilen" in res["extract"]
        assert res["url"] == "https://de.wikipedia.org/wiki/Zumikon"
        assert res["other_matches"] == ["Forchbahn"]


@pytest.mark.asyncio
async def test_swiss_directory_structured_keyless_and_rate_limit() -> None:
    from wintermute.tools.swiss_directory import query_search_ch, reset_cooldown

    reset_cooldown()


@pytest.mark.asyncio
async def test_swiss_company_zefix_search_uid_and_unconfigured() -> None:
    from wintermute.tools.swiss_company import query_zefix

    unconf = await query_zefix(name="Migros")
    assert unconf["ok"] is False
    assert unconf["not_configured"] is True
    assert "web_search" in unconf["fallback_hint"]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Basic ")
        if request.url.path.endswith("/company/search"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "Migros-Genossenschafts-Bund",
                        "uid": "CHE-105.909.036",
                        "ehraid": 12345,
                        "legalForm": {"shortName": {"de": "Genossenschaft"}},
                        "legalSeat": "Zürich",
                        "canton": "ZH",
                        "status": "ACTIVE",
                        "purpose": "Detailhandel und Dienstleistung",
                        "address": {
                            "street": "Limmatstrasse",
                            "houseNumber": "152",
                            "swissZipCode": "8005",
                            "city": "Zürich",
                        },
                    }
                ],
            )
        if request.url.path.endswith("/company/uid/CHE105909036"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "Migros-Genossenschafts-Bund",
                        "uid": "CHE-105.909.036",
                        "ehraid": 12345,
                        "legalSeat": "Zürich",
                        "canton": "ZH",
                        "status": "ACTIVE",
                    }
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res_search = await query_zefix(
            name="Migros",
            canton="zh",
            username="zefix_user",
            password="secret",
            client=client,
        )
        assert res_search["ok"] is True
        assert res_search["companies"][0]["uid"] == "CHE-105.909.036"
        assert res_search["companies"][0]["legal_form"] == "Genossenschaft"
        assert res_search["companies"][0]["address"] == "Limmatstrasse 152, 8005 Zürich"

        res_uid = await query_zefix(
            uid="CHE-105.909.036",
            username="zefix_user",
            password="secret",
            client=client,
        )
        assert res_uid["ok"] is True
        assert res_uid["companies"][0]["name"] == "Migros-Genossenschafts-Bund"


@pytest.mark.asyncio
async def test_swiss_gov_news_search_mocked() -> None:
    from wintermute.tools.swiss_gov_news import query_swiss_gov_news

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("newsCategoryIDs") == "medienmitteilung"
        assert request.url.params.get("languages") == "de"
        assert request.url.params.get("query") == "Armee"
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "schweizer-armee_25111",
                        "publishDate": "2026-12-04T15:54:22.053Z",
                        "title": "OSZE-Ministerratskonferenz in Lugano: Armee hat Auftrag erfüllt",
                        "description": "Die Armee hat ihre Leistungen zugunsten des Kantons Tessin erbracht.",
                        "location": "Bern",
                        "publishers": [{"name": "Gruppe Verteidigung"}],
                        "content": {
                            "metadata": {
                                "slug": "osze-lugano-armee"
                            }
                        },
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await query_swiss_gov_news(
            query="Armee",
            start_date="2026-11-01",
            end_date="2026-12-31",
            lang="de",
            limit=5,
            client=client,
        )
        assert res["ok"] is True
        assert len(res["items"]) == 1
        item = res["items"][0]
        assert item["date"] == "2026-12-04"
        assert item["publishers"] == ["Gruppe Verteidigung"]
        assert item["url"] == "https://www.news.admin.ch/de/newnsb/osze-lugano-armee"

    structured_xml = """<?xml version="1.0" encoding="utf-8" ?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:openSearch="http://a9.com/-/spec/opensearchrss/1.0/"
          xmlns:tel="http://tel.search.ch/ns/1.0">
      <openSearch:totalResults>1</openSearch:totalResults>
      <entry>
        <title type="text">Meier Hans</title>
        <link href="https://tel.search.ch/detail/abc" rel="alternate" type="text/html"/>
        <tel:type>Person</tel:type>
        <tel:name>Meier</tel:name>
        <tel:firstname>Hans</tel:firstname>
        <tel:street>Dorfstrasse</tel:street>
        <tel:streetno>10</tel:streetno>
        <tel:zip>8126</tel:zip>
        <tel:city>Zumikon</tel:city>
        <tel:canton>ZH</tel:canton>
        <tel:phone>+41441234567</tel:phone>
        <tel:extra type="email">hans@example.ch</tel:extra>
      </entry>
    </feed>"""

    keyless_xml = """<?xml version="1.0" encoding="utf-8" ?>
    <feed xmlns="http://www.w3.org/2005/Atom"
          xmlns:openSearch="http://a9.com/-/spec/opensearchrss/1.0/">
      <openSearch:totalResults>1</openSearch:totalResults>
      <entry>
        <title type="text">Gemeinde Zumikon</title>
        <link href="https://tel.search.ch/detail/xyz" rel="alternate" type="text/html"/>
        <content type="text">Dorfplatz 1, 8126 Zumikon</content>
      </entry>
    </feed>"""

    mode = {"type": "structured"}

    def _handler(request: httpx.Request) -> httpx.Response:
        if mode["type"] == "rate_limit":
            return httpx.Response(429, text="Too Many Requests")
        if mode["type"] == "keyless":
            assert "key" not in request.url.params
            return httpx.Response(200, text=keyless_xml)
        assert request.url.params.get("key") == "my-key"
        return httpx.Response(200, text=structured_xml)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res_struct = await query_search_ch(
            was="Meier", wo="Zumikon", api_key="my-key", client=client
        )
        assert res_struct["ok"] is True
        assert res_struct["has_api_key"] is True
        assert res_struct["results"][0]["phone"] == "+41441234567"
        assert res_struct["results"][0]["street"] == "Dorfstrasse 10"
        assert res_struct["results"][0]["extra"]["email"] == "hans@example.ch"

        mode["type"] = "keyless"
        res_keyless = await query_search_ch(was="Gemeinde", wo="Zumikon", client=client)
        assert res_keyless["ok"] is True
        assert res_keyless["has_api_key"] is False
        assert "Dorfplatz 1" in res_keyless["results"][0]["summary"]

        mode["type"] = "rate_limit"
        res_rl = await query_search_ch(was="Meier", client=client)
        assert res_rl["ok"] is False
        assert res_rl["rate_limited"] is True
        assert "web_search" in res_rl["fallback_hint"]

        # Subsequent call during cooldown skips HTTP request immediately
        mode["type"] = "structured"
        res_cd = await query_search_ch(was="Meier", client=client)
        assert res_cd["ok"] is False
        assert res_cd["rate_limited"] is True

    reset_cooldown()


@pytest.mark.asyncio
async def test_swiss_company_zefix_search_uid_and_unconfigured() -> None:
    from wintermute.tools.swiss_company import query_zefix

    unconf = await query_zefix(name="Migros")
    assert unconf["ok"] is False
    assert unconf["not_configured"] is True
    assert "web_search" in unconf["fallback_hint"]

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"].startswith("Basic ")
        if request.url.path.endswith("/company/search"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "Migros-Genossenschafts-Bund",
                        "uid": "CHE-105.909.036",
                        "ehraid": 12345,
                        "legalForm": {"shortName": {"de": "Genossenschaft"}},
                        "legalSeat": "Zürich",
                        "canton": "ZH",
                        "status": "ACTIVE",
                        "purpose": "Detailhandel und Dienstleistung",
                        "address": {
                            "street": "Limmatstrasse",
                            "houseNumber": "152",
                            "swissZipCode": "8005",
                            "city": "Zürich",
                        },
                    }
                ],
            )
        if request.url.path.endswith("/company/uid/CHE105909036"):
            return httpx.Response(
                200,
                json=[
                    {
                        "name": "Migros-Genossenschafts-Bund",
                        "uid": "CHE-105.909.036",
                        "ehraid": 12345,
                        "legalSeat": "Zürich",
                        "canton": "ZH",
                        "status": "ACTIVE",
                    }
                ],
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res_search = await query_zefix(
            name="Migros",
            canton="zh",
            username="zefix_user",
            password="secret",
            client=client,
        )
        assert res_search["ok"] is True
        assert res_search["companies"][0]["uid"] == "CHE-105.909.036"
        assert res_search["companies"][0]["legal_form"] == "Genossenschaft"
        assert res_search["companies"][0]["address"] == "Limmatstrasse 152, 8005 Zürich"

        res_uid = await query_zefix(
            uid="CHE-105.909.036",
            username="zefix_user",
            password="secret",
            client=client,
        )
        assert res_uid["ok"] is True
        assert res_uid["companies"][0]["name"] == "Migros-Genossenschafts-Bund"


@pytest.mark.asyncio
async def test_swiss_gov_news_search_mocked() -> None:
    from wintermute.tools.swiss_gov_news import query_swiss_gov_news

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params.get("newsCategoryIDs") == "medienmitteilung"
        assert request.url.params.get("languages") == "de"
        assert request.url.params.get("query") == "Armee"
        return httpx.Response(
            200,
            json={
                "items": [
                    {
                        "id": "schweizer-armee_25111",
                        "publishDate": "2026-12-04T15:54:22.053Z",
                        "title": "OSZE-Ministerratskonferenz in Lugano: Armee hat Auftrag erfüllt",
                        "description": "Die Armee hat ihre Leistungen zugunsten des Kantons Tessin erbracht.",
                        "location": "Bern",
                        "publishers": [{"name": "Gruppe Verteidigung"}],
                        "content": {
                            "metadata": {
                                "slug": "osze-lugano-armee"
                            }
                        },
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as client:
        res = await query_swiss_gov_news(
            query="Armee",
            start_date="2026-11-01",
            end_date="2026-12-31",
            lang="de",
            limit=5,
            client=client,
        )
        assert res["ok"] is True
        assert len(res["items"]) == 1
        item = res["items"][0]
        assert item["date"] == "2026-12-04"
        assert item["publishers"] == ["Gruppe Verteidigung"]
        assert item["url"] == "https://www.news.admin.ch/de/newnsb/osze-lugano-armee"



def test_clean_html_to_markdown_extracts_headings_and_lists() -> None:
    from wintermute.tools.web_search import clean_html_to_text

    html = """
    <html><head><title>Wintermute Doku</title></head>
    <body>
      <nav><a href="/">Home</a></nav>
      <main>
        <article>
          <h1>Architektur</h1>
          <p>Wintermute ist ein lokaler KI-Assistent fuer Windows 11 mit Hybrid RAG, Web-Suche und autonomen Tools. Die gesamte Verarbeitung der Embeddings und Dokumente findet lokal auf der CPU statt, waehrend Gemma 4 12B dauerhaft im VRAM bleibt.</p>
          <p>Die Anbindung des Web-Clients erfolgt sicher ueber einen Reverse SSH-Tunnel zum Hetzner-Server und liefert alle Chat-Antworten direkt per Server-Sent Events.</p>
          <ul>
            <li>Erster Punkt fuer die Liste mit ausreichend Kontext</li>
            <li>Zweiter Punkt fuer die Liste mit weiteren Details</li>
          </ul>
        </article>
      </main>
      <script>console.log('ignore');</script>
    </body></html>
    """
    title, md = clean_html_to_text(html)
    assert title == "Wintermute Doku"
    assert "# Architektur" in md
    assert "Erster Punkt" in md
    assert "console.log" not in md

    # Tiny snippet falls back cleanly to BeautifulSoup text extraction
    t2, txt2 = clean_html_to_text("<html><title>Mini</title><body><p>OK</p></body></html>")
    assert t2 == "Mini"
    assert "OK" in txt2


@pytest.mark.asyncio
async def test_fetch_webpage_browser_fallback_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    from wintermute.tools.web_search import FetchedPage

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    registry = ToolRegistry(core)

    browser_calls: list[str] = []

    async def _fake_plain(url: str, config=None):
        return FetchedPage(url=url, title="SPA", text="Loading...")

    async def _fake_browser(url: str, **kwargs):
        browser_calls.append(url)
        return FetchedPage(url=url, title="Rendered SPA", text="Full rendered SPA content.")

    monkeypatch.setattr("wintermute.tools.local_tools.fetch_url_text", _fake_plain)
    monkeypatch.setattr("wintermute.tools.local_tools.fetch_url_with_browser", _fake_browser)

    res1 = json.loads(
        await registry.execute("fetch_webpage", {"url": "https://example.ch/spa"})
    )
    assert res1["used_browser"] is True
    assert res1["title"] == "Rendered SPA"
    assert browser_calls == ["https://example.ch/spa"]

    res2 = json.loads(
        await registry.execute(
            "fetch_webpage", {"url": "https://example.ch/app", "use_browser": True}
        )
    )
    assert res2["used_browser"] is True
    assert len(browser_calls) == 2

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
    delete_sandbox_path,
    edit_sandbox_file,
    fetch_weather,
    get_system_metrics,
    list_local_dir,
    mkdir_sandbox_dir,
    python_calc,
    read_local_file,
    rename_sandbox_path,
    write_sandbox_file,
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


def test_local_file_and_dir_block_secrets_and_traversal(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir(parents=True)
    (tmp_path / "app" / "notes.txt").write_text("hello wintermute", encoding="utf-8")
    (tmp_path / "app" / ".env").write_text("API_BEARER_TOKEN=secret", encoding="utf-8")
    (tmp_path / "app" / "system_prompt.local.txt").write_text("private", encoding="utf-8")

    assert read_local_file(tmp_path, "app/notes.txt") == "hello wintermute"
    entries = list_local_dir(tmp_path, "app")
    assert "notes.txt" in entries
    assert ".env" not in entries
    assert "system_prompt.local.txt" not in entries

    with pytest.raises(PermissionError):
        read_local_file(tmp_path, "app/.env")
    with pytest.raises(PermissionError):
        read_local_file(tmp_path, "app/system_prompt.local.txt")
    with pytest.raises(ValueError):
        read_local_file(tmp_path, "../outside.txt")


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
    assert "Zumikon / Zürich, Switzerland" in sys_msg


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
async def test_local_fs_tools_disabled_by_default_and_jailed_to_sandbox(
    tmp_path: Path,
) -> None:
    import json

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    (settings.app_dir / "config.yaml").write_text("secret_cfg: true", encoding="utf-8")
    (settings.sandbox_dir / "hello.txt").write_text("sandbox ok", encoding="utf-8")

    core = WintermuteCore(settings=settings)
    registry = ToolRegistry(core)
    tool_names = {t["function"]["name"] for t in registry.openai_tools()}
    assert "read_local_file" not in tool_names
    assert "list_local_dir" not in tool_names

    disabled_res = json.loads(
        await registry.execute("list_local_dir", {"path": "."})
    )
    assert "error" in disabled_res
    assert "disabled" in disabled_res["error"].lower()

    # Enable local FS tools -> still strictly jailed to workspace/ sandbox
    settings.yaml_config.agent.allow_local_fs_tools = True
    enabled_names = {t["function"]["name"] for t in registry.openai_tools()}
    assert "read_local_file" in enabled_names
    assert "list_local_dir" in enabled_names

    listed = json.loads(await registry.execute("list_local_dir", {"path": "."}))
    assert listed["entries"] == ["hello.txt"]

    read_ok = json.loads(
        await registry.execute("read_local_file", {"path": "hello.txt"})
    )
    assert read_ok["content"] == "sandbox ok"

    # Traversal out of workspace/ into app/ must be blocked
    escaped = json.loads(
        await registry.execute("read_local_file", {"path": "../app/config.yaml"})
    )
    assert "error" in escaped

    # Reserved Wintermute directory cannot be configured as sandbox_dir
    settings.yaml_config.agent.sandbox_dir = "app"
    with pytest.raises(ValueError):
        _ = settings.sandbox_dir


@pytest.mark.asyncio
async def test_sandbox_crud_and_symlink_blocking(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    registry = ToolRegistry(core)

    # Disabled by default -> CRUD tools hidden and blocked
    disabled_names = {t["function"]["name"] for t in registry.openai_tools()}
    for tool in (
        "write_sandbox_file",
        "edit_sandbox_file",
        "mkdir_sandbox_dir",
        "rename_sandbox_path",
        "delete_sandbox_path",
    ):
        assert tool not in disabled_names
        res = json.loads(await registry.execute(tool, {"path": "x"}))
        assert "error" in res

    # Enable sandbox FS tools
    settings.yaml_config.agent.allow_local_fs_tools = True
    enabled_names = {t["function"]["name"] for t in registry.openai_tools()}
    for tool in (
        "write_sandbox_file",
        "edit_sandbox_file",
        "mkdir_sandbox_dir",
        "rename_sandbox_path",
        "delete_sandbox_path",
    ):
        assert tool in enabled_names

    # mkdir + write + edit + rename + list + delete
    mk = json.loads(await registry.execute("mkdir_sandbox_dir", {"path": "hello"}))
    assert mk["ok"] is True
    assert mk["path"] == "hello"

    wr = json.loads(
        await registry.execute(
            "write_sandbox_file",
            {"path": "hello/note.txt", "content": "alpha beta"},
        )
    )
    assert wr["ok"] is True

    ed = json.loads(
        await registry.execute(
            "edit_sandbox_file",
            {"path": "hello/note.txt", "old_text": "beta", "new_text": "gamma"},
        )
    )
    assert ed["replacements"] == 1
    assert read_local_file(settings.sandbox_dir, "hello/note.txt") == "alpha gamma"

    rn = json.loads(
        await registry.execute(
            "rename_sandbox_path",
            {"src": "hello/note.txt", "dst": "hello/renamed.txt"},
        )
    )
    assert rn["to"] == "hello/renamed.txt"
    assert list_local_dir(settings.sandbox_dir, "hello") == ["renamed.txt"]

    dl_file = json.loads(
        await registry.execute("delete_sandbox_path", {"path": "hello/renamed.txt"})
    )
    assert dl_file["deleted"] == "hello/renamed.txt"
    dl_dir = json.loads(
        await registry.execute("delete_sandbox_path", {"path": "hello"})
    )
    assert dl_dir["deleted"] == "hello"

    # Drive letters, ADS, traversal, and root deletion must all fail
    for bad_path in ("../app/x.txt", r"C:\Windows\win.ini", "note.txt:ads", "."):
        err = json.loads(
            await registry.execute(
                "write_sandbox_file", {"path": bad_path, "content": "nope"}
            )
        )
        assert "error" in err

    # Symlink / junction guard blocks access even if a symlink exists in workspace
    link_target = settings.sandbox_dir / "link_dir"
    link_target.mkdir()
    monkeypatch.setattr(
        "wintermute.tools.local_tools._is_reparse_or_symlink",
        lambda p: p.name == "link_dir",
    )
    with pytest.raises(PermissionError):
        read_local_file(settings.sandbox_dir, "link_dir/secret.txt")
    with pytest.raises(PermissionError):
        delete_sandbox_path(settings.sandbox_dir, "link_dir", recursive=True)

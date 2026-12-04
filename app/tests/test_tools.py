"""Unit tests for local autonomous tools, security guards, and agent loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from wintermute.client import ChatChunk, StreamStats
from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.tools.local_tools import (
    get_system_metrics,
    list_local_dir,
    python_calc,
    read_local_file,
)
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

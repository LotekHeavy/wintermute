"""Tests for VS Code Proxy and Bearer-protected Remote API/MCP server."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wintermute.client import StreamStats
from wintermute.config import Settings, YAMLConfig, clear_settings_cache, ensure_directories
from wintermute.core import AgentTurnResult, PreparedTurn, ToolEvent, WintermuteCore
from wintermute.rag.rss_ingest import RSSSyncReport
from wintermute.router import RouteDecision

_TEST_TOKEN = "super-secret-test-token-12345"
_AUTH_HEADERS = {"Authorization": f"Bearer {_TEST_TOKEN}"}


@pytest.fixture(scope="module")
def api_client():
    import api_mcp_server

    with TestClient(api_mcp_server.app) as client:
        yield client


def _configure_test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WINTERMUTE_ROOT", str(tmp_path))
    monkeypatch.setenv("WINTERMUTE_CONFIG_PATH", str(tmp_path / "app" / "config.yaml"))
    monkeypatch.setenv("API_BEARER_TOKEN", _TEST_TOKEN)
    clear_settings_cache()
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)


def test_proxy_models_endpoint() -> None:
    import proxy_server

    client = TestClient(proxy_server.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = {item["id"] for item in resp.json()["data"]}
    assert ids == {"wintermute-auto", "wintermute-fast", "wintermute-think"}


def test_remote_api_requires_bearer_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_client: TestClient
) -> None:
    _configure_test_env(tmp_path, monkeypatch)

    unauth = api_client.get("/health")
    assert unauth.status_code == 401

    wrong = api_client.get("/health", headers={"Authorization": "Bearer wrong"})
    assert wrong.status_code == 401

    ok = api_client.get("/health", headers=_AUTH_HEADERS)
    assert ok.status_code == 200
    assert "rag" in ok.json()

    mcp_unauth = api_client.post("/mcp", json={})
    assert mcp_unauth.status_code == 401

    clear_settings_cache()


@pytest.mark.asyncio
async def test_rss_auto_sync_once_runs_and_prunes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api_mcp_server

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    assert settings.yaml_config.rss.auto_sync_enabled is True
    assert settings.yaml_config.rss.sync_interval_minutes == 60
    assert settings.yaml_config.rss.keep_days == 30

    core = WintermuteCore(settings=settings)
    core.rss.add_feed("srf-news", "https://www.srf.ch/news/bnf/rss/1646")

    async def _fake_sync(feed_name=None, limit_per_feed=30):
        return RSSSyncReport(
            feeds_checked=1, items_added=3, items_skipped=2, chunks_added=3
        )

    pruned_calls: list[int] = []

    def _fake_prune(days: int):
        pruned_calls.append(days)
        return [101]

    monkeypatch.setattr(core, "sync_rss_to_rag", _fake_sync)
    monkeypatch.setattr(core, "prune_rss_rag", _fake_prune)

    summary = await api_mcp_server._run_rss_sync_once(core)
    assert summary["skipped"] is False
    assert summary["added"] == 3
    assert summary["pruned"] == 1
    assert pruned_calls == [30]


def test_api_capabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_client: TestClient
) -> None:
    _configure_test_env(tmp_path, monkeypatch)

    resp = api_client.get("/api/capabilities", headers=_AUTH_HEADERS)
    assert resp.status_code == 200
    data = resp.json()
    assert data["model"] == "gemma-4-12b"
    assert data["modes"] == ["auto", "fast", "think"]
    assert data["web_modes"] == ["off", "auto", "on"]
    assert "defaults" in data
    assert "tools" in data and len(data["tools"]) > 0
    tool_names = {t["name"] for t in data["tools"]}
    assert "search_local_rag" in tool_names

    clear_settings_cache()


def test_api_sessions_crud(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_client: TestClient
) -> None:
    _configure_test_env(tmp_path, monkeypatch)

    empty = api_client.get("/api/sessions", headers=_AUTH_HEADERS)
    assert empty.status_code == 200
    assert empty.json()["sessions"] == []

    created = api_client.post(
        "/api/sessions",
        headers=_AUTH_HEADERS,
        json={
            "title": "Test Chat",
            "messages": [
                {"role": "user", "content": "Hallo Wintermute"},
                {"role": "assistant", "content": "Hallo!"},
            ],
        },
    )
    assert created.status_code == 200
    sess = created.json()
    sid = sess["id"]
    assert sess["title"] == "Test Chat"
    assert len(sess["messages"]) == 2

    listed = api_client.get("/api/sessions", headers=_AUTH_HEADERS)
    assert listed.status_code == 200
    assert len(listed.json()["sessions"]) == 1
    assert listed.json()["sessions"][0]["id"] == sid

    loaded = api_client.get(f"/api/sessions/{sid}", headers=_AUTH_HEADERS)
    assert loaded.status_code == 200
    assert loaded.json()["messages"][0]["content"] == "Hallo Wintermute"

    renamed = api_client.patch(
        f"/api/sessions/{sid}",
        headers=_AUTH_HEADERS,
        json={"title": "Umbenannter Chat"},
    )
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Umbenannter Chat"

    invalid = api_client.get("/api/sessions/..%2F..%2Fetc", headers=_AUTH_HEADERS)
    assert invalid.status_code in (400, 404)

    bad_id = api_client.get("/api/sessions/bad$id!", headers=_AUTH_HEADERS)
    assert bad_id.status_code == 400

    deleted = api_client.delete(f"/api/sessions/{sid}", headers=_AUTH_HEADERS)
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] == sid

    missing = api_client.get(f"/api/sessions/{sid}", headers=_AUTH_HEADERS)
    assert missing.status_code == 404

    clear_settings_cache()


def test_api_chat_non_streaming_and_sse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_client: TestClient
) -> None:
    _configure_test_env(tmp_path, monkeypatch)

    captured_kwargs: list[dict[str, Any]] = []

    async def _fake_run_agent_turn(
        self: WintermuteCore,
        messages: list[dict[str, Any]],
        force_mode: str = "auto",
        use_rag: bool = False,
        use_web: bool = False,
        web_mode: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        enable_tools: bool | None = None,
        on_tool_event: Any = None,
        on_status: Any = None,
        on_content_delta: Any = None,
        on_reasoning_delta: Any = None,
        extra_skills: list[str] | None = None,
    ) -> AgentTurnResult:
        captured_kwargs.append(
            {
                "force_mode": force_mode,
                "use_rag": use_rag,
                "web_mode": web_mode,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "enable_tools": enable_tools,
            }
        )
        if on_status is not None:
            on_status("NEURAL CORE :: evaluating tools...")
        if on_tool_event is not None:
            on_tool_event(
                ToolEvent(
                    name="python_calc",
                    arguments={"expression": "2+2"},
                    result_preview="4",
                )
            )
        if on_reasoning_delta is not None:
            on_reasoning_delta("Thinking step...")
        if on_content_delta is not None:
            on_content_delta("Result is 4.")
        decision = RouteDecision(
            mode="think" if force_mode == "think" else "fast",
            temperature=temperature if temperature is not None else 0.15,
            enable_thinking=(force_mode == "think"),
            reason=f"explicit:{force_mode}",
        )
        prepared = PreparedTurn(
            messages=messages,
            decision=decision,
            rag_chunks=[],
            web_results=[],
        )
        return AgentTurnResult(
            prepared=prepared,
            content="Result is 4.",
            reasoning="Thinking step...",
            stats=StreamStats(
                ttft_ms=12.5,
                total_ms=80.0,
                completion_tokens=4,
                tokens_per_second=50.0,
            ),
            tool_events=[
                ToolEvent(
                    name="python_calc",
                    arguments={"expression": "2+2"},
                    result_preview="4",
                )
            ],
            web_results=[],
        )

    async def _fake_save_session(
        self: WintermuteCore,
        messages: list[dict[str, Any]],
        session_id: str | None = None,
        title: str | None = None,
    ):
        return self.sessions.save_session(
            messages=messages, session_id=session_id, title=title or "Calc Chat"
        )

    monkeypatch.setattr(WintermuteCore, "run_agent_turn", _fake_run_agent_turn)
    monkeypatch.setattr(WintermuteCore, "save_chat_session", _fake_save_session)

    resp = api_client.post(
        "/api/chat",
        headers=_AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "Was ist 2+2?"}],
            "mode": "think",
            "temperature": 0.7,
            "max_tokens": 512,
            "use_rag": True,
            "web_mode": "auto",
            "enable_tools": True,
            "save_session": True,
            "stream": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["reply"] == "Result is 4."
    assert body["reasoning"] == "Thinking step..."
    assert body["mode"] == "think"
    assert body["temperature"] == 0.7
    assert body["tool_events"][0]["name"] == "python_calc"
    assert body["session"]["title"] == "Calc Chat"
    assert captured_kwargs[-1] == {
        "force_mode": "think",
        "use_rag": True,
        "web_mode": "auto",
        "temperature": 0.7,
        "max_tokens": 512,
        "enable_tools": True,
    }

    with api_client.stream(
        "POST",
        "/api/chat",
        headers=_AUTH_HEADERS,
        json={
            "messages": [{"role": "user", "content": "Was ist 2+2?"}],
            "mode": "think",
            "temperature": 0.4,
            "save_session": True,
            "stream": True,
        },
    ) as sse_resp:
        assert sse_resp.status_code == 200
        events: list[dict[str, Any]] = []
        saw_done = False
        for line in sse_resp.iter_lines():
            if not line or not line.startswith("data:"):
                continue
            raw = line[5:].strip()
            if raw == "[DONE]":
                saw_done = True
                break
            events.append(json.loads(raw))
        assert saw_done is True
        event_types = [e["type"] for e in events]
        assert "status" in event_types
        assert "tool_call" in event_types
        assert "reasoning" in event_types
        assert "delta" in event_types
        assert "meta" in event_types
        assert "stats" in event_types
        assert "session" in event_types

    clear_settings_cache()

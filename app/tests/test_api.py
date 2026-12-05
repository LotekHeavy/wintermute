"""Tests for VS Code Proxy and Bearer-protected Remote API/MCP server."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from wintermute.config import Settings, YAMLConfig, clear_settings_cache, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.rag.rss_ingest import RSSSyncReport


def test_proxy_models_endpoint() -> None:
    import proxy_server

    client = TestClient(proxy_server.app)
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    ids = {item["id"] for item in resp.json()["data"]}
    assert ids == {"wintermute-auto", "wintermute-fast", "wintermute-think"}


def test_remote_api_requires_bearer_token(monkeypatch) -> None:
    monkeypatch.setenv("API_BEARER_TOKEN", "super-secret-test-token-12345")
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
        return RSSSyncReport(feeds_checked=1, items_added=3, items_skipped=2, chunks_added=3)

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

    import api_mcp_server

    with TestClient(api_mcp_server.app) as client:
        unauth = client.get("/health")
        assert unauth.status_code == 401

        wrong = client.get("/health", headers={"Authorization": "Bearer wrong"})
        assert wrong.status_code == 401

        ok = client.get(
            "/health", headers={"Authorization": "Bearer super-secret-test-token-12345"}
        )
        assert ok.status_code == 200
        assert "rag" in ok.json()

        mcp_unauth = client.post("/mcp", json={})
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
        return RSSSyncReport(feeds_checked=1, items_added=3, items_skipped=2, chunks_added=3)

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

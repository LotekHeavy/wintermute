"""Tests for VS Code Proxy and Bearer-protected Remote API/MCP server."""

from __future__ import annotations

from fastapi.testclient import TestClient

from wintermute.config import clear_settings_cache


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

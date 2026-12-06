"""Tests for the Wintermute Web-BFF server."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from auth import hash_password
from config import WebSettings, clear_web_settings_cache
import server

_TEST_PASS = "WintermuteSecret123!"
_TEST_HASH = hash_password(_TEST_PASS)


def _configure_web_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WINTERMUTE_API_URL", "http://home-wintermute.test:8082")
    monkeypatch.setenv("WINTERMUTE_API_TOKEN", "backend-secret-token")
    monkeypatch.setenv("WEB_AUTH_USERNAME", "marcel")
    monkeypatch.setenv("WEB_AUTH_PASSWORD_HASH", _TEST_HASH)
    monkeypatch.setenv("WEB_SESSION_SECRET", "test-session-secret-key-0123456789")
    monkeypatch.setenv("WEB_COOKIE_SECURE", "false")
    monkeypatch.setenv("WEB_ALLOWED_ORIGINS", "https://wintermute.heavy.ch")
    clear_web_settings_cache()


def test_pwa_manifest_service_worker_and_icons() -> None:
    client = TestClient(server.app)

    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    assert "application/manifest+json" in manifest_resp.headers["content-type"]
    manifest = manifest_resp.json()
    assert manifest["name"] == "Wintermute"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#0B0D10"
    assert len(manifest["icons"]) >= 3

    sw_resp = client.get("/sw.js")
    assert sw_resp.status_code == 200
    assert sw_resp.headers.get("service-worker-allowed") == "/"
    assert sw_resp.headers.get("cache-control") == "no-cache"
    assert "wintermute-shell-" in sw_resp.text

    for icon_path in (
        "/static/icons/icon-192.png",
        "/static/icons/icon-512.png",
        "/static/icons/icon-maskable-512.png",
        "/static/icons/apple-touch-icon.png",
    ):
        icon_resp = client.get(icon_path)
        assert icon_resp.status_code == 200
        assert icon_resp.content.startswith(b"\x89PNG\r\n\x1a\n")

    server._rate_limiter._attempts.clear()


def _install_mock_transport(
    monkeypatch: pytest.MonkeyPatch, handler
) -> None:
    transport = httpx.MockTransport(handler)

    def _factory(_settings: WebSettings, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport, timeout=timeout)

    monkeypatch.setattr(server, "_default_http_client", _factory)


def test_login_auth_logout_and_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_web_env(monkeypatch)
    client = TestClient(server.app)

    unauth_root = client.get("/", follow_redirects=False)
    assert unauth_root.status_code == 302
    assert unauth_root.headers["location"] == "/login"

    unauth_api = client.get("/api/sessions")
    assert unauth_api.status_code == 401

    bad = client.post(
        "/auth/login",
        json={"username": "marcel", "password": "wrong-password"},
    )
    assert bad.status_code == 401

    ok = client.post(
        "/auth/login",
        json={"username": "marcel", "password": _TEST_PASS},
    )
    assert ok.status_code == 200
    assert ok.json()["username"] == "marcel"

    me = client.get("/auth/me")
    assert me.status_code == 200
    assert me.json()["username"] == "marcel"

    csrf_fail = client.post(
        "/api/sessions",
        headers={"Origin": "https://evil.example.com"},
        json={"messages": []},
    )
    assert csrf_fail.status_code == 403

    logout = client.post("/auth/logout")
    assert logout.status_code == 200
    assert client.get("/auth/me").status_code == 401

    for _ in range(8):
        r = client.post(
            "/auth/login",
            headers={"X-Forwarded-For": "203.0.113.99"},
            json={"username": "marcel", "password": "bad"},
        )
        assert r.status_code == 401

    blocked = client.post(
        "/auth/login",
        headers={"X-Forwarded-For": "203.0.113.99"},
        json={"username": "marcel", "password": _TEST_PASS},
    )
    assert blocked.status_code == 429

    clear_web_settings_cache()


def test_pwa_manifest_service_worker_and_icons() -> None:
    client = TestClient(server.app)

    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    assert "application/manifest+json" in manifest_resp.headers["content-type"]
    manifest = manifest_resp.json()
    assert manifest["name"] == "Wintermute"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#0B0D10"
    assert len(manifest["icons"]) >= 3

    sw_resp = client.get("/sw.js")
    assert sw_resp.status_code == 200
    assert sw_resp.headers.get("service-worker-allowed") == "/"
    assert sw_resp.headers.get("cache-control") == "no-cache"
    assert "wintermute-shell-" in sw_resp.text

    for icon_path in (
        "/static/icons/icon-192.png",
        "/static/icons/icon-512.png",
        "/static/icons/icon-maskable-512.png",
        "/static/icons/apple-touch-icon.png",
    ):
        icon_resp = client.get(icon_path)
        assert icon_resp.status_code == 200
        assert icon_resp.content.startswith(b"\x89PNG\r\n\x1a\n")



def test_health_online_and_offline_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_web_env(monkeypatch)
    client = TestClient(server.app)
    assert (
        client.post("/auth/login", json={"username": "marcel", "password": _TEST_PASS}).status_code
        == 200
    )

    def _online_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer backend-secret-token"
        return httpx.Response(200, json={"llm": {"ok": True}, "rag": {"documents": 3}})

    _install_mock_transport(monkeypatch, _online_handler)
    online = client.get("/api/health")
    assert online.status_code == 200
    assert online.json()["online"] is True
    assert online.json()["llm"]["ok"] is True

    def _offline_handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    _install_mock_transport(monkeypatch, _offline_handler)
    offline = client.get("/api/health")
    assert offline.status_code == 200
    assert offline.json()["online"] is False

    clear_web_settings_cache()


def test_pwa_manifest_service_worker_and_icons() -> None:
    client = TestClient(server.app)

    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    assert "application/manifest+json" in manifest_resp.headers["content-type"]
    manifest = manifest_resp.json()
    assert manifest["name"] == "Wintermute"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#0B0D10"
    assert len(manifest["icons"]) >= 3

    sw_resp = client.get("/sw.js")
    assert sw_resp.status_code == 200
    assert sw_resp.headers.get("service-worker-allowed") == "/"
    assert sw_resp.headers.get("cache-control") == "no-cache"
    assert "wintermute-shell-" in sw_resp.text

    for icon_path in (
        "/static/icons/icon-192.png",
        "/static/icons/icon-512.png",
        "/static/icons/icon-maskable-512.png",
        "/static/icons/apple-touch-icon.png",
    ):
        icon_resp = client.get(icon_path)
        assert icon_resp.status_code == 200
        assert icon_resp.content.startswith(b"\x89PNG\r\n\x1a\n")



def test_sessions_proxy_and_sse_chat(monkeypatch: pytest.MonkeyPatch) -> None:
    _configure_web_env(monkeypatch)
    client = TestClient(server.app)
    assert (
        client.post("/auth/login", json={"username": "marcel", "password": _TEST_PASS}).status_code
        == 200
    )

    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer backend-secret-token"
        if request.url.path == "/api/sessions" and request.method == "GET":
            return httpx.Response(
                200,
                json={"sessions": [{"id": "s1", "title": "Erster Chat", "message_count": 2}]},
            )
        if request.url.path == "/api/chat" and request.method == "POST":
            sse_bytes = (
                f"data: {json.dumps({'type': 'delta', 'content': 'Hallo '})}\n\n"
                f"data: {json.dumps({'type': 'delta', 'content': 'Welt'})}\n\n"
                "data: [DONE]\n\n"
            ).encode("utf-8")
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=sse_bytes,
            )
        return httpx.Response(404, json={"detail": "not found"})

    _install_mock_transport(monkeypatch, _handler)

    sessions = client.get("/api/sessions")
    assert sessions.status_code == 200
    assert sessions.json()["sessions"][0]["id"] == "s1"

    with client.stream(
        "POST",
        "/api/chat",
        json={"messages": [{"role": "user", "content": "Hi"}], "stream": True},
    ) as resp:
        assert resp.status_code == 200
        lines = [line for line in resp.iter_lines() if line.startswith("data:")]
        assert len(lines) == 3
        assert json.loads(lines[0][5:])["content"] == "Hallo "
        assert json.loads(lines[1][5:])["content"] == "Welt"
        assert lines[2][5:].strip() == "[DONE]"

    clear_web_settings_cache()


def test_pwa_manifest_service_worker_and_icons() -> None:
    client = TestClient(server.app)

    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    assert "application/manifest+json" in manifest_resp.headers["content-type"]
    manifest = manifest_resp.json()
    assert manifest["name"] == "Wintermute"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#0B0D10"
    assert len(manifest["icons"]) >= 3

    sw_resp = client.get("/sw.js")
    assert sw_resp.status_code == 200
    assert sw_resp.headers.get("service-worker-allowed") == "/"
    assert sw_resp.headers.get("cache-control") == "no-cache"
    assert "wintermute-shell-" in sw_resp.text

    for icon_path in (
        "/static/icons/icon-192.png",
        "/static/icons/icon-512.png",
        "/static/icons/icon-maskable-512.png",
        "/static/icons/apple-touch-icon.png",
    ):
        icon_resp = client.get(icon_path)
        assert icon_resp.status_code == 200
        assert icon_resp.content.startswith(b"\x89PNG\r\n\x1a\n")


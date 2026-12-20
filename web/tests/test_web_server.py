"""Tests for the Wintermute Web-BFF server and multi-user SQLite store."""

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


def _configure_web_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("WINTERMUTE_API_URL", "http://home-wintermute.test:8082")
    monkeypatch.setenv("WINTERMUTE_API_TOKEN", "backend-secret-token")
    monkeypatch.setenv("WEB_AUTH_USERNAME", "marcel")
    monkeypatch.setenv("WEB_AUTH_PASSWORD_HASH", _TEST_HASH)
    monkeypatch.setenv("WEB_SESSION_SECRET", "test-session-secret-key-0123456789")
    monkeypatch.setenv("WEB_COOKIE_SECURE", "false")
    monkeypatch.setenv("WEB_ALLOWED_ORIGINS", "https://wintermute.heavy.ch")
    monkeypatch.setenv("WEB_USERS_DB_PATH", str(tmp_path / "users.sqlite"))
    clear_web_settings_cache()
    server._cached_user_store.cache_clear()
    server._rate_limiter._attempts.clear()


def _install_mock_transport(
    monkeypatch: pytest.MonkeyPatch, handler
) -> None:
    transport = httpx.MockTransport(handler)

    def _factory(_settings: WebSettings, timeout: httpx.Timeout) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=transport, timeout=timeout)

    monkeypatch.setattr(server, "_default_http_client", _factory)


def test_login_auth_logout_and_rate_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_web_env(monkeypatch, tmp_path)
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
    assert ok.json()["user"]["username"] == "marcel"
    assert ok.json()["user"]["role"] == "admin"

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


def test_health_online_and_offline_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_web_env(monkeypatch, tmp_path)
    client = TestClient(server.app)
    assert (
        client.post(
            "/auth/login", json={"username": "marcel", "password": _TEST_PASS}
        ).status_code
        == 200
    )

    def _online_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["authorization"] == "Bearer backend-secret-token"
        assert request.headers["x-wintermute-user"] == "marcel"
        assert request.headers["x-wintermute-role"] == "admin"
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


def test_sessions_proxy_and_sse_chat(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_web_env(monkeypatch, tmp_path)
    client = TestClient(server.app)
    assert (
        client.post(
            "/auth/login", json={"username": "marcel", "password": _TEST_PASS}
        ).status_code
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


def test_multi_user_roles_account_password_and_prompt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_web_env(monkeypatch, tmp_path)
    admin_client = TestClient(server.app)
    assert (
        admin_client.post(
            "/auth/login", json={"username": "marcel", "password": _TEST_PASS}
        ).status_code
        == 200
    )

    # Admin updates own profile & changes own password
    acc_upd = admin_client.patch(
        "/api/account",
        json={
            "full_name": "Marcel H.",
            "email": "marcel@heavy.ch",
            "custom_prompt": "Sei direkt.",
        },
    )
    assert acc_upd.status_code == 200
    assert acc_upd.json()["email"] == "marcel@heavy.ch"

    pwd_chg = admin_client.post(
        "/api/account/password",
        json={"current_password": _TEST_PASS, "new_password": "NewAdminPassword99!"},
    )
    assert pwd_chg.status_code == 200

    # Admin creates a standard user 'alice'
    created = admin_client.post(
        "/api/admin/users",
        json={
            "username": "alice",
            "password": "AlicePassword123!",
            "email": "alice@heavy.ch",
            "full_name": "Alice Muster",
            "role": "user",
            "custom_prompt": "Antworte sehr kurz.",
        },
    )
    assert created.status_code == 200
    alice_id = created.json()["id"]

    # Alice logs in via email
    alice_client = TestClient(server.app)
    login_alice = alice_client.post(
        "/auth/login",
        json={"username": "alice@heavy.ch", "password": "AlicePassword123!"},
    )
    assert login_alice.status_code == 200
    assert login_alice.json()["user"]["role"] == "user"

    # Alice cannot access admin endpoints (403)
    assert alice_client.get("/api/admin/users").status_code == 403
    assert alice_client.delete(f"/api/admin/users/{alice_id}").status_code == 403
    assert (
        alice_client.post("/api/model/switch", json={"model": "foo.gguf"}).status_code
        == 403
    )

    # Admin can list models and switch model via BFF
    def _model_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/models":
            return httpx.Response(
                200,
                json={"active_model": "gemma-4-12b-it-qat-q4_0", "models": []},
            )
        if request.url.path == "/api/model/switch":
            return httpx.Response(
                200,
                json={"ok": True, "active_model_id": "uncensored.gguf"},
            )
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, _model_handler)
    assert alice_client.get("/api/models").status_code == 200
    sw_admin = admin_client.post(
        "/api/model/switch", json={"model": "uncensored.gguf"}
    )
    assert sw_admin.status_code == 200
    assert sw_admin.json()["active_model_id"] == "uncensored.gguf"

    # Alice updates her own custom_prompt and sends a chat -> server injects it & forwards headers
    assert (
        alice_client.patch(
            "/api/account",
            json={
                "full_name": "Alice M.",
                "email": "alice@heavy.ch",
                "custom_prompt": "Nutze Bulletpoints.",
            },
        ).status_code
        == 200
    )

    captured_chat: list[tuple[dict[str, str], dict]] = []

    def _chat_handler(request: httpx.Request) -> httpx.Response:
        captured_chat.append(
            (dict(request.headers), json.loads(request.content.decode("utf-8")))
        )
        return httpx.Response(200, json={"reply": "OK"})

    _install_mock_transport(monkeypatch, _chat_handler)
    chat_res = alice_client.post(
        "/api/chat",
        json={
            "messages": [{"role": "user", "content": "Hi"}],
            "user_prompt": "CLIENT_INJECTED_OVERRIDE_MUST_BE_IGNORED",
            "stream": False,
        },
    )
    assert chat_res.status_code == 200
    hdrs, body = captured_chat[-1]
    assert hdrs["x-wintermute-user"] == "alice"
    assert hdrs["x-wintermute-role"] == "user"
    assert body["user_prompt"] == "Nutze Bulletpoints."

    # Admin disables Alice -> Alice's existing session is immediately rejected
    disable_res = admin_client.patch(
        f"/api/admin/users/{alice_id}",
        json={"is_active": False},
    )
    assert disable_res.status_code == 200
    assert alice_client.get("/auth/me").status_code == 401

    # Admin deletes Alice
    del_res = admin_client.delete(f"/api/admin/users/{alice_id}")
    assert del_res.status_code == 200

    clear_web_settings_cache()


def test_pwa_manifest_service_worker_and_icons() -> None:
    client = TestClient(server.app)

    manifest_resp = client.get("/manifest.webmanifest")
    assert manifest_resp.status_code == 200
    assert "application/manifest+json" in manifest_resp.headers["content-type"]
    manifest = manifest_resp.json()
    assert manifest["name"] == "Wintermute"
    assert manifest["display"] == "standalone"
    assert manifest["background_color"] == "#111318"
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


def test_memory_bff_proxy_routes_and_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _configure_web_env(monkeypatch, tmp_path)
    client = TestClient(server.app)

    assert client.get("/api/memory").status_code == 401
    assert (
        client.post(
            "/auth/login", json={"username": "marcel", "password": _TEST_PASS}
        ).status_code
        == 200
    )

    seen_calls: list[tuple[str, str]] = []

    def _mem_handler(request: httpx.Request) -> httpx.Response:
        seen_calls.append((request.method, str(request.url.raw_path.decode("utf-8"))))
        assert request.headers["authorization"] == "Bearer backend-secret-token"
        assert request.headers["x-wintermute-user"] == "marcel"
        if request.method == "GET" and request.url.path == "/api/memory":
            return httpx.Response(200, json={"memories": [{"id": 1, "content": "Fakt"}], "stats": {"total": 1}})
        if request.method == "POST" and request.url.path == "/api/memory":
            return httpx.Response(200, json={"memory": {"id": 2, "content": "Neu"}, "deduplicated": False})
        if request.method == "PATCH" and request.url.path == "/api/memory/2":
            return httpx.Response(200, json={"memory": {"id": 2, "pinned": True}})
        if request.method == "DELETE" and request.url.path == "/api/memory/2":
            return httpx.Response(200, json={"deleted": 2})
        if request.method == "POST" and request.url.path == "/api/memory/prune":
            return httpx.Response(200, json={"ttl_deleted": 0, "cap_deleted": 0, "remaining": 1})
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, _mem_handler)

    r_list = client.get("/api/memory?q=Fakt")
    assert r_list.status_code == 200
    assert r_list.json()["memories"][0]["id"] == 1

    r_add = client.post("/api/memory", json={"content": "Neu", "category": "fact"})
    assert r_add.status_code == 200
    assert r_add.json()["memory"]["id"] == 2

    r_patch = client.patch("/api/memory/2", json={"pinned": True})
    assert r_patch.status_code == 200
    assert r_patch.json()["memory"]["pinned"] is True

    r_prune = client.post("/api/memory/prune")
    assert r_prune.status_code == 200
    assert r_prune.json()["remaining"] == 1

    r_del = client.delete("/api/memory/2")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] == 2

    clear_web_settings_cache()


def test_geoip_extract_client_ip_filters_private_and_reads_xff() -> None:
    from starlette.requests import Request
    from geoip import extract_client_ip

    def _make_req(headers: list[tuple[bytes, bytes]], client_host: str = "127.0.0.1") -> Request:
        scope = {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": headers,
            "client": (client_host, 12345),
        }
        return Request(scope)

    # Loopback / private IPs ignored
    assert extract_client_ip(_make_req([], "127.0.0.1")) is None
    assert extract_client_ip(_make_req([(b"x-forwarded-for", b"10.0.0.5, 192.168.1.2")])) is None

    # First global IP from X-Forwarded-For chain is selected
    req = _make_req([(b"x-forwarded-for", b"10.0.0.5, 84.75.12.34, 172.18.0.1")])
    assert extract_client_ip(req) == "84.75.12.34"


def test_chat_location_priority_and_ip_endpoint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from geoip import GeoIPResolver

    _configure_web_env(monkeypatch, tmp_path)
    monkeypatch.setenv("WEB_GEOIP_DB_PATH", str(tmp_path / "missing.mmdb"))
    clear_web_settings_cache()
    server._cached_geoip_resolver.cache_clear()

    class _StubGeoIPResolver(GeoIPResolver):
        def __init__(self) -> None:
            super().__init__(tmp_path / "missing.mmdb")

        def lookup_request(self, request):
            xff = request.headers.get("x-forwarded-for", "")
            if "84.75.12.34" in xff:
                return {
                    "source": "ip_geoip",
                    "label": "Zürich, Switzerland",
                    "city": "Zürich",
                    "country": "Switzerland",
                    "country_code": "CH",
                    "latitude": 47.3769,
                    "longitude": 8.5417,
                }
            return None

    server.app.state.geoip_resolver = _StubGeoIPResolver()
    forwarded_payloads: list[dict] = []

    def _chat_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/api/chat":
            forwarded_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, json={"reply": "ok"})
        return httpx.Response(404)

    _install_mock_transport(monkeypatch, _chat_handler)
    client = TestClient(server.app)

    # Unauthenticated /api/location/ip rejected
    assert client.get("/api/location/ip").status_code == 401

    assert client.post("/auth/login", json={"username": "marcel", "password": _TEST_PASS}).status_code == 200

    # Authenticated /api/location/ip returns stubbed IP location
    ip_res = client.get("/api/location/ip", headers={"X-Forwarded-For": "84.75.12.34"})
    assert ip_res.status_code == 200
    assert ip_res.json()["location"]["city"] == "Zürich"

    # 1. Auto mode falls back to IP GeoIP
    r1 = client.post(
        "/api/chat",
        headers={"X-Forwarded-For": "84.75.12.34"},
        json={"messages": [{"role": "user", "content": "Wetter?"}], "stream": False},
    )
    assert r1.status_code == 200
    assert forwarded_payloads[-1]["user_location"]["source"] == "ip_geoip"
    assert forwarded_payloads[-1]["user_location"]["city"] == "Zürich"
    assert "location_mode" not in forwarded_payloads[-1]

    # 2. Browser GPS overrides IP GeoIP
    r2 = client.post(
        "/api/chat",
        headers={"X-Forwarded-For": "84.75.12.34"},
        json={
            "messages": [{"role": "user", "content": "Wetter?"}],
            "location_mode": "gps",
            "user_location": {"latitude": 46.948, "longitude": 7.4474, "accuracy_m": 15.0},
            "stream": False,
        },
    )
    assert r2.status_code == 200
    assert forwarded_payloads[-1]["user_location"]["source"] == "browser_gps"
    assert forwarded_payloads[-1]["user_location"]["latitude"] == 46.948

    # 3. location_mode="off" suppresses both GPS and IP lookup
    r3 = client.post(
        "/api/chat",
        headers={"X-Forwarded-For": "84.75.12.34"},
        json={
            "messages": [{"role": "user", "content": "Wetter?"}],
            "location_mode": "off",
            "stream": False,
        },
    )
    assert r3.status_code == 200
    assert forwarded_payloads[-1]["user_location"] is None

    # 4. Missing MMDB file degrades gracefully to None
    del server.app.state.geoip_resolver
    r4 = client.post(
        "/api/chat",
        headers={"X-Forwarded-For": "84.75.12.34"},
        json={"messages": [{"role": "user", "content": "Wetter?"}], "stream": False},
    )
    assert r4.status_code == 200
    assert forwarded_payloads[-1]["user_location"] is None

    clear_web_settings_cache()


def test_static_media_embed_and_cache_busting() -> None:
    static_dir = Path(__file__).resolve().parent.parent / "static"
    index_html = (static_dir / "index.html").read_text(encoding="utf-8")
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    markdown_js = (static_dir / "markdown.js").read_text(encoding="utf-8")
    sw_js = (static_dir / "sw.js").read_text(encoding="utf-8")

    # Cache-busting consistency (?v=19 & wintermute-shell-v19)
    assert "/static/styles.css?v=19" in index_html
    assert "/static/app.js?v=19" in index_html
    assert "/static/markdown.js?v=19" in app_js
    assert 'CACHE_NAME = "wintermute-shell-v19"' in sw_js
    assert "/static/styles.css?v=19" in sw_js
    assert "/static/app.js?v=19" in sw_js
    assert "/static/markdown.js?v=19" in sw_js

    # Media toggle and embed wiring
    assert 'id="mediaToggle"' in index_html
    assert "resolveMapEmbed" in markdown_js
    assert "media-map-frame" in markdown_js
    assert "media-origin-link" in markdown_js
    assert "embedMedia" in app_js
    assert "deferIframes" in app_js

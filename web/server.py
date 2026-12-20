"""FastAPI Backend-for-Frontend (BFF) for the Wintermute Web-Chat."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx
import uvicorn
from fastapi import Depends, FastAPI, HTTPException, Request, Response, status
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from auth import (
    SESSION_COOKIE_NAME,
    LoginRateLimiter,
    SessionSigner,
    extract_client_ip,
    verify_csrf_origin,
)
from config import WebSettings, get_web_settings
from geoip import GeoIPResolver
from users_db import UserRecord, UserRole, UserStore

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_rate_limiter = LoginRateLimiter(max_attempts=8, window_seconds=300)

app = FastAPI(
    title="Wintermute Web-Chat",
    version="1.1.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

HttpClientFactory = Callable[[WebSettings, httpx.Timeout], httpx.AsyncClient]


@lru_cache(maxsize=8)
def _cached_user_store(
    db_path: str, bootstrap_user: str, bootstrap_hash: str
) -> UserStore:
    store = UserStore(Path(db_path))
    store.bootstrap_admin(
        username=bootstrap_user,
        password_hash=bootstrap_hash,
        full_name="Administrator",
    )
    return store


def _get_user_store(settings: WebSettings) -> UserStore:
    return _cached_user_store(
        settings.web_users_db_path,
        settings.web_auth_username,
        settings.web_auth_password_hash,
    )


@lru_cache(maxsize=4)
def _cached_geoip_resolver(db_path: str) -> GeoIPResolver:
    return GeoIPResolver(db_path)


def _get_geoip_resolver(request: Request, settings: WebSettings) -> GeoIPResolver:
    override: GeoIPResolver | None = getattr(request.app.state, "geoip_resolver", None)
    if override is not None:
        return override
    return _cached_geoip_resolver(settings.web_geoip_db_path)


def _normalize_browser_gps(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    try:
        lat = float(raw["latitude"])
        lon = float(raw["longitude"])
    except (KeyError, TypeError, ValueError):
        return None
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return None

    loc: dict[str, Any] = {
        "source": "browser_gps",
        "latitude": lat,
        "longitude": lon,
    }
    raw_acc = raw.get("accuracy_m")
    if raw_acc is not None:
        try:
            acc = float(raw_acc)
            if acc >= 0.0:
                loc["accuracy_m"] = acc
        except (TypeError, ValueError):
            pass
    for key in ("label", "city", "region", "country", "country_code", "postal_code", "timezone"):
        val = raw.get(key)
        if isinstance(val, str) and val.strip():
            loc[key] = val.strip()[:120]
    return loc


def _resolve_request_location(
    request: Request, body: dict[str, Any], settings: WebSettings
) -> dict[str, Any] | None:
    location_mode = str(body.pop("location_mode", "auto") or "auto").strip().lower()
    if location_mode == "off":
        return None
    gps_loc = _normalize_browser_gps(body.get("user_location"))
    if gps_loc is not None:
        return gps_loc
    return _get_geoip_resolver(request, settings).lookup_request(request)


def _default_http_client(
    settings: WebSettings, timeout: httpx.Timeout
) -> httpx.AsyncClient:
    return httpx.AsyncClient(timeout=timeout, verify=settings.httpx_verify)


def _get_http_client(
    request: Request, settings: WebSettings, timeout: httpx.Timeout
) -> httpx.AsyncClient:
    factory: HttpClientFactory | None = getattr(
        request.app.state, "http_client_factory", None
    )
    if factory is not None:
        return factory(settings, timeout)
    return _default_http_client(settings, timeout)


def _get_signer(settings: WebSettings) -> SessionSigner:
    return SessionSigner(
        secret=settings.web_session_secret,
        max_age_seconds=settings.web_session_max_age_seconds,
    )


def _current_user(request: Request) -> UserRecord | None:
    settings = get_web_settings()
    token = request.cookies.get(SESSION_COOKIE_NAME)
    claims = _get_signer(settings).verify_token(token)
    if not claims:
        return None
    uid = claims.get("uid")
    if not isinstance(uid, int):
        return None
    user = _get_user_store(settings).get_by_id(uid)
    if user is None or not user.is_active:
        return None
    return user


def _require_auth(request: Request) -> UserRecord:
    settings = get_web_settings()
    verify_csrf_origin(request, settings.allowed_origins_list)
    user = _current_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    return user


def _require_admin(user: UserRecord = Depends(_require_auth)) -> UserRecord:
    if user.role != "admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin-Berechtigung erforderlich",
        )
    return user


def _backend_headers(
    settings: WebSettings, user: UserRecord | None = None
) -> dict[str, str]:
    headers = {"Authorization": f"Bearer {settings.wintermute_api_token}"}
    if user is not None:
        headers["X-Wintermute-User"] = user.username
        headers["X-Wintermute-Role"] = user.role
    return headers


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=120)
    password: str = Field(..., min_length=1, max_length=256)


class AccountUpdateRequest(BaseModel):
    full_name: str = Field(default="", max_length=120)
    email: str = Field(default="", max_length=160)
    custom_prompt: str = Field(default="", max_length=4000)


class PasswordChangeRequest(BaseModel):
    current_password: str = Field(..., min_length=1, max_length=256)
    new_password: str = Field(..., min_length=8, max_length=256)


class AdminCreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=32)
    password: str = Field(..., min_length=8, max_length=256)
    email: str = Field(default="", max_length=160)
    full_name: str = Field(default="", max_length=120)
    role: UserRole = "user"
    custom_prompt: str = Field(default="", max_length=4000)
    is_active: bool = True


class AdminUpdateUserRequest(BaseModel):
    email: str | None = Field(default=None, max_length=160)
    full_name: str | None = Field(default=None, max_length=120)
    role: UserRole | None = None
    custom_prompt: str | None = Field(default=None, max_length=4000)
    is_active: bool | None = None
    new_password: str | None = Field(default=None, max_length=256)


@app.get("/manifest.webmanifest")
async def web_manifest() -> FileResponse:
    return FileResponse(
        _STATIC_DIR / "manifest.webmanifest",
        media_type="application/manifest+json",
    )


@app.get("/sw.js")
async def service_worker() -> FileResponse:
    return FileResponse(
        _STATIC_DIR / "sw.js",
        media_type="application/javascript",
        headers={
            "Service-Worker-Allowed": "/",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/login")
async def login_page(request: Request) -> Response:
    if _current_user(request):
        return RedirectResponse(url="/", status_code=status.HTTP_302_FOUND)
    return FileResponse(
        _STATIC_DIR / "login.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


@app.post("/auth/login")
async def auth_login(
    body: LoginRequest, request: Request, response: Response
) -> dict[str, Any]:
    settings = get_web_settings()
    verify_csrf_origin(request, settings.allowed_origins_list)
    client_ip = extract_client_ip(request)
    if _rate_limiter.is_blocked(client_ip):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail="Zu viele fehlgeschlagene Anmeldeversuche. Bitte 5 Minuten warten.",
        )

    store = _get_user_store(settings)
    if not store.list_users():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Keine Benutzer konfiguriert (WEB_AUTH_PASSWORD_HASH prüfen).",
        )

    user = store.authenticate(body.username, body.password)
    if user is None:
        _rate_limiter.record_failure(client_ip)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Ungültiger Benutzername oder Passwort",
        )

    _rate_limiter.reset(client_ip)
    token = _get_signer(settings).create_token(user.id, user.username, user.role)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.web_session_max_age_seconds,
        httponly=True,
        secure=settings.web_cookie_secure,
        samesite="lax",
        path="/",
    )
    return {"ok": True, "user": user.to_dict()}


@app.post("/auth/logout")
async def auth_logout(request: Request, response: Response) -> dict[str, bool]:
    settings = get_web_settings()
    verify_csrf_origin(request, settings.allowed_origins_list)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/auth/me")
async def auth_me(user: UserRecord = Depends(_require_auth)) -> dict[str, Any]:
    return user.to_dict()


@app.get("/api/account")
async def api_get_account(user: UserRecord = Depends(_require_auth)) -> dict[str, Any]:
    return user.to_dict()


@app.patch("/api/account")
async def api_update_account(
    body: AccountUpdateRequest, user: UserRecord = Depends(_require_auth)
) -> dict[str, Any]:
    store = _get_user_store(get_web_settings())
    try:
        updated = store.update_account(
            user_id=user.id,
            full_name=body.full_name,
            email=body.email,
            custom_prompt=body.custom_prompt,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated.to_dict()


@app.post("/api/account/password")
async def api_change_password(
    body: PasswordChangeRequest, user: UserRecord = Depends(_require_auth)
) -> dict[str, bool]:
    store = _get_user_store(get_web_settings())
    try:
        store.change_password(user.id, body.current_password, body.new_password)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/api/admin/users")
async def api_admin_list_users(
    _: UserRecord = Depends(_require_admin),
) -> dict[str, Any]:
    store = _get_user_store(get_web_settings())
    return {"users": [u.to_dict() for u in store.list_users()]}


@app.post("/api/admin/users")
async def api_admin_create_user(
    body: AdminCreateUserRequest,
    _: UserRecord = Depends(_require_admin),
) -> dict[str, Any]:
    store = _get_user_store(get_web_settings())
    try:
        created = store.create_user(
            username=body.username,
            password=body.password,
            email=body.email,
            full_name=body.full_name,
            role=body.role,
            custom_prompt=body.custom_prompt,
            is_active=body.is_active,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return created.to_dict()


@app.patch("/api/admin/users/{user_id}")
async def api_admin_update_user(
    user_id: int,
    body: AdminUpdateUserRequest,
    admin: UserRecord = Depends(_require_admin),
) -> dict[str, Any]:
    store = _get_user_store(get_web_settings())
    try:
        updated = store.admin_update_user(
            user_id=user_id,
            acting_user_id=admin.id,
            email=body.email,
            full_name=body.full_name,
            role=body.role,
            custom_prompt=body.custom_prompt,
            is_active=body.is_active,
            new_password=body.new_password,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return updated.to_dict()


@app.delete("/api/admin/users/{user_id}")
async def api_admin_delete_user(
    user_id: int,
    admin: UserRecord = Depends(_require_admin),
) -> dict[str, Any]:
    store = _get_user_store(get_web_settings())
    try:
        store.delete_user(user_id=user_id, acting_user_id=admin.id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"deleted": user_id}


@app.get("/")
async def index_page(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    return FileResponse(
        _STATIC_DIR / "index.html",
        headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
    )


async def _proxy_json(
    request: Request,
    method: str,
    path: str,
    user: UserRecord,
    json_body: Any = None,
    timeout_seconds: float = 15.0,
) -> JSONResponse:
    settings = get_web_settings()
    url = f"{settings.api_base_url}{path}"
    timeout = httpx.Timeout(timeout_seconds, connect=6.0)
    try:
        async with _get_http_client(request, settings, timeout) as client:
            resp = await client.request(
                method,
                url,
                headers=_backend_headers(settings, user),
                json=json_body,
            )
    except httpx.HTTPError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Wintermute-Node nicht erreichbar: {exc}",
        ) from exc

    try:
        data = resp.json()
    except ValueError:
        data = {"detail": resp.text}
    return JSONResponse(content=data, status_code=resp.status_code)


@app.get("/api/health")
async def api_health(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> dict[str, Any]:
    settings = get_web_settings()
    url = f"{settings.api_base_url}/health"
    timeout = httpx.Timeout(5.0, connect=3.0)
    try:
        async with _get_http_client(request, settings, timeout) as client:
            resp = await client.get(url, headers=_backend_headers(settings, user))
            if resp.status_code >= 400:
                return {"online": False, "detail": f"HTTP {resp.status_code}"}
            data = resp.json()
            return {"online": True, **data}
    except httpx.HTTPError as exc:
        return {"online": False, "detail": str(exc)}


@app.get("/api/capabilities")
async def api_capabilities(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", "/api/capabilities", user)


@app.get("/api/location/ip")
async def api_location_ip(
    request: Request, _: UserRecord = Depends(_require_auth)
) -> dict[str, Any]:
    settings = get_web_settings()
    return {"location": _get_geoip_resolver(request, settings).lookup_request(request)}


@app.get("/api/models")
async def api_models(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", "/api/models", user)


@app.post("/api/model/switch")
async def api_model_switch(
    request: Request, user: UserRecord = Depends(_require_admin)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(
        request,
        "POST",
        "/api/model/switch",
        user,
        json_body=body,
        timeout_seconds=90.0,
    )


@app.get("/api/sessions")
async def api_list_sessions(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", "/api/sessions", user)


@app.post("/api/sessions")
async def api_save_session(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(
        request, "POST", "/api/sessions", user, json_body=body, timeout_seconds=30.0
    )


@app.get("/api/sessions/{session_id}")
async def api_get_session(
    session_id: str, request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", f"/api/sessions/{session_id}", user)


@app.patch("/api/sessions/{session_id}")
async def api_rename_session(
    session_id: str, request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(
        request, "PATCH", f"/api/sessions/{session_id}", user, json_body=body
    )


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(
    session_id: str, request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "DELETE", f"/api/sessions/{session_id}", user)


@app.get("/api/memory")
async def api_list_memories(
    request: Request,
    q: str | None = None,
    limit: int = 200,
    user: UserRecord = Depends(_require_auth),
) -> JSONResponse:
    params: dict[str, Any] = {"limit": limit}
    if q is not None and q.strip():
        params["q"] = q.strip()
    qs = urlencode(params)
    return await _proxy_json(request, "GET", f"/api/memory?{qs}", user)


@app.post("/api/memory")
async def api_add_memory(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(request, "POST", "/api/memory", user, json_body=body)


@app.patch("/api/memory/{memory_id}")
async def api_update_memory(
    memory_id: int, request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(
        request, "PATCH", f"/api/memory/{memory_id}", user, json_body=body
    )


@app.delete("/api/memory/{memory_id}")
async def api_delete_memory(
    memory_id: int, request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "DELETE", f"/api/memory/{memory_id}", user)


@app.delete("/api/memory")
async def api_clear_memories(
    request: Request,
    include_pinned: bool = False,
    user: UserRecord = Depends(_require_auth),
) -> JSONResponse:
    qs = urlencode({"include_pinned": "true" if include_pinned else "false"})
    return await _proxy_json(request, "DELETE", f"/api/memory?{qs}", user)


@app.post("/api/memory/prune")
async def api_prune_memories(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "POST", "/api/memory/prune", user)


@app.post("/api/chat")
async def api_chat(
    request: Request, user: UserRecord = Depends(_require_auth)
) -> Response:
    settings = get_web_settings()
    body = await request.json()
    if isinstance(body, dict):
        # Always enforce the authenticated user's stored custom prompt server-side
        body["user_prompt"] = user.custom_prompt or None
        body["user_location"] = _resolve_request_location(request, body, settings)
    stream_mode = bool(body.get("stream", True))

    if not stream_mode:
        return await _proxy_json(
            request, "POST", "/api/chat", user, json_body=body, timeout_seconds=180.0
        )

    url = f"{settings.api_base_url}/api/chat"
    timeout = httpx.Timeout(None, connect=10.0)

    async def _stream() -> AsyncIterator[bytes]:
        try:
            async with _get_http_client(request, settings, timeout) as client:
                async with client.stream(
                    "POST",
                    url,
                    headers=_backend_headers(settings, user),
                    json=body,
                ) as resp:
                    if resp.status_code >= 400:
                        raw = (await resp.aread()).decode("utf-8", errors="replace")
                        err = json.dumps(
                            {
                                "type": "error",
                                "detail": f"Backend HTTP {resp.status_code}: {raw[:300]}",
                            }
                        )
                        yield f"data: {err}\n\ndata: [DONE]\n\n".encode("utf-8")
                        return
                    async for chunk in resp.aiter_bytes():
                        if await request.is_disconnected():
                            break
                        if chunk:
                            yield chunk
        except httpx.HTTPError as exc:
            err = json.dumps(
                {"type": "error", "detail": f"Wintermute-Node nicht erreichbar: {exc}"}
            )
            yield f"data: {err}\n\ndata: [DONE]\n\n".encode("utf-8")

    return StreamingResponse(
        _stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    cfg = get_web_settings()
    uvicorn.run(
        "server:app",
        host=cfg.web_host,
        port=cfg.web_port,
        proxy_headers=True,
        forwarded_allow_ips="*",
    )

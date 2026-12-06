"""FastAPI Backend-for-Frontend (BFF) for the Wintermute Web-Chat."""

from __future__ import annotations

import json
import secrets
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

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
    verify_password,
)
from config import WebSettings, get_web_settings

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_rate_limiter = LoginRateLimiter(max_attempts=8, window_seconds=300)

app = FastAPI(
    title="Wintermute Web-Chat",
    version="1.0.0",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")
app.state.http_client_factory = None

HttpClientFactory = Callable[[WebSettings, httpx.Timeout], httpx.AsyncClient]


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


def _current_user(request: Request) -> str | None:
    settings = get_web_settings()
    token = request.cookies.get(SESSION_COOKIE_NAME)
    return _get_signer(settings).verify_token(token)


def _require_auth(request: Request) -> str:
    settings = get_web_settings()
    verify_csrf_origin(request, settings.allowed_origins_list)
    user = _current_user(request)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
        )
    return user


def _backend_headers(settings: WebSettings) -> dict[str, str]:
    return {"Authorization": f"Bearer {settings.wintermute_api_token}"}


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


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
    return FileResponse(_STATIC_DIR / "login.html")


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

    if not settings.web_auth_password_hash:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="WEB_AUTH_PASSWORD_HASH is not configured",
        )

    user_ok = secrets.compare_digest(body.username.strip(), settings.web_auth_username)
    pass_ok = verify_password(body.password, settings.web_auth_password_hash)
    if not (user_ok and pass_ok):
        _rate_limiter.record_failure(client_ip)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Ungültiger Benutzername oder Passwort",
        )

    _rate_limiter.reset(client_ip)
    token = _get_signer(settings).create_token(settings.web_auth_username)
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        max_age=settings.web_session_max_age_seconds,
        httponly=True,
        secure=settings.web_cookie_secure,
        samesite="lax",
        path="/",
    )
    return {"ok": True, "username": settings.web_auth_username}


@app.post("/auth/logout")
async def auth_logout(request: Request, response: Response) -> dict[str, bool]:
    settings = get_web_settings()
    verify_csrf_origin(request, settings.allowed_origins_list)
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"ok": True}


@app.get("/auth/me")
async def auth_me(user: str = Depends(_require_auth)) -> dict[str, str]:
    return {"username": user}


@app.get("/")
async def index_page(request: Request) -> Response:
    if not _current_user(request):
        return RedirectResponse(url="/login", status_code=status.HTTP_302_FOUND)
    return FileResponse(_STATIC_DIR / "index.html")


async def _proxy_json(
    request: Request,
    method: str,
    path: str,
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
                headers=_backend_headers(settings),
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
    request: Request, _: str = Depends(_require_auth)
) -> dict[str, Any]:
    settings = get_web_settings()
    url = f"{settings.api_base_url}/health"
    timeout = httpx.Timeout(5.0, connect=3.0)
    try:
        async with _get_http_client(request, settings, timeout) as client:
            resp = await client.get(url, headers=_backend_headers(settings))
            if resp.status_code >= 400:
                return {"online": False, "detail": f"HTTP {resp.status_code}"}
            data = resp.json()
            return {"online": True, **data}
    except httpx.HTTPError as exc:
        return {"online": False, "detail": str(exc)}


@app.get("/api/capabilities")
async def api_capabilities(
    request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", "/api/capabilities")


@app.get("/api/sessions")
async def api_list_sessions(
    request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", "/api/sessions")


@app.post("/api/sessions")
async def api_save_session(
    request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(request, "POST", "/api/sessions", json_body=body, timeout_seconds=30.0)


@app.get("/api/sessions/{session_id}")
async def api_get_session(
    session_id: str, request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "GET", f"/api/sessions/{session_id}")


@app.patch("/api/sessions/{session_id}")
async def api_rename_session(
    session_id: str, request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    body = await request.json()
    return await _proxy_json(request, "PATCH", f"/api/sessions/{session_id}", json_body=body)


@app.delete("/api/sessions/{session_id}")
async def api_delete_session(
    session_id: str, request: Request, _: str = Depends(_require_auth)
) -> JSONResponse:
    return await _proxy_json(request, "DELETE", f"/api/sessions/{session_id}")


@app.post("/api/chat")
async def api_chat(
    request: Request, _: str = Depends(_require_auth)
) -> Response:
    settings = get_web_settings()
    body = await request.json()
    stream_mode = bool(body.get("stream", True))

    if not stream_mode:
        return await _proxy_json(
            request, "POST", "/api/chat", json_body=body, timeout_seconds=180.0
        )

    url = f"{settings.api_base_url}/api/chat"
    timeout = httpx.Timeout(None, connect=10.0)

    async def _stream() -> AsyncIterator[bytes]:
        try:
            async with _get_http_client(request, settings, timeout) as client:
                async with client.stream(
                    "POST",
                    url,
                    headers=_backend_headers(settings),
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

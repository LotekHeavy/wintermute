"""Authentication, signed session cookies, rate limiting, and CSRF checks."""

from __future__ import annotations

import secrets
import time
from collections import defaultdict, deque
from urllib.parse import urlparse

import bcrypt
from fastapi import HTTPException, Request, status
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

SESSION_COOKIE_NAME = "wintermute_session"


def hash_password(plain: str) -> str:
    """Hash a plaintext password using bcrypt."""
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(plain.encode("utf-8"), salt).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Verify a plaintext password against a bcrypt hash."""
    if not plain or not hashed:
        return False
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        return False


class SessionSigner:
    """Creates and verifies signed session cookies with expiration."""

    def __init__(self, secret: str, max_age_seconds: int = 604800) -> None:
        self._serializer = URLSafeTimedSerializer(secret, salt="wintermute-web-auth")
        self._max_age = max_age_seconds

    def create_token(self, user_id: int, username: str, role: str) -> str:
        return self._serializer.dumps(
            {"uid": user_id, "u": username, "r": role, "n": secrets.token_hex(8)}
        )

    def verify_token(self, token: str | None) -> dict[str, object] | None:
        if not token:
            return None
        try:
            data = self._serializer.loads(token, max_age=self._max_age)
        except (BadSignature, SignatureExpired):
            return None
        if (
            isinstance(data, dict)
            and isinstance(data.get("uid"), int)
            and isinstance(data.get("u"), str)
        ):
            return data
        return None


class LoginRateLimiter:
    """In-memory sliding-window rate limiter per client IP."""

    def __init__(self, max_attempts: int = 8, window_seconds: int = 300) -> None:
        self._max_attempts = max_attempts
        self._window = window_seconds
        self._attempts: dict[str, deque[float]] = defaultdict(deque)

    def _prune(self, key: str, now: float) -> deque[float]:
        q = self._attempts[key]
        cutoff = now - self._window
        while q and q[0] < cutoff:
            q.popleft()
        return q

    def is_blocked(self, key: str) -> bool:
        now = time.monotonic()
        q = self._prune(key, now)
        return len(q) >= self._max_attempts

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        q = self._prune(key, now)
        q.append(now)

    def reset(self, key: str) -> None:
        self._attempts.pop(key, None)


def extract_client_ip(request: Request) -> str:
    """Extract client IP behind Cloudflare / Apache2 reverse proxy."""
    cf_ip = request.headers.get("cf-connecting-ip", "").strip()
    if cf_ip:
        return cf_ip
    xff = request.headers.get("x-forwarded-for", "").strip()
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def verify_csrf_origin(request: Request, allowed_origins: list[str]) -> None:
    """Verify Origin or Referer matches allowed origins or request host on mutations."""
    if request.method not in ("POST", "PUT", "PATCH", "DELETE"):
        return
    origin = request.headers.get("origin", "").strip().rstrip("/")
    referer = request.headers.get("referer", "").strip()
    candidate = origin
    if not candidate and referer:
        parsed = urlparse(referer)
        if parsed.scheme and parsed.netloc:
            candidate = f"{parsed.scheme}://{parsed.netloc}"
    if not candidate:
        return

    host = request.headers.get("host", "").strip()
    proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip()
    self_origin = f"{proto}://{host}".rstrip("/") if host else ""
    valid = set(allowed_origins)
    if self_origin:
        valid.add(self_origin)
    if candidate not in valid:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="CSRF origin validation failed",
        )

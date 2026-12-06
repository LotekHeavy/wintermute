"""Chat session persistence (save, list, load, delete) under D:\\Wintermute\\data\\chats."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from wintermute.config import resolve_safe_path

_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_USERNAME_RE = re.compile(r"^[a-z0-9._-]{2,32}$")


@dataclass(frozen=True, slots=True)
class ChatSession:
    """Full persisted chat session."""

    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict[str, Any]]


@dataclass(frozen=True, slots=True)
class SessionSummary:
    """Lightweight metadata for listing saved chats."""

    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int


def format_display_datetime(iso_ts: str) -> str:
    """Format an ISO timestamp into readable local 'DD.MM.YYYY HH:MM'."""
    try:
        dt = datetime.fromisoformat(iso_ts)
        return dt.strftime("%d.%m.%Y %H:%M")
    except ValueError:
        return iso_ts[:16]


class SessionManager:
    """Manages JSON-persisted chat sessions in a dedicated directory."""

    def __init__(self, chats_dir: Path) -> None:
        self._chats_dir = chats_dir
        self._chats_dir.mkdir(parents=True, exist_ok=True)

    def for_user(self, username: str) -> SessionManager:
        """Return a SessionManager isolated to a validated user subdirectory."""
        clean = username.strip().lower()
        if not _USERNAME_RE.match(clean):
            raise ValueError(f"Invalid username for session isolation: '{username}'")
        user_dir = resolve_safe_path(self._chats_dir / "users", clean)
        return SessionManager(user_dir)

    def _session_path(self, session_id: str) -> Path:
        if not _SESSION_ID_RE.match(session_id):
            raise ValueError(f"Invalid session ID: '{session_id}'")
        return resolve_safe_path(self._chats_dir, f"{session_id}.json")

    @staticmethod
    def generate_fallback_title(messages: list[dict[str, Any]]) -> str:
        """Build a concise fallback title from the first user message."""
        for msg in messages:
            if msg.get("role") == "user":
                raw = str(msg.get("content", "")).strip()
                if not raw:
                    continue
                first_line = raw.splitlines()[0].strip()
                words = first_line.split()[:6]
                candidate = " ".join(words).strip(" .,:;!?\"'")
                if len(candidate) > 48:
                    candidate = candidate[:45].rstrip() + "..."
                if candidate:
                    return candidate
        return f"Chat {datetime.now().strftime('%d.%m.%Y %H:%M')}"

    def save_session(
        self,
        messages: list[dict[str, Any]],
        session_id: str | None = None,
        title: str | None = None,
    ) -> ChatSession:
        """Create or update a chat session on disk."""
        self._chats_dir.mkdir(parents=True, exist_ok=True)
        now_str = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

        if session_id:
            path = self._session_path(session_id)
            if path.exists():
                existing = json.loads(path.read_text(encoding="utf-8"))
                created_at = str(existing.get("created_at") or now_str)
                final_title = (
                    title.strip()
                    if title and title.strip()
                    else str(existing.get("title") or self.generate_fallback_title(messages))
                )
            else:
                created_at = now_str
                final_title = (
                    title.strip()
                    if title and title.strip()
                    else self.generate_fallback_title(messages)
                )
            sid = session_id
        else:
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            sid = f"{stamp}_{uuid.uuid4().hex[:6]}"
            path = self._session_path(sid)
            created_at = now_str
            final_title = (
                title.strip()
                if title and title.strip()
                else self.generate_fallback_title(messages)
            )

        payload = {
            "id": sid,
            "title": final_title,
            "created_at": created_at,
            "updated_at": now_str,
            "messages": messages,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return ChatSession(
            id=sid,
            title=final_title,
            created_at=created_at,
            updated_at=now_str,
            messages=list(messages),
        )

    def list_sessions(self) -> list[SessionSummary]:
        """Return all saved chat sessions sorted newest-first by updated_at."""
        if not self._chats_dir.exists():
            return []
        summaries: list[SessionSummary] = []
        for path in self._chats_dir.glob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                sid = str(data.get("id") or path.stem)
                msgs = data.get("messages") or []
                summaries.append(
                    SessionSummary(
                        id=sid,
                        title=str(data.get("title") or sid),
                        created_at=str(data.get("created_at") or ""),
                        updated_at=str(data.get("updated_at") or ""),
                        message_count=len(msgs),
                    )
                )
            except Exception:
                continue
        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return summaries

    def load_session(self, session_id: str) -> ChatSession:
        """Load a saved chat session by ID."""
        path = self._session_path(session_id)
        if not path.is_file():
            raise FileNotFoundError(f"Chat session not found: {session_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return ChatSession(
            id=str(data.get("id") or session_id),
            title=str(data.get("title") or session_id),
            created_at=str(data.get("created_at") or ""),
            updated_at=str(data.get("updated_at") or ""),
            messages=list(data.get("messages") or []),
        )

    def delete_sessions(self, session_ids: list[str]) -> list[str]:
        """Delete one or more chat sessions and return the IDs actually deleted."""
        deleted: list[str] = []
        for sid in session_ids:
            path = self._session_path(sid)
            if path.is_file():
                path.unlink()
                deleted.append(sid)
        return deleted

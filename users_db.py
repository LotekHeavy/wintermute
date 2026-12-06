"""SQLite-backed multi-user store with roles, profiles, and custom user prompts."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from auth import hash_password, verify_password

UserRole = Literal["admin", "user"]

_USERNAME_RE = re.compile(r"^[a-z0-9._-]{2,32}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass(frozen=True, slots=True)
class UserRecord:
    """Public user representation (never includes password_hash)."""

    id: int
    username: str
    email: str
    full_name: str
    role: UserRole
    custom_prompt: str
    is_active: bool
    created_at: str
    updated_at: str

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "username": self.username,
            "email": self.email,
            "full_name": self.full_name,
            "role": self.role,
            "custom_prompt": self.custom_prompt,
            "is_active": self.is_active,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _validate_username(username: str) -> str:
    clean = username.strip().lower()
    if not _USERNAME_RE.match(clean):
        raise ValueError(
            "Benutzername muss 2–32 Zeichen lang sein (a-z, 0-9, ., _, -)."
        )
    return clean


def _validate_email(email: str) -> str:
    clean = email.strip().lower()
    if clean and not _EMAIL_RE.match(clean):
        raise ValueError("Ungültige E-Mail-Adresse.")
    return clean


def _validate_password(password: str) -> str:
    if len(password) < 8:
        raise ValueError("Passwort muss mindestens 8 Zeichen lang sein.")
    return password


def _validate_prompt(prompt: str | None) -> str:
    clean = (prompt or "").strip()
    if len(clean) > 4000:
        raise ValueError("Individueller Prompt darf maximal 4000 Zeichen lang sein.")
    return clean


class UserStore:
    """Thread-safe SQLite user repository."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL DEFAULT '',
                    full_name TEXT NOT NULL DEFAULT '',
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'user')) DEFAULT 'user',
                    custom_prompt TEXT NOT NULL DEFAULT '',
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email_nonempty "
                "ON users(email) WHERE email <> ''"
            )

    @staticmethod
    def _row_to_user(row: sqlite3.Row) -> UserRecord:
        role_val: UserRole = "admin" if row["role"] == "admin" else "user"
        return UserRecord(
            id=int(row["id"]),
            username=str(row["username"]),
            email=str(row["email"] or ""),
            full_name=str(row["full_name"] or ""),
            role=role_val,
            custom_prompt=str(row["custom_prompt"] or ""),
            is_active=bool(row["is_active"]),
            created_at=str(row["created_at"]),
            updated_at=str(row["updated_at"]),
        )

    def bootstrap_admin(
        self,
        username: str,
        password_hash: str,
        email: str = "",
        full_name: str = "Administrator",
    ) -> None:
        """Seed initial admin user from .env when the users table is empty."""
        if not password_hash.strip():
            return
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM users").fetchone()
            if row and int(row["cnt"]) > 0:
                return
            clean_user = _validate_username(username)
            clean_email = _validate_email(email)
            now = _now_iso()
            conn.execute(
                """
                INSERT INTO users (
                    username, email, full_name, password_hash, role,
                    custom_prompt, is_active, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'admin', '', 1, ?, ?)
                """,
                (clean_user, clean_email, full_name.strip(), password_hash.strip(), now, now),
            )

    def authenticate(self, login_id: str, password: str) -> UserRecord | None:
        """Authenticate by username or email and return active UserRecord."""
        ident = login_id.strip().lower()
        if not ident or not password:
            return None
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username = ? OR (email <> '' AND email = ?) LIMIT 1",
                (ident, ident),
            ).fetchone()
        if row is None or not bool(row["is_active"]):
            return None
        if not verify_password(password, str(row["password_hash"])):
            return None
        return self._row_to_user(row)

    def get_by_id(self, user_id: int) -> UserRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE id = ?", (user_id,)
            ).fetchone()
        return self._row_to_user(row) if row is not None else None

    def list_users(self) -> list[UserRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM users ORDER BY CASE WHEN role='admin' THEN 0 ELSE 1 END, username ASC"
            ).fetchall()
        return [self._row_to_user(r) for r in rows]

    def create_user(
        self,
        username: str,
        password: str,
        email: str = "",
        full_name: str = "",
        role: UserRole = "user",
        custom_prompt: str = "",
        is_active: bool = True,
    ) -> UserRecord:
        clean_user = _validate_username(username)
        clean_email = _validate_email(email)
        clean_pwd = _validate_password(password)
        clean_prompt = _validate_prompt(custom_prompt)
        if role not in ("admin", "user"):
            raise ValueError("Ungültige Rolle.")
        now = _now_iso()
        pw_hash = hash_password(clean_pwd)
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    INSERT INTO users (
                        username, email, full_name, password_hash, role,
                        custom_prompt, is_active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_user,
                        clean_email,
                        full_name.strip(),
                        pw_hash,
                        role,
                        clean_prompt,
                        1 if is_active else 0,
                        now,
                        now,
                    ),
                )
                uid = int(cur.lastrowid)
        except sqlite3.IntegrityError as exc:
            raise ValueError("Benutzername oder E-Mail existiert bereits.") from exc
        created = self.get_by_id(uid)
        assert created is not None
        return created

    def update_account(
        self,
        user_id: int,
        full_name: str,
        email: str,
        custom_prompt: str,
    ) -> UserRecord:
        clean_email = _validate_email(email)
        clean_prompt = _validate_prompt(custom_prompt)
        now = _now_iso()
        try:
            with self._connect() as conn:
                cur = conn.execute(
                    """
                    UPDATE users
                    SET full_name = ?, email = ?, custom_prompt = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (full_name.strip(), clean_email, clean_prompt, now, user_id),
                )
                if cur.rowcount == 0:
                    raise FileNotFoundError("Benutzer nicht gefunden.")
        except sqlite3.IntegrityError as exc:
            raise ValueError("Diese E-Mail-Adresse wird bereits verwendet.") from exc
        updated = self.get_by_id(user_id)
        assert updated is not None
        return updated

    def change_password(
        self, user_id: int, current_password: str, new_password: str
    ) -> None:
        clean_new = _validate_password(new_password)
        with self._connect() as conn:
            row = conn.execute(
                "SELECT password_hash FROM users WHERE id = ?", (user_id,)
            ).fetchone()
            if row is None:
                raise FileNotFoundError("Benutzer nicht gefunden.")
            if not verify_password(current_password, str(row["password_hash"])):
                raise PermissionError("Aktuelles Passwort ist falsch.")
            conn.execute(
                "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                (hash_password(clean_new), _now_iso(), user_id),
            )

    def _active_admin_count(self, conn: sqlite3.Connection) -> int:
        row = conn.execute(
            "SELECT COUNT(*) AS cnt FROM users WHERE role = 'admin' AND is_active = 1"
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def admin_update_user(
        self,
        user_id: int,
        acting_user_id: int,
        email: str | None = None,
        full_name: str | None = None,
        role: UserRole | None = None,
        custom_prompt: str | None = None,
        is_active: bool | None = None,
        new_password: str | None = None,
    ) -> UserRecord:
        existing = self.get_by_id(user_id)
        if existing is None:
            raise FileNotFoundError("Benutzer nicht gefunden.")

        next_email = _validate_email(email) if email is not None else existing.email
        next_name = full_name.strip() if full_name is not None else existing.full_name
        next_role = role if role is not None else existing.role
        if next_role not in ("admin", "user"):
            raise ValueError("Ungültige Rolle.")
        next_prompt = (
            _validate_prompt(custom_prompt)
            if custom_prompt is not None
            else existing.custom_prompt
        )
        next_active = existing.is_active if is_active is None else bool(is_active)

        if user_id == acting_user_id and not next_active:
            raise ValueError("Du kannst deinen eigenen Account nicht deaktivieren.")
        if user_id == acting_user_id and next_role != "admin":
            raise ValueError("Du kannst dir selbst nicht die Admin-Rolle entziehen.")

        try:
            with self._connect() as conn:
                if existing.role == "admin" and existing.is_active and (
                    next_role != "admin" or not next_active
                ):
                    if self._active_admin_count(conn) <= 1:
                        raise ValueError("Der letzte aktive Admin kann nicht entfernt werden.")
                now = _now_iso()
                conn.execute(
                    """
                    UPDATE users
                    SET email = ?, full_name = ?, role = ?, custom_prompt = ?,
                        is_active = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        next_email,
                        next_name,
                        next_role,
                        next_prompt,
                        1 if next_active else 0,
                        now,
                        user_id,
                    ),
                )
                if new_password is not None and new_password != "":
                    clean_pwd = _validate_password(new_password)
                    conn.execute(
                        "UPDATE users SET password_hash = ?, updated_at = ? WHERE id = ?",
                        (hash_password(clean_pwd), now, user_id),
                    )
        except sqlite3.IntegrityError as exc:
            raise ValueError("Diese E-Mail-Adresse wird bereits verwendet.") from exc
        updated = self.get_by_id(user_id)
        assert updated is not None
        return updated

    def delete_user(self, user_id: int, acting_user_id: int) -> None:
        if user_id == acting_user_id:
            raise ValueError("Du kannst deinen eigenen Account nicht löschen.")
        existing = self.get_by_id(user_id)
        if existing is None:
            raise FileNotFoundError("Benutzer nicht gefunden.")
        with self._connect() as conn:
            if existing.role == "admin" and existing.is_active:
                if self._active_admin_count(conn) <= 1:
                    raise ValueError("Der letzte aktive Admin kann nicht gelöscht werden.")
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

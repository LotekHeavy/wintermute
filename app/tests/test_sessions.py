"""Unit tests for chat session persistence, auto-titling, listing, loading, and deletion."""

from __future__ import annotations

from pathlib import Path

import pytest

from wintermute.client import LLMServerUnavailableError, StreamStats
from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.sessions import SessionManager, format_display_datetime


def test_session_manager_save_list_load_and_delete(tmp_path: Path) -> None:
    mgr = SessionManager(tmp_path / "chats")

    s1 = mgr.save_session(
        messages=[{"role": "user", "content": "Erkläre Schweizer Mietrecht"}],
        title="Schweizer Mietrecht",
    )
    s2 = mgr.save_session(
        messages=[{"role": "user", "content": "Wie konfiguriere ich Apache2 auf Ubuntu?"}],
    )
    assert s2.title == "Wie konfiguriere ich Apache2 auf Ubuntu"

    listed = mgr.list_sessions()
    assert len(listed) == 2
    assert {s.id for s in listed} == {s1.id, s2.id}
    assert format_display_datetime(s1.created_at) != ""

    loaded = mgr.load_session(s1.id)
    assert loaded.title == "Schweizer Mietrecht"
    assert len(loaded.messages) == 1

    # Update preserves created_at and updates messages
    updated = mgr.save_session(
        messages=[
            {"role": "user", "content": "Erkläre Schweizer Mietrecht"},
            {"role": "assistant", "content": "Gerne."},
        ],
        session_id=s1.id,
    )
    assert updated.created_at == s1.created_at
    assert len(mgr.load_session(s1.id).messages) == 2

    # Multi-delete
    deleted = mgr.delete_sessions([s1.id, s2.id])
    assert set(deleted) == {s1.id, s2.id}
    assert mgr.list_sessions() == []


def test_session_manager_blocks_invalid_ids(tmp_path: Path) -> None:
    mgr = SessionManager(tmp_path / "chats")
    with pytest.raises(ValueError):
        mgr.load_session("../secret")
    with pytest.raises(ValueError):
        mgr.delete_sessions(["foo/bar"])


@pytest.mark.asyncio
async def test_core_save_chat_session_auto_title_and_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    async def _fake_chat(messages, decision, **kwargs):
        return (
            "RTX 5070 VRAM Analyse",
            "",
            StreamStats(ttft_ms=None, total_ms=5.0, completion_tokens=5, tokens_per_second=50.0),
        )

    monkeypatch.setattr(core.llm, "chat", _fake_chat)
    s1 = await core.save_chat_session(
        messages=[{"role": "user", "content": "Wieviel VRAM braucht Gemma 4 12B?"}]
    )
    assert s1.title == "RTX 5070 VRAM Analyse"

    async def _offline_chat(*args, **kwargs):
        raise LLMServerUnavailableError("offline")

    monkeypatch.setattr(core.llm, "chat", _offline_chat)
    s2 = await core.save_chat_session(
        messages=[{"role": "user", "content": "Hetzner Firewall Setup prüfen"}]
    )
    assert s2.title == "Hetzner Firewall Setup prüfen"

"""Unit tests for WintermuteCore system prompt loading and message merging."""

from __future__ import annotations

from pathlib import Path

import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore


def test_effective_system_prompt_fallback_and_override(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)

    # Fallback to config.yaml default when local file does not exist
    assert "You are Wintermute" in settings.effective_system_prompt

    # Override when system_prompt.local.txt exists
    local_file = settings.app_dir / "system_prompt.local.txt"
    local_file.write_text("Custom local Wintermute persona.", encoding="utf-8")
    assert settings.effective_system_prompt == "Custom local Wintermute persona."


@pytest.mark.asyncio
async def test_prepare_turn_merges_existing_system_message(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    (settings.app_dir / "system_prompt.local.txt").write_text(
        "Wintermute Persona.", encoding="utf-8"
    )
    core = WintermuteCore(settings=settings)

    prepared = await core.prepare_turn(
        messages=[
            {"role": "system", "content": "VS Code Continue instructions."},
            {"role": "user", "content": "Hallo"},
        ]
    )
    assert len(prepared.messages) == 2
    assert prepared.messages[0]["role"] == "system"
    assert "Wintermute Persona." in prepared.messages[0]["content"]
    assert "VS Code Continue instructions." in prepared.messages[0]["content"]


@pytest.mark.asyncio
async def test_prepare_turn_web_mode_auto_skips_local_question(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    called = False

    async def _fake_search(*args, **kwargs):
        nonlocal called
        called = True
        return []

    monkeypatch.setattr("wintermute.core.search_web", _fake_search)

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    prepared = await core.prepare_turn(
        messages=[{"role": "user", "content": "Erkläre Python Decorators."}],
        web_mode="auto",
    )
    assert called is False
    assert prepared.web_results == []


def test_slash_completer_commands_and_suboptions() -> None:
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.document import Document

    from wintermute.ui_theme import build_slash_completer

    completer = build_slash_completer()
    ev = CompleteEvent()

    rag_cmds = [c.text for c in completer.get_completions(Document("/rag"), ev)]
    assert "/rag" in rag_cmds
    assert "/rag-list" in rag_cmds
    assert "/rag-delete" in rag_cmds

    web_opts = [c.text for c in completer.get_completions(Document("/web "), ev)]
    assert web_opts == ["auto", "on", "off"]

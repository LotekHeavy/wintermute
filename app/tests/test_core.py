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



def test_extract_tool_sources_all_tools() -> None:
    import json
    from wintermute.core import _extract_tool_sources

    w1, r1 = _extract_tool_sources(
        "wikipedia",
        json.dumps({"ok": True, "found": True, "title": "Zumikon", "url": "https://de.wikipedia.org/wiki/Zumikon"}),
    )
    assert len(w1) == 1 and w1[0].url == "https://de.wikipedia.org/wiki/Zumikon" and not r1

    w2, _ = _extract_tool_sources(
        "swiss_gov_news",
        json.dumps({"ok": True, "items": [{"title": "Medienmitteilung", "url": "https://www.news.admin.ch/de/newnsb/abc"}]}),
    )
    assert len(w2) == 1 and w2[0].title == "Medienmitteilung"

    w3, _ = _extract_tool_sources(
        "swiss_geo",
        json.dumps({"ok": True, "results": [{"label": "Zumikon (ZH)", "map_url": "https://map.geo.admin.ch/#/map?center=2689400,1242950"}]}),
    )
    assert len(w3) == 1 and "map.geo.admin.ch" in w3[0].url

    w4, _ = _extract_tool_sources(
        "swiss_company",
        json.dumps({"ok": True, "companies": [{"name": "Migros", "zefix_url": "https://www.zefix.ch/de/search/entity/list/firm/1"}]}),
    )
    assert len(w4) == 1 and "zefix.ch" in w4[0].url

    w5, _ = _extract_tool_sources("swiss_transport", json.dumps({"ok": True}))
    assert len(w5) == 1 and w5[0].url == "https://transport.opendata.ch"

    w6, r6 = _extract_tool_sources(
        "search_local_rag",
        json.dumps([{"title": "Handbuch", "source": "docs/handbuch.pdf", "score": 0.9, "content": "..."}]),
    )
    assert not w6 and len(r6) == 1 and r6[0].title == "Handbuch"

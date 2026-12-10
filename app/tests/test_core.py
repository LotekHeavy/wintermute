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


@pytest.mark.asyncio
async def test_web_mode_auto_skips_preemptive_search_when_tools_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = 0

    async def _fake_search(*args, **kwargs):
        nonlocal calls
        calls += 1
        return []

    monkeypatch.setattr("wintermute.core.search_web", _fake_search)
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    await core.prepare_turn(
        messages=[{"role": "user", "content": "Wie ist das Wetter heute?"}],
        web_mode="auto",
        tools_enabled=True,
    )
    assert calls == 0

    await core.prepare_turn(
        messages=[{"role": "user", "content": "Wie ist das Wetter heute?"}],
        web_mode="auto",
        tools_enabled=False,
    )
    assert calls == 1

    await core.prepare_turn(
        messages=[{"role": "user", "content": "Wie ist das Wetter heute?"}],
        web_mode="on",
        tools_enabled=True,
    )
    assert calls == 2


@pytest.mark.asyncio
async def test_prepare_turn_includes_rag_tags_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    monkeypatch.setattr(
        "wintermute.core.list_tags",
        lambda _path: [{"tag": "security", "count": 12}, {"tag": "python", "count": 5}],
    )
    core = WintermuteCore(settings=settings)
    prepared = await core.prepare_turn(messages=[{"role": "user", "content": "Hallo"}])
    sys_content = prepared.messages[0]["content"]
    assert "Local RAG tags: security (12), python (5)." in sys_content


@pytest.mark.asyncio
async def test_run_agent_turn_parallel_execution_dedup_and_think_escalation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    import json
    import time

    from wintermute.client import ChatChunk, StreamStats

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    round_num = 0
    seen_tools_per_round: list[list[str]] = []

    async def _fake_stream_chat(messages, decision, max_tokens=None, temperature=None, tools=None):
        nonlocal round_num
        round_num += 1
        if tools:
            seen_tools_per_round.append([t["function"]["name"] for t in tools])

        stats = StreamStats(ttft_ms=10.0, total_ms=20.0, completion_tokens=5, tokens_per_second=100.0)
        if round_num == 1:
            yield ChatChunk(
                tool_calls=[
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": json.dumps({"location": "Bern"})},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "swiss_transport", "arguments": json.dumps({"from_station": "Zumikon", "to_station": "Bern"})},
                    },
                ],
                stats=stats,
            )
        elif round_num == 2:
            # Duplicate call should be guarded without re-executing
            yield ChatChunk(
                tool_calls=[
                    {
                        "id": "call_3",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": json.dumps({"location": "Bern"})},
                    }
                ],
                stats=stats,
            )
        else:
            yield ChatChunk(content="Zug fährt um 10:02, Wetter in Bern ist sonnig.", stats=stats)

    monkeypatch.setattr(core.llm, "stream_chat", _fake_stream_chat)

    exec_counts: dict[str, int] = {"get_weather": 0, "swiss_transport": 0}

    async def _fake_execute(self, name: str, arguments: dict):
        exec_counts[name] = exec_counts.get(name, 0) + 1
        await asyncio.sleep(0.15)
        return json.dumps({"ok": True, "tool": name})

    monkeypatch.setattr("wintermute.tools.local_tools.ToolRegistry.execute", _fake_execute)

    t0 = time.perf_counter()
    res = await core.run_agent_turn(
        messages=[{"role": "user", "content": "Wann fährt der nächste Zug nach Bern und wie wird das Wetter dort?"}],
        force_mode="auto",
        web_mode="auto",
    )
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.28, f"Expected parallel execution < 0.28s, took {elapsed:.3f}s"
    assert exec_counts["get_weather"] == 1
    assert exec_counts["swiss_transport"] == 1
    assert len(res.tool_events) == 3
    assert "duplicate_call" in res.tool_events[2].result_preview
    assert res.prepared.decision.mode == "think"
    assert res.prepared.decision.reason.startswith("multi_tool:")
    assert "get_weather" in seen_tools_per_round[0]
    assert "swiss_transport" in seen_tools_per_round[0]

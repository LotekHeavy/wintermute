"""Tests for dynamic ToolRouter, MCP tool discovery cache, and first-class MCP schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wintermute.config import MCPServerConfig, Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.mcp_ext_client import ExternalMCPManager, ExternalMCPTool
from wintermute.tool_router import ToolRouter
from wintermute.tools.local_tools import ToolRegistry


def _make_sample_tools(tmp_path: Path) -> list[dict[str, Any]]:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        zefix_api_username="u",
        zefix_api_password="p",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    return ToolRegistry(core).openai_tools()


def _names(selection_tools: list[dict[str, Any]]) -> list[str]:
    return [str(t["function"]["name"]) for t in selection_tools]


def test_single_domain_tool_selection(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)
    router = ToolRouter(embedder=None, semantic_enabled=False)

    cases = [
        ("Wie wird das Wetter morgen in Zürich?", "get_weather"),
        ("Wann fährt der nächste Zug von Zumikon nach Bern?", "swiss_transport"),
        ("Wie hoch liegt das Matterhorn in m ü. M.?", "swiss_geo"),
        ("Suche die UID der Migros im Handelsregister Zefix", "swiss_company"),
        ("Welche neuen Medienmitteilungen hat der Bundesrat heute publiziert?", "swiss_gov_news"),
        ("Wer war Gottfried Keller? Schau auf Wikipedia nach.", "wikipedia"),
        ("Berechne 17.5% von 2480", "python_calc"),
        ("Fasse mir diese Webseite zusammen: https://example.com/news", "fetch_webpage"),
        ("Wie hoch ist aktuell meine RTX GPU VRAM Auslastung?", "get_system_metrics"),
    ]
    for query, expected_tool in cases:
        sel = router.select_tools(query, tools, max_tools=6)
        selected = _names(sel.tools)
        assert expected_tool in selected, f"Expected {expected_tool} for '{query}', got {selected}"
        assert len(selected) <= 6


def test_multi_domain_tool_selection(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)
    router = ToolRouter(embedder=None, semantic_enabled=False)

    sel = router.select_tools(
        "Wann fährt der nächste Zug nach Bern und wie wird das Wetter dort?",
        tools,
        max_tools=6,
    )
    selected = _names(sel.tools)
    assert "swiss_transport" in selected
    assert "get_weather" in selected
    assert "web_search" in selected
    assert "transport" in sel.matched_domains
    assert "weather" in sel.matched_domains
    assert len(sel.matched_domains) >= 2


def test_followup_continuity(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)
    router = ToolRouter(embedder=None, semantic_enabled=False)

    sel = router.select_tools(
        "Und wie sieht es übermorgen aus?",
        tools,
        max_tools=6,
        previous_user_query="Wie ist das Wetter in Zumikon?",
    )
    assert "get_weather" in _names(sel.tools)


def test_plain_chat_uses_minimal_baseline(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)
    router = ToolRouter(embedder=None, semantic_enabled=False)

    sel = router.select_tools(
        "Erkläre mir den Unterschied zwischen List und Tuple in Python.",
        tools,
        max_tools=6,
    )
    selected = _names(sel.tools)
    assert len(selected) <= 3
    assert set(selected) == {"search_local_rag", "web_search", "python_calc"}
    assert sel.matched_domains == ()


def test_rag_tag_and_rss_feed_boost(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)
    router = ToolRouter(embedder=None, semantic_enabled=False)

    sel_rag = router.select_tools(
        "Was steht über wireguard in meinen Notizen?",
        tools,
        rag_tags=["wireguard", "security"],
    )
    assert "search_local_rag" in _names(sel_rag.tools)

    sel_rss = router.select_tools(
        "Was gibt es bei srf-news?",
        tools,
        rss_feed_names=["srf-news"],
    )
    assert "fetch_rss_feeds" in _names(sel_rss.tools)


def test_semantic_routing_boost_with_stub_embedder(tmp_path: Path) -> None:
    tools = _make_sample_tools(tmp_path)

    class _StubEmbedder:
        def is_available_locally(self) -> bool:
            return True

        def embed_texts(self, texts: list[str], use_gpu: bool = False) -> list[list[float]]:
            vecs: list[list[float]] = []
            for txt in texts:
                low = txt.lower()
                if "swisstopo" in low or "wanderkarte" in low:
                    vecs.append([1.0, 0.0, 0.0])
                else:
                    vecs.append([0.0, 1.0, 0.0])
            return vecs

    router = ToolRouter(embedder=_StubEmbedder(), semantic_enabled=True)  # type: ignore[arg-type]
    sel = router.select_tools("Zeig mir eine Wanderkarte", tools, max_tools=6)
    assert "swiss_geo" in _names(sel.tools)


@pytest.mark.asyncio
async def test_mcp_cached_discovery_and_first_class_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mgr = ExternalMCPManager(
        [MCPServerConfig(name="opencaselaw", url="https://mcp.opencaselaw.ch", enabled=True)]
    )
    list_calls = 0

    async def _fake_list_all() -> tuple[list[ExternalMCPTool], dict[str, str]]:
        nonlocal list_calls
        list_calls += 1
        return [
            ExternalMCPTool(
                server_name="opencaselaw",
                name="search_cases",
                description="Search Swiss Federal Supreme Court (BGE) decisions",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            )
        ], {}

    monkeypatch.setattr(mgr, "list_all_tools", _fake_list_all)
    t1 = await mgr.get_cached_tools(ttl_seconds=300.0)
    t2 = await mgr.get_cached_tools(ttl_seconds=300.0)
    assert len(t1) == 1 and len(t2) == 1
    assert list_calls == 1

    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(
            mcp_servers=[
                MCPServerConfig(name="opencaselaw", url="https://mcp.opencaselaw.ch", enabled=True)
            ]
        ),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    core.mcp_manager = mgr

    dispatched: list[tuple[str, str, dict[str, Any]]] = []

    async def _fake_call(server_name: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        dispatched.append((server_name, tool_name, arguments))
        return {"ok": True, "server": server_name, "tool": tool_name, "output": "BGE 145 III 1"}

    monkeypatch.setattr(mgr, "call_tool", _fake_call)

    registry = ToolRegistry(core)
    all_tools = await registry.openai_tools_with_mcp(ttl_seconds=300.0)
    all_names = _names(all_tools)
    assert "mcp__opencaselaw__search_cases" in all_names
    assert "call_external_mcp" not in all_names

    router = ToolRouter(embedder=None, semantic_enabled=False)
    sel = router.select_tools("Suche BGE Urteile zum Arbeitsrecht", all_tools, max_tools=6)
    assert "mcp__opencaselaw__search_cases" in _names(sel.tools)

    out_str = await registry.execute("mcp__opencaselaw__search_cases", {"query": "Arbeitsrecht"})
    out = json.loads(out_str)
    assert out["ok"] is True
    assert dispatched == [("opencaselaw", "search_cases", {"query": "Arbeitsrecht"})]

"""Unit tests for single-slot BackgroundJobManager."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from wintermute.client import StreamStats
from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import AgentTurnResult, PreparedTurn, WintermuteCore
from wintermute.jobs import BackgroundJobManager
from wintermute.router import RouteDecision


@pytest.mark.asyncio
async def test_single_slot_limit_and_auto_save(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)
    gate = asyncio.Event()

    async def _fake_run_agent_turn(messages, **kwargs):
        await gate.wait()
        decision = RouteDecision(
            mode="fast", temperature=0.15, enable_thinking=False, reason="test"
        )
        prepared = PreparedTurn(
            messages=messages, decision=decision, rag_chunks=[], web_results=[]
        )
        stats = StreamStats(
            ttft_ms=10.0, total_ms=20.0, completion_tokens=5, tokens_per_second=50.0
        )
        return AgentTurnResult(
            prepared=prepared,
            content="Background answer ready.",
            reasoning="",
            stats=stats,
        )

    async def _fake_title(messages):
        return "BG Test Result"

    monkeypatch.setattr(core, "run_agent_turn", _fake_run_agent_turn)
    monkeypatch.setattr(core, "generate_chat_title", _fake_title)

    mgr = BackgroundJobManager(core)
    j1 = mgr.start_agent_job("Analyze Hetzner backup")
    assert j1.status == "running"

    # Second concurrent job must be rejected
    with pytest.raises(RuntimeError, match="Background slot busy"):
        mgr.start_agent_job("Another concurrent task")

    gate.set()
    await asyncio.sleep(0.05)

    assert j1.status == "done"
    assert j1.saved_session_id != ""
    loaded = core.sessions.load_session(j1.saved_session_id)
    assert loaded.title == "BG Test Result"
    assert loaded.messages[-1]["content"] == "Background answer ready."


@pytest.mark.asyncio
async def test_cancel_running_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    async def _slow_ingest(*args, **kwargs):
        await asyncio.sleep(10.0)

    monkeypatch.setattr(core, "ingest_web_resources", _slow_ingest)
    mgr = BackgroundJobManager(core)
    job = mgr.start_ingest_job("https://example.com/tgz/")
    await asyncio.sleep(0.02)

    assert mgr.cancel_running() is True
    await asyncio.sleep(0.05)
    assert job.status == "cancelled"

"""Unit tests for local autonomous tools, security guards, and agent loop."""

from __future__ import annotations

from pathlib import Path

import pytest

from wintermute.client import StreamStats
from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.tools.local_tools import (
    get_system_metrics,
    list_local_dir,
    python_calc,
    read_local_file,
)


def test_python_calc_safe_and_blocks_unsafe() -> None:
    assert python_calc("123 * 456") == "56088"
    assert float(python_calc("sqrt(144) + round(3.6)")) == 16.0

    with pytest.raises(ValueError):
        python_calc("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        python_calc("2 ** 5000")


def test_local_file_and_dir_block_secrets_and_traversal(tmp_path: Path) -> None:
    (tmp_path / "app").mkdir(parents=True)
    (tmp_path / "app" / "notes.txt").write_text("hello wintermute", encoding="utf-8")
    (tmp_path / "app" / ".env").write_text("API_BEARER_TOKEN=secret", encoding="utf-8")
    (tmp_path / "app" / "system_prompt.local.txt").write_text("private", encoding="utf-8")

    assert read_local_file(tmp_path, "app/notes.txt") == "hello wintermute"
    entries = list_local_dir(tmp_path, "app")
    assert "notes.txt" in entries
    assert ".env" not in entries
    assert "system_prompt.local.txt" not in entries

    with pytest.raises(PermissionError):
        read_local_file(tmp_path, "app/.env")
    with pytest.raises(PermissionError):
        read_local_file(tmp_path, "app/system_prompt.local.txt")
    with pytest.raises(ValueError):
        read_local_file(tmp_path, "../outside.txt")


def test_get_system_metrics_returns_cpu_and_ram() -> None:
    metrics = get_system_metrics()
    assert metrics["cpu_threads"] >= 1
    assert "total_gb" in metrics["ram"]


@pytest.mark.asyncio
async def test_run_agent_turn_executes_tool_call_and_synthesizes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    core = WintermuteCore(settings=settings)

    calls = 0

    async def _fake_chat_with_tools(messages, decision, tools, **kwargs):
        nonlocal calls
        calls += 1
        stats = StreamStats(ttft_ms=None, total_ms=10.0, completion_tokens=15, tokens_per_second=100.0)
        if calls == 1:
            return (
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "python_calc",
                                "arguments": '{"expression": "21 * 2"}',
                            },
                        }
                    ],
                },
                stats,
            )
        return (
            {"role": "assistant", "content": "Das Ergebnis ist 42."},
            stats,
        )

    monkeypatch.setattr(core.llm, "chat_with_tools", _fake_chat_with_tools)

    res = await core.run_agent_turn(
        messages=[{"role": "user", "content": "Berechne 21 * 2"}],
        enable_tools=True,
    )
    assert calls == 2
    assert len(res.tool_events) == 1
    assert res.tool_events[0].name == "python_calc"
    assert "42" in res.content

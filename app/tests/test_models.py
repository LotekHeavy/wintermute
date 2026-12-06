"""Unit tests for dynamic GGUF model discovery and runtime switching."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.models import ModelManager, ModelSwitchInProgressError, _MODEL_SWITCH_LOCK


def _make_settings(tmp_path: Path, llama_model_path: str = "") -> Settings:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        llama_model_path=llama_model_path,
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    return settings


def test_empty_models_dir_fallback(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    mgr = ModelManager(settings)
    assert mgr.list_models() == []
    assert mgr.get_active_filename() is None
    assert mgr.get_active_model_path() is None
    assert mgr.get_active_display_name() == "gemma-4-12b"


def test_deterministic_default_with_multiple_gemma_ggufs(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    # Place uncensored model alphabetically before standard gemma-4-12b-it-qat-q4_0.gguf
    uncensored = settings.models_dir / "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
    standard = settings.models_dir / "gemma-4-12b-it-qat-q4_0.gguf"
    uncensored.write_bytes(b"uncensored")
    standard.write_bytes(b"standard")

    mgr = ModelManager(settings)
    models = mgr.list_models()
    assert len(models) == 2

    by_id = {m.id: m for m in models}
    assert by_id["gemma-4-12b-it-qat-q4_0.gguf"].is_default is True
    assert by_id["gemma-4-12b-it-qat-q4_0.gguf"].is_active is True
    assert by_id["Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"].is_default is False
    assert by_id["Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"].is_active is False
    assert mgr.get_active_display_name() == "gemma-4-12b-it-qat-q4_0"


def test_env_llama_model_path_overrides_default(tmp_path: Path) -> None:
    uncensored = tmp_path / "models" / "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
    settings = _make_settings(tmp_path, llama_model_path=str(uncensored))
    standard = settings.models_dir / "gemma-4-12b-it-qat-q4_0.gguf"
    uncensored.write_bytes(b"uncensored")
    standard.write_bytes(b"standard")

    mgr = ModelManager(settings)
    assert mgr.get_active_filename() == uncensored.name
    by_id = {m.id: m for m in mgr.list_models()}
    assert by_id[uncensored.name].is_default is True
    assert by_id[standard.name].is_default is False


def test_validate_model_id_blocks_traversal_and_non_gguf(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    (settings.models_dir / "gemma-4-12b-it-qat-q4_0.gguf").write_bytes(b"ok")
    (settings.models_dir / "notes.txt").write_text("not a model", encoding="utf-8")
    (tmp_path / "secret.gguf").write_bytes(b"outside")

    mgr = ModelManager(settings)
    with pytest.raises(ValueError):
        mgr.validate_model_id("../secret.gguf")
    with pytest.raises(ValueError):
        mgr.validate_model_id("sub/model.gguf")
    with pytest.raises(ValueError):
        mgr.validate_model_id("notes.txt")
    with pytest.raises(FileNotFoundError):
        mgr.validate_model_id("missing.gguf")

    resolved = mgr.validate_model_id("gemma-4-12b-it-qat-q4_0")
    assert resolved.name == "gemma-4-12b-it-qat-q4_0.gguf"


@pytest.mark.asyncio
async def test_switch_model_persists_state_and_prevents_concurrent_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    standard = settings.models_dir / "gemma-4-12b-it-qat-q4_0.gguf"
    uncensored = settings.models_dir / "Gemma4-12B-QAT-Uncensored-HauhauCS-Balanced-Q4_K_M.gguf"
    standard.write_bytes(b"standard")
    uncensored.write_bytes(b"uncensored")

    restarted_paths: list[Path] = []

    def _fake_restart(self: ModelManager, model_path: Path) -> None:
        restarted_paths.append(model_path)

    monkeypatch.setattr(ModelManager, "_restart_llama_server", _fake_restart)

    mgr = ModelManager(settings)
    switched = await mgr.switch_model(uncensored.name)
    assert switched.id == uncensored.name
    assert switched.is_active is True
    assert restarted_paths == [uncensored.resolve()]
    assert mgr.get_active_filename() == uncensored.name

    # Re-instantiating ModelManager reads persisted active_model.json
    mgr2 = ModelManager(settings)
    assert mgr2.get_active_filename() == uncensored.name

    # Concurrent swap while lock is held raises ModelSwitchInProgressError
    await _MODEL_SWITCH_LOCK.acquire()
    try:
        with pytest.raises(ModelSwitchInProgressError):
            await mgr2.switch_model(standard.name)
    finally:
        _MODEL_SWITCH_LOCK.release()


def test_restart_llama_server_avoids_pipe_capture_and_reports_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess

    settings = _make_settings(tmp_path)
    settings.app_dir.mkdir(parents=True, exist_ok=True)
    settings.start_script_path.write_text("# stub", encoding="utf-8")
    model = settings.models_dir / "gemma-4-12b-it-qat-q4_0.gguf"
    model.write_bytes(b"ok")

    captured_kwargs: dict[str, object] = {}

    class _FakeProc:
        returncode = 0

    def _fake_run(cmd, **kwargs):
        captured_kwargs.update(kwargs)
        return _FakeProc()

    monkeypatch.setattr(subprocess, "run", _fake_run)
    mgr = ModelManager(settings)
    mgr._restart_llama_server(model)

    assert not captured_kwargs.get("capture_output")
    assert captured_kwargs.get("stdout") != subprocess.PIPE
    assert captured_kwargs.get("stderr") != subprocess.PIPE

    class _FailProc:
        returncode = 1

    def _fake_fail(cmd, **kwargs):
        stdout_fh = kwargs.get("stdout")
        if stdout_fh is not None and hasattr(stdout_fh, "write"):
            stdout_fh.write("simulated restart error")
        return _FailProc()

    monkeypatch.setattr(subprocess, "run", _fake_fail)
    with pytest.raises(RuntimeError, match="simulated restart error"):
        mgr._restart_llama_server(model)

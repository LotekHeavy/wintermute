"""Dynamic GGUF model discovery, state tracking, and runtime server switching."""

from __future__ import annotations

import asyncio
import fnmatch
import json
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from wintermute.config import Settings, resolve_safe_path


class ModelSwitchInProgressError(RuntimeError):
    """Raised when a model switch is requested while another switch is already running."""


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Metadata for a discovered local GGUF model."""

    id: str
    name: str
    path: str
    size_bytes: int
    size_gib: float
    is_default: bool
    is_active: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize model metadata for JSON APIs."""
        return {
            "id": self.id,
            "name": self.name,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "size_gib": self.size_gib,
            "is_default": self.is_default,
            "is_active": self.is_active,
        }


@dataclass(slots=True)
class ModelSwitchState:
    """Process-wide state of an ongoing or recent model switch."""

    switching: bool = False
    target_model: str | None = None
    last_error: str | None = None


_MODEL_SWITCH_LOCK = asyncio.Lock()
_SWITCH_STATE = ModelSwitchState()


class ModelManager:
    """Discover GGUF models in D:\\Wintermute\\models and manage active selection."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def _discover_gguf_files(self) -> list[Path]:
        models_dir = self._settings.models_dir
        if not models_dir.exists():
            return []
        return sorted(
            (p for p in models_dir.glob("*.gguf") if p.is_file()),
            key=lambda p: p.name.lower(),
        )

    def _resolve_default_filename(self, files: list[Path]) -> str | None:
        if not files:
            return None

        by_name_lower = {p.name.lower(): p.name for p in files}

        # 1. Explicit LLAMA_MODEL_PATH in .env
        env_model = self._settings.llama_model_path.strip()
        if env_model:
            env_path = Path(env_model)
            if env_path.name.lower() in by_name_lower:
                return by_name_lower[env_path.name.lower()]

        # 2. Configured default_model in config.yaml
        cfg_default = self._settings.yaml_config.llm.default_model.strip()
        if cfg_default and cfg_default.lower() in by_name_lower:
            return by_name_lower[cfg_default.lower()]

        # 3. Standard Gemma 4 12B IT pattern
        for p in files:
            if fnmatch.fnmatch(p.name.lower(), "*gemma-4-12b-it*.gguf"):
                return p.name

        # 4. Generic Gemma 4 12B pattern
        for p in files:
            if fnmatch.fnmatch(p.name.lower(), "*gemma*4*12b*.gguf"):
                return p.name

        # 5. First available GGUF
        return files[0].name

    def _read_state(self) -> str | None:
        state_path = self._settings.active_model_state_path
        if not state_path.is_file():
            return None
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if isinstance(raw, dict):
            val = raw.get("active_model")
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    def _write_state(self, filename: str) -> None:
        state_path = self._settings.active_model_state_path
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_model": filename,
            "updated_at": datetime.now(UTC).isoformat(),
        }
        tmp_path = state_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(state_path)

    def get_active_filename(self) -> str | None:
        """Return the filename of the currently active GGUF model, or None if none exist."""
        files = self._discover_gguf_files()
        if not files:
            return None
        by_name_lower = {p.name.lower(): p.name for p in files}
        persisted = self._read_state()
        if persisted and persisted.lower() in by_name_lower:
            return by_name_lower[persisted.lower()]
        return self._resolve_default_filename(files)

    def get_active_model_path(self) -> Path | None:
        """Return the resolved Path of the currently active GGUF model, or None."""
        filename = self.get_active_filename()
        if not filename:
            return None
        return resolve_safe_path(self._settings.models_dir, filename)

    def get_active_display_name(self) -> str:
        """Return the active model stem, falling back to config.yaml model_alias."""
        filename = self.get_active_filename()
        if filename:
            return Path(filename).stem
        return self._settings.yaml_config.llm.model_alias

    def list_models(self) -> list[ModelInfo]:
        """Return all discovered GGUF models with default and active flags."""
        files = self._discover_gguf_files()
        if not files:
            return []
        default_name = self._resolve_default_filename(files)
        active_name = self.get_active_filename()
        result: list[ModelInfo] = []
        for path in files:
            size_bytes = path.stat().st_size
            result.append(
                ModelInfo(
                    id=path.name,
                    name=path.stem,
                    path=str(path.resolve()),
                    size_bytes=size_bytes,
                    size_gib=round(size_bytes / (1024**3), 2),
                    is_default=(path.name == default_name),
                    is_active=(path.name == active_name),
                )
            )
        return result

    def validate_model_id(self, model_id: str) -> Path:
        """Validate a model filename or stem against models_dir and return its Path."""
        cleaned = model_id.strip()
        if not cleaned:
            raise ValueError("Model identifier must not be empty.")
        if "/" in cleaned or "\\" in cleaned or ".." in cleaned:
            raise ValueError(f"Invalid model identifier: '{model_id}'")

        models_dir = self._settings.models_dir
        if cleaned.lower().endswith(".gguf"):
            candidate_name = cleaned
        else:
            direct = resolve_safe_path(models_dir, cleaned)
            if direct.is_file() and direct.suffix.lower() != ".gguf":
                raise ValueError(f"Only .gguf model files are supported: '{cleaned}'")
            candidate_name = f"{cleaned}.gguf"

        resolved = resolve_safe_path(models_dir, candidate_name)
        if resolved.suffix.lower() != ".gguf":
            raise ValueError(f"Only .gguf model files are supported: '{candidate_name}'")
        if not resolved.is_file():
            raise FileNotFoundError(f"Model not found: '{candidate_name}'")
        return resolved

    def get_switch_state(self) -> dict[str, Any]:
        """Return the current process-wide model switch status."""
        return {
            "switching": _SWITCH_STATE.switching,
            "target_model": _SWITCH_STATE.target_model,
            "last_error": _SWITCH_STATE.last_error,
        }

    def _restart_llama_server(self, model_path: Path) -> None:
        script_path = self._settings.start_script_path
        if not script_path.is_file():
            raise FileNotFoundError(f"start_server.ps1 not found at: {script_path}")

        self._settings.logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = self._settings.logs_dir / "model-switch.log"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(script_path),
                    "-Action",
                    "restart",
                    "-ModelPath",
                    str(model_path),
                ],
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
                timeout=90,
                check=False,
            )
        if proc.returncode != 0:
            detail = f"exit code {proc.returncode}"
            try:
                tail = log_path.read_text(encoding="utf-8", errors="replace").strip()
                if tail:
                    detail = tail[-600:]
            except OSError:
                pass
            raise RuntimeError(f"llama-server restart failed: {detail}")

    async def switch_model(self, model_id: str) -> ModelInfo:
        """Restart llama-server.exe with the selected GGUF model and persist state."""
        target_path = self.validate_model_id(model_id)
        if _MODEL_SWITCH_LOCK.locked():
            raise ModelSwitchInProgressError(
                f"Model switch already in progress (target: {_SWITCH_STATE.target_model or 'unknown'})."
            )

        async with _MODEL_SWITCH_LOCK:
            _SWITCH_STATE.switching = True
            _SWITCH_STATE.target_model = target_path.stem
            _SWITCH_STATE.last_error = None
            try:
                await asyncio.to_thread(self._restart_llama_server, target_path)
                self._write_state(target_path.name)
                for info in self.list_models():
                    if info.id == target_path.name:
                        return info
                raise FileNotFoundError(f"Switched model disappeared: {target_path.name}")
            except Exception as exc:
                _SWITCH_STATE.last_error = str(exc)
                raise
            finally:
                _SWITCH_STATE.switching = False
                _SWITCH_STATE.target_model = None

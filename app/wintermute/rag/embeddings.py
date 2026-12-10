"""CPU-first embedding engine with isolated subprocess GPU mode."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv


class EmbeddingEngine:
    """Computes embeddings on CPU by default or via isolated CUDA subprocess."""

    def __init__(
        self,
        model_name: str,
        cache_dir: Path,
        tmp_dir: Path | None = None,
    ) -> None:
        self._model_name = model_name
        self._cache_dir = cache_dir
        self._tmp_dir = tmp_dir or (cache_dir.parent / ".tmp_embed")
        self._cpu_model: Any | None = None

    def is_available_locally(self) -> bool:
        """Return True if CPU model is loaded or cached locally without downloading."""
        if self._cpu_model is not None:
            return True
        if self._cache_dir.is_dir():
            try:
                return any(self._cache_dir.iterdir())
            except OSError:
                return False
        return False

    def _get_cpu_model(self) -> Any:
        if self._cpu_model is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            env_path = Path(__file__).resolve().parents[2] / ".env"
            if env_path.is_file():
                load_dotenv(env_path, override=False)

            from fastembed import TextEmbedding

            self._cache_dir.mkdir(parents=True, exist_ok=True)
            self._cpu_model = TextEmbedding(
                model_name=self._model_name,
                cache_dir=str(self._cache_dir),
                providers=["CPUExecutionProvider"],
            )
        return self._cpu_model

    def embed_texts(self, texts: list[str], use_gpu: bool = False) -> list[list[float]]:
        """Embed a batch of texts on CPU (default) or isolated GPU subprocess."""
        if not texts:
            return []
        if use_gpu:
            return self._embed_in_gpu_subprocess(texts)

        model = self._get_cpu_model()
        return [vec.tolist() for vec in model.embed(texts)]

    def embed_query(self, query: str) -> list[float]:
        """Embed a single search query on CPU (never interrupts llama-server)."""
        vectors = self.embed_texts([query], use_gpu=False)
        return vectors[0]

    def _embed_in_gpu_subprocess(self, texts: list[str]) -> list[list[float]]:
        """Run embedding on RTX 5070 in a short-lived subprocess so VRAM frees on exit."""
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex
        input_path = self._tmp_dir / f"{job_id}_in.json"
        output_path = self._tmp_dir / f"{job_id}_out.json"
        try:
            input_path.write_text(json.dumps(texts), encoding="utf-8")
            cmd = [
                sys.executable,
                "-m",
                "wintermute.rag.gpu_embed_worker",
                "--model",
                self._model_name,
                "--cache-dir",
                str(self._cache_dir),
                "--input",
                str(input_path),
                "--output",
                str(output_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    "GPU embedding worker failed: "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )
            return json.loads(output_path.read_text(encoding="utf-8"))
        finally:
            input_path.unlink(missing_ok=True)
            output_path.unlink(missing_ok=True)

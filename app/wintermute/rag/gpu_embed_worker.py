"""Isolated subprocess worker for CUDA GPU embeddings (--gpu-embed)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description="Wintermute isolated GPU embedder")
    parser.add_argument("--model", required=True)
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    import onnxruntime as ort

    providers = ort.get_available_providers()
    if "CUDAExecutionProvider" not in providers:
        raise RuntimeError(
            "CUDAExecutionProvider is not available in onnxruntime. "
            f"Available providers: {providers}. "
            "Install onnxruntime-gpu matching your CUDA runtime to use --gpu-embed."
        )

    from fastembed import TextEmbedding

    texts = json.loads(Path(args.input).read_text(encoding="utf-8"))
    model = TextEmbedding(
        model_name=args.model,
        cache_dir=args.cache_dir,
        providers=["CUDAExecutionProvider"],
    )
    vectors = [vec.tolist() for vec in model.embed(texts)]
    Path(args.output).write_text(json.dumps(vectors), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

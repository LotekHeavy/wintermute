"""Integration tests for local Hybrid RAG (sqlite-vec + FTS5 + incremental indexer)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.rag.indexer import DocumentIndexer, chunk_text
from wintermute.rag.retriever import HybridRetriever


class _FakeEmbedder:
    """Deterministic lightweight 384-dim embedder for fast offline tests."""

    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        vals = [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(384)]
        return vals

    def embed_texts(self, texts: list[str], use_gpu: bool = False) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_chunk_text_with_overlap() -> None:
    text = ("Alpha beta gamma delta. " * 40).strip()
    chunks = chunk_text(text, chunk_size=120, chunk_overlap=30)
    assert len(chunks) > 2
    assert all(len(c) <= 120 for c in chunks)


def test_incremental_ingest_and_hybrid_search(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)

    html_file = settings.docs_dir / "vertrag.html"
    html_file.write_text(
        "<html><head><title>Kaufvertrag</title></head>"
        "<body><h1>Gewährleistung</h1><p>Die Gewährleistungsfrist beträgt 24 Monate.</p></body></html>",
        encoding="utf-8",
    )
    xml_file = settings.docs_dir / "notes.xml"
    xml_file.write_text(
        "<doc><title>Architektur</title><body>sqlite-vec und FTS5 Hybrid Search</body></doc>",
        encoding="utf-8",
    )
    md_file = settings.docs_dir / "runbook.md"
    md_file.write_text(
        "# Hetzner Server Runbook\n\nApache2 und MariaDB auf Ubuntu 26.04 LTS.\n",
        encoding="utf-8",
    )
    txt_file = settings.docs_dir / "todo.txt"
    txt_file.write_text("Backup Check jeden Sonntag mit BorgBackup.", encoding="utf-8")

    embedder = _FakeEmbedder()
    indexer = DocumentIndexer(settings, embedder)  # type: ignore[arg-type]

    report1 = indexer.ingest(use_gpu=False)
    assert report1.indexed == 4
    assert report1.deleted == 0
    assert report1.errors == []

    # Second run skips unchanged files
    report2 = indexer.ingest(use_gpu=False)
    assert report2.indexed == 0
    assert report2.skipped == 4

    # Hybrid search finds expected document
    retriever = HybridRetriever(settings, embedder)  # type: ignore[arg-type]
    hits = retriever.search("Gewährleistungsfrist", top_k=3)
    assert len(hits) >= 1
    assert any("24 Monate" in h.content for h in hits)

    md_hits = retriever.search("Hetzner Server Runbook", top_k=3)
    assert any("Apache2" in h.content for h in md_hits)

    # Deleting file removes it on next ingest
    xml_file.unlink()
    report3 = indexer.ingest(use_gpu=False)
    assert report3.deleted == 1

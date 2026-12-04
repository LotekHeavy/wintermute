"""Integration tests for local Hybrid RAG (sqlite-vec + FTS5 + incremental indexer)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.rag.db import delete_documents_by_ids, list_documents
from wintermute.rag.indexer import DocumentIndexer, chunk_text, clean_embedded_blobs
from wintermute.rag.retriever import HybridRetriever
from wintermute.rag.web_ingest import WebIngestor
from wintermute.tools.web_search import FetchedPage, extract_internal_links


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

    # List & delete by ID
    docs = list_documents(settings.rag_db_path)
    assert len(docs) == 3
    first_id = int(docs[0]["id"])
    assert delete_documents_by_ids(settings.rag_db_path, [first_id]) == [first_id]
    assert len(list_documents(settings.rag_db_path)) == 2

    # Score threshold filters out weak hits when raised high
    settings.yaml_config.rag.min_rrf_score = 0.99
    assert retriever.search("Gewährleistungsfrist", top_k=3) == []


def test_extract_internal_links_same_host_only() -> None:
    html = """
    <html><body>
      <a href="/docs/a">A</a>
      <a href="https://example.com/docs/b#sec">B</a>
      <a href="https://other.org/ext">Ext</a>
      <a href="/img/pic.png">Pic</a>
    </body></html>
    """
    links = extract_internal_links(html, "https://example.com/", max_links=10)
    assert links == ["https://example.com/docs/a", "https://example.com/docs/b"]


@pytest.mark.asyncio
async def test_web_crawl_depth1_and_manual_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    embedder = _FakeEmbedder()
    ingestor = WebIngestor(settings, embedder)  # type: ignore[arg-type]

    pages = {
        "https://docs.local/": FetchedPage(
            url="https://docs.local/",
            title="Docs Home",
            text="Home overview",
            raw_html='<a href="/guide">Guide</a>',
        ),
        "https://docs.local/guide": FetchedPage(
            url="https://docs.local/guide",
            title="Guide",
            text="Detailed guide content",
            raw_html="",
        ),
    }

    async def _fake_fetch(url: str, **kwargs):
        return pages[url]

    monkeypatch.setattr("wintermute.rag.web_ingest.fetch_url_text", _fake_fetch)

    results, errors = await ingestor.store_url_crawl("https://docs.local/", depth=1)
    assert errors == []
    assert len(results) == 2

    # First refresh sees unchanged SHA-256
    ref1 = await ingestor.refresh_web_documents()
    assert ref1["unchanged"] == 2
    assert ref1["updated"] == 0

    # Change one page -> refresh updates only that page
    pages["https://docs.local/guide"] = FetchedPage(
        url="https://docs.local/guide",
        title="Guide v2",
        text="Updated guide content v2",
        raw_html="",
    )
    ref2 = await ingestor.refresh_web_documents()
    assert ref2["updated"] == 1
    assert ref2["unchanged"] == 1


def test_clean_embedded_blobs_strips_base64_and_truncates() -> None:
    sample = (
        "Article intro.\n"
        "begin-base64 644 poc.tar.gz\n"
        + ("A" * 70 + "\n") * 20
        + "====\n"
        "Article conclusion."
    )
    cleaned = clean_embedded_blobs(sample, max_chars=200)
    assert "embedded base64 archive omitted" in cleaned
    assert "AAAA" not in cleaned
    assert len(clean_embedded_blobs("x" * 500, max_chars=100)) <= 120

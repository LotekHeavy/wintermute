"""Integration tests for local Hybrid RAG (sqlite-vec + FTS5 + incremental indexer)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.rag.db import (
    add_tags_to_documents,
    delete_documents_by_ids,
    delete_documents_by_tag,
    get_db_stats,
    list_documents,
    list_tags,
    prune_rss_documents,
)
from wintermute.rag.indexer import (
    DocumentIndexer,
    chunk_text,
    clean_embedded_blobs,
    retag_existing_documents,
)
from wintermute.rag.retriever import HybridRetriever
from wintermute.rag.rss_ingest import RSSIngestor
from wintermute.rag.tagger import derive_tags
from wintermute.rag.web_ingest import WebIngestor
from wintermute.tools.rss import RSSFeedManager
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


def test_derive_tags_folders_urls_extensions_and_rules(tmp_path: Path) -> None:
    rules = {"security": ["exploit", "phrack"], "programming": ["python"]}
    docs_root = tmp_path / "docs"
    file_path = docs_root / "phrack" / "issue70" / "notes.py"
    tags_file = derive_tags(
        source_path=str(file_path),
        title="Kernel Exploit",
        file_ext=".py",
        text="python script for phrack exploit analysis",
        docs_root=docs_root,
        tag_rules=rules,
        extra_tags=["custom-tag"],
    )
    assert tags_file == "custom-tag,issue70,phrack,programming,python,security"

    tags_url = derive_tags(
        url="https://www.srf.ch/news/bnf/rss/1646",
        title="SRF News",
        text="Schweiz Bundesrat",
        tag_rules={"news": ["bundesrat"]},
    )
    assert tags_url == "news,rss,srf,web"


def test_rag_tagging_filter_manual_add_and_delete(tmp_path: Path) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    (settings.docs_dir / "phrack").mkdir(parents=True, exist_ok=True)
    (settings.docs_dir / "notes").mkdir(parents=True, exist_ok=True)

    sec_file = settings.docs_dir / "phrack" / "issue1.txt"
    sec_file.write_text(
        "Phrack kernel buffer overflow exploit details and shellcode.",
        encoding="utf-8",
    )
    py_file = settings.docs_dir / "notes" / "todo.md"
    py_file.write_text(
        "Python pytest guide for wintermute development.",
        encoding="utf-8",
    )

    embedder = _FakeEmbedder()
    indexer = DocumentIndexer(settings, embedder)  # type: ignore[arg-type]
    report = indexer.ingest(use_gpu=False)
    assert report.indexed == 2

    all_tags = {item["tag"]: item["count"] for item in list_tags(settings.rag_db_path)}
    assert all_tags["phrack"] == 1
    assert all_tags["security"] == 1
    assert all_tags["markdown"] == 1
    assert all_tags["programming"] == 1

    retriever = HybridRetriever(settings, embedder)  # type: ignore[arg-type]
    sec_hits = retriever.search("details", top_k=5, tag="security")
    assert len(sec_hits) == 1
    assert "issue1.txt" in sec_hits[0].source_path

    sec_docs = list_documents(settings.rag_db_path, tag="security")
    assert len(sec_docs) == 1
    sec_id = int(sec_docs[0]["id"])

    updated = add_tags_to_documents(settings.rag_db_path, [sec_id], ["favorit"])
    assert updated and "favorit" in updated[0]["tags"]

    retag_res = retag_existing_documents(settings)
    assert retag_res["total"] == 2
    # Manual tag must be preserved after retag
    sec_docs_after = list_documents(settings.rag_db_path, tag="favorit")
    assert len(sec_docs_after) == 1

    deleted = delete_documents_by_tag(settings.rag_db_path, "favorit")
    assert deleted == [sec_id]
    assert len(list_documents(settings.rag_db_path)) == 1


@pytest.mark.asyncio
async def test_rss_ingestor_sync_deduplicates_tags_and_prunes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    rss_mgr = RSSFeedManager(settings.data_dir / "rss_feeds.json")
    rss_mgr.add_feed("srf-news", "https://www.srf.ch/news/bnf/rss/1646")

    async def _fake_fetch_saved(feed_name=None, limit=30):
        return {
            "ok": True,
            "feeds": [
                {
                    "name": "srf-news",
                    "url": "https://www.srf.ch/news/bnf/rss/1646",
                    "items": [
                        {
                            "title": "Bundesrat entscheidet über Energie",
                            "link": "https://www.srf.ch/news/1",
                            "published": "2026-12-05",
                            "summary": "Schweiz Politik Update.",
                        },
                        {
                            "title": "Kritische CVE-2026 Sicherheitslücke",
                            "link": "https://www.srf.ch/news/2",
                            "published": "2026-12-05",
                            "summary": "Exploit im Umlauf.",
                        },
                    ],
                }
            ],
            "errors": [],
        }

    monkeypatch.setattr(rss_mgr, "fetch_saved", _fake_fetch_saved)
    embedder = _FakeEmbedder()
    ingestor = RSSIngestor(settings, embedder, rss_mgr)  # type: ignore[arg-type]

    rep1 = await ingestor.sync_feeds()
    assert rep1.feeds_checked == 1
    assert rep1.items_added == 2
    assert rep1.items_skipped == 0
    assert rep1.chunks_added >= 2

    # Second sync deduplicates unchanged items
    rep2 = await ingestor.sync_feeds()
    assert rep2.items_added == 0
    assert rep2.items_skipped == 2

    stats = get_db_stats(settings.rag_db_path)
    assert stats["rss_documents"] == 2

    retriever = HybridRetriever(settings, embedder)  # type: ignore[arg-type]
    rss_hits = retriever.search("Bundesrat Energie", top_k=5, tag="rss")
    assert len(rss_hits) >= 1
    assert any("Bundesrat" in h.content for h in rss_hits)

    sec_hits = retriever.search("Sicherheitslücke Exploit", top_k=5, tag="security")
    assert len(sec_hits) == 1

    # Prune with keep_days=0 deletes all RSS documents
    pruned = prune_rss_documents(settings.rag_db_path, keep_days=0)
    assert len(pruned) == 2
    assert get_db_stats(settings.rag_db_path)["rss_documents"] == 0

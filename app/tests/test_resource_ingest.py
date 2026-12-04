"""Tests for generic WebResourceIngestor (link discovery, safe archive extraction, and RAG)."""

from __future__ import annotations

import hashlib
import io
import tarfile
import zipfile
from pathlib import Path

import httpx
import pytest

from wintermute.config import Settings, YAMLConfig, ensure_directories
from wintermute.rag.indexer import DocumentIndexer
from wintermute.rag.resource_ingest import (
    WebResourceIngestor,
    _safe_extract_tar,
    _safe_extract_zip,
    extract_downloadable_links,
    resolve_github_repo_zip,
)
from wintermute.rag.retriever import HybridRetriever
from wintermute.rag.web_ingest import WebIngestor


class _FakeEmbedder:
    def _vec(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        return [((digest[i % len(digest)] / 255.0) * 2.0 - 1.0) for i in range(384)]

    def embed_texts(self, texts: list[str], use_gpu: bool = False) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        return self._vec(query)


def test_extract_downloadable_links_filters_extensions() -> None:
    html = """
    <html><body>
      <a href="issue1.tar.gz">Issue 1</a>
      <a href="/docs/manual.pdf">Manual</a>
      <a href="logo.png">Logo</a>
      <a href="about.html">About</a>
    </body></html>
    """
    tar_only = extract_downloadable_links(
        html, "https://archive.local/tgz/", extensions=[".tar.gz"]
    )
    assert tar_only == ["https://archive.local/tgz/issue1.tar.gz"]

    all_links = extract_downloadable_links(html, "https://archive.local/tgz/")
    assert "https://archive.local/tgz/issue1.tar.gz" in all_links
    assert "https://archive.local/docs/manual.pdf" in all_links
    assert "https://archive.local/tgz/logo.png" not in all_links


def test_safe_extract_tar_and_zip_block_traversal_and_binaries(tmp_path: Path) -> None:
    tar_path = tmp_path / "sample.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for name, data in [
            ("article.txt", b"Valid text article"),
            ("plain_no_ext", b"Plain text without extension"),
            ("../evil.txt", b"traversal"),
            ("malware.exe", b"\x00\x01binary"),
        ]:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))

    dest_tar = tmp_path / "out_tar"
    cnt = _safe_extract_tar(tar_path, dest_tar, {".txt", ".md"}, 10_000_000)
    assert cnt == 2
    assert (dest_tar / "article.txt").read_text(encoding="utf-8") == "Valid text article"
    assert (dest_tar / "plain_no_ext.txt").read_text(encoding="utf-8") == "Plain text without extension"
    assert not (tmp_path / "evil.txt").exists()
    assert not (dest_tar / "malware.exe").exists()

    zip_path = tmp_path / "sample.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("readme.md", "# Title\nContent")
        zf.writestr("../../escape.txt", "bad")
        zf.writestr("run.bin", b"\x00\x02")

    dest_zip = tmp_path / "out_zip"
    cnt_z = _safe_extract_zip(zip_path, dest_zip, {".txt", ".md"}, 10_000_000)
    assert cnt_z == 1
    assert (dest_zip / "readme.md").is_file()
    assert not (tmp_path / "escape.txt").exists()


@pytest.mark.asyncio
async def test_web_resource_ingestor_downloads_extracts_and_indexes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    embedder = _FakeEmbedder()
    indexer = DocumentIndexer(settings, embedder)  # type: ignore[arg-type]
    web_ingestor = WebIngestor(settings, embedder)  # type: ignore[arg-type]
    ingestor = WebResourceIngestor(settings, indexer, web_ingestor)

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        payload = b"Wintermute archive ingestion works end-to-end."
        info = tarfile.TarInfo(name="issue70/01.txt")
        info.size = len(payload)
        tf.addfile(info, io.BytesIO(payload))
    tgz_bytes = buf.getvalue()

    index_html = '<html><body><a href="issue70.tar.gz">issue70.tar.gz</a></body></html>'

    def _handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://files.local/tgz/":
            return httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=index_html,
            )
        if str(request.url) == "https://files.local/tgz/issue70.tar.gz":
            return httpx.Response(
                200,
                headers={"content-type": "application/gzip"},
                content=tgz_bytes,
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    orig_async_client = httpx.AsyncClient

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr("wintermute.rag.resource_ingest.httpx.AsyncClient", _mock_client)

    report = await ingestor.ingest_url("https://files.local/tgz/")
    assert report.downloaded == 1
    assert report.extracted_files == 1
    assert report.indexed == 1
    assert report.chunks_added >= 1
    assert report.errors == []

    retriever = HybridRetriever(settings, embedder)  # type: ignore[arg-type]
    hits = retriever.search("Wintermute archive ingestion", top_k=3)
    assert len(hits) >= 1
    assert any("end-to-end" in h.content for h in hits)


def test_resolve_github_repo_zip() -> None:
    res = resolve_github_repo_zip(
        "https://github.com/PacktPublishing/Offensive-Security-Using-Python"
    )
    assert res == (
        "https://api.github.com/repos/PacktPublishing/Offensive-Security-Using-Python/zipball",
        "PacktPublishing_Offensive-Security-Using-Python.zip",
    )
    assert resolve_github_repo_zip("https://github.com/owner/repo/issues") is None
    assert resolve_github_repo_zip("https://example.com/a/b") is None


@pytest.mark.asyncio
async def test_github_repo_zip_ingestion_indexes_python_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=YAMLConfig(),
    )
    ensure_directories(settings)
    embedder = _FakeEmbedder()
    indexer = DocumentIndexer(settings, embedder)  # type: ignore[arg-type]
    web_ingestor = WebIngestor(settings, embedder)  # type: ignore[arg-type]
    ingestor = WebResourceIngestor(settings, indexer, web_ingestor)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "PacktPublishing-Offensive-Security-abc/ch01/scanner.py",
            '"""Simple port scanner in Python."""\ndef scan_port():\n    return True\n',
        )
    zip_bytes = buf.getvalue()

    def _handler(request: httpx.Request) -> httpx.Response:
        if "api.github.com/repos/PacktPublishing/Offensive-Security-Using-Python/zipball" in str(request.url):
            return httpx.Response(200, content=zip_bytes)
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    orig_async_client = httpx.AsyncClient

    def _mock_client(*args, **kwargs):
        kwargs["transport"] = transport
        return orig_async_client(*args, **kwargs)

    monkeypatch.setattr("wintermute.rag.resource_ingest.httpx.AsyncClient", _mock_client)

    report = await ingestor.ingest_url(
        "https://github.com/PacktPublishing/Offensive-Security-Using-Python"
    )
    assert report.downloaded == 1
    assert report.extracted_files == 1
    assert report.indexed == 1
    assert report.chunks_added >= 1

    retriever = HybridRetriever(settings, embedder)  # type: ignore[arg-type]
    hits = retriever.search("scan_port", top_k=3)
    assert any("scan_port" in h.content for h in hits)

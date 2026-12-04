"""Web-to-RAG ingestion with SHA-256 deduplication and D:\\Wintermute\\data archiving."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from wintermute.config import Settings, resolve_safe_path
from wintermute.rag.db import (
    connect_rag_db,
    delete_document_and_chunks,
    init_rag_schema,
    serialize_float32,
)
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.indexer import chunk_text
from wintermute.tools.browser_fetch import fetch_url_with_browser
from wintermute.tools.web_search import fetch_url_text

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


@dataclass(frozen=True, slots=True)
class WebIngestResult:
    """Result of storing a web resource into local RAG."""

    url: str
    title: str
    archive_path: str
    chunks_added: int
    deduplicated: bool


class WebIngestor:
    """Fetches/stores web content into sqlite-vec + FTS5 on CPU without stopping LLM."""

    def __init__(self, settings: Settings, embedder: EmbeddingEngine) -> None:
        self._settings = settings
        self._embedder = embedder

    async def store_url(
        self,
        url: str,
        title: str | None = None,
        content: str | None = None,
        use_browser: bool = False,
    ) -> WebIngestResult:
        """Store a web page (fetched or pre-supplied) into RAG and archive raw text."""
        if content is None:
            if use_browser:
                page = await fetch_url_with_browser(
                    url,
                    profile_dir=self._settings.browser_profile_dir,
                    browsers_dir=self._settings.playwright_browsers_dir,
                    timeout_seconds=max(self._settings.yaml_config.web.timeout_seconds, 25.0),
                    max_chars=self._settings.yaml_config.web.max_page_chars,
                )
            else:
                page = await fetch_url_text(url, config=self._settings.yaml_config.web)
            final_url = page.url
            final_title = title or page.title or final_url
            final_text = page.text
        else:
            final_url = url.strip()
            final_title = title or final_url
            final_text = content.strip()

        if not final_text:
            raise ValueError(f"No text content available for URL: {final_url}")

        sha = hashlib.sha256(final_text.encode("utf-8")).hexdigest()
        now_iso = datetime.now(timezone.utc).isoformat()
        slug = _SLUG_RE.sub("_", final_title[:50]).strip("_") or "web_page"
        archive_filename = f"{slug}_{sha[:12]}.md"
        archive_path = resolve_safe_path(
            self._settings.web_archive_dir, archive_filename
        )
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        archive_body = (
            f"---\n"
            f"url: {final_url}\n"
            f"title: {final_title}\n"
            f"fetched_at: {now_iso}\n"
            f"sha256: {sha}\n"
            f"---\n\n"
            f"{final_text}\n"
        )
        archive_path.write_text(archive_body, encoding="utf-8")

        rag_cfg = self._settings.yaml_config.rag
        conn = connect_rag_db(self._settings.rag_db_path)
        init_rag_schema(conn, embedding_dim=rag_cfg.embedding_dim)
        try:
            existing = conn.execute(
                "SELECT id, sha256 FROM documents WHERE source_path = ?",
                (final_url,),
            ).fetchone()
            if existing and str(existing["sha256"]) == sha:
                return WebIngestResult(
                    url=final_url,
                    title=final_title,
                    archive_path=str(archive_path),
                    chunks_added=0,
                    deduplicated=True,
                )

            if existing:
                delete_document_and_chunks(conn, int(existing["id"]))

            chunks = chunk_text(
                final_text,
                chunk_size=rag_cfg.chunk_size,
                chunk_overlap=rag_cfg.chunk_overlap,
            )
            vectors = self._embedder.embed_texts(chunks, use_gpu=False)

            cur = conn.execute(
                """
                INSERT INTO documents
                    (source_path, source_type, file_ext, title, url, sha256, modified_at, indexed_at)
                VALUES (?, 'web', '.md', ?, ?, ?, ?, ?)
                """,
                (final_url, final_title, final_url, sha, now_iso, now_iso),
            )
            doc_id = int(cur.lastrowid)

            for idx, (chunk_str, vec) in enumerate(zip(chunks, vectors)):
                c_cur = conn.execute(
                    """
                    INSERT INTO chunks (document_id, chunk_index, section, content)
                    VALUES (?, ?, ?, ?)
                    """,
                    (doc_id, idx, final_title, chunk_str),
                )
                chunk_id = int(c_cur.lastrowid)
                conn.execute(
                    "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                    (chunk_id, serialize_float32(vec)),
                )
                conn.execute(
                    "INSERT INTO chunks_fts (rowid, content, section, title) VALUES (?, ?, ?, ?)",
                    (chunk_id, chunk_str, final_title, final_title),
                )

            conn.commit()
            return WebIngestResult(
                url=final_url,
                title=final_title,
                archive_path=str(archive_path),
                chunks_added=len(chunks),
                deduplicated=False,
            )
        finally:
            conn.close()

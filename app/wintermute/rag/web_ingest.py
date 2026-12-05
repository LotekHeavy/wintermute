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
    list_documents,
    serialize_float32,
)
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.indexer import chunk_text
from wintermute.tools.browser_fetch import fetch_url_with_browser
from wintermute.tools.web_search import extract_internal_links, fetch_url_text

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

    async def _store_page_data(
        self, final_url: str, final_title: str, final_text: str
    ) -> WebIngestResult:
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

            from wintermute.rag.tagger import derive_tags

            tags_csv = derive_tags(
                source_path=final_url,
                title=final_title,
                url=final_url,
                file_ext=".md",
                text=final_text,
                tag_rules=rag_cfg.tag_rules,
            )
            cur = conn.execute(
                """
                INSERT INTO documents
                    (source_path, source_type, file_ext, title, url, sha256, modified_at, indexed_at, tags)
                VALUES (?, 'web', '.md', ?, ?, ?, ?, ?, ?)
                """,
                (final_url, final_title, final_url, sha, now_iso, now_iso, tags_csv),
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

    async def _fetch_page(self, url: str, use_browser: bool):
        if use_browser:
            return await fetch_url_with_browser(
                url,
                profile_dir=self._settings.browser_profile_dir,
                browsers_dir=self._settings.playwright_browsers_dir,
                timeout_seconds=max(self._settings.yaml_config.web.timeout_seconds, 25.0),
                max_chars=self._settings.yaml_config.web.max_page_chars,
            )
        return await fetch_url_text(url, config=self._settings.yaml_config.web)

    async def store_url(
        self,
        url: str,
        title: str | None = None,
        content: str | None = None,
        use_browser: bool = False,
    ) -> WebIngestResult:
        """Store a web page (fetched or pre-supplied) into RAG and archive raw text."""
        if content is None:
            page = await self._fetch_page(url, use_browser=use_browser)
            return await self._store_page_data(
                final_url=page.url,
                final_title=title or page.title or page.url,
                final_text=page.text,
            )
        return await self._store_page_data(
            final_url=url.strip(),
            final_title=title or url.strip(),
            final_text=content.strip(),
        )

    async def store_url_crawl(
        self,
        url: str,
        depth: int = 0,
        max_pages: int = 15,
        use_browser: bool = False,
    ) -> tuple[list[WebIngestResult], list[str]]:
        """Store a URL and optionally crawl internal links up to depth 1 (ignores robots.txt)."""
        results: list[WebIngestResult] = []
        errors: list[str] = []

        root_page = await self._fetch_page(url, use_browser=use_browser)
        results.append(
            await self._store_page_data(
                final_url=root_page.url,
                final_title=root_page.title or root_page.url,
                final_text=root_page.text,
            )
        )

        if depth >= 1 and root_page.raw_html and max_pages > 1:
            sub_links = extract_internal_links(
                root_page.raw_html,
                base_url=root_page.url,
                max_links=max_pages - 1,
            )
            for link in sub_links:
                try:
                    sub_page = await self._fetch_page(link, use_browser=use_browser)
                    if not sub_page.text.strip():
                        continue
                    results.append(
                        await self._store_page_data(
                            final_url=sub_page.url,
                            final_title=sub_page.title or sub_page.url,
                            final_text=sub_page.text,
                        )
                    )
                except Exception as exc:
                    errors.append(f"{link}: {exc}")

        return results, errors

    async def refresh_web_documents(
        self, doc_ids: list[int] | None = None, use_browser: bool = False
    ) -> dict[str, object]:
        """Manually re-fetch stored web documents and re-vectorize only if SHA-256 changed."""
        docs = [
            d
            for d in list_documents(self._settings.rag_db_path)
            if d.get("source_type") == "web"
        ]
        if doc_ids:
            id_set = set(doc_ids)
            docs = [d for d in docs if int(d["id"]) in id_set]

        updated = 0
        unchanged = 0
        errors: list[str] = []
        for doc in docs:
            target_url = str(doc.get("url") or doc.get("source_path") or "")
            if not target_url:
                continue
            try:
                res = await self.store_url(target_url, use_browser=use_browser)
                if res.deduplicated:
                    unchanged += 1
                else:
                    updated += 1
            except Exception as exc:
                errors.append(f"[{doc['id']}] {target_url}: {exc}")

        return {"updated": updated, "unchanged": unchanged, "errors": errors}

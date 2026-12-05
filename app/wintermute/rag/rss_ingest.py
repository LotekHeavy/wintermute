"""Incremental RSS/Atom feed synchronization into the local Hybrid RAG database."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from wintermute.config import Settings
from wintermute.rag.db import (
    connect_rag_db,
    delete_document_and_chunks,
    init_rag_schema,
    serialize_float32,
)
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.indexer import chunk_text
from wintermute.rag.tagger import derive_tags
from wintermute.tools.rss import RSSFeedManager


@dataclass(slots=True)
class RSSSyncReport:
    """Summary of an RSS-to-RAG synchronization run."""

    feeds_checked: int = 0
    items_added: int = 0
    items_skipped: int = 0
    chunks_added: int = 0
    errors: list[str] = field(default_factory=list)


class RSSIngestor:
    """Fetches saved RSS/Atom feeds and stores new items incrementally into SQLite RAG."""

    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingEngine,
        rss_manager: RSSFeedManager,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._rss = rss_manager

    async def sync_feeds(
        self, feed_name: str | None = None, limit_per_feed: int = 30
    ) -> RSSSyncReport:
        """Fetch saved RSS feeds and embed new/updated items on CPU."""
        report = RSSSyncReport()
        res = await self._rss.fetch_saved(feed_name=feed_name, limit=limit_per_feed)
        if not res.get("ok"):
            report.errors.append(str(res.get("error", "RSS fetch failed")))
            return report

        report.errors.extend(str(e) for e in (res.get("errors") or []))
        feeds: list[dict[str, Any]] = list(res.get("feeds") or [])
        report.feeds_checked = len(feeds)
        if not feeds:
            return report

        rag_cfg = self._settings.yaml_config.rag
        self._settings.rag_db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = connect_rag_db(self._settings.rag_db_path)
        init_rag_schema(conn, embedding_dim=rag_cfg.embedding_dim)

        try:
            existing_rows = conn.execute(
                "SELECT id, source_path, sha256 FROM documents WHERE source_type = 'rss'"
            ).fetchall()
            existing_map: dict[str, tuple[int, str]] = {
                str(r["source_path"]): (int(r["id"]), str(r["sha256"]))
                for r in existing_rows
            }

            pending: list[dict[str, Any]] = []
            seen_keys: set[str] = set()
            for feed in feeds:
                fname = str(feed.get("name") or "rss")
                furl = str(feed.get("url") or "")
                for item in feed.get("items") or []:
                    title = str(item.get("title") or "").strip()
                    link = str(item.get("link") or "").strip()
                    published = str(item.get("published") or "").strip()
                    summary = str(item.get("summary") or "").strip()

                    lines = [f"Feed: {fname}"]
                    if title:
                        lines.append(f"Title: {title}")
                    if published:
                        lines.append(f"Published: {published}")
                    if link:
                        lines.append(f"Link: {link}")
                    if summary:
                        lines.append(f"\n{summary}")
                    content = "\n".join(lines).strip()
                    if not content:
                        continue

                    item_sha = hashlib.sha256(content.encode("utf-8")).hexdigest()
                    source_key = (
                        f"rss://{fname}/{link}"
                        if link
                        else f"rss://{fname}/{item_sha[:16]}"
                    )
                    if source_key in seen_keys:
                        continue
                    seen_keys.add(source_key)

                    old_entry = existing_map.get(source_key)
                    if old_entry is not None and old_entry[1] == item_sha:
                        report.items_skipped += 1
                        continue

                    chunks = chunk_text(
                        content,
                        chunk_size=rag_cfg.chunk_size,
                        chunk_overlap=rag_cfg.chunk_overlap,
                    )
                    if not chunks:
                        continue

                    tags_csv = derive_tags(
                        source_path=source_key,
                        title=title or fname,
                        url=link or furl,
                        file_ext=".rss",
                        text=content,
                        tag_rules=rag_cfg.tag_rules,
                        extra_tags=["rss", "news", fname],
                    )
                    pending.append(
                        {
                            "existing_id": old_entry[0] if old_entry else None,
                            "source_key": source_key,
                            "title": title or f"{fname} item",
                            "url": link or furl,
                            "sha": item_sha,
                            "tags": tags_csv,
                            "chunks": chunks,
                        }
                    )

            if not pending:
                return report

            all_chunks: list[str] = [
                ch for entry in pending for ch in entry["chunks"]
            ]
            vectors: list[list[float]] = []
            for start in range(0, len(all_chunks), 64):
                batch = all_chunks[start : start + 64]
                vectors.extend(self._embedder.embed_texts(batch, use_gpu=False))

            now_iso = datetime.now(timezone.utc).isoformat()
            vec_offset = 0
            for entry in pending:
                entry_chunks = entry["chunks"]
                entry_vecs = vectors[vec_offset : vec_offset + len(entry_chunks)]
                vec_offset += len(entry_chunks)

                if entry["existing_id"] is not None:
                    delete_document_and_chunks(conn, int(entry["existing_id"]))

                cur = conn.execute(
                    """
                    INSERT INTO documents
                        (source_path, source_type, file_ext, title, url, sha256, modified_at, indexed_at, tags)
                    VALUES (?, 'rss', '.rss', ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry["source_key"],
                        entry["title"],
                        entry["url"],
                        entry["sha"],
                        now_iso,
                        now_iso,
                        entry["tags"],
                    ),
                )
                doc_id = int(cur.lastrowid)
                for idx, (chunk_str, vec) in enumerate(zip(entry_chunks, entry_vecs)):
                    c_cur = conn.execute(
                        """
                        INSERT INTO chunks (document_id, chunk_index, section, content)
                        VALUES (?, ?, ?, ?)
                        """,
                        (doc_id, idx, entry["title"], chunk_str),
                    )
                    chunk_id = int(c_cur.lastrowid)
                    conn.execute(
                        "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                        (chunk_id, serialize_float32(vec)),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts (rowid, content, section, title) VALUES (?, ?, ?, ?)",
                        (chunk_id, chunk_str, entry["title"], entry["title"]),
                    )
                    report.chunks_added += 1
                report.items_added += 1

            conn.commit()
            return report
        finally:
            conn.close()

"""SQLite + sqlite-vec + FTS5 database management for Wintermute RAG."""

from __future__ import annotations

import sqlite3
import struct
from pathlib import Path
from typing import Any

import sqlite_vec


def serialize_float32(vector: list[float]) -> bytes:
    """Pack a list of floats into little-endian float32 bytes for sqlite-vec."""
    return struct.pack(f"<{len(vector)}f", *vector)


def connect_rag_db(db_path: Path) -> sqlite3.Connection:
    """Open SQLite connection with WAL mode, foreign keys, and sqlite-vec loaded."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    conn.enable_load_extension(True)
    sqlite_vec.load(conn)
    conn.enable_load_extension(False)
    return conn


def init_rag_schema(conn: sqlite3.Connection, embedding_dim: int = 384) -> None:
    """Idempotently initialize tables, vec0 virtual table, and FTS5 index."""
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")

    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_path TEXT NOT NULL UNIQUE,
            source_type TEXT NOT NULL DEFAULT 'file',
            file_ext TEXT NOT NULL DEFAULT '',
            title TEXT NOT NULL DEFAULT '',
            url TEXT NOT NULL DEFAULT '',
            sha256 TEXT NOT NULL,
            modified_at TEXT NOT NULL,
            indexed_at TEXT NOT NULL,
            tags TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            document_id INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            section TEXT NOT NULL DEFAULT '',
            content TEXT NOT NULL,
            FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
        );

        CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id);
        CREATE INDEX IF NOT EXISTS idx_documents_source_type ON documents(source_type);

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_vec USING vec0(
            chunk_id INTEGER PRIMARY KEY,
            embedding float[{int(embedding_dim)}] distance_metric=cosine
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
            content,
            section,
            title,
            tokenize='unicode61'
        );
        """
    )
    cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
    if "tags" not in cols:
        conn.execute("ALTER TABLE documents ADD COLUMN tags TEXT NOT NULL DEFAULT ''")
    conn.commit()


def delete_document_and_chunks(conn: sqlite3.Connection, document_id: int) -> None:
    """Delete a document and its associated chunks, vec0 rows, and FTS5 rows."""
    chunk_rows = conn.execute(
        "SELECT id FROM chunks WHERE document_id = ?", (document_id,)
    ).fetchall()
    chunk_ids = [int(r["id"]) for r in chunk_rows]
    for cid in chunk_ids:
        conn.execute("DELETE FROM chunks_vec WHERE chunk_id = ?", (cid,))
        conn.execute("DELETE FROM chunks_fts WHERE rowid = ?", (cid,))
    conn.execute("DELETE FROM documents WHERE id = ?", (document_id,))


def get_db_stats(db_path: Path) -> dict[str, Any]:
    """Return summary statistics for the local RAG SQLite database."""
    if not db_path.exists():
        return {
            "exists": False,
            "db_path": str(db_path),
            "documents": 0,
            "web_documents": 0,
            "rss_documents": 0,
            "chunks": 0,
            "size_bytes": 0,
        }
    conn = connect_rag_db(db_path)
    try:
        docs_count = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE source_type = 'file'"
        ).fetchone()["c"]
        web_count = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE source_type = 'web'"
        ).fetchone()["c"]
        rss_count = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE source_type = 'rss'"
        ).fetchone()["c"]
        chunks_count = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
        return {
            "exists": True,
            "db_path": str(db_path),
            "documents": int(docs_count),
            "web_documents": int(web_count),
            "rss_documents": int(rss_count),
            "chunks": int(chunks_count),
            "size_bytes": db_path.stat().st_size,
        }
    except sqlite3.OperationalError:
        return {
            "exists": True,
            "db_path": str(db_path),
            "documents": 0,
            "web_documents": 0,
            "rss_documents": 0,
            "chunks": 0,
            "size_bytes": db_path.stat().st_size,
        }
    finally:
        conn.close()


def list_documents(db_path: Path, tag: str | None = None) -> list[dict[str, Any]]:
    """List indexed documents and web pages with chunk counts, optionally filtered by tag."""
    if not db_path.exists():
        return []
    from wintermute.rag.tagger import normalize_tag

    conn = connect_rag_db(db_path)
    try:
        norm_tag = normalize_tag(tag) if tag else ""
        if norm_tag:
            rows = conn.execute(
                """
                SELECT
                    d.id,
                    d.source_type,
                    d.title,
                    d.source_path,
                    d.url,
                    d.indexed_at,
                    d.tags,
                    COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                WHERE (',' || d.tags || ',') LIKE ?
                GROUP BY d.id
                ORDER BY d.id DESC
                """,
                (f"%,{norm_tag},%",),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    d.id,
                    d.source_type,
                    d.title,
                    d.source_path,
                    d.url,
                    d.indexed_at,
                    d.tags,
                    COUNT(c.id) AS chunk_count
                FROM documents d
                LEFT JOIN chunks c ON c.document_id = d.id
                GROUP BY d.id
                ORDER BY d.id DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def list_tags(db_path: Path) -> list[dict[str, Any]]:
    """Return all tags with document counts, ordered by frequency descending."""
    if not db_path.exists():
        return []
    from wintermute.rag.tagger import parse_tags_csv

    conn = connect_rag_db(db_path)
    try:
        rows = conn.execute("SELECT tags FROM documents").fetchall()
        counts: dict[str, int] = {}
        for row in rows:
            for tag in parse_tags_csv(row["tags"]):
                counts[tag] = counts.get(tag, 0) + 1
        return [
            {"tag": tag, "count": count}
            for tag, count in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


def add_tags_to_documents(
    db_path: Path, doc_ids: list[int], tags: list[str]
) -> list[dict[str, Any]]:
    """Add one or more manual tags to existing documents by ID."""
    if not db_path.exists() or not doc_ids or not tags:
        return []
    from wintermute.rag.tagger import merge_tags

    conn = connect_rag_db(db_path)
    updated: list[dict[str, Any]] = []
    try:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "tags" not in cols:
            conn.execute("ALTER TABLE documents ADD COLUMN tags TEXT NOT NULL DEFAULT ''")
        for did in doc_ids:
            row = conn.execute(
                "SELECT id, tags FROM documents WHERE id = ?", (did,)
            ).fetchone()
            if row is not None:
                merged = merge_tags(row["tags"], tags)
                conn.execute(
                    "UPDATE documents SET tags = ? WHERE id = ?",
                    (merged, int(did)),
                )
                updated.append({"id": int(did), "tags": merged})
        conn.commit()
        return updated
    finally:
        conn.close()


def prune_rss_documents(db_path: Path, keep_days: int) -> list[int]:
    """Delete RSS documents older than keep_days (or all if keep_days <= 0)."""
    if not db_path.exists():
        return []
    from datetime import datetime, timedelta, timezone

    conn = connect_rag_db(db_path)
    deleted: list[int] = []
    try:
        if keep_days <= 0:
            rows = conn.execute(
                "SELECT id FROM documents WHERE source_type = 'rss'"
            ).fetchall()
        else:
            cutoff_iso = (
                datetime.now(timezone.utc) - timedelta(days=keep_days)
            ).isoformat()
            rows = conn.execute(
                "SELECT id FROM documents WHERE source_type = 'rss' AND indexed_at < ?",
                (cutoff_iso,),
            ).fetchall()
        for row in rows:
            did = int(row["id"])
            delete_document_and_chunks(conn, did)
            deleted.append(did)
        conn.commit()
        return deleted
    finally:
        conn.close()


def delete_documents_by_tag(db_path: Path, tag: str) -> list[int]:
    """Delete all documents having the given tag along with their chunks."""
    if not db_path.exists():
        return []
    from wintermute.rag.tagger import normalize_tag

    norm_tag = normalize_tag(tag)
    if not norm_tag:
        return []
    conn = connect_rag_db(db_path)
    deleted: list[int] = []
    try:
        rows = conn.execute(
            "SELECT id FROM documents WHERE (',' || tags || ',') LIKE ?",
            (f"%,{norm_tag},%",),
        ).fetchall()
        for row in rows:
            did = int(row["id"])
            delete_document_and_chunks(conn, did)
            deleted.append(did)
        conn.commit()
        return deleted
    finally:
        conn.close()


def delete_documents_by_ids(db_path: Path, doc_ids: list[int]) -> list[int]:
    """Delete documents by ID along with their chunks, vec0, and FTS5 entries."""
    if not db_path.exists() or not doc_ids:
        return []
    conn = connect_rag_db(db_path)
    deleted: list[int] = []
    try:
        for did in doc_ids:
            row = conn.execute(
                "SELECT id FROM documents WHERE id = ?", (did,)
            ).fetchone()
            if row is not None:
                delete_document_and_chunks(conn, int(did))
                deleted.append(int(did))
        conn.commit()
        return deleted
    finally:
        conn.close()

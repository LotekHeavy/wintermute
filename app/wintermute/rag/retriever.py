"""Hybrid RAG retriever combining sqlite-vec cosine search and FTS5 BM25 via RRF."""

from __future__ import annotations

import os
import re
import sqlite3
from dataclasses import dataclass
from typing import Any

from wintermute.config import Settings
from wintermute.rag.db import connect_rag_db, init_rag_schema, serialize_float32
from wintermute.rag.embeddings import EmbeddingEngine

_FTS_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Single retrieved RAG chunk with metadata and RRF score."""

    chunk_id: int
    content: str
    score: float
    source_path: str
    source_type: str
    title: str
    section: str
    url: str


def build_safe_fts_query(query: str) -> str:
    """Convert arbitrary user text into a safe FTS5 OR query."""
    tokens = _FTS_TOKEN_RE.findall(query)
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens[:24])


def format_rag_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks into a compact prompt context block."""
    if not chunks:
        return ""
    lines = ["[Local RAG Context]"]
    for idx, ch in enumerate(chunks, start=1):
        origin = ch.url or ch.source_path
        lines.append(
            f"({idx}) [{ch.title or 'Document'}] ({origin}, score={ch.score:.4f}):\n{ch.content}"
        )
    return "\n\n".join(lines)


class HybridRetriever:
    """Performs Hybrid Search (sqlite-vec + FTS5) with RRF threshold and optional CPU reranker."""

    def __init__(self, settings: Settings, embedder: EmbeddingEngine) -> None:
        self._settings = settings
        self._embedder = embedder
        self._reranker: Any | None = None

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._settings.rag_cache_dir.mkdir(parents=True, exist_ok=True)
            self._reranker = TextCrossEncoder(
                model_name=self._settings.yaml_config.rag.rerank_model,
                cache_dir=str(self._settings.rag_cache_dir),
                providers=["CPUExecutionProvider"],
            )
        return self._reranker

    def search(
        self, query: str, top_k: int | None = None, tag: str | None = None
    ) -> list[RetrievedChunk]:
        """Return Top-K chunks ranked by Reciprocal Rank Fusion, optionally filtered by tag."""
        if not query.strip():
            return []
        from wintermute.rag.tagger import normalize_tag

        rag_cfg = self._settings.yaml_config.rag
        k = top_k or rag_cfg.top_k
        norm_tag = normalize_tag(tag) if tag else ""
        candidate_k = max(k * 10, 50) if norm_tag else max(k * 3, 15)

        if not self._settings.rag_db_path.exists():
            return []

        query_vec = self._embedder.embed_query(query)
        fts_query = build_safe_fts_query(query)

        conn = connect_rag_db(self._settings.rag_db_path)
        init_rag_schema(conn, embedding_dim=rag_cfg.embedding_dim)
        try:
            vec_ranks: dict[int, int] = {}
            try:
                vec_rows = conn.execute(
                    """
                    SELECT chunk_id, distance
                    FROM chunks_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance
                    """,
                    (serialize_float32(query_vec), candidate_k),
                ).fetchall()
                for rank, row in enumerate(vec_rows, start=1):
                    vec_ranks[int(row["chunk_id"])] = rank
            except sqlite3.OperationalError:
                vec_ranks = {}

            fts_ranks: dict[int, int] = {}
            if fts_query:
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT rowid AS chunk_id, bm25(chunks_fts) AS rank_score
                        FROM chunks_fts
                        WHERE chunks_fts MATCH ?
                        ORDER BY rank_score
                        LIMIT ?
                        """,
                        (fts_query, candidate_k),
                    ).fetchall()
                    for rank, row in enumerate(fts_rows, start=1):
                        fts_ranks[int(row["chunk_id"])] = rank
                except sqlite3.OperationalError:
                    fts_ranks = {}

            all_ids = set(vec_ranks.keys()) | set(fts_ranks.keys())
            if not all_ids:
                return []

            rrf_scores: dict[int, float] = {}
            rrf_k = rag_cfg.rrf_k
            for cid in all_ids:
                score = 0.0
                if cid in vec_ranks:
                    score += rag_cfg.vec_weight / (rrf_k + vec_ranks[cid])
                if cid in fts_ranks:
                    score += rag_cfg.fts_weight / (rrf_k + fts_ranks[cid])
                rrf_scores[cid] = score

            top_ids = sorted(all_ids, key=lambda cid: rrf_scores[cid], reverse=True)
            filtered_ids = [
                cid for cid in top_ids if rrf_scores[cid] >= rag_cfg.min_rrf_score
            ]
            candidate_limit = (
                max(k * 10, 50)
                if norm_tag
                else (max(k * 3, 15) if rag_cfg.rerank_enabled else k)
            )
            selected_ids = filtered_ids[:candidate_limit]
            if not selected_ids:
                return []

            placeholders = ",".join("?" for _ in selected_ids)
            if norm_tag:
                rows = conn.execute(
                    f"""
                    SELECT
                        c.id AS chunk_id,
                        c.content,
                        c.section,
                        d.source_path,
                        d.source_type,
                        d.title,
                        d.url
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.id IN ({placeholders}) AND (',' || d.tags || ',') LIKE ?
                    """,
                    (*selected_ids, f"%,{norm_tag},%"),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT
                        c.id AS chunk_id,
                        c.content,
                        c.section,
                        d.source_path,
                        d.source_type,
                        d.title,
                        d.url
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.id IN ({placeholders})
                    """,
                    tuple(selected_ids),
                ).fetchall()

            row_map = {int(r["chunk_id"]): r for r in rows}
            results: list[RetrievedChunk] = []
            for cid in selected_ids:
                r = row_map.get(cid)
                if r is None:
                    continue
                results.append(
                    RetrievedChunk(
                        chunk_id=cid,
                        content=str(r["content"]),
                        score=rrf_scores[cid],
                        source_path=str(r["source_path"]),
                        source_type=str(r["source_type"]),
                        title=str(r["title"]),
                        section=str(r["section"]),
                        url=str(r["url"]),
                    )
                )

            if rag_cfg.rerank_enabled and results:
                reranker = self._get_reranker()
                rerank_scores = list(
                    reranker.rerank(query, [ch.content for ch in results])
                )
                reranked: list[RetrievedChunk] = []
                for ch, r_score in zip(results, rerank_scores):
                    score_val = float(r_score)
                    if score_val >= rag_cfg.rerank_min_score:
                        reranked.append(
                            RetrievedChunk(
                                chunk_id=ch.chunk_id,
                                content=ch.content,
                                score=score_val,
                                source_path=ch.source_path,
                                source_type=ch.source_type,
                                title=ch.title,
                                section=ch.section,
                                url=ch.url,
                            )
                        )
                reranked.sort(key=lambda item: item.score, reverse=True)
                return reranked[:k]

            return results[:k]
        finally:
            conn.close()

"""Per-user RAG-backed Chat Memory store, retrieval, pruning, and async extraction."""

from __future__ import annotations

import asyncio
import json
import math
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any

from wintermute.config import MemoryConfig, Settings
from wintermute.rag.db import connect_rag_db, serialize_float32
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.retriever import build_safe_fts_query

DEFAULT_MEMORY_OWNER = "local"
_OWNER_RE = re.compile(r"^[a-z0-9._-]{2,32}$")
VALID_CATEGORIES = ("fact", "preference", "project", "decision", "episode")
_EXPLICIT_TRIGGER_RE = re.compile(
    r"\b(merk(?:e)?\s+dir|remember|vergiss|forget|"
    r"ich\s+(?:heiss\w*|heiß\w*|arbeite|nutze|benutze|wohne|bevorzuge|mag)|"
    r"mein\s+name|my\s+name|i\s+(?:prefer|work|use|live))\b",
    re.IGNORECASE,
)

_EXTRACTION_LOCK = asyncio.Lock()
_PENDING_TASKS: set[asyncio.Task[Any]] = set()


def normalize_owner(owner: str | None) -> str:
    """Validate and normalize a memory owner identifier."""
    if owner is None or not owner.strip():
        return DEFAULT_MEMORY_OWNER
    clean = owner.strip().lower()
    if not _OWNER_RE.match(clean):
        raise ValueError(f"Invalid memory owner identifier: '{owner}'")
    return clean


def _normalize_category(category: str | None) -> str:
    clean = (category or "fact").strip().lower()
    return clean if clean in VALID_CATEGORIES else "fact"


def _clamp_importance(importance: int | None) -> int:
    if importance is None:
        return 3
    return max(1, min(5, int(importance)))


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def _parse_iso(ts: str) -> datetime:
    try:
        return datetime.fromisoformat(ts)
    except ValueError:
        return datetime.now()


@dataclass(frozen=True, slots=True)
class MemoryItem:
    """Single stored user memory item."""

    id: int
    owner: str
    content: str
    category: str
    importance: int
    pinned: bool
    source_session_id: str
    created_at: str
    updated_at: str
    last_accessed_at: str
    access_count: int
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "owner": self.owner,
            "content": self.content,
            "category": self.category,
            "importance": self.importance,
            "pinned": self.pinned,
            "source_session_id": self.source_session_id,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "last_accessed_at": self.last_accessed_at,
            "access_count": self.access_count,
            "score": round(self.score, 4),
        }


@dataclass(frozen=True, slots=True)
class MemoryPruneReport:
    """Summary of a memory pruning run."""

    owner: str
    ttl_deleted: int
    cap_deleted: int
    remaining: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "owner": self.owner,
            "ttl_deleted": self.ttl_deleted,
            "cap_deleted": self.cap_deleted,
            "remaining": self.remaining,
        }


def init_memory_schema(conn: sqlite3.Connection, embedding_dim: int = 384) -> None:
    """Idempotently initialize memories, vec0, and FTS5 tables."""
    if embedding_dim <= 0:
        raise ValueError("embedding_dim must be positive")
    conn.executescript(
        f"""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            owner TEXT NOT NULL,
            content TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'fact',
            importance INTEGER NOT NULL DEFAULT 3,
            pinned INTEGER NOT NULL DEFAULT 0,
            source_session_id TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_accessed_at TEXT NOT NULL,
            access_count INTEGER NOT NULL DEFAULT 0
        );

        CREATE INDEX IF NOT EXISTS idx_memories_owner ON memories(owner);

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_vec USING vec0(
            memory_id INTEGER PRIMARY KEY,
            embedding float[{int(embedding_dim)}] distance_metric=cosine
        );

        CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
            content,
            category,
            tokenize='unicode61'
        );
        """
    )
    conn.commit()


def _row_to_item(row: sqlite3.Row, score: float = 0.0) -> MemoryItem:
    return MemoryItem(
        id=int(row["id"]),
        owner=str(row["owner"]),
        content=str(row["content"]),
        category=str(row["category"]),
        importance=int(row["importance"]),
        pinned=bool(row["pinned"]),
        source_session_id=str(row["source_session_id"]),
        created_at=str(row["created_at"]),
        updated_at=str(row["updated_at"]),
        last_accessed_at=str(row["last_accessed_at"]),
        access_count=int(row["access_count"]),
        score=score,
    )


def _delete_memory_rows(conn: sqlite3.Connection, memory_ids: list[int]) -> None:
    for mid in memory_ids:
        conn.execute("DELETE FROM memories_vec WHERE memory_id = ?", (mid,))
        conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (mid,))
        conn.execute("DELETE FROM memories WHERE id = ?", (mid,))


class MemoryStore:
    """SQLite + sqlite-vec + FTS5 per-user chat memory store."""

    def __init__(self, settings: Settings, embedder: EmbeddingEngine) -> None:
        self._settings = settings
        self._embedder = embedder

    def _connect(self) -> sqlite3.Connection:
        conn = connect_rag_db(self._settings.memory_db_path)
        init_memory_schema(
            conn, embedding_dim=self._settings.yaml_config.rag.embedding_dim
        )
        return conn

    def add_memory(
        self,
        owner: str | None,
        content: str,
        category: str = "fact",
        importance: int = 3,
        pinned: bool = False,
        source_session_id: str = "",
    ) -> tuple[MemoryItem, bool]:
        """Insert a memory or refresh an existing near-duplicate for the same owner."""
        norm_owner = normalize_owner(owner)
        clean = " ".join(content.strip().split())
        if not clean:
            raise ValueError("Memory content must not be empty")
        if len(clean) > 600:
            clean = clean[:597].rstrip() + "..."
        norm_cat = _normalize_category(category)
        norm_imp = _clamp_importance(importance)
        cfg = self._settings.yaml_config.memory

        vec = self._embedder.embed_texts([clean], use_gpu=False)[0]
        now_str = _now_iso()

        conn = self._connect()
        try:
            # Check for near-duplicates scoped to this owner.
            try:
                vec_rows = conn.execute(
                    """
                    SELECT memory_id, distance
                    FROM memories_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance
                    """,
                    (serialize_float32(vec), 50),
                ).fetchall()
            except sqlite3.OperationalError:
                vec_rows = []

            if vec_rows:
                cand_ids = [int(r["memory_id"]) for r in vec_rows]
                dist_map = {int(r["memory_id"]): float(r["distance"]) for r in vec_rows}
                placeholders = ",".join("?" for _ in cand_ids)
                owner_rows = conn.execute(
                    f"SELECT * FROM memories WHERE owner = ? AND id IN ({placeholders})",
                    (norm_owner, *cand_ids),
                ).fetchall()
                best_row: sqlite3.Row | None = None
                best_sim = -1.0
                for row in owner_rows:
                    mid = int(row["id"])
                    sim = 1.0 - dist_map.get(mid, 1.0)
                    if sim > best_sim:
                        best_sim = sim
                        best_row = row
                if best_row is not None and best_sim >= cfg.dedup_similarity_threshold:
                    mid = int(best_row["id"])
                    new_imp = max(int(best_row["importance"]), norm_imp)
                    new_pinned = 1 if (bool(best_row["pinned"]) or pinned) else 0
                    new_acc = int(best_row["access_count"]) + 1
                    conn.execute(
                        """
                        UPDATE memories
                        SET importance = ?, pinned = ?, last_accessed_at = ?, access_count = ?
                        WHERE id = ? AND owner = ?
                        """,
                        (new_imp, new_pinned, now_str, new_acc, mid, norm_owner),
                    )
                    conn.commit()
                    refreshed = conn.execute(
                        "SELECT * FROM memories WHERE id = ?", (mid,)
                    ).fetchone()
                    return _row_to_item(refreshed, score=best_sim), True

            cur = conn.execute(
                """
                INSERT INTO memories(
                    owner, content, category, importance, pinned,
                    source_session_id, created_at, updated_at, last_accessed_at, access_count
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (
                    norm_owner,
                    clean,
                    norm_cat,
                    norm_imp,
                    1 if pinned else 0,
                    source_session_id.strip()[:64],
                    now_str,
                    now_str,
                    now_str,
                ),
            )
            mid = int(cur.lastrowid)
            conn.execute(
                "INSERT INTO memories_vec(memory_id, embedding) VALUES (?, ?)",
                (mid, serialize_float32(vec)),
            )
            conn.execute(
                "INSERT INTO memories_fts(rowid, content, category) VALUES (?, ?, ?)",
                (mid, clean, norm_cat),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM memories WHERE id = ?", (mid,)).fetchone()
            return _row_to_item(row, score=1.0), False
        finally:
            conn.close()

    def update_memory(
        self,
        owner: str | None,
        memory_id: int,
        content: str | None = None,
        category: str | None = None,
        importance: int | None = None,
        pinned: bool | None = None,
    ) -> MemoryItem:
        """Update an existing memory owned by owner."""
        norm_owner = normalize_owner(owner)
        if not self._settings.memory_db_path.exists():
            raise FileNotFoundError(f"Memory {memory_id} not found")

        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM memories WHERE id = ? AND owner = ?",
                (memory_id, norm_owner),
            ).fetchone()
            if row is None:
                raise FileNotFoundError(f"Memory {memory_id} not found")

            new_content = str(row["content"])
            content_changed = False
            if content is not None:
                cleaned = " ".join(content.strip().split())
                if not cleaned:
                    raise ValueError("Memory content must not be empty")
                if len(cleaned) > 600:
                    cleaned = cleaned[:597].rstrip() + "..."
                if cleaned != new_content:
                    new_content = cleaned
                    content_changed = True

            new_cat = (
                _normalize_category(category)
                if category is not None
                else str(row["category"])
            )
            new_imp = (
                _clamp_importance(importance)
                if importance is not None
                else int(row["importance"])
            )
            new_pinned = (1 if pinned else 0) if pinned is not None else int(row["pinned"])
            now_str = _now_iso()

            conn.execute(
                """
                UPDATE memories
                SET content = ?, category = ?, importance = ?, pinned = ?, updated_at = ?
                WHERE id = ? AND owner = ?
                """,
                (new_content, new_cat, new_imp, new_pinned, now_str, memory_id, norm_owner),
            )

            if content_changed:
                vec = self._embedder.embed_texts([new_content], use_gpu=False)[0]
                conn.execute(
                    "DELETE FROM memories_vec WHERE memory_id = ?", (memory_id,)
                )
                conn.execute(
                    "INSERT INTO memories_vec(memory_id, embedding) VALUES (?, ?)",
                    (memory_id, serialize_float32(vec)),
                )
            if content_changed or category is not None:
                conn.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
                conn.execute(
                    "INSERT INTO memories_fts(rowid, content, category) VALUES (?, ?, ?)",
                    (memory_id, new_content, new_cat),
                )

            conn.commit()
            updated = conn.execute(
                "SELECT * FROM memories WHERE id = ?", (memory_id,)
            ).fetchone()
            return _row_to_item(updated)
        finally:
            conn.close()

    def delete_memory(self, owner: str | None, memory_id: int) -> bool:
        """Delete a single memory if owned by owner."""
        norm_owner = normalize_owner(owner)
        if not self._settings.memory_db_path.exists():
            return False
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT id FROM memories WHERE id = ? AND owner = ?",
                (memory_id, norm_owner),
            ).fetchone()
            if row is None:
                return False
            _delete_memory_rows(conn, [memory_id])
            conn.commit()
            return True
        finally:
            conn.close()

    def clear_memories(self, owner: str | None, include_pinned: bool = False) -> int:
        """Delete all (or only unpinned) memories for owner."""
        norm_owner = normalize_owner(owner)
        if not self._settings.memory_db_path.exists():
            return 0
        conn = self._connect()
        try:
            if include_pinned:
                rows = conn.execute(
                    "SELECT id FROM memories WHERE owner = ?", (norm_owner,)
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT id FROM memories WHERE owner = ? AND pinned = 0",
                    (norm_owner,),
                ).fetchall()
            ids = [int(r["id"]) for r in rows]
            if ids:
                _delete_memory_rows(conn, ids)
                conn.commit()
            return len(ids)
        finally:
            conn.close()

    def list_memories(
        self,
        owner: str | None,
        limit: int = 200,
        query: str | None = None,
    ) -> list[MemoryItem]:
        """List memories for owner, optionally filtered by semantic/substring query."""
        norm_owner = normalize_owner(owner)
        if not self._settings.memory_db_path.exists():
            return []
        safe_limit = max(1, min(1000, int(limit)))
        if query and query.strip():
            hits = self.search(
                owner=norm_owner,
                query=query,
                top_k=min(safe_limit, 50),
                touch_accessed=False,
            )
            if hits:
                return hits
            # Substring fallback when semantic threshold filters out short keywords
            needle = f"%{query.strip().lower()}%"
            conn = self._connect()
            try:
                rows = conn.execute(
                    """
                    SELECT * FROM memories
                    WHERE owner = ? AND LOWER(content) LIKE ?
                    ORDER BY pinned DESC, importance DESC, updated_at DESC
                    LIMIT ?
                    """,
                    (norm_owner, needle, safe_limit),
                ).fetchall()
                return [_row_to_item(r) for r in rows]
            finally:
                conn.close()

        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM memories
                WHERE owner = ?
                ORDER BY pinned DESC, importance DESC, updated_at DESC
                LIMIT ?
                """,
                (norm_owner, safe_limit),
            ).fetchall()
            return [_row_to_item(r) for r in rows]
        finally:
            conn.close()

    def get_stats(self, owner: str | None = None) -> dict[str, Any]:
        """Return memory DB statistics (global or scoped to owner)."""
        db_path = self._settings.memory_db_path
        if not db_path.exists():
            return {
                "exists": False,
                "db_path": str(db_path),
                "total": 0,
                "pinned": 0,
                "size_bytes": 0,
            }
        conn = self._connect()
        try:
            if owner is not None:
                norm_owner = normalize_owner(owner)
                total = conn.execute(
                    "SELECT COUNT(*) AS c FROM memories WHERE owner = ?",
                    (norm_owner,),
                ).fetchone()["c"]
                pinned = conn.execute(
                    "SELECT COUNT(*) AS c FROM memories WHERE owner = ? AND pinned = 1",
                    (norm_owner,),
                ).fetchone()["c"]
            else:
                total = conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]
                pinned = conn.execute(
                    "SELECT COUNT(*) AS c FROM memories WHERE pinned = 1"
                ).fetchone()["c"]
            return {
                "exists": True,
                "db_path": str(db_path),
                "total": int(total),
                "pinned": int(pinned),
                "size_bytes": db_path.stat().st_size,
            }
        finally:
            conn.close()

    def search(
        self,
        owner: str | None,
        query: str,
        top_k: int | None = None,
        touch_accessed: bool = True,
    ) -> list[MemoryItem]:
        """Hybrid search (sqlite-vec + FTS5) with recency + importance composite scoring."""
        norm_owner = normalize_owner(owner)
        if not query.strip() or not self._settings.memory_db_path.exists():
            return []

        cfg = self._settings.yaml_config.memory
        k = max(1, top_k or cfg.top_k)
        candidate_k = max(k * 6, 30)

        query_vec = self._embedder.embed_query(query)
        fts_query = build_safe_fts_query(query)

        conn = self._connect()
        try:
            vec_sim: dict[int, float] = {}
            try:
                vec_rows = conn.execute(
                    """
                    SELECT memory_id, distance
                    FROM memories_vec
                    WHERE embedding MATCH ? AND k = ?
                    ORDER BY distance
                    """,
                    (serialize_float32(query_vec), candidate_k),
                ).fetchall()
                for row in vec_rows:
                    vec_sim[int(row["memory_id"])] = max(0.0, 1.0 - float(row["distance"]))
            except sqlite3.OperationalError:
                vec_sim = {}

            fts_hits: set[int] = set()
            if fts_query:
                try:
                    fts_rows = conn.execute(
                        """
                        SELECT rowid AS memory_id
                        FROM memories_fts
                        WHERE memories_fts MATCH ?
                        ORDER BY bm25(memories_fts)
                        LIMIT ?
                        """,
                        (fts_query, candidate_k),
                    ).fetchall()
                    fts_hits = {int(r["memory_id"]) for r in fts_rows}
                except sqlite3.OperationalError:
                    fts_hits = set()

            all_ids = list(set(vec_sim.keys()) | fts_hits)
            if not all_ids:
                return []

            placeholders = ",".join("?" for _ in all_ids)
            rows = conn.execute(
                f"SELECT * FROM memories WHERE owner = ? AND id IN ({placeholders})",
                (norm_owner, *all_ids),
            ).fetchall()
            if not rows:
                return []

            now_dt = datetime.now()
            half_life = max(1.0, cfg.recency_half_life_days)
            scored: list[MemoryItem] = []

            for row in rows:
                mid = int(row["id"])
                sim = vec_sim.get(mid, 0.55)
                last_dt = _parse_iso(str(row["last_accessed_at"]))
                age_days = max(0.0, (now_dt - last_dt).total_seconds() / 86400.0)
                recency = math.exp(-math.log(2.0) * age_days / half_life)
                imp_norm = int(row["importance"]) / 5.0

                score = (
                    cfg.similarity_weight * sim
                    + cfg.recency_weight * recency
                    + cfg.importance_weight * imp_norm
                )
                if mid in vec_sim and mid in fts_hits:
                    score += 0.04
                if bool(row["pinned"]):
                    score += 0.03

                if score >= cfg.min_score:
                    scored.append(_row_to_item(row, score=score))

            scored.sort(key=lambda item: item.score, reverse=True)
            selected = scored[:k]

            if touch_accessed and selected:
                now_str = _now_iso()
                for item in selected:
                    conn.execute(
                        """
                        UPDATE memories
                        SET last_accessed_at = ?, access_count = access_count + 1
                        WHERE id = ? AND owner = ?
                        """,
                        (now_str, item.id, norm_owner),
                    )
                conn.commit()

            return selected
        finally:
            conn.close()

    def prune(
        self,
        owner: str | None = None,
        ttl_days: int | None = None,
        max_per_user: int | None = None,
    ) -> MemoryPruneReport:
        """Delete stale low-importance unpinned memories and enforce per-user hard cap."""
        cfg = self._settings.yaml_config.memory
        eff_ttl = cfg.ttl_days if ttl_days is None else ttl_days
        eff_cap = cfg.max_memories_per_user if max_per_user is None else max_per_user

        if not self._settings.memory_db_path.exists():
            return MemoryPruneReport(
                owner=normalize_owner(owner) if owner is not None else "*",
                ttl_deleted=0,
                cap_deleted=0,
                remaining=0,
            )

        conn = self._connect()
        try:
            if owner is not None:
                owners = [normalize_owner(owner)]
                label = owners[0]
            else:
                owner_rows = conn.execute(
                    "SELECT DISTINCT owner FROM memories"
                ).fetchall()
                owners = [str(r["owner"]) for r in owner_rows]
                label = "*"

            total_ttl_deleted = 0
            total_cap_deleted = 0
            now_dt = datetime.now()

            for ow in owners:
                if eff_ttl > 0:
                    cutoff = (now_dt - timedelta(days=eff_ttl)).strftime(
                        "%Y-%m-%dT%H:%M:%S"
                    )
                    stale_rows = conn.execute(
                        """
                        SELECT id FROM memories
                        WHERE owner = ? AND pinned = 0 AND importance <= 2 AND last_accessed_at < ?
                        """,
                        (ow, cutoff),
                    ).fetchall()
                    stale_ids = [int(r["id"]) for r in stale_rows]
                    if stale_ids:
                        _delete_memory_rows(conn, stale_ids)
                        total_ttl_deleted += len(stale_ids)

                if eff_cap > 0:
                    count_row = conn.execute(
                        "SELECT COUNT(*) AS c FROM memories WHERE owner = ?", (ow,)
                    ).fetchone()
                    total_for_owner = int(count_row["c"])
                    excess = total_for_owner - eff_cap
                    if excess > 0:
                        unpinned = conn.execute(
                            "SELECT * FROM memories WHERE owner = ? AND pinned = 0",
                            (ow,),
                        ).fetchall()
                        ranked: list[tuple[float, int]] = []
                        for r in unpinned:
                            age_days = max(
                                0.0,
                                (now_dt - _parse_iso(str(r["last_accessed_at"]))).total_seconds()
                                / 86400.0,
                            )
                            retention = (
                                int(r["importance"]) * 20.0
                                + min(int(r["access_count"]), 20) * 2.0
                                - age_days * 0.5
                            )
                            ranked.append((retention, int(r["id"])))
                        ranked.sort(key=lambda pair: pair[0])
                        evict_ids = [mid for _, mid in ranked[:excess]]
                        if evict_ids:
                            _delete_memory_rows(conn, evict_ids)
                            total_cap_deleted += len(evict_ids)

            conn.commit()
            if owner is not None:
                rem = conn.execute(
                    "SELECT COUNT(*) AS c FROM memories WHERE owner = ?", (owners[0],)
                ).fetchone()["c"]
            else:
                rem = conn.execute("SELECT COUNT(*) AS c FROM memories").fetchone()["c"]

            return MemoryPruneReport(
                owner=label,
                ttl_deleted=total_ttl_deleted,
                cap_deleted=total_cap_deleted,
                remaining=int(rem),
            )
        finally:
            conn.close()


def format_memory_context(items: list[MemoryItem], max_chars: int = 1600) -> str:
    """Format retrieved user memories into a compact system context block."""
    if not items:
        return ""
    lines = ["[User Memory]"]
    used = len(lines[0])
    for item in items:
        line = f"- [{item.category}] {item.content}"
        if used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    if len(lines) == 1:
        return ""
    return "\n".join(lines)


def should_consider_turn(
    user_text: str, assistant_text: str, cfg: MemoryConfig
) -> bool:
    """Fast 0-ms CPU gate deciding whether a turn is worth inspecting for memory."""
    clean_user = user_text.strip()
    if not clean_user or not assistant_text.strip():
        return False
    if _EXPLICIT_TRIGGER_RE.search(clean_user):
        return True
    return len(clean_user) >= cfg.min_user_chars


def _parse_operations_json(raw_text: str) -> list[dict[str, Any]]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    ops = data.get("operations") if isinstance(data, dict) else None
    if not isinstance(ops, list):
        return []
    return [op for op in ops if isinstance(op, dict)]


async def extract_and_apply_memories(
    store: MemoryStore,
    llm: Any,
    router: Any,
    owner: str,
    user_text: str,
    assistant_text: str,
    session_id: str = "",
    cfg: MemoryConfig | None = None,
) -> dict[str, int]:
    """Run a fast non-thinking LLM extraction call and apply ADD/UPDATE/DELETE ops."""
    norm_owner = normalize_owner(owner)
    counts = {"added": 0, "updated": 0, "deleted": 0, "deduplicated": 0}
    max_tokens = cfg.extraction_max_tokens if cfg is not None else 300

    async with _EXTRACTION_LOCK:
        existing = await asyncio.to_thread(
            store.search, norm_owner, user_text, 5, False
        )
        existing_block = (
            "\n".join(
                f"- id={m.id} [{m.category}, imp={m.importance}]: {m.content}"
                for m in existing
            )
            if existing
            else "(none)"
        )
        prompt_messages = [
            {
                "role": "system",
                "content": (
                    "You are a memory extractor for a personal AI assistant. "
                    "Extract ONLY durable, user-specific facts, preferences, ongoing projects, "
                    "or explicit decisions from the user's message. "
                    "Ignore general knowledge, greetings, and one-off code/Q&A requests.\n"
                    "Compare with Existing Memories and output ONLY valid JSON:\n"
                    '{"operations": [{"action": "ADD"|"UPDATE"|"DELETE", "id": null|int, '
                    '"content": "concise 1-sentence fact in user language", '
                    '"category": "fact|preference|project|decision|episode", "importance": 1..5}]}\n'
                    'If nothing should be stored or changed, output {"operations": []}.'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Existing Memories:\n{existing_block}\n\n"
                    f"User Message:\n{user_text.strip()[:1200]}\n\n"
                    f"Assistant Reply (context):\n{assistant_text.strip()[:800]}"
                ),
            },
        ]
        decision = router.route("", force_mode="fast")
        try:
            raw, _, _ = await llm.chat(
                messages=prompt_messages,
                decision=decision,
                max_tokens=max_tokens,
                temperature=0.0,
            )
        except Exception:
            return counts

        ops = _parse_operations_json(raw)[:3]
        for op in ops:
            action = str(op.get("action") or "").strip().upper()
            mem_id = op.get("id")
            content = str(op.get("content") or "").strip()
            category = str(op.get("category") or "fact")
            raw_imp = op.get("importance")
            try:
                importance = int(raw_imp) if raw_imp is not None else 3
            except (TypeError, ValueError):
                importance = 3

            if action == "ADD" and content:
                try:
                    _, dedup = await asyncio.to_thread(
                        store.add_memory,
                        norm_owner,
                        content,
                        category,
                        importance,
                        False,
                        session_id,
                    )
                    if dedup:
                        counts["deduplicated"] += 1
                    else:
                        counts["added"] += 1
                except ValueError:
                    continue
            elif action == "UPDATE" and mem_id is not None and content:
                try:
                    await asyncio.to_thread(
                        store.update_memory,
                        norm_owner,
                        int(mem_id),
                        content,
                        category,
                        importance,
                        None,
                    )
                    counts["updated"] += 1
                except (FileNotFoundError, ValueError, TypeError):
                    continue
            elif action == "DELETE" and mem_id is not None:
                try:
                    deleted = await asyncio.to_thread(
                        store.delete_memory, norm_owner, int(mem_id)
                    )
                    if deleted:
                        counts["deleted"] += 1
                except (ValueError, TypeError):
                    continue

    return counts


def schedule_memory_extraction(
    store: MemoryStore,
    llm: Any,
    router: Any,
    owner: str,
    user_text: str,
    assistant_text: str,
    session_id: str = "",
    cfg: MemoryConfig | None = None,
) -> asyncio.Task[Any] | None:
    """Schedule non-blocking post-turn memory extraction if turn passes CPU gate."""
    eff_cfg = cfg or MemoryConfig()
    if not should_consider_turn(user_text, assistant_text, eff_cfg):
        return None
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return None

    async def _runner() -> dict[str, int]:
        try:
            return await extract_and_apply_memories(
                store=store,
                llm=llm,
                router=router,
                owner=owner,
                user_text=user_text,
                assistant_text=assistant_text,
                session_id=session_id,
                cfg=eff_cfg,
            )
        except Exception:
            return {"added": 0, "updated": 0, "deleted": 0, "deduplicated": 0}

    task = loop.create_task(_runner())
    _PENDING_TASKS.add(task)
    task.add_done_callback(_PENDING_TASKS.discard)
    return task


async def wait_for_pending_extractions() -> None:
    """Await all currently scheduled background memory extractions (useful in tests)."""
    if not _PENDING_TASKS:
        return
    await asyncio.gather(*list(_PENDING_TASKS), return_exceptions=True)

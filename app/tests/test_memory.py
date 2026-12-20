"""Tests for per-user RAG-backed Chat Memory store, retrieval, pruning, extraction, and API."""

from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from wintermute.client import StreamStats
from wintermute.config import MemoryConfig, Settings, YAMLConfig, clear_settings_cache, ensure_directories
from wintermute.core import WintermuteCore
from wintermute.rag.db import connect_rag_db
from wintermute.rag.memory import (
    MemoryStore,
    extract_and_apply_memories,
    format_memory_context,
    should_consider_turn,
)
from wintermute.router import HeuristicRouter

_TEST_TOKEN = "memory-secret-token-98765"
_AUTH_HEADERS = {"Authorization": f"Bearer {_TEST_TOKEN}"}


class FakeEmbedder:
    """Deterministic 8-dim CPU embedder for fast unit tests without model downloads."""

    def embed_texts(self, texts: list[str], use_gpu: bool = False) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        # Bag-of-words hashed into 8 normalized dimensions so similar texts align closely
        vec = [0.0] * 8
        tokens = [tok.strip(".,!?:;\"'()").lower() for tok in query.split() if tok.strip()]
        if not tokens:
            return [1.0] + [0.0] * 7
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = digest[0] % 8
            sign = 1.0 if digest[1] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]


def _make_settings(tmp_path: Path, **mem_overrides: Any) -> Settings:
    yaml_cfg = YAMLConfig()
    yaml_cfg.rag.embedding_dim = 8
    yaml_cfg.memory = MemoryConfig(**mem_overrides)
    s = Settings(
        wintermute_root=tmp_path,
        wintermute_config_path=tmp_path / "app" / "config.yaml",
        yaml_config=yaml_cfg,
    )
    ensure_directories(s)
    return s


def test_memory_crud_dedup_and_owner_isolation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings, FakeEmbedder())  # type: ignore[arg-type]

    m1, dedup1 = store.add_memory("local", "Ich nutze Python 3.12 unter Windows 11", category="fact", importance=4)
    assert not dedup1
    assert m1.owner == "local"
    assert m1.importance == 4

    # Exact/near-duplicate for same owner refreshes access_count instead of inserting
    m1_dup, dedup2 = store.add_memory("local", "Ich nutze Python 3.12 unter Windows 11", category="fact", importance=5)
    assert dedup2 is True
    assert m1_dup.id == m1.id
    assert m1_dup.access_count == 1
    assert m1_dup.importance == 5

    # Different owner stores isolated entry and cannot see or delete local's entry
    alice_m, dedup_alice = store.add_memory("alice", "Alice bevorzugt kurze Antworten", category="preference", importance=3)
    assert not dedup_alice
    assert alice_m.owner == "alice"

    assert len(store.list_memories("local")) == 1
    assert len(store.list_memories("alice")) == 1
    assert store.delete_memory("alice", m1.id) is False

    # Update & pin
    updated = store.update_memory("local", m1.id, content="Ich nutze Python 3.12 und RTX 5070", pinned=True)
    assert updated.pinned is True
    assert "RTX 5070" in updated.content

    # Search & access count bump
    hits = store.search("local", "Python RTX 5070")
    assert len(hits) == 1
    assert hits[0].id == m1.id
    assert store.list_memories("local")[0].access_count == 2

    # Clear unpinned leaves pinned intact; include_pinned=True removes all
    assert store.clear_memories("local", include_pinned=False) == 0
    assert store.clear_memories("local", include_pinned=True) == 1
    assert store.list_memories("local") == []
    assert len(store.list_memories("alice")) == 1


def test_memory_pruning_ttl_and_hard_cap(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, ttl_days=30, max_memories_per_user=2)
    store = MemoryStore(settings, FakeEmbedder())  # type: ignore[arg-type]

    old_unpinned, _ = store.add_memory("local", "Alte unwichtige Notiz alpha", importance=2, pinned=False)
    old_pinned, _ = store.add_memory("local", "Alte gepinnte Notiz beta", importance=1, pinned=True)
    fresh_low, _ = store.add_memory("local", "Frische Notiz gamma", importance=2, pinned=False)
    fresh_high, _ = store.add_memory("local", "Wichtiges Projekt delta", importance=5, pinned=False)

    # Backdate old_unpinned and old_pinned to 45 days ago
    old_ts = (datetime.now() - timedelta(days=45)).strftime("%Y-%m-%dT%H:%M:%S")
    conn = connect_rag_db(settings.memory_db_path)
    try:
        conn.execute(
            "UPDATE memories SET last_accessed_at = ? WHERE id IN (?, ?)",
            (old_ts, old_unpinned.id, old_pinned.id),
        )
        conn.commit()
    finally:
        conn.close()

    report = store.prune("local")
    # old_unpinned deleted by TTL (1); remaining 3 > cap 2 => fresh_low evicted by cap (1)
    assert report.ttl_deleted == 1
    assert report.cap_deleted == 1
    assert report.remaining == 2

    remaining_ids = {m.id for m in store.list_memories("local")}
    assert old_pinned.id in remaining_ids
    assert fresh_high.id in remaining_ids


def test_should_consider_turn_and_format_context(tmp_path: Path) -> None:
    cfg = MemoryConfig(min_user_chars=20)
    assert should_consider_turn("hi", "hello", cfg) is False
    assert should_consider_turn("Merk dir X", "ok", cfg) is True
    assert should_consider_turn("Ich arbeite aktuell an Wintermute auf Windows", "cool", cfg) is True

    settings = _make_settings(tmp_path)
    store = MemoryStore(settings, FakeEmbedder())  # type: ignore[arg-type]
    m1, _ = store.add_memory("local", "User bevorzugt Schweizer Rechtschreibung mit ss", category="preference")
    ctx = format_memory_context([m1], max_chars=500)
    assert "[User Memory]" in ctx
    assert "[preference]" in ctx
    assert "Schweizer Rechtschreibung" in ctx


@pytest.mark.asyncio
async def test_extract_and_apply_memories_with_mock_llm(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    store = MemoryStore(settings, FakeEmbedder())  # type: ignore[arg-type]
    existing, _ = store.add_memory("local", "User wohnt in Zürich", category="fact", importance=3)
    router = HeuristicRouter(settings.yaml_config.router)

    class _FakeLLM:
        def __init__(self, reply: str) -> None:
            self._reply = reply

        async def chat(self, **_kwargs: Any) -> tuple[str, str, StreamStats]:
            return (
                self._reply,
                "",
                StreamStats(ttft_ms=1.0, total_ms=5.0, completion_tokens=20, tokens_per_second=100.0),
            )

    llm_ok = _FakeLLM(
        '```json\n{"operations": ['
        f'{{"action": "UPDATE", "id": {existing.id}, "content": "User wohnt in Zumikon", "category": "fact", "importance": 4}}, '
        '{"action": "ADD", "id": null, "content": "User nutzt eine RTX 5070", "category": "fact", "importance": 4}'
        ']}\n```'
    )
    res = await extract_and_apply_memories(
        store=store,
        llm=llm_ok,
        router=router,
        owner="local",
        user_text="Ich wohne jetzt in Zumikon und habe eine RTX 5070.",
        assistant_text="Alles klar!",
        cfg=settings.yaml_config.memory,
    )
    assert res["updated"] == 1
    assert res["added"] == 1

    contents = [m.content for m in store.list_memories("local")]
    assert "User wohnt in Zumikon" in contents
    assert "User nutzt eine RTX 5070" in contents

    # Malformed LLM output is handled gracefully without raising
    res_bad = await extract_and_apply_memories(
        store=store,
        llm=_FakeLLM("not valid json at all"),
        router=router,
        owner="local",
        user_text="Ich mag Kaffee und Tee.",
        assistant_text="Gut!",
        cfg=settings.yaml_config.memory,
    )
    assert res_bad == {"added": 0, "updated": 0, "deleted": 0, "deduplicated": 0}


@pytest.mark.asyncio
async def test_core_prepare_turn_injects_memory_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _make_settings(tmp_path)
    core = WintermuteCore(settings=settings)
    monkeypatch.setattr(core, "embedder", FakeEmbedder())
    core.memory = MemoryStore(settings, core.embedder)

    core.add_memory("local", "User programmiert bevorzugt in Python", category="preference", importance=5)

    prep_on = await core.prepare_turn(
        messages=[{"role": "user", "content": "Welche Sprache passt für Python?"}],
        use_memory=True,
        memory_owner="local",
    )
    assert len(prep_on.memory_items) == 1
    assert "[User Memory]" in prep_on.messages[0]["content"]
    assert "User programmiert bevorzugt in Python" in prep_on.messages[0]["content"]

    prep_off = await core.prepare_turn(
        messages=[{"role": "user", "content": "Welche Sprache passt für Python?"}],
        use_memory=False,
        memory_owner="local",
    )
    assert prep_off.memory_items == []
    assert "[User Memory]" not in prep_off.messages[0]["content"]


def test_api_memory_endpoints_and_owner_scoping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import api_mcp_server

    monkeypatch.setenv("WINTERMUTE_ROOT", str(tmp_path))
    monkeypatch.setenv("WINTERMUTE_CONFIG_PATH", str(tmp_path / "app" / "config.yaml"))
    monkeypatch.setenv("API_BEARER_TOKEN", _TEST_TOKEN)
    clear_settings_cache()
    settings = _make_settings(tmp_path)
    # Write config.yaml so get_settings() picks up embedding_dim=8
    (tmp_path / "app").mkdir(parents=True, exist_ok=True)
    (tmp_path / "app" / "config.yaml").write_text("rag:\n  embedding_dim: 8\n", encoding="utf-8")
    clear_settings_cache()

    monkeypatch.setattr(
        "wintermute.rag.embeddings.EmbeddingEngine.embed_texts",
        lambda self, texts, use_gpu=False: FakeEmbedder().embed_texts(texts, use_gpu=use_gpu),
    )
    monkeypatch.setattr(
        "wintermute.rag.embeddings.EmbeddingEngine.embed_query",
        lambda self, query: FakeEmbedder().embed_query(query),
    )

    client = TestClient(api_mcp_server.app)
    # Admin ("local") adds a memory
    r_add = client.post(
        "/api/memory",
        headers={**_AUTH_HEADERS, "X-Wintermute-User": "marcel", "X-Wintermute-Role": "admin"},
        json={"content": "Admin nutzt Wintermute täglich", "category": "fact", "importance": 4},
    )
    assert r_add.status_code == 200
    mem_id = r_add.json()["memory"]["id"]

    # Standard user "alice" sees 0 memories and cannot delete admin's memory
    r_alice = client.get(
        "/api/memory",
        headers={**_AUTH_HEADERS, "X-Wintermute-User": "alice", "X-Wintermute-Role": "user"},
    )
    assert r_alice.status_code == 200
    assert r_alice.json()["memories"] == []

    r_alice_del = client.delete(
        f"/api/memory/{mem_id}",
        headers={**_AUTH_HEADERS, "X-Wintermute-User": "alice", "X-Wintermute-Role": "user"},
    )
    assert r_alice_del.status_code == 404

    # Admin pins, lists, prunes, and deletes
    r_pin = client.patch(
        f"/api/memory/{mem_id}",
        headers=_AUTH_HEADERS,
        json={"pinned": True},
    )
    assert r_pin.status_code == 200
    assert r_pin.json()["memory"]["pinned"] is True

    r_prune = client.post("/api/memory/prune", headers=_AUTH_HEADERS)
    assert r_prune.status_code == 200
    assert r_prune.json()["remaining"] == 1

    r_del = client.delete(f"/api/memory/{mem_id}", headers=_AUTH_HEADERS)
    assert r_del.status_code == 200

    clear_settings_cache()

"""Fault-tolerant document parser and incremental RAG indexer."""

from __future__ import annotations

import hashlib
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bs4 import BeautifulSoup
from lxml import etree

from wintermute.config import Settings, resolve_safe_path
from wintermute.rag.db import (
    connect_rag_db,
    delete_document_and_chunks,
    init_rag_schema,
    serialize_float32,
)
from wintermute.rag.embeddings import EmbeddingEngine
from wintermute.rag.tagger import derive_tags, merge_tags


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Extracted text and metadata from a local file."""

    title: str
    text: str


@dataclass(slots=True)
class IngestReport:
    """Summary of an indexing run."""

    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    deleted: int = 0
    chunks_added: int = 0
    errors: list[str] = field(default_factory=list)
    mode: str = "cpu"
    duration_seconds: float = 0.0


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest of a file without loading it fully into RAM."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_pdf(file_path: Path) -> ParsedDocument:
    """Extract text from PDF using pypdf with pdfplumber fallback."""
    title = file_path.stem
    pages: list[str] = []
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        if reader.metadata and reader.metadata.title:
            title = str(reader.metadata.title).strip() or title
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append(extracted.strip())
    except Exception:
        pages = []

    if not pages:
        import pdfplumber

        with pdfplumber.open(str(file_path)) as pdf:
            for page in pdf.pages:
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages.append(extracted.strip())

    return ParsedDocument(title=title, text="\n\n".join(pages))


def parse_docx(file_path: Path) -> ParsedDocument:
    """Extract paragraphs and tables from a DOCX file."""
    from docx import Document

    doc = Document(str(file_path))
    parts: list[str] = []
    for para in doc.paragraphs:
        txt = para.text.strip()
        if txt:
            parts.append(txt)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    title = doc.core_properties.title or file_path.stem
    return ParsedDocument(title=str(title).strip() or file_path.stem, text="\n".join(parts))


def parse_html(file_path: Path) -> ParsedDocument:
    """Extract clean text and title from an HTML file."""
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    soup = BeautifulSoup(raw, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else file_path.stem
    for tag in soup(["script", "style", "noscript", "nav", "footer", "svg"]):
        tag.decompose()
    lines = [ln.strip() for ln in soup.get_text("\n", strip=True).splitlines() if ln.strip()]
    return ParsedDocument(title=title or file_path.stem, text="\n".join(lines))


def parse_xml(file_path: Path) -> ParsedDocument:
    """Fault-tolerantly extract text nodes from XML without external entity resolution."""
    raw = file_path.read_bytes()
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(raw, parser=parser)
    if root is None:
        return ParsedDocument(title=file_path.stem, text="")
    texts = [t.strip() for t in root.itertext() if t and t.strip()]
    return ParsedDocument(title=file_path.stem, text="\n".join(texts))


def parse_text(file_path: Path) -> ParsedDocument:
    """Read plain text or Markdown, extracting first '# Heading' as title if present."""
    raw = file_path.read_text(encoding="utf-8", errors="replace").strip()
    title = file_path.stem
    if file_path.suffix.lower() == ".md":
        for line in raw.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                title = stripped[2:].strip() or title
                break
    return ParsedDocument(title=title, text=raw)


_TEXT_CODE_EXTS = {
    ".md", ".txt", ".py", ".sh", ".ps1", ".php", ".js", ".ts", ".css",
    ".sql", ".yaml", ".yml", ".json", ".gd", ".c", ".h", ".cpp", ".rs", ".go",
}


def parse_document(file_path: Path) -> ParsedDocument:
    """Dispatch document parsing based on file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return parse_pdf(file_path)
    if ext == ".docx":
        return parse_docx(file_path)
    if ext in (".html", ".htm"):
        return parse_html(file_path)
    if ext == ".xml":
        return parse_xml(file_path)
    if ext in _TEXT_CODE_EXTS:
        return parse_text(file_path)
    raise ValueError(f"Unsupported file extension: {ext}")


_BASE64_BLOCK_RE = re.compile(
    r"^begin-base64\s+\d+\s+[^\n]+\n.*?^====\s*$",
    re.MULTILINE | re.DOTALL,
)
_UUENCODE_BLOCK_RE = re.compile(
    r"^begin\s+[0-7]{3,4}\s+[^\n]+\n.*?^end\s*$",
    re.MULTILINE | re.DOTALL,
)
_DENSE_B64_RUN_RE = re.compile(r"(?:^[A-Za-z0-9+/=]{60,}\r?\n){12,}", re.MULTILINE)


def clean_embedded_blobs(text: str, max_chars: int = 500000) -> str:
    """Strip embedded Base64/uuencode binary blobs and cap per-file character length."""
    cleaned = _BASE64_BLOCK_RE.sub("[embedded base64 archive omitted]", text)
    cleaned = _UUENCODE_BLOCK_RE.sub("[embedded uuencode archive omitted]", cleaned)
    cleaned = _DENSE_B64_RUN_RE.sub("[embedded encoded data omitted]\n", cleaned)
    if max_chars > 0 and len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[truncated]"
    return cleaned


def chunk_text(text: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> list[str]:
    """Split text into overlapping chunks, preferring paragraph/line boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    overlap = max(0, min(chunk_overlap, chunk_size - 1))

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total:
        end = min(start + chunk_size, total)
        if end < total:
            split_at = cleaned.rfind("\n", start + chunk_size // 2, end)
            if split_at == -1:
                split_at = cleaned.rfind(" ", start + chunk_size // 2, end)
            if split_at > start:
                end = split_at
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total:
            break
        start = max(end - overlap, start + 1)
    return chunks


def _is_llama_server_running() -> bool:
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "(Get-Process -Name 'llama-server' -ErrorAction SilentlyContinue) -ne $null"],
        capture_output=True,
        text=True,
        check=False,
    )
    return "True" in proc.stdout


def _run_start_script(
    script_path: Path, action: str, model_path: Path | None = None
) -> None:
    cmd = [
        "powershell",
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(script_path),
        "-Action",
        action,
    ]
    if model_path is not None:
        cmd.extend(["-ModelPath", str(model_path)])

    log_path = script_path.parent.parent / "logs" / "llama-script.log"
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8", errors="replace") as log_fh:
            proc = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                creationflags=creationflags,
                timeout=90,
                check=False,
            )
    except OSError:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
            timeout=90,
            check=False,
        )

    if proc.returncode != 0:
        detail = f"exit code {proc.returncode}"
        try:
            tail = log_path.read_text(encoding="utf-8", errors="replace").strip()
            if tail:
                detail = tail[-600:]
        except OSError:
            pass
        raise RuntimeError(f"start_server.ps1 -Action {action} failed: {detail}")


class DocumentIndexer:
    """Incremental indexer for D:\\Wintermute\\docs into sqlite-vec + FTS5."""

    def __init__(self, settings: Settings, embedder: EmbeddingEngine) -> None:
        self._settings = settings
        self._embedder = embedder

    def ingest(
        self,
        use_gpu: bool = False,
        docs_dir: Path | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> IngestReport:
        """Scan docs_dir, incrementally update sqlite-vec/FTS5, and prune deleted files."""
        start_t = time.perf_counter()
        rag_cfg = self._settings.yaml_config.rag
        target_dir = (
            resolve_safe_path(self._settings.wintermute_root, docs_dir)
            if docs_dir is not None
            else self._settings.docs_dir.resolve()
        )
        target_dir.mkdir(parents=True, exist_ok=True)

        report = IngestReport(mode="gpu" if use_gpu else "cpu")
        allowed_exts = {ext.lower() for ext in rag_cfg.allowed_extensions}

        discovered: dict[str, Path] = {}
        for path in sorted(target_dir.rglob("*")):
            if path.is_file() and path.suffix.lower() in allowed_exts:
                discovered[str(path.resolve())] = path.resolve()

        conn = connect_rag_db(self._settings.rag_db_path)
        init_rag_schema(conn, embedding_dim=rag_cfg.embedding_dim)

        llama_was_running = False
        active_model_path: Path | None = None
        try:
            existing_rows = conn.execute(
                "SELECT id, source_path, sha256 FROM documents WHERE source_type = 'file'"
            ).fetchall()
            existing_map = {
                str(r["source_path"]): (int(r["id"]), str(r["sha256"]))
                for r in existing_rows
            }

            # Prune deleted local files
            for old_path, (doc_id, _) in existing_map.items():
                if old_path not in discovered:
                    delete_document_and_chunks(conn, doc_id)
                    report.deleted += 1
            conn.commit()

            # Determine new or modified files
            to_process: list[tuple[Path, str, int | None]] = []
            for path_str, file_path in discovered.items():
                try:
                    sha = compute_sha256(file_path)
                except Exception as exc:
                    report.errors.append(f"{file_path.name}: {exc}")
                    continue

                if path_str in existing_map:
                    doc_id, old_sha = existing_map[path_str]
                    if old_sha == sha:
                        report.skipped += 1
                        continue
                    to_process.append((file_path, sha, doc_id))
                else:
                    to_process.append((file_path, sha, None))

            if to_process:
                if use_gpu and self._settings.start_script_path.exists():
                    llama_was_running = _is_llama_server_running()
                    if llama_was_running:
                        from wintermute.models import ModelManager

                        active_model_path = ModelManager(self._settings).get_active_model_path()
                        _run_start_script(self._settings.start_script_path, "stop")

                total_docs = len(to_process)
                for idx_doc, (file_path, sha, existing_doc_id) in enumerate(to_process, start=1):
                    if on_progress is not None:
                        on_progress(f"INDEXING [{idx_doc}/{total_docs}] :: {file_path.name}")
                    try:
                        parsed = parse_document(file_path)
                        cleaned_text = clean_embedded_blobs(
                            parsed.text, max_chars=rag_cfg.max_file_chars
                        )
                        chunks = chunk_text(
                            cleaned_text,
                            chunk_size=rag_cfg.chunk_size,
                            chunk_overlap=rag_cfg.chunk_overlap,
                        )
                        if not chunks:
                            report.errors.append(
                                f"{file_path.name}: no extractable text"
                            )
                            continue

                        if not use_gpu and len(chunks) > 64:
                            vectors: list[list[float]] = []
                            for b_start in range(0, len(chunks), 64):
                                batch = chunks[b_start : b_start + 64]
                                vectors.extend(self._embedder.embed_texts(batch, use_gpu=False))
                                if on_progress is not None:
                                    done_c = min(b_start + len(batch), len(chunks))
                                    on_progress(
                                        f"INDEXING [{idx_doc}/{total_docs}] :: {file_path.name} ({done_c}/{len(chunks)} chunks)"
                                    )
                        else:
                            vectors = self._embedder.embed_texts(chunks, use_gpu=use_gpu)
                        now_iso = datetime.now(timezone.utc).isoformat()
                        mtime_iso = datetime.fromtimestamp(
                            file_path.stat().st_mtime, tz=timezone.utc
                        ).isoformat()

                        if existing_doc_id is not None:
                            delete_document_and_chunks(conn, existing_doc_id)
                            report.updated += 1
                        else:
                            report.indexed += 1

                        tags_csv = derive_tags(
                            source_path=str(file_path),
                            title=parsed.title,
                            file_ext=file_path.suffix.lower(),
                            text=cleaned_text,
                            docs_root=target_dir,
                            tag_rules=rag_cfg.tag_rules,
                        )
                        cur = conn.execute(
                            """
                            INSERT INTO documents
                                (source_path, source_type, file_ext, title, url, sha256, modified_at, indexed_at, tags)
                            VALUES (?, 'file', ?, ?, '', ?, ?, ?, ?)
                            """,
                            (
                                str(file_path),
                                file_path.suffix.lower(),
                                parsed.title,
                                sha,
                                mtime_iso,
                                now_iso,
                                tags_csv,
                            ),
                        )
                        new_doc_id = int(cur.lastrowid)

                        for idx, (chunk_str, vec) in enumerate(zip(chunks, vectors)):
                            c_cur = conn.execute(
                                """
                                INSERT INTO chunks (document_id, chunk_index, section, content)
                                VALUES (?, ?, ?, ?)
                                """,
                                (new_doc_id, idx, parsed.title, chunk_str),
                            )
                            chunk_id = int(c_cur.lastrowid)
                            conn.execute(
                                "INSERT INTO chunks_vec (chunk_id, embedding) VALUES (?, ?)",
                                (chunk_id, serialize_float32(vec)),
                            )
                            conn.execute(
                                "INSERT INTO chunks_fts (rowid, content, section, title) VALUES (?, ?, ?, ?)",
                                (chunk_id, chunk_str, parsed.title, parsed.title),
                            )
                            report.chunks_added += 1

                        conn.commit()
                    except Exception as exc:
                        conn.rollback()
                        report.errors.append(f"{file_path.name}: {exc}")
        finally:
            conn.close()
            if llama_was_running and self._settings.start_script_path.exists():
                _run_start_script(
                    self._settings.start_script_path, "start", model_path=active_model_path
                )

        report.duration_seconds = round(time.perf_counter() - start_t, 2)
        return report


def retag_existing_documents(settings: Settings) -> dict[str, int]:
    """Backfill automatic tags for all existing RAG documents without re-embedding."""
    from wintermute.rag.tagger import derive_tags, merge_tags

    if not settings.rag_db_path.exists():
        return {"total": 0, "updated": 0, "tagged": 0}

    rag_cfg = settings.yaml_config.rag
    conn = connect_rag_db(settings.rag_db_path)
    init_rag_schema(conn, embedding_dim=rag_cfg.embedding_dim)
    try:
        rows = conn.execute(
            """
            SELECT
                d.id,
                d.source_path,
                d.source_type,
                d.file_ext,
                d.title,
                d.url,
                d.tags,
                COALESCE(
                    (SELECT c.content FROM chunks c WHERE c.document_id = d.id ORDER BY c.chunk_index ASC LIMIT 1),
                    ''
                ) AS sample_text
            FROM documents d
            """
        ).fetchall()

        updated = 0
        tagged = 0
        for row in rows:
            auto_csv = derive_tags(
                source_path=row["source_path"],
                title=row["title"],
                url=row["url"] or None,
                file_ext=row["file_ext"],
                text=row["sample_text"],
                docs_root=settings.docs_dir,
                tag_rules=rag_cfg.tag_rules,
            )
            auto_list = [t for t in auto_csv.split(",") if t]
            merged = merge_tags(row["tags"], auto_list)
            if merged:
                tagged += 1
            if merged != (row["tags"] or ""):
                conn.execute(
                    "UPDATE documents SET tags = ? WHERE id = ?",
                    (merged, int(row["id"])),
                )
                updated += 1
        conn.commit()
        return {"total": len(rows), "updated": updated, "tagged": tagged}
    finally:
        conn.close()

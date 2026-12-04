"""Generic web resource & archive downloader, safe extractor, and RAG ingestor."""

from __future__ import annotations

import asyncio
import hashlib
import re
import tarfile
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import unquote, urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

from wintermute.config import Settings, resolve_safe_path
from wintermute.rag.indexer import DocumentIndexer
from wintermute.rag.web_ingest import WebIngestor
from wintermute.tools.web_search import _validate_http_url

ARCHIVE_EXTS = (".tar.gz", ".tgz", ".zip", ".tar")
DOC_EXTS = (
    ".pdf", ".docx", ".html", ".htm", ".xml", ".md", ".txt",
    ".py", ".sh", ".ps1", ".php", ".js", ".ts", ".css", ".sql",
    ".yaml", ".yml", ".json", ".gd", ".c", ".h", ".cpp", ".rs", ".go",
)
_ALL_SUPPORTED_EXTS = ARCHIVE_EXTS + DOC_EXTS
_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")
_GITHUB_REPO_RE = re.compile(r"^/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+?)(?:\.git)?/?$")


def resolve_github_repo_zip(url: str) -> tuple[str, str] | None:
    """If URL points to a GitHub repository root, return (zipball_url, local_filename)."""
    parsed = urlparse(url.strip())
    if parsed.netloc.lower() not in ("github.com", "www.github.com"):
        return None
    m = _GITHUB_REPO_RE.match(parsed.path)
    if not m:
        return None
    owner, repo = m.group(1), m.group(2)
    return (
        f"https://api.github.com/repos/{owner}/{repo}/zipball",
        f"{owner}_{repo}.zip",
    )


@dataclass(slots=True)
class ResourceIngestReport:
    """Summary of downloading, extracting, and indexing web resources."""

    source_url: str
    downloaded: int = 0
    extracted_files: int = 0
    indexed: int = 0
    updated: int = 0
    skipped: int = 0
    chunks_added: int = 0
    target_dir: str = ""
    errors: list[str] = field(default_factory=list)


def _match_suffix(path_or_url: str, suffixes: tuple[str, ...] | list[str]) -> str:
    lowered = urlparse(path_or_url).path.lower()
    for sfx in sorted(suffixes, key=len, reverse=True):
        if lowered.endswith(sfx.lower()):
            return sfx.lower()
    return ""


def _url_slug(url: str) -> str:
    parsed = urlparse(url)
    raw = f"{parsed.netloc}_{parsed.path}".strip("_/")
    slug = _SLUG_RE.sub("_", raw)[:48].strip("_") or "web_resource"
    short_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()[:8]
    return f"{slug}_{short_hash}"


def _is_plain_text_bytes(data: bytes) -> bool:
    if not data or b"\x00" in data[:4096]:
        return False
    try:
        data[:8192].decode("utf-8")
        return True
    except UnicodeDecodeError:
        try:
            data[:8192].decode("latin-1")
            return True
        except UnicodeDecodeError:
            return False


def extract_downloadable_links(
    html: str,
    base_url: str,
    extensions: list[str] | None = None,
    max_links: int = 100,
) -> list[str]:
    """Extract unique HTTP/HTTPS links to documents or archives from an HTML page."""
    if not html:
        return []
    allowed = tuple(
        ext.lower() if ext.startswith(".") else f".{ext.lower()}"
        for ext in (extensions or _ALL_SUPPORTED_EXTS)
    )
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    links: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        resolved, _ = urldefrag(urljoin(base_url, href))
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https"):
            continue
        if not _match_suffix(resolved, allowed):
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        links.append(resolved)
        if len(links) >= max_links:
            break
    return links


def _safe_extract_tar(
    archive_path: Path,
    dest_dir: Path,
    allowed_doc_exts: set[str],
    max_total_bytes: int,
) -> int:
    """Safely extract allowed document/text files from a tar/tar.gz/tgz archive."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    total_bytes = 0

    with tarfile.open(archive_path, "r:*") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = member.name.lstrip("/\\")
            if not rel or ".." in Path(rel).parts:
                continue
            if member.size < 0 or (total_bytes + member.size) > max_total_bytes:
                continue

            suffix = Path(rel).suffix.lower()
            fh = tf.extractfile(member)
            if fh is None:
                continue
            data = fh.read()

            if suffix in allowed_doc_exts:
                target_rel = rel
            elif not suffix and _is_plain_text_bytes(data):
                target_rel = f"{rel}.txt"
            else:
                continue

            target_path = resolve_safe_path(dest_dir, target_rel)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(data)
            total_bytes += len(data)
            extracted += 1
    return extracted


def _safe_extract_zip(
    archive_path: Path,
    dest_dir: Path,
    allowed_doc_exts: set[str],
    max_total_bytes: int,
) -> int:
    """Safely extract allowed document/text files from a ZIP archive."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    total_bytes = 0

    with zipfile.ZipFile(archive_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = info.filename.lstrip("/\\")
            if not rel or ".." in Path(rel).parts:
                continue
            if info.file_size < 0 or (total_bytes + info.file_size) > max_total_bytes:
                continue

            suffix = Path(rel).suffix.lower()
            data = zf.read(info)

            if suffix in allowed_doc_exts:
                target_rel = rel
            elif not suffix and _is_plain_text_bytes(data):
                target_rel = f"{rel}.txt"
            else:
                continue

            target_path = resolve_safe_path(dest_dir, target_rel)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_bytes(data)
            total_bytes += len(data)
            extracted += 1
    return extracted


class WebResourceIngestor:
    """Downloads arbitrary linked documents/archives, safely extracts them, and indexes into RAG."""

    def __init__(
        self,
        settings: Settings,
        indexer: DocumentIndexer,
        web_ingestor: WebIngestor,
    ) -> None:
        self._settings = settings
        self._indexer = indexer
        self._web_ingestor = web_ingestor

    async def _download_file(
        self,
        client: httpx.AsyncClient,
        file_url: str,
        dest_dir: Path,
        max_bytes: int,
        filename_override: str | None = None,
    ) -> Path:
        raw_name = filename_override or unquote(Path(urlparse(file_url).path).name) or "download.bin"
        safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", raw_name)
        target = resolve_safe_path(dest_dir, safe_name)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file() and target.stat().st_size > 0:
            return target

        async with client.stream("GET", file_url) as resp:
            resp.raise_for_status()
            written = 0
            with target.open("wb") as fh:
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(
                            f"File exceeds max_file_size_mb ({max_bytes // (1024 * 1024)} MB)"
                        )
                    fh.write(chunk)
        return target

    async def ingest_url(
        self,
        url: str,
        extensions: list[str] | None = None,
        max_files: int | None = None,
        use_gpu: bool = False,
        on_progress: Callable[[str], None] | None = None,
    ) -> ResourceIngestReport:
        """Download documents/archives from URL (or linked files), extract archives, and index."""
        safe_url = _validate_http_url(url)
        web_cfg = self._settings.yaml_config.web
        rag_cfg = self._settings.yaml_config.rag
        allowed_doc_exts = {ext.lower() for ext in rag_cfg.allowed_extensions}
        limit_files = max_files or web_cfg.max_download_files
        max_file_bytes = web_cfg.max_file_size_mb * 1024 * 1024
        max_extract_bytes = web_cfg.max_total_extract_mb * 1024 * 1024

        slug = _url_slug(safe_url)
        archives_dir = resolve_safe_path(self._settings.archives_dir, slug)
        imports_dir = resolve_safe_path(self._settings.web_imports_dir, slug)
        report = ResourceIngestReport(
            source_url=safe_url, target_dir=str(imports_dir)
        )

        headers = {"User-Agent": web_cfg.user_agent}
        timeout = httpx.Timeout(max(web_cfg.timeout_seconds, 30.0), connect=10.0)

        async with httpx.AsyncClient(
            timeout=timeout, headers=headers, follow_redirects=True
        ) as client:
            if on_progress is not None:
                on_progress(f"SCANNING :: {safe_url}")

            gh_zip = resolve_github_repo_zip(safe_url)
            if gh_zip is not None:
                zip_url, zip_name = gh_zip
                if on_progress is not None:
                    on_progress(f"DOWNLOAD [1/1] :: {zip_name}")
                saved_path = await self._download_file(
                    client,
                    zip_url,
                    archives_dir,
                    max_bytes=max_file_bytes,
                    filename_override=zip_name,
                )
                report.downloaded = 1
                if on_progress is not None:
                    on_progress(f"EXTRACT [1/1] :: {saved_path.name}")
                sub_dir = resolve_safe_path(
                    imports_dir,
                    _SLUG_RE.sub("_", saved_path.stem)[:48].strip("_") or "repo",
                )
                report.extracted_files = await asyncio.to_thread(
                    _safe_extract_zip,
                    saved_path,
                    sub_dir,
                    allowed_doc_exts,
                    max_extract_bytes,
                )
                if imports_dir.exists():
                    idx_report = await asyncio.to_thread(
                        self._indexer.ingest, use_gpu, imports_dir, on_progress
                    )
                    report.indexed = idx_report.indexed
                    report.updated = idx_report.updated
                    report.skipped = idx_report.skipped
                    report.chunks_added = idx_report.chunks_added
                    report.errors.extend(idx_report.errors)
                return report

            direct_sfx = _match_suffix(safe_url, _ALL_SUPPORTED_EXTS)
            if direct_sfx:
                target_urls = [safe_url]
            else:
                resp = await client.get(safe_url)
                resp.raise_for_status()
                ctype = resp.headers.get("content-type", "").lower()
                if "html" not in ctype and "<html" not in resp.text[:500].lower():
                    target_urls = [str(resp.url)]
                else:
                    target_urls = extract_downloadable_links(
                        resp.text,
                        base_url=str(resp.url),
                        extensions=extensions,
                        max_links=limit_files,
                    )
                    if not target_urls:
                        # Fallback to standard single-page web ingest when no files are linked
                        if on_progress is not None:
                            on_progress(f"INGESTING PAGE :: {safe_url}")
                        web_res = await self._web_ingestor.store_url(safe_url)
                        report.downloaded = 1
                        report.indexed = 0 if web_res.deduplicated else 1
                        report.skipped = 1 if web_res.deduplicated else 0
                        report.chunks_added = web_res.chunks_added
                        report.target_dir = web_res.archive_path
                        return report

            selected_urls = target_urls[:limit_files]
            total_files = len(selected_urls)
            if on_progress is not None:
                on_progress(f"FOUND :: {total_files} file(s)")

            for idx, file_url in enumerate(selected_urls, start=1):
                try:
                    file_name = unquote(Path(urlparse(file_url).path).name) or file_url
                    if on_progress is not None:
                        on_progress(f"DOWNLOAD [{idx}/{total_files}] :: {file_name}")
                    is_archive = bool(_match_suffix(file_url, ARCHIVE_EXTS))
                    dl_dir = archives_dir if is_archive else imports_dir
                    saved_path = await self._download_file(
                        client, file_url, dl_dir, max_bytes=max_file_bytes
                    )
                    report.downloaded += 1

                    if is_archive:
                        if on_progress is not None:
                            on_progress(f"EXTRACT [{idx}/{total_files}] :: {saved_path.name}")
                        sub_dir = resolve_safe_path(
                            imports_dir,
                            _SLUG_RE.sub("_", saved_path.stem)[:48].strip("_") or "extracted",
                        )
                        if saved_path.suffix.lower() == ".zip":
                            cnt = await asyncio.to_thread(
                                _safe_extract_zip,
                                saved_path,
                                sub_dir,
                                allowed_doc_exts,
                                max_extract_bytes,
                            )
                        else:
                            cnt = await asyncio.to_thread(
                                _safe_extract_tar,
                                saved_path,
                                sub_dir,
                                allowed_doc_exts,
                                max_extract_bytes,
                            )
                        report.extracted_files += cnt
                except Exception as exc:
                    report.errors.append(f"{file_url}: {exc}")

        if imports_dir.exists():
            idx_report = await asyncio.to_thread(
                self._indexer.ingest, use_gpu, imports_dir, on_progress
            )
            report.indexed = idx_report.indexed
            report.updated = idx_report.updated
            report.skipped = idx_report.skipped
            report.chunks_added = idx_report.chunks_added
            report.errors.extend(idx_report.errors)

        return report

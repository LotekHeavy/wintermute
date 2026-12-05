"""Zero-latency rule-based automatic tagging for RAG documents."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import urlparse

_EXT_TAG_MAP: dict[str, str] = {
    ".py": "python",
    ".ps1": "powershell",
    ".psm1": "powershell",
    ".sh": "shell",
    ".bash": "shell",
    ".md": "markdown",
    ".markdown": "markdown",
    ".pdf": "pdf",
    ".json": "config",
    ".yaml": "config",
    ".yml": "config",
    ".toml": "config",
    ".ini": "config",
    ".c": "c-cpp",
    ".cpp": "c-cpp",
    ".h": "c-cpp",
    ".hpp": "c-cpp",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".jsx": "javascript",
    ".sql": "sql",
    ".html": "web",
    ".htm": "web",
}

_SKIP_FOLDER_NAMES: frozenset[str] = frozenset(
    {"docs", "data", "wintermute", "tmp", "temp", "files", "cache", "web"}
)

_TAG_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")


def normalize_tag(tag: str) -> str:
    """Normalize a single tag into lowercase slug form."""
    cleaned = tag.strip().lower().lstrip("#+")
    cleaned = cleaned.replace(" ", "-")
    cleaned = _TAG_CLEAN_RE.sub("-", cleaned).strip("-_")
    return cleaned


def parse_tags_csv(raw: str | None) -> list[str]:
    """Parse a comma-separated tag string into a deduplicated sorted list."""
    if not raw:
        return []
    seen: set[str] = set()
    result: list[str] = []
    for part in raw.split(","):
        tag = normalize_tag(part)
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return sorted(result)


def format_tags_csv(tags: Iterable[str]) -> str:
    """Format an iterable of tags into a canonical sorted comma-separated string."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in tags:
        tag = normalize_tag(item)
        if tag and tag not in seen:
            seen.add(tag)
            cleaned.append(tag)
    return ",".join(sorted(cleaned))


def merge_tags(existing: str | Iterable[str] | None, extra: Iterable[str]) -> str:
    """Merge existing tags (CSV or iterable) with additional tags."""
    base = parse_tags_csv(existing) if isinstance(existing, str) else list(existing or [])
    return format_tags_csv([*base, *extra])


def _extract_folder_tags(source_path: str | None, docs_root: Path | None) -> list[str]:
    if not source_path:
        return []
    path = Path(source_path)
    parts: tuple[str, ...] = ()
    if docs_root is not None:
        try:
            rel = path.resolve().relative_to(docs_root.resolve())
            parts = rel.parent.parts
        except (ValueError, OSError):
            parts = path.parent.parts[-2:] if path.parent.name else ()
    else:
        parts = path.parent.parts[-2:] if path.parent.name else ()

    tags: list[str] = []
    for part in parts:
        norm = normalize_tag(part)
        if norm and len(norm) > 1 and norm not in _SKIP_FOLDER_NAMES:
            tags.append(norm)
    return tags


def _extract_url_tags(url: str | None) -> list[str]:
    if not url:
        return []
    tags = ["web"]
    try:
        parsed = urlparse(url)
    except ValueError:
        return tags
    host = (parsed.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    if host:
        parts = [p for p in host.split(".") if p]
        if len(parts) >= 2:
            domain_label = normalize_tag(parts[-2])
            if domain_label and len(domain_label) > 1:
                tags.append(domain_label)
        elif parts:
            domain_label = normalize_tag(parts[0])
            if domain_label:
                tags.append(domain_label)
    lower_url = url.lower()
    if "rss" in lower_url or "feed" in lower_url or lower_url.endswith(".xml"):
        tags.append("rss")
    return tags


def derive_tags(
    *,
    source_path: str | None = None,
    title: str | None = None,
    url: str | None = None,
    file_ext: str | None = None,
    text: str | None = None,
    docs_root: Path | None = None,
    tag_rules: dict[str, list[str]] | None = None,
    extra_tags: Iterable[str] | None = None,
) -> str:
    """Derive canonical comma-separated tags in 0 ms without LLM calls."""
    collected: list[str] = []

    if url:
        collected.extend(_extract_url_tags(url))
    else:
        collected.extend(_extract_folder_tags(source_path, docs_root))

    ext = (file_ext or "").lower().strip()
    if not ext and source_path:
        ext = Path(source_path).suffix.lower()
    if ext in _EXT_TAG_MAP:
        collected.append(_EXT_TAG_MAP[ext])

    rel_source = ""
    if source_path:
        if docs_root is not None and not url:
            try:
                rel_source = str(Path(source_path).resolve().relative_to(docs_root.resolve()))
            except (ValueError, OSError):
                rel_source = Path(source_path).name
        elif not url:
            rel_source = Path(source_path).name

    haystack_parts = [
        title or "",
        rel_source,
        url or "",
        (text[:8000] if text else ""),
    ]
    haystack = " ".join(haystack_parts).lower()

    if tag_rules and haystack.strip():
        for tag_name, keywords in tag_rules.items():
            norm_tag = normalize_tag(tag_name)
            if not norm_tag:
                continue
            for kw in keywords:
                needle = kw.strip().lower()
                if needle and needle in haystack:
                    collected.append(norm_tag)
                    break

    if extra_tags:
        collected.extend(extra_tags)

    return format_tags_csv(collected)

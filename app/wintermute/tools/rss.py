"""RSS 2.0 and Atom feed manager and safe XML parser for Wintermute."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup
from lxml import etree

from wintermute.tools.web_search import _validate_http_url

_NAME_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _strip_html(raw: str, max_chars: int = 350) -> str:
    if not raw:
        return ""
    text = BeautifulSoup(raw, "lxml").get_text(" ", strip=True)
    if len(text) > max_chars:
        return text[:max_chars].rstrip() + "..."
    return text


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if isinstance(tag, str) else ""


def parse_feed_xml(xml_bytes: bytes, limit: int = 25) -> list[dict[str, str]]:
    """Parse RSS 2.0 or Atom XML bytes into a list of clean article dicts."""
    parser = etree.XMLParser(recover=True, resolve_entities=False, no_network=True)
    root = etree.fromstring(xml_bytes, parser=parser)
    if root is None:
        return []

    items: list[dict[str, str]] = []
    # Support both RSS <item> and Atom <entry> (namespace-agnostic)
    entries = [el for el in root.iter() if _local_name(el.tag) in ("item", "entry")]

    for entry in entries[: max(1, limit)]:
        title = ""
        link = ""
        published = ""
        summary = ""
        for child in entry:
            lname = _local_name(child.tag)
            text = (child.text or "").strip()
            if lname == "title" and not title:
                title = text
            elif lname == "link":
                href = (child.get("href") or "").strip()
                link = href or text or link
            elif lname in ("pubdate", "published", "updated") and not published:
                published = text
            elif lname in ("description", "summary", "content") and not summary:
                summary = _strip_html("".join(child.itertext()))
        if title or link:
            items.append(
                {
                    "title": title,
                    "link": link,
                    "published": published,
                    "summary": summary,
                }
            )
    return items


class RSSFeedManager:
    """Manages saved RSS/Atom feeds in D:\\Wintermute\\data\\rss_feeds.json."""

    def __init__(self, feeds_file: Path) -> None:
        self._feeds_file = feeds_file

    def _load(self) -> list[dict[str, str]]:
        if not self._feeds_file.is_file():
            return []
        try:
            data = json.loads(self._feeds_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [
                    {"name": str(d["name"]), "url": str(d["url"])}
                    for d in data
                    if isinstance(d, dict) and "name" in d and "url" in d
                ]
        except Exception:
            pass
        return []

    def _save(self, feeds: list[dict[str, str]]) -> None:
        self._feeds_file.parent.mkdir(parents=True, exist_ok=True)
        self._feeds_file.write_text(
            json.dumps(feeds, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def list_feeds(self) -> list[dict[str, str]]:
        """Return all saved feeds."""
        return self._load()

    def add_feed(self, name: str, url: str) -> dict[str, str]:
        """Add or update a named RSS/Atom feed."""
        safe_url = _validate_http_url(url)
        clean_name = _NAME_RE.sub("_", name.strip()).strip("_").lower()
        if not clean_name:
            raise ValueError("Feed name must contain alphanumeric characters.")
        feeds = [f for f in self._load() if f["name"] != clean_name]
        entry = {"name": clean_name, "url": safe_url}
        feeds.append(entry)
        self._save(feeds)
        return entry

    def delete_feed(self, name_or_index: str) -> bool:
        """Delete a saved feed by name or 1-based index."""
        feeds = self._load()
        if not feeds:
            return False
        token = name_or_index.strip()
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(feeds):
                feeds.pop(idx)
                self._save(feeds)
                return True
            return False
        remaining = [f for f in feeds if f["name"].lower() != token.lower()]
        if len(remaining) == len(feeds):
            return False
        self._save(remaining)
        return True

    async def fetch_feed(
        self, url: str, limit: int = 25, timeout: float = 15.0
    ) -> list[dict[str, str]]:
        """Fetch and parse a single RSS/Atom feed URL."""
        safe_url = _validate_http_url(url)
        async with httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": "Wintermute/1.0 (+https://localhost)"},
        ) as client:
            resp = await client.get(safe_url)
            resp.raise_for_status()
        return parse_feed_xml(resp.content, limit=limit)

    async def fetch_saved(
        self, feed_name: str | None = None, limit: int = 25
    ) -> dict[str, Any]:
        """Fetch one named feed or all saved feeds."""
        feeds = self._load()
        if not feeds:
            return {"ok": False, "error": "No RSS feeds saved. Use /rss-add <name> <url>."}

        if feed_name:
            needle = feed_name.strip().lower()
            selected = [f for f in feeds if needle in f["name"].lower()]
            if not selected:
                return {"ok": False, "error": f"No saved feed matching '{feed_name}'."}
        else:
            selected = feeds

        results: list[dict[str, Any]] = []
        errors: list[str] = []
        for f in selected:
            try:
                items = await self.fetch_feed(f["url"], limit=limit)
                results.append({"name": f["name"], "url": f["url"], "items": items})
            except Exception as exc:
                errors.append(f"{f['name']}: {exc}")

        return {"ok": True, "feeds": results, "errors": errors}

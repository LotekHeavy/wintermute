"""YouTube metadata and transcript extraction without video downloads."""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from wintermute.tools.web_search import FetchedPage

_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


def is_youtube_url(url: str) -> bool:
    """Return True if URL points to YouTube or youtu.be."""
    parsed = urlparse(url.strip())
    return parsed.netloc.lower() in _YOUTUBE_HOSTS


def extract_youtube_video_id(url: str) -> str | None:
    """Extract the 11-char/ID YouTube video ID, ignoring playlist params like &list=."""
    parsed = urlparse(url.strip())
    host = parsed.netloc.lower()
    if host not in _YOUTUBE_HOSTS:
        return None

    if "youtu.be" in host:
        vid = parsed.path.lstrip("/").split("/")[0]
        return vid or None

    if parsed.path.startswith("/watch"):
        qs = parse_qs(parsed.query)
        vals = qs.get("v")
        return vals[0] if vals and vals[0] else None

    for prefix in ("/shorts/", "/embed/", "/live/"):
        if parsed.path.startswith(prefix):
            vid = parsed.path[len(prefix) :].split("/")[0]
            return vid or None

    return None


def _format_timestamp(seconds: float) -> str:
    total_sec = max(0, int(seconds))
    mins, secs = divmod(total_sec, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"[{hours:02d}:{mins:02d}:{secs:02d}]"
    return f"[{mins:02d}:{secs:02d}]"


def _fetch_transcript_sync(
    video_id: str, languages: tuple[str, ...] = ("de", "en")
) -> list[dict[str, Any]]:
    from youtube_transcript_api import YouTubeTranscriptApi

    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=list(languages))
        return [
            {
                "text": getattr(item, "text", "") if not isinstance(item, dict) else item.get("text", ""),
                "start": getattr(item, "start", 0.0) if not isinstance(item, dict) else item.get("start", 0.0),
            }
            for item in fetched
        ]
    except Exception:
        transcript_list = api.list(video_id)
        for tr in transcript_list:
            fetched = tr.fetch()
            return [
                {
                    "text": getattr(item, "text", "") if not isinstance(item, dict) else item.get("text", ""),
                    "start": getattr(item, "start", 0.0) if not isinstance(item, dict) else item.get("start", 0.0),
                }
                for item in fetched
            ]
    return []


async def _fetch_oembed_metadata(
    canonical_url: str, timeout: float
) -> tuple[str, str]:
    oembed_url = f"https://www.youtube.com/oembed?url={canonical_url}&format=json"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.get(oembed_url)
            if resp.status_code == 200:
                data = resp.json()
                return str(data.get("title", "")).strip(), str(
                    data.get("author_name", "")
                ).strip()
    except Exception:
        pass
    return "", ""


async def fetch_youtube_content(
    url: str,
    timeout: float = 15.0,
    max_chars: int = 25000,
    languages: tuple[str, ...] = ("de", "en"),
) -> FetchedPage:
    """Fetch YouTube video metadata (oEmbed) and timestamped transcript."""
    video_id = extract_youtube_video_id(url)
    if not video_id:
        raise ValueError(f"Could not extract YouTube video ID from: {url}")

    canonical_url = f"https://www.youtube.com/watch?v={video_id}"
    title, author = await _fetch_oembed_metadata(canonical_url, timeout=timeout)
    final_title = title or f"YouTube Video ({video_id})"

    lines: list[str] = [f"Title: {final_title}"]
    if author:
        lines.append(f"Channel: {author}")
    lines.append(f"URL: {canonical_url}")
    lines.append("")

    try:
        segments = await asyncio.to_thread(_fetch_transcript_sync, video_id, languages)
    except Exception:
        segments = []

    if segments:
        lines.append("Transcript:")
        for seg in segments:
            txt = str(seg.get("text", "")).replace("\n", " ").strip()
            if txt:
                ts = _format_timestamp(float(seg.get("start", 0.0)))
                lines.append(f"{ts} {txt}")
    else:
        lines.append("[No transcript/captions available for this video]")

    combined = "\n".join(lines)
    if len(combined) > max_chars:
        combined = combined[:max_chars] + "\n...[truncated]"

    return FetchedPage(url=canonical_url, title=final_title, text=combined, raw_html="")

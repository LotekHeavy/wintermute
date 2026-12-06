"""Public web search and HTML-to-text fetching tools."""

from __future__ import annotations

import asyncio
import warnings
from dataclasses import dataclass
from urllib.parse import urldefrag, urljoin, urlparse

import httpx
from bs4 import BeautifulSoup

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", module=r"urllib3\.contrib\.socks")
    import trafilatura

from wintermute.config import WebConfig


@dataclass(frozen=True, slots=True)
class WebSearchResult:
    """Single web search hit."""

    title: str
    url: str
    snippet: str


@dataclass(frozen=True, slots=True)
class FetchedPage:
    """Cleaned text extracted from a fetched web page."""

    url: str
    title: str
    text: str
    raw_html: str = ""


def _validate_http_url(url: str) -> str:
    candidate = url.strip()
    if "://" not in candidate and "." in candidate and " " not in candidate:
        candidate = f"https://{candidate}"
    parsed = urlparse(candidate)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError(f"Invalid HTTP/HTTPS URL: '{url}'")
    return candidate


def _ddgs_search_sync(query: str, max_results: int) -> list[WebSearchResult]:
    from ddgs import DDGS

    results: list[WebSearchResult] = []
    with DDGS() as ddgs:
        for item in ddgs.text(query, max_results=max_results):
            results.append(
                WebSearchResult(
                    title=str(item.get("title", "")).strip(),
                    url=str(item.get("href", "")).strip(),
                    snippet=str(item.get("body", "")).strip(),
                )
            )
    return results


async def _ddg_html_fallback(
    query: str, max_results: int, config: WebConfig
) -> list[WebSearchResult]:
    headers = {"User-Agent": config.user_agent}
    async with httpx.AsyncClient(
        timeout=config.timeout_seconds, headers=headers, follow_redirects=True
    ) as client:
        resp = await client.post(
            "https://html.duckduckgo.com/html/", data={"q": query}
        )
        resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "lxml")
    hits: list[WebSearchResult] = []
    for result_div in soup.select(".result")[:max_results]:
        link = result_div.select_one("a.result__a")
        snippet_el = result_div.select_one(".result__snippet")
        if not link:
            continue
        href = str(link.get("href", "")).strip()
        if not href:
            continue
        hits.append(
            WebSearchResult(
                title=link.get_text(" ", strip=True),
                url=href,
                snippet=snippet_el.get_text(" ", strip=True) if snippet_el else "",
            )
        )
    return hits


async def search_web(
    query: str, config: WebConfig | None = None, max_results: int | None = None
) -> list[WebSearchResult]:
    """Search public web sources using DDGS with DuckDuckGo HTML fallback."""
    cfg = config or WebConfig()
    limit = max_results or cfg.max_results
    try:
        results = await asyncio.to_thread(_ddgs_search_sync, query, limit)
        if results:
            return results
    except Exception:
        pass
    return await _ddg_html_fallback(query, limit, cfg)


def clean_html_to_text(html: str, max_chars: int = 25000) -> tuple[str, str]:
    """Extract (title, clean_markdown_or_text) from raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""

    cleaned = ""
    try:
        extracted = trafilatura.extract(
            html,
            output_format="markdown",
            include_links=True,
            include_tables=True,
            include_formatting=True,
            favor_precision=False,
        )
        if extracted and extracted.strip():
            cleaned = extracted.strip()
    except Exception:
        cleaned = ""

    if not cleaned:
        for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "svg"]):
            tag.decompose()
        text = soup.get_text("\n", strip=True)
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        cleaned = "\n".join(lines)

    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[truncated]"
    return title, cleaned


_SKIP_EXTS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
    ".svg",
    ".ico",
    ".css",
    ".js",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".mp3",
    ".woff",
    ".woff2",
)


def extract_internal_links(
    html: str, base_url: str, max_links: int = 20
) -> list[str]:
    """Extract unique same-host HTTP/HTTPS links from HTML (ignores robots.txt)."""
    if not html:
        return []
    base_clean, _ = urldefrag(base_url)
    base_host = urlparse(base_clean).netloc.lower()
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = {base_clean.rstrip("/")}
    links: list[str] = []

    for anchor in soup.find_all("a", href=True):
        href = str(anchor["href"]).strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue
        resolved, _ = urldefrag(urljoin(base_clean, href))
        parsed = urlparse(resolved)
        if parsed.scheme not in ("http", "https"):
            continue
        if parsed.netloc.lower() != base_host:
            continue
        if parsed.path.lower().endswith(_SKIP_EXTS):
            continue
        norm = resolved.rstrip("/")
        if norm in seen:
            continue
        seen.add(norm)
        links.append(resolved)
        if len(links) >= max_links:
            break
    return links


async def fetch_url_text(
    url: str, config: WebConfig | None = None
) -> FetchedPage:
    """Fetch a public HTTP/HTTPS URL and extract clean text (supports YouTube transcripts)."""
    cfg = config or WebConfig()
    safe_url = _validate_http_url(url)

    from wintermute.tools.youtube import fetch_youtube_content, is_youtube_url

    if is_youtube_url(safe_url):
        return await fetch_youtube_content(
            safe_url, timeout=cfg.timeout_seconds, max_chars=cfg.max_page_chars
        )

    headers = {"User-Agent": cfg.user_agent}
    async with httpx.AsyncClient(
        timeout=cfg.timeout_seconds, headers=headers, follow_redirects=True
    ) as client:
        resp = await client.get(safe_url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        raw_html = ""
        if "html" in content_type or "<html" in resp.text[:500].lower():
            raw_html = resp.text
            title, text = clean_html_to_text(resp.text, max_chars=cfg.max_page_chars)
        else:
            title = safe_url.rsplit("/", 1)[-1] or safe_url
            text = resp.text[: cfg.max_page_chars]
    return FetchedPage(url=str(resp.url), title=title, text=text, raw_html=raw_html)

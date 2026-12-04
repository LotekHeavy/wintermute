"""Public web search and HTML-to-text fetching tools."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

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
    """Extract (title, clean_text) from raw HTML."""
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "aside", "svg"]):
        tag.decompose()
    text = soup.get_text("\n", strip=True)
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    cleaned = "\n".join(lines)
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars] + "\n...[truncated]"
    return title, cleaned


async def fetch_url_text(
    url: str, config: WebConfig | None = None
) -> FetchedPage:
    """Fetch a public HTTP/HTTPS URL and extract clean text."""
    cfg = config or WebConfig()
    safe_url = _validate_http_url(url)
    headers = {"User-Agent": cfg.user_agent}
    async with httpx.AsyncClient(
        timeout=cfg.timeout_seconds, headers=headers, follow_redirects=True
    ) as client:
        resp = await client.get(safe_url)
        resp.raise_for_status()
        content_type = resp.headers.get("content-type", "").lower()
        if "html" in content_type or "<html" in resp.text[:500].lower():
            title, text = clean_html_to_text(resp.text, max_chars=cfg.max_page_chars)
        else:
            title = safe_url.rsplit("/", 1)[-1] or safe_url
            text = resp.text[: cfg.max_page_chars]
    return FetchedPage(url=str(resp.url), title=title, text=text)

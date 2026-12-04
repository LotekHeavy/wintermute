"""Playwright persistent-profile browser helper for authenticated & SPA web pages."""

from __future__ import annotations

import os
from pathlib import Path

from wintermute.tools.web_search import FetchedPage, _validate_http_url, clean_html_to_text


def _configure_browsers_env(browsers_dir: Path) -> None:
    browsers_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(browsers_dir))


def open_login_browser(url: str, profile_dir: Path, browsers_dir: Path) -> None:
    """Open a visible Chromium window with a persistent profile for manual login."""
    safe_url = _validate_http_url(url)
    profile_dir.mkdir(parents=True, exist_ok=True)
    _configure_browsers_env(browsers_dir)

    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
        )
        page = context.pages[0] if context.pages else context.new_page()
        page.goto(safe_url, wait_until="domcontentloaded")
        try:
            # Wait until user closes the browser window/context
            while context.pages:
                context.pages[0].wait_for_timeout(500)
        except Exception:
            pass
        finally:
            try:
                context.close()
            except Exception:
                pass


async def fetch_url_with_browser(
    url: str,
    profile_dir: Path,
    browsers_dir: Path,
    timeout_seconds: float = 25.0,
    max_chars: int = 25000,
) -> FetchedPage:
    """Fetch a URL using the persistent Playwright profile (supports login cookies & JS SPAs)."""
    safe_url = _validate_http_url(url)
    profile_dir.mkdir(parents=True, exist_ok=True)
    _configure_browsers_env(browsers_dir)

    from playwright.async_api import async_playwright

    timeout_ms = int(timeout_seconds * 1000)
    async with async_playwright() as pw:
        context = await pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=True,
        )
        try:
            page = context.pages[0] if context.pages else await context.new_page()
            await page.goto(safe_url, wait_until="domcontentloaded", timeout=timeout_ms)
            try:
                await page.wait_for_load_state("networkidle", timeout=min(timeout_ms, 8000))
            except Exception:
                pass
            final_url = page.url
            html = await page.content()
        finally:
            await context.close()

    title, text = clean_html_to_text(html, max_chars=max_chars)
    return FetchedPage(url=final_url, title=title or final_url, text=text, raw_html=html)

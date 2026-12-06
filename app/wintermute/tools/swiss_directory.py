"""Swiss phone & address directory tool via search.ch/tel/api/."""

from __future__ import annotations

import re
import time
import xml.etree.ElementTree as ET
from typing import Any

import httpx

_API_URL = "https://search.ch/tel/api/"
_ATOM_NS = "http://www.w3.org/2005/Atom"
_OPENSEARCH_NS = "http://a9.com/-/spec/opensearchrss/1.0/"
_TEL_NS = "http://tel.search.ch/ns/1.0"
_ALLOWED_LANGS = {"de", "fr", "it", "en"}
_TAG_RE = re.compile(r"<[^>]+>")

_COOLDOWN_SECONDS = 600.0
_cooldown_until: float = 0.0


def reset_cooldown() -> None:
    """Reset the rate-limit cooldown (used in tests)."""
    global _cooldown_until
    _cooldown_until = 0.0


def _strip_tags(raw: str | None) -> str:
    if not raw:
        return ""
    return " ".join(_TAG_RE.sub(" ", str(raw)).split())


def _tel_text(entry: ET.Element, tag: str) -> str:
    el = entry.find(f"{{{_TEL_NS}}}{tag}")
    return el.text.strip() if el is not None and el.text else ""


def _rate_limited_payload(reason: str) -> dict[str, Any]:
    return {
        "ok": False,
        "rate_limited": True,
        "fallback_hint": "Skip swiss_directory and use web_search instead.",
        "error": reason,
    }


def _parse_atom_feed(xml_text: str, limit: int) -> dict[str, Any]:
    root = ET.fromstring(xml_text)

    total_el = root.find(f"{{{_OPENSEARCH_NS}}}totalResults")
    total_results = int(total_el.text.strip()) if total_el is not None and total_el.text else 0

    entries_out: list[dict[str, Any]] = []
    for entry in root.findall(f"{{{_ATOM_NS}}}entry")[:limit]:
        title_el = entry.find(f"{{{_ATOM_NS}}}title")
        content_el = entry.find(f"{{{_ATOM_NS}}}content")
        link_url = ""
        for lnk in entry.findall(f"{{{_ATOM_NS}}}link"):
            if lnk.attrib.get("rel", "alternate") == "alternate" and lnk.attrib.get("href"):
                link_url = lnk.attrib["href"]
                break

        item: dict[str, Any] = {
            "title": title_el.text.strip() if title_el is not None and title_el.text else "",
            "url": link_url,
        }

        tel_type = _tel_text(entry, "type")
        name = _tel_text(entry, "name")
        firstname = _tel_text(entry, "firstname")
        street = _tel_text(entry, "street")
        streetno = _tel_text(entry, "streetno")
        zip_code = _tel_text(entry, "zip")
        city = _tel_text(entry, "city")
        canton = _tel_text(entry, "canton")
        phone = _tel_text(entry, "phone")

        if tel_type:
            item["type"] = tel_type
        if name:
            item["name"] = name
        if firstname:
            item["firstname"] = firstname
        if street:
            item["street"] = f"{street} {streetno}".strip()
        if zip_code or city:
            item["location"] = f"{zip_code} {city}".strip()
        if canton:
            item["canton"] = canton
        if phone:
            item["phone"] = phone

        categories = [
            el.text.strip()
            for el in entry.findall(f"{{{_TEL_NS}}}category")
            if el.text and el.text.strip()
        ]
        if categories:
            item["categories"] = categories

        extras: dict[str, str] = {}
        for ex in entry.findall(f"{{{_TEL_NS}}}extra"):
            ex_type = ex.attrib.get("type", "").strip()
            ex_val = ex.text.strip() if ex.text else ""
            if ex_type and ex_val:
                extras[ex_type] = ex_val
        if extras:
            item["extra"] = extras

        # Keyless fallback: include clean content text when structured tel:* fields are absent
        if not phone and not street and content_el is not None and content_el.text:
            clean_content = _strip_tags(content_el.text)
            if clean_content:
                item["summary"] = clean_content[:400]

        entries_out.append(item)

    return {
        "total_results": total_results,
        "results": entries_out,
    }


async def query_search_ch(
    was: str,
    wo: str | None = None,
    privat: bool = True,
    firma: bool = True,
    lang: str = "de",
    limit: int = 5,
    api_key: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query Swiss phone & address directory via search.ch/tel/api/."""
    global _cooldown_until

    clean_was = was.strip()
    if not clean_was:
        return {"ok": False, "error": "Provide 'was' (name, company, category, or phone number)."}

    now = time.monotonic()
    if now < _cooldown_until:
        remaining = int(_cooldown_until - now)
        return _rate_limited_payload(
            f"search.ch cooldown active ({remaining}s remaining after rate-limit)."
        )

    resolved_lang = lang.strip().lower()
    if resolved_lang not in _ALLOWED_LANGS:
        resolved_lang = "de"
    clamped_limit = max(1, min(10, int(limit)))

    params: dict[str, Any] = {
        "was": clean_was,
        "privat": 1 if privat else 0,
        "firma": 1 if firma else 0,
        "lang": resolved_lang,
        "maxnum": clamped_limit,
    }
    if wo and wo.strip():
        params["wo"] = wo.strip()
    if api_key and api_key.strip():
        params["key"] = api_key.strip()

    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)

    try:
        resp = await client.get(_API_URL, params=params)
        if resp.status_code in (403, 429, 503):
            _cooldown_until = time.monotonic() + _COOLDOWN_SECONDS
            return _rate_limited_payload(
                f"search.ch returned HTTP {resp.status_code} (rate-limit/blocked)."
            )
        resp.raise_for_status()
        parsed = _parse_atom_feed(resp.text, limit=clamped_limit)
    except ET.ParseError as exc:
        return {
            "ok": False,
            "fallback_hint": "Skip swiss_directory and use web_search instead.",
            "error": f"Invalid XML from search.ch: {exc}",
        }
    finally:
        if owns_client:
            await client.aclose()

    return {
        "ok": True,
        "query": {"was": clean_was, "wo": wo or ""},
        "has_api_key": bool(api_key and api_key.strip()),
        **parsed,
    }

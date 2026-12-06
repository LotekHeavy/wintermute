"""Swiss commercial register (Zefix Public REST API) tool."""

from __future__ import annotations

import re
from typing import Any

import httpx

_API_BASE = "https://www.zefix.admin.ch/ZefixPublicREST/api/v1"
_CANTON_RE = re.compile(r"^[A-Z]{2}$")


def _normalize_uid(raw_uid: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", raw_uid).upper()


def _format_company(item: dict[str, Any]) -> dict[str, Any]:
    uid = str(item.get("uid") or "")
    ehraid = item.get("ehraid")
    legal_form = item.get("legalForm")
    if isinstance(legal_form, dict):
        legal_form_name = str(
            legal_form.get("shortName", {}).get("de")
            or legal_form.get("name", {}).get("de")
            or legal_form.get("shortName")
            or ""
        )
    else:
        legal_form_name = str(legal_form or "")

    addr = item.get("address") or {}
    addr_parts = [
        str(addr.get("street") or "").strip(),
        str(addr.get("houseNumber") or "").strip(),
    ]
    street_line = " ".join(p for p in addr_parts if p)
    loc_line = " ".join(
        p
        for p in (
            str(addr.get("swissZipCode") or "").strip(),
            str(addr.get("city") or "").strip(),
        )
        if p
    )
    full_address = ", ".join(p for p in (street_line, loc_line) if p)

    purpose = str(item.get("purpose") or "").strip()
    if len(purpose) > 400:
        purpose = purpose[:397].rstrip() + "..."

    zefix_url = (
        f"https://www.zefix.ch/de/search/entity/list/firm/{ehraid}"
        if ehraid
        else "https://www.zefix.ch/de/search/entity/welcome"
    )

    return {
        "name": str(item.get("name") or ""),
        "uid": uid,
        "ehraid": ehraid,
        "legal_form": legal_form_name,
        "legal_seat": str(item.get("legalSeat") or ""),
        "canton": str(item.get("canton") or ""),
        "status": str(item.get("status") or ""),
        "purpose": purpose,
        "address": full_address,
        "zefix_url": zefix_url,
    }


async def query_zefix(
    name: str | None = None,
    uid: str | None = None,
    canton: str | None = None,
    active_only: bool = True,
    limit: int = 5,
    username: str = "",
    password: str = "",
    client: httpx.AsyncClient | None = None,
) -> dict[str, Any]:
    """Query Swiss commercial register (Zefix) by company name or UID."""
    if not username.strip() or not password.strip():
        return {
            "ok": False,
            "not_configured": True,
            "fallback_hint": "Skip swiss_company and use web_search or swiss_directory instead.",
            "error": "ZEFIX_API_USERNAME / ZEFIX_API_PASSWORD not configured in .env.",
        }

    if not (uid and uid.strip()) and not (name and name.strip()):
        return {
            "ok": False,
            "error": "Provide either 'name' (company name) or 'uid' (e.g. CHE-105.909.036).",
        }

    clamped_limit = max(1, min(10, int(limit)))
    auth = (username.strip(), password.strip())
    owns_client = client is None
    if client is None:
        client = httpx.AsyncClient(timeout=12.0)

    try:
        if uid and uid.strip():
            clean_uid = _normalize_uid(uid)
            resp = await client.get(
                f"{_API_BASE}/company/uid/{clean_uid}",
                auth=auth,
            )
            if resp.status_code in (401, 403, 429):
                return {
                    "ok": False,
                    "fallback_hint": "Skip swiss_company and use web_search or swiss_directory instead.",
                    "error": f"Zefix API returned HTTP {resp.status_code}.",
                }
            if resp.status_code == 404:
                return {"ok": True, "query": {"uid": clean_uid}, "companies": []}
            resp.raise_for_status()
            data = resp.json()
            items = data if isinstance(data, list) else [data]
            return {
                "ok": True,
                "query": {"uid": clean_uid},
                "companies": [_format_company(c) for c in items[:clamped_limit]],
            }

        payload: dict[str, Any] = {
            "name": name.strip(),
            "activeOnly": bool(active_only),
        }
        if canton and _CANTON_RE.match(canton.strip().upper()):
            payload["canton"] = canton.strip().upper()

        resp = await client.post(
            f"{_API_BASE}/company/search",
            json=payload,
            auth=auth,
        )
        if resp.status_code in (401, 403, 429):
            return {
                "ok": False,
                "fallback_hint": "Skip swiss_company and use web_search or swiss_directory instead.",
                "error": f"Zefix API returned HTTP {resp.status_code}.",
            }
        resp.raise_for_status()
        raw_list = resp.json()
        companies = raw_list if isinstance(raw_list, list) else []
        return {
            "ok": True,
            "query": {"name": name.strip(), "canton": payload.get("canton", "")},
            "companies": [_format_company(c) for c in companies[:clamped_limit]],
        }
    finally:
        if owns_client:
            await client.aclose()

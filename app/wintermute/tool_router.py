"""Dynamic hybrid tool router (0-ms heuristics + optional local CPU embeddings)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from wintermute.rag.embeddings import EmbeddingEngine


@dataclass(frozen=True, slots=True)
class ToolSelection:
    """Result of dynamic per-turn tool selection."""

    tools: list[dict[str, Any]]
    matched_domains: tuple[str, ...]
    scores: dict[str, float]


@dataclass(frozen=True, slots=True)
class _ToolRule:
    domain: str
    pattern: re.Pattern[str]
    weight: float = 1.2


_TOOL_RULES: dict[str, _ToolRule] = {
    "swiss_transport": _ToolRule(
        domain="transport",
        pattern=re.compile(
            r"\b(?:sbb|zvv|zug|züge|zuege|fahrplan|abfahrt|ankunft|verbindung|tram|bus|öv|oev|"
            r"bahnhof|gleis|forchbahn|haltestelle|umsteigen|train|timetable|departure)\b|"
            r"\bwann\s+fährt\b|\bwann\s+faehrt\b",
            re.IGNORECASE,
        ),
        weight=1.35,
    ),
    "get_weather": _ToolRule(
        domain="weather",
        pattern=re.compile(
            r"\b(?:wetter|weather|temperatur|regen|schnee|sonne|wind|prognose|forecast|"
            r"grad|gewitter|kalt|warm|hitze|frost|regenwahrscheinlichkeit|niederschlag)\b",
            re.IGNORECASE,
        ),
        weight=1.35,
    ),
    "swiss_geo": _ToolRule(
        domain="geo",
        pattern=re.compile(
            r"\b(?:koordinat\w*|lv95|wgs84|höhe|hoehe|meereshöhe|meereshoehe|swisstopo|"
            r"karte|geo\.admin|gemeinde|berg|gipfel|see|elevation|coordinates|altitude)\b|"
            r"\bm\s*ü\.?\s*m\.?\b|\bwo\s+liegt\b",
            re.IGNORECASE,
        ),
        weight=1.3,
    ),
    "swiss_directory": _ToolRule(
        domain="directory",
        pattern=re.compile(
            r"\b(?:telefon\w*|tel\.?|nummer|adresse|search\.ch|verzeichnis|anrufen|"
            r"rückwärtssuche|rueckwaertssuche)\b|\bwer\s+wohnt\b|"
            r"\b0[1-9]\d[\s-]?\d{3}[\s-]?\d{2}[\s-]?\d{2}\b|\+41\b",
            re.IGNORECASE,
        ),
        weight=1.3,
    ),
    "swiss_company": _ToolRule(
        domain="company",
        pattern=re.compile(
            r"\b(?:zefix|handelsregister|uid|firma|aktiengesellschaft|ag|gmbh|"
            r"unternehmensregister|rechtsform)\b|\bsitz\s+der\s+firma\b|\bche-\d+",
            re.IGNORECASE,
        ),
        weight=1.3,
    ),
    "swiss_gov_news": _ToolRule(
        domain="gov_news",
        pattern=re.compile(
            r"\b(?:bundesrat|bundesverwaltung|medienmitteilung\w*|admin\.ch|parlament|"
            r"abstimmung\w*|eidgenössisch\w*|eidgenoessisch\w*|bag|eda|efd|uvek|ejpd|vbs|wbf)\b",
            re.IGNORECASE,
        ),
        weight=1.3,
    ),
    "fetch_rss_feeds": _ToolRule(
        domain="rss",
        pattern=re.compile(
            r"\b(?:rss|feed|feeds|schlagzeilen|headlines|news|nachrichten|aktuell\w*|"
            r"srf|nzz|reuters|bbc|tagesschau)\b|"
            r"\b(?:heute\s+passiert|was\s+gibt\s+es\s+neues)\b",
            re.IGNORECASE,
        ),
        weight=1.2,
    ),
    "wikipedia": _ToolRule(
        domain="wikipedia",
        pattern=re.compile(
            r"\b(?:wikipedia|wiki|biografie|hauptstadt|bevölkerung|bevoelkerung|"
            r"einwohner|enzyklopädie|enzyklopaedie)\b|"
            r"\b(?:wer\s+war|wer\s+ist|was\s+ist|geschichte\s+von)\b",
            re.IGNORECASE,
        ),
        weight=1.15,
    ),
    "fetch_webpage": _ToolRule(
        domain="webpage",
        pattern=re.compile(
            r"(?:https?://|www\.|youtube\.com|youtu\.be)|"
            r"\b(?:transkript|transcript|webseite|website)\b|"
            r"\b(?:artikel\s+lesen|link\s+öffnen|link\s+oeffnen|seite\s+zusammenfassen)\b",
            re.IGNORECASE,
        ),
        weight=1.4,
    ),
    "ingest_web_resources": _ToolRule(
        domain="ingest",
        pattern=re.compile(
            r"\b(?:herunterladen|download|archiv|indexier\w*)\b|"
            r"\.(?:tar\.gz|tgz|zip)\b|\bin\s+rag\s+speichern\b|\balle\s+pdfs\b",
            re.IGNORECASE,
        ),
        weight=1.35,
    ),
    "python_calc": _ToolRule(
        domain="calc",
        pattern=re.compile(
            r"\b(?:rechne|berechne|prozent|wurzel|zins|summe|durchschnitt|"
            r"multipliz\w*|dividier\w*)\b|\bwie\s*viel\s+ist\b|"
            r"\d+\s*[\+\-\*/\^]\s*\d+|\b\d+%|\b(?:sqrt|sin|cos|tan|log)\s*\(",
            re.IGNORECASE,
        ),
        weight=1.3,
    ),
    "get_system_metrics": _ToolRule(
        domain="system",
        pattern=re.compile(
            r"\b(?:cpu|ram|vram|gpu|rtx|auslastung|speicherplatz|festplatte|"
            r"disk|systemstatus|hardware)\b",
            re.IGNORECASE,
        ),
        weight=1.35,
    ),
    "search_local_rag": _ToolRule(
        domain="rag",
        pattern=re.compile(
            r"\b(?:rag|dokument\w*|datei\w*|lokal\w*|gespeichert\w*|notiz\w*|"
            r"handbuch|pdf|wissen|archiv)\b|\b(?:meine\s+daten|in\s+meinen)\b|\btag:",
            re.IGNORECASE,
        ),
        weight=1.2,
    ),
    "web_search": _ToolRule(
        domain="web",
        pattern=re.compile(
            r"\b(?:aktuell\w*|heute|neueste\w*|latest|preis\w*|kurs|wechselkurs|"
            r"release\w*|version\w*|suche|internet|online|2025|2026|2027)\b|\bcve-\d{4}-\d+\b",
            re.IGNORECASE,
        ),
        weight=1.05,
    ),
}

_SWISS_LAW_RE = re.compile(
    r"\b(?:bundesgericht|bge|urteil\w*|entscheid\w*|rechtsprechung|gericht|gesetz\w*|"
    r"artikel|stgb|zgb|or|bv|bgfa|opencaselaw|fallrecht|klage|beschwerde)\b|\bart\.\s*\d+",
    re.IGNORECASE,
)

_WORD_RE = re.compile(r"[a-zA-ZäöüÄÖÜß0-9_]{4,}")
_BASELINE_TOOL_ORDER = ("search_local_rag", "web_search", "python_calc")


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _tool_name(tool: dict[str, Any]) -> str:
    fn = tool.get("function")
    if isinstance(fn, dict):
        return str(fn.get("name", ""))
    return ""


def _tool_description(tool: dict[str, Any]) -> str:
    fn = tool.get("function")
    if isinstance(fn, dict):
        return str(fn.get("description", ""))
    return ""


def _extract_mcp_server(fn_name: str) -> str:
    if fn_name.startswith("mcp__"):
        parts = fn_name.split("__", 2)
        if len(parts) >= 2 and parts[1]:
            return parts[1]
    return "external"


class ToolRouter:
    """Selects the most relevant OpenAI tool schemas for a user turn."""

    def __init__(
        self,
        embedder: EmbeddingEngine | None = None,
        semantic_enabled: bool = True,
    ) -> None:
        self._embedder = embedder
        self._semantic_enabled = semantic_enabled
        self._tool_vec_cache: dict[str, list[float]] = {}

    def _score_heuristic(
        self,
        fn_name: str,
        description: str,
        text: str,
        rag_tags: list[str],
        rss_feed_names: list[str],
    ) -> tuple[float, str]:
        if not text:
            return 0.0, fn_name

        if fn_name in _TOOL_RULES:
            rule = _TOOL_RULES[fn_name]
            matches = rule.pattern.findall(text)
            score = 0.0
            if matches:
                # Base weight + modest bonus for multiple distinct signal hits
                score = rule.weight + min(0.45, 0.15 * max(0, len(matches) - 1))

            if fn_name == "search_local_rag" and rag_tags:
                lowered = text.lower()
                for tag in rag_tags:
                    t_low = tag.strip().lower()
                    if len(t_low) >= 2 and re.search(rf"\b{re.escape(t_low)}\b", lowered):
                        score = max(score, 1.15)
                        break

            if fn_name == "fetch_rss_feeds" and rss_feed_names:
                lowered = text.lower()
                for feed in rss_feed_names:
                    f_low = feed.strip().lower()
                    if len(f_low) >= 2 and f_low in lowered:
                        score = max(score, 1.35)
                        break

            return score, rule.domain

        # External MCP tools (mcp__<server>__<tool> or call_external_mcp)
        if fn_name.startswith("mcp__") or fn_name == "call_external_mcp":
            srv = _extract_mcp_server(fn_name)
            domain = f"mcp:{srv}"
            score = 0.0
            if srv == "opencaselaw" or fn_name == "call_external_mcp":
                law_hits = _SWISS_LAW_RE.findall(text)
                if law_hits:
                    score = 1.35 + min(0.3, 0.1 * max(0, len(law_hits) - 1))

            query_tokens = {w.lower() for w in _WORD_RE.findall(text)}
            card_tokens = {
                w.lower() for w in _WORD_RE.findall(f"{fn_name.replace('_', ' ')} {description}")
            }
            overlap = len(query_tokens & card_tokens)
            if overlap >= 1:
                score = max(score, min(1.3, 0.65 + 0.35 * overlap))
            return score, domain

        return 0.0, fn_name

    def _semantic_scores(
        self, query: str, all_tools: list[dict[str, Any]]
    ) -> dict[str, float]:
        if (
            not self._semantic_enabled
            or self._embedder is None
            or not query.strip()
            or not self._embedder.is_available_locally()
        ):
            return {}

        try:
            missing_keys: list[str] = []
            missing_texts: list[str] = []
            tool_keys: dict[str, str] = {}
            for tool in all_tools:
                name = _tool_name(tool)
                desc = _tool_description(tool)
                if not name:
                    continue
                cache_key = f"{name}:{desc[:120]}"
                tool_keys[name] = cache_key
                if cache_key not in self._tool_vec_cache and cache_key not in missing_keys:
                    missing_keys.append(cache_key)
                    missing_texts.append(f"{name}: {desc}")

            to_embed = [query.strip(), *missing_texts]
            vectors = self._embedder.embed_texts(to_embed, use_gpu=False)
            if not vectors:
                return {}
            q_vec = vectors[0]
            for key, vec in zip(missing_keys, vectors[1:]):
                self._tool_vec_cache[key] = vec

            out: dict[str, float] = {}
            for name, cache_key in tool_keys.items():
                t_vec = self._tool_vec_cache.get(cache_key)
                if t_vec:
                    sim = _cosine_similarity(q_vec, t_vec)
                    if sim > 0.32:
                        out[name] = (sim - 0.32) * 2.5
            return out
        except Exception:
            return {}

    def select_tools(
        self,
        query: str,
        all_tools: list[dict[str, Any]],
        max_tools: int = 6,
        previous_user_query: str = "",
        rag_tags: list[str] | None = None,
        rss_feed_names: list[str] | None = None,
    ) -> ToolSelection:
        """Select the most relevant tools for the current turn."""
        if not all_tools:
            return ToolSelection(tools=[], matched_domains=(), scores={})

        cap = max(1, max_tools)
        if len(all_tools) <= cap:
            return ToolSelection(
                tools=list(all_tools),
                matched_domains=(),
                scores={_tool_name(t): 1.0 for t in all_tools if _tool_name(t)},
            )

        tags = rag_tags or []
        feeds = rss_feed_names or []
        use_prev = bool(previous_user_query.strip()) and len(query.strip()) < 60
        sem_scores = self._semantic_scores(query, all_tools)

        by_name: dict[str, dict[str, Any]] = {}
        scores: dict[str, float] = {}
        domains_by_tool: dict[str, str] = {}

        for tool in all_tools:
            name = _tool_name(tool)
            if not name:
                continue
            by_name[name] = tool
            desc = _tool_description(tool)
            h_curr, domain = self._score_heuristic(name, desc, query, tags, feeds)
            h_prev = 0.0
            if use_prev:
                h_prev, _ = self._score_heuristic(
                    name, desc, previous_user_query, tags, feeds
                )
            total = h_curr + (0.65 * h_prev) + sem_scores.get(name, 0.0)
            scores[name] = round(total, 4)
            domains_by_tool[name] = domain

        matched_names = [name for name, sc in scores.items() if sc >= 0.8]
        matched_domains_list: list[str] = []
        for name in sorted(matched_names, key=lambda n: scores[n], reverse=True):
            dom = domains_by_tool[name]
            sc = scores[name]
            if dom in ("web", "rag") and sc < 1.0:
                continue
            if dom not in matched_domains_list:
                matched_domains_list.append(dom)

        if not matched_names:
            baseline = [by_name[n] for n in _BASELINE_TOOL_ORDER if n in by_name][:cap]
            if not baseline:
                baseline = list(all_tools[:cap])
            return ToolSelection(
                tools=baseline,
                matched_domains=(),
                scores=scores,
            )

        effective_cap = cap + 2 if len(matched_domains_list) >= 2 else cap
        ranked_matched = sorted(matched_names, key=lambda n: scores[n], reverse=True)
        selected_names: list[str] = ranked_matched[:effective_cap]

        has_external_or_domain = any(
            domains_by_tool.get(n) not in ("calc", "system", "web")
            for n in selected_names
        )
        if (
            has_external_or_domain
            and "web_search" in by_name
            and "web_search" not in selected_names
        ):
            if len(selected_names) >= effective_cap:
                selected_names[-1] = "web_search"
            else:
                selected_names.append("web_search")

        selected_tools = [by_name[n] for n in selected_names if n in by_name]
        return ToolSelection(
            tools=selected_tools,
            matched_domains=tuple(matched_domains_list),
            scores=scores,
        )

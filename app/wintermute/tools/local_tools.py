"""Safe local tools and OpenAI-compatible ToolRegistry for Wintermute."""

from __future__ import annotations

import ast
import ctypes
import json
import math
import operator
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from wintermute.mcp_ext_client import ExternalMCPTool
from wintermute.tools.browser_fetch import fetch_url_with_browser
from wintermute.tools.swiss_company import query_zefix
from wintermute.tools.swiss_directory import query_search_ch
from wintermute.tools.swiss_geo import query_swiss_geo
from wintermute.tools.swiss_gov_news import query_swiss_gov_news
from wintermute.tools.swiss_transport import query_swiss_transport
from wintermute.tools.web_search import fetch_url_text, search_web
from wintermute.tools.wikipedia import query_wikipedia

if TYPE_CHECKING:
    from wintermute.core import WintermuteCore

_SAFE_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "pow": pow,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _eval_ast(node: ast.AST) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
        return _SAFE_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > 1000:
            raise ValueError("Exponent too large")
        return _SAFE_BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return _SAFE_UNARY_OPS[type(node.op)](_eval_ast(node.operand))
    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("Keyword arguments not allowed in calculator")
        func_name: str | None = None
        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            func_name = node.func.id
        elif (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
            and node.func.attr in _SAFE_FUNCS
        ):
            func_name = node.func.attr
        if func_name is not None:
            args = [_eval_ast(arg) for arg in node.args]
            return _SAFE_FUNCS[func_name](*args)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
        and node.attr in _SAFE_CONSTS
    ):
        return _SAFE_CONSTS[node.attr]
    raise ValueError(f"Unsupported or unsafe expression element: {type(node).__name__}")


def python_calc(expression: str) -> str:
    """Safely evaluate a mathematical expression via AST."""
    tree = ast.parse(expression.strip(), mode="eval")
    result = _eval_ast(tree)
    return str(result)


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def get_system_metrics(root_path: Path | None = None) -> dict[str, Any]:
    """Return live local CPU, RAM, disk, and RTX 5070 GPU/VRAM metrics."""
    ram_info: dict[str, Any] = {}
    try:
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        total_gb = stat.ullTotalPhys / (1024**3)
        avail_gb = stat.ullAvailPhys / (1024**3)
        ram_info = {
            "total_gb": round(total_gb, 2),
            "used_gb": round(total_gb - avail_gb, 2),
            "available_gb": round(avail_gb, 2),
            "load_percent": int(stat.dwMemoryLoad),
        }
    except Exception as exc:
        ram_info = {"error": str(exc)}

    cpu_load: int | None = None
    try:
        cproc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_Processor).LoadPercentage",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if cproc.returncode == 0 and cproc.stdout.strip().isdigit():
            cpu_load = int(cproc.stdout.strip())
    except Exception:
        pass

    gpu_info: dict[str, Any] = {}
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,temperature.gpu,utilization.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            if len(parts) >= 5:
                gpu_info = {
                    "name": parts[0],
                    "vram_used_mib": int(float(parts[1])),
                    "vram_total_mib": int(float(parts[2])),
                    "temp_c": round(float(parts[3]), 1),
                    "utilization_percent": int(float(parts[4])),
                }
                if len(parts) >= 7:
                    gpu_info["power_draw_w"] = round(float(parts[5]), 1)
                    gpu_info["power_limit_w"] = round(float(parts[6]), 1)
    except Exception as exc:
        gpu_info = {"error": str(exc)}

    disk_target = root_path or Path(r"D:\Wintermute")
    if not disk_target.exists():
        disk_target = Path.cwd()
    usage = shutil.disk_usage(disk_target)
    disk_info = {
        "path": str(disk_target),
        "free_gb": round(usage.free / (1024**3), 1),
        "total_gb": round(usage.total / (1024**3), 1),
        "used_percent": round((usage.used / usage.total) * 100.0, 1) if usage.total else 0.0,
    }

    return {
        "cpu_threads": os.cpu_count() or 0,
        "cpu_load_percent": cpu_load,
        "ram": ram_info,
        "gpu": gpu_info,
        "disk": disk_info,
    }


_WMO_CODES: dict[int, str] = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
}


async def fetch_weather(
    location: str = "",
    latitude: float | None = None,
    longitude: float | None = None,
) -> dict[str, Any]:
    """Fetch current weather and 3-day forecast via Open-Meteo (no API key required)."""
    query = location.strip()
    has_coords = latitude is not None and longitude is not None
    if not has_coords and not query:
        return {
            "ok": False,
            "error": "Please provide a location name or latitude/longitude.",
        }

    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
        if has_coords:
            lat = float(latitude)  # type: ignore[arg-type]
            lon = float(longitude)  # type: ignore[arg-type]
            resolved_name = query or f"{lat:.4f}, {lon:.4f}"
        else:
            geo_resp = await client.get(
                "https://geocoding-api.open-meteo.com/v1/search",
                params={"name": query, "count": 1, "language": "de", "format": "json"},
            )
            geo_resp.raise_for_status()
            geo_data = geo_resp.json()
            results = geo_data.get("results") or []
            if not results and "," in query:
                # Retry with city name only (e.g. "Zumikon, Switzerland" -> "Zumikon")
                city_only = query.split(",", 1)[0].strip()
                geo_resp = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city_only, "count": 1, "language": "de", "format": "json"},
                )
                geo_resp.raise_for_status()
                results = geo_resp.json().get("results") or []
            if not results:
                return {"ok": False, "error": f"Location not found: {location}"}

            place = results[0]
            lat = place["latitude"]
            lon = place["longitude"]
            resolved_name = f"{place.get('name', query)}, {place.get('country_code', '')}".strip(", ")

        wx_resp = await client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat,
                "longitude": lon,
                "current": "temperature_2m,apparent_temperature,wind_speed_10m,weather_code",
                "daily": "temperature_2m_max,temperature_2m_min,weather_code",
                "forecast_days": 3,
                "timezone": "auto",
            },
        )
        wx_resp.raise_for_status()
        wx = wx_resp.json()

    cur = wx.get("current") or {}
    daily = wx.get("daily") or {}
    wmo = int(cur.get("weather_code", -1))
    forecast: list[dict[str, Any]] = []
    dates = daily.get("time") or []
    t_max = daily.get("temperature_2m_max") or []
    t_min = daily.get("temperature_2m_min") or []
    codes = daily.get("weather_code") or []
    for d, hi, lo, c in zip(dates, t_max, t_min, codes):
        forecast.append(
            {
                "date": d,
                "min_c": lo,
                "max_c": hi,
                "condition": _WMO_CODES.get(int(c), f"WMO {c}"),
            }
        )

    return {
        "ok": True,
        "location": resolved_name,
        "temperature_c": cur.get("temperature_2m"),
        "apparent_c": cur.get("apparent_temperature"),
        "wind_kmh": cur.get("wind_speed_10m"),
        "condition": _WMO_CODES.get(wmo, f"WMO {wmo}"),
        "forecast_3d": forecast,
    }


def _sanitize_mcp_tool_name(server_name: str, tool_name: str) -> str:
    """Build an OpenAI-safe function name mcp__<server>__<tool> (<= 64 chars)."""
    srv = re.sub(r"[^a-zA-Z0-9_-]", "_", server_name).strip("_") or "mcp"
    tool = re.sub(r"[^a-zA-Z0-9_-]", "_", tool_name).strip("_") or "tool"
    raw = f"mcp__{srv}__{tool}"
    return raw[:64]


class ToolRegistry:
    """OpenAI-compatible tool schema builder and safe dispatcher."""

    def __init__(self, core: WintermuteCore) -> None:
        self._core = core
        self._mcp_tool_map: dict[str, tuple[str, str]] = {}

    def openai_tools(self) -> list[dict[str, Any]]:
        """Return OpenAI tool definitions for /v1/chat/completions."""
        tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "get_system_metrics",
                    "description": "Get live local PC CPU, RAM, and RTX 5070 GPU VRAM/temperature metrics.",
                    "parameters": {"type": "object", "properties": {}, "required": []},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_local_rag",
                    "description": "Search the user's local Hybrid RAG knowledge base (docs and saved web pages).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                            "top_k": {"type": "integer", "default": 5},
                            "tag": {
                                "type": "string",
                                "description": "Optional tag filter (e.g. 'security', 'python', 'srf')",
                            },
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "web_search",
                    "description": "Search the public web via DuckDuckGo for current facts, docs, or URLs.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Web search query"},
                            "max_results": {"type": "integer", "default": 5},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_webpage",
                    "description": (
                        "Fetch and extract clean Markdown/text from a public http/https URL; "
                        "also extracts YouTube video metadata and transcripts, and falls back to headless Playwright for JS-heavy pages."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public http/https URL"},
                            "use_browser": {
                                "type": "boolean",
                                "default": False,
                                "description": "Use headless Playwright browser for JS-heavy SPAs or pages that fail plain HTTP fetch",
                            },
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "python_calc",
                    "description": "Evaluate exact mathematical expressions safely (arithmetic and math.*).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "expression": {"type": "string", "description": "Math expression"},
                        },
                        "required": ["expression"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "call_external_mcp",
                    "description": "Invoke a tool on a configured external MCP server (e.g. opencaselaw for Swiss law).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "server_name": {"type": "string", "default": "opencaselaw"},
                            "tool_name": {"type": "string", "description": "MCP tool name"},
                            "arguments": {"type": "object", "default": {}},
                        },
                        "required": ["tool_name"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "ingest_web_resources",
                    "description": (
                        "Download documents or archives (.tar.gz, .tgz, .zip, .pdf, .docx, .txt, .md, .html, .xml) "
                        "from a URL or directory listing, safely extract archives, and index everything into local RAG."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Source URL or directory page"},
                            "extensions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Optional extension filter e.g. ['.tar.gz'] or ['.pdf']",
                            },
                            "max_files": {"type": "integer", "description": "Optional max files to download"},
                        },
                        "required": ["url"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": (
                        "Get live current weather and 3-day forecast for a location or coordinates. "
                        "Use the user's runtime location if no specific place was requested."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City or place name (optional if latitude/longitude provided)",
                            },
                            "latitude": {
                                "type": "number",
                                "description": "Optional WGS84 latitude (skips geocoding when paired with longitude)",
                            },
                            "longitude": {
                                "type": "number",
                                "description": "Optional WGS84 longitude (skips geocoding when paired with latitude)",
                            },
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "fetch_rss_feeds",
                    "description": "Fetch latest articles from the user's saved RSS/Atom feeds (or a specific named feed).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "feed_name": {
                                "type": "string",
                                "description": "Optional saved feed name filter (omit to fetch all saved feeds)",
                            },
                            "limit": {"type": "integer", "default": 25},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "swiss_transport",
                    "description": (
                        "Query live Swiss public transport timetables (SBB, ZVV, Forchbahn, Tram, Bus, Schiff) "
                        "via transport.opendata.ch. Use from_station + to_station for connections, or station for live departures."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "from_station": {
                                "type": "string",
                                "description": "Departure station/city for connections (e.g. 'Zumikon', 'Zürich HB')",
                            },
                            "to_station": {
                                "type": "string",
                                "description": "Destination station/city for connections (e.g. 'Bern', 'Basel SBB')",
                            },
                            "station": {
                                "type": "string",
                                "description": "Single station name for live departure board (omit from_station/to_station)",
                            },
                            "via": {"type": "string", "description": "Optional via station"},
                            "date": {"type": "string", "description": "Optional date YYYY-MM-DD"},
                            "time": {"type": "string", "description": "Optional time HH:MM"},
                            "is_arrival_time": {
                                "type": "boolean",
                                "default": False,
                                "description": "Set true if 'time' is desired arrival time",
                            },
                            "limit": {
                                "type": "integer",
                                "description": "Max results (default 4 for connections, 8 for stationboard)",
                            },
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "swiss_geo",
                    "description": (
                        "Search Swiss map locations, addresses, municipalities, mountains, and lakes via swisstopo "
                        "(api3.geo.admin.ch). Returns coordinates (WGS84 & LV95), elevation (m ü. M.), and map.geo.admin.ch links."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Swiss place, address, mountain, or lake name (e.g. 'Zumikon', 'Matterhorn')",
                            },
                            "easting": {
                                "type": "number",
                                "description": "Optional LV95 easting coordinate for direct elevation lookup",
                            },
                            "northing": {
                                "type": "number",
                                "description": "Optional LV95 northing coordinate for direct elevation lookup",
                            },
                            "limit": {"type": "integer", "default": 5},
                            "include_height": {"type": "boolean", "default": True},
                        },
                        "required": [],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "wikipedia",
                    "description": (
                        "Search Wikipedia and retrieve a clean, structured article summary and URL via the official Wikimedia REST API."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Topic or article name to search"},
                            "lang": {
                                "type": "string",
                                "default": "de",
                                "description": "Wikipedia language edition ('de', 'en', 'fr', 'it')",
                            },
                            "limit": {"type": "integer", "default": 3},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "swiss_directory",
                    "description": (
                        "Search the Swiss phone & address directory (search.ch/tel) for people, businesses, "
                        "addresses, and reverse phone-number lookups. If rate_limited is true, skip this tool and use web_search instead."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "was": {
                                "type": "string",
                                "description": "Name, company, category, or phone number (e.g. 'Meier', '044 123 45 67')",
                            },
                            "wo": {
                                "type": "string",
                                "description": "Optional city, ZIP code, street, or canton (e.g. 'Zumikon', '8001', 'ZH')",
                            },
                            "privat": {"type": "boolean", "default": True},
                            "firma": {"type": "boolean", "default": True},
                            "lang": {"type": "string", "default": "de"},
                            "limit": {"type": "integer", "default": 5},
                        },
                        "required": ["was"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "swiss_gov_news",
                    "description": (
                        "Search official press releases of the Swiss Federal Administration (Bundesrat / Bund, "
                        "Medienmitteilungen der Bundesverwaltung via newsd.admin.ch)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "Optional search keywords (omit for latest press releases)",
                            },
                            "days_back": {
                                "type": "integer",
                                "default": 30,
                                "description": "Lookback window in days if start_date is omitted",
                            },
                            "start_date": {
                                "type": "string",
                                "description": "Optional start date YYYY-MM-DD",
                            },
                            "end_date": {
                                "type": "string",
                                "description": "Optional end date YYYY-MM-DD",
                            },
                            "lang": {"type": "string", "default": "de"},
                            "limit": {"type": "integer", "default": 6},
                        },
                        "required": [],
                    },
                },
            },
        ]

        if (
            self._core.settings.zefix_api_username.strip()
            and self._core.settings.zefix_api_password.strip()
        ):
            tools.append(
                {
                    "type": "function",
                    "function": {
                        "name": "swiss_company",
                        "description": (
                            "Query the Swiss commercial register (Zefix) for company details, UID, legal form, "
                            "address, purpose, and status. If unavailable, fall back to web_search or swiss_directory."
                        ),
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {
                                    "type": "string",
                                    "description": "Company name (e.g. 'Migros', 'SBB AG')",
                                },
                                "uid": {
                                    "type": "string",
                                    "description": "Swiss UID number (e.g. 'CHE-105.909.036')",
                                },
                                "canton": {
                                    "type": "string",
                                    "description": "Optional 2-letter Swiss canton code (e.g. 'ZH', 'BE')",
                                },
                                "active_only": {"type": "boolean", "default": True},
                                "limit": {"type": "integer", "default": 5},
                            },
                            "required": [],
                        },
                    },
                }
            )

        return tools

    def build_mcp_tools(
        self, mcp_tools: list[ExternalMCPTool]
    ) -> list[dict[str, Any]]:
        """Convert discovered external MCP tools into first-class OpenAI schemas."""
        built: list[dict[str, Any]] = []
        for item in mcp_tools:
            base_name = _sanitize_mcp_tool_name(item.server_name, item.name)
            fn_name = base_name
            suffix = 2
            while fn_name in self._mcp_tool_map and self._mcp_tool_map[fn_name] != (
                item.server_name,
                item.name,
            ):
                tail = f"_{suffix}"
                fn_name = f"{base_name[: 64 - len(tail)]}{tail}"
                suffix += 1
            self._mcp_tool_map[fn_name] = (item.server_name, item.name)

            raw_schema = dict(item.input_schema or {})
            properties = raw_schema.get("properties")
            required = raw_schema.get("required")
            parameters: dict[str, Any] = {
                "type": "object",
                "properties": dict(properties) if isinstance(properties, dict) else {},
                "required": list(required) if isinstance(required, list) else [],
            }
            desc = (item.description or f"External MCP tool {item.name} on {item.server_name}").strip()
            built.append(
                {
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "description": f"[{item.server_name} MCP] {desc[:360]}",
                        "parameters": parameters,
                    },
                }
            )
        return built

    async def openai_tools_with_mcp(
        self, ttl_seconds: float = 300.0
    ) -> list[dict[str, Any]]:
        """Return local OpenAI tool definitions plus cached external MCP tool schemas."""
        self._mcp_tool_map.clear()
        base_tools = self.openai_tools()
        mcp_tools = await self._core.mcp_manager.get_cached_tools(
            ttl_seconds=ttl_seconds
        )
        if not mcp_tools:
            return base_tools

        discovered_servers = {t.server_name for t in mcp_tools}
        configured_servers = set(self._core.mcp_manager.server_names)
        all_servers_discovered = configured_servers.issubset(discovered_servers)
        filtered = (
            [
                t
                for t in base_tools
                if str((t.get("function") or {}).get("name", "")) != "call_external_mcp"
            ]
            if all_servers_discovered
            else base_tools
        )
        return [*filtered, *self.build_mcp_tools(mcp_tools)]

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool and return a compact JSON string."""
        try:
            if name in self._mcp_tool_map:
                srv_name, remote_tool = self._mcp_tool_map[name]
                res = await self._core.mcp_manager.call_tool(
                    server_name=srv_name,
                    tool_name=remote_tool,
                    arguments=arguments,
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "get_system_metrics":
                return json.dumps(get_system_metrics(self._core.settings.wintermute_root))

            if name == "search_local_rag":
                raw_tag = arguments.get("tag")
                chunks = self._core.query_rag(
                    query=str(arguments.get("query", "")),
                    top_k=int(arguments.get("top_k", 5)),
                    tag=str(raw_tag) if raw_tag else None,
                )
                return json.dumps(
                    [
                        {
                            "title": ch.title,
                            "source": ch.url or ch.source_path,
                            "score": round(ch.score, 4),
                            "content": ch.content,
                        }
                        for ch in chunks
                    ]
                )

            if name == "web_search":
                hits = await search_web(
                    str(arguments.get("query", "")),
                    config=self._core.settings.yaml_config.web,
                    max_results=int(arguments.get("max_results", 5)),
                )
                return json.dumps(
                    [{"title": h.title, "url": h.url, "snippet": h.snippet} for h in hits]
                )

            if name == "fetch_webpage":
                target_url = str(arguments.get("url", ""))
                want_browser = bool(arguments.get("use_browser", False))
                web_cfg = self._core.settings.yaml_config.web
                used_browser = False

                async def _run_browser() -> Any:
                    return await fetch_url_with_browser(
                        target_url,
                        profile_dir=self._core.settings.browser_profile_dir,
                        browsers_dir=self._core.settings.playwright_browsers_dir,
                        timeout_seconds=max(20.0, web_cfg.timeout_seconds),
                        max_chars=web_cfg.max_page_chars,
                    )

                if want_browser:
                    page = await _run_browser()
                    used_browser = True
                else:
                    plain_exc: Exception | None = None
                    page = None
                    try:
                        page = await fetch_url_text(target_url, config=web_cfg)
                    except Exception as exc:
                        plain_exc = exc

                    is_youtube = "youtube.com" in target_url.lower() or "youtu.be" in target_url.lower()
                    too_thin = page is not None and not is_youtube and len(page.text.strip()) < 180
                    if page is None or too_thin:
                        try:
                            page = await _run_browser()
                            used_browser = True
                        except Exception:
                            if page is None and plain_exc is not None:
                                raise plain_exc

                assert page is not None
                return json.dumps(
                    {
                        "url": page.url,
                        "title": page.title,
                        "text": page.text[:8000],
                        "used_browser": used_browser,
                    },
                    ensure_ascii=False,
                )

            if name == "python_calc":
                return json.dumps(
                    {"result": python_calc(str(arguments.get("expression", "")))}
                )

            if name == "call_external_mcp":
                res = await self._core.mcp_manager.call_tool(
                    server_name=str(arguments.get("server_name", "opencaselaw")),
                    tool_name=str(arguments.get("tool_name", "")),
                    arguments=dict(arguments.get("arguments") or {}),
                )
                return json.dumps(res)

            if name == "ingest_web_resources":
                ext_arg = arguments.get("extensions")
                exts = [str(e) for e in ext_arg] if isinstance(ext_arg, list) else None
                max_f = int(arguments["max_files"]) if arguments.get("max_files") else None
                rep = await self._core.ingest_web_resources(
                    url=str(arguments.get("url", "")),
                    extensions=exts,
                    max_files=max_f,
                )
                return json.dumps(
                    {
                        "source_url": rep.source_url,
                        "downloaded": rep.downloaded,
                        "extracted_files": rep.extracted_files,
                        "indexed": rep.indexed,
                        "updated": rep.updated,
                        "skipped": rep.skipped,
                        "chunks_added": rep.chunks_added,
                        "target_dir": rep.target_dir,
                        "errors": rep.errors[:10],
                    }
                )

            if name == "get_weather":
                loc = str(arguments.get("location") or "")
                raw_lat = arguments.get("latitude")
                raw_lon = arguments.get("longitude")
                lat_val = float(raw_lat) if raw_lat is not None else None
                lon_val = float(raw_lon) if raw_lon is not None else None
                return json.dumps(
                    await fetch_weather(loc, latitude=lat_val, longitude=lon_val)
                )

            if name == "swiss_transport":
                res = await query_swiss_transport(
                    from_station=arguments.get("from_station"),
                    to_station=arguments.get("to_station"),
                    station=arguments.get("station"),
                    via=arguments.get("via"),
                    date=arguments.get("date"),
                    time=arguments.get("time"),
                    is_arrival_time=bool(arguments.get("is_arrival_time", False)),
                    limit=int(arguments["limit"]) if arguments.get("limit") else None,
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "swiss_geo":
                res = await query_swiss_geo(
                    query=arguments.get("query"),
                    easting=float(arguments["easting"]) if arguments.get("easting") is not None else None,
                    northing=float(arguments["northing"]) if arguments.get("northing") is not None else None,
                    limit=int(arguments.get("limit", 5)),
                    include_height=bool(arguments.get("include_height", True)),
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "wikipedia":
                res = await query_wikipedia(
                    query=str(arguments.get("query", "")),
                    lang=str(arguments.get("lang") or "de"),
                    limit=int(arguments.get("limit", 3)),
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "swiss_directory":
                res = await query_search_ch(
                    was=str(arguments.get("was", "")),
                    wo=arguments.get("wo"),
                    privat=bool(arguments.get("privat", True)),
                    firma=bool(arguments.get("firma", True)),
                    lang=str(arguments.get("lang") or "de"),
                    limit=int(arguments.get("limit", 5)),
                    api_key=self._core.settings.search_ch_api_key,
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "swiss_company":
                res = await query_zefix(
                    name=arguments.get("name"),
                    uid=arguments.get("uid"),
                    canton=arguments.get("canton"),
                    active_only=bool(arguments.get("active_only", True)),
                    limit=int(arguments.get("limit", 5)),
                    username=self._core.settings.zefix_api_username,
                    password=self._core.settings.zefix_api_password,
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "swiss_gov_news":
                res = await query_swiss_gov_news(
                    query=arguments.get("query"),
                    days_back=int(arguments.get("days_back", 30)),
                    start_date=arguments.get("start_date"),
                    end_date=arguments.get("end_date"),
                    lang=str(arguments.get("lang") or "de"),
                    limit=int(arguments.get("limit", 6)),
                )
                return json.dumps(res, ensure_ascii=False)

            if name == "fetch_rss_feeds":
                feed_name = arguments.get("feed_name")
                lim = max(1, min(50, int(arguments.get("limit", 25))))
                saved = self._core.rss.list_feeds()
                if not feed_name and len(saved) > 1:
                    lim = min(lim, 8)
                res = await self._core.rss.fetch_saved(
                    feed_name=str(feed_name) if feed_name else None,
                    limit=lim,
                )
                if isinstance(res, dict) and isinstance(res.get("feeds"), list):
                    compact_feeds = []
                    for fd in res["feeds"]:
                        compact_items = []
                        for it in fd.get("items") or []:
                            entry: dict[str, str] = {
                                "title": str(it.get("title", "")),
                                "published": str(it.get("published", "")),
                                "link": str(it.get("link", "")),
                            }
                            summary = str(it.get("summary", "")).strip()
                            if summary:
                                entry["summary"] = summary[:140]
                            compact_items.append(entry)
                        compact_feeds.append(
                            {
                                "name": fd.get("name", ""),
                                "url": fd.get("url", ""),
                                "items": compact_items,
                                **({"error": fd["error"]} if "error" in fd else {}),
                            }
                        )
                    res = {**res, "feeds": compact_feeds}
                return json.dumps(res, ensure_ascii=False)

            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

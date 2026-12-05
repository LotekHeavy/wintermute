"""Safe local tools and OpenAI-compatible ToolRegistry for Wintermute."""

from __future__ import annotations

import ast
import ctypes
import json
import math
import operator
import os
import shutil
import stat
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from wintermute.config import resolve_safe_path
from wintermute.tools.web_search import fetch_url_text, search_web

if TYPE_CHECKING:
    from wintermute.core import WintermuteCore

_SECRET_FILENAMES = {".env", ".env.local"}
_SECRET_SUFFIXES = (".key", ".pem", ".local.txt")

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


def _is_secret_path(path: Path) -> bool:
    name = path.name.lower()
    if name in _SECRET_FILENAMES or name.startswith(".env.") and name != ".env.example":
        return True
    if any(name.endswith(sfx) for sfx in _SECRET_SUFFIXES):
        return True
    return False


def _is_reparse_or_symlink(path: Path) -> bool:
    """Return True if path is a symlink or Windows reparse point (junction)."""
    try:
        if path.is_symlink():
            return True
        st = path.lstat()
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        if reparse_flag and (attrs & reparse_flag):
            return True
    except OSError:
        return False
    return False


def _resolve_sandbox_path(
    root: Path, target: str, *, allow_root: bool = False
) -> Path:
    """Resolve a relative sandbox path strictly inside root, blocking symlinks/junctions/ADS."""
    raw = (target or "").strip()
    if not raw:
        raise ValueError("Path must not be empty.")
    if "\x00" in raw or ":" in raw or raw.startswith("\\\\") or raw.startswith("//"):
        raise ValueError(f"Blocked path syntax in sandbox: {target}")

    root_resolved = root.resolve()
    if _is_reparse_or_symlink(root) or _is_reparse_or_symlink(root_resolved):
        raise PermissionError("Sandbox root cannot be a symlink or junction.")

    resolved = resolve_safe_path(root_resolved, raw)
    rel = resolved.relative_to(root_resolved)
    if not allow_root and not rel.parts:
        raise PermissionError("Cannot target sandbox root directly.")

    # Walk every existing component from root_resolved downward to reject symlinks/junctions
    cur = root_resolved
    for part in rel.parts:
        cur = cur / part
        if cur.exists() or _is_reparse_or_symlink(cur):
            if _is_reparse_or_symlink(cur):
                raise PermissionError(
                    f"Symlinks and junctions are blocked in sandbox: {part}"
                )
    return resolved


def read_local_file(root: Path, path: str, max_chars: int = 12000) -> str:
    """Read a non-secret file inside root, blocking path traversal and symlinks."""
    resolved = _resolve_sandbox_path(root, path, allow_root=False)
    if _is_secret_path(resolved):
        raise PermissionError(f"Access to secret file is blocked: {resolved.name}")
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    text = resolved.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + "\n...[truncated]"
    return text


def list_local_dir(root: Path, path: str = ".") -> list[str]:
    """List directory entries inside root, hiding secrets, symlinks, and .git/.venv."""
    resolved = _resolve_sandbox_path(root, path, allow_root=True)
    if not resolved.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    entries: list[str] = []
    for item in sorted(resolved.iterdir()):
        if (
            item.name in (".git", ".venv", "__pycache__")
            or _is_secret_path(item)
            or _is_reparse_or_symlink(item)
        ):
            continue
        suffix = "/" if item.is_dir() else ""
        entries.append(f"{item.name}{suffix}")
    return entries


def write_sandbox_file(
    root: Path,
    path: str,
    content: str,
    overwrite: bool = True,
    max_bytes: int = 1_000_000,
) -> dict[str, Any]:
    """Create or overwrite a UTF-8 file inside the sandbox."""
    resolved = _resolve_sandbox_path(root, path, allow_root=False)
    if _is_secret_path(resolved):
        raise PermissionError(f"Access to secret file is blocked: {resolved.name}")
    encoded = content.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"File content exceeds max_bytes ({max_bytes})")
    if resolved.exists():
        if resolved.is_dir():
            raise IsADirectoryError(f"Path is a directory: {path}")
        if not overwrite:
            raise FileExistsError(f"File already exists: {path}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(content, encoding="utf-8")
    return {
        "ok": True,
        "path": str(resolved.relative_to(root.resolve())).replace("\\", "/"),
        "bytes": len(encoded),
    }


def edit_sandbox_file(
    root: Path,
    path: str,
    old_text: str,
    new_text: str,
    max_bytes: int = 1_000_000,
) -> dict[str, Any]:
    """Replace occurrences of old_text with new_text in an existing sandbox file."""
    if not old_text:
        raise ValueError("old_text must not be empty.")
    resolved = _resolve_sandbox_path(root, path, allow_root=False)
    if _is_secret_path(resolved):
        raise PermissionError(f"Access to secret file is blocked: {resolved.name}")
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    current = resolved.read_text(encoding="utf-8", errors="replace")
    count = current.count(old_text)
    if count == 0:
        raise ValueError("old_text not found in file.")
    updated = current.replace(old_text, new_text)
    encoded = updated.encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"Edited content exceeds max_bytes ({max_bytes})")
    resolved.write_text(updated, encoding="utf-8")
    return {
        "ok": True,
        "path": str(resolved.relative_to(root.resolve())).replace("\\", "/"),
        "replacements": count,
        "bytes": len(encoded),
    }


def mkdir_sandbox_dir(root: Path, path: str) -> dict[str, Any]:
    """Create a directory (including missing parents) inside the sandbox."""
    resolved = _resolve_sandbox_path(root, path, allow_root=False)
    if resolved.exists() and not resolved.is_dir():
        raise FileExistsError(f"A file already exists at: {path}")
    resolved.mkdir(parents=True, exist_ok=True)
    return {
        "ok": True,
        "path": str(resolved.relative_to(root.resolve())).replace("\\", "/"),
    }


def rename_sandbox_path(root: Path, src: str, dst: str) -> dict[str, Any]:
    """Rename or move a file/directory within the sandbox."""
    src_p = _resolve_sandbox_path(root, src, allow_root=False)
    dst_p = _resolve_sandbox_path(root, dst, allow_root=False)
    if _is_secret_path(src_p) or _is_secret_path(dst_p):
        raise PermissionError("Access to secret file is blocked.")
    if not src_p.exists():
        raise FileNotFoundError(f"Source not found: {src}")
    if dst_p.exists():
        raise FileExistsError(f"Destination already exists: {dst}")
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    src_p.rename(dst_p)
    root_res = root.resolve()
    return {
        "ok": True,
        "from": str(src_p.relative_to(root_res)).replace("\\", "/"),
        "to": str(dst_p.relative_to(root_res)).replace("\\", "/"),
    }


def delete_sandbox_path(
    root: Path, path: str, recursive: bool = False
) -> dict[str, Any]:
    """Delete a file or directory inside the sandbox without following symlinks."""
    resolved = _resolve_sandbox_path(root, path, allow_root=False)
    if _is_secret_path(resolved):
        raise PermissionError(f"Access to secret file is blocked: {resolved.name}")
    if not resolved.exists():
        raise FileNotFoundError(f"Path not found: {path}")
    rel_str = str(resolved.relative_to(root.resolve())).replace("\\", "/")
    if resolved.is_file():
        resolved.unlink()
        return {"ok": True, "deleted": rel_str, "type": "file"}
    if not recursive:
        resolved.rmdir()
        return {"ok": True, "deleted": rel_str, "type": "dir"}
    # Walk bottom-up and refuse any symlink/reparse point inside subtree
    for dirpath, dirnames, filenames in os.walk(resolved, topdown=False, followlinks=False):
        dp = Path(dirpath)
        for fn in filenames:
            fp = dp / fn
            if _is_reparse_or_symlink(fp):
                raise PermissionError(f"Symlinks are blocked in sandbox: {fp.name}")
            fp.unlink()
        for dn in dirnames:
            sub = dp / dn
            if _is_reparse_or_symlink(sub):
                raise PermissionError(f"Symlinks/junctions are blocked in sandbox: {sub.name}")
            sub.rmdir()
    resolved.rmdir()
    return {"ok": True, "deleted": rel_str, "type": "dir"}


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


async def fetch_weather(location: str = "Zumikon, Switzerland") -> dict[str, Any]:
    """Fetch current weather and 3-day forecast via Open-Meteo (no API key required)."""
    query = location.strip() or "Zumikon"
    async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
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


class ToolRegistry:
    """OpenAI-compatible tool schema builder and safe dispatcher."""

    def __init__(self, core: WintermuteCore) -> None:
        self._core = core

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
                        "Fetch and extract clean text from a public http/https URL; "
                        "also extracts YouTube video metadata and transcripts."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "url": {"type": "string", "description": "Public http/https URL"},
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
                    "description": "Get live current weather and 3-day forecast for a location (default: Zumikon, Switzerland).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "default": "Zumikon, Switzerland",
                                "description": "City or place name",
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
        ]

        if self._core.settings.yaml_config.agent.allow_local_fs_tools:
            tools.extend(
                [
                    {
                        "type": "function",
                        "function": {
                            "name": "read_local_file",
                            "description": (
                                "Read a file inside the isolated sandbox directory (workspace/) only; "
                                "application, config, and system folders are blocked."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {
                                        "type": "string",
                                        "description": "Relative path inside the isolated sandbox directory",
                                    },
                                },
                                "required": ["path"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "list_local_dir",
                            "description": (
                                "List files and folders inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "default": "."},
                                },
                                "required": [],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "write_sandbox_file",
                            "description": (
                                "Create or overwrite a UTF-8 file inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "Relative file path inside workspace/"},
                                    "content": {"type": "string", "description": "UTF-8 file content"},
                                    "overwrite": {"type": "boolean", "default": True},
                                },
                                "required": ["path", "content"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "edit_sandbox_file",
                            "description": (
                                "Replace text in an existing file inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "Relative file path inside workspace/"},
                                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                                    "new_text": {"type": "string", "description": "Replacement text"},
                                },
                                "required": ["path", "old_text", "new_text"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "mkdir_sandbox_dir",
                            "description": (
                                "Create a directory inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "Relative directory path inside workspace/"},
                                },
                                "required": ["path"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "rename_sandbox_path",
                            "description": (
                                "Rename or move a file or directory inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "src": {"type": "string", "description": "Source relative path inside workspace/"},
                                    "dst": {"type": "string", "description": "Destination relative path inside workspace/"},
                                },
                                "required": ["src", "dst"],
                            },
                        },
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "delete_sandbox_path",
                            "description": (
                                "Delete a file or directory inside the isolated sandbox directory (workspace/) only."
                            ),
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "path": {"type": "string", "description": "Relative path inside workspace/ to delete"},
                                    "recursive": {"type": "boolean", "default": False},
                                },
                                "required": ["path"],
                            },
                        },
                    },
                ]
            )

        return tools

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool and return a compact JSON string."""
        try:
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
                page = await fetch_url_text(
                    str(arguments.get("url", "")),
                    config=self._core.settings.yaml_config.web,
                )
                return json.dumps(
                    {"url": page.url, "title": page.title, "text": page.text[:8000]}
                )

            if name == "python_calc":
                return json.dumps(
                    {"result": python_calc(str(arguments.get("expression", "")))}
                )

            if name == "read_local_file":
                if not self._core.settings.yaml_config.agent.allow_local_fs_tools:
                    return json.dumps(
                        {
                            "error": "Local filesystem tools are disabled (agent.allow_local_fs_tools=false)."
                        }
                    )
                content = read_local_file(
                    self._core.settings.sandbox_dir,
                    str(arguments.get("path", "")),
                )
                return json.dumps({"content": content})

            if name == "list_local_dir":
                if not self._core.settings.yaml_config.agent.allow_local_fs_tools:
                    return json.dumps(
                        {
                            "error": "Local filesystem tools are disabled (agent.allow_local_fs_tools=false)."
                        }
                    )
                entries = list_local_dir(
                    self._core.settings.sandbox_dir,
                    str(arguments.get("path", ".")),
                )
                return json.dumps({"entries": entries})

            if name in (
                "write_sandbox_file",
                "edit_sandbox_file",
                "mkdir_sandbox_dir",
                "rename_sandbox_path",
                "delete_sandbox_path",
            ):
                if not self._core.settings.yaml_config.agent.allow_local_fs_tools:
                    return json.dumps(
                        {
                            "error": "Local filesystem tools are disabled (agent.allow_local_fs_tools=false)."
                        }
                    )
                sandbox = self._core.settings.sandbox_dir
                if name == "write_sandbox_file":
                    return json.dumps(
                        write_sandbox_file(
                            sandbox,
                            str(arguments.get("path", "")),
                            str(arguments.get("content", "")),
                            overwrite=bool(arguments.get("overwrite", True)),
                        )
                    )
                if name == "edit_sandbox_file":
                    return json.dumps(
                        edit_sandbox_file(
                            sandbox,
                            str(arguments.get("path", "")),
                            str(arguments.get("old_text", "")),
                            str(arguments.get("new_text", "")),
                        )
                    )
                if name == "mkdir_sandbox_dir":
                    return json.dumps(
                        mkdir_sandbox_dir(sandbox, str(arguments.get("path", "")))
                    )
                if name == "rename_sandbox_path":
                    return json.dumps(
                        rename_sandbox_path(
                            sandbox,
                            str(arguments.get("src", "")),
                            str(arguments.get("dst", "")),
                        )
                    )
                if name == "delete_sandbox_path":
                    return json.dumps(
                        delete_sandbox_path(
                            sandbox,
                            str(arguments.get("path", "")),
                            recursive=bool(arguments.get("recursive", False)),
                        )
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
                loc = str(arguments.get("location") or "Zumikon, Switzerland")
                return json.dumps(await fetch_weather(loc))

            if name == "fetch_rss_feeds":
                feed_name = arguments.get("feed_name")
                lim = max(1, min(50, int(arguments.get("limit", 25))))
                res = await self._core.rss.fetch_saved(
                    feed_name=str(feed_name) if feed_name else None,
                    limit=lim,
                )
                return json.dumps(res)

            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

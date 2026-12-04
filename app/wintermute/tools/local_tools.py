"""Safe local tools and OpenAI-compatible ToolRegistry for Wintermute."""

from __future__ import annotations

import ast
import ctypes
import json
import math
import operator
import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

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


def read_local_file(root: Path, path: str, max_chars: int = 12000) -> str:
    """Read a non-secret file inside root, blocking path traversal."""
    resolved = resolve_safe_path(root, path)
    if _is_secret_path(resolved):
        raise PermissionError(f"Access to secret file is blocked: {resolved.name}")
    if not resolved.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    text = resolved.read_text(encoding="utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + "\n...[truncated]"
    return text


def list_local_dir(root: Path, path: str = ".") -> list[str]:
    """List directory entries inside root, hiding secrets and .git/.venv."""
    resolved = resolve_safe_path(root, path)
    if not resolved.is_dir():
        raise NotADirectoryError(f"Not a directory: {path}")
    entries: list[str] = []
    for item in sorted(resolved.iterdir()):
        if item.name in (".git", ".venv", "__pycache__") or _is_secret_path(item):
            continue
        suffix = "/" if item.is_dir() else ""
        entries.append(f"{item.name}{suffix}")
    return entries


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
                    "description": "Search Marcel's local Hybrid RAG knowledge base (docs and saved web pages).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "Search query"},
                            "top_k": {"type": "integer", "default": 5},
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
                    "name": "read_local_file",
                    "description": "Read a local project or docs file under D:\\Wintermute (secrets blocked).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative or absolute path under D:\\Wintermute"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_local_dir",
                    "description": "List files and folders inside D:\\Wintermute.",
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
        ]

        return tools

    async def execute(self, name: str, arguments: dict[str, Any]) -> str:
        """Execute a registered tool and return a compact JSON string."""
        try:
            if name == "get_system_metrics":
                return json.dumps(get_system_metrics(self._core.settings.wintermute_root))

            if name == "search_local_rag":
                chunks = self._core.query_rag(
                    query=str(arguments.get("query", "")),
                    top_k=int(arguments.get("top_k", 5)),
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
                content = read_local_file(
                    self._core.settings.wintermute_root,
                    str(arguments.get("path", "")),
                )
                return json.dumps({"content": content})

            if name == "list_local_dir":
                entries = list_local_dir(
                    self._core.settings.wintermute_root,
                    str(arguments.get("path", ".")),
                )
                return json.dumps({"entries": entries})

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

            return json.dumps({"ok": False, "error": f"Unknown tool: {name}"})
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

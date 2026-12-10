"""Client manager for external Streamable-HTTP MCP servers (e.g. opencaselaw.ch)."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from wintermute.config import MCPServerConfig


@dataclass(frozen=True, slots=True)
class ExternalMCPTool:
    """Metadata for a tool exposed by an external MCP server."""

    server_name: str
    name: str
    description: str
    input_schema: dict[str, Any] = field(default_factory=dict)


class ExternalMCPManager:
    """Connects on-demand to configured external MCP servers with strict timeouts."""

    def __init__(self, servers: list[MCPServerConfig]) -> None:
        self._servers = {s.name: s for s in servers if s.enabled}
        self._tools_cache: list[ExternalMCPTool] = []
        self._tools_cache_ts: float = 0.0
        self._last_had_error: bool = False

    @property
    def server_names(self) -> list[str]:
        return list(self._servers.keys())

    async def _list_server_tools(
        self, server: MCPServerConfig
    ) -> list[ExternalMCPTool]:
        async def _run() -> list[ExternalMCPTool]:
            http_client = (
                create_mcp_http_client(headers=server.headers)
                if server.headers
                else None
            )
            async with streamable_http_client(
                server.url, http_client=http_client
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.list_tools()
                    return [
                        ExternalMCPTool(
                            server_name=server.name,
                            name=tool.name,
                            description=tool.description or "",
                            input_schema=dict(
                                getattr(tool, "input_schema", None)
                                or getattr(tool, "inputSchema", None)
                                or {}
                            ),
                        )
                        for tool in result.tools
                    ]

        return await asyncio.wait_for(_run(), timeout=server.timeout_seconds)

    async def list_all_tools(self) -> tuple[list[ExternalMCPTool], dict[str, str]]:
        """Discover tools across all enabled external MCP servers.

        Returns (tools, errors_by_server).
        """
        tools: list[ExternalMCPTool] = []
        errors: dict[str, str] = {}
        for name, server in self._servers.items():
            try:
                server_tools = await self._list_server_tools(server)
                tools.extend(server_tools)
            except Exception as exc:
                errors[name] = f"{type(exc).__name__}: {exc}"
        return tools, errors

    async def get_cached_tools(
        self, ttl_seconds: float = 300.0, force_refresh: bool = False
    ) -> list[ExternalMCPTool]:
        """Return cached MCP tools, refreshing when TTL expires (shorter cooldown on error)."""
        if not self._servers:
            return []

        now = time.monotonic()
        effective_ttl = (
            min(30.0, max(5.0, ttl_seconds / 5.0))
            if self._last_had_error
            else ttl_seconds
        )
        if (
            not force_refresh
            and self._tools_cache_ts > 0.0
            and (now - self._tools_cache_ts) < effective_ttl
        ):
            return list(self._tools_cache)

        try:
            tools, errors = await self.list_all_tools()
        except Exception:
            self._tools_cache_ts = now
            self._last_had_error = True
            return list(self._tools_cache)

        self._tools_cache = list(tools)
        self._tools_cache_ts = now
        self._last_had_error = bool(errors)
        return list(self._tools_cache)

    async def call_tool(
        self, server_name: str, tool_name: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        """Invoke a tool on a configured external MCP server."""
        server = self._servers.get(server_name)
        if server is None:
            return {"ok": False, "error": f"Unknown or disabled MCP server: {server_name}"}

        async def _run() -> dict[str, Any]:
            http_client = (
                create_mcp_http_client(headers=server.headers)
                if server.headers
                else None
            )
            async with streamable_http_client(
                server.url, http_client=http_client
            ) as (read_stream, write_stream):
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    result = await session.call_tool(tool_name, arguments=arguments)
                    parts: list[str] = []
                    for item in result.content:
                        text = getattr(item, "text", None)
                        if text:
                            parts.append(text)
                        else:
                            parts.append(str(item))
                    return {
                        "ok": not bool(result.isError),
                        "server": server_name,
                        "tool": tool_name,
                        "output": "\n".join(parts),
                    }

        try:
            return await asyncio.wait_for(_run(), timeout=server.timeout_seconds)
        except Exception as exc:
            return {
                "ok": False,
                "server": server_name,
                "tool": tool_name,
                "error": f"{type(exc).__name__}: {exc}",
            }

    async def check_health(self) -> dict[str, dict[str, Any]]:
        """Check connectivity and tool count for each configured MCP server."""
        status: dict[str, dict[str, Any]] = {}
        for name, server in self._servers.items():
            try:
                tools = await self._list_server_tools(server)
                status[name] = {
                    "ok": True,
                    "url": server.url,
                    "tool_count": len(tools),
                }
            except Exception as exc:
                status[name] = {
                    "ok": False,
                    "url": server.url,
                    "error": f"{type(exc).__name__}: {exc}",
                }
        return status

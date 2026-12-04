"""Async OpenAI-compatible client for llama-server.exe with streaming & metrics."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

import httpx

from wintermute.config import LLMConfig
from wintermute.router import RouteDecision


class LLMServerUnavailableError(RuntimeError):
    """Raised when llama-server.exe cannot be reached or returns an error."""


@dataclass(frozen=True, slots=True)
class StreamStats:
    """Performance metrics collected during a completion."""

    ttft_ms: float | None
    total_ms: float
    completion_tokens: int
    tokens_per_second: float


@dataclass(slots=True)
class ChatChunk:
    """Single streaming delta or final stats chunk."""

    content: str = ""
    reasoning: str = ""
    finish_reason: str | None = None
    stats: StreamStats | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class WintermuteLLMClient:
    """Async client communicating with local llama-server.exe."""

    def __init__(self, base_url: str, llm_config: LLMConfig) -> None:
        self._base_url = base_url.rstrip("/")
        self._config = llm_config

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        decision: RouteDecision,
        stream: bool,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> dict[str, Any]:
        final_messages = list(messages)
        mode = self._config.thinking_injection_mode
        if decision.enable_thinking and mode in ("system_prefix", "both"):
            final_messages = [
                {"role": "system", "content": "<|think|>"},
                *final_messages,
            ]

        payload: dict[str, Any] = {
            "model": self._config.model_alias,
            "messages": final_messages,
            "temperature": temperature if temperature is not None else decision.temperature,
            "max_tokens": max_tokens or self._config.max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}

        if mode in ("chat_template_kwargs", "both"):
            payload["chat_template_kwargs"] = {
                "enable_thinking": decision.enable_thinking
            }
        return payload

    async def health(self) -> dict[str, Any]:
        """Check llama-server.exe health endpoint."""
        root_url = self._base_url.removesuffix("/v1")
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                resp = await client.get(f"{root_url}/health")
                resp.raise_for_status()
                return {"ok": True, "detail": resp.json()}
        except Exception as exc:
            return {"ok": False, "detail": str(exc)}

    async def stream_chat(
        self,
        messages: list[dict[str, Any]],
        decision: RouteDecision,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> AsyncIterator[ChatChunk]:
        """Stream chat completions from llama-server.exe and yield ChatChunks."""
        payload = self._build_payload(
            messages=messages,
            decision=decision,
            stream=True,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        url = f"{self._base_url}/chat/completions"
        start_t = time.perf_counter()
        first_token_t: float | None = None
        chunk_count = 0
        reported_completion_tokens: int | None = None
        last_finish_reason: str | None = None
        tool_call_acc: dict[int, dict[str, Any]] = {}

        timeout = httpx.Timeout(self._config.timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", url, json=payload) as resp:
                    if resp.status_code >= 400:
                        body = (await resp.aread()).decode("utf-8", errors="replace")
                        raise LLMServerUnavailableError(
                            f"llama-server returned HTTP {resp.status_code}: {body[:500]}"
                        )

                    async for line in resp.aiter_lines():
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        try:
                            event = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        usage = event.get("usage")
                        if isinstance(usage, dict) and usage.get("completion_tokens"):
                            reported_completion_tokens = int(usage["completion_tokens"])

                        choices = event.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        delta = choice.get("delta") or {}
                        content = delta.get("content") or ""
                        reasoning = delta.get("reasoning_content") or ""
                        finish_reason = choice.get("finish_reason")
                        if finish_reason:
                            last_finish_reason = finish_reason

                        delta_tool_calls = delta.get("tool_calls") or []
                        for tc in delta_tool_calls:
                            idx = int(tc.get("index", 0))
                            entry = tool_call_acc.setdefault(
                                idx,
                                {
                                    "id": "",
                                    "type": "function",
                                    "function": {"name": "", "arguments": ""},
                                },
                            )
                            if tc.get("id"):
                                entry["id"] = str(tc["id"])
                            if tc.get("type"):
                                entry["type"] = str(tc["type"])
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["function"]["name"] += str(fn["name"])
                            if fn.get("arguments"):
                                entry["function"]["arguments"] += str(fn["arguments"])

                        if (content or reasoning or delta_tool_calls) and first_token_t is None:
                            first_token_t = time.perf_counter()
                        if content or reasoning or delta_tool_calls:
                            chunk_count += 1

                        if content or reasoning or finish_reason:
                            yield ChatChunk(
                                content=content,
                                reasoning=reasoning,
                                finish_reason=finish_reason,
                            )
        except httpx.ConnectError as exc:
            raise LLMServerUnavailableError(
                f"Cannot connect to llama-server at {self._base_url}. "
                "Start it via '.\\start_server.ps1 -Action start'."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServerUnavailableError(
                f"llama-server request timed out after {self._config.timeout_seconds}s"
            ) from exc

        end_t = time.perf_counter()
        total_ms = (end_t - start_t) * 1000.0
        ttft_ms = (
            (first_token_t - start_t) * 1000.0 if first_token_t is not None else None
        )
        completion_tokens = (
            reported_completion_tokens
            if reported_completion_tokens is not None
            else chunk_count
        )
        gen_seconds = (
            (end_t - first_token_t)
            if first_token_t is not None and end_t > first_token_t
            else (end_t - start_t)
        )
        tps = completion_tokens / gen_seconds if gen_seconds > 0 else 0.0
        assembled_tools = [tool_call_acc[k] for k in sorted(tool_call_acc)]
        yield ChatChunk(
            finish_reason=last_finish_reason,
            stats=StreamStats(
                ttft_ms=ttft_ms,
                total_ms=total_ms,
                completion_tokens=completion_tokens,
                tokens_per_second=tps,
            ),
            tool_calls=assembled_tools,
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        decision: RouteDecision,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[str, str, StreamStats]:
        """Run a non-streaming chat completion and return (content, reasoning, stats)."""
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        final_stats = StreamStats(
            ttft_ms=None, total_ms=0.0, completion_tokens=0, tokens_per_second=0.0
        )
        async for chunk in self.stream_chat(
            messages=messages,
            decision=decision,
            max_tokens=max_tokens,
            temperature=temperature,
        ):
            if chunk.content:
                content_parts.append(chunk.content)
            if chunk.reasoning:
                reasoning_parts.append(chunk.reasoning)
            if chunk.stats is not None:
                final_stats = chunk.stats
        return "".join(content_parts), "".join(reasoning_parts), final_stats

    async def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        decision: RouteDecision,
        tools: list[dict[str, Any]],
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> tuple[dict[str, Any], StreamStats]:
        """Run a non-streaming OpenAI-compatible completion with tool definitions."""
        payload = self._build_payload(
            messages=messages,
            decision=decision,
            stream=False,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

        url = f"{self._base_url}/chat/completions"
        start_t = time.perf_counter()
        timeout = httpx.Timeout(self._config.timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, json=payload)
                if resp.status_code >= 400:
                    body = resp.text
                    raise LLMServerUnavailableError(
                        f"llama-server returned HTTP {resp.status_code}: {body[:500]}"
                    )
                data = resp.json()
        except httpx.ConnectError as exc:
            raise LLMServerUnavailableError(
                f"Cannot connect to llama-server at {self._base_url}. "
                "Start it via '.\\start_server.ps1 -Action start'."
            ) from exc
        except httpx.TimeoutException as exc:
            raise LLMServerUnavailableError(
                f"llama-server request timed out after {self._config.timeout_seconds}s"
            ) from exc

        total_ms = (time.perf_counter() - start_t) * 1000.0
        usage = data.get("usage") or {}
        comp_tokens = int(usage.get("completion_tokens", 0) or 0)
        tps = comp_tokens / (total_ms / 1000.0) if total_ms > 0 else 0.0
        choices = data.get("choices") or []
        message = dict((choices[0].get("message") or {}) if choices else {})
        stats = StreamStats(
            ttft_ms=None,
            total_ms=total_ms,
            completion_tokens=comp_tokens,
            tokens_per_second=tps,
        )
        return message, stats

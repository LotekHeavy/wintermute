"""Deterministic 0-ms heuristic router for Fast vs. Think mode."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Literal

from wintermute.config import RouterConfig

ForceMode = Literal["auto", "fast", "think"]

_STACKTRACE_PATTERN = re.compile(
    r"(Traceback \(most recent call last\)|"
    r"\b(?:Error|Exception|Panic|Fatal|Segmentation fault)\b:|"
    r"^\s*at\s+[\w.$<>]+\([^)]*\)|"
    r"File \"[^\"]+\", line \d+|"
    r"EXIT CODE[:\s]+[1-9]\d*)",
    re.IGNORECASE | re.MULTILINE,
)

_MULTIFILE_PATTERN = re.compile(
    r"(?:[\w./\\-]+\.(?:py|ts|tsx|js|jsx|ps1|yaml|yml|json|sql|cs|cpp|rs|go)\b.*){2,}",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """Routing result for a single inference request."""

    mode: Literal["fast", "think"]
    temperature: float
    enable_thinking: bool
    reason: str


class HeuristicRouter:
    """Zero-latency deterministic router between Fast and Think modes."""

    def __init__(self, config: RouterConfig) -> None:
        self._config = config
        self._keywords = tuple(kw.lower() for kw in config.think_keywords)

    def route(
        self,
        prompt: str,
        messages: list[dict[str, Any]] | None = None,
        force_mode: ForceMode = "auto",
    ) -> RouteDecision:
        """Decide between 'fast' and 'think' without any LLM call."""
        if force_mode == "fast":
            return RouteDecision(
                mode="fast",
                temperature=self._config.fast_temperature,
                enable_thinking=False,
                reason="explicit:fast",
            )

        if force_mode == "think":
            return RouteDecision(
                mode="think",
                temperature=self._config.think_temperature,
                enable_thinking=True,
                reason="explicit:think",
            )

        text = prompt or ""
        if not text and messages:
            for msg in reversed(messages):
                if msg.get("role") == "user":
                    content = msg.get("content", "")
                    if isinstance(content, str):
                        text = content
                    break

        if len(text) > self._config.think_min_chars:
            return RouteDecision(
                mode="think",
                temperature=self._config.think_temperature,
                enable_thinking=True,
                reason=f"length>{self._config.think_min_chars}",
            )

        if _STACKTRACE_PATTERN.search(text):
            return RouteDecision(
                mode="think",
                temperature=self._config.think_temperature,
                enable_thinking=True,
                reason="stacktrace_detected",
            )

        if _MULTIFILE_PATTERN.search(text):
            return RouteDecision(
                mode="think",
                temperature=self._config.think_temperature,
                enable_thinking=True,
                reason="multi_file_context",
            )

        lowered = text.lower()
        for kw in self._keywords:
            if kw in lowered:
                return RouteDecision(
                    mode="think",
                    temperature=self._config.think_temperature,
                    enable_thinking=True,
                    reason=f"keyword:{kw}",
                )

        return RouteDecision(
            mode="fast",
            temperature=self._config.fast_temperature,
            enable_thinking=False,
            reason="default:fast",
        )

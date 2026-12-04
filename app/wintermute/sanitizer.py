"""Context sanitizer that strips reasoning/thought blocks from chat history."""

from __future__ import annotations

import re
from copy import deepcopy
from typing import Any

# Matches Gemma-style <|channel>thought...<channel|> and standard <think>...</think>
_THOUGHT_CHANNEL_RE = re.compile(
    r"<\|channel>thought.*?<channel\|>",
    re.DOTALL,
)
_THINK_TAG_RE = re.compile(
    r"<think>.*?</think>",
    re.DOTALL | re.IGNORECASE,
)
# Handles unclosed trailing thought blocks (e.g. from interrupted streams)
_UNCLOSED_THOUGHT_RE = re.compile(
    r"(?:<\|channel>thought|<think>).*$",
    re.DOTALL | re.IGNORECASE,
)


def strip_thinking_blocks(text: str) -> str:
    """Remove all thought/reasoning blocks from a text string."""
    if not text:
        return ""
    cleaned = _THOUGHT_CHANNEL_RE.sub("", text)
    cleaned = _THINK_TAG_RE.sub("", cleaned)
    cleaned = _UNCLOSED_THOUGHT_RE.sub("", cleaned)
    return cleaned.strip()


def sanitize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a sanitized copy of messages with assistant thought blocks removed.

    Keeps system, user, and tool messages untouched while keeping the 12 GB VRAM
    context window free of stale reasoning traces.
    """
    sanitized: list[dict[str, Any]] = []
    for msg in messages:
        msg_copy = deepcopy(msg)
        if msg_copy.get("role") == "assistant":
            msg_copy.pop("reasoning_content", None)
            content = msg_copy.get("content")
            if isinstance(content, str):
                msg_copy["content"] = strip_thinking_blocks(content)
            elif isinstance(content, list):
                new_parts: list[Any] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        part_copy = dict(part)
                        part_copy["text"] = strip_thinking_blocks(
                            str(part_copy.get("text", ""))
                        )
                        new_parts.append(part_copy)
                    else:
                        new_parts.append(part)
                msg_copy["content"] = new_parts
        sanitized.append(msg_copy)
    return sanitized

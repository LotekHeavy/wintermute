"""Subtle Cyberspace / Matrix terminal theme ('Wintermute Deck') for Rich & prompt_toolkit."""

from __future__ import annotations

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.theme import Theme

from wintermute.client import StreamStats

WINTERMUTE_THEME = Theme(
    {
        "deck.border": "bright_cyan",
        "deck.accent": "bright_cyan",
        "deck.ok": "bright_green",
        "deck.warn": "yellow",
        "deck.err": "bold red",
        "deck.meta": "dim",
        "deck.rule": "dim cyan",
    }
)


def create_console() -> Console:
    """Create a Rich Console configured with the Wintermute Deck dark theme."""
    return Console(theme=WINTERMUTE_THEME)


def build_deck_banner(
    llama_url: str,
    mode: str,
    web_mode: str,
    tools_on: bool,
    rag_on: bool,
    temp_label: str = "AUTO",
) -> Panel:
    """Build a compact 4-line cyberspace status banner."""
    node = llama_url.removeprefix("http://").removeprefix("https://").removesuffix("/v1")
    tools_lbl = "[deck.ok]ON[/deck.ok]" if tools_on else "[deck.warn]OFF[/deck.warn]"
    rag_lbl = "[deck.ok]ACTIVE[/deck.ok]" if rag_on else "[deck.meta]STANDBY[/deck.meta]"
    body = (
        f"[deck.meta]NODE:[/deck.meta] [deck.ok]{node}[/deck.ok]   "
        f"[deck.meta]ROUTE:[/deck.meta] [deck.accent]{mode.upper()}[/deck.accent]   "
        f"[deck.meta]WEB:[/deck.meta] [deck.accent]{web_mode.upper()}[/deck.accent]   "
        f"[deck.meta]TOOLS:[/deck.meta] {tools_lbl}\n"
        f"[deck.meta]RAG:[/deck.meta] {rag_lbl}   "
        f"[deck.meta]TEMP:[/deck.meta] [deck.accent]{temp_label}[/deck.accent]   "
        f"[deck.meta]COMMANDS:[/deck.meta] [deck.accent]/help[/deck.accent]  •  "
        f"[deck.accent]/chats[/deck.accent]"
    )
    return Panel(
        body,
        title="[bold bright_cyan]WINTERMUTE // NEURAL DECK v1.0[/bold bright_cyan]",
        border_style="bright_cyan",
        box=box.ROUNDED,
        padding=(0, 1),
    )


def format_prompt_tokens(session_title: str | None) -> list[tuple[str, str]]:
    """Return prompt_toolkit formatted tokens for 'deck://wintermute> '."""
    if session_title:
        short = session_title[:24] + ("…" if len(session_title) > 24 else "")
        return [
            ("class:deck", "\ndeck://wintermute"),
            ("class:sess", f" [{short}]"),
            ("class:arrow", "> "),
        ]
    return [
        ("class:deck", "\ndeck://wintermute"),
        ("class:arrow", "> "),
    ]


def format_prompt_plain(session_title: str | None) -> str:
    """Return Rich-markup prompt string for fallback console.input."""
    if session_title:
        short = session_title[:24] + ("…" if len(session_title) > 24 else "")
        return f"\n[bold bright_cyan]deck://wintermute[/bold bright_cyan] [bright_green][{short}][/bright_green][bright_cyan]>[/bright_cyan] "
    return "\n[bold bright_cyan]deck://wintermute>[/bold bright_cyan] "


def format_telemetry(
    mode: str,
    reason: str,
    temp: float,
    stats: StreamStats | None,
) -> str:
    """Format compact single-line telemetry after a completed turn."""
    if stats is None:
        return f"[CORE: {mode} ({reason}) | TEMP: {temp}]"
    ttft = f"{stats.ttft_ms:.0f}ms" if stats.ttft_ms is not None else "n/a"
    elapsed_s = stats.total_ms / 1000.0
    return (
        f"[CORE: {mode} ({reason}) | TEMP: {temp} | "
        f"{elapsed_s:.2f}s | TTFT {ttft} | "
        f"{stats.completion_tokens} tok | {stats.tokens_per_second:.1f} tok/s]"
    )

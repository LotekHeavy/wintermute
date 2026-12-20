"""Subtle Cyberspace / Matrix terminal theme ('Wintermute Deck') for Rich & prompt_toolkit."""

from __future__ import annotations

from collections.abc import Iterable

from prompt_toolkit.completion import CompleteEvent, Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.styles import Style
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.theme import Theme

from wintermute.client import StreamStats

SLASH_COMMANDS: tuple[tuple[str, str], ...] = (
    ("/help", "Show command reference"),
    ("/think", "Lock reasoning mode to THINK"),
    ("/fast", "Lock reasoning mode to FAST"),
    ("/auto", "Set reasoning mode to AUTO"),
    ("/temp", "Override temperature (0.0-2.0 or auto)"),
    ("/show-think", "Toggle displaying model reasoning"),
    ("/tools", "Toggle autonomous tool-calling"),
    ("/rag", "Toggle local Hybrid RAG injection"),
    ("/memory", "Chat-Memory verwalten (on/off/list/add/pin/delete/prune/clear)"),
    ("/web", "Set Web Search mode (auto|on|off)"),
    ("/web-login", "Open browser to log into a site"),
    ("/save-rag", "Save URL(s) or Web hits to RAG"),
    ("/ingest-url", "Download files/archives from URL & index"),
    ("/rag-list", "List indexed RAG docs (optional [tag])"),
    ("/rag-tags", "List all RAG tags with document counts"),
    ("/rag-tag", "Add manual tags to RAG docs (<id...> +<tag...>)"),
    ("/rag-delete", "Delete entries from local RAG"),
    ("/rag-refresh", "Re-fetch stored web URLs (SHA-256 diff)"),
    ("/rag-retag", "Re-apply auto-tagging rules to existing RAG docs"),
    ("/rss-add", "Save an RSS/Atom feed (<name> <url>)"),
    ("/rss-list", "List saved RSS/Atom feeds"),
    ("/rss-delete", "Delete a saved RSS feed (<name|nr>)"),
    ("/rss", "Fetch latest items from saved RSS feeds"),
    ("/rss-sync", "Sync saved RSS feeds into local RAG"),
    ("/rss-prune", "Delete synced RSS items older than N days"),
    ("/skills", "List available skills & active status"),
    ("/skill", "Run one-shot or toggle skill (<name> <prompt> | on|off|show|reload)"),
    ("/file", "Attach local file to next prompt"),
    ("/copy", "Copy last reply or code block"),
    ("/stats", "Show system & RAG telemetry"),
    ("/mcp", "List external MCP server tools"),
    ("/mcp-call", "Call an external MCP tool"),
    ("/new", "Auto-save & start a new chat"),
    ("/chats", "List saved chats with date & time"),
    ("/list", "Alias for /chats"),
    ("/load", "Auto-save & load a saved chat"),
    ("/save", "Save current chat now"),
    ("/delete", "Delete one or more saved chats"),
    ("/clear", "Clear current chat without saving"),
    ("/bg", "Run 1 background agent task"),
    ("/bg-ingest", "Run 1 background CPU web/archive ingest"),
    ("/jobs", "Show background job status"),
    ("/job-open", "Attach to running job or load finished job chat"),
    ("/job-cancel", "Cancel active background job"),
    ("/exit", "Auto-save & exit chat"),
)

SUB_COMPLETIONS: dict[str, tuple[str, ...]] = {
    "/web": ("auto", "on", "off"),
    "/temp": ("auto", "0.15", "0.35", "0.7", "1.0"),
    "/copy": ("code",),
    "/save-rag": ("--browser", "--depth 1", "--max-pages 15"),
    "/ingest-url": ("--ext .tar.gz", "--ext .pdf", "--max-files 15"),
    "/bg-ingest": ("--ext .tar.gz", "--ext .pdf", "--max-files 15"),
    "/delete": ("all",),
    "/rag-delete": ("all", "--tag"),
    "/rag-refresh": ("--browser", "all"),
    "/skill": ("on", "off", "show", "reload"),
    "/memory": ("on", "off", "list", "add", "pin", "unpin", "delete", "prune", "clear"),
}


class SlashCommandCompleter(Completer):
    """Live autocomplete for '/' commands and common arguments."""

    def get_completions(
        self, document: Document, complete_event: CompleteEvent
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/"):
            return

        if " " not in text:
            prefix = text.lower()
            for cmd, desc in SLASH_COMMANDS:
                if cmd.startswith(prefix):
                    yield Completion(
                        cmd,
                        start_position=-len(text),
                        display=cmd,
                        display_meta=desc,
                    )
            return

        cmd_part, rest = text.split(" ", 1)
        sub_opts = SUB_COMPLETIONS.get(cmd_part.lower())
        if not sub_opts:
            return
        last_word = rest.rsplit(" ", 1)[-1].lower()
        for opt in sub_opts:
            if opt.lower().startswith(last_word):
                yield Completion(
                    opt,
                    start_position=-len(last_word),
                    display=opt,
                )


def build_slash_completer() -> Completer:
    """Return a prompt_toolkit Completer for Wintermute slash commands."""
    return SlashCommandCompleter()


def get_prompt_style() -> Style:
    """Return dark cyberspace styling for prompt_toolkit input & completion menu."""
    return Style.from_dict(
        {
            "deck": "ansibrightcyan bold",
            "sess": "ansigreen",
            "arrow": "ansibrightcyan",
            "completion-menu": "bg:#0b1218 #d0d7de",
            "completion-menu.completion": "bg:#0b1218 #d0d7de",
            "completion-menu.completion.current": "bg:#123842 ansibrightcyan bold",
            "completion-menu.meta.completion": "bg:#0b1218 #7d8590",
            "completion-menu.meta.completion.current": "bg:#123842 #a5f3fc",
        }
    )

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
    memory_on: bool = True,
) -> Panel:
    """Build a compact 4-line cyberspace status banner."""
    node = llama_url.removeprefix("http://").removeprefix("https://").removesuffix("/v1")
    tools_lbl = "[deck.ok]ON[/deck.ok]" if tools_on else "[deck.warn]OFF[/deck.warn]"
    rag_lbl = "[deck.ok]ACTIVE[/deck.ok]" if rag_on else "[deck.meta]STANDBY[/deck.meta]"
    mem_lbl = "[deck.ok]ON[/deck.ok]" if memory_on else "[deck.meta]OFF[/deck.meta]"
    body = (
        f"[deck.meta]NODE:[/deck.meta] [deck.ok]{node}[/deck.ok]   "
        f"[deck.meta]ROUTE:[/deck.meta] [deck.accent]{mode.upper()}[/deck.accent]   "
        f"[deck.meta]WEB:[/deck.meta] [deck.accent]{web_mode.upper()}[/deck.accent]   "
        f"[deck.meta]TOOLS:[/deck.meta] {tools_lbl}\n"
        f"[deck.meta]RAG:[/deck.meta] {rag_lbl}   "
        f"[deck.meta]MEM:[/deck.meta] {mem_lbl}   "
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

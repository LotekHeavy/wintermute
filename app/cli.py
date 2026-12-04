"""Wintermute Typer + Rich CLI client."""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from wintermute.client import LLMServerUnavailableError, StreamStats
from wintermute.config import resolve_safe_path
from wintermute.core import WintermuteCore
from wintermute.router import ForceMode

app = typer.Typer(
    name="wintermute",
    help="Wintermute — Local AI Coding, Reasoning, RAG & MCP Assistant",
    no_args_is_help=True,
)
console = Console()


def _format_stats(mode: str, reason: str, stats: StreamStats | None) -> str:
    if stats is None:
        return f"[{mode} | {reason}]"
    ttft = f"{stats.ttft_ms:.0f} ms" if stats.ttft_ms is not None else "n/a"
    return (
        f"[mode={mode} ({reason}) | TTFT={ttft} | "
        f"{stats.completion_tokens} tok | {stats.tokens_per_second:.1f} tok/s]"
    )


async def _run_streaming_turn(
    core: WintermuteCore,
    messages: list[dict[str, str]],
    force_mode: ForceMode,
    use_rag: bool,
    use_web: bool,
) -> tuple[str, StreamStats | None]:
    prepared, stream = await core.stream_chat(
        messages=messages,
        force_mode=force_mode,
        use_rag=use_rag,
        use_web=use_web,
    )
    console.print(
        f"[dim]Route: {prepared.decision.mode} ({prepared.decision.reason}), "
        f"temp={prepared.decision.temperature}[/dim]"
    )
    if prepared.rag_chunks:
        console.print(f"[dim]RAG hits: {len(prepared.rag_chunks)} chunks[/dim]")
    if prepared.web_results:
        console.print(f"[dim]Web hits: {len(prepared.web_results)} results[/dim]")

    collected: list[str] = []
    final_stats: StreamStats | None = None
    try:
        with Live(Markdown(""), console=console, refresh_per_second=12) as live:
            async for chunk in stream:
                if chunk.content:
                    collected.append(chunk.content)
                    live.update(Markdown("".join(collected)))
                if chunk.stats is not None:
                    final_stats = chunk.stats
    except (asyncio.CancelledError, KeyboardInterrupt):
        console.print("\n[yellow]Stream cancelled by user (Ctrl+C).[/yellow]")
        return "".join(collected), final_stats

    console.print(
        f"[dim]{_format_stats(prepared.decision.mode, prepared.decision.reason, final_stats)}[/dim]"
    )
    return "".join(collected), final_stats


async def _chat_loop(core: WintermuteCore) -> None:
    history: list[dict[str, str]] = []
    force_mode: ForceMode = "auto"
    use_rag = False
    use_web = False

    console.print(
        Panel(
            "Wintermute Interactive Chat\n"
            "Commands: /think, /fast, /auto, /rag, /web, /save-rag <url>, /mcp, /clear, /save [path], /exit",
            title="Wintermute",
            border_style="cyan",
        )
    )

    while True:
        try:
            prompt = console.input("\n[bold cyan]You>[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Bye.[/dim]")
            break

        if not prompt:
            continue

        if prompt.startswith("/"):
            parts = prompt.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit"):
                break
            if cmd == "/think":
                force_mode = "think"
                console.print("[green]Mode locked to THINK.[/green]")
                continue
            if cmd == "/fast":
                force_mode = "fast"
                console.print("[green]Mode locked to FAST.[/green]")
                continue
            if cmd == "/auto":
                force_mode = "auto"
                console.print("[green]Mode set to AUTO (0-ms heuristic).[/green]")
                continue
            if cmd == "/rag":
                use_rag = not use_rag
                console.print(f"[green]Local RAG: {'ON' if use_rag else 'OFF'}[/green]")
                continue
            if cmd == "/web":
                use_web = not use_web
                console.print(f"[green]Web Search: {'ON' if use_web else 'OFF'}[/green]")
                continue
            if cmd == "/clear":
                history.clear()
                console.print("[yellow]Conversation history cleared.[/yellow]")
                continue
            if cmd == "/save":
                target = arg or f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                out_path = resolve_safe_path(core.settings.data_dir, target)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
                console.print(f"[green]Saved chat to {out_path}[/green]")
                continue
            if cmd == "/save-rag":
                if not arg:
                    console.print("[red]Usage: /save-rag <url>[/red]")
                    continue
                try:
                    res = await core.store_web(arg)
                    console.print(
                        f"[green]Stored '{res.title}' ({res.chunks_added} chunks, "
                        f"dedup={res.deduplicated}) -> {res.archive_path}[/green]"
                    )
                except Exception as exc:
                    console.print(f"[red]Failed to store URL: {exc}[/red]")
                continue
            if cmd == "/mcp":
                tools, errors = await core.mcp_manager.list_all_tools()
                table = Table(title="External MCP Tools")
                table.add_column("Server", style="cyan")
                table.add_column("Tool", style="green")
                table.add_column("Description")
                for t in tools:
                    table.add_row(t.server_name, t.name, t.description[:80])
                console.print(table)
                for srv, err in errors.items():
                    console.print(f"[yellow]MCP server '{srv}' error: {err}[/yellow]")
                continue
            console.print(f"[red]Unknown command: {cmd}[/red]")
            continue

        history.append({"role": "user", "content": prompt})
        try:
            reply, _ = await _run_streaming_turn(
                core=core,
                messages=history,
                force_mode=force_mode,
                use_rag=use_rag,
                use_web=use_web,
            )
            if reply:
                history.append({"role": "assistant", "content": reply})
        except LLMServerUnavailableError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            history.pop()


@app.command()
def chat() -> None:
    """Start interactive Wintermute chat session."""
    core = WintermuteCore()
    try:
        asyncio.run(_chat_loop(core))
    except KeyboardInterrupt:
        console.print("\n[dim]Exited.[/dim]")


@app.command()
def ask(
    prompt: Annotated[str, typer.Argument(help="Prompt text")],
    file: Annotated[
        Optional[list[Path]],
        typer.Option("--file", "-f", help="Attach local file content (repeatable)"),
    ] = None,
    think: Annotated[bool, typer.Option("--think", help="Force Think mode")] = False,
    fast: Annotated[bool, typer.Option("--fast", help="Force Fast mode")] = False,
    rag: Annotated[bool, typer.Option("--rag", help="Inject local Hybrid RAG context")] = False,
    web: Annotated[bool, typer.Option("--web", help="Inject public Web Search context")] = False,
    save_rag: Annotated[
        Optional[str], typer.Option("--save-rag", help="Store a URL into local RAG before answering")
    ] = None,
) -> None:
    """Run a one-shot prompt (supports --file and PowerShell stdin piping)."""
    core = WintermuteCore()
    force_mode: ForceMode = "think" if think else ("fast" if fast else "auto")

    parts: list[str] = []
    if not sys.stdin.isatty():
        stdin_data = sys.stdin.read().strip()
        if stdin_data:
            parts.append(f"[Stdin]\n```\n{stdin_data}\n```")

    if file:
        for fpath in file:
            resolved = fpath.resolve()
            if not resolved.exists() or not resolved.is_file():
                console.print(f"[red]File not found: {fpath}[/red]")
                raise typer.Exit(code=1)
            text = resolved.read_text(encoding="utf-8", errors="replace")
            parts.append(f"[File: {resolved.name}]\n```\n{text}\n```")

    parts.append(prompt)
    full_prompt = "\n\n".join(parts)

    async def _run() -> None:
        if save_rag:
            res = await core.store_web(save_rag)
            console.print(
                f"[dim]Stored web page '{res.title}' ({res.chunks_added} chunks)[/dim]"
            )
        await _run_streaming_turn(
            core=core,
            messages=[{"role": "user", "content": full_prompt}],
            force_mode=force_mode,
            use_rag=rag,
            use_web=web,
        )

    try:
        asyncio.run(_run())
    except LLMServerUnavailableError as exc:
        console.print(f"[bold red]{exc}[/bold red]")
        raise typer.Exit(code=1) from exc
    except KeyboardInterrupt:
        console.print("\n[yellow]Cancelled.[/yellow]")


@app.command()
def ingest(
    gpu_embed: Annotated[
        bool,
        typer.Option(
            "--gpu-embed",
            help="Stop llama-server, compute embeddings on RTX 5070 in isolated subprocess, then restart llama-server",
        ),
    ] = False,
    docs_dir: Annotated[
        Optional[Path],
        typer.Option("--docs-dir", help="Override documents directory inside D:\\Wintermute"),
    ] = None,
) -> None:
    """Index PDF, DOCX, HTML, and XML files into local sqlite-vec + FTS5 RAG."""
    core = WintermuteCore()
    console.print(
        f"[cyan]Starting RAG ingestion (mode={'GPU' if gpu_embed else 'CPU'})...[/cyan]"
    )
    report = core.ingest_docs(use_gpu=gpu_embed, docs_dir=docs_dir)
    table = Table(title="RAG Ingestion Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Mode", report.mode.upper())
    table.add_row("New Indexed", str(report.indexed))
    table.add_row("Updated", str(report.updated))
    table.add_row("Skipped (unchanged)", str(report.skipped))
    table.add_row("Deleted", str(report.deleted))
    table.add_row("Chunks Added", str(report.chunks_added))
    table.add_row("Duration (s)", str(report.duration_seconds))
    console.print(table)
    for err in report.errors:
        console.print(f"[yellow]Warning: {err}[/yellow]")


@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query for local Hybrid RAG")],
    top_k: Annotated[int, typer.Option("--top-k", "-k")] = 5,
) -> None:
    """Search local Hybrid RAG (sqlite-vec + FTS5)."""
    core = WintermuteCore()
    hits = core.query_rag(query=query, top_k=top_k)
    if not hits:
        console.print("[yellow]No matching chunks found.[/yellow]")
        return
    table = Table(title=f"Hybrid RAG Results for: {query}")
    table.add_column("#", style="cyan", width=3)
    table.add_column("Score", style="green", width=8)
    table.add_column("Source", style="magenta")
    table.add_column("Excerpt")
    for idx, ch in enumerate(hits, start=1):
        origin = ch.url or Path(ch.source_path).name
        excerpt = ch.content.replace("\n", " ")[:180]
        table.add_row(str(idx), f"{ch.score:.4f}", origin, excerpt)
    console.print(table)


@app.command()
def status() -> None:
    """Check health of llama-server.exe, local RAG database, and external MCP servers."""
    core = WintermuteCore()
    data = asyncio.run(core.health_status())

    table = Table(title="Wintermute System Status")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="bold")
    table.add_column("Details")

    llm = data["llm"]
    table.add_row(
        "llama-server.exe",
        "[green]OK[/green]" if llm["ok"] else "[red]DOWN[/red]",
        str(llm["detail"]),
    )

    rag = data["rag"]
    table.add_row(
        "Local RAG (sqlite-vec)",
        "[green]READY[/green]" if rag["exists"] else "[yellow]EMPTY[/yellow]",
        f"files={rag['documents']}, web={rag['web_documents']}, chunks={rag['chunks']}",
    )

    for name, info in data["mcp"].items():
        table.add_row(
            f"MCP: {name}",
            "[green]OK[/green]" if info["ok"] else "[red]UNREACHABLE[/red]",
            f"tools={info.get('tool_count', 0)} ({info['url']})"
            if info["ok"]
            else str(info.get("error", "")),
        )
    console.print(table)


if __name__ == "__main__":
    app()

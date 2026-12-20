"""Wintermute Typer + Rich CLI client."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Annotated, Optional

import typer
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from wintermute.client import LLMServerUnavailableError, StreamStats
from wintermute.core import PreparedTurn, ToolEvent, WintermuteCore
from wintermute.jobs import BackgroundJob, BackgroundJobManager
from wintermute.location import UserLocation
from wintermute.rag.db import get_db_stats
from wintermute.router import ForceMode, WebMode
from wintermute.sessions import SessionSummary, format_display_datetime
from wintermute.tools.browser_fetch import open_login_browser
from wintermute.tools.local_tools import get_system_metrics
from wintermute.tools.web_search import WebSearchResult
from wintermute.ui_theme import (
    build_deck_banner,
    build_slash_completer,
    create_console,
    format_prompt_plain,
    format_prompt_tokens,
    format_telemetry,
    get_prompt_style,
)

app = typer.Typer(
    name="wintermute",
    help="Wintermute — Local AI Coding, Reasoning, RAG & MCP Assistant",
    no_args_is_help=True,
)
console = create_console()

_CODE_BLOCK_RE = re.compile(r"```(?:[\w.+-]+)?\n(.*?)```", re.DOTALL)


def _format_stats(mode: str, reason: str, stats: StreamStats | None) -> str:
    if stats is None:
        return f"[{mode} | {reason}]"
    ttft = f"{stats.ttft_ms:.0f} ms" if stats.ttft_ms is not None else "n/a"
    elapsed_s = stats.total_ms / 1000.0
    return (
        f"[mode={mode} ({reason}) | time={elapsed_s:.2f}s | TTFT={ttft} | "
        f"{stats.completion_tokens} tok | {stats.tokens_per_second:.1f} tok/s]"
    )


def _copy_to_clipboard(text: str) -> None:
    subprocess.run(
        ["clip"],
        input=text.encode("utf-16-le"),
        check=True,
    )


def _extract_last_code_block(text: str) -> str:
    matches = _CODE_BLOCK_RE.findall(text)
    if not matches:
        return ""
    return matches[-1].strip()


def _estimate_history_tokens(history: list[dict[str, str]]) -> int:
    total_chars = sum(len(m.get("content", "")) for m in history)
    return max(0, total_chars // 4)


def _query_nvidia_vram() -> str:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return "unavailable"


def _create_prompt_session(history_path: Path):
    if not sys.stdin.isatty():
        return None
    try:
        from prompt_toolkit import PromptSession
        from prompt_toolkit.history import FileHistory

        history_path.parent.mkdir(parents=True, exist_ok=True)
        return PromptSession(
            history=FileHistory(str(history_path)),
            style=get_prompt_style(),
            completer=build_slash_completer(),
            complete_while_typing=True,
        )
    except Exception:
        return None


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _render_stats_table(
    core: WintermuteCore,
    history: list[dict[str, str]],
    force_mode: ForceMode,
    temp_override: float | None,
    tools_enabled: bool,
    show_think: bool,
    use_rag: bool,
    web_mode: WebMode,
    active_job: BackgroundJob | None,
    use_memory: bool = True,
) -> Table:
    est_tokens = _estimate_history_tokens(history)
    slot_ctx = max(1, core.settings.llama_ctx_size // max(1, core.settings.llama_parallel))
    ctx_pct = (est_tokens / slot_ctx) * 100.0
    temp_label = str(temp_override) if temp_override is not None else "auto"

    metrics = get_system_metrics(core.settings.wintermute_root)
    ram = metrics.get("ram") or {}
    gpu = metrics.get("gpu") or {}
    disk = metrics.get("disk") or {}
    rag_stats = get_db_stats(core.settings.rag_db_path)
    mem_stats = core.memory_stats("local")

    gguf_files = sorted(core.settings.models_dir.glob("*.gguf")) if core.settings.models_dir.exists() else []
    model_str = (
        ", ".join(f"{f.name} ({f.stat().st_size / (1024**3):.2f} GiB)" for f in gguf_files)
        if gguf_files
        else "none"
    )
    rag_db_mb = rag_stats.get("size_bytes", 0) / (1024 * 1024)
    rag_cache_mb = _dir_size_bytes(core.settings.rag_cache_dir) / (1024 * 1024)
    chat_count = len(core.sessions.list_sessions())

    table = Table(
        title="WINTERMUTE // SYSTEM TELEMETRY",
        box=box.SIMPLE_HEAD,
        border_style="dim cyan",
    )
    table.add_column("Subsystem", style="bright_cyan", width=18)
    table.add_column("Telemetry")

    table.add_row(
        "Context & Modes",
        f"{len(history)} msgs (~{est_tokens} / {slot_ctx} tok, {ctx_pct:.1f}%) | "
        f"route={force_mode}, temp={temp_label}, tools={'ON' if tools_enabled else 'OFF'}, "
        f"think-view={'ON' if show_think else 'OFF'}, rag={'ON' if use_rag else 'OFF'}, "
        f"mem={'ON' if use_memory else 'OFF'}, web={web_mode}",
    )
    if gpu and "vram_used_mib" in gpu:
        vram_pct = (gpu["vram_used_mib"] / max(1, gpu["vram_total_mib"])) * 100.0
        pwr = (
            f" | {gpu['power_draw_w']}W / {gpu['power_limit_w']}W"
            if "power_draw_w" in gpu
            else ""
        )
        table.add_row(
            "GPU",
            f"{gpu['name']} | Load {gpu['utilization_percent']}% | Temp {gpu['temp_c']}°C | "
            f"VRAM {gpu['vram_used_mib']} / {gpu['vram_total_mib']} MiB ({vram_pct:.1f}%){pwr}",
        )
    else:
        table.add_row("GPU", str(gpu.get("error", "unavailable")))

    cpu_load_str = (
        f"{metrics['cpu_load_percent']}%"
        if metrics.get("cpu_load_percent") is not None
        else "n/a"
    )
    ram_str = (
        f"{ram['used_gb']} / {ram['total_gb']} GB ({ram['load_percent']}%)"
        if "used_gb" in ram
        else str(ram.get("error", "n/a"))
    )
    table.add_row(
        "CPU & RAM",
        f"CPU Load {cpu_load_str} ({metrics.get('cpu_threads', 0)} threads) | RAM {ram_str}",
    )
    table.add_row(
        "Storage",
        f"{disk.get('path', 'D:')}: {disk.get('free_gb', 0)} GB free / {disk.get('total_gb', 0)} GB "
        f"({disk.get('used_percent', 0)}% used)",
    )
    table.add_row("LLM Model", model_str)
    table.add_row(
        "RAG & Memory",
        f"DB {rag_db_mb:.2f} MB (files={rag_stats.get('documents', 0)}, web={rag_stats.get('web_documents', 0)}, "
        f"rss={rag_stats.get('rss_documents', 0)}, chunks={rag_stats.get('chunks', 0)}) | "
        f"Memory {mem_stats.get('total', 0)} (pinned={mem_stats.get('pinned', 0)}) | "
        f"Embed Cache {rag_cache_mb:.1f} MB | Saved Chats {chat_count}",
    )
    all_skills = core.skills.list_skills()
    active_skills = [sk for sk, is_on in all_skills if is_on]
    if active_skills:
        skill_tok = sum(sk.est_tokens for sk in active_skills)
        skill_names = ", ".join(sk.name for sk in active_skills)
        table.add_row("Skills", f"ON: {skill_names} (~{skill_tok} tok)")
    else:
        table.add_row("Skills", f"none active ({len(all_skills)} available)")
    if active_job is not None:
        table.add_row(
            "Background Job",
            f"[{active_job.id}] {active_job.kind} ({active_job.status}) :: {active_job.progress}",
        )
    return table


def _print_help() -> None:
    table = Table(title="Wintermute Chat Commands")
    table.add_column("Command", style="cyan")
    table.add_column("Description")
    table.add_row("/think | /fast | /auto", "Set reasoning mode (default: auto)")
    table.add_row("/temp <0.0-2.0 | auto>", "Override sampling temperature or reset to auto")
    table.add_row("/show-think", "Toggle displaying model reasoning before answers")
    table.add_row("/tools", "Toggle autonomous tool-calling (default: ON)")
    table.add_row("/rag", "Toggle local Hybrid RAG injection")
    table.add_row("/memory [on|off|list|add|pin|unpin|delete|prune|clear]", "Manage automatic chat memory (default: ON)")
    table.add_row("/web [on|off|auto]", "Set or cycle Web Search mode (default: auto)")
    table.add_row("/location [place|clear]", "Show, set, or clear session location override")
    table.add_row("/web-login <url>", "Open local browser to sign into a site (saves session)")
    table.add_row("/save-rag [-b] [--depth 1] <url|1>", "Save URL(s) or crawl depth 1 into RAG (-b=browser)")
    table.add_row("/ingest-url [--ext .tar.gz] <url>", "Download files/archives from URL, extract & index into RAG")
    table.add_row("/rag-list [tag]", "List indexed files & web pages in local RAG (max 40, optional tag)")
    table.add_row("/rag-tags", "List all RAG tags with document counts")
    table.add_row("/rag-tag <id...> +<tag...>", "Add manual tags to existing RAG entries")
    table.add_row("/rag-delete <id... | --tag <t> | all>", "Delete entries from local RAG")
    table.add_row("/rag-refresh [-b] [id... | all]", "Manually re-fetch stored web URLs (SHA-256 diff)")
    table.add_row("/rag-retag", "Re-apply auto-tagging rules to existing RAG entries")
    table.add_row("/rss-add <name> <url>", "Save an RSS/Atom feed for news & updates")
    table.add_row("/rss-list", "List all saved RSS/Atom feeds")
    table.add_row("/rss-delete <name | nr>", "Remove a saved RSS/Atom feed")
    table.add_row("/rss [name] [limit]", "Fetch latest items from saved RSS feeds")
    table.add_row("/rss-sync [name] [limit]", "Sync saved RSS feeds into local RAG (CPU, deduplicated)")
    table.add_row("/rss-prune <days>", "Delete synced RSS entries older than N days (0=all)")
    table.add_row("/skills", "List available Markdown skills and active status")
    table.add_row("/model [name | nr]", "List GGUF models or switch active model (restarts llama-server)")
    table.add_row("/skill <name> <prompt>", "Apply a skill one-shot for a single prompt")
    table.add_row("/skill on|off <name|all>", "Persistently enable or disable a skill")
    table.add_row("/skill show|reload [name]", "Inspect a skill or reload skill files")
    table.add_row("/file <path>", "Attach a local file to your next prompt")
    table.add_row("/copy [code]", "Copy last reply (or last code block) to clipboard")
    table.add_row("/stats", "Show context token estimate and RTX 5070 VRAM usage")
    table.add_row("/mcp", "List available tools from external MCP servers")
    table.add_row("/mcp-call <srv> <tool> [json]", "Call an external MCP tool and add result to context")
    table.add_row("/new", "Auto-save current chat and start a fresh conversation")
    table.add_row("/bg <prompt>", "Run 1 background agent task (auto-saves to /chats)")
    table.add_row("/bg-ingest [--ext .tar.gz] <url>", "Run 1 background CPU web-resource/archive ingest")
    table.add_row("/jobs", "Show status of background job (max 1 active)")
    table.add_row("/job-open [id]", "Attach live to active job or load finished job into chat")
    table.add_row("/job-cancel", "Cancel the currently running background job")
    table.add_row("/chats | /list", "List saved chats with date/time, title, and message count")
    table.add_row("/load <nr | id>", "Auto-save current chat and load a saved chat")
    table.add_row("/save [title]", "Save current chat now (optional custom title)")
    table.add_row("/delete <nr... | all>", "Delete one or more saved chats")
    table.add_row("/clear", "Clear current conversation without saving")
    table.add_row("/help", "Show this command reference")
    table.add_row("/exit", "Auto-save current chat and exit")
    console.print(table)


async def _run_streaming_turn(
    core: WintermuteCore,
    messages: list[dict[str, str]],
    force_mode: ForceMode,
    use_rag: bool,
    use_web: bool = False,
    web_mode: WebMode | None = None,
    temperature: float | None = None,
    show_think: bool = False,
    extra_skills: list[str] | None = None,
    use_memory: bool | None = None,
    user_location: UserLocation | None = None,
) -> tuple[str, StreamStats | None, PreparedTurn]:
    prepared, stream = await core.stream_chat(
        messages=messages,
        force_mode=force_mode,
        use_rag=use_rag,
        use_web=use_web,
        web_mode=web_mode,
        temperature=temperature,
        extra_skills=extra_skills,
        use_memory=use_memory,
        user_location=user_location,
    )
    eff_temp = temperature if temperature is not None else prepared.decision.temperature
    console.print(
        f"[dim]Route: {prepared.decision.mode} ({prepared.decision.reason}), "
        f"temp={eff_temp}[/dim]"
    )
    if prepared.rag_chunks:
        console.print(f"[dim]RAG hits: {len(prepared.rag_chunks)} chunks[/dim]")
    if prepared.web_results:
        console.print(f"[dim]Web hits: {len(prepared.web_results)} results[/dim]")

    collected: list[str] = []
    reasoning_collected: list[str] = []
    final_stats: StreamStats | None = None
    try:
        with Live(
            Markdown(""),
            console=console,
            refresh_per_second=12,
            vertical_overflow="visible",
        ) as live:
            async for chunk in stream:
                if chunk.reasoning:
                    reasoning_collected.append(chunk.reasoning)
                if chunk.content:
                    collected.append(chunk.content)
                    live.update(Markdown("".join(collected)))
                if chunk.stats is not None:
                    final_stats = chunk.stats
    except (asyncio.CancelledError, KeyboardInterrupt):
        console.print("\n[yellow]Stream cancelled by user (Ctrl+C).[/yellow]")
        return "".join(collected), final_stats, prepared

    if show_think and reasoning_collected:
        console.print(
            Panel(
                "".join(reasoning_collected).strip(),
                title="Thinking",
                border_style="dim",
            )
        )

    console.print(
        f"[dim]{_format_stats(prepared.decision.mode, prepared.decision.reason, final_stats)}[/dim]"
    )
    if prepared.rag_chunks:
        console.print("[dim]RAG Sources:[/dim]")
        for idx, ch in enumerate(prepared.rag_chunks, start=1):
            origin = ch.url or ch.source_path
            title = ch.title or Path(ch.source_path).name
            console.print(f"[dim]  [{idx}] {title} — {origin}[/dim]")
    if prepared.web_results:
        console.print("[dim]Web Sources:[/dim]")
        for idx, res in enumerate(prepared.web_results, start=1):
            console.print(f"[dim]  [{idx}] {res.title} — {res.url}[/dim]")
    return "".join(collected), final_stats, prepared


async def _chat_loop(core: WintermuteCore) -> None:
    history: list[dict[str, str]] = []
    force_mode: ForceMode = "auto"
    use_rag = False
    use_memory = core.settings.yaml_config.memory.enabled
    web_mode: WebMode = "auto"
    tools_enabled = core.settings.yaml_config.agent.enable_tools
    show_think = False
    temp_override: float | None = None
    session_location: UserLocation | None = None
    last_web_results: list[WebSearchResult] = []
    last_reply = ""
    pending_files: list[str] = []
    current_session_id: str | None = None
    current_session_title: str | None = None
    last_listed_sessions: list[SessionSummary] = []
    job_manager = BackgroundJobManager(core)

    def _on_job_done(job: BackgroundJob) -> None:
        if job.status == "done":
            console.print(
                f"\n[deck.ok]✓ BG JOB COMPLETE [{job.id}] ::[/deck.ok] {job.result_summary}"
            )
        elif job.status == "failed":
            console.print(
                f"\n[deck.err]✗ BG JOB FAILED [{job.id}] ::[/deck.err] {job.error}"
            )
        elif job.status == "cancelled":
            console.print(f"\n[deck.warn]◈ BG JOB CANCELLED [{job.id}][/deck.warn]")

    session = _create_prompt_session(core.settings.logs_dir / "cli_history.txt")

    async def _autosave_current(custom_title: str | None = None) -> None:
        nonlocal current_session_id, current_session_title
        if not history:
            return
        saved = await core.save_chat_session(
            messages=history,
            session_id=current_session_id,
            title=custom_title,
        )
        current_session_id = saved.id
        current_session_title = saved.title
        console.print(
            f"[deck.ok]✓ ARCHIVED ::[/deck.ok] '{saved.title}' "
            f"[deck.meta]({format_display_datetime(saved.updated_at)}, id={saved.id})[/deck.meta]"
        )

    def _resolve_session_id(token: str) -> str | None:
        sessions = last_listed_sessions or core.sessions.list_sessions()
        if token.isdigit():
            idx = int(token) - 1
            if 0 <= idx < len(sessions):
                return sessions[idx].id
            return None
        return token

    console.print(
        build_deck_banner(
            llama_url=core.settings.llama_base_url,
            mode=force_mode,
            web_mode=web_mode,
            tools_on=tools_enabled,
            rag_on=use_rag,
            memory_on=use_memory,
        )
    )

    while True:
        try:
            if session is not None:
                prompt = (
                    await session.prompt_async(format_prompt_tokens(current_session_title))
                ).strip()
            else:
                prompt = console.input(format_prompt_plain(current_session_title)).strip()
        except (EOFError, KeyboardInterrupt):
            job_manager.cancel_running()
            await _autosave_current()
            console.print("\n[deck.meta]// DECK DISCONNECTED.[/deck.meta]")
            break

        if not prompt:
            continue

        one_shot_skills: list[str] = []
        if prompt.startswith("/"):
            parts = prompt.split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1].strip() if len(parts) > 1 else ""

            if cmd in ("/exit", "/quit"):
                job_manager.cancel_running()
                await _autosave_current()
                break
            if cmd == "/help":
                _print_help()
                continue
            if cmd == "/bg":
                if not arg:
                    console.print("[red]Usage: /bg <prompt>[/red]")
                    continue
                try:
                    job = job_manager.start_agent_job(
                        prompt=arg,
                        force_mode=force_mode,
                        use_rag=use_rag,
                        web_mode=web_mode,
                        temperature=temp_override,
                        enable_tools=tools_enabled,
                        on_done=_on_job_done,
                    )
                    console.print(
                        f"[deck.accent]◈ BG AGENT STARTED [{job.id}] ::[/deck.accent] "
                        f"result will auto-save to /chats"
                    )
                except RuntimeError as exc:
                    console.print(f"[deck.warn]{exc}[/deck.warn]")
                continue
            if cmd == "/bg-ingest":
                if not arg:
                    console.print(
                        "[red]Usage: /bg-ingest [--ext .tar.gz] [--max-files N] <url>[/red]"
                    )
                    continue
                tokens = arg.split()
                exts: list[str] = []
                max_files: int | None = None
                target_url = ""
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok == "--ext" and i + 1 < len(tokens):
                        exts.append(tokens[i + 1])
                        i += 1
                    elif tok.startswith("--ext="):
                        exts.append(tok.split("=", 1)[1])
                    elif tok == "--max-files" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        max_files = max(1, int(tokens[i + 1]))
                        i += 1
                    elif tok.startswith("--max-files=") and tok.split("=", 1)[1].isdigit():
                        max_files = max(1, int(tok.split("=", 1)[1]))
                    elif not target_url:
                        target_url = tok
                    i += 1
                if not target_url:
                    console.print(
                        "[red]Usage: /bg-ingest [--ext .tar.gz] [--max-files N] <url>[/red]"
                    )
                    continue
                try:
                    job = job_manager.start_ingest_job(
                        url=target_url,
                        extensions=exts or None,
                        max_files=max_files,
                        on_done=_on_job_done,
                    )
                    console.print(
                        f"[deck.accent]◈ BG INGEST STARTED [{job.id}] ::[/deck.accent] "
                        f"running on CPU ({target_url})"
                    )
                except RuntimeError as exc:
                    console.print(f"[deck.warn]{exc}[/deck.warn]")
                continue
            if cmd == "/jobs":
                jobs = job_manager.list_jobs()
                if not jobs:
                    console.print("[deck.meta]No background jobs in this session.[/deck.meta]")
                    continue
                table = Table(title="Background Jobs (max 1 active)")
                table.add_column("ID", style="cyan", width=9)
                table.add_column("Typ", width=7)
                table.add_column("Status", width=10)
                table.add_column("Progress / Result")
                table.add_column("Target", style="dim")
                for j in jobs[:10]:
                    detail = j.result_summary or j.error or j.progress
                    table.add_row(j.id, j.kind, j.status, detail[:60], j.description[:40])
                console.print(table)
                continue
            if cmd == "/job-open":
                job = job_manager.get_job(arg or None)
                if job is None:
                    console.print("[deck.meta]No matching background job found.[/deck.meta]")
                    continue
                if job.status == "running":
                    try:
                        with Live(
                            Text(f"◈ BG JOB [{job.id}] :: {job.progress} (Ctrl+C to detach)", style="bright_cyan"),
                            console=console,
                            refresh_per_second=8,
                            vertical_overflow="visible",
                        ) as live:
                            await job_manager.wait_for_active(
                                on_progress=lambda p: live.update(
                                    Text(f"◈ BG JOB [{job.id}] :: {p} (Ctrl+C to detach)", style="bright_cyan")
                                )
                            )
                    except (asyncio.CancelledError, KeyboardInterrupt):
                        console.print(f"\n[deck.meta]Detached from job [{job.id}] (still running in background).[/deck.meta]")
                        continue

                if job.status == "done" and job.saved_session_id:
                    if history and current_session_id != job.saved_session_id:
                        await _autosave_current()
                    loaded = core.sessions.load_session(job.saved_session_id)
                    history.clear()
                    history.extend(loaded.messages)
                    pending_files.clear()
                    current_session_id = loaded.id
                    current_session_title = loaded.title
                    console.print(
                        f"[deck.ok]✓ LOADED BG SESSION ::[/deck.ok] '{loaded.title}' "
                        f"({format_display_datetime(loaded.updated_at)})"
                    )
                    for msg in loaded.messages:
                        if msg.get("role") == "assistant":
                            reply_txt = str(msg.get("content", ""))
                            last_reply = reply_txt
                            console.print(Markdown(reply_txt))
                    console.print(Rule(style="deck.rule"))
                elif job.status == "done":
                    console.print(f"[deck.ok]✓ BG JOB [{job.id}] ::[/deck.ok] {job.result_summary}")
                elif job.status == "failed":
                    console.print(f"[deck.err]✗ BG JOB [{job.id}] FAILED ::[/deck.err] {job.error}")
                else:
                    console.print(f"[deck.warn]◈ BG JOB [{job.id}] ::[/deck.warn] {job.status}")
                continue
            if cmd == "/job-cancel":
                if job_manager.cancel_running():
                    console.print("[deck.warn]◈ Cancellation requested for active background job.[/deck.warn]")
                else:
                    console.print("[deck.meta]No active background job running.[/deck.meta]")
                continue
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
            if cmd == "/show-think":
                show_think = not show_think
                console.print(
                    f"[green]Show thinking: {'ON' if show_think else 'OFF'}[/green]"
                )
                continue
            if cmd == "/tools":
                tools_enabled = not tools_enabled
                console.print(
                    f"[green]Autonomous tools: {'ON' if tools_enabled else 'OFF'}[/green]"
                )
                continue
            if cmd == "/temp":
                if not arg:
                    cur = f"{temp_override}" if temp_override is not None else "auto (0.15 fast / 0.35 think)"
                    console.print(f"[cyan]Current temperature:[/cyan] {cur}")
                    continue
                if arg.lower() == "auto":
                    temp_override = None
                    console.print("[green]Temperature reset to AUTO (0.15 fast / 0.35 think).[/green]")
                    continue
                try:
                    val = float(arg.replace(",", "."))
                except ValueError:
                    console.print("[red]Usage: /temp <0.0-2.0 | auto>[/red]")
                    continue
                if not (0.0 <= val <= 2.0):
                    console.print("[red]Temperature must be between 0.0 and 2.0.[/red]")
                    continue
                temp_override = val
                console.print(f"[green]Temperature set to {temp_override}.[/green]")
                continue
            if cmd == "/rag":
                use_rag = not use_rag
                console.print(f"[green]Local RAG: {'ON' if use_rag else 'OFF'}[/green]")
                continue
            if cmd == "/memory":
                sub_parts = arg.split(maxsplit=1) if arg else []
                sub = sub_parts[0].lower() if sub_parts else ""
                rest = sub_parts[1].strip() if len(sub_parts) > 1 else ""
                if not sub:
                    use_memory = not use_memory
                    console.print(f"[green]Chat Memory: {'ON' if use_memory else 'OFF'}[/green]")
                elif sub == "on":
                    use_memory = True
                    console.print("[green]Chat Memory: ON[/green]")
                elif sub == "off":
                    use_memory = False
                    console.print("[yellow]Chat Memory: OFF[/yellow]")
                elif sub == "list":
                    items = core.list_memories(owner="local", limit=50, query=rest or None)
                    if not items:
                        console.print("[yellow]No memories stored.[/yellow]")
                    else:
                        tbl = Table(title=f"Chat Memory ({len(items)})")
                        tbl.add_column("ID", style="cyan", width=5)
                        tbl.add_column("Cat", width=11)
                        tbl.add_column("Imp", width=4)
                        tbl.add_column("Pin", width=4)
                        tbl.add_column("Content")
                        for m in items:
                            tbl.add_row(
                                str(m.id),
                                m.category,
                                str(m.importance),
                                "✓" if m.pinned else "",
                                m.content,
                            )
                        console.print(tbl)
                elif sub == "add":
                    if not rest:
                        console.print("[red]Usage: /memory add <fact>[/red]")
                    else:
                        item, dedup = core.add_memory(owner="local", content=rest, pinned=True)
                        status_lbl = "refreshed" if dedup else "saved"
                        console.print(f"[green]Memory #{item.id} {status_lbl}:[/green] {item.content}")
                elif sub in ("pin", "unpin"):
                    if not rest.isdigit():
                        console.print(f"[red]Usage: /memory {sub} <id>[/red]")
                    else:
                        try:
                            item = core.update_memory(owner="local", memory_id=int(rest), pinned=(sub == "pin"))
                            console.print(f"[green]Memory #{item.id} {'pinned' if item.pinned else 'unpinned'}.[/green]")
                        except FileNotFoundError:
                            console.print(f"[red]Memory #{rest} not found.[/red]")
                elif sub == "delete":
                    if not rest.isdigit():
                        console.print("[red]Usage: /memory delete <id>[/red]")
                    elif core.delete_memory(owner="local", memory_id=int(rest)):
                        console.print(f"[green]Deleted memory #{rest}.[/green]")
                    else:
                        console.print(f"[red]Memory #{rest} not found.[/red]")
                elif sub == "prune":
                    rep = core.prune_memories(owner="local")
                    console.print(
                        f"[green]Pruned:[/green] ttl={rep.ttl_deleted}, cap={rep.cap_deleted}, remaining={rep.remaining}"
                    )
                elif sub == "clear":
                    inc_pinned = rest.lower() == "all"
                    cnt = core.clear_memories(owner="local", include_pinned=inc_pinned)
                    console.print(f"[yellow]Cleared {cnt} memory entries.[/yellow]")
                else:
                    console.print(
                        "[red]Usage: /memory [on|off|list [query]|add <text>|pin <id>|unpin <id>|delete <id>|prune|clear [all]][/red]"
                    )
                continue
            if cmd == "/web":
                arg_l = arg.lower()
                if arg_l in ("on", "off", "auto"):
                    web_mode = arg_l  # type: ignore[assignment]
                else:
                    cycle: dict[WebMode, WebMode] = {"off": "auto", "auto": "on", "on": "off"}
                    web_mode = cycle[web_mode]
                console.print(f"[green]Web Search mode: {web_mode.upper()}[/green]")
                continue
            if cmd == "/location":
                if not arg:
                    if session_location is None:
                        console.print("[dim]Location: Fallback (Systemprompt)[/dim]")
                    else:
                        console.print(f"[green]Location: {session_location.display_name()} (manual)[/green]")
                elif arg.lower() in ("clear", "off", "reset"):
                    session_location = None
                    console.print("[yellow]Location override cleared (using Systemprompt fallback).[/yellow]")
                else:
                    session_location = UserLocation(source="manual", label=arg)
                    console.print(f"[green]Location set to: {session_location.display_name()}[/green]")
                continue
            if cmd == "/clear":
                history.clear()
                pending_files.clear()
                console.print("[yellow]Conversation history cleared.[/yellow]")
                continue
            if cmd == "/copy":
                if not last_reply:
                    console.print("[yellow]No reply to copy yet.[/yellow]")
                    continue
                target_text = (
                    _extract_last_code_block(last_reply)
                    if arg.lower() == "code"
                    else last_reply
                )
                if not target_text:
                    console.print("[yellow]No fenced code block found in last reply.[/yellow]")
                    continue
                _copy_to_clipboard(target_text)
                console.print(
                    f"[green]Copied {'code block' if arg.lower() == 'code' else 'last reply'} ({len(target_text)} chars) to clipboard.[/green]"
                )
                continue
            if cmd == "/file":
                if not arg:
                    console.print("[red]Usage: /file <path>[/red]")
                    continue
                fpath = Path(arg.strip().strip('"').strip("'")).expanduser().resolve()
                if not fpath.is_file():
                    console.print(f"[red]File not found: {fpath}[/red]")
                    continue
                content = fpath.read_text(encoding="utf-8", errors="replace")
                pending_files.append(f"[File: {fpath.name}]\n```\n{content}\n```")
                console.print(
                    f"[green]Attached '{fpath.name}' ({len(content)} chars) to your next prompt.[/green]"
                )
                continue
            if cmd == "/stats":
                console.print(
                    _render_stats_table(
                        core=core,
                        history=history,
                        force_mode=force_mode,
                        temp_override=temp_override,
                        tools_enabled=tools_enabled,
                        show_think=show_think,
                        use_rag=use_rag,
                        web_mode=web_mode,
                        active_job=job_manager.get_active_job(),
                        use_memory=use_memory,
                    )
                )
                continue
            if cmd == "/save":
                if not history:
                    console.print("[yellow]Current chat is empty, nothing to save.[/yellow]")
                    continue
                await _autosave_current(custom_title=arg or None)
                continue
            if cmd == "/new":
                await _autosave_current()
                history.clear()
                pending_files.clear()
                last_reply = ""
                current_session_id = None
                current_session_title = None
                console.print("[cyan]Started a new chat session.[/cyan]")
                continue
            if cmd in ("/chats", "/list"):
                last_listed_sessions = core.sessions.list_sessions()
                if not last_listed_sessions:
                    console.print("[yellow]No saved chats found.[/yellow]")
                    continue
                table = Table(title="Saved Chats")
                table.add_column("#", style="cyan", width=3)
                table.add_column("Datum & Uhrzeit", style="green", width=16)
                table.add_column("Titel")
                table.add_column("Msgs", justify="right", width=5)
                table.add_column("ID", style="dim")
                for idx, s in enumerate(last_listed_sessions, start=1):
                    marker = " *" if s.id == current_session_id else ""
                    table.add_row(
                        str(idx),
                        format_display_datetime(s.updated_at or s.created_at),
                        f"{s.title}{marker}",
                        str(s.message_count),
                        s.id,
                    )
                console.print(table)
                continue
            if cmd == "/load":
                if not arg:
                    console.print("[red]Usage: /load <nr | id>[/red]")
                    continue
                sid = _resolve_session_id(arg.split()[0])
                if not sid:
                    console.print(f"[red]Invalid chat index or ID: {arg}[/red]")
                    continue
                if history and sid != current_session_id:
                    await _autosave_current()
                try:
                    loaded = core.sessions.load_session(sid)
                except (FileNotFoundError, ValueError) as exc:
                    console.print(f"[red]{exc}[/red]")
                    continue
                history.clear()
                history.extend(loaded.messages)
                pending_files.clear()
                current_session_id = loaded.id
                current_session_title = loaded.title
                last_reply = next(
                    (
                        str(m.get("content", ""))
                        for m in reversed(history)
                        if m.get("role") == "assistant"
                    ),
                    "",
                )
                console.print(
                    f"[green]Loaded chat:[/green] '{loaded.title}' "
                    f"({format_display_datetime(loaded.updated_at)}, {len(history)} msgs)"
                )
                for msg in history[-4:]:
                    role = msg.get("role", "")
                    preview = str(msg.get("content", "")).replace("\n", " ")[:120]
                    console.print(f"[dim]  [{role}] {preview}[/dim]")
                continue
            if cmd == "/delete":
                if not arg:
                    console.print("[red]Usage: /delete <nr | id ... | all>[/red]")
                    continue
                sessions = last_listed_sessions or core.sessions.list_sessions()
                if not sessions:
                    console.print("[yellow]No saved chats to delete.[/yellow]")
                    continue
                if arg.lower() == "all":
                    target_ids = [s.id for s in sessions]
                else:
                    target_ids = []
                    for tok in arg.split():
                        sid = _resolve_session_id(tok)
                        if sid and sid not in target_ids:
                            target_ids.append(sid)
                        elif not sid:
                            console.print(f"[yellow]Ignored invalid index: {tok}[/yellow]")
                if not target_ids:
                    continue
                if len(target_ids) > 1 or arg.lower() == "all":
                    confirm = console.input(
                        f"[yellow]Delete {len(target_ids)} saved chat(s)? [y/N]: [/yellow]"
                    ).strip().lower()
                    if confirm not in ("y", "yes", "j", "ja"):
                        console.print("[dim]Cancelled.[/dim]")
                        continue
                deleted = core.sessions.delete_sessions(target_ids)
                if current_session_id in deleted:
                    current_session_id = None
                    current_session_title = None
                last_listed_sessions = core.sessions.list_sessions()
                console.print(f"[green]Deleted {len(deleted)} chat(s).[/green]")
                continue
            if cmd == "/web-login":
                if not arg:
                    console.print("[red]Usage: /web-login <url>[/red]")
                    continue
                console.print(
                    "[cyan]Opening Chromium with persistent profile. "
                    "Log in on the site and close the browser window when done...[/cyan]"
                )
                try:
                    await asyncio.to_thread(
                        open_login_browser,
                        arg,
                        core.settings.browser_profile_dir,
                        core.settings.playwright_browsers_dir,
                    )
                    console.print("[green]Browser closed; login session saved locally.[/green]")
                except Exception as exc:
                    console.print(f"[red]Browser login failed: {exc}[/red]")
                continue
            if cmd == "/save-rag":
                if not arg:
                    console.print(
                        "[red]Usage: /save-rag [--browser|-b] [--depth 0|1] [--max-pages N] <url | 1 2 ...>[/red]"
                    )
                    continue
                tokens = arg.split()
                use_browser = False
                depth = 0
                max_pages = 15
                filtered_tokens: list[str] = []
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok in ("--browser", "-b"):
                        use_browser = True
                    elif tok == "--depth" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        depth = int(tokens[i + 1])
                        i += 1
                    elif tok.startswith("--depth=") and tok.split("=", 1)[1].isdigit():
                        depth = int(tok.split("=", 1)[1])
                    elif tok == "--max-pages" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        max_pages = max(1, int(tokens[i + 1]))
                        i += 1
                    elif tok.startswith("--max-pages=") and tok.split("=", 1)[1].isdigit():
                        max_pages = max(1, int(tok.split("=", 1)[1]))
                    else:
                        filtered_tokens.append(tok)
                    i += 1
                if not filtered_tokens:
                    console.print(
                        "[red]Usage: /save-rag [--browser|-b] [--depth 0|1] [--max-pages N] <url | 1 2 ...>[/red]"
                    )
                    continue
                urls_to_save: list[str] = []
                for tok in filtered_tokens:
                    if tok.isdigit():
                        idx = int(tok) - 1
                        if 0 <= idx < len(last_web_results):
                            urls_to_save.append(last_web_results[idx].url)
                        else:
                            console.print(
                                f"[yellow]Web source index {tok} out of range (last hits: {len(last_web_results)}).[/yellow]"
                            )
                    else:
                        urls_to_save.append(tok)
                for url in urls_to_save:
                    try:
                        if depth >= 1:
                            results, errs = await core.store_web_crawl(
                                url,
                                depth=depth,
                                max_pages=max_pages,
                                use_browser=use_browser,
                            )
                            total_chunks = sum(r.chunks_added for r in results)
                            console.print(
                                f"[green]Crawled {len(results)} page(s) (+{total_chunks} chunks)[/green]"
                            )
                            for r in results:
                                console.print(
                                    f"[dim]  - {r.title} ({r.chunks_added} chunks, dedup={r.deduplicated}) — {r.url}[/dim]"
                                )
                            for err in errs:
                                console.print(f"[yellow]  Warning: {err}[/yellow]")
                        else:
                            res = await core.store_web(url, use_browser=use_browser)
                            console.print(
                                f"[green]Stored '{res.title}' ({res.chunks_added} chunks, "
                                f"dedup={res.deduplicated}) -> {res.archive_path}[/green]"
                            )
                    except Exception as exc:
                        console.print(f"[red]Failed to store {url}: {exc}[/red]")
                continue
            if cmd == "/rag-list":
                tag_filter = arg.strip() or None
                docs = core.list_rag_documents(tag=tag_filter)
                if not docs:
                    msg = (
                        f"No RAG documents found with tag '{tag_filter}'."
                        if tag_filter
                        else "Local RAG database is empty."
                    )
                    console.print(f"[yellow]{msg}[/yellow]")
                    continue
                _print_rag_docs_table(docs, tag_filter=tag_filter)
                continue
            if cmd == "/rag-tags":
                tags = core.list_rag_tags()
                if not tags:
                    console.print("[yellow]No RAG tags found.[/yellow]")
                    continue
                table = Table(title="Local RAG Tags")
                table.add_column("Tag", style="cyan")
                table.add_column("Docs", justify="right", style="green", width=7)
                for item in tags:
                    table.add_row(str(item["tag"]), str(item["count"]))
                console.print(table)
                continue
            if cmd == "/rag-tag":
                tokens = arg.split() if arg else []
                doc_ids = [int(t) for t in tokens if t.isdigit()]
                manual_tags = [t.lstrip("+") for t in tokens if not t.isdigit() and t.lstrip("+")]
                if not doc_ids or not manual_tags:
                    console.print("[red]Usage: /rag-tag <id ...> +<tag ...>[/red]")
                    continue
                updated = core.add_rag_tags(doc_ids, manual_tags)
                if not updated:
                    console.print("[yellow]No matching RAG document IDs found.[/yellow]")
                else:
                    for item in updated:
                        console.print(f"[green]ID {item['id']}:[/green] {item['tags']}")
                continue
            if cmd == "/rag-delete":
                if not arg:
                    console.print("[red]Usage: /rag-delete <id ... | --tag <tag> | all>[/red]")
                    continue
                tokens = arg.split()
                if len(tokens) >= 2 and tokens[0] == "--tag":
                    target_tag = tokens[1]
                    matching = core.list_rag_documents(tag=target_tag)
                    if not matching:
                        console.print(f"[yellow]No RAG entries found with tag '{target_tag}'.[/yellow]")
                        continue
                    if len(matching) > 1:
                        confirm = console.input(
                            f"[yellow]Delete {len(matching)} RAG entries with tag '{target_tag}'? [y/N]: [/yellow]"
                        ).strip().lower()
                        if confirm not in ("y", "yes", "j", "ja"):
                            console.print("[dim]Cancelled.[/dim]")
                            continue
                    deleted = core.delete_rag_by_tag(target_tag)
                    console.print(f"[green]Deleted {len(deleted)} RAG entry/entries for tag '{target_tag}'.[/green]")
                    continue
                docs = core.list_rag_documents()
                if not docs:
                    console.print("[yellow]Local RAG database is empty.[/yellow]")
                    continue
                if arg.lower() == "all":
                    target_ids = [int(d["id"]) for d in docs]
                else:
                    target_ids = [int(t) for t in tokens if t.isdigit()]
                if not target_ids:
                    console.print("[red]No valid numeric RAG IDs provided.[/red]")
                    continue
                if len(target_ids) > 1 or arg.lower() == "all":
                    confirm = console.input(
                        f"[yellow]Delete {len(target_ids)} RAG entry/entries? [y/N]: [/yellow]"
                    ).strip().lower()
                    if confirm not in ("y", "yes", "j", "ja"):
                        console.print("[dim]Cancelled.[/dim]")
                        continue
                deleted = core.delete_rag_documents(target_ids)
                console.print(f"[green]Deleted {len(deleted)} RAG entry/entries (IDs: {deleted}).[/green]")
                continue
            if cmd == "/rag-retag":
                res = core.retag_rag_documents()
                console.print(
                    f"[green]Retagged RAG:[/green] total={res['total']}, updated={res['updated']}, tagged={res['tagged']}"
                )
                continue
            if cmd == "/rag-refresh":
                tokens = arg.split() if arg else []
                use_browser = False
                target_ids: list[int] = []
                for tok in tokens:
                    if tok in ("--browser", "-b"):
                        use_browser = True
                    elif tok.isdigit():
                        target_ids.append(int(tok))
                console.print("[cyan]Refreshing stored web URLs...[/cyan]")
                summary = await core.refresh_web_rag(
                    doc_ids=target_ids or None, use_browser=use_browser
                )
                console.print(
                    f"[green]Refresh complete:[/green] updated={summary['updated']}, "
                    f"unchanged={summary['unchanged']}"
                )
                for err in summary.get("errors", []):
                    console.print(f"[yellow]  Warning: {err}[/yellow]")
                continue
            if cmd == "/rss-add":
                parts_rss = arg.split()
                if len(parts_rss) < 2:
                    console.print("[red]Usage: /rss-add <name> <url>[/red]")
                    continue
                try:
                    entry = core.rss.add_feed(parts_rss[0], parts_rss[1])
                    console.print(
                        f"[deck.ok]✓ RSS ADDED ::[/deck.ok] {entry['name']} -> {entry['url']}"
                    )
                except Exception as exc:
                    console.print(f"[red]Failed to add RSS feed: {exc}[/red]")
                continue
            if cmd == "/rss-list":
                feeds = core.rss.list_feeds()
                if not feeds:
                    console.print("[yellow]No RSS feeds saved. Use /rss-add <name> <url>.[/yellow]")
                    continue
                table = Table(title="Saved RSS / Atom Feeds")
                table.add_column("#", style="cyan", width=3)
                table.add_column("Name", style="green")
                table.add_column("URL", style="dim")
                for idx, f in enumerate(feeds, start=1):
                    table.add_row(str(idx), f["name"], f["url"])
                console.print(table)
                continue
            if cmd == "/rss-delete":
                if not arg:
                    console.print("[red]Usage: /rss-delete <name | nr>[/red]")
                    continue
                if core.rss.delete_feed(arg):
                    console.print(f"[deck.ok]✓ RSS DELETED ::[/deck.ok] {arg}")
                else:
                    console.print(f"[yellow]No saved feed matching '{arg}'.[/yellow]")
                continue
            if cmd == "/rss":
                tokens = arg.split() if arg else []
                feed_filter: str | None = None
                limit = 25
                for tok in tokens:
                    if tok.isdigit():
                        limit = max(1, min(50, int(tok)))
                    elif feed_filter is None:
                        feed_filter = tok
                console.print("[deck.accent]◈ NET UPLINK :: fetching RSS feeds...[/deck.accent]")
                res = await core.rss.fetch_saved(feed_name=feed_filter, limit=limit)
                if not res.get("ok"):
                    console.print(f"[yellow]{res.get('error', 'Failed to fetch RSS')}[/yellow]")
                    continue
                for feed in res.get("feeds", []):
                    table = Table(title=f"RSS :: {feed['name']}")
                    table.add_column("#", style="cyan", width=3)
                    table.add_column("Title")
                    table.add_column("Published", style="dim", width=22)
                    table.add_column("Link", style="dim")
                    for idx, item in enumerate(feed.get("items", []), start=1):
                        table.add_row(
                            str(idx),
                            str(item.get("title", ""))[:65],
                            str(item.get("published", ""))[:22],
                            str(item.get("link", ""))[:60],
                        )
                    console.print(table)
                for err in res.get("errors", []):
                    console.print(f"[yellow]  Warning: {err}[/yellow]")
                continue
            if cmd == "/rss-sync":
                tokens = arg.split() if arg else []
                feed_filter: str | None = None
                limit = 30
                for tok in tokens:
                    if tok.isdigit():
                        limit = max(1, min(100, int(tok)))
                    elif feed_filter is None:
                        feed_filter = tok
                console.print("[deck.accent]◈ RSS -> RAG :: syncing feeds on CPU...[/deck.accent]")
                rep = await core.sync_rss_to_rag(feed_name=feed_filter, limit_per_feed=limit)
                console.print(
                    f"[green]RSS Sync complete:[/green] feeds={rep.feeds_checked}, "
                    f"added={rep.items_added}, skipped={rep.items_skipped}, chunks={rep.chunks_added}"
                )
                for err in rep.errors:
                    console.print(f"[yellow]  Warning: {err}[/yellow]")
                continue
            if cmd == "/rss-prune":
                if not arg or not arg.strip().lstrip("-").isdigit():
                    console.print("[red]Usage: /rss-prune <days> (use 0 to remove all RSS entries)[/red]")
                    continue
                days = int(arg.strip())
                deleted = core.prune_rss_rag(days)
                console.print(f"[green]Pruned {len(deleted)} RSS entry/entries from RAG.[/green]")
                continue
            if cmd == "/ingest-url":
                if not arg:
                    console.print(
                        "[red]Usage: /ingest-url [--ext .tar.gz] [--max-files N] <url>[/red]"
                    )
                    continue
                tokens = arg.split()
                exts: list[str] = []
                max_files: int | None = None
                target_url = ""
                i = 0
                while i < len(tokens):
                    tok = tokens[i]
                    if tok == "--ext" and i + 1 < len(tokens):
                        exts.append(tokens[i + 1])
                        i += 1
                    elif tok.startswith("--ext="):
                        exts.append(tok.split("=", 1)[1])
                    elif tok == "--max-files" and i + 1 < len(tokens) and tokens[i + 1].isdigit():
                        max_files = max(1, int(tokens[i + 1]))
                        i += 1
                    elif tok.startswith("--max-files=") and tok.split("=", 1)[1].isdigit():
                        max_files = max(1, int(tok.split("=", 1)[1]))
                    elif not target_url:
                        target_url = tok
                    i += 1
                if not target_url:
                    console.print(
                        "[red]Usage: /ingest-url [--ext .tar.gz] [--max-files N] <url>[/red]"
                    )
                    continue
                try:
                    with Live(
                        Text(f"◈ INGEST :: {target_url}", style="bright_cyan"),
                        console=console,
                        refresh_per_second=10,
                        vertical_overflow="visible",
                    ) as live:
                        def _on_prog(msg: str) -> None:
                            live.update(Text(f"◈ {msg}", style="bright_cyan"))

                        rep = await core.ingest_web_resources(
                            url=target_url,
                            extensions=exts or None,
                            max_files=max_files,
                            on_progress=_on_prog,
                        )
                        live.update(Text("◈ INGEST COMPLETE", style="bright_green"))
                    console.print(
                        f"[deck.ok]✓ INGESTED ::[/deck.ok] downloaded={rep.downloaded}, extracted={rep.extracted_files}, "
                        f"indexed={rep.indexed}, updated={rep.updated}, skipped={rep.skipped}, "
                        f"chunks={rep.chunks_added} -> {rep.target_dir}"
                    )
                    for err in rep.errors[:10]:
                        console.print(f"[yellow]  Warning: {err}[/yellow]")
                except Exception as exc:
                    console.print(f"[red]Ingest failed: {exc}[/red]")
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
            if cmd == "/mcp-call":
                try:
                    call_parts = shlex.split(arg)
                except ValueError as exc:
                    console.print(f"[red]Invalid arguments: {exc}[/red]")
                    continue
                if len(call_parts) < 2:
                    console.print("[red]Usage: /mcp-call <server> <tool> [json_args][/red]")
                    continue
                srv_name, tool_name = call_parts[0], call_parts[1]
                tool_args: dict = {}
                if len(call_parts) > 2:
                    try:
                        tool_args = json.loads(" ".join(call_parts[2:]))
                    except json.JSONDecodeError as exc:
                        console.print(f"[red]Invalid JSON arguments: {exc}[/red]")
                        continue
                res = await core.mcp_manager.call_tool(srv_name, tool_name, tool_args)
                if not res.get("ok"):
                    console.print(f"[red]MCP call failed: {res.get('error', 'unknown error')}[/red]")
                    continue
                output_text = str(res.get("output", ""))
                console.print(Panel(output_text[:2000], title=f"MCP: {srv_name}.{tool_name}", border_style="green"))
                history.append(
                    {
                        "role": "system",
                        "content": f"[External MCP Result: {srv_name}.{tool_name}]\n{output_text}",
                    }
                )
                console.print("[dim]Added MCP result to conversation context.[/dim]")
                continue
            if cmd == "/model":
                models_list = core.list_models()
                if not arg:
                    if not models_list:
                        console.print(
                            f"[yellow]No .gguf models found in {core.settings.models_dir}[/yellow]"
                        )
                        continue
                    table = Table(title="Wintermute GGUF Models")
                    table.add_column("#", justify="right", width=4)
                    table.add_column("Model", style="cyan")
                    table.add_column("Size", justify="right", width=10)
                    table.add_column("Default", width=8)
                    table.add_column("Active", width=8)
                    for idx_m, m in enumerate(models_list, start=1):
                        table.add_row(
                            str(idx_m),
                            m.name,
                            f"{m.size_gib:.2f} GiB",
                            "[dim]yes[/dim]" if m.is_default else "",
                            "[green]ACTIVE[/green]" if m.is_active else "",
                        )
                    console.print(table)
                    continue

                target_id = arg.strip()
                if target_id.isdigit():
                    idx_num = int(target_id)
                    if idx_num < 1 or idx_num > len(models_list):
                        console.print(f"[red]Invalid model number: {idx_num}[/red]")
                        continue
                    target_id = models_list[idx_num - 1].id

                console.print(
                    f"[yellow]Restarting llama-server.exe with {target_id}...[/yellow]"
                )
                try:
                    switched = await core.switch_model(target_id)
                    console.print(
                        f"[green]Active model switched to: {switched.name} ({switched.size_gib:.2f} GiB)[/green]"
                    )
                except Exception as exc:
                    console.print(f"[red]Model switch failed: {exc}[/red]")
                continue
            if cmd == "/skills":
                skills_list = core.skills.list_skills()
                if not skills_list:
                    console.print("[yellow]No skills found.[/yellow]")
                    continue
                table = Table(title="Wintermute Skills")
                table.add_column("Name", style="cyan")
                table.add_column("Status", width=6)
                table.add_column("Typ", style="dim", width=8)
                table.add_column("~Tok", justify="right", width=6)
                table.add_column("Beschreibung")
                for sk, is_on in skills_list:
                    status_str = "[green]ON[/green]" if is_on else "[dim]OFF[/dim]"
                    table.add_row(
                        sk.name,
                        status_str,
                        sk.source,
                        str(sk.est_tokens),
                        sk.description[:70],
                    )
                console.print(table)
                continue
            if cmd == "/skill":
                if not arg:
                    console.print(
                        "[red]Usage: /skill <name> <prompt> | on <name> | off <name|all> | show <name> | reload[/red]"
                    )
                    continue
                sub_parts = arg.split(maxsplit=1)
                sub = sub_parts[0].lower()
                rest = sub_parts[1].strip() if len(sub_parts) > 1 else ""
                if sub == "reload":
                    count = core.skills.reload()
                    console.print(f"[green]Reloaded {count} skill(s).[/green]")
                    continue
                if sub == "on":
                    if not rest:
                        console.print("[red]Usage: /skill on <name>[/red]")
                        continue
                    try:
                        sk = core.skills.enable(rest)
                        console.print(
                            f"[green]Skill '{sk.name}' enabled (~{sk.est_tokens} tok).[/green]"
                        )
                    except KeyError:
                        console.print(f"[red]Unknown skill: {rest} (check /skills)[/red]")
                    continue
                if sub == "off":
                    if not rest:
                        console.print("[red]Usage: /skill off <name | all>[/red]")
                        continue
                    if rest.lower() == "all":
                        disabled_n = core.skills.disable_all()
                        console.print(f"[green]Disabled {disabled_n} active skill(s).[/green]")
                    elif core.skills.disable(rest):
                        console.print(f"[green]Skill '{rest}' disabled.[/green]")
                    else:
                        console.print(f"[yellow]Skill '{rest}' was not active.[/yellow]")
                    continue
                if sub == "show":
                    if not rest:
                        console.print("[red]Usage: /skill show <name>[/red]")
                        continue
                    sk = core.skills.get_skill(rest)
                    if sk is None:
                        console.print(f"[red]Unknown skill: {rest} (check /skills)[/red]")
                        continue
                    console.print(
                        Panel(
                            sk.content,
                            title=f"Skill: {sk.name} ({sk.source}, ~{sk.est_tokens} tok)",
                            border_style="cyan",
                        )
                    )
                    continue
                # One-shot mode: /skill <name> <prompt>
                sk = core.skills.get_skill(sub)
                if sk is None:
                    console.print(
                        f"[red]Unknown skill '{sub}'. Use /skills to list available skills.[/red]"
                    )
                    continue
                if not rest:
                    console.print(
                        f"[red]Usage: /skill {sk.name} <prompt> (or /skill on {sk.name})[/red]"
                    )
                    continue
                one_shot_skills = [sk.name]
                prompt = rest
                console.print(
                    f"[dim]◈ SKILL ONE-SHOT :: {sk.name} (~{sk.est_tokens} tok)[/dim]"
                )
            else:
                console.print(f"[red]Unknown command: {cmd} (type /help)[/red]")
                continue

        if pending_files:
            full_prompt = "\n\n".join([*pending_files, prompt])
            pending_files.clear()
        else:
            full_prompt = prompt

        history.append({"role": "user", "content": full_prompt})
        history, was_compacted = await core.compact_history_if_needed(history)
        if was_compacted:
            console.print(
                "[deck.meta]◈ CONTEXT FOLDED :: older turns compressed to preserve VRAM slot[/deck.meta]"
            )

        try:
            if tools_enabled:
                status_text = "NEURAL CORE :: initializing..."
                streamed_content: list[str] = []
                streamed_reasoning: list[str] = []
                tool_log: list[str] = []

                with Live(
                    Text(f"◈ {status_text}", style="bright_cyan"),
                    console=console,
                    refresh_per_second=12,
                    vertical_overflow="visible",
                ) as live:
                    def _render_live() -> Group:
                        parts: list = [Text(f"◈ {status_text}", style="bright_cyan")]
                        for tline in tool_log:
                            parts.append(Text(tline, style="dim"))
                        if show_think and streamed_reasoning:
                            parts.append(
                                Panel(
                                    "".join(streamed_reasoning).strip(),
                                    title="DEEP REASONING",
                                    border_style="dim cyan",
                                )
                            )
                        if streamed_content:
                            parts.append(Markdown("".join(streamed_content)))
                        return Group(*parts)

                    def _on_status(msg: str) -> None:
                        nonlocal status_text
                        status_text = msg
                        live.update(_render_live())

                    def _on_content(delta: str) -> None:
                        streamed_content.append(delta)
                        live.update(_render_live())

                    def _on_reasoning(delta: str) -> None:
                        streamed_reasoning.append(delta)
                        if show_think:
                            live.update(_render_live())

                    def _on_tool_live(evt: ToolEvent) -> None:
                        args_str = json.dumps(evt.arguments, ensure_ascii=False)
                        tool_log.append(f"  ↳ EXEC :: {evt.name}({args_str[:120]})")
                        live.update(_render_live())

                    try:
                        res = await core.run_agent_turn(
                            messages=history,
                            force_mode=force_mode,
                            use_rag=use_rag,
                            web_mode=web_mode,
                            temperature=temp_override,
                            enable_tools=True,
                            on_tool_event=_on_tool_live,
                            on_status=_on_status,
                            on_content_delta=_on_content,
                            on_reasoning_delta=_on_reasoning,
                            extra_skills=one_shot_skills or None,
                            use_memory=use_memory,
                            session_id=current_session_id,
                            user_location=session_location,
                        )
                    except (asyncio.CancelledError, KeyboardInterrupt):
                        console.print("\n[yellow]Stream cancelled by user (Ctrl+C).[/yellow]")
                        partial = "".join(streamed_content)
                        if partial:
                            last_reply = partial
                            history.append({"role": "assistant", "content": partial})
                        else:
                            history.pop()
                        continue

                    status_text = "LINK IDLE // COMPLETE"
                    live.update(_render_live())

                eff_temp = (
                    temp_override
                    if temp_override is not None
                    else res.prepared.decision.temperature
                )
                console.print(
                    f"[deck.meta]{format_telemetry(res.prepared.decision.mode, res.prepared.decision.reason, eff_temp, res.stats)}[/deck.meta]"
                )
                if res.prepared.rag_chunks:
                    console.print("[deck.meta]RAG Sources:[/deck.meta]")
                    for idx, ch in enumerate(res.prepared.rag_chunks, start=1):
                        origin = ch.url or ch.source_path
                        title = ch.title or Path(ch.source_path).name
                        console.print(f"[deck.meta]  [{idx}] {title} — {origin}[/deck.meta]")
                if res.web_results:
                    last_web_results = res.web_results
                    console.print("[deck.meta]Web Sources:[/deck.meta]")
                    for idx, w in enumerate(res.web_results, start=1):
                        console.print(f"[deck.meta]  [{idx}] {w.title} — {w.url}[/deck.meta]")
                console.print(Rule(style="deck.rule"))
                if res.content:
                    last_reply = res.content
                    history.append({"role": "assistant", "content": res.content})
            else:
                reply, _, prepared = await _run_streaming_turn(
                    core=core,
                    messages=history,
                    force_mode=force_mode,
                    use_rag=use_rag,
                    web_mode=web_mode,
                    temperature=temp_override,
                    show_think=show_think,
                    extra_skills=one_shot_skills or None,
                    use_memory=use_memory,
                    user_location=session_location,
                )
                if prepared.web_results:
                    last_web_results = prepared.web_results
                if reply:
                    last_reply = reply
                    history.append({"role": "assistant", "content": reply})
                    if use_memory and core.settings.yaml_config.memory.auto_extract:
                        core.schedule_memory_extraction(
                            owner="local",
                            user_text=prompt,
                            assistant_text=reply,
                            session_id=current_session_id or "",
                        )
        except LLMServerUnavailableError as exc:
            console.print(f"[bold red]{exc}[/bold red]")
            history.pop()
        except Exception as exc:
            console.print(f"[bold red]Error: {type(exc).__name__}: {exc}[/bold red]")
            if history and history[-1].get("role") == "user":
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
    temp: Annotated[
        Optional[float], typer.Option("--temp", min=0.0, max=2.0, help="Override sampling temperature (0.0-2.0)")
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
            temperature=temp,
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
    """Index PDF, DOCX, HTML, XML, MD, and TXT files into local sqlite-vec + FTS5 RAG."""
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


@app.command("web-login")
def web_login(
    url: Annotated[str, typer.Argument(help="Website URL to log into manually")],
) -> None:
    """Open Chromium with Wintermute's persistent profile to log into a site."""
    core = WintermuteCore()
    console.print(
        "[cyan]Opening Chromium. Log in and close the browser window to save the session...[/cyan]"
    )
    open_login_browser(
        url=url,
        profile_dir=core.settings.browser_profile_dir,
        browsers_dir=core.settings.playwright_browsers_dir,
    )
    console.print("[green]Login session saved.[/green]")


def _print_rag_docs_table(
    docs: list[dict[str, Any]], tag_filter: str | None = None, limit: int = 40
) -> None:
    """Render a capped Rich table of RAG documents including tags."""
    total = len(docs)
    shown = docs[:limit]
    title = (
        f"Local RAG Documents (tag={tag_filter}, showing {len(shown)}/{total})"
        if tag_filter
        else f"Local RAG Documents (showing {len(shown)}/{total})"
    )
    table = Table(title=title)
    table.add_column("ID", style="cyan", justify="right", width=5)
    table.add_column("Typ", style="green", width=5)
    table.add_column("Chunks", justify="right", width=7)
    table.add_column("Tags", style="magenta", width=26)
    table.add_column("Titel")
    table.add_column("Quelle", style="dim")
    for d in shown:
        origin = d.get("url") or d.get("source_path") or ""
        table.add_row(
            str(d["id"]),
            str(d["source_type"]),
            str(d["chunk_count"]),
            str(d.get("tags") or "")[:26],
            str(d["title"])[:38],
            str(origin)[:55],
        )
    console.print(table)
    if total > limit:
        console.print(
            f"[dim]Showing newest {limit} of {total} documents. Use `/rag-list <tag>` or `/rag-tags` to filter.[/dim]"
        )


@app.command("rag-list")
def rag_list(
    tag: Annotated[Optional[str], typer.Argument(help="Optional tag filter")] = None,
) -> None:
    """List indexed files and web pages in local RAG (newest 40)."""
    core = WintermuteCore()
    docs = core.list_rag_documents(tag=tag)
    if not docs:
        console.print("[yellow]Local RAG database is empty (or no docs match tag).[/yellow]")
        return
    _print_rag_docs_table(docs, tag_filter=tag)


@app.command("rag-tags")
def rag_tags() -> None:
    """List all RAG tags with document counts."""
    core = WintermuteCore()
    tags = core.list_rag_tags()
    if not tags:
        console.print("[yellow]No RAG tags found.[/yellow]")
        return
    table = Table(title="Local RAG Tags")
    table.add_column("Tag", style="cyan")
    table.add_column("Docs", justify="right", style="green", width=7)
    for item in tags:
        table.add_row(str(item["tag"]), str(item["count"]))
    console.print(table)


@app.command("rag-tag")
def rag_tag(
    doc_ids: Annotated[list[int], typer.Argument(help="Document ID(s) to tag")],
    tags: Annotated[list[str], typer.Option("--tag", "-t", help="Tag(s) to add")],
) -> None:
    """Add manual tags to existing RAG documents."""
    core = WintermuteCore()
    updated = core.add_rag_tags(doc_ids, tags)
    for item in updated:
        console.print(f"[green]ID {item['id']}:[/green] {item['tags']}")


@app.command("rag-retag")
def rag_retag() -> None:
    """Re-apply automatic tagging rules to all existing RAG documents."""
    core = WintermuteCore()
    res = core.retag_rag_documents()
    console.print(
        f"[green]Retagged RAG:[/green] total={res['total']}, updated={res['updated']}, tagged={res['tagged']}"
    )


@app.command("rag-delete")
def rag_delete(
    doc_ids: Annotated[list[int], typer.Argument(help="Document ID(s) to delete")],
) -> None:
    """Delete one or more entries from local RAG by ID."""
    core = WintermuteCore()
    deleted = core.delete_rag_documents(doc_ids)
    console.print(f"[green]Deleted {len(deleted)} RAG entry/entries (IDs: {deleted}).[/green]")


@app.command("rag-refresh")
def rag_refresh(
    doc_ids: Annotated[
        Optional[list[int]],
        typer.Argument(help="Optional web document IDs to refresh (default: all web docs)"),
    ] = None,
    browser: Annotated[
        bool, typer.Option("--browser", "-b", help="Use Playwright browser profile")
    ] = False,
) -> None:
    """Manually re-fetch stored web URLs and re-embed only changed pages."""
    core = WintermuteCore()
    summary = asyncio.run(core.refresh_web_rag(doc_ids=doc_ids, use_browser=browser))
    console.print(
        f"[green]Refresh complete:[/green] updated={summary['updated']}, "
        f"unchanged={summary['unchanged']}"
    )
    for err in summary.get("errors", []):
        console.print(f"[yellow]Warning: {err}[/yellow]")


@app.command("ingest-url")
def ingest_url_cmd(
    url: Annotated[str, typer.Argument(help="URL or directory page with documents/archives")],
    ext: Annotated[
        Optional[list[str]],
        typer.Option("--ext", help="Filter extensions (e.g. --ext .tar.gz --ext .pdf)"),
    ] = None,
    max_files: Annotated[
        Optional[int], typer.Option("--max-files", help="Max files to download")
    ] = None,
    gpu_embed: Annotated[
        bool, typer.Option("--gpu-embed", help="Use RTX 5070 in isolated subprocess")
    ] = False,
) -> None:
    """Download linked files/archives from a URL, extract archives safely, and index into RAG."""
    core = WintermuteCore()
    with Live(
        Text(f"◈ INGEST :: {url}", style="bright_cyan"),
        console=console,
        refresh_per_second=10,
        vertical_overflow="visible",
    ) as live:
        def _on_prog(msg: str) -> None:
            live.update(Text(f"◈ {msg}", style="bright_cyan"))

        rep = asyncio.run(
            core.ingest_web_resources(
                url=url,
                extensions=ext or None,
                max_files=max_files,
                use_gpu=gpu_embed,
                on_progress=_on_prog,
            )
        )
        live.update(Text("◈ INGEST COMPLETE", style="bright_green"))
    console.print(
        f"[deck.ok]✓ INGESTED ::[/deck.ok] downloaded={rep.downloaded}, extracted={rep.extracted_files}, "
        f"indexed={rep.indexed}, updated={rep.updated}, skipped={rep.skipped}, "
        f"chunks={rep.chunks_added} -> {rep.target_dir}"
    )
    for err in rep.errors[:10]:
        console.print(f"[yellow]Warning: {err}[/yellow]")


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
        f"files={rag['documents']}, web={rag['web_documents']}, rss={rag.get('rss_documents', 0)}, chunks={rag['chunks']}",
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


@app.command("skills")
def list_skills_cmd() -> None:
    """List available Markdown skills and their active status."""
    core = WintermuteCore()
    skills_list = core.skills.list_skills()
    if not skills_list:
        console.print("[yellow]No skills found.[/yellow]")
        return
    table = Table(title="Wintermute Skills")
    table.add_column("Name", style="cyan")
    table.add_column("Status", width=6)
    table.add_column("Typ", style="dim", width=8)
    table.add_column("~Tok", justify="right", width=6)
    table.add_column("Beschreibung")
    for sk, is_on in skills_list:
        status_str = "[green]ON[/green]" if is_on else "[dim]OFF[/dim]"
        table.add_row(
            sk.name,
            status_str,
            sk.source,
            str(sk.est_tokens),
            sk.description[:70],
        )
    console.print(table)


@app.command("rss-sync")
def rss_sync_cmd(
    feed_name: Annotated[
        Optional[str], typer.Argument(help="Optional saved feed name filter")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", "-l", help="Items per feed")] = 30,
) -> None:
    """Fetch saved RSS/Atom feeds and index new items into local RAG."""
    core = WintermuteCore()
    rep = asyncio.run(core.sync_rss_to_rag(feed_name=feed_name, limit_per_feed=limit))
    console.print(
        f"[green]RSS Sync complete:[/green] feeds={rep.feeds_checked}, "
        f"added={rep.items_added}, skipped={rep.items_skipped}, chunks={rep.chunks_added}"
    )
    for err in rep.errors:
        console.print(f"[yellow]Warning: {err}[/yellow]")


@app.command("rss-prune")
def rss_prune_cmd(
    days: Annotated[int, typer.Argument(help="Delete RSS entries older than N days (0=all)")],
) -> None:
    """Delete synced RSS entries older than N days from local RAG."""
    core = WintermuteCore()
    deleted = core.prune_rss_rag(days)
    console.print(f"[green]Pruned {len(deleted)} RSS entry/entries from RAG.[/green]")


if __name__ == "__main__":
    app()

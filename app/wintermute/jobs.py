"""Single-slot background job manager for Wintermute (max 1 active background job)."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from wintermute.core import WintermuteCore
from wintermute.router import ForceMode, WebMode

JobKind = Literal["agent", "ingest"]
JobStatus = Literal["running", "done", "failed", "cancelled"]


@dataclass(slots=True)
class BackgroundJob:
    """State and result of a single background task."""

    id: str
    kind: JobKind
    description: str
    status: JobStatus = "running"
    progress: str = "queued"
    started_at: str = ""
    finished_at: str = ""
    result_summary: str = ""
    saved_session_id: str = ""
    error: str = ""


class BackgroundJobManager:
    """Runs at most one background agent or ingest job at a time."""

    def __init__(self, core: WintermuteCore) -> None:
        self._core = core
        self._jobs: dict[str, BackgroundJob] = {}
        self._active_task: asyncio.Task[None] | None = None
        self._active_job_id: str | None = None

    def get_active_job(self) -> BackgroundJob | None:
        """Return the currently running job, or None."""
        if self._active_job_id and self._active_task and not self._active_task.done():
            return self._jobs.get(self._active_job_id)
        return None

    def _ensure_slot_free(self) -> None:
        active = self.get_active_job()
        if active is not None:
            raise RuntimeError(
                f"Background slot busy: job '{active.id}' ({active.kind}: {active.description[:40]}) "
                "is still running. Use /jobs or /job-cancel."
            )

    def list_jobs(self) -> list[BackgroundJob]:
        """Return all recorded jobs, newest first."""
        return list(reversed(list(self._jobs.values())))

    def get_job(self, job_id: str | None = None) -> BackgroundJob | None:
        """Return a job by exact/prefix ID, or the most recent job if omitted."""
        if not self._jobs:
            return None
        if not job_id:
            return self.list_jobs()[0]
        needle = job_id.strip().lower()
        if needle in self._jobs:
            return self._jobs[needle]
        for j in self.list_jobs():
            if j.id.lower().startswith(needle):
                return j
        return None

    async def wait_for_active(
        self,
        poll_interval: float = 0.2,
        on_progress: Callable[[str], None] | None = None,
    ) -> BackgroundJob | None:
        """Wait for the active background job, emitting progress until completion."""
        job = self.get_active_job()
        if job is None:
            return None
        last_prog = ""
        while self._active_task and not self._active_task.done():
            if on_progress is not None and job.progress != last_prog:
                last_prog = job.progress
                on_progress(job.progress)
            await asyncio.sleep(poll_interval)
        if on_progress is not None and job.progress != last_prog:
            on_progress(job.progress)
        return job

    def cancel_running(self) -> bool:
        """Cancel the currently running background job if any."""
        if self._active_task and not self._active_task.done():
            self._active_task.cancel()
            return True
        return False

    def start_agent_job(
        self,
        prompt: str,
        force_mode: ForceMode = "auto",
        use_rag: bool = True,
        web_mode: WebMode = "auto",
        temperature: float | None = None,
        enable_tools: bool = True,
        on_done: Callable[[BackgroundJob], None] | None = None,
    ) -> BackgroundJob:
        """Start a single background agent job and auto-save its result as a chat session."""
        self._ensure_slot_free()
        job_id = uuid.uuid4().hex[:8]
        job = BackgroundJob(
            id=job_id,
            kind="agent",
            description=prompt.strip()[:120],
            status="running",
            progress="NEURAL CORE :: starting...",
            started_at=datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        )
        self._jobs[job_id] = job
        self._active_job_id = job_id

        async def _runner() -> None:
            try:
                msgs = [{"role": "user", "content": prompt}]
                res = await self._core.run_agent_turn(
                    messages=msgs,
                    force_mode=force_mode,
                    use_rag=use_rag,
                    web_mode=web_mode,
                    temperature=temperature,
                    enable_tools=enable_tools,
                    on_status=lambda msg: setattr(job, "progress", msg),
                )
                reply = res.content or "[No content]"
                saved = await self._core.save_chat_session(
                    messages=[
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": reply},
                    ]
                )
                job.saved_session_id = saved.id
                job.result_summary = f"Saved chat '{saved.title}' (id={saved.id})"
                job.progress = "COMPLETE"
                job.status = "done"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.progress = "CANCELLED"
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress = "FAILED"
            finally:
                job.finished_at = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
                if on_done is not None:
                    on_done(job)

        self._active_task = asyncio.create_task(_runner())
        return job

    def start_ingest_job(
        self,
        url: str,
        extensions: list[str] | None = None,
        max_files: int | None = None,
        on_done: Callable[[BackgroundJob], None] | None = None,
    ) -> BackgroundJob:
        """Start a single background CPU web-resource/archive ingest job."""
        self._ensure_slot_free()
        job_id = uuid.uuid4().hex[:8]
        job = BackgroundJob(
            id=job_id,
            kind="ingest",
            description=url.strip()[:120],
            status="running",
            progress=f"SCANNING :: {url}",
            started_at=datetime.now().strftime("%d.%m.%Y %H:%M:%S"),
        )
        self._jobs[job_id] = job
        self._active_job_id = job_id

        async def _runner() -> None:
            try:
                rep = await self._core.ingest_web_resources(
                    url=url,
                    extensions=extensions,
                    max_files=max_files,
                    use_gpu=False,
                    on_progress=lambda msg: setattr(job, "progress", msg),
                )
                job.result_summary = (
                    f"dl={rep.downloaded}, ext={rep.extracted_files}, "
                    f"idx={rep.indexed}, chunks={rep.chunks_added}"
                )
                job.progress = "COMPLETE"
                job.status = "done"
            except asyncio.CancelledError:
                job.status = "cancelled"
                job.progress = "CANCELLED"
            except Exception as exc:
                job.status = "failed"
                job.error = f"{type(exc).__name__}: {exc}"
                job.progress = "FAILED"
            finally:
                job.finished_at = datetime.now().strftime("%d.%m.%Y %H:%M:%S")
                if on_done is not None:
                    on_done(job)

        self._active_task = asyncio.create_task(_runner())
        return job

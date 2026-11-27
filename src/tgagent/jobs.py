"""Registry of running jobs (builds, long commands) so /stop can kill them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Job:
    """One runnable unit the user may want to stop mid-flight."""

    id: str
    description: str
    kill: Callable[[], None]


class JobRegistry:
    """Tracks the active job per chat (per-chat locks already serialize turns)."""

    def __init__(self) -> None:
        self._jobs: dict[int, Job] = {}

    def current(self, chat_id: int) -> Job | None:
        """The job currently running in this chat, if any."""
        return self._jobs.get(chat_id)

    def register(self, chat_id: int, job: Job) -> None:
        self._jobs[chat_id] = job

    def unregister(self, chat_id: int, job: Job) -> None:
        """Remove a finished job, but only if it is still the registered one."""
        if self._jobs.get(chat_id) is job:
            self._jobs.pop(chat_id, None)

    def stop(self, chat_id: int) -> Job | None:
        """Kill and remove the active job for a chat; returns it or None."""
        job = self._jobs.pop(chat_id, None)
        if job is not None:
            job.kill()
        return job

"""Tests for JobRegistry: register, stop-kill and stale unregister semantics."""

from __future__ import annotations

from tgagent.jobs import Job, JobRegistry


def _job(job_id: str, kills: list[str]) -> Job:
    return Job(id=job_id, description=f"job {job_id}", kill=lambda: kills.append(job_id))


async def test_register_and_current():
    registry = JobRegistry()
    job = _job("b1", [])
    registry.register(1, job)
    assert registry.current(1) is job


async def test_stop_kills_and_removes():
    kills: list[str] = []
    registry = JobRegistry()
    registry.register(1, _job("b1", kills))
    stopped = registry.stop(1)
    assert stopped is not None
    assert stopped.id == "b1"
    assert kills == ["b1"]
    assert registry.current(1) is None


async def test_stop_without_job_returns_none():
    assert JobRegistry().stop(1) is None


async def test_unregister_removes_registered_job():
    registry = JobRegistry()
    job = _job("b1", [])
    registry.register(1, job)
    registry.unregister(1, job)
    assert registry.current(1) is None


async def test_unregister_stale_job_keeps_newer():
    registry = JobRegistry()
    old = _job("old", [])
    new = _job("new", [])
    registry.register(1, old)
    registry.register(1, new)  # replaces old as the tracked job
    registry.unregister(1, old)  # late finish of the replaced job
    assert registry.current(1) is new


async def test_jobs_scoped_per_chat():
    registry = JobRegistry()
    job_a = _job("a", [])
    job_b = _job("b", [])
    registry.register(1, job_a)
    registry.register(2, job_b)
    assert registry.stop(1) is job_a
    assert registry.current(2) is job_b  # chat 2 untouched


async def test_stop_is_idempotent():
    kills: list[str] = []
    registry = JobRegistry()
    registry.register(1, _job("b1", kills))
    assert registry.stop(1) is not None
    assert registry.stop(1) is None
    assert kills == ["b1"]  # kill called exactly once

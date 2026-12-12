"""Tests for the coding tools: URL/name validation, git allowlist, build gating, /stop."""

from __future__ import annotations

import asyncio
import shutil
import subprocess
from pathlib import Path

import pytest

from tgagent.config import ConfigError
from tgagent.jobs import JobRegistry
from tgagent.tool_registry import ToolContext, dispatch
from tgagent.tools_dev import wire_dev_tools

GIT = shutil.which("git")
PYTHON = shutil.which("python")

needs_git = pytest.mark.skipif(GIT is None, reason="git binary not available")
needs_python = pytest.mark.skipif(PYTHON is None, reason="python binary not on PATH")


@pytest.fixture(autouse=True)
def jobs() -> JobRegistry:
    """Fresh wiring per test: an empty registry and a one-slot build semaphore."""
    registry = JobRegistry()
    wire_dev_tools(registry, 1)
    return registry


@pytest.fixture
def ctx(make_cfg) -> ToolContext:
    cfg = make_cfg(build_timeout_s=6, build_mem_mb=256)
    return ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)


def _make_repo(ctx: ToolContext, name: str) -> Path:
    """Create repos/<name> with a real (empty) git repository inside."""
    repo = ctx.workspace / "repos" / name
    repo.mkdir(parents=True, exist_ok=True)
    if GIT is not None:
        subprocess.run([GIT, "init", "-q"], cwd=repo, check=True)
    return repo


# --- clone_repo: validation only (real cloning is the VPS smoke test) ---


async def test_clone_repo_rejects_non_github_https(ctx):
    urls = (
        "http://github.com/a/b",
        "https://gitlab.com/a/b",
        "ssh://git@github.com/a/b",
        "git@github.com:a/b.git",
        "file:///tmp/repo",
        "https://github.com/a/b/../../../etc",
        "https://github.com/only-owner",
        "",
    )
    for url in urls:
        result = await dispatch("clone_repo", {"url": url}, ctx)
        assert result.startswith("ERROR:"), url


async def test_clone_repo_rejects_bad_name(ctx):
    for name in ("../evil", "a/b", "a\\b", "..", ".dot", "x" * 65):
        result = await dispatch(
            "clone_repo", {"url": "https://github.com/o/r", "name": name}, ctx
        )
        assert result.startswith("ERROR:"), name


async def test_clone_repo_rejects_existing_dir(ctx):
    _make_repo(ctx, "taken")
    result = await dispatch(
        "clone_repo", {"url": "https://github.com/o/taken", "name": "taken"}, ctx
    )
    assert "already exists" in result


# --- git tool: allowlist and repo checks ---


async def test_git_rejects_disallowed_subcommands(ctx):
    for args_str in ("push origin main", "clone https://x", "remote -v", "config user.name"):
        result = await dispatch("git", {"repo": "r1", "args": args_str}, ctx)
        assert result.startswith("ERROR:"), args_str
        assert "not allowed" in result


async def test_git_requires_args(ctx):
    result = await dispatch("git", {"repo": "r1", "args": ""}, ctx)
    assert result.startswith("ERROR:")


async def test_git_rejects_bad_repo_name(ctx):
    result = await dispatch("git", {"repo": "../x", "args": "status"}, ctx)
    assert result.startswith("ERROR:")


async def test_git_missing_repo(ctx):
    result = await dispatch("git", {"repo": "nope", "args": "status"}, ctx)
    assert "not found" in result


@needs_git
async def test_git_add_commit_log_flow(ctx):
    _make_repo(ctx, "r1")
    (ctx.workspace / "repos" / "r1" / "note.md").write_text("hello", encoding="utf-8")
    result = await dispatch("git", {"repo": "r1", "args": "add note.md"}, ctx)
    assert "exit_code=0" in result
    # The commit relies on the identity GIT_ENV injects: the sandbox HOME has no gitconfig.
    result = await dispatch("git", {"repo": "r1", "args": 'commit -m "first commit"'}, ctx)
    assert "exit_code=0" in result, result
    result = await dispatch("git", {"repo": "r1", "args": "log --oneline"}, ctx)
    assert "exit_code=0" in result
    assert "first commit" in result
    result = await dispatch("git", {"repo": "r1", "args": "status"}, ctx)
    assert "exit_code=0" in result


@needs_git
async def test_git_status_flags_uncommitted_changes(ctx):
    _make_repo(ctx, "r1")
    (ctx.workspace / "repos" / "r1" / "new.txt").write_text("x", encoding="utf-8")
    result = await dispatch("git", {"repo": "r1", "args": "status"}, ctx)
    assert "exit_code=0" in result
    assert "new.txt" in result


# --- run_build ---


@needs_python
async def test_run_build_runs_allowed_binary(ctx):
    _make_repo(ctx, "r1")
    result = await dispatch(
        "run_build", {"repo": "r1", "command": "python -c \"print('build ok')\""}, ctx
    )
    assert "exit_code=0" in result
    assert "build ok" in result


async def test_run_build_rejects_disallowed_binary(ctx):
    _make_repo(ctx, "r1")
    for command in ("curl http://example.com", "sh -c ls", "notepad"):
        result = await dispatch("run_build", {"repo": "r1", "command": command}, ctx)
        assert result.startswith("ERROR:"), command
        assert "not allowed" in result


async def test_run_build_missing_repo(ctx):
    result = await dispatch("run_build", {"repo": "nope", "command": "pytest -q"}, ctx)
    assert "not found" in result


async def test_run_build_rejects_bad_repo_name(ctx):
    result = await dispatch("run_build", {"repo": "../x", "command": "pytest -q"}, ctx)
    assert result.startswith("ERROR:")


@needs_python
async def test_run_build_timeout_clamped_to_config(ctx):
    _make_repo(ctx, "r1")
    result = await dispatch(
        "run_build",
        {
            "repo": "r1",
            "command": "python -c \"import time; time.sleep(60)\"",
            "timeout_s": 600,
        },
        ctx,
    )
    # cfg.build_timeout_s is 6, so the requested 600 must clamp down to 6.
    assert result.startswith("ERROR:")
    assert "limit" in result


@needs_python
async def test_stop_kills_running_build(ctx, jobs):
    _make_repo(ctx, "r1")
    task = asyncio.create_task(
        dispatch(
            "run_build",
            {"repo": "r1", "command": "python -c \"import time; time.sleep(120)\""},
            ctx,
        )
    )
    job = None
    for _ in range(100):
        await asyncio.sleep(0.05)
        job = jobs.current(1)
        if job is not None:
            break
    assert job is not None, "build job never registered"
    await asyncio.sleep(1.0)  # let the subprocess actually spawn
    assert jobs.stop(1) is not None
    result = await asyncio.wait_for(task, 20)
    # Killed, not timed out: the process's exit code is reported, no ERROR line.
    assert not result.startswith("ERROR:")
    assert "exit_code" in result
    assert jobs.current(1) is None


@needs_python
async def test_build_works_without_wired_registry(ctx):
    wire_dev_tools(None, 1)  # standalone use: semaphore only, no job tracking
    _make_repo(ctx, "r1")
    result = await dispatch(
        "run_build", {"repo": "r1", "command": "python -c \"print('ok')\""}, ctx
    )
    assert "exit_code=0" in result
    assert "ok" in result


# --- config: BUILD_ALLOWED_BINARIES parsing ---


def test_csv_env_parses_and_normalizes(monkeypatch):
    from tgagent.config import _csv_env

    monkeypatch.setenv("X_BINARIES", "Python, pip,, RUFF")
    assert _csv_env("X_BINARIES", ("python",)) == ("python", "pip", "ruff")


def test_csv_env_falls_back_to_default(monkeypatch):
    from tgagent.config import _csv_env

    monkeypatch.delenv("X_BINARIES", raising=False)
    assert _csv_env("X_BINARIES", ("python", "git")) == ("python", "git")


def test_csv_env_rejects_garbage(monkeypatch):
    from tgagent.config import _csv_env

    monkeypatch.setenv("X_BINARIES", " , ,")
    with pytest.raises(ConfigError):
        _csv_env("X_BINARIES", ("python",))


# --- push_repo: approval gating and a real push to a bare origin ---


PUSH_TOKEN = "ghp_test_token_123456"


@pytest.fixture
def ctx_push(make_cfg) -> ToolContext:
    cfg = make_cfg(github_token=PUSH_TOKEN, build_timeout_s=6, build_mem_mb=256)
    return ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)


async def _yes(question: str, details: str = "") -> bool:
    return True


async def _no(question: str, details: str = "") -> bool:
    return False


def _make_repo_with_origin(ctx: ToolContext, name: str) -> tuple[Path, Path]:
    """Create repos/<name> with a commit, pushing to a bare origin sibling."""
    bare = ctx.workspace / "origin.git"
    subprocess.run([GIT, "init", "--bare", "-q", str(bare)], check=True)
    repo = _make_repo(ctx, name)
    subprocess.run([GIT, "remote", "add", "origin", str(bare)], cwd=repo, check=True)
    (repo / "note.md").write_text("hello", encoding="utf-8")
    subprocess.run([GIT, "add", "."], cwd=repo, check=True)
    subprocess.run(
        [GIT, "-c", "user.email=t@t.invalid", "-c", "user.name=t", "commit", "-q", "-m", "first"],
        cwd=repo,
        check=True,
    )
    return repo, bare


def _bare_refs(bare: Path) -> str:
    """Commit lines visible in the bare origin ('' when it has no commits)."""
    out = subprocess.run(
        [GIT, "-C", str(bare), "log", "--all", "--oneline"],
        capture_output=True,
        text=True,
        check=False,  # an empty bare repo has no commits to walk yet
    )
    return out.stdout


@needs_git
async def test_push_repo_pushes_current_branch(ctx_push):
    _repo, bare = _make_repo_with_origin(ctx_push, "r1")
    result = await dispatch("push_repo", {"repo": "r1"}, ctx_push, on_approval=_yes)
    assert "exit_code=0" in result, result
    assert "first" in _bare_refs(bare)


@needs_git
async def test_push_repo_declined_pushes_nothing(ctx_push):
    _repo, bare = _make_repo_with_origin(ctx_push, "r1")
    result = await dispatch("push_repo", {"repo": "r1"}, ctx_push, on_approval=_no)
    assert "did not approve" in result
    assert _bare_refs(bare) == ""


@needs_git
async def test_push_repo_without_approval_channel_is_refused(ctx_push):
    _make_repo_with_origin(ctx_push, "r1")
    result = await dispatch("push_repo", {"repo": "r1"}, ctx_push)
    assert "requires user confirmation" in result


@needs_git
async def test_push_repo_approval_shows_question_hides_token(ctx_push):
    _make_repo_with_origin(ctx_push, "r1")
    questions: list[tuple[str, str]] = []

    async def approve(question: str, details: str) -> bool:
        questions.append((question, details))
        return True

    await dispatch(
        "push_repo", {"repo": "r1", "branch": "main"}, ctx_push, on_approval=approve
    )
    assert len(questions) == 1
    question, details = questions[0]
    assert question == "Pushnąć gałąź 'main' z repo 'r1' na GitHub?"
    assert details.startswith("push_repo(")
    assert PUSH_TOKEN not in question and PUSH_TOKEN not in details


async def test_push_repo_rejects_bad_branch(ctx_push):
    _make_repo(ctx_push, "r1")
    for branch in ("-f", "--force", "a..b", "feature x", "../evil"):
        result = await dispatch(
            "push_repo", {"repo": "r1", "branch": branch}, ctx_push, on_approval=_yes
        )
        assert result.startswith("ERROR:"), branch
        assert "branch" in result


async def test_push_repo_disabled_without_token(ctx):
    _make_repo(ctx, "r1")  # ctx has no github_token
    result = await dispatch("push_repo", {"repo": "r1"}, ctx, on_approval=_yes)
    assert "not configured" in result

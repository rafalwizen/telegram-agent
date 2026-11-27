"""Coding tools: repository cloning, git operations and sandboxed builds.

Handlers register on the shared registry. Long subprocesses (clone, build) take
turns on one semaphore so a single build at a time keeps the 1-vCPU VPS
responsive, and register a Job in the wired JobRegistry so /stop can kill them.
"""

from __future__ import annotations

import asyncio
import re
import shlex
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .jobs import Job, JobRegistry
from .sandbox import run_argv, safe_path
from .tool_registry import ToolContext, tool

# Wired once at startup (see bot.py); optional so the tools stay usable standalone.
_jobs: JobRegistry | None = None
_build_sem: asyncio.Semaphore | None = None

# git subcommands the agent may run; push is deliberately NOT available — it gets
# its own approval-gated tool in a later phase.
GIT_SUBCOMMANDS = (
    "status",
    "diff",
    "add",
    "commit",
    "log",
    "show",
    "branch",
    "checkout",
    "switch",
    "restore",
    "stash",
    "merge",
    "rebase",
    "reset",
    "tag",
    "fetch",
    "pull",
    "rev-parse",
    "ls-files",
)

# Identity for commits made by the bot (git refuses to commit without one); also
# disables terminal prompts so a private-repo clone fails instead of hanging.
GIT_ENV = {
    "GIT_AUTHOR_NAME": "telegram-agent",
    "GIT_AUTHOR_EMAIL": "bot@telegram-agent.invalid",
    "GIT_COMMITTER_NAME": "telegram-agent",
    "GIT_COMMITTER_EMAIL": "bot@telegram-agent.invalid",
    "GIT_TERMINAL_PROMPT": "0",
}

# Public repos over HTTPS only; no ssh/scp/file transports in v1.
CLONE_URL_RE = re.compile(r"^https://github\.com/[A-Za-z0-9_.\-]+/[A-Za-z0-9_.\-]+/?$")
REPO_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._\-]{0,63}$")


def wire_dev_tools(jobs: JobRegistry | None, max_concurrent_builds: int) -> None:
    """Give the dev tools the JobRegistry and the build semaphore (bot.py startup).

    Passing ``jobs=None`` (re)wires only the semaphore, e.g. for standalone use.
    """
    global _jobs, _build_sem
    _jobs = jobs
    _build_sem = asyncio.Semaphore(max_concurrent_builds)


def _semaphore() -> asyncio.Semaphore:
    global _build_sem
    if _build_sem is None:
        _build_sem = asyncio.Semaphore(1)
    return _build_sem


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... (truncated)"


def _check_name(name: str) -> str | None:
    """Return a clean error message for an invalid repo name, or None if fine."""
    if not REPO_NAME_RE.match(name):
        return (
            f"ERROR: invalid repo name {name!r} — use letters, digits, dots, dashes "
            "and underscores, no path separators."
        )
    return None


def _repo_path(workspace: Path, name: str) -> Path:
    """Resolve repos/<name> inside the workspace jail; rejects escapes."""
    return safe_path(workspace, f"repos/{name}")


def _repo_or_error(workspace: Path, name: str) -> tuple[Path | None, str | None]:
    """Validate the repo name and its existence; returns (path, error)."""
    if error := _check_name(name):
        return None, error
    path = _repo_path(workspace, name)
    if not path.is_dir():
        return None, f"ERROR: repos/{name} not found — clone_repo first."
    return path, None


async def _run_heavy(
    argv: list[str],
    cwd: Path,
    *,
    chat_id: int,
    description: str,
    home: Path,
    timeout_s: int,
    mem_mb: int,
    output_limit: int,
    env_extra: dict[str, str] | None = None,
) -> str:
    """Run a long subprocess as a registered Job behind the build semaphore.

    /stop works both while the process runs (kill via on_spawn) and while we are
    still waiting for the semaphore (stop flag checked right after acquire).
    """
    stopped = asyncio.Event()
    job = Job(id=f"{chat_id}: {description[:64]}", description=description, kill=stopped.set)

    def on_spawn(kill: Callable[[], None]) -> None:
        def full_kill() -> None:
            stopped.set()
            kill()

        job.kill = full_kill

    registry = _jobs
    if registry is not None:
        registry.register(chat_id, job)
    sem = _semaphore()
    await sem.acquire()
    try:
        if stopped.is_set():
            return f"ERROR: {description} was stopped before it started."
        return await run_argv(
            argv,
            cwd,
            timeout_s=timeout_s,
            mem_mb=mem_mb,
            output_limit=output_limit,
            home=home,
            env_extra=env_extra,
            on_spawn=on_spawn,
        )
    finally:
        sem.release()
        if registry is not None:
            registry.unregister(chat_id, job)


@tool(
    "clone_repo",
    description=(
        "Clone a public GitHub repository (https://github.com/owner/repo) into "
        "repos/<name> in the workspace, so you can browse and edit its files with "
        "the other tools. For private repos, ask the user to clone differently."
    ),
    parameters={
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Repository URL, e.g. https://github.com/owner/repo.",
            },
            "name": {
                "type": "string",
                "description": "Local directory name under repos/; defaults to the repo name.",
            },
        },
        "required": ["url"],
    },
    signature='clone_repo(url, name="")',
    prompt_description="clone a public GitHub repository into repos/",
)
async def _tool_clone_repo(args: dict[str, Any], ctx: ToolContext) -> str:
    url = str(args.get("url") or "").strip().rstrip("/")
    if not CLONE_URL_RE.match(url) or ".." in url:
        return "ERROR: url must be https://github.com/<owner>/<repo> (public HTTPS only)."
    name = str(args.get("name") or "").strip() or url.rsplit("/", 1)[-1].removesuffix(".git")
    if error := _check_name(name):
        return error
    dest = _repo_path(ctx.workspace, name)
    if dest.exists():
        return (
            f"ERROR: repos/{name} already exists — pick another name, "
            f"or use git('{name}', 'pull') to update it."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    result = await _run_heavy(
        ["git", "clone", url, dest.name],
        dest.parent,
        chat_id=ctx.chat_id,
        description=f"git clone {url}",
        home=ctx.workspace,
        timeout_s=ctx.cfg.build_timeout_s,
        mem_mb=ctx.cfg.build_mem_mb,
        output_limit=ctx.cfg.tool_result_limit,
        env_extra=GIT_ENV,
    )
    if not result.startswith("exit_code=0"):
        # A failed or killed clone must not leave a half directory behind.
        await asyncio.to_thread(shutil.rmtree, dest, ignore_errors=True)
        return result
    return f"{result}\nCloned into repos/{name} — use git('{name}', ...) and the file tools."


@tool(
    "git",
    description=(
        "Run one git subcommand inside a cloned repository (repos/<repo>). Allowed "
        f"subcommands: {' '.join(GIT_SUBCOMMANDS)}. 'push' is not available. "
        "Commits are authored with the bot's identity."
    ),
    parameters={
        "type": "object",
        "properties": {
            "repo": {
                "type": "string",
                "description": "Directory name under repos/, e.g. 'myproject'.",
            },
            "args": {
                "type": "string",
                "description": "Subcommand with its arguments, e.g. 'log --oneline -5'.",
            },
        },
        "required": ["repo", "args"],
    },
    signature="git(repo, args)",
    prompt_description="run an allowed git subcommand in a cloned repo",
)
async def _tool_git(args: dict[str, Any], ctx: ToolContext) -> str:
    repo = str(args.get("repo") or "").strip()
    args_str = str(args.get("args") or "").strip()
    if not args_str:
        return "ERROR: args is required, e.g. 'status'."
    try:
        parts = shlex.split(args_str)
    except ValueError as exc:
        return f"ERROR: could not parse args: {exc}"
    if not parts:
        return "ERROR: empty args."
    subcommand = parts[0].lower()
    if subcommand not in GIT_SUBCOMMANDS:
        return (
            f"ERROR: git {subcommand!r} is not allowed. "
            f"Allowed subcommands: {' '.join(GIT_SUBCOMMANDS)}."
        )
    repo_path, error = _repo_or_error(ctx.workspace, repo)
    if error or repo_path is None:
        return error or "ERROR: unknown repo."
    result = await run_argv(
        ["git", subcommand, *parts[1:]],
        repo_path,
        timeout_s=ctx.cfg.build_timeout_s,
        mem_mb=ctx.cfg.build_mem_mb,
        output_limit=ctx.cfg.tool_result_limit,
        home=ctx.workspace,
        env_extra=GIT_ENV,
    )
    return _truncate(result, ctx.cfg.tool_result_limit)


@tool(
    "run_build",
    description=(
        "Run a build or test command inside a cloned repository (repos/<repo>). "
        "The command runs without a shell; only the allowed executables "
        "(python, pip, make, pytest, ruff, git by default) may run. "
        "System site-packages are read-only: install dependencies with "
        "pip install --user <pkg> — they land in the workspace user site and "
        "later commands see them. Builds take turns (one at a time) and /stop kills them."
    ),
    parameters={
        "type": "object",
        "properties": {
            "repo": {
                "type": "string",
                "description": "Directory name under repos/, e.g. 'myproject'.",
            },
            "command": {
                "type": "string",
                "description": "Command with arguments, e.g. 'pytest -q' or 'make test'.",
            },
            "timeout_s": {
                "type": "integer",
                "description": "Optional wall-clock cap for this command (max: BUILD_TIMEOUT).",
            },
        },
        "required": ["repo", "command"],
    },
    signature='run_build(repo, command, timeout_s=600)',
    prompt_description="run an allowed build/test command in a cloned repo",
)
async def _tool_run_build(args: dict[str, Any], ctx: ToolContext) -> str:
    repo = str(args.get("repo") or "").strip()
    command = str(args.get("command") or "").strip()
    if not command:
        return "ERROR: command is required, e.g. 'pytest -q'."
    try:
        parts = shlex.split(command)
    except ValueError as exc:
        return f"ERROR: could not parse command: {exc}"
    if not parts:
        return "ERROR: empty command."
    exe = parts[0].lower()
    allowed = ctx.cfg.build_allowed_binaries
    if exe not in allowed:
        return f"ERROR: executable {exe!r} not allowed. Allowed: {', '.join(allowed)}."
    repo_path, error = _repo_or_error(ctx.workspace, repo)
    if error or repo_path is None:
        return error or "ERROR: unknown repo."
    try:
        timeout_s = int(args.get("timeout_s") or ctx.cfg.build_timeout_s)
    except (TypeError, ValueError):
        timeout_s = ctx.cfg.build_timeout_s
    timeout_s = max(1, min(timeout_s, ctx.cfg.build_timeout_s))
    result = await _run_heavy(
        parts,
        repo_path,
        chat_id=ctx.chat_id,
        description=f"run_build {command}"[:80],
        home=ctx.workspace,
        timeout_s=timeout_s,
        mem_mb=ctx.cfg.build_mem_mb,
        output_limit=ctx.cfg.tool_result_limit,
    )
    return _truncate(result, ctx.cfg.tool_result_limit)

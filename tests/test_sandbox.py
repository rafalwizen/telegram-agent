"""Tests for workspace path confinement and the subprocess sandbox."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

from tgagent.sandbox import PathOutsideWorkspace, run_argv, run_python, safe_path


def test_path_inside_workspace(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "file.txt").write_text("x")
    resolved = safe_path(tmp_path, "sub/file.txt")
    assert resolved == (tmp_path / "sub" / "file.txt").resolve()


def test_root_itself_is_allowed(tmp_path):
    assert safe_path(tmp_path, "") == tmp_path.resolve()


def test_traversal_rejected(tmp_path):
    with pytest.raises(PathOutsideWorkspace):
        safe_path(tmp_path, "../outside.txt")


def test_absolute_path_rejected(tmp_path):
    outside = tmp_path.parent / "outside.txt"
    with pytest.raises(PathOutsideWorkspace):
        safe_path(tmp_path, str(outside))
    with pytest.raises(PathOutsideWorkspace):
        safe_path(tmp_path, "/etc/passwd")


# --- run_python ---


def _write_script(workspace: Path, rel: str, code: str) -> None:
    target = workspace / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(code, encoding="utf-8")


async def test_run_python_success(tmp_path):
    _write_script(tmp_path, "scripts/hello.py", "print('hello from sandbox')")
    out = await run_python(
        "scripts/hello.py", "", tmp_path, timeout_s=15, mem_mb=256, output_limit=1000
    )
    assert "exit_code=0" in out
    assert "hello from sandbox" in out


async def test_run_python_passes_args(tmp_path):
    _write_script(tmp_path, "echo.py", "import sys; print(' '.join(sys.argv[1:]))")
    out = await run_python(
        "echo.py", "alpha beta", tmp_path, timeout_s=15, mem_mb=256, output_limit=1000
    )
    assert "alpha beta" in out


async def test_run_python_reports_stderr_and_exit_code(tmp_path):
    _write_script(tmp_path, "fail.py", "import sys; print('boom', file=sys.stderr); sys.exit(3)")
    out = await run_python("fail.py", "", tmp_path, timeout_s=15, mem_mb=256, output_limit=1000)
    assert "exit_code=3" in out
    assert "boom" in out


async def test_run_python_env_has_no_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("GLM_API_KEY", "super-secret-key")
    _write_script(
        tmp_path,
        "env_probe.py",
        "import os; print('KEY=' + os.environ.get('GLM_API_KEY', 'ABSENT'))",
    )
    out = await run_python(
        "env_probe.py", "", tmp_path, timeout_s=15, mem_mb=256, output_limit=1000
    )
    assert "ABSENT" in out
    assert "super-secret-key" not in out


async def test_run_python_timeout_kills_script(tmp_path):
    _write_script(tmp_path, "loop.py", "while True:\n    pass")
    out = await run_python("loop.py", "", tmp_path, timeout_s=3, mem_mb=256, output_limit=1000)
    assert out.startswith("ERROR:")
    assert "limit" in out


async def test_run_python_missing_script(tmp_path):
    with pytest.raises(FileNotFoundError):
        await run_python("nope.py", "", tmp_path, timeout_s=5, mem_mb=256, output_limit=100)


async def test_run_python_rejects_path_escape(tmp_path):
    (tmp_path.parent / "outside.py").write_text("print('x')")
    with pytest.raises(PathOutsideWorkspace):
        await run_python("../outside.py", "", tmp_path, timeout_s=5, mem_mb=256, output_limit=100)


async def test_run_python_rejects_non_python(tmp_path):
    _write_script(tmp_path, "data.txt", "hello")
    with pytest.raises(ValueError):
        await run_python("data.txt", "", tmp_path, timeout_s=5, mem_mb=256, output_limit=100)


# --- run_argv (the generalization behind the coding tools) ---


async def test_run_argv_success(tmp_path):
    out = await run_argv(
        [sys.executable, "-c", "print('argv ok')"],
        tmp_path,
        timeout_s=15,
        mem_mb=256,
        output_limit=1000,
    )
    assert "exit_code=0" in out
    assert "argv ok" in out


async def test_run_argv_missing_binary(tmp_path):
    with pytest.raises(FileNotFoundError):
        await run_argv(
            ["no-such-binary-xyz-12345"], tmp_path, timeout_s=5, mem_mb=256, output_limit=100
        )


async def test_run_argv_rejects_empty_argv(tmp_path):
    with pytest.raises(ValueError):
        await run_argv([], tmp_path, timeout_s=5, mem_mb=256, output_limit=100)


async def test_run_argv_rejects_non_string_element(tmp_path):
    with pytest.raises(ValueError):
        await run_argv(
            ["echo", 123], tmp_path, timeout_s=5, mem_mb=256, output_limit=100
        )


async def test_run_argv_rejects_missing_cwd(tmp_path):
    with pytest.raises(FileNotFoundError):
        await run_argv(
            ["echo", "hi"], tmp_path / "missing", timeout_s=5, mem_mb=256, output_limit=100
        )


async def test_run_argv_env_extra(tmp_path):
    out = await run_argv(
        [sys.executable, "-c", "import os; print(os.environ['BUILD_FLAG'])"],
        tmp_path,
        timeout_s=15,
        mem_mb=256,
        output_limit=1000,
        env_extra={"BUILD_FLAG": "yes-it-works"},
    )
    assert "yes-it-works" in out


async def test_run_argv_home_override(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    out = await run_argv(
        [sys.executable, "-c", "import os; print(os.environ['HOME'])"],
        tmp_path,
        timeout_s=15,
        mem_mb=256,
        output_limit=1000,
        home=home,
    )
    assert str(home) in out


async def test_run_argv_timeout(tmp_path):
    out = await run_argv(
        [sys.executable, "-c", "while True: pass"],
        tmp_path,
        timeout_s=3,
        mem_mb=256,
        output_limit=100,
    )
    assert out.startswith("ERROR:")
    assert "limit" in out


async def test_run_argv_on_spawn_kill(tmp_path):
    spawned: dict[str, object] = {}

    def on_spawn(kill) -> None:
        spawned["kill"] = kill

    task = asyncio.create_task(
        run_argv(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            tmp_path,
            timeout_s=30,
            mem_mb=256,
            output_limit=100,
            on_spawn=on_spawn,
        )
    )
    for _ in range(100):
        await asyncio.sleep(0.05)
        if "kill" in spawned:
            break
    assert "kill" in spawned, "on_spawn was never called"
    spawned["kill"]()  # type: ignore[operator]
    out = await asyncio.wait_for(task, 15)
    # Killed, not timed out: a signal/terminate exit code is reported, no ERROR line.
    assert not out.startswith("ERROR:")
    assert "exit_code" in out


async def test_run_argv_truncates_output(tmp_path):
    out = await run_argv(
        [sys.executable, "-c", "print('x' * 5000)"],
        tmp_path,
        timeout_s=15,
        mem_mb=256,
        output_limit=200,
    )
    assert "output truncated" in out
    assert len(out) < 500

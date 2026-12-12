"""Registry tests: specs and prompt section must stay byte-identical to the
hand-written originals (the Phase 1 refactor must not move model behavior), plus
the Phase 4/5 coding tools appended in registration order."""

from __future__ import annotations

import json

import tgagent.prompts as prompts_mod
from tgagent import (
    tools,  # noqa: F401 - import populates the registry
    tools_dev,  # noqa: F401 - import populates the registry
)
from tgagent.tool_registry import (
    REGISTRY,
    ToolContext,
    _approval_details,
    _approval_question,
    dispatch,
    prompt_section,
    tool_specs,
)

GOLDEN_SPECS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": (
                "List files in the workspace (recursive), with sizes and modification times."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Optional subdirectory to list, relative to the workspace root."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file from the workspace as numbered lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace root.",
                    },
                    "offset": {"type": "integer", "description": "0-based line to start from."},
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to return.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "File path relative to the workspace root, e.g. scripts/analyze.py."
                        ),
                    },
                    "content": {"type": "string", "description": "Full file content to write."},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "extract_text",
            "description": (
                "Extract text from a document (PDF, DOCX, XLSX, CSV, TXT and similar). "
                "For PDFs, 'pages' can select ranges like '1-5,8'."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path relative to the workspace root.",
                    },
                    "pages": {
                        "type": "string",
                        "description": "PDF pages to extract, e.g. '1-5,8'.",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": (
                "Run a Python script that exists in the workspace. Working directory is the "
                "workspace root; stdout/stderr and the exit code are returned."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Script path relative to the workspace root, e.g. scripts/analyze.py."
                        ),
                    },
                    "args": {
                        "type": "string",
                        "description": (
                            "Optional command-line arguments for the script, as one string."
                        ),
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "clone_repo",
            "description": (
                "Clone a public GitHub repository (https://github.com/owner/repo) into "
                "repos/<name> in the workspace, so you can browse and edit its files with "
                "the other tools. For private repos, ask the user to clone differently."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Repository URL, e.g. https://github.com/owner/repo.",
                    },
                    "name": {
                        "type": "string",
                        "description": (
                            "Local directory name under repos/; defaults to the repo name."
                        ),
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "git",
            "description": (
                "Run one git subcommand inside a cloned repository (repos/<repo>). "
                "Allowed subcommands: status diff add commit log show branch checkout "
                "switch restore stash merge rebase reset tag fetch pull rev-parse "
                "ls-files. 'push' is not available. "
                "Commits are authored with the bot's identity."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Directory name under repos/, e.g. 'myproject'.",
                    },
                    "args": {
                        "type": "string",
                        "description": (
                            "Subcommand with its arguments, e.g. 'log --oneline -5'."
                        ),
                    },
                },
                "required": ["repo", "args"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_build",
            "description": (
                "Run a build or test command inside a cloned repository (repos/<repo>). "
                "The command runs without a shell; only the allowed executables "
                "(python, pip, make, pytest, ruff, git by default) may run. "
                "System site-packages are read-only: install dependencies with "
                "pip install --user <pkg> — they land in the workspace user site and "
                "later commands see them. Builds take turns (one at a time) and "
                "/stop kills them."
            ),
            "parameters": {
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
                        "description": (
                            "Optional wall-clock cap for this command (max: BUILD_TIMEOUT)."
                        ),
                    },
                },
                "required": ["repo", "command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "push_repo",
            "description": (
                "Push a cloned repository (repos/<repo>) to its GitHub origin over HTTPS, "
                "using the server's GITHUB_TOKEN for authentication. Asks the user for "
                "TAK/NIE confirmation before pushing. With branch='' pushes the current "
                "branch; a branch name pushes that branch. Never force-pushes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {
                        "type": "string",
                        "description": "Directory name under repos/, e.g. 'myproject'.",
                    },
                    "branch": {
                        "type": "string",
                        "description": "Branch to push; empty means the current branch.",
                    },
                },
                "required": ["repo"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "github_api",
            "description": (
                "Call the GitHub REST API (https://api.github.com by default) with the "
                "server's GITHUB_TOKEN. 'path' is an API path like '/repos/owner/repo' or "
                "'/user'. GET runs directly; POST, PATCH, PUT and DELETE ask the user for "
                "TAK/NIE confirmation first, with 'body' as the JSON payload."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "description": "HTTP method: GET, POST, PATCH, PUT or DELETE.",
                    },
                    "path": {
                        "type": "string",
                        "description": "API path starting with '/', e.g. '/repos/owner/repo'.",
                    },
                    "body": {
                        "type": "string",
                        "description": "JSON body for non-GET requests.",
                    },
                },
                "required": ["method", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vercel_api",
            "description": (
                "Call the Vercel REST API (https://api.vercel.com by default) with the "
                "server's VERCEL_TOKEN, scoped to the configured team when set. 'path' is "
                "an API path like '/v10/projects' or '/v13/deployments'; 'body' is the JSON "
                "payload for non-GET requests. GET runs directly; POST, PATCH, PUT and "
                "DELETE ask the user for TAK/NIE confirmation first."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "method": {
                        "type": "string",
                        "description": "HTTP method: GET, POST, PATCH, PUT or DELETE.",
                    },
                    "path": {
                        "type": "string",
                        "description": "API path starting with '/', e.g. '/v10/projects'.",
                    },
                    "body": {
                        "type": "string",
                        "description": "JSON body for non-GET requests.",
                    },
                },
                "required": ["method", "path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vercel_wait",
            "description": (
                "Wait for a Vercel deployment to finish building: polls its status every "
                "few seconds until READY, ERROR or CANCELED, or until timeout_s passes "
                "(max 900). Returns the final state and the deployment URL."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "deployment_id": {
                        "type": "string",
                        "description": "Deployment id returned by POST /v13/deployments.",
                    },
                    "timeout_s": {
                        "type": "integer",
                        "description": "How long to wait, in seconds (default 300, max 900).",
                    },
                },
                "required": ["deployment_id"],
            },
        },
    },
]

GOLDEN_TOOLS_BLOCK = """TOOLS
- list_files(path="") — list workspace files
- read_file(path, offset=0, limit=2000) — read a text file as numbered lines
- write_file(path, content) — create or overwrite a file
- extract_text(path, pages="") — extract text from PDF/DOCX/XLSX/CSV/TXT
- run_python(path, args="") — run a Python script from the workspace
- clone_repo(url, name="") — clone a public GitHub repository into repos/
- git(repo, args) — run an allowed git subcommand in a cloned repo
- run_build(repo, command, timeout_s=600) — run an allowed build/test command in a cloned repo
- push_repo(repo, branch="") — push a cloned repo to GitHub (asks the user first)
- github_api(method, path, body="") — GitHub REST API call (changes ask the user first)
- vercel_api(method, path, body="") — Vercel REST API call (changes ask the user first)
- vercel_wait(deployment_id, timeout_s=300) — wait for a Vercel deployment to become READY"""


def test_specs_match_previous_snapshot():
    assert json.dumps(tool_specs(), ensure_ascii=False) == json.dumps(
        GOLDEN_SPECS, ensure_ascii=False
    )


def test_prompt_section_unchanged():
    assert prompt_section() == GOLDEN_TOOLS_BLOCK


def test_system_prompt_contains_tools_block():
    assert f"\n\n{GOLDEN_TOOLS_BLOCK}\n\n" in prompts_mod.SYSTEM_PROMPT


def test_registered_names():
    assert list(REGISTRY) == [
        "list_files",
        "read_file",
        "write_file",
        "extract_text",
        "run_python",
        "clone_repo",
        "git",
        "run_build",
        "push_repo",
        "github_api",
        "vercel_api",
        "vercel_wait",
    ]


def test_all_registered_handlers_callable():
    import inspect

    for tdef in REGISTRY.values():
        assert callable(tdef.handler)
        assert inspect.iscoroutinefunction(tdef.handler)
        # Approval gate: None, a static category, or a per-call callable.
        assert tdef.approval is None or isinstance(tdef.approval, str) or callable(tdef.approval)


def test_gated_tools_declare_approval_and_enabled():
    assert REGISTRY["push_repo"].approval == "push"
    assert REGISTRY["push_repo"].enabled is not None
    assert callable(REGISTRY["github_api"].approval)
    assert REGISTRY["github_api"].enabled is not None
    # Read-only GitHub calls are not gated; only changes are.
    assert REGISTRY["github_api"].approval("github_api", {"method": "GET", "path": "/user"}) is None
    assert (
        REGISTRY["github_api"].approval("github_api", {"method": "POST", "path": "/user/repos"})
        == "github"
    )
    # Same contract for the Vercel tools; vercel_wait is a read-only poller.
    assert REGISTRY["vercel_api"].approval("vercel_api", {"method": "GET", "path": "/v10"}) is None
    assert REGISTRY["vercel_api"].approval("vercel_api", {"method": "POST", "path": "/v10"}) == (
        "vercel"
    )
    assert REGISTRY["vercel_wait"].approval is None
    assert REGISTRY["vercel_wait"].enabled is not None


# --- approval questions: human-readable Polish, raw arguments as details ---


def test_approval_question_push_repo():
    assert _approval_question("push_repo", {"repo": "demo"}, "push") == (
        "Pushnąć bieżącą gałąź z repo 'demo' na GitHub?"
    )
    assert _approval_question("push_repo", {"repo": "demo", "branch": "main"}, "push") == (
        "Pushnąć gałąź 'main' z repo 'demo' na GitHub?"
    )


def test_approval_question_api_calls():
    assert _approval_question(
        "github_api", {"method": "DELETE", "path": "/repos/o/r"}, "github"
    ) == "GitHub: usunąć /repos/o/r?"
    assert _approval_question(
        "vercel_api",
        {"method": "POST", "path": "/v10/projects", "body": '{"name": "demo"}'},
        "vercel",
    ) == "Vercel: utworzyć 'demo' /v10/projects?"
    # A body without a JSON 'name' falls back to the bare path.
    assert _approval_question(
        "github_api", {"method": "POST", "path": "/user/repos", "body": "broken"}, "github"
    ) == "GitHub: utworzyć /user/repos?"


def test_approval_details_truncated():
    details = _approval_details("write_file", {"content": "x" * 1000})
    assert details.startswith("write_file(")
    assert details.endswith("...)")  # payload cut mid-string, then the closing paren
    assert len(details) < 500


async def test_dispatch_timeout_is_not_denial(make_cfg, monkeypatch):
    """A None decision (expired) must read differently from False (denied)."""
    import httpx


    monkeypatch.setattr(
        tools_dev,
        "_api_client",
        lambda: httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: httpx.Response(200, text="{}"))
        ),
    )
    cfg = make_cfg(github_token="ghp_test_token_123456")
    ctx = ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)

    async def expire(question: str, details: str) -> bool | None:
        return None

    result = await dispatch(
        "github_api", {"method": "POST", "path": "/user/repos"}, ctx, on_approval=expire
    )
    assert "expired" in result
    assert "did not approve" not in result

"""Registry tests: specs and prompt section must stay byte-identical to the
hand-written originals (the Phase 1 refactor must not move model behavior), plus
the Phase 4 coding tools appended in registration order."""

from __future__ import annotations

import json

import tgagent.prompts as prompts_mod
from tgagent import (
    tools,  # noqa: F401 - import populates the registry
    tools_dev,  # noqa: F401 - import populates the registry
)
from tgagent.tool_registry import REGISTRY, prompt_section, tool_specs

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
]

GOLDEN_TOOLS_BLOCK = """TOOLS
- list_files(path="") — list workspace files
- read_file(path, offset=0, limit=2000) — read a text file as numbered lines
- write_file(path, content) — create or overwrite a file
- extract_text(path, pages="") — extract text from PDF/DOCX/XLSX/CSV/TXT
- run_python(path, args="") — run a Python script from the workspace
- clone_repo(url, name="") — clone a public GitHub repository into repos/
- git(repo, args) — run an allowed git subcommand in a cloned repo
- run_build(repo, command, timeout_s=600) — run an allowed build/test command in a cloned repo"""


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
    ]


def test_all_registered_handlers_callable():
    import inspect

    for tdef in REGISTRY.values():
        assert callable(tdef.handler)
        assert inspect.iscoroutinefunction(tdef.handler)
        assert tdef.approval is None  # reserved for later phases

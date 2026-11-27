"""Agent tool implementations (files, documents, Python sandbox).

Handlers register themselves on the shared registry in tool_registry.py; the specs
and the system-prompt TOOLS block are generated from that registry.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from .extract import extract_text
from .sandbox import run_python, safe_path
from .tool_registry import ToolContext, dispatch, tool

# Re-exports kept for existing callers and tests.
__all__ = ["ToolContext", "dispatch"]

MAX_LIST_ENTRIES = 400
READ_LINE_LIMIT = 2000


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}\n... (truncated)"


def _path_arg(args: dict[str, Any]) -> str:
    return str(args.get("path") or "")


@tool(
    "list_files",
    description=("List files in the workspace (recursive), with sizes and modification times."),
    parameters={
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": ("Optional subdirectory to list, relative to the workspace root."),
            }
        },
        "required": [],
    },
    signature='list_files(path="")',
    prompt_description="list workspace files",
)
async def _tool_list_files(args: dict[str, Any], ctx: ToolContext) -> str:
    def run() -> str:
        root = safe_path(ctx.workspace, _path_arg(args))
        lines: list[str] = []
        for p in sorted(root.rglob("*")):
            if len(lines) >= MAX_LIST_ENTRIES:
                lines.append(f"... (truncated at {MAX_LIST_ENTRIES} entries)")
                break
            if not p.is_file():
                continue
            rel = p.relative_to(ctx.workspace).as_posix()
            stat = p.stat()
            mtime = time.strftime("%Y-%m-%d %H:%M", time.localtime(stat.st_mtime))
            lines.append(f"{rel}\t{stat.st_size} B\t{mtime}")
        return "\n".join(lines) or "(workspace is empty)"

    return await asyncio.to_thread(run)


@tool(
    "read_file",
    description="Read a text file from the workspace as numbered lines.",
    parameters={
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
    signature="read_file(path, offset=0, limit=2000)",
    prompt_description="read a text file as numbered lines",
)
async def _tool_read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    def run() -> str:
        path = safe_path(ctx.workspace, _path_arg(args))
        try:
            offset = max(int(args.get("offset") or 0), 0)
        except (TypeError, ValueError):
            offset = 0
        try:
            limit = min(max(int(args.get("limit") or READ_LINE_LIMIT), 1), READ_LINE_LIMIT)
        except (TypeError, ValueError):
            limit = READ_LINE_LIMIT
        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        picked = lines[offset : offset + limit]
        out = (
            "\n".join(f"{i + offset + 1}: {line}" for i, line in enumerate(picked))
            or "(empty file)"
        )
        if offset + limit < len(lines):
            out += f"\n... ({len(lines) - offset - limit} more lines; use offset={offset + limit})"
        return _truncate(out, ctx.cfg.tool_result_limit)

    return await asyncio.to_thread(run)


@tool(
    "write_file",
    description="Create or overwrite a text file in the workspace.",
    parameters={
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
    signature="write_file(path, content)",
    prompt_description="create or overwrite a file",
)
async def _tool_write_file(args: dict[str, Any], ctx: ToolContext) -> str:
    def run() -> str:
        path = safe_path(ctx.workspace, _path_arg(args))
        content = str(args.get("content") or "")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return f"wrote {len(content)} chars to {path.relative_to(ctx.workspace).as_posix()}"

    return await asyncio.to_thread(run)


@tool(
    "extract_text",
    description=(
        "Extract text from a document (PDF, DOCX, XLSX, CSV, TXT and similar). "
        "For PDFs, 'pages' can select ranges like '1-5,8'."
    ),
    parameters={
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
    signature='extract_text(path, pages="")',
    prompt_description="extract text from PDF/DOCX/XLSX/CSV/TXT",
)
async def _tool_extract_text(args: dict[str, Any], ctx: ToolContext) -> str:
    path = safe_path(ctx.workspace, _path_arg(args))
    pages = str(args.get("pages") or "")
    text = await asyncio.to_thread(extract_text, path, pages, ctx.cfg.tool_result_limit)
    return _truncate(text, ctx.cfg.tool_result_limit)


@tool(
    "run_python",
    description=(
        "Run a Python script that exists in the workspace. Working directory is the "
        "workspace root; stdout/stderr and the exit code are returned."
    ),
    parameters={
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
                "description": ("Optional command-line arguments for the script, as one string."),
            },
        },
        "required": ["path"],
    },
    signature='run_python(path, args="")',
    prompt_description="run a Python script from the workspace",
)
async def _tool_run_python(args: dict[str, Any], ctx: ToolContext) -> str:
    result = await run_python(
        _path_arg(args),
        str(args.get("args") or ""),
        ctx.workspace,
        timeout_s=ctx.cfg.py_timeout_s,
        mem_mb=ctx.cfg.py_mem_mb,
        output_limit=ctx.cfg.tool_result_limit,
    )
    return _truncate(result, ctx.cfg.tool_result_limit)

"""Single source of truth for agent tools: registration, specs, prompt lines, dispatch.

Tools register themselves with the ``@tool`` decorator (see tools.py and
tools_dev.py). ``tool_specs()`` builds the OpenAI function specs, ``prompt_section()``
builds the TOOLS block of the system prompt, and ``dispatch()`` runs a tool by name.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .sandbox import PathOutsideWorkspace


@dataclass
class ToolContext:
    chat_id: int
    workspace: Path
    cfg: Config


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[str]]


@dataclass
class ToolDef:
    name: str
    description: str  # used in the OpenAI function spec
    parameters: dict[str, Any]  # JSON schema of the arguments
    handler: ToolHandler
    signature: str  # e.g. 'run_python(path, args="")' for the prompt line
    prompt_description: str  # short description for the prompt line
    # Approval category ("push" | "github" | "vercel" | ...): when set, the agent
    # loop asks the user to confirm before running this tool. Reserved for now.
    approval: str | None = None
    # When set, the tool is only offered when this predicate holds (e.g. a token
    # is configured). Reserved for now.
    enabled: Callable[[ToolContext], bool] | None = None


REGISTRY: dict[str, ToolDef] = {}


def tool(
    name: str,
    *,
    description: str,
    parameters: dict[str, Any],
    signature: str,
    prompt_description: str,
    approval: str | None = None,
    enabled: Callable[[ToolContext], bool] | None = None,
) -> Callable[[ToolHandler], ToolHandler]:
    """Register a handler under ``name``; returns the handler unchanged."""

    def register(handler: ToolHandler) -> ToolHandler:
        REGISTRY[name] = ToolDef(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            signature=signature,
            prompt_description=prompt_description,
            approval=approval,
            enabled=enabled,
        )
        return handler

    return register


def tool_specs() -> list[dict[str, Any]]:
    """OpenAI function specs for every registered tool, in registration order."""
    return [
        {
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            },
        }
        for t in REGISTRY.values()
    ]


def prompt_section() -> str:
    """The TOOLS block for the system prompt, one line per registered tool."""
    lines = [f"- {t.signature} — {t.prompt_description}" for t in REGISTRY.values()]
    return "TOOLS\n" + "\n".join(lines)


async def dispatch(name: str, args: dict[str, Any], ctx: ToolContext) -> str:
    """Run a tool by name; failures come back as 'ERROR: ...' strings, never as exceptions."""
    try:
        tdef = REGISTRY.get(name)
        if tdef is None:
            return f"ERROR: unknown tool '{name}'"
        return await tdef.handler(args, ctx)
    except (PathOutsideWorkspace, FileNotFoundError, IsADirectoryError, PermissionError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:  # noqa: BLE001 - a tool failure must not crash the agent loop
        return f"ERROR: {type(exc).__name__}: {exc}"

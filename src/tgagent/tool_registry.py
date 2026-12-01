"""Single source of truth for agent tools: registration, specs, prompt lines, dispatch.

Tools register themselves with the ``@tool`` decorator (see tools.py and
tools_dev.py). ``tool_specs()`` builds the OpenAI function specs, ``prompt_section()``
builds the TOOLS block of the system prompt, and ``dispatch()`` runs a tool by name.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .sandbox import PathOutsideWorkspace
from .secrets import redact_secrets


@dataclass
class ToolContext:
    chat_id: int
    workspace: Path
    cfg: Config


ToolHandler = Callable[[dict[str, Any], ToolContext], Awaitable[str]]

# Callback that asks the user (TAK/NIE) whether an operation may run.
ApprovalFn = Callable[[str], Awaitable[bool]]

# Static approval category ("push" | "github" | ...), or a per-call callable
# that inspects (tool name, args) and returns the category or None to allow.
ApprovalCategory = str | Callable[[str, dict[str, Any]], str | None]

_APPROVAL_LABELS = {
    "push": "Git push",
    "github": "GitHub API call",
}


def _approval_text(name: str, args: dict[str, Any], category: str) -> str:
    """Human-readable description shown on the TAK/NIE buttons."""
    label = _APPROVAL_LABELS.get(category, category)
    payload = json.dumps(args, ensure_ascii=False, sort_keys=True)
    if len(payload) > 400:
        payload = payload[:400] + "..."
    return f"{label}: {name}({payload})"


@dataclass
class ToolDef:
    name: str
    description: str  # used in the OpenAI function spec
    parameters: dict[str, Any]  # JSON schema of the arguments
    handler: ToolHandler
    signature: str  # e.g. 'run_python(path, args="")' for the prompt line
    prompt_description: str  # short description for the prompt line
    # When set, the agent loop asks the user to confirm before running this
    # tool: a static category string, or a callable deciding per call.
    approval: ApprovalCategory | None = None
    # When set, the tool is only offered when this predicate holds (e.g. a
    # token is configured).
    enabled: Callable[[ToolContext], bool] | None = None


REGISTRY: dict[str, ToolDef] = {}


def tool(
    name: str,
    *,
    description: str,
    parameters: dict[str, Any],
    signature: str,
    prompt_description: str,
    approval: ApprovalCategory | None = None,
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


def tool_specs(ctx: ToolContext | None = None) -> list[dict[str, Any]]:
    """OpenAI function specs for the enabled tools, in registration order.

    With ``ctx`` given, tools whose ``enabled`` predicate rejects the context
    (e.g. no token configured) are not offered to the model at all.
    """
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
        if ctx is None or t.enabled is None or t.enabled(ctx)
    ]


def prompt_section() -> str:
    """The TOOLS block for the system prompt, one line per registered tool."""
    lines = [f"- {t.signature} — {t.prompt_description}" for t in REGISTRY.values()]
    return "TOOLS\n" + "\n".join(lines)


async def dispatch(
    name: str,
    args: dict[str, Any],
    ctx: ToolContext,
    on_approval: ApprovalFn | None = None,
) -> str:
    """Run a tool by name; failures come back as 'ERROR: ...' strings, never as exceptions.

    Gated tools ask the user first via ``on_approval`` (a description in, a
    boolean out); without an approval channel a gated tool is refused. Every
    result is scrubbed of configured secret values before it returns.
    """
    try:
        tdef = REGISTRY.get(name)
        if tdef is None:
            return f"ERROR: unknown tool '{name}'"
        if tdef.enabled is not None and not tdef.enabled(ctx):
            return f"ERROR: {name} is not configured on this server (missing token/setting)."
        category = tdef.approval(name, args) if callable(tdef.approval) else tdef.approval
        if category is not None:
            if on_approval is None:
                return f"ERROR: {name} requires user confirmation, which is unavailable here."
            if not await on_approval(_approval_text(name, args, category)):
                return "ERROR: the user did not approve this operation."
        result = await tdef.handler(args, ctx)
        return redact_secrets(result, ctx.cfg.secret_values())
    except (PathOutsideWorkspace, FileNotFoundError, IsADirectoryError, PermissionError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:  # noqa: BLE001 - a tool failure must not crash the agent loop
        return f"ERROR: {type(exc).__name__}: {exc}"

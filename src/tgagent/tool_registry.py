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

# Callback that asks the user (TAK/NIE) whether an operation may run:
# (question, details) in; True (yes) / False (no) / None (no answer in time) out.
ApprovalFn = Callable[[str, str], Awaitable[bool | None]]

# Static approval category ("push" | "github" | ...), or a per-call callable
# that inspects (tool name, args) and returns the category or None to allow.
ApprovalCategory = str | Callable[[str, dict[str, Any]], str | None]

_APPROVAL_LABELS = {
    "push": "Git push",
    "github": "GitHub API call",
    "vercel": "Vercel API call",
}

# Polish verbs for the approval question, keyed by HTTP method.
_METHOD_VERBS_PL = {
    "POST": "utworzyć",
    "PATCH": "zmienić",
    "PUT": "ustawić",
    "DELETE": "usunąć",
}


def _body_name(args: dict[str, Any]) -> str:
    """The 'name' field of a JSON body, when present (e.g. a new repo/project)."""
    try:
        body = json.loads(args.get("body") or "")
    except ValueError:
        return ""
    if isinstance(body, dict) and isinstance(body.get("name"), str):
        return body["name"]
    return ""


def _approval_question(name: str, args: dict[str, Any], category: str) -> str:
    """A short, human-readable Polish question shown above the TAK/NIE buttons."""
    if name == "push_repo":
        repo = str(args.get("repo") or "?")
        branch = str(args.get("branch") or "")
        target = f"gałąź '{branch}'" if branch else "bieżącą gałąź"
        return f"Pushnąć {target} z repo '{repo}' na GitHub?"
    if name in ("github_api", "vercel_api"):
        host = "GitHub" if name == "github_api" else "Vercel"
        method = str(args.get("method") or "GET").strip().upper()
        path = str(args.get("path") or "?")
        verb = _METHOD_VERBS_PL.get(method, "wykonać")
        named = _body_name(args)
        what = f" '{named}'" if named else ""
        return f"{host}: {verb}{what} {path}?"
    label = _APPROVAL_LABELS.get(category, category)
    return f"{label}: wykonać?"


def _approval_details(name: str, args: dict[str, Any]) -> str:
    """The raw arguments, shown behind the SZCZEGÓŁY button."""
    payload = json.dumps(args, ensure_ascii=False, sort_keys=True)
    if len(payload) > 400:
        payload = payload[:400] + "..."
    return f"{name}({payload})"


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

    Gated tools ask the user first via ``on_approval`` (a question and its raw
    details in, a decision out); without an approval channel a gated tool is
    refused. Every result is scrubbed of configured secret values before it
    returns.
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
            decision = await on_approval(
                _approval_question(name, args, category), _approval_details(name, args)
            )
            if decision is None:
                return (
                    "ERROR: the confirmation expired before the user answered. Tell the "
                    "user which action expired and offer to repeat it when they are back."
                )
            if decision is False:
                return "ERROR: the user did not approve this operation."
        result = await tdef.handler(args, ctx)
        return redact_secrets(result, ctx.cfg.secret_values())
    except (PathOutsideWorkspace, FileNotFoundError, IsADirectoryError, PermissionError) as exc:
        return f"ERROR: {exc}"
    except Exception as exc:  # noqa: BLE001 - a tool failure must not crash the agent loop
        return f"ERROR: {type(exc).__name__}: {exc}"

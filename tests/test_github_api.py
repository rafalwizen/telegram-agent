"""Tests for the github_api tool: host pinning, approval gating, redaction.

All HTTP goes through httpx.MockTransport — no network. The approval channel is
a plain async callable standing in for the TAK/NIE buttons.
"""

from __future__ import annotations

import httpx
import pytest

from tgagent import (
    tools,  # noqa: F401 - imported before tools_dev: canonical registry order
    tools_dev,
)
from tgagent.tool_registry import ToolContext, dispatch, tool_specs

TOKEN = "ghp_test_token_123456"


@pytest.fixture
def ctx(make_cfg) -> ToolContext:
    cfg = make_cfg(github_token=TOKEN)
    return ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)


def _mock_transport(monkeypatch, handler) -> list[httpx.Request]:
    """Route all github_api HTTP through a MockTransport; records requests."""
    seen: list[httpx.Request] = []

    def recording_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(recording_handler), timeout=5.0)

    monkeypatch.setattr(tools_dev, "_api_client", factory)
    return seen


async def _approve(question: str, details: str = "") -> bool:
    return True


async def _deny(question: str, details: str = "") -> bool:
    return False


# --- GET: runs directly, no confirmation ---


async def test_get_runs_without_approval(ctx, monkeypatch):
    seen = _mock_transport(
        monkeypatch, lambda request: httpx.Response(200, text='{"login": "octo"}')
    )
    result = await dispatch(
        "github_api", {"method": "GET", "path": "/user"}, ctx, on_approval=_deny
    )
    assert result.startswith("HTTP 200")
    assert "octo" in result
    assert len(seen) == 1
    assert str(seen[0].url) == "https://api.github.com/user"
    assert seen[0].headers["Authorization"] == f"Bearer {TOKEN}"
    assert seen[0].headers["X-GitHub-Api-Version"] == "2022-11-28"


async def test_get_normalizes_lowercase_method(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="{}"))
    result = await dispatch("github_api", {"method": "get", "path": "/zen"}, ctx)
    assert result.startswith("HTTP 200")
    assert seen[0].method == "GET"


# --- non-GET: gated by approval ---


async def test_post_requires_approval_and_sends_body(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(201, text='{"id": 1}'))
    questions: list[tuple[str, str]] = []

    async def approve(question: str, details: str) -> bool:
        questions.append((question, details))
        return True

    result = await dispatch(
        "github_api",
        {"method": "POST", "path": "/user/repos", "body": '{"name": "demo"}'},
        ctx,
        on_approval=approve,
    )
    assert result.startswith("HTTP 201")
    assert len(questions) == 1
    question, details = questions[0]
    # The question is human-readable and names the object from the JSON body.
    assert question == "GitHub: utworzyć 'demo' /user/repos?"
    # The raw arguments ride along as the SZCZEGÓŁY payload, token-free.
    assert details.startswith("github_api(")
    assert "/user/repos" in details
    assert TOKEN not in question and TOKEN not in details
    assert seen[0].method == "POST"
    assert seen[0].content == b'{"name": "demo"}'


async def test_denied_post_never_sends(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(201, text="{}"))
    result = await dispatch(
        "github_api", {"method": "POST", "path": "/user/repos", "body": "{}"}, ctx,
        on_approval=_deny,
    )
    assert "did not approve" in result
    assert seen == []  # no request left the process


async def test_post_without_approval_channel_is_refused(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: httpx.Response(201, text="{}"))
    result = await dispatch("github_api", {"method": "POST", "path": "/user/repos"}, ctx)
    assert "requires user confirmation" in result


# --- validation ---


async def test_rejects_bad_method(ctx):
    result = await dispatch("github_api", {"method": "HEAD", "path": "/user"}, ctx)
    assert result.startswith("ERROR:")
    assert "method must be" in result


async def test_get_with_body_is_rejected(ctx):
    result = await dispatch(
        "github_api", {"method": "GET", "path": "/user", "body": "x"}, ctx
    )
    assert "GET requests take no body" in result


@pytest.mark.parametrize(
    "path",
    [
        "user",  # no leading slash
        "/user?a b",  # space inside
        "https://evil.com/user",  # absolute URL injection
        "//evil.com/user",  # protocol-relative escape
        "/repos/../config",  # traversal
        "",  # empty
    ],
)
async def test_rejects_bad_paths(ctx, path):
    result = await dispatch("github_api", {"method": "GET", "path": path}, ctx)
    assert result.startswith("ERROR:")
    assert "path" in result


async def test_query_strings_are_allowed(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="[]"))
    await dispatch("github_api", {"method": "GET", "path": "/repos?per_page=2"}, ctx)
    assert str(seen[0].url) == "https://api.github.com/repos?per_page=2"


# --- secrets and disabled state ---


async def test_token_is_redacted_from_response(ctx, monkeypatch):
    # A hostile API response echoing the token must not reach the model.
    _mock_transport(monkeypatch, lambda request: httpx.Response(200, text=f"leak {TOKEN}"))
    result = await dispatch("github_api", {"method": "GET", "path": "/user"}, ctx)
    assert TOKEN not in result
    assert "leak ***" in result


async def test_network_error_is_reported(ctx, monkeypatch):
    def raiser(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    def factory() -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(raiser), timeout=5.0)

    monkeypatch.setattr(tools_dev, "_api_client", factory)
    result = await dispatch("github_api", {"method": "GET", "path": "/user"}, ctx)
    assert result.startswith("ERROR:")
    assert "request failed" in result


async def test_disabled_without_token(make_cfg):
    cfg = make_cfg()  # no github_token
    ctx = ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)
    result = await dispatch("github_api", {"method": "GET", "path": "/user"}, ctx)
    assert "not configured" in result


async def test_disabled_tools_not_offered_in_specs(make_cfg):
    cfg_off = make_cfg()  # no token
    ctx_off = ToolContext(chat_id=1, workspace=cfg_off.workspace_dir, cfg=cfg_off)
    names_off = [t["function"]["name"] for t in tool_specs(ctx_off)]
    assert "github_api" not in names_off
    assert "push_repo" not in names_off
    assert "run_python" in names_off  # ungated tools unaffected

    cfg_on = make_cfg(github_token=TOKEN)
    ctx_on = ToolContext(chat_id=1, workspace=cfg_on.workspace_dir, cfg=cfg_on)
    names_on = [t["function"]["name"] for t in tool_specs(ctx_on)]
    assert "github_api" in names_on
    assert "push_repo" in names_on

    # Without a context every registered tool is listed (prompt/spec snapshot).
    names_all = [t["function"]["name"] for t in tool_specs()]
    assert "github_api" in names_all

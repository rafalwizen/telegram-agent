"""Tests for the Vercel tools: host pinning, approval gating, deploy polling.

All HTTP goes through httpx.MockTransport — no network. The approval channel is
a plain async callable standing in for the TAK/NIE buttons.
"""

from __future__ import annotations

import httpx
import pytest

from tgagent import (
    tools as _tools_module,  # noqa: F401 - imported before tools_dev: registry order
)
from tgagent import (
    tools_dev,
)
from tgagent.tool_registry import ToolContext, dispatch, tool_specs

TOKEN = "vercel_tok_1234567890"
TEAM = "team_abc123"


@pytest.fixture
def ctx(make_cfg) -> ToolContext:
    cfg = make_cfg(vercel_token=TOKEN, vercel_team_id=TEAM)
    return ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)


def _mock_transport(monkeypatch, handler) -> list[httpx.Request]:
    """Route all Vercel HTTP through a MockTransport; records requests."""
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


# --- vercel_api ---


async def test_get_runs_without_approval_and_scopes_team(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="{}"))
    result = await dispatch(
        "vercel_api", {"method": "GET", "path": "/v9/projects"}, ctx, on_approval=_deny
    )
    assert result.startswith("HTTP 200")
    assert len(seen) == 1
    assert str(seen[0].url) == "https://api.vercel.com/v9/projects?teamId=team_abc123"
    assert seen[0].headers["Authorization"] == f"Bearer {TOKEN}"


async def test_get_without_team_omits_param(make_cfg, monkeypatch):
    cfg = make_cfg(vercel_token=TOKEN)  # no team id
    ctx = ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="{}"))
    await dispatch("vercel_api", {"method": "GET", "path": "/v10/projects"}, ctx)
    assert "teamId" not in str(seen[0].url)


async def test_post_requires_approval_and_sends_body(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(201, text='{"id": "p1"}'))
    questions: list[tuple[str, str]] = []

    async def approve(question: str, details: str) -> bool:
        questions.append((question, details))
        return True

    result = await dispatch(
        "vercel_api",
        {"method": "POST", "path": "/v10/projects", "body": '{"name": "demo"}'},
        ctx,
        on_approval=approve,
    )
    assert result.startswith("HTTP 201")
    assert len(questions) == 1
    question, details = questions[0]
    assert question == "Vercel: utworzyć 'demo' /v10/projects?"
    assert details.startswith("vercel_api(")
    assert TOKEN not in question and TOKEN not in details
    assert seen[0].method == "POST"
    assert seen[0].content == b'{"name": "demo"}'
    assert "teamId=team_abc123" in str(seen[0].url)


async def test_denied_post_never_sends(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(201, text="{}"))
    result = await dispatch(
        "vercel_api", {"method": "POST", "path": "/v10/projects", "body": "{}"}, ctx,
        on_approval=_deny,
    )
    assert "did not approve" in result
    assert seen == []


async def test_expired_approval_reports_expiry(ctx, monkeypatch):
    seen = _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="{}"))

    async def expire(question: str, details: str) -> bool | None:
        return None

    result = await dispatch(
        "vercel_api",
        {"method": "DELETE", "path": "/v13/deployments/dpl_1"},
        ctx,
        on_approval=expire,
    )
    # A timeout is not a denial: the model must offer to repeat the action.
    assert "expired" in result
    assert "did not approve" not in result
    assert seen == []


async def test_invalid_method_is_rejected_not_gated(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: httpx.Response(200, text="{}"))
    result = await dispatch(
        "vercel_api", {"method": "HEAD", "path": "/v10/projects"}, ctx, on_approval=_approve
    )
    assert "method must be" in result  # validation, never a confirmation prompt


async def test_rejects_url_injection(ctx):
    for path in ("v10/projects", "https://evil.com/x", "//evil.com/x", "/a/../b", "/a b"):
        result = await dispatch("vercel_api", {"method": "GET", "path": path}, ctx)
        assert result.startswith("ERROR:"), path


async def test_token_redacted_from_response(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: httpx.Response(200, text=f"leak {TOKEN}"))
    result = await dispatch("vercel_api", {"method": "GET", "path": "/user"}, ctx)
    assert TOKEN not in result
    assert "leak ***" in result


async def test_disabled_without_token(make_cfg):
    cfg = make_cfg()  # no vercel_token
    ctx = ToolContext(chat_id=1, workspace=cfg.workspace_dir, cfg=cfg)
    result = await dispatch("vercel_api", {"method": "GET", "path": "/v10/projects"}, ctx)
    assert "not configured" in result
    result = await dispatch("vercel_wait", {"deployment_id": "dpl_1"}, ctx)
    assert "not configured" in result
    names = [t["function"]["name"] for t in tool_specs(ctx)]
    assert "vercel_api" not in names
    assert "vercel_wait" not in names
    assert "run_python" in names


# --- vercel_wait ---


def _wait_response(state: str, url: str = "demo.vercel.app") -> str:
    return httpx.Response(200, json={"readyState": state, "url": url})


async def test_wait_ready_immediately(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: _wait_response("READY"))
    result = await dispatch("vercel_wait", {"deployment_id": "dpl_abc"}, ctx)
    assert result == "Deployment is READY. URL: https://demo.vercel.app"


async def test_wait_polls_until_ready(ctx, monkeypatch):
    states = iter(["BUILDING", "BUILDING", "READY"])

    def handler(request: httpx.Request) -> httpx.Response:
        return _wait_response(next(states))

    _mock_transport(monkeypatch, handler)
    monkeypatch.setattr(tools_dev, "VERCEL_POLL_INTERVAL_S", 0.01)
    result = await dispatch(
        "vercel_wait", {"deployment_id": "dpl_abc", "timeout_s": 10}, ctx
    )
    assert "READY" in result


async def test_wait_reports_error_state(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: _wait_response("ERROR"))
    result = await dispatch("vercel_wait", {"deployment_id": "dpl_abc"}, ctx)
    assert result == "Deployment is ERROR. URL: https://demo.vercel.app"


async def test_wait_times_out(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: _wait_response("BUILDING"))
    monkeypatch.setattr(tools_dev, "VERCEL_POLL_INTERVAL_S", 0.01)
    result = await dispatch(
        "vercel_wait", {"deployment_id": "dpl_abc", "timeout_s": 1}, ctx
    )
    assert result.startswith("ERROR:")
    assert "BUILDING" in result


async def test_wait_rejects_bad_deployment_id(ctx):
    for bad in ("", "../x", "a/b", "dpl abc"):
        result = await dispatch("vercel_wait", {"deployment_id": bad}, ctx)
        assert result.startswith("ERROR:"), bad


async def test_wait_reports_http_error(ctx, monkeypatch):
    _mock_transport(monkeypatch, lambda request: httpx.Response(404, text="not found"))
    result = await dispatch("vercel_wait", {"deployment_id": "dpl_gone"}, ctx)
    assert result.startswith("HTTP 404")

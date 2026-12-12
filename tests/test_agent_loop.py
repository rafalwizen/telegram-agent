"""Tests for the agent tool-calling loop, using a fake GLM client."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tgagent import (
    tools as _tools_module,  # noqa: F401 - imported before tools_dev: registry order
)
from tgagent import (
    tools_dev,
)
from tgagent.agent import Agent, AgentError
from tgagent.glm_client import GLMError
from tgagent.history import History


class FakeGLM:
    """Duck-typed stand-in for GLMClient that replays scripted responses."""

    def __init__(self, responses: list) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[list[dict], str | None, list | None]] = []
        self.vision_calls: list[tuple[str, list[dict], list[str]]] = []

    async def chat(self, messages, *, model=None, tools=None, max_tokens=4000):
        self.calls.append(([dict(m) for m in messages], model, tools))
        return self._responses.pop(0)

    async def vision_chat(self, system, messages, image_data_urls):
        self.vision_calls.append((system, [dict(m) for m in messages], list(image_data_urls)))
        return "A blue rectangle."


def _message(content=None, tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls)


def _tool_call(call_id: str, name: str, arguments: dict | str):
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=raw))


async def test_tool_round_trip(tmp_path: Path, make_cfg):
    cfg = make_cfg(max_tool_iters=4)
    fake = FakeGLM(
        [
            _message(
                tool_calls=[
                    _tool_call(
                        "c1", "write_file", {"path": "scripts/hi.py", "content": "print('hi')"}
                    )
                ]
            ),
            _message(tool_calls=[_tool_call("c2", "run_python", {"path": "scripts/hi.py"})]),
            _message(content="The script ran and printed 'hi'."),
        ]
    )
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "write and run a script that prints hi")
    finally:
        history.close()

    assert out == "The script ran and printed 'hi'."
    assert (cfg.workspace_dir / "scripts" / "hi.py").exists()
    # Second model call saw the tool result for the write, third saw the run output.
    second_messages, _, _ = fake.calls[1]
    write_result = next(m for m in second_messages if m["role"] == "tool")
    assert "wrote" in write_result["content"]
    third_messages, _, _ = fake.calls[2]
    run_result = [m for m in third_messages if m["role"] == "tool"][-1]
    assert "exit_code=0" in run_result["content"]


async def test_invalid_json_arguments(tmp_path: Path, make_cfg):
    cfg = make_cfg(max_tool_iters=4)
    fake = FakeGLM(
        [
            _message(tool_calls=[_tool_call("c1", "read_file", '{"path": broken json')]),
            _message(content="Recovered."),
        ]
    )
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "read something")
    finally:
        history.close()

    assert out == "Recovered."
    second_messages, _, _ = fake.calls[1]
    tool_result = next(m for m in second_messages if m["role"] == "tool")
    assert "ERROR" in tool_result["content"]


async def test_max_iterations_returns_notice(tmp_path: Path, make_cfg):
    cfg = make_cfg(max_tool_iters=2)
    # The model never stops asking for tools.
    endless_tool_call = _message(tool_calls=[_tool_call("c1", "list_files", {})])
    fake = FakeGLM([endless_tool_call, endless_tool_call, endless_tool_call])
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "loop forever")
    finally:
        history.close()

    assert "tool-use limit" in out
    # The GLM client was called exactly max_tool_iters times.
    assert len(fake.calls) == 2


async def test_turn_budget_stops_offering_tools(tmp_path: Path, make_cfg):
    # Small budget: after the first (large) tool round the agent must wrap up.
    cfg = make_cfg(max_tool_iters=10, turn_token_budget=700)
    big_write = _tool_call("c1", "write_file", {"path": "big.txt", "content": "x" * 4000})
    fake = FakeGLM(
        [
            _message(tool_calls=[big_write]),
            _message(content="Wrapped up as instructed."),
        ]
    )
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "write a big file")
    finally:
        history.close()

    assert out == "Wrapped up as instructed."
    assert len(fake.calls) == 2
    # The wrap-up call was made without tools offered.
    _, _, tools_offered = fake.calls[1]
    assert tools_offered is None
    # The budget note reached the model as the last message.
    second_messages, _, _ = fake.calls[1]
    assert "budget reached" in second_messages[-1]["content"]


async def test_digest_written_after_tool_turn(tmp_path: Path, make_cfg):
    cfg = make_cfg(max_tool_iters=4)
    fake = FakeGLM(
        [
            _message(
                tool_calls=[
                    _tool_call(
                        "c1", "write_file", {"path": "scripts/hi.py", "content": "print('hi')"}
                    )
                ]
            ),
            _message(content="Done."),
        ]
    )
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        await agent.handle_turn(1, "write a script")
        digests = history.recent_digests(1, budget_tokens=1000)
    finally:
        history.close()

    assert len(digests) == 1
    assert "write_file" in digests[0]
    # The next turn's context carries the digest inside the system message.
    history = History(tmp_path / "bot.db")
    try:
        messages = history.build_context(1, "SYSTEM", budget_tokens=1000)
    finally:
        history.close()
    assert "write_file" in messages[0]["content"]


async def test_plain_answer_without_tools(tmp_path: Path, make_cfg):
    cfg = make_cfg()
    fake = FakeGLM([_message(content="Just an answer.")])
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "hi")
    finally:
        history.close()

    assert out == "Just an answer."
    assert len(fake.calls) == 1


async def test_image_turn_uses_vision_chat(tmp_path: Path, make_cfg):
    from PIL import Image

    cfg = make_cfg()
    image = cfg.workspace_dir / "photo.png"
    image.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (60, 40), (10, 120, 200)).save(image, format="PNG")

    fake = FakeGLM([])
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "what is this?", image_paths=[image])
    finally:
        history.close()

    assert out == "A blue rectangle."
    # The text/tool endpoint was not used for the image turn.
    assert fake.calls == []
    assert len(fake.vision_calls) == 1
    system, messages, urls = fake.vision_calls[0]
    assert system  # non-empty system prompt
    assert messages[-1]["role"] == "user"
    assert messages[-1]["content"] == "what is this?"
    assert len(urls) == 1
    assert urls[0].startswith("data:image/jpeg;base64,")


class _RaisingGLM:
    def __init__(self, error: GLMError) -> None:
        self._error = error

    async def chat(self, messages, *, model=None, tools=None, max_tokens=4000):
        raise self._error


async def test_balance_error_gets_friendly_message(tmp_path: Path, make_cfg):
    glm = _RaisingGLM(
        GLMError(
            "Error code: 429 - {'error': {'code': '1113',"
            " 'message': 'Insufficient balance or no resource package. Please recharge.'}}"
        )
    )
    history = History(tmp_path / "bot.db")
    agent = Agent(make_cfg(), glm, history)
    try:
        with pytest.raises(AgentError, match="balance"):
            await agent.handle_turn(1, "hello")
    finally:
        history.close()


async def test_window_limit_gets_friendly_message(tmp_path: Path, make_cfg):
    glm = _RaisingGLM(GLMError("Error code: 429 - usage limit reached for the 5-hour window"))
    history = History(tmp_path / "bot.db")
    agent = Agent(make_cfg(), glm, history)
    try:
        with pytest.raises(AgentError, match="5-hour window"):
            await agent.handle_turn(1, "hello")
    finally:
        history.close()


# --- gated tools: the approval flow through the agent loop ---

_GH_TOKEN = "ghp_test_token_123456"


def _mock_github(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        tools_dev,
        "_api_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(recording), timeout=5.0),
    )
    return seen


async def test_gated_tool_approved_runs(tmp_path: Path, make_cfg, monkeypatch):
    seen = _mock_github(monkeypatch, lambda request: httpx.Response(201, text='{"id": 7}'))
    cfg = make_cfg(github_token=_GH_TOKEN)
    fake = FakeGLM(
        [
            _message(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "github_api",
                        {
                            "method": "POST",
                            "path": "/user/repos",
                            "body": '{"name": "demo"}',
                        },
                    )
                ]
            ),
            _message(content="Created the repo."),
        ]
    )
    approvals: list[str] = []

    async def on_approval(question: str, details: str) -> bool:
        approvals.append(question)
        return True

    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "create a repo called demo", on_approval=on_approval)
    finally:
        history.close()

    assert out == "Created the repo."
    # The user was asked exactly once, with a human-readable question.
    assert len(approvals) == 1
    assert "GitHub" in approvals[0]
    assert "demo" in approvals[0]
    assert _GH_TOKEN not in approvals[0]
    assert seen[0].method == "POST"
    # The tool result reached the model on the next call.
    second_messages, _, _ = fake.calls[1]
    tool_result = next(m for m in second_messages if m["role"] == "tool")
    assert "HTTP 201" in tool_result["content"]


async def test_gated_tool_declined_reports_error_to_model(tmp_path: Path, make_cfg, monkeypatch):
    _mock_github(monkeypatch, lambda request: httpx.Response(200, text="{}"))
    cfg = make_cfg(github_token=_GH_TOKEN)
    fake = FakeGLM(
        [
            _message(
                tool_calls=[
                    _tool_call("c1", "github_api", {"method": "DELETE", "path": "/repos/o/r"})
                ]
            ),
            _message(content="Okay, leaving it alone."),
        ]
    )

    async def deny(question: str, details: str) -> bool:
        return False

    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(1, "delete that repo", on_approval=deny)
    finally:
        history.close()

    assert out == "Okay, leaving it alone."
    second_messages, _, _ = fake.calls[1]
    tool_result = next(m for m in second_messages if m["role"] == "tool")
    assert "did not approve" in tool_result["content"]


async def test_disabled_gated_tools_not_offered(tmp_path: Path, make_cfg):
    cfg = make_cfg()  # no GITHUB_TOKEN configured
    fake = FakeGLM([_message(content="Hi.")])
    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        await agent.handle_turn(1, "hi")
    finally:
        history.close()

    _, _, tools_offered = fake.calls[0]
    names = [t["function"]["name"] for t in tools_offered]
    assert "github_api" not in names
    assert "push_repo" not in names
    assert "write_file" in names  # ungated tools are unaffected


# --- end to end: commit -> push (TAK) -> deploy (TAK) -> wait READY ---

_VC_TOKEN = "vercel_tok_1234567890"
_GIT_BINARY = shutil.which("git")

needs_git = pytest.mark.skipif(_GIT_BINARY is None, reason="git binary not available")


def _mock_vercel(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        tools_dev,
        "_api_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(recording), timeout=5.0),
    )
    return seen


@needs_git
async def test_e2e_commit_push_deploy_flow(tmp_path: Path, make_cfg, monkeypatch):
    """One agent turn: edit, commit, TAK-push, TAK-deploy, wait for READY."""
    # A bare origin the push can land in, standing in for GitHub.
    bare = tmp_path / "origin.git"
    subprocess.run([_GIT_BINARY, "init", "--bare", "-q", str(bare)], check=True)

    cfg = make_cfg(github_token=_GH_TOKEN, vercel_token=_VC_TOKEN, max_tool_iters=8)
    repo_dir = cfg.workspace_dir / "repos" / "demo"
    subprocess.run([_GIT_BINARY, "clone", "-q", str(bare), str(repo_dir)], check=True)
    # The clone has no commits yet (bare repo is empty): give it a root commit
    # so push_repo has a HEAD to push.
    (repo_dir / ".gitkeep").write_text("", encoding="utf-8")
    subprocess.run([_GIT_BINARY, "add", "."], cwd=repo_dir, check=True)
    subprocess.run(
        [_GIT_BINARY, "-c", "user.email=t@t.invalid", "-c", "user.name=t", "commit", "-q",
         "-m", "root"],
        cwd=repo_dir,
        check=True,
    )

    # Vercel API: project link (POST), then a READY deployment (GET from vercel_wait).
    seen = _mock_vercel(
        monkeypatch,
        lambda request: (
            httpx.Response(200, json={"readyState": "READY", "url": "demo.vercel.app"})
            if request.method == "GET"
            else httpx.Response(201, json={"id": "dpl_1"})
        ),
    )
    monkeypatch.setattr(tools_dev, "VERCEL_POLL_INTERVAL_S", 0.01)

    fake = FakeGLM(
        [
            _message(
                tool_calls=[
                    _tool_call(
                        "c1",
                        "git",
                        {"repo": "demo", "args": 'commit --allow-empty -m "add site" -q'},
                    )
                ]
            ),
            _message(tool_calls=[_tool_call("c2", "push_repo", {"repo": "demo", "branch": ""})]),
            _message(
                tool_calls=[
                    _tool_call(
                        "c3",
                        "vercel_api",
                        {
                            "method": "POST",
                            "path": "/v10/projects",
                            "body": '{"name": "demo"}',
                        },
                    )
                ]
            ),
            _message(
                tool_calls=[_tool_call("c4", "vercel_wait", {"deployment_id": "dpl_1"})]
            ),
            _message(content="Deployed at https://demo.vercel.app"),
        ]
    )
    decisions: list[str] = []

    async def approve_everything(question: str, details: str) -> bool:
        decisions.append(question)
        return True

    history = History(tmp_path / "bot.db")
    agent = Agent(cfg, fake, history)
    try:
        out = await agent.handle_turn(
            1, "commit, push and deploy demo", on_approval=approve_everything
        )
    finally:
        history.close()

    assert out == "Deployed at https://demo.vercel.app"
    # Two confirmations: the push and the Vercel project link.
    assert len(decisions) == 2
    assert "Pushnąć" in decisions[0]
    assert "Vercel" in decisions[1]
    # The push really landed in the bare origin.
    refs = subprocess.run(
        [_GIT_BINARY, "-C", str(bare), "log", "--all", "--oneline"],
        capture_output=True,
        text=True,
    ).stdout
    assert "root" in refs
    # The Vercel calls hit the mocked API: project link + deployment wait.
    assert seen[0].method == "POST"
    assert seen[0].url.path == "/v10/projects"
    assert any(r.method == "GET" and r.url.path == "/v13/deployments/dpl_1" for r in seen)
    # Neither token leaked into any approval text.
    assert all(_GH_TOKEN not in d and _VC_TOKEN not in d for d in decisions)

"""Wiring guarantees that single-module unit tests cannot see."""

from __future__ import annotations

from tgagent.agent import Agent
from tgagent.bot import build_application
from tgagent.glm_client import GLMClient
from tgagent.history import History


def test_updates_processed_concurrently(make_cfg, tmp_path):
    """The Application must process updates concurrently.

    Handlers await user input (TAK/NIE buttons) or run long agent turns; the
    follow-up update — the very button press a handler waits for, or /stop
    during a build — must not sit in the queue behind them. PTB's default
    sequential processing deadlocks exactly there (the approval then always
    times out as NIE), so concurrent updates are a wiring-level requirement.
    """
    cfg = make_cfg()
    history = History(tmp_path / "bot.db")
    glm = GLMClient(cfg)
    agent = Agent(cfg, glm, history)
    application = build_application(cfg, agent, history, glm)
    assert application.concurrent_updates > 1

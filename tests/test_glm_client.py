"""Tests for GLM client helpers (quota detection, max_tokens plumbing)."""

from __future__ import annotations

from types import SimpleNamespace

from tgagent.glm_client import GLMClient, is_quota_error


def test_balance_error_is_quota():
    assert is_quota_error(
        "Error code: 429 - {'error': {'code': '1113',"
        " 'message': 'Insufficient balance or no resource package. Please recharge.'}}"
    )


def test_window_limit_is_quota():
    assert is_quota_error("Usage limit reached for the current 5-hour window")
    assert is_quota_error("prompt quota exceeded for this account")


def test_transient_errors_are_not_quota():
    assert not is_quota_error("Error code: 429 - too many requests, slow down")
    assert not is_quota_error("Error code: 500 - internal server error")
    assert not is_quota_error("connection reset by peer")


async def test_chat_uses_configured_max_tokens(make_cfg):
    cfg = make_cfg(glm_max_tokens=2048)
    client = GLMClient(cfg)
    captured: dict = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))]
            )

    # Replace the OpenAI client with a stub; no network is touched.
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    message = await client.chat([{"role": "user", "content": "hi"}])
    assert message.content == "ok"
    assert captured["max_tokens"] == 2048


async def test_chat_explicit_max_tokens_wins(make_cfg):
    cfg = make_cfg(glm_max_tokens=2048)
    client = GLMClient(cfg)
    captured: dict = {}

    class FakeCompletions:
        async def create(self, **kwargs):
            captured.update(kwargs)
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=None))]
            )

    client._client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    await client.chat([{"role": "user", "content": "hi"}], max_tokens=99)
    assert captured["max_tokens"] == 99

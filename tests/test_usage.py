"""Tests for the /usage command's Z.ai monitor client.

All HTTP goes through httpx.MockTransport — no network. The payload field
names are defensive (Z.ai may reshape them), so tests cover both recognized
shapes and the unrecognized-payload fallback.
"""

from __future__ import annotations

import httpx
import pytest

from tgagent import usage
from tgagent.config import Config

KEY = "test-key"


def _mock(monkeypatch, handler) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    monkeypatch.setattr(
        usage,
        "_client",
        lambda: httpx.AsyncClient(transport=httpx.MockTransport(recording), timeout=5.0),
    )
    return seen


def _cfg(make_cfg) -> Config:
    return make_cfg(glm_api_key=KEY)


async def test_fetch_usage_reports_window_and_history(tmp_path, make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "quota/limit" in str(request.url):
            return httpx.Response(
                200,
                json={"data": {"usedTokens": 2_800_000, "totalTokens": 12_000_000}},
            )
        return httpx.Response(
            200,
            json={"data": [{"prompts": 412, "tokens": 45_000_000}]},
        )

    seen = _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "⚡ 5h window: 23% (2.8M / 12.0M tokens)" in report
    assert "📊 7/30 days (aggregated): 412 prompts, 45.0M tokens" in report
    # Both monitor endpoints called, with the API key as Bearer.
    assert len(seen) == 2
    assert all(r.headers["Authorization"] == f"Bearer {KEY}" for r in seen)
    assert seen[0].url.host == "api.z.ai"


async def test_fetch_usage_flat_payload_and_reset(tmp_path, make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "quota/limit" in str(request.url):
            return httpx.Response(
                200,
                json={"used": 146_00, "limit": 1_000_000, "resetAt": "2026-12-06T12:00:00Z"},
            )
        return httpx.Response(200, json={})

    _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    # Flat fields are recognized too; a reset timestamp rides along when present.
    assert "⚡ 5h window: 1% (14.6K / 1.0M tokens)" in report
    assert "⏳ Reset: 2026-12-06T12:00:00Z" in report


async def test_fetch_usage_unrecognized_payload_shown_raw(tmp_path, make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "quota/limit" in str(request.url):
            return httpx.Response(200, json={"surprise": True})
        return httpx.Response(200, json={"weird": 1})

    _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    # Unknown shapes degrade to a raw dump instead of crashing.
    assert "unrecognized payload" in report
    assert "surprise" in report


async def test_fetch_usage_http_error_is_friendly(tmp_path, make_cfg, monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(401, text="unauthorized"))
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert report.startswith("⚠️ Z.ai monitor unreachable:")


async def test_fetch_usage_never_leaks_key(tmp_path, make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if "quota/limit" in str(request.url):
            # The payload echoes back the Authorization header value.
            return httpx.Response(200, json={"data": {"usedTokens": 1, "totalTokens": 100,
                                                      "echo": request.headers["Authorization"]}})
        return httpx.Response(200, json={})

    _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert KEY not in report


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (146_000, "146.0K"),
        (2_800_000, "2.8M"),
        (999, "999"),
    ],
)
def test_fmt_compact_numbers(value: float, expected: str):
    assert usage._fmt(value) == expected

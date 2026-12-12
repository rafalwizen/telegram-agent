"""Tests for the /usage command's Z.ai monitor client.

All HTTP goes through httpx.MockTransport — no network. The payload shape
follows the official zai-usage-tracker extension (a limits array with one
entry per quota window), plus a fallback test for unrecognized shapes.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import httpx
import pytest

from tgagent import usage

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


def _quota_payload(weekly: bool = True) -> dict:
    """The limits array as Z.ai serves it; reset ~2h from now."""
    entries = [
        {
            "type": "TOKENS_LIMIT",
            "percentage": 23,
            "currentValue": 2_800_000,
            "usage": 12_000_000,
            "resetTime": datetime.now(UTC).isoformat(),
        }
    ]
    if weekly:
        entries.append(
            {
                "type": "WEEKLY_TOKENS_LIMIT",
                "percentage": 45,
                "currentValue": 90_000_000,
                "usage": 200_000_000,
            }
        )
    return {"limits": entries}


def _cfg(make_cfg):
    return make_cfg(glm_api_key=KEY)


async def test_report_shows_windows_percentages_and_resets(make_cfg, monkeypatch):
    seen = _mock(monkeypatch, lambda request: httpx.Response(200, json=_quota_payload()))
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "⚡ Okno 5h: 23% — 2.8M / 12.0M tokenów" in report
    assert "📅 Tydzień: 45% — 90.0M / 200.0M tokenów" in report
    assert "⏳ Reset 5h:" in report
    assert "📊" not in report  # no 7/30-day history in the report anymore
    assert KEY not in report
    # A single endpoint call: the quota limit only.
    assert len(seen) == 1
    assert seen[0].url.host == "api.z.ai"


async def test_raw_api_key_preferred_over_bearer(make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        # Only the raw key (no Bearer prefix) is accepted, like the official plugin.
        if request.headers["Authorization"] != KEY:
            return httpx.Response(401, text="unauthorized")
        return httpx.Response(200, json=_quota_payload(weekly=False))

    _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "⚡ Okno 5h: 23%" in report
    assert "niedostępny" not in report


async def test_bearer_fallback_after_401(make_cfg, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.headers["Authorization"] != f"Bearer {KEY}":
            return httpx.Response(401, text="unauthorized")
        return httpx.Response(200, json=_quota_payload(weekly=False))

    _mock(monkeypatch, handler)
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "⚡ Okno 5h: 23%" in report
    assert "niedostępny" not in report


async def test_percentage_computed_when_absent(make_cfg, monkeypatch):
    quota = {
        "limits": [
            {"type": "TOKENS_LIMIT", "currentValue": 1_000_000, "usage": 100_000_000}
        ]
    }

    _mock(monkeypatch, lambda request: httpx.Response(200, json=quota))
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "⚡ Okno 5h: 1% — 1.0M / 100.0M tokenów" in report


async def test_unrecognized_payload_shown_raw(make_cfg, monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(200, json={"surprise": True}))
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert "Nieznany format odpowiedzi" in report
    assert "surprise" in report


async def test_http_error_is_friendly(make_cfg, monkeypatch):
    _mock(monkeypatch, lambda request: httpx.Response(500, text="boom"))
    report = await usage.fetch_usage(_cfg(make_cfg))
    assert report.startswith("⚠️ Z.ai monitor niedostępny:")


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


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"hours": 3 * 24 + 4}, "3d 4h"),
        ({"hours": 2, "minutes": 15}, "2h 15m"),
        ({"minutes": 12}, "12m"),
    ],
)
def test_duration_compact(kwargs, expected):
    assert usage._duration(timedelta(**kwargs)) == expected

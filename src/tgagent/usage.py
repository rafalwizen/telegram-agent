"""Fetch GLM Coding Plan usage from Z.ai's monitor endpoints.

Payload shape (mirroring the official zai-usage-tracker extension):
- GET /api/monitor/usage/quota/limit
    {"limits": [{"type": "TOKENS_LIMIT", "percentage": P,
                  "currentValue": used_tokens, "usage": limit_tokens, ...}, ...]}
  One entry per quota window (5h tokens, weekly); a reset timestamp may hide
  under any reset*/expire*/refresh* key.

Monitor endpoint, not chat: querying it does not consume the 5-hour window.
Auth sends the raw API key first (as the official plugin does) and falls back
to Bearer on 401. Field lookups stay defensive: an unrecognized payload is
shown raw instead of crashing.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from .config import Config

logger = logging.getLogger(__name__)

QUOTA_TIMEOUT_S = 15.0
BASE_URL = "https://api.z.ai"
QUOTA_PATH = "/api/monitor/usage/quota/limit"
_RESET_KEY_FRAGMENTS = ("reset", "expire", "refresh")


def _client() -> httpx.AsyncClient:
    """Client factory; tests swap it for a MockTransport-backed one."""
    return httpx.AsyncClient(timeout=QUOTA_TIMEOUT_S)


async def fetch_usage(cfg: Config) -> str:
    """Return a human-readable usage report for the Coding Plan."""
    try:
        async with _client() as client:
            quota = await _get_json(client, QUOTA_PATH, cfg.glm_api_key)
    except httpx.HTTPError as exc:
        return f"⚠️ Z.ai monitor niedostępny: {exc}"
    return "\n".join(_format_limits(quota))


async def _get_json(
    client: httpx.AsyncClient,
    path: str,
    api_key: str,
    params: dict[str, str] | None = None,
) -> dict[str, Any]:
    """GET one endpoint, trying the raw key first and Bearer on 401."""
    last: httpx.Response | None = None
    for authorization in (api_key, f"Bearer {api_key}"):
        response = await client.get(
            BASE_URL + path,
            params=params,
            headers={"Authorization": authorization, "Accept-Language": "en-US,en"},
        )
        if response.status_code == 200:
            data = response.json()
            return data if isinstance(data, dict) else {}
        last = response
        if response.status_code != 401:
            break
    assert last is not None
    raise httpx.HTTPStatusError(
        f"HTTP {last.status_code} from {path}", request=last.request, response=last
    )


def _num(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _fmt(value: float) -> str:
    """Format token counts compactly (14_600 -> '14.6K')."""
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(int(value))


def _format_limits(data: dict[str, Any]) -> list[str]:
    """One section per quota window found in the limits array."""
    lines: list[str] = []
    for entry in _limits_entries(data):
        if isinstance(entry, dict):
            lines += _format_limit(entry)
    if not lines:
        logger.debug("Unrecognized quota payload: %s", str(data)[:400])
        return [f"⚡ Nieznany format odpowiedzi:\n{str(data)[:400]}"]
    return lines


def _limits_entries(data: dict[str, Any]) -> list[Any]:
    """The limits array, wherever Z.ai nests it (top level or under 'data')."""
    for payload in (data, data.get("data") if isinstance(data.get("data"), dict) else {}):
        limits = payload.get("limits")
        if isinstance(limits, list):
            return limits
    return []


def _format_limit(entry: dict[str, Any]) -> list[str]:
    """'⚡ Okno 5h: 23% — 2.8M / 12.0M tokenów' plus its reset line when known."""
    etype = str(entry.get("type") or "").upper()
    if "WEEK" in etype:
        emoji, title, reset_title = "📅", "Tydzień", "Reset tygodnia"
    elif "TOKEN" in etype or "5H" in etype:
        emoji, title, reset_title = "⚡", "Okno 5h", "Reset 5h"
    else:
        emoji, title, reset_title = "⚡", etype or "Limit", "Reset"
    used = _num(entry, ("currentValue", "usedTokens", "tokensUsed"))
    total = _num(entry, ("usage", "totalTokens", "limit", "total"))
    pct = _num(entry, ("percentage",))
    if pct is None and used is not None and total:
        pct = used / total * 100
    if pct is None:
        return []
    line = f"{emoji} {title}: {pct:.0f}%"
    if used is not None and total is not None and total > 0:
        line += f" — {_fmt(used)} / {_fmt(total)} tokenów"
    lines = [line]
    reset = _find_reset(entry)
    if reset:
        lines.append(f"⏳ {reset_title}: {reset}")
    return lines


def _find_reset(obj: Any, depth: int = 0) -> str:
    """Hunt a reset timestamp under any reset*/expire*/refresh* key, nested."""
    if depth > 3 or not isinstance(obj, dict):
        return ""
    for key, value in obj.items():
        lowered = str(key).lower()
        if any(fragment in lowered for fragment in _RESET_KEY_FRAGMENTS):
            text = _pretty_reset(value)
            if text:
                return text
    for value in obj.values():
        found = _find_reset(value, depth + 1)
        if found:
            return found
    return ""


def _pretty_reset(value: Any) -> str:
    """Normalize a reset value (ISO string or epoch ms) to 'stamp (za Xh Ym)'."""
    dt: datetime | None = None
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return value.strip()
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and value > 10**12:
        dt = datetime.fromtimestamp(value / 1000, tz=UTC)
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    stamp = dt.strftime("%Y-%m-%d %H:%M UTC")
    diff = dt - datetime.now(UTC)
    return f"{stamp} (za {_duration(diff)})" if diff >= timedelta(0) else stamp


def _duration(diff: timedelta) -> str:
    """Compact remaining time: '3d 4h', '2h 15m', '12m'."""
    total = int(diff.total_seconds())
    hours, rem = divmod(total, 3600)
    if hours >= 24:
        return f"{hours // 24}d {hours % 24}h"
    if hours:
        return f"{hours}h {rem // 60}m"
    return f"{total // 60}m"

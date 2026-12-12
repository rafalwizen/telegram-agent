"""Fetch GLM Coding Plan usage from Z.ai's monitor endpoints.

Two GET endpoints, authenticated with the same API key as chat:
- /api/monitor/usage/quota/limit  — the 5-hour window quota and used amount
- /api/monitor/usage/model-usage  — prompts/tokens over the last 7 and 30 days

These are monitor endpoints, not chat: querying them does not consume the
5-hour window. Field names are looked up defensively (Z.ai may reshape the
payload), so the bot degrades to raw JSON instead of crashing.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from .config import Config

logger = logging.getLogger(__name__)

QUOTA_TIMEOUT_S = 15.0


def _client() -> httpx.AsyncClient:
    """Client factory; tests swap it for a MockTransport-backed one."""
    return httpx.AsyncClient(timeout=QUOTA_TIMEOUT_S)


async def fetch_usage(cfg: Config) -> str:
    """Return a human-readable usage report for the Coding Plan."""
    headers = {"Authorization": f"Bearer {cfg.glm_api_key}"}
    try:
        async with _client() as client:
            quota = await _get_json(
                client, "https://api.z.ai/api/monitor/usage/quota/limit", headers
            )
            model_usage = await _get_json(
                client, "https://api.z.ai/api/monitor/usage/model-usage", headers
            )
    except httpx.HTTPError as exc:
        return f"⚠️ Z.ai monitor unreachable: {exc}"
    lines = _format_quota(quota)
    lines += _format_model_usage(model_usage)
    return "\n".join(lines)


async def _get_json(
    client: httpx.AsyncClient, url: str, headers: dict[str, str]
) -> dict[str, Any]:
    response = await client.get(url, headers=headers)
    if response.status_code != 200:
        raise httpx.HTTPStatusError(
            f"HTTP {response.status_code} from {url}", request=response.request, response=response
        )
    data = response.json()
    return data if isinstance(data, dict) else {}


def _format_quota(data: dict[str, Any]) -> list[str]:
    """The 5-hour window line(s) from the quota/limit payload."""
    if not data:
        return []
    # Look for the common shapes: a nested quota dict or flat fields.
    quota = data.get("data", data) if isinstance(data.get("data", data), dict) else data
    used = _first_number(quota, ("usedTokens", "used", "tokensUsed", "used_tokens"))
    limit = _first_number(quota, ("totalTokens", "limit", "total", "quota", "maxTokens"))
    if used is None or limit is None or limit <= 0:
        logger.debug("Unrecognized quota payload: %s", str(data)[:400])
        return [f"⚡ 5h window: unrecognized payload:\n{str(data)[:400]}"]
    pct = used / limit * 100
    reset = _find_reset(quota)
    reset_txt = f"\n⏳ Reset: {reset}" if reset else ""
    return [f"⚡ 5h window: {pct:.0f}% ({_fmt(used)} / {_fmt(limit)} tokens){reset_txt}"]


def _format_model_usage(data: dict[str, Any]) -> list[str]:
    """The 7-day and 30-day summary lines from the model-usage payload."""
    if not data:
        return []
    lines: list[str] = []
    entries = data.get("data") or data.get("list") or data.get("usage") or []
    if not isinstance(entries, list):
        logger.debug("Unrecognized model-usage payload: %s", str(data)[:400])
        return [f"📊 History: unrecognized payload:\n{str(data)[:400]}"]
    # Aggregate whatever per-model rows exist into totals.
    prompts = 0
    tokens = 0
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        prompts += int(_first_number(entry, ("prompts", "promptCount", "count")) or 0)
        tokens += int(_first_number(entry, ("tokens", "totalTokens", "tokenCount")) or 0)
    if prompts or tokens:
        lines.append(f"📊 7/30 days (aggregated): {prompts} prompts, {_fmt(tokens)} tokens")
    return lines


def _first_number(data: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for key in keys:
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def _find_reset(data: dict[str, Any]) -> str:
    for key in ("resetAt", "reset_at", "resetTime", "expiresAt", "nextWindow"):
        value = data.get(key)
        if isinstance(value, str) and value:
            return value
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return str(int(value))
    return ""


def _fmt(value: float) -> str:
    """Format token counts compactly (14_600 -> '14.6K')."""
    if value >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if value >= 1_000:
        return f"{value / 1_000:.1f}K"
    return str(int(value))

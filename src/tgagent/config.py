"""Environment-based configuration with fail-fast validation."""

from __future__ import annotations

import os
from pathlib import Path


class ConfigError(Exception):
    """Raised when required environment variables are missing or invalid."""


# Executables the run_build tool may launch (BUILD_ALLOWED_BINARIES overrides this).
DEFAULT_BUILD_BINARIES = ("python", "pip", "make", "pytest", "ruff", "git")


class Config:
    """Typed, immutable runtime configuration loaded from the environment."""

    def __init__(
        self,
        *,
        telegram_token: str,
        allowed_ids: frozenset[int],
        glm_api_key: str,
        glm_base_url: str,
        glm_anthropic_base_url: str,
        glm_model: str,
        workspace_dir: Path,
        data_dir: Path,
        max_tool_iters: int,
        tool_result_limit: int,
        context_token_budget: int,
        py_timeout_s: int,
        py_mem_mb: int,
        log_level: str,
        glm_max_tokens: int = 4000,
        turn_token_budget: int = 60000,
        approval_timeout_s: int = 3600,
        max_concurrent_builds: int = 1,
        drop_pending_updates: bool = True,
        build_timeout_s: int = 600,
        build_mem_mb: int = 1024,
        build_allowed_binaries: tuple[str, ...] = DEFAULT_BUILD_BINARIES,
        github_token: str = "",
        github_api_url: str = "https://api.github.com",
        vercel_token: str = "",
        vercel_api_url: str = "https://api.vercel.com",
        vercel_team_id: str = "",
    ) -> None:
        self.telegram_token = telegram_token
        self.allowed_ids = allowed_ids
        self.glm_api_key = glm_api_key
        self.glm_base_url = glm_base_url
        self.glm_anthropic_base_url = glm_anthropic_base_url
        self.glm_model = glm_model
        self.workspace_dir = workspace_dir
        self.data_dir = data_dir
        self.max_tool_iters = max_tool_iters
        self.tool_result_limit = tool_result_limit
        self.context_token_budget = context_token_budget
        self.py_timeout_s = py_timeout_s
        self.py_mem_mb = py_mem_mb
        self.log_level = log_level
        self.glm_max_tokens = glm_max_tokens
        self.turn_token_budget = turn_token_budget
        self.approval_timeout_s = approval_timeout_s
        self.max_concurrent_builds = max_concurrent_builds
        self.drop_pending_updates = drop_pending_updates
        self.build_timeout_s = build_timeout_s
        self.build_mem_mb = build_mem_mb
        self.build_allowed_binaries = build_allowed_binaries
        self.github_token = github_token
        self.github_api_url = github_api_url
        self.vercel_token = vercel_token
        self.vercel_api_url = vercel_api_url
        self.vercel_team_id = vercel_team_id

    def secret_values(self) -> tuple[str, ...]:
        """Non-empty secret values to redact from tool results and digests."""
        return tuple(
            v
            for v in (
                self.telegram_token,
                self.glm_api_key,
                self.github_token,
                self.vercel_token,
            )
            if v
        )


def _require(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ConfigError(f"Missing required environment variable: {name}")
    return value


def _int_env(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got: {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} must be >= {minimum}, got: {value}")
    return value


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"{name} must be a boolean, got: {raw!r}")


def _csv_env(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated list env var; lowercased, trimmed, order preserved."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    items = tuple(dict.fromkeys(part.strip().lower() for part in raw.split(",") if part.strip()))
    if not items:
        raise ConfigError(f"{name} must be a comma-separated list, got: {raw!r}")
    return items


def _parse_ids(raw: str) -> frozenset[int]:
    ids: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if not part.lstrip("-").isdigit():
            raise ConfigError(f"ALLOWED_TELEGRAM_IDS must be integers, got: {part!r}")
        ids.add(int(part))
    if not ids:
        raise ConfigError("ALLOWED_TELEGRAM_IDS must contain at least one Telegram user id")
    return frozenset(ids)


def _path_env(name: str, default: str) -> Path:
    return Path(os.environ.get(name, default)).expanduser().resolve()


def load_config() -> Config:
    """Read the environment and return a validated Config (raises ConfigError)."""
    return Config(
        telegram_token=_require("TELEGRAM_BOT_TOKEN"),
        allowed_ids=_parse_ids(_require("ALLOWED_TELEGRAM_IDS")),
        glm_api_key=_require("GLM_API_KEY"),
        glm_base_url=os.environ.get("GLM_BASE_URL", "").strip() or "https://api.z.ai/api/paas/v4",
        glm_anthropic_base_url=(
            os.environ.get("GLM_ANTHROPIC_BASE_URL", "").strip() or "https://api.z.ai/api/anthropic"
        ),
        glm_model=os.environ.get("GLM_MODEL", "").strip() or "glm-4.6",
        workspace_dir=_path_env("WORKSPACE_DIR", "data/workspace"),
        data_dir=_path_env("DATA_DIR", "data/bot"),
        max_tool_iters=_int_env("MAX_TOOL_ITERS", 8),
        tool_result_limit=_int_env("TOOL_RESULT_LIMIT", 8000),
        context_token_budget=_int_env("CONTEXT_TOKEN_BUDGET", 32000),
        py_timeout_s=_int_env("PY_TIMEOUT", 60),
        py_mem_mb=_int_env("PY_MEM_MB", 1536),
        glm_max_tokens=_int_env("GLM_MAX_TOKENS", 4000),
        turn_token_budget=_int_env("TURN_TOKEN_BUDGET", 60000),
        approval_timeout_s=_int_env("APPROVAL_TIMEOUT_S", 3600),
        max_concurrent_builds=_int_env("MAX_CONCURRENT_BUILDS", 1),
        drop_pending_updates=_bool_env("DROP_PENDING_UPDATES", True),
        build_timeout_s=_int_env("BUILD_TIMEOUT", 600),
        build_mem_mb=_int_env("BUILD_MEM_MB", 1024),
        build_allowed_binaries=_csv_env("BUILD_ALLOWED_BINARIES", DEFAULT_BUILD_BINARIES),
        github_token=os.environ.get("GITHUB_TOKEN", "").strip(),
        github_api_url=(
            os.environ.get("GITHUB_API_URL", "").strip() or "https://api.github.com"
        ),
        vercel_token=os.environ.get("VERCEL_TOKEN", "").strip(),
        vercel_api_url=(
            os.environ.get("VERCEL_API_URL", "").strip() or "https://api.vercel.com"
        ),
        vercel_team_id=os.environ.get("VERCEL_TEAM_ID", "").strip(),
        log_level=os.environ.get("LOG_LEVEL", "INFO").strip().upper(),
    )

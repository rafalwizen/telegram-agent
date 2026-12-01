"""Redaction of configured secret values from tool results and digests."""

from __future__ import annotations

from collections.abc import Iterable

REDACTED = "***"

# Never try to redact trivially short strings: they would mangle ordinary text.
MIN_SECRET_LEN = 8


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace every occurrence of each secret value with REDACTED.

    A tool result may echo an environment value (a token in an error message,
    a URL with credentials). Feeding that back to the model or the chat would
    leak it, so dispatch() runs every tool result through this.
    """
    for secret in secrets:
        if len(secret) >= MIN_SECRET_LEN:
            text = text.replace(secret, REDACTED)
    return text

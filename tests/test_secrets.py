"""Tests for secret redaction: configured values never reach model or chat."""

from __future__ import annotations

from tgagent.secrets import redact_secrets


def test_redacts_each_secret_value():
    text = "Authorization: Bearer ghp_secret123456 failed for token ghp_secret123456"
    out = redact_secrets(text, ["ghp_secret123456"])
    assert "ghp_secret123456" not in out
    assert out.count("***") == 2


def test_multiple_secrets_all_redacted():
    text = "key1=abc12345, key2=xyz98765"
    out = redact_secrets(text, ["abc12345", "xyz98765"])
    assert out == "key1=***, key2=***"


def test_short_values_are_ignored():
    # Too-short "secrets" would shred ordinary text, so they are left alone.
    assert redact_secrets("ab cd", ["ab", "cd"]) == "ab cd"
    assert redact_secrets("1234567", ["1234567"]) == "1234567"


def test_empty_secret_list_changes_nothing():
    assert redact_secrets("plain text", []) == "plain text"
    assert redact_secrets("plain text", ["", "  "]) == "plain text"


def test_config_secret_values_filters_empty(make_cfg):
    cfg = make_cfg(github_token="ghp_with_length_123")
    values = cfg.secret_values()
    assert "ghp_with_length_123" in values
    assert "key" in values  # glm_api_key dummy from make_cfg
    assert all(v for v in values)  # no empty strings


def test_config_secret_values_without_github_token(make_cfg):
    cfg = make_cfg()  # github_token defaults to ""
    assert all("ghp" not in v for v in cfg.secret_values())

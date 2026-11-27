"""Tests for turn digests and tool-event persistence in History."""

from __future__ import annotations

from pathlib import Path

from tgagent.history import History


async def test_digest_roundtrip(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append_digest(1, "write_file(a) -> wrote 10 chars")
        history.append_digest(1, "run_python(a) -> exit_code=0")
        digests = history.recent_digests(1, budget_tokens=1000)
        assert digests == [
            "write_file(a) -> wrote 10 chars",
            "run_python(a) -> exit_code=0",
        ]
    finally:
        history.close()


async def test_digests_respect_budget(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        for i in range(10):
            history.append_digest(1, f"digest number {i} " + "x" * 400)
        # Budget fits only the newest digest; the newest is always kept.
        digests = history.recent_digests(1, budget_tokens=50)
        assert len(digests) == 1
        assert "number 9" in digests[0]
    finally:
        history.close()


async def test_build_context_includes_digests(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append(1, "user", "do work")
        history.append_digest(1, "write_file(x) -> wrote 5 chars")
        messages = history.build_context(1, "SYSTEM", budget_tokens=1000)
        assert messages[0]["role"] == "system"
        assert "SYSTEM" in messages[0]["content"]
        assert "RECENT WORK" in messages[0]["content"]
        assert "write_file(x)" in messages[0]["content"]
    finally:
        history.close()


async def test_build_context_without_digests_unchanged(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append(1, "user", "hello")
        messages = history.build_context(1, "SYSTEM", budget_tokens=1000)
        assert messages[0]["content"] == "SYSTEM"
    finally:
        history.close()


async def test_reset_clears_digests_and_events(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append(1, "user", "hello")
        history.append_digest(1, "did things")
        history.append_tool_events(1, ['{"tool": "list_files"}'])
        history.reset(1)
        assert history.recent_digests(1, 1000) == []
        assert history.all_messages(1) == []
    finally:
        history.close()


async def test_tool_events_stored_as_rows(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append_tool_events(1, ['{"tool": "a"}', '{"tool": "b"}'])
        with history._lock:
            rows = history._conn.execute(
                "SELECT payload FROM tool_events WHERE chat_id = 1 ORDER BY id"
            ).fetchall()
        assert [r["payload"] for r in rows] == ['{"tool": "a"}', '{"tool": "b"}']
    finally:
        history.close()


async def test_digests_scoped_per_chat(tmp_path: Path):
    history = History(tmp_path / "bot.db")
    try:
        history.append_digest(1, "chat one work")
        history.append_digest(2, "chat two work")
        assert history.recent_digests(1, 1000) == ["chat one work"]
    finally:
        history.close()

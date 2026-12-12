"""Tests for ApprovalBook: one pending per chat, TTL and resolve semantics."""

from __future__ import annotations

import asyncio

from tgagent.approvals import ApprovalBook


async def test_resolve_yes():
    book = ApprovalBook(timeout_s=5)
    future = book.request(1, "push to main")
    assert book.pending(1) is not None
    assert book.resolve(1, True)
    assert await future is True
    assert book.pending(1) is None


async def test_resolve_no():
    book = ApprovalBook(timeout_s=5)
    future = book.request(1, "delete files")
    assert book.resolve(1, False)
    assert await future is False


async def test_timeout_expires_and_clears():
    book = ApprovalBook(timeout_s=0.01)
    assert await book.wait(1, "deploy") is None
    # The timed-out entry must not linger: a later resolve finds nothing.
    assert book.pending(1) is None
    assert book.resolve(1, True) is False


async def test_new_request_denies_previous():
    book = ApprovalBook(timeout_s=5)
    first = book.request(1, "first action")
    second = book.request(1, "second action")
    assert await first is False  # replaced, not left dangling
    assert book.resolve(1, True)
    assert await second is True


async def test_resolve_without_pending_is_false():
    book = ApprovalBook(timeout_s=5)
    assert book.resolve(1, True) is False


async def test_resolve_after_timeout_is_false():
    book = ApprovalBook(timeout_s=0.01)
    try:
        await asyncio.wait_for(book.request(1, "x"), 0.01)
    except TimeoutError:
        pass  # expected: nobody resolves it, the future times out
    # A late button press after the wait already timed out must be a no-op.
    assert book.resolve(1, True) is False


async def test_double_resolve_is_false():
    # A double click on the button resolves once; the second press is ignored.
    book = ApprovalBook(timeout_s=5)
    book.request(1, "push")
    assert book.resolve(1, True) is True
    assert book.resolve(1, True) is False


async def test_pending_scoped_per_chat():
    book = ApprovalBook(timeout_s=5)
    book.request(1, "chat one action")
    book.request(2, "chat two action")
    assert book.pending(1) is not None
    assert book.pending(2) is not None
    assert book.resolve(1, True)
    assert book.pending(2) is not None  # untouched by chat 1's resolution


async def test_wait_returns_decision():
    book = ApprovalBook(timeout_s=5)

    async def click_after_delay() -> None:
        await asyncio.sleep(0.01)
        book.resolve(1, True)

    asyncio.get_running_loop().create_task(click_after_delay())
    assert await book.wait(1, "confirm me") is True


async def test_request_stores_details():
    book = ApprovalBook(timeout_s=5)
    book.request(1, "push to main", "push_repo({...})")
    approval = book.pending(1)
    assert approval is not None
    assert approval.description == "push to main"
    assert approval.details == "push_repo({...})"


async def test_wait_passes_details_through():
    book = ApprovalBook(timeout_s=5)
    task = asyncio.get_running_loop().create_task(book.wait(1, "confirm", "raw payload"))
    await asyncio.sleep(0.01)  # let the request register before resolving
    approval = book.pending(1)
    assert approval is not None
    assert approval.details == "raw payload"
    book.resolve(1, True)
    assert await task is True

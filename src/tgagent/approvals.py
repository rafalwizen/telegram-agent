"""Pending TAK/NIE confirmations: one per chat, future-based, with a TTL."""

from __future__ import annotations

import asyncio


class Approval:
    """One pending confirmation for a chat: a question, its raw details, and the result future."""

    __slots__ = ("chat_id", "description", "details", "future")

    def __init__(self, chat_id: int, description: str, details: str = "") -> None:
        self.chat_id = chat_id
        self.description = description
        self.details = details
        self.future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()


class ApprovalBook:
    """Tracks the single pending approval per chat.

    A new request in the same chat denies (resolves False) the previous one, so a
    stale confirmation can never approve a newer, different action. ``wait``
    answers True (approved), False (denied or replaced) or None (expired).
    """

    def __init__(self, timeout_s: float = 120.0) -> None:
        self._timeout_s = timeout_s
        self._pending: dict[int, Approval] = {}

    def pending(self, chat_id: int) -> Approval | None:
        """The approval currently waiting for a decision in this chat, if any."""
        return self._pending.get(chat_id)

    def request(self, chat_id: int, description: str, details: str = "") -> asyncio.Future[bool]:
        """Register a new approval request; any previous one is denied."""
        old = self._pending.pop(chat_id, None)
        if old is not None and not old.future.done():
            old.future.set_result(False)
        approval = Approval(chat_id, description, details)
        self._pending[chat_id] = approval
        return approval.future

    def resolve(self, chat_id: int, approved: bool) -> bool:
        """Resolve the pending approval for a chat; True if there was one."""
        approval = self._pending.pop(chat_id, None)
        if approval is None or approval.future.done():
            return False
        approval.future.set_result(approved)
        return True

    async def wait(self, chat_id: int, description: str, details: str = "") -> bool | None:
        """Request a decision and await it; None means it expired unanswered."""
        future = self.request(chat_id, description, details)
        try:
            return await asyncio.wait_for(future, self._timeout_s)
        except TimeoutError:
            # wait_for cancelled the future; drop the book entry too.
            self._pending.pop(chat_id, None)
            return None

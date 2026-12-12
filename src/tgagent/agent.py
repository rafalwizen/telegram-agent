"""Agent turn handling: GLM completion with a tool-calling loop and image routing."""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from pathlib import Path

from .config import Config
from .glm_client import GLMClient, GLMError, is_quota_error
from .history import History
from .prompts import SYSTEM_PROMPT
from .splitter import est_tokens
from .tool_registry import ApprovalFn, tool_specs
from .tools import ToolContext
from .tools import dispatch as dispatch_tool
from .vision import prepare_image

logger = logging.getLogger(__name__)

# Reports (iteration, tool_name, args_summary) while a turn is running.
ProgressFn = Callable[[int, str, str], Awaitable[None]]

# Note injected when the in-turn token budget is exhausted: tools are no longer
# offered and the model must produce its final answer.
_BUDGET_NOTE = (
    "[system note] Turn token budget reached — give your final answer now "
    "without calling more tools."
)


def _turn_tokens(messages: list[dict]) -> int:
    """Rough estimate of the tokens the in-turn message list will cost."""
    return est_tokens(json.dumps(messages, ensure_ascii=False, default=str))


class AgentError(Exception):
    """User-facing error, shown to the user as the result of the turn."""


def friendly_glm_error(exc: GLMError) -> str | None:
    """Map known GLM billing/quota errors to a clear, human explanation."""
    text = str(exc).lower()
    if "1113" in text or "insufficient balance" in text or "recharge" in text:
        return (
            "GLM account has no pay-as-you-go balance for this feature. "
            "Chat and tools run on the Coding Plan; this feature would need standard API balance."
        )
    if is_quota_error(text):
        return (
            "GLM Coding Plan usage limit reached for the current 5-hour window — "
            "please try again after the window resets."
        )
    return None


class Agent:
    def __init__(self, cfg: Config, glm: GLMClient, history: History) -> None:
        self._cfg = cfg
        self._glm = glm
        self._history = history

    async def handle_turn(
        self,
        chat_id: int,
        user_text: str,
        image_paths: list[Path] | None = None,
        on_progress: ProgressFn | None = None,
        on_approval: ApprovalFn | None = None,
    ) -> str:
        """Process one user turn; returns the final answer text for Telegram.

        ``on_approval`` ((question, details) in, True/False/None out) is how
        gated tools ask the user for TAK/NIE confirmation; without it gated
        tools are refused.
        """
        self._history.append(chat_id, "user", user_text)
        messages = self._history.build_context(
            chat_id, SYSTEM_PROMPT, self._cfg.context_token_budget
        )

        data_urls = [url for url in (prepare_image(p) for p in (image_paths or [])) if url]
        if data_urls:
            # Image turn: single completion on the Anthropic-compatible endpoint,
            # no tool loop (tools are used on follow-up text turns).
            try:
                final = await self._glm.vision_chat(SYSTEM_PROMPT, messages, data_urls)
            except GLMError as exc:
                logger.error("GLM vision_chat failed: %s", exc)
                raise AgentError(
                    friendly_glm_error(exc) or f"GLM API error — please try again. ({exc})"
                ) from exc
            final = final.strip() or "*(empty response)*"
            self._history.append(chat_id, "assistant", final)
            return final

        ctx = ToolContext(chat_id=chat_id, workspace=self._cfg.workspace_dir, cfg=self._cfg)
        final: str | None = None
        over_budget = False
        events: list[dict[str, object]] = []
        for iteration in range(1, self._cfg.max_tool_iters + 1):
            try:
                answer = await self._glm.chat(
                    messages,
                    model=self._cfg.glm_model,
                    # Tools whose enabled predicate rejects this config (e.g. no
                    # token) are not offered at all.
                    tools=None if over_budget else tool_specs(ctx),
                )
            except GLMError as exc:
                logger.error("GLM chat failed: %s", exc)
                raise AgentError(
                    friendly_glm_error(exc) or f"GLM API error — please try again. ({exc})"
                ) from exc

            tool_calls = getattr(answer, "tool_calls", None)
            if not tool_calls:
                final = (answer.content or "").strip() or "*(empty response)*"
                break
            if over_budget and tool_calls:
                # No tools were offered but the model still tried — stop here.
                final = "I reached my turn token budget — please ask me to continue."
                break

            # Re-serialize the assistant message as plain dicts (content may be None
            # when the model jumps straight to tool calls — a known GLM quirk).
            messages.append(
                {
                    "role": "assistant",
                    "content": answer.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
            for tc in tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict):
                        args = {}
                except json.JSONDecodeError:
                    # Known GLM quirk: arguments arrive as a sometimes-broken JSON string.
                    args = {}
                    summary = ""
                    result = "ERROR: tool arguments were not valid JSON"
                else:
                    summary = json.dumps(args, ensure_ascii=False)[:80]
                    if on_progress is not None:
                        await on_progress(iteration, name, summary)
                    result = await dispatch_tool(name, args, ctx, on_approval=on_approval)
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                events.append(
                    {
                        "iter": iteration,
                        "tool": name,
                        "args_summary": summary,
                        "result": result[:500],
                    }
                )
                logger.info(
                    "chat=%s iter=%d tool=%s result_len=%d", chat_id, iteration, name, len(result)
                )
            if _turn_tokens(messages) > self._cfg.turn_token_budget:
                over_budget = True
                messages.append({"role": "user", "content": _BUDGET_NOTE})

        if final is None:
            final = "I reached my tool-use limit for this message — please rephrase or continue."
        if events:
            # Persist the raw trajectory (debug only) and a compact digest that the
            # next turn's context will include, so the agent remembers its own work.
            self._history.append_tool_events(
                chat_id, [json.dumps(e, ensure_ascii=False) for e in events]
            )
            digest = "; ".join(
                f"{e['tool']}({e['args_summary'][:60]}) -> {e['result'][:80]}" for e in events
            )
            self._history.append_digest(chat_id, digest)
        self._history.append(chat_id, "assistant", final)
        return final

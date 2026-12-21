"""Direct Z.ai Chat reply rejection, shared by JSON, SSE and attempt custody.

The provider can report interruption after sending complete-looking calls. The
batch then has no executable reply; only its own complete wire can prove it ended.
"""
from __future__ import annotations

from ouroboros._usage_response import (
    _PRICE_REPORT, TOOL_CALL_FINISH_REASONS, ChatUsageReceipt, _first_chat_choice, chat_usage_receipt, nontext_counts,
    provider_tool_work, update_snapshot, usage_from_response,
)
from ouroboros.manual_pricing import stream_tier

# Wire evidence for direct Z.ai Chat (PAYG and Coding Plan): provider docs, 2026-12-21,
# https://docs.z.ai/api-reference/llm/chat-completion; ordering is covered by synthetic tests.
# Recheck the listed finishes and [DONE] against the docs and a redacted tool stream per plan.
# Stale strictness can discard a usable reply; dropping the guard can admit an interrupted batch.
ZAI_INTERRUPTED_FINISHES = frozenset({"network_error", "sensitive", "model_context_window_exceeded"})


def has_calls(message):
    return isinstance(message, dict) and bool(message.get("tool_calls") or message.get("function_call"))


def _finish_label(choice):
    value = choice.get("finish_reason")
    return value.strip().lower() if isinstance(value, str) else ""


def reject_interrupted_json(body, response, attempt_id):
    choice = _first_chat_choice(body)
    if (finish := _finish_label(choice)) in ZAI_INTERRUPTED_FINISHES and has_calls(choice.get("message")):
        error = RuntimeError(f"Interrupted tool batch ({finish})")
        error.provider_response_received = error.response_body_error = error.adapter_typed_body = True
        error.status_code, error.response, error.body = 200, response, {"finish_reason": finish}
        error.interrupted_tool_batch = error.stream_rejected = True
        receipt = error._chat_usage_receipt = ChatUsageReceipt(attempt_id, "zai")
        receipt.observe_frame(body, 0)
        receipt.tiers.observe(body)
        raise error  # Only private evidence and accounting read the rejected envelope.


def choice_index(position, update, expected_choices):
    index = update.get("index")
    if type(index) is int and index >= 0 and (expected_choices != 1 or index == 0):
        return index
    return 0 if expected_choices == 1 else position


class ZaiStreamBatches:
    """Per-choice wire facts survive later snapshots that replace the assembled message."""

    def __init__(self, expected_choices):
        self.expected_choices = expected_choices
        self._calls_seen: set[int] = set()
        self._interruptions: dict[int, str] = {}
        self._declared_tools = False

    def observe(self, choices):
        """Whether this frame itself interrupts a choice with call data, new or previously seen."""
        if not isinstance(choices, list):
            return False
        interrupted = set()
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            index = choice_index(position, choice, self.expected_choices)
            if has_calls(choice.get("delta")) or has_calls(choice.get("message")):
                self._calls_seen.add(index)
            label = _finish_label(choice)
            self._declared_tools |= label in TOOL_CALL_FINISH_REASONS
            if label in ZAI_INTERRUPTED_FINISHES:
                self._interruptions.setdefault(index, label)
                interrupted.add(index)
        return not self._calls_seen.isdisjoint(interrupted)

    @property
    def requires_done(self):
        return self._declared_tools or bool(self._calls_seen)

    def interrupted_batch(self, index):
        return self._interruptions.get(index) if index in self._calls_seen else None


def message_has_work(update, prior, calls_view):
    """A snapshot may restate fields already assembled from deltas; a delta itself adds work."""
    return isinstance(update, dict) and any(
        (calls_view(value) != calls_view(prior.get(key)) if key == "tool_calls" else value != prior.get(key))
        for key, value in update.items() if key != "role" and value not in (None, "", [], {}))


def interrupted_usage(reports, tiers):
    """Keep this rejected reply's cumulative quantities independently of price selection."""
    counters, tools, nontext, partial = {}, None, False, False
    for body, _, raw in reversed(reports):
        update_snapshot(counters, {key: value for key, value in raw.items() if key not in _PRICE_REPORT})
        if provider_tool_work(raw):
            tools = raw["server_tool_use"]
        nontext |= any(count != 0 for count in nontext_counts(raw))
        partial |= (raw.get("cost_coverage") == "partial" or raw.get("is_byok") is True or body.get("is_byok") is True)
    usage, _, _ = usage_from_response({"usage": counters}, provider="zai", provider_reported_cost_only=True)
    if tools is not None:
        usage["server_tool_use"] = tools
    if partial or (nontext and not any(count != 0 for count in nontext_counts(usage))):
        usage["cost_coverage"] = "partial"  # A later summary cannot erase a reported non-text or wallet qualifier.
    return stream_tier(usage, None, tiers)


def interrupted_batch_end(error, attempt_id):
    """True/False for a typed direct rejection, None if the chain carries no such rejection."""
    from ouroboros.transport_custody import transport_exception_cause

    seen, interrupted = set(), False
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        interrupted |= bool(getattr(error, "receiver_abandoned", False) or getattr(error, "explicit_timeout", False)
                            or getattr(error, "code", "") == "model_outcome_unknown")
        if getattr(error, "interrupted_tool_batch", False) is True:
            if interrupted or not attempt_id or getattr(error, "stream_rejected", False) is not True:
                return False
            if isinstance(stream := getattr(error, "stream_receipt", None), dict):
                return stream.get("attempt_id") == attempt_id and stream.get("complete") is True
            return bool(getattr(error, "adapter_typed_body", False) and getattr(error, "response_body_error", False)
                        and (receipt := chat_usage_receipt(error)) and receipt.attempt_id == attempt_id
                        and receipt.tiers.provider == "zai")
        error = transport_exception_cause(error)
    return None


def captured_interrupted_batch_end(capture, error):
    if getattr(capture, "provider", None) == "zai" or getattr(error, "interrupted_tool_batch", False):
        return interrupted_batch_end(error, getattr(capture, "attempt_id", ""))
    return None

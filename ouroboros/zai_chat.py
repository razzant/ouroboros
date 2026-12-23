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


def answered_echo_retry(body):
    """Only a usable completion confirms that removing the old echo worked."""
    if not isinstance(body, dict) or body.get("error") is not None:
        return False
    choice = _first_chat_choice(body)
    message = choice.get("message")
    if not isinstance(message, dict) or _finish_label(choice) not in {"stop", "length", *TOOL_CALL_FINISH_REASONS}:
        return False
    text = message.get("content")
    if isinstance(text, str) and text.strip():
        return True
    # Reuse the stream's structural check even for JSON. Bare legacy function_call
    # can make a batch unsafe to execute, but isn't a tool turn Main or review can use.
    from ouroboros.llm_stream import _tool_call_problem

    calls = message.get("tool_calls")
    return isinstance(calls, list) and any(
        isinstance(call, dict) and call.get("type") in (None, "", "function")
        and isinstance(call.get("function"), dict) and not _tool_call_problem(call)
        and call["function"]["name"].strip()
        for call in calls
    )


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
        self._classification_sources: dict[int, BaseException] = {}
        self._declared_tools = False
        self.wire_output_received = False

    def observe(self, choices):
        """Choices this frame interrupts with call data, new or previously seen."""
        from ouroboros.llm_observability import chat_output_received

        if not isinstance(choices, list):
            return set()
        interrupted = set()
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            index = choice_index(position, choice, self.expected_choices)
            delta, message = choice.get("delta"), choice.get("message")
            if has_calls(delta) or has_calls(message):
                self._calls_seen.add(index)
            # A full message can replace the delta before the assembled choice is inspected.
            if not self.wire_output_received:
                self.wire_output_received = chat_output_received(delta) or chat_output_received(message)
            label = _finish_label(choice)
            self._declared_tools |= label in TOOL_CALL_FINISH_REASONS
            if label in ZAI_INTERRUPTED_FINISHES:
                self._interruptions.setdefault(index, label)
                interrupted.add(index)
        return self._calls_seen & interrupted

    def defer_error(self, interrupted, error):
        """Prefer the first HTTP-shaped error; retain a typed vendor billing code if no such frame follows."""
        if error.stream_rejected:
            from ouroboros.llm_probe import BILLING_CREDIT_CODES

            code = error.body["error"].get("code")
            if type(code) not in (int, str) or str(code).strip().lower() not in BILLING_CREDIT_CODES:
                return
        for index in interrupted:
            prior = self._classification_sources.get(index)
            if prior is None or (prior.stream_rejected and not error.stream_rejected):
                self._classification_sources[index] = error

    def classification_source(self, index):
        return self._classification_sources.get(index)

    def observe_raised_work(self, choices, assembled, receipt, report_index, calls_view):
        """Date billable work in a frame we must not merge into the deliverable reply."""
        if not isinstance(choices, list):
            return
        for position, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            prior = assembled.get(choice_index(position, choice, self.expected_choices), {}).get("message", {})
            delta, message = choice.get("delta"), choice.get("message")
            if message_has_work(delta, {}, calls_view) or message_has_work(message, prior, calls_view):
                receipt.last_work_report = report_index

    @property
    def requires_done(self):
        return self._declared_tools or bool(self._calls_seen)

    @property
    def private_batch(self):
        return not self._calls_seen.isdisjoint(self._interruptions)

    def interrupted_batch(self, index):
        return self._interruptions.get(index) if index in self._calls_seen else None


def private_batch_diagnostic(error):
    """Closed words for an interrupted tool reply; its vendor diagnostics remain private."""
    from ouroboros.transport_custody import transport_exception_cause

    seen = set()
    while isinstance(error, BaseException) and id(error) not in seen:
        seen.add(id(error))
        if getattr(error, "interrupted_tool_batch", False) is True:
            return str(error)  # The rejection carries only the host's finish label.
        if getattr(error, "private_batch", False) is True:
            return getattr(error, "display_message", "") or "The direct Z.ai tool response was interrupted."
        error = transport_exception_cause(error)
    return ""


def interrupted_batch_classification_source(error):
    """The deferred error keeps its own classifier inputs and the outer attempt's binding."""
    if (source := getattr(error, "_zai_interruption_classification", None)) is not None:
        source.stream_receipt = getattr(error, "stream_receipt", None)
        source.physical_attempt_capture = getattr(error, "physical_attempt_capture", None)
    return source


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


def interrupted_stream_bill(reports, terminal_count, routing):
    """Only a newer whole bill covering the current work can supersede a disputed frame."""
    from itertools import pairwise

    from ouroboros._usage_response import _FailureBill, _reconcile_failure_price, _refusal_price

    bill = _reconcile_failure_price(reports, terminal_count, routing=routing, provider="zai")
    if bill.chosen is None or bill.chosen[1] < terminal_count:
        return bill
    for outer, inner in pairwise(reports):
        if outer[0].get("error") is inner[0]:  # _billing_reports keeps the two source objects adjacent.
            # The attempt's wallet qualification matters only for reports with a fee or upstream amount.
            totals = [_refusal_price(raw, body.get("total_cost_usd"), sdk_total, byok_known=bill.partial_wallet).total
                      for body, sdk_total, raw in (outer, inner)]
            if None not in totals and totals[0] != totals[1]:
                return _FailureBill(invalid=True, disputed=True, partial_wallet=bill.partial_wallet)
    return bill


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

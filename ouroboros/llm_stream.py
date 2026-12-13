"""Wire assembly for completed Chat Completions, Responses and native Messages SSE replies.

Doctrine: strict about completeness, tolerant about form. Terminal framing, a
finish reason on every choice and structurally complete tool calls are the only
hard requirements; identity, index and shape irregularities are forgiven
first-wins/skip, and every forgiven fact is disclosed in the stream receipt as
``anomalies``; a choice's output-limit finish stated after its kept first one also
stays there as a typed fact (``later_output_limits``), for call admission alone.
A Chat call-name fragment equal to the name so far is not appended (``a,a`` reads
``a``), a different one is, each disclosed; other deltas stay intact.
``tools/search.py`` (the Responses SSE consumer behind
``web_search``) is the house precedent: it ignores unknown events, settles only
on ``response.completed`` and never retries on form. Form forgiveness is the Chat
assembler's doctrine; the native Messages assembler forgives only post-terminal
shapes and still reports a malformed mid-stream frame as an unknown outcome — a
deliberate boundary (Anthropic's SSE is stable; no recorded case exists), not an
oversight.

Consumption belongs inside the physical send closure. Only protocol-complete
assemblies leave it as responses; partial bytes stay in private observability
custody and never become an assistant message. Received monetary evidence
survives independently of the response's completeness or cancellation.
"""

from __future__ import annotations

import base64, copy, json, re, time
from typing import Any, Callable

from ouroboros._usage_response import (
    OUTPUT_LIMIT_FINISH_REASONS, ChatUsageReceipt, merge_usage_reports, provider_cost_value, refusal_body_conflicts,
    reported_price, update_snapshot as _snapshot,
)
from ouroboros._usage_settlement import aimlapi_stream_usage, held_usage, retain_chat_failure_bill, stated_meta
from ouroboros.manual_pricing import stream_tier


class IncompleteProviderStream(RuntimeError):
    """The wire ended before its terminal framing: the provider outcome is unknown."""

    code = "model_outcome_unknown"
    stream_incomplete = True


class RejectedProviderStream(RuntimeError):
    """Terminal framing arrived, but the assembled body is unusable.

    A deterministic local verdict on complete wire: it carries no ``code`` (it
    never reads as an unknown outcome), keeps ``stream_incomplete`` (wire
    recovery must not resend) and hands the usage frame it read to the ledger.
    """

    stream_rejected = True
    stream_incomplete = True

    def __init__(self, message: str, *, usage: Any = None, anomalies: Any = None):
        super().__init__(message)
        self.stream_usage = copy.deepcopy(usage) if isinstance(usage, dict) and usage else None
        self.anomalies = list(anomalies or [])


STREAM_403_WORDS = {
    "content_filter": "The provider's content filter stopped this request.",
    "access_refused": "The provider refused access to this request.",
    "unattributed_403": "The provider reported HTTP 403 on a stream that could not be tied to this request.",
}

STREAM_403_TIMEOUT_WORDS = "The provider reported HTTP 403 in a stream timeout."


class ProviderStreamError(IncompleteProviderStream):
    """An explicit SSE error, distinct from an EOF or a socket failure.

    A provider fact, not an unknown outcome: no ``code``; the body's numeric
    ``error.code`` becomes ``status_code`` so the classifier files it through
    its ordinary status ladder, and a frame without one is ``stream_rejected``.
    ``explicit_timeout`` is read from typed fields only, never the message: an
    HTTP-shaped 408/504, OpenRouter's ``metadata.error_type=timeout``, or
    Anthropic's documented ``error.type=timeout_error`` (API errors contract).
    """

    code = ""

    def __init__(self, body: dict, *, usage: Any = None, prior_usage: list[dict] | None = None):
        self.body = copy.deepcopy(body)
        error = body.get("error")
        error = error if isinstance(error, dict) else {}
        code = error.get("code")
        numeric = isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599
        self.status_code = code if numeric else 200
        metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
        self.explicit_timeout = ((numeric and code in (408, 504)) or metadata.get("error_type") == "timeout"
                                 or error.get("type") == "timeout_error")
        # #4284 recorded this exact error.metadata.error_type beside a numeric error.code on a Chat stream.
        # It refines the displayed 403 only; an absent or unfamiliar type supplies no more specific cause.
        self._frame_403_kind = (
            ("content_filter" if metadata.get("error_type") == "content_policy_violation" else "access_refused")
            if numeric and code == 403 and not self.explicit_timeout else ""
        )
        # Without an HTTP-shaped code the frame is the provider's own terminal
        # verdict on this stream (an overload/api_error shape, a finish_reason of
        # "error"): filed like a rejected body — provider_error, no same-request
        # repeat, the cross-model chain eligible — never an unknown outcome.
        self.stream_rejected = not numeric
        self.type = str(error.get("type") or error.get("code") or "provider_stream_error")
        self.provider_message = str(error.get("message") or "")
        # OpenRouter's opt-in routing receipt (``X-OpenRouter-Metadata``) rides beside
        # ``error``: each upstream attempt's provider, model and status, never its text.
        receipt = body.get("openrouter_metadata")
        self.openrouter_metadata = copy.deepcopy(receipt) if isinstance(receipt, dict) else None
        self.stream_usage = copy.deepcopy(usage) if isinstance(usage, dict) and usage else None
        # The terminal body, earlier reports, and the legacy cumulative usage
        # view are different sources. Only an explicit Chat error carries these reports.
        self.stream_prior_usage = prior_usage
        # Keep producer facts in body/private evidence. Text-only pre-routing
        # classifiers must not turn an HTTP-200 SSE failure into a free rejection.
        super().__init__("Provider reported an SSE error after stream dispatch")

    @property
    def stream_403_display_kind(self) -> str:
        if self._frame_403_kind and (getattr(self, "stream_receipt", None) or {}).get("generation_conflict"):
            return "unattributed_403"
        return self._frame_403_kind

    @property
    def numeric_stream_403(self) -> bool:
        """Privacy applies to the frame's status, independently of diagnosis and timeout."""
        return self.status_code == 403

    @property
    def display_message(self) -> str:
        return (STREAM_403_WORDS.get(self.stream_403_display_kind, STREAM_403_TIMEOUT_WORDS)
                if self.numeric_stream_403 else "")


# The usage key under which the Chat adapter states its selected choice's label from the receipt's
# ``later_output_limits``: a plain string, host-owned like ``response_finish_reason``, which it never replaces.
LATER_OUTPUT_LIMIT_USAGE_KEY = "_chat_later_output_limit"


class AssembledResponse:
    """The existing response readers share this detached, non-iterator value."""

    def __init__(self, body: dict):
        self.body = body

    def model_dump(self, **_options):  # the assembled body is already exactly the wire's fields
        return copy.deepcopy(self.body)

    def json(self):
        return self.model_dump()


_IDENTITY_KEYS = frozenset({"type", "role", "format", "id"})
_ANOMALY_KEEP = 16


def _valid_index(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _index(value: Any) -> int:
    if not _valid_index(value):
        raise IncompleteProviderStream("Stream item lacks a non-negative integer index")
    return value


def _adjacent(last: Any, item: dict) -> bool:
    """Continuation of the last record: ``type`` and ``id`` absent on either side or equal.

    Unsigned text records must stay id-less-mergeable (the #856 fix itself); a signed
    record is closed by its signature (``_closed_by_signature``). Opaque
    ``reasoning.encrypted`` data stays discrete only by the provider's ``id``: it
    usually carries one, and two id-less encrypted records in a row would fuse
    (recorded without an id, never yet two in a row).
    """
    return isinstance(last, dict) and all(
        last.get(key) is None or item.get(key) is None or last.get(key) == item.get(key)
        for key in ("type", "id"))


def _closed_by_signature(last: dict, item: dict) -> bool:
    """A signature is the last fact of the record it signs: content after it opens the next one.

    OpenRouter streams the thinking blocks of one Anthropic answer id-less, each ending
    in a signature-only delta (a signature arrives whole, in one delta), and their
    ``index`` is a block ordinal there while Gemini repeats 0, so ``index`` cannot be
    the boundary; a delta that adds nothing still joins the signed record. A record
    fused from two blocks is refused on replay; OpenRouter's own SDK fuses them too
    (keeping the first signature), so it is no reference for this boundary.
    """
    return (isinstance(last.get("signature"), str) and bool(last["signature"])
            and any(item.get(field) for field in ("text", "summary", "data", "signature")))


def _delta(target: dict, update: dict, note: Callable[[str], None], *,
           chat_path: tuple | None = None) -> None:
    """Fold a delta; disclose shape/identity conflicts without raising.

    Only Chat messages supply ``chat_path`` (choice, index, then wire fields),
    so call-name compatibility cannot change unrelated names or native deltas.
    """
    for key, value in update.items():
        current = target.get(key)
        if value is None:
            target.setdefault(key, None)
        elif isinstance(value, dict):
            if current is None:
                current = target[key] = {}
            if not isinstance(current, dict):
                note(f"{key}: object delta onto {type(current).__name__}; kept first shape")
                continue
            _delta(current, value, note, chat_path=(*chat_path, key) if chat_path is not None else None)
        elif isinstance(value, list):
            if current is None:
                current = target[key] = []
            if not isinstance(current, list):
                note(f"{key}: list delta onto {type(current).__name__}; kept first shape")
                continue
            for item in value:
                _merge_list_item(key, current, item, note,
                                 chat_path=(*chat_path, key) if chat_path is not None else None)
        elif isinstance(value, str) and key not in _IDENTITY_KEYS:
            if current is not None and not isinstance(current, str):
                note(f"{key}: text delta onto {type(current).__name__}; kept first shape")
                continue
            if key == "name" and current and value and chat_path is not None and (
                    (len(chat_path) == 3 and chat_path[2] == "function_call")
                    or (len(chat_path) == 5 and chat_path[2] == "tool_calls"
                        and chat_path[4] in {"function", "custom"})):
                # Chat call names alone tolerate a repeat of the accumulated value.
                # This compatibility choice interprets a,a as a rather than aa;
                # other fragments still append, without guessing a callable name.
                address = ".".join(str(part) for part in (*chat_path, key))
                if current == value:
                    note(f"{address}: equal name value not appended")
                    continue
                note(f"{address}: different name values concatenated")
            target[key] = (current or "") + value
        elif key in _IDENTITY_KEYS:
            if current is None:
                target[key] = copy.deepcopy(value)
            elif current != value:
                note(f"{key}: {current!r} then {value!r}; kept first")
        elif isinstance(current, (dict, list, str)):
            note(f"{key}: {type(value).__name__} delta onto {type(current).__name__}; kept first shape")
        else:
            target[key] = copy.deepcopy(value)


def _merge_list_item(key: str, current: list, item: Any, note: Callable[[str], None], *,
                     chat_path: tuple | None = None) -> None:
    """List identity is a property of the wire field: ``reasoning_details`` records are
    reassembled by type transition and closed by their signature (the ``index`` they
    carry is no record key on every route); every other list keys on ``index``, and an
    index-less tool-call fragment continues the last call."""
    if not isinstance(item, dict):
        current.append(copy.deepcopy(item))
        return
    match = None
    if key == "reasoning_details":
        if "type" not in item:
            note(f"{key}: item without type")
        if current and _adjacent(current[-1], item) and not _closed_by_signature(current[-1], item):
            match = current[-1]
    else:
        index = item.get("index")
        if "index" in item and not _valid_index(index):
            note(f"{key}: index {index!r} is not a non-negative integer; treated as absent")
            index = None
        if index is not None:
            match = next((row for row in current if isinstance(row, dict) and row.get("index") == index), None)
            if match is None:
                match = {"index": index}
                current.append(match)
        elif key == "tool_calls":
            if current and _adjacent(current[-1], item):
                match = current[-1]
            note(f"{key}: item without index; {'merged into the last call' if match else 'appended'}")
    if match is None:
        current.append(copy.deepcopy(item))
    else:
        _delta(match, item, note,
               chat_path=(*chat_path, match.get("index", "last")) if chat_path is not None else None)


def _has_text(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _tool_call_problem(call: Any) -> str:
    """Why a tool call cannot be executed; empty when it is structurally complete."""
    if not isinstance(call, dict):
        return f"is {type(call).__name__}, not an object"
    if not isinstance(call.get("id"), str) or not call["id"]:
        return "id missing"
    # Structural completeness is id + name + arguments; a fragment set that never
    # carried ``type`` is the same shape the non-stream path executes.
    kind = call.get("type") or next((k for k in ("function", "custom") if isinstance(call.get(k), dict)), None)
    if kind not in {"function", "custom"}:
        return f"type {kind!r}"
    payload = call.get(kind)
    if not isinstance(payload, dict) or not isinstance(payload.get("name"), str) or not payload["name"]:
        return f"{kind}.name missing"
    field = "arguments" if kind == "function" else "input"
    if not isinstance(payload.get(field), str):
        return f"{kind}.{field} is not text"
    return ""


class _Accumulator:
    """Shared ledger of forgiven wire irregularities: the first few verbatim plus a total."""

    def __init__(self) -> None:
        self.anomalies: list[str] = []
        self.anomaly_count = 0
        self.done = False

    def _note(self, text: str) -> None:
        self.anomaly_count += 1
        if len(self.anomalies) < _ANOMALY_KEEP:
            self.anomalies.append(text)

    def anomaly_facts(self) -> dict:
        return {"count": self.anomaly_count, "first": list(self.anomalies)}


class ChatAccumulator(_Accumulator):
    def __init__(self, expected_choices: int = 1, on_generation_id: Callable | None = None, *, attempt_id: str = "",
                 provider: str = ""):
        super().__init__()
        self.body: dict = {"object": "chat.completion"}
        own = ("meta",) if provider == "aimlapi" else ()  # its upstream and amount (``stated_meta``)
        self.report_keys = ("usage", "total_cost_usd", "openrouter_metadata", *own)
        self.merge_usage = held_usage if own else merge_usage_reports  # BYOK fee outlives a bare ``cost`` (held_usage)
        self.choices: dict[int, dict] = {}
        self.expected_choices = expected_choices
        self.on_generation_id = on_generation_id
        self.usage_reports: list[dict] = []
        self.terminal_usage_start: int | None = None
        self.later_output_limits: dict[int, str] = {}  # choice index -> an output limit stated after its kept finish
        self.token_receipt = ChatUsageReceipt(attempt_id, provider)

    def accept(self, event: str, data: str) -> None:
        if self.done:
            self._note("data after [DONE]; ignored")
            return
        if data == "[DONE]":
            self.done = True
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            self._note("chunk is not JSON; skipped")
            return
        if not isinstance(chunk, dict):
            self._note(f"chunk is {type(chunk).__name__}, not an object; skipped")
            return
        if self.on_generation_id is not None:
            self.on_generation_id(chunk.get("id"))
        self.token_receipt.observe_frame(chunk)
        self.token_receipt.tiers.observe(chunk)  # Chat alone states its tier per frame; elsewhere the envelope does
        if isinstance(chunk.get("error"), dict):
            # The exception carries this frame's total verbatim. Keep the preceding envelope as a fallback.
            _snapshot(self.body, {key: value for key, value in chunk.items()
                                  if key not in {"choices", "usage", "object", "total_cost_usd"}})
            raise ProviderStreamError(chunk, usage=merge_usage_reports(self.body.get("usage"), chunk.get("usage")),
                                      prior_usage=self.usage_reports)
        report = {key: chunk[key] for key in self.report_keys if chunk.get(key) is not None}
        for key, value in chunk.items():
            if key == "service_tier":
                self.body[key] = value  # A later explicit null withdraws an earlier tier.
                continue
            if key in {"choices", "object", "obfuscation"} or value is None:
                continue
            if key in {"id", "model"} and self.body.get(key) not in (None, value):
                self._note(f"{key}: {self.body[key]!r} then {value!r}; kept first")
                continue
            if key == "total_cost_usd" and provider_cost_value(value) is None and provider_cost_value(self.body.get(key)) is not None:
                self._note("invalid total_cost_usd after a reported price; kept the earlier amount")
                continue
            if key == "usage":
                if not isinstance(value, dict):  # reports nothing; the frame itself stays in the private wire
                    self._note(f"usage is {type(value).__name__}, not an object; skipped")
                    continue
                self.body[key] = self.merge_usage(self.body.get(key), value)
            else:
                _snapshot(self.body, {key: value})
        choices = chunk.get("choices")
        if isinstance(choices, list):
            for position, update in enumerate(choices):
                self._accept_choice(position, update, chunk)
            if self.terminal_usage_start is None and self._choices_finished():
                self.terminal_usage_start = len(self.usage_reports)
        elif choices is not None:
            self._note(f"choices is {type(choices).__name__}, not a list; skipped")
        if report:  # A failing choice passes this chunk as terminal, never also as a prior report.
            self.usage_reports.append(report)

    def _accept_choice(self, position: int, update: Any, chunk: dict) -> None:
        if not isinstance(update, dict):
            self._note(f"choice at position {position} is not an object; skipped")
            return
        index = update.get("index")
        if not _valid_index(index) or (self.expected_choices == 1 and index != 0):
            index = 0 if self.expected_choices == 1 else position
            self._note(f"choice at position {position}: index {update.get('index')!r}; used {index}")
        delta = update.get("delta")
        if not isinstance(delta, dict):
            # A choice may legitimately carry only its terminal facts (a
            # finish_reason frame without a delta); forgive the shape and keep
            # judging completeness from what the frame does say.
            self._note(f"choice {index}: delta is {type(delta).__name__}, not an object; treated as empty")
            delta = {}
        choice = self.choices.setdefault(index, {"index": index, "message": {"role": "assistant", "content": None}})
        # OpenRouter's final usage frame repeats finish_reason and an empty
        # delta. It updates accounting without creating a second answer.
        substantive = any(value not in (None, "", [], {}) for key, value in delta.items() if key != "role")
        if choice.get("finish_reason") and substantive:
            self._note(f"choice {index}: content after finish_reason {choice['finish_reason']!r}; accepted")
        _delta(choice["message"], delta, self._note, chat_path=("choice", index))
        logprobs = update.get("logprobs")
        if isinstance(logprobs, dict):
            _delta(choice.setdefault("logprobs", {}), logprobs, self._note)
        elif logprobs is not None:
            self._note(f"choice {index}: logprobs is {type(logprobs).__name__}, not an object; skipped")
        finish = update.get("finish_reason")
        if finish is not None:
            if not isinstance(finish, str) or not finish:
                self._note(f"choice {index}: finish_reason {finish!r} is not a non-empty string; ignored")
            elif finish == "error":
                raise ProviderStreamError({**chunk, "error": {"type": "stream_finish_error"}},
                                          usage=self.body.get("usage"), prior_usage=self.usage_reports)
            elif choice.get("finish_reason") not in (None, finish):
                self._note(f"choice {index}: finish_reason {choice['finish_reason']!r} then {finish!r}; kept first")
                if (finish.strip().lower() in OUTPUT_LIMIT_FINISH_REASONS
                        and choice["finish_reason"].strip().lower() not in OUTPUT_LIMIT_FINISH_REASONS):
                    self.later_output_limits.setdefault(index, finish)  # beside the kept finish, never instead of it
            else:
                choice["finish_reason"] = finish
        _snapshot(choice, {key: value for key, value in update.items()
                           if key not in {"delta", "logprobs", "index", "finish_reason"}})

    def _choices_finished(self) -> bool:
        return (set(self.choices) == set(range(self.expected_choices))
                and all(choice.get("finish_reason") for choice in self.choices.values()))

    def result(self) -> dict:
        """Judge once, after terminal framing: unknown outcome vs. unusable body."""
        if not self.done:
            # A body the provider closed cleanly after every choice finished is
            # terminal framing too ([DONE] is the other witness); a close before
            # that is the one unknown outcome this assembler still reports.
            if not self._choices_finished():
                raise IncompleteProviderStream("Stream ended without complete terminal framing")
            self._note("stream closed without [DONE] after every choice finished")
            self.done = True
        if set(self.choices) != set(range(self.expected_choices)):
            self._reject(f"choices {sorted(self.choices)} present, {self.expected_choices} expected")
        body = self.partial()
        for choice in body["choices"]:
            path = f"choice {choice['index']}"
            if not choice.get("finish_reason"):
                self._reject(f"{path}: no finish_reason after the terminal frame")
            message = choice["message"]
            calls = message.get("tool_calls")
            if calls is not None and not isinstance(calls, list):
                self._reject(f"{path}: tool_calls is {type(calls).__name__}, not a list")
            for position, call in enumerate(calls or []):
                problem = _tool_call_problem(call)
                if problem:
                    self._reject(f"{path} tool call {position}: {problem}")
            legacy = message.get("function_call")
            if legacy is not None and (not isinstance(legacy, dict) or not isinstance(legacy.get("name"), str)
                                       or not legacy["name"] or not isinstance(legacy.get("arguments"), str)):
                self._reject(f"{path} function_call: name or arguments incomplete")
        if "meta" in self.report_keys and self.usage_reports and self.terminal_usage_start is not None:
            body["usage"] = aimlapi_stream_usage(body.get("usage", {}), self.usage_reports, self.terminal_usage_start)
        return body

    def _reject(self, detail: str) -> None:
        raise RejectedProviderStream(f"Stream rejected after terminal framing: {detail}",
                                     usage=self.body.get("usage"), anomalies=self.anomalies)

    def output_received(self) -> bool:
        """Whether a typed model-output field carried non-blank text before the stream ended.

        Content, reasoning text or summary, encrypted reasoning data and tool-call argument
        text count; a role, an id, a name-only call start, usage and keep-alives do not.
        """
        for choice in self.choices.values():
            message = choice["message"]
            details = message.get("reasoning_details")
            calls = message.get("tool_calls")
            payloads = [call.get(kind) for call in (calls if isinstance(calls, list) else [])
                        if isinstance(call, dict) for kind in ("function", "custom")]
            if (any(_has_text(message.get(key)) for key in ("content", "reasoning", "reasoning_content"))
                    or any(isinstance(row, dict) and any(_has_text(row.get(key)) for key in ("text", "summary", "data"))
                           for row in (details if isinstance(details, list) else []))
                    or any(isinstance(payload, dict) and (_has_text(payload.get("arguments")) or _has_text(payload.get("input")))
                           for payload in (*payloads, message.get("function_call")))):
                return True
        return False

    def partial(self) -> dict:
        body = copy.deepcopy(self.body)
        _snapshot(body, {"meta": stated_meta(self.usage_reports)})  # AI/ML API's alone; other routes' stays as sent
        body["choices"] = [copy.deepcopy(self.choices[key]) for key in sorted(self.choices)]
        for choice in body["choices"]:
            calls = choice["message"].get("tool_calls")
            if isinstance(calls, list) and calls:
                if all(isinstance(call, dict) and _valid_index(call.get("index")) for call in calls):
                    calls.sort(key=lambda call: call["index"])
                for call in calls:
                    if isinstance(call, dict):
                        call.pop("index", None)
        return body


class AnthropicAccumulator(_Accumulator):
    def __init__(self, *, attempt_id: str = ""):
        super().__init__()
        self.body: dict = {}
        self.blocks: dict[int, dict] = {}
        self.open_blocks: set[int] = set()
        self.usage_final = False  # message_delta closes the usage phase, even if no usage was reported
        self.inputs: dict[int, str] = {}
        self.token_receipt = ChatUsageReceipt(attempt_id)

    def accept(self, event: str, data: str) -> None:
        if self.done:
            self._note("data after message_stop; ignored")
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            raise IncompleteProviderStream("Native stream chunk is not JSON") from None
        if not isinstance(chunk, dict):
            raise IncompleteProviderStream("Native stream chunk is not an object")
        kind = chunk.get("type")
        if event and event != kind:
            raise IncompleteProviderStream("Native SSE event differs from payload type")
        if kind in {"error", "message_start", "message_delta"}:
            # The receipt keeps each usage object the wire actually sent, in wire order, before its frame can raise:
            # a lower-bound start and an error frame's own included. Money is settled apart from it: an envelope
            # price is no usage object, and unfinished counters price nothing.
            self.token_receipt.observe_frame(chunk.get("message") if kind == "message_start" else chunk)
        if kind == "error":
            # message_start's usage is a lower-bound snapshot (final output tokens
            # arrive in message_delta): an aborted native stream keeps its
            # unresolved upper bound rather than settling on an understatement.
            raise ProviderStreamError(chunk)
        if kind == "ping":
            return
        if kind == "message_start":
            if self.body or not isinstance(chunk.get("message"), dict):
                raise IncompleteProviderStream("Invalid native message start")
            self.body = copy.deepcopy(chunk["message"])
            if self.body.get("content"):
                raise IncompleteProviderStream("Native message start contains unexpected blocks")
        elif kind == "content_block_start":
            index = _index(chunk.get("index"))
            if (not self.body or self.body.get("stop_reason") or index in self.blocks
                    or not isinstance(chunk.get("content_block"), dict)):
                raise IncompleteProviderStream("Invalid native block start")
            self.blocks[index] = copy.deepcopy(chunk["content_block"])
            self.open_blocks.add(index)
        elif kind in {"content_block_delta", "content_block_stop"}:
            index = _index(chunk.get("index"))
            if index not in self.open_blocks:
                raise IncompleteProviderStream("Native block delta/stop without an open block")
            block = self.blocks[index]
            if kind == "content_block_stop":
                self.open_blocks.remove(index)
                if index in self.inputs:
                    try:
                        block["input"] = json.loads(self.inputs[index])
                    except ValueError:
                        self._note(f"block {index}: tool input is not JSON; left for the terminal verdict")
                        block["input"] = self.inputs[index]
                return
            delta = chunk.get("delta")
            if not isinstance(delta, dict):
                raise IncompleteProviderStream("Native block lacks delta")
            delta_type = delta.get("type")
            if delta_type == "input_json_delta":
                if block.get("type") not in {"tool_use", "server_tool_use"}:
                    raise IncompleteProviderStream("Native input delta belongs to a non-tool block")
                fragment = delta.get("partial_json")
                if not isinstance(fragment, str):
                    raise IncompleteProviderStream("Native input delta is not text")
                self.inputs[index] = self.inputs.get(index, "") + fragment
            elif delta_type == "citations_delta":
                block.setdefault("citations", []).append(copy.deepcopy(delta["citation"]))
            else:
                _delta(block, {key: value for key, value in delta.items() if key != "type"}, self._note)
        elif kind == "message_delta":
            if not self.body or self.open_blocks:
                raise IncompleteProviderStream("Native message delta before blocks finished")
            _snapshot(self.body, chunk.get("delta") or {})
            if isinstance(delta_usage := chunk.get("usage"), dict):
                self.body["usage"] = merge_usage_reports(self.body.get("usage"), delta_usage)
            self.usage_final = True
        elif kind == "message_stop":
            self.done = True
        # Future non-content events are retained in the exact wire evidence.

    def result(self) -> dict:
        """Judge once, after ``message_stop``: unknown outcome vs. unusable body."""
        if not self.done:
            raise IncompleteProviderStream("Native stream ended without complete terminal framing")
        if not self.body:
            self._reject("message_stop without a message_start")
        if self.open_blocks:
            self._reject(f"blocks {sorted(self.open_blocks)} never stopped")
        if not self.body.get("stop_reason"):
            self._reject("no stop_reason after message_stop")
        if set(self.blocks) != set(range(len(self.blocks))):
            self._reject(f"block indices {sorted(self.blocks)} are not contiguous")
        for index, block in self.blocks.items():
            kind = block.get("type")
            if kind in {"tool_use", "server_tool_use"} and (
                    not isinstance(block.get("id"), str) or not block["id"]
                    or not isinstance(block.get("name"), str) or not block["name"]
                    or not isinstance(block.get("input"), dict)):
                self._reject(f"block {index}: tool block lacks id, name or an object input")
            if kind == "thinking" and (not isinstance(block.get("thinking"), str)
                                       or not isinstance(block.get("signature"), str) or not block["signature"]):
                self._reject(f"block {index}: thinking block lacks its complete signature")
        return self.partial()

    def _reject(self, detail: str) -> None:
        # message_start's usage is a lower-bound snapshot: without message_delta the
        # attempt keeps its unresolved upper bound (same policy as the error branch).
        raise RejectedProviderStream(f"Native stream rejected after message_stop: {detail}",
                                     usage=self.body.get("usage") if self.usage_final else None,
                                     anomalies=self.anomalies)

    def output_received(self) -> bool:
        """Text, thinking or redacted-thinking data, or tool input text (``ChatAccumulator`` rule)."""
        return (any(isinstance(block, dict) and any(_has_text(block.get(key)) for key in ("text", "thinking", "data"))
                    for block in self.blocks.values())
                or any(_has_text(fragment) for fragment in self.inputs.values()))

    def partial(self) -> dict:
        return {**copy.deepcopy(self.body), "content": [copy.deepcopy(self.blocks[key]) for key in sorted(self.blocks)]}


class ResponsesAccumulator(_Accumulator):
    """Typed Responses events: the terminal ``response.completed``/``incomplete``/``failed`` event carries the
    whole Response; ``output_item.done`` items fill an absent terminal ``output``. Deltas only show that output
    arrived. An ``error`` event is the provider's own stream verdict; an end without a terminal event is an
    unknown outcome, never a reply."""

    _TERMINAL = frozenset({"response.completed", "response.incomplete", "response.failed"})

    def __init__(self):
        super().__init__()
        self.body: dict = {}
        self.items: dict[int, dict] = {}
        self.received = False

    def accept(self, event: str, data: str) -> None:
        if self.done:
            self._note("data after the terminal response event; ignored")
            return
        try:
            chunk = json.loads(data)
        except ValueError:
            raise IncompleteProviderStream("Responses stream event is not JSON") from None
        if not isinstance(chunk, dict):
            raise IncompleteProviderStream("Responses stream event is not an object")
        kind = str(chunk.get("type") or event or "")
        if kind == "error":
            raise ProviderStreamError({"error": {key: chunk.get(key) for key in ("code", "message", "param", "type")
                                                 if chunk.get(key) is not None}})
        if kind in self._TERMINAL or kind in {"response.created", "response.in_progress", "response.queued"}:
            if isinstance(chunk.get("response"), dict):
                self.body = copy.deepcopy(chunk["response"])
            self.done = kind in self._TERMINAL
        elif kind in {"response.output_item.added", "response.output_item.done"} and isinstance(chunk.get("item"), dict):
            self.items[_index(chunk.get("output_index"))] = copy.deepcopy(chunk["item"])
        elif kind.endswith(".delta") and _has_text(chunk.get("delta")):
            self.received = True
        # Other events (content parts, text done, summaries) are retained in the exact wire evidence.

    def result(self) -> dict:
        if not self.done:
            raise IncompleteProviderStream("Responses stream ended without a terminal response event")
        if not self.body.get("status"):
            raise RejectedProviderStream("Responses terminal event carried no response status",
                                         usage=self.body.get("usage"), anomalies=self.anomalies)
        return self.partial()

    def output_received(self) -> bool:
        return self.received or bool(self.items) or bool(self.body.get("output"))

    def partial(self) -> dict:
        body = copy.deepcopy(self.body)
        if not body.get("output") and self.items:
            body["output"] = [copy.deepcopy(self.items[key]) for key in sorted(self.items)]
        return body


class _SSEFrames:
    """Incremental UTF-8 SSE framing; only CR/LF are line delimiters."""

    def __init__(self):
        self.buffer = b""
        self.data: list[str] = []
        self.event = ""
        self.first_line = True

    def feed(self, chunk: bytes, *, final: bool = False):
        self.buffer += chunk
        while match := re.search(b"\r\n|\r|\n", self.buffer):
            if not final and match.group() == b"\r" and match.end() == len(self.buffer):
                break  # CRLF may straddle network chunks.
            line = self.buffer[:match.start()].decode("utf-8")
            self.buffer = self.buffer[match.end():]
            if self.first_line:
                line = line.removeprefix("\ufeff")
                self.first_line = False
            if not line:
                data, event = self.data, self.event
                self.data, self.event = [], ""
                if data:
                    yield event, "\n".join(data)
            elif not line.startswith(":"):
                field, _, value = line.partition(":")
                value = value[1:] if value.startswith(" ") else value
                if field == "data":
                    self.data.append(value)
                elif field == "event":
                    self.event = value


class _StreamAssembly:
    def __init__(self, response: Any, native: bool, expected_choices: int, *, defer_binding: bool = False,
                 responses: bool = False, opencode_go: bool = False, started_mono: float | None = None):
        from ouroboros.usage_accounting import (
            AttemptReservation, current_physical_attempt_drive_root, last_physical_attempt_capture,
        )

        capture, root = last_physical_attempt_capture(), current_physical_attempt_drive_root()
        self.reservation = (AttemptReservation(capture.attempt_id, root, capture.model, capture.provider, None)
                            if capture is not None and root is not None else None)
        self.cost_keys = ("cost",) if opencode_go else ("cost", "total_cost")
        self.defer_binding = defer_binding
        self.pending_generations = []
        self.generation_id = ""
        self.generation_conflict = False
        self.conflicting_generation_id = ""
        self.generation_binding_error = ""
        self.generation_bound = False
        attempt_id = self.reservation.attempt_id if self.reservation else ""
        self.accumulator = (AnthropicAccumulator(attempt_id=attempt_id) if native else
                            ResponsesAccumulator() if responses else
                            ChatAccumulator(expected_choices, self.observe_generation, attempt_id=attempt_id,
                                            provider=getattr(capture, "provider", "")))
        self.frames = _SSEFrames()
        self.raw: list[bytes] = []
        self._started_mono, self._ttft_ms = (time.monotonic() if started_mono is None else started_mono), None
        headers = getattr(response, "headers", {})
        self.observe_generation(headers.get("x-generation-id"))

    def observe_generation(self, generation_id: Any) -> None:
        """Bind once at first observation; preserve one conflicting observation too."""
        if (not isinstance(generation_id, str) or not generation_id
                or generation_id == self.generation_id or self.generation_conflict):
            return
        if self.generation_id:
            self.generation_conflict = True
            self.conflicting_generation_id = generation_id
        else:
            self.generation_id = generation_id
        self.pending_generations.append(generation_id)
        # The prior ID's write cannot certify a newly observed conflict.
        # Parsing can raise before the async caller drains this pending write.
        self.generation_bound = False
        if not self.defer_binding:
            self.bind_pending_generations()

    def bind_pending_generations(self) -> None:
        """One transaction per newly observed ID; async callers join off-loop."""
        pending, self.pending_generations = self.pending_generations, []
        self.generation_bound = False
        try:
            from ouroboros.usage_accounting import bind_provider_generation

            for generation_id in pending:
                bind_provider_generation(generation_id, reservation=self.reservation)
            self.generation_bound = bool(self.reservation) and not self.generation_binding_error
        except Exception as exc:
            # Evidence retention must not turn a usable answer into a retry.
            self.generation_binding_error = type(exc).__name__

    def attach_token_receipt(self, carrier: Any) -> None:
        """The attempt's observed counters ride its error or its reply, apart from any price (Chat, native Messages)."""
        if (receipt := getattr(self.accumulator, "token_receipt", None)) is not None:
            carrier._chat_usage_receipt = receipt

    def preserve_failure_usage(self, error: BaseException) -> None:
        """Money survives read/close/cancel errors independently of reply completeness."""
        self.attach_token_receipt(error)
        reports = getattr(self.accumulator, "usage_reports", [])  # a Chat stream's alone
        usage = self.accumulator.body.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        complete_usage = getattr(self.accumulator, "usage_final", self.accumulator.done)
        if retain_chat_failure_bill(error, reports, getattr(self.accumulator, "terminal_usage_start", None), usage,
                                    complete=complete_usage,
                                    aimlapi=self.reservation is not None and self.reservation.provider == "aimlapi"):
            return
        if self.cost_keys == ("cost",):
            usage = copy.deepcopy(usage)
            # The exact Go route (#3913): only its own ``usage.cost`` is a price. Its list price, plan
            # allowance and the envelope are different units, never this route's settlement fallbacks.
            # An explicit price remains authoritative even on a partial message (its counters may be partial).
            if not complete_usage and provider_cost_value(usage.get("cost")) is None:
                usage = {}
            received = getattr(error, "stream_usage", None)
            if isinstance(received, dict):
                cost = next((value for source in (received, usage) for key in self.cost_keys
                             if (value := provider_cost_value(source.get(key))) is not None), None)
                _snapshot(usage, received)
                if cost is not None:
                    usage["cost"] = cost
            if usage:
                error.stream_usage = usage
            return
        total = self.accumulator.body.get("total_cost_usd")
        if not complete_usage and reported_price(usage, total)[0] is None:
            # message_start and unfinished Chat streams can carry partial counters. Only the whole sourced amount
            # (a BYOK gateway fee needs its provider-billed share) settles a partial message; else it stays unresolved.
            usage = {}
        usage = merge_usage_reports(usage, getattr(error, "stream_usage", None))
        # Some providers report the bill on the envelope, before a read, close or terminal frame fails.
        # It follows a price in usage and the error body's own total, never overriding either one.
        body = getattr(error, "body", None)
        if (total is not None and not (isinstance(body, dict) and provider_cost_value(body.get("total_cost_usd")) is not None)
                and (usage or provider_cost_value(total) is not None)):
            usage = merge_usage_reports({"total_cost_usd": total}, usage)
        if usage:  # The stream's stated tiers join them too: they name those counters' tariff (``StreamTiers``).
            # A Chat envelope can still hold a tier that the terminal frame withdrew. Use its receipt instead.
            other = None if isinstance(self.accumulator, ChatAccumulator) else self.accumulator.body
            receipt = getattr(self.accumulator, "token_receipt", None)
            error.stream_usage = stream_tier(dict(usage), other, receipt.tiers.words() if receipt else ())

    def feed(self, chunk: bytes) -> bool:
        self.raw.append(chunk)
        # The socket's per-phase bound was narrowed at dispatch. A late physical
        # terminal still settles its original attempt; no cadence or wall-clock
        # watchdog abandons an in-flight stream to return its wrapper sooner.
        for event, data in self.frames.feed(chunk):
            self.accumulator.accept(event, data)
            if self._ttft_ms is None and self.accumulator.output_received():
                self._ttft_ms = round(max(0.0, time.monotonic() - self._started_mono) * 1000)
        return self.accumulator.done

    def retain(self, *, complete: bool, error: BaseException | None = None) -> dict:
        if error is not None:
            self.preserve_failure_usage(error)
        from ouroboros.usage_accounting import last_physical_attempt_capture

        capture = last_physical_attempt_capture()
        attempt_id = str(getattr(capture, "attempt_id", "") or "")
        facts = {"attempt_id": attempt_id, "complete": complete,
                 "generation_id": self.generation_id or self.accumulator.body.get("id", ""),
                 "duration_ms": round(max(0.0, time.monotonic() - self._started_mono) * 1000),
                 **({"ttft_ms": self._ttft_ms} if self._ttft_ms is not None else {}),
                 "anomalies": self.accumulator.anomaly_facts()}
        if limits := getattr(self.accumulator, "later_output_limits", None):  # Chat: per choice of this attempt
            facts["later_output_limits"] = {str(index): label for index, label in limits.items()}
        if error is not None:  # a failed reply's typed shape, never its text
            facts["model_output_received"] = self.accumulator.output_received()
            if isinstance(self.accumulator, ChatAccumulator) and getattr(error, "stream_prior_usage", None) is not None:
                # Keep non-usage work proof distinct from the text fact used by transport timeouts.
                facts["refusal_prior_work"] = refusal_body_conflicts({"choices": list(self.accumulator.choices.values())})
        if self.generation_conflict:
            facts["generation_conflict"] = True
            facts["conflicting_generation_id"] = self.conflicting_generation_id
        if self.generation_bound:
            facts["generation_bound"] = True
        if self.generation_binding_error:
            facts["generation_binding_error"] = self.generation_binding_error
        return retain_stream(self.raw, self.accumulator.partial(), facts, error)

    def result(self) -> dict:
        for event, data in self.frames.feed(b"", final=True):
            self.accumulator.accept(event, data)
        return self.accumulator.result()

    def completed_response(self, body: dict) -> AssembledResponse:
        body["_stream_receipt"] = self.retain(complete=True)  # this assembly's own, over any wire field of that name
        response = AssembledResponse(body)
        self.attach_token_receipt(response)
        return response


def retain_stream(raw, partial, facts, error=None):
    """Keep exact wire and partial assembly private under this attempt."""
    from ouroboros import config
    from ouroboros.observability import persist_call, write_blob
    from ouroboros.usage_accounting import current_usage_scope, current_physical_attempt_drive_root

    scope = current_usage_scope()
    attempt_id = facts["attempt_id"]
    wire = raw if isinstance(raw, (bytes, bytearray)) else b"".join(raw)
    evidence = {"wire_base64": base64.b64encode(wire).decode("ascii"),
                "partial_assembly": partial, **facts}
    try:
        if not attempt_id:
            raise RuntimeError("stream has no physical attempt identity")
        root = current_physical_attempt_drive_root() or (scope.drive_root if scope is not None else config.DATA_DIR)
        # Raw frames can contain private native signatures. Only the blob
        # reference and structural facts enter the ordinary public projection.
        raw_ref = write_blob(root, evidence, kind="json", task_id=getattr(scope, "task_id", ""))
        retained = persist_call(root, task_id=str(getattr(scope, "task_id", "") or "llm"),
                                call_id=f"physical_{attempt_id}_stream", call_type="physical_stream",
                                payload={**facts, "private_wire_ref": raw_ref}, manifest=facts)
        facts["manifest_ref"] = retained["manifest_ref"]
    except Exception as retention_error:
        facts["retention_error"] = type(retention_error).__name__
        if error is not None:
            error.stream_evidence = evidence
    if error is not None:
        error.stream_receipt = facts
        error.stream_incomplete = True
    return facts


def consume_stream(stream: Any, *, native: bool = False, expected_choices: int = 1,
                   responses: bool = False, opencode_go: bool = False, started_mono: float | None = None) -> AssembledResponse:
    from ouroboros.deadline_utils import accepted_stream_window, arm_stream_watchdog
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    response = stream if native else getattr(stream, "response", stream)
    assembly = _StreamAssembly(response, native, expected_choices, responses=responses, opencode_go=opencode_go, started_mono=started_mono)
    interrupted, cancel_timers, reason = arm_stream_watchdog(response.close)
    try:
        if reason:
            raise PhysicalDispatchInterrupted(reason)
        chunks = response.iter_content(chunk_size=8192) if native else response.iter_bytes()
        for chunk in chunks:
            _rem, reason = accepted_stream_window()
            if reason:
                raise PhysicalDispatchInterrupted(reason)
            if assembly.feed(chunk):
                break
        body = assembly.result()
        response.close()
    except BaseException as exc:
        if interrupted and not assembly.accumulator.done and not isinstance(exc, PhysicalDispatchInterrupted):
            exc = PhysicalDispatchInterrupted(interrupted[0])
        # A rejected body that reached its terminal frame is complete wire.
        assembly.retain(complete=assembly.accumulator.done, error=exc)
        try:
            response.close()
        except BaseException:
            pass  # Cleanup cannot replace the original stream/cancellation cause.
        raise exc
    finally:
        cancel_timers()
    return assembly.completed_response(body)


async def consume_stream_async(stream: Any, *, expected_choices: int = 1, responses: bool = False,
                               opencode_go: bool = False, started_mono: float | None = None) -> AssembledResponse:
    from ouroboros._usage_wait import presend_off_loop
    from ouroboros.deadline_utils import next_stream_chunk_async

    response = getattr(stream, "response", stream)
    assembly = _StreamAssembly(response, False, expected_choices, defer_binding=True, responses=responses,
                               opencode_go=opencode_go, started_mono=started_mono)
    try:
        if assembly.pending_generations:
            await presend_off_loop(assembly.bind_pending_generations)
        aiter = response.aiter_bytes().__aiter__()
        while True:
            ok, chunk = await next_stream_chunk_async(aiter)
            if not ok:
                break
            done = assembly.feed(chunk)
            if assembly.pending_generations:
                await presend_off_loop(assembly.bind_pending_generations)
            if done:
                break
        body = assembly.result()
        if assembly.pending_generations:
            await presend_off_loop(assembly.bind_pending_generations)
        await response.aclose()
    except BaseException as exc:
        assembly.retain(complete=assembly.accumulator.done, error=exc)
        try:
            await response.aclose()
        except BaseException:
            pass
        raise
    return assembly.completed_response(body)

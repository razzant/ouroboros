"""The host clock line sealed into each Main physical model send (#1320, owner 6A/7A).

A task's context is captured once per run, so its ``context_captured_at`` stops
being "now" after the first round. Main instead reads the time of the request it
is answering: every NEW physical candidate a Main call prepares ends with one
host-authored clock line, sampled at that preparation — after any host wait
(backoff, quota wait, account rotation), before the candidate is measured,
priced, sealed and sent — in UTC and, when the sending client reported a valid
IANA zone, in that zone. An absent or unloadable zone is named unknown; the
server's own zone is never presented as the owner's.

Scope: only a Main send binds a policy (``loop_llm_call._send_main_candidate``);
delegated children, Presence, reviewers and helper calls made inside a Main call
(vision, reclaim summaries) bind none and their bytes are unchanged. Every loop that
sends through that seam still keeps a recovery send's omission of replayed reasoning
(below); native review calls ``chat`` directly and adopts only an answered
omission of a bound Z.ai echo.

Identity: every new physical send samples anew, including compatibility and
processing retries. Request-wire rebinding preserves the canonical tool source
and its applied actions. Rejoining one idempotent invocation retains its bytes.
The line of the send whose response came back becomes canonical history,
appended just before the answer (``main_send_scope``), so the next request
extends the last one byte for byte (OpenAI-family caches reuse only an exact
prefix, #906) and a replay shows what the model actually read; for the same
reason the history keeps a recovery send's omission of replayed reasoning. A line
no response consumed is never kept. A priced lookahead (the forced final) carries
a line of its own sample, so it is advice only: equal width is not equal
tokens. The final admission reads the FRESH request — its clock-free digest
(``AttemptRequest.candidate_clock_free_sha256``) must match the lookahead's,
and its OWN price must fit (``loop_forced_finalization._forced_admission_predicate``).
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Tuple

log = logging.getLogger(__name__)

# Task types whose loop is not an acting Main mind (the ingress responder and
# host summarizer/review passes); delegated children are excluded by role.
_NON_MAIN_TASK_TYPES = frozenset({"presence", "review", "summarize"})
CLOCK_NOTE_PREFIX = "[Host clock at this request: "
# The kept line is typed host state: a later line supersedes it (``context_source_view``).
CLOCK_ROW_NAME = "ouroboros_send_clock"


@dataclass(frozen=True)
class SendClockPolicy:
    """Main's opt-in; ``zone`` is a validated IANA name or ``""`` (unknown)."""

    zone: str = ""


def main_clock_policy(task_metadata: Any, *, task_type: str = "") -> Optional[SendClockPolicy]:
    """The policy of a Main loop, or None for a child, Presence or helper loop.

    The zone is the one the task's origin client reported
    (``metadata.client_surface.timezone``), re-validated here.
    """
    from ouroboros.client_surface import normalize_timezone_name

    meta = task_metadata if isinstance(task_metadata, dict) else {}
    if (str(meta.get("delegation_role") or "").strip().lower() == "subagent"
            or str(task_type or "").strip().lower() in _NON_MAIN_TASK_TYPES):
        return None
    surface = meta.get("client_surface") if isinstance(meta.get("client_surface"), dict) else {}
    return SendClockPolicy(zone=normalize_timezone_name(surface.get("timezone")))


def _now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def render_clock_note(policy: SendClockPolicy, when: _dt.datetime) -> str:
    """Fixed width per policy: two samples differ in digits only, never in length."""
    utc = when.astimezone(_dt.timezone.utc).replace(microsecond=0)
    text = f"{CLOCK_NOTE_PREFIX}{utc.strftime('%Y-%m-%dT%H:%M:%SZ')} UTC"
    zone = None
    if policy.zone:
        try:
            from zoneinfo import ZoneInfo

            zone = ZoneInfo(policy.zone)
        except Exception:
            zone = None
    if zone is None:
        return text + "; sender's time zone unknown]"
    local = utc.astimezone(zone)
    offset = local.strftime("%z")
    return (f"{text}; sender's zone {policy.zone}: {local.strftime('%Y-%m-%d %H:%M:%S')} "
            f"(UTC{offset[:3]}:{offset[3:5]})]")


@dataclass
class MainSendClock:
    """One Main model call's clock custody: its policy and the lines it stamped.

    ``MainSendClock(None).bound()`` suspends an outer clock: helper calls made inside
    a Main call (vision, reclaim summaries) carry no line.
    """

    policy: Optional[SendClockPolicy]
    notes: List[str] = field(default_factory=list)
    by_candidate: Dict[str, str] = field(default_factory=dict)

    @contextlib.contextmanager
    def bound(self) -> Iterator["MainSendClock"]:
        token = _SCOPE.set(self if self.policy is not None else None)
        try:
            yield self
        finally:
            _SCOPE.reset(token)

    def consumed_note(self) -> Optional[str]:
        """The line of the candidate that produced this call's response, if known.

        Read from the ledger's own capture of the last physical attempt, never
        guessed from the order of stamping.
        """
        from ouroboros.usage_accounting import last_physical_attempt_capture

        capture = last_physical_attempt_capture()
        if capture is None or capture.state not in {"settled", "dispatched"}:
            return None
        return self.by_candidate.get(str(capture.candidate_raw_sha256 or ""))


_SCOPE: contextvars.ContextVar[Optional[MainSendClock]] = contextvars.ContextVar(
    "ouroboros_main_send_clock", default=None,
)


@contextlib.contextmanager
def main_send_scope(policy: Optional[SendClockPolicy],
                    canonical: Optional[List[Dict[str, Any]]] = None, *,
                    source_target: tuple | None = None, adopt_general_reasoning: bool = True) -> Iterator[MainSendClock]:
    """Bind one Main send's clock; when the provider returned, replay its line.

    The consumed line is appended to ``canonical`` (the loop's transcript) before
    the caller appends the answer, so the canonical history is exactly what the
    model read and a prefix of the next request. For the same reason the ``canonical``
    of every loop sending through this scope adopts the omission of replayed reasoning
    by a recovery send this scope's call got its answer from (``reasoning_artifacts.pop_replay_omission``):
    a provider may bind a thinking block to the prefix it was produced on, so
    restoring the omitted blocks can get every later request refused. A raised send
    replays nothing. Without a policy the scope suspends any outer clock and adds
    no line. A native review adopts only a bound echo omission, keeping its existing
    treatment of other providers' reasoning.
    """
    from ouroboros.reasoning_artifacts import omit_bound_reasoning_echo, pop_replay_omission

    pop_replay_omission()  # only an omission by this scope's own send counts
    clock = MainSendClock(policy)
    with clock.bound():
        yield clock
    omission = pop_replay_omission()
    if isinstance(canonical, list) and (isinstance(omission, list) or (omission and adopt_general_reasoning)):
        from ouroboros.context_renewal import preserve_native_fold_holds
        from ouroboros.llm import LLMClient

        prepared = (omit_bound_reasoning_echo(canonical, omission) if isinstance(omission, list)
                    else LLMClient._strip_openrouter_roundtrip_metadata(canonical, keep_reasoning_content=True))
        canonical[:] = preserve_native_fold_holds(canonical, prepared, source_target=source_target)
        log.warning("The answered recovery send omitted the replayed reasoning; the transcript adopts the omission")
    note = clock.consumed_note() if policy is not None else None
    if note and isinstance(canonical, list):
        from ouroboros.context_budget import bound_host_row

        canonical.append(bound_host_row(CLOCK_ROW_NAME, note))  # typed host state; the wire copy drops the keys


def _tail_note(messages: List[Any], notes: List[str], alternating: Any = False,
               joined: bool = False) -> Tuple[Optional[str], List[Any]]:
    """``(this call's line at the tail or None, a copy of messages without it)``; ``alternating``: the copy a strict
    template accepts (``_joined_tail_note``); ``joined``: the paged form's last message, whose text the line ends
    (``_unglued``), else a row of its own."""
    rest = list(messages or [])
    last = rest[-1] if rest and notes else None
    if not isinstance(last, dict) or str(last.get("role") or "") != "user":
        return None, rest
    if alternating:
        return _joined_tail_note(rest, notes, _apart(alternating))
    content = last.get("content")
    if isinstance(content, str) and content in notes:
        return content, rest[:-1]
    block = content[-1] if isinstance(content, list) and content else None
    if (isinstance(block, dict) and set(block) == {"type", "text"}
            and block.get("type") == "text" and block.get("text") in notes):
        kept = content[:-1]
        return str(block["text"]), (rest[:-1] + [{**last, "content": kept}] if kept else rest[:-1])
    if joined and (found := _unglued(last, notes)) is not None:
        return found[0], [*rest[:-1], found[1]]
    return None, rest


_TEXT_PARTS = ("text", "input_text")  # a Chat part, a Responses input part


def _glued(last: Dict[str, Any], note: str) -> Optional[Dict[str, Any]]:
    """``last`` with ``note`` after ``TURN_SEPARATOR`` at the end of its text: a string's, or a list's last part when
    it is text, so the line stands as the next request's projection glues its kept row into the paged form's last
    message (``local_request_pages``) and a sealed copy carries as one block; None for any other content."""
    from ouroboros.llm_messages import TURN_SEPARATOR

    content = last.get("content")
    if isinstance(content, str):
        return {**last, "content": content + TURN_SEPARATOR + note}
    part = content[-1] if isinstance(content, list) and content else None
    if isinstance(part, dict) and part.get("type") in _TEXT_PARTS and isinstance(part.get("text"), str):
        return {**last, "content": [*content[:-1], {**part, "text": part["text"] + TURN_SEPARATOR + note}]}
    return None


def _unglued(last: Dict[str, Any], notes: List[str]) -> Optional[Tuple[str, Dict[str, Any]]]:
    """``(line, last without it)`` where ``_glued`` put one of this call's lines at the end of ``last``, checked by
    gluing it back; else None."""
    from ouroboros.llm_messages import TURN_SEPARATOR

    content = last.get("content")
    part = content[-1] if isinstance(content, list) and content and isinstance(content[-1], dict) else {}
    text = content if isinstance(content, str) else part.get("text") if part.get("type") in _TEXT_PARTS else None
    for note in reversed(notes) if isinstance(text, str) else ():
        if text.endswith(TURN_SEPARATOR + note):
            base = text[:-len(TURN_SEPARATOR + note)]
            row = {**last, "content": base if isinstance(content, str) else [*content[:-1], {**part, "text": base}]}
            if _glued(row, note) == last:
                return note, row
    return None


def _apart(alternating: Any) -> Any:
    """The rows an alternating copy keeps apart (``llm_messages.alternating_turns``), ``alternating`` being its fact."""
    return alternating.get("apart", ()) if isinstance(alternating, dict) else ()


def _joined_tail_note(rest: List[Any], notes: List[str], apart: Any = ()) -> Tuple[Optional[str], List[Any]]:
    """The line in an alternating copy, where ``stamp_clock_note`` joined it to the last user turn: that turn's whole
    content (with the bridge before it when the line alone needed one), or its suffix after the separator (a string's
    end, a list's last two parts). The copy without it is the one whose stamping gives these rows back exactly, the
    turns it keeps ``apart`` kept so again."""
    from ouroboros.llm_messages import TURN_BRIDGE, TURN_SEPARATOR, alternating_turns

    last = rest[-1]
    content = last.get("content")
    for note in reversed(notes):
        if content == note:
            twins = [rest[:-2], rest[:-1]] if len(rest) > 1 and rest[-2] == TURN_BRIDGE else [rest[:-1]]
        elif isinstance(content, str) and content.endswith(TURN_SEPARATOR + note):
            twins = [[*rest[:-1], {**last, "content": content[:-len(TURN_SEPARATOR + note)]}]]
        elif isinstance(content, list) and content[-2:] == [{"type": "text", "text": TURN_SEPARATOR},
                                                             {"type": "text", "text": note}]:
            twins = [[*rest[:-1], {**last, "content": content[:-2]}]]
        else:
            continue
        for twin in twins:
            if alternating_turns([*twin, {"role": "user", "content": note}], apart)[0] == rest:
                return note, twin
    return None, rest


def joined_tail_layout(target: Any) -> bool:
    """Whether the per-call ``target``'s copy ends with the paged form's last message (its insertion fact,
    ``local_request_pages.paged_rows``), whose text this call's line ends (``stamp_clock_note``); never a copy whose
    turns alternate."""
    layout = target.get("wire_layout") if isinstance(target, dict) else None
    notice = layout.get("notice") if isinstance(layout, dict) else None
    return isinstance(notice, dict) and notice.get("joined_tail") is True and not alternating_layout(target)


def alternating_layout(target: Any) -> Any:
    """The per-call ``target``'s fact when its copy is the one whose turns alternate (its ``wire_layout`` fact,
    ``llm_messages.alternating_turns``; True for a fact that names nothing), else False: this call's line then takes its
    place there, never joined to a turn the fact keeps apart (``stamp_clock_note``)."""
    from ouroboros.llm_messages import ALTERNATING_TURNS_KEY

    layout = target.get("wire_layout") if isinstance(target, dict) else None
    fact = layout.get(ALTERNATING_TURNS_KEY) if isinstance(layout, dict) else None
    return (fact or True) if isinstance(fact, dict) else False


def _rows_key(payload: Any) -> str:
    """Where a physical body keeps its conversation: ``messages`` (Chat, Messages) or Responses ``input``."""
    if isinstance(payload, dict) and not isinstance(payload.get("messages"), list) and isinstance(payload.get("input"), list):
        return "input"
    return "messages"


def split_clock_note(payload: Any, *, alternating: Any = False, joined: bool = False) -> Tuple[Optional[str], Any]:
    """``(line, payload without it)`` for a line this call stamped, else ``(None, payload)``; ``alternating`` and
    ``joined`` as ``stamp_clock_note`` takes them."""
    scope = _SCOPE.get()
    key = _rows_key(payload)
    messages = payload.get(key) if isinstance(payload, dict) else None
    if scope is None or not isinstance(messages, list):
        return None, payload
    note, rest = _tail_note(messages, scope.notes, alternating, joined)
    return (None, payload) if note is None else (note, {**payload, key: rest})


def one_notice_form(payload: Any, target: Any) -> Any:
    """A paged copy (``local_request_pages``) as the one notice's copy of the same source, this call's line a row of
    its own as that copy takes it and the field naming the last message to the server dropped; any other ``payload``
    itself. A paged send's reply is sized on it (``llm_attempt.bound_reply_allowance``), and a strict template's
    copy is made from it (``alternating_form``)."""
    from ouroboros.local_model_server import TURN_START_FIELD
    from ouroboros.local_request_pages import one_notice_rows

    notice = (target.get("wire_layout") or {}).get("notice") if isinstance(target, dict) else None
    if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list) or "pieces" not in (notice or {}):
        return payload
    note, free = split_clock_note(payload, joined=joined_tail_layout(target))
    single = one_notice_rows(free["messages"], notice)
    if single is None:
        return payload
    extra = {key: value for key, value in (payload.get("extra_body") or {}).items() if key != TURN_START_FIELD}
    return {**{key: value for key, value in payload.items() if key != "extra_body"}, **({"extra_body": extra} if extra
            else {}), "messages": single[0] + ([{"role": "user", "content": note}] if note is not None else [])}


def alternating_form(payload: Any, target: Any) -> Any:
    """``payload`` with its rows in the turn order a strict template accepts when ``target`` is a local route, else
    (or when they already alternate) ``payload`` itself: there the ordinary copy and the alternating one
    (``local_role_order``) are one source's two exact forms, both admitted by the forced final
    (``AttemptRequest.alternate_clock_free_sha256``). A paged copy's other form is its one notice's
    (``one_notice_form``), as a strict template's copy is made, its notes kept apart as there (``NOTE_ROWS_KEY``)."""
    from ouroboros.llm_messages import NOTE_ROWS_KEY, alternating_turns
    from ouroboros.llm_openai_compatible import local_server_route

    if not isinstance(payload, dict) or not isinstance(target, dict) or not local_server_route(target):
        return payload
    payload = one_notice_form(payload, target)
    rows, notes = payload.get("messages"), (target.get("wire_layout") or {}).get(NOTE_ROWS_KEY) or ()
    turns = alternating_turns(rows, notes)[0] if isinstance(rows, list) else rows
    return payload if turns is rows else {**payload, "messages": turns}


def record_candidate(raw_sha256: Optional[str], note: Optional[str]) -> None:
    """Remember which line a final candidate carries (read by ``consumed_note``)."""
    scope = _SCOPE.get()
    if scope is not None and note and raw_sha256:
        scope.by_candidate[str(raw_sha256)] = note


def stamp_clock_note(payload: Dict[str, Any], *, blocks: bool = False, alternating: Any = False, joined: bool = False,
                     fresh_source: bool = False, same_line_as: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Return ``payload`` ending with a fresh clock line; no policy, no change.

    ``blocks`` is the Anthropic Messages shape: the line joins a trailing user
    turn as a text block, exactly as that provider's builder coalesces the
    canonical line on the next request. ``alternating`` is the copy a strict chat
    template accepts (``llm_messages.alternating_turns``; True or the per-call layout fact):
    the copy of these rows with the line as a user turn of its own, so it joins a
    last user turn after the separator, or follows a tool round or a turn the fact keeps apart (a note) after a bridge,
    as the next request's projection of its canonical row puts it; ``joined``: the paged form's last message ends the
    copy (``joined_tail_layout``), and the line ends its text (``_glued``), as the next request glues the kept row
    there; a copy with any other last row takes the line as a row of its own. A pending line is
    replaced, never stacked; previously consumed lines belong to earlier scopes and
    remain history. ``fresh_source``: a copy its builder has just made from the
    messages, which hold no line of this scope, so nothing is taken from its last
    row (the person's quote of a line stays). The input payload is not mutated.
    A bound wire twin can take the very same line from its stamped source without
    taking a second clock sample (``same_line_as``, read in the same layout).
    """
    scope = _SCOPE.get()
    key = _rows_key(payload)
    messages = payload.get(key) if isinstance(payload, dict) else None
    if scope is None or scope.policy is None or not isinstance(messages, list):
        return payload
    _found, rest = (None, list(messages)) if fresh_source else _tail_note(messages, scope.notes, alternating, joined)
    if same_line_as is None:
        note = render_clock_note(scope.policy, _now())
        scope.notes.append(note)
    else:
        note, _ = split_clock_note(same_line_as, alternating=alternating, joined=joined)
        if note is None:
            return payload
    last = rest[-1] if rest else None
    if alternating:
        from ouroboros.llm_messages import alternating_turns

        rest = alternating_turns([*rest, {"role": "user", "content": note}], _apart(alternating))[0]
    elif (joined and isinstance(last, dict) and str(last.get("role") or "") == "user"
          and (glued := _glued(last, note)) is not None):
        rest[-1] = glued
    elif (blocks and isinstance(last, dict) and str(last.get("role") or "") == "user"
            and isinstance(last.get("content"), list)):
        rest[-1] = {**last, "content": [*last["content"], {"type": "text", "text": note}]}
    else:
        rest.append({"role": "user", "content": note})  # a Responses ``input`` takes the same user message
    return {**payload, key: rest}


def pending_line_tokens() -> int:
    """Estimated token weight of the row this Main send's clock will stamp (``stamp_clock_note``); 0 without a policy."""
    scope = _SCOPE.get()
    if scope is None or scope.policy is None:
        return 0
    import json
    from ouroboros.utils import estimate_tokens

    return estimate_tokens(json.dumps({"role": "user", "content": render_clock_note(scope.policy, _now())}, ensure_ascii=False))


def pending_clock_row_tokens(task_metadata: Optional[Dict[str, Any]], *, task_type: str = "") -> int:
    """Estimated token weight of the per-request clock row ``stamp_clock_note`` appends on Main sends."""
    policy = main_clock_policy(task_metadata, task_type=task_type)
    if policy is None:
        return 0
    import json
    from ouroboros.utils import estimate_tokens

    return estimate_tokens(json.dumps({"role": "user", "content": render_clock_note(policy, _now())}, ensure_ascii=False))

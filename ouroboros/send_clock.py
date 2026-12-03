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
(below); the native review episode calls ``chat`` directly and does not.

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
The host takes a line back only from the copy it put it in (``MainSendClock.stamped``, the rows it stamped and the
bound copies made of them), never text that merely reads like a line: the person's quote of one survives a retry.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import hashlib
import json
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
    stamped: Dict[str, Tuple[str, bool]] = field(default_factory=dict)  # a stamped copy's rows -> its line, its layout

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
                    canonical: Optional[List[Dict[str, Any]]] = None) -> Iterator[MainSendClock]:
    """Bind one Main send's clock; when the provider returned, replay its line.

    The consumed line is appended to ``canonical`` (the loop's transcript) before
    the caller appends the answer, so the canonical history is exactly what the
    model read and a prefix of the next request. For the same reason the ``canonical``
    of every loop sending through this scope adopts the omission of replayed reasoning
    by a recovery send this scope's call got its answer from (``reasoning_artifacts.pop_replay_omission``):
    a provider may bind a thinking block to the prefix it was produced on, so
    restoring the omitted blocks can get every later request refused. A raised send
    replays nothing. Without a policy the scope suspends any outer clock and adds
    no line.
    """
    from ouroboros.reasoning_artifacts import pop_replay_omission

    pop_replay_omission()  # only an omission by this scope's own send counts
    clock = MainSendClock(policy)
    with clock.bound():
        yield clock
    if pop_replay_omission() and isinstance(canonical, list):
        from ouroboros.llm import LLMClient

        canonical[:] = LLMClient._strip_openrouter_roundtrip_metadata(canonical, keep_reasoning_content=True)
        log.warning("The answered recovery send omitted the replayed reasoning; the transcript adopts the omission")
    note = clock.consumed_note() if policy is not None else None
    if note and isinstance(canonical, list):
        from ouroboros.context_budget import bound_host_row

        canonical.append(bound_host_row(CLOCK_ROW_NAME, note))  # typed host state; the wire copy drops the keys


def _tail_note(messages: List[Any], notes: List[str], alternating: bool = False) -> Tuple[Optional[str], List[Any]]:
    """``(this call's line at the tail or None, a copy of messages without it)``; ``alternating``: the copy a strict
    template accepts (``_joined_tail_note``)."""
    rest = list(messages or [])
    last = rest[-1] if rest and notes else None
    if not isinstance(last, dict) or str(last.get("role") or "") != "user":
        return None, rest
    if alternating:
        return _joined_tail_note(rest, notes)
    content = last.get("content")
    if isinstance(content, str) and content in notes:
        return content, rest[:-1]
    block = content[-1] if isinstance(content, list) and content else None
    if (isinstance(block, dict) and set(block) == {"type", "text"}
            and block.get("type") == "text" and block.get("text") in notes):
        kept = content[:-1]
        return str(block["text"]), (rest[:-1] + [{**last, "content": kept}] if kept else rest[:-1])
    return None, rest


def _joined_tail_note(rest: List[Any], notes: List[str]) -> Tuple[Optional[str], List[Any]]:
    """The line in an alternating copy, where ``stamp_clock_note`` joined it to the last user turn: that turn's whole
    content (with the bridge before it when the line alone needed one), or its suffix after the separator (a string's
    end, a list's last two parts). The copy without it is the one whose stamping gives these rows back exactly."""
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
            if alternating_turns([*twin, {"role": "user", "content": note}])[0] == rest:
                return note, twin
    return None, rest


def alternating_layout(target: Any) -> bool:
    """Whether the per-call ``target``'s copy is the one whose turns alternate (its ``wire_layout`` fact,
    ``llm_messages.alternating_turns``): this call's line then takes its place there (``stamp_clock_note``)."""
    from ouroboros.llm_messages import ALTERNATING_TURNS_KEY

    layout = target.get("wire_layout") if isinstance(target, dict) else None
    return isinstance(layout, dict) and isinstance(layout.get(ALTERNATING_TURNS_KEY), dict)


def _rows_key(payload: Any) -> str:
    """Where a physical body keeps its conversation: ``messages`` (Chat, Messages) or Responses ``input``."""
    if isinstance(payload, dict) and not isinstance(payload.get("messages"), list) and isinstance(payload.get("input"), list):
        return "input"
    return "messages"


def _rows_digest(rows: List[Any]) -> str:
    """A copy's rows as sent (host-only keys aside, ``llm_attempt._physical_candidate``): how a scope knows a copy."""
    from ouroboros.llm_attempt import _physical_candidate

    projected = _physical_candidate({"messages": list(rows)})["messages"]
    return hashlib.sha256(json.dumps(projected, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest()


def _own_line(scope: MainSendClock, messages: List[Any]) -> Tuple[List[str], bool]:
    """``([the line], its layout)`` this scope put in exactly this copy, else ``([], False)``."""
    found = scope.stamped.get(_rows_digest(messages)) if messages else None
    return ([found[0]], found[1]) if found else ([], False)


def split_clock_note(payload: Any) -> Tuple[Optional[str], Any]:
    """``(line, payload without it)`` for the line this scope stamped into this very copy (``stamp_clock_note``, or a
    bound copy of a stamped one: ``adopt_stamp``), else ``(None, payload)``: text that reads like a line, a quote of
    one by the person included, is never taken."""
    scope = _SCOPE.get()
    key = _rows_key(payload)
    messages = payload.get(key) if isinstance(payload, dict) else None
    if scope is None or not isinstance(messages, list):
        return None, payload
    note, rest = _tail_note(messages, *_own_line(scope, messages))
    return (None, payload) if note is None else (note, {**payload, key: rest})


def one_turn_order(payload: Any, target: Any) -> Any:
    """``payload`` with its rows in the turn order a strict template accepts when ``target`` is a local route: there
    the ordinary copy and the alternating one (``local_role_order``) are one candidate's two forms, so a clock-free
    identity (the forced final's admission, ``AttemptRequest.candidate_clock_free_sha256``) reads them as one and real
    content drift stays visible."""
    from ouroboros.llm_messages import alternating_turns
    from ouroboros.llm_openai_compatible import local_server_route

    rows = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or not isinstance(target, dict) or not local_server_route(target):
        return payload
    return {**payload, "messages": alternating_turns(rows)[0]}


def adopt_stamp(bound: Any, source: Any) -> None:
    """A copy bound from a stamped ``source`` (``request_wire_recovery``: its wire form, a repaired form) carries the
    source's line: the scope knows it there as well."""
    scope = _SCOPE.get()
    rows, origin = (value.get(_rows_key(value)) if isinstance(value, dict) else None for value in (bound, source))
    if scope is not None and isinstance(rows, list) and isinstance(origin, list) and (
            found := scope.stamped.get(_rows_digest(origin))) is not None:
        scope.stamped[_rows_digest(rows)] = found


def record_candidate(raw_sha256: Optional[str], note: Optional[str]) -> None:
    """Remember which line a final candidate carries (read by ``consumed_note``)."""
    scope = _SCOPE.get()
    if scope is not None and note and raw_sha256:
        scope.by_candidate[str(raw_sha256)] = note


def stamp_clock_note(payload: Dict[str, Any], *, blocks: bool = False, alternating: bool = False) -> Dict[str, Any]:
    """Return ``payload`` ending with a fresh clock line; no policy, no change.

    ``blocks`` is the Anthropic Messages shape: the line joins a trailing user
    turn as a text block, exactly as that provider's builder coalesces the
    canonical line on the next request. ``alternating`` is the copy a strict chat
    template accepts (``llm_messages.alternating_turns``, the per-call layout fact):
    the copy of these rows with the line as a user turn of its own, so it joins a
    last user turn after the separator, or follows a tool round after a bridge, as
    the next request's projection of its canonical row puts it. A pending line is
    replaced, never stacked, when this is the copy it was stamped in; previously
    consumed lines belong to earlier scopes and remain history. The input payload
    is not mutated; the stamped copy is recorded as this scope's (``split_clock_note``).
    """
    scope = _SCOPE.get()
    key = _rows_key(payload)
    messages = payload.get(key) if isinstance(payload, dict) else None
    if scope is None or scope.policy is None or not isinstance(messages, list):
        return payload
    _found, rest = _tail_note(messages, *_own_line(scope, messages))
    note = render_clock_note(scope.policy, _now())
    scope.notes.append(note)
    last = rest[-1] if rest else None
    if alternating:
        from ouroboros.llm_messages import alternating_turns

        rest = alternating_turns([*rest, {"role": "user", "content": note}])[0]
    elif (blocks and isinstance(last, dict) and str(last.get("role") or "") == "user"
            and isinstance(last.get("content"), list)):
        rest[-1] = {**last, "content": [*last["content"], {"type": "text", "text": note}]}
    else:
        rest.append({"role": "user", "content": note})  # a Responses ``input`` takes the same user message
    scope.stamped[_rows_digest(rest)] = (note, alternating)
    return {**payload, key: rest}

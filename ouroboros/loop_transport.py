"""Transport-outage wait episodes and provider-failure terminal text for the main loop.

A REMOTE pre-dispatch transport failure (typed ``released`` custody: connect
refused/timed out before request bytes left this host, $0 in the ledger) is not a
model failure, and one provider's failure does not prove the egress dead: the
round first tries every configured route (``loop_model_call._recover_failed_round``),
and only when none answered does the round gate in ``loop.py`` latch a
:class:`TransportWaitEpisode` and wait. Two unsent sends are no model failure and
open no walk, which would write the work's whole start on another route; their
round waits on its model (``fallback_chain_allowed``): no free slot in the install's
own queue (``model_concurrency``), and its own Claudexor daemon unanswered before
create, which every Claudexor route shares (``engine_unanswered``). A wait is durable
``network_wait`` events + owner progress notes, an interruptible backoff sleep,
then a free redial of the SAME round (the round budget is not consumed). Where a
work came from decides nothing here: an owner's chat turn, a correspondent's, a
wake and queued work wait alike, as long as their own rails allow — owner deadline
minus the dispatch-admission reserve, budget, Stop, Pause and, for queued work, the
supervisor's absolute ceiling. A granted redial runs to its own connect timeout and
a dispatched response is always accepted. When the deadline's window runs out,
``_handle_provider_unavailable`` takes a deterministic no-resend terminal keyed on
the episode's ``wait_cause`` (no forced-final provider call), and the durable
``ended`` detail names that rail.
An acting primary gets its observed continuation before configured alternatives.
Each lap lengthens the pause to a minute and each unique lost answer to 30 minutes;
a probe, a slice and a letter are no lap. Owner input, Hurry, a waking place or a route
move can end it early, never a binding's Retry-After, which survives mail and
fallback trials and goes only with its pin or connection revision. Every episode note is
the host speaking about the turn: it passes as ``incident`` only what the asking
chat is told of it (``reply_wait.say``) and keeps the default voice, so an ``emit_progress`` callable handed
to ``run_llm_loop`` must accept the emitter's keyword facts (``incident``, ``narration``, ``reasoning``).

Terminal/fallback text and salvage readers share this owner (extracted from byte-capped ``loop.py``).
"""

from __future__ import annotations

import logging
import pathlib
import queue
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ouroboros.config import (
    NETWORK_WAIT_BACKOFF_START_SEC,
    NETWORK_WAIT_NOTE_INTERVAL_SEC,
    get_finalization_grace_sec,
)
from ouroboros.deadline_utils import dispatch_window_remaining_sec, parse_deadline_ts
from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD, RESTORED_UNKNOWN_ROUND_KEY, _TRANSIENT_BACKOFF_CAP_SEC
from ouroboros.llm_claudexor import (
    CODEX_CONTENT_POLICY_DENIED, CODEX_CONTENT_POLICY_WORDS, DIAGNOSTIC_VENDOR_TYPES, codex_content_policy_denial, daemon_not_delivered,
)
from ouroboros.llm_stream import STREAM_403_WORDS, ProviderStreamError
from ouroboros.primary_route_observation import recorded_stream_403
from ouroboros import loop_routes, model_wait  # its round's route rules: ``refusal_intro``
from ouroboros.llm_probe import upstream_transport_reachable
from ouroboros.model_concurrency import capacity_refusal
from ouroboros.physical_attempt_context import LinkedRowsWithheld
from ouroboros.reply_wait import CONNECTION, ENGINE, Waits, model_request_facts, outage_facts, say
from ouroboros.model_slots import local_lane_label, task_model_role
from ouroboros.net_transport import through_proxy
from ouroboros.owner_mailbox import OwnerMailboxPeek
from ouroboros.provider_models import claudexor_engine
from ouroboros.transport_custody import (_unsent_call, ended_provider_failure, last_call_id, legacy_transport_round,
                                         lost_answer_words, mixed_call, received_terminal_failure,
                                         round_lost_answers, round_provider_outcome_unknown, sent_in_round)
from ouroboros.helper_recovery import NO_READER
from ouroboros.utils import append_jsonl, utc_now_iso
from supervisor.ended_work_helpers import WORK_FINISHED, answer_has_no_taker

log = logging.getLogger(__name__)

# Leave the final free redial time for the round-top drain, checkpoints and transcript measurement before admission.
_FINAL_REDIAL_MARGIN_SEC = 3.0
_LOST_ANSWER_BACKOFF_SEC = (4, 8, 16, 32, 60, 120, 240, 480, 960, 1800)
MODEL_WAIT_MARK = "model:"  # the in-slot mark of a wait for the work's own model (``model_sleep.declare_in_slot_wait``)
_WAIT_CLOCKS = ("redial_at", "vendor_retry_after_until")  # monotonic here, wall time in a saved copy
# Facts of the running wait alone: a wait resumed from its saved copy starts them anew.
_LIVE_WAIT_FACTS = frozenset({"started_monotonic", "note_due", "continuation_granted", "probe_binding",
                              "mailbox_peek", "ended_detail", "saved", "published_loss"})


@dataclass
class TransportWaitEpisode:
    """One outage or chosen wait for a temporary primary refusal.

    The latched cause survives later fallback/admission errors overwriting usage;
    exhaustion stays deterministic, without forced-final resend.
    """

    wait_cause: str = "transport_unavailable"
    started_monotonic: float = 0.0
    started_at: float = field(default_factory=time.time)
    redials: int = 0
    wait_iterations: int = 0
    note_due: bool = False  # what it waits for changed since the last note: said once, never repeated on a clock
    final_redial_done: bool = False
    outcome_custody: Dict[str, Any] = field(default_factory=dict)
    continuation_granted: bool = False
    probe_binding: tuple = ()  # live only: an observed upstream cannot grant another binding a new generation
    engine_unanswered: bool = False  # its latest failure: the own Claudexor daemon, before create (``engine_unanswered``)
    consent_unconfirmed: bool = False  # its latest failure: its server engine not confirmed (``consent_unconfirmed``)
    vendor_retry_after_until: Optional[float] = None  # monotonic target from vendor Retry-After: zero early redials
    vendor_paced: bool = False  # True when entered for vendor Retry-After rather than owner-selected primary="wait"
    redial_at: Optional[float] = None  # a waking letter drains without consuming this timer
    route: tuple = ()  # the (model, use_local) this timer paces: another acting route does not wait it out
    after_call: str = ""  # the round's latest call when the timer started: a later call has spent this lap
    last_redial: bool = False  # this timer was shortened to fit the window: none is armed after it
    noted_losses: int = 0  # the lost answers a note already told; a missed probe adds none
    published_loss: str = ""  # only a confirmed ledger entry, checked again after restoration
    inline: bool = False  # only the rest of an inline Retry-After a letter cut: the ordinary round follows it
    vendor_binding: tuple = ()
    ended_detail: str = ""  # closed: its one durable ``ended`` row names this
    saved: Dict[str, Any] = field(default_factory=dict, repr=False)  # its copy beside the round's usage, for an exact Pause
    # A context-only place arrival shortens no backoff: it reaches the next round's drain at the scheduled redial.
    mailbox_peek: OwnerMailboxPeek = field(default_factory=lambda: OwnerMailboxPeek(waking_only=True, once=True), repr=False)

    def note_unsent(self, usage: Any) -> None:
        """Word the next notes by the latest failure: ``None`` for one that was sent or refused by the provider."""
        self.engine_unanswered, self.consent_unconfirmed = engine_unanswered(usage), consent_unconfirmed(usage)

    def pace(self, at: float, route: tuple, after_call: str, *, last: bool = False) -> None:
        """Set the one timer of a lap. The provider's own Retry-After clock is separate and stays."""
        self.redial_at, self.route, self.after_call, self.last_redial = at, route, after_call, last

    def carried(self, now: float, wall: float) -> Dict[str, Any]:
        """The wait as plain facts, for the exact Pause that may park it."""
        facts = {key: value for key, value in vars(self).items() if key not in _LIVE_WAIT_FACTS}
        facts.update({key: wall + facts[key] - now for key in _WAIT_CLOCKS if facts[key] is not None})
        return {**facts, "waited_sec": now - self.started_monotonic}

    @classmethod
    def resumed(cls, saved: Dict[str, Any], now: float, wall: float, window: Optional[float] = None) -> "TransportWaitEpisode":
        """The same wait after that Pause: the paused time counts toward its timers. ``window``: ``dispatch_window`` now."""
        if saved.get("reply_wait_told") and (waiter := model_wait.current_model_wait()) is not None:
            waiter.reply_wait.told = Waits(CONNECTION)  # a copy saved before the work's own row kept what its chat was told
        facts = {key: saved[key] for key in cls.__dataclass_fields__ if key in saved and key not in _LIVE_WAIT_FACTS}
        facts.update({key: now + max(0.0, facts[key] - wall) for key in _WAIT_CLOCKS if facts.get(key) is not None})
        facts.update({key: tuple(facts.get(key) or ()) for key in ("route", "vendor_binding")})  # JSON keeps lists
        if saved.get("wait_bound_sec") is not None and (window is None or window > _FINAL_REDIAL_MARGIN_SEC):
            facts.update(last_redial=False, final_redial_done=False)  # a chat turn's old bound took its last lap, no deadline
        return cls(started_monotonic=now - (saved.get("waited_sec") or 0.0), note_due=True, **facts)

    @property
    def waited_sec(self) -> float:
        """Wall time spent waiting and redialing; 0.0 before the first wait
        iteration, so a zero-wait terminal never claims it waited."""
        return time.monotonic() - self.started_monotonic if self.wait_iterations else 0.0


def emit_network_wait_event(
    drive_logs: pathlib.Path,
    *,
    task_id: str,
    phase: str,
    elapsed_sec: float,
    redials: int,
    model: str,
    next_sleep_sec: Optional[float] = None,
    window_remaining_sec: Optional[float] = None,
    detail: str = "",
    outcome_custody: Optional[Dict[str, Any]] = None,
) -> None:
    """Durable episode evidence in events.jsonl (typed rows; no keyword scans).

    ``window_remaining_sec`` is the binding wait window left on a ``waiting``
    row (the owner deadline's); absent when no deadline bounds the wait.
    Closing rows describe cooperative worker exits. After external termination,
    correlate a confirmed task terminal; missing rows alone prove no outcome.
    """
    try:
        append_jsonl(pathlib.Path(drive_logs) / "events.jsonl", {
            "ts": utc_now_iso(),
            "type": "network_wait",
            "task_id": task_id,
            "phase": phase,
            "elapsed_sec": round(float(elapsed_sec), 1),
            "redials": int(redials),
            "model": model,
            "next_sleep_sec": (
                round(float(next_sleep_sec), 1) if next_sleep_sec is not None else None
            ),
            **({"window_remaining_sec": round(float(window_remaining_sec), 1)}
               if window_remaining_sec is not None else {}),
            **({"detail": detail} if detail else {}),
            **({"outcome_custody": dict(outcome_custody)} if outcome_custody else {}),
        })
    except Exception:
        log.debug("Failed to append network_wait event", exc_info=True)


def managed_transport_continuation(ctx: Any) -> bool:
    """A running turn rejoins its accepted operation under its existing controls."""
    return bool(ctx is not None and getattr(ctx, "task_id", ""))


def inline_presence(ctx: Any) -> bool:
    """An inline Presence turn, which has no owner quota/auth question channel."""
    from ouroboros.dialogue_provenance import is_presence_task

    metadata = getattr(ctx, "task_metadata", None)
    return (getattr(ctx, "current_task_type", None) == "presence"
            or is_presence_task({"metadata": metadata if isinstance(metadata, dict) else {}}))


def can_wait_out_refusal(ctx: Any) -> bool:
    """Whether a temporary refusal may open this actor's wait. A provider's delay paces one; it grants none to an
    exact-route child or an inline Presence turn."""
    return not (getattr(ctx, "exact_model_route", False) or inline_presence(ctx))


def new_generation_after_unknown(ctx: Any, accumulated_usage: Optional[Dict[str, Any]] = None) -> bool:
    """Whether this round may start a NEW, possibly charged, generation after its unknown outcome.

    Typed, never from prose or elapsed time: the receiving call has ended with no usable
    answer and no same-operation rejoin is viable. It is refused for an accepted operation
    whose READ failed (it may still finish; only it is rejoined), and for a round still
    holding unresolved work from a legacy checkpoint. Completed tools stay in the transcript and do not prevent this
    model call's recovery. It proves nothing about remote computation.
    """
    usage = accumulated_usage if accumulated_usage is not None else (getattr(ctx, "_accumulated_usage", None) or {})
    pending = usage.get("_pending_transport_outcome") or {}
    return bool(ctx is not None and getattr(ctx, "task_id", "")
                and not isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict)
                and not any(pending.get(key) for key in ("same_operation_recoverable", "processing_refusal_conflict",
                                                       "retain_partial_reply", "new_generation_forbidden")))


def append_unknown_recovery_input(messages: list, accumulated_usage: dict, previous: Dict[str, Any], *,
                                  lead: str, continuation: str, connectivity: Any = None) -> bool:
    """The facts-only input a NEW generation after an unknown outcome carries, once per unknown attempt.

    The old attempt keeps its own id, route and unknown cost; the new physical attempt gets its
    own identity and may be another configured route. Returns False when this exact unknown
    attempt was already disclosed to the transcript.
    """
    noticed = (accumulated_usage.get("transport_recovery") or {}).get("previous_attempt")
    accumulated_usage["transport_recovery"] = {"previous_attempt": previous, "connectivity": connectivity or {},
                                               "continuation": continuation, "old_outcome": "unknown"}
    if previous and noticed == previous:
        return False
    messages.append({"role": "user", "content": "[SYSTEM NOTICE]\n" + (
        f"[Transport recovery] {lead} Continue from the recorded work in a NEW physical model attempt. "
        "The previous attempt's outcome and any unreported cost remain unknown; do not treat it as failed, "
        "free, completed, or an instruction to repeat completed tools. "
        f"Previous physical attempt: {previous.get('physical_attempt_id') or 'unreported'}; "
        f"operation: {previous.get('operation_id') or 'unreported'}.")})
    return True


def continue_unknown_transport(episode: TransportWaitEpisode, *, llm: Any, tools: Any,
                               messages: list, accumulated_usage: dict, drive_logs: Any,
                               task_id: str, model: str, emit_progress: Callable, use_local: Optional[bool] = None) -> bool:
    """Grant one NEW attempt only after upstream recovery, retaining old custody."""
    from ouroboros.failure_classification import attempt_retry_binding, same_retry_binding
    from ouroboros.llm import LLMClient
    from ouroboros.llm_route_options import continuation_probe_binding
    previous = dict(accumulated_usage.get("_pending_transport_outcome") or episode.outcome_custody)
    ctx, waiter, remaining = tools._ctx, model_wait.current_model_wait(), None
    if use_local is None: use_local = bool(getattr(ctx, "active_use_local", False))

    def refused() -> bool:  # before and after the free probe; paid sends have their own wire admission
        nonlocal remaining
        remaining = dispatch_window_remaining_sec(deadline_ts=task_deadline_epoch(tools), reserve_sec=get_finalization_grace_sec())
        return bool(remaining == 0.0 or transport_repeat_stop_requested(ctx)
                    or (waiter is not None and waiter.control_reason()))

    if (previous.get("retain_partial_reply") or refused()
            or not (live := continuation_probe_binding(ctx, model, use_local, llm))):  # moved or foreign pin
        return False
    # Metadata carries no cognitive in-flight lease and may stand in front of the configured routes:
    # the ordinary connection allowance on every route, never the LLM read window.
    timeout = min(float(LLMClient._no_proxy_timeout().connect), float("inf") if remaining is None else remaining)
    role, account = task_model_role({"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(ctx, "task_metadata", {})}, context_fit_plan=getattr(ctx, "context_fit_plan", None)), live[2]
    expected = previous.get("route") or {}
    matches = (previous.get("model", model) == model and previous.get("model_role", role) in ("", role)
               and (same_retry_binding(attempt_retry_binding(previous), live) if "requested_profile" in previous
                    else not (account and expected.get("credentialProfileId") not in (None, account))))
    observed = upstream_transport_reachable(llm, model, use_local=use_local, timeout=timeout, model_role=role,
        account_override=account, observed_after=episode.started_at, expected_route=expected if matches else None)
    if not observed:  # the row that says why this round went on to its configured routes or kept waiting
        emit_network_wait_event(drive_logs, task_id=task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                redials=episode.redials, model=model, detail="upstream_not_observed")
    if not observed or refused() or live != continuation_probe_binding(ctx, model, use_local, llm):
        return False
    # The latest loss may be a configured route's, not the one that opened this episode.
    append_unknown_recovery_input(messages, accumulated_usage, previous, connectivity=observed,
                                  lead="Upstream connectivity is available again.", continuation="new_physical_attempt")
    accumulated_usage.pop(RESTORED_UNKNOWN_ROUND_KEY, None)
    accumulated_usage.pop("_pending_transport_outcome", None)
    episode.continuation_granted, episode.probe_binding = True, live
    emit_network_wait_event(drive_logs, task_id=task_id, phase="recovered",
        elapsed_sec=episode.waited_sec, redials=episode.redials, model=model,
        detail="new_attempt_after_unknown_outcome", outcome_custody=previous)
    count = len(round_lost_answers(accumulated_usage, _last_recorded_round(accumulated_usage)))
    prefix = lost_answer_words(count) if count else "The prior result and unreported cost remain unknown."
    payment = "; the new built-in local attempt has no provider charge" if use_local else "; another charge is possible"
    emit_progress(f"{prefix} Provider endpoint reachable. Trying a new model request{payment}.", incident=None)
    return True


PRIMARY_REFUSAL_KINDS = frozenset({"provider_transient", "rate_limit"})


SLOT_WAITED_KEY = "_slot_waited_sec"  # a work's seconds in the install's own queue so far (its facts line states them)
CONFIRM_SEND_WORDS = "Confirm it with the model on this work's card or in its room's Model sheet (the Main chat's, outside a room)"
CONSENT_WAIT_WORDS = ("🌐 Sending to this work's server engine is not confirmed where the work runs now, or its confirmation "
                      f"cannot be read, so this request was not sent ($0). {CONFIRM_SEND_WORDS}; the work keeps its model "
                      "and retries by itself within its existing limits.")


def _paid_words(text: str, sent: bool) -> str:
    """The unsent-request words, without their "$0" once an earlier request of this step was sent."""
    return (re.sub(r" \([^()]*\$0[^()]*\)", "", text) + " An earlier request in this step was sent and may have a cost."
            if sent else text)


def slot_wait_note(emit_progress: Optional[Callable[[str], Any]], usage: Any = None) -> Callable[[float, bool], None]:
    """What a send waiting in the install's own queue, or for its Claudexor engine (``why``), gives its work
    (``model_concurrency.note_wait``): the words that nothing was sent or charged and the work keeps its model; and,
    when the send gets its slot, the seconds it stood in line, added to the work's own count for its next facts line."""
    def note(waited_sec: float, admitted: bool = False,
             why: str = "This request is waiting in the model queue under Requests at once per model") -> None:
        if admitted:
            if isinstance(usage, dict):
                usage[SLOT_WAITED_KEY] = float(usage.get(SLOT_WAITED_KEY) or 0.0) + waited_sec
        elif emit_progress is not None:
            waited = f"{waited_sec / 60.0:.0f} min so far; " if waited_sec >= 60 else ""
            emit_progress(f"🌐 {why} ({waited}nothing sent, $0) and keeps its model.")
    return note


def engine_unanswered(usage: Any) -> bool:
    """The acting route's latest attempt met the install's own Claudexor daemon unanswered before create
    (``llm_claudexor.daemon_not_delivered``; a failed walk's candidate row never stands in for it). Like a full local
    queue, it is no failure of the model: every Claudexor route shares that daemon, so the work waits on its model.
    A server engine's silence has the same codes; the model of its row names that engine, and the walk stays open."""
    if not isinstance(usage, dict) or usage.get("_last_llm_error_kind") != "transport_unavailable":
        return False
    failure = usage.get("_acting_route_failure") or usage.get("_last_llm_failure")
    return daemon_not_delivered(failure) and not claudexor_engine(failure.get("model"), use_local=False)


def consent_unconfirmed(usage: Any) -> bool:
    """The acting route's latest attempt met this computer's own refusal to send to a server engine for this work where it
    runs now, its confirmation absent or unreadable alike (``remote_recipients.admit_send``): nothing was sent, and the
    wait's words (``CONSENT_WAIT_WORDS``) claim neither. Routes and redials stay; a confirmation lets the next one through."""
    from ouroboros.remote_recipients import SEND_REFUSAL

    if not isinstance(usage, dict) or usage.get("_last_llm_error_kind") != "transport_unavailable":
        return False
    failure = usage.get("_acting_route_failure") or usage.get("_last_llm_failure") or {}
    return failure.get("provider_code") == SEND_REFUSAL


def primary_refusal_wait(ctx: Any, error_kind: str) -> bool:
    """A declared primary wait keeps temporary refusals on ordinary paced recovery."""
    return bool(getattr(ctx, "route_wait_on_primary", False) and error_kind in PRIMARY_REFUSAL_KINDS
                and can_wait_out_refusal(ctx))


def fallback_chain_allowed(
    ctx: Any, last_error_kind: str, episode: Optional[TransportWaitEpisode],
    accumulated_usage: Optional[Dict[str, Any]] = None, *, primary_acting: bool = False,
) -> bool:
    """Whether this round may try configured alternatives for the current failure.

    The wait step bounds re-entry after a lost answer, never a walk in progress.
    An acting primary's first eligible loss waits and probes before any walk; a different acting route walks first.
    A missed probe permits the walk, and a new attempt follows its own result's recovery, including output limits.
    Explicit primary Wait stays on its route; content denial ends it. The install's queue and unanswered engine
    keep their route (the model did not fail), but a candidate's unanswered engine cannot stop a walk.
    Size recovery comes first: alternatives inherit the resulting compacted view.
    """
    from ouroboros.failure_classification import PRIMARY_ACCESS_WAIT_REASONS

    usage = accumulated_usage or {}
    if bool(getattr(ctx, "exact_model_route", False)):
        return False
    if isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict):
        # The restored round still holds unresolved work: no paid candidate may dial over it.
        return False
    if primary_refusal_wait(ctx, last_error_kind) or capacity_refusal(usage) or engine_unanswered(usage):
        return False  # a chosen wait on the primary; the install's own full queue or silent daemon is no model failure
    if last_error_kind == HOST_DISPATCH_WITHHELD or str(usage.get("_last_llm_provider_code") or "") == LinkedRowsWithheld.code:
        return False  # the host withheld the request locally: no model failed
    if getattr(ctx, "route_wait_on_primary", False) and (
            last_error_kind in ("transport_unavailable", "provider_outcome_unknown", "content_filter", CODEX_CONTENT_POLICY_DENIED)
            or last_error_kind in PRIMARY_ACCESS_WAIT_REASONS or usage.get("_last_llm_resource_refusal")):
        return False
    if last_error_kind == "provider_outcome_unknown":
        return new_generation_after_unknown(ctx, accumulated_usage) and not (primary_acting and episode is None)
    if last_error_kind == "llm_output_exhausted":
        from ouroboros.loop_output_exhaustion import ready_for_fallback
        return ready_for_fallback(usage) and not getattr(ctx, "route_wait_on_primary", False)
    return last_error_kind not in ("deadline_exhausted", "output_recovery_interrupted")


def reconcile_transport_wait(
    episode: Optional[TransportWaitEpisode],
    ctx: Any,
    *,
    msg_present: bool,
    error_kind: str,
    drive_logs: pathlib.Path,
    task_id: str,
    model: str,
    emit_progress: Callable[..., None],
    by_configured_route: bool = False,
    round_idx: Optional[int] = None,
    before_walk: bool = False,
    walk_start: Optional[int] = None,
) -> Optional[TransportWaitEpisode]:
    """Reconcile an open wait before and after the configured walk; only a usable answer closes the round's losses."""
    from ouroboros.failure_classification import acting_vendor_delay, format_wait_duration, live_retry_binding, sync_vendor_timer
    usage = getattr(ctx, "_accumulated_usage", None)
    usage = usage if isinstance(usage, dict) else {}
    now = time.monotonic()
    if msg_present:
        count = len(round_lost_answers(usage, round_idx, answered=True))
        elapsed = now - episode.started_monotonic if episode else 0.0
        own = episode is not None and not by_configured_route and not episode.continuation_granted
        if episode and by_configured_route:
            end_episode_budget(episode, drive_logs, task_id, model, detail="configured_route_answered")
        elif own:
            emit_network_wait_event(drive_logs, task_id=task_id, phase="recovered", elapsed_sec=elapsed,
                                    redials=episode.redials, model=model)
        waiter, minutes = model_wait.current_model_wait(), f"{elapsed / 60.0:.1f} min — resuming."
        words, back = waiter.reply_wait.answered(outage=episode is not None, lost=count > 0) if waiter is not None else ("", None)
        if count:
            words = f"{lost_answer_words(count)} Model answered. Resuming."
        elif not words and (own or back is not None):  # who was told of the wait hears of its end, whichever model answered
            words = (f"🌐 Model response received after {minutes}" if not own or episode.engine_unanswered
                     or episode.consent_unconfirmed else
                     f"🌐 Primary provider answered after {minutes}" if episode.wait_cause in PRIMARY_REFUSAL_KINDS else
                     f"🌐 Provider connection restored after {minutes}")
        if words:  # one note ends the wait, whatever was waited for
            say(emit_progress, words, back)
        return None
    if error_kind == "deadline_exhausted":
        return episode  # may be a dispatch refusal immediately after an observed probe
    pending = usage.get("_pending_transport_outcome") or {}
    unknown = error_kind == "provider_outcome_unknown"
    if unknown and not new_generation_after_unknown(ctx):
        if episode is not None and episode.wait_cause != error_kind and not episode.continuation_granted:
            end_episode_budget(episode, drive_logs, task_id, model, detail="error_kind_changed:provider_outcome_unknown")
        return None  # a still-readable accepted operation is only rejoined
    acting = usage.get("_acting_route_failure") or {}
    acting_kind = acting.get("failure_code", error_kind) if acting.get("model") == model else error_kind
    mixed = mixed_call(acting if acting.get("model") == model else usage.get("_last_llm_failure") or {})
    consent_words = _paid_words(CONSENT_WAIT_WORDS, mixed)  # only the owner can end this wait: the chat that asked hears them at once
    count = len(round_lost_answers(usage, round_idx))
    declared = primary_refusal_wait(ctx, acting_kind)
    live = live_retry_binding(_acting_binding(ctx, model))
    vendor = acting_vendor_delay(ctx, acting_kind, usage, round_idx, live, loss=bool(count), episode=episode, model=model)
    rows = usage.get("llm_call_refs") or ()
    # #6879: the walk's last attempt never left the host — a configured alternative that was never asked. Such a turn
    # waits for the connection even when no wait is open yet and the round's own error was received (the primary
    # answered with an error); an open wait's own loss clock keeps pacing it, an unsent tail opens one.
    walk_ended_undelivered = (walk_start is not None and len(rows) > walk_start
                              and rows[-1].get("failure_code") == "transport_unavailable" and _unsent_call(rows[-1]))
    unsent_spare = walk_ended_undelivered and (episode is None or (episode and count))
    cause = (acting_kind if declared else "provider_outcome_unknown" if unknown else
             "provider_transient" if vendor is not None else "transport_unavailable" if unsent_spare else error_kind)
    if error_kind == HOST_DISPATCH_WITHHELD or (cause != "transport_unavailable" and not unknown and not declared and vendor is None):
        if episode and before_walk and count and error_kind != HOST_DISPATCH_WITHHELD:
            episode.continuation_granted = False  # that request answered; any unsent attempt in the walk is its own
            return None  # the received refusal ends this route's recovery, not the walk's loss clock
        if episode:
            end_episode_budget(episode, drive_logs, task_id, model, detail=HOST_DISPATCH_WITHHELD if error_kind == HOST_DISPATCH_WITHHELD
                               else "vendor_retry_after_failed" if episode.vendor_paced else f"error_kind_changed:{error_kind}")
        return None
    if episode is None:
        episode = TransportWaitEpisode(wait_cause=cause, started_monotonic=now)
        emit_network_wait_event(drive_logs, task_id=task_id, phase="entered", elapsed_sec=0.0, redials=0, model=model,
                                detail=cause if declared or vendor is not None else "")
        if not count:
            episode.note_unsent(usage)
            entry_words = (f"🌐 The provider asked to wait ~{format_wait_duration(vendor)} before retrying — "
                           "pacing to vendor Retry-After with no early redials; prior attempt costs remain recorded."
                           if vendor is not None else
                           "🌐 The primary provider temporarily refused the request. Waiting as chosen, then continuing "
                           "on the same primary with paced requests; prior attempt costs remain recorded." if declared else
                           "🌐 Provider connection was lost after dispatch. The outcome and any unreported cost remain unknown. "
                           "Waiting for connectivity before another attempt; another charge is possible." if unknown else
                           _paid_words("🌐 The model queue could not start this request. It was not sent. Waiting under Requests "
                                       "at once per model and trying again automatically ($0).", mixed) if capacity_refusal(usage) else
                           _paid_words("🌐 The local Claudexor engine is not answering, so this request was not sent ($0 for it). The "
                                       "work keeps its model, tries no other route and retries automatically within its existing "
                                       "limits.", mixed) if episode.engine_unanswered else
                           consent_words if episode.consent_unconfirmed else
                           _paid_words("🌐 The request did not reach the provider"
                                       + through_proxy(model, getattr(ctx, "active_use_local", False)) + " — waiting and redialing "
                                       "automatically (failed attempts are $0).", mixed or sent_in_round(usage, round_idx)))
            say(emit_progress, entry_words + " Stop cancels.", outage_facts(0.0, 0.0, confirm=True) if entry_words is consent_words else None)
    was_unconfirmed = episode.consent_unconfirmed
    old_cause, granted = episode.wait_cause, episode.continuation_granted
    if old_cause != cause and not {old_cause, cause} <= PRIMARY_REFUSAL_KINDS:
        episode.note_due = True  # unless told below, the next wait names its actual current condition
    episode.wait_cause, episode.vendor_paced = cause, vendor is not None and not declared
    usage["_transport_wait_vendor_paced"] = episode.vendor_paced
    sync_vendor_timer(episode, live, vendor or 0.0, time.monotonic())
    episode.note_unsent(usage if cause == "transport_unavailable" else None)
    if pending and pending != episode.outcome_custody:
        episode.started_at, episode.outcome_custody = time.time(), dict(pending)
        if episode.wait_iterations:
            emit_network_wait_event(drive_logs, task_id=task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                    redials=episode.redials, model=model, outcome_custody=pending,
                                    detail="continuation_outcome_unknown" if granted else "redial_outcome_unknown")
        if not count and old_cause != cause and unknown:
            episode.note_due = False
            emit_progress("🌐 Provider connection was lost after dispatch. The outcome and any unreported cost remain unknown. "
                          "Waiting for connectivity before another attempt; another charge is possible.", incident=None)
    else:
        if granted and cause == "transport_unavailable":
            emit_network_wait_event(drive_logs, task_id=task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                    redials=episode.redials, model=model, detail="continuation_transport_unavailable",
                                    outcome_custody=episode.outcome_custody)
            if not count and not episode.consent_unconfirmed:
                episode.note_due = False
                emit_progress(_paid_words("🌐 The new attempt could not reach the provider — waiting and redialing "
                                          "automatically (that attempt was $0).", mixed), incident=None)
        if episode.consent_unconfirmed and (granted or not was_unconfirmed):  # said once where the wait meets it
            episode.consent_unconfirmed = not before_walk  # a walk may still answer: the pass after it says this, if none did
            if not before_walk:
                episode.note_due = False
                say(emit_progress, consent_words, outage_facts(0.0, 0.0, confirm=True))
    episode.continuation_granted = bool(granted and unknown and not pending)
    return episode


def settle_wait_mark(ctx: Any, episode: Optional[TransportWaitEpisode], *, leaving: bool = False) -> None:
    """A work with no open wait for its model carries no mark of one (``transport_wait_step`` declares it).
    ``leaving``: its loop ends here, so nothing resumes that a chat should hear of."""
    if episode is None and MODEL_WAIT_MARK in (getattr(ctx, "_in_slot_waits", None) or {}):
        from ouroboros.model_sleep import end_in_slot_wait

        end_in_slot_wait(ctx, MODEL_WAIT_MARK, announce=not leaving)


def interruptible_wait_sleep(seconds: float, wake_check: Callable[[], bool]) -> bool:
    """Sleep in at most 1s slices. True sends a pending signal to the round-top drain, False means the full sleep."""
    deadline = time.monotonic() + max(0.0, float(seconds))
    while True:
        try:
            if wake_check():
                return True
        except Exception:
            log.debug("wake check failed during transport wait", exc_info=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(1.0, remaining))


def transport_repeat_stop_requested(ctx: Any) -> bool:
    """Accept a current finalize control before sending again from a provider wait.

    Mail remains unacknowledged; direct Stop retains its existing prohibition
    on post-task model work even though the unknown-outcome rail owns this exit.
    """
    if ctx is None or not getattr(ctx, "task_id", "") or getattr(ctx, "drive_root", None) is None:
        return False
    try:
        from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, drain_owner_entries
        from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
        from supervisor.owner_stop import (REASON_OWNER_STOPPED_DIRECT_TURN, _owner_stop_control_is_current,
                                           host_stop_source)

        root, seen, attempt = pathlib.Path(ctx.drive_root), set(getattr(ctx, "_loop_mailbox_seen_ids", ()) or ()), getattr(ctx, "task_attempt", None) or 1
        entries = drain_owner_entries(root, ctx.task_id, seen, attempt)
        for entry in entries:
            if entry.get("kind") != KIND_FINALIZE_NOW:
                continue
            first_line = str(entry.get("text") or "").splitlines()[0]
            if first_line.strip() != REASON_OWNER_REQUESTED_FINALIZATION or _owner_stop_control_is_current(
                ctx, ctx.drive_root, ctx.task_id, str(entry.get("msg_id") or ""),
            ):
                if first_line.strip() == REASON_OWNER_STOPPED_DIRECT_TURN:
                    ctx._skip_post_task_synthesis = True
                ctx._host_stop_source = host_stop_source(entry.get("text"))  # this accepted frame's, "" if none
                ctx._transport_repeat_control_reason = first_line.strip()
                return True
        return False
    except Exception:
        log.debug("finalize-control peek failed during transport repeat", exc_info=True)
        return False


def _owner_signal_pending(
    incoming_messages: Optional[queue.Queue],
    drive_root: Optional[pathlib.Path],
    task_id: str,
    owner_msg_seen: Optional[set],
    attempt: Any,
    mailbox_peek: Optional[OwnerMailboxPeek] = None,
    *,
    owner_authority_only: bool = False,
) -> bool:
    """Peek unread input; acceptance may exclude context-only task messages.

    Transport and wait callers wake for what their ``waking_only`` peek counts: every
    message but a context-only place arrival. Owner admission uses the same typed
    provenance boundary as the ordinary mailbox drain.
    """
    if incoming_messages is not None and not incoming_messages.empty():
        return True
    if drive_root is None or not task_id:
        return False
    try:
        from ouroboros.loop_messages import owner_authority_kinds
        from ouroboros.owner_mailbox import drain_owner_entries

        if mailbox_peek is not None and not owner_authority_only:
            return mailbox_peek.pending(pathlib.Path(drive_root), task_id, set(owner_msg_seen or ()), attempt)
        # A COPY of the seen-set: this is a peek — the round top performs the
        # real drain, delivery, and acknowledgement.
        entries = drain_owner_entries(
            pathlib.Path(drive_root), task_id, set(owner_msg_seen or ()), attempt,
        )
        return bool(owner_authority_kinds(entries) if owner_authority_only else entries)
    except Exception:
        log.debug("owner-signal peek failed during transport wait", exc_info=True)
        return False


def dispatch_window(deadline_ts: Optional[float]) -> Optional[float]:
    """Seconds a wait may still spend before the owner deadline, less the dispatch reserve; None: nothing bounds it."""
    return None if deadline_ts is None else max(0.0, deadline_ts - max(0.0, float(get_finalization_grace_sec())) - time.time())


def _last_recorded_round(usage: dict) -> Optional[int]:
    rows = usage.get("llm_call_refs") or ()
    return rows[-1].get("round") if rows else None


def _acting_binding(ctx: Any, model: str, *, use_local: Optional[bool] = None, reconcile: bool = True) -> tuple:
    from ouroboros.compatible_profiles import live_slot_unusable, standing_carried_pin
    from ouroboros.llm_attempt import ConnectionUnavailable; from ouroboros.model_slots import kept_route_binding, task_model_binding, task_model_role
    from ouroboros.model_wait import current_model_wait; from ouroboros.route_choice import live_route_scope
    overrides = getattr(current_model_wait(), "overrides", None)
    local = bool(getattr(ctx, "active_use_local", False)) if use_local is None else use_local
    task, plan = {"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(ctx, "task_metadata", {})}, getattr(ctx, "context_fit_plan", None)
    with live_route_scope():
        carried = None
        try: role, pin = task_model_binding(task, context_fit_plan=plan, overrides=overrides, send_route=(model, local))
        except ConnectionUnavailable:
            role = task_model_role(task, context_fit_plan=plan)
            if role in (overrides or {}) or (carried := standing_carried_pin(ctx, role, (model, local), reconcile=reconcile)) is None: return ()
            pin = carried
        else:
            if role not in (overrides or {}) and (carried := standing_carried_pin(ctx, role, (model, local), reconcile=reconcile)) is not None: pin = carried
        binding = kept_route_binding(model, local, role, overrides={role: {"model_account_override": pin}} if pin is not None else overrides)
        return () if (role not in (overrides or {}) and carried is None and live_slot_unusable(ctx, role, binding, reconcile=False)) else binding


def _arm_redial(episode: TransportWaitEpisode, usage: dict, round_idx: Optional[int], route: tuple,
                remaining: Optional[float], *, now: float) -> None:
    """Start one lap's timer: the longer of the lap's pause and the round's unique lost answers' own. The last one a
    window leaves room for is shortened to fit, a lost answer's only when its whole pause would miss the window."""
    lost = len(round_lost_answers(usage, round_idx))
    delay = min(NETWORK_WAIT_BACKOFF_START_SEC * 2.0 ** min(episode.wait_iterations, 4), _TRANSIENT_BACKOFF_CAP_SEC)
    if lost:
        delay = max(delay, float(_LOST_ANSWER_BACKOFF_SEC[min(lost, len(_LOST_ANSWER_BACKOFF_SEC)) - 1]))
    else:
        delay = 0.0 if episode.vendor_retry_after_until is not None else delay
    slack = None if remaining is None else remaining - delay
    last = slack is not None and (slack <= 0 if lost else slack < _FINAL_REDIAL_MARGIN_SEC)
    if last:
        delay = max(0.0, remaining - _FINAL_REDIAL_MARGIN_SEC)
    episode.pace(now + delay, route, last_call_id(usage, round_idx), last=last)
    if lost > episode.noted_losses:
        episode.noted_losses, episode.note_due = lost, True
    episode.wait_iterations += 1


def transport_wait_step(
    episode: TransportWaitEpisode,
    *,
    tools: Any,
    error_kind: str,
    drive_root: Optional[pathlib.Path],
    drive_logs: pathlib.Path,
    task_id: str,
    model: str,
    emit_progress: Callable[..., None],
    incoming_messages: Optional[queue.Queue],
    owner_msg_seen: Optional[set],
    round_idx: Optional[int] = None, llm: Any = None,
) -> bool:
    """Return True to re-enter this round (drain if the timer remains), False to end without a resend.

    Only the owner's deadline, less the dispatch reserve, bounds the wait itself; the closing event names it.
    The review percentage reserve is not a wait ceiling; the supervisor owns lifetime.
    """
    deadline_ts = task_deadline_epoch(tools)
    remaining = dispatch_window(deadline_ts)
    from ouroboros.failure_classification import (binding_retry_after, displaced_timer, format_wait_duration, live_retry_binding,
                                                  sync_vendor_timer, wait_until_vendor_retry_after)
    from ouroboros.model_sleep import declare_in_slot_wait
    from ouroboros.route_choice import following_moved, following_route, follows
    from ouroboros.task_tree_ledger import record_model_reply_lost

    ctx = tools._ctx
    usage = getattr(ctx, "_accumulated_usage", None) or {}
    round_idx = round_idx if round_idx is not None else _last_recorded_round(usage)
    losses = round_lost_answers(usage, round_idx)
    lost = len(losses)
    capacity = capacity_refusal(usage)
    unsent = capacity or episode.engine_unanswered or episode.consent_unconfirmed
    waiting_for = ("the model queue" if capacity else ENGINE if episode.engine_unanswered
                   else "a confirmation to send to its server engine" if episode.consent_unconfirmed
                   else "the provider Retry-After window" if episode.vendor_paced
                   else "the primary provider" if episode.wait_cause in PRIMARY_REFUSAL_KINDS
                   else "a provider connection" + through_proxy(model, getattr(ctx, "active_use_local", False)))

    def _condition() -> str:  # beside the loss count: what the latest request met when that is no further loss
        left = (episode.vendor_retry_after_until or 0.0) - time.monotonic()
        latest = usage["llm_call_refs"][-1]  # a counted loss has its round's rows
        released = latest.get("failure_code") == "transport_unavailable" and _unsent_call(latest) and not mixed_call(latest)
        return (f" The latest request was not sent, still waiting for {waiting_for}." if unsent else
                f" The provider asked to wait another {format_wait_duration(left)}." if left > 0 else
                " The latest request did not reach the provider." if released else
                " The provider refused the latest request." if episode.wait_cause in PRIMARY_REFUSAL_KINDS else "")

    def _ended(detail: str) -> bool:
        end_episode_budget(episode, drive_logs, task_id, model, detail=detail)
        usage["_transport_wait_closed"] = why = " " + NO_READER if detail == WORK_FINISHED else ""
        if lost:
            waited = f" after {format_wait_duration(episode.waited_sec)} of waiting" if episode.waited_sec >= 1 else ""
            emit_progress(f"{lost_answer_words(lost)} Model retries stopped{waited}.{why or _condition()}", incident=None)
        return False

    # A refused dispatch means the owner window is spent (its ``llm_not_dispatched`` row stays); a Pause during the final
    # walk may have parked a timer, never another grant.
    if closed := ("deadline_refused_dispatch" if error_kind == "deadline_exhausted" else
                  "deadline_after_final_redial" if episode.final_redial_done else
                  "deadline_exhausted" if remaining is not None and remaining <= 0 else
                  WORK_FINISHED if lost and answer_has_no_taker(ctx) else ""):
        return _ended(closed)
    if lost or episode.vendor_retry_after_until is not None:
        live = live_retry_binding(_acting_binding(ctx, model))
        sync_vendor_timer(episode, live, binding_retry_after(usage, round_idx, live), time.monotonic())
    beat = float(NETWORK_WAIT_NOTE_INTERVAL_SEC)  # the longest slice between two durable rows and lease renewals
    waiter, now = model_wait.current_model_wait(), time.monotonic()
    followed = follows(getattr(ctx, "route_choice", None)) if lost or episode.vendor_binding else ""

    def wake_fn() -> bool:  # a route or account moved in Settings ends the old binding's wait: read as the round top adopts it
        return bool(_owner_signal_pending(incoming_messages, drive_root, task_id, owner_msg_seen,
                                          getattr(ctx, "task_attempt", None) or 1, episode.mailbox_peek)
                    or (waiter is not None and (waiter.control_reason() or waiter.pre_dispatch_pause()))
                    or (followed and following_moved(ctx, following_route(followed, llm)))
                    or (episode.vendor_retry_after_until is not None
                        and displaced_timer(episode, live_retry_binding(_acting_binding(ctx, model)))))

    def _emit_wait_slice(sec: float, rem: Optional[float]) -> None:
        now_el = time.monotonic() - episode.started_monotonic
        ends = rem is not None and sec >= rem  # the window closes this wait before its next request
        request = model_request_facts(usage, round_idx, losses, waiting_for, waited_sec=now_el, left_sec=sec, ends=ends)
        # The lease outlives its slice by one redial's allowance.
        declare_in_slot_wait(ctx, MODEL_WAIT_MARK, time.time() + min(sec, beat) + _TRANSIENT_BACKOFF_CAP_SEC,
                             kind="consent_wait" if episode.consent_unconfirmed else "connection_wait", model_request=request)
        if lost and episode.published_loss != request["loss_id"] and record_model_reply_lost(ctx, model, request):
            episode.published_loss = request["loss_id"]
        told = outage_facts(now_el, sec, waiting_for, confirm=episode.consent_unconfirmed)
        first = told is not None  # the first note its reader sees of this wait: it says how to confirm, or when the next try is
        if episode.note_due or first:
            episode.note_due = False
            if lost:
                wait_end = f"{'Wait ends' if ends else 'Next retry'} in {format_wait_duration(sec)}."
                note, more = f"{lost_answer_words(lost)} {wait_end}{_condition()}", "Still waiting for the model."
            else:
                note, more = (f"🌐 Still waiting for {waiting_for} — {now_el / 60.0:.0f} min elapsed, {episode.redials} " + (
                    "retries; the latest request was not sent" if unsent else "redials")
                    + ("; the work keeps its model" if episode.engine_unanswered or episode.consent_unconfirmed else "")
                    + "; will resume automatically."), f"Next try in {format_wait_duration(sec)}."
            if first:
                note += f" {CONFIRM_SEND_WORDS}." if episode.consent_unconfirmed else f" {more}"
            say(emit_progress, note, told)
        emit_network_wait_event(drive_logs, task_id=task_id, phase="waiting", elapsed_sec=now_el,
                                redials=episode.redials, model=model, next_sleep_sec=min(sec, beat), window_remaining_sec=rem)
    if episode.redial_at is None:
        _arm_redial(episode, usage, round_idx, (model, bool(getattr(ctx, "active_use_local", False))), remaining, now=now)
    if lost and max(episode.redial_at, episode.vendor_retry_after_until or now) <= now:
        _emit_wait_slice(0.0, remaining)  # a due retry takes no sleep slice, including the last short-window grant
    continued = wait_until_vendor_retry_after(
        episode, note_interval=beat, remaining_fn=lambda: dispatch_window(deadline_ts),
        sleep_fn=lambda s: interruptible_wait_sleep(s, wake_fn), on_slice=_emit_wait_slice, on_end=_ended,
        redial_at=episode.redial_at, monotonic=time.monotonic, now=now)
    if continued and episode.redial_at is None:
        if lost and answer_has_no_taker(ctx):  # an unsent latest request meets no probe and no grant before the next one
            return _ended(WORK_FINISHED)
        left = dispatch_window(deadline_ts)
        episode.final_redial_done = episode.last_redial or (left is not None and left <= _FINAL_REDIAL_MARGIN_SEC)
        if episode.inline:
            end_episode_budget(episode, drive_logs, task_id, model, detail="retry_after_elapsed")
    return bool(continued)


def finalize_now_transport_terminal(
    episode: TransportWaitEpisode,
    *,
    drive_logs: pathlib.Path,
    task_id: str,
    model: str,
    handle_provider_unavailable: Callable[..., Any],
    control_reason: str = "",
) -> Any:
    """Route a finalize_now that lands during an active episode to the honest
    transport no-resend terminal.

    Supervisor deadline, cost ceiling and owner stop send no forced summary
    over a waited-out outage or chosen primary refusal wait. Preserve the actual
    cause and prior attempt costs. Close the durable episode first; the caller's
    ``_handle_provider_unavailable`` keeps terminal composition in loop.py.
    """
    end_episode_budget(episode, drive_logs, task_id, model, detail="finalize_now")
    return handle_provider_unavailable(
        error_kind=episode.wait_cause,
        wait_cause=episode.wait_cause,
        waited_sec=episode.waited_sec,
        control_reason=control_reason,
    )


def end_episode_budget(
    episode: Optional[TransportWaitEpisode], drive_logs: pathlib.Path, task_id: str, model: str,
    *, detail: str = "budget_exhausted",
) -> None:
    """Close the wait once with its rail's durable ``ended`` row (even if money or authority fails during a free redial)."""
    if episode is None or getattr(episode, "ended_detail", ""):
        return
    episode.ended_detail = detail
    getattr(episode, "saved", {}).pop("wait_cause", None)  # a Pause parks no closed wait, only the losses it paced
    emit_network_wait_event(
        drive_logs, task_id=task_id, phase="ended",
        elapsed_sec=time.monotonic() - episode.started_monotonic,
        redials=episode.redials, model=model, detail=detail,
    )


@contextmanager
def park_transport_wait(episode: Optional[TransportWaitEpisode], limit: Any, drive_logs: pathlib.Path,
                        task_id: str, *, detail: str = "budget_exhausted", parks: bool = True):
    """Save the wait an exact Pause may park, then close this worker's own once. As in ``loop._wait_to_park``, a lap a
    lost answer still owes is armed first, so the Resume neither sends early nor starts that pause over; a denial round
    owes none. ``parks=False``: this exit asks for no Pause, so it opens, arms and saves nothing."""
    from ouroboros.failure_classification import pace_round_loss, save_round_wait

    try:
        if parks and limit is not None:
            if not loop_routes.declined_in_round(limit.accumulated_usage, limit.round_idx):
                episode = pace_round_loss(limit, episode)
            save_round_wait(limit, episode)
        yield
    finally:
        end_episode_budget(episode, drive_logs, task_id, getattr(limit, "active_model", ""), detail=detail)


def task_deadline_epoch(tools: Any) -> Optional[float]:
    """Return the task deadline for retry backoff."""
    meta = getattr(tools._ctx, "task_metadata", {})
    if not isinstance(meta, dict):
        return None
    deadline = parse_deadline_ts(meta.get("deadline_at"))
    return deadline.timestamp() if deadline is not None else None


def last_assistant_text(messages: List[Dict[str, Any]]) -> str:
    """Last real assistant text already produced this task — salvaged into the
    terminal answer when provider-death prevents a fresh final response, so
    useful work is never silently discarded (workspace files persist on disk
    regardless). A reply's display projection stands for its history bytes: reasoning is never salvaged, and a reply
    of reasoning alone yields to earlier visible text (or to none: the host's notice)."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.llm_messages import DISPLAY_KEY

    for m in reversed(messages or []):
        if isinstance(m, dict) and m.get("role") == "assistant" and not m.get(HOST_CONTEXT_KIND_KEY):
            display = m.get(DISPLAY_KEY)
            content = display.get("text") if isinstance(display, dict) else m.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


# Unknown outcome alone establishes neither a receipt nor a numeric bound.
UNKNOWN_ATTEMPT_COST_NOTE = (
    " This does not establish the attempt's cost; any recorded estimate or "
    "upper bound is not a settled receipt."
)


def _unknown_wait_note(unknown: bool, waited_sec: float) -> str:
    """The real wait an unknown outcome spent: the transport-wait terminal says it, and so does the generic one the
    no-call rails reach (``provider_no_call_source`` -> ``provider_outcome_unknown_no_resend``), which alone would read
    as a bare "no usable response" after minutes of waiting. Zero stays silent rather than claiming a wait that never ran."""
    if not unknown or waited_sec <= 0:
        return ""
    return f" The work spent {waited_sec / 60.0:.1f} min in the provider wait; that wait did not confirm the attempt's outcome."


def provider_terminal_fallback_text(accumulated_usage: Dict[str, Any], *, round_idx: Any = None, **facts: Any) -> str:
    from ouroboros.failure_classification import running_delay_words
    from ouroboros.primary_route_observation import round_display_failure, round_failure_words

    failure = round_display_failure(accumulated_usage, round_idx)
    frame = stream_403_display_kind(failure)
    unknown = display_outcome_unknown(accumulated_usage, failure)
    count = len(round_lost_answers(accumulated_usage, round_idx))
    lost = lost_answer_words(count) + (accumulated_usage.get("_transport_wait_closed")
                                       or running_delay_words(accumulated_usage, round_idx)) if count else ""
    tail = f"\n{lost}" if lost else ""
    if not facts.get("control_reason") and not unknown and frame:
        return "⚠️ " + reported_failure_words(frame) + tail
    text = _provider_terminal_text(accumulated_usage, failure=failure, unknown=unknown, round_idx=round_idx, **facts)
    if unknown:
        if frame == "unattributed_403" and not facts.get("control_reason"):
            text += " " + reported_failure_words(frame)
        elif count and failure.get("failure_code") in (CODEX_CONTENT_POLICY_DENIED, "content_filter") and not facts.get("control_reason"):
            text += " " + loop_routes.refusal_intro(failure).removeprefix("⚠️ ")
        return text + tail if facts.get("control_reason") or not lost else f"⚠️ {lost}\n{text.removeprefix('⚠️ ')}"
    return text + round_failure_words(accumulated_usage, round_idx) + tail


def display_outcome_unknown(usage: dict, failure: dict) -> bool:
    return round_provider_outcome_unknown(usage) or failure.get("failure_code") == "provider_outcome_unknown"


def _provider_terminal_text(
    accumulated_usage: Dict[str, Any],
    *, failure: dict, unknown: bool,
    is_context_overflow: bool,
    is_transport_wait: bool,
    waited_sec: float,
    is_deadline_exhausted: bool,
    control_reason: str = "", wait_cause: str = "", round_idx: Any = None,
) -> str:
    """Render the caller's resolved verdict and the selected attempt's evidence.

    The caller decides precedence and passes at most one of the size and transport flags. A zero wait spent
    no wait iteration. Never say INTERRUPTED: the
    supervisor uses it for pre-requeue, not a terminal. ``round_idx`` scopes the size facts and their quote.
    """
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, refusal_frame_facts, request_window_fact
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    saved_unknown_round = legacy_transport_round(accumulated_usage) is not None
    if control_reason in {REASON_OWNER_REQUESTED_FINALIZATION, REASON_OWNER_STOPPED_DIRECT_TURN}:
        from ouroboros.owner_continue import TECHNICAL_CANCEL_SOURCES

        action = "Stop" if control_reason == REASON_OWNER_STOPPED_DIRECT_TURN else "Wrap up"
        origin = accumulated_usage.get("cancel_origin")  # a host teardown's (``owner_stop.host_stop_origin``)
        actor = ("A restart or shutdown stopped this turn" if isinstance(origin, dict)
                 and origin.get("source") in TECHNICAL_CANCEL_SOURCES else f"The owner requested {action}")
        waited = f" The wait ended after {waited_sec / 60.0:.1f} min;" if waited_sec else ""
        subject = ("the primary provider was refusing requests" if wait_cause in PRIMARY_REFUSAL_KINDS
                   else "the queue under Requests at once per model could not start the last request"
                   if wait_cause == "transport_unavailable" and not unknown and capacity_refusal(accumulated_usage)
                   else "the local Claudexor engine was not answering" if engine_unanswered(accumulated_usage)
                   else "sending to its server engine was not confirmed or could not be checked" if consent_unconfirmed(accumulated_usage)
                   else "requests were not reaching the provider" if wait_cause == "transport_unavailable"
                   else "the provider had not returned a usable answer")
        return (f"⚠️ {actor} while {subject}."
                f"{waited} No new summary request was sent. Any files written so far are preserved."
                + (provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown") if unknown else ""))
    if wait_cause in PRIMARY_REFUSAL_KINDS and not unknown and not _unsent_call(failure):
        wait_label = "its Retry-After wait" if (isinstance(accumulated_usage, dict) and accumulated_usage.get("_transport_wait_vendor_paced")) else "its selected wait"
        return (f"⚠️ The primary provider kept refusing requests until {wait_label} ended. "
                "Completed work and the original attempt-cost records are preserved.\n"
                f"Wait: {waited_sec / 60.0:.1f} min. No new summary request was sent.")
    unscoped = round_idx is None and not failure and not accumulated_usage.get("llm_call_refs")
    if is_context_overflow:
        facts = refusal_frame_facts(accumulated_usage, round_idx)
        stamp = accumulated_usage if unscoped else provider_stamp(accumulated_usage, failure)
        return (
            "⚠️ Context-size recovery ended without a fitting request; no further provider call was made. "
            f"{f'Current facts ({facts}). ' if facts else ''}The exact transcript and any files written so far are preserved."
            + request_window_fact(accumulated_usage, overflow=True, round_idx=round_idx) + _provider_quote(stamp)
            + (provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown") + UNKNOWN_ATTEMPT_COST_NOTE if unknown else "")
        )
    if (not unknown and not is_deadline_exhausted and _unsent_call(failure)
            and (round_idx is not None or failure.get("presend_guidance")) and (not is_transport_wait or wait_cause in PRIMARY_REFUSAL_KINDS)
            and not (is_transport_wait and any(own(accumulated_usage) for own in (capacity_refusal, engine_unanswered, consent_unconfirmed)))):
        default = "The local model connection failed before dispatch." if failure.get("use_local") else "The host could not send it."
        mixed = mixed_call(failure)
        problem = f"The {'last ' if mixed else ''}model request did not start generation. " + _PRESEND_WORDS.get(failure.get("failure_code"), default)
        reset = failure.get("reset_at")
        when = f" The engine reported a reset time of {reset}." if parse_deadline_ts(reset) else ""
        return ("⚠️ " + _paid_words(failure.get("presend_guidance") or problem, mixed) + when
                + " Any files written so far are preserved in the workspace. " + _DIAGNOSTIC_POINTER
                + request_window_fact(accumulated_usage, round_idx=round_idx))
    if is_transport_wait:
        if unknown:
            # A wait duration does not prove a redial, nor a numeric price bound.
            return (
                ("⚠️ The saved round has no confirmed provider outcome." if saved_unknown_round
                 else "⚠️ The dispatched attempt has no confirmed provider outcome.")
                + f"{_unknown_wait_note(True, waited_sec)}"
                " Inspect the preserved facts before starting another run."
                f"{provider_recovery_hint(accumulated_usage, kind='provider_outcome_unknown')}{UNKNOWN_ATTEMPT_COST_NOTE}"
                + request_window_fact(accumulated_usage, round_idx=round_idx, earlier_only=True)
            )
        # A released attempt proves only that the request never reached the provider: a broken
        # connect, an incomplete upload or an engine refusal before dispatch, never a provider reply.
        stamp = accumulated_usage.get("_last_llm_provider_code") if unscoped else failure.get("provider_code")
        code = "403" if recorded_stream_403(failure) else stamp
        waited = f" after {waited_sec / 60.0:.1f} min of waiting" if waited_sec > 0 else ""
        if capacity_refusal(accumulated_usage):  # admission failed before the send
            text = ("⚠️ The queue under Requests at once per model could not start "
                    f"the last request, so it was not sent, and the work ended{waited} without completing.")
        elif engine_unanswered(accumulated_usage):  # the own daemon stayed silent before create: the model did not fail
            # The last request's facts only: an earlier round may have walked, or adopted another route, before.
            text = ("⚠️ The local Claudexor engine did not answer: the last request was not sent ($0 for it), and "
                    f"the work ended{waited} without completing.")
        elif consent_unconfirmed(accumulated_usage):  # its server engine unconfirmed, or unreadable, where it runs now
            text = ("⚠️ Sending to this work's server engine was not confirmed where the work runs now, or could not be "
                    f"checked: the last request was not sent ($0 for it), and the work ended{waited} without completing.")
        elif waited_sec > 0:
            text = (f"⚠️ The request did not reach the provider; the work waited and redialed for {waited_sec / 60.0:.1f} "
                    "min until its own limits ran out and ended as an outage, not completed.")
        else:
            text = ("⚠️ The request did not reach the provider, and the owner deadline left no time to wait; "
                    "the work ended as an outage, not completed.")
        return (_paid_words(text, mixed_call(failure)) + " Any files written so far are preserved." + (f" Last reported code: {code}." if code else "")
                + request_window_fact(accumulated_usage, round_idx=round_idx, earlier_only=True))
    if is_deadline_exhausted:
        text = "⚠️ The owner deadline ended primary model work; any files written so far are preserved."
        if unknown:
            text += provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown") + UNKNOWN_ATTEMPT_COST_NOTE
        return text + request_window_fact(accumulated_usage, round_idx=round_idx, earlier_only=True)
    if saved_unknown_round:
        return ("⚠️ The saved round ended without a usable response."
                + provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown")
                + UNKNOWN_ATTEMPT_COST_NOTE + request_window_fact(accumulated_usage, round_idx=round_idx))
    displaced = accumulated_usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}
    held = displaced.get("withheld")
    held = f"\n{held}" if held and not any(skip.get("words") == held for skip in displaced.get("skipped", ())) else ""
    if not unknown and not accumulated_usage.get("resource_refusal"):
        if refusal := server_refusal_cause(failure):
            from ouroboros.task_finalization import server_terminal_phrase

            words = reported_failure_words(reported_failure_cause(failure))
            detail = provider_failure_hint(accumulated_usage, failure=failure).strip().removeprefix(words).strip() if words else ""
            if not words and failure.get("tool_exchange_refused"):  # the ended call's own record (``call_llm_with_retry``)
                from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS  # after the server's quote
                detail = (provider_failure_hint(accumulated_usage, failure=failure) + TOOL_EXCHANGE_WORDS).strip()
            detail = "\n" + detail if detail else ""
            skipped_for_size = None
            if displaced and displaced.get("trailing_skip", True):
                last = (displaced.get("skipped") or [{"size": True}])[-1]
                skipped_for_size = None if "ended" in last else bool(last.get("size"))
            timeout_settled = (failure.get("attempt_custody_state") == "settled"
                               if failure.get("reported_stream_timeout") else None)
            line = server_terminal_phrase(refusal, words=words, timeout_settled=timeout_settled,
                                          skipped_for_size=skipped_for_size)
            return (f"⚠️ {line}"
                    + request_window_fact(accumulated_usage, round_idx=round_idx) + held + detail + "\n" + _DIAGNOSTIC_POINTER)
        if failure and displaced:
            kind = "rate_limit" if failure.get("status_code") == 429 else failure.get("failure_code") or "provider_error"
            diagnosis = (provider_failure_hint(accumulated_usage, failure=failure).strip() if reported_failure_cause(failure)
                         else f"A model request ended with {_failure_words(kind)}.")
            if failure.get("provider_code") == "tool_exchange_refused":  # a 4xx: the deciding record's own, as above
                from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS  # after the server's quote
                diagnosis = (provider_failure_hint(accumulated_usage, failure=failure) + TOOL_EXCHANGE_WORDS).strip()
            return (f"⚠️ {diagnosis} Any files written so far are preserved."
                    + request_window_fact(accumulated_usage, round_idx=round_idx) + held)
    custody = failure.get("attempt_custody_state")
    if not custody and unscoped:
        custody = accumulated_usage.get("_last_llm_attempt_custody")
    released = custody == "released" and not unknown
    mixed = released and mixed_call(failure)
    recovery = (provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown") if unknown else
                provider_recovery_hint(accumulated_usage, kind=failure.get("failure_code"))
                if (failure or unscoped) and not reported_failure_cause(failure) else "")
    hint = "" if unknown else provider_failure_hint(accumulated_usage, failure=None if unscoped else failure)
    return (
        (_paid_words(f"⚠️ The {'last ' if mixed else ''}model request did not start generation.", mixed) if released else
         "⚠️ The model request ended without a usable response." if (not failure and not unscoped) or unknown else
         loop_routes.refusal_intro(failure))
        + f"{_unknown_wait_note(unknown, waited_sec)}"
        f"{hint}{recovery}"
        f"{UNKNOWN_ATTEMPT_COST_NOTE if unknown else ''} "
        "Any files written so far are preserved in the workspace."
        + request_window_fact(accumulated_usage, round_idx=round_idx)
    )


# Host vocabulary: terminal rows without provider words, and fallback's previous route.
# Typed kinds stay in the record/llm_api_error; owner text never uses exception repr.
_FAILURE_KIND_WORDS = {
    "auth_error": "an authentication or authorization refusal",
    "quota_exhausted": "a quota or billing refusal",
    "subscription_window_exhausted": "a spent subscription window",
    "rate_limit": "a rate limit",
    "bad_request": "a rejected request",
    "request_too_large": "a request the provider found too large",
    "context_overflow": "a context overflow",
    "transport_unavailable": "a request that never reached the provider",
    "provider_policy_refusal": "a refusal before any provider was reached (a connection that is unavailable, or a policy)",
    "provider_outcome_unknown": "an attempt with no known outcome",
    "provider_transient": "a temporary provider failure",
    "server_error": "a server error", "server_is_overloaded": "a server overload", "server_timeout": "a server timeout",
    "provider_incomplete_response": "an incomplete response",
    "llm_empty_response": "an empty response",
    "llm_output_exhausted": "a reply that reached its length limit before any visible output",
    "content_filter": "the provider's content filter stopping this request (no content returned)",
    "stream_content_policy_stop": "a content filter stop reported by the provider",
    "access_refused": "a refusal of access by the provider",
    "unattributed_403": "HTTP 403 reported on a stream not tied to this request",
    CODEX_CONTENT_POLICY_DENIED: CODEX_CONTENT_POLICY_WORDS,
    HOST_DISPATCH_WITHHELD: "the host withholding the account-credit request before dispatch",
    "provider_body_error": "an error in the provider's response",
    "provider_error": "a provider error",
    "model_substituted": "an answer from a model other than the requested one",
    "deadline_exhausted": "the owner deadline running out before dispatch",
}
# Pre-send facts name a host or engine decision, not an upstream response.
_PRESEND_WORDS = {
    "subscription_window_exhausted": "The engine reported a spent subscription window before dispatch.",
    "auth_error": "The host could not authorize the connection before dispatch.",
    "provider_policy_refusal": "The route was unavailable for this request before dispatch.",
    HOST_DISPATCH_WITHHELD: "The host withheld the account-credit request before sending it.",
    "transport_unavailable": "The request did not reach the provider.",
}
# Logs may retain only a bounded stream-error excerpt, not the whole provider sentence.
_DIAGNOSTIC_POINTER = "The task's Logs keep the host's record of this failure."
# Quotes past the SSOT display bound disclose shortening beside the Logs pointer.
_OWNER_QUOTE_LIMIT = 600


def owner_provider_answer(failure: Any, classification: Any = None) -> Dict[str, Any]:
    """The provider's answer as the owner line and the continuing mind read it (``ProviderAnswer.facts``): the
    sentence that carried the classifier's recognition, else the innermost party's own on the current path (an
    upstream's words, not its gateway's wrapper), with its speaker.

    An HTTP 200 body error brings the record its transport seam read from the whole object (``answer``). Exception
    repr belongs to ``llm_api_error`` and ``_last_llm_error`` diagnostics, not owner text. Claudexor's composed
    display (stage/cause/engine/capability facts) and private body are excluded; only its
    ``owner_provider_fields`` speak. ``_provider_quote`` bounds the owner's quote. Numeric stream 403s and
    errors carried by interrupted tool replies stamp no owner quotation.
    """
    from ouroboros._usage_response import provider_answer
    from ouroboros.zai_chat import private_batch_diagnostic

    if private_batch_diagnostic(failure) or (isinstance(failure, ProviderStreamError) and failure.display_message):
        return {}
    if isinstance(failure, dict) and isinstance(failure.get("answer"), dict):
        return failure["answer"]
    return provider_answer(failure).facts(
        getattr(classification, "said", ("", "")), basis=getattr(classification, "basis", ""),
        untyped=getattr(classification, "untyped", False))


def owner_provider_message(failure: Any) -> str:
    """The quoted provider sentence of a failure, or "" (``owner_provider_answer``)."""
    return owner_provider_answer(failure).get("sentence", "")


def owner_provider_fields(failure: Any) -> Dict[str, str]:
    """Typed Claudexor provider code/parameter and a documented diagnostic type, or {} (also for an unknown outcome)."""
    from ouroboros.llm_claudexor import ClaudexorModelError, diagnostic_vendor_type
    from ouroboros.utils import sanitize_tool_result_for_log

    if (not isinstance(failure, ClaudexorModelError) or failure.code == "model_outcome_unknown"
            or codex_content_policy_denial(failure)):
        return {}
    context = failure.problem.get("context")
    context = context if isinstance(context, dict) else {}
    return {**{label: " ".join(sanitize_tool_result_for_log(value).split())
               for key, label in (("vendorCode", "code"), ("parameter", "parameter"))
               if isinstance(value := context.get(key), str) and value.strip()},
            **({"diagnostic type": vendor_type} if (vendor_type := diagnostic_vendor_type(failure)) else {})}


def reported_failure_cause(failure: dict) -> str:
    """Display evidence on this call. HTTP 403 alone establishes only refusal of access."""
    frame = stream_403_display_kind(failure)
    if frame == "unattributed_403":
        return frame
    if failure.get("failure_code") == "provider_outcome_unknown":
        return ""
    if frame:
        return frame
    if _unsent_call(failure) or not received_terminal_failure(failure):
        return ""
    vendor = failure.get("diagnostic_vendor_type")
    if isinstance(vendor, str) and vendor in DIAGNOSTIC_VENDOR_TYPES:
        return "diagnostic:" + vendor
    if (failure.get("failure_code") == "auth_error" and failure.get("status_code") == 403
            and not failure.get("reported_stream_timeout")
            and failure.get("provider_code") in (None, "", "403", "forbidden")):
        return "access_refused"
    return ""


def reported_failure_words(cause: str) -> str:
    if cause.startswith("diagnostic:"):
        return DIAGNOSTIC_VENDOR_TYPES.get(cause.removeprefix("diagnostic:"), "")
    return STREAM_403_WORDS.get(cause, "")


def provider_stamp(usage: dict, failure: dict) -> dict:
    """Only a provider answer stamped for the same call may accompany its typed facts."""
    if recorded_stream_403(failure):
        return {}
    if "provider_display" in failure:
        return failure["provider_display"]
    return usage if failure.get("llm_call_id") and failure["llm_call_id"] == usage.get("_last_llm_provider_call_id") else {}


def stamp_owner_provider_message(accumulated_usage: Dict[str, Any], failure: Any, classification: Any = None) -> None:
    """Replace this call's quoted words, typed fields and their source."""
    answer = owner_provider_answer(failure, classification)
    cut = isinstance(failure, dict) and failure.get("message_truncated") is True and "answer" not in failure
    row = accumulated_usage.get("_last_llm_failure")
    call_id = row.get("llm_call_id") if isinstance(row, dict) else None
    stamp = {}
    for key, value in (("_last_llm_provider_call_id", call_id), ("_last_llm_provider_message", answer.get("sentence")), ("_last_llm_provider_answer", answer),
                       ("_last_llm_provider_message_cut", cut),
                       ("_last_llm_provider_fields", owner_provider_fields(failure))):
        accumulated_usage.pop(key, None)
        if value:
            accumulated_usage[key] = value
            if key != "_last_llm_provider_call_id":
                stamp[key] = value
    if isinstance(row, dict) and (stamp or "provider_display" in row):
        row["provider_display"] = stamp


def _failure_words(kind: str) -> str:
    """The table's words for a failure class; a class it does not list is only a provider failure."""
    return _FAILURE_KIND_WORDS.get(kind, "a provider failure")


def _provider_quote(accumulated_usage: Dict[str, Any]) -> str:
    """The stamped sentence with its speaker (the upstream a gateway named, else "The provider"), a long one
    shortened in words beside the Logs pointer, or ""."""
    from ouroboros.utils import sanitize_tool_result_for_log, truncate_review_artifact

    message = " ".join(sanitize_tool_result_for_log(
        str(accumulated_usage.get("_last_llm_provider_message") or "")).split()).strip()
    cut = accumulated_usage.get("_last_llm_provider_message_cut") is True
    speaker = (accumulated_usage.get("_last_llm_provider_answer") or {}).get("speaker") or "The provider"
    if message and not cut and truncate_review_artifact(message, limit=_OWNER_QUOTE_LIMIT) == message:
        return f" {speaker} said: \"{message}\""
    if message:  # its producer or the SSOT cut it (the SSOT's anti-waste floor lets a small overflow through whole)
        return f" {speaker} said: \"{message[:_OWNER_QUOTE_LIMIT].rstrip()}…\" (shortened). {_DIAGNOSTIC_POINTER}"
    return ""


def deciding_failure(usage: Dict[str, Any]) -> dict:
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY

    projection = usage.get(FALLBACK_PRESEND_SIZE_KEY) or {}
    return projection.get("reached") or projection.get("failure") or usage.get("_last_llm_failure") or {}


def stream_403_display_kind(failure: dict) -> str:
    """Only a host-stamped frame can name a content stop."""
    kind = failure.get("stream_403_display_kind")
    if failure.get("failure_code") == "provider_outcome_unknown" and kind != "unattributed_403":
        return ""
    return kind if isinstance(kind, str) and kind in STREAM_403_WORDS else ""


def fallback_trial_evidence(usage, before_size, first_ref, before_capture, capture, *, fresh, keep_request_refusal):
    """Return (restore earlier cause, unsent presentation, latest potentially sent failure).

    Preserve the sizing rail. A proved local request rejection cannot make an already rejected acting request
    eligible for a recap; outage and wait rails are separate. A cleanup cannot cover a reply in the same trial,
    and an unproven newer attempt breaks the older reply's attribution.
    """
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY

    size = usage.get(SIZE_REFUSAL_KEY)
    refs = usage.get("llm_call_refs", ())  # append-only here, not the retained trace's bounded projection
    failure = usage.get("_last_llm_failure") or {}
    if len(refs) < first_ref:
        return False, None, {}
    trial = refs[first_ref:]
    locally_sized = (usage.get("_last_llm_error_kind") == "context_overflow" and size and size is not before_size
                     and size.get("basis") in {"known_window_prediction", "exact_local_count"})
    released = capture is before_capture or getattr(capture, "state", None) == "released"
    if released and all(_unsent_call(row) for row in trial):
        if locally_sized:
            rail = all(row.get("attempt_custody_state") == "released" or row.get("size_refused_before_dispatch") for row in trial)
            return rail, {"size": size}, {}
        if fresh and _unsent_call(failure) and not any(mixed_call(row) for row in trial):  # its earlier variant was sent
            guidance = failure.get("presend_guidance")
            words = guidance or f"The route ended with {_failure_words(failure.get('failure_code'))} before dispatch. {_DIAGNOSTIC_POINTER}"
            restore = keep_request_refusal and failure.get("provider_not_dispatched") is True
            ended = {"ended": f"did not start generation. {words}"} if failure.get("engine_accepted") else {}
            return restore, {"words": words, **ended}, {}
    if fresh and (locally_sized or _unsent_call(failure)):
        return False, None, next((row for row in reversed(trial) if not _unsent_call(row)), {})
    return False, None, failure if fresh else {}


def server_refusal_cause(failure: dict) -> str:
    """The server's own refusal, or its typed timeout frame without a known end."""
    from ouroboros.failure_classification import OVERLOAD_WIRE_CODES, RECEIVED_SERVER_CODES

    if failure.get("reported_stream_timeout") is True:
        return "server_timeout"
    if failure.get("failure_code") != "provider_transient" or not ended_provider_failure(failure):
        return ""
    code = str(failure.get("provider_code") or "").lower()
    status = failure.get("status_code") or failure.get("provider_body_status_code")
    if status in {408, 504}:  # the server's own timeout reply, not an overload, size or unknown outcome
        return "server_timeout"
    if code in OVERLOAD_WIRE_CODES and (not status or type(status) is int and 500 <= status < 600):
        return "server_is_overloaded"
    if code in RECEIVED_SERVER_CODES and (not status or type(status) is int and 500 <= status < 600):
        return code
    return "server_error" if type(status) is int and 500 <= status < 600 else ""


def received_server_refusal(usage: Dict[str, Any]) -> str:
    """The deciding server reply, not the last physical attempt or an outage inference."""
    return server_refusal_cause(deciding_failure(usage))


def provider_failure_hint(accumulated_usage: Dict[str, Any], *, failure: dict | None = None) -> str:
    """The selected call's own words or typed fields. Provider repr stays in Logs."""
    if failure == {}:
        return ""
    standalone = failure is None and not accumulated_usage.get("_last_llm_failure") and not accumulated_usage.get("llm_call_refs")
    if failure is None:
        failure = accumulated_usage.get("_last_llm_failure") or {}
    cause = reported_failure_cause(failure)
    words = reported_failure_words(cause)
    if stream_403_display_kind(failure):
        return " " + words
    stamp = accumulated_usage if standalone else provider_stamp(accumulated_usage, failure)
    quote = _provider_quote(stamp)
    fields = stamp.get("_last_llm_provider_fields") or {}
    named = [f'{label} "{fields[key]}"' for key, label in (("code", "error code"), ("parameter", "parameter"))
             if isinstance(fields.get(key), str) and fields[key].strip()]
    if cause == "access_refused":  # ordinary HTTP can still carry its own sanitized reason
        return quote or " " + words
    if words:
        extra = " Reported " + ", ".join(named) + "." if named else ""
        return " " + words + quote + extra
    if quote:
        return quote
    kind = failure.get("failure_code") or accumulated_usage.get("_last_llm_error_kind")
    if not kind and not accumulated_usage.get("_last_llm_error"):
        return ""
    words = _failure_words(kind)
    if named:  # the provider's own typed fields; its body, if any, stays private
        return (f" The provider reported {' and '.join(named)} but no sentence the host can quote; "
                f"the host classified the failure as {words}. {_DIAGNOSTIC_POINTER}")
    return f" No readable provider message is available; the host classified the failure as {words}. {_DIAGNOSTIC_POINTER}"


def _failure_is_own(accumulated_usage: Dict[str, Any], model: str, fresh: bool) -> bool:
    """Whether the last failure row is ``model``'s own call's (``fresh``: that call replaced the row it found)."""
    return fresh and (accumulated_usage.get("_last_llm_failure") or {}).get("model") == model


def fallback_reason_text(accumulated_usage: Dict[str, Any], model: str, use_local: bool = False, *,
                         named: bool = True, entry: bool = False, fresh: bool = True) -> str:
    """Explain ``model``'s last failure and surviving facts, then quote its provider sentence.

    No duplicate class/typed fields; only a shortened quote points at Logs. A host fence can keep an older kind or leave
    an earlier route's sentence: only this call's own failure row makes them this route's (``entry``: the kind the walk
    entered on is the acting route's own even without a row, its sentence still not). ``fresh=False``: the call left
    the row it found (a gate that sent nothing), which stays the earlier attempt's under the same model name too."""
    own = _failure_is_own(accumulated_usage, model, fresh)
    failure = accumulated_usage["_last_llm_failure"] if own else {}
    kind = failure.get("failure_code") or (accumulated_usage.get("_last_llm_error_kind") if own or entry else "")
    route = f" on {local_lane_label(model, use_local)}" if named else ""
    if failure.get("engine_accepted"):  # the engine's own words name its settings, not where the owner acts
        return f" after the request{route} did not start generation. {failure['presend_guidance']}"
    if reported_failure_cause(failure):
        return f"{route}." + provider_failure_hint(accumulated_usage, failure=failure)
    after = {"auth_error": "; sign-in is still needed there",
             "provider_outcome_unknown": "; the earlier attempt’s outcome and any unreported cost stay unknown"}.get(kind, "")
    cause = (f" after {_failure_words(kind)}{route}{after}" if kind and (own or entry)
             else f" after no usable answer{route}" if named else "; no cause of its own is known here")
    return f"{cause}.{_provider_quote(provider_stamp(accumulated_usage, failure)) if own else ''}"


def fallback_last_attempt_words(accumulated_usage: Dict[str, Any], model: str, *, fresh: bool = True) -> str:
    """The walk's end row after its last attempt's route: that attempt's own result alone. An outcome the host does not
    know stays that attempt's own, true whether its operation is still readable (fenced) or not: no ending and no
    earlier attempt (``fallback_reason_text`` keeps ``the earlier attempt`` for the next attempt's row)."""
    failure = accumulated_usage.get("_last_llm_failure") or {}
    if _failure_is_own(accumulated_usage, model, fresh) and failure.get("failure_code") == "provider_outcome_unknown":
        return (", has no known outcome; its outcome and any unreported cost stay unknown."
                + _provider_quote(provider_stamp(accumulated_usage, failure)))
    return f", ended without a usable reply{fallback_reason_text(accumulated_usage, model, named=False, fresh=fresh)}"


# What the host KNOWS it did. It asks again and names no account; which account
# answers the redo is the engine's choice, so no wording here may claim the
# round moved (architecture: rotation is possible, not guaranteed).
_SUBSTITUTION_DISPOSITIONS = {
    "redo": "the answer was not accepted and the round was asked again without naming an account",
    "redos_exhausted": "the answer was not accepted and no further attempt was available",
    "pinned_account": "the account is pinned, so the round was not asked again",
    "admitted_candidate": "this send was already admitted, so the round was not asked again",
    "send_budget_spent": "this caller had no send left, so the round was not asked again",
    "deadline_spent": "the task's own time was spent, so the round was not asked again",
    "engine_not_reached": "the answer was not accepted, and no engine took the request that asked again",
}


def emit_model_substitution(
    accumulated_usage: Dict[str, Any], *, task_id: str, emit_progress: Optional[Callable[..., None]],
) -> None:
    """Disclose once per task and requested model that another model answered.

    A timeline row of the task that spent the round, never a chat message and
    never a toast: the round recovers by itself, and the owner's interest is
    the cognitive horizon the task ran under, not an interruption. A second
    substitution of the same model in the same task stays in the durable rows.
    The sentence names what actually happened — a recovered redo and a refusal
    are different facts and must not share one wording.
    """
    from ouroboros.llm_substitution import round_substitutions

    notified = accumulated_usage.setdefault("_model_substitution_notified", [])
    if emit_progress is None:
        return
    for row in round_substitutions(accumulated_usage):
        requested, observed = str(row.get("requested") or ""), str(row.get("observed") or "")
        if not requested or not observed or requested in notified:
            continue
        notified.append(requested)
        account = str(row.get("account") or "")
        outcome = _SUBSTITUTION_DISPOSITIONS.get(str(row.get("disposition") or ""), "")
        emit_progress(
            f"⚠️ {observed} answered instead of the requested {requested}"
            f"{f' (Claudexor account {account})' if account else ''}"
            f"{f'; {outcome}' if outcome else ''}.",
            card_row="timeline",
            card_row_id=":".join(part for part in (task_id, "model_substitution", requested) if part),
        )


def note_route_caution(accumulated_usage: Dict[str, Any], caution: Any, *, withheld: bool = False, route: str = "") -> None:
    """The chat's words about a route (``llm_ollama_guard``'s unidentified server, ``credential_refusal``'s missing key):
    why a send was withheld, once per task it stops; a permitted send's caution once per ``route`` told, at its first
    use, after an answer and after a failure alike. The words cannot tell routes apart, so the route does. They
    wait in the task's usage, through a retry or a later round, until a progress line carries them
    (``emit_route_notice``): a route counts as told only then."""
    seen = route or caution
    if not caution or seen in accumulated_usage.get("_route_cautions_shown", ()):
        return
    pending = accumulated_usage.setdefault("_route_cautions_pending", [])
    if all(entry["seen"] != seen for entry in pending):
        pending.append({"words": caution, "route": route, "withheld": withheld, "seen": seen})


def take_route_facts(usage: Dict[str, Any], accumulated_usage: Dict[str, Any]) -> None:
    """An answer's route facts: the serving program's notice only when it differs from the round before, and the
    words about an unidentified route (``note_route_caution``)."""
    previous = accumulated_usage.pop("_last_route_notice", None)
    notice = usage.get("route_notice")
    if notice:
        accumulated_usage["_last_route_notice"] = notice
        if notice != previous:
            accumulated_usage["_route_notice"] = notice
    note_route_caution(accumulated_usage, usage.get("route_caution"), route=usage.get("route_caution_key", ""))
    accumulated_usage.pop("_last_llm_route_withheld", None)  # an answer came: no withheld send ends this turn


def note_withheld_route(accumulated_usage: Dict[str, Any], route_caution: tuple) -> None:
    """Remember the latest route caution for the fallback walk; a failure replaces it and an answer clears it.
    The terminal reads only its selected unsent attempt's own guidance, never this unbound pointer."""
    accumulated_usage.pop("_last_llm_route_withheld", None)
    if route_caution[1] and route_caution[0]:
        accumulated_usage["_last_llm_route_withheld"] = route_caution[0]


def emit_route_notice(accumulated_usage: Dict[str, Any], emit_progress: Optional[Callable[..., None]]) -> None:
    """Say once, as a progress line, what the serving program reported about its route (``take_route_facts`` keeps
    it only when it differs from the round before); that note is consumed whether or not a line can carry it.
    The words about an unidentified route (``note_route_caution``) wait for a line that actually
    carries them: an emitter that reports a failed enqueue (``Agent._emit_progress`` answers ``False``) leaves
    them pending and their route untold (``llm_ollama_guard.caution_told``); delivered, they are shown for this
    task, and a permitted send's route is told from then on."""
    notice = accumulated_usage.pop("_route_notice", "")
    if notice and emit_progress is not None:
        emit_progress("🌐 " + notice)
    pending = accumulated_usage.get("_route_cautions_pending")
    if emit_progress is None or not pending:
        return
    from ouroboros.llm_ollama_guard import caution_told, mark_caution_told
    shown = accumulated_usage.setdefault("_route_cautions_shown", [])
    for entry in list(pending):
        due = entry["withheld"] or not caution_told(entry["route"])
        if due and emit_progress("🌐 " + entry["words"]) is False:
            continue  # nothing was enqueued: the words wait for a line that carries them, the route stays untold
        if due and not entry["withheld"]:
            mark_caution_told(entry["route"])
        shown.append(entry["seen"])
        pending.remove(entry)
    if not pending:
        accumulated_usage.pop("_route_cautions_pending", None)


def _tried_words(refusal: Dict[str, Any]) -> str:
    """What a refusal's own record says of the other accounts and of the spare models."""
    from ouroboros.failure_classification import ROTATION_STOP_WORDS

    rotation, tried = refusal.get("account_rotation") or {}, ", ".join(refusal.get("fallbacks_tried") or [])
    why = ROTATION_STOP_WORDS.get(rotation.get("stop"))
    # Only the engine's own pool verdict proves every account; any other stop claims nothing of the rest.
    accounts = (" The engine reports every compatible account blocked." if rotation.get("pool_exhausted") else
                f" This route asked no further account{f': {why}' if why else ''}." if rotation else "")
    return accounts + (f" Configured fallbacks tried without an answer: {tried}." if tried else "")


def provider_recovery_hint(accumulated_usage: Dict[str, Any], *, kind: str | None = None) -> str:
    """Explain whether retrying later is likely to help."""
    kind = kind if kind is not None else str(accumulated_usage.get("_last_llm_error_kind") or "").strip()
    if isinstance(accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict):
        return (" An earlier request in this saved round may have been sent and has no terminal provider outcome. "
                "The saved record does not establish how many requests were sent or what they cost. "
                "No further retry or paid fallback was sent; either could duplicate work.")
    if kind == "provider_outcome_unknown" or accumulated_usage.get("_pending_transport_outcome"):
        if accumulated_usage.get("transport_recovery"):
            return (" An earlier dispatched attempt still has no confirmed provider outcome. "
                    "Any unreported cost remains unknown. No additional summary request was sent.")
        return (
            " The dispatched request has no terminal provider outcome, so no "
            "retry or paid fallback was sent; either could duplicate live work."
        )
    if kind == "transport_unavailable":
        return _paid_words(" The request did not reach the provider (typed pre-dispatch failure, $0 spent); the exact cause "
                           "is in the durable llm_api_error event.", mixed_call(deciding_failure(accumulated_usage)))
    refusal = accumulated_usage.get("resource_refusal") or {}
    if (unavailable := refusal.get("reason") == "unavailable") or (
            accumulated_usage.get("_last_llm_resource_refusal") == "unavailable"):
        reset = str((refusal.get("reset_at") if unavailable else accumulated_usage.get("_last_llm_reset_at")) or "")
        return (" No configured account could serve this request; quota exhaustion was not established."
                + (f" The engine reported a reset time of {reset}; availability remains unconfirmed." if reset else "")
                + (_tried_words(refusal) if unavailable else ""))  # another refusal's record lends nothing
    if reported_failure_cause(accumulated_usage.get("_last_llm_failure") or {}) in STREAM_403_WORDS:
        return ""
    if kind == "subscription_window_exhausted":
        reset_at = str(accumulated_usage.get("_last_llm_reset_at") or "").strip()
        when = f" It resets at {reset_at}." if reset_at else ""
        if not refusal:
            return (
                " The subscription window for the delegated route is spent. This is "
                f"TRANSIENT, not a billing refusal — waiting cures it.{when} Nothing sleeps to that reset."
            )
        return (
            " The subscription quota for this model route is spent. This is TRANSIENT, not a billing refusal — "
            f"waiting cures it.{when}{_tried_words(refusal)} Nothing more was sent, and nothing sleeps to that reset."
        )
    if kind == "bad_request" and str(accumulated_usage.get("_last_llm_provider_code") or "") == "invalid_continuation":
        # The generic bad_request sentence below blames the caller's transcript,
        # which is wrong here: the engine refused its OWN continuation record.
        return (
            " The provider refused the stored continuation of this conversation "
            "rather than the request itself. Dropping it and sending the same "
            "conversation again is the repair, and this round already spent it."
        )
    if accumulated_usage.get("_last_llm_provider_code") == "tool_exchange_refused":  # a 4xx, or a 5xx at the end
        from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS  # after the server's own quoted sentence
        return TOOL_EXCHANGE_WORDS
    from ouroboros.llm_substitution import capability_refused

    if kind == "bad_request" and capability_refused(accumulated_usage):
        return (
            " The accounts tried cannot serve this model, and this round asks no other account. "
            "A later request may reach another one; when none can, the owner chat names them "
            "and Accounts shows any temporary marks."
        )
    failure = deciding_failure(accumulated_usage)
    if failure.get("interrupted_tool_batch") and kind in ("quota_exhausted", "auth_error"):
        return " This response does not establish a problem with the configured key or account."
    if guidance := {
        "quota_exhausted": "The provider rejected the request for quota/billing reasons; retrying the same request will not help until the key/account limit changes.",
        "auth_error": "Authentication or authorization was refused; retrying the same request will not help until the configured key, account or provider access is fixed.",
        "request_too_large": "The provider rejected the request size/output-token shape; retrying the same request will not help without reducing context/output demand or changing model capacity.",
        "bad_request": "The request was rejected as invalid for this route; retrying it unchanged will not help until the transcript/tool payload or the route configuration is fixed.",
        "context_overflow": "The context overflowed the model window; retrying the same request will not help without reducing context or changing model capacity.",
        "model_substituted": "The route answered with a different model than the one requested, so the answer was not accepted. Another account may serve the requested model right away; the engine ranks this one lower for a while after this.",
    }.get(kind):
        if kind in ("quota_exhausted", "auth_error") and failure.get("model") and not failure.get("use_local"):
            from ouroboros.route_health import api_connection_recovery_hint
            return f" {guidance}{api_connection_recovery_hint(failure)}"
        return f" {guidance}"
    if failure.get("model") and not failure.get("use_local"):
        from ouroboros.route_health import api_connection_recovery_hint, is_connection_refusal_episode
        if is_connection_refusal_episode(status_code=failure.get("status_code"), error_kind=kind,
                                         code=str(failure.get("provider_code") or "")):
            if hint := api_connection_recovery_hint(failure):
                return hint
    return ""  # no claim of an automatic retry: nothing resumes a failed task by itself

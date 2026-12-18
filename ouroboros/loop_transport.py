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
then a free redial of the SAME round (the round budget is not consumed). A managed
task waits as long as its existing rails allow — owner deadline minus the
dispatch-admission reserve, budget, Stop, and the supervisor's absolute ceiling.
Every turn stamped direct-chat (owner chat and Presence turns) — the
``interactive`` class — waits the same way but carries no queue rails and
ordinarily no owner deadline, so its episode is bounded by the raw configured
task idle timeout (``get_task_idle_timeout_sec``): the bound limits idle WAITING,
measured from each outage episode's entry (a flapping egress starts a new
episode); a granted redial runs to its own connect timeout and a dispatched
response is always accepted — the bound never cancels in-flight work. When an
explicit deadline window also exists, the shorter window binds. When the binding
window runs out, ``_handle_provider_unavailable`` takes a deterministic no-resend
terminal keyed on the episode's ``wait_cause`` (no forced-final provider call);
the durable ``ended`` detail names the rail that expired — the bound's own
``interactive_wait_window_exhausted``, or the deadline's detail when the owner
window closed first. Interactive progress notes omit cancellation promises;
direct-turn Stop uses its existing typed control and wakes the same sleep.
An eligible unknown outcome (``new_generation_after_unknown``; its charge is disclosed)
follows the same order on every turn, including inline Presence: an acting primary's
upstream-observed continuation once, then the configured routes, then that continuation
again inside the same wait bounds; another acting route walks first, primary first.
Recovery is an owner note for every episode; an
error-kind change is a note for interactive turns only, because such a turn
has no progress row to show the closure — a managed task keeps the durable
row and its ordinary progress; exhaustion is a note for an interactive turn,
while a managed task's exhaustion is its terminal result. Every episode note is
the host speaking about the turn: it passes ``incident=None`` and keeps the
default voice, so an ``emit_progress`` callable handed to ``run_llm_loop`` must
accept the emitter's keyword facts (``incident``, ``narration``, ``reasoning``).

Terminal/fallback text and salvage readers share this owner (extracted from byte-capped ``loop.py``).
"""

from __future__ import annotations

import logging
import pathlib
import queue
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from ouroboros.config import (
    NETWORK_WAIT_BACKOFF_START_SEC,
    NETWORK_WAIT_NOTE_INTERVAL_SEC,
    get_finalization_grace_sec,
    get_task_idle_timeout_sec,
)
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD, RESTORED_UNKNOWN_ROUND_KEY, _TRANSIENT_BACKOFF_CAP_SEC
from ouroboros.llm_claudexor import (
    CODEX_CONTENT_POLICY_DENIED, CODEX_CONTENT_POLICY_WORDS, DIAGNOSTIC_VENDOR_TYPES, codex_content_policy_denial, daemon_not_delivered,
)
from ouroboros.llm_stream import STREAM_403_WORDS, ProviderStreamError
from ouroboros.primary_route_observation import recorded_stream_403
from ouroboros import loop_routes  # its round's route rules: ``denial_terminal``, ``refusal_intro``
from ouroboros.llm_probe import upstream_transport_reachable
from ouroboros.model_concurrency import capacity_refusal
from ouroboros.physical_attempt_context import LinkedRowsWithheld
from ouroboros.model_slots import local_lane_label
from ouroboros.owner_mailbox import OwnerMailboxPeek
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

# Reserve for the final free redial near the owner deadline (Q14): round-top
# overhead (message drain, checkpoints, transcript seal, token measurement)
# routinely eats about a second on long transcripts, and a granted redial that
# the admission gate then refuses is a wasted grant.
_FINAL_REDIAL_MARGIN_SEC = 3.0


@dataclass
class TransportWaitEpisode:
    """One outage or chosen wait for a temporary primary refusal.

    The latched cause survives later fallback/admission errors overwriting usage;
    exhaustion stays deterministic, without forced-final resend. Direct-chat turns
    are ``interactive``; their local ``wait_bound_sec`` replaces absent queue rails.
    """

    wait_cause: str = "transport_unavailable"
    started_monotonic: float = 0.0
    started_at: float = field(default_factory=time.time)
    interactive: bool = False
    wait_bound_sec: Optional[float] = None
    redials: int = 0
    wait_iterations: int = 0
    last_note_monotonic: float = 0.0
    final_redial_done: bool = False
    outcome_custody: Dict[str, Any] = field(default_factory=dict)
    continuation_granted: bool = False
    engine_unanswered: bool = False  # its latest failure: the own Claudexor daemon, before create (``engine_unanswered``)
    consent_unconfirmed: bool = False  # its latest failure: its server engine not confirmed (``consent_unconfirmed``)
    vendor_retry_after_until: Optional[float] = None  # monotonic target from vendor Retry-After: zero early redials
    vendor_paced: bool = False  # True when entered for vendor Retry-After rather than owner-selected primary="wait"
    # A context-only place arrival shortens no backoff: it reaches the next round's drain at the scheduled redial.
    mailbox_peek: OwnerMailboxPeek = field(default_factory=lambda: OwnerMailboxPeek(waking_only=True), repr=False)

    def note_unsent(self, usage: Any) -> None:
        """Word the next notes by the latest failure: ``None`` for one that was sent or refused by the provider."""
        self.engine_unanswered, self.consent_unconfirmed = engine_unanswered(usage), consent_unconfirmed(usage)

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
    row (deadline or interactive bound); absent when no window bounds the wait.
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
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    from ouroboros.llm import LLMClient
    previous = dict(accumulated_usage.get("_pending_transport_outcome") or episode.outcome_custody)
    if previous.get("retain_partial_reply"):
        return False
    remaining = dispatch_window_remaining_sec(deadline_ts=task_deadline_epoch(tools), reserve_sec=get_finalization_grace_sec())
    if remaining is not None and remaining <= 0:
        return False
    # Metadata carries no cognitive in-flight lease and may stand in front of the configured routes:
    # the ordinary connection allowance on every route, never the LLM read window.
    timeout = float(LLMClient._no_proxy_timeout().connect)
    if remaining is not None:
        timeout = min(timeout, remaining)
    from ouroboros.model_slots import task_model_binding
    from ouroboros.model_wait import current_model_wait
    ctx, waiter = tools._ctx, current_model_wait()
    if use_local is None:
        use_local = bool(getattr(ctx, "active_use_local", False))
    if transport_repeat_stop_requested(ctx) or (waiter is not None and waiter.control_reason()):
        return False
    role, account = task_model_binding({"model_role": getattr(ctx, "model_role", ""),
        "task_metadata": getattr(ctx, "task_metadata", {})},
        context_fit_plan=getattr(ctx, "context_fit_plan", None), overrides=waiter.overrides if waiter else None)
    observed = upstream_transport_reachable(llm, model, use_local=use_local, timeout=timeout, model_role=role,
        account_override=account, observed_after=episode.started_at,
        expected_route=(episode.outcome_custody.get("route")
                        if episode.outcome_custody.get("model", model) == model
                        and episode.outcome_custody.get("model_role", role) in ("", role) else None))
    remaining = dispatch_window_remaining_sec(deadline_ts=task_deadline_epoch(tools), reserve_sec=get_finalization_grace_sec())
    if not observed:  # the row that says why this round went on to its configured routes or kept waiting
        emit_network_wait_event(drive_logs, task_id=task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                redials=episode.redials, model=model, detail="upstream_not_observed")
    if (not observed or remaining == 0.0 or transport_repeat_stop_requested(ctx)
            or (waiter is not None and waiter.control_reason())):
        return False
    # The latest outstanding unknown is the attempt this generation follows: since the episode opened on the
    # primary's lost answer, a configured route may have lost its own.
    append_unknown_recovery_input(messages, accumulated_usage, previous, connectivity=observed,
                                  lead="Upstream connectivity is available again.", continuation="new_physical_attempt")
    accumulated_usage.pop(RESTORED_UNKNOWN_ROUND_KEY, None)
    accumulated_usage.pop("_pending_transport_outcome", None)
    episode.continuation_granted = True
    emit_network_wait_event(drive_logs, task_id=task_id, phase="recovered",
        elapsed_sec=episode.waited_sec, redials=episode.redials, model=model,
        detail="new_attempt_after_unknown_outcome", outcome_custody=previous)
    payment = "the new built-in local attempt has no provider charge" if use_local else "another charge is possible"
    emit_progress("🌐 Connection restored — continuing from saved work in a new attempt. "
                  f"The prior result and unreported cost remain unknown; {payment}.", incident=None)
    return True


PRIMARY_REFUSAL_KINDS = frozenset({"provider_transient", "rate_limit"})


SLOT_WAITED_KEY = "_slot_waited_sec"  # a work's seconds in the install's own queue so far (its facts line states them)
CONSENT_WAIT_WORDS = ("🌐 Sending to this work's server engine is not confirmed where the work runs now, or its confirmation "
                      "cannot be read, so this request was not sent ($0). Confirm it with the model on this work's card or in "
                      "its room's Model sheet (the Main chat's, outside a room); the work keeps its model and retries by "
                      "itself within its existing limits.")


def slot_wait_note(emit_progress: Optional[Callable[[str], Any]], usage: Any = None) -> Callable[[float, bool], None]:
    """What a send waiting in the install's own queue gives its work (``model_concurrency.slot_wait_notes``): the
    words that nothing was sent or charged and the work keeps its model; and, when the send gets its slot, the
    seconds it stood in line, added to the work's own count for its next facts line."""
    def note(waited_sec: float, admitted: bool = False) -> None:
        if admitted:
            if isinstance(usage, dict):
                usage[SLOT_WAITED_KEY] = float(usage.get(SLOT_WAITED_KEY) or 0.0) + waited_sec
        elif emit_progress is not None:
            waited = f"{waited_sec / 60.0:.0f} min so far; " if waited_sec >= 60 else ""
            emit_progress("🌐 No local model slot is free under Requests at once per model — this request waits in "
                          f"line ({waited}nothing sent, $0) and keeps its model.")
    return note


def engine_unanswered(usage: Any) -> bool:
    """The acting route's latest attempt met the install's own Claudexor daemon unanswered before create
    (``llm_claudexor.daemon_not_delivered``; a failed walk's candidate row never stands in for it). Like a full local
    queue, it is no failure of the model: every Claudexor route shares that daemon, so the work waits on its model."""
    if not isinstance(usage, dict) or usage.get("_last_llm_error_kind") != "transport_unavailable":
        return False
    return daemon_not_delivered(usage.get("_acting_route_failure") or usage.get("_last_llm_failure"))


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
                and not inline_presence(ctx) and not getattr(ctx, "exact_model_route", False))


def fallback_chain_allowed(
    ctx: Any, last_error_kind: str, episode: Optional[TransportWaitEpisode],
    accumulated_usage: Optional[Dict[str, Any]] = None, *, primary_acting: bool = False,
) -> bool:
    """Whether this round may try configured alternatives for the current failure.

    Existing outage pacing bounds repeated attempts; no lifetime pass limit is added.
    One lost answer is evidence about an attempt, not its route: an acting primary's
    eligible unknown outcome with no wait open takes its own continuation first (the
    episode's entry step, then ``continue_unknown_transport``; owner decision 2026-11-11).
    A missed observation walks from the open episode. The new attempt is an ordinary one:
    its outcome takes that kind's recovery (lost again or undelivered walks at once; a cut
    reply keeps its ladder), as does another acting route's unknown outcome. A declared
    wait on the primary (``switch_model(primary="wait")``) keeps its refusals and
    outages on the primary's own wait instead of paid alternatives; after its content filter's stop or typed
    Codex denial nothing is there to wait for, so this run ends as interrupted (owner, 12.11). A context overflow
    reaches the configured routes only after the primary's own recovery ladder
    (``loop_model_call._recover_context_overflow``) left the round unanswered: the
    candidates inherit the compacted view (owner decision 7A, rung f). A send that found
    no slot in the install's own queue (``model_concurrency``) never opens them: the model
    did not fail, and a move would write the work's whole start on another route (owner, 13.11). Nor does the
    acting route's own Claudexor daemon left unanswered once its same-route repeats are spent (``engine_unanswered``;
    owner wait-first, 13.11): the round's episode waits; a candidate's daemon failure mid-walk stops no walk.
    """
    from ouroboros.failure_classification import PRIMARY_ACCESS_WAIT_REASONS

    usage = accumulated_usage or {}
    if bool(getattr(ctx, "exact_model_route", False)):
        return False
    if isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict):
        # The restored round still holds unresolved work: no paid candidate may dial over it.
        return False
    if last_error_kind == CODEX_CONTENT_POLICY_DENIED and loop_routes.denial_terminal(ctx):
        return False  # a place's work keeps its denial terminal; the owner's work walks on (owner, 15.12)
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
) -> Optional[TransportWaitEpisode]:
    """Reconcile the episode latch with one dispatch outcome.

    A declared primary wait also admits temporary provider refusals after ordinary retries,
    without treating a ready account catalog as proof of generation recovery.
    Enters a new episode on a fresh ``transport_unavailable`` failure, or an
    eligible unknown outcome (``new_generation_after_unknown``), that the
    configured routes did not answer or that opened none (a full local queue, the
    own daemon unanswered: ``fallback_chain_allowed``), or ahead of them for an acting primary's first
    lost answer (durable ``entered`` event; the first owner note fires immediately). An interactive
    turn's episode gets the idle-timeout bound at entry, because the bound is
    measured from entry and the turn has no other rail. ``emit_progress``
    honors the ``incident=`` keyword (``OuroborosAgent._emit_progress``). Recovery
    is a note for every episode; an error-kind change is a note for
    interactive turns only (a managed episode keeps its durable ``ended`` row
    and its ordinary progress), and exhaustion is separately noted only for
    interactive turns (``transport_wait_step``).
    With no active episode the round gate reconciles once, after the configured
    routes, with the round's own failure (the chain keeps it) — or with a
    candidate's pre-dispatch failure, so an outage first observed MID-chain (a
    candidate dying pre-dispatch while the primary failed generically) still
    latches an episode instead of a generic terminal. On a redial outcome: a
    response ends the episode as ``recovered`` (mandatory owner note), a
    NON-transport failure ends it as evidence the transport is passable again,
    while ``transport_unavailable`` and a pre-dispatch deadline refusal keep the
    latch for the wait/terminal step. A configured route's answer (``by_configured_route``)
    ends it as ``configured_route_answered``, no recovery note: the walk says who answered.
    A granted continuation that fails again — unknown after dispatch, or
    released before it — returns to the SAME episode (work-order §B9 "repeated
    unknown creates no burst"), and so does a free redial that crosses dispatch
    and dies unknown: the latch keeps its elapsed clock, growing backoff and
    redial count (one per wait iteration), switches its cause to the latest
    failure, and for an unknown outcome refreshes the custody and re-arms the
    probe's freshness bound at that failure. A granted continuation whose round
    made no new attempt (a failed probe, a call that yielded to control) keeps
    its grant untouched. An answer or any other failure class ends the latch
    exactly as before. ``engine_unanswered`` and ``consent_unconfirmed`` follow each redial's own failure
    (a deadline refusal tries nothing and keeps them); the consent words are said whenever it begins.
    """
    from ouroboros.failure_classification import format_wait_duration, vendor_retry_after_wait
    usage_dict = getattr(ctx, "_accumulated_usage", None)
    if not msg_present and error_kind == HOST_DISPATCH_WITHHELD:
        if episode is not None:
            if episode.outcome_custody and isinstance(usage_dict, dict) and not usage_dict.get("_pending_transport_outcome"):
                usage_dict["_pending_transport_outcome"] = dict(episode.outcome_custody)
            end_episode_budget(episode, drive_logs, task_id, model, detail=HOST_DISPATCH_WITHHELD)
        return None  # refusing before create neither tests connectivity nor grants an alternative
    pending = dict((usage_dict or {}).get("_pending_transport_outcome") or {})
    unknown_again = error_kind == "provider_outcome_unknown" and new_generation_after_unknown(ctx)
    acting_fail = usage_dict.get("_acting_route_failure") if isinstance(usage_dict, dict) else None
    acting_kind = (str(acting_fail.get("failure_code") or error_kind)
                   if isinstance(acting_fail, dict) and acting_fail.get("model") == model else error_kind)
    vendor_wait = None if (msg_present or unknown_again or pending) else vendor_retry_after_wait(ctx, acting_kind, usage_dict, active_model=model)
    declared_refused = not msg_present and not unknown_again and not pending and primary_refusal_wait(ctx, acting_kind)
    refused = declared_refused or (not msg_present and vendor_wait is not None)
    effective_cause = "provider_transient" if vendor_wait is not None else acting_kind if declared_refused else error_kind
    if refused and episode is not None:
        episode.wait_cause, episode.continuation_granted = effective_cause, False
        episode.vendor_retry_after_until = (time.monotonic() + vendor_wait) if vendor_wait is not None else None
        episode.vendor_paced = vendor_wait is not None and not declared_refused
        if isinstance(usage_dict, dict): usage_dict["_transport_wait_vendor_paced"] = episode.vendor_paced
        episode.note_unsent(None)
        return episode
    if (episode is not None and not episode.continuation_granted and not msg_present and pending and not unknown_again
            and error_kind == episode.wait_cause == "provider_outcome_unknown"):
        episode = None  # as the granted case below: an operation that may still finish is only rejoined
    if episode is not None and episode.continuation_granted:
        if (msg_present or error_kind not in ("provider_outcome_unknown", "transport_unavailable")
                or (error_kind == "provider_outcome_unknown" and pending and not unknown_again)):
            # This new physical outcome ends the episode (an answer), owns a fresh one, or is
            # an accepted operation that may still finish (only it is rejoined, never regenerated).
            episode = None
        elif error_kind == "provider_outcome_unknown" and not pending:
            return episode  # No new attempt exists yet (a failed probe, a yielded call): the grant stands.
        else:
            # §B9: the granted attempt failed again — unknown after dispatch
            # (fresh custody) or released before it ($0) — and the SAME wait
            # owner keeps its elapsed clock and growing backoff (4->8->16->32->
            # 60s) instead of restarting at 4s with a zero counter; the wait
            # iteration that granted the attempt already counted its redial. An
            # unknown repeat re-arms the probe's freshness bound at THIS failure
            # (started_at is read only as observed_after), so a catalog
            # observation taken before the latest unknown outcome cannot prove
            # recovery from it. A released repeat keeps the old custody (already
            # disclosed in the transcript) and resumes free redials.
            episode.continuation_granted = False
            episode.wait_cause = error_kind
            episode.note_unsent(getattr(ctx, "_accumulated_usage", None))
            if error_kind == "provider_outcome_unknown":
                episode.started_at = time.time()
                episode.outcome_custody = pending
            emit_network_wait_event(
                drive_logs, task_id=task_id, phase="continued",
                elapsed_sec=time.monotonic() - episode.started_monotonic, redials=episode.redials, model=model,
                detail=("continuation_outcome_unknown" if error_kind == "provider_outcome_unknown"
                        else "continuation_transport_unavailable"),
                outcome_custody=episode.outcome_custody,
            )
            if error_kind == "transport_unavailable":  # the grant note said "continuing"; the owner must hear otherwise
                emit_progress(CONSENT_WAIT_WORDS if episode.consent_unconfirmed else
                              "🌐 The new attempt could not reach the provider — waiting and redialing "
                              "automatically (that attempt was $0).", incident=None)
            return episode
    if (episode is not None and not msg_present
            and episode.wait_cause != "provider_outcome_unknown" and unknown_again):
        # A formerly free redial crossed dispatch and died unknown: the same
        # episode now needs upstream proof before its next attempt; the clock,
        # backoff and redial count carry over instead of a fresh 4s episode.
        # That attempt was sent: no "not sent" or silent-engine words remain.
        episode.wait_cause = "provider_outcome_unknown"
        episode.note_unsent(None)
        episode.started_at = time.time()
        if pending:
            episode.outcome_custody = pending
        emit_network_wait_event(
            drive_logs, task_id=task_id, phase="continued",
            elapsed_sec=time.monotonic() - episode.started_monotonic, redials=episode.redials, model=model,
            detail="redial_outcome_unknown", outcome_custody=episode.outcome_custody,
        )
        emit_progress(  # the "$0 redials" framing of the entry note no longer holds
            "🌐 Provider connection was lost after dispatch. The outcome and any unreported cost remain unknown. "
            "Waiting for connectivity, then continuing from saved work with a new attempt; another charge is possible.",
            incident=None,
        )
        return episode
    if episode is None:
        unknown = unknown_again
        if msg_present or (error_kind != "transport_unavailable" and not unknown and not refused):
            return None
        from ouroboros.task_carrier import conversation_origin
        interactive = conversation_origin(ctx)  # the owner's foreground turn, carried or inline
        episode = TransportWaitEpisode(
            wait_cause=effective_cause,
            outcome_custody=dict((usage_dict or {}).get("_pending_transport_outcome") or {}),
            started_monotonic=time.monotonic(), interactive=interactive,
            wait_bound_sec=float(get_task_idle_timeout_sec()) if interactive else None,
            engine_unanswered=engine_unanswered(usage_dict), consent_unconfirmed=consent_unconfirmed(usage_dict),
            vendor_retry_after_until=(time.monotonic() + vendor_wait) if vendor_wait is not None else None,
            vendor_paced=vendor_wait is not None and not declared_refused,
        )
        if isinstance(usage_dict, dict): usage_dict["_transport_wait_vendor_paced"] = episode.vendor_paced
        emit_network_wait_event(
            drive_logs, task_id=task_id, phase="entered",
            elapsed_sec=0.0, redials=0, model=model, detail=effective_cause if refused else "",
        )
        episode.last_note_monotonic = time.monotonic()
        emit_progress(
            (f"🌐 The provider asked to wait ~{format_wait_duration(vendor_wait)} before retrying — "
             "pacing to vendor Retry-After with no early redials; prior attempt costs remain recorded."
             if vendor_wait is not None else
             "🌐 The primary provider temporarily refused the request. Waiting as chosen, then continuing "
             "on the same primary with paced requests; prior attempt costs remain recorded." if refused else
             "🌐 Provider connection was lost after dispatch. The outcome and any unreported cost remain unknown. "
             "Waiting for connectivity, then continuing from saved work with a new attempt; another charge is possible."
             if unknown else "🌐 No local model slot was free, so this request was not sent — waiting under Requests "
             "at once per model and trying again automatically ($0)." if capacity_refusal(getattr(ctx, "_accumulated_usage", None)) else
             "🌐 The local Claudexor engine is not answering, so this request was not sent ($0 for it). The work keeps "
             "its model, tries no other route and retries automatically within its existing limits." if episode.engine_unanswered else
             CONSENT_WAIT_WORDS if episode.consent_unconfirmed else
             "🌐 The request did not reach the provider — waiting and redialing automatically (failed attempts are $0).")
            + ("" if interactive else " Stop cancels."),
            incident=None,
        )
        return episode
    elapsed = time.monotonic() - episode.started_monotonic
    if msg_present and by_configured_route:  # the waited route proved nothing
        end_episode_budget(episode, drive_logs, task_id, model, detail="configured_route_answered")
        return None
    if msg_present:
        emit_network_wait_event(
            drive_logs, task_id=task_id, phase="recovered", elapsed_sec=elapsed,
            redials=episode.redials, model=model,
        )
        emit_progress(
            (f"🌐 Primary provider answered after {elapsed / 60.0:.1f} min — resuming."
             if episode.wait_cause in PRIMARY_REFUSAL_KINDS else
             f"🌐 Model response received after {elapsed / 60.0:.1f} min — resuming."
             if episode.engine_unanswered or episode.consent_unconfirmed else
             f"🌐 Provider connection restored after {elapsed / 60.0:.1f} min — resuming."),
            incident=None,
        )
        return None
    if (
        error_kind not in ("transport_unavailable", "deadline_exhausted")
        and not (error_kind == "provider_outcome_unknown" and episode.wait_cause == "provider_outcome_unknown")
    ):
        end_episode_budget(episode, drive_logs, task_id, model, detail="vendor_retry_after_failed" if episode.vendor_paced
                           else f"error_kind_changed:{error_kind}")  # its one durable ``ended`` row
        if episode.interactive:  # a managed task keeps its durable row and ordinary progress
            emit_progress(
                (f"🌐 Retry after vendor Retry-After wait ({elapsed / 60.0:.1f} min) failed as {error_kind}; "
                 "ordinary failure policy resumes." if episode.vendor_paced else
                 f"🌐 Provider connection restored after {elapsed / 60.0:.1f} min — the redial "
                 f"got past the connect phase and failed as {error_kind}; ordinary failure policy resumes."),
                incident=None,
            )
        return None
    if error_kind == "transport_unavailable":  # the latest redial's own failure words the next notes
        was = episode.consent_unconfirmed
        episode.note_unsent(getattr(ctx, "_accumulated_usage", None))
        if episode.consent_unconfirmed and not was:  # an outage turned into it: said now, as at an entry
            episode.last_note_monotonic = time.monotonic()
            emit_progress(CONSENT_WAIT_WORDS, incident=None)
    return episode


def interruptible_wait_sleep(seconds: float, wake_check: Callable[[], bool]) -> bool:
    """Sleep up to ``seconds`` in <=1s slices.

    Returns True the moment ``wake_check`` reports a pending owner signal — the
    caller re-enters the round top, whose ordinary drain delivers the message or
    control (finalize_now/hurry/dialogue) — and False after the full sleep.
    """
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


def _episode_remaining_window(deadline_ts: Optional[float], episode: TransportWaitEpisode) -> tuple[Optional[float], bool]:
    el = time.monotonic() - episode.started_monotonic
    ds = None if deadline_ts is None else deadline_ts - max(0.0, float(get_finalization_grace_sec())) - time.time()
    bs = None if episode.wait_bound_sec is None else episode.wait_bound_sec - el
    bb = bs is not None and (ds is None or bs < ds)
    rem = bs if bb else ds
    return (max(0.0, rem) if rem is not None else None), bb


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
) -> bool:
    """One wait iteration of an active episode.

    Returns True to redial (the caller re-enters the round top WITHOUT consuming
    a round) and False to terminalize via the no-resend branch. The wait window
    is the None-aware minimum of the owner deadline minus the existing
    dispatch-admission reserve (so a granted redial actually dials) and, for an
    interactive turn, its ``wait_bound_sec`` measured from episode entry; the
    ``ended`` detail names the rail that expired. The acceptance-review
    percentage reserve is deliberately NOT a wait ceiling (Q18), and the
    supervisor's optional task lifetime stays an external rail, not duplicated here.
    """
    deadline_ts = task_deadline_epoch(tools)
    remaining, bound_binds = _episode_remaining_window(deadline_ts, episode)
    capacity = capacity_refusal(getattr(getattr(tools, "_ctx", None), "_accumulated_usage", None))
    # The latest request was not sent: no slot, no own daemon, or no confirmation to send to its server engine.
    unsent = capacity or episode.engine_unanswered or episode.consent_unconfirmed
    waiting_for = ("a free local model slot" if capacity else "the local Claudexor engine" if episode.engine_unanswered
                   else "a confirmation to send to its server engine" if episode.consent_unconfirmed
                   else "the provider Retry-After window" if episode.vendor_paced
                   else "the primary provider" if episode.wait_cause in PRIMARY_REFUSAL_KINDS else "a provider connection")

    def _ended(detail: str) -> bool:
        end_episode_budget(episode, drive_logs, task_id, model, detail=detail)
        if episode.interactive:
            emit_progress(f"🌐 Stopped waiting for {waiting_for} after {(time.monotonic() - episode.started_monotonic) / 60.0:.1f} min — " + (
                "its last request was not sent, and this turn ends without an answer." if unsent
                else "this turn ends as an outage."), incident=None)
        return False

    if error_kind == "deadline_exhausted":
        # The redial was refused before dispatch: the owner window is spent. One
        # attribution rule everywhere — a bound that expired earlier keeps its
        # own detail; the refusal stays visible in the llm_not_dispatched row.
        return _ended(
            "interactive_wait_window_exhausted" if bound_binds else "deadline_refused_dispatch"
        )
    if episode.final_redial_done:
        return _ended(
            "interactive_wait_window_exhausted" if bound_binds else "deadline_after_final_redial"
        )
    if remaining is not None and remaining <= 0:
        return _ended("interactive_wait_window_exhausted" if bound_binds else "deadline_exhausted")
    note_interval = max(1.0, min(float(NETWORK_WAIT_NOTE_INTERVAL_SEC), get_task_idle_timeout_sec() / 2.0))
    wake_fn = lambda: _owner_signal_pending(
        incoming_messages, drive_root, task_id, owner_msg_seen,
        getattr(getattr(tools, "_ctx", None), "task_attempt", None) or 1, episode.mailbox_peek)
    def _emit_wait_slice(sec: float, rem: Optional[float]) -> None:
        now_el = time.monotonic() - episode.started_monotonic
        if time.monotonic() - episode.last_note_monotonic >= note_interval:
            episode.last_note_monotonic = time.monotonic()
            emit_progress(f"🌐 Still waiting for {waiting_for} — {now_el / 60.0:.0f} min elapsed, {episode.redials} " + (
                "retries; the latest request was not sent" if unsent else "redials")
                + ("; the work keeps its model" if episode.engine_unanswered or episode.consent_unconfirmed else "")
                + "; will resume automatically.", incident=None)
        emit_network_wait_event(drive_logs, task_id=task_id, phase="waiting", elapsed_sec=now_el,
                                redials=episode.redials, model=model, next_sleep_sec=sec, window_remaining_sec=rem)
    if episode.vendor_retry_after_until is not None:
        from ouroboros.failure_classification import wait_until_vendor_retry_after
        res = wait_until_vendor_retry_after(
            episode, note_interval=note_interval,
            remaining_fn=lambda: _episode_remaining_window(deadline_ts, episode),
            sleep_fn=lambda s: interruptible_wait_sleep(s, wake_fn), on_slice=_emit_wait_slice, on_end=_ended,
            stop_check=lambda: transport_repeat_stop_requested(getattr(tools, "_ctx", None)))
        if res is not None:
            return res
    backoff = min(NETWORK_WAIT_BACKOFF_START_SEC * (2.0 ** min(episode.wait_iterations, 4)), _TRANSIENT_BACKOFF_CAP_SEC)
    sleep_sec = min(backoff, note_interval)
    if remaining is not None and remaining < sleep_sec + _FINAL_REDIAL_MARGIN_SEC:
        sleep_sec = max(0.0, remaining - _FINAL_REDIAL_MARGIN_SEC)
        episode.final_redial_done = True
    _emit_wait_slice(sleep_sec, remaining)
    episode.wait_iterations += 1
    interruptible_wait_sleep(sleep_sec, wake_fn)
    episode.redials += 1
    return True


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
        interactive=episode.interactive,
        control_reason=control_reason,
    )


def end_episode_budget(
    episode: TransportWaitEpisode, drive_logs: pathlib.Path, task_id: str, model: str,
    *, detail: str = "budget_exhausted",
) -> None:
    """Close an active episode when an admission rail fires mid-wait.

    A free redial spends $0 itself, but a concurrent consumer (a child, another
    root) can exhaust the shared budget between redials, or the billing authority
    can stop reading; that rail then owns the exit and the episode must not be
    left without its durable ``ended`` row, which names the rail. One row an episode.
    """
    if getattr(episode, "ended_detail", ""):
        return
    episode.ended_detail = detail
    emit_network_wait_event(
        drive_logs, task_id=task_id, phase="ended",
        elapsed_sec=time.monotonic() - episode.started_monotonic,
        redials=episode.redials, model=model, detail=detail,
    )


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


def _unknown_wait_note(unknown: bool, waited_sec: float, interactive: bool) -> str:
    """The REAL wait this unknown terminal spent, on the rails that never said it.

    The transport-wait branch below states its own wait in the sentence. The
    no-call rails (``provider_no_call_source`` -> ``provider_outcome_unknown_no_resend``)
    reach the generic terminal instead, which named neither the wait nor the
    fence, so an owner whose turn had waited minutes read a bare "no usable
    response". Zero stays silent rather than claiming a wait that never ran.
    """
    if not unknown or waited_sec <= 0:
        return ""
    subject = "This turn" if interactive else "The task"
    return f" {subject} spent {waited_sec / 60.0:.1f} min in the provider wait; that wait did not confirm the attempt's outcome."


def provider_terminal_fallback_text(accumulated_usage: Dict[str, Any], *, round_idx: Any = None, **facts: Any) -> str:
    from ouroboros.primary_route_observation import round_display_failure, round_failure_words

    failure = round_display_failure(accumulated_usage, round_idx)
    frame = stream_403_display_kind(failure)
    unknown = display_outcome_unknown(accumulated_usage, failure)
    if not facts.get("control_reason") and not unknown and frame:
        return "⚠️ " + reported_failure_words(frame)
    text = _provider_terminal_text(accumulated_usage, failure=failure, unknown=unknown, round_idx=round_idx, **facts)
    if unknown:
        if frame == "unattributed_403" and not facts.get("control_reason"):
            text += " " + reported_failure_words(frame)
        return text
    return text + round_failure_words(accumulated_usage, round_idx)


def display_outcome_unknown(usage: dict, failure: dict) -> bool:
    from ouroboros.transport_custody import round_provider_outcome_unknown

    return round_provider_outcome_unknown(usage) or failure.get("failure_code") == "provider_outcome_unknown"


def _provider_terminal_text(
    accumulated_usage: Dict[str, Any],
    *, failure: dict, unknown: bool,
    is_context_overflow: bool,
    is_transport_wait: bool,
    waited_sec: float,
    interactive: bool = False,
    is_deadline_exhausted: bool,
    control_reason: str = "", wait_cause: str = "", round_idx: Any = None,
) -> str:
    """Render the caller's resolved verdict and the selected attempt's evidence.

    The caller decides precedence and passes at most one of the size and transport flags. A zero wait spent
    no wait iteration; ``interactive`` names this turn, not a managed task. Never say INTERRUPTED: the
    supervisor uses it for pre-requeue, not a terminal. ``round_idx`` scopes the size facts and their quote.
    """
    from ouroboros.context_view_facts import FALLBACK_PRESEND_SIZE_KEY, refusal_frame_facts, request_window_fact
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.transport_custody import legacy_transport_round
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
        problem = "The model request did not start generation. " + _PRESEND_WORDS.get(failure.get("failure_code"), default)
        reset = failure.get("reset_at")
        when = f" The engine reported a reset time of {reset}." if parse_deadline_ts(reset) else ""
        return ("⚠️ " + (failure.get("presend_guidance") or problem) + when
                + " Any files written so far are preserved in the workspace. " + _DIAGNOSTIC_POINTER
                + request_window_fact(accumulated_usage, round_idx=round_idx))
    if is_transport_wait:
        if unknown:
            # A wait duration does not prove a redial, nor a numeric price bound.
            return (
                ("⚠️ The saved round has no confirmed provider outcome." if saved_unknown_round
                 else "⚠️ The dispatched attempt has no confirmed provider outcome.")
                + f"{_unknown_wait_note(True, waited_sec, interactive)}"
                " Inspect the preserved facts before starting another run."
                f"{provider_recovery_hint(accumulated_usage, kind='provider_outcome_unknown')}{UNKNOWN_ATTEMPT_COST_NOTE}"
                + request_window_fact(accumulated_usage, round_idx=round_idx, earlier_only=True)
            )
        # A released attempt proves only that the request never reached the provider: a broken
        # connect, an incomplete upload or an engine refusal before dispatch, never a provider reply.
        stamp = accumulated_usage.get("_last_llm_provider_code") if unscoped else failure.get("provider_code")
        code = "403" if recorded_stream_403(failure) else stamp
        subject = "this turn" if interactive else "the task"
        kept = "" if interactive else " Any files written so far are preserved in the workspace."
        waited = f" after {waited_sec / 60.0:.1f} min of waiting" if waited_sec > 0 else ""
        if capacity_refusal(accumulated_usage):  # the install's own limit stayed full, not a provider outage
            text = ("⚠️ Local model capacity stayed unavailable: no slot under Requests at once per model freed for "
                    f"the last request, so it was not sent, and {subject} ended{waited} without completing.")
        elif engine_unanswered(accumulated_usage):  # the own daemon stayed silent before create: the model did not fail
            # The last request's facts only: an earlier round may have walked, or adopted another route, before.
            text = ("⚠️ The local Claudexor engine did not answer: the last request was not sent ($0 for it), and "
                    f"{subject} ended{waited} without completing.")
        elif consent_unconfirmed(accumulated_usage):  # its server engine unconfirmed, or unreadable, where it runs now
            text = ("⚠️ Sending to this work's server engine was not confirmed where the work runs now, or could not be "
                    f"checked: the last request was not sent ($0 for it), and {subject} ended{waited} without completing.")
        elif waited_sec > 0:
            text = (f"⚠️ The request did not reach the provider; {subject} waited and redialed for {waited_sec / 60.0:.1f} "
                    f"min{'' if interactive else ' until its own limits ran out'} and ended as an outage, not completed.")
        else:
            text = ("⚠️ The request did not reach the provider, and " + ("no wait window was left" if interactive else
                    "the owner deadline left no time to wait") + f"; {subject} ended as an outage, not completed.")
        return (text + kept + (f" Last reported code: {code}." if code else "")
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
            problem = _SERVER_PROBLEM_WORDS.get(refusal, "returned a server error")
            words = reported_failure_words(reported_failure_cause(failure))
            diagnosis = words or f"The model provider {problem}."
            detail = provider_failure_hint(accumulated_usage, failure=failure).strip().removeprefix(words).strip() if words else ""
            if not words and failure.get("tool_exchange_refused"):  # the ended call's own record (``call_llm_with_retry``)
                from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS  # after the server's quote
                detail = (provider_failure_hint(accumulated_usage, failure=failure) + TOOL_EXCHANGE_WORDS).strip()
            detail = "\n" + detail if detail else ""
            skipped = ""
            if displaced and displaced.get("trailing_skip", True):
                last = (displaced.get("skipped") or [{"size": True}])[-1]
                why = " because the request did not fit its context window" if last.get("size") else ""
                skipped = f" The last alternative was not sent{why}."
            pending = ""
            if failure.get("reported_stream_timeout"):
                nouns = "outcome" if failure.get("attempt_custody_state") == "settled" else "outcome and cost"
                verb = "is" if nouns == "outcome" else "are"
                pending = f" The request's {nouns} {verb} unconfirmed."
            return (f"⚠️ {diagnosis}{pending}{skipped} Any files written so far are preserved."
                    + request_window_fact(accumulated_usage, round_idx=round_idx) + held + detail + "\n" + _DIAGNOSTIC_POINTER)
        if failure and displaced:
            kind = "rate_limit" if failure.get("status_code") == 429 else failure.get("failure_code") or "provider_error"
            diagnosis = (provider_failure_hint(accumulated_usage, failure=failure).strip() if reported_failure_cause(failure)
                         else f"A model request ended with {_failure_words(kind)}.")
            if failure.get("provider_code") == "tool_exchange_refused":  # a 4xx: the deciding record's own, as above
                from ouroboros.local_role_order import TOOL_EXCHANGE_WORDS  # after the server's quote
                diagnosis += (provider_failure_hint(accumulated_usage, failure=failure) + TOOL_EXCHANGE_WORDS).rstrip()
            return (f"⚠️ {diagnosis} Any files written so far are preserved."
                    + request_window_fact(accumulated_usage, round_idx=round_idx) + held)
    custody = failure.get("attempt_custody_state")
    if not custody and unscoped:
        custody = accumulated_usage.get("_last_llm_attempt_custody")
    released = custody == "released" and not unknown
    recovery = (provider_recovery_hint(accumulated_usage, kind="provider_outcome_unknown") if unknown else
                provider_recovery_hint(accumulated_usage, kind=failure.get("failure_code"))
                if (failure or unscoped) and not reported_failure_cause(failure) else "")
    hint = "" if unknown else provider_failure_hint(accumulated_usage, failure=None if unscoped else failure)
    return (
        ("⚠️ The model request did not start generation." if released else
         "⚠️ The model request ended without a usable response." if (not failure and not unscoped) or unknown else
         loop_routes.refusal_intro(failure))
        + f"{_unknown_wait_note(unknown, waited_sec, interactive)}"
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
    ``owner_provider_fields`` speak. ``_provider_quote`` bounds the owner's quote. A numeric 403 stream frame (#4284)
    stamps no words: its text and fields may carry the refused request, and only its display kind speaks.
    """
    from ouroboros._usage_response import provider_answer

    if isinstance(failure, ProviderStreamError) and failure.numeric_stream_403:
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


_SERVER_PROBLEM_WORDS = {"server_is_overloaded": "reported overload", "server_timeout": "reported a server timeout"}


def ended_provider_failure(failure: dict) -> bool:
    """Terminal wire evidence is independent of the attempt's accounting state; a received 408/504 is such an end,
    a local timeout is not."""
    state = failure.get("attempt_custody_state")
    return (state in {"settled", "unresolved", "dispatched"}
            and failure.get("attempt_end_known", state == "settled") is True and not failure.get("explicit_timeout"))


def received_terminal_failure(failure: dict) -> bool:
    """The wire gave a cause, even if its timeout frame does not prove the request ended."""
    return ended_provider_failure(failure) or failure.get("reported_stream_timeout") is True


def restorable_provider_failure(failure: dict) -> bool:
    """The existing recovery rail restores raised refusals; returned bodies add diagnosis, not recovery rights."""
    return not failure.get("reply_returned") and ended_provider_failure(failure)


def _unsent_call(row):
    return (row.get("attempt_custody_state") == "released" or row.get("size_refused_before_dispatch")
            or row.get("provider_not_dispatched"))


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
        if fresh and _unsent_call(failure):
            guidance = failure.get("presend_guidance")
            words = guidance or f"The route ended with {_failure_words(failure.get('failure_code'))} before dispatch. {_DIAGNOSTIC_POINTER}"
            restore = keep_request_refusal and failure.get("provider_not_dispatched") is True
            return restore, {"words": words}, {}
    if fresh and (locally_sized or _unsent_call(failure)):
        return False, None, next((row for row in reversed(trial) if not _unsent_call(row)), {})
    return False, None, failure if fresh else {}


def server_refusal_cause(failure: dict) -> str:
    """The server's own refusal, or its typed timeout frame without a known end."""
    from ouroboros.failure_classification import OVERLOAD_WIRE_CODES
    from ouroboros.loop_llm_call import RECEIVED_SERVER_CODES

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
    if reported_failure_cause(failure):
        return f"{route}." + provider_failure_hint(accumulated_usage, failure=failure)
    after = {"auth_error": "; sign-in is still needed there",
             "provider_outcome_unknown": "; the earlier attempt’s outcome and cost stay unknown"}.get(kind, "")
    cause = (f" after {_failure_words(kind)}{route}{after}" if kind and (own or entry)
             else f" after no usable answer{route}" if named else "; no cause of its own is known here")
    return f"{cause}.{_provider_quote(provider_stamp(accumulated_usage, failure)) if own else ''}"


def fallback_last_attempt_words(accumulated_usage: Dict[str, Any], model: str, *, fresh: bool = True) -> str:
    """The walk's end row after its last attempt's route: that attempt's own result alone. An outcome the host does not
    know stays that attempt's own, true whether its operation is still readable (fenced) or not: no ending and no
    earlier attempt (``fallback_reason_text`` keeps ``the earlier attempt`` for the next attempt's row)."""
    failure = accumulated_usage.get("_last_llm_failure") or {}
    if _failure_is_own(accumulated_usage, model, fresh) and failure.get("failure_code") == "provider_outcome_unknown":
        return f", has no known outcome; its outcome and cost stay unknown.{_provider_quote(provider_stamp(accumulated_usage, failure))}"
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
    rows = accumulated_usage.get("_model_substitutions")
    notified = accumulated_usage.setdefault("_model_substitution_notified", [])
    if emit_progress is None or not isinstance(rows, list):
        return
    for row in rows:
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
                    "Recovery used new task requests; their separate outcomes and any unknown costs remain recorded. "
                    "No additional summary request was sent.")
        return (
            " The dispatched request has no terminal provider outcome, so no "
            "retry or paid fallback was sent; either could duplicate live work."
        )
    if kind == "transport_unavailable":
        return (" The request did not reach the provider (typed pre-dispatch failure, $0 spent); "
                "the exact cause is in the durable llm_api_error event.")
    if (accumulated_usage.get("resource_refusal") or {}).get("reason") == "unavailable" or (
            accumulated_usage.get("_last_llm_resource_refusal") == "unavailable"):
        reset = str(accumulated_usage.get("_last_llm_reset_at") or "")
        return (" No configured account could serve this request; quota exhaustion was not established."
                + (f" The engine reported a reset time of {reset}; availability remains unconfirmed." if reset else ""))
    if reported_failure_cause(accumulated_usage.get("_last_llm_failure") or {}) in STREAM_403_WORDS:
        return ""
    if kind == "subscription_window_exhausted":
        reset_at = str(accumulated_usage.get("_last_llm_reset_at") or "").strip()
        when = f" It resets at {reset_at}." if reset_at else ""
        refusal = accumulated_usage.get("resource_refusal")
        if not refusal:
            return (
                " The subscription window for the delegated route is spent. This is "
                f"TRANSIENT, not a billing refusal — waiting cures it.{when} Nothing sleeps to that reset."
            )
        rotation, tried = refusal.get("account_rotation") or {}, ", ".join(refusal.get("fallbacks_tried") or [])
        # Only the engine's own pool verdict proves every account; any other stop claims nothing.
        accounts = (" The engine reports every compatible account blocked." if rotation.get("pool_exhausted") else
                    f" Account rotation stopped ({rotation.get('stop')}); other accounts are unproven."
                    if rotation else "")
        subject = ("No managed account can currently serve this model route (an engine-dated pool refusal, "
                   "not quota)" if refusal.get("reason") == "unavailable"
                   else "The subscription quota for this model route is spent")
        return (
            f" {subject}. This is "
            f"TRANSIENT, not a billing refusal — waiting cures it.{when}{accounts}"
            f"{f' Configured fallbacks tried without an answer: {tried}.' if tried else ''} Nothing "
            "more was sent, and nothing sleeps to that reset."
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
    if guidance := {
        "quota_exhausted": "The provider rejected the request for quota/billing reasons; retrying the same request will not help until the key/account limit changes.",
        "auth_error": "Authentication or authorization was refused; retrying the same request will not help until the configured key, account or provider access is fixed.",
        "request_too_large": "The provider rejected the request size/output-token shape; retrying the same request will not help without reducing context/output demand or changing model capacity.",
        "bad_request": "The request was rejected as invalid for this route; retrying it unchanged will not help until the transcript/tool payload or the route configuration is fixed.",
        "context_overflow": "The context overflowed the model window; retrying the same request will not help without reducing context or changing model capacity.",
        "model_substituted": "The route answered with a different model than the one requested, so the answer was not accepted. Another account may serve the requested model right away; the engine ranks this one lower for a while after this.",
    }.get(kind):
        failure = deciding_failure(accumulated_usage)
        if kind in ("quota_exhausted", "auth_error") and failure.get("model") and not failure.get("use_local"):
            from ouroboros.route_health import api_connection_recovery_hint
            return f" {guidance}{api_connection_recovery_hint(failure)}"
        return f" {guidance}"
    failure = deciding_failure(accumulated_usage)
    if failure.get("model") and not failure.get("use_local"):
        from ouroboros.route_health import api_connection_recovery_hint, is_connection_refusal_episode
        if is_connection_refusal_episode(status_code=failure.get("status_code"), error_kind=kind,
                                         code=str(failure.get("provider_code") or "")):
            if hint := api_connection_recovery_hint(failure):
                return hint
    detail = str(accumulated_usage.get("_last_llm_error") or "").lower()
    if "prefill" in detail or "conversation must end with a user message" in detail:
        return (
            " This looks like a client-side transcript-shape error, not a "
            "provider outage; retrying the same input will not help."
        )
    if "provider returned incomplete response" in detail or "finish_reason=null" in detail:
        return (
            " The provider returned incomplete responses repeatedly; this may "
            "be transient, but it can also indicate malformed client input."
        )
    return ""  # no claim of an automatic retry: nothing resumes a failed task by itself

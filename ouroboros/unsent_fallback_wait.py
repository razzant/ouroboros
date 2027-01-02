"""The wait of a turn whose model returned an error while the network kept a fallback from being asked.

Such a turn waits like any outage (``loop_transport``), but its laps repeat only the routes whose latest request provably
never left. The model itself is asked once more, after its free probe or a fallback that now received its request shows
the connection back: that request may be charged. The round's call rows are the evidence; the wait keeps only that one
request's state (``TransportWaitEpisode.model_retry``), which a Pause carries with the wait.
"""

from __future__ import annotations

import itertools
from typing import Any, Callable, Iterable

from ouroboros.transport_custody import _unsent_call, last_call_id, round_call_tail, round_lost_answers

CAUSE = "fallback_not_delivered"
MODEL_FAILURE_KEY = "_waited_model_failure"  # the call id of the model's own error, while this wait owns its round
ANSWERED_CARD_KEY = "_answered_card_after"  # the round's latest call when a card was answered: that walk's facts are history
# The model's request that a recovery sign allows: not owed yet (""), due now, or spent (it left, or may have).
DUE, SPENT = "due", "spent"
NOTE = "🌐 Reconnecting to a fallback. {retry}Retries may cost money. Stop cancels."
NOTE_MODEL = "The primary may retry once. "


def undelivered(row: dict) -> bool:
    """A remote request that provably never left because its connection failed: a refused or timed out connect, the
    engine's not-delivered receipt, or a silent server engine. The host's own refusals (a full queue, an unconfirmed
    recipient, no key), the own engine's silence and a changed engine descriptor prove no outage."""
    from ouroboros.llm_claudexor import daemon_not_delivered
    from ouroboros.provider_models import claudexor_engine

    code = row.get("provider_code")
    if row.get("failure_code") != "transport_unavailable" or row.get("use_local"):
        return False
    if daemon_not_delivered(row):
        return code != "daemon_descriptor_changed" and bool(claudexor_engine(row.get("model"), use_local=False))
    return row.get("attempt_custody_state") == "released" and (
        not row.get("provider_not_dispatched") or code == "transport_not_delivered")


def _latest(rows: Iterable[dict]) -> dict:
    """Each route's newest call among rows given newest first."""
    from ouroboros.failure_classification import attempt_retry_binding

    latest: dict = {}
    for row in rows:
        latest.setdefault(attempt_retry_binding(row)[:3], row)
    return latest


def _standing(usage: dict, round_idx: int | None) -> Iterable[dict]:
    """The rows no answered card has superseded."""
    mark = usage.get(ANSWERED_CARD_KEY)
    return itertools.takewhile(lambda row: not mark or row.get("llm_call_id") != mark, round_call_tail(usage, round_idx))


def _fallback_retry(usage: dict, round_idx: int | None, binding: tuple) -> bool | None:
    """A new binding gets its ordinary call (None). A tried one repeats only a still-current undelivered request."""
    from ouroboros.failure_classification import attempt_retry_binding, live_retry_binding, retry_key, same_retry_binding
    from ouroboros.loop_routes import chosen_since

    if not usage.get(MODEL_FAILURE_KEY):
        return None
    row = _latest(round_call_tail(usage, round_idx)).get(retry_key(binding)[:3])
    if row and not chosen_since(usage, row) and same_retry_binding(attempt_retry_binding(row), live_retry_binding(binding)):
        return undelivered(row) and any(item is row for item in _standing(usage, round_idx))
    return None


def route_answered(usage: dict, round_idx: int | None, binding: tuple) -> bool:
    return _fallback_retry(usage, round_idx, binding) is False


def _model_rows(ctx: Any, usage: dict, model: str, round_idx: int | None) -> tuple:
    """The acting model's newest call of the round on its present key and account, and its newest received error."""
    from ouroboros.failure_classification import attempt_retry_binding, live_retry_binding, same_retry_binding
    from ouroboros.loop_transport import _acting_binding

    live = live_retry_binding(_acting_binding(ctx, model))
    # A fallback card supersedes the diagnosis, but cannot renew the acting model's allowance.
    own = [row for row in round_call_tail(usage, round_idx) if same_retry_binding(attempt_retry_binding(row), live)]
    return next(iter(own), {}), next((row for row in own if not _unsent_call(row)), {})


def observe_upstream(episode: Any, *, llm: Any, tools: Any, drive_logs: Any, task_id: str, model: str, use_local: bool,
                     previous: dict) -> tuple:
    """The free probe of the route ``previous`` was sent on: ``(observed, its binding)``, or ``({}, ())`` when nothing
    answered or nothing may be sent now. A lost answer's wait and this one share it."""
    from ouroboros import loop_transport as waits
    from ouroboros.failure_classification import attempt_retry_binding, same_retry_binding
    from ouroboros.llm import LLMClient
    from ouroboros.llm_route_options import continuation_probe_binding

    ctx, waiter, remaining = tools._ctx, waits.model_wait.current_model_wait(), None

    def refused() -> bool:  # before and after the free probe; paid sends have their own wire admission
        nonlocal remaining
        remaining = waits.dispatch_window_remaining_sec(deadline_ts=waits.task_deadline_epoch(tools),
                                                        reserve_sec=waits.get_finalization_grace_sec())
        return bool(remaining == 0.0 or waits.transport_repeat_stop_requested(ctx)
                    or (waiter is not None and waiter.control_reason()))

    if refused() or not (live := continuation_probe_binding(ctx, model, use_local, llm)):  # moved or foreign pin
        return {}, ()
    # Metadata carries no cognitive in-flight lease and may stand in front of the configured routes:
    # the ordinary connection allowance on every route, never the LLM read window.
    timeout = min(float(LLMClient._no_proxy_timeout().connect), float("inf") if remaining is None else remaining)
    role = waits.task_model_role({"model_role": getattr(ctx, "model_role", ""), "task_metadata": getattr(ctx, "task_metadata", {})},
                                 context_fit_plan=getattr(ctx, "context_fit_plan", None))
    account, expected = live[2], previous.get("route") or {}
    matches = (previous.get("model", model) == model and previous.get("model_role", role) in ("", role)
               and (same_retry_binding(attempt_retry_binding(previous), live) if "requested_profile" in previous
                    else not (account and expected.get("credentialProfileId") not in (None, account))))
    observed = waits.upstream_transport_reachable(
        llm, model, use_local=use_local, timeout=timeout, model_role=role, account_override=account,
        observed_after=episode.started_at, expected_route=expected if matches else None)
    if not observed:  # the row that says why this round went on to its configured routes or kept waiting
        waits.emit_network_wait_event(drive_logs, task_id=task_id, phase="continued", elapsed_sec=episode.waited_sec,
                                      redials=episode.redials, model=model, detail="upstream_not_observed")
    if not observed or refused() or live != continuation_probe_binding(ctx, model, use_local, llm):
        return {}, ()
    return observed, live


def _final(failure: dict) -> bool:
    from ouroboros.failure_classification import _settled_refusal
    from ouroboros.llm_substitution import received_parameter_refusal

    return failure.get("failure_code") == "request_too_large" or _settled_refusal(failure) or received_parameter_refusal(failure)


def _undelivered_retry(episode: Any, row: dict) -> bool:
    """A row from an earlier lap says nothing about a claim whose call was interrupted."""
    if episode.model_retry == SPENT and not (episode.model_retry_attempt and row.get("physical_attempt_id") == episode.model_retry_attempt):
        return False
    return undelivered(row)


def interrupted(episode: Any, error: Any) -> None:
    """Pause can veto dispatch after the claim. Its own release is then the only receipt: no call row was filed."""
    capture = getattr(error, "physical_attempt_capture", None)
    if (getattr(episode, "wait_cause", "") == CAUSE and episode.model_retry == SPENT
            and episode.model_retry_attempt and getattr(capture, "attempt_id", None) == episode.model_retry_attempt
            and getattr(capture, "state", None) == "released"):
        episode.model_retry = DUE


def held_model(episode: Any, limit: Any, tools: Any, model: str, use_local: bool) -> dict:
    """The model's recorded error while this wait keeps it out of the lap; ``{}`` lets the lap ask it: a sign of recovery
    makes its one more request due, and a new key, account or choice of my human's lifts the hold."""
    from ouroboros.loop_routes import chosen_since

    usage, ctx = limit.accumulated_usage, tools._ctx
    if getattr(episode, "wait_cause", "") != CAUSE:
        usage.pop(MODEL_FAILURE_KEY, None)
        return {}
    newest, failure = _model_rows(ctx, usage, model, limit.round_idx)
    if episode.model_retry == SPENT and _undelivered_retry(episode, newest):  # Pause before reconciliation
        episode.model_retry = DUE
    if not failure or chosen_since(usage, failure) or episode.model_retry == DUE:
        return {}
    if not episode.model_retry and not _final(failure) and observe_upstream(
            episode, llm=limit.llm, tools=tools, drive_logs=limit.drive_logs, task_id=limit.task_id, model=model,
            use_local=use_local, previous=failure)[0]:
        episode.model_retry = DUE
        return {}
    usage["_transport_wait_redial"] = True
    return failure


class Redial:
    """One physical dispatch across wire repairs and outer refits. Only the primary spends the episode's grant."""

    def __init__(self, episode=None):
        self.episode, self.spent = episode, False

    def __call__(self, reservation):
        from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

        if self.spent:
            raise PhysicalAttemptPreconditionFailed("Network retry already sent", attempt_id=reservation.attempt_id)
        self.spent = True
        if self.episode is not None:
            self.episode.model_retry_attempt = reservation.attempt_id
            self.episode.model_retry = SPENT


def claim_model_retry(episode: Any, call: Any) -> None:
    if getattr(episode, "wait_cause", "") == CAUSE and episode.model_retry == DUE:
        call.attempt_cap, call.redial = 1, Redial(episode)


def claim_fallback_retry(call: Any, binding: tuple) -> None:
    if _fallback_retry(call.accumulated_usage, call.round_idx, binding):
        call.attempt_cap, call.redial = 1, Redial()


def live_card_answered(call: Any) -> None:
    """The in-call card starts a new request before its enclosing logical call has filed a row."""
    usage = call.accumulated_usage
    usage[ANSWERED_CARD_KEY] = last_call_id(usage, call.round_idx)
    if redial := getattr(call, "redial", None):
        redial.spent = False  # the card's own retry


def _may_wait(ctx: Any, usage: dict, model: str, failure: dict) -> bool:
    """An error with no recovery of its own: no size or output step, card, content end or Retry-After wait."""
    from ouroboros.failure_classification import vendor_retry_after_wait
    from ouroboros.llm_claudexor import is_content_refusal_kind

    kind = failure.get("failure_code")
    return (bool(kind) and not failure.get("resource_refusal") and not is_content_refusal_kind(kind)
            and kind not in ("context_overflow", "llm_output_exhausted", "provider_outcome_unknown", "transport_unavailable")
            and vendor_retry_after_wait(ctx, kind, usage, active_model=model) is None)


def _keep_diagnosis(usage: dict, failure: dict) -> None:
    """The turn's reason stays the model's own error, whatever a fallback met after it."""
    from ouroboros.loop_model_call import RESOURCE_REFUSAL_KEY
    from ouroboros.primary_route_observation import TURN_REASON_KEYS

    for key in (*TURN_REASON_KEYS, RESOURCE_REFUSAL_KEY):
        usage.pop(key, None)
    usage.update({"_last_llm_failure": failure, "_acting_route_failure": failure,
                  "_last_llm_error_kind": failure.get("failure_code"), "_last_llm_error": failure.get("error"),
                  "_last_llm_status_code": failure.get("status_code"), "_last_llm_provider_code": failure.get("provider_code"),
                  "_last_llm_attempt_custody": failure.get("attempt_custody_state"),
                  "_last_llm_provider_call_id": failure.get("llm_call_id"), **(failure.get("provider_display") or {})})


def waited_failure(usage: dict, round_idx: int | None) -> dict:
    """The model's original error unless the turn ends on a silent local engine or a later content refusal."""
    from ouroboros.llm_claudexor import is_content_refusal_kind
    from ouroboros.loop_transport import engine_unanswered

    call = "" if is_content_refusal_kind(usage.get("_last_llm_error_kind")) else usage.get(MODEL_FAILURE_KEY)
    if call and engine_unanswered(usage):
        call = (usage.get("_acting_route_failure") or usage["_last_llm_failure"]).get("llm_call_id")
    rows = _standing(usage, round_idx)
    return next((row for row in rows if row.get("llm_call_id") == call), {}) if call else {}


def reconcile(episode: Any, ctx: Any, usage: dict, *, model: str, round_idx: int | None, error_kind: str,
              walk_start: int | None, before_walk: bool, drive_logs: Any, task_id: str,
              emit_progress: Callable[..., None]) -> Any:
    """Open, continue or end this wait after a round's failure; ``None``: the round is not its."""
    from ouroboros import loop_transport as waits

    mine = getattr(episode, "wait_cause", "") == CAUSE
    newest, failure = _model_rows(ctx, usage, model, round_idx) if mine or walk_start is not None else ({}, {})
    if (not failure or error_kind in (waits.HOST_DISPATCH_WITHHELD, "llm_output_exhausted") or round_lost_answers(usage, round_idx)
            or not mine and (newest is not failure or not _may_wait(ctx, usage, model, failure))):
        usage.pop(MODEL_FAILURE_KEY, None)
        return None
    if mine and walk_start is None and episode.model_retry:  # its due request was just made: only an undelivered one is owed still
        # The local engine can stall between the probe and create. Keep the same single send due,
        # without turning the engine wait into a new walk or replacing its diagnosis with the old reply.
        if waits.engine_unanswered(usage):
            episode.model_retry = DUE
            episode.note_due = not episode.engine_unanswered
            episode.engine_unanswered = True
            return episode
        episode.engine_unanswered = False
        episode.model_retry = DUE if _undelivered_retry(episode, newest) else SPENT
    if before_walk:
        return episode
    rows = list(_standing(usage, round_idx))
    asked = 0 if walk_start is None else len(usage["llm_call_refs"]) - walk_start  # no walk, no fallback still owed
    if mine and walk_start is not None and not episode.model_retry:  # a Pause may have split this lap into two walks
        asked = next((i for i, row in enumerate(rows) if row.get("llm_call_id") == episode.after_call), asked)
    routes = _latest(rows[:asked])
    unsent, final = any(map(undelivered, routes.values())), _final(failure)
    if not (mine or unsent):
        return None
    usage[MODEL_FAILURE_KEY] = failure.get("llm_call_id")
    current = any(row is failure for row in rows)
    if current:
        _keep_diagnosis(usage, failure)
    elif (usage.get("_acting_route_failure") or {}).get("llm_call_id") == usage[MODEL_FAILURE_KEY]:
        usage.pop("_acting_route_failure")
    if not mine:
        episode = waits.TransportWaitEpisode(wait_cause=CAUSE, started_monotonic=waits.time.monotonic())
        waits.emit_network_wait_event(drive_logs, task_id=task_id, phase="entered", elapsed_sec=0.0, redials=0, model=model, detail=CAUSE)
        episode.fallback_note = NOTE.format(retry="" if final else NOTE_MODEL)
        waits.say(emit_progress, episode.fallback_note, None)
    elif not episode.model_retry and not final:
        before = _latest(rows[asked:])
        if any(undelivered(before.get(route, {})) and not _unsent_call(row) for route, row in routes.items()):
            episode.model_retry = DUE  # a fallback received its request at last: the model is asked next, with no pause
            episode.pace(waits.time.monotonic(), (model, bool(getattr(ctx, "active_use_local", False))), last_call_id(usage, round_idx))
    if not unsent and episode.model_retry != DUE:
        if not current:
            usage.pop(MODEL_FAILURE_KEY, None)
        waits.end_episode_budget(episode, drive_logs, task_id, model, detail="nothing_left_unsent" if current else "card_answered")
    return episode

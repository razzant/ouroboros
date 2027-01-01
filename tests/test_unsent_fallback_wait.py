"""A model's error does not end the turn while a fallback could not be reached: the turn waits for the connection,
repeats only what was never sent, and asks the model itself once more."""

from dataclasses import replace
import json

import pytest

from ouroboros import llm_claudexor, loop, owner_mailbox
from ouroboros.model_concurrency import ModelSlotUnavailable
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.remote_recipients import SEND_REFUSAL
from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
from tests._native_model_testing import (
    A, ANSWERED, B, C, MODEL, SIBLING, SOURCES, THIRD, _parked, _reply, _says, _scripted_round, _turn_engine, refusal, result,
)
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup

ANSWER = "The connection is back."
REACHED = {"kind": "upstream_http", "status_code": 200}
ENDED = ("infra_failed", "provider_unavailable")


def _failed(problem, custody="response_received", outcome="failed", **facts):
    return dict(result(outcome=outcome, problem=problem, **facts), message=None, usage=None, cost=None), custody


def _status(status):
    return _failed({"code": "provider_failed", "message": "Synthetic provider reply.", "retryable": False,
                    "context": {"httpStatus": status}})


def _refused(code):
    """The engine or the host refuses before anything is sent."""
    return _failed({"code": code, "message": "Synthetic refusal before dispatch.", "retryable": False,
                    "context": {"generationStarted": False}}, "not_started")


UNSENT = _failed({"code": "transport_not_delivered", "message": "Synthetic connect failure.", "retryable": True,
                  "context": {"generationStarted": False, "requestDelivery": {
                      "state": "not_delivered", "basis": "connect_failure", "bodyBytes": 300, "handedOffBytes": 0,
                      "responseReceived": False}}}, "not_started")
CONFLICT = _status(409)
TEMPORARY = _failed({"code": "provider_failed", "message": "Synthetic overload.", "retryable": True,
                     "context": {"httpStatus": 503}})
CUT = _failed({"code": "provider_failed", "message": "Claude Code reported a failed result.", "retryable": False,
               "context": {"nativeSubtype": "error_during_execution", "failure": {
                   "cause": "unknown", "scope": "unknown", "generation": "started"}}}, outcome="incomplete", route=ANSWERED)


def _claude_main(ctx, gateway, tools, monkeypatch):
    """The acting model is Claude Code, whose cut result reads back as an interrupted operation."""
    model = f"claudexor::claude={ANSWERED['model']}"
    monkeypatch.setattr(llm_claudexor, "model_sources", lambda **_kw: SOURCES)
    monkeypatch.setattr(llm_claudexor, "owned_engine_version", _turn_engine)
    monkeypatch.setenv("OUROBOROS_MODEL", model)
    tools._ctx.task_model_override = model
    ctx.context_fit_plan = tools._ctx.context_fit_plan = replace(
        ctx.context_fit_plan, model=model, model_route={**ANSWERED, "credentialProfileId": "account-a"})
    detail = gateway.detail

    def interrupted(index):
        row = detail(index)
        return {**row, "state": "interrupted"} if gateway.results[index]["outcome"] == "incomplete" else row

    monkeypatch.setattr(gateway, "detail", interrupted)


def _play(main_call, monkeypatch, reply, *, reached=lambda _lap: False, limit=6, on_wait=None, cut=False,
          fallbacks=(SIBLING, THIRD), **options):
    """The real round loop where ``reply(model, lap)`` answers each request after ``lap`` pauses. ``run.laps`` lists the
    models asked in each lap, ``run.primary`` counts every request made to the acting model, sent or not."""
    ctx, gateway, *_ = main_call
    laps, primary = [[]], ANSWERED["model"] if cut else A
    probes, asked = [], []

    def step(model):
        lap = len(laps) - 1
        asked.append(model)
        if not laps[lap] or laps[lap][-1] != model:
            laps[lap].append(model)
        return reply(model, lap)

    def pause(_index):
        if on_wait is not None:
            on_wait(len(laps))
        laps.append([])
        assert len(laps) <= limit + 1, f"the wait outlived its reason: {laps}"

    def probe(_llm, model, **_kw):
        probes.append((len(laps) - 1, model))
        return REACHED if reached(len(laps) - 1) else {}

    def steps(tools):
        if cut:
            _claude_main(ctx, gateway, tools, monkeypatch)
        return {model: [lambda model=model: step(model)] for model in (primary, B, C)}

    run = _scripted_round(main_call, monkeypatch, list(fallbacks), steps, on_wait=pause, probe=probe, **options)
    run.laps, run.primary, run.probes, run.asked = laps, asked.count(primary), probes, asked
    run.pauses = [round(float(seconds)) for seconds in run.waits]
    run.lines = [note for note in map(str, run.notes) if note.startswith("\U0001f310")]
    run.ended = (run.usage.get("execution_status"), run.usage.get("reason_code"))
    return run


def _tells_the_wait(run, *, final=False):
    """One line for the whole wait, including the cost warning even for a final refusal."""
    told = [line for line in run.lines if "fallback" in line]
    retry = "" if final else "The primary may retry once. "
    return told == [f"🌐 Reconnecting to a fallback. {retry}Retries may cost money. Stop cancels."]


# --- the outage ------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("cut", [False, True], ids=["http-409", "claude-cut"])
@pytest.mark.parametrize("answers", ["primary", "last", None], ids=["model-answers", "fallback-answers", "all-refuse"])
def test_a_model_error_waits_out_three_laps_without_a_connection(main_call, monkeypatch, cut, answers):
    """Both fallbacks are out of reach for three pauses: no lap asks the model, and the sign of recovery asks it once."""
    primary, error = (ANSWERED["model"], CUT) if cut else (A, CONFLICT)

    def reply(model, lap):
        if lap >= 3 and answers and model == {"primary": primary, "last": C}[answers]:
            return (_reply(ANSWERED, {"role": "assistant", "content": ANSWER}), "response_received") if cut and model == primary else _says(ANSWER)
        return error if model == primary else CONFLICT if lap >= 3 else UNSENT

    run = _play(main_call, monkeypatch, reply, reached=lambda lap: lap >= 3, limit=3, cut=cut)

    assert run.laps == [[primary, B, C], [B, C], [B, C], [primary] if answers == "primary" else [primary, B, C]]
    assert run.pauses == [4, 8, 16] and run.primary == 2
    assert _tells_the_wait(run), run.lines
    if answers:
        assert run.text == ANSWER and not run.usage.get("reason_code")
    else:
        assert run.ended == ENDED


@pytest.mark.parametrize("unsent_first", [True, False], ids=["unsent-then-409", "409-then-unsent"])
def test_the_order_of_the_fallbacks_does_not_matter(main_call, monkeypatch, unsent_first):
    """One undelivered fallback opens the wait wherever it stands; the one that answered with an error is not asked again."""
    unsent = B if unsent_first else C

    def reply(model, lap):
        return CONFLICT if model != unsent else _says(ANSWER) if lap >= 2 else UNSENT

    run = _play(main_call, monkeypatch, reply)

    assert run.laps == [[A, B, C], [unsent], [unsent]] and run.pauses == [4, 8] and run.primary == 1
    assert run.text == ANSWER and _tells_the_wait(run)


# --- the model's one more request ------------------------------------------------------------------------------------

def test_a_reachable_model_is_asked_before_any_fallback(main_call, monkeypatch):
    run = _play(main_call, monkeypatch, lambda model, lap: UNSENT if model != A else _says(ANSWER) if lap else CONFLICT,
                reached=lambda lap: lap >= 2)

    assert run.laps == [[A, B, C], [B, C], [A]] and run.primary == 2 and run.text == ANSWER
    assert run.probes == [(1, "claudexor::codex=exact-model"), (2, "claudexor::codex=exact-model")]


@pytest.mark.parametrize("other", [CONFLICT, UNSENT], ids=["none-left-unsent", "one-still-unsent"])
def test_a_fallback_that_got_its_request_brings_the_model_back_at_once(main_call, monkeypatch, other):
    """The provider's word is never confirmed by the probe; the fallback that now received its request is the sign."""
    run = _play(main_call, monkeypatch, lambda model, lap: (
        UNSENT if not lap else CONFLICT if model == B else other if model == C else _says(ANSWER)) if model != A or lap
        else CONFLICT)

    assert run.laps == [[A, B, C], [B, C, A]] and run.pauses == [4] and run.primary == 2 and run.text == ANSWER


def _pause_at_dispatch(monkeypatch, model, resumed):
    """Hold just this model at the ledger's last check. Resume from the JSON the loop saved for this Pause."""
    from ouroboros import owner_pause, usage_accounting

    mark = usage_accounting.mark_dispatched

    def pause(reservation, **options):
        if reservation.model != model:
            return mark(reservation, **options)
        monkeypatch.setattr(usage_accounting, "mark_dispatched", mark)
        with monkeypatch.context() as patch:
            patch.setattr(owner_pause, "member_fence", lambda scope: {"reason": "owner_pause"})
            return mark(reservation, **options)

    def resume(limit, error, *, transport_episode):
        assert error.control_reason == "owner_pause"
        usage = limit.accumulated_usage
        saved = json.loads(json.dumps(usage, default=str))
        usage.clear()
        usage.update(saved)
        restored = loop.carry_round_wait(limit, None, {"resume_point": {"budget_tail": "no_tool"}})
        vars(transport_episode).update(vars(restored))
        assert error.physical_attempt_capture.state == "released"
        resumed.append(error.physical_attempt_capture.attempt_id)

    monkeypatch.setattr(usage_accounting, "mark_dispatched", pause)
    monkeypatch.setattr(loop, "_handle_model_wait_control", resume)


@pytest.mark.parametrize("probe", [False, True], ids=["fallback-reached", "primary-already-spent"])
def test_pause_before_last_fallback_preserves_one_primary_retry(main_call, monkeypatch, probe):
    """Interrupt the actual walk after B answers."""
    resumed = []

    def reply(model, lap):
        if model == A:
            return CONFLICT
        return UNSENT if not lap else CONFLICT if model == B else _refused(SEND_REFUSAL)

    run = _play(main_call, monkeypatch, reply, reached=lambda _lap: probe,
                on_wait=lambda lap: _pause_at_dispatch(monkeypatch, THIRD, resumed) if lap == 1 else None)
    assert len(resumed) == 1 and run.ended == ENDED
    assert run.asked == ([A, B, C, A, B, C] if probe else [A, B, C, B, C, A])


@pytest.mark.parametrize("paused", [False, True], ids=["running", "paused-each-lap"])
@pytest.mark.parametrize("back", [True, False], ids=["fallback-returns", "never-returns"])
def test_a_spent_request_is_not_repeated(main_call, monkeypatch, back, paused):
    """The probe confirms the model from the first lap on, so it is asked there and in no later lap, nor after a Pause."""
    if paused:
        _parked(monkeypatch)
    run = _play(main_call, monkeypatch, lambda model, lap: (
        CONFLICT if model == A or lap >= 5 else _says(ANSWER) if model == B and back and lap >= 4 else UNSENT),
        reached=lambda _lap: True)

    assert run.laps[:2] == [[A, B, C], [A, B, C]] and all(A not in lap for lap in run.laps[2:])
    assert run.primary == 2 and [lap for lap, _model in run.probes] == [1]
    assert (run.text == ANSWER) if back else run.ended == ENDED


def test_an_undelivered_request_of_the_model_is_repeated_like_any_other(main_call, monkeypatch):
    """The one more request does not count as spent until it leaves; each lap tries it once, with no inner retries."""
    run = _play(main_call, monkeypatch, lambda model, lap: (
        CONFLICT if not lap or lap >= 3 else UNSENT) if model == A else CONFLICT if lap >= 4 else UNSENT,
        reached=lambda lap: lap >= 1)

    assert run.laps == [[A, B, C], [A, B, C], [A, B, C], [A, B, C], [B, C]]
    assert run.primary == 4 and run.models.count(A) == 2, "one request a lap, of which one was sent"
    assert run.ended == ENDED


@pytest.mark.parametrize("remove_at,undelivered", [(1, False), (2, False), (1, True)])
def test_removing_the_last_fallback_only_leaves_an_undelivered_model_retry(main_call, monkeypatch, remove_at, undelivered):
    def remove(lap):
        if lap == remove_at:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", "")

    def reply(model, lap):
        if model == B or undelivered and lap == 1:
            return UNSENT
        return _says(ANSWER) if undelivered and lap == 2 else CONFLICT

    run = _play(main_call, monkeypatch, reply, fallbacks=(SIBLING,), on_wait=remove,
                reached=lambda lap: lap == 1 and (remove_at == 2 or undelivered), limit=2)
    if undelivered:
        assert run.laps == [[A, B], [A], [A]] and run.text == ANSWER
    else:
        assert run.laps == [[A, B]] + ([[A, B]] if remove_at == 2 else []) + [[]] and run.ended == ENDED


def test_a_temporary_error_takes_no_series_on_the_one_more_request(main_call, monkeypatch):
    """HTTP 503 starts the model's own series of repeats; the request the wait allows is one send even then."""
    sends = []

    def reply(model, lap):
        if model == A:
            sends.append(lap)
            return TEMPORARY
        return UNSENT if lap < 2 else CONFLICT

    run = _play(main_call, monkeypatch, reply, reached=lambda lap: lap == 1)

    assert sends.count(0) > 1, "the first request is repeated as ever, or this proves nothing"
    assert sends.count(1) == 1 and len(sends) == sends.count(0) + 1, sends
    assert run.laps == [[A, B, C], [A, B, C], [B, C]] and run.models.count(A) == len(sends) and run.ended == ENDED


@pytest.mark.parametrize("status", [400, 404, 422])
def test_a_final_refusal_of_the_model_waits_for_the_fallbacks_only(main_call, monkeypatch, status):
    run = _play(main_call, monkeypatch, lambda model, lap: (
        _status(status) if model == A else UNSENT if lap < 2 else CONFLICT if model == B else _says(ANSWER)),
        reached=lambda _lap: True)

    assert run.laps == [[A, B, C], [B, C], [B, C]] and run.primary == 1 and not run.probes and run.text == ANSWER
    assert _tells_the_wait(run, final=True), run.lines


# --- what is no outage -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("hold_at", [0, 1], ids=["first-walk", "during-outage"])
def test_an_open_engine_reservation_stops_even_an_undelivered_spare(main_call, monkeypatch, hold_at):
    """B never connected. The engine took C but could not release its reservation. No route may follow."""
    from ouroboros import usage_accounting
    from ouroboros.primary_route_observation import round_display_failure
    from ouroboros.transport_custody import engine_hold

    release = usage_accounting.release_pre_dispatch_attempt

    def busy(reservation, error, **options):
        if reservation.model == THIRD:
            return False
        return release(reservation, error, **options)

    def reply(model, lap):
        if model == C and lap == hold_at:
            monkeypatch.setattr(usage_accounting, "release_pre_dispatch_attempt", busy)
        return CONFLICT if model == A else UNSENT

    run = _play(main_call, monkeypatch, reply, reached=lambda lap: lap > hold_at, limit=hold_at)

    assert run.asked == [A, B, C] + [B, C] * hold_at and run.models == [A]
    assert run.ended == ENDED and len(run.waits) == hold_at
    held = engine_hold(run.usage, 1)
    assert held["engine_accepted"] and held["physical_attempt_id"] == main_call[1].creates[-1]
    assert round_display_failure(run.usage, 1)["llm_call_id"] == held["llm_call_id"]
    assert "reservation is still open" in run.usage["terminal_provider_notice"]


def _silent_upload(gateway, monkeypatch, *, held):
    """Lose one upload before create. Only its reservation may stay open."""
    from ouroboros import usage_accounting

    upload, release = gateway.upload_model_request, usage_accounting.release_attempt

    def silence(*args, idempotency_key, **kwargs):
        monkeypatch.setattr(gateway, "upload_model_request", upload)
        if held:
            def busy(reservation, *args, **kwargs):
                if reservation.attempt_id == idempotency_key:
                    raise TimeoutError("Synthetic busy ledger")
                return release(reservation, *args, **kwargs)

            monkeypatch.setattr(usage_accounting, "release_attempt", busy)
        raise llm_claudexor.ClaudexorUnavailable("daemon_not_answering", "Synthetic upload timeout")

    monkeypatch.setattr(gateway, "upload_model_request", silence)


@pytest.mark.parametrize("silent", [False, True], ids=["after-probe", "after-open-reservation"])
def test_pause_at_dispatch_keeps_the_unsent_primary_retry(main_call, monkeypatch, silent):
    from ouroboros.transport_custody import engine_hold
    from tests._usage_store_testing import ledger_rows

    ctx, gateway, *_ = main_call
    resumed = []

    def on_wait(lap):
        if lap == 1 and silent:
            _silent_upload(gateway, monkeypatch, held=True)
        else:
            _pause_at_dispatch(monkeypatch, MODEL, resumed)

    run = _play(main_call, monkeypatch, lambda model, lap: (
        _says(ANSWER) if model == A and lap else CONFLICT if model == A or lap else UNSENT),
        reached=lambda lap: lap == 1, on_wait=on_wait, limit=2)

    key, = resumed
    assert key not in gateway.creates and not any(row.get("physical_attempt_id") == key for row in run.usage["llm_call_refs"])
    assert next(row["state"] for row in ledger_rows(ctx.drive_root) if row["attempt_id"] == key) == "released"
    assert bool(engine_hold(run.usage, 1)) is silent
    assert run.asked == [A, B, C, A] and run.text == ANSWER


def test_interrupted_retry_cannot_reuse_an_earlier_release(main_call, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import loop_transport, unsent_fallback_wait as wait
    from ouroboros.model_wait import ModelWaitInterrupted

    ctx, *_ = main_call
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a"}))
    episode = loop_transport.TransportWaitEpisode(wait_cause=wait.CAUSE, model_retry=wait.DUE)
    wait.claim_model_retry(episode, ctx)
    ctx.redial(SimpleNamespace(attempt_id="new"))
    error = ModelWaitInterrupted("owner_pause")
    for state in ("dispatched", "settled", "unresolved", "unknown"):
        error.physical_attempt_capture = SimpleNamespace(attempt_id="new", state=state)
        wait.interrupted(episode, error)
        assert episode.model_retry == wait.SPENT

    row = dict(model=MODEL, round_id="e:round:1", requested_profile="account-a")
    failure = dict(row, llm_call_id="first", failure_code="provider_failed")
    old = dict(row, llm_call_id="old", failure_code="transport_unavailable", attempt_custody_state="released",
               physical_attempt_id="old")
    ctx.accumulated_usage.update(execution_id="e", llm_call_refs=[failure, old])
    assert wait.held_model(episode, ctx, ctx.tools, MODEL, False) == failure


def test_engine_wait_ends_on_the_daemon_code(main_call, monkeypatch):
    from ouroboros import loop_transport
    from ouroboros.primary_route_observation import round_display_failure
    from ouroboros.unsent_fallback_wait import MODEL_FAILURE_KEY

    _, gateway, *_ = main_call

    def on_wait(lap):
        _silent_upload(gateway, monkeypatch, held=False)
        monkeypatch.setattr(loop_transport, "task_deadline_epoch",
                            lambda tools: 1.0 if loop_transport.engine_unanswered(tools._ctx._accumulated_usage) else None)

    run = _play(main_call, monkeypatch, lambda model, lap: TEMPORARY if model == A else UNSENT,
                reached=lambda lap: lap == 1, on_wait=on_wait, limit=1)
    assert run.ended == ENDED and run.usage["terminal_provider_cause"] == "local_engine"
    assert run.usage[MODEL_FAILURE_KEY] in {row["llm_call_id"] for row in run.usage["llm_call_refs"] if row.get("status_code") == 503}
    assert "Last reported code: daemon_not_answering." in run.usage["terminal_provider_notice"]
    assert round_display_failure(run.usage, 1)["provider_code"] == "daemon_not_answering"


@pytest.mark.parametrize("held", [False, True], ids=["released", "open-reservation"])
def test_the_local_engine_can_recover_before_the_extra_send(main_call, monkeypatch, held):
    """A successful probe grants one send. The local daemon misses it before create, so the grant is still due."""
    from ouroboros import usage_accounting
    from ouroboros.transport_custody import engine_hold

    def reply(model, lap):
        if model != A:
            return UNSENT
        if not lap:
            return CONFLICT
        if lap == 1:
            if held:
                monkeypatch.setattr(usage_accounting, "release_pre_dispatch_attempt", lambda *_a, **_k: False)
            raise llm_claudexor.ClaudexorModelNotDispatched({"code": "daemon_not_answering", "message": "No connection"})
        return _says(ANSWER)

    run = _play(main_call, monkeypatch, reply, reached=lambda lap: lap == 1, limit=2)

    assert run.asked == [A, B, C, A, A] and run.models == [A, A]
    assert bool(engine_hold(run.usage, 1)) is held
    assert run.text == ANSWER and run.pauses == [4, 8]


@pytest.mark.parametrize("lap", [0, 1], ids=["opening", "waiting"])
def test_paid_processing_conflict_stops_even_with_an_undelivered_fallback(main_call, monkeypatch, lap):
    """The engine acknowledged the result and recorded a charge, but the tier refusal contradicts it."""
    paid = refusal()
    paid["cost"].update(knowledge="exact", cashUsd=0.12)

    def reply(model, current):
        if current > lap:
            return _says(ANSWER)
        if model == C and current == lap:
            return paid, "response_received"
        return CONFLICT if model == A else UNSENT

    run = _play(main_call, monkeypatch, reply, reached=lambda current: current > lap)
    assert run.asked == [A, B, C] + [B, C] * lap
    pending = run.usage["_pending_transport_outcome"]
    assert pending["processing_refusal_conflict"] and pending["attempt_end_known"] is True
    assert run.source == "provider_outcome_unknown_no_resend" and run.usage["terminal_provider_cause"] == "provider_outcome_unknown"

def test_without_an_outage_the_turn_ends_as_before(main_call, monkeypatch):
    run = _play(main_call, monkeypatch, lambda _model, _lap: CONFLICT, reached=lambda _lap: True)
    assert run.laps[0][:3] == [A, B, C] and not run.waits and not run.lines and run.ended == ENDED


@pytest.mark.parametrize("code", [SEND_REFUSAL, "provider_failed", "daemon_descriptor_changed", "auth_unavailable"])
def test_a_refusal_before_dispatch_opens_no_wait(main_call, monkeypatch, code):
    run = _play(main_call, monkeypatch, lambda model, _lap: CONFLICT if model == A else _refused(code),
                reached=lambda _lap: True)
    assert not run.waits and run.ended == ENDED


@pytest.mark.parametrize(("fallback", "asked"), [((UNSENT, _refused(SEND_REFUSAL)), [B]),
                                                 ((_refused(SEND_REFUSAL), UNSENT), [C])], ids=["before", "after"])
def test_a_refusal_before_dispatch_hides_no_undelivered_fallback(main_call, monkeypatch, fallback, asked):
    run = _play(main_call, monkeypatch, lambda model, lap: (
        CONFLICT if model == A else _says(ANSWER) if lap else fallback[model == C]))
    assert run.laps == [[A, B, C], asked] and run.text == ANSWER and _tells_the_wait(run)


def test_a_refusal_before_dispatch_does_not_prolong_the_wait(main_call, monkeypatch):
    run = _play(main_call, monkeypatch, lambda model, lap: CONFLICT if model == A else _refused(SEND_REFUSAL) if lap else UNSENT)
    assert run.laps == [[A, B, C], [B, C]] and run.pauses == [4] and run.primary == 1 and run.ended == ENDED


def test_a_content_refusal_still_ends_the_turn(main_call, monkeypatch):
    denied = _failed({"code": "provider_failed", "message": "Synthetic refusal text.", "retryable": False,
                      "context": {"vendorCode": "cyber_policy"}})
    run = _play(main_call, monkeypatch, lambda model, _lap: denied if model == A else UNSENT, reached=lambda _lap: True)
    assert not run.waits and run.primary == 1 and run.usage.get("reason_code") == "provider_unavailable"


def test_a_model_whose_own_request_was_not_sent_keeps_its_ordinary_wait(main_call, monkeypatch):
    """No request of the model left, so each lap asks it again and nothing about one more paid request is said."""
    run = _play(main_call, monkeypatch, lambda model, lap: _says(ANSWER) if model == A and lap >= 2 else UNSENT)
    assert run.laps == [[A, B, C], [A, B, C], [A]] and run.text == ANSWER
    assert not any("Retries may cost money" in line for line in run.lines)


@pytest.mark.parametrize(("model", "code", "outage"), [
    ("claudexor@other::codex=exact-model", "daemon_unreachable", True), ("claudexor::codex=exact-model", "daemon_unreachable", False),
    ("claudexor@other::codex=exact-model", "daemon_descriptor_changed", False),
], ids=["silent-server-engine", "own-engine", "changed-descriptor"])
def test_only_a_silent_server_engine_is_an_outage(model, code, outage):
    from ouroboros.unsent_fallback_wait import undelivered

    assert undelivered({"failure_code": "transport_unavailable", "model": model, "provider_code": code, "operation_id": "",
                        "not_dispatched_provider": "claudexor", "provider_not_dispatched": True,
                        "attempt_custody_state": "released"}) is outage


def test_a_503_followed_by_a_changed_engine_is_no_outage(main_call, monkeypatch):
    """The last attempt of the fallback decides: its first one was answered, its second refused before dispatch."""
    monkeypatch.setenv("OUROBOROS_FALLBACK_ATTEMPTS_PER_MODEL", "2")
    asked = []

    def reply(model, _lap):
        asked.append(model)
        return CONFLICT if model != B else _status(503) if asked.count(B) == 1 else _refused("daemon_descriptor_changed")

    run = _play(main_call, monkeypatch, reply, reached=lambda _lap: True)
    assert asked.count(B) == 2 and not run.lines and run.ended == ENDED, (run.laps, run.pauses, run.lines)


@pytest.mark.parametrize("refusal", [
    lambda: llm_claudexor.ClaudexorModelNotDispatched({"code": "daemon_unreachable", "message": "Synthetic silence.",
                                                       "retryable": True, "context": {}}, operation_id=""),
    lambda: ModelSlotUnavailable("The model queue is full.")], ids=["own-engine-silent", "queue-full"])
def test_the_hosts_own_trouble_opens_no_wait_for_a_fallback(main_call, monkeypatch, refusal):
    def reply(model, _lap):
        if model == A:
            return CONFLICT
        raise refusal()

    run = _play(main_call, monkeypatch, reply, reached=lambda _lap: True)
    assert run.laps[0][:3] == [A, B, C] and not run.waits and run.ended == ENDED
    assert {row["provider_code"] for row in run.usage["llm_call_refs"] if row["model"] == SIBLING} == {refusal().code}


@pytest.mark.parametrize("moved", ["main", "fallback"])
def test_a_new_account_is_asked_at_once(main_call, monkeypatch, moved):
    """The hold belongs to the key and account that answered: a new account of that slot has not been asked yet."""
    accounts = {"main": "account-a", "fallback": ["account-b", "account-c"]}
    accounts.update({"main": "account-d"} if moved == "main" else {"fallback": ["account-b", "account-d"]})

    def on_wait(lap):
        if lap == 2:
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps(accounts))

    route = A if moved == "main" else C
    run = _play(main_call, monkeypatch, lambda model, lap: (
        UNSENT if model == B else _says(ANSWER) if model == route and lap >= 2 else CONFLICT), on_wait=on_wait)
    assert run.laps == [[A, B, C], [B], [A] if moved == "main" else [B, C]] and run.text == ANSWER


@pytest.mark.parametrize("end", ["stop", "deadline"])
def test_the_end_does_not_say_the_model_was_never_reached(main_call, monkeypatch, end):
    ctx, _gateway, owner, *_rest = main_call

    def on_wait(lap):
        if lap == 2 and end == "stop":
            owner_mailbox.write_owner_message(ctx.drive_root, REASON_OWNER_STOPPED_DIRECT_TURN, "task-one",
                                              msg_id="direct-stop", kind=owner_mailbox.KIND_FINALIZE_NOW)
        elif lap == 2:
            owner.tool_context.task_metadata["deadline_at"] = "2026-12-16T10:00:00+00:00"  # already past

    run = _play(main_call, monkeypatch, lambda model, _lap: CONFLICT if model == A else UNSENT, on_wait=on_wait)
    said = f"{run.text} {run.usage.get('terminal_provider_notice')}"
    assert run.laps == [[A, B, C], [B, C], []] and run.primary == 1
    assert "did not reach" not in said and "not reaching" not in said
    assert "stopped this chat turn" in said if end == "stop" else run.ended == ENDED and "ended with a provider error" in said

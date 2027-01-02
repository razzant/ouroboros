"""The own Claudexor daemon left unanswered before create waits on the work's model (owner wait-first, 13.11).

A typed prepare failure (``llm_claudexor.daemon_not_delivered``: provider claudexor, no operation, a daemon code)
proves only that the install's own control daemon did not answer: nothing was sent or charged, and every Claudexor
route shares that daemon. After its same-route repeats it never opens the configured routes; the round's existing
wait episode redials the same model under its own Stop, deadline and idle rails. A live engine's refusal, another
provider's failure (even when a Claudexor candidate then fails mid-walk) and the unknown-outcome rails keep their
own recovery. The fakes below stand in for routes; no daemon is started or dialed.
"""

from __future__ import annotations

import datetime
import json
import queue
import re
import time
from types import SimpleNamespace

import pytest

import ouroboros.loop as loop_mod
import ouroboros.loop_llm_call as loop_llm_call
import ouroboros.loop_transport as loop_transport
from ouroboros import model_wait, owner_model, route_choice
from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from ouroboros.loop import run_llm_loop
from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY
from ouroboros.loop_transport import (
    TransportWaitEpisode,
    provider_terminal_fallback_text,
    engine_unanswered,
    fallback_chain_allowed,
    reconcile_transport_wait,
    transport_wait_step,
)
from ouroboros.tools.registry import ToolRegistry
from tests._budget_pause_exact_helpers import _install_queue
from tests._native_model_testing import live_wait as live_wait, main_call as main_call, setup as setup
from tests._shared import saved_settings
from tests.test_llm_claudexor import busy_release as busy_release
from tests.test_loop_transport_wait import _typed_transport_exc
from tests.test_not_delivered_same_route import _prepare_failure, _receipt

PRIMARY, F1, F2 = "openai::primary", "openai::candidate-one", "openai::candidate-two"


class _Routes:
    """Each model pops its scripted failures (a factory per send), then answers; ``sent`` records every send and
    ``inputs`` its messages. Main is the production client's own reading of the saved slot, live."""

    default_model = LLMClient.default_model

    def __init__(self, root, script):
        self.root, self.sent, self.inputs = root, [], []
        self.script = {model: list(rows) for model, rows in script.items()}

    @model_wait.model_waitable
    def chat(self, **kwargs):
        model = kwargs["model"]
        self.sent.append(model)
        self.inputs.append(json.dumps(kwargs.get("messages"), ensure_ascii=False, default=str))
        rows = self.script.get(model) or []
        if rows:
            failure = rows.pop(0) if len(rows) > 1 else rows[0]  # the last row repeats forever
            if failure is not None:
                raise failure()
        return {"role": "assistant", "content": f"answer from {model}"}, {"prompt_tokens": 1, "completion_tokens": 1}


class _BurstOwnerTime:
    """``loop_llm_call``'s own ``time`` binding, whose one sleep is the burst's plain pause without a wake; it is
    recorded instead of slept. Every other attribute and every other module's clock and sleep stay real: a sleep
    the global ``time.sleep`` sees is not the burst's (on macOS the model-wait owner reads its birth with ``ps``, and
    the stdlib's subprocess wait may poll with ``time.sleep(0.001)``)."""

    def __init__(self, recorded):
        self.recorded = recorded

    def sleep(self, seconds):
        self.recorded.append(seconds)

    def __getattr__(self, name):
        return getattr(time, name)


@pytest.fixture
def env(tmp_path, monkeypatch):
    root = tmp_path  # The usage scope reads Pause on the same drive as the running task.
    (root / "state").mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.setattr(loop_mod, "_rebind_context_fit_plan", lambda plan, *_a, **_kw: (plan, "max"))
    monkeypatch.setattr(loop_mod, "_server_web_allowed_by_task", lambda _ctx: False)
    sleeps = {"burst": [], "episode": []}
    monkeypatch.setattr(loop_llm_call, "time", _BurstOwnerTime(sleeps["burst"]))
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep",
                        lambda sec, _wake: (sleeps["episode"].append(sec), False)[1])
    return SimpleNamespace(root=root, sleeps=sleeps)


def _run(tmp_path, llm, notes, task_type="", *, with_trace=False):
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "t-ew", "running")
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    task = {"id": "t-ew", "_attempt": 1, "drive_root": str(tmp_path),
            **({"_presence_turn": True} if task_type == "presence" else {})}
    with ua.usage_scope(ua.UsageScope(drive_root=llm.root, task_id="t-ew", root_task_id="t-ew", global_limit_usd=100)), \
            model_wait.task_model_wait_scope(task=task, drive_root=tmp_path, event_queue=None, worker_slot_held=False) as owner:
        registry._ctx.model_wait_context = owner
        owner.tool_context = registry._ctx
        if task_type == "presence":  # the host's own attempt fact for a correspondent's turn (task_carrier)
            registry._ctx.task_metadata = {**(registry._ctx.task_metadata or {}), "_execution_owner": {"kind": "presence"}}
        text, usage, _trace = run_llm_loop(
            messages=[{"role": "user", "content": "go"}], tools=registry, llm=llm, drive_logs=tmp_path,
            emit_progress=lambda text, *, incident=None, **_kw: notes.append(text), incoming_messages=queue.Queue(),
            task_id="t-ew", task_type=task_type, drive_root=tmp_path)
    return text, usage, _trace if with_trace else registry


def _wait_phases(tmp_path):
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row["phase"] for row in rows if row.get("type") == "network_wait"]


def _recovery_note(notes):
    """The wait's one recovery note: that a response came after the wait, nothing about which engine or model."""
    recovered = [note for note in notes if note.startswith("🌐 Model response received")]
    assert len(recovered) == 1 and re.fullmatch(r"🌐 Model response received after \d+\.\d min — resuming\.",
                                                 recovered[0]), notes
    return recovered[0]


@pytest.mark.parametrize("state", ["reserved", "dispatched", "unresolved"])
@pytest.mark.parametrize("engine", ["", "@server"])
def test_an_open_unsent_upload_allows_redial_but_no_paid_fallback(env, tmp_path, monkeypatch, state, engine):
    from dataclasses import replace

    def held():
        error = _prepare_failure("daemon_not_answering")
        error.physical_attempt_capture = replace(error.physical_attempt_capture, state=state, model=primary)
        return error

    primary = f"claudexor{engine}::codex=gpt-6-astra"
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=primary, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    llm = _Routes(env.root, {primary: [held] * 4 + [None]})
    text, usage, _ = _run(tmp_path, llm, [])
    assert text == f"answer from {primary}" and llm.sent == [primary] * 5
    assert _wait_phases(tmp_path) == ["entered", "waiting", "waiting", "recovered"]
    assert all(row["attempt_custody_state"] == state for row in usage["llm_call_refs"][:4])


def test_remote_busy_without_a_reservation_keeps_its_refusal_and_walk(env, tmp_path, monkeypatch):
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched

    remote = "claudexor@server::codex=gpt-6-astra"
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=remote, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    refusal = ClaudexorModelNotDispatched({"code": "daemon_busy", "message": "Engine is busy"})
    llm = _Routes(env.root, {remote: [lambda: refusal]})
    text, usage, _ = _run(tmp_path, llm, [])
    assert text == f"answer from {F1}" and llm.sent[-1] == F1
    assert usage["llm_call_refs"][0]["provider_code"] == "daemon_busy"
    assert not usage["llm_call_refs"][0].get("attempt_not_released")


def test_a_newer_unsent_hold_survives_the_earlier_refusal_before_loading_a_retry():
    from ouroboros.loop_routes import send_refused, walk_fenced

    usage = {"execution_id": "x", "_last_llm_error_kind": "bad_request",
             "_acting_route_failure": {"model": PRIMARY, "failure_code": "bad_request"},
             "_last_llm_failure": _daemon_row(model=F1, round_id="x:round:2", physical_attempt_id="b",
                                             attempt_custody_state="reserved")}
    usage["llm_call_refs"] = [usage.pop("_last_llm_failure")]
    assert walk_fenced(None, usage, 2) and not fallback_chain_allowed(None, "bad_request", None, usage, round_idx=2)
    assert send_refused(usage, PRIMARY, False, "main", None, 2, lambda: pytest.fail("loader reached"))
    assert not walk_fenced(None, usage, 3)
    usage["llm_call_refs"][0]["attempt_custody_state"] = "released"
    assert not walk_fenced(None, usage, 2) and fallback_chain_allowed(None, "bad_request", None, usage, round_idx=2)


def test_spent_daemon_burst_waits_on_its_model_instead_of_walking(env, tmp_path, monkeypatch):
    """The candidate side of ``test_a_spent_burst_walks_the_configured_route[_prepare_failure]``: that parent
    expectation (a paid configured route answers) is the behaviour this repair removes."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=f"{F1}, {F2}",
                   OPENAI_API_KEY="key")
    llm, notes = _Routes(env.root, {PRIMARY: [_prepare_failure] * 5 + [None]}), []
    text, _usage, registry = _run(tmp_path, llm, notes)

    assert text == f"answer from {PRIMARY}"
    assert llm.sent == [PRIMARY] * 6  # the same-route burst of three, then one send per free redial
    # The burst's ~4 s and ~8 s waits (+-25% jitter) wake for owner words like the episode's three redial waits that follow.
    assert (env.sleeps["burst"] == [] and len(env.sleeps["episode"]) == 5
            and all(0.75 * b <= s <= 1.25 * b for s, b in zip(env.sleeps["episode"][:2], (4.0, 8.0))))
    assert _wait_phases(tmp_path) == ["entered", "waiting", "waiting", "waiting", "recovered"]
    assert not any("Fallback" in note for note in notes)  # no candidate was announced, prepared or adopted
    assert getattr(registry._ctx, "route_wait_on_primary", False) is False  # no declared wait was invented
    entry = next(note for note in notes if "Claudexor engine is not answering" in note)
    assert entry == ("🌐 The local Claudexor engine is not answering, so this request was not sent ($0 for it). "
                     "The work keeps its model, tries no other route and retries automatically within its existing "
                     "limits. Stop cancels.")
    assert _recovery_note(notes)


@pytest.mark.parametrize("trigger", ["settings", "owner_card", "wake_owner", "wake_settings"])
def test_an_answer_after_the_owner_moved_the_route_claims_no_recovered_engine(env, tmp_path, monkeypatch, trigger):
    """While the work waits on the silent daemon the owner moves its route: a new Main saved in Settings (the work
    follows Main), or another model chosen on this work's card. The next redial binds it through the round's own
    route handover, and its answer ends the wait. The recovery note says only that a response came: never that the
    local Claudexor engine answered again or that the work resumed on the same model (the earlier sentence said both)."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    if trigger in ("owner_card", "wake_owner"):  # the running work the card's durable act names (supervisor queue, task document)
        _queue, _state, workers = _install_queue(tmp_path, monkeypatch)
        workers.RUNNING["t-ew"] = {"attempt": 1, "lead": {"model": PRIMARY, "use_local": False, "basis": "main"},
                                   "task": {"id": "t-ew", "type": "task", "chat_id": 7, "root_task_id": "t-ew",
                                            "drive_root": str(tmp_path), "metadata": {}}}
    moved = []

    def owner_moves_the_route(sec, _wake):  # the burst's two pauses come first, then the episode's paced wait
        env.sleeps["episode"].append(sec)
        if not moved and (tmp_path / "events.jsonl").exists() and "entered" in _wait_phases(tmp_path):
            moved.append(saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=F2) if trigger.endswith("settings") else
                         owner_model.request("t-ew", {"request_id": "press", "action": "set", "model": F2,
                                                      "use_local": False}))
            return trigger.startswith("wake")
        return False

    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", owner_moves_the_route)
    first = _prepare_failure()
    if trigger.startswith("wake"):
        from dataclasses import replace
        first.physical_attempt_capture = replace(first.physical_attempt_capture, state="reserved", attempt_id="held")
    steps = []

    def observe(episode, **kwargs):
        steps.append((kwargs["model"], episode.redial_at is not None))
        return transport_wait_step(episode, **kwargs)

    monkeypatch.setattr(loop_mod, "_transport_wait_step", observe)
    llm, notes = _Routes(env.root, {PRIMARY: [lambda: first, _prepare_failure]}), []
    text, _usage, registry = _run(tmp_path, llm, notes)

    if trigger.startswith("wake"):
        assert steps == [(PRIMARY, False), (F2, True)]
        assert _usage["llm_call_refs"][0]["attempt_custody_state"] == "reserved"
    assert moved and text == f"answer from {F2}"
    assert llm.sent == [PRIMARY] * 3 + [F2]  # F1, the configured route, was never sent: no walk answered
    # The claimed trigger moved the primary, and the mind was told who moved it.
    assert registry._ctx.primary_route["model"] == F2
    if trigger.endswith("settings"):
        assert registry._ctx.route_choice == route_choice.following("main")
        assert f"[ROUTE FACTS] Main changed in Settings: {PRIMARY} → {F2}." in llm.inputs[-1]
    else:
        assert registry._ctx.route_choice == route_choice.explicit("owner")
        assert f"[ROUTE FACTS] My human set this work's primary: {F2}." in llm.inputs[-1]
    assert _wait_phases(tmp_path) == ["entered", "waiting", "recovered"]
    assert notes[0].startswith("🌐 The local Claudexor engine is not answering")
    assert _recovery_note(notes)
    assert not any("answered again" in note or "same model" in note for note in notes), notes


def test_an_inline_presence_turn_waits_too(env, tmp_path, monkeypatch):
    """A correspondent's turn waits for the silent daemon as any work does, in the same words."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    entered = []
    real = loop_transport.reconcile_transport_wait

    def spy(*args, **kwargs):
        episode = real(*args, **kwargs)
        if episode is not None and not entered:
            entered.append(episode.engine_unanswered)
        return episode

    monkeypatch.setattr(loop_mod, "_reconcile_transport_wait", spy)
    llm, notes = _Routes(env.root, {PRIMARY: [_prepare_failure] * 4 + [None]}), []
    text, _usage, _registry = _run(tmp_path, llm, notes, task_type="presence")
    assert text == f"answer from {PRIMARY}" and F1 not in llm.sent
    assert entered == [True] and any(note.endswith("Stop cancels.") for note in notes)


@pytest.mark.parametrize("failure", [
    _receipt,  # the engine answered with its not-delivered receipt: it is alive, the configured routes stay open
    lambda: _receipt(code="credential_pool_exhausted"),  # a live engine's undated pool refusal
    lambda: _receipt(code="daemon_unreachable"),  # an accepted operation is not prepare
    lambda: _prepare_failure(code="daemon_spawn_failed"),  # an engine whose start died is not a silent one
    _typed_transport_exc,  # another provider's host connect failure
])
def test_a_live_engine_or_another_providers_failure_still_walks(env, tmp_path, monkeypatch, failure):
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    llm, notes = _Routes(env.root, {PRIMARY: [failure]}), []
    text, _usage, _registry = _run(tmp_path, llm, notes)
    assert text == f"answer from {F1}" and llm.sent[-1] == F1
    assert not any("Claudexor engine" in note for note in notes)


def test_a_claudexor_candidate_failing_mid_walk_never_stops_the_next_walk(env, tmp_path, monkeypatch):
    """The acting primary is another provider: its outage walks; a Claudexor candidate's silent daemon is that
    candidate's row only. The episode it opens words the acting route's outage, and the next redial walks again."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=f"{F1}, {F2}",
                   OPENAI_API_KEY="key")
    # The walk's last row is the Claudexor candidate's silent daemon; the acting route's own outage opens the wait.
    llm, notes = _Routes(env.root, {PRIMARY: [_typed_transport_exc], F1: [_typed_transport_exc, None],
                                    F2: [_prepare_failure]}), []
    text, _usage, _registry = _run(tmp_path, llm, notes)

    assert text == f"answer from {F1}"
    assert llm.sent == [PRIMARY, F1, F2, PRIMARY, F1]  # the redial's own outage walked again
    assert _wait_phases(tmp_path)[0] == "entered"
    assert not any("Claudexor engine" in note for note in notes)
    assert any(note.startswith("🌐 The request did not reach the provider") for note in notes)


def _ctx(usage, **facts):
    return SimpleNamespace(exact_model_route=False, route_wait_on_primary=False, task_id="t-ew",
                           _accumulated_usage=usage, task_metadata={}, **facts)


def _daemon_row(**overrides):
    return {"not_dispatched_provider": "claudexor", "operation_id": "", "provider_code": "daemon_unreachable",
            "model": PRIMARY, **overrides}


@pytest.mark.parametrize("primary_acting", [True, False])  # False: an adopted Claudexor fallback is acting
def test_the_gate_reads_the_acting_routes_own_failure(primary_acting):
    usage = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}
    ctx = _ctx(usage, primary_route={"model": PRIMARY, "role": "main", "use_local": False})
    # An adopted fallback whose daemon is silent neither walks back to the primary nor on: every Claudexor route
    # shares the daemon and a return or a walk would rewrite the work's start elsewhere.
    assert fallback_chain_allowed(ctx, "transport_unavailable", None, usage, primary_acting=primary_acting) is False
    episode = TransportWaitEpisode(started_monotonic=time.monotonic())
    assert fallback_chain_allowed(ctx, "transport_unavailable", episode, usage, primary_acting=primary_acting) is False
    # After a failed walk, the acting route's own row decides, not the last candidate's.
    usage["_acting_route_failure"] = {"not_dispatched_provider": "", "operation_id": "", "provider_code": ""}
    assert engine_unanswered(usage) is False
    assert fallback_chain_allowed(ctx, "transport_unavailable", None, usage, primary_acting=primary_acting) is True


@pytest.mark.parametrize("row", [
    _daemon_row(operation_id="op-1"),  # an accepted operation: its loss is the rejoin/unknown rail's
    _daemon_row(provider_code="transport_not_delivered"),  # the engine's own receipt
    _daemon_row(not_dispatched_provider=""),  # untyped
    _daemon_row(provider_code="model_capacity_unavailable"),
])
def test_only_every_typed_fact_together_is_the_silent_daemon(row):
    usage = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": row}
    assert engine_unanswered(usage) is False


def test_post_create_unknown_and_its_rejoin_keep_their_own_rails():
    """A daemon code on an unknown-outcome row changes nothing: the kind's own rules (a readable operation is only
    rejoined; an eligible one walks from its open episode) decide exactly as without the row."""
    for pending, held in ((None, False), ({"same_operation_recoverable": True}, False), (None, True)):
        verdicts = []
        for row in (_daemon_row(operation_id="op-1"), _daemon_row(), None):
            usage = {"_last_llm_error_kind": "provider_outcome_unknown",
                     **({"_last_llm_failure": row} if row else {}),
                     **({"_pending_transport_outcome": pending} if pending else {}),
                     **({RESTORED_UNKNOWN_ROUND_KEY: {"round_id": "r"}} if held else {})}
            ctx = _ctx(usage)
            assert engine_unanswered(usage) is False
            verdicts.append((fallback_chain_allowed(ctx, "provider_outcome_unknown", None, usage),
                             fallback_chain_allowed(ctx, "provider_outcome_unknown",
                                                    TransportWaitEpisode(started_monotonic=time.monotonic()), usage)))
        assert verdicts[0] == verdicts[1] == verdicts[2]


def _tools(usage, deadline_at=None):
    return SimpleNamespace(_ctx=SimpleNamespace(task_metadata={"deadline_at": deadline_at} if deadline_at else {},
                                                _accumulated_usage=usage, task_attempt=1))


def _step(tmp_path, episode, usage, notes, deadline_at=None, error_kind="transport_unavailable"):
    return transport_wait_step(episode, tools=_tools(usage, deadline_at), error_kind=error_kind, drive_root=None,
                               drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
                               emit_progress=lambda text, *, incident=None: notes.append(text),
                               incoming_messages=None, owner_msg_seen=None)


def test_periodic_note_words_the_unsent_request_and_the_kept_model(tmp_path, monkeypatch):
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda _sec, _wake: False)
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    now = time.monotonic()  # no defined zero (on a fresh Linux VM, its uptime): the last note lies long before now
    episode = TransportWaitEpisode(started_monotonic=now - 180, note_due=True,
                                   engine_unanswered=True, redials=4)
    assert _step(tmp_path, episode, usage, notes) is True
    assert notes == ["🌐 Still waiting for the local Claudexor engine — 3 min elapsed, 4 retries; the latest request "
                     "was not sent; the work keeps its model; will resume automatically."]


def test_reconcile_rewords_the_episode_from_each_redials_own_failure(tmp_path):
    """Entered on a silent daemon, a redial that now reaches the engine and fails as a transport outage words the
    next notes as that outage (the gate then opens the walk); the elapsed clock stays the episode's."""
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    ctx = _ctx(usage)
    episode = reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable",
                                       drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
                                       emit_progress=lambda text, *, incident=None: notes.append(text))
    assert episode.engine_unanswered is True and "Claudexor engine is not answering" in notes[0]
    usage["_last_llm_failure"] = _daemon_row(provider_code="transport_not_delivered", operation_id="op-1")
    assert reconcile_transport_wait(episode, ctx, msg_present=False, error_kind="transport_unavailable",
                                    drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
                                    emit_progress=notes.append) is episode
    assert episode.engine_unanswered is False and len(notes) == 1


@pytest.mark.parametrize("later", ["dispatched_unknown", "received_refusal"])
def test_a_later_dispatch_or_refusal_clears_the_engine_words(tmp_path, monkeypatch, later):
    """Entered on a silent daemon, a redial that crosses create and loses its answer (an eligible new attempt) or
    meets a received refusal under a declared primary wait is no unsent request: the episode keeps its clock and
    takes that cause's own words, never "not sent", "the local Claudexor engine" or "keeps its model"."""
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda _sec, _wake: False)
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    ctx = _ctx(usage)
    ctx.route_wait_on_primary = later == "received_refusal"
    say = dict(drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
               emit_progress=lambda text, *, incident=None: notes.append(text))
    episode = reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable", **say)
    assert episode.engine_unanswered is True
    kind = "provider_outcome_unknown" if later == "dispatched_unknown" else "rate_limit"
    usage.update(_last_llm_error_kind=kind, _last_llm_failure=_daemon_row(operation_id="op-1"),
                 **({"_pending_transport_outcome": {"operation_id": "op-1", "physical_attempt_id": "pa-2"}}
                    if later == "dispatched_unknown" else {}))
    assert reconcile_transport_wait(episode, ctx, msg_present=False, error_kind=kind, **say) is episode
    assert (episode.wait_cause, episode.engine_unanswered) == (kind, False)
    if later == "dispatched_unknown":  # the unknown rail's own custody and words
        assert episode.outcome_custody["operation_id"] == "op-1"
        assert notes[-1].startswith("🌐 Provider connection was lost after dispatch.")
    episode.note_due = True
    assert _step(tmp_path, episode, usage, notes, error_kind=kind) is True
    waiting_for = "a provider connection" if later == "dispatched_unknown" else "the primary provider"
    assert notes[-1] == f"🌐 Still waiting for {waiting_for} — 0 min elapsed, 0 redials; will resume automatically."


def test_a_granted_continuation_met_by_the_silent_daemon_takes_the_engine_words(tmp_path):
    """The new attempt after an unknown outcome released at the silent daemon: the same episode words it as the
    engine's ($0, kept model) while the earlier attempt's custody stays; the walk stays closed."""
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    ctx = _ctx(usage)
    episode = TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=time.monotonic(),
                                   continuation_granted=True, outcome_custody={"operation_id": "op-1"})
    assert reconcile_transport_wait(episode, ctx, msg_present=False, error_kind="transport_unavailable",
                                    drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
                                    emit_progress=lambda text, *, incident=None: notes.append(text)) is episode
    assert (episode.wait_cause, episode.engine_unanswered, episode.outcome_custody) == (
        "transport_unavailable", True, {"operation_id": "op-1"})
    assert notes == ["🌐 The new attempt could not reach the provider — waiting and redialing automatically "
                     "(that attempt was $0)."]
    assert fallback_chain_allowed(ctx, "transport_unavailable", episode, usage) is False


def test_an_accepted_operation_ends_the_engine_wait_for_its_rejoin(tmp_path):
    """An accepted operation that may still finish is only rejoined: the engine episode ends, no walk dials over it
    and no new wait opens (the post-create rails exactly as without the daemon history)."""
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    ctx = _ctx(usage)
    say = dict(drive_logs=tmp_path, task_id="t-ew", model=PRIMARY,
               emit_progress=lambda text, *, incident=None: notes.append(text))
    episode = reconcile_transport_wait(None, ctx, msg_present=False, error_kind="transport_unavailable", **say)
    usage.update(_last_llm_error_kind="provider_outcome_unknown", _last_llm_failure=_daemon_row(operation_id="op-1"),
                 _pending_transport_outcome={"operation_id": "op-1", "same_operation_recoverable": True})
    assert reconcile_transport_wait(episode, ctx, msg_present=False, error_kind="provider_outcome_unknown", **say) is None
    assert fallback_chain_allowed(ctx, "provider_outcome_unknown", None, usage) is False
    assert reconcile_transport_wait(None, ctx, msg_present=False, error_kind="provider_outcome_unknown", **say) is None
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["phase"], row.get("detail", "")) for row in rows if row.get("type") == "network_wait"] == [
        ("entered", ""), ("ended", "error_kind_changed:provider_outcome_unknown")]
    assert len(notes) == 1  # the entry note; a managed task's ended row speaks for itself


def test_an_engine_terminal_after_an_earlier_walk_claims_no_untried_model(env, tmp_path, monkeypatch):
    """A live engine's receipt legally walks; the silent daemon that follows waits on the model. Its terminal names
    the unsent last request and claims nothing about which models were tried or which one the work ended on."""
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    llm, notes = _Routes(env.root, {PRIMARY: [_receipt] * 3 + [_prepare_failure], F1: [_typed_transport_exc]}), []
    # The owner deadline passes with the first silent-daemon redial: the managed wait ends on that rail.
    monkeypatch.setattr(loop_transport, "task_deadline_epoch",
                        lambda _tools: time.time() - 60 if llm.sent.count(PRIMARY) >= 4 else None)
    text, _usage, _registry = _run(tmp_path, llm, notes)
    assert llm.sent == [PRIMARY] * 3 + [F1, PRIMARY]  # the receipt's walk; the silent daemon's redial walks no more
    assert any(note.startswith("⚡ Fallback: ") for note in notes)
    assert text.startswith("⚠️ The local Claudexor engine did not answer: the last request was not sent ($0 for it), "
                           "and the work ended after ")
    assert "no other model" not in text and "selected model" not in text


def test_an_owner_deadline_ends_the_wait_with_engine_words(tmp_path):
    usage, notes = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}, []
    past = (datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(minutes=5)).isoformat()
    episode = TransportWaitEpisode(started_monotonic=time.monotonic() - 60, engine_unanswered=True, wait_iterations=1)
    assert _step(tmp_path, episode, usage, notes, deadline_at=past) is False and notes == []  # the terminal says it
    text = provider_terminal_fallback_text(usage, is_context_overflow=False, is_transport_wait=True, waited_sec=0.0,
                                   is_deadline_exhausted=False)
    assert text.startswith("⚠️ The local Claudexor engine did not answer: the last request was not sent ($0 for it), "
                           "and the work ended without completing.")
    assert "Any files written so far are preserved." in text


@pytest.mark.parametrize("control", ["stop", "wrap_up"])
def test_stop_during_the_wait_names_the_silent_engine(control):
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN

    reason = REASON_OWNER_STOPPED_DIRECT_TURN if control == "stop" else REASON_OWNER_REQUESTED_FINALIZATION
    usage = {"_last_llm_error_kind": "transport_unavailable", "_last_llm_failure": _daemon_row()}
    text = provider_terminal_fallback_text(usage, is_context_overflow=False, is_transport_wait=True, waited_sec=120.0,
                                   is_deadline_exhausted=False, control_reason=reason, wait_cause="transport_unavailable")
    action = "Stop" if control == "stop" else "Wrap up"
    assert text == (f"⚠️ The owner requested {action} while the local Claudexor engine was not answering. "
                    "The wait ended after 2.0 min; No new summary request was sent. Any files written so far are preserved.")


@pytest.mark.parametrize("earlier", [False, True])
@pytest.mark.parametrize("state", ["reserved", "dispatched", "settled"])
def test_unsent_notice_counts_only_earlier_sends(env, tmp_path, monkeypatch, state, earlier):
    from dataclasses import replace

    primary = "claudexor::codex=gpt-6-astra"
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=primary, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    error = _prepare_failure("model_request_invalid")
    error.physical_attempt_capture = replace(error.physical_attempt_capture, state=state, model=primary)

    def refuse():
        error.ledger_attempt_ids = [error.physical_attempt_capture.attempt_id]
        if earlier:
            first = ua.record_received_attempt(ua.AttemptRequest(model=primary, provider="claudexor", drive_root=tmp_path),
                                               {"prompt_tokens": 20}, cost_usd=.12)
            error.ledger_attempt_ids.insert(0, first.attempt_id)
        return error

    llm = _Routes(env.root, {primary: [refuse, None]})
    _, usage, _ = _run(tmp_path, llm, [])
    assert llm.sent == [primary] and usage["_last_llm_failure"]["ledger_attempt_ids"] == error.ledger_attempt_ids
    failure = usage["_last_llm_failure"]
    assert failure["provider_not_dispatched"] and failure["attempt_custody_state"] == state
    assert bool(failure.get("recovery_call_has_unreleased_attempt")) is earlier
    notice = usage["terminal_provider_notice"]
    assert ("already closed" if state == "settled" else "reservation is still open") in notice
    assert ("earlier request" in notice) is earlier


@pytest.mark.parametrize("state", ["dispatched", "unresolved"])
def test_engine_non_delivery_is_not_a_send_but_keeps_earlier_sends(state):
    from ouroboros.transport_custody import sent_in_round

    last = {"round_id": "task:round:2", "attempt_custody_state": state, "provider_not_dispatched": True}
    usage = {"execution_id": "task", "llm_call_refs": [last]}
    assert not sent_in_round(usage, 2)
    usage["llm_call_refs"].insert(0, {"round_id": last["round_id"], "attempt_custody_state": "settled"})
    assert sent_in_round(usage, 2)
    usage["llm_call_refs"].pop(0)
    last["recovery_call_has_unreleased_attempt"] = True
    assert sent_in_round(usage, 2)


def test_accepted_fallback_with_a_hold_does_not_claim_it_ended_before_dispatch():
    failure = {"attempt_not_released": True, "engine_accepted": True, "presend_guidance": "Reservation still open."}
    words = loop_transport.fallback_last_attempt_words({"_last_llm_failure": failure}, F1)
    assert "before dispatch" not in words and failure["presend_guidance"] in words


@pytest.mark.parametrize("state", ["reserved", "dispatched", "unresolved"])
@pytest.mark.parametrize("replacement", ["size", "cleared", "other"])
def test_open_attempt_fences_the_round_after_failure_replacement(env, tmp_path, monkeypatch, state, replacement):
    from ouroboros.loop_round_limits import _record_presend_fit_refusal

    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=PRIMARY, OUROBOROS_MODEL_FALLBACKS=F1, OPENAI_API_KEY="key")
    llm = _Routes(env.root, {})
    call = loop_mod._call_round_model

    def refuse(ctx):
        if ctx.active_model != PRIMARY:
            return call(ctx)
        usage = ctx.accumulated_usage
        _, rid = loop_llm_call._init_call_round_usage(usage, ctx.round_idx)
        row = _daemon_row(model="claudexor::codex=first", round_id=rid, round=ctx.round_idx,
                          failure_code="transport_unavailable", provider_not_dispatched=True,
                          physical_attempt_id="old", attempt_custody_state=state)
        usage.setdefault("llm_call_refs", []).append(row)
        usage.update(_last_llm_error_kind="provider_error", _last_llm_failure=row)
        if replacement == "size":
            _record_presend_fit_refusal(ctx, {})
        elif replacement == "cleared":
            usage.pop("_last_llm_failure")
        else:
            usage["_last_llm_failure"] = {"model": PRIMARY, "failure_code": "provider_error"}
        return None, 0., "nano"

    if replacement != "size":
        monkeypatch.setattr(loop_mod, "_fallback_chain_allowed", lambda *a, **kw: False)  # isolate forced recap
    monkeypatch.setattr(loop_mod, "_call_round_model", refuse)
    _run(tmp_path, llm, [])
    assert not llm.sent


@pytest.mark.parametrize("ending", ["round_limit", "wrap_up"])
@pytest.mark.parametrize("same_time", [False, True])
def test_forced_reply_binds_the_owners_switch_during_engine_wait(main_call, monkeypatch, busy_release, ending, same_time):
    from ouroboros import llm_claudexor as transport, loop_routes
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros.transport_custody import engine_hold
    from tests._native_model_testing import A, B, MODEL, SIBLING, _says, _scripted_round

    ctx, gateway, waiter, *_ = main_call
    root, task = ctx.drive_root, ctx.task_id
    _, _, workers = _install_queue(root, monkeypatch)
    workers.RUNNING[task] = {"attempt": 1, "lead": {"model": MODEL, "use_local": False, "basis": "main"},
                             "task": {"id": task, "type": "task", "chat_id": 7, "root_task_id": task,
                                      "drive_root": str(root), "metadata": {}}}
    if ending == "round_limit":
        monkeypatch.setattr(loop_mod, "_resolve_loop_max_rounds", lambda _: 0)
    else:
        early = loop_mod._maybe_early_finalize
        monkeypatch.setattr(loop_mod, "_maybe_early_finalize", lambda limit, tools, controls, **kw:
                            early(limit, tools, {"finalize_now": REASON_OWNER_REQUESTED_FINALIZATION}, **kw))

    probes = []

    def ensure(**kwargs):
        probes.append(True)
        tool = waiter.tool_context
        if len(probes) == 1:
            owner_model.request(task, {"request_id": "press", "action": "set", "model": SIBLING, "use_local": False})
            if same_time:
                stamp = owner_model.read_current(tool)["owner_model"]["receipts"]["press"]["decided_at"]
                loop_routes.note_owner_choice(tool._accumulated_usage, SIBLING, False, ts=stamp)
                tool._owner_model_applied_id = "earlier"
            raise ClaudexorUnavailable("daemon_busy", "busy", status_code=503)
        return gateway

    monkeypatch.setattr(transport, "ensure_owned_gateway", ensure)
    run = _scripted_round(main_call, monkeypatch, [], {A: [_says(A)], B: [_says(B)]})
    assert run.models == [B] and run.text == B
    assert waiter.tool_context._owner_model_applied_id == "press"
    assert busy_release == [engine_hold(run.usage, 1)["physical_attempt_id"]]
    assert len(gateway.creates) == 1


@pytest.mark.parametrize("wake", ["owner_model", "route_moved"])
def test_old_choice_cannot_move_a_held_forced_reply(env, tmp_path, monkeypatch, wake):
    from dataclasses import replace
    from ouroboros import loop_routes

    primary = "claudexor::codex=gpt-6-astra"
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=primary, OPENAI_API_KEY="key")
    monkeypatch.setattr(loop_mod, "_resolve_loop_max_rounds", lambda _: 0)

    def interrupted():
        tool = model_wait.current_model_wait().tool_context
        loop_routes.note_owner_choice(tool._accumulated_usage, F1, False)
        tool._owner_model_applied_id = "earlier"
        if wake == "route_moved":
            # An earlier interruption left the hold. A passive move itself must settle before rebind.
            usage = tool._accumulated_usage
            usage.setdefault("llm_call_refs", []).append(_daemon_row(
                model=primary, round=1, round_id=f"{usage['execution_id']}:round:1",
                physical_attempt_id="held", attempt_custody_state="reserved"))
            monkeypatch.setattr(route_choice, "round_route", lambda *a, **kw: (F1, False))
            return model_wait.ModelWaitInterrupted(wake)
        monkeypatch.setattr(owner_model, "read_current", lambda _: {
            "owner_model": {"request_id": "earlier", "action": "set"}, "metadata": {"model": F1}})
        tool.active_model_override = F1
        first = _prepare_failure()
        first.physical_attempt_capture = replace(first.physical_attempt_capture, state="reserved")
        return model_wait.ModelWaitInterrupted(wake, cause=first)

    llm = _Routes(env.root, {primary: [interrupted]})
    _, usage, registry = _run(tmp_path, llm, [])
    assert registry._ctx.active_model == F1 and llm.sent == [primary]
    assert "chosen_model" not in usage["llm_call_refs"][0]


def _check_held_exit(text, usage, trace, reason, *, control=None):
    from ouroboros.outcomes import derive_loop_outcome
    from ouroboros.transport_custody import engine_hold

    assert text == "Saved answer." and engine_hold(usage, 1)
    assert "lost answer" not in (usage.get("terminal_host_notice") or "")
    assert not usage.get("_pending_transport_outcome")
    assert (usage["execution_status"], usage["reason_code"]) == ("failed", reason)
    forced = trace["forced_finalization"]
    assert forced["reason_code"] == reason
    if control:
        assert forced["control_reason"] == control
    outcome = derive_loop_outcome(text, usage, trace)
    assert outcome["reason_code"] == reason and outcome["final_text"] == text
    execution = outcome["outcome_axes"]["execution"]
    assert (execution["status"], execution["reason_code"]) == ("best_effort", reason)


@pytest.mark.parametrize("state", ["dispatched", "unresolved"])
def test_deadline_does_not_prepare_a_recap_over_an_unreleased_attempt(tmp_path, monkeypatch, state):
    from dataclasses import replace
    from ouroboros import loop_round_limits as limits
    from tests.test_delivery_forced_finalization import _forced_test_context

    error = _prepare_failure()
    error.physical_attempt_capture = replace(error.physical_attempt_capture, state=state)
    usage = {"execution_id": "e"}
    loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
        task_id="t", task_type="task", execution_id="e", round_id="e:round:1", llm_call_id="c",
        round_idx=1, attempt=0, model=error.physical_attempt_capture.model, request_ref=None,
        drive_logs=tmp_path, event_queue=None, accumulated_usage=usage))
    loop, registry, ctx, trace = _forced_test_context(tmp_path, usage=usage)
    ctx.round_idx = 1
    loop._replace_delivery_candidate(registry, ctx, trace, "Saved answer.", control="replace")
    monkeypatch.setattr(limits, "local_deadline_remaining", lambda *_: 1)
    monkeypatch.setattr(limits.task_pacing, "effective_finalization_reserve_sec", lambda _: 10)
    monkeypatch.setattr(loop, "_forced_final_answer", lambda *a, **kw: pytest.fail(kw["reason_code"]))
    result = limits._maybe_deadline_local_finalize(ctx, registry)
    assert result is not None
    _check_held_exit(*result, "deadline_local")


@pytest.mark.parametrize("settings", [False, True])
def test_choice_is_for_the_current_hold_only(settings):
    from ouroboros import loop_routes as routes

    usage = {"execution_id": "e", "llm_call_refs": []}
    row = _daemon_row(round=1, round_id="e:round:1", physical_attempt_id="a", attempt_custody_state="reserved")
    source = routes.FOLLOWED_MOVES_KEY if settings else routes.OWNER_CHOICES_KEY

    def refused(number):
        return routes.send_refused(usage, F1, False, "main", None, number, lambda: False)

    usage["llm_call_refs"].append(dict(row))
    routes.note_owner_choice(usage, F1, False, ts="2027-01-01T10:00:00+00:00", kept=source)  # two choices can share one clock tick
    assert not refused(1)
    usage["llm_call_refs"].append(dict(row, round=2, round_id="e:round:2", physical_attempt_id="b"))
    assert refused(2)
    routes.note_owner_choice(usage, F1, False, ts="2027-01-01T10:00:01+00:00", kept=source)
    assert not refused(2)


def test_unsent_redial_matches_model_identity_across_account_bindings():
    from ouroboros.loop_routes import send_refused

    row = _daemon_row(model="claudexor@default::codex=exact-model", requested_profile="old",
                      round=1, round_id="e:round:1", physical_attempt_id="a", attempt_custody_state="reserved")
    usage = {"execution_id": "e", "llm_call_refs": [row]}
    owner = SimpleNamespace(overrides={"main": {"model_account_override": "new"}})
    assert not send_refused(usage, "claudexor::codex=exact-model", False, "main", owner, 1, lambda: False)


@pytest.mark.parametrize(("stop", "reason"), [
    ("execution", "deadline_local"), ("deadline", "finalization_grace"), ("absolute_ceiling", "finalization_grace"),
    ("budget", "budget_exhausted"), ("soft_limit", "budget_exhausted"),
])
def test_automatic_finalizers_buy_no_summary_and_report_no_loss(env, tmp_path, monkeypatch, stop, reason):
    from ouroboros import loop_budget, task_pacing

    primary = "claudexor::codex=gpt-6-astra"
    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL=primary)
    early = loop_mod._maybe_early_finalize
    control = stop if reason == "finalization_grace" else None

    def held(limit, tools, controls, **kwargs):
        usage = limit.accumulated_usage
        _, rid = loop_llm_call._init_call_round_usage(usage, limit.round_idx)
        row = _daemon_row(model=primary, round=limit.round_idx, round_id=rid, physical_attempt_id="held",
                          attempt_custody_state="unresolved", failure_code="transport_unavailable")
        usage.setdefault("llm_call_refs", []).append(row)
        loop_mod._replace_delivery_candidate(tools, limit, limit.llm_trace, "Saved answer.", control="replace")
        if stop == "execution":
            tools._ctx.task_metadata = {"execution_timeout_sec": 30}
            tools._ctx.model_wait_context.task.update(tools._ctx.task_metadata)
            left = model_wait.explicit_execution_window_remaining(tools._ctx)
            assert 0 < left < task_pacing.effective_finalization_reserve_sec(tools._ctx)
            assert limit.deadline_ts is None
        elif control:
            controls["finalize_now"] = control
        elif stop == "budget":
            return loop_mod._check_budget_limits(limit, 0.0)
        else:
            kwargs["cost_ceiling"] = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_EXHAUSTED_SOFT_LAND)
        return early(limit, tools, controls, **kwargs)

    monkeypatch.setattr(loop_mod, "_maybe_early_finalize", held)
    monkeypatch.setattr(loop_budget, "_next_round_pays", lambda _: True)
    monkeypatch.setattr(loop_mod, "_prepare_forced_prompt", lambda *a: pytest.fail("prepared summary"))

    def unexpected(**kwargs):
        pytest.fail(f"unexpected request to {kwargs['model']} with {len(kwargs.get('tools') or [])} tools")

    llm = _Routes(env.root, {})
    llm.chat = unexpected
    _check_held_exit(*_run(tmp_path, llm, [], with_trace=True), reason, control=control)


@pytest.mark.parametrize("saved", ["", "Last visible progress."])
def test_held_grace_without_a_selected_answer_keeps_the_supervisor_reason(tmp_path, monkeypatch, saved):
    from ouroboros.outcomes import derive_loop_outcome
    from tests.test_delivery_forced_finalization import _forced_test_context

    row = _daemon_row(round=2, round_id="e:round:2", physical_attempt_id="held", attempt_custody_state="reserved")
    loop, registry, limit, _ = _forced_test_context(tmp_path, usage={
        "execution_id": "e", "llm_call_refs": [row], "execution_status": "infra_failed", "reason_code": "llm_api_error"})
    if saved:
        limit.messages.append({"role": "assistant", "content": saved})
    monkeypatch.setattr(loop, "_forced_final_answer", lambda *a, **kw: pytest.fail("paid summary"))
    result = loop._maybe_early_finalize(limit, registry, {"finalize_now": "absolute_ceiling"})
    text, usage, trace = result
    assert text == (saved or "⚠️ The task reached its maximum running time; finalization grace produced no answer.")
    assert usage["execution_status"] == "failed" and usage["reason_code"] == "finalization_grace"
    assert trace["forced_finalization"]["control_reason"] == "absolute_ceiling"
    assert derive_loop_outcome(*result)["outcome_axes"]["execution"]["status"] == "failed"

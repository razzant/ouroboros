"""#1729 / #1730: the stored work of a historical idle-timeout retry keeps Pause, Resume and saved work.

No runtime producer kills silent work or mints a retry now (#1376); the reaper only ends hard
bounds. A pre-upgrade retry still lives in stored results and restored queue rows: a new-ID
successor of a root, a same-id successor of a child, or the same id held as pause intent over a
seed that saved nothing (``tests._silence_reaper_support``). The real readers run: API admission
and assignment, saved work, the owner Pause through the agent handler
(``enter_owner_pause``/``request_pause``), the Resume grant and its consumption, assignment
(``_claim_worker_launch``/``launch_admission``) and the actual worker loader or a real
tool-registry launch. Doubled: OS processes, model calls and the worker queue's ``put``.

The contract (owner 8 Oct quiz 1b1a2d93, 13 Oct G4 release), for that stored work:
- pause intent never dispatches by itself; the owner's Resume starts only what was saved, or the
  root's request, and refuses over an effect of unknown outcome; a member names cancel or a new run;
- a Pause on the visible retry is its LOGICAL root's tree Pause: every launch gate agrees, the
  exact grant stays on the physical row, one owner Resume releases it, siblings are not selected;
- only the current attempt of a retry chain acts for its root.
"""
from __future__ import annotations

import json
import queue as queue_lib
import queue as stdqueue
import threading
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from ouroboros import agent, budget_pause
from ouroboros import working_checkpoint as wc
from ouroboros.owner_pause import OwnerPauseRefused, launch_admission, member_fence, read_fence, root_actor
from ouroboros.task_results import load_task_result
from supervisor import queue, workers
from supervisor.events_budget import budget_hold_fact, install_exact_budget_pause
from supervisor.owner_pause_control import request_owner_pause
from tests import test_execution_clock_resume_handover as handover
from tests._budget_pause_exact_helpers import _loop_ctx
from tests.test_execution_clock_resume_handover import (  # noqa: F401
    MARK,
    ProcessLost,
    _admit,
    _attempt_ctx,
    _dispatch_one,
    _fresh_plan,
    _granted_after_capacity,
    _loop_once,
    _save_first_attempt,
    _supervisor_events,
    _working_then_paused,
    clock,
)
from tests.test_project_hold_recovery import worker
from tests.test_resume_handover import _DeadProcess as _HandoverProcess
from tests.test_swarm_host_admission import host  # noqa: F401
from tests.worker_pool_support import affirm_ready
from tests._silence_reaper_support import historical_timeout_retry, historical_unsaved_pause_hold



class _WorkerDied(BaseException):
    """The worker is lost after its durable pausing seed and before its continuation source."""


class _DeadProcess(_HandoverProcess):
    """The public pool's death proof includes the Process exit code."""
    @property
    def exitcode(self):
        return None if self.alive else -9


@pytest.fixture
def reaper(host, monkeypatch):  # noqa: F811
    """The reaper's OS doubles; the queue's admission latch keeps its production identity."""
    # ``queue.init`` clears ONE latch map in place that queue and task_lifecycle share; the shared
    # host fixture rebinds only the queue's name, which would hide the enqueue latch.
    monkeypatch.setattr("supervisor.task_lifecycle.BUDGET_ROOT_FENCES", queue.BUDGET_ROOT_FENCES)
    monkeypatch.setattr("supervisor.task_lifecycle.CANCELLED_ROOT_FENCES", {})
    real_metadata = handover._metadata
    monkeypatch.setattr(handover, "_metadata", lambda task: {**real_metadata(task), **{
        key: task[key] for key in ("root_task_id", "original_task_id", "timeout_retry_from") if task.get(key)}})
    jobs = stdqueue.Queue()
    monkeypatch.setattr(queue, "_reap_queue", jobs)
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(workers, "respawn_worker", lambda *_a, **_k: None)
    monkeypatch.setattr(workers, "QUEUE_MAX_RETRIES", 3)
    monkeypatch.setattr(queue, "QUEUE_MAX_RETRIES", 3, raising=False)
    monkeypatch.setattr(queue, "reconstruct_task_cost", lambda *_a, **_k: {
        "cost_accounting_status": "available", "cost_final": True})

    def arm():
        """The busy slot's process becomes a double the reaper's kill marks dead."""
        process = _DeadProcess()
        workers.WORKERS[0].proc = process
        monkeypatch.setattr("supervisor.worker_pool_lifecycle.kill_worker_tree", lambda pid, **_k: process.kill(pid))
        return jobs

    return SimpleNamespace(arm=arm, jobs=jobs)


def _successors(host):  # noqa: F811
    return [t for t in host.pending if t.get("timeout_retry_from") and t.get("id") != t.get("timeout_retry_from")]


def _assign(host, monkeypatch):  # noqa: F811
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    return sent


def _consumed(host, monkeypatch, clock):  # noqa: F811
    """Attempt 2 was Paused by the owner, Resumed, and its loop consumed the grant."""
    fresh = _fresh_plan(monkeypatch)
    pause = _working_then_paused(host, monkeypatch, clock, None, fresh)
    resumed = _granted_after_capacity(host, monkeypatch, clock, pause)
    return fresh, pause, resumed


def _handler_pause(host, ctx, limit, task, *, request_id, rail="owner", first_boundary=False):  # noqa: F811
    """A real boundary meets a Pause; the agent handler writes the exact pause and the
    supervisor's park never runs (its event is lost with the stalled worker). ``first_boundary``:
    the Pause meets the attempt before its first tool batch, so it never produced a checkpoint."""
    if first_boundary:
        limit.round_idx, limit.budget_tail = 0, "no_tool"
        limit.messages = [{"role": "user", "content": "do it"}]
    else:
        limit.round_idx, limit.budget_tail = 31, "tool"
        limit.messages = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": MARK}]
        wc.save_round(limit, "post_batch")
    if rail != "owner":
        with pytest.raises(budget_pause.BudgetPauseRequested):
            budget_pause.request_pause(limit, rail=budget_pause.RAIL_GLOBAL_EXHAUSTED,
                                       scope=rail, reason_text="money gone", root_task_id="held")
        budget_pause.end_dispatch_fence("held")
        return budget_pause.budget_pause_row(host.root, "held")
    assert request_owner_pause("held", request_id=request_id)["ok"]
    owner = object.__new__(agent.OuroborosAgent)
    owner.env = agent.Env(repo_dir=host.root, drive_root=host.root)
    owner.tools = SimpleNamespace(_ctx=ctx)
    owner._owner_message_admission_lock = threading.RLock()
    owner._incoming_messages = queue_lib.Queue()
    owner._event_queue = None
    owner._emit_live_log = lambda *a, **k: None
    owner._start_task_heartbeat_loop = lambda *a: None

    def prepare(*_args):
        budget_pause.enter_owner_pause(limit)
        pytest.fail("the owner pause did not park")

    owner._prepare_task_context = prepare
    owner._handle_task_scoped(task)
    budget_pause.end_dispatch_fence("held")
    return budget_pause.budget_pause_row(host.root, "held")


# --- B4: a historical pause intent over a seed that saved nothing --------------------------------

def _pause_at_a_boundary(host, monkeypatch, fresh, ctx, limit, task, rail, *, seedless,  # noqa: F811
                         first_boundary=False):
    """The handler's Pause; ``seedless``: the worker is lost after the durable seed, before its source."""
    ctx.active_model, ctx.context_fit_plan = fresh.model, fresh
    monkeypatch.setattr(budget_pause, "_HOLD_POLL_SEC", 0.0)
    with monkeypatch.context() as fault:
        if not seedless:
            _handler_pause(host, ctx, limit, task, request_id=f"pause-{rail}", rail=rail)
            return budget_pause.budget_pause_row(host.root, "held")

        def die(*_a, **_k):
            raise _WorkerDied

        fault.setattr(budget_pause, "_exact_continuation_row", die)
        with pytest.raises(_WorkerDied):
            _handler_pause(host, ctx, limit, task, request_id=f"pause-{rail}", rail=rail,
                           first_boundary=first_boundary)
        budget_pause.end_dispatch_fence("held")
    return budget_pause.budget_pause_row(host.root, "held")


def _first_attempt_seed(host, monkeypatch, rail, *, first_boundary=False, before_pause=None):  # noqa: F811
    fresh = _fresh_plan(monkeypatch)
    _admit(host, None)
    task = _dispatch_one(host, monkeypatch)
    ctx, limit, _waiter = _attempt_ctx(host, task, monkeypatch, attempt=1)
    if before_pause is not None:
        before_pause()
    return fresh, _pause_at_a_boundary(host, monkeypatch, fresh, ctx, limit, task, rail, seedless=True,
                                       first_boundary=first_boundary)


def _latch_pending_pauses(host, monkeypatch):  # noqa: F811
    """Every owner Pause here meets the root's busy launch lock: the real public ``latch_pending``
    answer leaves only the durable fence, no queue latch (another thread holds the real lock)."""
    from tests.test_acceptance_fence_cold_resume import _pause_with_latch_pending

    monkeypatch.setattr(f"{__name__}.request_owner_pause", lambda task_id, request_id: _pause_with_latch_pending(
        host, monkeypatch, task_id, request_id))


@pytest.mark.parametrize("latch", ["latched", "latch_pending"])
def test_a_historical_pause_intent_over_an_unsaved_seed_waits_for_the_owners_resume(  # noqa: F811
        host, monkeypatch, clock, reaper, latch):  # noqa: F811
    """``latch_pending``: the owner's Resume completes the missing latch from the closed fence its
    held-selection observation revalidated, as a replay of that Pause would, and releases the root
    alone; a child admitted meanwhile waits for explicit selection (Q9)."""
    from supervisor.events_budget import HOLD_UNSAVED_PAUSE

    if latch == "latch_pending":
        _latch_pending_pauses(host, monkeypatch)

    fresh, seed = _first_attempt_seed(host, monkeypatch, "owner", first_boundary=True)
    assert not wc.checkpoint_path(host.root, "held", 1).exists(), "its first boundary came before any save"
    assert ("held" in queue.BUDGET_ROOT_FENCES) is (latch == "latched")
    historical_unsaved_pause_hold(clock)
    assert not _successors(host) and "held" not in workers.RUNNING
    [held] = [t for t in host.pending if t["id"] == "held"]
    hold = budget_hold_fact(held)
    assert hold["reason"] == HOLD_UNSAVED_PAUSE and hold["pause_id"] == seed["pause_id"]
    assert hold["detail"].endswith("the owner's Resume starts it again from its request"), hold
    assert hold["pause_generation"] == seed["pause_generation"] and held["_attempt"] == 2
    assert "_budget_pause" not in held and "_working_recovery" not in held
    row = budget_pause.budget_pause_row(host.root, "held")
    assert {k: row.get(k) for k in ("state", "pause_id", "pause_generation", "task_attempt", "source_ref")} == {
        k: seed.get(k) for k in ("state", "pause_id", "pause_generation", "task_attempt", "source_ref")}
    stored = load_task_result(host.root, "held")
    assert (stored["status"], stored["reason_code"]) == ("scheduled", "owner_paused")
    # A child a delegate event drains now: the standing latch refuses it; without one it is admitted.
    admitted = queue.enqueue_task({"id": "child", "type": "task", "chat_id": 0, "text": "child work",
                                   "root_task_id": "held", "parent_task_id": "held", "depth": 1,
                                   "delegation_role": "subagent"})
    assert (admitted.get("_admission_blocked") == "root_owner_paused") is (latch == "latched"), admitted
    assert not _assign(host, monkeypatch), "pause intent never dispatches by itself"
    resumed = queue.resume_budget_paused_task("held")
    # The owner's own Resume of its Pause authorizes the next attempt, as for its held retry.
    assert resumed["ok"] and read_fence(host.root, "held")["state"] == "released", resumed
    assert "held" not in queue.BUDGET_ROOT_FENCES
    for queued_child in [t for t in host.pending if t["id"] == "child"]:
        assert budget_hold_fact(queued_child)["reason"] == "root_fence_lifted_pending_selection"
    sent = _assign(host, monkeypatch)
    assert [(t["id"], t["_attempt"]) for t in sent] == [("held", 2)], "Root Resume selects the root alone"
    started = _loop_once(host, monkeypatch, sent[0], plan=fresh)
    assert (started["kind"], started["round_idx"]) == ("none", None), "nothing saved, nothing fabricated"
    assert started["messages"][0]["content"] == "go", "the original prompt starts it again"


@pytest.mark.parametrize("latch", ["latched", "latch_pending"])
def test_an_unsaved_owner_intent_over_an_effect_of_unknown_outcome_stays_held(host, monkeypatch, clock,  # noqa: F811
                                                                             reaper, latch):
    """No checkpoint is not proof of no effect: the dead attempt's handed operation still holds it."""
    from ouroboros.owner_pause import operation_start, tool_handoff
    from supervisor.events_budget import HOLD_UNSAVED_PAUSE

    if latch == "latch_pending":
        _latch_pending_pauses(host, monkeypatch)

    def handed_and_lost():  # the attempt handed an operation whose outcome is unknown, then saved nothing
        source = SimpleNamespace(task_id="held", root_task_id="held", drive_root=host.root)
        with pytest.raises(TimeoutError):
            with tool_handoff(source, "external_write"):
                with operation_start(source):
                    raise TimeoutError("request sent, response unknown")

    _first_attempt_seed(host, monkeypatch, "owner", first_boundary=True, before_pause=handed_and_lost)
    historical_unsaved_pause_hold(clock)
    [held] = host.pending
    assert budget_hold_fact(held)["reason"] == HOLD_UNSAVED_PAUSE
    refused = queue.resume_budget_paused_task("held")
    assert refused["error"] == "owner_pause_effects_unsettled", refused
    assert [blocker["kind"] for blocker in refused["blockers"]] == ["tool_handoff"]
    assert not _assign(host, monkeypatch), "the original request is not started over an unknown effect"
    assert budget_hold_fact(held)["reason"] == HOLD_UNSAVED_PAUSE and read_fence(host.root, "held")
    # The refused Resume leaves the accepted Pause's latch complete, as that Pause's own replay would.
    assert queue.BUDGET_ROOT_FENCES["held"]["fence_id"] == read_fence(host.root, "held")["fence_id"]


def test_a_resume_refusal_past_twenty_unsettled_effects_carries_them_all(host, monkeypatch, clock,  # noqa: F811
                                                                         reaper):
    """The public Resume of an unsaved pause intent whose attempt left 21 delegated runs it started
    and an operation of unknown outcome refuses with every one of them, nothing cut at twenty: the
    owner's view reduces them to a few facts and a true remainder (web ``heldWorkFacts``)."""
    from ouroboros import delegate_custody as dc
    from ouroboros.gateway.tasks import api_task_resume
    from ouroboros.owner_pause import operation_start, tool_handoff
    from tests.test_continue_blocker_diagnostics import _http

    def started_then_lost():
        for n in range(21):
            assert dc.record_started(host.root, dc.RunCustody(
                run_id=f"run-{n:02d}", task_id="held", route_id="codex", model="leaf-model",
                snapshot_id=f"snap-{n:02d}", authority_source="active_workspace", ledger_root=str(host.root)))
        dc._CUSTODY.clear()
        source = SimpleNamespace(task_id="held", root_task_id="held", drive_root=host.root)
        with pytest.raises(TimeoutError):
            with tool_handoff(source, "external_write"):
                with operation_start(source):
                    raise TimeoutError("request sent, response unknown")

    _first_attempt_seed(host, monkeypatch, "owner", first_boundary=True, before_pause=started_then_lost)
    historical_unsaved_pause_hold(clock)
    status, refusal = _http(api_task_resume, "held")
    kinds = [b["kind"] for b in refusal.get("blockers") or []]
    assert status == 409 and refusal["error"] == "owner_pause_effects_unsettled", refusal
    assert len(kinds) > 20 and kinds.count("delegated_run") == 21 and "tool_handoff" in kinds, kinds
    assert not _assign(host, monkeypatch)


# --- B5: an owner Pause over a hung attempt -------------------------------------------------------

def _hung_first_attempt(host, monkeypatch, clock):  # noqa: F811
    _admit(host, None)
    first = _dispatch_one(host, monkeypatch)
    _save_first_attempt(host, first, monkeypatch, clock)
    workers.WORKERS[0] = SimpleNamespace(wid=0, busy_task_id="held", reaping=False, active_capacity=True)
    return first


def test_an_owner_paused_hung_root_keeps_one_held_retry_until_one_resume(host, monkeypatch, clock,  # noqa: F811
                                                                        reaper):
    from supervisor.events_budget import observe_held_budget_selection
    from supervisor.queue_transitions import _resume_unstarted_owner_paused_root

    _hung_first_attempt(host, monkeypatch, clock)
    first = request_owner_pause("held", request_id="hung")
    assert first["ok"] and first["root_task_id"] == "held"
    historical_timeout_retry(clock)  # stored before the upgrade, under the Pause it was taken in
    [retry] = _successors(host)
    assert queue.BUDGET_ROOT_FENCES["held"]["cause"] == "owner_pause"
    # Preservation, not dispatch: assignment skips it and its own launch gate reads the closed fence.
    assert not _assign(host, monkeypatch)
    with pytest.raises(OwnerPauseRefused):
        with launch_admission(SimpleNamespace(task_id=retry["id"], root_task_id="held", budget_drive_root=host.root)):
            pytest.fail("a launch under the accepted Pause")
    stale = observe_held_budget_selection(queue, retry["id"])
    resumed = queue.resume_budget_paused_task(retry["id"])
    assert resumed["ok"] and resumed["owner_pause_released"] and resumed["root_task_id"] == "held"
    assert read_fence(host.root, "held")["state"] == "released"
    assert not queue.resume_budget_paused_task(retry["id"])["ok"], "a replayed Resume is not a second release"
    # A newer Pause before its dispatch holds it again; the stale observation cannot release it.
    assert request_owner_pause(retry["id"], request_id="newer")["root_task_id"] == "held"
    assert not _assign(host, monkeypatch)
    with queue._queue_lock:
        row = next(t for t in host.pending if t["id"] == retry["id"])
        stale_resume = _resume_unstarted_owner_paused_root(
            queue, row, queue.BUDGET_ROOT_FENCES["held"], {**stale, "owner_pause_blockers": []})
    assert stale_resume == {"ok": False, "error": "selection_authority_changed"}
    assert queue.resume_budget_paused_task(retry["id"])["ok"]
    assert [t["id"] for t in _assign(host, monkeypatch)] == [retry["id"]]


# --- #1730: the Pause of a new-ID retry is its logical root's Pause ---------------------------------

def _ordinary_retry(host, monkeypatch, clock, reaper):  # noqa: F811
    """A root's historical new-ID retry; ``reaper`` keeps the shared latch identity its readers need."""
    _hung_first_attempt(host, monkeypatch, clock)
    historical_timeout_retry(clock)
    [retry] = _successors(host)
    return retry


def test_pause_of_a_queued_retry_fences_its_logical_root_and_one_resume_releases_it(host, monkeypatch, clock,  # noqa: F811
                                                                                   reaper):
    retry = _ordinary_retry(host, monkeypatch, clock, reaper)
    assert root_actor(host.root, "held", retry["id"]) and not root_actor(host.root, "held", "held-child")
    accepted = request_owner_pause(retry["id"], request_id="retry-pause")
    assert accepted["ok"] and (accepted["task_id"], accepted["root_task_id"]) == (retry["id"], "held")
    assert sorted(queue.BUDGET_ROOT_FENCES) == ["held"] and read_fence(host.root, "held")["state"] == "paused"
    assert not read_fence(host.root, retry["id"]), "no fence a launch gate would never read"
    assert not _assign(host, monkeypatch)
    resumed = queue.resume_budget_paused_task(retry["id"])
    assert resumed["ok"] and resumed["root_task_id"] == "held"
    assert [t["id"] for t in _assign(host, monkeypatch)] == [retry["id"]]


@pytest.mark.parametrize(("rail", "error"), [
    ("deadline", "deadline_passed"), ("lifetime", "lifetime_exhausted"),
    ("paid", "budget_still_exhausted"), ("global_read", "monetary_authority_unavailable"),
    ("root_cap", "root_hard_cap_exhausted"), ("group_zero", "root_hard_cap_exhausted"),
    ("tree_read", "root_accounting_unavailable"),
    ("update", "update_in_progress"), ("source_read", "selection_authority_changed"),
])
def test_queued_retry_checks_ordinary_resume_authority_before_accepting_a_start(host, monkeypatch, clock,  # noqa: F811
                                                                               reaper, rail, error):
    from ouroboros import delegate_custody as custody
    from ouroboros.task_store import patch_document
    from tests._owner_pause_ended_helpers import _pending, _resume

    _hung_first_attempt(host, monkeypatch, clock)
    if rail == "root_cap":
        from ouroboros import usage_accounting as ua

        scope = ua.UsageScope(drive_root=host.root, task_id="held", root_task_id="held",
                              root_limit_usd=None, billing_group_id="held", billing_group_limit_usd=None, source="test")
        with ua.usage_scope(scope):
            attempt = ua.reserve_attempt(ua.AttemptRequest(model="m", provider="openai", reservation_usd=5.0))
            ua.mark_dispatched(attempt)
            ua.settle_attempt(attempt, {"prompt_tokens": 1}, cost_usd=5.0, cost_final=True)
    _pending(host.root, "held", "lost", tree="held")  # The original worker sent the request before the pause.
    historical_timeout_retry(clock)
    [retry] = _successors(host)
    tid = retry["id"]
    assert request_owner_pause(tid, request_id="retry-with-lost-start")["ok"]
    choice, = _resume("mind", selected=tid)["acceptable_unknown"]
    row = next(item for item in host.pending if item["id"] == tid)

    def unreadable(*args, **kwargs):
        raise OSError("accounting unavailable")

    with monkeypatch.context() as fault:
        if rail == "deadline":
            fault.setitem(row["metadata"], "deadline_at", "1970-01-01T00:00:00Z")
        elif rail == "lifetime":
            fault.setitem(row, "execution_timeout_sec", 60)
            fault.setitem(row, "_execution_handoff_sec", 60)
        elif rail == "paid":
            fault.setitem(row["metadata"], "lead", {"source": "owner", "model": "openai/gpt-5.2", "use_local": False})
            fault.setattr("supervisor.state.budget_remaining", lambda *_a, **_kw: 0)
            fault.setattr("ouroboros.usage_admission.global_limit_refusals", lambda works, **_k: dict.fromkeys(works, True))  # its route pays
        elif rail == "global_read":
            fault.setattr("supervisor.state.budget_remaining", unreadable)
        elif rail == "root_cap":
            prior = load_task_result(host.root, "held", strict=True)
            patch_document(host.root, "held", lambda r: {**r, "billing_group": {
                "billing_group_id": "held", "billing_group_limit_usd": 5.0,
                "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "r1"}})
        elif rail == "group_zero":
            prior = load_task_result(host.root, "held", strict=True)
            patch_document(host.root, "held", lambda r: {**r, "billing_group": {
                "billing_group_id": "held", "billing_group_limit_usd": 0}})
        elif rail == "source_read":
            fault.setitem(row["_working_recovery"]["source_ref"], "sha256", "0" * 64)
        elif rail == "tree_read":
            fault.setattr("ouroboros.usage_admission.task_money_snapshot", unreadable)
        else:
            fault.setattr(workers, "_repo_writer_gate_reason", "managed_update")
        refusal = _resume("mind", [choice], selected=tid)
        assert refusal["error"] == error and not refusal.get("acceptable_unknown")
        assert not custody.invocation_record(host.root, "lost").get("resume_decisions")
        assert not read_fence(host.root, "held").get("resume_grant") and "held" in queue.BUDGET_ROOT_FENCES
    if rail in {"root_cap", "group_zero"}:
        patch_document(host.root, "held", lambda r: {**r, "billing_group": prior.get("billing_group") or {}})
    if rail == "paid":
        # At the same reached global limit, local work still returns. A zero task timeout adds no bound.
        monkeypatch.setattr("supervisor.state.budget_remaining", lambda *_a, **_kw: 0)
        row["metadata"]["lead"] = {"source": "owner", "model": "local-model", "use_local": True}
        row["execution_timeout_sec"] = 0
    assert _resume("mind", [choice], selected=tid)["ok"]
    decision, = read_fence(host.root, "held")["resume_grant"]["accepted_start_risks"]
    assert decision["resuming_task_id"] == tid and decision["choice_id"] == choice


def test_addressed_resume_of_a_queued_retry_resolves_the_logical_roots_original_claim(host, monkeypatch, clock, reaper):  # noqa: F811
    from ouroboros import claudexor_daemon, delegate_custody as custody, delegate_engine_claims as claims
    from ouroboros.delegate_invocation import CLAIM
    from ouroboros.gateways import claudexor_start_claims as wire
    from tests._owner_pause_ended_helpers import REQUEST, _resume
    from tests._claim_engine_shared import ClaimEngine

    _hung_first_attempt(host, monkeypatch, clock)
    engine, token = ClaimEngine(host.root), "lost-claim"
    with engine.gateway() as gateway:
        assert custody.record_start_requested(host.root, task_id="held", root_task_id="held",
            invocation_id=token, idempotency_key=token, request=REQUEST, route="some-route",
            handshake_store_id=engine.store, **claims.opt_in(gateway))
        claim = wire.issue(gateway, wire.RUN, None, REQUEST, token)
    claim.pop("state")
    assert custody.emit(host.root, custody.ENGINE_CLAIM, {"invocation_id": token, "task_id": "held", CLAIM: claim})
    historical_timeout_retry(clock)
    [retry] = _successors(host)
    assert request_owner_pause(retry["id"], request_id="retry-with-original-claim")["ok"]
    fence_before = read_fence(host.root, "held")

    def open_engine(*_a, **_kw):
        assert not queue._queue_lock._is_owned(), "claim settlement must run off Q"
        return engine.gateway()

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", open_engine)
    assert not _resume("mind", selected=retry["id"])["ok"]
    assert not engine.settle_requests and custody.invocation_record(host.root, token)["state"] == "pending"

    resumed = _resume("owner", selected=retry["id"])
    assert resumed["ok"] and resumed["owner_pause_released"], resumed
    assert (resumed["task_id"], resumed["root_task_id"], resumed["never_started"]) == (retry["id"], "held", False)
    fence_after = read_fence(host.root, "held")
    assert (fence_after["fence_id"], fence_after["state"]) == (fence_before["fence_id"], "released")
    assert fence_after["resume_grant"]["grant_id"] == resumed["grant_id"]
    assert fence_after["resume_grant"]["generation"] == fence_before["generation"]
    assert not fence_after["resume_grant"].get("accepted_start_risks")
    assert custody.invocation_record(host.root, token)["state"] == "failed_definite"
    assert engine.settle_requests == [(token, None)] and not engine.creates and not engine.cancels
    [assigned] = _assign(host, monkeypatch)
    assert (assigned["id"], assigned["_attempt"]) == (retry["id"], retry["_attempt"])


@pytest.mark.parametrize("late_start", ["none", "after_grant", "after_new_owner_pause"])
def test_pause_of_a_running_retry_stops_its_new_effects_and_one_resume_reopens_the_tree(  # noqa: F811
        host, monkeypatch, clock, reaper, late_start):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor
    from ouroboros.owner_pause import review_episode, submit_tool
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    fresh = _fresh_plan(monkeypatch)
    _ordinary_retry(host, monkeypatch, clock, reaper)
    [running] = _assign(host, monkeypatch)
    ctx = ToolContext(repo_dir=workers.REPO_DIR, drive_root=host.root, task_id=running["id"],
                      budget_drive_root=str(host.root))
    ctx.task_metadata = {key: running[key] for key in ("root_task_id", "original_task_id", "timeout_retry_from")}
    ctx.task_metadata["budget_drive_root"] = str(host.root)
    ctx.task_lifecycle_bound = True
    with ThreadPoolExecutor(max_workers=1) as executor, review_episode("held") as armed:
        # The real handoff arms this episode; calling its marker alone is not a launch.
        assert submit_tool(ctx, "review probe", executor.submit, lambda: "started").result(timeout=2) == "started"
    if late_start != "none":
        from ouroboros import delegate_custody as custody, external_runs
        from ouroboros.gateways import claudexor
        from tests._delegated_transport_shared import Engine, _sweep
        from tests._owner_pause_ended_helpers import REQUEST, _pending, _resume

        engine = Engine(host.root)
        monkeypatch.setattr(custody, "_CUSTODY", {})
        monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *_a, **_kw: engine.gateway())
        _pending(host.root, running["id"], "lost", tree="held")
    assert request_owner_pause(running["id"], request_id="running-retry")["root_task_id"] == "held"
    assert member_fence(ctx).get("state") == "requested"
    registry = ToolRegistry(repo_dir=workers.REPO_DIR, drive_root=host.root)
    registry.set_context(ctx)
    out = registry.execute("write_file", {"root": "task_drive", "path": "sentinel.txt", "content": "EFFECT"})
    assert "OWNER_PAUSE_NOT_STARTED" in out
    assert not (host.root / "task_drives" / running["id"] / "sentinel.txt").exists()
    from ouroboros import owner_pause
    token = owner_pause._REVIEW_EPISODE.set(armed)
    try:
        assert member_fence(ctx) == {}, "the review that already started finishes its check"
    finally:
        owner_pause._REVIEW_EPISODE.reset(token)
    with review_episode("held"):  # a NEW review episode is refused like any launch
        assert member_fence(ctx).get("state") == "requested"
    # The retry's own boundary parks its exact pause on ITS physical row under the logical fence.
    rctx, limit = _loop_ctx(host.root, running["id"], attempt=running["_attempt"])
    rctx.task_metadata = dict(ctx.task_metadata)
    rctx.active_model, rctx.context_fit_plan = fresh.model, fresh
    limit.messages = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": MARK}]
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.enter_owner_pause(limit)
    budget_pause.end_dispatch_fence(running["id"])
    install_exact_budget_pause(SimpleNamespace(
        DRIVE_ROOT=host.root, RUNNING=workers.RUNNING, PENDING=workers.PENDING, WORKERS=workers.WORKERS,
        sort_pending=queue.sort_pending, persist_queue_snapshot=queue.persist_queue_snapshot, bridge=None),
        running["id"], budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
    assert budget_pause.budget_pause_row(host.root, running["id"])["root_task_id"] == "held"
    if late_start != "none":
        choice, = _resume("owner", selected=running["id"])["acceptable_unknown"]
        granted = _resume("owner", [choice], selected=running["id"])
    else:
        granted = queue.resume_budget_paused_task(running["id"])
    assert granted["ok"] and granted["exact_continuation"] and granted["root_task_id"] == "held"
    assert "held" not in queue.BUDGET_ROOT_FENCES, "the root actor's Resume lifts the logical latch"
    if late_start != "none":
        grant = budget_pause.budget_pause_row(host.root, running["id"])["grant"]
        old = grant["owner_pause_fence_id"]
        if late_start == "after_new_owner_pause":
            assert request_owner_pause(running["id"], request_id="new-owner-pause")["ok"]
        job = engine.accept("lost", REQUEST)
        sibling = engine.commands[engine.accept("sibling", REQUEST)]["run"]
        assert custody.record_started(host.root, custody.RunCustody(run_id=sibling, task_id="another-member",
                                      root_task_id="held", route_id="some-route", ledger_root=str(host.root)))
        _sweep(host.root, engine, live={running["id"], "another-member"})
        fence = read_fence(host.root, "held")
        assert fence["active_delegated_start"]["invocation_id"] == "lost"
        assert fence["fence_id"] != old and bool(fence.get("observe_only")) == (late_start == "after_grant")
        owner_pause.reopen_for_resume(host.root, "held", running["id"], fence_id=old, grant_id=grant["grant_id"])
        assert member_fence(ctx)["fence_id"] == fence["fence_id"]
        with pytest.raises(OwnerPauseRefused):
            owner_pause.run_operation(ctx, lambda: pytest.fail("the old grant admitted a new effect"))
        for member in (running["id"], "another-member"):
            observed = external_runs.observe_task_runs(host.root, member, reason="pause", pause_tree="held",
                                                        stop_policy=external_runs.STOP_POLICY_TASK_OWNED)
            assert observed["custody_read"] == "ok" and len(observed["runs"]) == 1
        assert engine.cancels == ([] if late_start == "after_grant" else [engine.commands[job]["run"], sibling])
        assert not engine.creates
        return
    [again] = _assign(host, monkeypatch)
    assert again["id"] == running["id"] and again["_budget_pause_resume"]["root_fence_id"] == ""
    seen = _loop_once(host, monkeypatch, again, plan=fresh)
    assert seen["kind"] == "pause"
    assert read_fence(host.root, "held")["state"] == "released", "consumption reopened the logical tree"


def test_only_the_current_attempt_of_the_chain_acts_for_the_root(host, monkeypatch, clock, reaper):  # noqa: F811
    first_retry = _ordinary_retry(host, monkeypatch, clock, reaper)
    [running] = _assign(host, monkeypatch)
    assert running["id"] == first_retry["id"]
    historical_timeout_retry(clock, running["id"])  # the chain's second historical attempt
    [second] = [t for t in host.pending if t.get("timeout_retry_from") == running["id"]]
    assert root_actor(host.root, "held", second["id"])
    assert not root_actor(host.root, "held", running["id"]), "a superseded attempt never reopens the fence"
    assert request_owner_pause(second["id"], request_id="second")["root_task_id"] == "held"


@pytest.mark.parametrize("prior", ["no_root_grant", "superseded_root_grant"])
def test_a_resumed_retry_selects_its_child_under_its_own_grant(host, monkeypatch, clock, reaper,  # noqa: F811
                                                                prior):
    """The root's live grant is the CURRENT attempt's, read through its verified retry chain: the
    model's child selection binds it and dispatch rechecks it; the logical row's own grant (here
    one a superseded attempt consumed) is neither missing authority nor a binding."""
    from supervisor.events_budget import _handle_budget_resume_child, live_root_resume_grant

    if prior == "no_root_grant":
        fresh = _fresh_plan(monkeypatch)
        _ordinary_retry(host, monkeypatch, clock, reaper)
    else:
        fresh, _pause, resumed = _consumed(host, monkeypatch, clock)
        _loop_once(host, monkeypatch, resumed, plan=fresh, events=_supervisor_events(host))
        historical_timeout_retry(clock)
    [running] = _assign(host, monkeypatch)
    assert running["id"] != "held" and root_actor(host.root, "held", running["id"])
    child = queue.enqueue_task({"id": "held-child", "type": "task", "chat_id": 0, "text": "child work",
                                "root_task_id": "held", "parent_task_id": running["id"], "depth": 1,
                                "delegation_role": "subagent"})
    assert not child.get("_admission_blocked"), child
    assert request_owner_pause(running["id"], request_id="tree")["root_task_id"] == "held"
    rctx, limit = _loop_ctx(host.root, running["id"], attempt=running["_attempt"])
    rctx.task_metadata = {key: running[key] for key in ("root_task_id", "original_task_id", "timeout_retry_from")}
    rctx.task_metadata["budget_drive_root"] = str(host.root)
    rctx.active_model, rctx.context_fit_plan = fresh.model, fresh
    limit.messages = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": MARK}]
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.enter_owner_pause(limit)
    budget_pause.end_dispatch_fence(running["id"])
    pushed = []
    sctx = SimpleNamespace(DRIVE_ROOT=host.root, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                           WORKERS=workers.WORKERS, sort_pending=queue.sort_pending,
                           persist_queue_snapshot=queue.persist_queue_snapshot,
                           bridge=SimpleNamespace(push_log=pushed.append))
    install_exact_budget_pause(sctx, running["id"], budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
    assert queue.resume_budget_paused_task(running["id"])["ok"]
    [again] = _assign(host, monkeypatch)
    assert again["id"] == running["id"], "the root's Resume releases the root alone"
    assert _loop_once(host, monkeypatch, again, plan=fresh)["kind"] == "pause"  # it consumed its grant
    own = budget_pause.budget_pause_row(host.root, running["id"])["grant"]["grant_id"]
    _handle_budget_resume_child({"type": "budget_resume_child", "task_id": "held-child",
                                 "requested_by": running["id"], "reason": "still needed"}, sctx)
    outcome = pushed[-1]
    assert outcome["type"] == "budget_resume_child_outcome" and outcome["ok"] is True, (
        outcome.get("error"), outcome.get("detail"))
    [held] = [row for row in host.pending if row["id"] == "held-child"]
    selection = held["_resume_selection"]
    assert (selection["selected_by"], selection["root_grant_id"]) == (
        running["id"], own), "the selection names the current attempt's grant"
    assert live_root_resume_grant(queue, "held", host.root)["grant_id"] == own
    if prior == "superseded_root_grant":  # an unreadable chain names no grant, never the logical row's
        from ouroboros import task_results

        real_load = task_results.load_task_result
        with monkeypatch.context() as fault:
            fault.setattr(task_results, "load_task_result", lambda root, tid, *a, **k: (
                (_ for _ in ()).throw(OSError("unreadable")) if tid == running["id"] else real_load(root, tid, *a, **k)))
            assert live_root_resume_grant(queue, "held", host.root) == {}
    assert [row["id"] for row in _assign(host, monkeypatch)] == ["held-child"], "dispatch rechecks that grant"
    # A newer Pause the current attempt parks on ends its grant; nothing older stands in.
    assert request_owner_pause(running["id"], request_id="newer")["root_task_id"] == "held"
    rctx, limit = _loop_ctx(host.root, running["id"], attempt=again["_attempt"])
    rctx.task_metadata = dict(again.get("metadata") or {}, root_task_id="held", budget_drive_root=str(host.root))
    rctx.active_model, rctx.context_fit_plan = fresh.model, fresh
    limit.messages = [{"role": "user", "content": "do it"}, {"role": "assistant", "content": MARK}]
    with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
        budget_pause.enter_owner_pause(limit)
    budget_pause.end_dispatch_fence(running["id"])
    install_exact_budget_pause(sctx, running["id"], budget_pause.exact_pause_marker(raised.value.pause)["checkpoint"])
    assert live_root_resume_grant(queue, "held", host.root) == {}


@pytest.mark.parametrize("warm_child,stop_at,explicit", [
    pytest.param(warm, point, False, id=f"{warm}-{point}")
    for warm in (False, True) for point in ("chooses", "before_selection", "after_selection", "after_claim", "retry_replaced")
] + [pytest.param(False, f"retry_replaced_{control}", False, id=f"False-retry_replaced_{control}")
     for control in ("pause", "panic", "unproven")]
  + [pytest.param(warm, "bindings_stop", grant, id=f"{warm}-bindings-stop-grant-{grant}")
     for warm in (False, True) for grant in (False, True)]
  + [pytest.param(warm, "chooses", True, id=f"{warm}-explicit-chooses") for warm in (False, True)]
  + [pytest.param(True, "stale_request", True, id="exact-grant-stale-request"),
     pytest.param(False, "inline_bindings_stop", False, id="inline-bindings-stop"),
     pytest.param(False, "lifetime_before_put", False, id="late-refusal-notifies-physical-retry"),
     pytest.param(False, "lifetime_before_put_ended", False, id="late-refusal-retires-ended-recipient")])
def test_current_retry_selects_an_app_stop_child_of_its_logical_root(host, monkeypatch, clock, reaper,  # noqa: F811
                                                                     stop_at, warm_child, explicit):
    from contextlib import contextmanager

    from ouroboros import cancel_intents, model_sleep
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from ouroboros.tools import join_ledger
    from ouroboros.work_stop import direct_selection
    from supervisor import dispatch_choice, events_budget as eb, queue_publication, worker_assignment, workspace_preparation
    from supervisor.restart_retention import park_saved_pause, recover_saved_running
    from supervisor.restart_returns import hold_stopped_queue
    from tests._budget_pause_exact_helpers import _save_warm_sleep
    from tests._restart_saved_work_helpers import _start_record, prepare_split_drive
    from tests.test_model_sleep import _ctx

    retry = _ordinary_retry(host, monkeypatch, clock, reaper)
    drive = prepare_split_drive(host.root, retry) if stop_at == "lifetime_before_put" else host.root
    # The retry advances time.time(), but queue.alive otherwise uses the real datetime clock.
    monkeypatch.setattr(queue_publication, "utc_now_iso", lambda: datetime.fromtimestamp(clock[0], timezone.utc).isoformat())
    [dispatch] = _assign(host, monkeypatch)
    requester = dispatch["id"]
    assert requester != "held" and not eb.live_root_resume_grant(queue, "held", host.root)
    if drive != host.root:
        _start_record(drive, dispatch)
        assert load_task_result(drive, requester, strict=True)["status"] == "running"
    if explicit:
        from ouroboros.owner_pause import FENCE_RELEASED, install_fence, set_fence_state

        fence, _ = install_fence(host.root, "held", request_id="owner-separated-resume", actor_id=requester, late_work=True)
        set_fence_state(host.root, "held", fence_id=fence["fence_id"], state=FENCE_RELEASED,
                        resume_grant={"grant_id": "live-grant", "generation": fence["generation"],
                                      "authority": "explicit_resume"})
        assert eb.live_root_resume_grant(queue, "held", host.root)["grant_id"] == "live-grant"
    lineage = {"root_task_id": "held", "parent_task_id": "held", "delegation_role": "subagent"}
    for tid in ("earlier-child", "unselected-child"):
        write_task_result(host.root, tid, STATUS_SCHEDULED, chat_id=0, **lineage)
        admitted = queue.enqueue_task({"id": tid, "type": "task", "chat_id": 0, "text": "child", **lineage})
        assert not admitted.get("_admission_blocked"), admitted
        if stop_at.startswith("lifetime_before_put") and tid == "earlier-child":
            # The prior body saved a checkpoint; use the same recovery writer the stop uses, not a fabricated hold.
            workers.PENDING.remove(admitted)
            write_task_result(host.root, tid, "running", task_attempt=1)
            assert wc.save_round(_loop_ctx(host.root, tid, attempt=1)[1], "pre_effect")
            [recovered] = recover_saved_running(
                [{"task": {**admitted, "admitted_dispatch": "possible"}, "attempt": 1, "started_at": clock[0] - 1}],
                host.root, transaction={}, cause="app_stop")
            recovered.update(execution_timeout_sec=10, _execution_handoff_sec=9.75)
            recovered["_working_recovery"].update(started_at=clock[0] - 9.75, model_wait_quota_clock={},
                                                  budget_paused_sec=0.0)
            workers.PENDING.append(recovered)
        elif warm_child and tid == "earlier-child":
            _save_warm_sleep(host.root, tid)
            parked = park_saved_pause(admitted, 1, host.root, pause_source="server_shutdown")
            assert parked["_budget_pause"]["sleep"]["mode"] == "warm"
            admitted.update(parked)
        else:
            hold_stopped_queue(admitted, host.root, "app_stop")
    assert queue.persist_queue_snapshot(reason="app-stop-helpers")
    events, outcomes = [], []
    ctx = _ctx(host.root, requester, root="held")
    ctx.task_metadata = {key: dispatch[key] for key in ("delegation_role", "original_task_id", "timeout_retry_from")}
    if stop_at == "chooses":
        from ouroboros.gateway.tasks import _task_get_response, _tasks_list_payload
        from ouroboros.task_status import load_effective_task_result
        from ouroboros.tools import control_task_results as result_tools

        def readers():
            tid = "earlier-child"
            result = result_tools._get_task_result(ctx, tid, view="answer")
            peek = join_ledger._peek_task(ctx, tid)
            batch = result_tools._batch_wait_payload(ctx, {"tasks": {tid: load_effective_task_result(host.root, tid)}},
                                                       [tid], {}, [])
            assert all("retry_request_dispatch" not in text for text in (result, peek, json.dumps(batch)))
            return (json.loads(result)["current_stop"],
                    json.loads(next(line.removeprefix("current_stop=") for line in peek.splitlines()
                                    if line.startswith("current_stop="))),
                    batch["tasks"][tid]["current_stop"])

        chosen = model_sleep.selectors(ctx, tasks=["earlier-child"])
        ctx.model_wait_context.task = dispatch
        with monkeypatch.context() as stale:
            stale.setattr("ouroboros.task_status._SNAPSHOT_OWNERSHIP_FRESH_SEC", -1)
            old = model_sleep.request_sleep(ctx, chosen, "warm")
            assert old["held"][0]["queue_freshness"] == "stale" and "door" not in old["held"][0], old
        for phase in ("", "another-dispatch"):
            ctx.model_wait_context.task = {**dispatch, "_phase_generation": phase}
            unnamed = model_sleep.request_sleep(ctx, chosen, "warm")
            assert unnamed["reason"] == "dependency_held" and "door" not in unnamed["held"][0], unnamed
            assert "queue_freshness" not in unnamed["held"][0], unnamed
            assert all("door" not in stop for stop in readers())
        ctx.model_wait_context.task = dispatch
        hinted = model_sleep.request_sleep(ctx, chosen, "warm")
        assert hinted["reason"] == "dependency_held" and hinted["held"][0].get("door") == "resume_child_task", hinted
        assert all(stop.get("door") == "resume_child_task" for stop in readers())
        tid = "earlier-child"
        internal = load_effective_task_result(host.root, tid)["current_stop"]
        assert internal["retry_request_dispatch"] and internal["identity"]
        expected = {key: value for key, value in internal.items() if key != "retry_request_dispatch"}
        assert "door" not in expected
        for options in ({"include_authority": True}, {"authority_fields": ["current_stop"]}):
            raw_text = result_tools._get_task_result(ctx, tid, **options)
            assert "retry_request_dispatch" not in raw_text
            assert json.loads(raw_text)["authority"]["current_stop"] == expected

        detail = _task_get_response(SimpleNamespace(
            path_params={"task_id": tid}, app=SimpleNamespace(state=SimpleNamespace(drive_root=host.root))))
        assert detail.status_code == 200, detail.body
        assert json.loads(detail.body)["current_stop"] == expected
        for wanted in (set(), {"scheduled"}):
            listed = _tasks_list_payload(host.root, wanted, 50, False)["tasks"]
            assert next(row["current_stop"] for row in listed if row["task_id"] == tid) == expected
    else:
        ctx.model_wait_context.task = dispatch
    ctx.event_queue = SimpleNamespace(put_nowait=events.append)
    monkeypatch.setattr(join_ledger, "_record_child_decision_beacon", lambda *_a, **_kw: None)
    assert "Resume requested" in join_ledger._resume_child_task(ctx, "earlier-child")
    [request] = events

    def stop_retry():  # the owner's single Stop of the logical root is keyed to its running retry, not to "held"
        stop = cancel_intents.request_cancel(host.root, "held", source="http_single", reason="owner Stop")
        assert stop["task_id"] == requester, stop

    if stop_at == "before_selection":
        stop_retry()
    if stop_at == "stale_request":
        workers.RUNNING[requester]["phase_generation"] = "new-phase-same-id"
    eb._handle_budget_resume_child(request, SimpleNamespace(DRIVE_ROOT=host.root,
        PENDING=workers.PENDING, RUNNING=workers.RUNNING, bridge=SimpleNamespace(push_log=outcomes.append)))
    chosen = next(task for task in workers.PENDING if task["id"] == "earlier-child")
    if stop_at == "stale_request":
        assert outcomes[-1]["error"] == "child_resume_request_stale" and eb.budget_hold_fact(chosen), outcomes
        return
    if stop_at == "before_selection":
        assert outcomes[-1]["error"] == ("cancel_intent_active" if warm_child else "selection_owner_held"), outcomes
        assert eb.budget_hold_fact(chosen)
        return
    assert outcomes[-1]["ok"], outcomes
    selection = chosen["_budget_pause_resume" if warm_child else eb.SELECTION_KEY]
    assert not direct_selection(selection) and bool(selection.get("root_grant_id")) is explicit, selection
    assert selection["selected_by"] == selection["root_resume_basis"]["actor_id"] == requester
    sibling = next(task for task in workers.PENDING if task["id"] == "unselected-child")
    sibling_hold = dict(eb.budget_hold_fact(sibling))
    if stop_at.startswith("retry_replaced"):
        if stop_at.endswith("pause"):
            from ouroboros.owner_pause import install_fence

            install_fence(host.root, "held", request_id="newer-pause")
        if stop_at.endswith("unproven"):
            # An older queued selection lacks evidence that it released an ordinary app stop.
            selection.pop("prior_app_stop")
        successor = historical_timeout_retry(clock, requester)
        # The chooser repairs the old selection without granting or putting the child.
        with monkeypatch.context() as installed:
            if stop_at.endswith("panic"):
                installed.setattr("ouroboros.server_control.panic_termination_requested", lambda: True)
            assert chosen not in dispatch_choice.choose(queue, float("inf"), limit=4)
        hold = eb.budget_hold_fact(chosen)
        if stop_at != "retry_replaced":
            assert hold["reason"] == eb.HOLD_ROOT_FENCE_LIFTED and "door" not in hold, hold
            return
        assert hold["reason"] == ("saved_sleep_recovery" if warm_child else eb.HOLD_SAVED_WORK), hold
        assert eb.SELECTION_KEY not in chosen and "_budget_pause_resume" not in chosen
        [current] = _assign(host, monkeypatch)
        assert current["id"] == successor["id"] and current["id"] != requester
        ctx.task_id, ctx.model_wait_context.task = current["id"], current
        ctx.task_metadata = {key: current[key] for key in ("delegation_role", "original_task_id", "timeout_retry_from")}
        events.clear()
        assert "Resume requested" in join_ledger._resume_child_task(ctx, "earlier-child")
        [request] = events
        eb._handle_budget_resume_child(request, SimpleNamespace(DRIVE_ROOT=host.root, PENDING=workers.PENDING,
            RUNNING=workers.RUNNING, bridge=SimpleNamespace(push_log=outcomes.append)))
        assert outcomes[-1]["ok"], outcomes
        assert [row["id"] for row in _assign(host, monkeypatch)] == ["earlier-child"]
        assert eb.budget_hold_fact(sibling) == sibling_hold
        return
    jobs, checks = [], []
    real_check = dispatch_choice._retry_selection_unstopped
    real_intents = cancel_intents.active_intents

    def check_retry_stop(q, row, actor, drives, facts, intents):
        if row["id"] != "earlier-child":
            return real_check(q, row, actor, drives, facts, intents)
        reads = []

        def read_intents(*args, **kwargs):
            reads.append(queue._queue_lock._is_owned())
            return real_intents(*args, **kwargs)

        # Observe the real Stop read only for this selection, not the queue's pending-cancel cleanup.
        with monkeypatch.context() as observation:
            observation.setattr(cancel_intents, "active_intents", read_intents)
            verdict = real_check(q, row, actor, drives, facts, intents)
        checks.append((actor, verdict, reads))
        return verdict

    def assert_stop_checked(phase, expected):
        assert checks, f"{phase}: no Stop check for the selected child"
        for actor, verdict, reads in checks:
            assert actor == requester and verdict is expected, (phase, checks)
            assert reads and not any(reads), (phase, checks)
        checks.clear()

    sent = worker(host, monkeypatch)
    # The old final reader ran before bindings. Trigger Stop in that window, not before the claim.
    if stop_at in {"bindings_stop", "inline_bindings_stop"}:
        armed = []
        real_mirror, real_bindings = worker_assignment._mirror_assigned_running_status, queue.bindings_before_q

        def arm_after_marks(row, *, defer=False):
            publish = real_mirror(row, defer=defer)
            if row["id"] == chosen["id"]:
                armed.append(True)
            return publish

        @contextmanager
        def stop_at_bindings(*args, **kwargs):
            if armed:
                armed.clear()
                stop_retry()
            with real_bindings(*args, **kwargs):
                yield

        monkeypatch.setattr(worker_assignment, "_mirror_assigned_running_status", arm_after_marks)
        monkeypatch.setattr(queue, "bindings_before_q", stop_at_bindings)
        if stop_at == "inline_bindings_stop":
            workers.assign_tasks()
            assert not sent and chosen in workers.PENDING and worker_assignment._unsent(chosen) is not None
            return
    monkeypatch.setattr(workspace_preparation, "current_generation", lambda: SimpleNamespace(
        launches_closed=lambda: False, submit=lambda job, lane: jobs.append(job) or True,
        wait_store=lambda attempt, **kwargs: attempt()))
    if stop_at == "after_selection":
        assert not eb.budget_hold_fact(chosen) and "earlier-child" not in workers.RUNNING
        stop_retry()
    monkeypatch.setattr(dispatch_choice, "_retry_selection_unstopped", check_retry_stop)
    workers.assign_tasks()
    assert_stop_checked("chooser", stop_at != "after_selection")
    assert not sent, "only the admission lane may put after reserving the worker"
    if stop_at == "after_selection":
        assert not jobs, "durable Stop after selection prevents reservation"
        assert "earlier-child" not in workers.RUNNING
        assert eb.budget_hold_fact(chosen) and eb.SELECTION_KEY not in chosen
        if warm_child:
            assert eb.budget_hold_fact(chosen)["reason"] == "saved_sleep_recovery"
            assert chosen["_budget_pause"]["checkpoint"]["pause_id"] == selection["pause_id"]
            assert "_budget_pause_resume" not in chosen
        else:
            assert eb.budget_hold_fact(chosen)["reason"] == eb.HOLD_ROOT_FENCE_LIFTED
    else:
        [launch] = jobs
        if stop_at == "after_claim":
            stop_retry()
        if stop_at.startswith("lifetime_before_put"):
            from ouroboros import owner_mailbox

            marked, original_mark = [], worker_assignment._mark_launch_row
            original_carry = worker_assignment.settle_execution_carry
            attempts, original_mail = [], owner_mailbox.write_task_message

            def mail_unavailable_once(drive, text, recipient, **kwargs):
                assert not queue._queue_lock._is_owned()
                attempts.append((drive, recipient))
                return original_mail(drive, text, recipient, **kwargs) if len(attempts) > 1 else False

            def mark(row, projections):
                accepted = original_mark(row, projections)
                if row is chosen and accepted:
                    marked.append(load_task_result(host.root, row["id"], strict=True)["admitted_dispatch_mark"])
                return accepted

            def close_carry(task, **kwargs):
                total = original_carry(task, **kwargs)
                if task["id"] == chosen["id"]:
                    assert len(marked) == 1 and not sent
                    clock[0] += 0.5
                return total

            monkeypatch.setattr(worker_assignment, "_mark_launch_row", mark)
            monkeypatch.setattr(worker_assignment, "settle_execution_carry", close_carry)
            monkeypatch.setattr(owner_mailbox, "write_task_message", mail_unavailable_once)
            jobs.clear()
            launch()
            assert_stop_checked("admission lane", True)  # this was a clock refusal, not a lost Stop proof
            assert not sent and not queue.RUNNING.get(chosen["id"])
            assert eb.budget_hold_fact(chosen)["door"] == "app_stop" and eb.SELECTION_KEY not in chosen
            assert attempts == [(drive, requester)]
            notice_key = "_app_stop_resume_notice"
            assert chosen[notice_key]["recipient"] == requester
            episode = chosen[notice_key]["episode"]
            if stop_at.endswith("ended"):
                write_task_result(host.root, requester, "completed", result="Done without waiting")
            worker_assignment._tick_parked_work(queue)
            worker_assignment._tick_parked_work(queue)
            [deliver] = jobs  # one admission-lane mail job; never another launch
            jobs.clear()
            deliver()
            worker_assignment._tick_parked_work(queue)
            assert not jobs and not sent and not chosen.get(notice_key) and len(marked) == 1
            rows = [row for row in owner_mailbox.drain_owner_entries(drive, requester, set(), dispatch["_attempt"])
                        if row.get("work_attention")]
            if stop_at.endswith("ended"):
                assert not rows and attempts == [(host.root, requester)]
            else:
                [notice] = rows
                assert attempts == [(drive, requester)] * 2
                assert notice["msg_id"] == episode
                assert notice["source_task_id"] == chosen["id"] and notice["work_attention"]["error"] == "lifetime_exhausted"
                assert not any(row.get("work_attention") for row in owner_mailbox.drain_owner_entries(host.root, requester))
            assert not any(row.get("work_attention") for row in owner_mailbox.drain_owner_entries(host.root, "held"))
            assert eb.budget_hold_fact(sibling) == sibling_hold
            return
        if stop_at == "chooses":
            slot = next(w for w in workers.WORKERS.values() if w.busy_task_id == "earlier-child")
            real_put, real_mark = slot.in_q.put, worker_assignment._mark_launch_row
            process_only = {key: {"synthetic": True} for key in (
                "_folder_spellings", "_folder_file_ids", "_placement_workspace_check")}

            def mark(row, projections):
                row.update(process_only)
                return real_mark(row, projections)

            def put(packet):
                assert not packet.keys() & (process_only.keys() | {"_launch_claim"})
                assert "prior_app_stop" not in (packet.get("_resume_selection") or {})
                with pytest.raises(TimeoutError), cancel_intents.cancellation_projection_lock(host.root, wait=False):
                    pytest.fail("the Stop lock was not held at put")
                real_put(packet)

            monkeypatch.setattr(worker_assignment, "_mark_launch_row", mark)
            monkeypatch.setattr(slot.in_q, "put", put)
            if explicit and warm_child:
                attempts, real_acquire = [], queue._queue_lock.acquire

                def contend(*, blocking):
                    assert not blocking, "a reaper holding Q could already be waiting for this Stop lock"
                    attempts.append(True)
                    return len(attempts) > 1 and real_acquire(blocking=False)

                monkeypatch.setattr(queue._queue_lock, "acquire", contend)
        launch()
        assert_stop_checked("admission lane", stop_at == "chooses")
        assert [task["id"] for task in sent] == (["earlier-child"] if stop_at == "chooses" else [])
        assert ("earlier-child" in workers.RUNNING) is (stop_at == "chooses")
        if stop_at == "chooses":
            assert all(workers.RUNNING["earlier-child"]["task"][k] == v for k, v in process_only.items())
            if explicit and warm_child:
                assert len(attempts) == 2, "one rejected Q attempt leaves the same worker handoff due"
    assert any(task is sibling and eb.budget_hold_fact(task) == sibling_hold for task in workers.PENDING)


@pytest.mark.parametrize("retire_before_write", [True, False], ids=["retired-split-drive", "live-split-drive"])
def test_late_resume_refusal_creates_mailbox_only_for_live_selector(tmp_path, monkeypatch, retire_before_write):
    from ouroboros import owner_mailbox
    from ouroboros.task_results import write_task_result
    from supervisor.worker_assignment import _append_app_stop_resume_notice

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    selector = "selector"
    drive = tmp_path / "state" / "headless_tasks" / selector / "data"
    notice = {"recipient": selector, "episode": "a" * 64}
    # The first mailbox was unavailable before a split dispatch. Re-resolve the same
    # notice after dispatch; never move an already assigned attempt to a new drive.
    q = SimpleNamespace(DRIVE_ROOT=tmp_path, _queue_lock=threading.RLock(),
                        PENDING=[{"id": selector}], RUNNING={})
    write_task_result(tmp_path, selector, "scheduled")
    with monkeypatch.context() as unavailable:
        attempted = []
        unavailable.setattr(owner_mailbox, "write_task_message",
                            lambda home, text, tid, **kw: attempted.append((home, tid, kw["msg_id"])))
        assert not _append_app_stop_resume_notice(q, {"id": "helper"}, notice)
        assert attempted == [(tmp_path, selector, notice["episode"])]
    drive.mkdir(parents=True)
    q.RUNNING[selector] = {"task": {**q.PENDING.pop(), "child_drive_root": str(drive)}}
    write_task_result(tmp_path, selector, "running", child_drive_root=str(drive))
    if retire_before_write:
        real_write = owner_mailbox.write_task_message

        def finish_selector(drive_root, text, task_id, **kwargs):
            # The first status read admitted the attempt to send, but not the write under the mail lock.
            write_task_result(tmp_path, selector, "completed", result="Done without waiting")
            drive.rmdir()  # Synthetic settlement of an otherwise empty split drive.
            return real_write(drive_root, text, task_id, **kwargs)

        monkeypatch.setattr(owner_mailbox, "write_task_message", finish_selector)
    else:
        write_task_result(drive, selector, "running")
        assert not owner_mailbox._mailbox_path(drive, selector).parent.exists()

    assert _append_app_stop_resume_notice(q, {"id": "helper"}, notice)
    if retire_before_write:
        assert not drive.exists(), "refusing mail must not recreate the retired drive"
    else:
        [row] = owner_mailbox.drain_owner_entries(drive, selector)
        assert (row["msg_id"], row["source_task_id"], row["work_attention"]["error"]) == (
            notice["episode"], "helper", "lifetime_exhausted")
    assert not owner_mailbox.drain_owner_entries(tmp_path, selector)


# --- a child's same-ID retry under the owner's Pause stays in the held tree -------------------------

def _two_slots(host, monkeypatch):  # noqa: F811
    """Two idle worker slots whose queue ``put`` is the one recorded double."""
    sent = worker(host, monkeypatch)
    workers.WORKERS[1] = affirm_ready(SimpleNamespace(wid=1, busy_task_id=None, reaping=False,
        in_q=SimpleNamespace(put=lambda row: sent.append(dict(row)) if row.get("type") != "worker_quiescence" else None)))
    return sent


def _running_child(host, monkeypatch, *, saved):  # noqa: F811
    """The root runs on slot 0 and its subagent on slot 1, both through real admission and assignment;
    ``saved``: the child saved one round of its own before it hung."""
    from tests._restart_saved_work_helpers import _start_record

    fresh = _fresh_plan(monkeypatch)
    _admit(host, None)
    root = _dispatch_one(host, monkeypatch)
    child = queue.enqueue_task({"id": "held-child", "type": "task", "chat_id": 0, "text": "child work",
                                "root_task_id": "held", "parent_task_id": "held", "depth": 1,
                                "delegation_role": "subagent"})
    assert not child.get("_admission_blocked"), child
    sent = _two_slots(host, monkeypatch)
    workers.WORKERS[0].busy_task_id = "held"
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held-child"] and "held-child" in workers.RUNNING
    _start_record(host.root, sent[0])
    if saved:
        cctx, climit = _loop_ctx(host.root, "held-child", attempt=1)
        cctx.root_task_id, cctx.active_model, cctx.context_fit_plan = "held", fresh.model, fresh
        cctx.task_metadata = {"root_task_id": "held", "parent_task_id": "held", "delegation_role": "subagent"}
        climit.messages = [{"role": "user", "content": "child work"}, {"role": "assistant", "content": MARK}]
        wc.save_round(climit, "post_batch")
    return fresh, root


@pytest.mark.parametrize("saved", [True, False], ids=["saved_work", "nothing_saved"])
def test_a_child_retry_under_the_owner_pause_waits_for_its_own_selection(host, monkeypatch, clock,  # noqa: F811
                                                                         reaper, saved):
    from supervisor.events_budget import HOLD_ROOT_FENCE_LIFTED
    from supervisor.owner_pause_control import refresh_owner_pause_tree

    fresh, root = _running_child(host, monkeypatch, saved=saved)
    ctx, limit, _waiter = _attempt_ctx(host, root, monkeypatch, attempt=1)
    handover._pause_through_agent(host, root, ctx, limit, plan=fresh)  # the owner's Pause parks the root
    assert read_fence(host.root, "held")["state"] == "requested", "its child still runs"
    historical_timeout_retry(clock, "held-child")  # a subagent's historical retry kept its own id
    # Not dispatched: the same id, its next attempt, held by the owner's latch.
    [child] = [row for row in host.pending if row["id"] == "held-child"]
    assert child["_attempt"] == 2 and not child.get("_admission_blocked")
    assert bool(child.get("_working_recovery")) is saved
    assert refresh_owner_pause_tree("held") == "paused", "a queued retry is not a running member"
    assert not _assign(host, monkeypatch)
    # The root's Resume releases the root alone; the child is never auto-dispatched.
    assert queue.resume_budget_paused_task("held")["ok"]
    assert budget_hold_fact(child)["reason"] == HOLD_ROOT_FENCE_LIFTED
    sent = _two_slots(host, monkeypatch)
    workers.assign_tasks()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"]
    assert _loop_once(host, monkeypatch, sent[0], plan=fresh)["kind"] == "pause"  # the root consumes its grant
    assert read_fence(host.root, "held")["state"] == "released"
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"], "the reopened tree still dispatches no unselected child"
    selected = queue.resume_budget_paused_task("held-child")  # the owner's explicit selection
    if not saved:
        # Nothing of its own to continue: a typed refusal, never a silent restart or a Failed row.
        assert not selected["ok"] and selected["action"] == "cancel_or_new_run", selected
        workers.assign_tasks()
        assert [row["id"] for row in sent] == ["held"] and budget_hold_fact(child)["reason"] == HOLD_ROOT_FENCE_LIFTED
        return
    assert selected["ok"], selected
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held", "held-child"]
    seen = _loop_once(host, monkeypatch, sent[1], plan=fresh)
    assert seen["kind"] == "working" and any(MARK in str(m.get("content")) for m in seen["messages"])


def test_a_member_seed_with_nothing_saved_names_only_the_actions_it_has(host, monkeypatch, clock,  # noqa: F811
                                                                       reaper):
    """A child's own owner-Pause seed whose attempt saved nothing is pause intent like the root's, but
    no root Resume restarts a member and its selection continues only saved work: its owner-visible
    detail names cancel or a new run, which the typed refusal of its selection confirms (#1729)."""
    from supervisor.events_budget import HOLD_UNSAVED_PAUSE

    fresh, root = _running_child(host, monkeypatch, saved=False)
    ctx, limit, _waiter = _attempt_ctx(host, root, monkeypatch, attempt=1)
    handover._pause_through_agent(host, root, ctx, limit, plan=fresh)  # the owner's Pause parks the root
    cctx, climit = _loop_ctx(host.root, "held-child", attempt=1)
    cctx.root_task_id, cctx.active_model, cctx.context_fit_plan = "held", fresh.model, fresh
    cctx.task_metadata = {"root_task_id": "held", "parent_task_id": "held", "delegation_role": "subagent"}
    climit.round_idx, climit.budget_tail = 0, "no_tool"
    climit.messages = [{"role": "user", "content": "child work"}]

    def die(*_a, **_k):
        raise _WorkerDied

    with monkeypatch.context() as fault:  # the child meets the Pause, then its worker is lost
        fault.setattr(budget_pause, "_HOLD_POLL_SEC", 0.0)
        fault.setattr(budget_pause, "_exact_continuation_row", die)
        with pytest.raises(_WorkerDied):
            budget_pause.enter_owner_pause(climit)
    budget_pause.end_dispatch_fence("held-child")
    seed = budget_pause.budget_pause_row(host.root, "held-child")
    assert (seed["reason"], seed["state"], seed["source_ref"]) == ("owner", budget_pause.STATE_PAUSING, None), seed
    historical_unsaved_pause_hold(clock, "held-child")
    [child] = [row for row in host.pending if row["id"] == "held-child"]
    hold = budget_hold_fact(child)
    assert hold["reason"] == HOLD_UNSAVED_PAUSE and "_working_recovery" not in child, hold
    assert hold["detail"].endswith("nothing was saved to continue: cancel it or start a new run"), hold
    assert queue.resume_budget_paused_task("held")["ok"]  # the root's own Resume: the member stays held
    sent = _two_slots(host, monkeypatch)
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"] and budget_hold_fact(child) == hold
    assert _loop_once(host, monkeypatch, sent[0], plan=fresh)["kind"] == "pause"  # the root consumes its grant
    selected = queue.resume_budget_paused_task("held-child")
    assert not selected["ok"] and selected["action"] == "cancel_or_new_run", selected
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["held"] and budget_hold_fact(child) == hold


# --- shared with the retained-reap Stop tests -------------------------------------------------------

def _paused_hung_attempt(host, monkeypatch, clock):  # noqa: F811
    fresh = _fresh_plan(monkeypatch)
    _admit(host, None)
    task = _dispatch_one(host, monkeypatch)
    ctx, limit, _waiter = _attempt_ctx(host, task, monkeypatch, attempt=1)
    ctx.active_model, ctx.context_fit_plan = fresh.model, fresh
    _handler_pause(host, ctx, limit, task, request_id="race")
    return fresh


def _owner_stop(host, task_id):  # noqa: F811
    """The owner's Stop through the real HTTP handler (``POST /api/tasks/{id}/cancel``, body ``{}``)."""
    import asyncio
    import json

    from starlette.requests import Request

    from ouroboros.gateway.tasks import api_task_cancel

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    request = Request({"type": "http", "method": "POST", "path": f"/api/tasks/{task_id}/cancel",
                       "path_params": {"task_id": task_id}, "headers": [(b"content-type", b"application/json")],
                       "app": SimpleNamespace(state=SimpleNamespace(drive_root=host.root, repo_dir=workers.REPO_DIR))},
                      receive)
    response = asyncio.run(api_task_cancel(request))
    return response.status_code, json.loads(response.body)

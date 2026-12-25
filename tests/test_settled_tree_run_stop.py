"""The owner's Stop reaches a settled tree's open delegated runs, and the work's row offers it there.

A root that ended (an answer, a provider death) can leave a delegated run working: its own end was no
verdict for that run, so custody spared it. The run is a live member of the root's work and the cascade
Stop door reaches it (``task_subtree_is_live`` counts the tree's open runs): the cascade cancels it behind
the owner's verdict, attach-only, and answers 200 once custody records the run settled, else 202 while the
cancel is unconfirmed, which the intent watchdog finishes; its changed pending reason is recorded under the
press it belongs to. Ouroboros's own ``cancel_task`` reaches the same
run. A tree with nothing open still answers 404 and its work offers no Stop. An accepted start no engine run
answers is a fact on its task, not Stop custody: it admits no Stop and lists no work until the sweep binds it.
"""
from __future__ import annotations

import json
import queue as std_queue
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from ouroboros import cancel_intents as ci
from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_reconcile as reconcile
from ouroboros.gateway import work_projection as wp
from ouroboros.gateway.tasks import api_task_cancel
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.utils import utc_now_iso
from tests._cancel_intents_shared import _LiveProc, qenv as _qenv
from tests._cancel_intents_shared import _reap_spawned_live_procs  # noqa: F401  (autouse: reaps the live root)
from tests._shared import write_queue_document

# Requested by name as a test parameter: re-bound through a module attribute (F811 otherwise).
qenv = _qenv

ROOT, HELPER = "ended-root", "spent-helper"


class _Engine:
    """A serving daemon: the run works until a cancel it obeys; nothing may start. Called, it is its own
    attach-only transport, counting how often a Stop opened it."""

    def __init__(self, *, obeys=True):
        self.state, self.obeys, self.cancels, self.opened = "running", obeys, [], 0

    def __call__(self):
        self.opened += 1
        return self

    def handshake(self, **_kw):
        return {}

    def get_run(self, rid, **_kw):
        return {"lastSeq": 2, "summary": {"state": self.state, "spendUsd": 0.0}}

    def cancel_run(self, rid, reason=""):
        self.cancels.append((rid, reason))
        if self.obeys:
            self.state = "cancelled"
        return {"accepted": True, "status": "accepted"}

    def start_run(self, *_args, **_kwargs):
        pytest.fail("a Stop starts no delegated run")

    def remove_project(self, _project_id):
        pass

    def close(self):
        pass


def _engine(monkeypatch, **kwargs) -> _Engine:
    engine = _Engine(**kwargs)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine)
    return engine


def _started(drive, **facts):
    """A run's durable start as delegation records it: its tree, route and ledger."""
    custody._CUSTODY.clear()
    custody.record_started(drive, custody.RunCustody(**{"root_task_id": ROOT, "route_id": "codex", "model": "m",
                                                        "ledger_root": str(drive), **facts}))
    custody._CUSTODY.clear()


def _ended_tree(drive, *, run_settled=False):
    """The root failed on a provider death after its helper started a run; the helper finished, the run works."""
    write_task_result(drive, ROOT, "failed", result="the provider went away", root_task_id=ROOT, chat_id=42)
    write_task_result(drive, HELPER, "completed", result="started its run", root_task_id=ROOT,
                      parent_task_id=ROOT, chat_id=42)
    _started(drive, run_id="run-1", task_id=HELPER)
    if run_settled:
        assert custody.emit(drive, custody.SETTLED, {"run_id": "run-1", "task_id": HELPER, "state": "succeeded"})


def _stop(drive, task_id=ROOT, *, cascade=True, stop_action_id=""):
    """The owner's Stop through the real door, as the work row sends it (cascade, Stop now)."""
    app = Starlette(routes=[Route("/api/tasks/{task_id}/cancel", api_task_cancel, methods=["POST"])])
    app.state.drive_root = drive
    with TestClient(app) as client:
        return client.post(f"/api/tasks/{task_id}/cancel", json={"cascade": cascade, "stop_action_id": stop_action_id})


def _noop_incidents(drive, task_id):
    """The owner-visible "the cascade cancelled nothing" incidents recorded for this Stop."""
    path = drive / "logs" / "supervisor.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []
    return [row for row in rows if row.get("type") == "task_cancel_cascade_noop" and row.get("task_id") == task_id]


def _controls(drive):
    return [[(entry["action"], entry["target"]) for entry in work["controls"]]
            for work in wp.works_snapshot(drive, [], {})["works"]]


def test_the_cascade_stop_cancels_a_settled_trees_open_run(qenv, monkeypatch):
    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch)
    assert _controls(qenv.drive) == [[("pause", ROOT), ("stop", ROOT)]], "the run's work offers the doors that take it"
    response = _stop(qenv.drive)
    assert (response.status_code, response.json()) == (200, {"ok": True, "task_id": ROOT, "cascade": True})
    assert engine.cancels == [("run-1", "owner_task_gone")]
    assert reconcile.open_runs(qenv.drive) == [], "custody recorded the cancelled run settled"
    assert load_task_result(qenv.drive, ROOT)["status"] == "failed", "completion wins: the root's own end stays"
    assert ci.active_intent(qenv.drive, ROOT) is None, "the cascade's postcondition settled the Stop"
    assert _controls(qenv.drive) == [], "nothing of the work lives on"


def test_an_unconfirmed_cancel_keeps_the_stop_pending_until_the_run_settles(qenv, monkeypatch):
    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch, obeys=False)
    response = _stop(qenv.drive)
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending", response.json()
    assert [run.run_id for run in reconcile.open_runs(qenv.drive)] == ["run-1"], "a requested cancel proves nothing"
    assert ci.active_intent(qenv.drive, ROOT)["scope"] == ci.SCOPE_CASCADE
    assert _noop_incidents(qenv.drive, ROOT) == [], "a cancel in flight is pending, not a cascade that did nothing"
    engine.state = "cancelled"  # the run obeys late; the watchdog drives the recorded cascade again
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert reconcile.open_runs(qenv.drive) == [] and ci.active_intent(qenv.drive, ROOT) is None
    assert engine.cancels[0] == ("run-1", "owner_task_gone")


def test_a_stop_of_a_settled_helper_reaches_its_own_run_and_spares_its_live_root(qenv, monkeypatch):
    """The run records its root's tree, yet a cascade Stop of the helper that started it reaches it: the helper's own
    runs are its subtree's. The live root is no descendant of the helper and keeps working."""
    write_task_result(qenv.drive, ROOT, "running", root_task_id=ROOT, chat_id=42)
    qenv.q.RUNNING[ROOT] = {"task": {"id": ROOT, "chat_id": 42, "root_task_id": ROOT}}
    write_task_result(qenv.drive, HELPER, "failed", result="the provider went away", root_task_id=ROOT,
                      parent_task_id=ROOT, chat_id=42)
    _started(qenv.drive, run_id="run-1", task_id=HELPER)
    engine = _engine(monkeypatch)
    response = _stop(qenv.drive, HELPER)
    assert response.status_code == 200, response.json()
    assert engine.cancels == [("run-1", "owner_task_gone")] and reconcile.open_runs(qenv.drive) == []
    assert ROOT in qenv.q.RUNNING and load_task_result(qenv.drive, ROOT)["status"] == "running"


def test_a_settled_tree_with_nothing_open_keeps_its_404_and_offers_no_stop(qenv, monkeypatch):
    _ended_tree(qenv.drive, run_settled=True)
    engine = _engine(monkeypatch)
    assert _controls(qenv.drive) == []
    assert _stop(qenv.drive).status_code == 404
    assert ci.active_intent(qenv.drive, ROOT) is None, "completion wins: no intent over a tree with nothing live"
    assert (engine.opened, engine.cancels) == (0, [])


def test_ouroboros_own_stop_reaches_the_same_run(qenv, monkeypatch):
    from ouroboros.tools.join_ledger import _cancel_task
    from supervisor.events_runtime_controls import _drive_cancel_task_event

    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch)
    # The worker reads a fresh queue snapshot with no row of the tree: custody alone shows the run.
    write_queue_document(qenv.drive / "state" / "queue_snapshot.json",
                         {"ts": utc_now_iso(), "running": [], "pending": []})
    events = []
    monkeypatch.setattr("ouroboros.tools.control._emit_control_event", lambda _ctx, evt: events.append(evt) or "live")
    caller = SimpleNamespace(task_id="mind-task", drive_root=qenv.drive, pending_events=[],
                             event_queue=std_queue.Queue(),
                             task_metadata={"root_task_id": "mind-task", "delegation_role": "root"})
    reply = _cancel_task(caller, ROOT, reason="nobody needs this run any more")
    assert reply.startswith(f"Cancel requested: {ROOT}") and "external runs stop with it" in reply, reply
    assert ci.active_intent(qenv.drive, ROOT)["scope"] == ci.SCOPE_CASCADE
    _drive_cancel_task_event(events[0], SimpleNamespace())
    assert engine.cancels == [("run-1", "owner_task_gone")] and reconcile.open_runs(qenv.drive) == []
    assert ci.active_intent(qenv.drive, ROOT) is None


def _accepted_start(drive, monkeypatch, root_status="completed", chat_id=None):
    """A finished helper's start the owner accepted with its outcome unknown: no engine run answers it yet. The
    helper's record carries what its end froze of that start (the custody audit, the cost not final)."""
    from ouroboros import usage_accounting
    from ouroboros.delegate_terminal import terminal_custody_disclosure
    from tests._owner_pause_ended_helpers import _decide, _pending

    monkeypatch.setattr(custody, "_CUSTODY", {})
    room = {} if chat_id is None else {"chat_id": chat_id}
    write_task_result(drive, ROOT, root_status, root_task_id=ROOT, **room)
    write_task_result(drive, HELPER, "completed", root_task_id=ROOT, parent_task_id=ROOT, **room)
    start = _pending(drive, HELPER, "lost", tree=ROOT)
    cost = usage_accounting.usage_breakdown(drive, task_id=HELPER, include_custody=True)
    write_task_result(drive, HELPER, "completed", cost_final=cost["cost_final"],
                      delegate_terminal_reconciliation=terminal_custody_disclosure(drive, HELPER))
    assert _decide(drive, start)


def _log_rows(drive, name):
    path = drive / "logs" / name
    return path.read_text(encoding="utf-8").splitlines() if path.exists() else []


def _disclosed(drive):
    """What the helper's public record (``GET /api/tasks/<id>``) says of the start no run answers: its own end, the
    pending invocation, the cost not final and the host notice naming it."""
    from ouroboros.gateway.tasks import _task_get_response

    response = _task_get_response(SimpleNamespace(
        path_params={"task_id": HELPER}, app=SimpleNamespace(state=SimpleNamespace(drive_root=drive))))
    assert response.status_code == 200, response.body
    detail = json.loads(response.body)
    return (detail["status"], detail["delegate_terminal_reconciliation"]["pending_invocation_ids"],
            detail["cost_final"], "lost" in detail["terminal_host_notice"])


def _summaries(drive, host=None):
    """The summaries owed for the tree: the chat deliveries queued for it, and a chat-less tree's typed handoffs."""
    sends = []
    if host is not None:
        with host.EVENT_Q.mutex:
            sends = [event.get("delivery_id") for event in host.EVENT_Q.queue if event.get("type") == "send_message"]
    return sends, len([row for row in map(json.loads, _log_rows(drive, "supervisor.jsonl"))
                       if row.get("type") == "terminal_delivery_handoff" and row.get("task_id") == ROOT])


@pytest.mark.parametrize("chat_id", [None, 42], ids=["no_chat", "chat"])
def test_an_open_stop_over_a_start_no_run_answers_settles_in_one_pass(qenv, monkeypatch, chat_id):
    """The cascade intent an older build admitted over a finished tree whose only remainder is an accepted start:
    one watchdog pass settles it and owes the tree's one summary (the chat delivery this Stop's request names, or
    a chat-less tree's one typed handoff); the start stays a fact on its task's public record, and a later pass
    writes nothing."""
    from tests._cancel_intents_shared import local_answer_host
    from tests._delegated_transport_shared import Engine

    drive = qenv.drive
    _accepted_start(drive, monkeypatch, chat_id=chat_id)
    host = local_answer_host(drive, monkeypatch)[0] if chat_id else None
    engine = Engine(drive)  # nothing is held under the start's key: a lookup answers not_found
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    said = _disclosed(drive)
    assert said == ("completed", ["lost"], False, True), "the task says its start: pending, cost not final, noticed"
    intent = ci.request_cancel(drive, ROOT, reason="stop the tree", source="owner", scope=ci.SCOPE_CASCADE,
                               allow_settled_target=True)
    assert ci.active_intent(drive, ROOT)["scope"] == ci.SCOPE_CASCADE
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert ci.active_intent(drive, ROOT) is None, "one pass settles the Stop"
    owed = ([f"cascade:{ROOT}:{intent['request_id']}"], 0) if chat_id else ([], 1)
    assert _summaries(drive, host) == owed, "exactly one summary is owed for the tree"
    assert _disclosed(drive) == said, "the accepted start stays a fact on its task"
    before = (len(_log_rows(drive, "supervisor.jsonl")), len(_log_rows(drive, "events.jsonl")),
              len(custody.custody_rows(drive)))
    qenv.tl.sweep_cancel_intents(now=time.time() + 7200)
    assert (len(_log_rows(drive, "supervisor.jsonl")), len(_log_rows(drive, "events.jsonl")),
            len(custody.custody_rows(drive))) == before, "a settled Stop is not replayed"
    assert _summaries(drive, host) == owed and not engine.creates and not engine.cancels


def test_a_start_no_run_answers_opens_no_stop_and_lists_no_work(qenv, monkeypatch):
    """No door treats an accepted start as Stop custody or as a reason to list an ended tree."""
    from ouroboros.live_works import live_works_present
    from ouroboros.tools.join_ledger import _cancel_task

    drive = qenv.drive
    _accepted_start(drive, monkeypatch)
    assert _stop(drive).status_code == 404 and ci.active_intent(drive, ROOT) is None
    write_queue_document(drive / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "running": [], "pending": []})
    caller = SimpleNamespace(task_id="mind-task", drive_root=drive, pending_events=[], event_queue=std_queue.Queue(),
                             task_metadata={"root_task_id": "mind-task", "delegation_role": "root"})
    reply = _cancel_task(caller, ROOT, reason="nobody needs this start any more")
    assert reply.startswith(f"Nothing to cancel: {ROOT}"), reply
    assert ci.active_intent(drive, ROOT) is None
    snapshot, roster = wp.works_snapshot(drive, [], {}), live_works_present(drive)
    # A failed projection is empty too: the empty lists are read with their completeness.
    assert (snapshot["works"], snapshot["works_complete"], snapshot["works_gaps"]) == ([], True, [])
    assert (roster.get("other_live_work"), roster["incomplete"]) == (None, False), "no roster row for the ended tree"


def test_a_start_only_tree_joins_no_other_work_and_its_unread_record_is_a_named_gap(qenv, monkeypatch):
    """Another tree's work is listed for its open run. The ended tree whose only remainder is an accepted start
    belongs to no listed work and is said on none; while its record cannot be read, whether it belongs to one is
    unknown: a named gap and an incomplete projection, never a quiet attachment or a quiet silence."""
    from ouroboros import task_results

    drive = qenv.drive
    _accepted_start(drive, monkeypatch)
    write_task_result(drive, "other-root", "failed", result="the provider went away", root_task_id="other-root")
    _started(drive, run_id="run-1", task_id="other-root", root_task_id="other-root")
    snapshot = wp.works_snapshot(drive, [], {})
    [work] = snapshot["works"]
    assert (work["work_id"], work.get("unbound_start"), snapshot["works_complete"]) == ("other-root", None, True)
    assert [tail["ids"] for tail in work["tails"]] == [["run-1"]]

    wp._RESULTS.clear()  # the next projection reads the start's tree again
    real = task_results.load_task_result

    def refused(root, task_id, *args, **kwargs):
        if str(task_id) == ROOT:
            raise RuntimeError("store busy")
        return real(root, task_id, *args, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", refused)
    unread = wp.works_snapshot(drive, [], {})
    assert [item["work_id"] for item in unread["works"]] == ["other-root"] and unread["works_complete"] is False
    assert {"reason": "episode_record_unavailable", "task_id": ROOT} in unread["works_gaps"], unread["works_gaps"]


@pytest.mark.parametrize("remote", ["running", "lost_cancel_reply", "cancel_not_sent", "unreadable_run", "succeeded",
                                    "renewed_stop", "renewed_stop_wrong_store", "renewed_stop_without_read"])
def test_a_start_bound_by_the_sweep_is_stopped_until_its_real_outcome(qenv, monkeypatch, remote):
    """The periodic sweep binds the accepted start to the run the engine finally names; the Stop pressed then is
    admitted for that run, cancels it once, stays pending until the engine confirms and then settles."""
    import httpx

    from ouroboros.delegate_custody_current import run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._delegated_transport_shared import Engine, _sweep
    from tests._owner_pause_ended_helpers import REQUEST

    drive = qenv.drive
    _accepted_start(drive, monkeypatch)
    lost = remote == "lost_cancel_reply" or remote.startswith("renewed_stop")

    class ControlEngine(Engine):
        unsent = False
        unreadable = False

        def __call__(self, request):
            if remote == "cancel_not_sent" and request.url.path.endswith("/control") and not self.unsent:
                self.unsent = True
                raise httpx.ConnectError("connect refused before control delivery", request=request)
            if self.unreadable and request.method == "GET" and request.url.path.startswith("/v2/runs/"):
                raise httpx.ReadTimeout("no run detail", request=request)
            return super().__call__(request)

    engine = ControlEngine(drive)
    def attach():
        gateway = engine.gateway()
        if lost:
            send = gateway.cancel_run
            def lose_reply(rid, **kwargs):
                send(rid, **kwargs)
                raise ClaudexorUnavailable("daemon_unreachable", "cancel reply lost")
            gateway.cancel_run = lose_reply
        return gateway
    monkeypatch.setattr(reconcile, "attach_only_gateway", attach)
    job = engine.accept("lost", REQUEST, state="succeeded" if remote == "succeeded" else "running")
    _sweep(drive, engine, live={HELPER})
    rid = engine.commands[job]["run"]
    assert engine.lookups and not engine.creates
    if remote == "succeeded":
        assert _stop(drive).status_code == 200, "the Stop reads the run's own end and cancels nothing"
        assert ci.active_intent(drive, ROOT) is None and not reconcile.open_runs(drive) and not engine.cancels
        return
    engine.unreadable = remote == "unreadable_run"
    reply = _stop(drive, stop_action_id="first-press")
    assert reply.status_code == 202 and reply.json()["cancel_state"] == "pending", reply.json()
    intent = ci.active_intent(drive, ROOT)
    assert intent["scope"] == ci.SCOPE_CASCADE
    if remote == "cancel_not_sent":
        assert not engine.cancels and run(drive, rid)._recovered_cancel == "not_issued"
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert engine.cancels == [rid]
    expected = custody.CANCEL_CONTAINMENT_FAULT if lost else custody.CANCEL_REQUESTED
    assert run(drive, rid)._recovered_cancel == expected
    assert ci.active_intent(drive, ROOT)["request_id"] == intent["request_id"]
    engine.unreadable = False
    if remote.startswith("renewed_stop") or remote == "running":
        assert _stop(drive, stop_action_id="first-press").status_code == 202
        assert engine.cancels == [rid]
        original_store = engine.store
        if remote == "renewed_stop_wrong_store":
            engine.store = "not-the-starts-store"
        engine.unreadable = remote == "renewed_stop_without_read"
        assert _stop(drive, stop_action_id="second-press").status_code == 202
        assert _stop(drive, stop_action_id="first-press").status_code == 202
        qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
        assert engine.cancels == [rid] * (2 if remote == "renewed_stop" else 1)
        engine.store, engine.unreadable = original_store, False
    engine.bind_run(job, "cancelled")
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert ci.active_intent(drive, ROOT) is None and not reconcile.open_runs(drive)
    assert len(engine.cancels) == 1 + int(remote == "renewed_stop") and not engine.creates
    assert load_task_result(drive, HELPER)["status"] == "completed"


def test_a_start_that_binds_after_its_tree_ended_is_listed_with_a_working_stop(qenv, monkeypatch):
    """No Stop is open when the engine finally names the run: the run stays open, its work is listed with that run
    and a Stop, and the Stop pressed then cancels it and settles."""
    from tests._delegated_transport_shared import Engine, _sweep
    from tests._owner_pause_ended_helpers import REQUEST

    drive = qenv.drive
    _accepted_start(drive, monkeypatch)
    engine = Engine(drive)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    job = engine.accept("lost", REQUEST)
    _sweep(drive, engine)
    rid = engine.commands[job]["run"]
    assert [r.run_id for r in reconcile.open_runs(drive)] == [rid]
    [work] = wp.works_snapshot(drive, [], {})["works"]
    assert [tail["ids"] for tail in work["tails"]] == [[rid]] and "unbound_start" not in work, work
    assert ("stop", ROOT) in [(control["action"], control["target"]) for control in work["controls"]]
    reply = _stop(drive)
    assert reply.status_code == 202 and reply.json()["cancel_state"] == "pending", reply.json()
    assert engine.cancels == [rid]
    engine.bind_run(job, "cancelled")
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert ci.active_intent(drive, ROOT) is None and not reconcile.open_runs(drive) and _controls(drive) == []
    assert not engine.creates


def test_a_running_trees_stop_settles_beside_a_start_no_run_answers(qenv, monkeypatch):
    """A running root whose finished helper holds an accepted start: its listed work says the start, and the cascade
    Stop tears the live root down and settles, owing the tree's one summary."""
    from ouroboros.gateway.state import _chat_activities_snapshot_safe

    drive = qenv.drive
    _accepted_start(drive, monkeypatch, root_status="running")
    proc = _LiveProc()
    qenv.workers.WORKERS[0] = SimpleNamespace(wid=0, proc=proc, busy_task_id=ROOT, reaping=False)
    qenv.q.RUNNING[ROOT] = {"task": {"id": ROOT, "type": "task", "root_task_id": ROOT}, "worker_id": 0}
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_kw: None)
    raw, owners = {}, []
    _chat_activities_snapshot_safe(drive, work_facts=raw, decision_owners=owners)
    [work] = wp.works_snapshot(drive, owners, raw)["works"]
    assert work["unbound_start"] is True and work["live"] is True, work
    said = _disclosed(drive)
    assert said == ("completed", ["lost"], False, True)
    response = _stop(drive)
    assert response.status_code == 200, response.json()
    assert load_task_result(drive, ROOT)["status"] == "cancelled" and ROOT not in qenv.q.RUNNING
    assert ci.active_intent(drive, ROOT) is None, "the Stop settled"
    assert _summaries(drive) == ([], 1), "exactly one summary is owed for the chat-less tree"
    assert _disclosed(drive) == said, "the helper keeps its end and its start"


@pytest.mark.parametrize("verdict", ["single", "historical_cascade"])
def test_only_an_open_cascade_reaches_late_work_of_a_finished_child(qenv, monkeypatch, verdict):
    from tests._delegated_transport_shared import Engine, _sweep
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    drive = qenv.drive
    monkeypatch.setattr(custody, "_CUSTODY", {})
    write_task_result(drive, ROOT, "scheduled", root_task_id=ROOT)
    write_task_result(drive, HELPER, "completed", root_task_id=ROOT, parent_task_id=ROOT)
    assert _decide(drive, _pending(drive, HELPER, "lost", tree=ROOT))
    engine = Engine(drive)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    if verdict == "single":
        qenv.q.PENDING.append({"id": ROOT, "type": "task", "root_task_id": ROOT, "chat_id": 0})
        assert _stop(drive, cascade=False).status_code == 200
    else:
        # Historical terminal provenance alone never authorizes another cascade.
        write_task_result(drive, ROOT, "cancelled", root_task_id=ROOT,
                          cancel_origin={"request_id": "previous-stop", "scope": ci.SCOPE_CASCADE})
    assert ci.active_intent(drive, ROOT) is None
    assert load_task_result(drive, ROOT)["status"] == "cancelled"
    job = engine.accept("lost", REQUEST)
    _sweep(drive, engine)
    _sweep(drive, engine)
    qenv.tl.sweep_cancel_intents(now=time.time() + 3600)
    assert [r.run_id for r in reconcile.open_runs(drive)] == [engine.commands[job]["run"]]
    assert not engine.creates and not engine.cancels


@pytest.mark.parametrize("bound_at_stop", [False, True], ids=["pending", "bound"])
def test_stop_of_an_ended_branch_reaches_only_its_descendants(qenv, monkeypatch, bound_at_stop):
    from tests._delegated_transport_shared import Engine, _sweep
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    drive = qenv.drive
    monkeypatch.setattr(custody, "_CUSTODY", {})
    write_task_result(drive, ROOT, "completed", root_task_id=ROOT)
    for member, parent in [(HELPER, ROOT), ("bridge", HELPER), ("starter", "bridge"), ("sibling", ROOT)]:
        write_task_result(drive, member, "completed", result=member, root_task_id=ROOT, parent_task_id=parent)
    for starter in ("starter", "sibling"):
        assert _decide(drive, _pending(drive, starter, starter, tree=ROOT))
    engine = Engine(drive)
    monkeypatch.setattr(reconcile, "attach_only_gateway", engine.gateway)
    sibling = engine.accept("sibling", REQUEST)
    job = engine.accept("starter", REQUEST) if bound_at_stop else None
    _sweep(drive, engine, live={"starter", "sibling"})
    assert _stop(drive, HELPER, cascade=False).status_code == 404
    if job is None:
        # The starter's start no run answers is no Stop custody: nothing is admitted until the sweep binds it.
        assert _stop(drive, HELPER).status_code == 404 and ci.active_intent(drive, HELPER) is None
        assert not engine.cancels
        job = engine.accept("starter", REQUEST)
        _sweep(drive, engine, live={"starter", "sibling"})
    response = _stop(drive, HELPER)
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending"
    intent = ci.active_intent(drive, HELPER)["request_id"]

    def sweep_stop():
        qenv.tl.sweep_cancel_intents(now=time.time() + 3600)

    rid = engine.commands[job]["run"]
    assert [r.run_id for r in reconcile.tree_open_runs(drive, HELPER)] == [rid]
    sweep_stop()
    sweep_stop()
    assert engine.cancels == [rid] and ci.active_intent(drive, HELPER)["request_id"] == intent
    engine.bind_run(job, "cancelled")
    sweep_stop()
    assert ci.active_intent(drive, HELPER) is None and _stop(drive, HELPER).status_code == 404
    assert [r.run_id for r in reconcile.open_runs(drive)] == [engine.commands[sibling]["run"]]
    assert engine.cancels == [rid] and not engine.creates
    assert load_task_result(drive, "starter")["result"] == "starter"


def test_a_crashed_cancel_handoff_lets_one_distinct_later_stop_reserve_again(qenv, monkeypatch):
    """A CANCEL_HANDOFF whose sender never recorded CANCEL_OUTCOME keeps its identity and its sender as
    an unresolved fault. While that sender's image may still run, every press stays read-only. Once it
    is positively gone and the owning store still shows the run active, ONE distinct, later owner Stop
    reserves a new handoff and reaches the engine; the same press and automatic reconciliation never do.
    Before the fix the orphaned handoff folded to a dead "unknown" and every later Stop sent nothing."""
    from ouroboros import process_custody
    from ouroboros.delegate_custody_current import run
    from tests._delegated_transport_shared import Engine, _rows, _sweep
    from tests._owner_pause_ended_helpers import REQUEST, _decide, _pending

    drive = qenv.drive
    monkeypatch.setattr(custody, "_CUSTODY", {})
    write_task_result(drive, ROOT, "completed", root_task_id=ROOT)
    write_task_result(drive, HELPER, "completed", root_task_id=ROOT, parent_task_id=ROOT)
    assert _decide(drive, _pending(drive, HELPER, "lost", tree=ROOT))
    engine = Engine(drive)
    job = engine.accept("lost", REQUEST)
    _sweep(drive, engine, live={HELPER})
    rid = engine.commands[job]["run"]
    assert run(drive, rid).resume_start_state == "running"

    class SenderExited(BaseException):
        pass

    def press(gateway, control_id, second=0):
        stop = control_id and {"control_id": control_id, "requested_at": f"2999-01-01T00:00:0{second}+00:00"}
        return custody.cancel_and_verify(drive, gateway, run(drive, rid), "owner_task_gone", owner_stop=stop or None)

    with engine.gateway() as first:
        def interrupted(*_args, **_kwargs):
            raise SenderExited()
        first.cancel_run = interrupted  # the sender dies at the physical cancel boundary
        with pytest.raises(SenderExited):
            custody.cancel_and_verify(drive, first, run(drive, rid), "owner_task_gone",
                                      owner_stop={"control_id": "first-press", "requested_at": utc_now_iso()})
    assert len(_rows(drive, custody.CANCEL_HANDOFF, run_id=rid)) == 1
    assert _rows(drive, custody.CANCEL_OUTCOME, run_id=rid) == []
    custody._CUSTODY.clear()  # the durable chain is the authority from here on

    with engine.gateway() as second:
        early = press(second, "impatient-press", 1)
        assert engine.cancels == [] and early["outcome"] == custody.CANCEL_CONTAINMENT_FAULT, \
            "the first sender's image may still deliver: a distinct press beside it only reads back"
        # The restart: this pid now runs a later image, so the recorded sender is positively gone.
        monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "image-after-restart")
        assert press(second, "first-press", 2)["outcome"] == custody.CANCEL_CONTAINMENT_FAULT
        assert press(second, "")["outcome"] == custody.CANCEL_CONTAINMENT_FAULT
        assert engine.cancels == [], "the same press and automatic reconciliation stay read-only"
        renewed = press(second, "second-press", 3)
    assert engine.cancels == [rid], "one distinct, later owner Stop reserves and cancels again"
    assert renewed["outcome"] in (custody.CANCEL_REQUESTED, custody.CANCEL_CONFIRMED), renewed
    custody._CUSTODY.clear()
    with engine.gateway() as third:
        once_more = press(third, "third-press", 4)
    assert engine.cancels == [rid], "the reserved handoff's outcome ends further presses"
    assert once_more["outcome"] == custody.CANCEL_REQUESTED


def _stop_rows(drive, event, task_id=ROOT):
    """A task's Stop ledger rows of one kind, as Logs reads them."""
    rows = [json.loads(line) for line in _log_rows(drive, "supervisor.jsonl")]
    return [row for row in rows if row.get("type") == "cancel_intent" and row.get("task_id") == task_id
            and row.get("event") == event]


def _has_words(waiting_for):
    """Logs says this reason in words of its own (``STOP_WAITS``), not by the host's name for it."""
    page = (Path(__file__).parents[1] / "web" / "modules" / "cancel_presentation.js").read_text(encoding="utf-8")
    return f"\n    {waiting_for}: 'Stop pending: " in page


def test_a_stop_waiting_on_its_run_reports_one_unchanged_reason_and_raises_no_alarm(qenv, monkeypatch, caplog):
    """An accepted cancel still awaiting verification emits one wait, no false failure or empty snapshot."""
    import logging

    caplog.set_level(logging.INFO)
    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch, obeys=False)
    assert _stop(qenv.drive, stop_action_id="press-1").status_code == 202
    intent = ci.active_intent(qenv.drive, ROOT)
    press = (intent["request_id"], intent["followup_stop"]["control_id"])
    for hours in (1, 2, 3):
        assert qenv.tl.sweep_cancel_intents(now=time.time() + 3600 * hours) == {ROOT: qenv.tl.CANCEL_FAILED}
    waits = _stop_rows(qenv.drive, "cascade_waiting")
    assert [(row["waiting_for"], row["request_id"], row["control_id"]) for row in waits] == \
        [("delegated_run", *press)], "the watchdog does not rewrite an unchanged diagnostic"
    for event, count in (("requested", 1), ("claimed", 4), ("cascade_settle_deferred", 4)):
        rows = _stop_rows(qenv.drive, event)
        assert [(row["request_id"], row["control_id"]) for row in rows] == [press] * count, (event, rows)
    written = [json.loads(line) for line in _log_rows(qenv.drive, "supervisor.jsonl")]
    assert not [row for row in written if row.get("type") == "task_cancel_subtree_snapshot"], \
        "re-judging a settled root alone captures no subtree"
    assert [record.getMessage() for record in caplog.records if record.levelno >= logging.ERROR] == []
    assert ci.active_intent(qenv.drive, ROOT)["request_id"] == press[0], "the Stop stays pending"
    assert engine.cancels[0] == ("run-1", "owner_task_gone")


@pytest.mark.parametrize("failure,waiting_for,reason", [
    ("handshake", "delegated_engine_unavailable", "daemon_unreachable"),
    ("read", "delegated_run_unreadable", ""),
    ("refused", "delegated_cancel_refused", ""),
    ("empty_receipt", "delegated_stop_unconfirmed", ""),
    ("unconfirmed", "delegated_stop_unconfirmed", ""),
])
def test_stop_reports_the_engine_observation_in_compact_logs(qenv, monkeypatch, failure, waiting_for, reason):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from tests._logs_raw_shared import client, preview, read

    def disconnected(*_args, **_kwargs):
        raise ClaudexorUnavailable("daemon_unreachable", "test engine did not answer")

    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch, obeys=False)
    method = {"handshake": "handshake", "read": "get_run"}.get(failure, "cancel_run")
    receipts = {"refused": {"accepted": False, "status": "refused"}, "empty_receipt": {}}
    with monkeypatch.context() as change:
        change.setattr(engine, method, (lambda *_args, **_kwargs: receipts[failure]) if failure in receipts else disconnected)
        results = []
        cancel = custody.cancel_and_verify

        def observe_cancel(*args, **kwargs):
            result = cancel(*args, **kwargs)
            results.append(result)
            return result

        change.setattr(custody, "cancel_and_verify", observe_cancel)
        assert _stop(qenv.drive, stop_action_id="one-press").status_code == 202
        for hours in (1, 2):
            qenv.tl.sweep_cancel_intents(now=time.time() + 3600 * hours)
        [failure_row] = _stop_rows(qenv.drive, "cascade_waiting")
        assert not engine.cancels, "no cancellation was accepted by the fixture"
        assert failure_row.get("reason", "") == reason
        assert failure_row["waiting_for"] == waiting_for and _has_words(waiting_for)
        assert ci.active_intent(qenv.drive, ROOT)["state"] == "requested"
        assert _noop_incidents(qenv.drive, ROOT) == [], "the observed engine problem has its own diagnosis"
        if failure in receipts:
            assert results
            for result in results:
                assert set(result) == {"outcome", "accepted", "control_status", "state", "fault_reason", "detail"}
                assert result["outcome"] == custody.CANCEL_FAILED and result["accepted"] is False
                assert result["fault_reason"] == (custody.CANCEL_REJECTED_RUN_STILL_LIVE if failure == "refused"
                                                  else "cancel_unverified")
    qenv.tl.sweep_cancel_intents(now=time.time() + 10800)
    engine.state = "cancelled"
    assert qenv.tl.sweep_cancel_intents(now=time.time() + 14400) == {ROOT: qenv.tl.CANCEL_CANCELLED}
    assert ci.active_intent(qenv.drive, ROOT) is None
    with client(qenv.drive) as http:
        records = [row for row in preview(http, "supervisor") if row.get("type") == "cancel_intent"
                   and row.get("task_id") == ROOT]
        [failed, accepted, settled] = [row for row in records if row.get("event") in ("cascade_waiting", "settled")]
        assert (failed["waiting_for"], accepted["waiting_for"], settled["outcome"]) == (waiting_for, "delegated_run", "cancelled")
        assert {(row["request_id"], row["control_id"]) for row in (failed, accepted, settled)} == {
            (failure_row["request_id"], failure_row["control_id"])}
        assert len({row["cancel_record_id"] for row in records}) == len(records)
        raw = json.loads(read(http, failed, "supervisor").json()["text"])
        assert (raw["cancel_record_id"], raw["waiting_for"]) == (failure_row["cancel_record_id"], waiting_for)


@pytest.mark.parametrize("producer", ["review_operation", "review_controller_unverified", "post_task_synthesis"])
def test_stop_and_watchdog_share_the_ending_producer_diagnosis(qenv, monkeypatch, caplog, producer):
    import logging

    from ouroboros import post_task_checkpoint, review_operation
    from supervisor import queue_transitions

    _ended_tree(qenv.drive, run_settled=True)
    engine = _engine(monkeypatch)
    running = True

    def review(_root, task_id, *, unsure=None):
        live = running and task_id == ROOT and producer != "post_task_synthesis"
        if live and producer == "review_controller_unverified" and unsure is not None:
            unsure.append("controller")
        return live

    def synthesis(_root, task_id):
        return running and task_id == ROOT and producer == "post_task_synthesis"

    monkeypatch.setattr(review_operation, "task_has_live_review_operation", review)
    monkeypatch.setattr(post_task_checkpoint, "post_task_synthesis_in_flight", synthesis)
    monkeypatch.setattr(queue_transitions, "post_task_synthesis_in_flight", synthesis)
    caplog.set_level(logging.WARNING)
    response = _stop(qenv.drive, stop_action_id="producer-wait")
    assert response.status_code == 202 and response.json()["reason_code"] == "teardown_unconfirmed"
    for hours in (1, 2):
        assert qenv.tl.sweep_cancel_intents(now=time.time() + 3600 * hours) == {ROOT: qenv.tl.CANCEL_FAILED}
    [wait] = _stop_rows(qenv.drive, "cascade_waiting")
    assert (wait["waiting_for"], wait["request_id"]) == (producer, response.json()["request_id"])
    releases = _stop_rows(qenv.drive, "claim_released")
    assert releases and {row["waiting_for"] for row in releases} == {producer}
    if producer != "post_task_synthesis":
        diagnostic = ("review controller liveness could not be confirmed" if producer == "review_controller_unverified"
                      else "review operation still owns paid work")
        assert {row["error"] for row in releases} == {diagnostic}
        assert ci.active_intent(qenv.drive, ROOT)["last_error"] == diagnostic
    assert _noop_incidents(qenv.drive, ROOT) == []
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]
    running = False
    assert qenv.tl.sweep_cancel_intents(now=time.time() + 10800) == {ROOT: qenv.tl.CANCEL_CANCELLED}
    assert ci.active_intent(qenv.drive, ROOT) is None and not engine.cancels
    assert load_task_result(qenv.drive, ROOT)["status"] == "failed", "Stop does not replace the natural terminal"


def test_a_second_press_and_the_runs_end_are_said_under_the_press_they_belong_to(qenv, monkeypatch):
    """Press B lands while A checks its run. A's evidence stays on A; the HTTP acknowledgement reads the current request."""
    _ended_tree(qenv.drive)
    engine = _engine(monkeypatch, obeys=False)
    cancel = engine.cancel_run
    observed = []

    def overlap(*args, **kwargs):
        if not observed:
            observed.append(ci.active_intent(qenv.drive, ROOT))
            ci.request_cancel(qenv.drive, ROOT, source="http_cascade", scope=ci.SCOPE_CASCADE,
                              stop_action_id="press-2", requested_stop_policy=ci.STOP_POLICY_IMMEDIATE)
        return cancel(*args, **kwargs)

    monkeypatch.setattr(engine, "cancel_run", overlap)
    response = _stop(qenv.drive, stop_action_id="press-1")
    assert response.status_code == 202 and response.json()["cancel_state"] == "pending"
    [first] = observed
    second = ci.active_intent(qenv.drive, ROOT)
    request = first["request_id"]
    controls = [first["followup_stop"]["control_id"], second["followup_stop"]["control_id"]]
    assert response.json()["request_id"] == second["request_id"] == request and controls[0] != controls[1]
    assert _noop_incidents(qenv.drive, ROOT) == [], "A observed a pending run, even though B is now current"
    qenv.tl.sweep_cancel_intents(now=time.time() + 7200)
    waits = [(row["request_id"], row["control_id"]) for row in _stop_rows(qenv.drive, "cascade_waiting")]
    assert waits == [(request, controls[0]), (request, controls[1])], waits
    engine.state = "cancelled"
    assert qenv.tl.sweep_cancel_intents(now=time.time() + 10800) == {ROOT: qenv.tl.CANCEL_CANCELLED}
    [settled] = _stop_rows(qenv.drive, "settled")
    assert (settled["outcome"], settled["request_id"], settled["control_id"]) == ("cancelled", request, controls[1])
    assert len(_stop_rows(qenv.drive, "cascade_waiting")) == 2, "the settling pass names no wait"
    assert ci.active_intent(qenv.drive, ROOT) is None and reconcile.open_runs(qenv.drive) == []


def test_only_a_stop_waiting_on_a_producer_is_spared_the_alarm(tmp_path, caplog):
    """The verdict reads only what the postcondition found: a refusal, a live queue row or a cascade no Stop request
    owns stays an ERROR and writes no row; a Stop waiting on a producer writes its one row and no alarm."""
    import logging

    from supervisor.cancel_publication import _PRODUCER_WAITS, report_unsettled_cascade

    q, press = SimpleNamespace(DRIVE_ROOT=tmp_path), {"request_id": "ci_press", "followup_stop": {"control_id": "c1"}}
    name = "supervisor.cancel_publication"
    caplog.set_level(logging.INFO, logger=name)
    alarms = [(press, ["a-child"], "delegated_run"), (press, [], "running"), (press, [], "descendant"),
              (press, [], "queued"), ({}, [], "delegated_run"), (None, [], "review_operation")]
    for intent, failed, waiting in alarms:
        caplog.clear()
        report_unsettled_cascade(q, ROOT, intent, failed, waiting)
        assert [r.levelno for r in caplog.records if r.name == name] == [logging.ERROR], (intent, failed, waiting)
    assert _log_rows(tmp_path, "supervisor.jsonl") == [], "an alarm is said once, as an alarm"
    caplog.clear()
    parts = ["delegated_run", "review_operation", "post_task_synthesis"]
    for part in parts:
        report_unsettled_cascade(q, ROOT, press, [], part,
                                 run_observations=[{"run_id": "run-1", "action": "cancelled", "outcome": "requested"}])
    assert [record for record in caplog.records if record.name == name] == []
    rows = [json.loads(line) for line in _log_rows(tmp_path, "supervisor.jsonl")]
    assert [(row["type"], row["event"], row["task_id"], row["request_id"], row["control_id"], row["waiting_for"])
            for row in rows] == [("cancel_intent", "cascade_waiting", ROOT, "ci_press", "c1", part) for part in parts]
    assert [part for part in _PRODUCER_WAITS if not _has_words(part)] == []


def test_a_seen_presence_carrier_does_not_account_for_other_running_or_resumed_work(qenv, caplog):
    from supervisor.cancel_publication import CascadeObservation, _carrier_stamp, report_unsettled_cascade
    from supervisor.queue_transitions import task_subtree_live_reason

    def running(task_id, *, parent=""):
        write_task_result(qenv.drive, task_id, "running")
        return {"task": {"id": task_id, "parent_task_id": parent, "root_task_id": parent or task_id},
                "attempt": 2, "worker_id": 91, "phase_generation": "seen"}

    carrier = qenv.q.RUNNING[ROOT] = running(ROOT)
    qenv.q.RUNNING["outside"] = running("outside")
    observed = CascadeObservation()
    observed.member_waits[ROOT] = "inline_presence"
    observed.carriers[ROOT] = (carrier, _carrier_stamp(carrier))
    pending = {"request_id": "presence-stop"}

    def show():
        wait = task_subtree_live_reason(ROOT, ignore_intents=True, witnessed_carrier=observed.witnessed_carrier)
        report_unsettled_cascade(qenv.q, ROOT, pending, [ROOT], wait, observation=observed)
        return wait

    assert show() == "inline_presence" and observed.accounts_for(pending)  # an unrelated tree is irrelevant
    child = qenv.q.RUNNING[HELPER] = running(HELPER, parent=ROOT)
    assert show() == "running" and not observed.accounts_for(pending)  # same tree, not witnessed
    write_task_result(qenv.drive, HELPER, "completed", result="done")
    assert qenv.q.RUNNING[HELPER] is child and show() == "inline_presence"  # settled child no longer counts
    carrier["phase_generation"] = "resumed"  # same task and worker, different physical handoff
    assert show() == "running"
    assert len([record for record in caplog.records if "did not settle" in record.getMessage()]) == 2
    assert [row["waiting_for"] for row in _stop_rows(qenv.drive, "cascade_waiting")] == ["inline_presence"] * 2


def test_the_watchdog_line_names_custody_outcomes_without_claiming_durable_settlement(tmp_path, monkeypatch, caplog):
    """Custody can return cancelled while publication or intent settlement is still owed. Open waits are said
    where they arose, not repeated by the watchdog."""
    import logging
    import threading

    from ouroboros import server_maintenance as sm
    from supervisor import ended_work_helpers, task_lifecycle
    from supervisor.owner_stop import OWNER_STOP_HOLDING

    passes = [{"waiting": "failed", "held": OWNER_STOP_HOLDING, "done": "cancelled"}, {"waiting": "failed"}]
    monkeypatch.setattr(task_lifecycle, "sweep_cancel_intents", lambda: passes.pop(0))
    monkeypatch.setattr(ended_work_helpers, "close_abandoned_helpers", lambda: [])
    monkeypatch.setattr(sm, "_stop_requested", lambda _stop=None: False)
    monkeypatch.setattr(sm, "_STEP_FAILURES", {})
    caplog.set_level(logging.INFO, logger="server")
    for _pass in range(2):
        latch = threading.Lock()
        latch.acquire()
        sm._run_terminal_duty(tmp_path, "cancel_intent_sweep", latch)
        assert not latch.locked()
    assert passes == []
    assert [record.getMessage() for record in caplog.records if record.name == "server"] == \
        ["Cancel-intent watchdog custody outcomes: {'done': 'cancelled'}"]

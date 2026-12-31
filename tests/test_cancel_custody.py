"""Custody: the one settle owner, and the reaping slot it must never strand.

Split out of ``tests/test_cancel_intents_phase_a.py`` by theme: custody over a task that
is neither queued nor running, the watchdog sweep that feeds it open and stale claimed
intents, and every path where a slot could be left stranded — a raising teardown, an
abandoned claim, a dead custody, two concurrent custodies, and a losing takeover.

The v7next tip adds the upstream retry-race custody family (bea08137 "Harden
cancellation custody across retry races"). The idle rail no longer mints retries
(#1376); a stored pre-upgrade retry keeps its physical-leaf/logical-root boundary, and
the hard-timeout rail still yields to a Stop that owns its logical root.
"""

from __future__ import annotations
import json
import types
import pytest
from ouroboros import cancel_intents as ci
from ouroboros.terminal_time import terminal_time_fact
from ouroboros.task_results import (
    STATUS_CANCEL_REQUESTED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_RUNNING,
    STATUS_SCHEDULED,
    load_task_result,
    write_task_result,
)

from tests._cancel_intents_shared import (
    _CaptureQueue, _live_split_drive_task, _seed_llm_response, _write_root_retry_pair, stub_worker_retirement,
)
from tests._cancel_intents_shared import _reap_spawned_live_procs  # noqa: F401  (autouse fixture applies on import)

from tests._cancel_intents_shared import qenv as _qenv

# The fixture is requested by name as a test parameter, so it is re-bound through a
# module attribute: a direct import of a name that reappears as a parameter is an F811
# redefinition under the CI ruff gate.
qenv = _qenv


def test_custody_settles_an_intent_for_a_missing_task(qenv):
    """The incident's wedge: intent recorded, task neither queued nor running —
    custody's finalize-on-miss settles it as cancelled with the parent decision
    stamped at OUTCOME (never at intent time)."""
    from ouroboros.terminal_time import terminal_time_fact

    ci.request_cancel(qenv.drive, "ghost1", reason="tree teardown",
                      requested_by="parent9")
    write_task_result(qenv.drive, "ghost1", STATUS_RUNNING, result="was running")

    outcome = qenv.tl.cancel_task_custody("ghost1")

    assert outcome == qenv.tl.CANCEL_CANCELLED
    stored = load_task_result(qenv.drive, "ghost1")
    assert stored["status"] == STATUS_CANCELLED
    assert terminal_time_fact(stored)["source"] == "unknown"
    assert stored["parent_decision"] == "cancelled"
    assert stored["parent_decision_reason"] == "tree teardown"
    # Honest accounting: reconstructed (confirmed zero here), never a missing block.
    assert "cost_accounting_status" in stored
    assert ci.active_intent(qenv.drive, "ghost1") is None


def test_cancel_on_miss_cannot_date_a_cancellation_that_got_to_the_store_first(qenv, monkeypatch):
    """Same-status enrichment cannot date an already-settled child's handoff as new."""
    from supervisor import cancel_publication

    child_id = "already-cancelled-child"
    write_task_result(qenv.drive, child_id, STATUS_RUNNING, parent_task_id="parent", root_task_id="parent",
                      delegation_role="subagent")
    ci.request_cancel(qenv.drive, child_id, reason="Stop")
    emitted = []
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_kwargs: types.SimpleNamespace(put=emitted.append))

    def concurrent_winner(drive, task_id, status, **fields):
        assert task_id == child_id and status == STATUS_CANCELLED
        write_task_result(drive, task_id, STATUS_CANCELLED, result="An earlier custody settled this child.")
        return write_task_result(drive, task_id, status, **fields)

    monkeypatch.setattr("ouroboros.task_results.write_task_result", concurrent_winner)
    assert cancel_publication._finalize_cancel_intent_on_miss(qenv.q, child_id) == qenv.q.CANCEL_CANCELLED
    stored = load_task_result(qenv.drive, child_id)
    assert stored["status"] == STATUS_CANCELLED and terminal_time_fact(stored)["source"] == "unknown"
    [terminal] = [frame for frame in emitted if frame["type"] == "task_done"]
    assert terminal["task_id"] == child_id and "ts" not in terminal


@pytest.mark.parametrize("runner_terminal", [False, True], ids=["already-settled", "presence-terminal"])
def test_cascade_without_exact_claim_preserves_a_concurrent_single_stop(qenv, monkeypatch, runner_terminal):
    from ouroboros import presence_runner

    drive, root, child = qenv.drive, "covering-root", "covered-member"
    write_task_result(drive, root, STATUS_RUNNING)
    write_task_result(drive, child, STATUS_RUNNING if runner_terminal else STATUS_COMPLETED,
                      parent_task_id=root, root_task_id=root, delegation_role="subagent",
                      **({"execution_owner": {"kind": "presence"}} if runner_terminal else {}))
    cascade = ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE)
    claim_intent, other_claim = qenv.tl._claim_intent, {}

    def after_claim_read(queue, task_id):
        claim = claim_intent(queue, task_id)
        if task_id == child:
            assert not claim
            ci.request_cancel(drive, child, scope=ci.SCOPE_SINGLE, allow_settled_target=True)
            other_claim.update(ci.claim_intent(drive, child, owner="concurrent-custody"))
            if runner_terminal:
                write_task_result(drive, child, STATUS_COMPLETED, result="Natural completion")
        return claim

    monkeypatch.setattr(qenv.tl, "_claim_intent", after_claim_read)
    monkeypatch.setattr(presence_runner, "presence_execution_witness", lambda *_a, **_kw: True)
    assert qenv.tl.cancel_task_custody(child, deliver=False, cascade_claim=cascade) == qenv.tl.CANCEL_ALREADY_SETTLED
    assert other_claim["state"] == ci.INTENT_CLAIMED
    assert ci.active_intent(drive, child, strict=True) == other_claim


@pytest.mark.parametrize("guarded_retry", [False, True], ids=["fresh-child", "guarded-root-retry"])
def test_cancel_on_miss_keeps_guard_and_publication_clock_separate(qenv, monkeypatch, guarded_retry):
    from supervisor import cancel_publication

    drive, logical, tid = qenv.drive, "miss-logical", "miss-physical"
    if guarded_retry:
        _write_root_retry_pair(drive, logical, tid, new_status=STATUS_RUNNING)
        stop = ci.request_cancel(drive, logical, scope=ci.SCOPE_CASCADE, source="owner")
        ci.request_cancel(drive, tid, source=ci._LATCH_SOURCE, latch_cascade_request=stop["request_id"])
    else:
        write_task_result(drive, tid, STATUS_RUNNING, parent_task_id=logical, root_task_id=logical,
                          delegation_role="subagent")
        stop = ci.request_cancel(drive, tid, source="owner")
    claim = qenv.tl._claim_intent(qenv.q, tid)
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_: bus)
    published = "2026-12-18T06:00:03+00:00"
    monkeypatch.setattr(cancel_publication, "utc_now_iso", lambda: published)

    assert cancel_publication._finalize_cancel_intent_on_miss(qenv.q, tid, intent=claim, deliver=False) == qenv.q.CANCEL_CANCELLED
    stored = load_task_result(drive, tid, strict=True)
    assert stored["status"] == STATUS_CANCELLED and terminal_time_fact(stored)["source"] == "unknown"
    assert stored["cancel_origin"]["request_id"] == stop["request_id"]
    assert "parent_decision" not in stored
    done, = (event for event in bus.events if event["type"] == "task_done")
    assert done["task_id"] == tid and done["status"] == STATUS_CANCELLED
    assert ci.active_intent(drive, tid, strict=True) is None
    if guarded_retry:
        assert "ts" not in done and "parent_task_id" not in done
        assert stored["cancel_origin_copy"] == {"task_id": logical, "request_id": stop["request_id"]}
        assert ci.active_intent(drive, logical, strict=True)["request_id"] == stop["request_id"]
    else:
        assert done["parent_task_id"] == logical and done["ts"] == published
        assert "cancel_origin_copy" not in stored


def test_conversation_stop_scan_under_q_distinguishes_absence_from_unreadable(qenv, monkeypatch):
    from supervisor import conversation_lane

    root, tid = qenv.drive, "awaiting-turn"
    rows = [{"task": {"id": tid}}]
    forensic = []
    monkeypatch.setattr(qenv.workers, "DRIVE_ROOT", root)
    monkeypatch.setattr(conversation_lane, "_STOPS_READ", (None, ({}, [])))
    monkeypatch.setattr(ci, "_forensic", lambda _root, event: forensic.append(event))
    # Fail the metadata probe and the real canonical read independently. The error probe
    # must enter that reader, even after a prior absent-file pass.
    path = types.SimpleNamespace(stat=lambda: None, read_text=lambda **_: None)
    monkeypatch.setattr(ci, "_intents_path_read", lambda _root: path)

    def missing():
        raise FileNotFoundError("gone")

    def denied_stat():
        raise PermissionError("unreadable projection metadata")

    def denied_read(**_):
        raise PermissionError("unreadable projection body")

    path.stat = missing
    path.read_text = lambda **_: pytest.fail("opened a missing projection under Q")
    with qenv.q._queue_lock:
        assert conversation_lane._held_by_a_stop(rows) == set()
    assert not forensic
    path.stat, path.read_text = denied_stat, denied_read
    with qenv.q._queue_lock:
        assert conversation_lane._held_by_a_stop(rows) == set()
    assert [(event["event"], event["op"], event["error"]) for event in forensic] == [
        ("projection_corrupt_refused", "active_intents", "unreadable projection body"),
    ]


def test_watchdog_sweep_feeds_open_and_stale_claimed_intents(qenv, monkeypatch):
    fed: list[str] = []
    monkeypatch.setattr(qenv.q, "cancel_task_custody",
                        lambda tid, **_kw: fed.append(tid) or "cancelled")

    now = 1_000_000.0
    # Open old intent: fed.
    ci.request_cancel(qenv.drive, "old1")
    # Freshly claimed intent: custody in flight — left alone.
    ci.request_cancel(qenv.drive, "claimed1")
    ci.claim_intent(qenv.drive, "claimed1", owner="cancel_task_custody")

    from datetime import datetime, timezone
    aged = datetime.fromtimestamp(now - 60, tz=timezone.utc).isoformat()
    stale = datetime.fromtimestamp(now - ci.CLAIM_STALE_SEC - 5, tz=timezone.utc).isoformat()
    # Rewrite provenance directly (test-only): age the open intent past the
    # watchdog min-age and make one claim stale.
    store = qenv.drive / "state" / "cancel_intents.json"
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"]["old1"]["requested_at"] = aged
    claimed_now = datetime.fromtimestamp(now - 1, tz=timezone.utc).isoformat()
    data["intents"]["claimed1"]["claimed_at"] = claimed_now
    data["intents"]["claimed1"]["requested_at"] = aged
    store.write_text(json.dumps(data), encoding="utf-8")

    outcomes = qenv.tl.sweep_cancel_intents(now=now)
    assert fed == ["old1"]
    assert outcomes == {"old1": "cancelled"}
    ci.settle_intent(qenv.drive, "old1", outcome="cancelled")  # what real custody does

    # GR3-2: the same claim gone STALE while its claimant pid (this test
    # process) probes ALIVE is NEVER stolen by age — the live owner settles or
    # releases; stealing it would let two custodies double-settle.
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"]["claimed1"]["claimed_at"] = stale
    store.write_text(json.dumps(data), encoding="utf-8")
    fed.clear()
    qenv.tl.sweep_cancel_intents(now=now)
    assert fed == []

    # Stale with liveness UNKNOWN (pid missing — the incident shape: custody
    # died mid-teardown before/without a readable pid) IS still recoverable.
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"]["claimed1"].pop("claim_pid", None)
    store.write_text(json.dumps(data), encoding="utf-8")
    fed.clear()
    qenv.tl.sweep_cancel_intents(now=now)
    assert fed == ["claimed1"]

    # A brand-new intent is left one tick for its own control event.
    fed.clear()
    ci.request_cancel(qenv.drive, "young1")
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"]["young1"]["requested_at"] = datetime.fromtimestamp(
        now - 1, tz=timezone.utc,
    ).isoformat()
    store.write_text(json.dumps(data), encoding="utf-8")
    qenv.tl.sweep_cancel_intents(now=now)
    assert "young1" not in fed


@pytest.mark.parametrize("case", [
    "rekeyed", "root-only", "write-refused", "lineage-unreadable", "parked-close",
    "cascade-read-failed", "pre-summary-read-failed", "replaced-after-summary",
])
def test_watchdog_settles_exact_retry_latch_before_cascade_summary(qenv, monkeypatch, case):
    import time

    from ouroboros import startup_migrations, store, task_results
    from supervisor import terminal_delivery

    drive, root, physical = qenv.drive, "logical-cascade", "latched-retry"
    events = []
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_kw: types.SimpleNamespace(put=events.append))
    startup_migrations.prepare_startup_state(drive)
    _write_root_retry_pair(drive, root, physical, new_status=STATUS_CANCEL_REQUESTED)
    if case == "rekeyed":
        from ouroboros.gateway.tasks import _record_stop

        single = _record_stop(physical, cascade=False, stop_action_id="")
        cascade = _record_stop(root, cascade=True, stop_action_id="")
    else:
        single = None if case == "root-only" else ci.request_cancel(drive, physical, source="http_single")
        cascade = ci.request_cancel(drive, root, source="http_cascade", scope=ci.SCOPE_CASCADE,
                                    requested_stop_policy=ci.STOP_POLICY_IMMEDIATE, allow_settled_target=True)
    if single is not None:
        assert cascade["request_id"] == single["request_id"]
    if case == "parked-close":
        close = ci.request_cancel(drive, physical, source=ci.PARKED_CLOSE_SOURCE,
                                  parked_close={"token": "exact-park", "group_request": "group"})
    startup_migrations.prepare_startup_state(drive)
    assert ci.active_intent(drive, physical) is None
    assert qenv.q.PENDING == [] and qenv.q.RUNNING == {} and qenv.workers.WORKERS == {}

    summaries = []
    current = cascade
    replace_after_summary = case == "replaced-after-summary"

    def owe_summary(_drive, task_id, _row, outcomes, *, intent=None, queued=False):
        nonlocal current, replace_after_summary
        assert task_id == root
        assert load_task_result(drive, physical, strict=True)["status"] == STATUS_CANCELLED
        active = ci.active_intent(drive, root, strict=True)
        assert active["request_id"] == current["request_id"]
        if intent is not None:
            assert (intent["request_id"], intent["generation"]) == (active["request_id"], active["generation"])
        if not summaries and case != "pre-summary-read-failed":
            assert outcomes[physical] == qenv.tl.CANCEL_CANCELLED
        summaries.append(active["request_id"])
        if replace_after_summary:
            replace_after_summary = False
            # Another driver finishes this Stop and a separate Stop is admitted
            # before the first driver's final write; it cannot settle the second.
            assert ci.settle_intent(drive, root, outcome="cancelled", allow_cascade_scope=True,
                                    request_id=active["request_id"], expected_generation=active["generation"])
            current = ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE, allow_settled_target=True)
        return True

    monkeypatch.setattr(terminal_delivery, "deliver_cascade_summary", owe_summary)
    # Real watchdog, scope dispatch, custody and SQLite writes; no workers or external runs.
    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    key = cascade["request_id"]
    if case == "write-refused":
        write = task_results.write_task_result

        def refuse_physical(root_dir, tid, status, **fields):
            if tid == physical and status == STATUS_CANCELLED:
                raise store.StoreBusy("synthetic latch write contention")
            return write(root_dir, tid, status, **fields)

        with monkeypatch.context() as refusal:
            refusal.setattr(task_results, "write_task_result", refuse_physical)
            assert sweep()[root] == qenv.tl.CANCEL_FAILED
        assert ci.active_intent(drive, root)["request_id"] == key and not summaries
        assert ci.active_intent(drive, physical)["cascade_latch"] == key  # refeed still owes only the tree summary
        assert load_task_result(drive, physical)["status"] == STATUS_CANCEL_REQUESTED
    elif case == "lineage-unreadable":
        from tests._store_shared import unreadable_result

        with monkeypatch.context() as refusal:
            unreadable_result(refusal, physical, root=drive)
            assert sweep()[root] == qenv.tl.CANCEL_FAILED
        assert ci.active_intent(drive, root)["request_id"] == key and not summaries
    elif case == "parked-close":
        # Judge the cascade tick alone before the independent Close gets its own drive.
        assert qenv.tl.drive_cancel_intent_scope(root) == qenv.tl.CANCEL_FAILED
        assert ci.active_intent(drive, physical, include_close=True)["request_id"] == close["request_id"]
        assert load_task_result(drive, physical)["status"] == STATUS_CANCEL_REQUESTED and not summaries
        # A withdrawn Close is no authority; it leaves the independent Stop to settle the latch.
        ci.settle_intent(drive, physical, outcome=ci.SETTLED_NOT_FOUND, request_id=close["request_id"])
    elif case in {"cascade-read-failed", "pre-summary-read-failed"}:
        read = ci.active_intent
        root_reads = 0
        fail_next = False
        failed_read = False
        subtree_live_reason = qenv.tl.task_subtree_live_reason

        def before_summary(*args, **kwargs):
            nonlocal fail_next
            waiting = subtree_live_reason(*args, **kwargs)
            fail_next = case == "pre-summary-read-failed" and kwargs.get("ignore_intents", False)
            return waiting

        def refuse_one_read(root_dir, tid, **kwargs):
            nonlocal root_reads, failed_read
            if tid == root:
                root_reads += 1
                # Strict scope dispatch has read the current request first.
                at_start = case == "cascade-read-failed" and root_reads == 2
                if not failed_read and (at_start or fail_next):
                    failed_read = True
                    raise OSError("synthetic transient cancel-intent read failure")
            return read(root_dir, tid, **kwargs)

        with monkeypatch.context() as refusal:
            refusal.setattr(ci, "active_intent", refuse_one_read)
            refusal.setattr(qenv.tl, "task_subtree_live_reason", before_summary)
            assert sweep()[root] == qenv.tl.CANCEL_FAILED
        assert failed_read and not summaries
        assert ci.active_intent(drive, root, strict=True)["request_id"] == key
        expected = STATUS_CANCEL_REQUESTED if case == "cascade-read-failed" else STATUS_CANCELLED
        assert load_task_result(drive, physical, strict=True)["status"] == expected
    elif case == "replaced-after-summary":
        assert sweep()[root] == qenv.tl.CANCEL_FAILED
        assert summaries == [key] and current["request_id"] != key
        assert ci.active_intent(drive, root, strict=True)["request_id"] == current["request_id"]

    assert sweep()[root] == qenv.tl.CANCEL_CANCELLED
    expected_summaries = [key, current["request_id"]] if case == "replaced-after-summary" else [key]
    assert summaries == expected_summaries and ci.active_intents(drive, include_close=True) == {}
    assert load_task_result(drive, physical, strict=True)["status"] == STATUS_CANCELLED
    if case == "rekeyed":
        from ouroboros.task_status import load_effective_task_result

        row = load_task_result(drive, physical, strict=True)
        assert row["cancel_observation"] == cascade["observation"]
        assert "parent_decision" not in row  # the covering HTTP Stop is not a parent's decision
        effective = load_effective_task_result(drive, root)
        assert effective["cancel_origin"] == row["cancel_origin"]
        origin = effective["cancel_origin"]
        assert (origin["source"], origin["request_id"], origin["scope"]) == ("http_single", key, ci.SCOPE_CASCADE)
        assert origin["request_origin"] == {"kind": "http_client", "source": "http_single"}
    assert sum(event.get("type") == "task_done" and event.get("task_id") == physical for event in events) == 1
    assert sweep() == {}


def test_watchdog_keeps_cascade_open_over_unproved_retry_chain(qenv, monkeypatch, caplog):
    import time

    from ouroboros import startup_migrations, store
    from ouroboros.startup_task_files import startup_tree_exclusions
    from supervisor import terminal_delivery

    drive, root, middle, leaf = qenv.drive, "logical-cascade", "latched-retry", "completed-retry"
    bus, summaries, custody_targets = _CaptureQueue(), [], []
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda **_kw: bus)
    monkeypatch.setattr(terminal_delivery, "deliver_cascade_summary",
                        lambda *args, **kwargs: summaries.append(args[1]) or True)
    custody = qenv.q.cancel_task_custody

    def track_custody(task_id, **kwargs):
        custody_targets.append(task_id)
        return custody(task_id, **kwargs)

    monkeypatch.setattr(qenv.q, "cancel_task_custody", track_custody)
    startup_migrations.prepare_startup_state(drive)
    _write_root_retry_pair(drive, root, middle, new_status=STATUS_CANCEL_REQUESTED)
    cascade = ci.request_cancel(drive, root, source="http_cascade", scope=ci.SCOPE_CASCADE,
                                requested_stop_policy=ci.STOP_POLICY_IMMEDIATE, allow_settled_target=True)
    # Even reciprocal metadata cannot prove a second new-id retry: the retired writer allowed only one.
    write_task_result(drive, middle, STATUS_CANCEL_REQUESTED, superseded_by=leaf, retry_task_id=leaf)
    write_task_result(drive, leaf, STATUS_COMPLETED, root_task_id=root, delegation_role="root",
                      supersedes_task_id=middle, original_task_id=middle, timeout_retry_from=middle,
                      result="  Natural completion\n")
    startup_migrations.prepare_startup_state(drive)
    with store.open_store(drive, write=False) as txn:
        before = tuple(txn.body_text(tid) for tid in (root, middle, leaf))

    for _ in range(2):
        caplog.clear()
        assert qenv.tl.sweep_cancel_intents(now=time.time() + 60) == {root: qenv.tl.CANCEL_FAILED}
        assert any(record.name == "supervisor.cancel_publication" and record.exc_info
                   and isinstance(record.exc_info[1], ci.CancelIntentLineageIndeterminate)
                   for record in caplog.records)
        active = ci.active_intents(drive, include_close=True, strict=True)
        assert set(active) == {root}
        assert active[root]["request_id"] == cascade["request_id"]
        assert active[root]["scope"] == ci.SCOPE_CASCADE and active[root]["state"] == ci.INTENT_REQUESTED
        assert set(custody_targets) == {root} and not summaries
        assert not [event for event in bus.events if event.get("type") in {"task_done", "send_message"}]
        assert not terminal_delivery.pending_deliveries(drive, strict=True)
        assert startup_tree_exclusions(drive) == ({root, middle, leaf}, "")
        with store.open_store(drive, write=False) as txn:
            assert tuple(txn.body_text(tid) for tid in (root, middle, leaf)) == before


@pytest.mark.parametrize("cascade", [True, False], ids=["recovered-cascade", "single"])
def test_miss_lane_owes_only_one_receipt_with_the_physical_answer_after_retry(qenv, monkeypatch, cascade):
    import time

    from ouroboros import startup_migrations, store, task_results
    from supervisor import terminal_delivery

    drive, root, physical, chat = qenv.drive, "receipt-root", "receipt-leaf", 77
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    reply = "This is the last response of the physical attempt."
    predecessor = "This is a different response from the interrupted attempt."
    initial = STATUS_CANCEL_REQUESTED if cascade else STATUS_RUNNING
    if cascade:
        startup_migrations.prepare_startup_state(drive)
        _write_root_retry_pair(drive, root, physical, new_status=initial)
        write_task_result(drive, root, "interrupted", chat_id=chat)
        _seed_llm_response(drive, root, predecessor)
    write_task_result(drive, physical, initial, chat_id=chat)
    _seed_llm_response(drive, physical, reply)
    target = root if cascade else physical
    scope = ci.SCOPE_CASCADE if cascade else ci.SCOPE_SINGLE
    request = ci.request_cancel(drive, target, scope=scope)
    if cascade:
        startup_migrations.prepare_startup_state(drive)
        assert ci.active_intent(drive, physical) is None
    assert not qenv.q.PENDING and not qenv.q.RUNNING and not qenv.workers.WORKERS
    write = task_results.write_task_result

    def refuse_leaf(root_dir, tid, status, **fields):
        if tid == physical and status == STATUS_CANCELLED:
            raise store.StoreBusy("synthetic contention at the terminal write")
        return write(root_dir, tid, status, **fields)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    with monkeypatch.context() as refusal:
        refusal.setattr(task_results, "write_task_result", refuse_leaf)
        assert sweep()[target] == qenv.tl.CANCEL_FAILED
    assert ci.active_intent(drive, target, strict=True)["request_id"] == request["request_id"]
    assert load_task_result(drive, physical, strict=True)["status"] == initial
    assert not terminal_delivery.pending_deliveries(drive, strict=True)
    assert not [e for e in bus.events if e.get("type") == "send_message"]

    assert sweep()[target] == qenv.tl.CANCEL_CANCELLED
    assert load_task_result(drive, physical, strict=True)["status"] == STATUS_CANCELLED
    assert not ci.active_intents(drive, strict=True)
    assert not sweep()
    owed, = terminal_delivery.pending_deliveries(drive, strict=True)
    sent, = (e for e in bus.events if e.get("type") == "send_message")
    delivery_id = f"{'cascade' if cascade else 'cancel'}:{target}:{request['request_id']}"
    assert owed["delivery_id"] == sent["delivery_id"] == delivery_id
    assert owed["text"] == sent["text"] and sent["chat_id"] == chat
    assert reply in sent["text"] and predecessor not in sent["text"]


@pytest.mark.parametrize("case", ["single", "single-adoption-busy", "recovered-cascade-leaf"])
def test_miss_lane_stops_own_bound_run_while_completed_copyback_is_owed(qenv, monkeypatch, case):
    import errno
    import time

    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import delegate_custody, delegate_custody_reconcile, headless, history_retention, startup_migrations
    from ouroboros import usage_store
    from ouroboros.delegate_custody_current import run
    from ouroboros.gateway import tasks
    from supervisor import terminal_delivery
    from tests._delegated_transport_shared import _LiveRunStub

    cascade = case == "recovered-cascade-leaf"
    drive, logical, tid, chat = qenv.drive, "copyback-root", "failed-copyback", 77
    target = logical if cascade else tid
    billing_group = {"billing_group_id": target, "billing_group_limit_usd": 5.0,
                     "billing_group_limit_source": "initial_task_admission"}
    if cascade:
        startup_migrations.prepare_startup_state(drive)
        _write_root_retry_pair(drive, logical, tid, new_status=STATUS_CANCEL_REQUESTED)
        write_task_result(drive, logical, "interrupted", chat_id=chat, billing_group=billing_group)
    child = headless.prepare_task_drive(drive, tid, "empty")
    write_task_result(drive, tid, STATUS_CANCEL_REQUESTED if cascade else STATUS_RUNNING,
                      chat_id=chat, child_drive_root=str(child),
                      **({} if cascade else {"billing_group": billing_group}))
    initial = load_task_result(drive, tid, strict=True)
    reply = "The author finished; the unsupervised leaf is still running."
    write_task_result(child, tid, STATUS_COMPLETED, chat_id=chat, result=reply)
    producer = load_task_result(child, tid, strict=True)
    own, review, foreign, lookup = "run-bc19", "run-bc19-review", "run-bc19-other", "run-bc19-lookup"
    monkeypatch.setattr(delegate_custody, "_CUSTODY", {})
    route = "codex"
    for rid, owner, category, source in ((own, tid, "subagent", "delegated_subagent"),
                                         (review, tid, "review", "review_substrate_commit"),
                                         (foreign, "other-task", "subagent", "delegated_subagent")):
        assert delegate_custody.record_started(drive, delegate_custody.RunCustody(
            run_id=rid, task_id=owner, route_id=route, category=category, source=source, ledger_root=str(drive),
            root_task_id=target if owner == tid else owner))
    if case == "single-adoption-busy":
        assert delegate_custody.record_started(drive, delegate_custody.RunCustody(
            run_id=lookup, task_id=tid, route_id=route, category="subagent", source="delegated_subagent",
            ledger_root=str(drive), root_task_id=target, resume_start_state="unknown"))
    delegate_custody._CUSTODY.clear()  # the gone worker's memo cannot supply the Stop

    class Engine(_LiveRunStub):
        def get_run(self, rid, *, timeout_sec=None):
            assert rid in {own, review, lookup}  # never another task's run
            state = "cancelled" if any(r == rid for r, _ in self.cancels) else "running"
            return {"runId": rid, "summary": {"state": state, "spendUsd": 0.0}}

    engine, bus = Engine(), _CaptureQueue()
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", lambda: engine)
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    before_tree_stop = []
    if cascade:
        stop_tree = delegate_custody_reconcile.stop_tree_runs

        def observe_tree_stop(root, task_id, **kwargs):
            # The later tree-wide Stop also reaches these runs. Observe before
            # it can mask a lost Stop in the exact leaf's copy-back failure lane.
            ordinary, reviewer = run(root, own), run(root, review)
            before_tree_stop.append((ordinary.terminal_state, reviewer.terminal_state, reviewer.settled))
            return stop_tree(root, task_id, **kwargs)

        monkeypatch.setattr(delegate_custody_reconcile, "stop_tree_runs", observe_tree_stop)
    app = Starlette(routes=[Route("/api/tasks/{task_id}/cancel", tasks.api_task_cancel, methods=["POST"]),
                           Route("/api/tasks/{task_id}", tasks.api_task_get)])
    app.state.drive_root = drive

    def full(root, source, task_id, row, **kwargs):
        assert (root, source, task_id, row["result"]) == (drive, child, tid, reply)
        claim = ci.active_intent(drive, tid, strict=True)
        assert claim["state"] == ci.INTENT_CLAIMED
        if cascade:
            assert claim["cascade_latch"] == ci.active_intent(drive, logical, strict=True)["request_id"]
        raise OSError(errno.ENOSPC, "synthetic copy-back failure")

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    def messages():
        return [evt for evt in bus.events if evt.get("type") == "send_message"]

    with TestClient(app) as client:
        with monkeypatch.context() as failed:
            failed.setattr(history_retention, "prepare_result_retention", full)
            response = client.post(f"/api/tasks/{target}/cancel", json={"cascade": True} if cascade else {})
            assert response.status_code == 202
            ack = response.json()
            assert (ack["cancel_state"], ack["reason_code"]) == ("pending", "teardown_unconfirmed")
            # A durable same-run read-back, not just receipt of a cancel call.
            ordinary = run(drive, own)
            assert ordinary.terminal_state == "cancelled" and ordinary.ledger_recorded and ordinary.settled
            if cascade:
                assert before_tree_stop == [("cancelled", "", False)]
            else:
                assert engine.cancels == [(own, "owner_task_gone")]
            assert sweep()[target] == qenv.tl.CANCEL_FAILED  # persistent, not a one-shot exception
            assert ci.active_intent(drive, target, strict=True)["request_id"] == ack["request_id"]
            pending = ci.active_intent(drive, tid, strict=True)
            assert pending["state"] == ci.INTENT_REQUESTED
            assert pending["cascade_latch" if cascade else "request_id"] == ack["request_id"]
            assert "OSError" in pending["last_error"]
            assert load_task_result(drive, tid, strict=True) == initial
            assert load_task_result(child, tid, strict=True) == producer
            assert not terminal_delivery.pending_deliveries(drive, strict=True) and not messages()
            # Detail can already read the replica even though it has not been copied or announced.
            detail = client.get(f"/api/tasks/{tid}")
            assert detail.status_code == 200
            assert (detail.json()["status"], detail.json()["result"]) == (STATUS_COMPLETED, reply)
            assert "cancel_state" not in detail.json()

        if case == "single-adoption-busy":
            from ouroboros import store, task_results

            adopt = headless.adopt_child_drive
            armed = False

            def adopt_then_contend(*args, **kwargs):
                nonlocal armed
                row = adopt(*args, **kwargs)
                assert row["status"] == STATUS_COMPLETED and row["result"] == reply
                armed = True
                return row

            def read_once_busy(root, task_id, **kwargs):
                nonlocal armed
                if armed and root == drive and task_id == tid:
                    armed = False
                    raise store.StoreBusy("one busy read after durable adoption")
                return load_task_result(root, task_id, **kwargs)

            monkeypatch.setattr(headless, "adopt_child_drive", adopt_then_contend)
            monkeypatch.setattr(task_results, "load_task_result", read_once_busy)
        assert sweep()[target] == (qenv.tl.CANCEL_CANCELLED if cascade else qenv.tl.CANCEL_ALREADY_SETTLED)
        if case == "single-adoption-busy":
            assert not run(drive, lookup).settled
        assert load_task_result(drive, tid, strict=True)["result"] == reply
        assert load_task_result(child, tid, strict=True) == producer
        assert client.get(f"/api/tasks/{tid}").json()["status"] == STATUS_COMPLETED
        assert not ci.active_intents(drive, strict=True)
        owed, = terminal_delivery.pending_deliveries(drive, strict=True)
        sent, = messages()
        assert sent["delivery_id"] == owed["delivery_id"] and reply in sent["text"]
        if cascade:
            assert sent["delivery_id"] == f"cascade:{logical}:{ack['request_id']}"
        assert terminal_delivery.register_delivery(drive, owed["delivery_id"])
        assert not sweep() and messages() == [sent]
        assert not terminal_delivery.pending_deliveries(drive, strict=True)
        assert [cancel for cancel in engine.cancels if cancel[0] == own] == [(own, "owner_task_gone")]
        assert not run(drive, foreign).settled
        if cascade:
            assert engine.cancels == [(own, "owner_task_gone"), (review, "owner_task_gone")]
            assert run(drive, review).settled
        else:
            assert engine.cancels == [(own, "owner_task_gone")]
            assert not run(drive, review).settled
    with usage_store.read(drive) as ledger:
        booked = [row for row in ledger.attempts() if row["kind"] == "subscription_session"]
    assert sorted(row["run_id"] for row in booked) == sorted((own, review) if cascade else (own,))
    assert all(row["task_id"] == tid and row["root_task_id"] == row["billing_group_id"] == target
               and row["subscription_route"] == route and row["state"] == "settled"
               and row["cost_usd"] == 0.0 and row["cost_final"] for row in booked)


@pytest.mark.parametrize("case", ["cascade", "single", "absent", "set-aside", "completed-with-predecessor",
                                  "silent-retry", "running-retry", "scheduled-retry"])
def test_miss_lane_defers_cancel_when_the_child_result_cannot_be_adopted(qenv, monkeypatch, case):
    import time
    from pathlib import Path

    from ouroboros import headless, startup_migrations, task_custody
    from ouroboros.observability import preserved_salvage_path, preserve_salvaged_output
    from ouroboros.task_status import load_effective_task_result
    from supervisor import terminal_delivery

    drive, root, physical, chat = qenv.drive, "replica-root", "replica-leaf", 77
    cascade = case not in {"single", "set-aside"}
    silent = case == "silent-retry"
    keeps_predecessor = case in {"completed-with-predecessor", "silent-retry"}
    restored_retry = case in {"running-retry", "scheduled-retry"}
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    # Both generations of the copy-back path take this same on-disk lock.
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0.05)
    initial = STATUS_CANCEL_REQUESTED if cascade and not restored_retry else STATUS_RUNNING
    if case == "scheduled-retry":
        initial = STATUS_SCHEDULED  # the durable mirror failed after assignment
    if cascade:
        startup_migrations.prepare_startup_state(drive)
        _write_root_retry_pair(drive, root, physical, new_status=initial)
        write_task_result(drive, root, "interrupted", chat_id=chat)
    if keeps_predecessor:
        predecessor = "Saved intermediate text from an earlier attempt."
        _seed_llm_response(drive, root, predecessor)
    child = headless.prepare_task_drive(drive, physical, "empty")
    write_task_result(drive, physical, initial, chat_id=chat, child_drive_root=str(child))
    reply = "Completed on the physical attempt before Stop."
    if case == "set-aside":
        from ouroboros.store_import import ensure_current_store
        from ouroboros.task_results import TaskResultSetAside, task_result_path

        legacy = task_result_path(child, physical)
        legacy.write_text(json.dumps({"task_id": physical, "status": STATUS_COMPLETED, "result": reply}),
                          encoding="utf-8")  # unstamped; import holds the identity without admitting this body
        source = legacy.read_bytes()
        ensure_current_store(child, with_children=False)
        quarantined = legacy.parent / "quarantine" / legacy.name
        assert quarantined.read_bytes() == source
        assert load_task_result(child, physical) is None
        with pytest.raises(TaskResultSetAside):
            load_task_result(child, physical, strict=True)
    elif case != "absent":
        write_task_result(child, physical, STATUS_COMPLETED, result=reply, chat_id=chat,
                          **({"wake_silent": True, "owner_message_sent": True} if silent else {}))
        producer = load_task_result(child, physical, strict=True)
    else:
        assert load_task_result(child, physical, strict=True) is None
    target = root if cascade else physical
    request = ci.request_cancel(drive, target, scope=ci.SCOPE_CASCADE if cascade else ci.SCOPE_SINGLE,
                                requested_stop_policy=ci.STOP_POLICY_FINALIZE if case == "scheduled-retry" else "")
    if cascade:
        startup_migrations.prepare_startup_state(drive)
        assert ci.active_intent(drive, physical) is None
    if restored_retry:
        from supervisor.queue_snapshot import _fence_snapshot_running_rows

        # Restore hands the lost running row to its already-open logical Stop.
        assert _fence_snapshot_running_rows([{"id": physical}], restored_ids=set()) == [physical]
        assert ci.active_intent(drive, physical, strict=True) is None
        assert ci.active_intent(drive, root, strict=True)["request_id"] == request["request_id"]
        assert not qenv.q.PENDING and not qenv.q.RUNNING
        predecessor_before = load_task_result(drive, root, strict=True)
    if keeps_predecessor:
        # A receipt left before the retry's completion wins. The old copy remains
        # evidence; it must stop being advertised as this delivery's full answer.
        did = f"cascade:{root}:{request['request_id']}"
        old_copy = preserve_salvaged_output(drive, root, predecessor)
        terminal_delivery._persist_cancel_receipt(drive, root, settled_status=STATUS_CANCELLED, outcome="stopped",
                                                  delivery_id=did, preserved_path=old_copy, preview_omitted=7)
        assert load_task_result(drive, root, strict=True)["cancel_receipt"]["salvage"]["preserved"]

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    if case == "set-aside":
        assert sweep()[target] == qenv.tl.CANCEL_FAILED
        pending = ci.active_intent(drive, target, strict=True)
        assert pending["request_id"] == request["request_id"] and "TaskResultSetAside" in pending["last_error"]
        assert load_task_result(drive, physical, strict=True)["status"] == initial
        assert quarantined.read_bytes() == source
        assert not terminal_delivery.pending_deliveries(drive, strict=True)
        assert not [e for e in bus.events if e.get("type") == "send_message"]
        return

    if case != "absent":
        with task_custody.task_custody_lock(drive, physical) as locked:
            assert locked
            assert sweep()[target] == qenv.tl.CANCEL_FAILED
            pending = ci.active_intent(drive, target, strict=True)
            assert pending["request_id"] == request["request_id"]
            leaf_intent = ci.active_intent(drive, physical, strict=True)
            assert leaf_intent["state"] == ci.INTENT_REQUESTED and "CustodyBusy" in leaf_intent["last_error"]
            if restored_retry:
                assert load_task_result(drive, root, strict=True) == predecessor_before
            assert load_task_result(drive, physical, strict=True)["status"] == initial
            assert load_task_result(child, physical, strict=True) == producer
            assert not terminal_delivery.pending_deliveries(drive, strict=True)
            assert not [e for e in bus.events if e.get("type") == "send_message"]

    assert sweep()[target] == (qenv.tl.CANCEL_CANCELLED if cascade else qenv.tl.CANCEL_ALREADY_SETTLED)
    row = load_task_result(drive, physical, strict=True)
    assert row["status"] == (STATUS_CANCELLED if case == "absent" else STATUS_COMPLETED)
    if case != "absent":
        assert row["result"] == reply and load_task_result(child, physical, strict=True) == producer
        owed, = terminal_delivery.pending_deliveries(drive, strict=True)
        assert (reply in owed["text"]) is not silent
        if case == "scheduled-retry":
            assert owed["delivery_id"] == terminal_delivery.delivery_id_for(physical, reply)
    if keeps_predecessor:
        sent, = (event for event in bus.events if event.get("type") == "send_message")
        assert sent["delivery_id"] == owed["delivery_id"] == did and sent["text"] == owed["text"]
        assert ("this is the completed answer" in sent["text"]) is not silent
        assert predecessor not in sent["text"]
        if silent:
            assert row["wake_silent"] is True and "its output stays in the task details" in sent["text"]
        assert terminal_delivery.register_delivery(drive, did)
        assert terminal_delivery.deliver_cascade_summary(drive, root, {}, {}, intent=request)
        assert not terminal_delivery.pending_deliveries(drive, strict=True)
        assert [event for event in bus.events if event.get("type") == "send_message"] == [sent]
        assert Path(preserved_salvage_path(drive, root)).read_bytes() == predecessor.encode("utf-8")
        assert load_task_result(drive, physical, strict=True) == row
        effective = load_effective_task_result(drive, root)
        assert effective["status"] == STATUS_COMPLETED and effective["result"].encode("utf-8") == reply.encode("utf-8")
        receipt = effective["cancel_receipt"]
        assert (receipt["settled_status"], receipt["delivery_id"], receipt["preview_omitted_chars"]) == (STATUS_COMPLETED, did, 0)
        assert receipt["salvage"] == {"path": "", "preserved": False}
    assert not ci.active_intents(drive, strict=True)


@pytest.mark.parametrize("cascade", [False, True], ids=["single", "cascade"])
def test_stop_waits_for_files_after_adopting_a_completed_workspace(qenv, monkeypatch, cascade):
    import time

    from ouroboros import headless, task_custody
    from supervisor import terminal_delivery as delivery

    drive, tid, chat = qenv.drive, "stop-workspace-replica", 77
    workspace = drive / "workspace-for-stop"
    workspace.mkdir()
    (workspace / "result.txt").write_text("unchanged shared file", encoding="utf-8")
    child = headless.prepare_task_drive(drive, tid, "empty")
    workspace_facts = {"workspace_root": str(workspace), "artifact_status": "pending", "task_attempt": 2, "chat_id": chat}
    write_task_result(drive, tid, STATUS_RUNNING, child_drive_root=str(child), **workspace_facts)
    stop = ci.request_cancel(drive, tid, scope=ci.SCOPE_CASCADE if cascade else ci.SCOPE_SINGLE)
    producer = write_task_result(child, tid, STATUS_COMPLETED, drive_root=str(child), result="The completed answer",
                                 **workspace_facts)
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    def delayed_capture(*_args, **_kwargs):
        raise task_custody.CustodyBusy("workspace save interrupted")

    with monkeypatch.context() as blocked:
        blocked.setattr(headless, "_finalize_task_artifacts_locked", delayed_capture)
        assert sweep() == {tid: qenv.tl.CANCEL_FAILED}
        retained = load_task_result(drive, tid, strict=True)
        assert retained["status"] == STATUS_COMPLETED and retained["result"] == producer["result"]
        assert retained["artifact_status"] in {"pending", "finalizing"}
        assert ci.active_intent(drive, tid, strict=True)["request_id"] == stop["request_id"]
        assert not delivery.pending_deliveries(drive, strict=True)
        assert not [event for event in bus.events if event.get("type") in {"send_message", "task_done"}]

    assert sweep() == {tid: qenv.tl.CANCEL_CANCELLED if cascade else qenv.tl.CANCEL_ALREADY_SETTLED}
    final = load_task_result(drive, tid, strict=True)
    assert (final["status"], final["artifact_status"], final["result"]) == (STATUS_COMPLETED, "ready", producer["result"])
    assert headless.current_workspace_manifest(drive, tid, final).is_file()
    assert load_task_result(child, tid, strict=True) == producer
    (owed,) = delivery.pending_deliveries(drive, strict=True)
    assert producer["result"] in owed["text"] and not ci.active_intents(drive, strict=True)


def _helper_ended_in_the_queue(qenv, monkeypatch, tid, *, left=None):
    """End a queued helper on its deadline through the real queue and reaper, before this attempt's first round.
    ``left`` is the row that its previous attempt wrote into the execution drive."""
    import queue as stdqueue
    import time

    from ouroboros import headless
    from supervisor import queue_timeouts

    drive, attempt = qenv.drive, 1 if left is None else 2
    lineage = {"chat_id": 77, "parent_task_id": "helper-parent", "root_task_id": "helper-parent",
               "delegation_role": "subagent"}
    write_task_result(drive, "helper-parent", STATUS_COMPLETED, chat_id=77, result="The parent work is done")
    child = headless.prepare_task_drive(drive, tid, "empty")
    write_task_result(drive, tid, STATUS_SCHEDULED, task_attempt=attempt, child_drive_root=str(child), **lineage)
    if left is not None:
        write_task_result(child, tid, left, task_attempt=1, **lineage)
    jobs = stdqueue.Queue()
    monkeypatch.setattr(qenv.q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(qenv.q, "_reap_queue", jobs)
    qenv.q.PENDING.append({"id": tid, "type": "task", "_attempt": attempt, "drive_root": str(child),
                           "child_drive_root": str(child), "budget_drive_root": str(drive),
                           "deadline_at": "2020-01-01T00:00:00Z", **lineage})
    with qenv.q._queue_lock:
        queue_timeouts._expire_pending_deadlines_locked(qenv.workers, time.time())
    queue_timeouts._reap_pending_deadline(jobs.get_nowait())
    ended = load_task_result(drive, tid, strict=True)
    assert (ended["status"], ended["reason_code"], ended["total_rounds"]) == ("failed", "deadline", 0)
    assert not qenv.q.PENDING
    return child, ended


@pytest.mark.parametrize("cascade", [False, True], ids=["single", "cascade"])
@pytest.mark.parametrize("case", ["never-ran", "open-earlier-attempt", "drive-removed",
                                  "drive-unreadable", "producer-may-write", "result-not-copied"])
def test_stop_of_an_ended_helper_waits_only_while_its_drive_can_still_give_an_ending(qenv, monkeypatch, case, cascade):
    """A readable drive that holds no ending owes the Stop nothing: it settles once, also after refused passes."""
    import errno
    import time

    from ouroboros import headless, task_custody
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.store import open_store
    from tests._store_shared import unreadable_result

    drive, tid, answer = qenv.drive, "ended-helper", "The answer still lying in the drive"
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    waits = case in {"drive-unreadable", "producer-may-write", "result-not-copied"}
    child, ended = _helper_ended_in_the_queue(
        qenv, monkeypatch, tid, left=STATUS_RUNNING if case in {"open-earlier-attempt", "drive-unreadable"} else None)
    if case == "drive-removed":  # ordinary retention takes such a drive while the Stop is open
        settled = task_custody.settle_child_drive(drive, tid, child, live=lambda _task: False)
        assert settled["status"] == "removed", settled
        ended = load_task_result(drive, tid, strict=True)  # the settlement records what it took on the row
    if case == "result-not-copied":
        write_task_result(child, tid, STATUS_COMPLETED, task_attempt=1, result=answer)
    stop = ci.request_cancel(drive, tid, scope=ci.SCOPE_CASCADE if cascade else ci.SCOPE_SINGLE,
                             allow_settled_target=True)

    def drive_debt():
        with open_store(drive, write=False) as txn:
            return txn.row(tid, "pending_drive"), txn.get_row("pending_drives", tid)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    debt = drive_debt()
    assert debt[0] == 1
    if waits:
        with monkeypatch.context() as held:
            if case == "drive-unreadable":
                unreadable_result(held, tid, root=child)
            elif case == "producer-may-write":
                held.setattr(qenv.q, "task_has_live_ownership", lambda *_args, **_kwargs: True)
            else:
                def full(*_args, **_kwargs):
                    raise OSError(errno.ENOSPC, "synthetic copy-back failure")

                held.setattr(headless, "write_task_result", full)
            for _pass in range(2):
                assert sweep() == {tid: qenv.tl.CANCEL_FAILED}
                assert ci.active_intent(drive, tid, strict=True)["request_id"] == stop["request_id"]
                assert load_task_result(drive, tid, strict=True) == ended and drive_debt() == debt

    assert sweep() == {tid: qenv.tl.CANCEL_CANCELLED if cascade else qenv.tl.CANCEL_ALREADY_SETTLED}
    assert not ci.active_intents(drive, strict=True)
    row = load_task_result(drive, tid, strict=True)
    if case == "result-not-copied":
        (late,) = row["late_attempt_results"]
        assert answer in read_actor_source_bytes(drive, tid, late["source_ref"]).decode("utf-8")
    else:
        assert {key: value for key, value in row.items() if key != "cancel_receipt"} == ended
        assert drive_debt() == debt  # the drive's own settlement still owes what it owed
    records = [drive / "state" / "cancel_intents.json", drive / "logs" / "supervisor.jsonl"]
    written = [path.read_bytes() for path in records]
    assert sweep() == {} and [path.read_bytes() for path in records] == written
    # Only the owner's Stop of a tree answers in the chat, once; a helper's own late Stop is the parent's news.
    assert len([event for event in bus.events if event.get("type") == "send_message"]) == int(cascade)


def _engine_with_open_runs(qenv, monkeypatch, tid, root, **runs):
    """An engine that obeys a cancel, and custody rows for ``runs`` (id=source) that a gone author left open on it."""
    from ouroboros import delegate_custody, delegate_custody_reconcile
    from tests._delegated_transport_shared import _LiveRunStub

    class Engine(_LiveRunStub):
        def get_run(self, rid, *, timeout_sec=None):
            state = "cancelled" if any(rid == stopped for stopped, _ in self.cancels) else self.state
            return {"runId": rid, "summary": {"state": state, "spendUsd": 0.0}}

    engine = Engine()
    monkeypatch.setattr(delegate_custody, "_CUSTODY", {})
    monkeypatch.setattr(delegate_custody_reconcile, "attach_only_gateway", lambda: engine)
    for rid, source in runs.items():
        assert delegate_custody.record_started(qenv.drive, delegate_custody.RunCustody(
            run_id=rid, task_id=tid, route_id="codex", category="review" if source.startswith("review") else "subagent",
            source=source, ledger_root=str(qenv.drive), root_task_id=root))
    delegate_custody._CUSTODY.clear()  # the gone worker's memo cannot supply the Stop
    return engine


@pytest.mark.parametrize("fault", ["engine-unreachable", "cancel-refused"])
def test_stop_of_an_ended_helper_without_an_ending_stays_open_until_its_own_run_is_stopped(qenv, monkeypatch, fault):
    """A deadline speaks for no paid run. The Stop that finds nothing to copy is its only canceller, so it cannot close
    over a run that may still work; a review panel's run is spared and holds nothing."""
    import time

    from ouroboros.delegate_custody_current import run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    drive, tid, asked = qenv.drive, "ended-helper", []
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: _CaptureQueue())
    engine = _engine_with_open_runs(qenv, monkeypatch, tid, "helper-parent",
                                    own="delegated_subagent", review="review_substrate_commit")
    _child, ended = _helper_ended_in_the_queue(qenv, monkeypatch, tid, left=STATUS_RUNNING)
    assert not engine.cancels  # the deadline spared both
    stop = ci.request_cancel(drive, tid, scope=ci.SCOPE_SINGLE, allow_settled_target=True)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    def unreachable(**_kwargs):
        asked.append("handshake")
        raise ClaudexorUnavailable("daemon_unreachable", "synthetic silent engine")

    def refuse(rid, reason=""):
        asked.append(rid)
        return {"accepted": False, "status": "refused"}

    with monkeypatch.context() as down:
        down.setattr(engine, *(("handshake", unreachable) if fault == "engine-unreachable" else ("cancel_run", refuse)))
        for passes in (1, 2):
            assert sweep() == {tid: qenv.tl.CANCEL_FAILED}
            assert len(asked) == passes  # one attempt a pass
            assert ci.active_intent(drive, tid, strict=True)["request_id"] == stop["request_id"]
            assert not run(drive, "own").settled and load_task_result(drive, tid, strict=True) == ended

    assert sweep() == {tid: qenv.tl.CANCEL_FAILED}  # this pass stops the run, the next one finds it closed
    assert engine.cancels == [("own", "owner_task_gone")] and run(drive, "own").settled
    assert sweep() == {tid: qenv.tl.CANCEL_ALREADY_SETTLED}
    assert engine.cancels == [("own", "owner_task_gone")] and not run(drive, "review").settled
    assert not ci.active_intents(drive, strict=True)


@pytest.mark.parametrize("open_run", [False, True], ids=["no-run", "open-run"])
@pytest.mark.parametrize("cascade", [False, True], ids=["single", "cascade"])
def test_stop_over_an_ended_retry_whose_handed_drive_holds_no_ending(qenv, monkeypatch, cascade, open_run):
    """Both Stops of the logical root ask the same question of its physical retry, whose row names no drive: only the
    handoff does. Neither holds a claim on the retry, so its open run makes them wait: the cascade cancels the run
    itself, an older single Stop waits for the run's own end."""
    import time

    from ouroboros import delegate_custody_reconcile, headless, obligations
    from ouroboros.delegate_custody_current import run
    from ouroboros.task_status import execution_owner_record

    drive, root, leaf = qenv.drive, "handed-root", "handed-root-retry"
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: _CaptureQueue())
    if not cascade:  # a single Stop stays on the logical root only when it was recorded before the retry existed
        write_task_result(drive, root, STATUS_RUNNING, chat_id=77)
        ci.request_cancel(drive, root, scope=ci.SCOPE_SINGLE)
    _write_root_retry_pair(drive, root, leaf)
    write_task_result(drive, root, "interrupted", chat_id=77)
    child = headless.prepare_task_drive(drive, root, "empty").resolve()
    task = {"id": leaf, "_attempt": 2, "root_task_id": root, "delegation_role": "root", "chat_id": 77,
            "drive_root": str(child), "budget_drive_root": str(drive)}
    obligations.drive_started(drive, {**task, "_phase_generation": "a" * 32})
    write_task_result(drive, leaf, "failed", task_attempt=2, reason_code="deadline", result="Out of time", chat_id=77,
                      execution_owner=execution_owner_record(drive, task, "pooled"))
    ended = load_task_result(drive, leaf, strict=True)
    engine = _engine_with_open_runs(qenv, monkeypatch, leaf, root, **({"own": "delegated_subagent"} if open_run else {}))
    if cascade:
        ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE, allow_settled_target=True)
    stop = ci.active_intent(drive, root, strict=True)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    if open_run:
        for _pass in range(1 if cascade else 2):
            assert sweep() == {root: qenv.tl.CANCEL_FAILED}
            assert ci.active_intent(drive, root, strict=True)["request_id"] == stop["request_id"]
        assert engine.cancels == ([("own", "owner_task_gone")] if cascade else [])
        if not cascade:
            engine.state = "succeeded"
            delegate_custody_reconcile.reconcile_task_runs(drive, leaf)
        assert run(drive, "own").settled

    assert sweep() == {root: qenv.tl.CANCEL_CANCELLED if cascade else qenv.tl.CANCEL_ALREADY_SETTLED}
    kept = load_task_result(drive, leaf, strict=True)  # a stopped run may add its cost to the row, nothing else
    assert {key: kept[key] for key in ended if key != "updated_at"} == {
        key: value for key, value in ended.items() if key != "updated_at"}
    assert not ci.active_intents(drive, strict=True)


@pytest.mark.parametrize("case", ["legacy-no-attempt", "legacy-mark-only", "legacy-unnamed-terminal",
                                  "current-named-attempt", "wrong-attempt", "unrelated-drive"])
def test_miss_lane_retry_handoff_does_not_cancel_over_an_unconfirmed_result(qenv, monkeypatch, case):
    import time

    from ouroboros import headless, obligations, startup_migrations
    from ouroboros.task_status import execution_owner_record
    from supervisor import terminal_delivery as delivery
    from supervisor.queue_snapshot import _fence_snapshot_running_rows

    drive, root, leaf, chat = qenv.drive, "handoff-root", "handoff-retry", 77
    startup_migrations.prepare_startup_state(drive)
    _write_root_retry_pair(drive, root, leaf, new_status=STATUS_SCHEDULED)
    old = case.startswith("legacy-")
    child = headless.prepare_task_drive(drive, "unrelated" if case == "unrelated-drive" else root, "empty")
    attempt_fields = ({"admitted_dispatch": "possible", "admitted_dispatch_attempt": 2,
                       "admitted_dispatch_mark": "a" * 12} if case == "legacy-mark-only"
                      else {} if old else {"task_attempt": 2})
    before = write_task_result(drive, leaf, STATUS_SCHEDULED, chat_id=chat, **attempt_fields)
    assert not before.get("child_drive_root") and not before.get("drive_root")
    # 95cac3f42 records result_facts(candidate) only; the newer writer records its generation + execution root.
    handoff = {"id": leaf, "drive_root": str(child)}
    obligations.drive_started(drive, handoff if old else {**handoff, "_phase_generation": "a" * 32})
    attempt = 3 if case == "wrong-attempt" else 2
    producer_identity = ({} if case == "legacy-unnamed-terminal" else {
        "task_attempt": attempt,
        "execution_owner": execution_owner_record(drive, {"id": leaf, "_attempt": attempt}, "pooled"),
    })
    producer = write_task_result(child, leaf, STATUS_COMPLETED, chat_id=chat,
        original_task_id=root, timeout_retry_from=root, root_task_id=root, delegation_role="root",
        drive_root=str(child), budget_drive_root=str(drive), artifact_status="ready", terminal_origin="model_final",
        result="Recovered retry answer", **producer_identity)
    inventory = child / "state" / "code_intel"
    inventory.mkdir(exist_ok=True)
    (inventory / "prior").write_text("predecessor inventory", encoding="utf-8")
    request = ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE, requested_stop_policy=ci.STOP_POLICY_FINALIZE)
    assert _fence_snapshot_running_rows([{"id": leaf}], restored_ids=set()) == [leaf]
    assert not qenv.q.PENDING and not qenv.q.RUNNING
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)

    result = qenv.tl.sweep_cancel_intents(now=time.time() + 60)
    if case == "current-named-attempt":
        assert result[root] == qenv.tl.CANCEL_CANCELLED
        assert load_task_result(drive, leaf, strict=True)["result"] == producer["result"]
        owed, = delivery.pending_deliveries(drive, strict=True)
        assert (owed["delivery_id"], owed["text"]) == (delivery.delivery_id_for(leaf, producer["result"]), producer["result"])
        assert not ci.active_intents(drive, strict=True)
        assert not qenv.tl.sweep_cancel_intents(now=time.time() + 60)
        assert delivery.pending_deliveries(drive, strict=True) == [owed]
    else:
        assert result[root] == qenv.tl.CANCEL_FAILED
        assert ci.active_intent(drive, root, strict=True)["request_id"] == request["request_id"]
        pending = ci.active_intent(drive, leaf, strict=True)
        assert pending["state"] == ci.INTENT_REQUESTED and pending["cascade_latch"] == request["request_id"]
        refusal = "source absence is unconfirmed" if old else {
            "wrong-attempt": "terminal source or file receipt still unconfirmed",
            "unrelated-drive": "execution drive does not match",
        }[case]
        assert refusal in pending["last_error"]
        assert load_task_result(drive, leaf, strict=True) == before
        assert not delivery.pending_deliveries(drive, strict=True)
    assert load_task_result(child, leaf, strict=True) == producer
    assert (inventory / "prior").read_text(encoding="utf-8") == "predecessor inventory"


@pytest.mark.parametrize(("cascade", "status", "source", "legacy_mark"), [
    (True, STATUS_RUNNING, "answer", None), (True, STATUS_RUNNING, "no-handoff", None),
    (False, STATUS_RUNNING, "answer", None), (False, STATUS_SCHEDULED, "answer", None),
    (False, STATUS_RUNNING, "widened-answer", None),
    (True, STATUS_RUNNING, "absent", None), (False, STATUS_RUNNING, "unfinished", None),
    (False, STATUS_SCHEDULED, "absent", True), (True, STATUS_SCHEDULED, "absent", False),
], ids=["legacy-handoff", "no-handoff", "snapshot-running", "snapshot-scheduled",
        "widened-snapshot", "empty-handoff", "snapshot-unfinished", "snapshot-legacy-marked-empty", "cascade-legacy-unmarked-empty"])
def test_watchdog_preserves_unmirrored_running_retry_answer(qenv, monkeypatch, cascade, status, source, legacy_mark):
    import time

    from ouroboros import headless, obligations, startup_migrations
    from ouroboros.store import open_store
    from ouroboros.task_results import task_result_path
    from ouroboros.task_status import execution_owner_record
    from supervisor import task_admission, terminal_delivery as delivery, worker_assignment
    from supervisor.queue_snapshot import _fence_snapshot_running_rows

    drive, root, leaf, chat = qenv.drive, "mirror-root", "mirror-root-retry", 77
    widened = source == "widened-answer"
    source = "answer" if widened else source
    startup_migrations.prepare_startup_state(drive)
    _write_root_retry_pair(drive, root, leaf)
    write_task_result(drive, root, "interrupted", result="Interrupted predecessor", chat_id=chat)
    child = headless.prepare_task_drive(drive, root, "empty").resolve()
    task = {"id": leaf, "_attempt": 2, "root_task_id": root, "delegation_role": "root", "chat_id": chat,
            "drive_root": str(child), "budget_drive_root": str(drive)}
    if legacy_mark:
        assert task_admission.record_project_dispatch_possible({**task, "_project_scope_none": True})
    handoff = source != "no-handoff"
    # As at 95cac3f42: placement is recorded before the pooled RUNNING mirror. Simulate a missed
    # canonical Agent write, which would otherwise have filled in child_drive_root after assignment.
    if handoff:
        obligations.drive_started(drive, task)  # no phase generation: legacy result_facts shape
    owner = execution_owner_record(drive, task, "pooled")
    if legacy_mark is not None:  # the retry writer left scheduled and the RUNNING mirror did not land
        write_task_result(drive, leaf, status, chat_id=chat)
    elif status == STATUS_RUNNING:
        worker_assignment._mirror_assigned_running_status(task)
    else:  # the RUNNING mirror failed, but the admitted physical attempt is already named
        write_task_result(drive, leaf, status, task_attempt=2, chat_id=chat)
    before = load_task_result(drive, leaf, strict=True)
    assert (before["status"], before.get("task_attempt"), before.get("execution_owner")) == (
        status, 2 if legacy_mark is None else None, owner if status == STATUS_RUNNING else None)
    if legacy_mark is not None:
        assert before.get("admitted_dispatch_attempt") == (2 if legacy_mark else None)
    assert not before.get("drive_root") and not before.get("child_drive_root")
    with open_store(drive, write=False) as txn:
        debt = {"task_id": leaf, "drive_root": str(child)} if handoff else None
        assert txn.get_row("pending_drives", leaf) == debt
    previous = load_task_result(drive, root, strict=True)
    inventory = child / "state" / "code_intel" / "prior"
    inventory.parent.mkdir(exist_ok=True)
    prior_bytes = b"predecessor inventory\x00"
    inventory.write_bytes(prior_bytes)
    answer = "  Recovered retry answer: π.\n"
    producer = None
    if source in {"answer", "unfinished"}:
        producer = write_task_result(child, leaf, STATUS_COMPLETED if source == "answer" else STATUS_RUNNING,
            **({"result": answer, "artifact_status": "ready", "terminal_origin": "model_final"} if source == "answer" else {}),
            chat_id=chat, task_attempt=2, execution_owner=owner, original_task_id=root, timeout_retry_from=root,
            root_task_id=root, delegation_role="root", drive_root=str(child), budget_drive_root=str(drive),
        )
    elif source == "absent":
        write_task_result(child, root, STATUS_COMPLETED, result="Old physical ID, not the retry.")
        assert load_task_result(child, leaf, strict=True) is None
        assert not task_result_path(child, leaf, create=False).exists()
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    target = root if cascade else leaf
    if cascade:
        ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE, requested_stop_policy=ci.STOP_POLICY_FINALIZE)
    assert _fence_snapshot_running_rows([{"id": leaf, "attempt": 2, "task": task}], restored_ids=set()) == [leaf]
    assert not qenv.q.PENDING and not qenv.q.RUNNING
    intents = ci.active_intents(drive, strict=True)
    assert set(intents) == {target}
    request = intents[target]
    if not cascade:
        assert (request["scope"], request["source"], request.get("cascade_latch")) == (
            ci.SCOPE_SINGLE, "snapshot_restore", None)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    if handoff:
        read = headless.load_task_result
        refusals = []

        def refuse_producer_read(source, task_id, **kwargs):
            if source == child and task_id == leaf:
                refusals.append(task_id)
                raise OSError("temporary producer read refusal")
            return read(source, task_id, **kwargs)

        with monkeypatch.context() as blocked:
            blocked.setattr(headless, "load_task_result", refuse_producer_read)
            assert sweep() == {target: qenv.tl.CANCEL_FAILED}
        assert refusals == [leaf]
        exact = ci.active_intent(drive, leaf, strict=True)
        assert exact["state"] == ci.INTENT_REQUESTED and exact["scope"] == ci.SCOPE_SINGLE
        if cascade:
            assert exact["cascade_latch"] == request["request_id"]
            assert ci.active_intent(drive, root, strict=True)["request_id"] == request["request_id"]
        else:
            assert set(ci.active_intents(drive, strict=True)) == {leaf}
            assert exact["request_id"] == request["request_id"] and not exact.get("cascade_latch")
        assert load_task_result(drive, leaf, strict=True) == before
        assert load_task_result(drive, root, strict=True) == previous
        with open_store(drive, write=False) as txn:
            assert txn.get_row("pending_drives", leaf) == debt
        assert not delivery.pending_deliveries(drive, strict=True)
        assert not [event for event in bus.events if event.get("type") == "send_message"]

    if widened:
        updated = ci.request_cancel(drive, leaf, scope=ci.SCOPE_CASCADE, source="http_stop")
        assert (updated["task_id"], updated["scope"], updated["request_id"]) == (leaf, ci.SCOPE_CASCADE, request["request_id"])
    expected = qenv.tl.CANCEL_ALREADY_SETTLED if not (cascade or widened) and source == "answer" else qenv.tl.CANCEL_CANCELLED
    # Cascade recovery added an exact leaf intent in the blocked pass. The watchdog
    # snapshots both, so the root settles the leaf before the leaf's stale wake runs.
    assert sweep() == ({root: expected, leaf: qenv.tl.CANCEL_ALREADY_SETTLED}
                       if cascade and handoff else {target: expected})
    stored = load_task_result(drive, leaf, strict=True)
    owed, = delivery.pending_deliveries(drive, strict=True)
    if source == "answer":
        assert stored["status"] == STATUS_COMPLETED and stored["result"].encode() == answer.encode()
        assert (stored["task_attempt"], stored["execution_owner"]) == (2, owner)
        assert load_task_result(child, leaf, strict=True) == producer
        # A completed Wrap up owes the leaf's own answer, not a cascade summary.
        if widened:
            assert owed["delivery_id"] == f"cascade:{leaf}:{request['request_id']}"
            assert answer.strip() in owed["text"]
        else:
            assert (owed["delivery_id"], owed["text"].encode()) == (delivery.delivery_id_for(leaf, answer), answer.encode())
    else:
        assert stored["status"] == STATUS_CANCELLED
        assert "Old physical ID" not in owed["text"]
        if cascade:
            assert owed["delivery_id"] == f"cascade:{root}:{request['request_id']}"
        else:
            assert stored["cancel_origin"]["scope"] == ci.SCOPE_SINGLE
        if handoff:
            assert load_task_result(child, leaf, strict=True) == producer
    predecessor = load_task_result(drive, root, strict=True)
    if cascade:
        assert predecessor["result"] == previous["result"]
    else:
        assert predecessor == previous
    assert inventory.read_bytes() == prior_bytes
    assert not ci.active_intents(drive, strict=True) and not sweep()
    assert delivery.pending_deliveries(drive, strict=True) == [owed]
    sends = [event["delivery_id"] for event in bus.events if event.get("type") == "send_message"]
    # With a completed Wrap up, graceful_completion_delivery registers the answer;
    # the outbox publishes it separately. Other paths here enqueue it live.
    assert sends == ([] if cascade and source == "answer" else [owed["delivery_id"]])


@pytest.mark.parametrize("address", ["physical", "logical", "claimed"])
def test_stop_now_hardens_existing_cascade_retry_custody(qenv, monkeypatch, address):
    import time

    from ouroboros import headless, task_custody
    from ouroboros.gateway.tasks import _record_stop
    from supervisor import terminal_delivery as delivery

    drive, root, leaf = qenv.drive, "wrapup-tree", "wrapup-recovery-leaf"
    _write_root_retry_pair(drive, root, leaf, new_status=STATUS_RUNNING)
    write_task_result(drive, root, "interrupted", chat_id=77)
    child = headless.prepare_task_drive(drive, leaf, "empty")
    write_task_result(drive, leaf, STATUS_RUNNING, chat_id=77, child_drive_root=str(child))
    observation = {"observed_task_id": leaf, "request_origin": {"kind": "http_client", "source": "http_graceful"}}
    stop = ci.request_cancel(drive, root, source="http_graceful", reason="Original Wrap up",
                             scope=ci.SCOPE_CASCADE, observation=observation,
                             requested_stop_policy=ci.STOP_POLICY_FINALIZE)
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0.05)

    def drive_stop():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    def harden(target):
        ack = _record_stop(target, cascade=True, stop_action_id="stop-now-after-restart")
        assert ack["task_id"] == root and ack["request_id"] == stop["request_id"]
        assert ci.stop_policy(ack) == ci.STOP_POLICY_IMMEDIATE
        assert ack["observation"] == stop["observation"]
        intents = ci.active_intents(drive, strict=True)
        assert {tid for tid, row in intents.items() if row["scope"] == ci.SCOPE_CASCADE} == {root}
        assert intents[leaf]["request_id"] == exact["request_id"]

    with task_custody.task_custody_lock(drive, leaf) as locked:
        assert locked and drive_stop() == {root: qenv.tl.CANCEL_FAILED}
        exact = ci.active_intent(drive, leaf, strict=True)
        assert exact["cascade_latch"] == stop["request_id"] and exact["scope"] == ci.SCOPE_SINGLE
        assert exact["cascade_origin"]["stop_policy"] == ci.STOP_POLICY_FINALIZE
        if address != "claimed":
            harden(root if address == "logical" else leaf)
        assert not delivery.pending_deliveries(drive, strict=True)
    if address == "claimed":
        adopt = headless.adopt_child_drive

        def adopt_then_harden(*args, **kwargs):
            stored = adopt(*args, **kwargs)
            assert ci.active_intent(drive, leaf, strict=True)["state"] == ci.INTENT_CLAIMED
            harden(leaf)  # the writer's own claim snapshot still says Wrap up
            return stored

        monkeypatch.setattr(headless, "adopt_child_drive", adopt_then_harden)

    assert drive_stop().get(root) == qenv.tl.CANCEL_CANCELLED
    stored = load_task_result(drive, leaf, strict=True)
    assert stored["status"] == STATUS_CANCELLED
    assert stored["cancel_origin"] == {
        "request_id": stop["request_id"], "stop_policy": ci.STOP_POLICY_IMMEDIATE, "scope": ci.SCOPE_CASCADE,
        "source": "http_graceful", "reason": stop["reason"], "requested_at": stop["requested_at"],
        "request_origin": observation["request_origin"],
    }
    assert stored["cancel_observation"] == stop["observation"]
    assert not ci.active_intents(drive, strict=True)
    did = f"cascade:{root}:{stop['request_id']}"
    owed, = delivery.pending_deliveries(drive, strict=True)
    sent, = (evt for evt in bus.events if evt.get("type") == "send_message")
    assert (owed["delivery_id"], sent["delivery_id"], sent["chat_id"]) == (did, did, 77)
    assert not drive_stop() and delivery.pending_deliveries(drive, strict=True) == [owed]


@pytest.mark.parametrize(("silent", "words"), [
    (True, "Saved observation from this occurrence."),
    (False, "    Saved observation from this occurrence.\t \n "),
    (False, "    " + "é" * 3496 + "\t \n "),
], ids=["silent-finish", "reportable-whole", "reportable-3500-chars"])
def test_project_stop_over_winding_down_result_replays_one_system_receipt(qenv, monkeypatch, silent, words):
    import hashlib

    from ouroboros.observability import preserve_salvaged_output
    from ouroboros.projects_registry import begin_project_deletion, bind_task_to_project, create_project, get_reserved_project
    from supervisor import terminal_delivery as delivery

    root, tid = qenv.drive, "scheduled-check"
    room = create_project(root, "checks", name="Checks")
    bind_task_to_project(root, tid, room["id"], room["chat_id"], origin={"absent": "system"})
    metadata = {"schedule_occurrence": {"schedule_id": "daily-check", "token": "occurrence-1"}}
    write_task_result(root, tid, STATUS_COMPLETED, result=words, metadata=metadata, project_id=room["id"],
                      chat_id=room["chat_id"], wake_silent=silent, terminal_origin="model_final")
    copy = json.dumps(preserve_salvaged_output(root, tid, words))[1:-1]
    task = {"id": tid, "type": "task", "project_id": room["id"], "chat_id": room["chat_id"], "metadata": metadata}
    qenv.q.RUNNING[tid] = {"task": task, "worker_id": 0}
    original, bus, intents = load_task_result(root, tid, strict=True), _CaptureQueue(), []

    def release_worker(task_id, *, deliver, **_kwargs):
        assert task_id == tid and not deliver
        intents.append(ci.active_intent(root, tid, strict=True))
        qenv.q.RUNNING.pop(tid)
        return qenv.tl.CANCEL_ALREADY_SETTLED

    monkeypatch.setattr(qenv.q, "cancel_task_custody", release_worker)
    monkeypatch.setattr(qenv.q, "cancel_task_by_id", qenv.tl.cancel_task_by_id)
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr("supervisor.queue_transitions._broadcast_projects_changed", lambda *_: None)
    begin_project_deletion(root, room["id"])
    qenv.tl.run_project_deletion(root, room["id"], room["chat_id"])
    assert get_reserved_project(root, room["id"])["lifecycle"] == "tombstoned"
    assert not qenv.q.RUNNING and ci.active_intent(root, tid, strict=True) is None
    intent, = intents
    did = f"cascade:{tid}:{intent['request_id']}"
    owed, = delivery.pending_deliveries(root, strict=True)
    enqueued, = (event for event in bus.events if event.get("type") == "send_message")
    digest = hashlib.sha256(words.encode("utf-8")).hexdigest()
    omitted = 0 if silent else max(0, len(words) - 3500)

    def check(event):
        assert (event["delivery_id"], event["role"], event["system_type"]) == (did, "system", "cancel_receipt")
        assert event["text"] == owed["text"] and event["chat_id"] == room["chat_id"]
        encoded = json.dumps(event)
        if silent:
            assert words not in encoded and "this is the completed answer" not in event["text"]
        else:
            _, preview, note, _ = event["text"].split("\n\n", 3)
            assert preview == words[:3500]
            assert (f"{omitted} chars omitted" if omitted else "nothing omitted") in note
        assert copy not in encoded and digest not in encoded

    check(owed)
    check(enqueued)
    # Simulate loss of the original bus, not a new Stop. Only the durable debt is replayed.
    replay_bus = _CaptureQueue()
    monkeypatch.setattr(delivery, "_REPLAY_MIN_AGE_SEC", 0)
    assert delivery.replay_pending_deliveries(root, event_queue=replay_bus) == [did]
    replay, = replay_bus.events
    check(replay)
    assert delivery.register_delivery(root, did)
    assert delivery.deliver_cascade_summary(root, tid, task, {}, intent=intent)
    assert not delivery.pending_deliveries(root, strict=True)
    assert [event for event in bus.events if event.get("type") == "send_message"] == [enqueued]
    stored = load_task_result(root, tid, strict=True)
    assert {key: stored[key] for key in ("result", "status", "wake_silent")} == {
        key: original[key] for key in ("result", "status", "wake_silent")}
    receipt = stored["cancel_receipt"]
    assert (receipt["delivery_id"], receipt["settled_status"], receipt["preview_omitted_chars"]) == (did, STATUS_COMPLETED, omitted)
    assert receipt["salvage"] == {"path": "", "preserved": False}
    assert copy not in json.dumps(receipt) and digest not in json.dumps(receipt)


def _root_retry_task(task_id: str) -> dict:
    return {
        "id": task_id,
        "type": "task",
        "chat_id": 0,
        "depth": 0,
        "root_task_id": task_id,
        "parent_task_id": "",
        "delegation_role": "root",
    }


def _historical_root_retry(qenv, old_id: str, new_id: str) -> dict:
    """The stored pair and restored leaf row a pre-#1376 idle-timeout retry of a root left."""
    _write_root_retry_pair(qenv.drive, old_id, new_id)
    admitted = qenv.q.enqueue_task(
        {**_root_retry_task(old_id), "id": new_id, "original_task_id": old_id,
         "timeout_retry_from": old_id, "_attempt": 2},
        front=True, restoring_snapshot=True,
    )
    assert not admitted.get("_admission_blocked"), admitted
    return admitted


def test_project_delete_drives_the_existing_logical_cascade_for_a_queued_retry(qenv, monkeypatch):
    from ouroboros.task_status import observe_cancellation_target
    from ouroboros.projects_registry import (
        begin_project_deletion, bind_task_to_project, create_project, get_reserved_project,
    )
    from supervisor import terminal_delivery

    drive, root, physical = qenv.drive, "project-predecessor", "project-retry"
    project = create_project(drive, "retry-room", name="Retry room")
    for tid in (root, physical):
        bind_task_to_project(drive, tid, project["id"], origin={"absent": "system"})
    _historical_root_retry(qenv, root, physical)
    assert [row["id"] for row in qenv.q.PENDING] == [physical]
    observation = observe_cancellation_target(drive, root, request_origin={"kind": "http"})
    request = ci.request_cancel(drive, root, scope=ci.SCOPE_CASCADE, allow_settled_target=True,
                                source="http", reason="one logical Stop", observation=observation)
    key = request["request_id"]
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr("supervisor.queue_transitions._broadcast_projects_changed", lambda *_: None)

    begin_project_deletion(drive, project["id"])
    qenv.tl.run_project_deletion(drive, project["id"], project["chat_id"])

    assert get_reserved_project(drive, project["id"])["lifecycle"] == "tombstoned"
    assert not qenv.q.PENDING and not ci.active_intents(drive, strict=True)
    stored = load_task_result(drive, physical, strict=True)
    assert stored["status"] == STATUS_CANCELLED
    assert {key: stored["cancel_origin"][key] for key in ("request_id", "source", "scope", "reason")} == {
        "request_id": request["request_id"], "source": "http", "scope": ci.SCOPE_CASCADE, "reason": "one logical Stop"}
    assert stored["cancel_observation"] == request["observation"]
    assert not stored.get("parent_decision")
    rows = [json.loads(line) for line in (drive / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["task_id"], row["request_id"]) for row in rows
            if row.get("type") == "cancel_intent" and row.get("event") == "requested"] == [(root, key)]
    assert [r["delivery_id"] for r in terminal_delivery.pending_deliveries(drive, strict=True)] == [f"cascade:{root}:{key}"]


def test_running_retry_keeps_agent_stop_provenance_after_logical_widening(qenv, monkeypatch):
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.tools.join_ledger import _cancel_task
    from supervisor import terminal_delivery
    from supervisor.events import dispatch_event

    drive, root, physical, requester = qenv.drive, "old-work", "running-retry", "other-work"
    _write_root_retry_pair(drive, root, physical, new_status=STATUS_RUNNING)
    write_task_result(drive, root, "interrupted", chat_id=77)
    write_task_result(drive, physical, STATUS_RUNNING, chat_id=77)
    write_task_result(drive, requester, STATUS_RUNNING, title="Investigate stale jobs")
    task = {**_root_retry_task(root), "id": physical, "chat_id": 77, "_attempt": 2,
            "original_task_id": root, "timeout_retry_from": root}
    state = {"alive": True, "kills": 0}

    def terminate():
        state.update(alive=False, kills=state["kills"] + 1)

    proc = types.SimpleNamespace(pid=None, is_alive=lambda: state["alive"], terminate=terminate, join=lambda **_: None)
    stub_worker_retirement(qenv.q, qenv.workers, monkeypatch)
    qenv.workers.WORKERS[7] = types.SimpleNamespace(wid=7, busy_task_id=physical, proc=proc, reaping=False)
    qenv.q.RUNNING[physical] = {"task": task, "worker_id": 7, "attempt": 2}
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)
    caller = types.SimpleNamespace(task_id=requester, drive_root=drive, pending_events=[], event_queue=_CaptureQueue(),
                                   task_metadata={"root_task_id": requester, "delegation_role": "root"})
    reply = _cancel_task(caller, root)
    assert reply.startswith("Cancel requested:") and "helpers" not in reply, "a retry under its own id keeps the single Stop"
    single = ci.active_intent(drive, physical, strict=True)
    who = {"kind": "agent_task", "task_id": requester, "label": "Investigate stale jobs", "reason_omitted": True}
    assert single["source"] == "agent_tool" and not single["requested_by"] and not single["reason"]
    assert single["observation"]["request_origin"] == who
    assert single["observation"]["observed_task_id"] == physical and single["observation"]["matches_cancel_target"]
    widened = _record_stop(root, cascade=True, stop_action_id="widen-running-retry")
    assert widened["request_id"] == single["request_id"] and widened["task_id"] == root
    observation = {**single["observation"], "matches_cancel_target": False}
    assert widened["observation"] == observation
    assert set(ci.active_intents(drive, strict=True)) == {root}

    assert qenv.tl.cancel_task_by_id(root)

    stored = load_task_result(drive, physical, strict=True)
    assert stored["status"] == STATUS_CANCELLED and state == {"alive": False, "kills": 1}
    assert stored["cancel_origin"] == {"request_id": single["request_id"], "source": "agent_tool",
                                       "scope": ci.SCOPE_CASCADE, "requested_at": single["requested_at"],
                                       "request_origin": who}
    assert stored["cancel_observation"] == observation
    assert "parent_decision" not in stored and "parent_decision_reason" not in stored
    assert not qenv.q.RUNNING and not ci.active_intents(drive, strict=True)
    owed, = terminal_delivery.pending_deliveries(drive, strict=True)
    sent, = (event for event in bus.events if event["type"] == "send_message")
    assert owed["delivery_id"] == sent["delivery_id"] == f"cascade:{root}:{single['request_id']}"

    raw, = (event for event in bus.events if event["type"] == "task_done" and event["task_id"] == physical)
    pushed = []
    ctx = types.SimpleNamespace(DRIVE_ROOT=drive, RUNNING=qenv.q.RUNNING, WORKERS=qenv.workers.WORKERS,
                                bridge=types.SimpleNamespace(push_log=pushed.append),
                                persist_queue_snapshot=lambda **_: None)
    dispatch_event(raw, ctx)  # the event is rebuilt from the durable result after the live row and Stop are gone
    frame, = (event for event in pushed if event["type"] == "task_done" and event["task_id"] == physical)
    assert frame["cancel_origin"] == stored["cancel_origin"] and frame["cancel_observation"] == observation


@pytest.mark.parametrize("case", [
    "covered", "prior-completion", "released-stop", "restored-envelope", "cascade-latch",
    "interleaved-health", "released-after-handoff", "nonreciprocal-pair",
])
def test_busy_running_retry_stop_yields_crash_recovery_to_the_watchdog(qenv, monkeypatch, case):
    import time

    from ouroboros import store, task_results
    from ouroboros.gateway.tasks import _record_stop
    from ouroboros.tools.join_ledger import _cancel_task
    from supervisor import terminal_delivery, worker_health

    drive, logical, physical = qenv.drive, "busy-stop-root", "busy-stop-retry"
    requester = "busy-stop-requester"
    _write_root_retry_pair(drive, logical, physical, new_status=STATUS_RUNNING)
    write_task_result(drive, logical, "interrupted", chat_id=77)
    write_task_result(drive, physical, STATUS_RUNNING, chat_id=77)
    write_task_result(drive, requester, STATUS_RUNNING, title="Inspect pending work")
    task = {**_root_retry_task(logical), "id": physical, "chat_id": 77, "_attempt": 2, "_worker_crashes": 1}
    if case != "restored-envelope":
        task.update(original_task_id=logical, timeout_retry_from=logical)
    meta = {"task": task, "worker_id": 7, "attempt": 2}
    kills, jobs = [], []
    proc = types.SimpleNamespace(pid=None, exitcode=None, is_alive=lambda: proc.exitcode is None,
                                 join=lambda **_: None)

    def terminate():
        kills.append(physical)
        proc.exitcode = -15

    proc.terminate = terminate
    worker = types.SimpleNamespace(wid=7, busy_task_id=physical, proc=proc, reaping=False)
    qenv.q.RUNNING[physical] = meta
    qenv.workers.WORKERS[7] = worker
    stub_worker_retirement(qenv.q, qenv.workers, monkeypatch)
    monkeypatch.setattr(qenv.workers, "RUNNING", qenv.q.RUNNING)
    monkeypatch.setattr(qenv.workers, "DRIVE_ROOT", drive)
    monkeypatch.setattr(qenv.workers, "QUEUE_MAX_RETRIES", 1)
    monkeypatch.setattr(qenv.workers, "send_with_budget", lambda *_, **__: None)
    monkeypatch.setattr(qenv.q, "_reap_queue", types.SimpleNamespace(put=jobs.append))
    bus = _CaptureQueue()
    monkeypatch.setattr(qenv.workers, "get_event_q", lambda *, create=True: bus)

    caller = types.SimpleNamespace(task_id=requester, drive_root=drive, pending_events=[], event_queue=_CaptureQueue(),
                                   task_metadata={"root_task_id": requester, "delegation_role": "root"})
    assert _cancel_task(caller, logical).startswith("Cancel requested:")
    single = ci.active_intent(drive, physical, strict=True)
    request = _record_stop(logical, cascade=True, stop_action_id="widen-busy-retry")
    key = request["request_id"]
    assert key == single["request_id"] and set(ci.active_intents(drive, strict=True)) == {logical}
    if case == "cascade-latch":
        # The fallback driver (when the first sweep misses this retry) mints this exact latch.
        latch = ci.request_cancel(drive, physical, source=ci._LATCH_SOURCE, latch_cascade_request=key)
        assert latch["cascade_latch"] == key and latch["request_id"] != key

    blocked = []

    def refuse_publication(_write, *_args, **_kwargs):
        assert worker.reaping and not proc.is_alive()
        blocked.append(physical)
        raise store.StoreBusy("guarded cancel publication contended", reason="contention")

    def contend(root, tid, status, **fields):
        if tid == physical and status == STATUS_CANCELLED:
            assert fields["_last_word"] and fields["_publication"]  # the logical Stop's admitted-pair guard
            fields["_publication"] = refuse_publication
        return write_task_result(root, tid, status, **fields)

    def sweep():
        return qenv.tl.sweep_cancel_intents(now=time.time() + 60)

    def health_tick():
        with qenv.q._queue_lock:
            worker_health._ensure_workers_healthy_locked(qenv.q)

    def recover_queued_death():
        health_tick()
        job, = jobs
        jobs.clear()
        assert job["kind"] == "confirmed_dead_worker" and job["attempt"] == 2 and job["meta"] is meta
        assert job["worker"] is worker
        worker_health.recover_confirmed_dead_worker(job)

    drive_scope = qenv.tl.drive_cancel_intent_scope

    def hand_off_mid_sweep(tid):
        outcome = drive_scope(tid)
        assert tid == logical and outcome == qenv.tl.CANCEL_FAILED
        recover_queued_death()  # The sweep has already read intents and tried to publish the Stop.
        return outcome

    with monkeypatch.context() as refusal:
        refusal.setattr(task_results, "write_task_result", contend)
        if case == "interleaved-health":
            refusal.setattr(qenv.tl, "drive_cancel_intent_scope", hand_off_mid_sweep)
        outcomes = sweep()
        expected = {logical: qenv.tl.CANCEL_FAILED}
        if case == "cascade-latch":
            expected[physical] = qenv.tl.CANCEL_FAILED
        assert outcomes == expected
    assert blocked and kills == [physical] and not worker.reaping
    assert qenv.q.RUNNING[physical] is meta
    assert load_task_result(drive, physical, strict=True)["status"] == STATUS_RUNNING
    assert ci.active_intent(drive, logical, strict=True)["request_id"] == key
    if case == "cascade-latch":
        assert ci.active_intent(drive, physical, strict=True)["request_id"] == latch["request_id"]

    def withdraw_stop():
        open_stop = ci.active_intent(drive, logical, strict=True)
        ci.withdraw_intent(drive, logical, withdrawable=lambda _row: True,
                           request_id=key, expected_generation=open_stop["generation"])
        assert ci.active_intent(drive, logical, strict=True) is None

    if case == "prior-completion":
        # The worker's genuine answer becomes visible to CURRENT after the busy write.
        write_task_result(drive, physical, STATUS_COMPLETED, result="The worker had already answered.", wake_silent=True)
        saved = load_task_result(drive, physical, strict=True)
    elif case == "released-stop":
        # Only a stale wake and a real claim for a different task remain. Neither owns this death.
        withdraw_stop()
        ci.request_cancel(drive, requester, scope=ci.SCOPE_CASCADE)
        assert ci.claim_intent(drive, requester, owner="other-custody")["state"] == ci.INTENT_CLAIMED
        assert qenv.tl.drive_cancel_intent_scope(physical) == qenv.tl.CANCEL_NOT_FOUND
    elif case == "nonreciprocal-pair":
        # The physical row still points to logical, but logical no longer proves this leaf.
        write_task_result(drive, logical, "interrupted", superseded_by=requester, retry_task_id=requester)

    if case != "interleaved-health":
        recover_queued_death()

    stored = load_task_result(drive, physical, strict=True)
    done = [event for event in bus.events if event["type"] == "task_done" and event["task_id"] == physical]
    if case == "prior-completion":
        assert stored == saved and [event["status"] for event in done] == [STATUS_COMPLETED]
        return
    if case == "released-stop":
        assert stored["status"] == "failed" and stored["reason_code"] == "worker_crash_retry_exhausted"
        assert [event["status"] for event in done] == ["failed"] and not stored.get("cancel_origin")
        assert set(ci.active_intents(drive, strict=True)) == {requester}
        return
    if case == "nonreciprocal-pair":
        assert stored["status"] == "failed" and stored["reason_code"] == "worker_crash_retry_exhausted"
        assert [event["status"] for event in done] == ["failed"] and not stored.get("cancel_origin")
        assert ci.active_intent(drive, logical, strict=True)["request_id"] == key
        return

    # Control on 7bd02f5b: reaper writes FAILED here and the later Stop keeps that terminal.
    assert stored["status"] == STATUS_RUNNING, stored.get("reason_code")
    assert qenv.q.RUNNING[physical] is meta and not worker.reaping and not done
    if case in ("interleaved-health", "released-after-handoff"):
        health_tick()
        assert not jobs and not worker.reaping  # ad7d4681 captures the same slot here
    if case == "released-after-handoff":
        withdraw_stop()
        assert not sweep()  # no control left; the same sweep releases the reaper's handoff
        recover_queued_death()
        stored = load_task_result(drive, physical, strict=True)
        assert stored["status"] == "failed" and stored["reason_code"] == "worker_crash_retry_exhausted"
        assert not stored.get("cancel_origin") and not qenv.q.RUNNING and kills == [physical]
        assert [event["status"] for event in bus.events if event["type"] == "task_done"] == ["failed"]
        return
    if case == "interleaved-health":
        refusals = len(blocked)
        assert refusals > 0
        with monkeypatch.context() as refusal:
            refusal.setattr(task_results, "write_task_result", contend)
            assert sweep() == {logical: qenv.tl.CANCEL_FAILED}
        assert len(blocked) > refusals  # both sweeps reached the guarded publication
        after_second = load_task_result(drive, physical, strict=True)
        assert after_second["status"] == STATUS_RUNNING and not after_second.get("cancel_origin")
        assert terminal_time_fact(after_second)["source"] == "unknown"
        assert not any(event["type"] == "task_done" and event["task_id"] == physical for event in bus.events)
        assert ci.active_intent(drive, logical, strict=True)["request_id"] == key
        recover_queued_death()  # Still covered. A fresh health check hands it back for the next pass.
        health_tick()
        assert not jobs and not worker.reaping
    observed, published = "2026-12-18T06:00:03+00:00", "2026-12-18T06:00:04+00:00"
    if case == "interleaved-health":
        monkeypatch.setattr(task_results, "utc_now_iso", lambda: observed)
    outcomes = sweep()
    assert outcomes.pop(logical) == qenv.tl.CANCEL_CANCELLED
    if case == "cascade-latch":
        assert set(outcomes) == {physical} and outcomes[physical] in qenv.tl._CANCEL_TERMINALIZED
    else:
        assert not outcomes
    settled = load_task_result(drive, physical, strict=True)
    assert settled["status"] == STATUS_CANCELLED and settled["cancel_origin"]["request_id"] == key
    assert settled["cancel_origin"]["request_origin"] == single["observation"]["request_origin"]
    assert settled["cancel_observation"] == request["observation"] and "parent_decision" not in settled
    assert not qenv.q.RUNNING and kills == [physical] and not sweep()
    raw, = (event for event in bus.events if event["type"] == "task_done" and event["task_id"] == physical)
    assert raw["status"] == STATUS_CANCELLED
    if case == "interleaved-health":
        _assert_replayed_stop_frame(qenv, monkeypatch, raw, settled, observed, published)
    owed, = terminal_delivery.pending_deliveries(drive, strict=True)
    sent, = (event for event in bus.events if event["type"] == "send_message")
    assert owed["delivery_id"] == sent["delivery_id"] == f"cascade:{logical}:{key}"


def _assert_replayed_stop_frame(qenv, monkeypatch, raw, settled, observed, published):
    from supervisor import events_task_done
    from supervisor.events import dispatch_event

    fact = terminal_time_fact(settled)
    assert (fact["source"], fact["occurred_at"]) == ("supervisor_cancel", observed)
    # This is a running root retry, not the fresh child in the miss lane that #5612 stamps.
    assert "ts" not in raw and "parent_task_id" not in raw
    monkeypatch.setattr(events_task_done, "utc_now_iso", lambda: published)
    pushed = []
    ctx = types.SimpleNamespace(DRIVE_ROOT=qenv.drive, RUNNING=qenv.q.RUNNING, WORKERS=qenv.workers.WORKERS,
                                bridge=types.SimpleNamespace(push_log=pushed.append),
                                persist_queue_snapshot=lambda **_: None)
    dispatch_event(raw, ctx)
    frame, = (event for event in pushed if event["type"] == "task_done" and event["task_id"] == raw["task_id"])
    assert frame["ts"] == published and frame["ts"] != fact["occurred_at"]
    assert frame["cancel_origin"] == settled["cancel_origin"]
    assert frame["cancel_observation"] == settled["cancel_observation"]

def test_a_stored_retry_leaf_takes_a_late_stop_on_its_predecessor(qenv):
    from ouroboros.task_status import load_effective_task_result

    old_id, new_id = "admit-before-old", "admit-before-new"
    _historical_root_retry(qenv, old_id, new_id)
    assert [row["id"] for row in qenv.q.PENDING] == [new_id]
    intent = ci.request_cancel(qenv.drive, old_id, reason="late stop")
    assert intent["task_id"] == new_id
    effective = load_effective_task_result(qenv.drive, old_id)
    assert effective["task_id"] == new_id
    assert effective["cancel_state"] == "pending"

    assert qenv.tl.cancel_task_custody(new_id) == qenv.tl.CANCEL_CANCELLED

    assert qenv.q.PENDING == []
    assert load_task_result(qenv.drive, new_id)["status"] == STATUS_CANCELLED
    assert load_effective_task_result(qenv.drive, old_id)["status"] == STATUS_CANCELLED
    assert ci.active_intents(qenv.drive) == {}

@pytest.mark.parametrize("stopped", [True, False], ids=["root_cascade", "no_stop_control"])
def test_timeout_precheck_yields_retry_leaf_to_logical_root_cascade(
    qenv, monkeypatch, stopped,
):
    """The leaf of a stored retry chain reaches its absolute ceiling. A cascade Stop on its
    logical root owns the kill (``_validated_retry_root_cancel_key``): no reap job, the row
    stays for cancellation custody. Without that Stop the same bound queues the reap."""
    from supervisor import workers

    now = 20_000.0
    root_id, leaf_id = "precheck-root", "precheck-leaf"
    _write_root_retry_pair(
        qenv.drive, root_id, leaf_id, new_status=STATUS_RUNNING,
    )
    leaf_task = {
        "id": leaf_id,
        "type": "task",
        "chat_id": 0,
        "depth": 0,
        "root_task_id": root_id,
        "parent_task_id": "",
        "delegation_role": "root",
        "original_task_id": root_id,
        "timeout_retry_from": root_id,
    }
    qenv.q.RUNNING[leaf_id] = {
        "task": leaf_task,
        "started_at": now - 1000.0,
        "last_heartbeat_at": now - 1000.0,
        "last_progress_at": now - 1000.0,
        "attempt": 2,
        "worker_id": -1,
    }
    monkeypatch.setattr(qenv.q, "FINALIZATION_GRACE_SEC", 0.0)
    monkeypatch.setattr(qenv.q, "get_task_idle_timeout_sec", lambda: 60.0)
    monkeypatch.setattr(qenv.q, "get_task_abs_ceiling_sec", lambda: 500.0)  # it ran 1000 s
    monkeypatch.setattr(qenv.q, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(qenv.q, "persist_queue_snapshot", lambda reason="": True)
    jobs: list[dict] = []
    monkeypatch.setattr(qenv.q, "_reap_queue", types.SimpleNamespace(put=jobs.append))
    monkeypatch.setattr(workers, "WORKERS", {})
    if stopped:
        ci.request_cancel(
            qenv.drive,
            root_id,
            reason="stop every retry",
            scope=ci.SCOPE_CASCADE,
        )

    qenv.q._enforce_task_timeouts_locked(workers, now, 0, {})

    if stopped:
        assert jobs == []
        assert leaf_id in qenv.q.RUNNING
    else:
        [job] = jobs
        assert (job["task_id"], job["terminal_reason"], job["ceiling_reached"]) == (
            leaf_id, "absolute_ceiling", True)
        assert leaf_id not in qenv.q.RUNNING

def test_same_id_timeout_retry_cancels_exactly(qenv):
    task_id = "same-id-timeout-child"
    task = {
        "id": task_id,
        "chat_id": 0,
        "root_task_id": "root",
        "parent_task_id": "root",
        "delegation_role": "subagent",
        "timeout_retry_from": task_id,
        "original_task_id": task_id,
    }
    qenv.q.PENDING[:] = [task]
    write_task_result(
        qenv.drive,
        task_id,
        "interrupted",
        retry_task_id=task_id,
        root_task_id="root",
        parent_task_id="root",
        delegation_role="subagent",
    )
    ci.request_cancel(qenv.drive, task_id)

    assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_CANCELLED
    assert qenv.q.PENDING == []
    assert load_task_result(qenv.drive, task_id)["status"] == STATUS_CANCELLED

def test_retry_leaf_completion_between_request_and_custody_wins(qenv):
    from ouroboros.task_status import load_effective_task_result

    old_id, new_id = "completion-race-old", "completion-race-new"
    _historical_root_retry(qenv, old_id, new_id)
    intent = ci.request_cancel(qenv.drive, old_id, reason="late stop")
    assert intent["task_id"] == new_id
    qenv.q.PENDING.clear()
    write_task_result(qenv.drive, new_id, STATUS_COMPLETED, result="won the race")

    assert qenv.tl.cancel_task_custody(new_id) == qenv.tl.CANCEL_ALREADY_SETTLED

    assert load_task_result(qenv.drive, old_id)["status"] == "interrupted"
    assert load_task_result(qenv.drive, new_id)["status"] == STATUS_COMPLETED
    assert load_effective_task_result(qenv.drive, old_id)["status"] == STATUS_COMPLETED
    assert ci.active_intents(qenv.drive) == {}

def test_graceful_single_retry_targets_leaf_and_stop_now_hardens_same_intent(
    qenv, monkeypatch,
):
    from supervisor import owner_stop
    from supervisor import task_reaper as tr

    old_id, new_id = "graceful-old", "graceful-new"
    _historical_root_retry(qenv, old_id, new_id)
    retry_task = qenv.q.PENDING.pop()
    qenv.q.RUNNING[new_id] = {
        "task": retry_task,
        "worker_id": 0,
        "attempt": 2,
    }
    monkeypatch.setattr(qenv.q, "FINALIZATION_GRACE_SEC", 120.0)
    armed: list[tuple[str, str]] = []

    def _arm(_drive, task_id, _reason, **kwargs):
        armed.append((task_id, str(kwargs.get("control_msg_id") or "")))
        return str(kwargs.get("control_msg_id") or "")

    monkeypatch.setattr(tr, "request_finalization_grace", _arm)
    graceful = ci.request_cancel(
        qenv.drive,
        old_id,
        reason="wrap up",
        requested_stop_policy=ci.STOP_POLICY_FINALIZE,
    )
    assert graceful["task_id"] == new_id

    owner_stop.begin_graceful_stop(new_id)

    assert armed and armed[0][0] == new_id
    assert qenv.q.RUNNING[new_id]["finalization_control_msg_id"].startswith(
        "ownerstop:ci_"
    )
    hardened = ci.request_cancel(
        qenv.drive,
        old_id,
        reason="stop now",
        requested_stop_policy=ci.STOP_POLICY_IMMEDIATE,
    )
    assert hardened["task_id"] == new_id
    assert hardened["request_id"] == graceful["request_id"]
    assert ci.stop_policy(ci.active_intent(qenv.drive, new_id)) == ci.STOP_POLICY_IMMEDIATE
    assert ci.active_intent(qenv.drive, old_id) is None

def test_lifecycle_fault_never_frees_a_reaping_slot(tmp_path, monkeypatch):
    """A ``reaping`` slot is owned by the reaper/custody: releasing it here would
    hand a mid-kill process back to assignment."""
    from ouroboros.utils import append_jsonl
    from supervisor.events import _handle_task_done
    from supervisor import task_reaper

    # This unit case owns the deferred handoff; starting the persistent server
    # reaper here would leave a daemon operating on already-torn-down fixtures.
    recovery = []
    monkeypatch.setattr(task_reaper, "enqueue_terminal_file_recovery", lambda *args: recovery.append(args))

    running = {"t12": {"task": {"id": "t12"}}}
    slot = types.SimpleNamespace(busy_task_id="t12", reaping=True)
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        RUNNING=running,
        WORKERS={0: slot},
        append_jsonl=append_jsonl,
        bridge=types.SimpleNamespace(push_log=lambda _frame: None),
        persist_queue_snapshot=lambda **_kw: True,
    )
    _handle_task_done({"task_id": "t12", "status": "running", "worker_id": 0}, ctx)

    assert slot.busy_task_id == "t12" and slot.reaping is True
    if recovery:
        assert recovery[0][0] is ctx and recovery[0][1]["task_id"] == "t12"

def test_concurrent_custody_on_a_pending_task_settles_exactly_once(qenv):
    """A-F11 probe shape: the second custody must give the capture back."""
    ci.request_cancel(qenv.drive, "pending-race", reason="stop")
    qenv.q.PENDING[:] = [{"id": "pending-race", "chat_id": 1}]
    write_task_result(qenv.drive, "pending-race", "scheduled")
    # Custody-1 holds a FRESH claim (it is mid-teardown).
    ci.claim_intent(qenv.drive, "pending-race", owner="custody-1")

    outcome = qenv.tl.cancel_task_custody("pending-race")

    assert outcome == qenv.tl.CANCEL_FAILED
    assert [t["id"] for t in qenv.q.PENDING] == ["pending-race"], "capture returned"
    assert load_task_result(qenv.drive, "pending-race")["status"] == "scheduled"
    assert ci.active_intent(qenv.drive, "pending-race")["claim_owner"] == "custody-1"

def test_custody_raising_mid_teardown_releases_the_reaping_slot(qenv, monkeypatch):
    """A-F1a: a crash between capture and respawn must not strand the slot."""
    task_id = "raiser"
    task, _child_drive, proc = _live_split_drive_task(qenv, task_id)
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working")
    ci.request_cancel(qenv.drive, task_id)
    monkeypatch.setattr(
        qenv.tl, "_finish_captured_running",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("teardown exploded")),
    )
    try:
        outcome = qenv.tl.cancel_task_custody(task_id)
    finally:
        proc.terminate()

    assert outcome == qenv.tl.CANCEL_FAILED
    assert qenv.workers.WORKERS[0].reaping is False, "the slot must be reopened"
    # The intent stays OPEN (back to requested) so the watchdog retries.
    intent = ci.active_intent(qenv.drive, task_id)
    assert intent is not None and intent["state"] == ci.INTENT_REQUESTED

def test_custody_takes_over_a_slot_stranded_by_an_abandoned_claim(qenv):
    """A-F1c: the infinite CANCEL_FAILED loop a dead custody used to cause."""
    task_id = "stranded"
    task, _child_drive, proc = _live_split_drive_task(qenv, task_id)
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working")
    ci.request_cancel(qenv.drive, task_id)
    ci.claim_intent(qenv.drive, task_id, owner="dead-custody")
    qenv.workers.WORKERS[0].reaping = True  # marker its owner never cleared

    # A FRESH claim is respected: no takeover, honest failure.
    assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_FAILED

    store = qenv.drive / "state" / "cancel_intents.json"
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"][task_id]["claim_pid"] = 2 ** 22  # the owner's process is gone
    store.write_text(json.dumps(data), encoding="utf-8")

    try:
        outcome = qenv.tl.cancel_task_custody(task_id)
    finally:
        proc.terminate()
    assert outcome == qenv.tl.CANCEL_CANCELLED
    stored = load_task_result(qenv.drive, task_id)
    assert stored["status"] == STATUS_CANCELLED
    assert terminal_time_fact(stored)["source"] == "supervisor_cancel"  # it killed the work it held and saw the end
    assert ci.active_intent(qenv.drive, task_id) is None

def test_settled_branch_recovers_a_slot_stranded_by_a_dead_custody(qenv):
    """A-F1b: the task settled on its own — nothing else revisits that worker."""
    task_id = "stranded-settled"
    respawned: list = []
    qenv.workers.WORKERS[0] = types.SimpleNamespace(
        wid=0, busy_task_id=task_id, reaping=True,
        proc=types.SimpleNamespace(pid=None, is_alive=lambda: False),
    )
    import supervisor.workers as workers_mod
    qenv_respawn = workers_mod.respawn_worker
    assert qenv_respawn is not None
    workers_mod.respawn_worker = lambda wid, *, expected_worker: respawned.append(wid) if expected_worker is qenv.workers.WORKERS[wid] else None
    try:
        write_task_result(qenv.drive, task_id, STATUS_COMPLETED, result="finished")
        ci.request_cancel(qenv.drive, task_id)  # settled: no intent minted
        # Force the wedged shape: an intent whose claim owner is a dead process.
        ci.request_cancel(qenv.drive, task_id + "-x")  # keep the store non-empty
        store = qenv.drive / "state" / "cancel_intents.json"
        data = json.loads(store.read_text(encoding="utf-8"))
        data["intents"][task_id] = {
            "request_id": "ci_dead", "task_id": task_id, "state": ci.INTENT_CLAIMED,
            "claim_owner": "dead-custody", "claim_pid": 2 ** 22,
            "claimed_at": ci.utc_now_iso(), "generation": 1, "scope": "single",
            "requested_at": ci.utc_now_iso(),
        }
        store.write_text(json.dumps(data), encoding="utf-8")

        assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_ALREADY_SETTLED
    finally:
        workers_mod.respawn_worker = qenv_respawn
    assert respawned == [0], "a dead worker behind an abandoned claim is respawned"
    assert ci.active_intent(qenv.drive, task_id) is None

def test_custody_refuses_when_the_claim_cannot_be_read(qenv, monkeypatch):
    """AR2-2: a claim attempt that RAISED cannot prove exclusivity — custody
    refuses and gives the capture back instead of settling unfenced."""
    ci.request_cancel(qenv.drive, "claim-io", reason="stop")
    qenv.q.PENDING[:] = [{"id": "claim-io", "chat_id": 1}]
    write_task_result(qenv.drive, "claim-io", "scheduled")
    monkeypatch.setattr(
        "ouroboros.cancel_intents.claim_intent",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError("intent store io")),
    )

    assert qenv.tl.cancel_task_custody("claim-io") == qenv.tl.CANCEL_FAILED
    assert [t["id"] for t in qenv.q.PENDING] == ["claim-io"], "capture returned"
    assert load_task_result(qenv.drive, "claim-io")["status"] == "scheduled"

def test_custody_without_any_intent_is_a_typed_noop(qenv, monkeypatch):
    """A2 (invariant 14): claim → None (no active intent) is NO authority. Custody
    captures nothing, kills nothing and writes nothing; the answer is typed from the
    stored result (``not_found`` for a live task, ``already_settled`` for a settled one)."""
    qenv.q.PENDING[:] = [{"id": "no-intent", "chat_id": 1}]
    write_task_result(qenv.drive, "no-intent", "scheduled")
    emitted: list = []
    monkeypatch.setattr(qenv.q, "_emit_cancel_task_done", lambda *_a, **_kw: emitted.append(_a))

    assert qenv.tl.cancel_task_custody("no-intent") == qenv.tl.CANCEL_NOT_FOUND
    assert [t["id"] for t in qenv.q.PENDING] == ["no-intent"]
    assert load_task_result(qenv.drive, "no-intent")["status"] == "scheduled"
    assert emitted == []
    write_task_result(qenv.drive, "no-intent", "completed")
    assert qenv.tl.cancel_task_custody("no-intent") == qenv.tl.CANCEL_ALREADY_SETTLED
    assert [t["id"] for t in qenv.q.PENDING] == ["no-intent"]

def test_two_concurrent_custodies_on_a_pending_task_settle_exactly_once(qenv, monkeypatch):
    """GR2-2 (sol's repro shape): two threads racing custody over one pending
    task used to produce TWO cancelled writes and TWO task_done events — the
    loser entered the miss lane before the winner claimed. Claim-before-capture
    makes exactly one settle owner in every interleaving."""
    import threading

    ci.request_cancel(qenv.drive, "race-2t", reason="stop")
    qenv.q.PENDING[:] = [{"id": "race-2t", "chat_id": 1}]
    write_task_result(qenv.drive, "race-2t", "scheduled")
    done_events: list = []
    monkeypatch.setattr(
        qenv.q, "_emit_cancel_task_done",
        lambda t, tid, **kw: done_events.append(tid),
    )
    barrier = threading.Barrier(2)
    outcomes: list = []

    def _run():
        barrier.wait()
        outcomes.append(qenv.tl.cancel_task_custody("race-2t"))

    threads = [threading.Thread(target=_run) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)

    assert outcomes.count(qenv.tl.CANCEL_CANCELLED) == 1, outcomes
    assert done_events == ["race-2t"], "exactly ONE task_done"
    stored = load_task_result(qenv.drive, "race-2t")
    assert stored["status"] == STATUS_CANCELLED
    assert terminal_time_fact(stored)["source"] == "supervisor_cancel"  # it cancelled the work it held
    assert ci.active_intent(qenv.drive, "race-2t") is None
    assert qenv.q.PENDING == [], "the loser must not re-insert the captured row"

def test_double_takeover_loser_restores_the_reaping_marker_as_found(qenv, monkeypatch):
    """AR2-11 (fable probe: two custodies over one abandoned claim): the LOSER'S
    refused-claim restore must put the reaping marker back exactly as found —
    blanking it would hand the winner's mid-kill process to assignment."""
    task_id = "double-takeover"
    worker = types.SimpleNamespace(
        wid=0, busy_task_id=task_id, reaping=True,  # marker left by the dead custody
        proc=types.SimpleNamespace(pid=None, is_alive=lambda: True,
                                   join=lambda timeout=None: None,
                                   terminate=lambda: None),
    )
    qenv.workers.WORKERS[0] = worker
    qenv.q.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": 1}, "worker_id": 0}
    write_task_result(qenv.drive, task_id, STATUS_RUNNING, result="working")
    ci.request_cancel(qenv.drive, task_id)
    # The on-disk claim is ABANDONED (dead pid): the takeover gate passes.
    store = qenv.drive / "state" / "cancel_intents.json"
    data = json.loads(store.read_text(encoding="utf-8"))
    data["intents"][task_id].update({
        "state": ci.INTENT_CLAIMED, "claim_owner": "dead-custody",
        "claim_pid": 2 ** 22, "claimed_at": ci.utc_now_iso(), "generation": 3,
    })
    store.write_text(json.dumps(data), encoding="utf-8")
    # ...but the WINNER claims in the window between this loser's capture and its
    # own claim: the claim comes back REFUSED.
    refused = {**data["intents"][task_id], "claim_refused": True}
    monkeypatch.setattr("ouroboros.cancel_intents.claim_intent",
                        lambda *_a, **_kw: refused)

    assert qenv.tl.cancel_task_custody(task_id) == qenv.tl.CANCEL_FAILED
    assert qenv.workers.WORKERS[0].reaping is True, (
        "the loser must restore the marker as found — the winner is mid-kill behind it"
    )


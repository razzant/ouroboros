"""Synthetic switch publications. No scheduler tick, boot, dispatch or worker."""
from __future__ import annotations

import hashlib
import json
import sys

import pytest

from supervisor import queue_return
from supervisor import queue_transfer as transfer
from tests._queue_transfer import (
    ALIVE,
    DISPATCH,
    INTENT,
    SNAP,
    _files,
    _land,
    _pause,
    _pending,
    _read,
    _results,
    _save,
    _switch,
    _task,
    _verified_return,
    _write,
)
from tests._queue_transfer import hot as hot
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root

AT = "2026-01-02T00:00:00Z"
NEXT = "2026-01-03T00:00:00Z"


def _historical(minor):
    """Relevant fields from persist_queue_snapshot (7.7–9) and _documents / _certify (7.10–11).

    No current publisher or projection builds either side of the comparison.
    """
    stamp = {"generation": "a" * 32, "ts": AT, "reason": "tick"}
    fence = {"root_task_id": "old", "status": "paused", "scope": "root", "fence_id": "f",
             "paused_at": AT, "auto_resume": False}
    if minor == 7:  # events_budget.hold_budget_row, before work_stop
        hold = {"reason": "saved_work_hold", "held_at": AT, "selected": False, "dispatchable": False, "fence_id": "f"}
        projected = {"selected": False, "fence_id": "f"}
    else:
        projected = {"reason": "saved_work_hold", "release": "resume"}
        hold = {**projected, "held_at": AT, "by": {"actor": "host", "task_id": "", "text": "", "at": AT}}
    task = {"id": "old", "chat_id": 1, "_attempt": 1, "type": "task", "root_task_id": "old",
            "text": "scheduled", "admitted_dispatch": "none", "_budget_pause_hold": hold,
            "_budget_pause": None, "_budget_pause_resume": None, "_continuation_prepared": None}
    snapshot = {**stamp, "_schema_version": 1, "pending_count": 1, "running_count": 0, "running": [],
                "pending": [{"id": "old", "attempt": 1, "type": "task", "task": task}],
                "acceptance_fences": [], "budget_root_fences": [fence]}
    alive = {"generation": stamp["generation"], "ts": AT, "heartbeats": {}}
    member = {"id": "old", "_budget_pause_hold": projected}
    dispatch = {**stamp, "budget_root_fences": [fence], "members": {"old": member}}
    if minor >= 8:
        snapshot["work_stop_format"] = 1
    if minor >= 9:
        snapshot.update(restart_intent={}, restart_reply={})
    if minor >= 10:
        # 7.10.0 _digest sorted recursively, but the first copy was written
        # verbatim. 7.11.0 hashed the same compact text that it wrote.
        value = [{"z": "текст " * 200, "a": {"z": 0, "a": 1}}]
        text = json.dumps(value, ensure_ascii=False, sort_keys=minor == 10, separators=(",", ":"))
        digest = hashlib.sha256(text.encode()).hexdigest()
        task["metadata"] = {"one": {"$shared": digest}, "two": {"$shared": digest}}
        snapshot.update(_schema_version=2, work_stop_format=2, pool_observation_status="unknown")
        snapshot["$shared"] = {digest: value}
        if minor == 10:
            snapshot["project_demand"] = {"status": "unknown", "admissible_pending": None,
                                          "reason": "introspection_failed", "scope": "last_assignment_pass"}
        dispatch["generation"] = "b" * 32
        alive["documents"] = {DISPATCH: dispatch["generation"]}
    return {SNAP: snapshot, ALIVE: alive, DISPATCH: dispatch}


def _publish_old(root, documents):
    for name, value in documents.items():
        (root / "state" / name).write_bytes(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode())


@pytest.mark.parametrize("minor", [7, 8, 9, 10, 11])
def test_old_publication_returns_with_its_own_fence_and_shared_values(root, minor):
    packet = _switch(root, _task("original"))
    documents = _historical(minor)
    _publish_old(root, documents)
    saved = _verified_return(root, _read(packet / "receipt")["step"])
    rows = {row["id"]: row["task"] for row in saved["pending"]}
    assert set(rows) == {"original", "old"} and rows["old"]["_budget_pause_hold"]["release"] == "resume"
    assert saved["budget_root_fences"] == documents[SNAP]["budget_root_fences"]
    if minor >= 10:
        value, = documents[SNAP]["$shared"].values()
        assert rows["old"]["metadata"] == {"one": value, "two": value}


def test_old_panic_release_is_normalized_only_after_checking_the_wire(root, monkeypatch):
    from ouroboros.task_results import load_task_result
    from ouroboros.work_stop import current_stop
    from tests._queue_transfer import _restore

    packet = _switch(root)
    documents = _historical(10)
    hold = documents[SNAP]["pending"][0]["task"]["_budget_pause_hold"]
    hold.update(door="panic", root_task_id="old")
    limit = {"status": "budget_hold", "exact_continuation": False, "auto_resume": False,
             "resume_policy": "explicit_selection_same_seam", **hold}
    _results(root, old={"resource_limit": limit})
    member = documents[DISPATCH]["members"]["old"]["_budget_pause_hold"]
    member["release"] = "owner"  # already corrected on only one side
    _publish_old(root, documents)
    with pytest.raises(ValueError, match="dispatch facts"):
        queue_return.before_restore(root)
    member["release"] = "resume"
    _publish_old(root, documents)
    assert transfer.read_inputs(root).snapshot["pending"][0]["task"]["_budget_pause_hold"] == hold
    _results(root, old={"resource_limit": {**limit, "release": "none"}})
    with pytest.raises(ValueError, match="release"):
        queue_return.before_restore(root)
    _results(root, old={"resource_limit": limit})
    _verified_return(root, _read(packet / "receipt")["step"])
    assert _pending(root)["old"]["_budget_pause_hold"] == {**hold, "release": "owner"}
    assert current_stop(_restore(root, monkeypatch, "", "old")["old"])["release"] == "owner"
    assert load_task_result(root, "old")["resource_limit"]["release"] == "owner"


def test_legacy_api_receipt_can_locate_only_its_own_missing_pause(root):
    from ouroboros.budget_pause import exact_pause_marker

    packet = _switch(root)
    documents = _historical(7)
    task = documents[SNAP]["pending"][0]["task"]
    pause = _pause("old")
    receipt = {"token": "api-old", "status": "accepted"}
    card = {"status": "interrupted", "task_attempt": 1, "chat_id": 1,
            "api_admission": receipt, "budget_pause": pause}
    _results(root, old=card)
    task.update(_budget_pause=exact_pause_marker(pause), admitted_dispatch="possible")
    documents[DISPATCH]["members"]["old"]["_budget_pause"] = task["_budget_pause"]
    _publish_old(root, documents)
    with pytest.raises(ValueError, match="admission receipt"):
        queue_return.before_restore(root)  # independent queue, no token
    documents[SNAP].update(pending=[], pending_count=0)
    documents[DISPATCH]["members"] = {}
    _publish_old(root, documents)
    for wrong in ({"api_admission": {**receipt, "status": "requested"}}, {"_admission_owner_token": "other"},
                  {"budget_pause": {**pause, "source_ref": _pause("foreign")["source_ref"]}}):
        _results(root, old={**card, **wrong})
        with pytest.raises(ValueError, match="receipt"):
            queue_return.before_restore(root)
    _results(root, old=card)
    _verified_return(root, _read(packet / "receipt")["step"])
    held = _pending(root)["old"]
    assert held["_admission_owner_token"] == receipt["token"] and held.get("admitted_dispatch") != "none"
    assert held["_budget_pause"]["checkpoint"]["source_ref"] == pause["source_ref"]
    assert held["_budget_pause_hold"] and not held.get("_budget_pause_resume")


@pytest.mark.parametrize("minor, fault", [
    (7, "generation"), (7, "member"), (7, "missing_stamp"), (8, "pulse"), (9, "missing_dispatch"),
    (9, "shared"), (9, "member"), (10, "generation"), (10, "payload"), (10, "orphan"),
    (10, "reference"), (10, "current"), (11, "legacy"),
])
def test_mixed_or_damaged_old_publication_stays_in_place(root, minor, fault):
    documents = _historical(minor)
    doc = documents[SNAP]
    if fault == "generation":
        documents[DISPATCH]["generation"] = "c" * 32
    elif fault == "member":
        documents[DISPATCH]["members"]["old"]["_budget_pause_hold"] = {}
    elif fault == "missing_stamp":
        del doc["_schema_version"]
    elif fault == "pulse":
        documents[ALIVE]["heartbeats"] = {"other": 0}
    elif fault == "missing_dispatch":
        del documents[DISPATCH]
    elif fault == "shared":
        doc.update({"work_stop_format": 2, "$shared": {}})
    elif fault == "payload":
        next(iter(doc["$shared"].values()))[0]["z"] += "!"
    elif fault == "orphan":
        doc["$shared"]["c" * 64] = "unreferenced"
    elif fault == "reference":
        doc["pending"][0]["task"]["metadata"]["one"] = {"$shared": "c" * 64}
    elif fault == "current":
        del doc["project_demand"]
    else:
        doc["project_demand"] = _historical(10)[SNAP]["project_demand"]
    _publish_old(root, documents)
    before = _files(root)
    with pytest.raises(ValueError):
        transfer.read_inputs(root)
    with pytest.raises(ValueError):
        transfer.isolate(root, intent=INTENT)
    assert _files(root) == before and not transfer.packet_pending(root)


def test_a_heartbeat_does_not_prove_a_stop_format_to_a_partial_reader(root):
    _publish_old(root, _historical(7))
    with pytest.raises(ValueError, match="partial reader"):
        transfer.freeze(root, intent=INTENT, check_only=True)
    assert not transfer.packet_pending(root) and not transfer._COLD


def test_partial_reader_cannot_use_a_result_left_behind_after_import_refusal(root):
    from ouroboros import store, store_import

    _save(root, _task("choice"))
    _results(root, choice={})
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {"choice": "task_id_mismatch"})
    with pytest.raises(ValueError, match="for choice"):
        transfer.freeze(root, intent=INTENT, check_only=True)
    assert not transfer.packet_pending(root) and root / "state" not in transfer._COLD
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {"other": "task_id_mismatch"})
    transfer.freeze(root, intent=INTENT, check_only=True)


def test_liveness_comparison_preserves_the_publishers_complete_pulse(hot):
    from supervisor import queue_publication as publisher

    root, _ = hot
    state = root / "state"
    original = _read(state / ALIVE)
    pulse = {**publisher._STATE["alive_pulse"], "prior_workers_ended": True}
    publisher._certify(state, original["generation"], pulse, publisher._STATE["alive_pool"])
    certified = (state / ALIVE).read_bytes()
    _write(state / ALIVE, original)
    _refused(root, "live queue differs", hot=True)
    (state / ALIVE).write_bytes(certified)
    transfer.freeze(root, intent=INTENT)
    step = transfer.isolate(root, intent=INTENT)
    assert transfer.read_packet(root, intent=INTENT, step=step).raw[ALIVE] == certified


def _refused(root, reason, *, hot=False):
    before = _files(root)
    with pytest.raises(ValueError, match=reason):
        transfer.freeze(root, intent=INTENT)
    if not hot:
        with pytest.raises(ValueError, match=reason):
            transfer.check_saved_queue(root, files=dict.fromkeys(transfer.READER_PATHS))
        with pytest.raises(ValueError, match=reason):
            transfer.isolate(root, intent=INTENT)
    assert root / "state" not in transfer._COLD and not transfer.packet_pending(root) and _files(root) == before


def test_only_a_verified_freeze_can_skip_the_store_on_the_first_move(root, monkeypatch):
    _save(root, _task("job"))
    with monkeypatch.context() as closed:
        closed.setitem(sys.modules, "ouroboros.store", None)
        _refused(root, "reader unavailable")
    transfer.freeze(root, intent=INTENT)
    with monkeypatch.context() as closed:
        closed.setitem(sys.modules, "ouroboros.store", None)
        step = transfer.isolate(root, intent=INTENT)
    _land(root, step)
    assert _verified_return(root, step)["pending"][0]["id"] == "job"


@pytest.mark.parametrize("kind", ["once", "cron"])
def test_old_clock_cannot_issue_a_new_id_for_the_same_instant(root, kind):
    timing = {"schedule_id": "alarm", "token": "claim", "due_at": AT}
    _save(root, _task("job", metadata={"schedule_occurrence": timing}))
    at = "2026-01-02T03:00:00+03:00"
    trigger = {"type": "once", "run_at": at} if kind == "once" else {"type": "cron", "expr": "0 0 * * *"}
    row = {"id": "alarm", "trigger": trigger, "timezone": "UTC", "next_run_at": at, "last_task_id": "job"}
    table = root / "state/scheduled_tasks.json"
    _write(table, {"tasks": [row]})
    _refused(root, "new id")
    row.update({"completed_at": AT} if kind == "once" else {"next_run_at": NEXT})
    _write(table, {"tasks": [row, {"id": "another", "trigger": trigger}]})
    _refused(root, "overlap")
    _results(root, job={"status": "completed", "task_attempt": 1, "chat_id": 1})
    _write(table, {"tasks": [{"id": "alarm", "trigger": trigger, "timezone": "UTC", "next_run_at": at}]})
    _refused(root, "repeat")
    _write(table, {"tasks": [row]})
    transfer.freeze(root, intent=INTENT)


@pytest.mark.parametrize("claim", [True, False])
@pytest.mark.parametrize("kind", ["once", "cron", "watch", "bounded_cron"])
def test_next_point_still_needs_the_live_queue_exclusion(root, claim, kind):
    from ouroboros.budget_pause import exact_pause_marker

    pause = _pause("job")
    timing = {"schedule_id": "clock", "token": "fire", "due_at": AT}
    task = _task("job", admitted_dispatch="possible", _budget_pause=exact_pause_marker(pause, default_root="job"),
                 metadata={"schedule_id": "clock", "schedule_occurrence": timing})
    trigger = {"once": {"type": "once", "run_at": NEXT}, "watch": {"type": "watch", "max_runs": 2}}.get(
        kind, {"type": kind, "expr": "0 0 * * *"})
    record = {"id": "clock", "enabled": True, "trigger": trigger,
              "timezone": "UTC", "next_run_at": NEXT, "last_task_id": "job"}
    if kind == "bounded_cron":
        record["until"] = "2099-01-01T00:00:00Z"
    if claim:
        record["occurrence"] = {**timing, "task_id": "job", "phase": "admitted", "dispatch": "possible"}
    _save(root, task)
    _results(root, job={"task_attempt": 1, "budget_pause": pause, "schedule_admission": {
        **timing, "status": "accepted", "dispatch": "possible", "task": task}})
    table = root / "state/scheduled_tasks.json"
    _write(table, {"tasks": [record]})
    _refused(root, "overlap")
    if kind == "watch":
        record["watch_state"] = {"runs": 2}
    for fields in ({"enabled": False}, {"enabled": False, "delete_requested_at": NEXT}):
        _write(table, {"tasks": [{**record, **fields}]})
        _refused(root, "overlap")
    _write(table, {"tasks": [{"id": "other", "trigger": record["trigger"], "next_run_at": NEXT}]})
    _refused(root, "overlap")  # a manifest sync or a new upsert can recreate the missing clock by id
    _results(root, job={"status": "completed", "task_attempt": 1, "chat_id": 1})
    transfer.freeze(root, intent=INTENT)


@pytest.mark.parametrize("phase", ["claimed", "admitted"])
@pytest.mark.parametrize("published", [False, True])
def test_receipt_before_schedule_or_queue_publication(root, phase, published):
    # v7.6.0 schedule_occurrence.reconcile can republish this receipt from
    # the disabled table row alone, even if no queue publication exists.
    timing = {"schedule_id": "alarm", "token": "claim", "due_at": AT, "claimed_at": AT}
    task = _task("job", metadata={"schedule_occurrence": timing})
    claim = {"task_id": "job", "token": "claim", "due_at": AT, "phase": phase, "claimed_at": AT}
    row = {"id": "alarm", "trigger": {"type": "once", "run_at": AT}, "timezone": "UTC", "occurrence": claim}
    if phase == "admitted":
        row.update(enabled=False, completed_at=AT)
    if published:
        _save(root, task)
    _write(root / "state/scheduled_tasks.json", {"tasks": [row]})
    receipt = {"schedule_id": "alarm", "token": "claim", "status": "accepted", "due_at": AT, "task": task}
    _results(root, job={"schedule_admission": {**receipt, "dispatch": "none"}})
    _refused(root, "schedule admission")
    _results(root, job={"schedule_admission": {**receipt, "dispatch": "possible"}})
    if phase == "claimed":
        _refused(root, "new id")
    else:
        if published:
            _refused(root, "overlap")  # the disabled one-shot can be rearmed while its task is hidden
            _write(root / "state/scheduled_tasks.json", {"tasks": []})
            _refused(root, "overlap")
            _save(root, _task("other"))  # an unrelated job can still be isolated
        transfer.freeze(root, intent=INTENT)
        step = transfer.isolate(root, intent=INTENT)
        _land(root, step)
        rows = _verified_return(root, step)["pending"]
        assert [row["id"] for row in rows] == (["other"] if published else [])


def test_manifest_sync_can_recreate_a_missing_clock_while_away(root):
    _save(root, _task("job", metadata={"source": "skill_scheduled_task", "skill": "garden",
                                      "scheduled_task": "water", "schedule_id": "skill-garden-water"}))
    _refused(root, "overlap")


@pytest.mark.parametrize("status", ["running", "interrupted"])
def test_lost_queue_would_let_the_old_orphan_sweep_end_the_attempt(root, status):
    _save(root, _task("job"))
    _results(root, job={"status": status})
    _refused(root, "orphaned")


def test_prepared_promotion_would_be_recorded_as_not_started(root):
    _save(root, _task("job"))
    _results(root, job={"status": "requested", "promotion_intent": {"task_id": "job"},
                        "promotion_admission": {"status": "emitted", "phase": "prepared",
                                                "routing_token": "reservation-job"}})
    _refused(root, "pending promotion")


def test_isolation_waits_for_the_workspace_admission_to_retire(root):
    lineage = {"root_task_id": "parent", "parent_task_id": "parent", "delegation_role": "subagent"}
    child = _task("helper", depth=1, **lineage)
    _save(root, child)
    marker = {"phase": "admitting", "token": child["_admission_owner_token"]}
    card = {**lineage, "status": "scheduled", "workspace_preparation": marker}
    _results(root, helper=card)
    _refused(root, "workspace preparation")
    # Only the preparation owner retires the receipt after seeing this token in the queue.
    _results(root, helper={**card, "workspace_preparation": {**marker, "phase": "admitted"}})
    transfer.freeze(root, intent=INTENT)
    step = transfer.isolate(root, intent=INTENT)
    _land(root, step)
    [returned] = _verified_return(root, step)["pending"]
    assert returned["id"] == "helper" and returned["task"]["_admission_owner_token"] == marker["token"]


@pytest.mark.parametrize("name", ["scheduled_tasks.json", "direct_roots.json"])
def test_unreadable_source_is_not_empty(root, name):
    (root / "state" / name).write_bytes(b"{")
    _refused(root, name)


@pytest.mark.parametrize("source", ["fragment", "process", "pause", "nested", "warm"])
@pytest.mark.parametrize("published", [False, True])
def test_direct_restore_sources(root, source, published):
    if published:
        _save(root, _task("job", _is_direct_chat=True))
    fields = {"_is_direct_chat": True, "execution_owner": {"kind": "direct", "process": "previous"}}
    if source == "fragment":
        _write(root / "state/direct_roots.json", {"roots": [{"task_id": "job"}]})
    elif source == "process":
        fields.update(status="running")
    elif source == "warm":
        fields.update(resource_limit={"status": "budget_hold", "root_task_id": "job", "reason": "saved_sleep_recovery"},
                      owner_wait={"state": "waiting", "reason": "sleep", "wait_id": "w", "task_attempt": 1,
                                  "source_ref": _pause("job")["source_ref"]})
    else:
        pause = fields["budget_pause"] = {**_pause("job"), "state": "pausing"}
        (fields if source == "pause" else pause)["park_task"] = _task("job", _is_direct_chat=True)
    _results(root, job=fields)
    _refused(root, "direct")


def test_only_the_active_evolution_transaction_is_at_risk(root):
    _save(root, _task("cycle", type="evolution"))
    path = root / "state/evolution_campaign.json"
    campaign = {"status": "active", "id": "campaign", "source": "owner"}
    _write(path, {**campaign, "active_transaction": {"task_id": "cycle"}})
    _refused(root, "Evolution cycle")
    _write(path, {**campaign, "active_transaction": {"task_id": "other"}})
    transfer.freeze(root, intent=INTENT)


def test_unaccepted_claim_and_unrelated_roster_do_not_hold_an_ordinary_turn(root):
    _save(root, _task("job", _is_direct_chat=True))
    _results(root, job={"host_admission": {"status": "accepted", "token": "private"}}, old={"status": "completed"})
    _write(root / "state/direct_roots.json", {"roots": [{"task_id": "old"}]})
    _write(root / "state/scheduled_tasks.json", {"tasks": [
        {"id": "other", "occurrence": {"phase": "claimed", "token": "other", "task_id": "later"}}]})
    transfer.freeze(root, intent=INTENT)


@pytest.mark.parametrize("prior", ["absent", "standing", "selected"])
def test_late_root_pause_from_a_child_is_latched_in_both_publications(root, prior):
    fence = {"status": "paused", "scope": "root", "root_task_id": "parent", "fence_id": "existing"}
    parent = _task("parent")
    if prior == "selected":
        parent["_resume_selection"] = {"fence_id": "existing", "selected_by": "owner"}
    child = _task("child", root_task_id="parent", parent_task_id="parent")
    _switch(root, parent, child, budget_root_fences=[] if prior == "absent" else [fence])
    pause = {**_pause("child"), "scope": "root", "root_task_id": "parent", "reason": "budget", "rail": "root"}
    pause.pop("sleep")
    _results(root, child={"root_task_id": "parent", "budget_pause": pause})
    queue_return.before_restore(root)
    saved = transfer.read_inputs(root)
    latch, = saved.snapshot["budget_root_fences"]
    assert saved.dispatch["budget_root_fences"] == [latch]
    assert latch["root_task_id"] == "parent" and latch["status"] == "paused"
    assert (latch["fence_id"] == "existing") == (prior == "standing")
    assert _pending(root)["child"]["_budget_pause"]["fence_id"] == latch["fence_id"]

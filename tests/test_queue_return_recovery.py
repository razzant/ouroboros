"""Rollback guests at the import/restore boundary. Only synthetic files and an empty worker pool."""
from __future__ import annotations

import hashlib

import pytest

from ouroboros import project_admission, working_checkpoint
from ouroboros.budget_pause import exact_pause_marker
from ouroboros.task_results import load_task_result
from ouroboros.work_stop import continuation_refusal, current_stop, hold_fact, stop_record
from supervisor import queue, queue_publication, queue_return, queue_transfer as transfer, restart_retention
from supervisor.queue_transitions import pending_member_replay_safe
from supervisor.task_admission import PRESTART_PROOF, prestart_returned_unsent, working_resume_refusal
from tests._budget_pause_exact_helpers import _loop_ctx
from tests._queue_transfer import ALIVE, INTENT, _pause, _pending, _results, _save, _switch, _task, _write
from tests._queue_transfer import _restore, _second_attempt, _wait_reader
from tests._queue_transfer import profile as profile
from tests._queue_transfer import readers as readers
from tests._queue_transfer import root as root


def _running(root, task, **facts):
    row = {"id": task["id"], "task": task, "attempt": task["_attempt"], **facts}
    _save(root, running=[row])
    _write(root / "state" / ALIVE, {"generation": "snapshot", "heartbeats": {task["id"]: None}})


def _refused(root, reason):
    before = transfer.read_inputs(root)
    with pytest.raises(ValueError, match=reason):
        queue_return.before_restore(root)
    assert transfer.packet_pending(root) and transfer.read_inputs(root) == before


@pytest.mark.parametrize("door", ["", "owner_restart", "panic"])
@pytest.mark.parametrize("launched", [False, True])
def test_main_turn_returned_before_body_keeps_only_current_proof(root, monkeypatch, door, launched):
    task = _task("turn", _is_direct_chat=True)
    del task["admitted_dispatch"]
    proof = {"before_task_start": True, "task_attempt": 1, "replay_safe": True,
             "physical_calls": 0, "cause": "owner_pause"}
    card = {"resource_limit": {"status": "resumed", PRESTART_PROOF: proof}}
    if launched:
        card.update(admitted_dispatch_attempt=1, admitted_dispatch_mark="later")
    _results(root, turn=card)
    _switch(root, task)
    queue_return.before_restore(root)
    assert "admitted_dispatch" not in _pending(root)["turn"]
    held = _restore(root, monkeypatch, door, "turn")["turn"]
    saved = load_task_result(root, "turn", strict=True)
    assert hold_fact(held).get(PRESTART_PROOF) == saved["resource_limit"].get(PRESTART_PROOF)
    assert prestart_returned_unsent(held, saved) == ({} if launched else proof)
    assert bool(continuation_refusal(held)) is launched
    assert (hold_fact(held)["release"] == "owner") is (door == "panic")
    monkeypatch.setattr(queue, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "available", "total_rounds": 0})
    assert pending_member_replay_safe(queue, held)[0] is not launched


def test_legacy_promoted_assignment_stays_held_without_inventing_a_token(root, monkeypatch):
    _switch(root)
    assignment = {"root_task_id": "job", "delegation_role": "root", "description": "Inspect the garden",
                  "expected_output": "Plan", "task_contract": {"workspace": {"mode": "external"}}}
    task = {**assignment, "id": "job", "type": "task", "_attempt": 1, "chat_id": 1,
            "text": "Inspect the garden\n\nExpected output: Plan", "objective": assignment["description"]}
    receipt = {"routing_token": "accepted", "status": "scheduled", "queue_snapshot_persisted": True}
    card = {**assignment, "promotion_admission": receipt}
    _results(root, job=card)
    for changed in ({"description": "Different"}, {"task_contract": {}}, {"objective": "Another"},
                    {"_admission_owner_token": None}, {"_admission_owner_token": "different"},
                    {"_continuation_prepared": None}):
        _save(root, {**task, **changed}, legacy=True)
        _refused(root, "receipt")
    _save(root, task, legacy=True)
    _results(root, job={**card, "promotion_admission": {**receipt, "queue_snapshot_persisted": False}})
    _refused(root, "receipt")
    _results(root, job=card)
    queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert not held.get("_admission_owner_token") and "admitted_dispatch" not in held
    assert continuation_refusal(held)["dispatch_unknown"] and not pending_member_replay_safe(queue, held)[0]


def test_certified_promotion_requires_the_published_token(root):
    _switch(root)
    task = {"type": "task", "id": "job", "chat_id": 1, "root_task_id": "job", "delegation_role": "root",
            "description": "Garden", "objective": "Garden", "text": "Garden", "_attempt": 1}
    _results(root, job={"description": "Garden", "root_task_id": "job", "delegation_role": "root",
                        "promotion_admission": {"status": "scheduled", "routing_token": "accepted",
                                                "queue_snapshot_persisted": True}})
    _save(root, task)
    _refused(root, "receipt")
    _save(root, {**task, "_admission_owner_token": "accepted", "admitted_dispatch": "none"})
    queue_return.before_restore(root)
    assert current_stop(_pending(root)["job"])


@pytest.mark.parametrize("marker", ["snapshot", "running", "hold", "released"])
def test_checked_reader_must_settle_returned_members(root, readers, marker):
    files = _wait_reader(readers, returned=True, registered=True)
    path = transfer.READER_PATHS[0]
    call = b"settle_return_holds(root, snap, snapshot_pending, door)"
    assert call in files[path]
    unaware = {**files, path: files[path].replace(call, b"pass") + b"\n# " + call}
    assert not transfer.needs_queue_check(files)
    assert transfer.needs_queue_check(unaware) and transfer.needs_update_check(unaware)
    assert not transfer.needs_isolation(unaware)
    hold = {**stop_record("saved_work_hold", held_at="held"), "queue_return": True}
    if marker == "running":
        _running(root, _task("job"), queue_return_door="owner_restart")
    elif marker == "snapshot":
        _save(root, _task("job"), queue_return="0" * 64)
    elif marker == "released":
        _save(root, _task("job", _budget_pause_resume={"released_hold": hold}))
    else:
        # Expanded before checking: identical large holds are shared by the actual publisher.
        shared = {**hold, "detail": "x" * 1500}
        _save(root, _task("job", _budget_pause_hold=shared), _task("other", _budget_pause_hold=shared))
    transfer.check_saved_queue(root, files=files)
    with pytest.raises(ValueError, match="returned queue"):
        transfer.check_saved_queue(root, files=unaware)
    for wait_only in (True, False):
        with pytest.raises(ValueError, match="returned queue"):
            transfer.freeze(root, intent=INTENT, check_only=True, wait_only=wait_only)
    assert not transfer._COLD
    _save(root, _task("job"))
    transfer.check_saved_queue(root, files=unaware)
    transfer.freeze(root, intent=INTENT, check_only=True, wait_only=True)
    assert transfer.isolate(root, intent=INTENT, check_only=True)["mode"] == "checked"


def test_running_room_turn_keeps_binding_saved_before_first_frame(root, monkeypatch):
    from ouroboros import projects_registry

    room = projects_registry.create_project(root, "garden", settings={})
    basis = project_admission.direct_turn_basis(root, "garden")
    task = _task("turn", project_id="garden", chat_id=room["chat_id"], _is_direct_chat=True)
    del task["_project_scope_none"]
    owner = {"kind": "direct", "task_id": "turn", "task_attempt": 0}
    card = {"status": "running", "task_attempt": 0, "execution_owner": owner, "chat_id": room["chat_id"],
            "project_id": "garden", "_project_admission": basis}
    _switch(root)
    _running(root, task)
    for change in ({"project_id": "other"}, {"chat_id": 1}, {"task_attempt": 2},
                   {"_project_admission": {**basis, "project": {**basis["project"], "chat_id": 1}}}):
        _results(root, turn={**card, **change})
        _refused(root, "Project|chat_id|executor|attempt")
    _results(root, turn=card)
    _running(root, {**task, "_project_scope_none": True})
    _refused(root, "Project")
    _running(root, task)
    _, ctx = _loop_ctx(root, "turn", direct=True, attempt=0)
    assert working_checkpoint.save_round(ctx, "post_batch")
    queue_return.before_restore(root)
    [row] = transfer.read_inputs(root).snapshot["running"]
    assert row["task"]["_project_admission"] == basis
    held = _restore(root, monkeypatch, "", "turn")["turn"]
    assert held["_attempt"] == 2 and held["_project_admission"] == basis


@pytest.mark.parametrize("late", ["none", "call", "answer"])
def test_seed_rechecked_after_import_without_selecting_the_old_offer(root, monkeypatch, late):
    seed = {"source_task_id": "turn", "from_attempt": 1}
    task = _task("turn", _is_direct_chat=True, _seed_return=seed)
    _running(root, task)
    with pytest.raises(ValueError, match="_seed_return"):
        transfer.freeze(root, intent=INTENT)
    _switch(root, _task("other"))
    _results(root, turn={"status": "running", "task_attempt": 1, "chat_id": 1})
    _running(root, {**task, "_seed_return": {**seed, "from_attempt": True}})
    _refused(root, "seed")
    _running(root, task)
    queue_return.before_restore(root)
    monkeypatch.setattr(queue, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "available", "total_rounds": int(late == "call")})
    if late == "answer":
        monkeypatch.setattr(working_checkpoint, "final_answer_registered", lambda *a, **k: True)
    ids = ["other", "turn"] if late == "none" else ["other"]
    rows = _restore(root, monkeypatch, "", *ids)
    if late == "none":
        held = rows["turn"]
        assert held["_seed_return"] == {**seed, "cause": "app_stop"} and held["_attempt"] == 2
        assert prestart_returned_unsent(held)["seed_return"]
        assert pending_member_replay_safe(queue, held)[0]
    else:
        assert "turn" not in _pending(root)


@pytest.mark.parametrize("answered", [True, False])
def test_already_pending_seed_vetoes_a_later_launch_or_answer(root, monkeypatch, answered):
    _switch(root)
    seed = {"source_task_id": "turn", "from_attempt": 1, "cause": "restart"}
    _save(root, _task("turn", _is_direct_chat=True, _attempt=2, _seed_return=seed))
    _results(root, turn={"task_attempt": 1, "admitted_dispatch_attempt": 2})
    _refused(root, "seed")
    _results(root, turn={"task_attempt": 1, "admitted_dispatch_attempt": 1})
    queue_return.before_restore(root)
    monkeypatch.setattr(queue, "reconstruct_task_cost", lambda *a, **k: {
        "cost_accounting_status": "available", "total_rounds": 0})
    monkeypatch.setattr(working_checkpoint, "final_answer_registered", lambda *a, **k: answered)
    held = _restore(root, monkeypatch, "", "turn")["turn"]
    assert bool(prestart_returned_unsent(held)) is not answered
    assert pending_member_replay_safe(queue, held)[0] is not answered


def _spent(tid, attempt):
    pause = {**_pause(tid), "task_attempt": attempt, "paused_duration_sec": 12}
    marker = exact_pause_marker(pause, default_root=tid)
    grant = {"authority": "explicit_resume", "grant_id": "one", "pause_id": "p", "pause_generation": 1,
             "generation": 2, "granted_at_ts": 30, "consumed_at": 39}
    handoff = {**marker["checkpoint"], "grant_id": "one", "grant_generation": 2,
               "pause": marker, "authority": grant["authority"]}
    return handoff, {**pause, "state": "resumed", "grant": grant}


@pytest.mark.parametrize("location", ["running", "pending", "already-parked"])
def test_new_exact_pause_supersedes_the_spent_explicit_resume(root, monkeypatch, location):
    from ouroboros import budget_pause
    from ouroboros.artifacts import store_actor_source_bytes

    _switch(root)
    handoff, _ = _spent("job", 1)
    handoff["pause"]["sleep"]["mode"] = "warm"
    handoff["released_hold"] = stop_record("owner_restart_hold", held_at="old", binding={"root_task_id": "job"})
    source = store_actor_source_bytes(root, "job", category="context_checkpoints", source_id="second",
        data=b'{"task_id":"job","task_attempt":1,"pause_id":"second","messages":[{"role":"user","content":"go"}]}',
        extension="json", loose=True)
    point = {"state": "paused", "pause_id": "second", "pause_generation": 2, "task_attempt": 1,
             "reason": "budget", "rail": budget_pause.RAIL_GLOBAL_EXHAUSTED, "scope": "global",
             "exact_continuation": True, "root_task_id": "job", "source_ref": source}
    marker = exact_pause_marker(point)
    task = _task("job", admitted_dispatch="possible", _budget_pause_resume=handoff)
    if location == "running":
        _running(root, task)
    else:
        if location == "already-parked":
            task["_budget_pause"] = marker
        _save(root, task)
    card = {"status": "running" if location == "running" else "scheduled", "task_attempt": 1}
    for wrong in ({"pause_generation": 1}, {"pause_id": handoff["pause_id"]}, {"task_attempt": 2},
                  {"root_task_id": "another"}, {"source_ref": _pause("foreign")["source_ref"]}):
        _results(root, job={**card, "budget_pause": {**point, **wrong}})
        _refused(root, "pause|Resume")
    _results(root, job={**card, "budget_pause": point})
    with monkeypatch.context() as importing:
        importing.setattr(budget_pause, "set_budget_pause", lambda *a, **kw: pytest.fail("import changed a grant"))
        queue_return.before_restore(root)
    snapshot = transfer.read_inputs(root).snapshot
    [row] = snapshot["running"] + snapshot["pending"]
    assert not row["task"].get("_budget_pause_resume")
    assert load_task_result(root, "job", strict=True)["budget_pause"] == point
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_budget_pause"] == marker and not held.get("_budget_pause_resume")
    assert current_stop(held)["door"] == "app_stop" and not continuation_refusal(held)
    assert load_task_result(root, "job", strict=True)["budget_pause"] == point


@pytest.mark.parametrize("lane", ["running", "pending"])
def test_consumption_folds_only_the_matching_clock_and_never_reissues_the_grant(root, monkeypatch, lane):
    _switch(root)
    handoff, pause = _spent("job", 1)
    if lane == "running":
        _, ctx = _loop_ctx(root, "job")
        assert working_checkpoint.save_round(ctx, "post_batch")
        handoff["sleep_exclusion_since"] = 30
        _running(root, _task("job", _budget_pause_resume=handoff, admitted_dispatch="possible"),
                 sleep_parked_at=30, budget_paused_sec=3)
    else:
        # The stop has already stamped the successor's clock and left the explicit handoff in place.
        _save(root, {**_second_attempt(root, "job"), "_budget_pause_resume": handoff, "_execution_handoff_sec": 47})
    card = {"status": "running", "task_attempt": 1, "admitted_dispatch_attempt": 1}
    for change in ({"state": "resume_granted"}, {"task_attempt": 2}, {"pause_generation": True},
                   {"source_ref": _pause("other")["source_ref"]}, {"root_task_id": "another"},
                   *({"grant": {**pause["grant"], **delta}} for delta in (
                       {"grant_id": "another"}, {"generation": 3}, {"revoked_at": 42}, {"consumed_at": None}))):
        _results(root, job={**card, "budget_pause": {**pause, **change}})
        _refused(root, "Resume|pause")
    _results(root, job={**card, "budget_pause": pause})
    queue_return.before_restore(root)
    [row] = transfer.read_inputs(root).snapshot[lane]
    assert not row["task"].get("_budget_pause_resume")
    if lane == "running":
        assert row["budget_paused_sec"] == 12 and "sleep_parked_at" not in row
    else:
        assert row["task"]["_execution_handoff_sec"] == 47
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert not held.get("_budget_pause_resume") and held["_attempt"] == 2
    assert held["_working_recovery"]["from_attempt"] == 1
    assert working_checkpoint.recovery_source_for_task(root, held)["messages"]
    assert load_task_result(root, "job", strict=True)["budget_pause"]["grant"] == pause["grant"]


@pytest.mark.parametrize("relay", [False, True])
def test_new_id_source_needs_the_reciprocal_edge_and_its_own_receiver(root, relay):
    _switch(root)
    old = {"status": "interrupted", "chat_id": 1, "task_attempt": 1,
           "superseded_by": "leaf", "retry_task_id": "leaf"}
    links = {"original_task_id": "original", "timeout_retry_from": "original"}
    leaf = {"supersedes_task_id": "original", "root_task_id": "original", "delegation_role": "root", **links}
    job = {**_second_attempt(root, "original"), "id": "leaf", "delegation_role": "root"}
    if relay:
        leaf.update(task_attempt=2, admitted_dispatch_attempt=2)
        _results(root, original=old, leaf=leaf)
        prior = {**job, **links}
        job["_attempt"] = 3
        assert working_checkpoint.attach_recovery(root, job, source_task_id="leaf", from_attempt=2,
                                                  cause="worker_crash", prior_task=prior)
    source = job["_working_recovery"]
    assert source["source_task_id"] == "original" and source["from_attempt"] == 1
    _save(root, job)
    for before, after in (({"retry_task_id": "another"}, {}), ({"chat_id": 2}, {}),
                          ({"task_attempt": 4}, {}), ({}, {"supersedes_task_id": "another"}),
                          ({}, {"timeout_retry_from": "another"}), ({}, {"root_task_id": "leaf"})):
        _results(root, original={**old, **before}, leaf={**leaf, **after})
        _refused(root, "retry")
    _results(root, original=old, leaf=leaf)
    _save(root, {**job, "original_task_id": "another"})
    _refused(root, "retry")
    _save(root, {**job, "_working_recovery": {**source, "source_ref": _pause("leaf")["source_ref"]}})
    _refused(root, "working source")
    if relay:
        _save(root, {**job, "_working_recovery": {**source, "continued_from_attempt": 1}})
        _refused(root, "working source")
    _save(root, job)
    queue_return.before_restore(root)
    held = _pending(root)["leaf"]
    assert held["_working_recovery"] == source and current_stop(held)
    assert all(held[k] == value for k, value in links.items())
    assert working_checkpoint.recovery_source_for_task(root, held)["messages"]
    # Another publication before Resume must not drop those same aliases again.
    [published], _, _ = queue_publication._rows([held], [], {})
    assert all(published["task"][k] == value for k, value in links.items())


@pytest.mark.parametrize("changed", [False, True])
def test_deferred_rolling_read_waits_for_its_exact_bytes_under_the_hold(root, monkeypatch, changed):
    _switch(root)
    _, ctx = _loop_ctx(root, "job")
    assert working_checkpoint.save_round(ctx, "post_batch")
    path = working_checkpoint.checkpoint_path(root, "job", 1)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    source = {"source_kind": "working", "source_task_id": "job", "from_attempt": 1, "cause": "restart",
              "pending_rolling_sha256": digest}
    task = _task("job", _attempt=2, admitted_dispatch="possible", _working_recovery=source)
    _results(root, job={"task_attempt": 1, "admitted_dispatch_attempt": 1})
    for bad in ({"pending_rolling_sha256": "xyz"}, {"from_attempt": True}, {"from_attempt": 2},
                {"source_kind": "owner_wait"}, {"continued_from_attempt": 1}):
        _save(root, {**task, "_working_recovery": {**source, **bad}})
        _refused(root, "working source")
    _save(root, task)
    with monkeypatch.context() as waiting:
        waiting.setattr(working_checkpoint, "read_working", lambda *a, **k: pytest.fail("opened archive during join"))
        queue_return.before_restore(root)
    held = _restore(root, monkeypatch, "", "job")["job"]
    assert held["_working_recovery"] == source and working_resume_refusal(held, root)
    if changed:
        path.write_bytes(path.read_bytes() + b" ")
    restart_retention.freeze_pending_checkpoints(queue)
    resolved = held["_working_recovery"]
    assert "pending_rolling_sha256" not in resolved and current_stop(held)
    if changed:
        assert resolved["unavailable_rolling_sha256"] == digest and working_resume_refusal(held, root)
    else:
        assert resolved["source_ref"] and not working_resume_refusal(held, root)
        assert working_checkpoint.recovery_source_for_task(root, held)["messages"] == ctx.messages

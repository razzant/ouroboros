"""Startup recovers saved child work before materialization or source cleanup."""

import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import drive_pass, headless, observability, server_maintenance as maintenance
from ouroboros import maintenance as background
from ouroboros.task_results import load_task_result, write_task_result

from tests._cancel_intents_shared import _LiveProc
from tests._cancel_intents_shared import (  # noqa: F401  (autouse fixture applies on import)
    _reap_spawned_live_procs,
)
from tests._store_shared import delete_result, result_exists, result_signature, unreadable_result


@pytest.fixture
def roots(tmp_path, monkeypatch):
    from ouroboros import config, post_task_checkpoint
    from supervisor import queue, state, workers, active_activity

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setattr(maintenance, "DATA_DIR", root)
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(queue, "DRIVE_ROOT", root)
    monkeypatch.setattr(queue, "QUEUE_SNAPSHOT_PATH", root / "state/queue_snapshot.json")
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(workers, "PENDING", queue.PENDING)
    monkeypatch.setattr(workers, "RUNNING", queue.RUNNING)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "DRIVE_ROOT", root)
    monkeypatch.setattr(state, "DRIVE_ROOT", root)
    monkeypatch.setattr(state, "STATE_PATH", root / "state/state.json")
    monkeypatch.setattr(post_task_checkpoint, "POST_TASK_SYNTHESIS_INFLIGHT", {})
    registry = active_activity.DirectActivityRegistry()
    monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: registry)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "0")
    return root, tmp_path / "repo"


def _terminal(root, task_id="saved", *, family="headless", phase="completed"):
    if family == "headless":
        child = headless.prepare_task_drive(root, task_id, "empty")
    else:
        child = root / "task_drives" / task_id
        child.mkdir(parents=True)
    ref = observability.persist_call(child, task_id=task_id, call_id="response", call_type="llm_response",
                                     payload={"answer": "full retained answer"})["manifest_ref"]
    write_task_result(child, task_id, "completed", result="full retained answer", artifact_status="ready",
                      trace_refs={"response": ref}, memory_mode="empty", drive_root=str(child),
                      root_phase_checkpoint={"post_task_synthesis": phase})
    write_task_result(root, task_id, "completed", child_drive_root=str(child),
                      root_phase_checkpoint={"post_task_synthesis": phase})
    return child


def _recovery(root, repo, workers=()):
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(root)
    return maintenance._run_startup_task_recovery(root, repo, skip_live_data=False, prior_worker_pids=dict(workers))


@pytest.mark.parametrize("case", ["answer-only", "workspace-capture-pending", "inherited-retry-capture",
                                 "physical-retry-answer-only"])
def test_wrap_up_boot_waits_for_ordinary_root_copyback_before_owing_final(roots, monkeypatch, case):
    import time

    from ouroboros import cancel_intents as ci, obligations, task_custody
    from supervisor import task_lifecycle as lifecycle, terminal_delivery as delivery
    from tests._cancel_intents_shared import _CaptureQueue, _write_root_retry_pair

    root, repo = roots
    tid, chat = "wrapup-root-no-retry", 77
    inherited = case in {"inherited-retry-capture", "physical-retry-answer-only"}
    capture_owed = case in {"inherited-retry-capture", "workspace-capture-pending"}
    predecessor = "wrapup-predecessor"
    stop_target = predecessor if case == "inherited-retry-capture" else tid
    fields = {}
    if capture_owed:
        repo.mkdir()
        (repo / "untouched.txt").write_text("current shared file", encoding="utf-8")
        fields = {"workspace_root": str(repo), "artifact_status": "pending"}
    if inherited:
        _write_root_retry_pair(root, predecessor, tid, new_status="running")
    write_task_result(root, tid, "running", chat_id=chat, **fields, **({"task_attempt": 2} if inherited else {}))
    stop = ci.request_cancel(root, stop_target, source="http_graceful", scope=ci.SCOPE_CASCADE,
                             requested_stop_policy=ci.STOP_POLICY_FINALIZE, allow_settled_target=inherited)
    answer = "full retained answer"
    if inherited:
        child = headless.prepare_task_drive(root, predecessor, "empty")
        obligations.drive_started(root, {"id": tid, "drive_root": str(child)})
        write_task_result(child, tid, "completed", result=answer, task_attempt=2, drive_root=str(child),
                          root_task_id=predecessor, original_task_id=predecessor, timeout_retry_from=predecessor)
    else:
        child = _terminal(root, tid)
    write_task_result(child, tid, "completed", chat_id=chat, terminal_origin="model_final", **fields)
    early = write_task_result(root, tid, "completed", chat_id=chat)
    if case == "physical-retry-answer-only":
        assert not {"result", "child_drive_root", "drive_root", "workspace_root"}.intersection(early)
        assert obligations.members(root, "pending_drives")[tid]["drive_root"] == str(child)
        assert headless.terminal_task_files_ready(root, early, early)  # only the unaddressed check passes
    did = delivery.delivery_id_for(tid, answer)
    lost_bus = _CaptureQueue()
    with monkeypatch.context() as loss:
        loss.setattr(delivery, "register_pending_delivery", lambda *_a, **_kw: False)
        event = delivery.build_completed_result_event(root, early, tid, load_task_result(child, tid, strict=True))
        assert delivery.enqueue_terminal_delivery_outcome(root, event, event_queue=lost_bus) == delivery.ENQUEUE_QUEUED_UNREGISTERED
    assert not delivery.pending_deliveries(root, strict=True)

    bus = _CaptureQueue()  # a new supervisor cannot see the lost frame
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda *, create=True: bus)
    monkeypatch.setattr(headless, "PUBLICATION_LOCK_SEC", 0.05)
    monkeypatch.setattr(delivery, "deliver_cascade_summary", lambda *_a, **_kw: pytest.fail("duplicate tree receipt"))

    def sweep():
        return lifecycle.sweep_cancel_intents(now=time.time() + 60)

    with task_custody.task_custody_lock(root, tid) as locked:
        assert locked
        if not inherited:
            assert tid in _recovery(root, repo)["unresolved"]
        assert "result" not in load_task_result(root, tid, strict=True)
        assert sweep() == {stop_target: lifecycle.CANCEL_FAILED}
        assert ci.active_intent(root, stop_target, strict=True)["request_id"] == stop["request_id"]
        assert not delivery.pending_deliveries(root, strict=True) and not bus.events
    assert sweep() == {stop_target: lifecycle.CANCEL_CANCELLED}
    stored = load_task_result(root, tid, strict=True)
    assert stored["result"] == answer  # no second boot required
    if capture_owed:
        assert stored["artifact_status"] == "ready"
        manifest = headless.current_workspace_manifest(root, tid, stored)
        assert json.loads(manifest.read_text(encoding="utf-8"))["workspace_root"] == str(repo.resolve())
        assert (repo / "untouched.txt").read_text(encoding="utf-8") == "current shared file"
    owed, = delivery.pending_deliveries(root, strict=True)
    assert (owed["delivery_id"], owed["chat_id"], owed["text"]) == (did, chat, answer)
    assert not ci.active_intents(root, strict=True)
    assert not sweep() and delivery.pending_deliveries(root, strict=True) == [owed]
    if case == "physical-retry-answer-only":
        from supervisor import cancel_publication, queue

        assert cancel_publication.failed_cancel_is_resolved(queue, tid)  # a fresh check accepts the recovered end


@pytest.mark.parametrize("family", ["headless", "task_drives"])
def test_saved_body_and_sources_precede_orphan_reader_and_actual_prune(roots, monkeypatch, family):
    root, repo = roots
    child = _terminal(root, family=family)
    seen = []
    def orphan_reader(_root, *, exclude_task_ids, expired_quizzes=None, write_guard=None):
        row = load_task_result(root, "saved", strict=True)
        assert row["result"] == "full retained answer"
        manifest = observability.read_call_manifest_ref(root, row["trace_refs"]["response"], task_id="saved")
        assert observability.read_blob_ref(root, manifest["full_payload_ref"])["answer"] == row["result"]
        seen.append("orphan")
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks", orphan_reader)
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis",
                        lambda *a, **k: seen.append("synthesis"))
    report = _recovery(root, repo)
    assert report["recovered"] == ["saved"] and report["unresolved"] == []
    assert seen == ["orphan", "synthesis"]
    with monkeypatch.context() as saved:
        saved.setattr(headless, "prepare_terminal_task_files", lambda *a: pytest.fail("already saved task recopied"))
        assert _recovery(root, repo)["recovered"] == []
    row = load_task_result(root, "saved")
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **k: 4_000_000_000)
    # The supervisor probe proves no owner of this dead task (unknown would keep the drive).
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    maintenance._startup_prune_sweeps()
    assert child.exists(), "startup copies and hashes no child store: settlement is the off-loop pass's"
    drive_pass.run_pass(root)
    assert child.exists(), "settlement waits for the pending child-ref promotion"
    background.run_job(root, "child_ref_promotion")  # the maintenance child's job, never a server thread
    drive_pass.run_pass(root)
    assert not child.exists()
    manifest = observability.read_call_manifest_ref(root, row["trace_refs"]["response"], task_id="saved")
    assert observability.read_blob_ref(root, manifest["full_payload_ref"])["answer"] == "full retained answer"


def test_live_open_synthesis_and_pending_owner_wait_survive_while_dead_child_heals(roots, monkeypatch):
    from ouroboros import post_task_checkpoint
    from supervisor import queue

    root, repo = roots
    child = _terminal(root, "dead", phase="running")
    waiting_child = _terminal(root, "waiting", phase="running")
    queue.PENDING.append({"id": "waiting", "_owner_wait_resume": {"wait_id": "owner-question"}})
    live = write_task_result(root, "live", "completed", result="answer already delivered",
                             root_phase_checkpoint={"post_task_synthesis": "running"})
    post_task_checkpoint.POST_TASK_SYNTHESIS_INFLIGHT[(str(root.resolve()), "live")] = SimpleNamespace(closed=False)
    waiting_bytes = result_signature(waiting_child, "waiting")
    reader = []
    monkeypatch.setattr("ouroboros.task_status.load_effective_task_result",
                        lambda root, tid, materialize_artifacts=True: reader.append(tid) or pytest.fail("terminal rows need no orphan materialization"))
    report = _recovery(root, repo)
    assert report["protected"] == ["live", "waiting"]
    assert report["recovered"] == ["dead"]
    assert load_task_result(root, "live") == live
    assert result_signature(waiting_child, "waiting") == waiting_bytes
    assert load_task_result(root, "waiting")["root_phase_checkpoint"]["post_task_synthesis"] == "running"
    assert load_task_result(root, "dead")["root_phase_checkpoint"]["post_task_synthesis"] == "degraded"
    assert load_task_result(root, "dead")["result"] == "full retained answer"
    assert child.exists() and reader == []


def test_orphan_exclusion_filters_before_effective_materialization(roots, monkeypatch):
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    root, _ = roots
    for tid in ["live", "dead"]:
        write_task_result(root, tid, "running", result="original")
    read = []
    def effective(root, tid, materialize_artifacts=True, *, _boot=False, reads=None):
        tid = tid["task_id"]
        read.append((tid, materialize_artifacts))
        return {"task_id": tid, "status": "failed", "result": "proven orphan"}
    monkeypatch.setattr("ouroboros.task_status.effective_task_result", effective)
    assert reconcile_orphaned_running_tasks(root, exclude_task_ids={"live"}) == 1
    assert read == [("dead", False)]  # decide and persist on the status-only projection: no file work
    assert load_task_result(root, "live")["status"] == "running"
    assert load_task_result(root, "dead")["status"] == "failed"


def test_startup_recovery_skips_symlinked_external_task_drive(roots):
    root, repo = roots
    external = root.parent / "external-task-drive"
    external.mkdir()
    write_task_result(external, "evil", "completed", result="outside data")
    drives = root / "task_drives"
    drives.mkdir()
    (drives / "evil").symlink_to(external, target_is_directory=True)
    report = _recovery(root, repo)
    assert report["recovered"] == []
    assert report["unresolved"] == []
    assert not result_exists(root, "evil")


@pytest.mark.parametrize(("child_status", "status", "family"), [
    (None, "cancelled", "headless"),
    ("running", "failed", "task_drives"),
    ("running", "rejected_duplicate", "task_drives"),
])
def test_host_terminal_without_child_terminal_does_not_disable_retention(
    roots, monkeypatch, family, status, child_status,
):
    root, repo = roots
    task_id = "host-stopped"
    child = (headless.prepare_task_drive(root, task_id, "empty") if family == "headless"
             else root / "task_drives" / task_id)
    child.mkdir(parents=True, exist_ok=True)
    if child_status:
        write_task_result(child, task_id, child_status, result="unfinished work")
    stored = write_task_result(root, task_id, status, result="Host ended this execution",
                               child_drive_root=str(child))
    # First boot may owe/publish the new host terminal's presentation, but
    # must preserve every execution fact and never acquire a retention hold.
    report = _recovery(root, repo)
    assert report["unresolved"] == report["errors"] == report["protected"] == []
    actual = load_task_result(root, task_id, strict=True)
    bookkeeping = {"canonical_terminal_projection", "canonical_terminal_projection_ready", "updated_at"}
    assert {k: v for k, v in actual.items() if k not in bookkeeping} == {
        k: v for k, v in stored.items() if k not in bookkeeping}
    if status == "cancelled":
        assert actual["canonical_terminal_projection"]["summary_id"] == f"task-terminal:{task_id}"
        assert actual["canonical_terminal_projection_ready"] is None
    else:
        assert actual["canonical_terminal_projection_ready"]["token"]
        assert not actual.get("canonical_terminal_projection")
    settled_bytes = result_signature(root, task_id)
    report = _recovery(root, repo)
    assert report["unresolved"] == report["errors"] == report["protected"] == []
    assert result_signature(root, task_id) == settled_bytes
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **k: 4_000_000_000)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    drive_pass.run_pass(root)
    assert not child.exists()
    assert result_signature(root, task_id) == settled_bytes


@pytest.mark.parametrize("late_fault", [None, "second_snapshot_read", "heartbeat_read"])
def test_no_provider_unrestored_wait_is_preserved_but_other_saved_work_recovers(roots, monkeypatch, late_fault):
    from pathlib import Path

    root, repo = roots
    _terminal(root, "dead")
    waiting = _terminal(root, "waiting", phase="running")
    (root / "state/queue_snapshot.json").write_text(json.dumps({"running": [], "pending": [{"task": {
        "id": "waiting", "_owner_wait_resume": {"wait_id": "saved-question"}}}]}))  # both lanes, as writers save them
    if late_fault == "second_snapshot_read":
        monkeypatch.setattr("ouroboros.task_status._load_queue_snapshot", lambda _root: {"_snapshot_missing": True})
    elif late_fault == "heartbeat_read":
        read = Path.read_bytes

        def unreadable_certificate(path):
            if path == root / "state/queue.alive":
                raise PermissionError("only the heartbeat file is unreadable")
            return read(path)

        monkeypatch.setattr(Path, "read_bytes", unreadable_certificate)
    resumed = []
    monkeypatch.setattr("ouroboros.server_boot.resume_peer_replies", resumed.append)
    before = load_task_result(root, "waiting")
    report = _recovery(root, repo)
    assert report["protected"] == ["waiting"] and report["recovered"] == ["dead"]
    assert load_task_result(root, "waiting") == before and waiting.exists()
    assert resumed == [root]


def test_live_data_test_guard_precedes_every_recovery_read(roots, monkeypatch):
    root, repo = roots
    monkeypatch.setattr("ouroboros.store_switch.require_published", lambda _root: pytest.fail("live store read"))
    assert maintenance._run_startup_task_recovery(root, repo, skip_live_data=True) == {
        "recovered": [], "unresolved": [], "protected": [], "errors": [],
    }


def test_failed_first_save_preserves_child_and_followup_attachment_through_prune(roots, monkeypatch):
    from ouroboros.artifacts import stage_task_attachments, task_artifact_dir_path
    from ouroboros.owner_mailbox import write_owner_message, _mailbox_path

    root, repo = roots
    child = _terminal(root)
    upload = root / "uploads" / ("a" * 32 + "_answer.txt")
    upload.parent.mkdir()
    upload.write_text("accepted follow-up file")
    manifest = stage_task_attachments(child, "saved", [str(upload)] * 26)
    assert len(manifest) == 26 and all(row["status"] == "staged" for row in manifest)
    assert write_owner_message(child, "use all attached material", "saved", attachment_manifest=manifest)
    early = load_task_result(root, "saved")
    called = []
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks",
                        lambda *a, **k: called.append(k["exclude_task_ids"]))
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis",
                        lambda *a, **k: called.append(k["exclude_task_ids"]))
    with monkeypatch.context() as failure:
        failure.setattr(headless, "write_task_result", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
        report = _recovery(root, repo)
    assert report["unresolved"] == ["saved"]
    assert called == [{"saved"}, {"saved"}]
    assert load_task_result(root, "saved") == early
    maintenance._startup_prune_sweeps(preserve_task_sources=True)
    assert child.exists() and _mailbox_path(child, "saved").exists()
    recovered = _recovery(root, repo)
    assert recovered["recovered"] == ["saved"]
    assert load_task_result(root, "saved")["child_ref_promotion"]["pending_refs"]
    for row in manifest:
        assert (task_artifact_dir_path(root, "saved") / row["relpath"]).read_text(encoding="utf-8") == "accepted follow-up file"
    retained = headless.retry_child_task_refs(root, child, "saved")
    assert retained["child_ref_promotion"]["pending_refs"] == []


_BORN, _ANOTHER = "darwin-start:1793143271.251840", "darwin-start:1793143999.000001"
_WORKER = {"pid": 777, "purpose": "worker:1", "fingerprint": {"start_time_boot": _BORN, "cmd_sha256": "a" * 64}}
_DATED = {**_WORKER, "fingerprint": {"start_time": "Sun Dec 27 09:00:00 2026", "cmd_sha256": "a" * 64}}  # an older release's
_RUNS = {"alive": True, "gone": False, "exited": False, "born": _BORN, "date": "Sun Dec 27 11:11:11 2026", "command": "a" * 64}
_FREE = {"alive": False, "gone": True}


def _read_numbers(monkeypatch, numbers):
    """Answer every read a start makes of these recorded numbers: ``_RUNS`` but for what each says; others keep their own."""
    from ouroboros import platform_layer, process_containment
    from ouroboros import process_custody as custody

    for owner, name, key in (
            (custody, "pid_is_alive", "alive"), (platform_layer, "pid_provably_gone", "gone"),
            (custody, "pid_is_zombie", "exited"), (process_containment, "pid_is_zombie", "exited"),
            (custody, "process_start_time", "born"), (custody, "process_start_time_legacy", "date"),
            (custody, "process_start_date", "date"), (custody, "_live_cmd_sha256", "command")):
        real = getattr(owner, name)
        monkeypatch.setattr(owner, name, lambda pid, _real=real, _key=key: (
            {**_RUNS, **numbers[pid]}[_key] if pid in numbers else _real(pid)))


@pytest.mark.parametrize("worker, reads", [
    pytest.param(None, {}, id="unreadable-ledger"),
    pytest.param(_WORKER, {}, id="the-worker-or-threads-it-left-running"),
    pytest.param(_WORKER, {"born": ""}, id="unreadable-birth"),
    pytest.param(_WORKER, {"alive": False}, id="unproven-exit"),
    pytest.param(_DATED, {}, id="only-the-date-differs"),
])
def test_unknown_or_live_prior_worker_defers_without_sleep_or_capture(roots, monkeypatch, worker, reads):
    root, repo = roots
    child = _terminal(root)
    _read_numbers(monkeypatch, {777: reads, 778: _FREE})
    workers = worker and {778: {**_WORKER, "pid": 778}, 777: worker}  # one that ended speaks for nobody else
    monkeypatch.setattr(headless, "prepare_terminal_task_files", lambda *a: pytest.fail("live owner capture"))
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks", lambda *a, **k: pytest.fail("live materialization"))
    report = maintenance._run_startup_task_recovery(root, repo, skip_live_data=False, prior_worker_pids=workers)
    assert report["errors"] == ["prior_worker_ownership_unconfirmed"] and child.exists()
    assert "prior_workers_ended" not in report


@pytest.mark.parametrize("worker, reads", [
    pytest.param(_WORKER, _FREE, id="free-number"),
    pytest.param(_WORKER, {"exited": True}, id="exited-and-not-reaped"),
    pytest.param(_WORKER, {"born": _ANOTHER}, id="another-birth"),
    pytest.param(_DATED, {"command": "b" * 64}, id="another-date-and-command"),
])
def test_recovery_never_waits_for_a_stranger_at_an_ended_workers_number(roots, monkeypatch, worker, reads):
    """A stranger may run for days; only the recorded worker itself can still write its task's files."""
    root, repo = roots
    _terminal(root)
    _read_numbers(monkeypatch, {777: reads})
    report = _recovery(root, repo, {777: worker})
    assert report["recovered"] == ["saved"] and report["errors"] == [] and report["prior_workers_ended"] is True


def test_worker_ledger_evidence_is_captured_before_spawn(roots, monkeypatch):
    from ouroboros import process_custody
    root, _ = roots
    first, second = {"pid": 666, "purpose": "worker:1"}, {"pid": 777, "purpose": "worker:2"}
    entries = [first, {"pid": 999, "purpose": "claudexor"}]
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda root: (True, entries))
    captured = maintenance._startup_worker_pids(root)
    entries.append(second)
    assert captured == {666: first}
    assert maintenance._startup_worker_pids(root) == {666: first, 777: second}
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda root: (False, entries))
    assert maintenance._startup_worker_pids(root) is None
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda root: (True, [{**first, "pid": -1}]))
    assert maintenance._startup_worker_pids(root) is None
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda root: (True, []))
    assert maintenance._startup_worker_pids(root) == {}


def test_missing_or_nonterminal_child_does_not_resume_model_work(roots, monkeypatch):
    root, repo = roots
    child = _terminal(root)
    delete_result(child, "saved")
    monkeypatch.setattr(headless, "prepare_terminal_task_files", lambda *a: pytest.fail("no terminal source"))
    excluded = []
    monkeypatch.setattr("ouroboros.task_status.reconcile_orphaned_running_tasks", lambda *a, **k: excluded.append(k["exclude_task_ids"]))
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **k: excluded.append(k["exclude_task_ids"]))
    assert _recovery(root, repo)["unresolved"] == ["saved"]
    write_task_result(child, "saved", "running", result="unfinished")
    assert _recovery(root, repo)["unresolved"] == ["saved"]
    assert excluded == [{"saved"}] * 4


def _started_split_root(root, task_id="split", *, canonical_status="scheduled", started=True):
    from ouroboros.utils import utc_now_iso

    child = headless.prepare_task_drive(root, task_id, "empty")
    write_task_result(root, task_id, canonical_status, delegation_role="root",
                      result="admitted", ts="2020-01-01T00:00:00+00:00")
    write_task_result(child, task_id, "running", delegation_role="root", drive_root=str(child),
                      budget_drive_root=str(root), result="unfinished child work",
                      ts="2020-01-01T00:00:01+00:00",
                      **({"started_at": "2020-01-01T00:00:01+00:00"} if started else {}))
    (root / "state/queue_snapshot.json").write_text(json.dumps({
        "ts": utc_now_iso(), "pending": [], "running": [],
    }))
    (root / "logs").mkdir(exist_ok=True)
    (root / "logs/events.jsonl").write_text(json.dumps({
        "ts": "2020-01-01T00:01:00+00:00", "type": "worker_boot",
    }) + "\n")
    return child


def test_actual_split_root_start_is_canonical_and_existing_orphan_sweep_settles_it(roots, monkeypatch):
    from ouroboros.agent import OuroborosAgent
    from ouroboros.task_status import reconcile_orphaned_running_tasks

    root, _ = roots
    child = _started_split_root(root)
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=child, budget_drive_root=root),
                            _task_started_ts=1577836801.0)
    OuroborosAgent._persist_running_record(actor, {
        "id": "split", "delegation_role": "root", "budget_drive_root": str(root),
        "drive_root": str(child), "_is_direct_chat": False,
    })
    started = load_task_result(root, "split")
    assert started["status"] == "running" and started["child_drive_root"] == str(child)
    assert started["started_at"] == "2020-01-01T00:00:01+00:00"
    assert reconcile_orphaned_running_tasks(root) == 1
    settled = load_task_result(root, "split")
    assert settled["status"] == "failed"
    assert settled["reason_code"] == "orphaned_running_after_worker_restart"
    assert settled["outcome_axes"]["execution"]["status"] == "infra_failed"


def test_legacy_scheduled_split_root_is_rebound_only_from_proven_child_start(roots, monkeypatch):
    from supervisor import queue, workers

    root, repo = roots
    child = _started_split_root(root)
    monkeypatch.setattr("ouroboros.agent.run_llm_loop", lambda *a, **k: pytest.fail("no task replay"))
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **k: None)
    report = _recovery(root, repo)
    assert report["rebound"] == ["split"]
    assert report["unresolved"] == report["errors"] == []
    result = load_task_result(root, "split")
    assert result["status"] == "failed"
    assert result["reason_code"] == "orphaned_running_after_worker_restart"
    assert result["child_drive_root"] == str(child)
    assert "unfinished child work" in result["result"]
    assert queue.PENDING == [] and queue.RUNNING == {} and workers.WORKERS == {}
    before = result_signature(root, "split")
    assert not _recovery(root, repo).get("rebound")
    assert result_signature(root, "split") == before


@pytest.mark.parametrize("condition", ["pending", "missing_queue", "cancel_pending"])
def test_legacy_split_start_recovery_preserves_unproven_or_owned_work(roots, monkeypatch, condition):
    from supervisor import queue
    from ouroboros.cancel_intents import request_cancel

    root, repo = roots
    child = _started_split_root(root, started=condition != "no_start")
    if condition in {"pending", "owner_wait"}:
        queue.PENDING.append({"id": "split", **({"_owner_wait_resume": {"wait_id": "question"}} if condition == "owner_wait" else {})})
    elif condition == "live":
        queue.RUNNING["split"] = {"task": {"id": "split"}}
    elif condition == "missing_queue":
        (root / "state/queue_snapshot.json").unlink()
    elif condition == "stale_queue":
        (root / "state/queue_snapshot.json").write_text('{"ts":"2020-01-01T00:02:00+00:00","pending":[],"running":[]}')
    elif condition == "no_boot":
        (root / "logs/events.jsonl").write_text("")
    elif condition == "cancel_pending":
        request_cancel(root, "split", reason="owner stop", source="test")
    before = result_signature(root, "split")
    child_before = result_signature(child, "split")
    monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", lambda *a, **k: None)
    report = _recovery(root, repo)
    assert not report.get("rebound")
    assert result_signature(root, "split") == before
    assert result_signature(child, "split") == child_before


def test_late_split_root_start_cannot_replace_canonical_terminal(roots):
    from ouroboros.agent import OuroborosAgent

    root, _ = roots
    child = _started_split_root(root, canonical_status="cancelled")
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=child, budget_drive_root=root),
                            _task_started_ts=1577836801.0)
    task = {"id": "split", "delegation_role": "root", "budget_drive_root": str(root), "drive_root": str(child)}
    before = result_signature(root, "split")
    OuroborosAgent._persist_running_record(actor, task)
    assert result_signature(root, "split") == before


@pytest.mark.parametrize("failure", [False, True])
def test_periodic_bulk_work_does_not_block_drain_or_duplicate_sweep(roots, monkeypatch, failure):
    """Drive settlement may copy and hash a child store per settlement. It rides the 300 s
    reconcile block, never the 20 s cancel sweep: while the walk is held the tick returns,
    the cancel sweep keeps its OWN cadence (a second one starts and finishes 25 s later),
    and no second walk starts. Whether the walk ends or raises, its latch opens and its
    marker is stamped at the END (issue #1230)."""
    root, _ = roots
    entered, release, done = threading.Event(), threading.Event(), threading.Event()
    cancel_lock, reconcile_lock = threading.Lock(), threading.Lock()
    clock = [1000.0]
    calls, threads = [], []
    monkeypatch.setattr(maintenance, "_CANCEL_INTENT_SWEEP_LOCK", cancel_lock)
    monkeypatch.setattr(maintenance, "_RECONCILE_SWEEP_LOCK", reconcile_lock)
    schedule_pass = threading.Lock()
    schedule_pass.acquire()  # a schedule pass already runs: this test pins the other cadences
    monkeypatch.setattr(maintenance, "_SCHEDULE_SWEEP_LOCK", schedule_pass)
    # An owner Pause left by another test would start its own settlement thread on this tick.
    from supervisor import queue, task_lifecycle
    from tests._budget_pause_exact_helpers import _install_fresh_supervisor_memory

    _install_fresh_supervisor_memory(monkeypatch)
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(task_lifecycle, "BUDGET_ROOT_FENCES", queue.BUDGET_ROOT_FENCES)
    monkeypatch.setattr(maintenance, "_LAST_CANCEL_INTENT_SWEEP", [0.0])
    monkeypatch.setattr(maintenance, "_LAST_COPY_RETIREMENT", dict.fromkeys(maintenance._LAST_COPY_RETIREMENT, float("inf")))  # not these cadences
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(time=lambda: clock[0]))

    def tracked(**kwargs):
        thread = threading.Thread(**kwargs)
        threads.append(thread)
        return thread

    monkeypatch.setattr(maintenance, "threading", SimpleNamespace(Thread=tracked))
    monkeypatch.setattr("supervisor.task_lifecycle.sweep_cancel_intents", lambda: calls.append("cancel"))
    monkeypatch.setattr("supervisor.terminal_delivery.replay_pending_deliveries", lambda _root, *, may_send: calls.append("delivery"))
    monkeypatch.setattr(maintenance, "_reconcile_abandoned_usage", lambda root: calls.append("usage"))
    monkeypatch.setattr(maintenance, "_periodic_zombie_reconcile", lambda **kw: calls.append("heal"))

    def bulk(*_args, **_kwargs):
        calls.append("mailboxes")
        entered.set()
        assert release.wait(3)
        done.set()
        if failure:
            raise OSError("copy failed")

    monkeypatch.setattr(maintenance, "_sweep_settled_mailboxes", bulk)
    monkeypatch.setattr(maintenance, "_tick_maintenance_child", lambda: calls.append("dispatch"))
    marker = [0.0]
    group = [duty.name for duty in maintenance.TWENTY_SECOND_DUTIES]

    def cancel_sweeps():
        return [thread for thread in threads if thread.name in group]

    maintenance._periodic_supervisor_maintenance([clock[0]], marker)  # both cadences due
    assert entered.wait(2)
    try:
        for thread in cancel_sweeps():
            thread.join(3)
        assert calls.count("cancel") == calls.count("delivery") == calls.count("usage") == 1
        assert calls.index("heal") < calls.index("mailboxes"), "heal first, then settle"
        assert not cancel_lock.locked(), "the cancel sweep finished while the walk is still held"
        clock[0] = 1025.0
        maintenance._periodic_supervisor_maintenance([clock[0]], marker)
        for thread in cancel_sweeps():
            thread.join(3)
        assert [t.name for t in threads if t.name != "cold-custody"] == [*group, "reconcile-maintenance", *group]
        assert calls.count("cancel") == 2 and calls.count("mailboxes") == 1, "cancel cadence held; no duplicate walk"
        assert marker[0] == 0.0 and reconcile_lock.locked(), "stamped only when the walk ENDS"
    finally:
        release.set()
        for thread in threads:
            thread.join(3)
    assert done.wait(2) and all(not thread.is_alive() for thread in threads)
    assert marker[0] == 1025.0 and not reconcile_lock.locked() and not cancel_lock.locked()
    clock[0] = 1050.0
    maintenance._periodic_supervisor_maintenance([clock[0]], marker)  # 25 s after the END
    for thread in threads:
        thread.join(3)
    assert calls.count("cancel") == 3 and calls.count("mailboxes") == 1, "the walk waits its 300 s, the cancel sweep does not"


def test_thread_start_failure_releases_maintenance_latch(roots, monkeypatch):
    lock = threading.Lock()
    monkeypatch.setattr(maintenance, "_CANCEL_INTENT_SWEEP_LOCK", lock)
    monkeypatch.setattr(maintenance, "_LAST_CANCEL_INTENT_SWEEP", [0.0])
    monkeypatch.setattr(maintenance, "time", SimpleNamespace(time=lambda: 100.0))
    monkeypatch.setattr(maintenance, "threading", SimpleNamespace(Thread=lambda **k: (_ for _ in ()).throw(RuntimeError("thread unavailable"))))
    # The child dispatcher starts its thread through ouroboros.maintenance, past the patch above: not this latch.
    monkeypatch.setattr(maintenance, "_tick_maintenance_child", lambda: None)
    maintenance._periodic_supervisor_maintenance([100.0], [100.0])
    assert lock.acquire(blocking=False)
    lock.release()


def test_real_supervisor_orders_custody_recovery_before_prune(roots, monkeypatch, tmp_path):
    import server
    from tests.test_server_shutdown import _supervisor_harness
    from supervisor import queue, workers

    _supervisor_harness(monkeypatch, tmp_path, ["stop"])
    order = []
    open_dialogue = server._open_dialogue
    monkeypatch.setattr(server, "_open_dialogue", lambda settings, **kw: order.append("dialogue") or open_dialogue(settings, **kw))
    monkeypatch.setattr(server, "_startup_worker_pids", lambda root: order.append("capture-pids") or {777: {"pid": 777}})
    monkeypatch.setattr(queue, "restore_pending_from_snapshot",
                        lambda **_kw: order.append("restore") or 0)
    monkeypatch.setattr(workers, "kill_workers", lambda **k: order.append("kill"))
    # The boot starts ONE ready worker (no count); an explicit count would not match.
    monkeypatch.setattr(workers, "spawn_workers", lambda *n: order.append(("spawn", *n) if n else "spawn"))
    monkeypatch.setattr(server, "_startup_custody_sweep", lambda: order.append("custody"))
    def recover(root, repo, **kw):
        assert kw["prior_worker_pids"] == {777: {"pid": 777}}
        order.append("recover")
        return {"unresolved": ["saved"], "protected": [], "errors": []}
    monkeypatch.setattr(server, "_run_startup_task_recovery", recover)
    monkeypatch.setattr(server, "_startup_prune_sweeps", lambda **kw: order.append(("prune", kw["preserve_task_sources"])))
    server._run_supervisor({})
    assert server._supervisor_error is None
    assert order == ["dialogue", "capture-pids", "restore", "kill", "spawn", "custody", "recover", ("prune", True)], \
        "the dialogue is attached before any repair; recovery precedes the prune"


@pytest.mark.parametrize("hold", ["none", "missing", "live", "same-task", "unknown-asker", "recovery-error",
                                 "question-repair-write", "unknown-set-reread", "question-source-eio"])
def test_repaired_read_gap_reaches_the_supervisors_real_script_sweep(roots, monkeypatch, caplog, hold):
    import errno
    import os
    from pathlib import Path
    import server
    from ouroboros import obligations, owner_quiz, startup_migrations, store
    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT
    from ouroboros.terminal_projection import SETTLEMENT_SETTLED, settle_terminal_projection
    from tests.test_server_shutdown import _supervisor_harness

    root, _repo = roots
    startup_migrations.prepare_startup_state(root)
    write_task_result(root, "repaired", "completed", chat_id=0, result="retained outside the live sets",
                      owner_quiz={"old-question": {"quiz_id": "old-question", "state": "expired_terminal",
                                                   "question": "Old question", "options": ["Yes", "No"]}})
    # This task really completed before the boot being tested. Let the normal owner settle
    # its card debt before probing whether the gap repair leaves the terminal bytes alone.
    assert settle_terminal_projection(root, "repaired") == SETTLEMENT_SETTLED
    obligations.add(root, "unknowns", "task:repaired", {"task_id": "repaired", "reason": "JSONDecodeError"})
    gap = {"task_id": "repaired", "quiz_id": "old-question", "reason": "publication_address_missing"}
    question_key = "question:repaired:old-question"
    obligations.record_gap(root, question_key, **gap)
    original_gap = obligations.members(root, "unknowns")[question_key]
    question = owner_quiz.quiz_states(root, "repaired")["old-question"]
    assert question["state"] == "expired_terminal" and "publication_chat_id" not in question
    if hold == "missing":
        obligations.add(root, "unknowns", "task:absent", {"task_id": "absent", "reason": "result_missing"})
    elif hold == "live":
        monkeypatch.setitem(POST_TASK_SYNTHESIS_INFLIGHT, (str(root.resolve()), "repaired"), SimpleNamespace(closed=False))
    elif hold == "same-task":
        obligations.record_gap(root, "other:repaired", task_id="repaired", reason="another unresolved cause")
    elif hold == "unknown-asker":
        obligations.record_gap(root, "question:unknown:old-question", **{**gap, "task_id": "unknown"})
    elif hold == "recovery-error":
        def failed_synthesis(*_args, **_kwargs):
            raise OSError("synthetic recovery refusal")

        monkeypatch.setattr("ouroboros.agent_task_pipeline.recover_pending_root_post_task_synthesis", failed_synthesis)
    elif hold == "question-source-eio":
        source = root / "memory" / "dialogue_meta.json"
        source.parent.mkdir(exist_ok=True)
        source.write_text('{"last_consolidated_offset":10}', encoding="utf-8")
        opened = Path.open

        def refuse_cursor(path, *args, **kwargs):
            if path == source:
                raise OSError(errno.EIO, "synthetic cursor read failure", str(path))
            return opened(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", refuse_cursor)
    elif hold in {"question-repair-write", "unknown-set-reread"}:
        from ouroboros import dialogue_store

        dialogue_store.append(root, "chat", {"direction": "out", "type": "quiz", "task_id": "repaired",
                              "chat_id": 0, "quiz": {"quiz_id": "old-question"}})
        members = obligations.members
        unread = True

        def fail_publication(*_a, **_kw):
            if hold == "unknown-set-reread":
                def unreadable(drive, name):
                    nonlocal unread
                    if unread and drive == root and name == "unknowns":
                        unread = False
                        raise store.StoreBusy("synthetic set read refusal after repair")
                    return members(drive, name)

                monkeypatch.setattr(obligations, "members", unreadable)
            raise store.StoreBusy("synthetic question write refusal")

        monkeypatch.setattr(owner_quiz, "record_publication", fail_publication)
    directory = root / "tmp_scripts"
    directory.mkdir()
    old, young, foreign = [directory / name for name in
                           (f"script_{'1' * 32}.py", f"script_{'a' * 32}.mjs", "script_notes.txt")]
    for file in (old, young, foreign):
        file.write_text("synthetic inert file", encoding="utf-8")
    for file in (old, foreign):
        os.utime(file, (1, 1))

    _supervisor_harness(monkeypatch, root, ["stop"])
    monkeypatch.setattr(server, "_startup_worker_pids", lambda *_: {})
    prune_reports = []

    def observe_prune(**kwargs):
        prune_reports.append(kwargs["recovery_report"])
        maintenance._startup_prune_sweeps(**kwargs)

    monkeypatch.setattr(server, "_startup_prune_sweeps", observe_prune)
    with store.open_store(root, write=False) as txn:
        saved = txn.body_text("repaired")
    server._run_supervisor({})
    assert server._supervisor_error is None
    assert old.exists() is (hold not in {"none", "question-repair-write", "question-source-eio"})
    assert young.exists() and foreign.exists()
    gaps = obligations.members(root, "unknowns")
    assert "task:repaired" not in gaps
    if hold == "question-source-eio":
        assert gaps[question_key]["reason"] == "publication_history_unavailable"
        assert gaps[question_key]["history_gaps"] == [{"kind": "generation_unreadable", "error": "OSError"}]
    else:
        assert gaps[question_key] == original_gap
    assert owner_quiz.quiz_states(root, "repaired")["old-question"] == question
    [report] = prune_reports
    if hold == "unknown-set-reread":
        assert "*" in report["unresolved"] and "unknown_obligations_unavailable" in report["errors"]
    else:
        assert "repaired" in report["unresolved"]  # diagnostics still see a retained name
    if hold in {"question-repair-write", "question-source-eio"}:
        assert not (report["errors"] or report["script_blockers"] or "*" in report["unresolved"])
    if hold == "question-repair-write":
        assert "Startup recheck_question_gaps deferred" in caplog.text
    with store.open_store(root, write=False) as txn:
        assert txn.body_text("repaired") == saved
        assert txn.meta("startup_recovery")["gaps"] is (hold in {"recovery-error", "unknown-set-reread"})


@pytest.mark.parametrize(("case", "first_boot_busy", "protected_first"), [
    pytest.param("watchdog", False, False, id="watchdog"),
    pytest.param("natural", False, False, id="natural"),
    pytest.param("natural", True, False, id="first-eligible-boot-busy"),
    pytest.param("natural", False, True, id="independent-protected-work"),
])
def test_imported_retry_latches_release_the_real_script_sweep(roots, monkeypatch, case, first_boot_busy, protected_first):
    import os
    import time

    import server
    from ouroboros import cancel_intents as ci, obligations, startup_migrations, store, store_switch
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_custody import RunCustody
    from ouroboros.gateway import tasks
    from ouroboros.startup_task_files import startup_tree_exclusions
    from ouroboros.task_status import effective_task_result
    from ouroboros.terminal_projection import SETTLEMENT_SETTLED, settle_terminal_projection
    from supervisor import queue, task_lifecycle, terminal_delivery, workers
    from supervisor.task_ownership import observe_cancel_retry
    from supervisor.queue_snapshot import _fence_snapshot_running_rows
    from supervisor.task_admission import _working_attempt_refusal
    from tests._cancel_intents_shared import _CaptureQueue
    from tests.test_server_shutdown import _supervisor_harness

    root, repo = roots
    original, leaf = attempts = ("a-original", "b-retry")
    source = root / "task_results"
    source.mkdir()
    for tid in attempts:
        # The pre-7.0 shape, with neither a schema stamp nor a cancel-intents file.
        document = {"task_id": tid, "status": "cancel_requested", "chat_id": 77,
                    "root_task_id": original, "delegation_role": "root", "result": "Old cancellation request"}
        if tid == leaf:
            document.update(original_task_id=original, timeout_retry_from=original, supersedes_task_id=original)
        else:
            document.update(superseded_by=leaf, retry_task_id=leaf)
        (source / f"{tid}.json").write_text(json.dumps(document), encoding="utf-8")

    assert startup_migrations.prepare_startup_state(root, repo_dir=repo)["results"] == len(attempts)
    assert not (queue.PENDING or queue.RUNNING or workers.WORKERS)
    intent = ci.active_intent(root, leaf, strict=True)
    assert set(ci.active_intents(root)) == {leaf} and intent["scope"] == ci.SCOPE_SINGLE
    gap, legacy = f"cancel-latch:{original}", f"task:{original}"
    assert gap in obligations.members(root, "unknowns")
    obligations.record_gap(root, legacy, task_id=original, reason="cancel_latch_migration_failed")
    assert all(ci.cancel_pending(root, tid, strict=True) for tid in attempts)
    assert set(attempts) <= startup_tree_exclusions(root)[0]
    entry = RunCustody(run_id="run-original", task_id=original, settled=True, terminal_state="succeeded")
    assert still_continuable(root, entry, set())

    bus = _CaptureQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: bus)

    def saved(tid):
        with store.open_store(root, write=False) as txn:
            return txn.body_text(tid)

    if case == "natural":
        write_task_result(root, leaf, "completed", result="  already completed\n")
        assert settle_terminal_projection(root, leaf) == SETTLEMENT_SETTLED
        before = saved(leaf)
    outcome = task_lifecycle.sweep_cancel_intents(now=time.time() + 60)
    assert outcome == {leaf: task_lifecycle.CANCEL_ALREADY_SETTLED if case == "natural"
                       else task_lifecycle.CANCEL_CANCELLED}
    assert ci.active_intents(root, include_close=True, strict=True) == {}
    receipts = terminal_delivery.pending_deliveries(root, strict=True)
    if case == "natural":
        assert saved(leaf) == before
        assert load_task_result(root, leaf, strict=True)["result"] == "  already completed\n"
        # The existing physical Stop may account for normal final delivery. A predecessor may not owe another.
        for receipt in receipts:
            assert receipt["task_id"] == leaf and receipt["delivery_id"].startswith(f"final:{leaf}:")
            assert terminal_delivery.register_delivery(root, receipt["delivery_id"])
    else:
        receipt, = receipts
        assert receipt["delivery_id"] == f"cancel:{leaf}:{intent['request_id']}"
        assert terminal_delivery.register_delivery(root, receipt["delivery_id"])
        # The watchdog commits the cancellation and transport independently of the Main projection.
        ended = json.loads(saved(leaf))
        assert settle_terminal_projection(root, leaf) == SETTLEMENT_SETTLED
        projected = json.loads(saved(leaf))
        assert {key: projected[key] for key in ("status", "result", "cancel_receipt")} == {
            key: ended[key] for key in ("status", "result", "cancel_receipt")}

    registry = terminal_delivery._registry_path(root)
    receipt_bytes = registry.read_bytes() if registry.exists() else None

    captured = {tid: saved(tid) for tid in attempts}
    directory = root / "tmp_scripts"
    directory.mkdir()
    first_script = directory / f"script_{1:032x}.py"
    opened = store.open_store
    barrier_hits = []

    def busy(drive, **kwargs):
        if drive == root and kwargs.get("write") and kwargs.get("barrier") and kwargs.get("wait_sec") == 0:
            barrier_hits.append(drive)
            raise store.StoreBusy("transient contention in the old boot latch barrier")
        return opened(drive, **kwargs)

    for i in (1, 2, 3):
        script = directory / f"script_{i:032x}.py"
        script.write_bytes(b"inert")
        os.utime(script, (1, 1))
        contended = first_boot_busy and i == 1
        protected = protected_first and i == 1
        if protected:
            write_task_result(root, "independent-work", "scheduled")
        with monkeypatch.context() as contention:
            if contended:
                contention.setattr(store, "open_store", busy)
            report = startup_migrations.prepare_startup_state(root, repo_dir=repo)
        assert report["status"] == "unchanged"
        prune_reports = []

        def prune(**kwargs):
            prune_reports.append(kwargs["recovery_report"])
            maintenance._startup_prune_sweeps(**kwargs)

        with monkeypatch.context() as boot:
            _supervisor_harness(boot, root, ["stop"])
            boot.setattr(store_switch, "require_published", lambda *_a: {"status": "published", "report": report})
            boot.setattr(server, "_startup_worker_pids", lambda *_a: {})
            boot.setattr(server, "_startup_prune_sweeps", prune)
            if protected:
                pending = [{"id": "independent-work", "type": "task"}]
                boot.setattr(queue, "PENDING", pending)
                boot.setattr(workers, "PENDING", pending)
            server._run_supervisor({})
            assert server._supervisor_error is None

        [recovery] = prune_reports
        assert not (queue.PENDING or queue.RUNNING)
        if contended:
            assert barrier_hits == [root]  # the first eligible migration reached the real write-entry seam
            assert not recovery["errors"] and set(recovery["script_blockers"]) == {original}
            assert first_script.read_bytes() == b"inert"
            assert {gap, legacy} <= obligations.members(root, "unknowns").keys()
            assert ci.active_intents(root, include_close=True, strict=True) == {}
            assert {tid: saved(tid) for tid in attempts} == captured
            continue
        if protected:
            assert recovery["protected"] == ["independent-work"]
            assert not (recovery["script_blockers"] or recovery["errors"])
            assert not ({gap, legacy} & obligations.members(root, "unknowns").keys())
            assert script.read_bytes() == b"inert"
            write_task_result(root, "independent-work", "completed", result="saved")
            continue  # the unprotected boot must remove this very script, not only one created later
        assert not script.exists(), f"LEGACY_RETRY_LATCH_BLOCKED_SCRIPT_SWEEP script_blockers={recovery.get('script_blockers')}"
        assert not first_script.exists()  # the next boot also sweeps what the first boot had to keep
        assert not ({gap, legacy} & obligations.members(root, "unknowns").keys())
        assert original not in obligations.members(root, "nonterminal")
        assert startup_tree_exclusions(root) == (set(), "")

    assert all(not ci.cancel_pending(root, tid, strict=strict) for tid in attempts for strict in (True, False))
    assert all(not queue.task_subtree_is_live(tid) for tid in attempts)
    assert all(ci.immediate_stop(root, tid) is None for tid in attempts)
    # Real consumers must see the ended retry without re-admitting either physical attempt.
    observed = observe_cancel_retry(queue, original)
    assert observed is not None and observed[1:] == (leaf, json.loads(captured[leaf])["status"])
    assert not queue.task_has_live_ownership(original)
    if case == "natural":
        assert not still_continuable(root, entry, set())
        assert still_continuable(root, entry, {leaf})  # a supplied census owner still holds
    assert tasks._record_stop(original, cascade=False, stop_action_id="late-stop") is None
    assert tasks._record_stop(original, cascade=True, stop_action_id="late-tree-stop") is None
    assert not task_lifecycle.sweep_cancel_intents(now=time.time() + 60)
    assert not terminal_delivery.pending_deliveries(root, strict=True)
    assert all(terminal_delivery.already_delivered(root, item["delivery_id"]) for item in receipts)
    assert (registry.read_bytes() if registry.exists() else None) == receipt_bytes
    assert saved(leaf) == captured[leaf]
    assert json.loads(saved(original)) == {**json.loads(captured[original]), "status": "interrupted",
                                           "status_reconciled_from": "cancel_requested"}
    row = load_task_result(root, original, strict=True)
    history = effective_task_result(root, row, materialize_artifacts=False)
    assert history["task_id"] == leaf
    assert [(item["task_id"], item["status"]) for item in history["retry_lineage"]] == [(original, "interrupted")]
    assert _working_attempt_refusal({"id": original, "_attempt": 2}, row,
                                    {"retained_work_dispatch_protocol": 1}) == "task_terminal"
    # A stale running snapshot has no right to arm a new stop for the replaced attempt.
    assert _fence_snapshot_running_rows([{"id": original}], restored_ids=set()) == []
    assert ci.active_intents(root, include_close=True, strict=True) == {}


def test_orphan_reconcile_keeps_ordinary_interrupted_retry_eligible(roots):
    from ouroboros import obligations, owner_quiz, store
    from ouroboros.startup_task_files import startup_tree_exclusions
    from ouroboros.task_status import effective_task_result, reconcile_orphaned_running_tasks
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, _ = roots
    predecessor, retry, quiz = "ordinary-original", "ordinary-retry", "old-question"
    _write_root_retry_pair(root, predecessor, retry, new_status="completed")
    write_task_result(root, retry, "completed", result="  retry answer\n")
    owner_quiz.record_asked(root, predecessor, quiz_id=quiz, question="Continue?",
                            options=["Yes", "No"], wait_for_answer=True)
    row = write_task_result(root, predecessor, "interrupted", owner_wait={"state": "waiting", "quiz_id": quiz})
    assert effective_task_result(root, row, materialize_artifacts=False)["task_id"] == retry
    assert predecessor in obligations.members(root, "nonterminal")
    assert startup_tree_exclusions(root) == ({predecessor, retry}, "")
    assert owner_quiz.quiz_states(root, predecessor)[quiz]["state"] == "open"
    with store.open_store(root, write=False) as txn:
        retry_before = txn.body_text(retry)

    expired = []
    assert reconcile_orphaned_running_tasks(root, expired_quizzes=expired) == 1
    stored = load_task_result(root, predecessor, strict=True)
    assert (stored["task_id"], stored["status"], stored["result"]) == (predecessor, "completed", "  retry answer\n")
    assert expired == [(predecessor, quiz)]
    assert owner_quiz.quiz_states(root, predecessor)[quiz]["state"] == "expired_terminal"
    assert stored["owner_wait"]["state"] == "expired_terminal"
    assert startup_tree_exclusions(root) == (set(), "")
    with store.open_store(root, write=False) as txn:
        assert txn.body_text(retry) == retry_before


@pytest.mark.parametrize("source_debt", ["none", "handoff", "child"])
def test_discharged_retry_drive_membership_survives_patch_and_legacy_reimport(tmp_path, source_debt):
    from ouroboros import cancel_intents as ci, obligations, store, store_import, task_store
    from ouroboros.startup_task_files import startup_tree_exclusions
    from tests._cancel_intents_shared import _write_root_retry_pair

    tid, leaf = "original", "replacement"
    _write_root_retry_pair(tmp_path, tid, leaf)
    assert tid in obligations.members(tmp_path, "nonterminal")
    assert startup_tree_exclusions(tmp_path) == ({tid, leaf}, "")  # the ordinary scheduled retry still needs its source
    write_task_result(tmp_path, tid, "cancel_requested")
    write_task_result(tmp_path, leaf, "completed", result="replacement answer")
    if source_debt == "handoff":
        obligations.drive_started(tmp_path, {"id": tid, "_phase_generation": "owner-1", "drive_root": str(tmp_path)})
    elif source_debt == "child":
        child = tmp_path / "task_drives" / tid
        child.mkdir(parents=True)
        write_task_result(child, tid, "running", result="not yet adopted")
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.row(tid, "pending_drive") == 1  # the transition from an ordinary interrupted attempt was sticky
        debt = txn.get_row("pending_drives", tid)
    assert startup_tree_exclusions(tmp_path) == ({tid, leaf}, "")

    def check():
        assert tid not in obligations.members(tmp_path, "nonterminal")
        assert startup_tree_exclusions(tmp_path) == (set() if source_debt == "none" else {tid, leaf}, "")
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.row(tid, "pending_drive") == int(source_debt == "child")
            assert txn.get_row("pending_drives", tid) == debt

    assert ci.migrate_legacy_cancel_latches(tmp_path) == []
    assert not ci.cancel_pending(tmp_path, tid, strict=True)
    check()
    patched = task_store.patch_document(tmp_path, tid, lambda row: {**row, "result": "patched history"})
    check()
    legacy = tmp_path / "task_results" / f"{tid}.json"
    legacy.parent.mkdir(exist_ok=True)
    legacy.write_text(json.dumps({**patched, "result": "reimported history"}), encoding="utf-8")
    assert store_import.run_legacy_reconcile(tmp_path)["state"] == "done"
    assert load_task_result(tmp_path, tid, strict=True)["result"] == "reimported history"
    check()


@pytest.mark.parametrize("race", ["other-pass-committed", "new-legacy-claim", "write-failed"])
def test_latch_failure_debt_is_bound_to_the_current_result_and_both_claim_keys(tmp_path, monkeypatch, race):
    from ouroboros import cancel_intents as ci, obligations, store
    from tests._cancel_intents_shared import _write_root_retry_pair

    tid, leaf = "original", "replacement"
    _write_root_retry_pair(tmp_path, tid, leaf, new_status="completed")
    write_task_result(tmp_path, tid, "cancel_requested")
    legacy_key = f"task:{tid}"
    canonical_key = f"cancel-latch:{tid}"
    facts = {"task_id": tid, "reason": "cancel_latch_migration_failed"}
    if race != "write-failed":
        obligations.record_gap(tmp_path, legacy_key, **facts)
    real_discharge = ci._discharge_retry_latch
    advanced = []

    def interleave(root, task_id, stamp, claims):
        assert task_id == tid and canonical_key not in claims
        if race == "other-pass-committed":
            real_discharge(root, task_id, stamp, claims)
            assert not ci.cancel_pending(root, tid, strict=True)
            return real_discharge(root, task_id, stamp, claims)  # this pass now has an obsolete witness
        if race == "new-legacy-claim":
            obligations.record_gap(root, legacy_key, **facts)
            advanced.append(obligations.members(root, "unknowns")[legacy_key])
            assert advanced[0] != claims[legacy_key]
        raise store.StoreBusy("synthetic discharge write failure")

    monkeypatch.setattr(ci, "_discharge_retry_latch", interleave)
    assert ci.migrate_legacy_cancel_latches(tmp_path) == []
    gaps = obligations.members(tmp_path, "unknowns")
    if race == "write-failed":
        assert ci.cancel_pending(tmp_path, tid, strict=True)
        assert set(gaps) == {canonical_key} and gaps[canonical_key]["reason"] == facts["reason"]
    elif race == "new-legacy-claim":
        assert ci.cancel_pending(tmp_path, tid, strict=True)
        assert gaps == {legacy_key: advanced[0]}
    else:
        assert gaps == {} and not ci.cancel_pending(tmp_path, tid, strict=True)


@pytest.mark.parametrize("fault", ["changed-link", "unreadable-leaf", "live-retry", "busy", "commit-busy", "new-claim",
                                   "old-single", "close", "wrap-up", "corrupt-projection"])
def test_retry_latch_recovery_does_not_discharge_an_unproved_or_independent_hold(tmp_path, monkeypatch, fault):
    from ouroboros import cancel_intents as ci, obligations, startup_migrations, store, task_store
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, leaf = "a-original", "b-retry"
    key = f"cancel-latch:{root}"
    _write_root_retry_pair(tmp_path, root, leaf, new_status="running" if fault == "live-retry" else "completed")
    write_task_result(tmp_path, root, "cancel_requested")
    facts = {"task_id": root, "reason": "cancel_latch_migration_failed"}
    obligations.record_gap(tmp_path, key, **facts)
    obligations.record_gap(tmp_path, "another-owner:" + root, task_id=root, reason="unrelated claim")
    original_gap = obligations.members(tmp_path, "unknowns")[key]
    with store.open_store(tmp_path, write=False) as txn:
        selected = ci.cancel_latch_candidates(txn)

    if fault == "old-single":
        ci.request_cancel(tmp_path, leaf, source="http_single", allow_settled_target=True)
    elif fault == "wrap-up":
        ci.request_cancel(tmp_path, leaf, source="agent_tool", requested_stop_policy=ci.STOP_POLICY_FINALIZE,
                          allow_settled_target=True)
    elif fault == "close":
        ci.request_cancel(tmp_path, leaf, source=ci.PARKED_CLOSE_SOURCE,
                          parked_close={"token": "exact-park", "group_request": "group"}, allow_settled_target=True)
    authority = ci.active_intents(tmp_path, include_close=True, strict=True)
    if fault == "changed-link":
        # New data after collecting candidates, before the under-lock authority check.
        task_store.patch_document(tmp_path, leaf, lambda row: {**row, "supersedes_task_id": "another-work"})
    elif fault == "new-claim":
        obligations.record_gap(tmp_path, key, **facts)
        replacement = obligations.members(tmp_path, "unknowns")[key]
        assert replacement != original_gap
    leaf_before = load_task_result(tmp_path, leaf, strict=True)

    with monkeypatch.context() as change:
        if fault == "unreadable-leaf":
            unreadable_result(change, leaf, root=tmp_path)
        elif fault == "busy":
            opened = store.open_store

            def busy(drive, **kwargs):
                if drive == tmp_path and kwargs.get("wait_sec") == 0:
                    raise store.StoreBusy("synthetic contention opening the latch proof")
                return opened(drive, **kwargs)

            change.setattr(store, "open_store", busy)
        elif fault == "commit-busy":
            commit = store.commit

            def fail_latch_commit(conn):
                status = conn.execute("SELECT status FROM tasks WHERE task_id=?", (root,)).fetchone()
                if status is not None and status[0] == "interrupted":
                    raise store.StoreBusy("synthetic rollback-journal commit contention")
                return commit(conn)

            change.setattr(store, "commit", fail_latch_commit)
        elif fault == "corrupt-projection":
            projection = tmp_path / "state" / "cancel_intents.json"
            projection.parent.mkdir(exist_ok=True)
            projection.write_text('{"intents":{"park-close:other":{}}}', encoding="utf-8")
        assert ci.migrate_legacy_cancel_latches(tmp_path, candidates=selected) == []
        if fault == "corrupt-projection":
            with pytest.raises(ci.CancelIntentProjectionCorrupt):
                ci.cancel_pending(tmp_path, root, strict=True)
            assert projection.read_text(encoding="utf-8") == '{"intents":{"park-close:other":{}}}'
            projection.unlink()
        else:
            assert ci.cancel_pending(tmp_path, root, strict=True)

    remaining = obligations.members(tmp_path, "unknowns")
    assert key in remaining and "another-owner:" + root in remaining
    assert ci.active_intents(tmp_path, include_close=True, strict=True) == authority
    assert load_task_result(tmp_path, leaf, strict=True) == leaf_before
    if fault == "new-claim":
        assert remaining[key] == replacement
        startup_migrations.prepare_startup_state(tmp_path)
        assert set(obligations.members(tmp_path, "unknowns")) == {"another-owner:" + root}


def test_boot_keeps_unproved_retry_history_beyond_the_legacy_pair(tmp_path):
    from ouroboros import cancel_intents as ci, obligations, startup_migrations
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_custody import RunCustody
    from ouroboros.startup_task_files import startup_tree_exclusions
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, middle, leaf = "a-original", "b-retry", "c-retry"
    startup_migrations.prepare_startup_state(tmp_path)
    _write_root_retry_pair(tmp_path, root, middle, new_status="cancel_requested")
    write_task_result(tmp_path, root, "cancel_requested")
    write_task_result(tmp_path, middle, "cancel_requested", retry_task_id=leaf, superseded_by=leaf)
    write_task_result(tmp_path, leaf, "completed", result="keep this result", root_task_id=root,
                      delegation_role="root", supersedes_task_id=middle, original_task_id=middle, timeout_retry_from=middle)
    ids = (root, middle, leaf)
    before = {tid: load_task_result(tmp_path, tid, strict=True) for tid in ids}
    entry = RunCustody(run_id="run-original", task_id=root, settled=True, terminal_state="succeeded")
    for _ in range(2):
        startup_migrations.prepare_startup_state(tmp_path)
        assert {tid: load_task_result(tmp_path, tid, strict=True) for tid in ids} == before
        assert ci.active_intents(tmp_path, include_close=True, strict=True) == {}
        assert {f"cancel-latch:{tid}" for tid in (root, middle)} <= obligations.members(tmp_path, "unknowns").keys()
        assert {root, middle} <= startup_tree_exclusions(tmp_path)[0]
        assert still_continuable(tmp_path, entry, set())


def test_registration_census_rejects_overlong_retry_by_bound(tmp_path, monkeypatch, caplog):
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_custody import RunCustody
    from supervisor import queue
    from tests._cancel_intents_shared import _write_root_retry_pair

    root, middle, leaf = "a-original", "b-retry", "c-retry"
    _write_root_retry_pair(tmp_path, root, middle, new_status="interrupted")
    write_task_result(tmp_path, root, "interrupted", status_reconciled_from="cancel_requested")
    write_task_result(tmp_path, middle, "interrupted", retry_task_id=leaf, superseded_by=leaf)
    write_task_result(tmp_path, leaf, "completed", root_task_id=root, delegation_role="root",
                      supersedes_task_id=middle, original_task_id=middle, timeout_retry_from=middle)
    # Damage stands for an unsupported stored history, not a second permitted retry.
    monkeypatch.setattr(queue, "owns_live_queue", lambda _drive: False)
    entry = RunCustody(run_id="run-original", task_id=root, settled=True, terminal_state="succeeded")
    with caplog.at_level("DEBUG", logger="ouroboros.delegate_continuation"):
        assert still_continuable(tmp_path, entry, set())
    assert "exceeds retry authority" in caplog.text


@pytest.mark.parametrize("fault", ["second-read-busy", "changed-signature", "bind-busy", "hold-write-busy"])
def test_first_question_hold_survives_failed_classification_until_ordinary_restart(roots, monkeypatch, fault):
    import os
    import server
    from ouroboros import dialogue_store as ds, obligations, owner_quiz, startup_migrations as migrations, store
    from ouroboros import store_switch, task_results, task_store
    from tests.test_server_shutdown import _supervisor_harness

    root, repo = roots
    tid, qid = "older", "first-ask"
    write_task_result(root, tid, "completed", result="kept", chat_id=1,
                      owner_quiz={qid: {"quiz_id": qid, "state": "expired_terminal", "options": ["Yes", "No"]}})
    key = f"question-document:{tid}"
    assert not obligations.members(root, "unknowns")
    if fault == "bind-busy":
        ds.append(root, "chat", {"direction": "out", "type": "quiz", "task_id": tid, "chat_id": 1,
                                 "quiz": {"quiz_id": qid}})
    script = root / "tmp_scripts" / f"script_{'1' * 32}.py"
    script.parent.mkdir()
    script.write_bytes(b"inert")
    os.utime(script, (1, 1))
    read = task_results.load_task_result
    writes = obligations.put_gap
    seen = []

    def busy(*_a, **_kw):
        raise store.StoreBusy("synthetic question recovery contention")

    def confirming_read(base, task_id, **kwargs):
        if base == root and task_id == tid and kwargs.get("signed"):
            seen.append(task_id)
            if len(seen) == 2:
                if fault == "changed-signature":
                    # Keep the exact same block but invalidate the first task snapshot.
                    task_store.patch_document(root, tid, lambda row: {**row, "result": "new revision"})
                else:
                    busy()
        return read(base, task_id, **kwargs)

    def deny_first_hold(txn, identity, facts):
        return busy() if identity == key else writes(txn, identity, facts)

    with monkeypatch.context() as stall:
        if fault == "bind-busy":
            stall.setattr(owner_quiz, "record_publication", busy)
        else:
            stall.setattr(task_results, "load_task_result", confirming_read)
        if fault == "hold-write-busy":
            stall.setattr(obligations, "put_gap", deny_first_hold)
        first_boot = migrations.prepare_startup_state(root, repo_dir=repo)
    assert fault == "bind-busy" or len(seen) >= 2
    unknowns = obligations.members(root, "unknowns")
    if fault == "hold-write-busy":
        assert first_boot["question_publications"]["error"] == "StoreBusy" and not unknowns
        assert not migrations.watermarks(root).get("question_publications_generation")
    else:
        assert first_boot["question_publications"] == {"bound": 0, "unknown": 1}
        assert set(unknowns) == {key} and unknowns[key]["claim"]

    def supervise(bootstrap, *, index_available=True):
        with monkeypatch.context() as boot:
            _supervisor_harness(boot, root, ["stop"])
            boot.setattr(store_switch, "require_published", lambda *_a: {"status": "published", "report": bootstrap})
            boot.setattr(server, "_startup_worker_pids", lambda *_a: {})
            boot.setattr(server, "_startup_prune_sweeps", maintenance._startup_prune_sweeps)
            if not index_available:  # the same boot cannot yet improve the producer's incomplete proof
                probe = ds.range_coverage
                boot.setattr(ds, "range_coverage", lambda *a, **kw: {**probe(*a, **kw), "imported": False})
            server._run_supervisor({})
            assert server._supervisor_error is None

    supervise(first_boot, index_available=False)
    assert script.read_bytes() == b"inert"
    with store.open_store(root, write=False) as txn:
        assert txn.meta("startup_recovery")["gaps"] is (fault == "hold-write-busy")
    supervise(migrations.prepare_startup_state(root, repo_dir=repo))
    assert not script.exists() and key not in obligations.members(root, "unknowns")
    if fault == "bind-busy":
        assert owner_quiz.quiz_states(root, tid)[qid]["publication_chat_id"] == 1
    else:
        unknown = obligations.members(root, "unknowns")[f"question:{tid}:{qid}"]
        assert unknown["reason"] == "publication_address_missing"


@pytest.mark.parametrize("fault", ["meta-eio", "malformed-blocks", "foreign-claim"])
def test_recovered_question_map_hands_off_despite_unreadable_negative_history(roots, monkeypatch, fault):
    import errno
    import os
    from pathlib import Path

    import server
    from ouroboros import dialogue_store, maintenance_jobs, obligations, owner_quiz, startup_migrations as migrations
    from ouroboros.memory import Memory
    from ouroboros.store_import import run_legacy_reconcile
    from ouroboros.terminal_projection import SETTLEMENT_SETTLED, settle_terminal_projection
    from tests.test_server_shutdown import _supervisor_harness

    root, repo = roots
    tid, qid = "recovered", "closing"
    coarse, key = f"question-document:{tid}", f"question:{tid}:{qid}"
    migrations.prepare_startup_state(root, repo_dir=repo)
    write_task_result(root, tid, "completed", chat_id=0, result="kept", owner_quiz={
        q: {"quiz_id": q, "state": "expired_terminal", "options": ["Yes", "No"]} for q in (qid, "shown")})
    assert settle_terminal_projection(root, tid) == SETTLEMENT_SETTLED
    assert owner_quiz.record_closed(root, tid, quiz_id=qid, reason="Withdrawn", actor_task_id=tid)["ok"]
    owner_quiz.record_quiz_delivery_failure(root, tid, qid, "publication_address_unknown")
    owed = owner_quiz.quiz_states(root, tid)[qid]
    unreadable = unreadable_result(monkeypatch, tid, root=root)
    migrations.migrate_question_publications(root, legacy=True)
    migrations.prepare_startup_state(root, repo_dir=repo)
    assert run_legacy_reconcile(root)["state"] == "done"
    exhausted = {"attempts": 2, "state": "rebuild_required"}
    assert migrations.watermarks(root)["question_publication_retry"] == exhausted
    held = obligations.members(root, "unknowns")
    assert set(held) == {coarse}
    unreadable["on"] = False

    dialogue_store.append(root, "chat", {"direction": "out", "type": "quiz", "task_id": tid,
                         "chat_id": 1, "quiz": {"quiz_id": "shown"}})
    memory = root / "memory"
    memory.mkdir(exist_ok=True)
    if fault == "meta-eio":
        source, error, opened = memory / "dialogue_meta.json", "OSError", Path.open
        source.write_text('{"last_consolidated_offset":10}', encoding="utf-8")

        def refuse_cursor(path, *args, **kwargs):
            if path == source:
                raise OSError(errno.EIO, "synthetic cursor read failure", str(path))
            return opened(path, *args, **kwargs)

        monkeypatch.setattr(Path, "open", refuse_cursor)
    else:
        error = "JSONDecodeError"
        (memory / "dialogue_blocks.json").write_text("[malformed", encoding="utf-8")
    blocked = fault == "foreign-claim"
    if blocked:
        obligations.record_gap(root, key, task_id=tid, quiz_id=qid, reason="another owner")
        held = obligations.members(root, "unknowns")

    directory = root / "tmp_scripts"
    directory.mkdir()
    foreign = directory / "script_notes.txt"
    foreign.write_bytes(b"not ours")
    os.utime(foreign, (1, 1))
    monkeypatch.setattr(Memory, "read_chat_generations", lambda *_a, **_k: pytest.fail("full history on ordinary boot"))
    for attempt in (1, 2):
        orphan = directory / f"script_{attempt:032x}.py"
        orphan.write_bytes(b"synthetic orphan")
        os.utime(orphan, (1, 1))
        migrations.prepare_startup_state(root, repo_dir=repo)
        with monkeypatch.context() as boot:
            _supervisor_harness(boot, root, ["stop"])
            boot.setattr(server, "_startup_worker_pids", lambda *_: {})
            boot.setattr(server, "_startup_prune_sweeps", maintenance._startup_prune_sweeps)
            server._run_supervisor({})
            assert server._supervisor_error is None
        assert orphan.exists() is blocked and foreign.read_bytes() == b"not ours"
        quizzes = owner_quiz.quiz_states(root, tid)
        assert quizzes[qid] == owed and owed["delivery"]["state"] == "owed"
        assert (quizzes["shown"]["publication_chat_id"], quizzes["shown"]["publication_evidence"]) == (1, "history")
        assert tid in obligations.members(root, "owner_questions")
        gaps = obligations.members(root, "unknowns")
        if not blocked and attempt == 1:
            assert set(gaps) == {key} and gaps[key]["claim"]
            assert gaps[key]["reason"] == "publication_history_unavailable"
            assert gaps[key]["history_gaps"] == [{"kind": "generation_unreadable", "error": error}]
            held = gaps
        assert gaps == held  # the replacement or the foreign claim is unchanged at the next boot
        assert migrations.watermarks(root)["question_publication_retry"] == exhausted
        assert maintenance_jobs.job(root, "legacy_reconcile")["state"] == "done"


@pytest.mark.parametrize("legacy", [True, False], ids=["legacy-gap", "claimed-gap"])
def test_old_body_removal_discharges_only_admission_debt_before_cleanup(roots, monkeypatch, legacy):
    import errno
    import hashlib
    import os
    from pathlib import Path

    import server
    from ouroboros import maintenance_jobs, maintenance_retirement, obligations, store, store_import
    from supervisor import workspace_preparation as prep
    from tests.test_server_shutdown import _supervisor_harness
    from tests.test_store_import import add_set_member, reconcile_legacy, result, write_result

    root, _ = roots
    tid, token = "removed", "a" * 32
    path = write_result(root, result(tid, prep.STATUS_REQUESTED, **{
        prep.MARKER: {"token": token, "phase": prep.ADMITTING}}))
    facts = {"task_id": tid, "reason": prep.ADMISSION_UNCERTAIN, "phase": prep.ADMITTING, "preparation_token": token}
    key = f"{'task' if legacy else 'workspace-admission'}:{tid}"
    if legacy:
        add_set_member(root, "unknowns", key, facts)  # the pre-claim writer's actual shape
    store_import.ensure_current_store(root, with_children=False)
    if not legacy:
        obligations.record_gap(root, key, **facts)
    before = load_task_result(root, tid, strict=True, signed=True)
    scandir = os.scandir

    def unreadable_results(directory):
        if Path(directory) == path.parent:
            raise PermissionError(errno.EACCES, 'synthetic task-results listing failure', directory)
        return scandir(directory)

    with monkeypatch.context() as fault:
        fault.setattr(os, 'scandir', unreadable_results)
        with pytest.raises(store.StoreError, match='task results not readable'):
            store_import.run_legacy_reconcile(root)
    assert maintenance_jobs.job(root, 'legacy_reconcile')['state'] == 'failed'
    assert load_task_result(root, tid, strict=True, signed=True) == before
    assert set(obligations.members(root, 'unknowns')) == {key}
    assert not list((path.parent / 'quarantine').glob(f'{tid}.deleted-*.json'))
    path.unlink()  # the older body deleted its result, not the obligation set
    assert reconcile_legacy(root)["deleted"] == 1
    assert load_task_result(root, tid, strict=True, signed=True) == (None, None)
    assert set(obligations.members(root, "unknowns")) == {key}  # no second gap that can mask this test
    [backup] = (root / "task_results/quarantine").glob(f"{tid}.deleted-*.json")
    saved = backup.read_bytes()
    assert json.loads(saved)[prep.MARKER]["token"] == token

    script = root / "tmp_scripts" / f"script_{'1' * 32}.py"
    log = root / "services/unrelated/demo.log"
    tree = root / "task_trees/unrelated"
    tree.mkdir(parents=True)
    for file in (script, log):
        file.parent.mkdir(parents=True)
        file.write_bytes(b"synthetic old data")
    for old in (script, log, tree):
        os.utime(old, (1, 1))

    with monkeypatch.context() as boot:  # its service-retirement double must not reach the maintenance job
        _supervisor_harness(boot, root, ["stop"])
        boot.setattr(server, "_startup_worker_pids", lambda *_: {})
        boot.setattr(server, "_startup_prune_sweeps", maintenance._startup_prune_sweeps)
        server._run_supervisor({})
        assert server._supervisor_error is None
    background.run_job(root, maintenance_retirement.JOB)
    assert not tree.exists() and not log.exists()
    assert not script.exists() and obligations.members(root, "unknowns") == {}
    assert "holds" not in maintenance_jobs.job(root, maintenance_retirement.JOB)
    digest = hashlib.sha256(b"synthetic old data").hexdigest()
    assert (root / "observability/service_logs" / f"{digest}.log").read_bytes() == b"synthetic old data"
    assert backup.read_bytes() == saved  # the compatibility backup was never cleanup material


def test_supervisor_init_failure_keeps_boot_recovery_owner():
    import ast
    import inspect
    import server
    tree = ast.parse(inspect.getsource(server._run_supervisor))
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name)
             and node.func.id == "_run_startup_task_recovery"]
    assert len(calls) == 2
    assert any(any(isinstance(parent, ast.ExceptHandler) for parent in ast.walk(tree))
               for _ in calls)


def test_lifespan_does_not_race_recovery_against_provider_supervisor():
    import ast
    import inspect
    import textwrap
    import server

    tree = ast.parse(textwrap.dedent(inspect.getsource(server.lifespan)))
    gate = [node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and ast.unparse(node.value) == "has_startup_ready_provider(settings)"
            and any(isinstance(target, ast.Name) and target.id == "startup_provider_ready"
                    for target in node.targets)]
    assert len(gate) == 1
    branches = [node for node in ast.walk(tree) if isinstance(node, ast.If)
                and ast.unparse(node.test) == "not startup_provider_ready"]
    assert len(branches) == 2
    recovery = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name) and node.func.id == "_run_startup_task_recovery"]
    assert len(recovery) == 1 and sum(recovery[0] in list(ast.walk(branch)) for branch in branches) == 1
    assert "skip_live_data=pytest_default_real_data_dir" in ast.unparse(recovery[0])


def test_orphan_reconcile_closes_the_open_quiz_and_its_paired_wait(roots, monkeypatch):
    """The healer writes a terminal OFF the task-done seam, so it owes that seam's
    domain reconciliation itself: a task whose record says 'ended' while its card
    still shows an open question, and whose wait never releases, is the class."""
    from ouroboros import owner_quiz
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    root, _ = roots

    for tid in ("ghost-root", "ghost-child"):
        write_task_result(root, tid, "running", result="original")
        owner_quiz.record_asked(root, tid, quiz_id=f"{tid}-q", question="Which folder?",
                                options=["A", "B"], wait_for_answer=True)
        write_task_result(root, tid, "running", owner_wait={"state": "waiting", "quiz_id": f"{tid}-q"})
    monkeypatch.setattr(
        "ouroboros.task_status.effective_task_result",
        # The reconciler reuses the addressed row for its status-only decision.
        lambda _root, row, materialize_artifacts=True, _boot=False, reads=None: {"task_id": row["task_id"], "status": "failed", "result": "proven orphan"},
    )

    assert reconcile_orphaned_running_tasks(root) == 2

    for tid in ("ghost-root", "ghost-child"):
        stored = load_task_result(root, tid)
        assert stored["status"] == "failed"
        assert owner_quiz.quiz_states(root, tid)[f"{tid}-q"]["state"] == "expired_terminal"
        assert stored["owner_wait"]["state"] == "expired_terminal"

    # Idempotent against the task-done seam running the same legs afterwards.
    from supervisor.queue_transitions import reconcile_terminal_task_projections

    reconcile_terminal_task_projections(root, "ghost-root")
    assert owner_quiz.quiz_states(root, "ghost-root")["ghost-root-q"]["state"] == "expired_terminal"


SERVER_STOPPED_CANCEL = "Task cancelled: the server stopped while this task was still running."


def _interrupted_running_row(root, task_id, *, chat_id=1, age_sec=120.0, **fields):
    """A row the previous generation left RUNNING, written the way a boot finds it.

    The snapshot the shutdown left still names it (restore reads that list), the
    heartbeat is older than the healer's grace window, and a worker_boot row
    after it is the healer's positive death evidence.
    """
    import datetime as dt

    from ouroboros.utils import append_jsonl, utc_now_iso

    stamp = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(seconds=age_sec))
    write_task_result(root, task_id, "running", chat_id=chat_id,
                      ts=stamp.isoformat().replace("+00:00", "Z"), **fields)
    append_jsonl(root / "logs" / "events.jsonl",
                 {"ts": utc_now_iso(), "type": "worker_boot", "worker_id": 1})
    _snapshot_naming_running(root, task_id, chat_id=chat_id)


def _snapshot_naming_running(root, task_id, *, chat_id=1):
    """The snapshot a shutdown left behind, naming one row as still running."""
    from ouroboros.utils import utc_now_iso

    (root / "state").mkdir(parents=True, exist_ok=True)
    (root / "state" / "queue_snapshot.json").write_text(json.dumps({
        "ts": utc_now_iso(), "pending": [], "acceptance_fences": [], "budget_root_fences": [],
        "running": [{"id": task_id, "task": {"id": task_id, "chat_id": chat_id}}],
    }), encoding="utf-8")


def test_the_boot_healer_leaves_a_fenced_row_to_cancellation_custody(roots, monkeypatch):
    """The real boot order: restore mints the fence, the startup re-persist empties
    the snapshot, and startup recovery runs inside the watchdog's ten-second
    minimum age. Healing there would settle the row as infra_failed and the later
    sweep would answer already_settled, leaving a Failed card under a boot line
    that promised a cancellation (owner Q11=A)."""
    import time

    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from supervisor import queue as queue_module, task_lifecycle
    root, _ = roots

    _interrupted_running_row(root, "ghost-fenced")
    fenced: list = []
    assert queue_module.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == ["ghost-fenced"]
    queue_module.persist_queue_snapshot(reason="startup")

    assert reconcile_orphaned_running_tasks(root) == 0
    assert load_task_result(root, "ghost-fenced")["status"] == "running"

    assert task_lifecycle.sweep_cancel_intents(now=time.time() + 60)["ghost-fenced"] == "cancelled"
    stored = load_task_result(root, "ghost-fenced")
    assert stored["status"] == "cancelled" and stored["result"] == SERVER_STOPPED_CANCEL


def test_the_healer_tells_rendered_cards_their_question_expired(roots, monkeypatch):
    """The durable projection is only half of it: the seam that normally expires a
    quiz also sends the live frame, and the surfaces Ouroboros runs on have no
    reload affordance. A healed terminal owes the same frame."""
    from ouroboros import owner_quiz
    from supervisor import message_bus, queue as queue_module
    root, repo = roots

    write_task_result(root, "ghost-asked", "running", chat_id=1)
    owner_quiz.record_asked(root, "ghost-asked", quiz_id="q9", question="Which folder?",
                            options=["A", "B"], wait_for_answer=True)
    queue_module.persist_queue_snapshot(reason="startup")  # this generation already holds the queue
    _interrupted_running_row(root, "ghost-asked")
    queue_module.persist_queue_snapshot(reason="startup")
    frames: list = []
    monkeypatch.setattr(message_bus, "get_bridge",
                        lambda: SimpleNamespace(send_quiz_state=lambda *args: frames.append(args)))

    _recovery(root, repo)

    assert load_task_result(root, "ghost-asked")["status"] == "failed"
    assert owner_quiz.quiz_states(root, "ghost-asked")["q9"]["state"] == "expired_terminal"
    assert frames == [("q9", "ghost-asked", "expired_terminal")]


def _restore_rows(root, row_type):
    path = root / "logs" / "supervisor.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and json.loads(line).get("type") == row_type]


def test_a_running_row_with_no_durable_result_is_never_fenced(roots):
    """Custody settles an intent for an id with no durable row as not_found and
    writes nothing, so fencing that row would put a cancellation in the boot line
    that never happens.

    A failed RUNNING mirror is not this branch: admission writes the durable
    scheduled row, so that row stays readable and is fenced like any other. This
    branch is a missing or deleted admission record, logged and never fenced.
    """
    from ouroboros import cancel_intents
    from supervisor import queue as queue_module
    root, _ = roots

    _interrupted_running_row(root, "has-a-row")
    snapshot = json.loads((root / "state" / "queue_snapshot.json").read_text(encoding="utf-8"))
    snapshot["running"].append({"id": "never-recorded", "task": {"id": "never-recorded", "chat_id": 1}})
    (root / "state" / "queue_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")

    fenced: list = []
    assert queue_module.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == ["has-a-row"]
    assert cancel_intents.active_intent(root, "never-recorded") is None
    unrecorded = _restore_rows(root, "queue_restore_running_row_without_result")
    assert unrecorded and unrecorded[-1]["task_ids"] == ["never-recorded"]


def test_a_fail_closed_restore_still_records_the_rows_it_fenced(roots):
    """The two fail-closed exits return before the restore ledger row, so the
    boot line named fenced ids that no durable row recorded. The fence happens
    either way, so its record must too."""
    from supervisor import queue as queue_module
    root, _ = roots

    _interrupted_running_row(root, "ghost-in-a-broken-snapshot")
    snapshot = json.loads((root / "state" / "queue_snapshot.json").read_text(encoding="utf-8"))
    snapshot["acceptance_fences"] = ["not-a-fence-object"]
    (root / "state" / "queue_snapshot.json").write_text(json.dumps(snapshot), encoding="utf-8")

    fenced: list = []
    assert queue_module.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == ["ghost-in-a-broken-snapshot"]
    assert _restore_rows(root, "queue_restore_invalid_acceptance_fences")
    recorded = _restore_rows(root, "queue_restored_from_snapshot")
    assert recorded and recorded[-1]["terminalized_running"] == ["ghost-in-a-broken-snapshot"]


def test_the_healer_gates_a_root_on_its_real_liveness_evidence(roots):
    """Assignment now mirrors RUNNING for roots, so this sweep decides their fate
    too and its REAL gates have to be exercised, not a monkeypatched projection:
    live queue ownership, an unusable snapshot and the grace window each keep the
    row, and only the boot shape (fresh snapshot without it, stale heartbeat, a
    worker booted after it) settles it."""
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from supervisor import queue as queue_module
    root, _ = roots

    _interrupted_running_row(root, "root-ghost", root_task_id="root-ghost",
                             result="Assigned to a worker.")

    # The snapshot the shutdown left still names it: that is live ownership.
    assert reconcile_orphaned_running_tasks(root) == 0
    assert load_task_result(root, "root-ghost")["status"] == "running"

    # No snapshot at all cannot prove a dead owner either (the work order's
    # "with no snapshot" case is a refusal, not the reconciling one).
    (root / "state" / "queue_snapshot.json").unlink()
    assert reconcile_orphaned_running_tasks(root) == 0
    assert load_task_result(root, "root-ghost")["status"] == "running"

    # The boot re-persist leaves a fresh snapshot without the row.
    queue_module.persist_queue_snapshot(reason="startup")
    assert reconcile_orphaned_running_tasks(root) == 1
    healed = load_task_result(root, "root-ghost")
    assert healed["status"] == "failed"
    assert healed["reason_code"] == "orphaned_running_after_worker_restart"

    # A root assigned seconds ago is never reconciled: the grace window holds
    # even once the snapshot no longer names it.
    _interrupted_running_row(root, "root-just-assigned", age_sec=1.0,
                             result="Assigned to a worker.")
    queue_module.persist_queue_snapshot(reason="startup")
    assert reconcile_orphaned_running_tasks(root) == 0
    assert load_task_result(root, "root-just-assigned")["status"] == "running"


def test_the_boot_healer_still_settles_a_running_row_nothing_owns(roots):
    """The skip is the intent, not the shape: an orphan with no cancel intent is
    reconciled exactly as before."""
    from ouroboros.task_status import reconcile_orphaned_running_tasks
    from supervisor import queue as queue_module
    root, _ = roots

    queue_module.persist_queue_snapshot(reason="startup")  # this generation already holds the queue
    _interrupted_running_row(root, "ghost-unowned")
    queue_module.persist_queue_snapshot(reason="startup")

    assert reconcile_orphaned_running_tasks(root) == 1
    stored = load_task_result(root, "ghost-unowned")
    assert stored["status"] == "failed"
    assert stored["reason_code"] == "orphaned_running_after_worker_restart"


LIVE_WORKER_CANCEL = "Running task cancelled and worker terminated."


def _surviving_worker(root, task_id, *, chat_id=1):
    """A REAL child process behind the worker surface, recorded the way the pool
    records the owner of a running task.

    A worker is a session leader, so SIGTERM to the server does not end it: the
    process outlives the shutdown and is still alive while the next generation
    restores the queue. That is the state this stands in for.
    """
    from supervisor import queue as queue_module, workers

    proc = _LiveProc()
    workers.WORKERS[0] = SimpleNamespace(wid=0, proc=proc, busy_task_id=task_id, reaping=False)
    queue_module.RUNNING[task_id] = {"task": {"id": task_id, "chat_id": chat_id}, "worker_id": 0}
    return proc


def test_a_worker_that_survived_the_shutdown_is_killed_before_the_terminal_is_written(
    roots, monkeypatch,
):
    """Custody claims and kills first, and only a confirmed-dead worker gets a
    terminal row: that is why the boot order (restore, then the reap) is not a
    correctness condition and why the fence never races a second writer.

    The cause is one producer for both lanes. In a real boot the pool is empty
    when restore runs (spawn_workers comes after kill_workers, server.py
    :658-660), so a fence ordinarily settles through the miss lane, which is
    what test_the_boot_healer_leaves_a_fenced_row_to_cancellation_custody pins.
    A worker that outlived SIGTERM and is still claimable settles here instead,
    and the owner must read the SAME sentence either way."""
    import time

    from ouroboros import cancel_intents, task_results
    from supervisor import queue as queue_module, task_lifecycle, workers
    root, _ = roots

    task_id = "shutdown-survivor"
    _interrupted_running_row(root, task_id)
    proc = _surviving_worker(root, task_id)
    # Slot hygiene AFTER the durable boundary: a real respawn would start a
    # second worker process, which this test neither observes nor owns.
    monkeypatch.setattr(workers, "respawn_worker", lambda wid, **_kwargs: None, raising=False)

    writes: list = []
    real_write = task_results.write_task_result

    def observe(drive_root, written_id, status, **fields):
        if str(written_id) == task_id:
            writes.append({"status": str(status), "worker_alive": proc.is_alive(),
                           "result": str(fields.get("result") or "")})
        return real_write(drive_root, written_id, status, **fields)

    monkeypatch.setattr(task_results, "write_task_result", observe)

    fenced: list = []
    assert queue_module.restore_pending_from_snapshot(terminalized=fenced) == 0
    assert fenced == [task_id]
    assert proc.is_alive(), "restore mints an intent; it never kills or writes"
    assert writes == []
    assert cancel_intents.active_intent(root, task_id)["reason"] == "server_shutdown"

    assert task_lifecycle.sweep_cancel_intents(now=time.time() + 60)[task_id] == "cancelled"

    assert not proc.is_alive(), "custody must confirm the death it reports"
    terminal = [row for row in writes if row["status"] == "cancelled"]
    assert len(terminal) == 1, f"exactly one terminal writer, saw {writes}"
    assert terminal[0]["worker_alive"] is False, "the kill precedes the terminal write"
    stored = load_task_result(root, task_id)
    assert stored["status"] == "cancelled"
    assert cancel_intents.active_intent(root, task_id) is None
    assert stored["result"] == terminal[0]["result"] == SERVER_STOPPED_CANCEL


def test_an_ordinary_cancel_of_a_live_worker_keeps_stating_the_kill(roots, monkeypatch):
    """The shared producer speaks for a shutdown fence and for nothing else.

    An owner (or parent) cancel of a running task has no shutdown cause to state,
    so the kill path keeps the only sentence it has ever written there."""
    from ouroboros import cancel_intents
    from supervisor import task_lifecycle, workers
    root, _ = roots

    task_id = "owner-cancelled-live"
    _interrupted_running_row(root, task_id)
    proc = _surviving_worker(root, task_id)
    monkeypatch.setattr(workers, "respawn_worker", lambda wid, **_kwargs: None, raising=False)

    cancel_intents.request_cancel(root, task_id, reason="no longer needed",
                                  requested_by="owner")

    assert task_lifecycle.cancel_task_custody(task_id) == task_lifecycle.CANCEL_CANCELLED

    assert not proc.is_alive()
    stored = load_task_result(root, task_id)
    assert stored["status"] == "cancelled"
    assert stored["result"] == LIVE_WORKER_CANCEL


def test_the_fence_is_the_same_on_either_side_of_the_reap(roots):
    """Restore never consults process liveness, so whether the previous
    generation's worker died before or after the fence was minted must not change
    anything the owner sees.

    This is the real boot shape: the pool is empty when restore runs (workers_init
    creates no process and spawn_workers comes after kill_workers, server.py
    :658-660), so the worker that outlived SIGTERM is an orphan of the previous
    generation, not a slot this process owns. The live order (restore, then
    kill_workers) stays exactly as it is, pinned by
    tests/test_server_shutdown.py::test_supervisor_startup_restores_queue_before_worker_reset.
    """
    import time

    from ouroboros import cancel_intents
    from ouroboros.project_dialogue import _completion_verdict
    from supervisor import queue as queue_module, task_lifecycle, workers
    root, _ = roots

    def reap(proc):
        proc.terminate()
        proc.join(timeout=5)
        assert not proc.is_alive()

    def boot(task_id, *, reap_first):
        survivor = _LiveProc()
        _interrupted_running_row(root, task_id)
        if reap_first:
            reap(survivor)
        notice: list = []
        restored = queue_module.restore_pending_from_snapshot(terminalized=notice)
        alive_at_mint = survivor.is_alive()
        workers.kill_workers(preserve_pending=True)
        if not reap_first:
            reap(survivor)
        minted = cancel_intents.active_intent(root, task_id) or {}
        outcome = task_lifecycle.sweep_cancel_intents(now=time.time() + 60).get(task_id)
        settled = load_task_result(root, task_id)
        # A later boot re-reading the same pre-restart snapshot must not fence a
        # row custody already settled, and must not touch its terminal text.
        _snapshot_naming_running(root, task_id)
        replay: list = []
        queue_module.restore_pending_from_snapshot(terminalized=replay)
        return alive_at_mint, {
            "restored_pending": restored,
            "boot_notice": len(notice),
            "fence_reason": (minted.get("reason"), minted.get("source")),
            "outcome": outcome,
            "status": settled.get("status"),
            "result": settled.get("result"),
            # The owner line the same stored origin speaks (#1317): one sentence,
            # not the raw ``snapshot_restore · server_shutdown`` pair.
            "verdict": _completion_verdict(settled, {}),
            "replay_notice": replay,
            "replay_intent": cancel_intents.active_intent(root, task_id),
            "replay_result": (load_task_result(root, task_id) or {}).get("result"),
        }

    alive_at_mint, after_the_fence = boot("reaped-after-restore", reap_first=False)
    dead_at_mint, before_the_fence = boot("reaped-before-restore", reap_first=True)

    # The two compositions really are the two sides of the reap.
    assert (alive_at_mint, dead_at_mint) == (True, False)
    assert after_the_fence == before_the_fence
    assert after_the_fence == {
        "restored_pending": 0,
        "boot_notice": 1,
        "fence_reason": ("server_shutdown", "snapshot_restore"),
        "outcome": "cancelled",
        "status": "cancelled",
        "result": SERVER_STOPPED_CANCEL,
        "verdict": "The server stopped while this task was still running.",
        "replay_notice": [],
        "replay_intent": None,
        "replay_result": SERVER_STOPPED_CANCEL,
    }


def test_startup_defers_all_trees_while_recovery_is_unresolved(roots, monkeypatch):
    root, _repo = roots
    for task_id in ("old-root", "new-root", "independent"):
        write_task_result(root, task_id, "completed", result="saved")
        tree = root / "task_trees" / task_id
        tree.mkdir(parents=True)
        (tree / "ledger.json").write_text("{}", encoding="utf-8")
    write_task_result(root, "old-root", "completed", superseded_by="new-root", retry_task_id="new-root")
    write_task_result(root, "new-root", "completed", original_task_id="old-root", timeout_retry_from="old-root")
    child = headless.prepare_task_drive(root, "old-child", "empty")
    write_task_result(root, "old-child", "completed", root_task_id="old-root", parent_task_id="old-root")
    write_task_result(child, "old-child", "completed", root_task_id="old-root", parent_task_id="old-root")
    # A retry can occupy its predecessor's physical execution root.
    write_task_result(child, "new-child", "completed", root_task_id="new-root", parent_task_id="new-root")
    write_task_result(root, "new-child", "completed", root_task_id="new-root", parent_task_id="new-root")
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **kw: 4_000_000_000)
    report = {"unresolved": ["old-child"], "protected": [], "errors": []}
    maintenance._startup_prune_sweeps(preserve_task_sources=True, recovery_report=report)
    assert (root / "task_trees/old-root").exists() and (root / "task_trees/new-root").exists()
    assert (root / "task_trees/independent").exists()
    assert child.exists()


@pytest.mark.parametrize("gap", ["enumeration", "missing", "unreadable"])
def test_unknown_startup_recovery_keeps_coarse_tree_and_temp_preservation(roots, monkeypatch, gap):
    root, _repo = roots
    tree = root / "task_trees/independent"
    tree.mkdir(parents=True)
    write_task_result(root, "independent", "completed", result="saved")
    write_task_result(root, "unresolved", "completed", root_task_id="unresolved")
    report = {"unresolved": ["unresolved"], "protected": [], "errors": []}
    if gap == "enumeration":
        report["unresolved"] = ["*"]
        report["errors"] = ["directory unavailable"]
    elif gap == "missing":
        delete_result(root, "unresolved")
    else:
        unreadable_result(monkeypatch, "unresolved")
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **kw: 4_000_000_000)
    maintenance._startup_prune_sweeps(preserve_task_sources=True, recovery_report=report)
    assert tree.exists()

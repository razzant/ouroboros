"""TZ-1 V10 and A: mail written to a task that its model never read is kept by the
accepted terminal write itself (no ACK, no second writer per terminal path), custody only
grows across both canonical/replica seams, forward_to_worker reaches a queued task with an
honest receipt, and every effective read stays pure."""

from __future__ import annotations

import contextlib
import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import artifacts, headless, owner_mailbox, task_custody
from ouroboros.task_results import load_task_result, write_task_result

TASK = "mailtask"


def _msg_ids(value) -> list:
    return [json.loads(row)["msg_id"] for row in (value or {}).get("rows") or []]


@pytest.mark.parametrize("terminal", ["cancelled", "failed", "completed"])
def test_an_accepted_terminal_transition_keeps_every_unread_row_without_acknowledging(tmp_path, terminal):
    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "forked")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
    owner_mailbox.write_owner_message(drive, "owner words", TASK, msg_id="o1")
    owner_mailbox.write_task_message(drive, "x" * 7000, TASK, source_task_id="parent1", msg_id="t1")
    owner_mailbox.write_owner_message(drive, "hurry", TASK, msg_id="h1", kind=owner_mailbox.KIND_HURRY)
    owner_mailbox.write_owner_message(data, "canonical words", TASK, msg_id="c1")
    owner_mailbox.acknowledge_task_messages(drive, TASK, ["o1"], wake_id="test")  # o1 was read

    stored = write_task_result(data, TASK, terminal, result="ended")

    custody = stored["unread_mailbox"]
    assert sorted(_msg_ids(custody)) == ["c1", "t1"] and custody["read_complete"] is True
    assert json.loads(next(row for row in custody["rows"] if '"t1"' in row))["text"] == "x" * 7000  # full bytes
    assert owner_mailbox.acknowledged_task_message_ids(drive, TASK) == {"o1"}  # capture never ACKs
    # A rejected regression and a same-status enrichment fabricate no new transition.
    owner_mailbox.write_task_message(drive, "too late", TASK, source_task_id="parent1", msg_id="t2")
    write_task_result(data, TASK, "running", result="stale mirror")
    write_task_result(data, TASK, terminal, cost_note="enrichment")
    assert sorted(_msg_ids(load_task_result(data, TASK)["unread_mailbox"])) == ["c1", "t1"]


def test_get_task_result_shows_unread_mail_and_the_exact_rows_ride_the_authority(tmp_path):
    from ouroboros.tools.control_task_results import _get_task_result

    data = tmp_path / "data"
    owner_mailbox.write_task_message(data, "please also check the logs", TASK, source_task_id="parent1", msg_id="t1")
    write_task_result(data, TASK, "cancelled", result="Cancelled before start.", parent_task_id="parent1",
                      root_task_id="parent1", delegation_role="subagent")
    ctx = SimpleNamespace(drive_root=data, task_id="parent1", task_metadata={})

    text = _get_task_result(ctx, TASK)
    assert "[UNREAD_MAILBOX] 1 message(s)" in text and "please also check the logs" in text
    authority = json.loads(_get_task_result(ctx, TASK, include_authority=True))["authority"]
    assert _msg_ids(authority["unread_mailbox"]) == ["t1"]


def test_a_torn_mailbox_read_is_disclosed_and_never_proof_of_emptiness(tmp_path):
    data = tmp_path / "data"
    mailbox = owner_mailbox._mailbox_path(data, TASK)
    mailbox.parent.mkdir(parents=True)
    mailbox.write_text('{"msg_id": "a", "kind": "owner_text", "text": "whole"}\n{"msg_id": "b", "te', encoding="utf-8")

    custody = write_task_result(data, TASK, "failed", result="x")["unread_mailbox"]

    assert custody["read_complete"] is False
    assert not owner_mailbox.cleanup_task_mailbox(data, TASK) and mailbox.is_file()


def test_exact_rows_keep_unicode_line_separators(tmp_path):
    data = tmp_path / "data"
    text = "first second third"
    owner_mailbox.write_owner_message(data, text, TASK, msg_id="u1")
    custody = write_task_result(data, TASK, "cancelled", result="x")["unread_mailbox"]
    assert custody["read_complete"] is True and json.loads(custody["rows"][0])["text"] == text


def test_unread_custody_is_a_union_at_both_replica_seams(tmp_path):
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields
    from ouroboros.task_status import load_effective_task_result

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    owner_mailbox.write_owner_message(drive, "one", TASK, msg_id="m1")
    write_task_result(drive, TASK, "completed", result="child answer")  # the child's own capture
    write_task_result(data, TASK, "running", child_drive_root=str(drive))
    owner_mailbox.write_owner_message(data, "two", TASK, msg_id="m2")
    canonical = write_task_result(data, TASK, "failed", result="orphaned")  # canonical capture: m1 + m2
    assert sorted(_msg_ids(canonical["unread_mailbox"])) == ["m1", "m2"]
    stale = {"status": "completed", "unread_mailbox": {"rows": [], "read_complete": True}}

    # Effective-read seam and copy-back seam: a stale replica never drops a held row.
    assert sorted(_msg_ids(project_replica_task_result_fields(canonical, stale)["unread_mailbox"])) == ["m1", "m2"]
    assert sorted(_msg_ids(load_effective_task_result(data, TASK)["unread_mailbox"])) == ["m1", "m2"]
    copied = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    assert sorted(_msg_ids(copied["unread_mailbox"])) == ["m1", "m2"]
    write_task_result(data, TASK, "failed", unread_mailbox={"rows": [], "read_complete": True})
    assert sorted(_msg_ids(load_task_result(data, TASK)["unread_mailbox"])) == ["m1", "m2"]


def test_owner_mailbox_custody_stays_canonical_across_replica_seams(tmp_path):
    """Canonical terminal ``owner_mailbox`` capture stays authoritative when a matching
    same-attempt execution replica arrives late: read evidence and canonical store coverage
    stay intact, partial or absent canonical captures are not promoted or invented, normal
    canonical terminal capture still runs, and ``unread_mailbox`` stays a union."""
    from ouroboros import task_store
    from ouroboros.post_task_checkpoint import project_replica_task_result_fields
    from ouroboros.question_answers import _settled_non_write, custody_proves_read
    from ouroboros.task_status import load_effective_task_result

    # 1. Authoritative canonical complete capture survives a same-attempt completed replica.
    data = tmp_path / "complete"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    write_task_result(data, TASK, "running", child_drive_root=str(drive), task_attempt=1)
    assert owner_mailbox.write_owner_message(
        data, "Option A", TASK, msg_id="q1", kind=owner_mailbox.KIND_QUIZ_ANSWER
    )
    assert owner_mailbox.acknowledge_task_messages(data, TASK, ["q1"], wake_id="test")
    q1_row = task_custody.owner_mail_rows(data, TASK)[0][0]
    assert owner_mailbox.write_owner_message(data, "canonical unread", TASK, msg_id="u_canon")
    assert owner_mailbox.write_owner_message(drive, "child unread", TASK, msg_id="u_child")
    canonical = write_task_result(data, TASK, "completed", task_attempt=1, result="canonical answer")
    assert canonical["owner_mailbox"]["read_complete"] is True
    assert sorted(_msg_ids(canonical["owner_mailbox"])) == ["q1", "u_canon", "u_child"]
    assert canonical["owner_mailbox"]["stores"] == ["canonical", "headless"]

    assert owner_mailbox.write_owner_message(drive, "late child unread", TASK, msg_id="u_late")
    replica = write_task_result(drive, TASK, "completed", task_attempt=1, result="worker answer")
    assert replica["owner_mailbox"]["stores"] == ["headless"]
    assert "q1" not in _msg_ids(replica["owner_mailbox"])

    overlay = project_replica_task_result_fields(canonical, replica)
    assert "owner_mailbox" not in overlay
    assert sorted(_msg_ids(overlay["unread_mailbox"])) == ["u_canon", "u_child", "u_late"]
    effective = load_effective_task_result(data, TASK)
    assert effective["owner_mailbox"] == canonical["owner_mailbox"]
    assert sorted(_msg_ids(effective["unread_mailbox"])) == ["u_canon", "u_child", "u_late"]
    copied = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    stored = load_task_result(data, TASK)
    assert copied["owner_mailbox"] == canonical["owner_mailbox"]
    assert stored["owner_mailbox"] == canonical["owner_mailbox"]
    assert sorted(_msg_ids(stored["unread_mailbox"])) == ["u_canon", "u_child", "u_late"]
    assert _settled_non_write(data, TASK, "other_msg", data) is True
    assert custody_proves_read(data, TASK, q1_row, drives=()) is True

    # 2. A late complete replica cannot promote a partial canonical owner_mailbox capture.
    partial_root = tmp_path / "partial"
    partial_drive = headless.prepare_task_drive(partial_root, TASK, "empty")
    write_task_result(partial_root, TASK, "running", child_drive_root=str(partial_drive), task_attempt=1)
    torn_mailbox = owner_mailbox._mailbox_path(partial_root, TASK)
    torn_mailbox.parent.mkdir(parents=True, exist_ok=True)
    torn_mailbox.write_text(
        '{"msg_id": "u_whole", "kind": "owner_text", "text": "whole"}\n{"msg_id": "torn", "te',
        encoding="utf-8",
    )
    partial_canonical = write_task_result(partial_root, TASK, "completed", task_attempt=1, result="settled")
    assert partial_canonical["owner_mailbox"]["read_complete"] is False
    assert "canonical" not in (partial_canonical["owner_mailbox"].get("stores") or [])
    partial_replica = write_task_result(partial_drive, TASK, "completed", task_attempt=1, result="clean worker")
    assert partial_replica["owner_mailbox"]["read_complete"] is True

    assert "owner_mailbox" not in project_replica_task_result_fields(partial_canonical, partial_replica)
    assert load_effective_task_result(partial_root, TASK)["owner_mailbox"] == partial_canonical["owner_mailbox"]
    partial_copied = headless.copy_child_task_result(partial_root, {"id": TASK, "drive_root": str(partial_drive)})
    assert partial_copied["owner_mailbox"] == partial_canonical["owner_mailbox"]
    assert load_task_result(partial_root, TASK)["owner_mailbox"]["read_complete"] is False
    assert _settled_non_write(partial_root, TASK, "other_msg", partial_root) is False
    assert _msg_ids(partial_copied["unread_mailbox"]) == ["u_whole"]

    # 3. A replica cannot invent owner_mailbox when canonical settled without one.
    absent_root = tmp_path / "absent"
    absent_drive = headless.prepare_task_drive(absent_root, TASK, "empty")
    write_task_result(absent_root, TASK, "completed", child_drive_root=str(absent_drive), task_attempt=1, result="legacy")
    task_store.patch_document(absent_root, TASK, lambda cur: {k: v for k, v in cur.items() if k != "owner_mailbox"})
    assert "owner_mailbox" not in load_task_result(absent_root, TASK)
    absent_replica = write_task_result(absent_drive, TASK, "completed", task_attempt=1, result="worker")
    assert absent_replica["owner_mailbox"]["read_complete"] is True
    assert "owner_mailbox" not in project_replica_task_result_fields(load_task_result(absent_root, TASK), absent_replica)
    assert "owner_mailbox" not in load_effective_task_result(absent_root, TASK)
    absent_copied = headless.copy_child_task_result(absent_root, {"id": TASK, "drive_root": str(absent_drive)})
    assert "owner_mailbox" not in absent_copied and "owner_mailbox" not in load_task_result(absent_root, TASK)

    # 4. Normal running -> completed copy-back still performs canonical new owner_mailbox capture.
    fresh_root = tmp_path / "fresh"
    fresh_drive = headless.prepare_task_drive(fresh_root, TASK, "empty")
    write_task_result(fresh_root, TASK, "running", child_drive_root=str(fresh_drive), task_attempt=1)
    assert owner_mailbox.write_owner_message(
        fresh_root, "root answer", TASK, msg_id="o_root", kind=owner_mailbox.KIND_QUIZ_ANSWER
    )
    assert owner_mailbox.acknowledge_task_messages(fresh_root, TASK, ["o_root"], wake_id="test")
    assert owner_mailbox.write_owner_message(
        fresh_drive, "drive answer", TASK, msg_id="o_drive", kind=owner_mailbox.KIND_QUIZ_ANSWER
    )
    assert owner_mailbox.acknowledge_task_messages(fresh_drive, TASK, ["o_drive"], wake_id="test")
    assert owner_mailbox.write_owner_message(fresh_drive, "still unread", TASK, msg_id="u_drive")
    write_task_result(fresh_drive, TASK, "completed", task_attempt=1, result="fresh done")
    assert "owner_mailbox" not in load_effective_task_result(fresh_root, TASK)
    fresh_copied = headless.copy_child_task_result(fresh_root, {"id": TASK, "drive_root": str(fresh_drive)})
    fresh_owner = fresh_copied["owner_mailbox"]
    assert fresh_owner["read_complete"] is True
    assert sorted(_msg_ids(fresh_owner)) == ["o_drive", "o_root", "u_drive"]
    assert fresh_owner["stores"] == ["canonical", "headless"]
    assert _msg_ids(fresh_copied["unread_mailbox"]) == ["u_drive"]


def test_reply_to_a_previously_running_child_is_queued_until_it_checks_its_mailbox(tmp_path):
    import queue as queue_mod

    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.tools.core import _forward_to_worker

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "forked")
    write_task_result(data, TASK, "running", child_drive_root=str(drive), parent_task_id="parent1",
                      root_task_id="parent1", delegation_role="subagent")
    assert owner_mailbox.write_task_message(data, "Which logs?", "parent1", source_task_id=TASK,
                                           provenance=owner_mailbox.PROVENANCE_PEER_TASK, relation="parent")
    write_task_result(data, TASK, "scheduled", reason_code="model_sleeping")
    ctx = SimpleNamespace(drive_root=data, task_id="parent1", task_metadata={})

    receipt = _forward_to_worker(ctx, TASK, "start with the logs")

    assert "written to its mailbox (queued). Read status is unconfirmed." in receipt
    assert "has not started" not in receipt
    rows, complete = task_custody.unread_mail_rows(drive, TASK)
    assert complete and json.loads(rows[0])["text"] == "start with the logs"
    msg_id = json.loads(rows[0])["msg_id"]
    assert owner_mailbox.mail_read_state(drive, TASK, msg_id) is False
    # The next drain supplies separate evidence that the child read the reply.
    messages: list = []
    _drain_incoming_messages(messages, queue_mod.Queue(), drive, TASK, None, set())
    assert "start with the logs" in json.dumps(messages) and owner_mailbox.mail_read_state(drive, TASK, msg_id) is True


def test_forward_to_a_queued_task_cancelled_before_start_is_held_unread_as_its_exact_row(tmp_path):
    """TZ-2 B5 acceptance: the real ``_forward_to_worker`` writes to a queued task and says
    only that the write was queued; the supervisor's pending drop then cancels the
    task before it ever starts; the result reader shows the message as unread mail and the
    authority carries the exact mailbox row. Nothing acknowledged it and nothing says "read"."""
    from ouroboros.tools.control_task_results import _get_task_result
    from ouroboros.tools.core import _forward_to_worker

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "forked")
    write_task_result(data, TASK, "scheduled", child_drive_root=str(drive), parent_task_id="parent1",
                      root_task_id="parent1", delegation_role="subagent")
    ctx = SimpleNamespace(drive_root=data, task_id="parent1", task_metadata={})

    receipt = _forward_to_worker(ctx, TASK, "start with the logs — then the config")

    assert f"({owner_mailbox.MAIL_QUEUED}). Read status is unconfirmed." in receipt
    assert "delivered" not in receipt and "next checkpoint" not in receipt
    raw = owner_mailbox._mailbox_path(drive, TASK).read_text(encoding="utf-8")
    assert raw.count("\n") == 1 and raw.endswith("\n")
    row = raw[:-1]
    msg_id = json.loads(row)["msg_id"]

    stored = write_task_result(data, TASK, "cancelled", strict_existing_dict=True, result="Cancelled before start.")

    assert stored["unread_mailbox"]["rows"] == [row] and stored["unread_mailbox"]["read_complete"] is True
    text = _get_task_result(ctx, TASK)
    assert "[UNREAD_MAILBOX] 1 message(s)" in text and "start with the logs — then the config" in text
    authority = json.loads(_get_task_result(ctx, TASK, include_authority=True))["authority"]
    assert authority["status"] == "cancelled" and authority["unread_mailbox"]["rows"] == [row]
    assert owner_mailbox.mail_read_state(drive, TASK, msg_id) is False
    assert owner_mailbox.acknowledged_task_message_ids(drive, TASK) == set()


def test_mail_write_receipt_vocabulary():
    assert owner_mailbox.mail_write_receipt("scheduled")["receipt"] == owner_mailbox.MAIL_QUEUED
    assert owner_mailbox.mail_write_receipt("running")["receipt"] == owner_mailbox.MAIL_DELIVERED
    assert owner_mailbox.mail_write_receipt("running", drain_ended=True)["receipt"] == owner_mailbox.MAIL_RETAINED_UNREAD
    assert all(owner_mailbox.mail_write_receipt(status)["read"] is False for status in ("scheduled", "running"))


def test_canonical_only_late_mail_after_cleanup_is_held_by_the_next_sweep(tmp_path):
    data = tmp_path / "data"
    write_task_result(data, TASK, "completed", result="done",
                      child_ref_promotion={"schema_version": 1, "status": "complete", "pending_refs": []},
                      root_phase_checkpoint={"post_task_synthesis": "completed"})
    assert owner_mailbox.cleanup_task_mailbox(data, TASK)  # nothing there
    owner_mailbox.write_owner_message(data, "after the old settlement", TASK, msg_id="late")
    report = owner_mailbox.sweep_settled_owner_mailboxes(data)
    assert report["removed"] == [TASK]
    assert _msg_ids(load_task_result(data, TASK)["unread_mailbox"]) == ["late"]


def _tree_snapshot(root: Path) -> dict:
    return {str(path.relative_to(root)): (path.stat().st_size, path.stat().st_mtime_ns)
            for path in sorted(root.rglob("*")) if path.is_file()}


def test_every_observation_surface_is_pure(tmp_path, monkeypatch):
    """No read copies, hashes or registers a file, or writes any byte (the fail-soft
    quarantine of an inadmissible row stays the one owner-accepted exception)."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_task_get, api_tasks_list
    from ouroboros.task_status import find_child_tasks, load_effective_task_result, wait_for_effective_tasks
    from ouroboros.tools.control_task_results import _get_task_result

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    store = artifacts.task_artifact_dir_path(drive, TASK, create=True)
    (store / "reports").mkdir()
    (store / "reports" / "summary.txt").write_text("nested", encoding="utf-8")
    (store / "top.txt").write_text("top", encoding="utf-8")
    write_task_result(drive, TASK, "completed", result="child done",
                      artifacts=artifacts.collect_task_artifact_records(drive, TASK))
    write_task_result(data, TASK, "running", child_drive_root=str(drive), parent_task_id="parent1",
                      root_task_id="parent1", delegation_role="subagent")
    (data / "state" / "queue_snapshot.json").write_text('{"pending": [], "running": []}', encoding="utf-8")
    before = _tree_snapshot(data)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("an observation surface touched artifact bytes or registrations")

    for name in ("stream_artifact_file", "copy_artifact_file", "copy_file_to_task_artifacts",
                 "_register_task_artifact_records", "store_actor_source_bytes"):
        monkeypatch.setattr(artifacts, name, forbidden)
    app = Starlette(routes=[Route("/api/tasks", endpoint=api_tasks_list, methods=["GET"]),
                            Route("/api/tasks/{task_id}", endpoint=api_task_get, methods=["GET"])])
    app.state.drive_root = data
    client = TestClient(app)
    ctx = SimpleNamespace(drive_root=data, task_id="parent1", task_metadata={})

    view = load_effective_task_result(data, TASK)
    assert sorted(row.get("relpath") or row["name"] for row in view["artifacts"]) == ["reports/summary.txt", "top.txt"]
    assert all(row.get("measured") is False or row.get("sha256") for row in view["artifacts"])
    load_effective_task_result(data, TASK, materialize_artifacts=False)
    find_child_tasks(data, parent_task_id="parent1")
    wait_for_effective_tasks(data, [TASK], timeout_sec=0)
    assert client.get(f"/api/tasks/{TASK}").status_code == 200
    assert client.get("/api/tasks").status_code == 200
    _get_task_result(ctx, TASK)
    assert _tree_snapshot(data) == before
    assert not artifacts.task_artifact_dir_path(data, TASK).exists()


def test_the_terminal_capture_reads_the_mailbox_before_the_row_lock(tmp_path, monkeypatch):
    """V10: the mailbox bytes are read before the result's write transaction opens; only the
    bounded union runs inside it (no file read while the store's write lock is held)."""
    from ouroboros import store, task_results

    data = tmp_path / "data"
    owner_mailbox.write_owner_message(data, "unread words", TASK, msg_id="u1")
    events = []
    real_capture, real_open = task_custody.capture_unread_mail, store.open_store

    def capture(*args, **kwargs):
        events.append("capture")
        return real_capture(*args, **kwargs)

    @contextlib.contextmanager
    def opened(root, *, write, **kwargs):
        if write:
            events.append("row_lock")
        with real_open(root, write=write, **kwargs) as txn:
            yield txn

    monkeypatch.setattr(task_results, "capture_unread_mail", capture, raising=False)
    monkeypatch.setattr(task_custody, "capture_unread_mail", capture)
    monkeypatch.setattr(store, "open_store", opened)
    monkeypatch.setattr("ouroboros.task_store.open_store", opened)
    stored = write_task_result(data, TASK, "cancelled", result="x")
    assert _msg_ids(stored["unread_mailbox"]) == ["u1"]
    # A first row repeats its write once to prepare the swarm rollup outside the lock; the
    # capture happened once, before the first lock, and is kept across the rounds.
    assert events[0] == "capture" and events.count("capture") == 1 and set(events[1:]) == {"row_lock"}, events
    events.clear()
    write_task_result(data, TASK, "cancelled", result="y")  # an existing row: one capture, one lock
    assert events == ["capture", "row_lock"], events


def test_forward_receipt_says_retained_unread_once_the_recipient_drain_ended(tmp_path, monkeypatch):
    """A message written after the recipient's own drain ended (TZ-2's ``mailbox_drain_ended``
    fact, read at the recipient's drive) is never promised to a next checkpoint: the receipt
    names the unread retention honestly; the row stays for the settlement to keep."""
    from ouroboros.tools.core import _forward_to_worker

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "forked")
    write_task_result(data, TASK, "running", child_drive_root=str(drive), parent_task_id="parent1",
                      root_task_id="parent1", delegation_role="subagent")
    ctx = SimpleNamespace(drive_root=data, task_id="parent1", task_metadata={})
    asked = []
    monkeypatch.setattr(owner_mailbox, "mailbox_drain_ended", lambda root, tid: asked.append((root, tid)) or True)

    receipt = _forward_to_worker(ctx, TASK, "too late for a checkpoint")

    assert asked == [(drive, TASK)]  # the recipient's own drive, never the sender's
    assert f"({owner_mailbox.MAIL_RETAINED_UNREAD})" in receipt and "next checkpoint" not in receipt
    rows, complete = task_custody.unread_mail_rows(drive, TASK)
    assert complete and json.loads(rows[0])["text"] == "too late for a checkpoint"


def test_the_seam_keeps_a_canonical_mailbox_with_uncarried_inputs_and_the_off_loop_sweep_carries_them(tmp_path):
    """The task-done seam runs on the loop thread and hashes nothing: a settled task's mailbox
    whose unread rows carry attachments waits for the off-loop sweep, which verifies and records
    the canonical closure per exact row (inline and >25-row manifest alike) before unlinking."""
    from ouroboros import artifacts

    data = tmp_path / "data"
    write_task_result(data, TASK, "completed", result="done", root_phase_checkpoint={"post_task_synthesis": "completed"})
    sources = []
    for index in range(30):
        source = tmp_path / f"input-{index}.txt"
        source.write_text(f"input {index}", encoding="utf-8")
        sources.append(str(source))
    manifest = artifacts.stage_task_attachments(data, TASK, sources)
    assert owner_mailbox.write_owner_message(data, "see the files", TASK, msg_id="late", attachment_manifest=manifest)
    row = task_custody.unread_mail_rows(data, TASK)[0][0]
    assert "attachment_manifest_ref" in json.loads(row)

    assert owner_mailbox.cleanup_task_mailbox(data, TASK, carry_inputs=False) is False
    assert owner_mailbox._mailbox_path(data, TASK).is_file()
    assert owner_mailbox.sweep_settled_owner_mailboxes(data)["removed"] == [TASK]
    custody = load_task_result(data, TASK)["unread_mailbox"]
    assert custody["rows"] == [row]
    resolved = artifacts.resolve_attachment_manifest(data, TASK, custody["inputs"][task_custody._row_key(row)])
    assert len(resolved) == 30
    for item in resolved:
        artifacts.stream_artifact_file(Path(item["abs_path"]), expected=item)


def test_the_drive_custody_pass_sweeps_the_canonical_mailboxes_the_seam_left(tmp_path, monkeypatch):
    """The off-loop drive-custody pass owns the mailbox sweep too, so a canonical mailbox the
    loop thread kept (unread inputs to carry) is carried and unlinked within a cadence."""
    from ouroboros import artifacts
    from ouroboros import server_maintenance as sm

    data = tmp_path / "data"
    from ouroboros.startup_migrations import prepare_startup_state
    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    write_task_result(data, TASK, "completed", result="done", root_phase_checkpoint={"post_task_synthesis": "completed"})
    source = tmp_path / "input.txt"
    source.write_text("input", encoding="utf-8")
    manifest = artifacts.stage_task_attachments(data, TASK, [str(source)])
    assert owner_mailbox.write_owner_message(data, "see the file", TASK, msg_id="late", attachment_manifest=manifest)
    assert owner_mailbox.cleanup_task_mailbox(data, TASK, carry_inputs=False) is False

    sm._run_drive_custody_pass()

    assert not owner_mailbox._mailbox_path(data, TASK).exists()
    custody = load_task_result(data, TASK)["unread_mailbox"]
    assert _msg_ids(custody) == ["late"] and len(custody["inputs"]) == 1
    closed = threading.Event()
    closed.set()
    assert owner_mailbox.write_owner_message(data, "again", TASK, msg_id="again", attachment_manifest=manifest)
    sm._run_drive_custody_pass(closed)
    assert owner_mailbox._mailbox_path(data, TASK).exists(), "a closed generation unlinks nothing"


def _staged(tmp_path: Path, drive: Path, count: int, prefix: str) -> list:
    sources = []
    for index in range(count):
        source = tmp_path / f"{prefix}-{index}.txt"
        source.write_text(f"{prefix} input {index}", encoding="utf-8")
        sources.append(str(source))
    manifest = artifacts.stage_task_attachments(drive, TASK, sources)
    assert len(manifest) == count and all(row["status"] == "staged" for row in manifest)
    return manifest


@pytest.mark.parametrize("count", [2, 30])
def test_an_acknowledged_owner_row_with_line_separators_keeps_its_inputs_through_drive_gc(tmp_path, count):
    """R1: every mailbox reader splits rows on "\\n" only (``owner_mailbox.mailbox_lines``). Owner
    text holding a literal U+2028/U+2029 that was delivered and acknowledged is no unread capture,
    so the background retention carries its follow-up inputs: it reads that row whole (inline
    and >25-row manifest alike) and the canonical store keeps the files after the drive goes."""
    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    write_task_result(data, TASK, "running", headless_child_drive_root=str(drive))
    manifest = _staged(tmp_path, drive, count, "follow-up")
    text = "first second third"
    assert owner_mailbox.write_owner_message(drive, text, TASK, msg_id="u1", attachment_manifest=manifest)
    assert [entry["text"] for entry in owner_mailbox.drain_owner_entries(drive, TASK)] == [text]
    assert owner_mailbox.acknowledge_task_messages(drive, TASK, ["u1"], wake_id="test")
    assert task_custody.unread_mail_rows(drive, TASK) == ([], True)  # read: no unread custody holds it
    write_task_result(drive, TASK, "completed", result="done")

    copied = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    assert copied["child_ref_promotion"]["status"] == "incomplete" and drive.exists()
    copied = headless.retry_child_task_refs(data, drive, TASK)
    assert copied["child_ref_promotion"]["status"] == "complete"
    report = headless.prune_headless_task_drives(data, retention_days=1, now=4_000_000_000, live=lambda _task: False)
    assert [row["task_id"] for row in report["pruned"]] == [TASK] and not drive.exists()
    store = artifacts.task_artifact_dir_path(data, TASK)
    for row in manifest:
        artifacts.stream_artifact_file(store / row["relpath"], expected=row)


@pytest.mark.parametrize("count", [2, 30])
def test_an_unreadable_owner_history_row_fails_input_promotion_closed_until_repaired(tmp_path, count):
    """R1: a torn append leaves ONE unreadable line in the owner history. The writer's record boundary
    keeps the next row (here one with inputs) whole on its own line, never glued onto the torn bytes,
    but the torn row's own kind and inputs cannot be proven, so the input history read fails closed:
    the promotion keeps a pending ref (retry evidence), the drive stays, and a repair converges."""
    from ouroboros import observability

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    write_task_result(data, TASK, "running", headless_child_drive_root=str(drive))
    mailbox = owner_mailbox._mailbox_path(drive, TASK)
    mailbox.parent.mkdir(parents=True, exist_ok=True)
    torn = '{"msg_id": "torn", "kind": "owner_text", "te'  # a crashed append
    mailbox.write_text(torn, encoding="utf-8")
    manifest = _staged(tmp_path, drive, count, "followed")
    assert owner_mailbox.write_owner_message(drive, "see the files", TASK, msg_id="m1", attachment_manifest=manifest)
    held = mailbox.read_text(encoding="utf-8").split("\n")
    assert held[0] == torn, "the torn bytes stay exactly as they landed"
    assert json.loads(held[1])["msg_id"] == "m1" and held[2:] == [""], "the next row is whole, on its own line"
    write_task_result(drive, TASK, "completed", result="done")

    copied = headless.copy_child_task_result(data, {"id": TASK, "drive_root": str(drive)})
    assert copied["child_ref_promotion"]["status"] == "incomplete"
    assert any(ref.get("path") == str(mailbox) for ref in copied["child_ref_promotion"]["pending_refs"])
    held_mail = copied["unread_mailbox"]  # the whole row is already kept; the torn line forbids calling the capture complete
    assert _msg_ids(held_mail) == ["m1"] and held_mail["read_complete"] is False
    later = 4_000_000_000
    assert not headless.prune_headless_task_drives(data, retention_days=1, now=later, live=lambda _t: False)["pruned"]
    assert drive.is_dir()

    content = mailbox.read_text(encoding="utf-8")
    mailbox.write_text(content[content.index("{", 1):], encoding="utf-8")  # the torn row repaired away
    assert observability.retry_pending_child_ref_promotions(data)["completed"] == [TASK]
    report = headless.prune_headless_task_drives(data, retention_days=1, now=later, live=lambda _task: False)
    assert [row["task_id"] for row in report["pruned"]] == [TASK]
    store = artifacts.task_artifact_dir_path(data, TASK)
    for row in manifest:
        artifacts.stream_artifact_file(store / row["relpath"], expected=row)
    custody = load_task_result(data, TASK)["unread_mailbox"]
    assert _msg_ids(custody) == ["m1"] and len(custody["inputs"]) == 1


@pytest.mark.parametrize("boundary", ["inside_carry", "mail_lock_wait"])
def test_a_generation_closed_inside_a_mailbox_cleanup_writes_and_unlinks_nothing_more(tmp_path, monkeypatch, boundary):
    """R3: the off-loop cleanup (the drive-custody sweep and the ref retry) threads the generation
    into its mutation owners: a close observed inside the input carry places no further copy, and
    one observed while the mail lock was awaited writes no row and unlinks nothing. The mailbox
    and the row stay exactly as retry evidence; the next generation converges."""
    data = tmp_path / "data"
    if boundary == "inside_carry":
        drive = headless.prepare_task_drive(data, TASK, "empty")
        write_task_result(data, TASK, "scheduled", child_drive_root=str(drive))
        manifest = _staged(tmp_path, drive, 30, "carried")
        write_task_result(data, TASK, "cancelled", result="Cancelled before start.")
    else:
        drive = data
        write_task_result(data, TASK, "completed", result="done", root_phase_checkpoint={"post_task_synthesis": "completed"})
        manifest = _staged(tmp_path, data, 2, "canonical")
    assert owner_mailbox.write_owner_message(drive, "see the files", TASK, msg_id="m1", attachment_manifest=manifest)
    mailbox = owner_mailbox._mailbox_path(drive, TASK)
    before = load_task_result(data, TASK)
    closed, written_after = [], []
    if boundary == "inside_carry":
        store = artifacts.task_artifact_dir_path(data, TASK).resolve()
        real_copy = artifacts.copy_artifact_file

        def copy_then_close(source, destination, **kwargs):
            placed = Path(destination).resolve().is_relative_to(store) and Path(source).resolve() != Path(destination).resolve()
            was_closed = bool(closed)
            measured = real_copy(source, destination, **kwargs)
            if placed:
                written_after.extend([str(destination)] if was_closed else [])
                closed.append(1)  # the generation closes right after the first placed copy
            return measured
        monkeypatch.setattr(artifacts, "copy_artifact_file", copy_then_close)
        assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data, stop=lambda: bool(closed)) is False
        assert closed and written_after == [], "a copy was placed after the close"
    else:
        real_lock = task_custody.task_mail_lock

        def lock_then_close(*args, **kwargs):
            closed.append(1)  # the generation closes while this lock is awaited
            return real_lock(*args, **kwargs)
        monkeypatch.setattr(task_custody, "task_mail_lock", lock_then_close)
        assert owner_mailbox.sweep_settled_owner_mailboxes(data, stop=lambda: bool(closed)) == {"removed": [], "kept": 1}
        assert closed
    assert mailbox.is_file() and load_task_result(data, TASK) == before

    monkeypatch.undo()
    assert owner_mailbox.cleanup_task_mailbox(drive, TASK, canonical_root=data) is True
    custody = load_task_result(data, TASK)["unread_mailbox"]
    resolved = artifacts.resolve_attachment_manifest(data, TASK, next(iter(custody["inputs"].values())))
    assert len(resolved) == len(manifest)
    for item in resolved:
        artifacts.stream_artifact_file(Path(item["abs_path"]), expected=item)


def test_promote_owner_attachments_propagates_publication_closed_on_staged_and_container_refs(tmp_path, monkeypatch):
    """Neon / Opus A2 / Astra #4 / artifacts.py:468: PublicationClosed propagates past error wrapping in manifest & mailbox promotion."""
    from ouroboros import observability

    data = tmp_path / "data"
    drive = headless.prepare_task_drive(data, TASK, "empty")
    manifest = _staged(tmp_path, drive, 28, "fenced")
    assert owner_mailbox.write_owner_message(drive, "many inputs", TASK, msg_id="m-closed", attachment_manifest=manifest)
    rows = owner_mailbox.owner_attachment_manifest(drive, TASK, answers=True)
    state = {"promoted_source_handle_count": 0, "pending_refs": [], "unavailable_refs": []}

    with task_custody.publication_fence(lambda: True):
        with pytest.raises(task_custody.PublicationClosed):
            artifacts.materialize_inherited_attachment_manifest(rows, data, TASK)
        with pytest.raises(task_custody.PublicationClosed):
            owner_mailbox.promote_owner_attachments(data, drive, TASK, state)
        with pytest.raises(task_custody.PublicationClosed):
            observability.promote_child_task_refs(data, drive, TASK, {"status": "completed", "result": "ok"})
    assert state["pending_refs"] == [] and state["unavailable_refs"] == []

    # Removing loose manifest JSON and bypassing materialize hits the container-backed >25 attachment_manifest_ref loop directly.
    refs = []
    owner_mailbox.owner_attachment_manifest(drive, TASK, _source_refs=refs, answers=True)
    assert refs and len(refs) == 1
    loose_manifest = artifacts.task_artifact_dir_path(drive, TASK) / refs[0]["path"]
    loose_manifest.unlink(missing_ok=True)
    with monkeypatch.context() as mp:
        mp.setattr(artifacts, "materialize_inherited_attachment_manifest", lambda *_a, **_k: ([], ""))
        with task_custody.publication_fence(lambda: True):
            with pytest.raises(task_custody.PublicationClosed):
                owner_mailbox.promote_owner_attachments(data, drive, TASK, state)
    assert state["pending_refs"] == [] and state["unavailable_refs"] == []

    # promote_task_attachment_refs also propagates PublicationClosed instead of converting to pending_refs/unavailable_refs.
    t2 = "task-contract-fenced"
    drive2 = headless.prepare_task_drive(data, t2, "empty")
    (tmp_path / "m2").mkdir(parents=True, exist_ok=True)
    manifest2 = _staged(tmp_path / "m2", drive2, 2, "c")
    with task_custody.publication_fence(lambda: True):
        with pytest.raises(task_custody.PublicationClosed):
            artifacts.promote_task_attachment_refs(data, drive2, t2, {"task_contract": {"attachment_manifest": manifest2}}, state)
    assert state["pending_refs"] == [] and state["unavailable_refs"] == []

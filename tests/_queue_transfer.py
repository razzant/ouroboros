"""Synthetic queue publications and isolated fixtures for transfer and return tests."""
from __future__ import annotations

import json
import os
import stat
import threading
from pathlib import Path

import pytest

from supervisor import queue, queue_snapshot
from supervisor import queue_publication as publisher
from supervisor import queue_transfer as transfer

SNAP, ALIVE, DISPATCH = "queue_snapshot.json", "queue.alive", "queue_dispatch.json"
INTENT = {"target_sha": "a" * 40, "target_ref": "old", "door": "ui_rollback",
          "reason": "fixture", "requested_at": "2026-01-01T00:00:00+00:00"}


def _write(path, document):
    path.write_bytes((json.dumps(document, indent=2, ensure_ascii=False) + "\r\n").encode("utf-8"))


def _read(path):
    return json.loads(path.read_bytes())


def _files(root):
    state = root / "state"
    return {p.relative_to(state): (stat.S_IMODE(p.stat().st_mode), p.read_bytes())
            for p in state.rglob("*") if p.is_file()}


def _results(root, **records):
    """Plant current result rows and their control projections using the real writer."""
    from ouroboros.install_identity import acting_as
    from tests._store_shared import release_store_handles, seed_result

    with acting_as(root):
        for tid, fields in records.items():
            seed_result(root, tid, {"status": "scheduled", **fields})
    release_store_handles(root)


def _receipt(root, step):
    _write(root / "state/switch_receipt.json", {"intent": INTENT, "steps": {transfer.STEP_KEY: step}})


def _land(root, step, *, consume=True):
    _receipt(root, step)
    transfer.validate(root, intent=INTENT, step=step)
    if consume:
        (root / "state/switch_intent.json").unlink()
        transfer._COLD.clear()  # the next process
        transfer.validate_landed(root, intent=INTENT, step=step)
    return root / transfer.PACKET_REL


def _verified_return(root, step):
    from supervisor import queue_return

    queue_return.before_restore(root)
    queue_return.verify_returned(root, intent=INTENT, step=step)
    return transfer.read_inputs(root).snapshot


def _task(tid, **extra):
    return {"id": tid, "chat_id": 1, "type": "task", "text": "repeated words " * 120, "root_task_id": tid,
            "_attempt": 1, "_project_scope_none": True, "_admission_owner_token": "reservation-" + tid,
            "admitted_dispatch": "none", **extra}


def _save(root, *tasks, legacy=False, **other):
    doc = {"pending": [{"id": t["id"], "task": t} for t in tasks], "running": [],
           "budget_root_fences": [], "acceptance_fences": [], **other}
    state = root / "state"
    if not legacy:
        doc.update(_schema_version=2, work_stop_format=2, generation="snapshot")
        dispatch = publisher.dispatch_projection(doc)
        publisher._share_replicated(doc)
        _write(state / ALIVE, {"generation": "snapshot", "heartbeats": {}, "ts": "2000-01-01T00:00:00Z"})
        _write(state / DISPATCH, {**dispatch, "generation": "independent"})
    _write(state / SNAP, doc)


def _switch(root, *tasks, consume=True, **other):
    _save(root, *tasks, **other)
    transfer.freeze(root, intent=INTENT)
    return _land(root, transfer.isolate(root, intent=INTENT), consume=consume)


def _pending(root):
    return {row["id"]: row["task"] for row in transfer.read_inputs(root).snapshot["pending"]}


def _pause(tid):
    return {"state": "paused", "pause_id": "p", "pause_generation": 1, "task_attempt": 1,
            "exact_continuation": True, "root_task_id": tid, "reason": "sleep", "scope": "task",
            "rail": "model_sleep", "sleep": {"mode": "cold", "sleep_id": "s"},
            "source_ref": {"kind": "task_source", "task_id": tid, "path": "point", "size": 4, "sha256": "a" * 64}}


@pytest.fixture(scope="module")
def readers():
    return {name: (Path(__file__).resolve().parents[1] / name).read_bytes() for name in transfer.READER_PATHS}


@pytest.fixture
def partial(readers):
    exact = transfer.READER_PATHS[-2]
    return {**readers, exact: readers[exact].replace(b"restore_released_hold", b"older_reader")}


@pytest.fixture
def profile(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    state = root / "state"
    state.mkdir(exist_ok=True)
    monkeypatch.setattr(queue, "INITIALIZED", False)
    monkeypatch.setattr(publisher, "_TRANSFER", None)
    monkeypatch.setattr(transfer, "_COLD", {})
    _write(state / "switch_intent.json", INTENT)
    _write(state / "install.json", {"root": str(root), "id": "synthetic-install"})
    return root


@pytest.fixture
def root(profile, monkeypatch):
    from ouroboros.install_identity import acting_as

    monkeypatch.setattr(publisher, "_WRITER", publisher._TickWriter())
    monkeypatch.setattr(publisher, "_PUBLISHER", None)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    with acting_as(profile):
        yield profile


@pytest.fixture
def hot(profile, monkeypatch):
    """Use the real publisher with invented in-memory rows and no supervisor loop or background writer."""
    from supervisor import dispatch_choice

    path = profile / "state" / SNAP
    for name in ("BUDGET_ROOT_FENCES", "ACCEPTANCE_FENCES", "DURABLE_ADMISSIONS", "ADMISSION_RESERVATIONS",
                 "UNREAD_RECEIPTS", "WITHDRAWING", "PRIOR_DIRECT_ROOTS", "RUNNING"):
        monkeypatch.setattr(queue, name, {})
    for name, value in (("INITIALIZED", True), ("OWNER_PID", os.getpid()), ("DRIVE_ROOT", profile),
                        ("QUEUE_SNAPSHOT_PATH", path), ("QUEUE_PUBLICATION", None),
                        ("_queue_lock", threading.RLock()), ("_DURABLE_SETTLED", threading.Condition())):
        monkeypatch.setattr(queue, name, value)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", {str(path)})
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})
    monkeypatch.setattr(publisher, "CONTINUE_PUBLICATIONS", {})
    monkeypatch.setattr(publisher, "_PUBLISH_LOCK", threading.Lock())
    monkeypatch.setattr(publisher, "_PUBLISHER", None)
    monkeypatch.setattr(publisher, "_WRITER", publisher._TickWriter())
    monkeypatch.setattr(publisher, "_STATE", {})
    publisher.reset()
    monkeypatch.setattr(publisher, "_pool_counts", lambda: {"pool_observation_status": "unknown"})
    monkeypatch.setattr(dispatch_choice, "lane_waits", lambda: {})
    value = "a repeated piece of content" * 100
    row = {"id": "stored", "chat_id": 3, "_attempt": 1, "text": value, "metadata": {"echo": value},
           "admitted_dispatch": "none", "_budget_pause_hold": {"reason": "saved_work_hold", "release": "resume"}}
    monkeypatch.setattr(queue, "PENDING", [row])
    # A capture taken before the last publication may still be waiting to enter the lock.
    with queue._queue_lock:
        earlier = publisher._capture("earlier")
    publisher._STATE["process_export"] = True
    if publisher.publish_queue_snapshot("ordinary_edit") is not True:
        raise AssertionError("Failed to publish the synthetic queue")
    if "$shared" not in _read(path):
        raise AssertionError("Expected shared content in the published queue")
    return profile, earlier


@pytest.fixture
def boot(root, monkeypatch):
    from ouroboros import startup_migrations, store, store_switch

    # Only the body identity is fictional. No checkout or Git subprocess.
    monkeypatch.setattr(startup_migrations, "packaged_body", lambda _: True)
    monkeypatch.setattr(startup_migrations, "packaged_commit", lambda _: "b" * 40)
    owner = store_switch._Boot()
    monkeypatch.setitem(store_switch._BOOTS, str(root), owner)
    end = store.end_import
    events = []

    def run(inspect=None):
        def publish(path):
            events.append(("publish", store.migrating(path)))
            if inspect:
                inspect()
            end(path)

        if (root / store_switch.INTENT_REL).exists():
            raise AssertionError("Switch intent still present before import")
        monkeypatch.setattr(store, "end_import", publish)
        store.begin_import(root)
        store_switch.when_ready(root, lambda: events.append(("recovery", store.store_ready(root))))
        store_switch._run(root, root, owner, lambda: pytest.fail("unexpected restart"))
        if not owner.done.is_set():
            raise AssertionError("Import did not finish")
        return store_switch.wait_ready(root, timeout=0), events

    try:
        yield run
    finally:
        end(root)
        store.close_connections_under(root)


def _second_attempt(root, tid, kind=None):
    from ouroboros import working_checkpoint
    from tests._budget_pause_exact_helpers import _loop_ctx
    _, limit = _loop_ctx(root, tid, direct=bool(kind), attempt=0 if kind else 1)
    assert working_checkpoint.save_round(limit, "post_batch")
    task = _task(tid, _attempt=2, admitted_dispatch="possible", _is_direct_chat=bool(kind),
                 _presence_turn=kind == "presence")
    assert working_checkpoint.attach_recovery(root, task, source_task_id=tid, from_attempt=1, cause="worker_crash")
    return task


def _restore(root, monkeypatch, door, *ids):
    from ouroboros import delegate_recovery
    from ouroboros.work_stop import SELECTION_KEY, current_stop
    from tests._budget_pause_exact_helpers import _install_queue
    q, _, _ = _install_queue(root, monkeypatch)
    selected = {"transaction_id": "update", **{key: list(ids) for key in ("task_ids", "queue_ids", "return_ids")}}
    calls = []

    def boot_door(path, *, seen, receipt):
        calls.append(path)
        seen.append(None)
        receipt.update(returns=selected, restriction={})
        return door

    monkeypatch.setattr(delegate_recovery, "boot_door", boot_door)
    monkeypatch.setattr(queue_snapshot, "_owe_remote_stops", lambda *_: None)
    monkeypatch.setattr(queue_snapshot, "spend_queue_return", lambda *_: True)
    assert q.restore_pending_from_snapshot() == len(ids)
    assert calls == [root] and not q.RUNNING
    assert not any(queue_snapshot.saved_return_basis(root).get(key) for key in ("task_ids", "queue_ids", "return_ids"))
    rows = {task["id"]: task for task in q.PENDING}
    assert set(rows) == set(ids)
    assert all(current_stop(task) and not task.get(SELECTION_KEY) for task in rows.values())
    return rows


RETURN_WAIT = b"returned_wait_allowed(_queue().DRIVE_ROOT, task, receipt)"
AWAIT_UPDATES = b"    await_updates(snapshot_pending)\n"


def _wait_reader(readers, *, returned, registered):
    path = transfer.READER_PATHS[0]
    source = readers[path]
    old = b'restore_owner_wait_allowed(_queue().DRIVE_ROOT, task, boot_look=receipt.get("look"))'
    if RETURN_WAIT not in source:
        start = source.index(b"restore_owner_wait_allowed(")
        end = b'boot_look=receipt.get("look"))'
        old = source[start:source.index(end, start) + len(end)]
    marker = b"    fenced_roots, malformed_fences, malformed_budget = fences"
    source = source.replace(AWAIT_UPDATES, b"").replace(RETURN_WAIT, old)
    assert source.count(old) == source.count(marker) == 1
    if returned:
        source = source.replace(old, RETURN_WAIT)
    if registered:
        source = source.replace(marker, AWAIT_UPDATES + marker)
    return {**readers, path: source}

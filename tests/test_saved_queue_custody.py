"""The saved queue across a generation that has not restored it yet (razzant/ouroboros#1952).

Until a restore read ``queue_snapshot.json`` and decided every row, or the process published one
itself, no publication of a process that holds no work replaces a snapshot that still names pending
or running rows, and none replaces it while another thread restores it (``supervisor/queue_snapshot.
_keeps_saved_queue``): a stop, Update or Rollback during the boot keeps every saved Pause for the next
generation, whose Resume finds it.

A snapshot its restore could not decide (unreadable, damaged under an unreceived Emergency Stop, a newer format, an
apply that raised) is kept by every publication of that process, whatever rows it holds (#5136).
"""
from __future__ import annotations

import json
import pathlib
import time

import pytest

from ouroboros.delegate_restart_records import active_path
from supervisor import restart_returns

from tests._budget_pause_exact_helpers import _install_queue, _parked


@pytest.fixture(autouse=True)
def _a_generation_holding_nothing_of_its_own(monkeypatch):
    """Before its restore a generation holds no work: the direct-turn registry and the fence maps
    are this test's own, never ones an earlier test in the same worker left behind."""
    from supervisor import active_activity, queue, queue_snapshot

    registry = active_activity.DirectActivityRegistry()
    monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: registry)
    monkeypatch.setattr(queue, "ACCEPTANCE_FENCES", {})
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    monkeypatch.setattr(queue_snapshot, "_RESTORING", {})
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {})


def _unreadable(patch, path, error=None):
    """Every read of ``path`` fails, as a withdrawn permission or a file another program holds makes it fail."""
    error = error or PermissionError(13, "a transient read error")
    real_bytes, real_text = pathlib.Path.read_bytes, pathlib.Path.read_text

    def failing_bytes(self):
        if self == path:
            raise error
        return real_bytes(self)

    def failing_text(self, *args, **kwargs):
        if self == path:
            raise error
        return real_text(self, *args, **kwargs)

    patch.setattr(pathlib.Path, "read_bytes", failing_bytes)
    patch.setattr(pathlib.Path, "read_text", failing_text)


def _saved_generation(tmp_path, monkeypatch):
    """A previous generation saved one parked Pause; this one has not restored it yet."""
    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="saved-root")
    assert queue.persist_queue_snapshot(reason="seed") is True
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    workers.PENDING[:] = []
    queue.init(tmp_path)
    return queue, workers, saved


def _stop(workers):
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)


def _restored_by_the_next_generation(queue_module, workers, tmp_path):
    from supervisor import queue_snapshot

    workers.PENDING[:] = []
    queue_snapshot._RESTORED.clear()
    queue_snapshot._RESTORE_FAILED.clear()
    queue_module.init(tmp_path)
    assert queue_module.restore_pending_from_snapshot() == 1
    assert queue_module.resume_budget_paused_task("saved-root")["ok"] is True


@pytest.mark.parametrize("fault", ["through_the_boot", "at_the_restore_only"])
def test_a_snapshot_the_restore_could_not_read_survives_every_publication_of_that_boot(tmp_path, monkeypatch, fault):
    """#5136: a restore that cannot read the snapshot keeps it undecided. The boot's stop (``kill_workers``' final
    publication) and startup publication keep it byte for byte whether it stays unreadable or reads again later,
    and so does a publication over rows admitted after that restore: held rows never decide a queue the restore
    left undecided. The generation that reads it restores the saved Pause for Resume."""
    from supervisor import queue_snapshot

    queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH)
        assert queue.restore_pending_from_snapshot() == 0
        assert queue_snapshot.snapshot_names_work(queue.QUEUE_SNAPSHOT_PATH) is True, "unknown, never empty"
        if fault == "through_the_boot":
            _stop(workers)
            assert queue.persist_queue_snapshot(reason="startup") is None
    if fault == "at_the_restore_only":
        assert queue.persist_queue_snapshot(reason="startup") is None
        row = queue.enqueue_task({"id": "new-row", "type": "task", "text": "synthetic work", "chat_id": 0})
        assert "_admission_blocked" not in row, row
        assert queue.persist_queue_snapshot(reason="new_row") is None
        _stop(workers)
    assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert queue_snapshot.saved_queue_unread(), "observers say the read failed, never that the queue is unowned"
    _restored_by_the_next_generation(queue, workers, tmp_path)


def test_a_boot_that_waits_restores_the_saved_queue_once_it_reads(tmp_path, monkeypatch):
    """The boot's restore waits for an unreadable snapshot instead of deciding it: nothing publishes over it meanwhile,
    and once a look reads it the same restore applies it, once."""
    from supervisor import queue_snapshot

    queue, _workers, saved = _saved_generation(tmp_path, monkeypatch)
    told = []
    with monkeypatch.context() as patch:
        _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH)

        def waiting(code, detail):
            told.append((code, detail))
            if code == "unreadable":
                assert queue.persist_queue_snapshot(reason="during_the_wait") is None
                if len(told) == 2:
                    patch.undo()  # access returns
            return True

        assert queue.restore_pending_from_snapshot(waiting=waiting) == 1
    assert told == [("unreadable", "state/queue_snapshot.json: PermissionError (EACCES)")] * 2 + [("read", "")]
    assert not queue_snapshot.saved_queue_unread() and queue.resume_budget_paused_task("saved-root")["ok"] is True
    assert queue.persist_queue_snapshot(reason="test") is True and queue.QUEUE_SNAPSHOT_PATH.read_bytes() != saved


def test_a_stop_during_the_wait_decides_nothing(tmp_path, monkeypatch):
    """A stop while the restore waits ends it with None: the snapshot as it was, still kept by every publication,
    and the direct-roots fragment queue init handed over still beside it, for the next generation to restore."""
    queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    fragment = tmp_path / "state" / "direct_roots.json"
    fragment.write_text(json.dumps({"roots": []}), encoding="utf-8")
    queue.init(tmp_path)
    with monkeypatch.context() as patch:
        _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH)
        assert queue.restore_pending_from_snapshot(waiting=lambda code, detail: False) is None
    _stop(workers)
    assert queue.persist_queue_snapshot(reason="stop") is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert fragment.exists()
    _restored_by_the_next_generation(queue, workers, tmp_path)
    assert not fragment.exists()


@pytest.mark.parametrize("fault", ["unread_at_init", "rewritten_since_init"])
def test_a_direct_roots_fragment_queue_init_did_not_take_over_outlives_the_decided_restore(tmp_path, monkeypatch,
                                                                                          fault):
    """Queue init that could not read the retired fragment hands nothing over and never removes it: the decided
    restore releases only bytes it was handed (not a fragment rewritten since), and the next generation reads the
    fragment and releases it."""
    queue, workers, _saved = _saved_generation(tmp_path, monkeypatch)
    fragment = tmp_path / "state" / "direct_roots.json"
    fragment.write_text(json.dumps({"roots": []}), encoding="utf-8")
    with monkeypatch.context() as patch:
        if fault == "unread_at_init":
            _unreadable(patch, fragment)
        queue.init(tmp_path)
    if fault == "unread_at_init":
        assert "read" not in queue.PRIOR_DIRECT_ROOTS
    else:
        fragment.write_text(json.dumps({"roots": [], "incomplete": False}), encoding="utf-8")
    assert queue.restore_pending_from_snapshot() == 1 and fragment.exists()
    _restored_by_the_next_generation(queue, workers, tmp_path)
    assert not fragment.exists()


def test_a_revival_in_the_same_process_restores_what_a_stopped_wait_left_beside_rows_admitted_meanwhile(
        tmp_path, monkeypatch):
    """The supervisor revives in the same process after a stop ended its wait: a row the chat admitted meanwhile is
    live work, yet the saved queue no restore decided is still restored beside it, never skipped as already in hand."""
    queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH)
        assert queue.restore_pending_from_snapshot(waiting=lambda code, detail: False) is None
    queue.enqueue_task({"id": "new-row", "type": "task", "text": "synthetic work", "chat_id": 0})
    assert queue.persist_queue_snapshot(reason="new_row") is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    queue.init(tmp_path)
    assert queue.restore_pending_from_snapshot() == 1
    assert "new-row" in {row.get("id") for row in workers.PENDING}
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True


def test_an_embedded_snapshot_keeps_a_token_shaped_value_as_data(tmp_path, monkeypatch):
    """The form a process-ending door writes for an older body has no shared table: a value shaped like a reference
    in it is the task's own data, so the restore reads that document as it is, never as damage."""
    from ouroboros.queue_observation import read_saved_queue
    from supervisor.queue_snapshot import QUEUE_SNAPSHOT_SCHEMA_VERSION as version

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    token = {"$shared": "0" * 64}
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"_schema_version": version, "pending": [
        {"id": "kept", "task": {"id": "kept", "type": "task", "chat_id": 0, "text": "synthetic",
                                "metadata": {"value": token}}}],
        "running": []}), encoding="utf-8")
    found = read_saved_queue(tmp_path, schema_version=version)
    assert found.status == "ok" and found.document["pending"][0]["task"]["metadata"]["value"] == token


def test_a_damaged_file_repaired_while_its_copy_is_kept_is_read_afresh(tmp_path, monkeypatch):
    """A person repairs the damaged file while its copy is being kept: the repaired bytes are never replaced as a
    damaged, empty queue; the next look reads them."""
    from ouroboros import queue_observation
    from supervisor import queue_snapshot

    queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    queue.QUEUE_SNAPSHOT_PATH.write_bytes(b"{")
    real_copy = queue_observation.set_aside_damaged

    def repaired_meanwhile(root, raw):
        kept = real_copy(root, raw)
        queue.QUEUE_SNAPSHOT_PATH.write_bytes(saved)
        return kept

    monkeypatch.setattr(queue_observation, "set_aside_damaged", repaired_meanwhile)
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or True) == 1
    assert [code for code, _detail in told] == ["unreadable", "read"] and "it changed once state/" in told[0][1]
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True
    assert not queue_snapshot.saved_queue_unread()


@pytest.mark.parametrize("fact", ["panic_written", "panic_file_unread"])
def test_an_emergency_stop_that_comes_while_the_damaged_copy_is_kept_leaves_the_file(tmp_path, monkeypatch, fact):
    """A Panic fact that comes while a damaged file's copy is being kept (its input, or Panic's file the legacy import
    could not read) is decided before anything the look decided takes effect: the restore waits as for a damaged file
    whose Emergency Stop could not be confirmed, holds no work by any input, and every publication keeps the file; the
    kept copy is the only file written (#5136)."""
    from ouroboros import delegate_recovery, queue_observation
    from ouroboros.installation_stop import held_input, write_panic_input
    from supervisor import queue_snapshot

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    queue.QUEUE_SNAPSHOT_PATH.write_bytes(b"{")
    real_copy = queue_observation.set_aside_damaged

    def panic_meanwhile(root, raw):
        kept = real_copy(root, raw)
        if fact == "panic_written":
            write_panic_input(tmp_path)
        else:
            monkeypatch.setattr(delegate_recovery, "import_legacy_restart", lambda _root, *, look=None: "panic")
        return kept

    monkeypatch.setattr(queue_observation, "set_aside_damaged", panic_meanwhile)
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or False) is None
    assert [code for code, _detail in told] == ["damaged"] and held_input(tmp_path) is None
    assert queue_snapshot._RESTORE_FAILED[str(queue.QUEUE_SNAPSHOT_PATH.absolute())] == "damaged"
    assert queue.persist_queue_snapshot(reason="stop") is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == b"{"
    assert len(list(queue.QUEUE_SNAPSHOT_PATH.parent.glob("queue_snapshot.corrupt-*.json"))) == 1


def test_a_restore_that_raises_while_applying_keeps_the_snapshot_and_fails_a_waiting_boot(tmp_path, monkeypatch):
    """An apply that raised is never repaired by publishing what it left: the snapshot stays as it was, and a boot
    that waits fails its start with that cause instead of serving a queue it could not restore; a revival in the same
    process fails again rather than applying it twice, and the next process restores it."""
    from supervisor import queue_snapshot

    queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    with monkeypatch.context() as patch:
        patch.setattr(queue_snapshot, "_retain_snapshot_pending", lambda *a, **kw: 1 / 0)
        with pytest.raises(RuntimeError, match="could not be restored.*backup, keeping the current file"):
            queue.restore_pending_from_snapshot(waiting=lambda code, detail: True)
    with pytest.raises(RuntimeError, match="could not be restored earlier in this process"):  # no second application
        queue.restore_pending_from_snapshot(waiting=lambda code, detail: True)
    _stop(workers)
    assert queue.persist_queue_snapshot(reason="startup") is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    _restored_by_the_next_generation(queue, workers, tmp_path)


@pytest.mark.parametrize(("damaged", "cause"), [
    (b'{"pending": [{"id": "lost", "task": {"id": "lo', "JSONDecodeError"),
    (json.dumps({"_schema_version": 2, "work_stop_format": 2, "pending": None, "running": None}).encode(),
     "no list of queue rows in pending and running"),
    (json.dumps({"pending": [{"task": {"id": "revived", "chat_id": 1, "type": "chat"}}],
                 "running": [{"id": "", "task": {}}]}).encode(), "running row 1 has no task.id"),
    (json.dumps({"_schema_version": 2, "work_stop_format": "2", "$shared": [], "_snapshot_missing": True,
                 "pending": [{"id": "lost", "task": {"id": "lost"}}], "running": []}).encode(),
     "work_stop_format '2'; $shared []; _snapshot_missing True"),
    *[(json.dumps({"_schema_version": 2, "work_stop_format": stamp, "pending": [{"id": "lost", "task": {"id": "lost"}}],
                   "running": []}).encode(), f"work_stop_format {stamp!r}") for stamp in (True, 2.0)],
], ids=["truncated", "our_stamp_without_lanes", "unaddressable_running", "our_stamp_with_foreign_keys",
        "stop_format_true", "stop_format_2.0"])
def test_damaged_saved_bytes_are_kept_aside_exactly_before_the_snapshot_is_replaced(tmp_path, monkeypatch, damaged,
                                                                                    cause):
    """Bytes that are no queue document, read twice the same, with no Emergency Stop waiting: an exact copy is kept
    beside the snapshot first, then the boot replaces it and goes on; the copy is named for the start's notice. Our
    own stamp over a shape no writer saved, or a stop format no writer stamps (JSON ``true`` or ``2.0``, equal to an
    integer only in Python), is such bytes, never an empty queue or a legacy one to convert (#5136)."""
    from ouroboros import queue_observation
    from supervisor import queue_snapshot

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    queue.QUEUE_SNAPSHOT_PATH.write_bytes(damaged)
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or True) == 0
    (copy,) = queue.QUEUE_SNAPSHOT_PATH.parent.glob("queue_snapshot.corrupt-*.json")
    assert copy.read_bytes() == damaged and [code for code, _detail in told] == ["set_aside"]
    assert told[0][1].startswith(f"state/{copy.name}; state/queue_snapshot.json: {cause}")
    assert json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text(encoding="utf-8"))["pending"] == []
    assert not queue_snapshot.saved_queue_unread()


def test_the_damage_warning_is_written_once_in_main_before_replacement_on_an_unbound_install(tmp_path, monkeypatch):
    """A failed canonical append keeps the original and reuses the one copy. On retry the warning lands in the
    real Main history even if the live transport fails after its durable append."""
    from ouroboros import dialogue_store, queue_observation, server_boot
    from ouroboros.server_liveness import BootDocument
    from supervisor import message_bus

    q, state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "control_in_copy", lambda path, field: (True, None) if field == "owner_chat_id" else (False, None))
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    path = q.QUEUE_SNAPSHOT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{")
    dialogue_store.ensure(tmp_path)
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    bridge = message_bus.LocalChatBridge({})
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    delivered, appends = [], []
    def disconnected(chat_id, *_a, **_kw):
        delivered.append(chat_id)
        raise OSError("no live consumer")
    monkeypatch.setattr(bridge, "send_message", disconnected)
    append = dialogue_store.append

    def fail_first(root, stream, row, **kw):
        if row.get("notice", {}).get("code") == "saved_queue_set_aside":
            assert path.read_bytes() == b"{"
            (kept,) = path.parent.glob("queue_snapshot.corrupt-*.json")
            assert kept.read_bytes() == b"{"
            appends.append(row["ts"])
            if len(appends) == 1:
                raise OSError("dialogue store temporarily read-only")
        return append(root, stream, row, **kw)

    monkeypatch.setattr(dialogue_store, "append", fail_first)
    doc = BootDocument()
    doc.step_started("startup:queue_restore")
    waiting = server_boot.SavedQueueWait([time.monotonic(), {}, time.thread_time(), None], lambda: False, doc,
                                        drive_root=tmp_path)
    looks = []

    def retry(code, detail):
        looks.append(code)
        if len(looks) > 4:
            pytest.fail(f"warning retries did not converge: {looks}")
        return waiting(code, detail)

    assert q.restore_pending_from_snapshot(waiting=retry) == 0
    assert len(appends) == 2 and appends[0] == appends[1] and delivered.count(1) >= 1
    (warning,) = [entry.row for entry in dialogue_store.iter_rows(tmp_path, "chat")
                  if entry.row.get("notice", {}).get("code") == "saved_queue_set_aside"]
    (kept,) = path.parent.glob("queue_snapshot.corrupt-*.json")
    assert warning["chat_id"] == 1 and warning["direction"] == "system"
    assert kept.name in warning["notice"]["details"] and "will not return" in warning["text"]
    assert json.loads(path.read_bytes())["pending"] == []


def test_a_restore_without_a_wait_replaces_no_damaged_file_main_was_not_warned_of(tmp_path, monkeypatch):
    """#5136: a restore with no wait has no one to put the loss warning in Main: it keeps the damaged bytes' copy and
    the file itself, every publication keeps that file, and a boot that warns replaces it."""
    from ouroboros import queue_observation
    from supervisor import queue_snapshot

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    path = queue.QUEUE_SNAPSHOT_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"{")
    assert queue.restore_pending_from_snapshot() == 0
    (copy,) = path.parent.glob("queue_snapshot.corrupt-*.json")
    assert copy.read_bytes() == b"{" and queue_snapshot._RESTORE_FAILED[str(path.absolute())] == "unreported"
    assert queue.persist_queue_snapshot(reason="startup") is None and path.read_bytes() == b"{"
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or True) == 0
    assert [code for code, _detail in told] == ["set_aside"] and json.loads(path.read_bytes())["pending"] == []
    assert not queue_snapshot.saved_queue_unread()


@pytest.mark.parametrize("found", [
    "damaged_under_panic", "newer_unconvertible", {"pending": {"rows": []}}, {"records": [{"id": "lost"}]},
    {"pending": None, "running": None}, {"work_stop_format": 99, "pending": [], "running": []},
    {"_schema_version": 2, "work_stop_format": 3, "pending": [], "running": []}],
    ids=["damaged_under_panic", "newer_unconvertible", "newer_pending_map", "newer_records", "newer_null_lanes",
         "newer_stop_format", "our_stamp_newer_stop_format"])
def test_a_snapshot_no_restore_may_replace_is_left_as_it_is(tmp_path, monkeypatch, found):
    """Damaged bytes while an Emergency Stop waits unreceived, or a newer format, by either stamp, in a shape this
    version cannot read (no lane it reads is no empty queue, a stop format it does not read is no legacy one) or
    convert: nothing is copied or replaced, and every publication keeps the file. A newer format in the shape this
    version reads is restored as it is."""
    from ouroboros import queue_observation
    from ouroboros.installation_stop import write_panic_input
    from supervisor import queue_snapshot

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    if found == "damaged_under_panic":
        write_panic_input(tmp_path)
        kept = b"{"
    elif found == "newer_unconvertible":  # a later version's unstamped stop facts whose conversion fails here
        kept = json.dumps({"_schema_version": 99, "pending": [], "running": []}).encode()
    else:
        kept = json.dumps({"_schema_version": 9, "work_stop_format": 2, **found}).encode()
    queue.QUEUE_SNAPSHOT_PATH.write_bytes(kept)
    with monkeypatch.context() as patch:
        if found == "newer_unconvertible":
            patch.setattr(queue_snapshot, "normalize_for_restore", lambda *a: {}["a later stop fact"])
        assert queue.restore_pending_from_snapshot() == 0
    key = str(queue.QUEUE_SNAPSHOT_PATH.absolute())
    assert queue_snapshot._RESTORE_FAILED[key] == ("damaged" if found == "damaged_under_panic" else "newer")
    assert queue.persist_queue_snapshot(reason="startup") is None and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == kept
    assert not list(queue.QUEUE_SNAPSHOT_PATH.parent.glob("queue_snapshot.corrupt-*"))
    if found != "damaged_under_panic":
        queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"_schema_version": 99, "pending": [], "running": []}),
                                             encoding="utf-8")
        assert queue.restore_pending_from_snapshot() == 0 and key not in queue_snapshot._RESTORE_FAILED


@pytest.mark.parametrize("found", [
    [], {"records": [{"id": "lost"}]}, {"pending": None, "running": None}, {"pending": []},
    {"work_stop_format": True, "pending": [], "running": []}, "absence_unconfirmed",
    {"pending": [{"task": {"id": "named", "metadata": {"ref": {"$shared": "a" * 64}}}}], "running": [], "$shared": {}}],
    ids=["array", "records", "null_lanes", "one_lane", "stop_format_true", "absence_unconfirmed", "unresolved_shared"])
def test_a_publication_before_the_restore_keeps_what_the_restore_would_not_read_as_empty(tmp_path, monkeypatch, found):
    """Before any restore, a process holding no work never replaces what that restore would wait on or copy aside as
    an empty queue: valid JSON in no form a writer saved, a shared reference at a writer's position its own table does
    not answer, or a read that found nothing while the file is there. A confirmed absence and the writers' empty form
    name no work (#5136)."""
    from supervisor import queue_snapshot

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    path = queue.QUEUE_SNAPSHOT_PATH
    kept = json.dumps({"pending": [], "running": []} if found == "absence_unconfirmed" else found).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(kept)
    with monkeypatch.context() as patch:
        if found == "absence_unconfirmed":
            _unreadable(patch, path, FileNotFoundError(2, "a read that found nothing"))
        assert queue_snapshot.snapshot_names_work(path) is True
        with pytest.raises((OSError, ValueError)):  # a reader proving absence gets no proof either
            queue_snapshot.snapshot_names_work(path, require_readable=True)
        assert queue.persist_queue_snapshot(reason="stop") is None
    assert path.read_bytes() == kept
    assert queue_snapshot.snapshot_names_work(path) is (found != "absence_unconfirmed")
    path.unlink()
    assert queue_snapshot.snapshot_names_work(path) is False
    assert queue_snapshot.snapshot_names_work(path, require_readable=True) is False


def test_a_newer_snapshot_in_the_form_every_writer_saved_restores_its_rows(tmp_path, monkeypatch):
    """The positive control: a later version's stamp over both lanes as lists of rows, in a stop format this version
    reads, is read as it is, and the saved Pause it holds is restored for Resume."""
    queue, _workers, saved = _saved_generation(tmp_path, monkeypatch)
    document = json.loads(saved)
    assert (document["_schema_version"], document["work_stop_format"]) == (2, 2) and document["pending"]
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({**document, "_schema_version": 9}), encoding="utf-8")
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or True) == 1
    assert told == [("read", "")] and queue.resume_budget_paused_task("saved-root")["ok"] is True


def test_an_unanswered_legacy_shared_reference_does_not_prove_damage(tmp_path, monkeypatch):
    from ouroboros import queue_observation
    from supervisor import queue_snapshot

    q, _workers, original = _saved_generation(tmp_path, monkeypatch)
    saved = json.loads(original)
    saved["$shared"] = {}
    saved["pending"][0]["task"]["metadata"] = {"value": {"$shared": "0" * 64}}
    original = json.dumps(saved).encode()
    q.QUEUE_SNAPSHOT_PATH.write_bytes(original)
    told = []
    assert q.restore_pending_from_snapshot(waiting=lambda code, detail: told.append((code, detail)) or False) is None
    assert [code for code, _ in told] == ["ambiguous"] and queue_snapshot.saved_queue_unread()
    assert q.persist_queue_snapshot(reason="startup") is None and q.QUEUE_SNAPSHOT_PATH.read_bytes() == original
    assert not list(q.QUEUE_SNAPSHOT_PATH.parent.glob("queue_snapshot.corrupt-*.json"))
    assert queue_observation.load_queue_document(tmp_path) == {"_snapshot_invalid": True}


@pytest.mark.parametrize("found", [
    {}, {"corrupt": 1}, {"restart_intent": {"status": "accepted"}},
    {"running": 5}, {"pending": "bad", "running": []}, {"pending": [], "running": [1]},
    {"$shared": "bad", "pending": [], "running": []}, {"_snapshot_missing": True},
    {"pending": [], "running": [], "_snapshot_invalid": False}],
    ids=["empty_object", "foreign_object", "intent_without_lanes", "running_number", "pending_text",
         "running_not_rows", "shared_not_map", "missing_mark", "invalid_mark"])
def test_an_unstamped_snapshot_out_of_its_writers_form_is_unknown_to_a_passive_reader(tmp_path, found):
    """An unstamped document with no lane or malformed shape is unknown to passive readers; a projection
    naming one valid lane, with a pending row without its task, is read as before (#5136)."""
    from ouroboros.queue_observation import load_queue_document

    path = tmp_path / "state" / "queue_snapshot.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(found), encoding="utf-8")
    assert load_queue_document(tmp_path) == {"_snapshot_invalid": True}
    path.write_text(json.dumps({"pending": [{"id": "queued"}], "restart_intent": {"status": "accepted"}}),
                    encoding="utf-8")
    read = load_queue_document(tmp_path)
    assert read["pending"] == [{"id": "queued"}] and read["restart_intent"] == {"status": "accepted"}
    path.write_text('{"running": []}', encoding="utf-8")
    assert load_queue_document(tmp_path)["running"] == []


@pytest.mark.parametrize("heartbeats", ["list", "map"])
def test_a_certificate_out_of_its_writers_form_dates_nothing(tmp_path, monkeypatch, heartbeats):
    """``queue.alive`` naming the snapshot's generation at a fresh time with heartbeats that are no map neither
    fails the start nor proves that snapshot fresh: readers find it uncertified, and the restore treats its rows as
    stale. The writer's map, the positive control, still proves it fresh."""
    from ouroboros.queue_observation import load_queue_document, queue_stamp, read_saved_queue
    from ouroboros.task_status import queue_snapshot_observation
    from ouroboros.utils import utc_now_iso

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    certified, now, ts = heartbeats == "map", time.time(), utc_now_iso()
    queue.QUEUE_SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    queue.QUEUE_SNAPSHOT_PATH.write_text(json.dumps({"_schema_version": 2, "work_stop_format": 2, "generation": "g",
        "pending": [], "running": [{"id": "r1", "started_at": now,
                                   "task": {"id": "r1", "type": "task", "chat_id": 0}}]}))
    (queue.QUEUE_SNAPSHOT_PATH.parent / "queue.alive").write_text(json.dumps(
        {"generation": "g", "ts": ts, "heartbeats": {"r1": now} if certified else [123]}))
    found = read_saved_queue(tmp_path, schema_version=2)
    assert found.status == "ok" and queue_stamp(found.document, boot=True).get("ts") == (ts if certified else None)
    assert queue_snapshot_observation(load_queue_document(tmp_path))["fresh"] is certified
    told = []
    assert queue.restore_pending_from_snapshot(waiting=lambda *said: told.append(said) or True) == 0
    log = tmp_path / "logs" / "supervisor.jsonl"
    stale = log.exists() and "queue_restore_snapshot_timestamp_invalid" in log.read_text(encoding="utf-8")
    assert told == [("read", "")] and stale is not certified


@pytest.mark.parametrize("door", ["kill_workers", "publication", "update_quiesce", "rollback_aborted"])
def test_a_stop_before_the_queue_restore_keeps_every_saved_pause_for_resume(tmp_path, monkeypatch, door):
    """#1952: a generation that stops before its supervisor restored the queue holds no work of its own
    (a stop door during the boot, Update or Rollback pressed then, a boot without a provider); no
    publication of it may replace the saved snapshot with that emptiness, so the next generation
    restores the saved Pause and the owner's Resume finds it. An aborted door readmits writers;
    this early in startup the boot itself will start the pool.
    Once a generation restored the queue, an emptied queue is published as before."""
    from ouroboros import process_custody
    from ouroboros.gateway import control
    from ouroboros.tools import services
    from supervisor import git_ops, queue_snapshot

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    _parked(tmp_path, monkeypatch, task_id="saved-root")

    def saved_ids():
        return [row["id"] for row in json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())["pending"]]

    def shutdown():
        workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                             stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)

    def stop():
        if door == "kill_workers":
            shutdown()
        elif door == "publication":
            assert queue.persist_queue_snapshot(reason="pre_restart_exit") is None
        elif door == "update_quiesce":  # the Update door's pool stop, then the restart exit's shutdown
            assert workers.kill_workers_for_update(result_reason="Owner requested update") == []
            shutdown()
        else:  # the Rollback door closes writer admission, then the checkout switch fails
            monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path, raising=False)
            monkeypatch.setattr(services, "kill_all_services", lambda *_a, **_k: [])
            monkeypatch.setattr(process_custody, "quiesce_custodied_services", lambda *_a, **_k: (True, []))
            started = []
            monkeypatch.setattr(workers, "BOOT_POOL_STARTED", False)
            monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **kw: started.append(kw) or True)
            try:
                assert control._quiesce_repo_writers("manual_rollback") == []
                assert workers.repo_writer_admission_closed() == "managed_update:manual_rollback"
                control._respawn_workers_after_failed_update()
                assert not workers.repo_writer_admission_closed(), "the aborted door readmits writers"
            finally:
                workers.open_repo_writer_admission()
            assert started == [], "the first load still belongs to this boot"

    shutdown()
    assert saved_ids() == ["saved-root"]  # generation A stopped with its saved Pause
    workers.PENDING[:] = []
    queue.init(tmp_path)  # generation B: fresh maps, nothing published, nothing restored
    stop()
    assert saved_ids() == ["saved-root"], "an unrestored empty queue never replaces the saved one"
    queue.init(tmp_path)  # generation C restores it
    assert queue.restore_pending_from_snapshot() == 1
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True
    workers.PENDING[:] = []  # its work ended: an emptied queue it restored is published
    assert queue.persist_queue_snapshot(reason="test") is True and saved_ids() == []


@pytest.mark.parametrize("door", ["kill_workers", "publication"])
def test_a_stop_before_the_restore_keeps_a_snapshot_whose_only_debt_is_park_activity(tmp_path, monkeypatch, door):
    """A task can settle while its park's unwritten Activity is all its saved snapshot still owes: a generation that
    stops before its restore keeps that snapshot too, and the generation that restores it writes the event once."""
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import queue_publication

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    event = {"ts": "2026-12-03T00:00:00Z", "type": "budget_scope_paused", "task_id": "settled-park",
             "pause_id": "pause-1", "pause_source": "worker_event", "park_grant_id": "", "park_state": "paused",
             "chat_id": 0, "event_id": "budget_scope_paused:settled-park:pause-1::worker_event"}
    with queue._queue_lock:
        queue_publication.stage_park_activity(event, "")
    assert queue.persist_queue_snapshot(reason="test") is True

    def saved():
        return json.loads(queue.QUEUE_SNAPSHOT_PATH.read_text())

    assert saved()["pending"] == [] and [receipt["event"] for receipt in saved()["park_activity"]] == [event]
    queue.init(tmp_path)  # generation B: nothing restored, nothing of its own
    if door == "kill_workers":
        workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                             stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)
    else:
        assert queue.persist_queue_snapshot(reason="pre_restart_exit") is None
    assert [receipt["event"] for receipt in saved()["park_activity"]] == [event], "an unrestored stop keeps the debt"
    queue.init(tmp_path)  # generation C restores it
    assert queue.restore_pending_from_snapshot() == 0
    assert [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
            if e.get("event_id") == event["event_id"]] == [event]
    assert queue.persist_queue_snapshot(reason="test") is True and "park_activity" not in saved()


@pytest.mark.parametrize("boundary", ["stopped_during_the_restore", "snapshot_unreadable_at_the_restore"])
def test_a_restore_that_did_not_finish_grants_no_custody_of_the_saved_queue(tmp_path, monkeypatch, boundary):
    """The saved queue passes into this process's custody only when a restore read it and decided every
    row: a stop while another thread restores it (rows not adopted yet), or a restore that could not
    read it (a transient error), leaves the snapshot to the next generation, whose Resume finds it."""
    import threading

    from supervisor import queue_snapshot
    from ouroboros import delegate_recovery

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    monkeypatch.setattr(queue_snapshot, "_RESTORED", set())
    _parked(tmp_path, monkeypatch, task_id="saved-root")
    assert queue.persist_queue_snapshot(reason="test") is True
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    workers.PENDING[:] = []
    queue.init(tmp_path)  # the next generation, before its restore

    def stop():
        workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                             stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)

    if boundary == "stopped_during_the_restore":
        entered, release = threading.Event(), threading.Event()
        real_door = delegate_recovery.boot_door

        class Stopped(BaseException):
            pass

        def held(root, **kwargs):
            if threading.current_thread().name == "restore":
                entered.set()
                assert release.wait(10)
                raise Stopped()  # the process exits before any row is adopted
            return real_door(root, **kwargs)

        monkeypatch.setattr(delegate_recovery, "boot_door", held)

        def restore():
            try:
                queue.restore_pending_from_snapshot()
            except Stopped:
                pass

        thread = threading.Thread(target=restore, name="restore")
        thread.start()
        try:
            assert entered.wait(10)
            stop()
        finally:
            release.set()
            thread.join(10)
        monkeypatch.setattr(delegate_recovery, "boot_door", real_door)
    else:
        with monkeypatch.context() as patch:
            _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH)
            assert queue.restore_pending_from_snapshot() == 0
        stop()
    assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    queue_snapshot._RESTORED.clear()
    queue_snapshot._RESTORE_FAILED.clear()
    queue.init(tmp_path)  # the following generation
    assert queue.restore_pending_from_snapshot() == 1
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True


@pytest.mark.parametrize(("read_failure", "orphan"), [
    pytest.param(False, False, id='read-no_direct_turn'),
    pytest.param(True, True, id='unreadable-caught_direct_turn'),
])
def test_an_unread_snapshot_keeps_a_caught_direct_turn_for_the_restore_that_reads_it(tmp_path, monkeypatch, orphan,
                                                                                    read_failure):
    """A restore that cannot read the snapshot decides nothing, not even a direct turn the stop caught: settling it
    would consume the boot's return transaction and publish a partial queue over the saved one (#5136). The boot's
    next stop and startup publication keep the snapshot; the generation that reads it settles the turn, which
    queue init hands over again from its durable record, and the owner's Resume finds the saved Pause."""
    from supervisor import queue_snapshot
    from tests.test_direct_roots_adoption import TID, _crashed_turn, _next_generation

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="saved-root")
    assert queue.persist_queue_snapshot(reason="seed") is True
    if orphan:
        _crashed_turn(tmp_path)  # a durable direct execution owner naming the ended process
        _next_generation(monkeypatch, tmp_path)
    workers.PENDING.clear()
    queue.init(tmp_path)  # the next generation discovers the caught direct turn
    assert (TID in queue.PRIOR_DIRECT_ROOTS.get("task_ids", [])) is orphan
    saved, fenced = queue.QUEUE_SNAPSHOT_PATH.read_bytes(), []
    with monkeypatch.context() as patch:
        if read_failure:
            _unreadable(patch, queue.QUEUE_SNAPSHOT_PATH, OSError(5, "a transient read error"))
        queue.restore_pending_from_snapshot(terminalized=fenced)
    if read_failure:
        assert fenced == [], "an unread snapshot settles nothing"
        _stop(workers)
        queue.persist_queue_snapshot(reason="startup")
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
        workers.PENDING.clear()
        queue_snapshot._RESTORED.clear()
        queue_snapshot._RESTORE_FAILED.clear()
        queue.init(tmp_path)  # the following generation hands the caught turn over again
        assert (TID in queue.PRIOR_DIRECT_ROOTS.get("task_ids", [])) is orphan
        assert queue.restore_pending_from_snapshot(terminalized=fenced) == 1
    assert (TID in fenced) is orphan, "the caught direct turn goes to cancellation custody once the queue is read"
    _stop(workers)
    queue.persist_queue_snapshot(reason="startup")
    workers.PENDING.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(tmp_path)  # the following generation
    assert queue.restore_pending_from_snapshot() == 1
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True


def test_a_continue_before_the_restore_waits_and_the_saved_queue_survives(tmp_path, monkeypatch):
    """A Continue admits a successor into this process's queue; before the process took the saved
    queue into custody that publication would replace it, and the restore that follows skips a
    queue already holding work. The Continue is refused as retryable instead; after the restore the
    same press is admitted and the saved Pause still resumes."""
    from supervisor.continuation_admission import admit_continuation
    from tests.test_owner_continue import NONCE, _interrupted

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    _parked(tmp_path, monkeypatch, task_id="saved-root")
    workers.kill_workers(force=True, terminal_status="cancelled", result_reason="Server shutdown.",
                         stop_source="server_shutdown", retain_saved_work=True, preserve_pending=True)
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    workers.PENDING[:] = []
    queue.init(tmp_path)  # the next generation serves its UI before its restore
    _interrupted(tmp_path, "pred-1")
    assert admit_continuation("pred-1", action_nonce=NONCE) == {"ok": False, "error": "queue_not_restored"}
    assert not workers.PENDING and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert queue.restore_pending_from_snapshot() >= 1
    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted.get("ok") is True, admitted
    assert queue.resume_budget_paused_task("saved-root")["ok"] is True


def test_a_continue_before_the_restore_keeps_a_snapshot_whose_only_debt_is_park_activity(tmp_path, monkeypatch):
    """A Continue would publish its successor over a saved snapshot whose only debt is an unwritten park event. It
    waits for the restore like any other press, while readiness still reads that snapshot as holding no live work;
    the restore writes the event once and the same press is admitted."""
    from ouroboros.utils import iter_jsonl_objects
    from supervisor import queue_publication
    from supervisor.continuation_admission import admit_continuation
    from supervisor.queue_snapshot import saved_queue_unowned
    from tests.test_owner_continue import NONCE, _interrupted

    queue, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 5.0)
    event = {"ts": "2026-12-03T00:00:00Z", "type": "budget_scope_paused", "task_id": "settled-park",
             "pause_id": "pause-1", "pause_source": "worker_event", "park_grant_id": "", "park_state": "paused",
             "chat_id": 0, "event_id": "budget_scope_paused:settled-park:pause-1::worker_event"}
    with queue._queue_lock:
        queue_publication.stage_park_activity(event, "")
    assert queue.persist_queue_snapshot(reason="test") is True
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    queue.init(tmp_path)  # the next generation serves its UI before its restore
    _interrupted(tmp_path, "pred-1")
    assert saved_queue_unowned() is False  # no live work: readiness and the other readers are unchanged
    assert admit_continuation("pred-1", action_nonce=NONCE) == {"ok": False, "error": "queue_not_restored"}
    assert not workers.PENDING and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert queue.restore_pending_from_snapshot() == 0
    assert [e for e in iter_jsonl_objects(tmp_path / "logs" / "events.jsonl")
            if e.get("event_id") == event["event_id"]] == [event]
    admitted = admit_continuation("pred-1", action_nonce=NONCE)
    assert admitted.get("ok") is True, admitted


def test_a_ticket_minted_for_a_saved_pausing_row_names_the_grant_it_observed(tmp_path, monkeypatch):
    """A RUNNING row whose PAUSING checkpoint landed before its park event is parked with a source-only ticket. Like
    a live ticket, it names the grant of the row it observed, the empty one here, and the snapshot keeps that
    identity: a grant recorded later never becomes this park's (an older ticket without it still reads the row)."""
    from ouroboros import budget_pause
    from ouroboros.queue_observation import load_queue_document
    from supervisor.restart_retention import park_saved_pause
    from tests._budget_pause_exact_helpers import _pause

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pause(tmp_path, monkeypatch, task_id="minted")
    budget_pause.end_dispatch_fence("minted")
    row = budget_pause.budget_pause_row(tmp_path, "minted")
    assert row["state"] == budget_pause.STATE_PAUSING and not (row.get("grant") or {}).get("grant_id")
    task = {"id": "minted", "type": "task", "chat_id": 0, "root_task_id": "minted",
            "_park_confirmation_grant": "named-by-an-older-carrier"}
    parked = park_saved_pause(task, 1, tmp_path, pause_source="kill_workers")
    assert isinstance(parked["_park_confirmation"], str) and parked["_park_confirmation"]
    assert parked["_park_confirmation_grant"] == ""
    workers.PENDING.append(parked)
    assert queue.persist_queue_snapshot(reason="test") is True
    (saved,) = load_queue_document(tmp_path, fresh=True)["pending"]
    assert (saved["task"]["_park_confirmation"], saved["task"]["_park_confirmation_grant"]) == (
        parked["_park_confirmation"], "")


@pytest.mark.parametrize("consume_first", [True, False])
@pytest.mark.parametrize("successor_proof", ["launcher_waitpid", "direct_spawn_successor", "windows_direct_parent_handle"])
def test_only_the_preparing_boot_or_its_acknowledged_successor_can_read_the_original_queue_returns(
        tmp_path, monkeypatch, consume_first, successor_proof):
    import os

    from ouroboros import delegate_recovery as dr
    from supervisor import queue_snapshot
    from supervisor import restart_retention as rr

    root = tmp_path / "data"
    monkeypatch.setattr(queue_snapshot, "saved_queue_undecided", lambda: False)
    monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: None)  # cold /restart before workers.init
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    names = {"task_ids": ["kept"], "return_ids": ["kept"], "queue_ids": ["queued"]}
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "before")
    rr.prepare_restart_returns(root, {}, [], transaction_id="boot")
    dr._write_restart_transaction(root, {**dr.active_restart_transaction(root), **names})
    assert restart_returns.unrestored_returns(root) == {}, "a prepared transaction does not lend names"
    assert dr.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "waiting")
    dr.receive_restart_return(root)
    observed = dr.restart_queue_source(root)
    rr.prepare_restart_returns(root, {}, [], transaction_id="aborted-update")
    assert dr.restart_queue_source(root) == observed, "the original door survives a failed apply in this process"
    owner = dr.prepare_owner_restart(root, carried=restart_returns.unrestored_returns(root))
    link = {key: observed[key] for key in ("transaction_id", "supervisor_pid", "prepared_at")}
    assert owner["carried_from"] == link and owner["task_ids"] == []  # no copied return names
    with monkeypatch.context() as other:
        other.setattr(dr, "_PROCESS_GENERATION", "cold")
        assert dr.restart_queue_source(root) == {}, "no ACK means the cold process cannot borrow old work"
    if consume_first:
        restart_returns.consume_return_transaction(root, observed)  # the intervening restore commits its own observed proof
        assert dr.restart_queue_source(root) == {}
        spent = dr._read_restart_transaction(root, observed["transaction_id"])
        assert dr.restart_handoff_source(root, spent)["task_ids"] == ["kept"]
    assert not dr.active_restart_transaction(root).get("returns_restored_at"), "not the transaction the restore read"
    assert dr.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
    acked = dr.active_restart_transaction(root)
    dr._write_restart_transaction(root, {**acked, "ack_source": successor_proof})
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "successor")
    real_successor_is_current = dr.spawned_successor_is_current
    if successor_proof != "launcher_waitpid":
        monkeypatch.setattr(dr, "spawned_successor_is_current", lambda row: False)
        assert dr.restart_queue_source(root) == {}, "the next physical successor must match its own ACK"
        monkeypatch.setattr(dr, "spawned_successor_is_current", lambda row: row["transaction_id"] == owner["transaction_id"])
    fresh = dr.restart_queue_source(root)
    if consume_first:
        assert fresh == {}, "the acknowledged wrapper did not name any independent work"
        assert dr.restart_handoff_source(root, spent) == {}, "a distinct successor did not rename the spent handoff"
    if not consume_first:
        assert fresh == observed
        with monkeypatch.context() as unread:
            _unreadable(unread, dr._restart_transaction_path(root, "boot"))
            assert dr.restart_queue_source(root) == {}, "the unread source cannot grant replacement names"
            with pytest.raises(OSError):
                dr.restart_receipt(root)
            rr.prepare_restart_returns(root, {}, [], transaction_id="another-update")
        assert dr.active_restart_transaction(root)["carried_from"] == link, "two held boots keep one original source"
        assert dr.acknowledge_observed_restart_exit(root, supervisor_pid=os.getpid(), exit_code=42)
        monkeypatch.setattr(dr, "_PROCESS_GENERATION", "third-start")
        monkeypatch.setattr(dr, "spawned_successor_is_current", real_successor_is_current)
        assert dr.restart_queue_source(root) == observed


@pytest.mark.parametrize(("published", "stamp_gap"), [(False, False), (True, False), (True, True)])
def test_a_second_update_cannot_make_restore_spend_the_wrong_queue_receipt(tmp_path, monkeypatch, published, stamp_gap):
    from ouroboros import delegate_recovery as dr, delegate_restart_records as records
    from supervisor import queue_snapshot, restart_retention as rr
    from supervisor.events_budget import budget_hold_fact
    from tests.test_restart_saved_work import _ack, _working_run

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _working_run(tmp_path, workers, "kept")
    assert rr.prepare_restart_returns(tmp_path, workers.RUNNING, [], transaction_id="original") == {"kept"}
    assert queue.persist_queue_snapshot(reason="first_stop") is True
    _ack(tmp_path, "original")
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    dr.receive_restart_return(tmp_path)
    kept = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    workers.RUNNING.clear()
    queue_snapshot._RESTORED.clear()
    queue.init(tmp_path, restore_owed=True)
    publish = queue_snapshot._publish_restored
    read, gap = records.read, []

    def read_stamp(root, transaction_id, **kwargs):
        if gap == ["owed"] and transaction_id == "original":
            gap.append("unread")
            raise OSError("fixture: the post-publication restart receipt is temporarily unreadable")
        return read(root, transaction_id, **kwargs)

    monkeypatch.setattr(records, "read", read_stamp)

    def competing_update():
        rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="update")
        before = dr._read_restart_transaction(tmp_path, "original")
        assert before["status"] == "return_bound" and not before.get("returns_restored_at")
        result = publish() if published else False
        if result and stamp_gap:
            gap.append("owed")
        return result

    monkeypatch.setattr(queue_snapshot, "_publish_restored", competing_update)
    if published:
        waits = []
        assert queue.restore_pending_from_snapshot(waiting=lambda code, detail: waits.append(code) or True) == 1
        assert waits == (["read", "restart_record"] if stamp_gap else ["read"])
        assert gap == (["owed", "unread"] if stamp_gap else [])
        (successor,) = workers.PENDING
        assert successor["id"] == "kept" and budget_hold_fact(successor) is None
        after = dr._read_restart_transaction(tmp_path, "original")
        assert after["status"] == "normal_exit_acknowledged" and after["returns_restored_at"]
    else:
        with pytest.raises(RuntimeError, match="could not be restored"):
            queue.restore_pending_from_snapshot(waiting=lambda code, detail: True)
        after = dr._read_restart_transaction(tmp_path, "original")
        assert after["status"] == "return_bound" and not after.get("returns_restored_at")
        assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == kept
    assert dr.active_restart_transaction(tmp_path)["transaction_id"] == "update"
    assert not dr.active_restart_transaction(tmp_path).get("returns_restored_at")


def test_an_owner_restart_door_the_boot_inherited_survives_a_door_this_process_prepares(tmp_path, monkeypatch):
    """The predecessor's owner Restart door still decides the restore's holds behind a door this process prepared
    while the saved queue was unread, and the restore consumes that very door (#5136)."""
    from ouroboros import delegate_recovery as dr
    from supervisor import queue_snapshot
    from supervisor import restart_retention as rr

    monkeypatch.setattr(queue_snapshot, "saved_queue_undecided", lambda: True)
    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "previous-process")
        inherited = dr.prepare_owner_restart(tmp_path)
    assert dr.pending_owner_restart(tmp_path)["transaction_id"] == inherited["transaction_id"]
    rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="refused-update")
    assert dr.pending_owner_restart(tmp_path)["transaction_id"] == inherited["transaction_id"]
    with monkeypatch.context() as other:
        other.setattr(dr, "_PROCESS_GENERATION", "another-process")
        assert dr.pending_owner_restart(tmp_path)["transaction_id"] == inherited["transaction_id"]
        assert dr.restart_queue_source(tmp_path) == {}, "a restriction survives with no ACK; permission does not"
        dr.consume_owner_restart(tmp_path, inherited)
        assert dr.pending_owner_restart(tmp_path) == {}


@pytest.mark.parametrize(("handover", "first_miss"), [
    *(pytest.param(door, "", id=door) for door in ("same-boot", "quit", "crash", "update", "update-unconfirmed")),
    pytest.param("quit", "active", id="quit-first-pointer-enoent"),
    pytest.param("same-boot", "first", id="same-boot-first-record-enoent"),
])
@pytest.mark.parametrize("first_transport", ["launcher", "exec"])
def test_an_unread_queue_can_use_its_received_return_only_in_that_boot_or_a_proved_successor(
        tmp_path, monkeypatch, handover, first_transport, first_miss):
    import os

    from ouroboros import delegate_recovery as dr, server_boot, server_entrypoint
    from ouroboros.cancel_intents import has_active_intent
    from ouroboros.task_results import STATUS_RUNNING, STATUS_SCHEDULED, write_task_result
    from supervisor import queue_snapshot as qs, restart_retention as rr
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact
    from supervisor.task_admission import SEED_RETURN
    from tests._worker_recovery_helpers import _queued
    from tests.test_restart_saved_work import _working_run

    q, state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_kw: 5.0)
    monkeypatch.setenv("OUROBOROS_RESTART_RECEIVER_GENERATION", "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "initial")
    _working_run(tmp_path, workers, "work")
    _parked(tmp_path, monkeypatch, task_id="paused")
    write_task_result(tmp_path, "queued", STATUS_SCHEDULED, chat_id=0)
    workers.PENDING.append(_queued("queued", root_task_id="queued"))
    write_task_result(tmp_path, "seed", STATUS_RUNNING, chat_id=1, task_attempt=1, _is_direct_chat=True)
    workers.RUNNING["seed"] = {"attempt": 1, "worker_id": 7, "task": {
        "id": "seed", "type": "task", "chat_id": 1, "root_task_id": "seed", "_attempt": 1,
        "_is_direct_chat": True, "_project_scope_none": True, "text": "synthetic opening"}}
    ledger = q.reconstruct_task_cost
    monkeypatch.setattr(q, "reconstruct_task_cost", lambda tid, *a, **kw:
                        {"cost_accounting_status": "available", "total_rounds": 0}
                        if tid == "seed" else ledger(tid, *a, **kw))
    assert rr.prepare_restart_returns(tmp_path, workers.RUNNING, workers.PENDING,
                                      transaction_id="first") == {"work", "seed"}
    assert set(rr.retain_saved_running(workers.RUNNING, (), tmp_path)) == {"work", "seed"}
    assert q.publish_queue_snapshot(reason="pre_restart_exit") is True
    saved = q.QUEUE_SNAPSHOT_PATH.read_bytes()
    if first_transport == "exec":
        monkeypatch.setattr(dr, "IS_WINDOWS", False)  # same PID across two synthetic POSIX exec images
        assert dr.arm_active_planned_restart_transaction(tmp_path) == "first"
    else:
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)

    def boot(generation):
        workers.PENDING.clear()
        workers.RUNNING.clear()
        qs._RESTORED.clear()
        qs._RESTORE_FAILED.clear()
        server_entrypoint.release_admission_for_tests()
        monkeypatch.setattr(dr, "_PROCESS_GENERATION", generation)
        server_entrypoint.admit_data_root(tmp_path, wait_sec=0)  # the real pre-serving entrance; no application is run
        assert not server_boot.restart_proof_refusal(tmp_path)  # ...and its receipt, as main() takes it before serving
        q.init(tmp_path, restore_owed=True)

    with monkeypatch.context() as fault:
        if first_miss:
            missed = []
            path = dr._restart_transaction_path(tmp_path, first_miss)
            read_text = pathlib.Path.read_text

            def miss_once(self, *args, **kwargs):
                if self == path and not missed:
                    missed.append(self)
                    raise FileNotFoundError(2, "the handoff is momentarily unreadable", str(self))
                return read_text(self, *args, **kwargs)

            fault.setattr(pathlib.Path, "read_text", miss_once)
        boot("waiting")
        if first_miss:
            assert missed == [path]
    received = dr._read_restart_transaction(tmp_path, "first")
    with monkeypatch.context() as fault:
        _unreadable(fault, q.QUEUE_SNAPSHOT_PATH)
        assert q.restore_pending_from_snapshot(waiting=lambda _code, _detail: False) is None
        if handover.startswith("update"):
            rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="second")
            assert dr.active_restart_transaction(tmp_path)["carried_from"]["transaction_id"] == "first"
            if handover == "update":
                assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
        elif handover == "quit":
            assert q.publish_queue_snapshot(reason="shutdown") is None
        # Crash is deliberately no hook, no second preparation and no write.
    assert q.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    if handover != "same-boot":
        boot("readable")
    returns = handover in {"same-boot", "update"}
    fenced = []
    assert q.restore_pending_from_snapshot(terminalized=fenced, waiting=lambda code, _detail: code == "read") == 3 + returns
    rows = {task["id"]: task for task in workers.PENDING}
    assert set(rows) == {"work", "paused", "queued"} | ({"seed"} if returns else set())
    receipt = dr._read_restart_transaction(tmp_path, "first")
    assert received["status"] == "return_bound" and not received.get("returns_restored_at")
    assert receipt["status"] == ("normal_exit_acknowledged" if returns else "return_bound")
    assert receipt["ack_source"] == ("direct_exec_successor" if first_transport == "exec" else "launcher_waitpid")
    assert receipt["exit_code"] == 42 and receipt["exit_acknowledged_at"] == received["exit_acknowledged_at"]
    assert bool(receipt.get("returns_restored_at")) is returns
    assert dr.restart_queue_source(tmp_path) == {}, "reading the handed-over queue cannot revive its forwarding door"
    assert rows["paused"]["_budget_pause"]["exact_continuation"] and not rows["paused"].get("_budget_pause_resume")
    assert q.resume_budget_paused_task("paused")["exact_continuation"]
    recovery = rows["work"]["_working_recovery"]
    assert rows["work"]["_attempt"] == 2 and recovery["from_attempt"] == 1 and recovery["source_ref"]
    if returns:
        assert not fenced and budget_hold_fact(rows["work"]) is None and budget_hold_fact(rows["queued"]) is None
        assert rows["seed"][SEED_RETURN] == {"source_task_id": "seed", "from_attempt": 1, "cause": "restart"}
    else:
        assert fenced == ["seed"] and has_active_intent(tmp_path, "seed", strict=True)
        assert {budget_hold_fact(rows[tid])["reason"] for tid in ("work", "queued")} == {HOLD_SAVED_WORK}
        assert q.resume_budget_paused_task("work")["ok"] and rows["work"]["_working_recovery"] == recovery


@pytest.mark.parametrize("unreadable", ["active", "first"])
@pytest.mark.parametrize("transport", ["launcher", "exec"])
def test_restart_admission_refuses_enoent_if_the_receipt_is_still_present(tmp_path, monkeypatch, unreadable, transport):
    import errno
    import os

    from ouroboros import delegate_recovery as dr, server_boot, server_entrypoint
    from supervisor.restart_retention import prepare_restart_returns

    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    prepare_restart_returns(tmp_path, {}, [], transaction_id="first")
    if transport == "exec":
        monkeypatch.setattr(dr, "IS_WINDOWS", False)
        assert dr.arm_active_planned_restart_transaction(tmp_path) == "first"
    else:
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    row = dr._restart_transaction_path(tmp_path, "first")
    unreadable_path = dr._restart_transaction_path(tmp_path, unreadable)
    before = row.read_bytes()
    server_entrypoint.release_admission_for_tests()
    try:
        with monkeypatch.context() as fault:
            _unreadable(fault, unreadable_path, FileNotFoundError(errno.ENOENT, "false miss"))
            assert server_entrypoint.admit_data_root(tmp_path, wait_sec=0), "the lock alone: Panic's duties come first"
            refusal = server_boot.restart_proof_refusal(tmp_path)  # main() then exits 2
        expected = FileExistsError(errno.EEXIST, "path present after failed read", str(unreadable_path))
        assert refusal.startswith("Restart return could not be received before serving") and str(expected) in refusal
        assert row.read_bytes() == before
        if transport == "exec":
            assert os.environ[dr.PLANNED_RESTART_TRANSACTION_ENV] == "first"
    finally:
        server_entrypoint.release_admission_for_tests()


def _restore_target(monkeypatch, *, legacy=False, deferred=False):
    """The synthetic commit used by the Restore fixtures, including its restart receipt reader."""
    from ouroboros import store_switch
    from tests._workspace_git import stub_switch_target

    changes = {}
    if legacy:
        changes["ouroboros/delegate_restart_records.py"] = None
    if deferred:
        changes["ouroboros/store.py"] = None
    stub_switch_target(monkeypatch, changes)
    read, probes = store_switch.read_target_files, []

    def files(repo, sha, paths):
        assert sha == "a" * 40
        result = read(repo, sha, paths)
        probes.extend(result)
        return result

    monkeypatch.setattr(store_switch, "read_target_files", files)
    return probes


@pytest.mark.parametrize("door", ["restore", "restore-after-abort", "restart", "inline-restore", "inline-owner-guard",
                                  "inline-unapplied", "inline-unknown", "inline-later-door", "inline-after-look"])
def test_restore_does_not_lend_an_unspent_named_wait_or_delegated_handoff_to_its_successor(tmp_path, monkeypatch, door):
    import os

    from ouroboros import delegate_custody, delegate_recovery as dr, owner_wait, server_boot, server_entrypoint, store_switch
    from ouroboros.gateway import control
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor import git_ops, queue_snapshot, restart_retention as rr
    from supervisor.events_budget import budget_hold_fact
    from tests._budget_pause_exact_helpers import _loop_ctx
    from tests.test_delegate_plural_recovery import add_holder, reserve, task_and_context

    monkeypatch.setenv("OUROBOROS_RESTART_RECEIVER_GENERATION", "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "initial")
    monkeypatch.setattr(queue_snapshot, "saved_queue_undecided", lambda: True)
    inline = door.startswith("inline-")
    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    tx_id = dr.prepare_owner_restart(tmp_path)["transaction_id"] if door == "inline-owner-guard" else "first"
    task, _ = task_and_context(tmp_path)
    write_task_result(tmp_path, task["id"], STATUS_RUNNING, chat_id=0)
    add_holder(tmp_path, task, "saved-leaf")
    task["_working_recovery"] = {}  # startup does not probe an engine for a successor with saved cognition
    assert reserve(tmp_path, task, cause=dr.CAUSE_PLANNED_SELF_RESTART, restart_transaction_id=tx_id)
    write_task_result(tmp_path, "question", STATUS_RUNNING, chat_id=0)
    ctx, loop = _loop_ctx(tmp_path, "question")
    wait = owner_wait.checkpoint_owner_wait(ctx, loop.messages, {}, {}, 1, [], set())
    owner_wait.set_owner_wait(tmp_path, "question", {**wait, "state": "waiting"})
    parked = {"id": "question", "type": "task", "chat_id": 1, "_attempt": 1,
              "_owner_wait_resume": {**wait, "restart_transaction_id": tx_id}}
    queued = {"id": "queued", "type": "task", "chat_id": 0, "_attempt": 1, "admitted_dispatch": "none"}
    rr.prepare_restart_returns(tmp_path, {}, [queued] if door == "inline-after-look" else [], transaction_id=tx_id,
                               owner_wait_ids={"question", task["id"]})
    if inline:
        workers.PENDING.append(parked)
        if door == "inline-after-look":
            workers.PENDING.append(queued)
        assert queue.publish_queue_snapshot(reason="pre_restart_exit") is True
        workers.PENDING.clear()
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)

    def boot(generation):
        server_entrypoint.release_admission_for_tests()
        monkeypatch.setattr(dr, "_PROCESS_GENERATION", generation)
        server_entrypoint.admit_data_root(tmp_path, wait_sec=0)  # same path with or without model settings
        assert not server_boot.restart_proof_refusal(tmp_path)

    boot("waiting")
    assert owner_wait.restore_owner_wait_allowed(tmp_path, parked, strict=True)
    monkeypatch.setattr(delegate_custody, "reconcile_task_runs", lambda *_a, **_kw: None)
    if door == "inline-restore":  # check assignment of an already pre-adopted row, before a veto can hide the bug
        assert dr.pre_adopt_planned_handoffs(tmp_path, [task]) == {task["id"]}
        assert dr.planned_handoff_resume_allowed(tmp_path, task)
    if door in {"restart", "restore-after-abort"}:
        rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="second")
        assert owner_wait.restore_owner_wait_allowed(tmp_path, parked, strict=True), "the same waiting boot keeps its proof"
    if door == "restart":
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    else:
        restarted = []
        monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
        monkeypatch.setattr(git_ops, "git_capture", lambda *_a, **_kw: (0, "a" * 40, ""))
        monkeypatch.setattr(control, "_body_refusal", lambda: {})
        monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
        monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")  # no Git in this switch fixture
        monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal", lambda *_a, **_k: "")  # synthetic SHA, no real tree
        monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
        monkeypatch.setattr(control, "_quiesce_repo_writers",
                            lambda reason: workers.close_repo_writer_admission(f"managed_update:{reason}") or [])
        monkeypatch.setattr(control, "_respawn_workers_after_failed_update", workers.open_repo_writer_admission)
        _restore_target(monkeypatch)
        monkeypatch.setattr(store_switch.HistoryHandoff, "resume_inline", lambda *_a: None)

        def switch(*_a, **_kw):
            if door == "inline-unapplied" or restarted:
                return store_switch.UnappliedSwitch(False, "synthetic pre-checkout refusal", False)
            if door in {"inline-unknown", "inline-after-look"}:
                raise OSError("synthetic unknown checkout outcome")
            return True, "synthetic reset", False

        monkeypatch.setattr(store_switch, "switch_or_reset", switch)

        def request_restart():
            restarted.append(True)
            # The old launcher's real ACK seam sees exit 42 even though Restore itself was non-returning.
            assert not dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
            return not inline

        def restore():
            return control.rollback_through_door("previous", door="ui_rollback", request_restart=request_restart)

        if not inline:
            status, payload = restore()
            assert status == 200 and payload["restarting"] and restarted == [True]
        elif door == "inline-after-look":
            queue.init(tmp_path, restore_owed=True)
            envelopes = queue_snapshot._saved_envelope_rows

            def restore_during_envelope_read(*args):
                assert queue_snapshot.saved_return_basis(tmp_path)["transaction_id"] == tx_id
                with pytest.raises(OSError, match="unknown checkout outcome"):
                    restore()
                return envelopes(*args)

            monkeypatch.setattr(queue_snapshot, "_saved_envelope_rows", restore_during_envelope_read)
            assert queue.restore_pending_from_snapshot() == 2
            assert {row["id"] for row in workers.PENDING} == {"question", "queued"}
            assert all(budget_hold_fact(row) for row in workers.PENDING)
            rr.prepare_restart_returns(tmp_path, {}, list(workers.PENDING), transaction_id="later")
            assert not dr.active_restart_transaction(tmp_path).get("queue_ids")
        else:
            saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
            queue.init(tmp_path, restore_owed=True)
            with monkeypatch.context() as fault:
                _unreadable(fault, queue.QUEUE_SNAPSHOT_PATH)

                def on_queue_read_wait(code, detail):
                    if code != "unreadable":
                        return code == "read"
                    assert detail.startswith("state/queue_snapshot.json:")
                    if door == "inline-unknown":
                        with pytest.raises(OSError, match="unknown checkout outcome"):
                            restore()
                    else:
                        status, payload = restore()
                        if door == "inline-unapplied":
                            assert status == 409 and payload == {
                                "error": "synthetic pre-checkout refusal", "reason": "restore_not_applied",
                                "outcome": "not_applied",
                            }
                        else:
                            assert status == 200 and payload["status"] == "restart_required"
                    if door == "inline-later-door":
                        assert workers._repo_writer_gate_reason == "managed_update:manual_rollback"
                        status, payload = restore()  # the second Restore cannot bring back the first proof
                        assert status == 409 and payload == {
                            "error": "synthetic pre-checkout refusal", "reason": "restore_not_applied",
                            "outcome": "not_applied",
                        }
                        assert not workers._repo_writer_gate_reason  # simulate the abort's writer readmission
                        rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="later")
                        assert "carried_from" not in dr.active_restart_transaction(tmp_path)
                    fault.undo()
                    assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
                    return True

                assert queue.restore_pending_from_snapshot(waiting=on_queue_read_wait) == 1
            (retained,) = workers.PENDING
            assert retained["id"] == "question"
            if door == "inline-unapplied":
                assert retained["_owner_wait_resume"]["wait_id"] == wait["wait_id"] and not budget_hold_fact(retained)
            else:
                assert budget_hold_fact(retained)  # saved for Resume, not dropped or left runnable
            if door == "inline-restore":
                assert not dr.planned_handoff_resume_allowed(tmp_path, task)
    if not inline:
        boot("next")
    named = dr._read_restart_transaction(tmp_path, tx_id)
    assert named["exit_code"] == 42 and named["ack_source"] == "launcher_waitpid"
    if inline and door != "inline-unapplied":
        assert named["status"] == "return_bound" and not named.get("returns_restored_at")  # even old readers decline
    authorized = door in {"restart", "inline-unapplied"}
    assert bool(dr.restart_queue_source(tmp_path)) is (door == "restart")
    assert owner_wait.restore_owner_wait_allowed(tmp_path, parked) is authorized
    assert owner_wait.restore_owner_wait_allowed(tmp_path, parked, strict=True) is authorized
    if authorized:
        path = dr._path(tmp_path, task["id"])
        held = path.read_bytes()
        monkeypatch.setenv(dr.PLANNED_RESTART_TRANSACTION_ENV, "unrelated")
        with monkeypatch.context() as fault:
            _unreadable(fault, active_path(tmp_path))
            with pytest.raises(OSError):
                dr.pre_adopt_planned_handoffs(tmp_path, [task])
            assert path.read_bytes() == held and os.environ[dr.PLANNED_RESTART_TRANSACTION_ENV] == "unrelated"
        monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV)
    assert dr.pre_adopt_planned_handoffs(tmp_path, [task]) == ({task["id"]} if authorized else set())
    assert dr.planned_handoff_resume_allowed(tmp_path, task) is authorized
    if not authorized:
        assert dr._read(tmp_path, task["id"])["status"] == "vetoed"


@pytest.mark.parametrize("failure", ["unapplied", "probe-timeout", "reset-unknown", "deferred", "restart-refused"])
def test_saved_queue_can_finish_in_the_same_boot_after_the_restore_door_settles(tmp_path, monkeypatch, failure):
    import os
    import subprocess

    from ouroboros import delegate_recovery as dr, store_switch
    from ouroboros.gateway import control
    from supervisor import git_ops

    queue, _workers, saved = _saved_generation(tmp_path, monkeypatch)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "outgoing")
        inherited = dr.prepare_owner_restart(tmp_path)
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    dr.receive_restart_return(tmp_path)
    old_pointer = active_path(tmp_path).read_bytes()
    queue.init(tmp_path, restore_owed=True)
    restarted, respawned = [], []
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "git_capture", lambda *_a, **_kw: (0, "a" * 40, ""))
    monkeypatch.setattr(control, "_body_refusal", lambda: {})
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal", lambda *_a, **_k: "")  # synthetic SHA, no real tree
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _reason: [])
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: respawned.append(True))
    _restore_target(monkeypatch, deferred=failure == "deferred")
    monkeypatch.setattr(store_switch.HistoryHandoff, "prepare", lambda *_: "")
    monkeypatch.setattr(store_switch, "_hand_off_stores", lambda *_: "")
    monkeypatch.setattr(store_switch, "_prepare_remote_switch", lambda *_: None)

    qualify = store_switch.target_readers

    def reset_probe(root, repo, sha, observed=None, **kwargs):
        if observed is not None:  # only the recheck runs under the receipt hold
            assert observed.sha == sha
            with pytest.raises(OSError, match="Restore has not settled"):
                dr.restart_receipt(tmp_path)
            if failure == "probe-timeout":
                raise subprocess.TimeoutExpired(["git", "cat-file"], 30)
        return qualify(root, repo, sha, observed, **kwargs)

    def reset(*_a, **_kw):
        assert failure != "deferred", "the next generation owns this checkout"
        if failure == "unapplied":
            return store_switch.UnappliedCheckout(False, "rescue did not complete")  # wrapped by real switch_or_reset
        if failure == "reset-unknown":
            raise OSError("the only reset's result is unknown")
        return True, "checkout applied"

    def ask_restart():
        restarted.append(True)
        assert not dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
        return False

    monkeypatch.setattr(store_switch, "target_readers", reset_probe)
    monkeypatch.setattr(git_ops, "rollback_to_version", reset)
    if failure in {"probe-timeout", "reset-unknown"}:
        with pytest.raises(subprocess.TimeoutExpired if failure == "probe-timeout" else OSError):
            control.rollback_through_door("previous", door="ui_rollback", request_restart=ask_restart)
    else:
        status, payload = control.rollback_through_door("previous", door="ui_rollback", request_restart=ask_restart)
        # A refusal proved before any checkout effect does not require a restart.
        assert status == (409 if failure == "unapplied" else 200), payload
        if failure == "unapplied":
            assert (payload["reason"], payload["outcome"]) == ("restore_not_applied", "not_applied")
        if status == 200:
            assert payload["status"] == "restart_required" and payload["switch_deferred"] is (failure == "deferred")
    unapplied = failure in {"unapplied", "probe-timeout"}
    assert respawned == ([True] if unapplied else [])
    assert restarted == ([True] if failure in {"deferred", "restart-refused"} else [])
    assert queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert store_switch.no_switch_intent(tmp_path) is (failure != "deferred")
    facts = dr.restart_receipt(tmp_path)
    if unapplied:
        assert active_path(tmp_path).read_bytes() == old_pointer
        assert facts["returns"]["transaction_id"] == facts["restriction"]["transaction_id"] == inherited["transaction_id"]
    else:
        assert facts["returns"] == {} and restart_returns.unrestored_returns(tmp_path).get("carried_from") is None
        assert facts["restriction"]["generation"] == "legacy" and not facts["restriction"]["task_ids"]
    assert queue.restore_pending_from_snapshot(waiting=lambda code, _detail: code == "read") == 1
    assert queue.resume_budget_paused_task("saved-root")["ok"]


@pytest.mark.parametrize(("fault", "legacy", "intent"), [
    ("active", False, False), ("carried", True, False), ("previous-pointer", False, False),
    ("active", False, True), ("guard-write-unknown", False, False),
], ids=["active-read", "carried-owner-read", "pointer-bytes-read", "switch-intent", "unknown-guard-publication"])
def test_restore_receipt_fault_before_checkout_respects_writer_readmission(tmp_path, monkeypatch, fault, legacy, intent):
    import os

    from ouroboros import delegate_recovery as dr, delegate_restart_records as records, store_switch
    from ouroboros.gateway import control
    from supervisor import git_ops, restart_retention, update_merge

    _queue, workers, saved = _saved_generation(tmp_path, monkeypatch)
    monkeypatch.setenv(records.RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "outgoing")
        prior = dr.prepare_owner_restart(tmp_path)
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    dr.receive_restart_return(tmp_path)
    pointer = active_path(tmp_path)
    if fault == "carried":
        assert restart_returns.prepare_forwarding_owner_restart(tmp_path)["carried_owner_restart"] == prior["transaction_id"]
    if fault == "previous-pointer":
        pointer.write_bytes(b"{damaged pointer")  # this path falls back to preserving its exact raw bytes
    before = pointer.read_bytes()
    receipt = records.transaction_path(tmp_path, prior["transaction_id"])
    prior_bytes = receipt.read_bytes()

    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd: (0, "a" * 40, ""))
    _restore_target(monkeypatch, legacy=legacy)
    monkeypatch.setattr(control, "_body_refusal", lambda: {})
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal", lambda *_a, **_k: "")  # synthetic SHA, no real tree
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    monkeypatch.setattr(store_switch, "switch_or_reset", lambda *_a, **_kw: pytest.fail("no checkout started"))
    monkeypatch.setattr(workers, "_repo_writer_gate_reason", "")
    monkeypatch.setattr(workers, "BOOT_POOL_STARTED", True)
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
    pool, handoff = [], []
    monkeypatch.setattr(workers, "ensure_worker_pool_started", lambda **kw: pool.append(kw))
    monkeypatch.setattr(restart_retention, "recover_aborted_update", lambda *_: handoff.append(True) or True)

    def quiesce(reason):
        workers.close_repo_writer_admission(f"managed_update:{reason}")
        if intent:
            store_switch.record_switch_intent(tmp_path, target_sha="a" * 40, target_ref="previous",
                                             reason="ui_rollback", door="ui_rollback")
        return []

    monkeypatch.setattr(control, "_quiesce_repo_writers", quiesce)
    with monkeypatch.context() as broken:
        if fault == "previous-pointer":
            read_bytes = pathlib.Path.read_bytes

            def read(path):
                if path == pointer:
                    raise PermissionError("cannot read the malformed pointer for undo")
                return read_bytes(path)

            broken.setattr(pathlib.Path, "read_bytes", read)
        elif fault == "guard-write-unknown":
            write = records.atomic_write_json

            def lost_ack(path, row, **kwargs):
                write(path, row, **kwargs)
                if path == pointer:
                    _unreadable(broken, pointer)
                    raise OSError("publication acknowledgement lost")

            broken.setattr(records, "atomic_write_json", lost_ack)
        else:
            _unreadable(broken, receipt if fault == "carried" else pointer)

        def restore():
            return control.rollback_through_door("previous", door="ui_rollback",
                                                 request_restart=lambda: pytest.fail("no restart requested"))

        if fault == "guard-write-unknown":
            with pytest.raises(OSError):
                restore()
        else:
            status, payload = restore()
            assert (status, payload.get("reason"), payload.get("outcome")) == (
                409, "restore_restart_receipt_unavailable", "not_applied")
            assert not payload.get("restart_required") and "rescue" not in payload and "keep_branch" not in payload
    assert (pointer.read_bytes() == before) is (fault != "guard-write-unknown")
    assert receipt.read_bytes() == prior_bytes and _queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    readmitted = not intent and fault != "guard-write-unknown"
    assert workers._repo_writer_gate_reason == ("" if readmitted else "managed_update:manual_rollback")
    assert pool == ([{"allow_disabled_restart": True}] if readmitted else [])
    assert handoff == ([True] if readmitted else [])


@pytest.mark.parametrize("fault", ["locked", "lost_write", "landed_write"])
def test_a_direct_successor_keeps_its_token_until_its_receipt_is_known(tmp_path, monkeypatch, fault):
    """A direct exec successor spends its one-shot token on a known outcome only. A proof its publisher still locks,
    or a receipt write that did not land, refuses this start with the token and the row kept, for the next look; a
    write that landed though the call failed is the receipt a strict read then finds (#5136)."""
    import os

    from ouroboros import delegate_recovery as dr
    from ouroboros import platform_layer, server_boot
    from supervisor.restart_retention import prepare_restart_returns

    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.setenv(dr.PLANNED_RESTART_TRANSACTION_ENV, "")  # recorded, so the token armed below is undone
    monkeypatch.setattr(dr, "IS_WINDOWS", False)  # same PID across two synthetic POSIX exec images
    prepare_restart_returns(tmp_path, {}, [], transaction_id="first")
    assert dr.arm_active_planned_restart_transaction(tmp_path) == "first"
    path = dr._restart_transaction_path(tmp_path, "first")
    before, write = path.read_bytes(), dr.atomic_write_json

    def interrupted(target, *args, **kwargs):
        if target != path:
            return write(target, *args, **kwargs)
        if fault == "landed_write":
            write(target, *args, **kwargs)
        raise OSError(5, "fixture: the receipt write's outcome is unknown", str(target))

    with monkeypatch.context() as patch:
        if fault == "locked":
            patch.setattr(platform_layer, "acquire_exclusive_file_lock", lambda *_a, **_kw: None)
        else:
            patch.setattr(dr, "atomic_write_json", interrupted)
        refusal = server_boot.restart_proof_refusal(tmp_path)
    if fault != "landed_write":
        assert refusal.startswith("Restart return could not be received before serving")
        assert ("still locked" in refusal) is (fault == "locked")
        assert path.read_bytes() == before and os.environ[dr.PLANNED_RESTART_TRANSACTION_ENV] == "first"
        refusal = server_boot.restart_proof_refusal(tmp_path)  # an explicit test-only retry of pre-serve receipt
    assert refusal == "" and not os.environ.get(dr.PLANNED_RESTART_TRANSACTION_ENV)
    row = dr._read_restart_transaction(tmp_path, "first")
    assert (row["status"], row["ack_source"], row["exit_code"]) == ("return_bound", "direct_exec_successor", 42)


@pytest.mark.parametrize("transport", ["exec", "spawn", "windows"])
def test_direct_boot_retries_a_single_restart_read_without_repeating_panic_duties(tmp_path, monkeypatch, transport):
    import os

    from ouroboros import (delegate_recovery as dr, installation_stop, platform_layer, process_custody,
                           process_scope, remote_stops, server_boot, server_entrypoint)
    from supervisor.restart_retention import prepare_restart_returns

    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.setenv(dr.PLANNED_RESTART_TRANSACTION_ENV, "first")
    monkeypatch.setattr(dr, "IS_WINDOWS", transport == "windows")
    prepare_restart_returns(tmp_path, {}, [], transaction_id="first", owner_wait_ids={"named"})
    row = dr.active_restart_transaction(tmp_path)
    if transport != "exec":  # a portable simulation: no handles or processes are opened
        row["supervisor_pid"] += 1  # this is not a same-PID exec
        if transport == "spawn":
            row["direct_spawn_successor"] = {"pid": os.getpid(), "purpose": "server_restart_fallback", "scope": "daemon"}
            monkeypatch.setattr(process_custody, "_fingerprint_matches", lambda _entry, *, require_measured: require_measured)
        else:
            row.update(supervisor_birth="parent", successor_pid=os.getpid(), successor_birth="successor")
            monkeypatch.setattr(dr, "_restart_parent", {"pid": row["supervisor_pid"], "birth": "parent", "exit_code": 42})
            monkeypatch.setattr(platform_layer, "process_start_time", lambda _pid: "successor")
        # The synthetic parent published the successor and its own matching pointer.
        dr._write_restart_transaction(tmp_path, row)
        dr.atomic_write_json(active_path(tmp_path), {
            key: row[key] for key in ("transaction_id", "supervisor_pid", "prepared_at")})
    calls = []
    path, read_text = dr._restart_transaction_path(tmp_path, "first"), pathlib.Path.read_text

    def read_once_busy(self, *args, **kwargs):
        if self == path and "read" not in calls:
            calls.append("read")
            raise PermissionError(13, "fixture: a single sharing violation", str(self))
        return read_text(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_once_busy)
    monkeypatch.setattr(process_scope, "initialize_installation_scope", lambda _root: calls.append("scope"))
    monkeypatch.setattr(installation_stop, "installation_panic", lambda _root, *, strict: True)
    monkeypatch.setattr(remote_stops, "close_forwards", lambda _root: calls.append("forwards") or {})
    server_entrypoint.release_admission_for_tests()
    try:
        assert server_entrypoint.admit_data_root(tmp_path, wait_sec=0)
        server_boot.prepare_process_scope(tmp_path)
        server_boot.prepare_process_scope(tmp_path)  # ASGI re-entry neither retries nor takes another proof
        assert calls == ["scope", "forwards", "read"]
        assert dr.PLANNED_RESTART_TRANSACTION_ENV not in os.environ
        received = dr.restart_queue_source(tmp_path)
        assert received["status"] == "return_bound" and received["task_ids"] == ["named"]
        assert received["ack_source"] == {"exec": "direct_exec_successor", "spawn": "direct_spawn_successor",
                                          "windows": dr.WINDOWS_PARENT_ACK}[transport]
    finally:
        server_entrypoint.release_admission_for_tests()


def test_a_door_record_one_read_fails_is_extended_never_rebuilt(tmp_path, monkeypatch):
    """A second Restart's door already holds the owner restriction and the carried source under its id. A read of it
    that fails names nothing and writes nothing; the next read extends the same record (#5136)."""
    from ouroboros import delegate_recovery as dr
    from supervisor import restart_retention as rr

    source = {"transaction_id": "older", "supervisor_pid": 1, "prepared_at": "2026-01-01T00:00:00+00:00"}
    door = dr.prepare_owner_restart(tmp_path, carried={"carried_owner_restart": "earlier", "carried_from": source})
    path = dr._restart_transaction_path(tmp_path, door["transaction_id"])
    before = path.read_bytes()
    with monkeypatch.context() as fault:
        _unreadable(fault, path, OSError(5, "fixture: a transient read error"))
        with pytest.raises(OSError, match="transient"):
            rr.prepare_restart_returns(tmp_path, {}, [], transaction_id=door["transaction_id"])
    assert path.read_bytes() == before
    rr.prepare_restart_returns(tmp_path, {}, [], transaction_id=door["transaction_id"], owner_wait_ids={"asked"})
    row = dr._read_restart_transaction(tmp_path, door["transaction_id"])
    assert (row["door"], row["carried_owner_restart"], row["carried_from"]) == ("owner_restart", "earlier", source)
    assert row["task_ids"] == ["asked"] and row["prepared_at"] == door["prepared_at"]


def test_a_spent_receipt_lends_nothing_more_through_its_link(tmp_path, monkeypatch):
    """A persisted spent forwarding receipt names no fresh return, even with a readable original behind it."""
    import os

    from ouroboros import delegate_recovery as dr

    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    original = dr.prepare_owner_restart(tmp_path)
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    link = {key: original[key] for key in ("transaction_id", "supervisor_pid", "prepared_at")}
    taken = dr.prepare_owner_restart(tmp_path, carried={"carried_from": link})
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "second-start")
    assert dr.restart_queue_source(tmp_path)["transaction_id"] == original["transaction_id"], "a readable link"
    restart_returns.consume_return_transaction(tmp_path, taken)  # the already landed handover was recorded on this receipt
    assert not dr._read_restart_transaction(tmp_path, original["transaction_id"]).get("returns_restored_at")
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "after-quit")
    assert dr.restart_queue_source(tmp_path) == {}, "a spent receipt lends nothing more, through its link neither"


@pytest.mark.parametrize("same_applier", [False, True])
def test_a_forwarding_door_keeps_its_reselected_names_only_for_the_same_applier(tmp_path, monkeypatch, same_applier):
    import os

    from ouroboros import delegate_recovery as dr, delegate_restart_records as records
    from supervisor import queue_snapshot, restart_returns as rr

    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setattr(queue_snapshot, "saved_queue_undecided", lambda: True)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "outgoing")

    def next_boot(generation):
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
        monkeypatch.setattr(dr, "_PROCESS_GENERATION", generation)
        dr.receive_restart_return(tmp_path)

    rr.record_named_returns(tmp_path, "first", extension_only=False, task_ids={"old", "omitted"})
    next_boot("waiting")
    original = dr.restart_receipt(tmp_path)["returns"]
    rr.record_named_returns(tmp_path, "second", extension_only=False, queue_ids={"old", "new"})
    wrapper = dr.active_restart_transaction(tmp_path)
    assert wrapper["carried_from"] == records.identity(original)
    with monkeypatch.context() as applier:
        if not same_applier:
            applier.setattr(dr, "_PROCESS_GENERATION", "elsewhere")
        restart_returns.consume_return_transaction(tmp_path, original)  # the restore finished during the second door's preparation
    next_boot("successor")
    spent = dr._read_restart_transaction(tmp_path, "first")
    assert not dr.restart_handoff_source(tmp_path, spent), "the old queue's publication does not reselect its names"
    expected = ["new", "old"] if same_applier else ["new"]
    assert dr.restart_queue_source(tmp_path)["queue_ids"] == expected  # never all the old names
    read = records.read
    with monkeypatch.context() as invalid:
        invalid.setattr(records, "read", lambda root, tid, **kw:
                        {**read(root, tid, **kw), "prepared_at": "other"} if tid == "first" else read(root, tid, **kw))
        facts = dr.restart_receipt(tmp_path)
        assert facts["returns"] == {} and facts["unproved"] == "first"
        assert restart_returns.unrestored_returns(tmp_path) == {"received_from": records.identity(wrapper)}, (
            "keep only the received door, never a queue offer or names from the mismatched source")
        assert not dr.restart_handoff_source(tmp_path, spent)

    rr.record_named_returns(tmp_path, "third", extension_only=False, queue_ids=set())
    assert dr.active_restart_transaction(tmp_path)["carried_from"] == records.identity(wrapper)
    next_boot("next")
    with monkeypatch.context() as unread:
        _unreadable(unread, records.transaction_path(tmp_path, "first"))
        with pytest.raises(OSError):
            dr.restart_receipt(tmp_path)
        assert restart_returns.unrestored_returns(tmp_path)["carried_from"] == records.identity(wrapper)
    returned = dr.restart_receipt(tmp_path)["returns"]
    assert (returned["transaction_id"], returned["queue_ids"]) == ("second", expected)
    restart_returns.consume_return_transaction(tmp_path, returned)
    assert dr.restart_queue_source(tmp_path) == {}, "only the exact source this handover used is spent"


def test_decided_queue_does_not_let_an_update_replace_an_unreadable_active_receipt(tmp_path, monkeypatch):
    from ouroboros import delegate_recovery as dr
    from supervisor import queue_snapshot as qs, restart_retention as rr

    queue, _, _ = _install_queue(tmp_path, monkeypatch)
    assert queue.restore_pending_from_snapshot() == 0 and qs.saved_queue_decision() is False
    old = dr.prepare_owner_restart(tmp_path)
    pointer = active_path(tmp_path)
    before = pointer.read_bytes()
    with monkeypatch.context() as fault:
        _unreadable(fault, pointer)
        with pytest.raises(OSError):
            rr.prepare_restart_returns(tmp_path, {}, [], transaction_id="update")
    assert pointer.read_bytes() == before
    assert dr.active_restart_transaction(tmp_path) == old
    assert not dr._restart_transaction_path(tmp_path, "update").exists()


@pytest.mark.parametrize("spent", [False, True])
def test_incomplete_cut_inherits_only_prior_names_it_could_not_choose(tmp_path, monkeypatch, spent):
    import os

    from ouroboros import delegate_recovery as dr
    from supervisor import queue_snapshot, restart_returns as rr
    from supervisor.restart_retention import prepare_restart_returns
    from tests._worker_recovery_helpers import _queued

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(queue_snapshot, "saved_queue_decision", lambda: True)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "original")
    rr.record_named_returns(tmp_path, "previous", extension_only=False, queue_ids={"seen-held", "not-yet-seen"})
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "restoring")
    dr.receive_restart_return(tmp_path)
    before = dr.restart_receipt(tmp_path)["returns"]
    workers.PENDING.extend((_queued("seen-held", _owner_hold={"reason": "owner"}), _queued("fresh")))
    prepare_restart_returns(tmp_path, {}, q.name_queue_returns(workers.PENDING), transaction_id="next")
    if spent:
        restart_returns.consume_return_transaction(tmp_path, before)
    assert "fresh" not in dr.restart_queue_source(tmp_path).get("queue_ids", ()), "only a proved exit adds new names"
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "successor")
    dr.receive_restart_return(tmp_path)
    assert dr.restart_queue_source(tmp_path)["queue_ids"] == ["fresh", "not-yet-seen"]


@pytest.mark.parametrize("compatible", [False, True], ids=["older-reader", "compatible-final-reader"])
@pytest.mark.parametrize("source_kind", ["unspent", "applied-after-cut", "applied-coalesced-after-cut"])
def test_replacement_does_not_inherit_quiz_approval_from_an_unread_queue(tmp_path, monkeypatch, compatible, source_kind):
    import os

    from ouroboros import delegate_recovery as dr, delegate_restart_records as records
    from supervisor import queue_snapshot as qs, restart_retention as retention, update_quiz_turn as quiz
    from supervisor.events_budget import budget_hold_fact
    from tests._worker_recovery_helpers import _queued

    q, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setenv(dr._RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "original")
    workers.PENDING.extend([_queued("ordinary"), _queued("withdrawn", metadata={quiz.WINDOW: 17})])

    def next_boot(generation):
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
        monkeypatch.setattr(dr, "_PROCESS_GENERATION", generation)
        dr.receive_restart_return(tmp_path)
        workers.PENDING.clear()
        qs._RESTORED.clear()
        qs._RESTORE_FAILED.clear()
        q.init(tmp_path, restore_owed=True)

    retention.prepare_restart_returns(tmp_path, {}, workers.PENDING, transaction_id="first", quiz_reader=True)
    assert q.publish_queue_snapshot(reason="pre_restart_exit") is True
    original_queue = q.QUEUE_SNAPSHOT_PATH.read_bytes()
    next_boot("waiting")
    if source_kind == "applied-coalesced-after-cut":
        # This receipt names neither row on its own, but its next reader inherits both.
        retention.prepare_restart_returns(tmp_path, {}, q.name_queue_returns(workers.PENDING),
                                          transaction_id="coalesced", quiz_reader=True)
        assert dr.active_restart_transaction(tmp_path)[records.QUIZ_RETURN_NAMES] == []
        next_boot("coalesced-receiver")
    original = dr.restart_queue_source(tmp_path)
    assert original["queue_ids"] == ["ordinary", "withdrawn"]
    with monkeypatch.context() as unread:
        _unreadable(unread, q.QUEUE_SNAPSHOT_PATH)
        assert q.restore_pending_from_snapshot(waiting=lambda *_: False) is None
        cut = q.name_queue_returns(workers.PENDING, update_return_id="second")
        assert cut.incomplete and not cut
    if applied_after_cut := source_kind != "unspent":
        assert q.restore_pending_from_snapshot() == 2
        applied = dr._read_restart_transaction(tmp_path, original["transaction_id"])
        assert applied["returns_restored_at"] and dr._received_here(applied)
        assert records.matches(qs.saved_return_basis(tmp_path), applied)
        assert records.quiz_return_names(applied) == {"withdrawn"}
    retention.prepare_restart_returns(tmp_path, {}, cut, transaction_id="second", quiz_reader=False)
    second = dr.active_restart_transaction(tmp_path)
    assert second["carried_from"] == records.identity(original)
    assert second["queue_return_seen"] == ["withdrawn"]  # visible to a legacy reader, before the next boot
    assert dr.restart_queue_source(tmp_path) == ({} if applied_after_cut else original)
    if compatible:
        retention.name_late_returns(tmp_path, "second", quiz_reader=True)
    else:
        # Rewriting the prepared receipt must not erase the exclusion even when the original is now spent.
        assert restart_returns.record_named_returns(tmp_path, "second", extension_only=True)
        assert dr.active_restart_transaction(tmp_path)["queue_return_seen"] == ["withdrawn"]
    if not applied_after_cut:
        assert q.QUEUE_SNAPSHOT_PATH.read_bytes() == original_queue
    next_boot("receiver")
    expected = {"ordinary", "withdrawn"} if compatible else {"ordinary"}
    assert set(dr.restart_queue_source(tmp_path)["queue_ids"]) == expected
    assert q.restore_pending_from_snapshot() == 2
    holds = {row["id"]: bool(budget_hold_fact(row)) for row in workers.PENDING}
    assert holds == {"ordinary": False, "withdrawn": not compatible}


def test_return_and_owner_hold_share_one_pointer_and_record(tmp_path, monkeypatch):
    import os

    from ouroboros import delegate_recovery as dr

    with monkeypatch.context() as previous:
        previous.setattr(dr, "_PROCESS_GENERATION", "prior")
        door = dr.prepare_owner_restart(tmp_path)
        assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    paths = [active_path(tmp_path), dr._restart_transaction_path(tmp_path, door["transaction_id"])]
    read, reads = pathlib.Path.read_text, []

    def observed(path, *args, **kwargs):
        if path in paths:
            assert path not in reads, "a second read could answer for another moment or fail"
            reads.append(path)
        return read(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", observed)
    facts = dr.restart_receipt(tmp_path)
    assert facts["returns"]["transaction_id"] == facts["restriction"]["transaction_id"] == door["transaction_id"]
    assert reads == paths


@pytest.mark.parametrize("outcome", ["applied", "unapplied", "unknown", "second-fence-fails", "modern-unreadable"])
def test_restore_fences_legacy_acks_referenced_by_saved_waits(tmp_path, monkeypatch, outcome):
    from ouroboros import delegate_recovery as dr, delegate_restart_records as records, store_switch
    from ouroboros.gateway import control
    from supervisor import git_ops

    monkeypatch.setenv(records.RECEIVER_ENV, "fixture")
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    paths, original = {}, {}
    for name in ("older-a", "older-b", "unreferenced"):
        row = {"schema": 1, "transaction_id": name, "supervisor_pid": 42, "prepared_at": name,
               "status": records.EXIT_ACK, "exit_code": 42, "returns_restored_at": "already spent",
               "task_ids": [name]}
        dr._write_restart_transaction(tmp_path, row)
        paths[name] = records.transaction_path(tmp_path, name)
        paths[name].write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
        original[name] = paths[name].read_bytes()
        if name != "unreferenced":
            workers.PENDING.append({"id": name, "type": "task", "chat_id": 0, "_attempt": 1,
                "_owner_wait_resume": {"restart_transaction_id": name, "wait_id": name}})
    assert q.publish_queue_snapshot(reason="pre_restart_exit") is True
    workers.PENDING.clear()  # providerless successor, no boot queue custody

    def git(cmd):
        assert cmd[1:3] == ["rev-parse", "--verify"]
        return 0, "a" * 40, ""

    probes = _restore_target(monkeypatch, legacy=outcome != "modern-unreadable")
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(git_ops, "git_capture", git)
    monkeypatch.setattr(control, "_body_refusal", lambda: {})
    monkeypatch.setattr(control, "_index_lock_precondition", lambda: None)
    monkeypatch.setattr(control, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr("supervisor.git_ops_rescue.ignored_transition_refusal", lambda *_a, **_k: "")  # synthetic SHA, no real tree
    monkeypatch.setattr(control, "_acquire_repo_mutation_lock", lambda: (None, None))
    monkeypatch.setattr(control, "_quiesce_repo_writers", lambda _reason: [])
    monkeypatch.setattr(control, "_respawn_workers_after_failed_update", lambda: None)
    calls = []

    def switch(*_args, **_kwargs):
        calls.append("checkout")
        for name, path in paths.items():
            row = json.loads(path.read_bytes())
            # 433b9002 owner_wait checks this directly, without the active pointer or spend stamp.
            older_grant = row.get("status") == records.EXIT_ACK and name in row.get("task_ids", ())
            assert older_grant == (name == "unreferenced" or outcome == "modern-unreadable")
        if outcome == "unapplied":
            return store_switch.UnappliedSwitch(False, "fixture refused before checkout", False)
        if outcome == "unknown":
            raise OSError("checkout outcome unknown")
        return True, "fixture checkout", False

    monkeypatch.setattr(store_switch, "switch_or_reset", switch)
    if outcome == "second-fence-fails":
        write = records.atomic_write_json

        def lost_ack(path, row, **kwargs):
            write(path, row, **kwargs)
            if path == paths["older-b"]:
                raise OSError("fixture lost second fence acknowledgement after rename")

        monkeypatch.setattr(records, "atomic_write_json", lost_ack)
    if outcome == "modern-unreadable":
        _unreadable(monkeypatch, q.QUEUE_SNAPSHOT_PATH)
    if outcome == "unknown":
        with pytest.raises(OSError, match="checkout outcome unknown"):
            control.rollback_through_door("previous", door="ui_rollback", request_restart=lambda: True)
    else:
        status, payload = control.rollback_through_door("previous", door="ui_rollback", request_restart=lambda: True)
        assert status == {"unapplied": 409, "second-fence-fails": 409}.get(outcome, 200)
        if outcome in {"unapplied", "second-fence-fails"}:
            assert (payload.get("reason"), payload.get("outcome")) == {
                "unapplied": ("restore_not_applied", "not_applied"),
                "second-fence-fails": ("restore_restart_receipt_unavailable", "not_applied")}[outcome]
    assert probes.count("ouroboros/delegate_restart_records.py") == 1
    assert calls == ([] if outcome == "second-fence-fails" else ["checkout"])
    for name, path in paths.items():
        assert (path.read_bytes() == original[name]) == (name == "unreferenced" or outcome not in {"applied", "unknown"})
    assert records.receiver_revoked() is (outcome not in {"unapplied", "second-fence-fails"})


def test_restore_revokes_a_late_queue_capture_before_it_can_spend_the_receipt(tmp_path, monkeypatch):
    import os
    from types import SimpleNamespace

    from ouroboros import delegate_recovery as dr, delegate_restart_records as records
    from supervisor import queue_publication as publication, queue_snapshot as snapshot
    from supervisor.events_budget import HOLD_SAVED_WORK, budget_hold_fact

    monkeypatch.setenv(records.RECEIVER_ENV, "")
    monkeypatch.delenv(dr.PLANNED_RESTART_TRANSACTION_ENV, raising=False)
    q, _, workers = _install_queue(tmp_path, monkeypatch)
    task = {"id": "queued", "type": "task", "chat_id": 0, "_attempt": 1, "admitted_dispatch": "none"}
    restart_returns.record_named_returns(tmp_path, "door", extension_only=False, queue_ids={"queued"})
    assert dr.acknowledge_observed_restart_exit(tmp_path, supervisor_pid=os.getpid(), exit_code=42)
    monkeypatch.setattr(dr, "_PROCESS_GENERATION", "receiving")
    dr.receive_restart_return(tmp_path)
    receipt = dr.restart_queue_source(tmp_path)
    q.PRIOR_DIRECT_ROOTS[snapshot.RESTORE_RETURN_BASIS] = receipt
    q.PRIOR_DIRECT_ROOTS[snapshot.RESTORE_PUBLICATION] = (receipt, None)
    workers.PENDING.append(task)
    with q._queue_lock:
        stale = publication._capture("queue_restored")
    with restart_returns.interrupt_restart_return(tmp_path) as settle:
        settle(SimpleNamespace(before_tree_effects=False))
    assert publication._publish(stale) is False
    assert budget_hold_fact(task)["reason"] == HOLD_SAVED_WORK
    assert q.publish_queue_snapshot(reason="queue_restored") is True
    (saved,) = json.loads(q.QUEUE_SNAPSHOT_PATH.read_bytes())["pending"]
    assert budget_hold_fact(saved["task"])["reason"] == HOLD_SAVED_WORK
    assert not dr._read_restart_transaction(tmp_path, "door").get("returns_restored_at")
    assert snapshot.RESTORE_PUBLICATION not in q.PRIOR_DIRECT_ROOTS


def test_planned_restart_does_not_spare_a_reserved_run_after_receipt_publication_failure(tmp_path, monkeypatch):
    import logging
    import uuid
    from types import SimpleNamespace

    from ouroboros import delegate_recovery as dr, owner_wait, server_restart
    from supervisor import queue, restart_retention

    calls = []
    server = SimpleNamespace(_begin_task_teardown=lambda **_kw: ("cancelled", "restart"),
        _managed_update_pending_kwargs=lambda: {}, uuid=uuid, log=logging.getLogger("fixture"))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[],
                          kill_workers=lambda **kw: calls.append(kw), update_state=lambda *_a: None)
    monkeypatch.setattr(queue, "name_queue_returns", lambda *_a, update_return_id: [])
    monkeypatch.setattr(queue, "publish_queue_snapshot", lambda **_kw: True)
    monkeypatch.setattr(owner_wait, "prepare_owner_wait_handoffs", lambda *_a: set())
    monkeypatch.setattr(dr, "prepare_planned_restart_handoffs", lambda *_a, **_kw: {"reserved-leaf"})

    def cannot_publish(*_a, **_kw):
        calls.append("publish")
        raise OSError("fixture receipt write failed")

    monkeypatch.setattr(restart_retention, "prepare_restart_returns", cannot_publish)
    monkeypatch.setattr(restart_retention, "name_late_returns", lambda _root, name: calls.append(name))
    server_restart._finish_supervisor_restart(server, ctx)
    assert calls[0] == "publish" and calls[1]["preserve_running_task_ids"] == set() and calls[2:] == [""]
    assert server._planned_delegate_restart_transaction_id == ""

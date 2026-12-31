"""The maintenance child's named jobs: the rest law, durable resume, and no history walk in the server.

Each job's second run over unchanged inputs opens no history file, decodes no task body and
commits nothing; a run killed after k items resumes at k from its durable row; a fresh server
process (a new dispatcher object, no module memory) finds every job where the rows left it.
"""
from __future__ import annotations

import builtins
import io
import json
import os
import pathlib
import subprocess

import pytest

from ouroboros import drive_pass, maintenance, maintenance_jobs, store
from ouroboros import projects_registry as pr


class _Killed(BaseException):
    """A hard stop between two items: no handler of the job runs (a SIGKILL's shape)."""


def _write_rows(path, chat_id, *, count=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for index in range(count):
            handle.write(json.dumps({"chat_id": chat_id, "text": f"row {index}"}) + "\n")


def _archive(data, segments, chat_id=7):
    """SEGMENTS chat and progress segments of unrelated chats (none mentions a candidate)."""
    for index in range(segments):
        _write_rows(data / "archive" / f"chat_20260101T{index:06d}.jsonl", chat_id)
        _write_rows(data / "archive" / f"progress_20260101T{index:06d}.jsonl", chat_id)


@pytest.fixture
def opened(monkeypatch):
    """Every path opened through ``open``/``io.open``/``os.open`` while the fixture is active."""
    seen = []
    real_open, real_io, real_os = builtins.open, io.open, os.open

    def record(path):
        try:
            seen.append(pathlib.Path(os.fsdecode(path)).resolve(strict=False))
        except TypeError:
            pass  # a file descriptor

    def py_open(file, *args, **kwargs):
        record(file)
        return real_open(file, *args, **kwargs)

    def io_open(file, *args, **kwargs):
        record(file)
        return real_io(file, *args, **kwargs)

    def os_open(path, *args, **kwargs):
        record(path)
        return real_os(path, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", py_open)
    monkeypatch.setattr(io, "open", io_open)
    monkeypatch.setattr(os, "open", os_open)
    return seen


def _under(paths, directory):
    directory = pathlib.Path(directory).resolve()
    return [path for path in paths if path.is_relative_to(directory)]


def _decodes(monkeypatch):
    """Task-body reads (single documents and batched fetches)."""
    from ouroboros import task_store

    reads = []
    body_text, decode = store.Txn.body_text, task_store._decode

    def text(txn, task_id):
        reads.append(task_id)
        return body_text(txn, task_id)

    def batch(rows, handoffs):
        reads.extend(row["task_id"] for row in rows)
        return decode(rows, handoffs)

    monkeypatch.setattr(store.Txn, "body_text", text)
    monkeypatch.setattr(task_store, "_decode", batch)
    return reads


def _revision(data):
    with store.open_store(data, write=False) as txn:
        return txn.revision()


def _statistics(data):
    """The planner tables as stored: the ``sqlite_stat1`` rows and the number of ``sqlite_stat4`` samples."""
    with store.open_store(data, write=False) as txn:
        stat1 = sorted(tuple(row) for row in txn.conn.execute("SELECT tbl, idx, stat FROM sqlite_stat1"))
        stat4 = txn.conn.execute("SELECT 1 FROM sqlite_master WHERE name='sqlite_stat4'").fetchone()
        return stat1, txn.conn.execute("SELECT COUNT(*) FROM sqlite_stat4").fetchone()[0] if stat4 else 0


@pytest.fixture
def data(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    return root


def test_reconcile_and_room_reads_open_no_archive_after_dialogue_import(data, opened):
    from tests._dialogue import import_all

    pr.create_project(data, "never-active", origin="reconcile")
    _archive(data, 5)
    import_all(data)
    from ouroboros import dialogue_store
    assert dialogue_store.counts(data) == {"chat": 10, "progress": 10}
    opened.clear()
    pr.reconcile_projects(data)
    pr.reconcile_projects(data)
    [room] = pr.projects_summary(data)
    assert room["has_thread_activity"] is False
    assert _under(opened, data / "archive") == []
    assert "activity_backfill" not in maintenance.JOBS


def _promotion_member(parent, task):
    """A settled child whose call inventory misses one blob: a deterministic refusal to remember."""
    from ouroboros import headless, observability
    from tests._legacy_packs import as_an_earlier_body_wrote_it
    from ouroboros.task_results import write_task_result

    child = headless.prepare_task_drive(parent, task, "empty")
    call = observability.persist_call(child, task_id=task, call_id="broken", call_type="tool_call",
                                      payload={"tool": "read_file", "result": f"original of {task}"})
    as_an_earlier_body_wrote_it(child)
    manifest = json.loads(pathlib.Path(call["manifest_ref"]["path"]).read_text(encoding="utf-8"))
    pathlib.Path(manifest["full_payload_ref"]["path"]).unlink()
    write_task_result(child, task, "completed", result="answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task, "drive_root": str(child)})
    return child


def test_child_ref_promotion_rests_on_its_second_run(tmp_path, opened, monkeypatch):
    """The remembered refusal is a durable row: the next run (any process; the memo is read
    from the store, never from module memory) reads no evidence and no body and commits nothing."""
    parent = tmp_path / "canonical"
    child = _promotion_member(parent, "member")
    assert maintenance.due(parent, lane="promotion") == ["child_ref_promotion"]  # its own lane, never the ordinary one
    assert "child_ref_promotion" not in maintenance.due(parent, lane="ordinary")
    assert maintenance.run(parent, lane="promotion")["jobs"]["child_ref_promotion"]["state"] == "done"
    assert "child_ref_promotion" not in maintenance.due(parent)
    before, decodes = _revision(parent), _decodes(monkeypatch)
    opened.clear()
    assert maintenance.run_job(parent, "child_ref_promotion") is None  # at rest: only its facts were read
    assert decodes == [] and _revision(parent) == before
    assert _under(opened, parent / "observability") == [] and _under(opened, child / "observability") == []


def test_child_ref_promotion_killed_after_k_members_resumes_at_k(tmp_path, monkeypatch):
    from ouroboros import child_promotion_retry

    parent = tmp_path / "canonical"
    for task in ("t1", "t2", "t3"):
        _promotion_member(parent, task)
    walk, walked = child_promotion_retry._retry_pending_child_ref_promotion, []

    def killed_on_the_third(parent_root, child, task_id, result, **kwargs):
        if len(walked) == 2:
            raise _Killed()
        walked.append(task_id)
        return walk(parent_root, child, task_id, result, **kwargs)

    monkeypatch.setattr(child_promotion_retry, "_retry_pending_child_ref_promotion", killed_on_the_third)
    with pytest.raises(_Killed):
        maintenance.run_job(parent, "child_ref_promotion")
    assert sorted(maintenance_jobs.job(parent, "child_ref_promotion")["observed"]) == walked
    monkeypatch.setattr(child_promotion_retry, "_retry_pending_child_ref_promotion",
                        lambda parent_root, child, task_id, result, **kw: walked.append(task_id) or walk(
                            parent_root, child, task_id, result, **kw))
    assert maintenance.run_job(parent, "child_ref_promotion")["state"] == "done"
    assert sorted(walked) == ["t1", "t2", "t3"], "a member remembered before the kill was walked again"


def test_planner_statistics_once_per_store_and_again_after_tenfold_growth(data):
    from ouroboros.task_results import write_task_result

    for index in range(3):
        write_task_result(data, f"task-{index}", "completed", result="answer")
    assert "sqlite_analyze" not in maintenance.due(data), "never by itself a reason to spawn the child"
    assert maintenance.run_job(data, "sqlite_analyze") == {"state": "done", "items": 3}
    with store.open_store(data, write=False) as txn:
        assert txn.conn.execute("SELECT COUNT(*) FROM sqlite_stat1 WHERE tbl='tasks'").fetchone()[0] > 0
    assert _statistics(data)[1] == 0, "row counts only, whatever the SQLite build"
    before = _revision(data)
    assert maintenance.run_job(data, "sqlite_analyze") is None and _revision(data) == before
    for index in range(3, 30):
        write_task_result(data, f"task-{index}", "completed", result="answer")
    assert maintenance.run_job(data, "sqlite_analyze") == {"state": "done", "items": 30}
    assert _statistics(data)[1] == 0


def test_a_store_analyzed_before_keeps_row_counts_only_from_the_childs_next_run(data):
    """The job's plain ``ANALYZE`` of before, on a build with ENABLE_STAT4, left index samples that every new
    connection loads with the schema. The child's next pass, whatever job it runs for, drops them and keeps the
    ``sqlite_stat1`` rows and the tenfold base as they were; the pass after it rests. The server's look never
    spawns the child for it."""
    import contextlib
    import sqlite3

    from ouroboros.task_results import write_task_result

    for index in range(3):
        write_task_result(data, f"task-{index}", "completed", result="answer")
    with store.open_store(data, write=True) as txn:  # what the job wrote before its row named its statistics
        txn.conn.execute("ANALYZE")
        maintenance_jobs.record_in(txn, "sqlite_analyze", state="done", tasks=3)
    for index in range(3, 9):  # grown, short of tenfold
        write_task_result(data, f"task-{index}", "completed", result="answer")
    stat1, samples = _statistics(data)
    with contextlib.closing(sqlite3.connect(":memory:")) as probe:
        sampling = "ENABLE_STAT4" in {row[0] for row in probe.execute("PRAGMA compile_options")}
    assert (samples > 0) == sampling, (sqlite3.sqlite_version, samples)
    assert "sqlite_analyze" not in maintenance.due(data), "never by itself a reason to spawn the child"
    report = maintenance.run(data)
    assert report["jobs"]["sqlite_analyze"] == {"state": "done", "items": 0}, report
    assert _statistics(data) == (stat1, 0)
    assert maintenance_jobs.job(data, "sqlite_analyze")["tasks"] == 3
    before = _revision(data)
    assert maintenance.run_job(data, "sqlite_analyze") is None and _revision(data) == before
    for index in range(9, 30):
        write_task_result(data, f"task-{index}", "completed", result="answer")
    assert maintenance.run_job(data, "sqlite_analyze") == {"state": "done", "items": 30}
    assert _statistics(data)[1] == 0


def test_samples_an_older_body_analyzed_back_under_this_bodys_row_go_at_the_childs_next_run(data):
    """A Restore to a body whose job was a plain ``ANALYZE`` and a merge into its row: the store this body analyzed
    grows tenfold there and is analyzed again, so a build with ENABLE_STAT4 has its samples back while the row still
    names ``stat1``, beside that body's tenfold base. Back on this body neither its boot nor the server's look moves
    them; the child's next pass, whatever job it runs for, drops them and keeps the ``sqlite_stat1`` rows and the base,
    and the pass after it rests. Without samples the row's word holds and that pass leaves the job alone."""
    import contextlib
    import sqlite3

    from ouroboros import store_import
    from ouroboros.task_results import write_task_result

    def older_run():  # the job's run before its row named its statistics, verbatim
        with store.open_store(data, write=True) as txn:
            tasks = int(txn.conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0])
            txn.conn.execute("ANALYZE")
        maintenance_jobs.record(data, "sqlite_analyze", state="done", tasks=tasks)
        return {"state": "done", "items": tasks}

    this_body, older_body = "this-body", "older-body"
    for index in range(3):
        write_task_result(data, f"task-{index}", "completed", result="answer")
    store_import.ensure_current_store(data, with_children=False, body_sha=this_body)
    assert maintenance.run_job(data, "sqlite_analyze") == {"state": "done", "items": 3}
    store.close_connections()
    store_import.ensure_current_store(data, with_children=False, body_sha=older_body)  # Restore: the older body boots
    for index in range(3, 30):  # tenfold: due by the older body's own rule
        write_task_result(data, f"task-{index}", "completed", result="answer")
    assert older_run() == {"state": "done", "items": 30}
    stat1, samples = _statistics(data)
    with contextlib.closing(sqlite3.connect(":memory:")) as probe:
        sampling = "ENABLE_STAT4" in {row[0] for row in probe.execute("PRAGMA compile_options")}
    assert (samples > 0) == sampling, (sqlite3.sqlite_version, samples)
    row = maintenance_jobs.job(data, "sqlite_analyze")
    assert (row["statistics"], row["tasks"]) == ("stat1", 30), "the merge kept this body's word"
    store.close_connections()
    store_import.ensure_current_store(data, with_children=False, body_sha=this_body)  # the update back
    assert _statistics(data) == (stat1, samples), "the boot leaves the statistics as they are"
    assert "sqlite_analyze" not in maintenance.due(data), "never by itself a reason to spawn the child"
    report = maintenance.run(data)
    assert report["jobs"].get("sqlite_analyze") == ({"state": "done", "items": 0} if sampling else None), report
    assert _statistics(data) == (stat1, 0)
    row = maintenance_jobs.job(data, "sqlite_analyze")
    assert (row["statistics"], row["tasks"]) == ("stat1", 30)
    before = _revision(data)
    assert maintenance.run_job(data, "sqlite_analyze") is None and _revision(data) == before


def test_legacy_reconcile_runs_only_when_scheduled_and_tolerates_a_body_without_it(data, monkeypatch):
    from ouroboros import store_import

    for name in ("pending_invocations", "ended_plan_asks", "runtime_retirement", "record_compression"):
        maintenance.run_job(data, name)
    calls = []
    monkeypatch.setattr(store_import, "run_legacy_reconcile",
                        lambda root, **kw: calls.append(kw) or maintenance_jobs.record(root, "legacy_reconcile",
                                                                                       state="done", done=4),
                        raising=False)
    assert maintenance.run_job(data, "legacy_reconcile") is None and calls == [], "never scheduled: never run"
    maintenance_jobs.record(data, "legacy_reconcile", state="pending", reason="a store-unaware body ran")
    assert maintenance.due(data) == ["legacy_reconcile"], "a scheduled reconcile is a reason to spawn"
    assert maintenance.run_job(data, "legacy_reconcile") == {"state": "done", "items": 4}
    assert set(calls[0]) == {"should_stop"} and maintenance.due(data) == []
    monkeypatch.delattr(store_import, "run_legacy_reconcile")
    maintenance_jobs.record(data, "legacy_reconcile", state="pending")
    assert maintenance.run_job(data, "legacy_reconcile") == {"state": "pending", "items": 0}


def test_a_retained_drive_rests_until_its_inputs_change(data, monkeypatch):
    """A drive retained for a reason a later pass would meet again is not decoded, copied or hashed
    on every pass: its verdict and the cursor are the ``drive_settlement`` row. A row change
    re-attempts it, and the settlement then succeeds."""
    from ouroboros import headless, server_maintenance as sm, task_custody
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.task_results import load_task_result, write_task_result

    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr("ouroboros.retention.age_cutoff", lambda *a, **k: 4_000_000_000)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    drive = headless.prepare_task_drive(data, "held", "empty")
    write_task_result(data, "held", "completed", result="answer", child_drive_root=str(drive),
                      root_phase_checkpoint={"post_task_synthesis": "running"})
    drive_pass.run_pass(data)
    assert drive_pass.settlement_verdicts(data)["held"]["reason"] == "post_work_open" and drive.is_dir()
    assert "retained" not in maintenance_jobs.job(data, "drive_settlement"), "the verdicts have their own row"

    settle, attempts = task_custody.settle_child_drive, []
    with monkeypatch.context() as patch:
        patch.setattr(task_custody, "settle_child_drive",
                      lambda *a, **k: attempts.append(a[1]) or settle(*a, **k))
        decodes = _decodes(patch)
        drive_pass.run_pass(data)  # compares the verdict, attempts nothing: records that the layout rests
        assert attempts == [] and decodes == [], "a resting verdict was re-attempted"
        before = _revision(data)
        drive_pass.run_pass(data)  # the layout's inputs stand: nothing read, nothing written
        assert attempts == [] and decodes == [] and _revision(data) == before, "a resting layout was walked"
    # Only the probes go; this install stays bound while the post-work closes.
    write_task_result(data, "held", "completed", root_phase_checkpoint={"post_task_synthesis": "completed"})
    drive_pass.run_pass(data)
    assert not drive.exists() and "held" not in drive_pass.settlement_verdicts(data)
    assert load_task_result(data, "held")["status"] == "completed"


def _setup_job(name, data, monkeypatch):
    """Synthetic inputs that give job NAME real work on its first run."""
    import time

    from ouroboros import store_import
    from ouroboros.task_results import write_task_result

    if name == "delegate_capture":
        from tests.test_delegate_capture_child import _queued

        assert _queued(data.parent, monkeypatch)[0] == data
    elif name == "subagent_metrics":
        from ouroboros.subagent_metrics import EVENT
        from ouroboros.utils import append_jsonl
        from tests.test_subagent_metrics import event
        append_jsonl(data / "logs/events.jsonl", event(type=EVENT))
    elif name == "legacy_reconcile":
        monkeypatch.setattr(store_import, "run_legacy_reconcile", lambda root, **kw: maintenance_jobs.record(
            root, "legacy_reconcile", state="done", done=1), raising=False)
        maintenance_jobs.record(data, "legacy_reconcile", state="pending")
    elif name == "child_ref_promotion":
        _promotion_member(data, "member")
    elif name == "custody_trash":
        moved = data / "state" / "custody_trash" / "task-0123456789ab" / "data"
        moved.mkdir(parents=True)
        (moved / "result.json").write_text("{}", encoding="utf-8")
    elif name == "temp_sweep":
        orphan = data / "state" / ".state.json.tmp.1.2.abcdef12"
        orphan.parent.mkdir(parents=True, exist_ok=True)
        orphan.write_text("x", encoding="utf-8")
        os.utime(orphan, (time.time() - 7200,) * 2)
    elif name == "sqlite_analyze":
        write_task_result(data, "task", "completed", result="answer")
    elif name == "evidence_index":
        from tests import _legacy_packs as legacy

        legacy.write_pack(data, "settled", 1, [legacy.member(b'"packed"')])  # a frozen archive whose index is owed
    elif name == "record_compression":
        write_task_result(data, "settled", "completed", result="answer")
        evidence = data / "task_results" / "artifacts" / "settled" / "delegated_runs" / "run" / "evidence" / "out.log"
        evidence.parent.mkdir(parents=True)
        evidence.write_bytes(b"a finished record compresses where the filesystem can\n" * 4096)
    elif name == "call_records":
        store_import.ensure_current_store(data, body_sha="a" * 40)  # it asks which version runs: the first one only names itself
    elif name == "dialogue_import":
        from ouroboros import dialogue_import
        from tests._dialogue import seed

        seed(data, archives={"chat_20261001T000000.jsonl": [{"ts": "2026-10-01T00:00:00Z", "direction": "in",
                                                             "chat_id": 1, "text": "archived"}]})
        dialogue_import.cutover(data)  # plans the archive segment; the job imports it
    elif name == "memory_tail":
        from ouroboros import dialogue_store
        from ouroboros.chronicle_store import ChronicleStore

        assert ChronicleStore(data).ensure_activated()["kind"] == "activation"  # its frontier at the stream's start
        dialogue_store.append(data, "chat", {"chat_id": 1, "direction": "in", "text": "after the frontier"})
    elif name == "room_appearances":
        from ouroboros import dialogue_store

        # An older body's notice: no appearance keys, the derivation mark left behind it.
        dialogue_store.append(data, "chat", {"chat_id": 1, "direction": "out", "type": "main_notice", "task_id": "t",
                                             "text": "an older body's notice"}, feed=True, appearances=None)
    elif name == "room_messages":
        from ouroboros import dialogue_store, projects_registry

        # A message stored before this generation dated the history: the pass dates every Project once.
        room = projects_registry.create_project(data, "dated", name="Dated")["chat_id"]
        dialogue_store.append(data, "chat", {"chat_id": room, "direction": "in", "text": "before the pass"})
    elif name == "dialogue_words":
        from ouroboros import dialogue_store
        from ouroboros.dialogue_word_index import fts5_available

        if not fts5_available():
            pytest.skip("the postings job rests on a SQLite without FTS5: it has no work to show")

        dialogue_store.append(data, "chat", {"chat_id": 1, "direction": "in", "text": "words to post"})
    elif name == "dialogue_conversations":
        from ouroboros import dialogue_conversation_index, dialogue_store

        monkeypatch.setattr(dialogue_conversation_index, "CHUNK_ROWS", 1)  # one uncovered row is a chunk
        dialogue_store.append(data, "chat", {"chat_id": 1, "direction": "in", "text": "a place's message",
                                             "transport": {"conversation_id": "C1"}})
    elif name == "dialogue_place_indexes":
        from ouroboros import dialogue_store

        dialogue_store.append(data, "chat", {"chat_id": 1, "direction": "in", "text": "a message of a place"})
    elif name == "wal_checkpoint":
        from ouroboros import store, store_checkpoint

        with store.open_store(data, write=True) as txn:  # more committed frames than SQLite's own threshold
            txn.set_meta("filler", "x" * (4096 * store_checkpoint.inline_frames()))
        if not store.wal_file(store.store_path(data)):
            pytest.skip("a rollback-journal store keeps no WAL log: the checkpoint job has no work to show")
    elif name == "body_git":
        from supervisor import git_ops

        checkout = data.parent / "managed"  # a filtered fetch has landed in a store that lacks nothing
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        (checkout / ".git" / "objects" / "pack" / f"pack-{'0' * 40}.promisor").touch()
        (checkout / ".git" / git_ops.MANAGED_REPO_META_NAME).write_text(
            json.dumps({"managed_repo_dir": str(checkout)}), encoding="utf-8")
        monkeypatch.setattr(git_ops, "REPO_DIR", checkout)
    elif name == "drive_settlement":
        from tests._store_shared import seed_result

        monkeypatch.setattr("supervisor.queue.owns_live_queue", lambda _root: True)
        monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
        drive = data / "task_drives" / "ended"
        drive.mkdir(parents=True)
        seed_result(data, "ended", {"status": "completed", "ts": "2000-01-01T00:00:00+00:00", "child_drive_root": str(drive)})
    elif name == "hot_facts":
        from ouroboros import store

        write_task_result(data, "older", "completed", result="answer")
        with store.open_store(data, write=True) as txn:  # an older writer left the hot columns unset
            txn.conn.execute("UPDATE tasks SET owner_pause_state=NULL WHERE task_id='older'")
    elif name == "binding_keys":
        from ouroboros import store, store_bindings

        store_bindings.prepare(data)
        with store.open_store(data, write=True) as txn:  # a writer that does not compute the derived keys
            txn.conn.execute("INSERT INTO task_bindings(task_id,first_seq,seq,facts) VALUES ('older',1,1,'{}')")
            txn.set_meta(store_bindings.SEQ, 1)
    elif name == "list_order":
        from ouroboros import store

        write_task_result(data, "older-child", "completed", result="answer", child_drive_root=str(data / "gone"))
        with store.open_store(data, write=True) as txn:  # an older rule held a child uncertain for naming its drive
            txn.conn.execute("UPDATE tasks SET list_stable=0 WHERE task_id='older-child'")


@pytest.mark.parametrize("name", maintenance.JOB_NAMES)
def test_every_job_rests_on_unchanged_inputs(name, data, opened, monkeypatch):
    """The rest law, for every named job: once its work is done, another run over unchanged
    inputs reads only its facts (no history file opened, no task body decoded, nothing
    committed), and a fresh server process's dispatcher finds nothing due."""
    _setup_job(name, data, monkeypatch)
    outcomes = [maintenance.run_job(data, name) for _ in range(3)]
    assert outcomes[0] is not None and outcomes[-1] is None, outcomes
    before, decodes = _revision(data), _decodes(monkeypatch)
    opened.clear()
    assert maintenance.run_job(data, name) is None
    assert decodes == [] and _revision(data) == before
    for history in ("archive", "observability", "task_results", "state/headless_tasks"):
        assert _under(opened, data / history) == [], history
    assert name not in maintenance.due(data)


def test_no_history_sized_duty_runs_in_the_server_and_the_child_spawns_under_custody(data, monkeypatch):
    """Both cadences of the supervisor's maintenance tick run with every moved duty armed to fail
    in this process: none runs, no thread carries one's name, and the dispatcher spawns the one
    maintenance child through the custodied spawn (own module, session custody, own group)."""
    import threading

    from ouroboros import evidence_packs, observability, process_custody, server_maintenance as sm, task_custody, temp_sweep
    from tests.test_evidence_packs import REPO, _FakeChild

    ran = []

    def refuse(name):
        def run(*_args, **_kwargs):
            ran.append(name)
            raise AssertionError(f"{name} ran in the server process")
        return run

    monkeypatch.setattr(evidence_packs, "ensure_index", refuse("evidence index rebuild"))
    monkeypatch.setattr(observability, "retry_pending_child_ref_promotions", refuse("child-ref promotion"))
    monkeypatch.setattr(task_custody, "remove_custody_trash", refuse("trash removal"))
    sweep = temp_sweep.sweep_stale_temp_files
    monkeypatch.setattr(temp_sweep, "sweep_stale_temp_files", lambda root, **kw: (
        refuse("atomic temp walk")() if kw.get("atomic_temps", True) else sweep(root, **kw)))
    started, start = [], threading.Thread.start
    monkeypatch.setattr(threading.Thread, "start", lambda thread: start(thread) or started.append(thread))
    spawned = []
    report = json.dumps({"status": "completed", "jobs": {}}).encode()
    monkeypatch.setattr(process_custody, "spawn_supervised", lambda cmd, **kw: spawned.append((cmd, kw)) or _FakeChild(report))
    monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "session")
    monkeypatch.setattr("ouroboros.config.REPO_DIR", REPO)
    unit = maintenance.MaintenanceChild()
    monkeypatch.setattr(maintenance, "child", unit)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr(sm, "_periodic_zombie_reconcile", lambda **_kw: None)
    monkeypatch.setattr(sm, "_LAST_COPY_RETIREMENT", dict.fromkeys(sm._LAST_COPY_RETIREMENT, 0.0))  # due, as at a process's first tick
    maintenance_jobs.record(data, "legacy_reconcile", state="pending")  # a scheduled job: a reason to spawn
    pr.create_project(data, "never-active", origin="reconcile")
    _archive(data, 2)
    (data / "state" / "custody_trash" / "moved-0123456789ab").mkdir(parents=True)

    # A zero-wait look may defer while the two sweeps commit to a rollback journal.
    # Let them finish before the actual dispatch thread reads its due jobs.
    settled, dispatch = threading.Event(), unit._run

    def after_sweeps(*args):
        assert settled.wait(20)
        dispatch(*args)

    monkeypatch.setattr(unit, "_run", after_sweeps)
    try:
        sm._periodic_supervisor_maintenance([0.0], [0.0])  # the 600 s (both finished-copy passes too) and 300 s cadences are due
        for thread in started:
            if thread is not unit._thread:
                thread.join(20)
    finally:
        settled.set()
    while any(thread.is_alive() for thread in started):  # every pass and the dispatch it ends with
        for thread in list(started):
            thread.join(20)

    assert ran == []
    names = {thread.name for thread in started}
    assert "maintenance-child" in names and "evidence-packer" not in names
    # Overlapping looks share a slot. Every actual spawn must be the custodied one.
    assert 1 <= len(spawned) <= 2
    for cmd, kwargs in spawned:
        assert cmd[1:3] == ["-m", "ouroboros.maintenance"] and cmd[cmd.index("--data-root") + 1] == str(data)
        assert kwargs["purpose"] == "maintenance" and kwargs["scope"] == "session"
        assert kwargs.get("new_process_group", True) and kwargs["env"]["OUROBOROS_DATA_DIR"] == str(data)


def test_the_real_child_process_runs_the_due_jobs_and_reports(data):
    """Both real ``python -m ouroboros.maintenance --lane`` children on a synthetic root.
    Their reports in ``logs/supervisor.jsonl`` prove the custodied spawn and lane partition;
    a trash removal's retirement wake is driven before every job is asserted at rest."""
    from tests.test_evidence_packs import REPO

    pr.create_project(data, "never-active", origin="reconcile")
    _archive(data, 2)
    (data / "state" / "custody_trash" / "moved-0123456789ab").mkdir(parents=True)
    (data / "logs").mkdir(exist_ok=True)
    from ouroboros import dialogue_import

    dialogue_import.cutover(data)  # as the boot does before the dialogue opens: the archive is planned
    from ouroboros.dialogue_word_index import fts5_available

    words = ["dialogue_words"] if fts5_available() else []  # the postings job rests on a SQLite without FTS5
    assert maintenance.due(data) == ["subagent_metrics", "pending_invocations", "dialogue_import", *words,
                                     "dialogue_place_indexes", "ended_plan_asks", "custody_trash", "runtime_retirement",
                                     "record_compression"]
    unit = maintenance.MaintenanceChildren()
    for lane in (unit.ordinary, unit.trash, unit.ordinary):  # deterministic order, including the retirement wake
        assert lane.tick(data, REPO, owed_only=True)
        lane._thread.join(240)
        assert not lane._thread.is_alive() and unit.live_children() == []
    rows = [json.loads(line) for line in (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    finished = [row for row in rows if row.get("type") == "maintenance" and row["phase"] != "started"]
    assert len(finished) == 3 and all(row["phase"] == "completed" and row["exit_code"] == 0 for row in finished), finished
    ordinary, trash, retirement = finished
    assert "lane" not in ordinary and trash.get("lane") == "trash" and "lane" not in retirement
    assert trash["jobs"] == {"custody_trash": {"state": "done", "items": 1}}
    assert "custody_trash" not in ordinary["jobs"] and "custody_trash" not in retirement["jobs"]
    assert "activity_backfill" not in ordinary["jobs"]
    assert ordinary["jobs"]["dialogue_import"]["state"] == "done"
    assert ordinary["jobs"]["temp_sweep"]["state"] == "done"
    assert retirement["jobs"]["runtime_retirement"]["state"] == "done"
    assert pr.projects_summary(data)[0]["has_thread_activity"] is False
    assert maintenance.due(data) == [], "the child left every job at rest"


def test_the_dispatchers_look_costs_the_same_whatever_the_server_and_the_ledger_hold(data, monkeypatch):
    """``maintenance.due`` decodes only its own jobs' rows and probes the import ledger by index: the
    verdict map the server keeps for its retained drives and a ledger of imported segments, both sized
    by history, add nothing to the look (JSON decoded, statements, VM steps equal at 1 and 30 units)."""
    from ouroboros import dialogue_store as ds, dialogue_word_index
    from ouroboros.startup_migrations import prepare_startup_state
    from tests._cost_meter import BOUNDARY, CostMeter

    looks = []
    for scale in (1, 30):
        root = data.parent / f"root{scale:02}"
        prepare_startup_state(root)
        with store.open_store(root, write=True) as txn:
            txn.set_meta(drive_pass.SETTLEMENT_VERDICTS, {f"drive-{index}": {
                "layout": "headless_tasks", "reason": "canonical_not_settled",
                "basis": [[index, "2025-01-01T00:00:00+00:00"], [index, 96, 1], None, "FileNotFoundError", "7.8.0"]}
                for index in range(20 * scale)})
            maintenance_jobs.record_in(txn, "drive_settlement", cursor={"headless": "", "direct": ""}, rest={})
        ds.create(root)
        with ds.transaction(root, write=True) as conn:
            conn.executemany("INSERT INTO import_ledger (stream, name, base, size, state) VALUES ('chat', ?, ?, 1, 'done')",
                             [(f"chat_{index:06d}.jsonl", index) for index in range(20 * scale)])
        store.close_connections()
        # Include SQLite's once-per-process FTS5 probe in both first looks and match MaintenanceChild._run's zero wait.
        monkeypatch.setattr(dialogue_word_index, "_FTS5", None)
        with CostMeter(root) as meter, store.acquisition_budget(0):
            token = BOUNDARY.set("look")
            try:
                due = maintenance.due(root)
            finally:
                BOUNDARY.reset(token)
        counts = meter.snapshot("look")["counts"]
        looks.append((due, {key: counts.get(key, 0) for key in ("json_chars", "json_loads", "statements", "vm_steps", "open", "scandir")}))
    assert looks[0] == looks[1], looks


def test_a_layout_whose_inputs_stand_is_not_listed_and_each_input_wakes_it(data, monkeypatch):
    """After a whole pass finds nothing to settle, the next passes read the layout's basis and stop: the
    drives are not listed, no verdict is compared, no body decoded, nothing written. A task completing
    elsewhere costs one indexed read of the rows written since and leaves the rest standing; a drive's
    own closed task written again, and a drive its creator published, are looked at alone, without a
    listing. A drive added without a publication, a changed retention setting, a new server generation
    and a young drive reaching its retention instant each make the next pass walk again; a pass stopped
    by the generation token records no rest."""
    from ouroboros import drive_pruning, headless, maintenance_retirement, server_maintenance as sm, task_custody
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.task_results import write_task_result

    now, day = 1_800_000_000.0, 86_400.0
    clock = [now]
    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    monkeypatch.setattr("ouroboros.retention.time.time", lambda: clock[0])
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    listings, compared = [], []
    names = drive_pruning._drive_names
    monkeypatch.setattr(drive_pruning, "_drive_names", lambda base: listings.append(base.name) or names(base))
    verdict = task_custody.rested_verdict
    monkeypatch.setattr(task_custody, "rested_verdict", lambda rested, parent, task_id, *a: compared.append(task_id) or verdict(rested, parent, task_id, *a))
    old = "2026-01-01T00:00:00+00:00"  # ten days before the clock: past retention
    drive = headless.prepare_task_drive(data, "held", "empty")
    write_task_result(data, "held", "completed", result="answer", child_drive_root=str(drive), ts=old,
                      root_phase_checkpoint={"post_task_synthesis": "running"})

    def rest():
        return (maintenance_jobs.job(data, "drive_settlement") or {}).get("rest", {}).get("headless") or {}

    def walks_then_rests(why):
        listings.clear()
        drive_pass.run_pass(data)
        assert "headless_tasks" in listings, why  # the changed input made the pass walk (no direct layout here)
        for _pass in range(3):
            if rest():
                return
            drive_pass.run_pass(data)
        raise AssertionError(f"{why}: the lap never came to rest")

    drive_pass.run_pass(data)  # attempts the drive: retained post_work_open, its verdict recorded
    assert drive_pass.settlement_verdicts(data)["held"]["reason"] == "post_work_open" and not rest()
    drive_pass.run_pass(data)  # walks, compares the verdict, attempts nothing: the layout rests
    assert rest()["basis"]["directory"] and rest()["youngest"] is None
    listings.clear(), compared.clear()
    before, decodes = _revision(data), _decodes(monkeypatch)
    for _pass in range(2):
        drive_pass.run_pass(data)
    assert listings == [] and compared == [] and decodes == [] and _revision(data) == before, "a resting layout was walked"
    assert drive.is_dir()

    fresh = headless.prepare_task_drive(data, "fresh", "empty")  # the creator publishes the arrival
    write_task_result(data, "fresh", "completed", result="answer", child_drive_root=str(fresh), ts=old,
                      root_phase_checkpoint={"post_task_synthesis": "running"})
    listings.clear(), compared.clear()
    drive_pass.run_pass(data)
    assert listings == [] and compared == ["fresh"], "a drive its creator published is looked at alone, without a listing"
    assert drive_pass.settlement_verdicts(data)["fresh"]["reason"] == "post_work_open" and not rest()
    walks_then_rests("the whole pass after the published drive was attempted")
    (data / "state" / "headless_tasks" / "copied" / "data").mkdir(parents=True)  # a drive nobody published
    walks_then_rests("a drive added without a publication")
    write_task_result(data, "elsewhere", "completed", result="an ordinary finished turn")  # no drive of this layout
    listings.clear(), compared.clear(), decodes.clear()
    counter = rest()["basis"]["terminal"]
    drive_pass.run_pass(data)
    assert listings == [] and compared == [] and decodes == [], "a completion elsewhere walked the layout"
    assert rest()["basis"]["terminal"] > counter, "the rest stands under the moved counter"
    write_task_result(data, "held", "completed", note="written again")  # a closed task written again: its drive alone
    listings.clear(), compared.clear()
    drive_pass.run_pass(data)
    assert listings == [] and compared == ["held"], "a drive's own row written is looked at alone, without a listing"
    walks_then_rests("the whole pass after a drive's own row changed")
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "2")
    walks_then_rests("the retention setting changed")
    maintenance_retirement.record_startup(data, gaps=False)
    walks_then_rests("a new server generation")
    young = headless.prepare_task_drive(data, "young", "empty")  # published: looked at alone, its instant kept
    write_task_result(data, "young", "completed", result="answer", child_drive_root=str(young),
                      ts="2027-01-14T16:00:00+00:00")  # a day before the clock: inside the two-day retention
    listings.clear(), compared.clear(), decodes.clear()
    drive_pass.run_pass(data)
    assert listings == [] and compared == [] and decodes == [], "a published young drive is skipped alone: no verdict decoded"
    assert rest()["youngest"] is not None, "the rest stands and keeps the young drive's instant"
    drive_pass.run_pass(data)
    assert listings == [], "a young drive is not a reason to walk before its instant"
    clock[0] = now + 2 * day
    walks_then_rests("the young drive reached its retention instant")
    assert not young.is_dir(), "it settled when its instant came"
    kept: dict = {}
    report = headless.prune_headless_task_drives(data, live=lambda _task: False, stop=lambda: True, rested={}, rest=kept)
    assert report["deferred"] and kept == {}, "a stopped pass records no rest"


def test_a_published_drive_arrival_is_looked_at_alone_consumed_once_and_best_effort(data, monkeypatch):
    """The drive creator publishes the new drive (``drive_pruning.record_drive_arrival`` at the end of
    ``headless.prepare_task_drive``): the next pass looks at that drive alone, with no listing and no
    other verdict compared, leaves the rest standing under the moved inputs, and forgets the publication
    in the transaction that records the pass; a publication landing during a walking pass survives it
    and is looked at by the next. The publication is best-effort: a root nothing imported gets no store
    built for it, and a store that cannot take the write loses nothing (the creator still returns the
    drive; the layout directory's moved mtime makes the next pass walk whole, as every pass did before)."""
    from ouroboros import drive_pruning, headless, server_maintenance as sm, task_custody
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.task_results import write_task_result

    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    listings, compared = [], []
    names = drive_pruning._drive_names
    monkeypatch.setattr(drive_pruning, "_drive_names", lambda base: listings.append(base.name) or names(base))
    verdict = task_custody.rested_verdict
    monkeypatch.setattr(task_custody, "rested_verdict",
                        lambda rested, parent, task_id, *a: compared.append(task_id) or verdict(rested, parent, task_id, *a))
    layout = data / "state" / "headless_tasks"

    def rest():
        return (maintenance_jobs.job(data, "drive_settlement") or {}).get("rest", {}).get("headless") or {}

    def arrivals():
        with store.open_store(data, write=False) as txn:
            return sorted(txn.set_rows(drive_pruning.DRIVE_ARRIVALS))

    def at_work(task_id):
        drive = headless.prepare_task_drive(data, task_id, "empty")
        write_task_result(data, task_id, "running", child_drive_root=str(drive))
        return drive

    layout.mkdir(parents=True)
    drive_pass.run_pass(data)  # an empty layout: listed once, the lap rests
    assert rest() and "headless_tasks" in listings and rest()["basis"]["arrivals"] is None
    at_work("atwork")
    assert arrivals() == ["headless_tasks/atwork"]
    listings.clear()
    drive_pass.run_pass(data)
    assert listings == [] and set(compared) <= {"atwork"} and arrivals() == [], "the published drive is looked at alone and forgotten"
    assert rest()["basis"]["arrivals"] == 1, "the rest stands under the moved inputs"
    revision = _revision(data)
    drive_pass.run_pass(data)
    assert listings == [] and _revision(data) == revision, "and the layout rests again"

    (layout / "copied" / "data").mkdir(parents=True)  # a drive nobody published: the next pass walks whole ...
    published = []

    def listing_with_an_arrival(base):  # ... and while it walks, a creator publishes another drive
        if not published:
            published.append(at_work("late"))
        return names(base)
    monkeypatch.setattr(drive_pruning, "_drive_names", listing_with_an_arrival)
    drive_pass.run_pass(data)
    assert published and arrivals() == ["headless_tasks/late"] and rest(), "a publication during the walk survives it"
    monkeypatch.setattr(drive_pruning, "_drive_names", lambda base: listings.append(base.name) or names(base))
    listings.clear(), compared.clear()
    drive_pass.run_pass(data)
    assert listings == [] and set(compared) <= {"late"} and arrivals() == [] and rest(), "the next pass looks at it alone"

    bare = data.parent / "bare"  # a root nothing imported: the creator builds no store to publish into
    drive = headless.prepare_task_drive(bare, "orphan", "empty")
    assert drive.is_dir() and not (bare / "state" / "current.sqlite").exists()
    opening = store.open_store

    def refusing(root, *, write, **kwargs):  # a store that cannot take the publication's write
        if write:
            raise store.StoreBusy("held elsewhere", reason="contention")
        return opening(root, write=write, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(store, "open_store", refusing)
        assert drive_pruning.record_drive_arrival(data, layout, "unpublished") is False
        drive = headless.prepare_task_drive(data, "unpublished", "empty")
    assert drive.is_dir() and arrivals() == []
    write_task_result(data, "unpublished", "running", child_drive_root=str(drive))
    listings.clear()
    drive_pass.run_pass(data)
    assert "headless_tasks" in listings and rest(), "an unpublished drive moved the directory: the pass walked whole and rests"


def test_the_arrival_publication_never_waits_for_a_busy_store_and_lands_on_a_free_one(data, monkeypatch):
    """Task creation publishes the new drive's arrival under a zero acquisition budget: a store another
    writer holds costs the creator no wait (the drive exists, no row lands, and the next pass walks the
    layout whole and rests, as every pass did before the publication existed); a free store still takes
    the row, and the next pass looks at the drive alone. With the budget removed the creation spends the
    store's whole wait (``store.STORE_WAIT_SEC``) on every task admitted while the store is held."""
    import contextlib
    import sqlite3
    import time

    from ouroboros import drive_pruning, headless, server_maintenance as sm
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.task_results import write_task_result

    prepare_startup_state(data)
    monkeypatch.setattr(sm, "DATA_DIR", data)
    monkeypatch.setattr("supervisor.queue.task_settlement_liveness", lambda _task: False)
    listings = []
    names = drive_pruning._drive_names
    monkeypatch.setattr(drive_pruning, "_drive_names", lambda base: listings.append(base.name) or names(base))
    (data / "state" / "headless_tasks").mkdir(parents=True)

    def arrivals():
        with store.open_store(data, write=False) as txn:
            return sorted(txn.set_rows(drive_pruning.DRIVE_ARRIVALS))

    drive_pass.run_pass(data)  # the lap rests on the empty layout
    with contextlib.closing(sqlite3.connect(store.store_path(data), isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")  # another writer holds the store throughout the creation
        try:
            started = time.monotonic()
            held = headless.prepare_task_drive(data, "held", "empty")
            elapsed = time.monotonic() - started
        finally:
            holder.execute("ROLLBACK")
    assert held.is_dir() and arrivals() == [], "the creator keeps its drive; no row landed"
    assert elapsed < 1, f"a busy store cost the creator {elapsed:.1f} s: the publication waited for it"
    write_task_result(data, "held", "running", child_drive_root=str(held))
    listings.clear()
    drive_pass.run_pass(data)
    assert "headless_tasks" in listings, "the unpublished drive moved the directory: the pass walked whole"

    free = headless.prepare_task_drive(data, "free", "empty")
    assert free.is_dir() and arrivals() == ["headless_tasks/free"], "a free store still takes the publication"
    write_task_result(data, "free", "running", child_drive_root=str(free))
    listings.clear()
    drive_pass.run_pass(data)
    assert listings == [] and arrivals() == [], "the next pass looks at the published drive alone"


def test_the_lanes_partition_the_jobs_and_a_lane_child_runs_only_its_own(data, monkeypatch):
    assert maintenance.OWN_LANES == {"trash": ("custody_trash",), "checkpoint": ("wal_checkpoint",),
                                     "promotion": ("child_ref_promotion",), "body_git": ("body_git",),
                                     "drives": ("drive_settlement",), "call_records": ("call_records",)}
    assert maintenance.LANES == ("ordinary", "trash", "checkpoint", "promotion", "body_git", "drives", "call_records")
    assert [maintenance.lane_jobs(lane) for lane in maintenance.OWN_LANES] == list(maintenance.OWN_LANES.values())
    own = {job for jobs in maintenance.OWN_LANES.values() for job in jobs}
    assert not own & set(maintenance.lane_jobs("ordinary"))
    assert "evidence_index" in maintenance.lane_jobs("ordinary")
    assert sorted(job for lane in maintenance.LANES for job in maintenance.lane_jobs(lane)) == sorted(maintenance.JOB_NAMES)
    assert maintenance.lane_jobs() == maintenance.JOB_NAMES
    with pytest.raises(ValueError):
        maintenance.lane_jobs("other")
    maintenance_jobs.record(data, "legacy_reconcile", state="done")  # the store exists
    ran = []

    def runner(name):
        return lambda root, stop: ran.append(name) or {"state": "done", "items": 0}

    for name in maintenance.JOB_NAMES:
        monkeypatch.setitem(maintenance.JOBS, name, (lambda *_a: True, runner(name)))
    facts_reads = []
    real_facts = maintenance._store_facts
    monkeypatch.setattr(maintenance, "_store_facts", lambda root: facts_reads.append(root) or real_facts(root))
    for lane, (job,) in maintenance.OWN_LANES.items():
        ran.clear()
        facts_reads.clear()
        assert set(maintenance.run(data, lane=lane)["jobs"]) == {job} and ran == [job]
        if lane == "promotion":  # the promotion inventory is a store fact its own look reads
            assert facts_reads, "the promotion lane's look read no promotion inventory"
        else:
            assert facts_reads == [], f"a {lane}-only pass read the store facts and would replay ordinary producers"
    ran.clear()
    assert not own & {*maintenance.run(data, lane="ordinary")["jobs"], *ran}
    ran.clear()
    maintenance.run(data)
    assert ran == list(maintenance.JOB_NAMES)


def test_a_busy_ordinary_lane_never_holds_a_lane_of_its_own_and_each_lane_is_one_child(data, monkeypatch):
    """A blocked ordinary child cannot prevent the independent duties from being dispatched."""
    import threading

    from tests.test_evidence_packs import REPO, _FakeChild

    quiet = json.dumps({"status": "completed", "jobs": {}}).encode()
    (data / "state" / "custody_trash" / "moved-0123456789ab").mkdir(parents=True)
    (data / "logs").mkdir(exist_ok=True)
    maintenance_jobs.record(data, "legacy_reconcile", state="pending")  # an ordinary job is due
    monkeypatch.setitem(maintenance.FACT_FIRST, "wal_checkpoint", lambda root: True)
    monkeypatch.setitem(maintenance.JOBS, "wal_checkpoint", (lambda *_a: True, maintenance.JOBS["wal_checkpoint"][1]))
    _setup_job("body_git", data, monkeypatch)
    release, entered, spawns = threading.Event(), threading.Event(), []

    def spawn(root, repo, purpose, **kw):
        lane = kw["args"][kw["args"].index("--lane") + 1]
        spawns.append(lane)
        if lane == "ordinary":
            entered.set()
            assert release.wait(90)  # outlast all the peer joins; only the test may let this lane run
        return _FakeChild(quiet)

    promote = maintenance.JOBS["child_ref_promotion"][1]
    monkeypatch.setitem(maintenance.JOBS, "child_ref_promotion", (lambda *_: True, promote))
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    unit = maintenance.MaintenanceChildren()
    expected = ["body_git", "checkpoint", "ordinary", "promotion", "trash"]
    try:
        assert unit.tick(data, REPO) and entered.wait(10)
        for lane in unit._lanes:  # The drives thread checks this empty layout without spawning a child.
            if lane is not unit.ordinary:
                lane._thread.join(10)
                assert not lane._thread.is_alive(), f"the busy ordinary lane held the {lane._lane} lane"
        assert sorted(spawns) == expected, "all due peers must launch while ordinary is blocked"
        assert unit.ordinary._thread.is_alive() and not unit.ordinary.tick(data, REPO), "one child per lane"
    finally:
        release.set()
        for lane in unit._lanes:
            if lane._thread is not None:
                lane._thread.join(10)
    assert sorted(spawns) == expected and unit.live_children() == []
    unit.request()
    assert [lane._lane for lane in unit._lanes if lane.owed()] == ["ordinary", "trash", "promotion", "body_git", "call_records"]


@pytest.mark.parametrize("report,looks,spawned,rows", [
    ({"status": "completed", "jobs": {"wal_checkpoint": {"state": "done", "items": 1}}}, [True, True, False], 2, []),
    ({"status": "completed", "jobs": {"wal_checkpoint": {"state": "pending", "items": 1}}}, [True, True], 1, []),
    ({"status": "failed", "jobs": {"wal_checkpoint": {"state": "failed", "items": 0}}}, [True, True], 1, ["failed"]),
    (None, [True, True], 1, ["unknown"]),
], ids=["done", "contended", "failed", "no-report"])
def test_the_checkpoint_lane_looks_again_after_a_pass_that_left_its_job_done(data, monkeypatch, report, looks, spawned,
                                                                              rows):
    """The lane's look rides the server's 20 s duty, which a stalled supervisor loop never asks for: after a child
    that left the job done the lane looks again at once and spawns while the job is still due (a busy install filled
    the log again while the child copied it), so a backlog keeps its passes coming without the loop. After contention
    (``pending``), a failure or a child that reported nothing it waits for the next asked look: no spawn loop. Its
    child runs, one to three a minute on a busy install, keep out of the journal tail every context reads: a run that
    ended cleanly writes no ``maintenance`` row (its pass is its own row), an unclean end one, with its pid."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    asked, spawns = list(looks), []
    monkeypatch.setitem(maintenance.FACT_FIRST, "wal_checkpoint", lambda root: True)
    monkeypatch.setitem(maintenance.JOBS, "wal_checkpoint", (lambda *_a: asked.pop(0), maintenance.JOBS["wal_checkpoint"][1]))
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda root, repo, purpose, **kw: spawns.append(kw["args"]) or
                        _FakeChild(b"" if report is None else json.dumps(report).encode()))
    unit = maintenance.MaintenanceChild("checkpoint")
    assert unit.tick(data, REPO)
    unit._thread.join(10)
    assert not unit._thread.is_alive() and unit.live_children() == []
    assert spawns == [("--lane", "checkpoint")] * spawned, spawns
    assert asked == ([] if spawned == 2 else [True]), "a look happens only after a pass that left the job done"
    journal = data / "logs" / "supervisor.jsonl"
    written = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()] if journal.exists() else []
    assert [(row["type"], row["phase"], row["lane"], row["pid"]) for row in written] == [
        ("maintenance", phase, "checkpoint", 4242) for phase in rows], written


def test_a_spawn_that_fails_after_a_clean_pass_names_no_earlier_child(data, monkeypatch):
    """The lane looks again after a clean pass (no row) and its next spawn fails before any child exists (the
    process or memory exhaustion of a busy install): the one row that failure writes names no pid, not the clean
    child's before it (an unclean child's own end keeps its pid: the test above)."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    done = {"status": "completed", "jobs": {"wal_checkpoint": {"state": "done", "items": 1}}}
    children = [_FakeChild(json.dumps(done).encode())]

    def spawn(root, repo, purpose, **kw):
        if not children:
            raise OSError("no process for the next pass")
        return children.pop()

    monkeypatch.setitem(maintenance.FACT_FIRST, "wal_checkpoint", lambda root: True)
    monkeypatch.setitem(maintenance.JOBS, "wal_checkpoint", (lambda *_a: True, maintenance.JOBS["wal_checkpoint"][1]))
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    unit = maintenance.MaintenanceChild("checkpoint")
    assert unit.tick(data, REPO)
    unit._thread.join(10)
    assert not unit._thread.is_alive() and not children
    journal = data / "logs" / "supervisor.jsonl"
    written = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
    assert [(row["phase"], row["lane"], row.get("pid"), row["exception_class"]) for row in written] == [
        ("failed", "checkpoint", None, "OSError")], written
    assert not unit.unsettled(), "a launch whose spawn raised is no longer in flight: an update door must not wait for it"


def _child_main(monkeypatch, *argv):
    """The child's ``main`` in this process, its session, lifeline and priority left alone: the bytes it prints."""
    import sys

    from ouroboros import process_custody

    monkeypatch.setattr(process_custody, "adopt_session_id", lambda *a, **k: None)
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda *a, **k: None)
    monkeypatch.setattr(maintenance, "_lower_priority", lambda: None)
    out = io.StringIO()
    monkeypatch.setattr(sys, "stdout", out)
    assert maintenance.main(list(argv)) == 0
    return out.getvalue().encode()


def test_a_job_refused_by_a_held_name_lock_names_it_from_the_child_to_the_supervisor_row(data, monkeypatch):
    """#3829: a job that met one of the body's own name locks held reports ``pending`` with that lock's short name and
    the platform's outcome word as ``store.name_lock`` knew them, through the child's printed report into the
    supervisor's ``maintenance`` row; once the lock is free the job runs and names none."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    maintenance_jobs.record(data, "legacy_reconcile", state="done")  # the store exists
    (data / "state" / "custody_trash" / "moved-0123456789ab").mkdir(parents=True)
    held = {"state": "pending", "items": 0, "lock": "custody_trash.lock", "reason": "contention"}
    with store.name_lock(data, "custody_trash.lock", timeout_sec=0):  # its other holder, the manual trash command
        assert maintenance.run(data, lane="trash") == {"status": "completed", "jobs": {"custody_trash": held}}
        raw = _child_main(monkeypatch, "--data-root", str(data), "--lane", "trash")
    assert raw.endswith(b"\n") and len(raw) <= 4096
    assert maintenance._report_fields(raw) == {"status": "completed", "jobs": {"custody_trash": held}}
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_a, **_kw: _FakeChild(raw))
    unit = maintenance.MaintenanceChild("trash")
    assert unit.tick(data, REPO)
    unit._thread.join(10)
    assert not unit._thread.is_alive()
    rows = [json.loads(line) for line in (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["phase"], row["lane"], row.get("jobs")) for row in rows if row.get("type") == "maintenance"] == [
        ("started", "trash", None), ("completed", "trash", {"custody_trash": held})], rows
    assert maintenance.run(data, lane="trash")["jobs"] == {"custody_trash": {"state": "done", "items": 1}}


@pytest.mark.parametrize('boot', [False, True], ids=['ordinary', 'providerless'])
@pytest.mark.parametrize('lock', [store.LOCK_NAME, 'dialog.lock'])
def test_dispatcher_reports_a_held_state_lock_once_until_a_clean_look(tmp_path, monkeypatch, boot, lock):
    from contextlib import ExitStack

    from ouroboros import dialogue_store, store_import

    data = tmp_path / 'named-lock-store'
    monkeypatch.setattr(store_import, '_lock_tier', lambda *_a: {'tier': store.TIER_NAME, 'basis': 'test'})
    monkeypatch.setattr(dialogue_store, 'probed_tier', lambda _root: store.TIER_NAME)
    store_import.ensure_current_store(data, with_children=False)
    dialogue_store.ensure(data)
    monkeypatch.setattr(maintenance, 'JOBS', {'dialogue_import': maintenance.JOBS['dialogue_import']})
    assert maintenance.due(data, lane='ordinary') == []
    notices, started, reconciled = [], [], []
    monkeypatch.setattr(maintenance, '_record', lambda _root, phase, **facts: notices.append((phase, facts)))
    monkeypatch.setattr(maintenance, 'spawn_maintenance_job', lambda *_a, **_kw: started.append(True))

    unit = maintenance.MaintenanceChild('ordinary')
    for episode in (1, 2):  # a clean look resets the deduplication
        with ExitStack() as held:
            held.enter_context(store.name_lock(data, lock, timeout_sec=0))
            if boot:
                polls = []

                def wait(_delay):
                    polls.append(True)
                    assert len(polls) <= 2, 'providerless recovery must stop retrying once the actual lock is free'
                    if len(polls) == 2:
                        held.close()
                    return False

                monkeypatch.setattr(unit._stopped, 'wait', wait)
                unit._recover_dialogue(data, data, lambda: reconciled.append(True))
                assert len(polls) == 2 and len(reconciled) == episode
            else:
                unit._run(data, data)
                unit._run(data, data)
        if not boot:
            unit._run(data, data)
        assert notices == [('deferred', {'lock': lock, 'reason': 'contention'})] * episode and not started


def test_a_failed_dialogue_child_does_not_hide_the_next_ordinary_look_refusal(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import dialogue_store

    unit = maintenance.MaintenanceChild("ordinary")
    notices = []
    refusal = {"lock_name": "dialog.lock", "reason": "contention"}
    boot_looks = iter([False, False, True])

    def read_job(*_args):
        if not next(boot_looks):
            raise store.StoreBusy("held", **refusal)
        return {}

    def busy_ordinary(*_args, **_kwargs):
        raise store.StoreBusy("held", **refusal)

    def spawn(_root, _repo, _purpose, *, args, **_kw):
        assert args == ("--dialogue-only",)
        raw = b'{"status":"failed","jobs":{"dialogue_import":{"state":"failed","items":0}}}'
        return SimpleNamespace(pid=123, returncode=1, stdout=io.BytesIO(raw), wait=lambda: 1, poll=lambda: 1)

    monkeypatch.setattr(dialogue_store, "present", lambda _root: True)
    monkeypatch.setattr(maintenance_jobs, "job", read_job)
    monkeypatch.setattr(maintenance, "_dialogue_due", lambda *_args: True)
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    monkeypatch.setattr(maintenance, "due", busy_ordinary)
    monkeypatch.setattr(maintenance, "_record", lambda _root, phase, **facts: notices.append((phase, facts)))
    monkeypatch.setattr(unit._stopped, "wait", lambda _delay: False)

    unit._recover_dialogue(tmp_path, tmp_path, lambda: pytest.fail("failed child must not reconcile"))
    unit._run(tmp_path, tmp_path)
    unit._run(tmp_path, tmp_path)

    assert [phase for phase, _ in notices] == ["deferred", "started", "failed", "deferred"]
    assert notices[0] == notices[-1] == ("deferred", {"lock": "dialog.lock", "reason": "contention"})


def test_dialogue_reconcile_contention_is_deduplicated_across_clean_looks(tmp_path, monkeypatch):
    from ouroboros import dialogue_store

    unit = maintenance.MaintenanceChild("ordinary")
    attempts = iter([False, False, True])
    notices = []

    def reconcile():
        if not next(attempts):
            raise store.StoreBusy("held", lock_name="dialog.lock", reason="contention")

    monkeypatch.setattr(dialogue_store, "present", lambda _root: True)
    monkeypatch.setattr(maintenance_jobs, "job", lambda *_args: {})
    monkeypatch.setattr(maintenance, "_dialogue_due", lambda *_args: False)
    monkeypatch.setattr(maintenance, "_record", lambda _root, phase, **facts: notices.append((phase, facts)))
    monkeypatch.setattr(unit._stopped, "wait", lambda _delay: False)

    unit._recover_dialogue(tmp_path, tmp_path, reconcile)

    assert list(attempts) == []
    assert notices == [("deferred", {"lock": "dialog.lock", "reason": "contention"})]


def test_a_refusal_naming_no_lock_of_the_bodys_own_is_reported_as_before(data, monkeypatch):
    """#3829: the store's own wait (no name lock), a contended refusal that is no ``StoreBusy``, a name that is no short
    name of the body's own lock under ``state/``, an outcome that is no word and a fault stay the plain report."""
    maintenance_jobs.record(data, "legacy_reconcile", state="done")  # the store exists
    raised = []

    def refusal(error, **facts):
        for key, value in facts.items():
            setattr(error, key, value)
        return error

    def refuse(*_args):
        raise raised[0]

    monkeypatch.setitem(maintenance.JOBS, "custody_trash", (lambda *_a: True, refuse))
    pending = {"state": "pending", "items": 0}
    for error, outcome in (
            (store.StoreBusy("the store's own wait", reason="contention"), pending),
            (refusal(OSError("refused"), reason="contention", lock_name="custody_trash.lock"), pending),
            (store.StoreBusy("held", reason="contention", lock_name="mcp/calls/server-1.lock"), pending),
            (store.StoreBusy("held", reason="credential", lock_name="custody_trash.lock"), pending),
            (refusal(RuntimeError("broken"), lock_name="custody_trash.lock"), {"state": "failed", "items": 0})):
        raised[:] = [error]
        assert maintenance.run(data, lane="trash")["jobs"] == {"custody_trash": outcome}, error


def test_a_report_names_a_lock_only_within_its_closed_schema_and_its_line_fits_the_parents_read(data, monkeypatch):
    """#3829: the parent keeps a lock's facts only on a ``pending`` job, both a short name of the body's own lock and an
    outcome word, and no other key of a job. With every job named at the longest the schema admits the line and its
    newline fit the 4096-byte read; a longer line the child prints without lock facts."""
    pending = {"state": "pending", "items": 0}

    def parsed(job):
        raw = json.dumps({"status": "completed", "jobs": {"custody_trash": job}}).encode()
        return maintenance._report_fields(raw)["jobs"]["custody_trash"]

    assert parsed(pending) == pending, "a report without lock facts reads as before"
    longest = {**pending, "lock": "a" * 48 + ".lock", "reason": "identity_unreadable"}
    assert parsed(longest) == longest
    for lock, reason in (("a" * 49 + ".lock", "contention"), ("b" * 48 + ".lock", "credential"),
                         ("mcp/calls/server-1.lock", "contention"), ("../custody_trash.lock", "contention"),
                         ("Custody.lock", "contention"), ("server_1.lock", "contention"),
                         ("custody_trash", "contention"), ("custody_trash.lock", "Contention"),
                         ("custody_trash.lock", "pid=4242"), ("custody_trash.lock", ""), ("custody_trash.lock", None),
                         (None, "contention"), (7, "contention"), (["custody_trash.lock"], "contention")):
        assert parsed({**pending, "lock": lock, "reason": reason}) == pending, (lock, reason)
    assert parsed({**pending, "lock": "custody_trash.lock"}) == pending, "a name without its outcome word"
    done = {"state": "done", "items": 1}
    assert parsed({**done, "lock": "custody_trash.lock", "reason": "contention"}) == done, "only when pending"
    assert parsed({**pending, "path": "/state/custody_trash.lock", "pid": 4242}) == pending, "no other key survives"
    widest = {**longest, "items": 2 ** 31}
    for lock, named in (("a" * 48 + ".lock", True), ("a" * 5000 + ".lock", False)):
        report = {"status": "completed", "jobs": {name: {**widest, "lock": lock} for name in maintenance.JOB_NAMES}}
        monkeypatch.setattr(maintenance, "run", lambda *_a, **_kw: report)
        raw = _child_main(monkeypatch, "--data-root", str(data))
        assert raw.endswith(b"\n") and len(raw) <= 4096, len(raw)
        expected = widest if named else {"state": "pending", "items": 2 ** 31}
        assert maintenance._report_fields(raw)["jobs"] == dict.fromkeys(maintenance.JOB_NAMES, expected)


def test_an_unchanged_hold_is_retried_only_on_the_reconcile_cadence_then_removed(data, monkeypatch):
    from ouroboros import session_scratch
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    maintenance_jobs.record(data, "legacy_reconcile", state="done")  # the store exists
    entry = data / "state" / "custody_trash" / "held-0123456789ab"
    entry.mkdir(parents=True)
    holding = [True]
    retained = [{"class": "producer_retained", "example": "its marker", "since": 1793491200.0}]
    monkeypatch.setattr(session_scratch, "release_trash_entry",
                        lambda root, path, owed=None, **kwargs: (holding[0], retained if holding[0] else []))
    spawns = []

    def spawn(root, repo, purpose, **kw):
        lane = kw["args"][kw["args"].index("--lane") + 1]
        spawns.append(lane)
        report = maintenance.run(root, lane=lane) if lane == "trash" else {"status": "completed", "jobs": {}}
        return _FakeChild(json.dumps(report).encode())

    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    unit = maintenance.MaintenanceChildren()

    def look(**kw):
        unit.tick(data, REPO, **kw)
        for lane in unit._lanes:
            if lane._thread is not None:
                lane._thread.join(10)

    look()  # a new entry: held with its recorded reason
    row = maintenance_jobs.job(data, "custody_trash")
    assert spawns.count("trash") == 1 and row["held"] and row["holds"][0]["class"] == "producer_retained"
    before = _revision(data)
    unit.trash.request()
    look(owed_only=True)  # an event or boot look over an unchanged hold spawns nothing
    assert spawns.count("trash") == 1
    unit.request(retry=True)
    look(owed_only=True)  # the cadence's retry window: tried again, still held, nothing committed
    assert spawns.count("trash") == 2 and _revision(data) == before
    holding[0] = False  # the producer's marker is gone
    unit.request(retry=True)
    look(owed_only=True)
    row = maintenance_jobs.job(data, "custody_trash")
    assert spawns.count("trash") == 3 and not entry.exists() and row["held"] == {} and "retire_owed" not in row


def test_a_lost_retirement_wake_stays_owed_beside_an_unchanged_hold_and_is_scheduled_once(data, monkeypatch):
    from ouroboros import maintenance_retirement, session_scratch

    class Busy(Exception):
        reason = "contention"

    base = data / "state" / "custody_trash"
    (base / "held-0123456789ab").mkdir(parents=True)
    retained = [{"class": "producer_retained", "example": "its marker", "since": 1793491200.0}]
    monkeypatch.setattr(session_scratch, "release_trash_entry", lambda root, path, owed=None, **kwargs: (
        path.name.startswith("held"), retained if path.name.startswith("held") else []))
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 0}  # held, nothing attempted
    assert "retire_owed" not in maintenance_jobs.job(data, "custody_trash")
    (base / "moved-0123456789ab").mkdir()
    schedule = maintenance_retirement.schedule_in
    before_removal = maintenance_jobs.job(data, maintenance_retirement.JOB)

    def refuse(*_a, **_k):
        raise Busy("the store did not answer")

    monkeypatch.setattr(maintenance_retirement, "schedule_in", refuse)
    with pytest.raises(Busy):
        maintenance.run_job(data, "custody_trash")
    assert [path.name for path in base.iterdir()] == ["held-0123456789ab"]
    assert maintenance_jobs.job(data, "custody_trash")["retire_owed"] is True
    assert maintenance_jobs.job(data, maintenance_retirement.JOB) == before_removal
    assert maintenance.due(data, lane="trash") == ["custody_trash"], "owed beside an unchanged hold"
    monkeypatch.setattr(maintenance_retirement, "schedule_in", schedule)
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 0}
    row = maintenance_jobs.job(data, "custody_trash")
    assert "retire_owed" not in row and row["held"]
    wake = maintenance_jobs.job(data, maintenance_retirement.JOB)
    assert wake["arrival"] != (before_removal or {}).get("arrival")
    assert maintenance.due(data, lane="trash") == []
    before = _revision(data)
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 0} and _revision(data) == before


def test_stop_mid_listing_records_removals_but_keeps_the_recorded_holds(data, monkeypatch):
    from ouroboros import maintenance_retirement, session_scratch

    base = data / "state" / "custody_trash"
    (base / "held-0123456789ab").mkdir(parents=True)
    retained = [{"class": "producer_retained", "example": "its marker", "since": 1793491200.0}]
    monkeypatch.setattr(session_scratch, "release_trash_entry", lambda root, path, owed=None, **kwargs: (
        path.name.startswith("held"), retained if path.name.startswith("held") else []))
    assert maintenance.run_job(data, "custody_trash")["state"] == "done"
    recorded = maintenance_jobs.job(data, "custody_trash")
    assert recorded["held"] and recorded["holds"]
    (base / "moved-a-0123456789ab").mkdir()
    (base / "moved-b-0123456789ab").mkdir()
    stop = lambda: not (base / "moved-a-0123456789ab").exists() or not (base / "moved-b-0123456789ab").exists()
    out = maintenance.run_job(data, "custody_trash", should_stop=stop)  # Stop after the first removal
    row = maintenance_jobs.job(data, "custody_trash")
    assert out == {"state": "pending", "items": 1} and row["removed"] == 1 and len(list(base.iterdir())) == 2
    assert (row["state"], row["held"], row["holds"]) == (recorded["state"], recorded["held"], recorded["holds"])
    assert "retire_owed" not in row
    assert (maintenance_jobs.job(data, maintenance_retirement.JOB) or {}).get("next_due") is not None
    assert maintenance.run_job(data, "custody_trash") == {"state": "done", "items": 1}
    assert [path.name for path in base.iterdir()] == ["held-0123456789ab"]

    # A previously stuck entry confirmed gone must wake retirement once even if Stop interrupts.
    entry = base / "stuck-0123456789ab"
    entry.mkdir()
    real_remove = maintenance_retirement._remove_entry

    def held_open(path):
        raise PermissionError(13, "a file in it is held open", str(path))

    monkeypatch.setattr(maintenance_retirement, "_remove_entry", held_open)
    assert maintenance.run_job(data, "custody_trash") == {"state": "failed", "items": 0}
    failed = maintenance_jobs.job(data, "custody_trash")
    assert set(failed["stuck"]) == {entry.name}
    monkeypatch.setattr(maintenance_retirement, "_remove_entry", real_remove)
    before = maintenance_jobs.job(data, maintenance_retirement.JOB)
    with monkeypatch.context() as ordered:
        paths = type(base).iterdir
        ordered.setattr(type(base), "iterdir", lambda path: (
            iter(sorted(paths(path), reverse=True)) if path == base else paths(path)))
        out = maintenance.run_job(data, "custody_trash", should_stop=lambda: not entry.exists())
    row = maintenance_jobs.job(data, "custody_trash")
    assert out == {"state": "pending", "items": 1}
    assert not row["stuck"] and row["held"] == failed["held"] and row["holds"] == failed["holds"]
    wake = maintenance_jobs.job(data, maintenance_retirement.JOB)
    assert wake["arrival"] != before["arrival"]
    maintenance.run_job(data, "custody_trash")
    assert maintenance_jobs.job(data, maintenance_retirement.JOB) == wake


# ---- the update door's hold and handoff (each dispatch binds the writer gate; razzant/ouroboros#5681) ----

def _checkpoint_due(monkeypatch, due=lambda *_a: True):
    monkeypatch.setitem(maintenance.FACT_FIRST, "wal_checkpoint", lambda root: True)
    monkeypatch.setitem(maintenance.JOBS, "wal_checkpoint", (due, maintenance.JOBS["wal_checkpoint"][1]))


def test_the_update_hold_reserves_no_look_keeps_it_owed_and_the_release_dispatches_it_once(data, monkeypatch):
    """While the update door holds launches a lane reserves no ordinary look and the look stays owed, so the first
    tick after the release dispatches it, once. The terminal Stop stays one-way under an open door."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    spawns, held = [], [True]
    report = json.dumps({"status": "completed", "jobs": {"wal_checkpoint": {"state": "pending", "items": 1}}}).encode()
    _checkpoint_due(monkeypatch)
    monkeypatch.setattr(maintenance, "spawn_maintenance_job",
                        lambda root, repo, purpose, **kw: spawns.append(kw["args"]) or _FakeChild(report))
    unit = maintenance.MaintenanceChild("checkpoint")
    unit._held = lambda: held[0]
    assert not unit.tick(data, REPO, owed_only=True) and unit.owed() and unit._thread is None and spawns == []
    held[0] = False
    assert unit.tick(data, REPO, owed_only=True)
    unit._thread.join(10)
    assert spawns == [("--lane", "checkpoint")] and not unit.owed()
    assert not unit.tick(data, REPO, owed_only=True), "nothing is owed after the one dispatched look"
    unit.request()
    unit.stop()
    assert not unit.tick(data, REPO) and spawns == [("--lane", "checkpoint")], "Stop is not a hold: nothing reopens it"


def test_a_lane_reading_job_facts_when_the_door_closes_starts_no_child_and_is_not_waited_for(data, monkeypatch):
    """The door closes its gate first and reads the slots afterwards: a lane already in its look meets the closed
    gate before it can spawn, so the handoff does not wait for that thread, and the refused look is owed again."""
    import threading

    from tests.test_evidence_packs import REPO

    looking, release, held, spawns = threading.Event(), threading.Event(), [False], []

    def due(*_a):
        looking.set()
        assert release.wait(10)
        return True

    _checkpoint_due(monkeypatch, due)
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_a, **_kw: spawns.append(1))
    unit = maintenance.MaintenanceChildren()
    unit.bind_hold(lambda: held[0])
    assert unit.checkpoint.tick(data, REPO) and looking.wait(10)
    held[0] = True
    assert unit.settle(0) == [] and unit.checkpoint._thread.is_alive(), "a lane thread in its look is not waited for"
    release.set()
    unit.checkpoint._thread.join(10)
    assert spawns == [] and unit.checkpoint.owed()


def test_a_launch_admitted_before_the_door_closed_is_named_until_it_publishes_then_ends_its_own_child(data, monkeypatch):
    """A launch that passed its check before the closure is in flight: the handoff names its lane, and the child it
    publishes meanwhile is ended by its own lane once its custody is written, and recorded as yielded, not unknown."""
    import threading

    from ouroboros import platform_layer
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    spawning, publish, held, child = threading.Event(), threading.Event(), [False], _FakeChild(b"")

    def spawn(root, repo, purpose, **kw):
        spawning.set()
        assert publish.wait(10)
        kw["on_spawn"](child)  # what spawn_supervised does right after Popen, before any custody I/O
        assert not child.killed.is_set(), "nothing of it is on record yet"
        return child

    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda process: process.kill())  # no signal to a made-up pid
    monkeypatch.setattr(platform_layer, "windows_end_held", lambda process, **_kw: process.kill())
    _checkpoint_due(monkeypatch)
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    unit = maintenance.MaintenanceChildren()
    unit.bind_hold(lambda: held[0])
    assert unit.checkpoint.tick(data, REPO) and spawning.wait(10)
    held[0] = True
    assert unit.settle(0) == ["checkpoint"], "a launch in flight is named although no child is published yet"
    publish.set()
    unit.checkpoint._thread.join(10)
    assert child.killed.is_set() and unit.settle(0) == [] and unit.checkpoint.owed()
    rows = [json.loads(line) for line in (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["phase"], row["exit_code"]) for row in rows] == [("yielded", -9)], rows


def test_a_child_that_exited_by_itself_before_its_late_publication_is_not_taken_for_one_the_door_ended(data, monkeypatch):
    """The door may close while a launch is between its start and its publication. A child that is still alive at
    publication is ended by its lane (the test above); one that already exited by itself was not interrupted by
    anybody: it is not signalled, keeps its own journal phase and owes no second look."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    held = [False]
    child = _FakeChild(json.dumps({"status": "completed", "jobs": {"wal_checkpoint": {"state": "pending", "items": 1}}}).encode())
    child.waited = True  # like Popen after the child's own exit: the handle reports it at once

    def spawn(root, repo, purpose, **kw):
        held[0] = True  # the door closes its gate after the launch was admitted and before it is published
        kw["on_spawn"](child)
        return child

    _checkpoint_due(monkeypatch)
    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    unit = maintenance.MaintenanceChild("checkpoint")
    unit.bind_hold(lambda: held[0])
    assert unit.tick(data, REPO)
    unit._thread.join(10)
    assert not child.killed.is_set() and not unit.owed()
    assert not (data / "logs" / "supervisor.jsonl").exists(), "a clean checkpoint pass writes no row; a yielded one does"


def test_the_handoff_asks_every_lane_before_waiting_and_names_the_child_that_does_not_end(monkeypatch):
    """Every published child is asked to end before the first wait, one window serves all lanes, and a child whose
    handle reports no exit leaves its lane named. Lane threads are not part of the question."""
    from ouroboros import platform_layer

    class Child:
        def __init__(self, ends):
            self.ends, self.asked = ends, False

        def poll(self):
            return -9 if self.asked and self.ends else None

    asked, looks = [], []

    def ask(process):  # a double: no signal may reach a made-up pid
        asked.append(process)
        process.asked = True

    monkeypatch.setattr(platform_layer, "kill_process_tree", ask)
    monkeypatch.setattr(platform_layer, "windows_end_held", lambda process, **_kw: ask(process))
    unit = maintenance.MaintenanceChildren()
    quick, stubborn = Child(True), Child(False)
    unit.ordinary._process, unit.promotion._process = quick, stubborn
    unsettled = maintenance.MaintenanceChild.unsettled
    monkeypatch.setattr(maintenance.MaintenanceChild, "unsettled", lambda lane: looks.append(len(asked)) or unsettled(lane))
    assert unit.settle(0.2) == ["promotion"]
    assert asked == [quick, stubborn] and set(looks) == {2}, "both children were asked before the first look at either"
    stubborn.ends = True
    assert unit.settle(0) == [] and asked == [quick, stubborn], "a child that ended is not asked again"


def test_the_boot_only_dialogue_call_waits_out_the_update_hold_without_reading(data, monkeypatch):
    """A providerless boot has no supervisor tick to re-offer a look: its one dialogue call is reserved even while the
    update door holds, waits in its own loop without touching a store, and runs after the release."""
    import threading

    from ouroboros import dialogue_store
    from tests.test_evidence_packs import REPO

    held, reads, done = [True], [], threading.Event()
    monkeypatch.setattr(dialogue_store, "present", lambda _root: reads.append(1) or True)
    monkeypatch.setattr(maintenance_jobs, "job", lambda *_a, **_kw: {})
    monkeypatch.setattr(maintenance, "_dialogue_due", lambda *_a: False)
    unit = maintenance.MaintenanceChild("ordinary")
    unit._held = lambda: held[0]
    assert unit.tick(data, REPO, after_dialogue=done.set)
    assert not done.wait(0.4) and reads == []
    held[0] = False
    assert done.wait(10) and reads == [1]
    unit._thread.join(10)


def _door_ends_the_child(monkeypatch, unit, children, held, *, reopens=True):
    """A spawn double for a launch the door meets after its publication: the gate closes, the door asks the
    published child to end and, if REOPENS, declines and reopens before the lane reads on. Launches after the
    first run undisturbed."""
    from ouroboros import platform_layer

    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda process: process.kill())  # no signal to a made-up pid
    monkeypatch.setattr(platform_layer, "windows_end_held", lambda process, **_kw: process.kill())
    spawned = []

    def spawn(root, repo, purpose, **kw):
        assert kw["direct_interpreter"] is True, "the handle's exit must be the helper's, never a venv redirector's"
        child = children[len(spawned)]
        spawned.append(kw["args"])
        kw["on_spawn"](child)
        if len(spawned) == 1:
            held[0] = True
            unit.end_for_update()
            held[0] = not reopens
        return child

    monkeypatch.setattr(maintenance, "spawn_maintenance_job", spawn)
    return spawned


def _phases(data):
    rows = (data / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(row)["phase"] for row in rows]


@pytest.mark.parametrize("door", ["reopens", "stays_closed", None])
def test_a_pass_the_update_door_ended_sends_no_receipt_and_is_owed_again_whatever_the_gate_says_later(
        data, monkeypatch, door):
    """The door ends a published child: that pass is over. It is journaled ``yielded`` (not ``unknown``), sends no
    receipt into the owner's chat during the handoff, and its look is owed again, also when the door has reopened
    before the lane reads why its child ended. A child nobody asked to end keeps the ordinary tail."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    receipts, held = [], [False]
    report = json.dumps({"status": "completed", "jobs": {"evidence_index": {"state": "done", "items": 1}}}).encode()
    monkeypatch.setattr(maintenance, "due", lambda _root, **_select: ["evidence_index"])
    monkeypatch.setattr(maintenance.delegate_result_taken, "deliver_receipt", lambda _root: receipts.append("taken"))
    monkeypatch.setattr(maintenance.historical_retirement, "deliver_receipt", lambda _root: receipts.append("history"))
    unit = maintenance.MaintenanceChild("ordinary")
    unit.bind_hold(lambda: held[0])
    if door:
        _door_ends_the_child(monkeypatch, unit, [_FakeChild(report)], held, reopens=door == "reopens")
    else:
        monkeypatch.setattr(maintenance, "spawn_maintenance_job", lambda *_a, **_kw: _FakeChild(report))
    assert unit.tick(data, REPO, owed_only=True)
    unit._thread.join(10)
    assert _phases(data) == ["started", "yielded" if door else "completed"]
    assert receipts == ([] if door else ["taken", "history"])
    assert unit.owed() is bool(door) and unit._yield is False, "the fact ends with its pass"


def test_a_checkpoint_pass_the_door_ended_does_not_look_again_and_a_trash_pass_keeps_its_window_and_sibling(
        data, monkeypatch):
    """A checkpoint child can report its job done and still be ended by the door: no second look follows under the
    hold. A trash child the door ended may already have removed a tree: its sibling is still asked to look, and
    the retry window of the interrupted look comes back with it."""
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    looks, held = [], [False]
    _checkpoint_due(monkeypatch, lambda *_a: looks.append(held[0]) or True)
    done = json.dumps({"status": "completed", "jobs": {"wal_checkpoint": {"state": "done", "items": 1}}}).encode()
    lanes = maintenance.MaintenanceChildren()
    lanes.bind_hold(lambda: held[0])
    _door_ends_the_child(monkeypatch, lanes.checkpoint, [_FakeChild(done)], held, reopens=False)
    assert lanes.checkpoint.tick(data, REPO)
    lanes.checkpoint._thread.join(10)
    assert looks == [False] and lanes.checkpoint.owed(), "one look; the next waits for the release"

    held[0] = False
    monkeypatch.setattr(maintenance, "due", lambda _root, **_select: ["custody_trash"])
    _door_ends_the_child(monkeypatch, lanes.trash, [_FakeChild(b"")], held)
    lanes.trash.request(retry=True)
    lanes.ordinary._owed = False
    assert lanes.trash.tick(data, REPO, owed_only=True)
    lanes.trash._thread.join(10)
    assert lanes.ordinary.owed() and lanes.trash.owed() and lanes.trash._retry


def test_the_boot_only_dialogue_call_survives_a_door_that_ended_its_child_and_reopened(data, monkeypatch):
    """A providerless boot has one dialogue call and no tick to offer another: when the door ends its child and
    reopens before the lane reads on, the call looks again, runs the import and still reaches its callback."""
    import threading

    from ouroboros import dialogue_store
    from tests.test_evidence_packs import REPO, _FakeChild

    (data / "logs").mkdir(exist_ok=True)
    held, done = [False], threading.Event()
    imported = json.dumps({"status": "completed", "jobs": {"dialogue_import": {"state": "done", "items": 1}}}).encode()
    monkeypatch.setattr(dialogue_store, "present", lambda _root: True)
    monkeypatch.setattr(maintenance_jobs, "job", lambda *_a, **_kw: {})
    monkeypatch.setattr(maintenance, "_dialogue_due", lambda *_a: True)
    unit = maintenance.MaintenanceChild("ordinary")
    unit.bind_hold(lambda: held[0])
    ended, ran = _FakeChild(b""), _FakeChild(imported)
    ran.returncode = 0  # the exit the dialogue loop reads off a child that finished
    spawned = _door_ends_the_child(monkeypatch, unit, [ended, ran], held)
    assert unit.tick(data, REPO, after_dialogue=done.set)
    assert done.wait(10), "the one call was lost with the child the door ended"
    unit._thread.join(10)
    assert spawned == [("--dialogue-only",)] * 2 and _phases(data) == ["started", "yielded", "started", "completed"]


def test_each_dispatch_of_a_look_binds_the_lanes_to_this_servers_writer_gate(data, monkeypatch):
    """The supervisor's tick and the providerless boot's dialogue call both hand out lanes that read this server's
    writer gate, with no call on the boot path: lanes nobody dispatched never hold (the child interpreter, a manual
    run), and a dispatched lane follows the gate both ways. The read imports nothing: a look is dispatched although
    the pool module is not loaded (a providerless boot; a module an interrupted merge left unimportable), holds
    nothing then, and follows the gate as soon as its owner is loaded."""
    import sys

    import supervisor.workers as workers
    from ouroboros import server_boot, server_maintenance
    from tests.test_evidence_packs import REPO

    monkeypatch.setattr(server_maintenance, "DATA_DIR", data)
    monkeypatch.setattr("ouroboros.config.REPO_DIR", REPO)
    for dispatch in (server_maintenance._tick_maintenance_child, lambda: server_boot.recover_dialogue(data, REPO)):
        lanes = maintenance.MaintenanceChildren()
        monkeypatch.setattr(maintenance, "child", lanes)
        ticks = []
        monkeypatch.setattr(lanes, "tick", lambda *_a, **_kw: ticks.append(1))
        workers.close_repo_writer_admission("managed_update:smart", "return-id")
        try:
            assert not any(lane._held() for lane in lanes._lanes), "unbound lanes never hold"
            monkeypatch.delitem(sys.modules, "supervisor.workers")
            dispatch()
            assert ticks == [1] and "supervisor.workers" not in sys.modules, "the look went out and imported no pool"
            assert not any(lane._held() for lane in lanes._lanes), "a pool that is not loaded closed no gate"
            monkeypatch.setitem(sys.modules, "supervisor.workers", workers)
            assert all(lane._held() for lane in lanes._lanes), "asked at every check: the loaded owner's gate holds"
        finally:
            monkeypatch.setitem(sys.modules, "supervisor.workers", workers)
            workers.open_repo_writer_admission()
        assert not any(lane._held() for lane in lanes._lanes)

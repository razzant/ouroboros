"""A pool worker captures its memory view in a job that lives for that one read (``memory_view_job``).

The job runs the same capture and sends the view's canonical frames down a pipe, so the worker holds what a capture
of its own would give it, byte for byte, and nothing the read allocated. Both directions of each rule are pinned:
a job that was never born leaves the capture to the worker; one that was told to read and did not deliver fails the
start; Emergency Stop reaches a running job and has nothing to ask of a worker without one.
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
import pathlib
import subprocess
import sys
import time
import types

import pytest

from ouroboros import memory_view as mv, memory_view_job as job
from ouroboros.chronicle_store import capture
from tests._context_fit_fixtures import _TASK
from tests._memory_view_context import world


def _spec(root, task=_TASK):
    return mv.view_spec_for_task(task, root)


def test_a_job_delivers_the_view_this_process_would_capture(tmp_path, monkeypatch):
    env, _memory, _rooms = world(tmp_path)
    root, here, there = env.drive_root, [], []
    local = job.held_view(root, dict(_TASK), _spec(root), rendered=here)  # no pool worker: captured in this process
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a pool worker captured in its own process"))
    held = job.held_view(root, dict(_TASK), _spec(root), rendered=there)
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and job.view_sha256(held) == job.view_sha256(local)
    assert (held.chronicle_sequence, there) == (local.chronicle_sequence, json.loads(json.dumps(here)))
    assert job.LAST_JOB["peak_bytes"] > 0 and not job._jobs
    rows = [json.loads(line) for line in (root / "state" / "process_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["scope"], row["owner_task"]) for row in rows if row.get("purpose") == "memory_view"] == [
        ("task", _TASK["id"])]


def test_a_pool_workers_context_build_holds_the_jobs_view(tmp_path, monkeypatch):
    """The whole path a start takes (``context._capture_context_core``): in a pool worker its core's view is the job's,
    equal to the one this process captures, and the job's own measures ride that view for the build's receipt."""
    from ouroboros import context

    env, memory, _rooms = world(tmp_path)
    here = context._capture_context_core(env, memory, dict(_TASK), None, None)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a pool worker captured in its own process"))
    there = context._capture_context_core(env, memory, dict(_TASK), None, None)
    assert mv.snapshot_json(there.memory_view) == mv.snapshot_json(here.memory_view)
    assert there.memory_view_sequence == here.memory_view_sequence
    assert vars(there.memory_view)["_job"] == job.LAST_JOB and job.LAST_JOB["peak_bytes"] > 0
    assert "_job" not in vars(here.memory_view)


@pytest.mark.skipif(sys.platform == "win32", reason="no such read there, and none is asked for")
def test_the_index_is_read_ahead_whole_and_stays_open_and_a_failure_is_only_named(tmp_path, monkeypatch, caplog):
    from ouroboros.chronicle_store import ChronicleStore

    index = ChronicleStore(tmp_path).index_path
    index.parent.mkdir(parents=True)
    opened, passed, real_open, real_read = [], [], os.open, os.readv
    monkeypatch.setattr(job.os, "open", lambda *a, **k: opened.append(real_open(*a, **k)) or opened[-1])
    monkeypatch.setattr(job.os, "readv", lambda fd, into: passed.append(real_read(fd, into)) or passed[-1])
    job._index_ahead(tmp_path)
    assert not opened and not caplog.records, "nothing written yet"
    index.write_bytes(b"x" * ((1 << 20) + 5))
    job._index_ahead(tmp_path)
    assert passed == [1 << 20, 5, 0] and os.fstat(opened[0]).st_size == (1 << 20) + 5, "whole, once, and still open"
    index.unlink()
    index.mkdir()
    job._index_ahead(tmp_path)
    assert "was not read ahead" in caplog.text
    for held in opened:
        os.close(held)


def test_a_job_reads_the_index_ahead_after_its_command_and_before_a_capture_of_all_rooms(tmp_path, monkeypatch):
    """Only on a Mac, never for a helper's own room, and under the owner's Pause not at all. A read that fails half way
    leaves the view what it was."""
    from ouroboros import context_timing, owner_pause
    from ouroboros.task_results import write_task_result

    env, _memory, _rooms = world(tmp_path)
    root, trace = env.drive_root, tmp_path / "trace"
    local = job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle: from here on there is an index
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    monkeypatch.setattr(job, "_ENTRY", ("-c", f"""
import os
from ouroboros import memory_view_job as j
real, capture = getattr(os, "readv", None), j._captured
def said(word):
    with open({str(trace)!r}, "a", encoding="utf-8") as out: out.write(word + " ")
def readv(fd, into):
    said("ahead")
    real(fd, into)
    raise OSError("fixture: the disk failed half way")
def captured(*args):
    said("capture")
    return capture(*args)
os.readv, j._captured = readv, captured
j.main()"""))
    with context_timing.measured_sections():
        assert mv.snapshot_json(job.held_view(root, dict(_TASK), _spec(root))) == mv.snapshot_json(local)
        assert ("memory_view.index_ahead" in context_timing.section_spans()["sections_ms"]) == (sys.platform == "darwin")
    assert 0 < job.LAST_JOB["cpu_seconds"]
    ahead = "ahead " if sys.platform == "darwin" else ""
    assert trace.read_text(encoding="utf-8") == ahead + "capture "
    job.held_view(root, dict(_TASK), dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id="1"))
    assert trace.read_text(encoding="utf-8") == ahead + "capture capture "
    write_task_result(root, _TASK["id"], "running", root_task_id=_TASK["id"])
    owner_pause.install_fence(root, _TASK["id"], request_id="pause")
    job.held_view(root, dict(_TASK), _spec(root))
    assert trace.read_text(encoding="utf-8") == ahead + "capture capture ", "told nothing, it read nothing"


def test_a_view_does_not_depend_on_the_order_a_rows_rooms_come_in(tmp_path, monkeypatch):
    """A set of rooms has another order in every process, and each job is a new process. The gist of
    a finish that opens both an outside chat and its work's Project stood under one or the other; one state, one view."""
    from ouroboros import memory_inventory
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from tests._memory_inventory_shared import append, msg

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    mv.capture_memory_view(root, dict(_TASK), _spec(root))
    bind_task_to_project(root, "told", create_project(root, "gamma", name="Gamma")["id"],
                         origin={"absent": "system"})
    append(root / "logs" / "chat.jsonl", msg("2026-09-04T00:00:00+00:00", "", chat_id=888, direction="system", task_id="told",
                                             source="presence", type="task_summary", status="completed",
                                             wake_summary="the gist of the work"))
    real, views, opened = memory_inventory.rooms_of_row, [], []
    for back in (False, True):
        def ordered(meta, *args, **kwargs):
            rooms = sorted(real(meta, *args, **kwargs), reverse=back)
            opened.extend(rooms if meta.get("task_id") == "told" else ())
            return rooms

        monkeypatch.setattr(memory_inventory, "rooms_of_row", ordered)
        views.append(mv.snapshot_json(mv.capture_memory_view(root, dict(_TASK), _spec(root))))
    assert len(set(opened)) == 2 and "the gist of the work" in views[0]
    assert views[0] == views[1]


def test_a_child_view_carries_its_parents_story_floor_through_the_job(tmp_path, monkeypatch):
    env, _memory, rooms = world(tmp_path)
    root = env.drive_root
    from ouroboros.memory_floor import FORMS_VERSION

    task = {**_TASK, "id": "kid", "delegation_role": "subagent", "story_floor": {"forms": FORMS_VERSION, "sequence": 1}}
    # The archived reply names kid's parent. Only the live task's own lineage can give it Alpha's words.
    unbound = job.held_view(root, task, _spec(root, task))
    assert unbound.spec.room_id == "1" and "alpha again" not in unbound.owner_words
    task = {**task, "parent_task_id": "bound", "root_task_id": "bound"}
    spec, here, there = _spec(root, task), [], []
    assert spec.room_id == str(rooms["alpha"])
    local = job.held_view(root, task, spec, rendered=here)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    assert mv.snapshot_json(job.held_view(root, task, spec, rendered=there)) == mv.snapshot_json(local)
    assert local.story_floor == task["story_floor"]  # the level its parent carried rides the view
    assert job.LAST_JOB and there == here
    assert any(row["text"] == "alpha again" for row in here) and "alpha again" in local.owner_words


def test_child_job_carries_a_mark_and_original_words_with_unpaired_bytes(tmp_path, monkeypatch):
    from ouroboros import chat_chain, dialogue_store, memory_inventory
    from ouroboros.memory_floor import FORMS_VERSION
    from ouroboros.tools.chronicle import _memory_mark
    from ouroboros.tools.tool_context import ToolContext
    from tests._memory_inventory_shared import msg

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    words = "Use caf\udce9"
    row = msg("2026-09-08T10:00:00+00:00", "Marked\udcef", source="web", client_message_id="marked")
    dialogue_store.append(root, "chat", row)
    address = chat_chain.format_address(chat_chain.row_address(row))
    ctx = ToolContext(repo_dir=env.repo_dir, drive_root=root, task_id="parent", current_chat_id=1)
    assert json.loads(_memory_mark(ctx, text="Keep", address=address, quote=row["text"]))["ok"]
    task = {**_TASK, "id": "kid-main", "parent_task_id": "parent", "delegation_role": "subagent",
            "story_floor": {"forms": FORMS_VERSION, "sequence": 1},
            "governing_owner_words": [{"source": "initial_user", "text": words, "ref": "chat 1 / file"}]}
    spec, here, there = dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id="1", room_page=False), [], []
    monkeypatch.setattr(memory_inventory, "open_room_rows", lambda *a, **kw: pytest.fail("read an unrequested room"))
    local = job.held_view(root, task, spec, rendered=here)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("the child view never reached the job"))
    remote = job.held_view(root, task, spec, rendered=there)
    assert mv.snapshot_json(remote) == mv.snapshot_json(local)
    assert remote.active and set(remote.room) == {"room_id", "label", "lane1"}
    assert r'[JSON literal] "Marked\udcef"' in mv.render_room(remote) and any(r["text"] == row["text"] for r in there)
    assert local.story_floor == task["story_floor"]  # the level its parent carried rides the view
    assert here and there == here  # the rows of my human's words its block printed, for the brief beside it
    assert any(row["text"] == words for row in there) and r'[JSON literal] "Use caf\udce9"' in local.owner_words


def test_under_the_owners_pause_a_job_is_told_nothing_and_one_beside_it_reads(tmp_path, monkeypatch, caplog):
    """The command to read is sent under the owner's Pause's own exclusion. Under a Pause over the task's own tree and
    without a grant the job reads nothing and the capture stays in the worker, named in the log and on the view.
    Another tree's Pause holds nothing here. (With its grant: ``test_owner_pause``, ``test_budget_pause_lineage``.)"""
    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle
    for task_id in (_TASK["id"], "another"):
        write_task_result(root, task_id, "running", root_task_id=task_id)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    owner_pause.install_fence(root, "another", request_id="pause-another")
    assert job.held_view(root, dict(_TASK), _spec(root)).active and job.LAST_JOB["peak_bytes"] > 0
    job.LAST_JOB.clear()
    owner_pause.install_fence(root, _TASK["id"], request_id="pause")
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        held = job.held_view(root, dict(_TASK), _spec(root))
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and not job._jobs and not job.LAST_JOB
    assert "was not told to read (OwnerPauseRefused" in vars(held)["_job"]["captured_here"]
    assert vars(held)["_job"]["captured_here"] in caplog.text


def test_the_owners_pause_is_never_kept_waiting_for_a_job_to_read_its_record(tmp_path, monkeypatch):
    """A large record waits for its reader in the pipe, under no lock: a Pause pressed while a held-back job has not
    read it yet is installed at once (it waits at most ``store.STORE_WAIT_SEC`` for the tree's launch lock, less than
    this job's delay), and the command then finds the Pause: the job is told nothing and the worker captures."""
    import threading

    from ouroboros import owner_pause, store
    from ouroboros.task_results import write_task_result

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))
    write_task_result(root, _TASK["id"], "running", root_task_id=_TASK["id"])
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    monkeypatch.setattr(job, "_ENTRY", ("-c", (
        f"import sys, time; time.sleep({store.STORE_WAIT_SEC + 2}); o = sys.stdout.buffer; "
        "sys.stdin.buffer.readline(); o.write(b'R\\n'); o.flush(); sys.stdin.buffer.readline()")))
    task, seen = {**_TASK, "text": "x" * 262_144}, {}
    thread = threading.Thread(target=lambda: seen.update(view=job.held_view(root, task, _spec(root))), daemon=True)
    thread.start()
    while not job._jobs and thread.is_alive():
        time.sleep(0.01)
    _fence, created = owner_pause.install_fence(root, _TASK["id"], request_id="pause")  # LaunchBusy were it locked out
    thread.join(timeout=120)
    assert created and not thread.is_alive() and not job._jobs
    assert "was not told to read (OwnerPauseRefused" in vars(seen["view"])["_job"]["captured_here"]


@pytest.mark.parametrize("writes", [False, True])
def test_a_job_caches_its_bytecode_only_where_its_worker_does(tmp_path, monkeypatch, writes):
    """A worker writes bytecode only into its data dir's prefix (``worker_process.write_bytecode_to_prefix_only``); its
    job follows that worker, so a start does not compile the capture's modules again, and writes nowhere otherwise."""
    from ouroboros import process_custody

    env, _memory, _rooms = world(tmp_path)
    root, seen = env.drive_root, {}
    job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(sys, "dont_write_bytecode", not writes)

    def started(_cmd, **kwargs):
        seen.update(kwargs["env"])
        raise OSError("fixture: no process")

    monkeypatch.setattr(process_custody, "spawn_supervised", started)
    job.held_view(root, dict(_TASK), _spec(root))
    assert ("PYTHONDONTWRITEBYTECODE" in seen) == (not writes)


def test_a_diagnostic_relay_that_cannot_be_made_leaves_the_capture_to_this_process(tmp_path, monkeypatch, caplog):
    import contextlib

    from ouroboros import process_logging

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())

    @contextlib.contextmanager
    def refused():
        raise RuntimeError("Cannot prepare diagnostic child output relay; child not started")
        yield

    monkeypatch.setattr(process_logging, "relayed_child_output", refused)
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        held = job.held_view(root, dict(_TASK), _spec(root))
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and "could not start (RuntimeError" in caplog.text


def test_a_record_that_does_not_reach_a_live_job_ends_it_and_the_capture_stays_here(tmp_path, monkeypatch, caplog):
    """The worker's write of the record fails while the job lives and waits for it: neither waits for the other (the
    job ends at its closed pipe), and the capture is this process's."""
    from ouroboros import process_custody

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "_ENTRY", ("-c", "import sys; sys.stdin.buffer.readline()"))
    real = process_custody.spawn_supervised

    class Refusing:
        def __init__(self, pipe):
            self.pipe = pipe

        def write(self, _data):
            raise OSError("fixture: the write failed")

        def __getattr__(self, name):
            return getattr(self.pipe, name)

    def spawned(*args, **kwargs):
        proc = real(*args, **kwargs)
        proc.stdin = Refusing(proc.stdin)
        return proc

    monkeypatch.setattr(process_custody, "spawn_supervised", spawned)
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        held = job.held_view(root, dict(_TASK), _spec(root))
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and not job._jobs
    assert "did not come to its read" in caplog.text


def test_a_launch_that_is_refused_leaves_the_capture_to_this_process(tmp_path, monkeypatch, caplog):
    from ouroboros import process_custody
    from ouroboros.owner_pause import OwnerPauseRefused

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())

    def refused(*_args, **_kwargs):
        raise OwnerPauseRefused("owner_pause")

    monkeypatch.setattr(process_custody, "spawn_supervised", refused)
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        held = job.held_view(root, dict(_TASK), _spec(root))
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and "could not start (OwnerPauseRefused" in caplog.text


@pytest.mark.parametrize("entry,why", [
    (("-c", "pass"), "did not come to its read"),
    (("-c", "import sys; sys.stdout.buffer.write(b'N the task bindings did not answer\\n')"),
     "the task bindings did not answer"),
    # A line that is neither its word of birth nor its refusal, from a job that then waits for its request: no wait
    # for it (a text-mode ``R`` on Windows is such a line), it is ended and the capture is this process's.
    (("-c", "import sys; sys.stdout.buffer.write(b'R\\r\\n'); sys.stdout.buffer.flush(); sys.stdin.read()"),
     "did not come to its read"),
])
def test_a_job_that_was_never_born_leaves_the_capture_to_this_process(tmp_path, monkeypatch, caplog, entry, why):
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_ENTRY", entry)
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        held = job.held_view(root, dict(_TASK), _spec(root))
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and why in caplog.text


def test_a_job_the_bindings_do_not_answer_leaves_a_moved_work_where_its_worker_last_knew_it(tmp_path, monkeypatch):
    """Only the worker's second read succeeds. Even with a carried room it needs that map to place a moved reply
    when the job cannot read the bindings, whether the worker started with an old map or none."""
    from ouroboros import store, store_bindings
    from ouroboros.memory_view_events import CARRIED_NAMES
    from tests._memory_inventory_shared import append, msg

    env, _memory, rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle
    append(root / "logs" / "chat.jsonl",
           msg("2026-09-04T00:00:00+00:00", "MOVED WORK", direction="out", task_id="moved"))
    # Commit as another worker would, without refreshing this process's map when dating the room.
    store_bindings.bind(root, {"task_id": "moved", "project_id": "beta", "project_chat_id": rooms["beta"],
                               "origin_absent": "system"}, {})
    assert "bound" in store_bindings.last_known(root)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_ENTRY", ("-c", """
from ouroboros import memory_view_job as j, store, store_bindings
def busy(*_args):
    raise store.StoreBusy("fixture: another writer holds it")
store_bindings._current = busy
j.main()"""))

    current = store_bindings._current

    def contended(*args):
        waits.append(store.bounded_wait(store.STORE_WAIT_SEC))
        if len(waits) == 2:
            return current(*args)
        raise store.StoreBusy("fixture: another writer holds it")

    monkeypatch.setattr(store_bindings, "_current", contended)
    for room, stands in (("1", False), (str(rooms["beta"]), True)):
        child = {"id": "h1", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "t1", "root_task_id": "t1",
                 "memory_view": {"room_lanes": True}, "metadata": {CARRIED_NAMES: [f"room:{room}"]}}
        waits = []
        assert "moved" not in store_bindings.last_known(root)
        spec = _spec(root, child)
        assert waits == [0, 0]
        assert spec.room_id == room and "moved" in store_bindings.last_known(root)
        with store_bindings.read_before(root, 0):
            assert _spec(root, child) == spec and len(waits) == 3  # no new probe under the lock
        view = job.held_view(root, child, spec)
        assert "StoreBusy" in vars(view)["_job"]["captured_here"]
        assert view.active and view.room["room_id"] == room
        assert any("MOVED WORK" in row["line"] for row in view.room["lane1"]) is stands, room
        store_bindings.forget(root)  # the next worker starts cold


def test_after_emergency_stop_a_job_that_was_not_born_is_not_replaced_by_a_capture_here(tmp_path, monkeypatch):
    env, _memory, _rooms = world(tmp_path)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "_ENTRY", ("-c", "pass"))  # ends at birth, as a job the stop reached does
    monkeypatch.setattr(job, "_stopped", True)
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a stopped worker captured in its own process"))
    with pytest.raises(job.ViewJobFailed, match="was stopped") as lost:
        job.held_view(env.drive_root, dict(_TASK), _spec(env.drive_root))
    assert lost.value.stopped


_BORN = ("import sys; o = sys.stdout.buffer; sys.stdin.buffer.readline(); o.write(b'R\\n'); o.flush(); "
         "sys.stdin.buffer.readline(); ")  # its record, its word of birth, its command


@pytest.mark.parametrize("entry,said", [
    (_BORN, "exit"),  # it took the request and ended
    (_BORN + "o.write(b'\\tH\\t{\"sequence\": 1, \"rendered\": [], \"window\": {}}\\nspec\\t{}\\n')", "exit"),  # inside its view
    (_BORN + "o.write(b'\\tX\\t{\"error\": \"MemoryError: no room\"}\\n')", "MemoryError: no room"),  # its own named failure
    (_BORN + "o.write(b'\\tH\\t{\"sequence\": 1, \"rendered\": [], \"window\": {}}\\nstory\\n\\n"
             "\\tX\\t{\"error\": \"MemoryError: a frame\"}\\n')", "MemoryError: a frame"),  # named while it sent its view
    # The real job, whose second piece of a field has no bytes: its own failure is named, not a frame cut before it.
    ("from ouroboros import memory_view_job as j; j.frames = lambda _view: iter([('story', None), ('story', '\\ud800')]); "
     "j.main()", "surrogates not allowed"),
    (_BORN + "o.write(b'\\n\\tX\\t[]\\n')", "no view"),  # a failure line that is no object
    # A stray line where its head belongs, then more than a pipe holds from a job that never ends by itself: the
    # worker does not wait for it, and what is no frame is no raw decoding error either.
    (_BORN + "o.write(b'a stray line\\n' + b'x' * 300000); o.flush(); sys.stdin.read()", "exit None"),
    (_BORN + "o.write(b'\\tH\\t{\"sequence\": 1, \"rendered\": [], \"window\": {}}\\nbad\\tnot-json\\n'); o.flush(); "
             "sys.stdin.read()", "no view"),
])
def test_a_job_that_began_its_read_and_did_not_deliver_loses_the_attempt(tmp_path, monkeypatch, entry, said):
    env, _memory, _rooms = world(tmp_path)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_ENTRY", ("-c", entry))
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a second capture followed a failed job"))
    job.bind_turn("handed-row", lambda: pytest.fail("a job that delivered nothing was reported as ended"))
    with pytest.raises(job.ViewJobFailed, match=said) as lost:
        job.held_view(env.drive_root, dict(_TASK), _spec(env.drive_root))
    assert lost.value.attempt_lost and not lost.value.stopped and not job._jobs and not job.LAST_JOB


def test_a_nested_capture_and_a_changed_source_stay_in_this_process(tmp_path, monkeypatch, caplog):
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle
    monkeypatch.setattr(job, "_from_job", lambda *_a, **_k: pytest.fail("a job was started"))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    assert job._here(root) is None  # a pool worker with its source as it started: a job may run
    from ouroboros.extension_import_staging import _module_key
    edited = tmp_path / "plugin.py"
    edited.write_text("", encoding="utf-8")
    os.utime(edited, (time.time() + 60,) * 2)
    for name, veto in ((_module_key("telegram"), False), ("ouroboros.edited_core", True)):
        monkeypatch.setitem(sys.modules, name, types.SimpleNamespace(__file__=str(edited)))
        assert ("changed on disk" in (job._here(root) or "")) is veto, name  # a skill's code is not the job's
        monkeypatch.delitem(sys.modules, name)
    with capture(root):
        assert job._here(root) == ""  # inside another capture: that capture's state, read here
    monkeypatch.setattr(job, "JOBS_SINCE", 1.0)  # every module is newer than this process's start
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        job.held_view(root, dict(_TASK), _spec(root))
    assert "changed on disk since this process started" in caplog.text


def test_a_pool_worker_keeps_no_story_of_an_ended_turn_and_the_server_keeps_its_own(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from supervisor.worker_process import run_worker_task

    (tmp_path / "logs").mkdir()
    monkeypatch.setattr(mv, "_STORIES", type(mv._STORIES)({"index": ("a story a tool of the turn captured",)}))
    agent = SimpleNamespace(handle_task=lambda _task: [])
    task = {"id": "turn", "chat_id": 42, "text": "Work", "_execution_owner": {"kind": "pooled", "lane": "project"}}
    run = lambda: run_worker_task(agent, dict(task), wid=0, out_q=SimpleNamespace(put=lambda _frame: None, put_nowait=lambda _frame: None),  # noqa: E731
                                  repo_dir=str(tmp_path), drive_root=str(tmp_path))
    run()
    assert mv._STORIES, "a turn on a server thread leaves the server's readers their story"
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    run()
    assert not mv._STORIES


def test_a_job_published_after_the_stop_is_asked_to_end_and_one_whose_custody_failed_is_not_kept(tmp_path, monkeypatch,
                                                                                                caplog):
    from ouroboros import process_custody

    monkeypatch.setattr(job, "LAST_JOB", {})
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        monkeypatch.setattr(job, "_jobs", set())
        monkeypatch.setattr(job, "_stopped", True)  # the stop came between its start and its publication
        job._published(proc)
        assert proc.wait(timeout=10) != 0
    finally:
        proc.kill() if proc.poll() is None else None
        proc.wait()
    job._jobs.clear()  # that one was this test's own to forget
    monkeypatch.setattr(job, "_stopped", False)
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    local = job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    job.bind_turn("handed-row", lambda: pytest.fail("no job read anything, and one was reported as ended"))
    with caplog.at_level(logging.WARNING, logger=job.__name__):
        job.held_view(root, {**_TASK, "handle": object()}, _spec(root))  # nothing to send a job: captured here
    assert "its task record is not plain data" in caplog.text and not job.LAST_JOB.get("peak_bytes")
    monkeypatch.setattr(process_custody, "record_process", lambda *_a, **_k: (_ for _ in ()).throw(OSError("no space")))
    held = job.held_view(root, dict(_TASK), _spec(root))  # the door ended its child: nothing was read, captured here
    assert mv.snapshot_json(held) == mv.snapshot_json(local) and not job._jobs


def test_a_jobs_custody_owner_is_the_row_its_worker_was_handed(tmp_path, monkeypatch):
    """A retried Presence turn builds under another, physical id; the supervisor counts the handed row as living, so
    that row owns the job (a reaper never takes a living turn's job for an orphan). Outside a turn, the task's own.
    That row's heartbeat goes out once a job, after the job has exited, and says its size (its room is free for another
    start); while a job runs and after the turn no size is named, or a beat would free the room of a job still to end."""
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    born, beats, published = [], [], job._published

    def publish(proc):
        born.append((proc, dict(job.LAST_JOB)))
        published(proc)

    monkeypatch.setattr(job, "_published", publish)
    job.bind_turn("handed-row", lambda: beats.append((born[-1][0].returncode, job.LAST_JOB.get("peak_bytes", 0) > 0)))
    for task_id in ("physical-retry", "a-second-build"):
        job.held_view(root, {**_TASK, "id": task_id}, _spec(root))
    assert beats == [(0, True)] * 2 and [named for _proc, named in born] == [{}, {}]
    job.release_turn()
    assert not job.LAST_JOB
    job.held_view(root, {**_TASK, "id": "own-id"}, _spec(root))
    assert len(beats) == 2, "an ended turn beats no more"
    rows = [json.loads(line) for line in (root / "state" / "process_ledger.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["owner_task"] for row in rows if row.get("purpose") == "memory_view"] == ["handed-row", "handed-row", "own-id"]


def test_a_job_ends_once_its_workers_end_of_the_pipe_is_gone_and_lives_while_it_is_held():
    code = ("import sys, threading, time; sys.path.insert(0, sys.argv[1]); from ouroboros import memory_view_job as j; "
            "threading.Thread(target=j._end_with_worker, daemon=True).start(); time.sleep(60)")
    proc = subprocess.Popen([sys.executable, "-c", code, str(pathlib.Path(job.__file__).resolve().parents[1])],
                            stdin=subprocess.PIPE)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            proc.wait(timeout=5)  # its worker holds the pipe: it reads on
        proc.stdin.close()
        assert proc.wait(timeout=20) == 0
    finally:
        proc.kill() if proc.poll() is None else None
        proc.wait()


def test_emergency_stop_reaches_a_running_job_and_asks_nothing_without_one(monkeypatch):
    monkeypatch.setattr(job, "_stopped", False)  # the stop below marks this process; the mark ends with this test
    assert job.stop_jobs(request_only=True) == []
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        monkeypatch.setattr(job, "_jobs", {proc})
        assert [row["pid"] for row in job.stop_jobs(request_only=True)] == [proc.pid]
        assert proc.wait(timeout=10) != 0
        assert job.stop_jobs(request_only=True) == []  # an ended job is nobody to ask
    finally:
        proc.kill() if proc.poll() is None else None
        proc.wait()

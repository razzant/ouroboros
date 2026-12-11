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
import subprocess
import sys
import time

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


def test_a_child_view_carries_its_parents_story_floor_through_the_job(tmp_path, monkeypatch):
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    from ouroboros.memory_floor import FORMS_VERSION

    task = {**_TASK, "id": "kid", "delegation_role": "subagent", "story_floor": {"forms": FORMS_VERSION, "sequence": 1}}
    spec, here, there = dataclasses.replace(mv.ROLE_DEFAULTS["child"], room_id="1"), [], []
    local = job.held_view(root, task, spec, rendered=here)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    assert mv.snapshot_json(job.held_view(root, task, spec, rendered=there)) == mv.snapshot_json(local)
    assert local.story_floor == task["story_floor"]  # the level its parent carried rides the view
    assert here and there == here  # the rows of my human's words its block printed, for the brief beside it


def test_a_paused_roots_start_still_captures_through_its_job_while_its_tools_are_held(tmp_path, monkeypatch):
    """A start builds its context before its loop meets the owner's Pause (a Resume and a cold wake build under the
    fence they are about to open), and the build has never been an operation of the paused tree: the job's launch is
    admitted under a closed fence, as the capture in the worker was, while a tool launch of that root is refused."""
    from types import SimpleNamespace

    from ouroboros import owner_pause
    from ouroboros.task_results import write_task_result

    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle
    write_task_result(root, _TASK["id"], "running", root_task_id=_TASK["id"])
    owner_pause.install_fence(root, _TASK["id"], request_id="pause")
    member = SimpleNamespace(task_id=_TASK["id"], drive_root=root, task_metadata={})
    with pytest.raises(owner_pause.OwnerPauseRefused):
        with owner_pause.operation_start(member):
            pytest.fail("a paused root's tool launch was admitted")
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("the job's launch was refused: captured here"))
    assert job.held_view(root, dict(_TASK), _spec(root)).active and job.LAST_JOB["peak_bytes"] > 0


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
    (("-c", "pass"), "ended at birth"),
    (("-c", "print('N the task bindings did not answer', flush=True)"), "the task bindings did not answer"),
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


def test_after_emergency_stop_a_job_that_was_not_born_is_not_replaced_by_a_capture_here(tmp_path, monkeypatch):
    env, _memory, _rooms = world(tmp_path)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "_ENTRY", ("-c", "pass"))  # ends at birth, as a job the stop reached does
    monkeypatch.setattr(job, "_stopped", True)
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a stopped worker captured in its own process"))
    with pytest.raises(job.ViewJobFailed, match="was stopped"):
        job.held_view(env.drive_root, dict(_TASK), _spec(env.drive_root))


@pytest.mark.parametrize("entry", [
    ("-c", "import sys; print('R', flush=True); sys.stdin.readline()"),  # it took the request and ended
    ("-c", "import sys; print('R', flush=True); sys.stdin.readline(); print('\\tH\\t{\"sequence\": 1, \"rendered\": [], "
           "\"window\": {}}\\nspec\\t{}', flush=True)"),  # it ended inside its view
])
def test_a_job_that_began_its_read_and_did_not_deliver_fails_the_start(tmp_path, monkeypatch, entry):
    env, _memory, _rooms = world(tmp_path)
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    monkeypatch.setattr(job, "_ENTRY", entry)
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("a second capture followed a failed job"))
    with pytest.raises(job.ViewJobFailed):
        job.held_view(env.drive_root, dict(_TASK), _spec(env.drive_root))
    assert not job._jobs


def test_a_nested_capture_and_a_changed_source_stay_in_this_process(tmp_path, monkeypatch, caplog):
    env, _memory, _rooms = world(tmp_path)
    root = env.drive_root
    job.held_view(root, dict(_TASK), _spec(root))  # activates the chronicle
    monkeypatch.setattr(job, "_from_job", lambda *_a, **_k: pytest.fail("a job was started"))
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})  # this test's own: a later test of this process reads none
    assert job._here(root, dict(_TASK)) is None  # a pool worker with its source as it started: a job may run
    with capture(root):
        assert job._here(root, dict(_TASK)) == ""  # inside another capture: that capture's state, read here
    assert job._here(root, {**_TASK, "handle": object()}) == "its task record is not plain data"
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

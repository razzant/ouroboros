"""The worker readiness contract: a spawned or respawned slot is unassignable until its child confirms ready.

What is pinned, on fake process objects (no child is ever forked here):

* spawn installs every slot ``reaping`` and hands the whole set to the ONE readiness seam;
* respawn installs its fresh slot the same way, through the same seam, carrying its attempt count;
* the seam opens a slot only on the child's OWN ``worker_ready`` row (matched by pid); its checkout
  SHA comparison is diagnostic and never changes admission; a foreign pid's row does not open it;
* which process a row names (births, else the pid): tests/test_worker_readiness_identity.py;
* no ``worker_ready`` inside the window -> the child is torn down (process tree), the slot is
  replaced through ``respawn_worker`` and a typed ``worker_ready_timeout`` row names slot, pid,
  wait and reason; its own entry progress permits one extension to the birth-relative ceiling;
* the replacement loop parks at ``WORKER_READY_MAX_ATTEMPTS``. Conversation retries on its own interval;
* a refused custody registration costs a readiness attempt; other project boot deaths go to the crash detector;
* the event reader treats a missing ``events.jsonl`` as an EMPTY read (not written yet at spawn,
  the rotator's rename->touch instant, removed by hand): the watcher keeps polling and the row is
  found on whichever side of a rotation it landed;
* watcher failure records ``worker_ready_watcher_error`` and uses bounded replace/park;
  unknown teardown keeps the reservation and its attempt for the reaper, never opening a
  live unready actor; the reaper continues the same count once it observes the death;
* the assignment path is unchanged for a ready slot: ``assign_tasks`` skips a booting slot and
  dispatches to the open one, and a slot the seam opened is dispatched to like any other.

Readiness is deliberately NOT process liveness (``proc.is_alive``) and NOT the task idle rail: a
child deadlocked on a lock inherited across fork is alive and holds no task.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ouroboros.host_notice import mind_text
from ouroboros.utils import append_jsonl
from tests.worker_pool_support import double_tree_kill


class _FakeProc:
    def __init__(self, pid: int, *, alive: bool = True, exitcode=None):
        self.pid = pid
        self._alive = alive
        self.exitcode = exitcode
        self.joined = False
        self.daemon = False

    def start(self):
        pass

    def is_alive(self):
        return self._alive

    def join(self, timeout=None):
        self.joined = True


def _rows(path, event_type: str) -> list:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("type") == event_type:
            out.append(row)
    return out


@pytest.fixture
def pool(monkeypatch, tmp_path):
    """The pool facade rebound to a throwaway root with no live workers."""
    import queue as stdqueue

    from supervisor import queue, task_reaper, workers
    from supervisor import worker_pool_lifecycle as lifecycle

    # Unconfirmed teardown hands a job to the reaper: keep it in this test, never a live thread.
    monkeypatch.setattr(queue, "_reap_queue", stdqueue.Queue())
    monkeypatch.setattr(queue, "_ensure_reaper_started", lambda: None)
    monkeypatch.setattr(task_reaper, "_deferred_reap_jobs", [])
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "REPO_DIR", tmp_path)
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(workers, "load_state", lambda: {"current_sha": "abc123", "owner_chat_id": 0})
    # A prior TestClient lifespan in the same xdist worker leaves the process-lifetime
    # event bus latched (server shutdown calls shutdown_event_q()); these tests pin the
    # readiness seam, never the bus, so the latch is isolated here — the precedent of
    # tests/test_promote_event_transport.py::_isolate_event_bus_shutdown_latch and
    # tests/test_inflight_indicator_seams.py (seen red once in the rc.15 battery).
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    return SimpleNamespace(workers=workers, lifecycle=lifecycle, root=tmp_path)


def _wait_for(predicate, timeout: float = 5.0):
    deadline = time.time() + timeout
    while not predicate() and time.time() < deadline:
        time.sleep(0.01)
    return predicate()


# ---------------------------------------------------------------------------
# (a) spawn and (b) respawn both install booting slots through the one seam
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(("start", "count", "cap"), [
    ("spawn_workers", None, 1),
    ("spawn_workers", 2, 10),
    ("ensure_worker_pool_started", 0, 3),
])
def test_spawn_installs_every_slot_booting_and_hands_the_set_to_the_readiness_seam(pool, monkeypatch, cap, count, start):
    workers = pool.workers
    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = object()
    created = []

    def make_process(*_args, **_kwargs):
        proc = _FakeProc(1000 + len(created))
        created.append(proc)
        return proc

    fake_ctx.Process.side_effect = make_process
    monkeypatch.setattr(workers, "_CTX", fake_ctx)
    monkeypatch.setattr(workers.mp, "get_context", lambda _method: fake_ctx)
    monkeypatch.setattr(workers, "get_event_q", lambda: object())   # the seam, not the bus
    monkeypatch.setattr(workers, "_EVENT_Q_GENERATION", "test-generation")
    handed = []
    monkeypatch.setattr(
        workers, "_verify_worker_sha_after_spawn",
        lambda slots, cursor, *rest: handed.append((dict(slots), cursor, rest)),
    )

    monkeypatch.setenv("OUROBOROS_MAX_WORKERS", str(cap))
    launch = getattr(workers, start)
    launch() if count is None else launch(count)

    assert sorted(workers.WORKERS) == list(range(count or 1))
    from ouroboros.runtime_limits import get_max_workers

    assert get_max_workers() == cap  # the owner's cap is read live, never bound at the start
    assert all(slot.reaping for slot in workers.WORKERS.values()), "a fresh slot must not be assignable"
    assert _wait_for(lambda: bool(handed))
    slots, cursor, rest = handed[0]
    assert slots == workers.WORKERS
    assert isinstance(cursor, tuple) and len(cursor) == 3
    attempt, spawned_at = rest
    assert attempt == 1 and 0 < spawned_at <= time.time()  # the window counts from the child's birth


def test_respawn_installs_the_fresh_slot_booting_through_the_same_seam_with_its_attempt(pool, monkeypatch):
    workers = pool.workers
    old = workers.Worker(wid=3, proc=_FakeProc(111, alive=False), in_q=MagicMock(), busy_task_id=None, reaping=True, process_birth="test-birth")
    workers.WORKERS[3] = old
    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = MagicMock()
    fake_ctx.Process.side_effect = lambda *_a, **_k: _FakeProc(222)
    monkeypatch.setattr(workers, "_get_ctx", lambda: fake_ctx)
    monkeypatch.setattr(workers, "get_event_q", lambda: object())
    handed = []
    monkeypatch.setattr(
        workers, "_verify_worker_sha_after_spawn",
        lambda slots, cursor, *rest: handed.append((dict(slots), cursor, rest)),
    )

    assert workers.respawn_worker(3) is True
    fresh = workers.WORKERS[3]
    assert fresh is not old and fresh.reaping is True and fresh.busy_task_id is None
    assert _wait_for(lambda: len(handed) == 1)
    assert handed[0][0] == {3: fresh} and handed[0][2][0] == 1 and 0 < handed[0][2][1] <= time.time()

    assert workers.respawn_worker(3, ready_attempt=2) is False  # a live replacement is not ours to evict
    fresh.proc._alive = False
    assert workers.respawn_worker(3, ready_attempt=2) is True
    assert fresh.proc._ouroboros_stop_socket.fileno() == -1  # old Process is still retained here
    assert _wait_for(lambda: len(handed) == 2)
    assert handed[1][0] == {3: workers.WORKERS[3]} and handed[1][2][0] == 2


# ---------------------------------------------------------------------------
# The seam itself, run synchronously on fake slots
# ---------------------------------------------------------------------------

@pytest.fixture
def seam(pool, monkeypatch, request):
    """A short window, a recorded teardown and a recorded respawn around the real seam.

    The cursor is taken over a seeded ``events.jsonl`` (one noise row) unless the test asks,
    through the indirect parameter ``"missing"``, for the log not to exist at spawn.
    """
    lifecycle = pool.lifecycle
    killed, respawned, sent = [], [], []
    monkeypatch.setattr(lifecycle, "WORKER_READY_WINDOW_SEC", 0.3)
    def kill(pid, **_k):
        killed.append(pid)
        for slot in pool.workers.WORKERS.values():
            if slot.proc.pid == pid:
                slot.proc._alive = False
    double_tree_kill(monkeypatch, kill)
    def respawn(wid, *, expected_worker, **kw):
        assert pool.workers.WORKERS[wid] is expected_worker
        respawned.append((wid, kw))
    monkeypatch.setattr(lifecycle, "respawn_worker", respawn)
    # What a reader is told: the phrase, then its step and raw details (host_notice).
    monkeypatch.setattr(pool.workers, "send_with_budget",
                        lambda chat_id, text, **_k: sent.append((chat_id, text + mind_text(_k.get("progress_meta") or {}))))
    events = pool.root / "logs" / "events.jsonl"
    if getattr(request, "param", "seeded") != "missing":
        append_jsonl(events, {"type": "noise"})
    cursor = lifecycle.events_log_cursor()
    return SimpleNamespace(
        run=lifecycle._verify_worker_sha_after_spawn, cursor=cursor, events=events,
        supervisor=pool.root / "logs" / "supervisor.jsonl",
        killed=killed, respawned=respawned, sent=sent,
    )


def _booting_slot(pool, wid: int, pid: int, **proc_kwargs):
    slot = pool.workers.Worker(wid=wid, proc=_FakeProc(pid, **proc_kwargs), in_q=MagicMock(), busy_task_id=None, reaping=True, booting=True, process_birth="test-birth")
    pool.workers.WORKERS[wid] = slot
    return slot


def test_the_slot_opens_only_on_its_own_worker_ready_row_and_verifies_the_sha(pool, seam):
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 0, "pid": 5001, "git_sha": "abc123"})

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is False, "the child confirmed ready: the slot is assignable"
    assert seam.killed == [] and seam.respawned == []
    verify = _rows(seam.supervisor, "worker_sha_verify")
    assert len(verify) == 1
    assert verify[0]["ok"] is True and verify[0]["worker_id"] == 0 and verify[0]["worker_pid"] == 5001
    assert verify[0]["relation"] == "equal"
    assert verify[0]["slot_opened"] is True and verify[0]["attempt"] == 1
    assert _rows(seam.supervisor, "worker_ready_timeout") == []


@pytest.mark.parametrize("pid,birth", [(4999, "test-birth"), (5001, "old-birth")])
def test_a_foreign_pid_or_late_old_birth_row_does_not_open_the_slot(pool, seam, pid, birth):
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": birth, "worker_id": 0, "pid": pid, "git_sha": "abc123"})

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is True
    assert seam.killed == [5001] and seam.respawned == [(0, {"ready_attempt": 2})]


@pytest.fixture
def boot_clock(pool, monkeypatch):
    """Advance only the readiness clock; no real wait or fabricated ready signal."""
    clock = SimpleNamespace(now=1000.0, on_tick=lambda: None)

    def sleep(seconds):
        clock.now += seconds
        clock.on_tick()

    monkeypatch.setattr(pool.lifecycle, "time", SimpleNamespace(time=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(pool.lifecycle, "WORKER_READY_WINDOW_SEC", 1.0)
    monkeypatch.setattr(pool.lifecycle, "WORKER_READY_CEILING_SEC", 3.0)
    return clock


def test_own_entry_progress_allows_ready_after_the_initial_window(pool, seam, boot_clock):
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_starting", "worker_id": 0, "pid": 5001})

    def ready_later():
        if boot_clock.now == 1002.0:
            append_jsonl(seam.events, _READY_ROW)

    boot_clock.on_tick = ready_later
    seam.run({0: slot}, seam.cursor, 1, 1000.0)

    assert not slot.reaping and boot_clock.now == 1002.0
    assert seam.killed == [] and seam.respawned == []
    extension = _rows(seam.supervisor, "worker_ready_window_extended")
    assert len(extension) == 1 and extension[0]["worker_ids"] == [0]
    assert extension[0]["ceiling_sec"] == 3.0
    assert _rows(seam.supervisor, "worker_sha_verify")[0]["ok"] is True


def test_progress_extends_once_and_never_moves_the_birth_relative_ceiling(pool, seam, boot_clock):
    slot = _booting_slot(pool, 0, 5001)
    row = {"type": "worker_starting", "worker_id": 0, "pid": 5001}
    append_jsonl(seam.events, row)
    boot_clock.on_tick = lambda: append_jsonl(seam.events, row)

    seam.run({0: slot}, seam.cursor, 1, 1000.0)

    assert boot_clock.now == 1003.0
    assert seam.killed == [5001] and seam.respawned == [(0, {"ready_attempt": 2})]
    assert len(_rows(seam.supervisor, "worker_ready_window_extended")) == 1
    timeout = _rows(seam.supervisor, "worker_ready_timeout")[0]
    assert timeout["window_sec"] == timeout["waited_sec"] == 3.0


@pytest.mark.parametrize("progress", ["absent", "before_cursor", "dead_child"])
def test_only_current_own_progress_from_a_live_child_extends(pool, seam, boot_clock, progress):
    slot = _booting_slot(pool, 0, 5001, alive=progress != "dead_child")
    cursor = seam.cursor
    if progress != "absent":
        append_jsonl(seam.events, {"type": "worker_starting", "worker_id": 0,
                                  "pid": 9999 if progress == "foreign_pid" else 5001})
    if progress == "before_cursor":
        cursor = pool.lifecycle.events_log_cursor()

    seam.run({0: slot}, cursor, 1, 1000.0)

    assert _rows(seam.supervisor, "worker_ready_window_extended") == []
    if progress == "dead_child":
        assert boot_clock.now == 1000.0 and not slot.reaping
        assert seam.killed == [] and seam.respawned == []
        assert _rows(seam.supervisor, "worker_ready_released")[0]["reason"] == "died_during_boot"
    else:
        assert boot_clock.now == 1001.0 and seam.killed == [5001]
        assert _rows(seam.supervisor, "worker_ready_timeout")[0]["window_sec"] == 1.0


def test_one_childs_progress_does_not_extend_a_silent_peer_in_the_same_wave(pool, seam, boot_clock):
    first, second = _booting_slot(pool, 0, 5001), _booting_slot(pool, 1, 5002)
    append_jsonl(seam.events, {"type": "worker_starting", "worker_id": 0, "pid": 5001})

    def ready_later():
        if boot_clock.now == 1002.0:
            append_jsonl(seam.events, _READY_ROW)

    boot_clock.on_tick = ready_later
    seam.run({0: first, 1: second}, seam.cursor, 1, 1000.0)

    assert not first.reaping and second.reaping
    assert seam.killed == [5002] and seam.respawned == [(1, {"ready_attempt": 2})]
    timeout = _rows(seam.supervisor, "worker_ready_timeout")[0]
    assert timeout["waited_sec"] == 1.0 and timeout["pid"] == 5002
    assert _rows(seam.supervisor, "worker_ready_window_extended")[0]["worker_ids"] == [0]


def test_a_late_watcher_cannot_grant_a_fresh_window_after_the_ceiling(pool, seam, boot_clock):
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_starting", "worker_id": 0, "pid": 5001})
    boot_clock.now = 1004.0

    seam.run({0: slot}, seam.cursor, 1, 1000.0)

    assert boot_clock.now == 1004.0 and seam.killed == [5001]
    assert _rows(seam.supervisor, "worker_ready_window_extended") == []
    assert _rows(seam.supervisor, "worker_ready_timeout")[0]["waited_sec"] == 4.0


@pytest.fixture
def sha_history(pool):
    """A real graph: root -> baseline -> descendant, plus root -> other branch."""
    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=pool.root, check=True, capture_output=True, text=True,
            timeout=10,
        ).stdout.strip()

    def commit(name):
        git("-c", "user.name=Worker SHA Test", "-c", "user.email=worker@example.test",
            "-c", "commit.gpgsign=false", "commit", "--allow-empty", "-m", name)
        return git("rev-parse", "HEAD")

    git("init", "-b", "main")
    root = commit("root")
    baseline = commit("baseline")
    descendant = commit("descendant")
    git("checkout", "-b", "other", root)
    other = commit("other")
    return {"root": root, "baseline": baseline, "descendant": descendant, "other": other,
            "missing": "f" * 40, "absent": ""}


@pytest.mark.parametrize("expected,observed,relation,warn", [
    ("baseline", "baseline", "equal", False),
    ("baseline", "descendant", "descendant", False),
    ("baseline", "other", "non_descendant", True),
    ("baseline", "missing", "unavailable", True),
    ("baseline", "absent", "unavailable", True),
    ("absent", "descendant", "not_applicable", False),
    ("absent", "absent", "not_applicable", False),
])
def test_checkout_relation_is_a_fact_not_a_worker_admission_gate(
    pool, seam, monkeypatch, sha_history, expected, observed, relation, warn,
):
    expected_sha, observed_sha = sha_history[expected], sha_history[observed]
    state = {"current_sha": expected_sha, "owner_chat_id": 7}
    monkeypatch.setattr(pool.workers, "load_state", lambda: dict(state))
    from supervisor import state as supervisor_state
    update_state = MagicMock()
    monkeypatch.setattr(supervisor_state, "update_state", update_state)
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 0, "pid": 5001,
                              "git_sha": observed_sha})
    real_run, queries = subprocess.run, []

    def observe_query(command, **kwargs):
        assert slot.reaping is False, "ready capacity opens before diagnostic I/O"
        assert command == (["git", "rev-parse", "--is-shallow-repository"] if queries else
                           ["git", "merge-base", "--is-ancestor", expected_sha, observed_sha])
        assert kwargs["cwd"] == pool.root
        assert kwargs["timeout"] == pool.lifecycle._WORKER_SHA_LOOKUP_TIMEOUT_SEC
        assert kwargs["env"]["GIT_NO_LAZY_FETCH"] == "1"
        queries.append(command)
        return real_run(command, **kwargs)

    monkeypatch.setattr(pool.lifecycle.subprocess, "run", observe_query)

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is False
    assert seam.killed == [] and seam.respawned == []
    row, = _rows(seam.supervisor, "worker_sha_verify")
    assert row["relation"] == relation
    assert row["expected_sha"] == expected_sha and row["observed_sha"] == observed_sha
    assert row["ok"] is ((bool(observed_sha) and expected_sha == observed_sha) if expected_sha else None)
    assert row["slot_opened"] is True
    assert len(queries) == (2 if relation == "non_descendant" else
                           int(bool(expected_sha and observed_sha and expected_sha != observed_sha)))
    assert bool(seam.sent) is warn
    if warn:
        assert len(seam.sent) == 1 and seam.sent[0][0] == 7
        assert expected_sha[:8] in seam.sent[0][1] and (observed_sha or "unknown")[:8] in seam.sent[0][1]
        assert ("not a descendant" if relation == "non_descendant" else "could not be compared") in seam.sent[0][1]
    assert bool(_rows(seam.supervisor, "worker_sha_verify_skipped")) is (not expected_sha)
    update_state.assert_not_called()


@pytest.mark.parametrize("boundary,relation", [("descendant", "unavailable"), ("root", "descendant")])
def test_shallow_history_keeps_proven_ancestry_but_cannot_prove_non_ancestry(pool, seam, monkeypatch, sha_history, boundary, relation):
    baseline, descendant = sha_history["baseline"], sha_history["descendant"]
    # A real Git shallow boundary hides descendant's parent traversal without
    # deleting baseline's object. The same graph above proves ancestry when full.
    (pool.root / ".git" / "shallow").write_text(sha_history[boundary] + "\n", encoding="utf-8")
    monkeypatch.setattr(pool.workers, "load_state", lambda: {"current_sha": baseline, "owner_chat_id": 7})
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "pid": 5001, "git_sha": descendant})

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is False and seam.killed == [] and seam.respawned == []
    row, = _rows(seam.supervisor, "worker_sha_verify")
    assert row["ok"] is False and row["relation"] == relation
    if relation == "unavailable":
        assert row["relation_error"] == "shallow_history"
        assert len(seam.sent) == 1 and "could not be compared" in seam.sent[0][1]
    else:
        assert seam.sent == []


@pytest.mark.parametrize("error", [OSError("git unavailable"), subprocess.TimeoutExpired("git", 2)])
def test_checkout_lookup_failure_is_unavailable_without_holding_ready_capacity(pool, seam, monkeypatch, error):
    monkeypatch.setattr(pool.workers, "load_state", lambda: {"current_sha": "a" * 40, "owner_chat_id": 7})
    slot = _booting_slot(pool, 0, 5001)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "pid": 5001, "git_sha": "b" * 40})
    query = MagicMock(side_effect=error)
    monkeypatch.setattr(pool.lifecycle.subprocess, "run", query)

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is False and seam.killed == [] and seam.respawned == []
    query.assert_called_once()
    row, = _rows(seam.supervisor, "worker_sha_verify")
    assert row["ok"] is False and row["relation"] == "unavailable"
    assert row["relation_error_type"] == type(error).__name__
    assert len(seam.sent) == 1 and "could not be compared" in seam.sent[0][1]
    assert _rows(seam.supervisor, "worker_ready_released") == []


def test_checkout_drift_notice_deduplicates_across_alternating_errors_and_rearms_on_recovery(
    pool, seam, monkeypatch, sha_history,
):
    """Repeated worker spawns with the same unresolved (relation, baseline, observed) must emit
    one Main notice even when Git errors alternate (missing object vs 2s timeout), log every
    verify row, include Details+step, re-arm after an equal/descendant spawn, and retry if a
    delivery fails — never writing state.json."""
    from ouroboros import server_process
    from supervisor import state as supervisor_state

    update_state = MagicMock()
    monkeypatch.setattr(supervisor_state, "update_state", update_state)
    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=pool.root, capture_output=True, text=True, check=True,
    ).stdout.strip()
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: head_sha)
    foreign_sha = "6fbb4afeb20ba33e9fd1ce81fc80dcc40b14a4bf"
    other_foreign = "7f605b8fc7cd1e0e1bed79ea96a01c959311f26c"
    state = {"current_sha": foreign_sha, "current_branch": "master", "owner_chat_id": 7}
    monkeypatch.setattr(pool.workers, "load_state", lambda: dict(state))
    long_reason = f"fatal: Not a valid commit name {foreign_sha} " + ("x" * 210) + " ACTIONABLE_TAIL_MARKER"

    # Three consecutive spawns with the same operands, alternating stderr vs TimeoutExpired:
    results = iter([
        subprocess.CompletedProcess(["git"], 128, "", long_reason),
        subprocess.TimeoutExpired(["git"], 2),
        subprocess.CompletedProcess(["git"], 128, "", long_reason),
    ])
    def fake_run(cmd, **kw):
        item = next(results)
        if isinstance(item, BaseException):
            raise item
        return item
    monkeypatch.setattr(pool.lifecycle.subprocess, "run", fake_run)

    for idx in range(3):
        pid = 6100 + idx
        slot = _booting_slot(pool, idx, pid)
        append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": idx,
                                  "pid": pid, "git_sha": head_sha})
        seam.run({idx: slot}, seam.cursor, 1)

    assert len(_rows(seam.supervisor, "worker_sha_verify")) == 3
    assert len(seam.sent) == 1, "alternating errors for the same operands must emit once"
    _chat, rendered = seam.sent[0]
    assert "matches the server" in rendered and "continues working" in rendered
    assert "Restart Ouroboros to recover." in rendered
    assert foreign_sha in rendered and head_sha in rendered
    assert "ACTIONABLE_TAIL_MARKER" in rendered, "Git reason past 200 chars must not be truncated"

    # A -> B -> A without healthy spawn in between emits B once and does NOT re-emit A (AST-03):
    monkeypatch.setattr(
        pool.lifecycle.subprocess, "run",
        lambda *_a, **_k: subprocess.CompletedProcess(["git"], 128, "", "fatal: missing object"),
    )
    for idx, sha_val in ((10, other_foreign), (11, foreign_sha)):
        state["current_sha"] = sha_val
        slot = _booting_slot(pool, idx, 6150 + idx)
        append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": idx,
                                  "pid": 6150 + idx, "git_sha": head_sha})
        seam.run({idx: slot}, seam.cursor, 1)
    assert len(seam.sent) == 2

    # Checkout moved after server boot (server_source_baseline != observed_sha) must NOT claim server match (AST-02):
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: "1" * 40)
    state["current_sha"] = "2" * 40
    slot_moved = _booting_slot(pool, 12, 6170)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 12,
                              "pid": 6170, "git_sha": head_sha})
    seam.run({12: slot_moved}, seam.cursor, 1)
    assert len(seam.sent) == 3
    assert "matches the server" not in seam.sent[2][1]
    assert ("1" * 40) in seam.sent[2][1]

    # An equal spawn clears the active episodes so a later recurrence notifies once again:
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: head_sha)
    state["current_sha"] = head_sha
    slot_ok = _booting_slot(pool, 3, 6200)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 3,
                              "pid": 6200, "git_sha": head_sha})
    seam.run({3: slot_ok}, seam.cursor, 1)
    assert len(seam.sent) == 3

    # Next drift: first send fails (returns False), releasing claim; second succeeds with SAME delivery_id + top-level ts + require_write=True:
    state["current_sha"] = foreign_sha
    orig_send = pool.workers.send_with_budget
    attempts = []
    def flaky_send(*a, **k):
        meta = k.get("progress_meta") or {}
        assert "ts" not in meta, "fixed ts must be top-level kwarg, never inside progress_meta"
        attempts.append((k.get("require_write"), meta.get("delivery_id"), k.get("ts"), meta.get("notice", {}).get("details")))
        if len(attempts) == 1:
            return False
        return orig_send(*a, **k)
    monkeypatch.setattr(pool.workers, "send_with_budget", flaky_send)
    for idx in (4, 5):
        slot = _booting_slot(pool, idx, 6300 + idx)
        append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": idx,
                                  "pid": 6300 + idx, "git_sha": head_sha})
        seam.run({idx: slot}, seam.cursor, 1)
    assert len(seam.sent) == 4
    assert len(attempts) == 2 and attempts[0][0] is True and attempts[1][0] is True
    assert attempts[0][1] and attempts[0][1] == attempts[1][1]
    assert attempts[0][2] and attempts[0][2] == attempts[1][2]
    assert attempts[0][3] == attempts[1][3]
    update_state.assert_not_called()


def test_checkout_drift_post_append_transport_retry_is_idempotent_through_real_message_bus(
    pool, seam, monkeypatch, sha_history,
):
    """W2-01 / AST-04 & W2-03: if durable append succeeds and bridge transport fails afterward,
    a retry with a different Git error still produces exactly ONE row in dialog.sqlite; and a
    stale failed send from an earlier generation never releases a newer generation's claim."""
    from ouroboros import dialogue_store as ds, server_process
    from supervisor import message_bus

    head_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=pool.root, capture_output=True, text=True, check=True,
    ).stdout.strip()
    foreign_sha = "6fbb4afeb20ba33e9fd1ce81fc80dcc40b14a4bf"
    monkeypatch.setattr(server_process, "server_source_baseline", lambda: head_sha)
    monkeypatch.setattr(pool.workers, "load_state", lambda: {"current_sha": foreign_sha, "current_branch": "master", "owner_chat_id": 1})
    monkeypatch.setattr(message_bus, "DATA_DIR", pool.root)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)

    calls = {"n": 0}
    class _FlakyBridge:
        def chat_transport(self, _cid):
            return None
        def send_message(self, *_a, **_k):
            calls["n"] += 1
            if calls["n"] == 1:
                return False, "simulated_transport_failure"
            return True, ""

    monkeypatch.setattr(message_bus, "get_bridge", lambda: _FlakyBridge())
    monkeypatch.setattr(pool.workers, "send_with_budget", message_bus.send_with_budget)

    errors = iter([
        subprocess.CompletedProcess(["git"], 128, "", "fatal: Not a valid commit name " + foreign_sha),
        subprocess.TimeoutExpired(["git"], 2),
    ])
    def fake_run(*_a, **_k):
        val = next(errors)
        if isinstance(val, BaseException):
            raise val
        return val
    monkeypatch.setattr(pool.lifecycle.subprocess, "run", fake_run)

    for idx in (0, 1):
        slot = _booting_slot(pool, idx, 7100 + idx)
        append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": idx,
                                  "pid": 7100 + idx, "git_sha": head_sha})
        seam.run({idx: slot}, seam.cursor, 1)

    stored = list(ds.iter_rows(pool.root, "chat"))
    assert calls["n"] == 2
    assert len(stored) == 1, f"expected 1 idempotent durable row after post-append retry, got {len(stored)}"

    # W2-03: exercise the real production failure branch when recovery + newer send race an old failed send:
    race_sent = []
    race_state = {"current_sha": foreign_sha, "current_branch": "master", "owner_chat_id": 1}
    monkeypatch.setattr(pool.workers, "load_state", lambda: dict(race_state))
    monkeypatch.setattr(
        pool.lifecycle.subprocess, "run",
        lambda *_a, **_k: subprocess.CompletedProcess(["git"], 128, "", "fatal: missing"),
    )
    # Clear episode via equal spawn first:
    race_state["current_sha"] = head_sha
    slot_eq = _booting_slot(pool, 2, 7200)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 2, "pid": 7200, "git_sha": head_sha})
    seam.run({2: slot_eq}, seam.cursor, 1)

    race_state["current_sha"] = foreign_sha
    nested_ran = {"done": False}
    def racing_send(chat_id, text, **kw):
        did = (kw.get("progress_meta") or {}).get("delivery_id")
        if not nested_ran["done"]:
            nested_ran["done"] = True
            # While old send is in flight, a healthy spawn clears state and a newer drift succeeds:
            race_state["current_sha"] = head_sha
            s_ok = _booting_slot(pool, 3, 7201)
            append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 3, "pid": 7201, "git_sha": head_sha})
            seam.run({3: s_ok}, seam.cursor, 1)
            race_state["current_sha"] = foreign_sha
            s_new = _booting_slot(pool, 4, 7202)
            append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 4, "pid": 7202, "git_sha": head_sha})
            seam.run({4: s_new}, seam.cursor, 1)
            return False  # old send now fails; must NOT discard newer claim!
        race_sent.append(did)
        return True

    monkeypatch.setattr(pool.workers, "send_with_budget", racing_send)
    s_old = _booting_slot(pool, 5, 7203)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 5, "pid": 7203, "git_sha": head_sha})
    seam.run({5: s_old}, seam.cursor, 1)
    # Subsequent spawn of the same episode must stay suppressed because newer claim survived:
    s_after = _booting_slot(pool, 6, 7204)
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 6, "pid": 7204, "git_sha": head_sha})
    seam.run({6: s_after}, seam.cursor, 1)
    assert len(race_sent) == 1


def test_no_worker_ready_inside_the_window_tears_down_replaces_and_types_the_row(pool, seam):
    slot = _booting_slot(pool, 2, 5002)

    started = time.time()
    seam.run({2: slot}, seam.cursor, 1)

    assert time.time() - started >= 0.3
    assert seam.killed == [5002], "the process tree is torn down the way the pool already does"
    assert slot.proc.joined is True
    assert seam.respawned == [(2, {"ready_attempt": 2})], "replaced through the same respawn path"
    assert slot.reaping is True, "the torn-down slot stays owned until respawn swaps it"
    rows = _rows(seam.supervisor, "worker_ready_timeout")
    assert len(rows) == 1
    row = rows[0]
    assert row["worker_id"] == 2 and row["pid"] == 5002 and row["reason"] == "no_worker_ready"
    assert row["attempt"] == 1 and row["action"] == "respawn" and row["window_sec"] == 0.3
    assert row["waited_sec"] >= 0.3 and row["max_attempts"] >= 2
    assert _rows(seam.supervisor, "worker_sha_verify") == []


def test_the_window_and_the_reported_wait_count_from_the_spawn_instant(pool, seam, monkeypatch):
    slot = _booting_slot(pool, 4, 5040)

    # Observe the readiness wait itself; journal writes and CI scheduling can
    # take longer than a polling interval without opening a fresh wait window.
    started = 100_000.0
    clock = SimpleNamespace(time=lambda: started, sleep=MagicMock(side_effect=AssertionError("unexpected readiness wait")))
    monkeypatch.setattr(pool.lifecycle, "time", clock)
    seam.run({4: slot}, seam.cursor, 1, started - 10.0)

    clock.sleep.assert_not_called()
    row = _rows(seam.supervisor, "worker_ready_timeout")[0]
    assert row["waited_sec"] >= 10.0 and seam.killed == [5040]


@pytest.mark.parametrize("lane", ["project", "conversation"])
def test_the_replacement_loop_is_bounded_then_parked_and_reported(pool, seam, monkeypatch, lane):
    disabled = []
    monkeypatch.setattr(pool.workers, "disable_exhausted_worker_pool", lambda: disabled.append(True))
    monkeypatch.setattr(pool.lifecycle, "WORKER_READY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(pool.workers, "load_state", lambda: {"current_sha": "abc123", "owner_chat_id": 7})
    first = _booting_slot(pool, 1, 5011)
    seam.run({1: first}, seam.cursor, 1)
    assert seam.respawned == [(1, {"ready_attempt": 2})]

    last = _booting_slot(pool, 1, 5012)
    seam.run({1: last}, seam.cursor, 2)

    assert seam.respawned == [(1, {"ready_attempt": 2})], "no respawn at the bound"
    assert seam.killed == [5011, 5012]
    assert last.reaping is True, "the failed project slot stays parked"
    assert last.readiness_exhausted and disabled == [True]
    rows = _rows(seam.supervisor, "worker_ready_timeout")
    assert [row["action"] for row in rows] == ["respawn", "parked"]
    assert rows[1]["attempt"] == 2 and rows[1]["max_attempts"] == 2
    assert seam.sent and seam.sent[0][0] == 7 and "slot 1" in seam.sent[0][1] and "set aside" in seam.sent[0][1]
    for wid in (2, 3):
        if wid == 3:
            fresh = _booting_slot(pool, 0, 5000)
            fresh.lane = "conversation" if lane == "project" else "project"
            assert pool.lifecycle._open_ready_slot(0, fresh, {"pid": 5000}, "", 0, time.time(), 1)
        failed = _booting_slot(pool, wid, 5012 + wid)
        failed.lane = lane
        pool.lifecycle._replace_unready_slot(wid, failed, 7, time.time(), 2)
        assert failed.readiness_exhausted and failed.reaping and not failed.booting
        assert len(seam.sent) == (wid - 1 if lane == "project" else 2)
    assert "Restart Ouroboros" in seam.sent[0][1]
    if lane == "project":
        assert "slot 3" in seam.sent[-1][1] and "Restart Ouroboros" in seam.sent[-1][1]
    else:
        assert "slot 2" in seam.sent[-1][1] and "keeps trying" in seam.sent[-1][1]
        assert "Restart Ouroboros" not in seam.sent[-1][1]
    assert [row["action"] for row in _rows(seam.supervisor, "worker_ready_timeout")] == ["respawn"] + ["parked"] * 3
    assert disabled == [True] * (3 if lane == "project" else 1)


def test_custody_failure_spends_the_same_readiness_attempt_without_a_second_stop(pool, seam, monkeypatch):
    from supervisor.worker_process import WORKER_CUSTODY_FAILED

    monkeypatch.setattr(pool.lifecycle, "WORKER_READY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(pool.workers, "disable_exhausted_worker_pool", lambda: None)
    for attempt in (1, 2):
        slot = _booting_slot(pool, 1, 5010 + attempt, alive=False, exitcode=WORKER_CUSTODY_FAILED)
        seam.run({1: slot}, seam.cursor, attempt)
    assert seam.killed == [] and seam.respawned == [(1, {"ready_attempt": 2})]
    assert slot.readiness_exhausted and slot.reaping and not slot.booting
    assert not _rows(seam.supervisor, "worker_ready_released")


def test_a_child_that_died_during_boot_is_released_to_the_crash_detector(pool, seam):
    slot = _booting_slot(pool, 0, 5003, alive=False, exitcode=1)

    seam.run({0: slot}, seam.cursor, 1)

    assert slot.reaping is False, "released: the crash detector owns process death"
    assert seam.killed == [] and seam.respawned == []
    rows = _rows(seam.supervisor, "worker_ready_released")
    assert len(rows) == 1 and rows[0]["reason"] == "died_during_boot"
    assert rows[0]["worker_id"] == 0 and rows[0]["pid"] == 5003 and rows[0]["exitcode"] == 1


def test_a_slot_the_pool_already_replaced_is_left_alone(pool, seam):
    stale = pool.workers.Worker(wid=0, proc=_FakeProc(5004), in_q=MagicMock(), busy_task_id=None, reaping=True, process_birth="test-birth")
    _booting_slot(pool, 0, 5005)  # the pool restarted under the seam: slot 0 is a different object now

    seam.run({0: stale}, seam.cursor, 1)

    assert seam.killed == [] and seam.respawned == []
    assert _rows(seam.supervisor, "worker_ready_timeout") == []


def test_a_generation_change_during_the_watcher_s_native_teardown_never_lets_its_respawn_evict_the_fresh_slot(
        pool, monkeypatch):
    """rc.15 review MAJOR 2: ``_replace_unready_slot`` checked the slot's identity,
    dropped the queue lock, tore the child down and only then called
    ``respawn_worker(wid)``. A pool generation change in that gap
    (``kill_workers`` -> ``spawn_workers``: the supervisor's in-process restart)
    installed a FRESH live slot at ``wid``; the stale watcher's respawn then
    found that slot, swapped it out and closed its queue without ever
    terminating its process — a worker gone from WORKERS, its live child an
    orphan (the parent-sentinel lifeline does not fire: the server is alive).

    The respawn runs under the ONE lifecycle lock every generation change takes
    (lifecycle -> queue order kept; the RLock lets the nested respawn re-enter),
    after re-validating the slot's identity. The native teardown itself holds no
    lifecycle lock (owner 14 Oct 21:09 #4: the lock guards membership, never a
    kill or join), so the change may run while the watcher kills, and the
    watcher then finds the fresh slot and leaves it alone: the real
    ``respawn_worker`` on a fake context, the watcher held inside its teardown
    while the generation change runs through the same serializer."""
    import threading

    lifecycle, workers = pool.lifecycle, pool.workers
    stale = _booting_slot(pool, 2, 5020)
    fresh = workers.Worker(wid=2, proc=_FakeProc(5021), in_q=MagicMock(), busy_task_id=None, reaping=True, process_birth="test-birth")
    fake_ctx = MagicMock()
    fake_ctx.Queue.return_value = MagicMock()
    fake_ctx.Process.side_effect = lambda *_a, **_k: _FakeProc(5022)
    monkeypatch.setattr(workers, "_get_ctx", lambda: fake_ctx)
    monkeypatch.setattr(workers, "get_event_q", lambda: object())
    monkeypatch.setattr(workers, "_verify_worker_sha_after_spawn", lambda *_a, **_k: None)
    killed, in_teardown, release = [], threading.Event(), threading.Event()

    def _kill(pid, **_kwargs):
        killed.append(pid)
        in_teardown.set()
        assert release.wait(10), "the test never released the watcher"
        stale.proc._alive = False  # the stop lands: the watcher reaches its replace step

    double_tree_kill(monkeypatch, _kill)
    watcher = threading.Thread(
        target=lifecycle._replace_unready_slot, args=(2, stale, 0, time.time(), 1), daemon=True,
    )
    watcher.start()
    assert in_teardown.wait(5), "the watcher never reached its teardown"

    generation_done = threading.Event()

    @lifecycle._serialized_worker_lifecycle
    def _new_generation():
        with lifecycle._queue_lock:
            workers.WORKERS.clear()
            workers.WORKERS[2] = fresh
        generation_done.set()

    changer = threading.Thread(target=_new_generation, daemon=True)
    changer.start()
    interleaved = generation_done.wait(0.5)
    release.set()
    watcher.join(10)
    changer.join(10)
    assert not watcher.is_alive() and generation_done.is_set()

    assert workers.WORKERS[2] is fresh, "the fresh generation's live slot was evicted by the stale watcher"
    fresh.in_q.close.assert_not_called()
    assert killed == [5020], "only the stale child is torn down; the fresh one is never touched"
    assert interleaved, "the generation change waited behind the watcher's native kill"
    fake_ctx.Process.assert_not_called()  # the stale watcher re-validated and started nothing


def test_the_first_event_reader_keeps_its_contract_over_the_list_reader(pool, seam):
    lifecycle = pool.lifecycle
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "pid": 1})
    append_jsonl(seam.events, {"type": "worker_boot", "pid": 2})
    append_jsonl(seam.events, {"type": "worker_ready", "process_birth": "test-birth", "pid": 3})
    assert [row["pid"] for row in lifecycle._worker_events_since(seam.cursor, "worker_ready")] == [1, 3]
    assert lifecycle._first_worker_event_since(seam.cursor, "worker_ready")["pid"] == 1
    assert lifecycle._first_worker_event_since(seam.cursor)["pid"] == 2
    assert lifecycle._first_worker_event_since(seam.cursor, "absent") is None


# ---------------------------------------------------------------------------
# (c) a missing log is an empty read; a rotation gap loses no row; the watcher never wedges
# ---------------------------------------------------------------------------

_READY_ROW = {"type": "worker_ready", "process_birth": "test-birth", "worker_id": 0, "pid": 5001, "git_sha": "abc123"}


def _counting_reader(lifecycle, monkeypatch, before_poll):
    """Wrap the real reader: ``before_poll(n, real)`` runs ahead of poll ``n`` (1-based)."""
    real = lifecycle._worker_events_since
    polls = []

    def reader(cursor, event_type):
        polls.append(cursor)
        before_poll(len(polls), lambda: real(cursor, event_type))
        return real(cursor, event_type)

    monkeypatch.setattr(lifecycle, "_worker_events_since", reader)
    return polls


@pytest.mark.parametrize("seam", ["missing"], indirect=True)
def test_a_missing_events_log_at_spawn_is_an_empty_read_until_the_child_writes_its_row(pool, seam, monkeypatch):
    lifecycle = pool.lifecycle
    assert not seam.events.exists() and seam.cursor == (0, 0, 0), "missing log = a zeroed cursor"
    assert lifecycle._worker_events_since(seam.cursor, "worker_ready") == [], "an empty read, never None"
    monkeypatch.setattr(lifecycle, "WORKER_READY_WINDOW_SEC", 5.0)
    slot = _booting_slot(pool, 0, 5001)

    def before_poll(n, _read):
        if n == 3:  # the child creates the log with its row after two empty polls
            append_jsonl(seam.events, _READY_ROW)

    polls = _counting_reader(lifecycle, monkeypatch, before_poll)
    seam.run({0: slot}, seam.cursor, 1)

    assert len(polls) == 3 and slot.reaping is False, "the watcher kept polling and opened the slot"
    assert seam.killed == [] and seam.respawned == []
    assert _rows(seam.supervisor, "worker_ready_timeout") == []
    assert _rows(seam.supervisor, "worker_ready_released") == []
    verify = _rows(seam.supervisor, "worker_sha_verify")
    assert len(verify) == 1 and verify[0]["slot_opened"] is True and verify[0]["ok"] is True


@pytest.mark.parametrize("row_lands", ["in_the_rotated_segment", "in_the_new_live_file"])
def test_a_rotation_gap_during_polling_is_an_empty_read_and_the_row_is_found_on_either_side(
    pool, seam, monkeypatch, row_lands,
):
    """``rotate_jsonl_log_if_needed`` renames the live file, then touches a fresh one; a poll
    between the two sees no live file. The child's row is durable on one side of the rename."""
    lifecycle = pool.lifecycle
    monkeypatch.setattr(lifecycle, "WORKER_READY_WINDOW_SEC", 5.0)
    slot = _booting_slot(pool, 0, 5001)
    archive = pool.root / "archive" / "events_20260905T000000.jsonl"
    archive.parent.mkdir()
    gap_reads = []

    def before_poll(n, read):
        if n != 2:
            return
        if row_lands == "in_the_rotated_segment":
            append_jsonl(seam.events, _READY_ROW)  # appended under the lock, just before the rename
        os.replace(seam.events, archive)  # the rotator's rename ...
        gap_reads.append(read())  # ... and a poll landing before its touch
        seam.events.touch()
        if row_lands == "in_the_new_live_file":
            append_jsonl(seam.events, _READY_ROW)  # appended just after the touch

    polls = _counting_reader(lifecycle, monkeypatch, before_poll)
    seam.run({0: slot}, seam.cursor, 1)

    assert gap_reads == [[]], "the gap is an empty read, not None and not an error"
    assert len(polls) == 2 and slot.reaping is False, "the row was found on the next read"
    assert seam.killed == [] and seam.respawned == []
    assert _rows(seam.supervisor, "worker_ready_timeout") == []
    assert _rows(seam.supervisor, "worker_sha_verify")[0]["worker_pid"] == 5001
    assert _rows(archive, "noise") and lifecycle._first_worker_event_since(seam.cursor, "noise") is None, \
        "the pre-cursor noise row is in the rotated segment and stays excluded: the offset is honoured there"


@pytest.mark.parametrize("rotations", [0, 1, 2])
def test_the_reader_walks_every_segment_between_the_cursor_and_the_live_file(pool, rotations):
    """#6866: a cursor taken at the live log's EOF must see EVERY ``worker_ready`` appended after
    it, across any number of rotations. The reader located the cursor's segment by identity and
    joined its tail straight to the live file, skipping the archive segments in between — so after
    two rotations a ready row that landed in the middle segment was lost and the worker timed out.

    One noise row sits before the cursor (the offset must exclude it); row 11 is appended after the
    cursor into the cursor's own file. Each rotation renames the live file into its own segment and
    appends the next ready row to the fresh live file, so with ``rotations`` rotations the rows
    11..(11+rotations) are spread across the cursor's segment, ``rotations`` middle segments and the
    live file. All of them must come back, in log order, from the ORIGINAL cursor."""
    lifecycle = pool.lifecycle
    events = pool.root / "logs" / "events.jsonl"
    archive = pool.root / "archive"
    archive.mkdir()

    append_jsonl(events, {"type": "noise"})
    append_jsonl(events, {"type": "worker_ready", "pid": 10})
    cursor = lifecycle.events_log_cursor()  # taken at the EOF after row 10

    append_jsonl(events, {"type": "worker_ready", "pid": 11})  # after the cursor, in the cursor's file
    expected = [11]
    for n in range(rotations):
        segment = archive / f"events_20260905T00000{n}.jsonl"
        os.replace(events, segment)  # the rotator's rename: the live file becomes a segment
        pid = 12 + n
        append_jsonl(events, {"type": "worker_ready", "pid": pid})  # the next row lands in the new live file
        expected.append(pid)

    pids = [row["pid"] for row in lifecycle._worker_events_since(cursor, "worker_ready")]
    assert pids == expected, (
        f"with {rotations} rotation(s) the reader skipped a middle segment: got {pids}, want {expected}"
    )


@pytest.mark.parametrize("failing", ["_worker_events_since", "load_state"])
def test_a_watcher_failure_uses_bounded_recovery_without_opening_unready_slots(
    pool, seam, monkeypatch, caplog, failing,
):
    lifecycle = pool.lifecycle

    def boom(*_args, **_kwargs):
        raise RuntimeError("events log unreadable")

    if failing == "load_state":
        monkeypatch.setattr(pool.workers, "load_state", boom)
    else:
        monkeypatch.setattr(lifecycle, failing, boom)
    first, second = _booting_slot(pool, 0, 5001), _booting_slot(pool, 1, 5002)

    with caplog.at_level(logging.ERROR, logger="supervisor.worker_pool_lifecycle"):
        seam.run({0: first, 1: second}, seam.cursor, 1)  # the seam itself never raises

    assert first.reaping and second.reaping
    assert first.ready_identity is None and second.ready_identity is None
    rows = _rows(seam.supervisor, "worker_ready_watcher_error")
    assert [r["worker_id"] for r in rows] == [0, 1]
    assert seam.respawned == [(0, {"ready_attempt": 2}), (1, {"ready_attempt": 2})]
    assert any(rec.levelno == logging.ERROR and rec.exc_info for rec in caplog.records)


class _ReaperStop(BaseException):
    """Ends one bounded drain of the real reaper loop (it catches Exception only)."""


def _drain_real_reaper(monkeypatch, jobs):
    """Run the real ``reaper_loop`` dispatch and deferral over exactly these jobs."""
    from supervisor import task_reaper

    pending = list(jobs)

    def get():
        if not pending:
            raise _ReaperStop()
        return pending.pop(0)

    monkeypatch.setattr(task_reaper, "reap_queue", SimpleNamespace(get=get, task_done=lambda: None))
    with pytest.raises(_ReaperStop):
        task_reaper.reaper_loop()


def _queued(pool_queue):
    jobs = []
    while not pool_queue.empty():
        jobs.append(pool_queue.get_nowait())
    return jobs


@pytest.mark.parametrize("cause", ["child_survives_kill", "kill_raises", "watcher_error"])
def test_unconfirmed_teardown_keeps_the_attempt_until_the_reaper_observes_death(pool, seam, monkeypatch, cause):
    """Reviewer counterexample: attempt 1 was marked exhausted, and its later death was never seen."""
    from supervisor import queue, task_reaper

    lifecycle, workers = pool.lifecycle, pool.workers
    monkeypatch.setattr(lifecycle, "WORKER_READY_MAX_ATTEMPTS", 3)
    monkeypatch.setattr(workers, "RUNNING", {})  # health and its retry read only this pool
    kills = []

    def kill(pid, **_kwargs):
        kills.append(pid)
        if cause != "child_survives_kill":
            raise RuntimeError("process tree unreadable")

    double_tree_kill(monkeypatch, kill)
    if cause == "watcher_error":
        monkeypatch.setattr(lifecycle, "_worker_events_since", lambda *_a: (_ for _ in ()).throw(OSError("log")))
    slot = _booting_slot(pool, 0, 5001)

    seam.run({0: slot}, seam.cursor, 1)

    assert workers.WORKERS[0] is slot and slot.active_capacity, "the unknown stop stays charged"
    assert slot.reaping and not slot.booting and not slot.readiness_exhausted
    assert not lifecycle.worker_ready(slot) and seam.respawned == []
    job, = _queued(queue._reap_queue)
    assert (job["kind"], job["worker"], job["attempt"]) == ("unready_worker_teardown", slot, 1)
    assert [row["attempt"] for row in _rows(seam.supervisor, "worker_ready_timeout")] == [1]
    # Alive: the real reaper retains the job for the next health tick, and health sees no crash.
    _drain_real_reaper(monkeypatch, [job])
    assert task_reaper._deferred_reap_jobs == [job] and seam.respawned == []
    assert workers._ensure_workers_healthy_locked(queue) == ([], False) and queue._reap_queue.empty()
    slot.proc._alive = False  # the stop lands later
    assert workers._ensure_workers_healthy_locked(queue) == ([], False) and queue._reap_queue.empty()
    assert _rows(seam.supervisor, "worker_dead_detected") == [], "an intended teardown is never a crash"
    task_reaper.retry_terminal_file_recoveries()  # the ordinary health tick re-submits it
    _drain_real_reaper(monkeypatch, _queued(queue._reap_queue))
    assert seam.respawned == [(0, {"ready_attempt": 2})], "the same count continues, never reset to 1"
    assert task_reaper._deferred_reap_jobs == [] and not slot.readiness_exhausted
    assert kills == [5001, 5001], "the watcher and one live reaper pass kill; an observed death is not re-killed"


def test_unconfirmed_final_attempt_parks_only_once_its_death_is_observed(pool, seam, monkeypatch):
    from supervisor import queue
    from supervisor.task_reaper import TerminalFileRecoveryPending

    lifecycle, workers = pool.lifecycle, pool.workers
    disabled = []
    monkeypatch.setattr(workers, "disable_exhausted_worker_pool", lambda: disabled.append(True))
    monkeypatch.setattr(lifecycle, "WORKER_READY_MAX_ATTEMPTS", 2)
    monkeypatch.setattr(workers, "load_state", lambda: {"current_sha": "abc123", "owner_chat_id": 7})
    double_tree_kill(monkeypatch, lambda pid, **_k: seam.killed.append(pid))
    slot = _booting_slot(pool, 1, 5012)

    seam.run({1: slot}, seam.cursor, 2)

    job, = _queued(queue._reap_queue)
    assert job["attempt"] == 2 and not slot.readiness_exhausted and not seam.sent and not disabled
    with pytest.raises(TerminalFileRecoveryPending):
        lifecycle.finish_unready_teardown(job)
    assert seam.killed == [5012, 5012]
    slot.proc._alive = False
    lifecycle.finish_unready_teardown(job)
    assert slot.readiness_exhausted and slot.reaping and workers.WORKERS[1] is slot
    assert seam.respawned == [] and disabled == [True]
    assert seam.sent and seam.sent[0][0] == 7 and "slot 1" in seam.sent[0][1] and "set aside" in seam.sent[0][1]
    assert [row["action"] for row in _rows(seam.supervisor, "worker_ready_timeout")] == ["parked"]


def test_a_watcher_failure_recovers_only_current_slots_still_booting(pool, seam, monkeypatch):
    lifecycle = pool.lifecycle
    opened, booting = _booting_slot(pool, 0, 5001), _booting_slot(pool, 1, 5002)
    replaced = pool.workers.Worker(wid=2, proc=_FakeProc(5003), in_q=MagicMock(), busy_task_id=None, reaping=True, process_birth="test-birth")
    _booting_slot(pool, 2, 5004)  # the pool replaced slot 2 under the watcher
    append_jsonl(seam.events, _READY_ROW)

    def before_poll(n, _read):
        if n == 2:
            raise OSError("poll failed")

    _counting_reader(lifecycle, monkeypatch, before_poll)
    seam.run({0: opened, 1: booting, 2: replaced}, seam.cursor, 1)

    assert opened.reaping is False and booting.reaping is True
    assert replaced.reaping is True and pool.workers.WORKERS[2].reaping is True, "a slot no longer ours is left alone"
    assert [r["worker_id"] for r in _rows(seam.supervisor, "worker_sha_verify")] == [0]
    assert seam.respawned == [(1, {"ready_attempt": 2})]
    assert seam.killed == [5002]


# ---------------------------------------------------------------------------
# (e) the assignment path: a booting slot is skipped, a ready one is unchanged
# ---------------------------------------------------------------------------

def test_assignment_skips_a_booting_slot_and_dispatches_to_an_open_one_unchanged(tmp_path, monkeypatch):
    from supervisor import queue, state, workers

    state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    queue.init(tmp_path)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    queue.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 0})
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_kwargs: 10.0)

    sent = {0: [], 1: []}
    booting = SimpleNamespace(wid=0, busy_task_id=None, reaping=True, in_q=SimpleNamespace(put=lambda t: sent[0].append(dict(t))))
    ready = SimpleNamespace(wid=1, busy_task_id=None, reaping=False, in_q=SimpleNamespace(put=lambda t: sent[1].append(dict(t))))
    from tests.worker_pool_support import affirm_ready
    affirm_ready(booting)
    affirm_ready(ready)
    workers.WORKERS[0] = booting
    workers.WORKERS[1] = ready
    workers.PENDING.append({"id": "first", "type": "task", "chat_id": 0, "priority": 1})

    workers.assign_tasks()

    assert [t["id"] for t in sent[1]] == ["first"] and sent[0] == []
    assert workers.RUNNING["first"]["worker_id"] == 1 and ready.busy_task_id == "first"
    assert booting.busy_task_id is None

    # The seam opened the slot: it is dispatched to like any other.
    booting.reaping = False
    workers.PENDING.append({"id": "second", "type": "task", "chat_id": 0, "priority": 1})
    workers.assign_tasks()
    assert [t["id"] for t in sent[0]] == ["second"]
    assert workers.RUNNING["second"]["worker_id"] == 0
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()


def test_assignment_mirrors_the_running_status_for_a_root_not_only_a_subagent(tmp_path, monkeypatch):
    """Both orphan healers key on the STORED status, so a root that exists only in
    memory and the snapshot is a ghost. The root twin of the subagent mirror pinned
    in tests/test_task_status_flow.py: same status, its OWN sentence, and none of
    the delegation-only keys — a None there would erase what admission recorded."""
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from supervisor import queue, state, workers

    state.init(tmp_path)
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    queue.init(tmp_path)
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(queue, "DRIVE_ROOT", tmp_path)
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()
    queue.BUDGET_ROOT_FENCES.clear()
    queue.init_queue_refs(workers.PENDING, workers.RUNNING, workers.QUEUE_SEQ_COUNTER_REF)
    monkeypatch.setattr(workers, "load_state", lambda: {"owner_chat_id": 0})
    monkeypatch.setattr(state, "budget_remaining", lambda _st, **_kwargs: 10.0)

    write_task_result(tmp_path, "root-1", "scheduled", description="Draft the release note",
                      chat_id=4, expected_output="one paragraph")
    workers.WORKERS[0] = SimpleNamespace(wid=0, busy_task_id=None, reaping=False,
                                         in_q=SimpleNamespace(put=lambda _t: None))
    from tests.worker_pool_support import affirm_ready
    affirm_ready(workers.WORKERS[0])
    workers.PENDING.append({
        "id": "root-1", "type": "task", "chat_id": 4, "priority": 1,
        "delegation_role": "root", "root_task_id": "root-1", "drive_root": str(tmp_path),
        "description": "Draft the release note", "objective": "Draft the release note",
    })

    workers.assign_tasks()

    stored = load_task_result(tmp_path, "root-1")
    assert stored["status"] == STATUS_RUNNING
    assert stored["result"] == "Assigned to a worker."
    assert stored["chat_id"] == 4 and stored["root_task_id"] == "root-1"
    assert "child_drive_root" not in stored and "parent_task_id" not in stored
    # Merge, not overwrite: what admission recorded and this mirror does not carry
    # must survive it.
    assert stored["expected_output"] == "one paragraph"
    workers.PENDING[:] = []
    workers.RUNNING.clear()
    workers.WORKERS.clear()

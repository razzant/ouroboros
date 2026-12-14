"""A gated Windows worker's starts through its server (#5361), over doubles on any host: what each request and answer
means on the worker's side, the server's checks of the exact asking process and assignment, a kept start's receipt
discharged only on proof, the Update's fence, the owned engine's and a remote tunnel's server-side start, and the stop
paths that end a held launch by its own Job. Every native boundary is a fake; ``native_guard`` refuses any real one."""

from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import threading
import time
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import owner_pause, tool_custody, worker_starts
from ouroboros import platform_process_target as jobs
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from supervisor import workers
from tests.test_launcher_handoff_stop import native_guard as native_guard
from tests.test_place_retry_attention import focus as focus, refused as refused

_MARKER = "OURO_LAUNCH_SCOPE_" + "a" * 32
_LAUNCH = "launch-" + "a" * 32
_LOG = SimpleNamespace(fileno=lambda: 5)


@pytest.fixture(autouse=True)
def _own_state(monkeypatch):
    """Each test starts outside any gated worker and any Panic, with no held launch, assignment or kept start in
    flight (another test's in-process Panic latches ``_PANIC``)."""
    monkeypatch.setattr(jobs, "_ENTERED", [])
    monkeypatch.setattr(jobs, "_LAUNCHES", {})
    monkeypatch.setattr(jobs, "_PANIC", [])
    monkeypatch.setattr(worker_starts, "_ASSIGNMENT", ["", ""])
    monkeypatch.setattr(worker_starts, "_EVENT_IDENTITY", "")
    monkeypatch.setattr(worker_starts, "_COUNT", [0])
    monkeypatch.delenv(worker_starts.ATTACH_ONLY_ENV, raising=False)


# --- the worker's side ---------------------------------------------------------------------------------------------

class _Pipe:
    """A worker's end of its start pipe: each answer is a reply, a function of the request it answers, or an error."""

    def __init__(self, *answers, send_error=None):
        self.answers, self.send_error, self.sent, self.sends = list(answers), send_error, [], 0
        self.closed, self.writable = False, True

    def send_bytes(self, payload):
        self.sends += 1
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(json.loads(payload))

    def poll(self, timeout):
        if not self.answers:
            time.sleep(min(timeout, 0.01))
        return bool(self.answers)

    def recv_bytes(self, maxlength):
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return json.dumps(answer(self.sent[-1]) if callable(answer) else answer).encode()


def _reply(**fields):
    return lambda request: {"rid": request["rid"], **fields}


def _worker(monkeypatch, *answers, **options):
    """This process as a gated worker running ``task-a`` at handoff ``g1``, its pipe answering ``answers``."""
    pipe = _Pipe(*answers, **options)
    monkeypatch.setattr(jobs, "_ENTERED", [pipe])
    worker_starts.note_assignment({"id": "task-a", "_phase_generation": "g1"})
    return pipe


class _Socket:
    """The emergency stop socket's handshake end: its parent's 4-byte gate."""

    def __init__(self, gate):
        self.gate, self.timeouts = gate, []

    def settimeout(self, value):
        self.timeouts.append(value)

    def makefile(self, mode, buffering):
        assert (mode, buffering) == ("rb", 4)
        return io.BytesIO(self.gate)


@pytest.mark.parametrize("gate", ["own", "another", "none"])
def test_a_gated_worker_runs_nothing_until_its_parent_names_it_inside_its_own_job(gate):
    """Its target runs, and its server pipe becomes its start channel, only after the parent wrote this very pid."""
    ran, pid = [], os.getpid()
    stop = _Socket({"own": pid.to_bytes(4, "little"), "another": (pid + 1).to_bytes(4, "little"), "none": b""}[gate])

    def target(*args, **options):
        ran.append((args, options))

    if gate != "own":
        with pytest.raises(RuntimeError, match="did not enter its own Windows Job"):
            worker_starts.worker_entry(target, stop, "pipe", (1, 2), {"x": 3})
        assert ran == [] and jobs._ENTERED == [] and stop.timeouts == [5]
        assert not worker_starts.server_starts()
        return
    worker_starts.worker_entry(target, stop, "pipe", (1, 2), {"x": 3})
    assert ran == [((1, 2), {"x": 3})] and jobs._ENTERED == ["pipe"] and stop.timeouts == [5, None]
    assert worker_starts.server_starts() and not worker_starts.engine_attach_only()


def test_a_request_names_its_task_and_handoff_and_drops_an_answer_nobody_waits_for(monkeypatch, native_guard):
    """An earlier request's late answer is not this one's: the waiting handle it brought is closed, never adopted."""
    closed = []
    monkeypatch.setattr(sys.modules["_winapi"], "CloseHandle", closed.append, raising=False)
    pipe = _worker(monkeypatch, {"rid": "earlier", "handle": 31}, {"rid": "other"}, _reply(ok=True, value=1))
    assert worker_starts._ask("engine", 5, wait=3) == {"rid": pipe.sent[0]["rid"], "ok": True, "value": 1}
    request = pipe.sent[0]
    assert time.monotonic() < request.pop("channel_deadline") <= time.monotonic() + 5.0
    assert len(request.pop("rid")) == 32 and request == {"op": "engine", "task_id": "task-a", "generation": "g1",
                                                         "wait": 3}
    assert closed == [31]


@pytest.mark.parametrize("case", ["no-pipe", "stale-task", "pipe-busy", "too-large", "not-json", "closed"])
def test_a_request_that_never_left_is_unborn(monkeypatch, case):
    """Before its send begins nothing can have happened: an earlier task's late operation, no channel, a busy or
    closed one or a request that cannot be written each prove that, so its start is unborn."""
    pipe = _worker(monkeypatch, _reply(ok=True))
    fields = {"argv": ["x" * worker_starts._MAX_BYTES]} if case == "too-large" else {}
    if case == "not-json":
        fields = {"env": object()}
    elif case == "closed":
        pipe.closed = True
    elif case == "no-pipe":
        monkeypatch.setattr(jobs, "_ENTERED", [])
    elif case == "stale-task":
        monkeypatch.setattr(tool_custody, "invocation_binding", lambda: {"task_id": "task-earlier"})
    elif case == "pipe-busy":
        busy = threading.Lock()
        busy.acquire()
        monkeypatch.setattr(worker_starts, "_EXCHANGE", busy)
    with pytest.raises(OSError) as refused:
        worker_starts._ask("kept_start", 0.05, **fields)
    assert refused.value.process_not_started is True and pipe.sends == 0 and len(pipe.answers) == 1


@pytest.mark.parametrize("error", [BrokenPipeError(), OSError("a partial write"), RuntimeError("interrupted")])
def test_a_request_whose_send_began_and_failed_is_unknown_and_never_sent_again(monkeypatch, error):
    """A send that raised may have delivered its request, so its server may act on it: unknown, never a refusal,
    and nothing is sent twice."""
    pipe = _worker(monkeypatch, _reply(ok=True), send_error=error)
    with pytest.raises(RuntimeError, match="outcome unknown") as unknown:
        worker_starts._ask("kept_start", 0.05)
    assert getattr(unknown.value, "process_not_started", None) is None
    assert pipe.sends == 1 and len(pipe.answers) == 1


@pytest.mark.parametrize("answer", [EOFError(), OSError("broken"), None], ids=["lost", "broken", "late"])
def test_an_answer_lost_or_late_after_its_request_left_is_unknown_never_a_refusal(monkeypatch, answer):
    pipe = _worker(monkeypatch, *([] if answer is None else [answer]))
    with pytest.raises(RuntimeError, match="outcome unknown") as unknown:
        worker_starts._ask("kept_start", 0.05)
    assert getattr(unknown.value, "process_not_started", None) is None and len(pipe.sent) == 1


@pytest.fixture
def kept_start_popen(monkeypatch, native_guard):
    """A gated worker's kept start whose open log maps to a fake handle and file identity; a held child's handle stays
    a plain int."""
    monkeypatch.setattr(jobs, "log_handle", lambda fd: {"log": fd + 1000, "log_id": [1, 2]})
    monkeypatch.setattr(subprocess, "Handle", int, raising=False)
    return worker_starts.server_popen("service:web", _MARKER, SimpleNamespace(receipt=("/drive", "task-a", "op-1",
                                                                                        "token-1")))


def _start(popen, cmd=("web", "--port", "8000"), **options):
    return popen(list(cmd) if isinstance(cmd, tuple) else cmd, **{
        "cwd": "/work", "env": {"A": "1"}, "stdout": _LOG, "stderr": subprocess.STDOUT, "stdin": subprocess.DEVNULL,
        "creationflags": 0x200, **options})


def _held():
    return _reply(ok=True, unborn=False, pid=4242, handle=77, launch=_LAUNCH,
                  custody={"owner_task": "task-a"})


def test_a_kept_start_crosses_only_what_its_producers_pass_and_reads_each_answer(monkeypatch, kept_start_popen):
    """Argv, cwd, environment and the open log cross, nothing else: any other shape is refused unsent. An answer is
    a held child, a typed Pause, a proven refusal or an unknown outcome, never a guess."""
    popen = kept_start_popen
    pipe = _worker(monkeypatch)
    assert popen.gates_itself is True
    for options in ({"shell": True}, {"stdin": None}, {"env": None}, {"cwd": None}, {"stderr": None},
                    {"stdout": None}, {"cmd": "web --port 8000"}, {"cmd": []}, {"cmd": [1]}):
        with pytest.raises(OSError, match="does not take") as refused:
            _start(popen, **options)
        assert refused.value.process_not_started is True
    assert pipe.sent == []
    pipe.answers.append(_held())
    child = _start(popen)
    try:
        request = pipe.sent[-1]
        assert "creationflags" not in request and {key: request[key] for key in (
            "op", "purpose", "marker", "argv", "cwd", "env", "log", "log_id", "receipt")} == {
            "op": "kept_start", "purpose": "service:web", "marker": _MARKER, "argv": ["web", "--port", "8000"],
            "cwd": "/work", "env": {"A": "1"}, "log": 1005, "log_id": [1, 2],
            "receipt": ["/drive", "task-a", "op-1", "token-1"]}
        assert isinstance(child, subprocess.Popen) and (child.pid, child._handle, child.returncode) == (4242, 77, None)
        assert child._ouroboros_launch == _LAUNCH and child._ouroboros_custody == {"owner_task": "task-a"}
        assert child._ouroboros_launch_stop is True and child._ouroboros_stop_request()["requested"] is False
        assert len(pipe.sent) == 1, "its stop request is answered here: Panic needs no answer from the server"
    finally:
        child.returncode = 0  # nothing to reap: no process was created here
    pipe.answers.append(_reply(pause="owner_paused", held=True))
    with pytest.raises(owner_pause.OwnerPauseRefused) as paused:
        _start(popen)
    assert paused.value.held is True and not hasattr(paused.value, "process_not_started")
    pipe.answers.append(_reply(unborn=True, error="not this worker's current assignment"))
    with pytest.raises(OSError, match="did not start it") as refused:
        _start(popen)
    assert refused.value.process_not_started is True
    pipe.answers.append(_reply(unborn=False, error="RuntimeError"))
    with pytest.raises(RuntimeError, match="outcome unknown") as unknown:
        _start(popen)
    assert not hasattr(unknown.value, "process_not_started")
    pipe.answers.append(_reply(unborn=True))
    with pytest.raises(OSError):
        _start(worker_starts.server_popen("workspace_service:api", _MARKER, None))
    assert pipe.sent[-1]["receipt"] == [] and pipe.sent[-1]["purpose"] == "workspace_service:api"
    sends = pipe.sends

    def closed_log(fd):
        raise OSError("its descriptor was closed")

    monkeypatch.setattr(jobs, "log_handle", closed_log)
    with pytest.raises(OSError, match="could not be named") as unnamed:
        _start(popen)
    assert unnamed.value.process_not_started is True and pipe.sends == sends


def test_a_kept_starts_log_is_named_by_its_handle_and_that_files_identity(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(get_osfhandle=lambda fd: fd + 1000))
    with open(tmp_path / "service.log", "ab") as log:
        info = os.fstat(log.fileno())
        assert jobs.log_handle(log.fileno()) == {"log": log.fileno() + 1000, "log_id": [info.st_dev, info.st_ino]}


def test_a_held_childs_stop_and_a_kept_stop_by_id_are_their_servers_and_say_only_what_is_known(monkeypatch,
                                                                                               kept_start_popen):
    pipe = _worker(monkeypatch, _held())
    child = _start(kept_start_popen)
    try:
        pipe.answers += [_reply(ok=True, ended=False), EOFError(), _reply(ok=True, ended=True), EOFError()]
        assert [child.stop_launch(2.0) for _ in range(4)] == [False, False, True, True]
        assert [request["op"] for request in pipe.sent[1:]] == ["kept_stop_own"] * 4
        assert (pipe.sent[1]["launch"], pipe.sent[1]["timeout"]) == (_LAUNCH, 2.0)
        assert pipe.sent[-1]["acknowledged"] is True, "a lost ACK cannot erase the worker's already accepted proof"
    finally:
        child.returncode = 0
    receipt = {"ok": True, "launch_id": _LAUNCH, "outcome": "stopped"}
    pipe.answers += [_reply(ok=True, receipt=receipt), _reply(error="not this worker's current assignment"),
                     _reply(unborn=False, error="RuntimeError"), EOFError()]
    assert worker_starts.server_kept_stop(_LAUNCH, "done", 4.0) == receipt
    assert {key: pipe.sent[-1][key] for key in ("op", "launch", "reason", "timeout")} == {
        "op": "kept_stop", "launch": _LAUNCH, "reason": "done", "timeout": 4.0}
    refused, failed, lost = (worker_starts.server_kept_stop(_LAUNCH, "done", 4.0) for _ in range(3))
    assert refused == {"outcome": "refused", "detail": "its server refused it (not this worker's current "
                                                       "assignment); nothing was signalled"}
    assert failed["outcome"] == "unknown" and "RuntimeError" in failed["detail"] and lost["outcome"] == "unknown"
    monkeypatch.setattr(jobs, "_ENTERED", [])
    assert worker_starts.server_kept_stop(_LAUNCH, "done", 4.0)["outcome"] == "refused"


def test_the_engine_and_a_tunnel_are_asked_of_the_server_with_their_typed_failures(monkeypatch):
    """One deadline for an engine start: its server waits within it, the attaching caller's allowance ends it sooner
    and crosses as that very instant, and what is left of it is this worker's join (at least one probe), never a
    second full wait. An answer lost once its request left is unknown, never 'starting'. A child of that worker asks
    nothing. A tunnel's request names the binding its worker read."""
    from ouroboros.gateways.claudexor import SHORT_POLL_TIMEOUT_SEC

    clock = [100.0]
    monkeypatch.setattr(worker_starts, "time", SimpleNamespace(monotonic=lambda: clock[0]))

    def ready(request):
        clock[0] += 1.0  # spend part of the worker's join window waiting for each reply
        return {"rid": request["rid"], "ok": True}

    pipe = _worker(monkeypatch, *[ready] * 4, _reply(code="attach_only_engine", error="attach", status=409),
                   _reply(code="daemon_start_cancelled", error="stopped", status=503),
                   _reply(unborn=False, error="OSError"), EOFError())
    joins = [worker_starts.ensure_server_engine(wait) for wait in (20, 0, 10_000)]
    caller = clock[0] + 4
    joins.append(worker_starts.ensure_server_engine(20, SimpleNamespace(deadline=caller)))
    assert [request["wait"] for request in pipe.sent] == [20.0, 0.0, worker_starts._ENGINE_SEC, 4.0]
    assert [request["deadline"] for request in pipe.sent] == [None, None, None, caller]
    assert joins == [19.0, SHORT_POLL_TIMEOUT_SEC, worker_starts._ENGINE_SEC - 1.0, SHORT_POLL_TIMEOUT_SEC]
    failures = []
    for _ in range(4):
        with pytest.raises(ClaudexorUnavailable) as failed:
            worker_starts.ensure_server_engine(5)
        failures.append((failed.value.code, failed.value.status_code))
    assert failures == [("attach_only_engine", 409), ("daemon_start_cancelled", 503), ("daemon_spawn_failed", 503),
                        ("daemon_startup_unknown", 503)]
    monkeypatch.setenv(worker_starts.ATTACH_ONLY_ENV, "1")  # that worker's vision child: it only attaches
    with pytest.raises(ClaudexorUnavailable) as attach_only:
        worker_starts.ensure_server_engine(5)
    assert attach_only.value.code == "attach_only_engine" and len(pipe.sent) == 8
    pipe.answers += [_reply(ok=True), _reply(pause="owner_paused", held=False),
                     _reply(code="remote_engine_changed", error="re-pointed"), EOFError()]
    worker_starts.ensure_server_tunnel("gpu", False, ("gpu.example", "/srv/engine"))
    assert {key: pipe.sent[-1][key] for key in ("op", "name", "new_work", "binding")} == {
        "op": "tunnel", "name": "gpu", "new_work": False, "binding": ["gpu.example", "/srv/engine"]}
    with pytest.raises(owner_pause.OwnerPauseRefused):
        worker_starts.ensure_server_tunnel("gpu", True, ("gpu.example", "/srv/engine"))
    for code in ("remote_engine_changed", "remote_engine_offline"):
        with pytest.raises(ClaudexorUnavailable) as failed:
            worker_starts.ensure_server_tunnel("gpu", True, ("gpu.example", "/srv/engine"))
        assert (failed.value.code, failed.value.status_code) == (code, 0)


@pytest.mark.parametrize("case", ["past", "at", "pipe-held", "lock-late", "payload-late", "lost", "late", "matching-late"])
def test_an_engine_start_past_its_callers_deadline_asks_nothing_and_an_unanswered_one_is_unknown(monkeypatch, case):
    """Refuse an unsent request even if it got the lock or built its frame; a matching late success is still unknown."""
    clock, events = [100.0], []
    deadline = {"past": 99.0, "at": 100.0}.get(case, 101.0)

    def answer(request):
        clock[0] = deadline
        return {"rid": request["rid"], "ok": True}

    def acquire(*, timeout):
        events.append(("acquire", timeout))
        if case in {"pipe-held", "lock-late"}:
            clock[0] = deadline
        return case != "pipe-held"

    pipe = _worker(monkeypatch, *{"lost": [EOFError()], "matching-late": [answer]}.get(case, []))
    monkeypatch.setattr(worker_starts, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(worker_starts, "_EXCHANGE",
                        SimpleNamespace(acquire=acquire, release=lambda: events.append("release")))
    if case == "payload-late":
        dumps = json.dumps

        def prepare(payload):
            clock[0] = deadline
            return dumps(payload)

        monkeypatch.setattr(worker_starts, "json", SimpleNamespace(dumps=prepare, loads=json.loads))
    if case == "late":
        def poll(timeout):
            assert timeout == 1.0
            clock[0] = deadline
            return False

        monkeypatch.setattr(pipe, "poll", poll)
    with pytest.raises(ClaudexorUnavailable) as failed:
        worker_starts.ensure_server_engine(20, SimpleNamespace(deadline=deadline))
    expected = [] if case in {"past", "at"} else [("acquire", 1.0)]
    if expected and case != "pipe-held":
        expected.append("release")
    assert events == expected and failed.value.status_code == 503
    if case in {"past", "at", "pipe-held", "lock-late", "payload-late"}:
        assert failed.value.code == "daemon_start_cancelled" and pipe.sends == 0
        return
    assert failed.value.code == "daemon_startup_unknown" and pipe.sends == 1
    assert pipe.sent[0]["deadline"] == deadline and 0 < pipe.sent[0]["wait"] <= 20


# --- the server's side ---------------------------------------------------------------------------------------------

@pytest.fixture
def pool(monkeypatch, tmp_path):
    """The pool as the server reads it: ``task-a`` runs at handoff ``g1`` on worker 0, whose process is ``proc``. Its
    task's Stop and deadline read (``_ended``) answers ``ended.reason`` and records the root and tree it was asked
    about."""
    proc = SimpleNamespace(pid=7000, sentinel=900, exitcode=None)
    task = {"id": "task-a", "_phase_generation": "g1", "metadata": {"root_task_id": "root-a"}}
    monkeypatch.setattr(workers, "PENDING", [])
    ended = SimpleNamespace(roots=[], trees=[], reason="")
    monkeypatch.setattr(workers, "RUNNING", {"task-a": {"worker_id": 0, "phase_generation": "g1", "task": task}})
    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace(proc=proc, busy_task_id="task-a")})
    monkeypatch.setattr(workers, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(workers, "repo_writer_task_allowed", lambda task: True)
    monkeypatch.setattr(worker_starts, "_closed", lambda: False)
    monkeypatch.setattr(worker_starts, "_ended",
                        lambda task, root, tree: ended.roots.append(root) or ended.trees.append(tree) or ended.reason)
    return SimpleNamespace(proc=proc, task=task, drive=tmp_path, ended=ended)


def test_the_server_answers_only_the_exact_process_its_assignment_names(pool, monkeypatch):
    """Task, physical handoff and the slot's very process must all match: a warm resume's new handoff, a stale
    process or a slot that moved on is another assignment. A slot a Stop, timeout or retirement owns, or a process
    that exited (or whose Process object was closed), runs nothing more while its row still names it."""
    assigned = worker_starts._assigned
    task = assigned(pool.proc, "task-a", "g1")["task"]
    assert task == pool.task and task is not pool.task
    stale = SimpleNamespace(pid=7000, sentinel=901, exitcode=None)
    for proc, task_id, generation in ((stale, "task-a", "g1"), (pool.proc, "task-a", "g2"),
                                      (pool.proc, "task-b", "g1"), (pool.proc, "", "g1"), (pool.proc, "task-a", "")):
        assert assigned(proc, task_id, generation) is None
    for flag in ("reaping", "stop_claimed", "retiring"):
        with monkeypatch.context() as patch:
            patch.setattr(workers.WORKERS[0], flag, True, raising=False)
            assert assigned(pool.proc, "task-a", "g1") is None, flag
    assert assigned(pool.proc, "task-a", "g1")["task"] == pool.task

    class Closed:
        @property
        def exitcode(self):
            raise ValueError("process object is closed")

    for proc, exitcode in ((pool.proc, 1), (Closed(), None)):
        with monkeypatch.context() as patch:
            patch.setattr(workers.WORKERS[0], "proc", proc)
            if exitcode is not None:
                patch.setattr(proc, "exitcode", exitcode)
            assert assigned(proc, "task-a", "g1") is None
    workers.WORKERS[0].busy_task_id = "task-b"
    assert assigned(pool.proc, "task-a", "g1") is None


def test_each_request_is_checked_before_its_handler_and_never_replays(pool, monkeypatch):
    calls = []

    def echo(proc, source, request):
        calls.append((proc, source.task_id, request["x"]))
        return {"ok": True, "unborn": False}

    def paused(proc, source, request):
        raise owner_pause.OwnerPauseRefused("owner_paused", held=True)

    def refused(proc, source, request):
        raise worker_starts._unborn("its task no longer holds this worker")

    monkeypatch.setattr(worker_starts, "_OPS", {"echo": echo, "fail": lambda *args: 1 / 0, "paused": paused,
                                                "refused": refused})
    seen, base = set(), {"task_id": "task-a", "generation": "g1"}

    def answer(**request):
        return worker_starts._answer(pool.proc, json.dumps({**base, **request}).encode(), seen)

    assert worker_starts._answer(pool.proc, b"{", seen) == {"ok": False, "unborn": True, "error": "malformed request"}
    assert answer(op="echo")["error"] == "malformed request"
    assert answer(rid="r1", op="echo", x=1) == {"rid": "r1", "ok": True, "unborn": False}
    assert answer(rid="r1", op="echo", x=2)["error"] == "replayed request"
    assert answer(rid="r2", op="echo", x=3, generation="g0")["error"] == "not this worker's current assignment"
    assert answer(rid="r3", op="nope") == {"rid": "r3", "ok": False, "unborn": True, "error": "unknown request"}
    assert answer(rid="r4", op="fail") == {"rid": "r4", "ok": False, "unborn": False, "error": "ZeroDivisionError"}
    assert answer(rid="r5", op="paused") == {"rid": "r5", "ok": False, "unborn": True, "pause": "owner_paused",
                                             "held": True}
    assert answer(rid="r6", op="refused") == {"rid": "r6", "ok": False, "unborn": True, "error": "OSError"}
    monkeypatch.setattr(worker_starts, "_closed", lambda: True)
    assert answer(rid="r7", op="echo", x=4)["error"] == "starts are closed"
    assert calls == [(pool.proc, "task-a", 1)]


def test_a_start_for_a_worker_is_admitted_in_its_tasks_coordinates_and_rechecked_at_birth(pool, monkeypatch):
    """Pause's root is its worker's; its drive, where its starts are ledgered and its Stop is read, is the one this
    server's own row says it runs in, never one a request names. Assignment, Panic, an Update's gate, the task's own
    Stop or deadline refuse it at birth."""
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert owner_pause._member_coordinates(source) == (str(pool.drive), "root-a", "task-a")
    assert source.task_lifecycle_bound is True and source.attempted is False and source.drive_root == pool.drive
    source.admit()
    assert source.attempted is True and pool.ended.roots == [pool.drive] and pool.ended.trees == ["root-a"]
    own = pool.drive / "task-drive"
    elsewhere = worker_starts._source(pool.proc, {**pool.task, "drive_root": str(own)}, "g1")
    assert elsewhere.drive_root == own and owner_pause._member_coordinates(elsewhere)[0] == str(pool.drive)
    elsewhere.admit()
    assert pool.ended.roots[-1] == pool.drive, "Stop reads the canonical payer root, not the fork's ledger drive"
    for refusal in ("closed", "update", "moved", "stopped"):
        fresh = worker_starts._source(pool.proc, pool.task, "g1")
        with monkeypatch.context() as patch:
            if refusal == "closed":
                patch.setattr(worker_starts, "_closed", lambda: True)
            elif refusal == "update":
                patch.setattr(workers, "repo_writer_task_allowed", lambda task: False)
            elif refusal == "moved":
                patch.setitem(workers.RUNNING["task-a"], "phase_generation", "g2")
            else:
                patch.setattr(pool.ended, "reason", "its task was stopped: nothing more starts for it")
            with pytest.raises(OSError) as refused:
                fresh.admit()
        assert refused.value.process_not_started is True and fresh.attempted is False


def test_a_tasks_stop_or_passed_deadline_ends_its_starts_and_an_unreadable_stop_starts_nothing(monkeypatch, tmp_path):
    """``_ended`` reads the Stop that governs the task, its own or an immediate cascade over an ancestor in its tree
    (``immediate_stop_pending``), at its root, once, without a wait, and its calendar deadlines first. A contended read
    or a lineage it cannot bind is a refusal, never 'no Stop'."""
    from ouroboros import cancel_intents
    from ouroboros.store import StoreBusy

    reads = []
    answers = [False, True, StoreBusy("contended"), cancel_intents.CancelIntentLineageIndeterminate("a cut chain")]

    def immediate_stop_pending(root, task_id, *, tree_root_id=""):
        reads.append((root, task_id, tree_root_id))
        if isinstance(answer := answers.pop(0), Exception):
            raise answer
        return answer

    monkeypatch.setattr(cancel_intents, "immediate_stop_pending", immediate_stop_pending)
    task = {"id": "task-a", "metadata": {}, "deadline_at": "2999-01-01T00:00:00Z"}
    assert [worker_starts._ended(task, tmp_path, "root-a") for _ in range(4)] == [
        "", "its task was stopped: nothing more starts for it",
        "its task's Stop could not be read (StoreBusy): nothing starts",
        "its task's Stop could not be read (CancelIntentLineageIndeterminate): nothing starts"]
    passed = "2000-01-01T00:00:00Z"
    for where in ({"deadline_at": passed}, {"metadata": {"deadline_at": passed}},
                  {"task_contract": {"deadline_at": passed}}):
        assert worker_starts._ended({**task, **where}, tmp_path, "root-a") == (
            "its task's deadline passed: nothing more starts for it")
    assert reads == [(tmp_path, "task-a", "root-a")] * 4, "a passed deadline refuses before any read"


def _kept_request(pool, **changes):
    return {"purpose": "service:web", "marker": _MARKER, "argv": ["web", "--port", "8000"], "cwd": "/work",
            "env": {"A": "1"}, "log": 1005, "log_id": [1, 2], "receipt": [str(pool.drive), "task-a", "op-1", "token-1"],
            **changes}


@pytest.fixture
def kept(pool, monkeypatch):
    """The server's kept start over a fake chokepoint, log and lending: ``steps`` say what each spawn does."""
    from ouroboros import process_custody

    world = SimpleNamespace(steps=[], spawns=[], counts=[], discharged=[], closed=[], stops=[], ends=True, lend=None,
                            logs=[], lent=[])

    class Born:
        def __init__(self):
            self.pid, self._handle, self._ouroboros_launch_stop = 4242, 55, True
            self._ouroboros_custody = {"pid": 4242, "owner_task": "task-a"}

        def stop_launch(self, timeout):
            world.stops.append(timeout)
            return world.ends

    def spawn(argv, *, start_source, on_spawn, **options):
        world.spawns.append((argv, start_source, options))
        world.counts.append(worker_starts._COUNT[0])
        step = world.steps.pop(0)
        if step == "paused-at-gate":
            raise owner_pause.OwnerPauseRefused("owner_paused", held=True)
        if step == "reassigned":
            workers.RUNNING["task-a"]["phase_generation"] = "g2"
        start_source.admit()
        if step == "unborn-after-attempt":
            raise worker_starts._unborn("its creation boundary refused it")
        if step == "unknown-after-attempt":
            raise RuntimeError("after its creation")
        born = Born()
        on_spawn(born)
        if step == "born-then-failed":
            raise RuntimeError("its custody failed")
        return born

    def open_log(process, value, identity):
        world.logs.append((process, value, identity))
        if world.steps[:1] == ["log-refused"]:
            raise ValueError("its log is not the regular file its worker named")
        return 777

    def lend(process, handle):
        world.counts.append(worker_starts._COUNT[0])  # an Update's fence still waits for this start's answer
        world.lent.append((process, handle))
        if world.lend is not None:
            raise world.lend
        return 31

    monkeypatch.setattr(process_custody, "spawn_supervised", spawn)
    monkeypatch.setattr(jobs, "open_log", open_log)
    monkeypatch.setattr(jobs, "lend_handle", lend)
    monkeypatch.setattr(worker_starts, "os", SimpleNamespace(close=world.closed.append, path=os.path))
    monkeypatch.setattr(tool_custody, "discharge_receipt", world.discharged.append)
    return world


@pytest.mark.parametrize("case", ["within-budget", "budget-expired", "unlimited", "finalizing", "channel-expired"])
def test_kept_birth_uses_the_live_tasks_execution_clock_even_after_unlocked_preparation(
        pool, kept, monkeypatch, native_guard, case):
    from ouroboros import runtime_limits

    row = workers.RUNNING["task-a"]
    row.update(started_at=90.0, budget_paused_sec=2.0, model_wait_quota_clock={"elapsed_sec": 3.0})
    pool.task["_execution_consumed_sec"] = 2.0
    monkeypatch.setattr(runtime_limits, "get_task_abs_ceiling_sec", lambda: None if case == "unlimited" else 9)
    clock = [100.0]
    monkeypatch.setattr(worker_starts, "_wall_time", lambda: clock[0])
    monkeypatch.setattr(worker_starts, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    open_log = jobs.open_log

    def prepare(*args):
        clock[0] += {"budget-expired": 2, "unlimited": 50}.get(case, 1)
        if case == "finalizing":
            row["finalization_requested_at"] = clock[0]
        return open_log(*args)

    monkeypatch.setattr(jobs, "open_log", prepare)
    kept.steps.append("ok")
    request = _kept_request(pool, rid="birth", op="kept_start", task_id="task-a", generation="g1",
                            channel_deadline=101.0 if case == "channel-expired" else 180.0)
    reply = worker_starts._answer(pool.proc, json.dumps(request).encode(), set())
    permitted = case in {"within-budget", "unlimited"}
    assert kept.logs and reply["ok"] is permitted and reply["unborn"] is not permitted
    assert bool(kept.lent) is permitted and kept.discharged == [request["receipt"]]


@pytest.mark.parametrize("case", ["current", "foreign", "seed", "stale-generation", "seed-stop", "author-stop",
                                  "seed-pause", "foreign-controller", "moved-during-prepare"])
def test_only_the_running_certified_presence_retry_can_start_for_its_own_root(
        pool, kept, focus, refused, monkeypatch, native_guard, case):
    from datetime import timedelta
    from ouroboros import model_wait, presence_runner as presence, review_operation
    from ouroboros.presence_carrier import presence_seed_task
    from ouroboros.task_results import write_task_result

    root, _, admission, event = focus
    original, now = refused
    now[0] += timedelta(minutes=10)
    seed = presence_seed_task(admission=admission, event=event, skill_name="test", event_payload={},
                              staged_files=(), gate_wait=True)
    first = seed["id"]
    assert first == original["id"]
    seed.update(drive_root=str(root), _phase_generation="g1", root_task_id=first)
    owner = {"kind": "presence", "lane": "conversation", "executor": "worker"}
    row = {"task": seed, "worker_id": 0, "phase_generation": "g1", "lane": "conversation"}
    monkeypatch.setattr(workers, "RUNNING", {first: row})
    slot = workers.WORKERS[0]
    slot.busy_task_id, slot.kernel_birth = first, "win-filetime:123456"
    monkeypatch.setattr(workers, "DRIVE_ROOT", root)
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {
        "pid": pool.proc.pid if case != "foreign-controller" else 7001, "kernel_birth": slot.kernel_birth})
    checked, replies = [], []

    def ended(task, read_root, tree):
        assert read_root == root and tree == task["id"]
        checked.append(tree)
        return "stop" if case == ("seed-stop" if tree == first else "author-stop") else ""

    def read_seed_pause(source):
        assert owner_pause._member_coordinates(source) == (str(root), first, first)
        return {"state": "paused", "reason": "owner_paused"} if case == "seed-pause" else {}

    monkeypatch.setattr(worker_starts, "_ended", ended)
    monkeypatch.setattr(owner_pause, "member_fence", read_seed_pause)
    if case == "moved-during-prepare":
        original_open_log = jobs.open_log

        def open_log(*args):
            row["phase_generation"] = "g2"
            return original_open_log(*args)

        monkeypatch.setattr(jobs, "open_log", open_log)
    pipe = _worker(monkeypatch)
    worker_starts.note_assignment(seed)

    def handle(task):
        actual = task["id"]
        assert actual != first

        def dispatch(request):
            assert request["task_id"] == first and request["author_task_id"] == actual
            if case == "foreign":
                request = {**request, "author_task_id": "presence-unrelated"}
            elif case == "seed":
                request = {**request, "author_task_id": first}
            elif case == "stale-generation":
                request = {**request, "generation": "g0"}
            return worker_starts._answer(pool.proc, json.dumps(request).encode(), set())

        pipe.answers.append(dispatch)
        kept.steps.append("ok")
        with monkeypatch.context() as ctx:
            ctx.setattr(model_wait, "current_model_wait", lambda: SimpleNamespace(task=task, task_id=actual, closed=False))
            ctx.setattr(tool_custody, "invocation_binding", lambda: {"task_id": actual})
            replies.append(worker_starts._ask("kept_start", 120, **_kept_request(
                pool, receipt=[str(root), actual, "op-1", "token-1"])))
        write_task_result(root, actual, "completed", result="Answer", terminal_origin="model_final",
                          metadata={**task["metadata"], "presence_outcome": "message", "presence_result_text": "Answer"})
        return [{"type": "presence_result", "task_id": actual, "outcome": "message", "text": "Answer"}]

    result = presence.run_presence_turn(admission=admission, event=event, repo_dir=root, drive_root=root,
                                       carrier_owner=owner, agent_factory=lambda **_: SimpleNamespace(handle_task=handle))
    assert result.outcome == "message" and replies[0]["ok"] is (case == "current")
    if case == "current":
        _, source, options = kept.spawns[0]
        assert options["owner_task_id"] == source.task_id == source.root_task_id == result.task_id
        assert options["drive_root"] == root and checked == [first, result.task_id] and len(kept.lent) == 1
        assert source.kept_consumer(), "the successor keeps proof while its lane still owns the stack"
    else:
        assert kept.lent == []


@pytest.mark.parametrize("receipt", [["DRIVE", "task-a", "op-1", "token-1"], ["DRIVE", "root-a", "op-1", "token-1"],
                                     []], ids=["task", "tree", "none"])
def test_a_kept_start_is_born_ledgered_and_lent_here_and_its_receipt_discharged_once(pool, kept, receipt):
    receipt = [str(pool.drive) if part == "DRIVE" else part for part in receipt]
    kept.steps.append("ok")
    source = worker_starts._source(pool.proc, pool.task, "g1")
    reply = worker_starts._kept_start(pool.proc, source, _kept_request(pool, receipt=receipt))
    assert reply == {"ok": True, "unborn": False, "pid": 4242, "handle": 31, "launch": _LAUNCH,
                     "custody": {"pid": 4242, "owner_task": "task-a"}}
    (argv, start_source, options), = kept.spawns
    assert argv == ["web", "--port", "8000"] and start_source is source and options == {
        "drive_root": pool.drive, "purpose": "service:web", "scope": "session", "owner_task_id": "task-a",
        "scope_marker": _MARKER, "cwd": "/work", "env": {"A": "1"}, "stdin": subprocess.DEVNULL, "stdout": 777,
        "stderr": subprocess.STDOUT}
    assert kept.discharged == [receipt] and kept.closed == [777] and kept.counts == [1, 1]
    assert worker_starts._COUNT == [0]
    assert kept.logs == [(pool.proc.sentinel, 1005, [1, 2])] and kept.lent == [(pool.proc.sentinel, 55)]


@pytest.mark.parametrize("purpose, receipt, ledger, payer_carrier", [
    ("service:web", True, "runs-in", "default"), ("workspace_service:api", True, "claim", "row"),
    ("workspace_service:api", False, "runs-in", "metadata")],
    ids=["task-service", "workspace-claimed", "workspace-unclaimed"])
def test_a_kept_start_is_ledgered_where_its_producer_registers_it_never_where_its_worker_says(pool, kept, purpose,
                                                                                              receipt, ledger,
                                                                                              payer_carrier):
    """A task service in the drive its task runs in (``services._start_service``); a workspace service in its
    operation's claim root once its receipt names that, else in that drive (``workspace_executor._custody_drive_root``).
    Stop and Pause read the payer root instead, even if it isn't that drive. A request's drive path decides neither."""
    own, payer = pool.drive / "task-drive", pool.drive if payer_carrier == "default" else pool.drive / "payer"
    kept.steps.append("ok")
    task = {**pool.task, "drive_root": str(own)}
    if payer_carrier == "row":
        task["budget_drive_root"] = str(payer)
    elif payer_carrier == "metadata":
        task["metadata"] = {**task["metadata"], "budget_drive_root": str(payer)}
    source = worker_starts._source(pool.proc, task, "g1")
    claim = [str(payer), "task-a", "op-1", "token-1"] if receipt else []
    request = _kept_request(pool, purpose=purpose, drive_root=str(pool.drive / "elsewhere"), receipt=claim)
    assert worker_starts._kept_start(pool.proc, source, request)["ok"] is True
    (_argv, _start_source, options), = kept.spawns
    assert options["drive_root"] == (own if ledger == "runs-in" else payer) and options["purpose"] == purpose
    assert [Path(root) for root in pool.ended.roots] == [payer] and pool.ended.trees == ["root-a"]
    assert owner_pause._member_coordinates(source) == (str(payer), "root-a", "task-a")


@pytest.mark.parametrize("change", [
    {"purpose": "task:web"}, {"marker": "OURO_TASK_SCOPE_" + "a" * 32}, {"argv": []}, {"argv": ["web", 1]},
    {"argv": "web"}, {"cwd": None}, {"env": {"A": 1}}, {"log": "1005"}, {"log": True}, {"log_id": None},
    {"log_id": [1]}, {"log_id": [1, "2"]}, {"log_id": [True, 2]},
    {"receipt": ["/elsewhere", "task-a", "op-1", "token-1"]}, {"receipt": ["DRIVE", "task-b", "op-1", "token-1"]},
    {"receipt": ["DRIVE", "task-a", "op-1"]}, {"receipt": None}])
def test_a_kept_start_the_server_does_not_take_is_refused_before_anything_runs(pool, kept, change):
    if isinstance(receipt := change.get("receipt"), list) and receipt[0] == "DRIVE":
        change = {"receipt": [str(pool.drive), *receipt[1:]]}
    source = worker_starts._source(pool.proc, pool.task, "g1")
    reply = worker_starts._kept_start(pool.proc, source, _kept_request(pool, **change))
    assert reply == {"error": "a kept start this server does not take"}
    assert kept.spawns == [] and kept.discharged == [] and kept.closed == [] and worker_starts._COUNT == [0]


@pytest.mark.parametrize("step, ends, reply, discharged", [
    ("paused-at-gate", True, {"pause": "owner_paused", "held": True}, True),
    ("reassigned", True, {"unborn": True, "error": "OSError"}, True),
    ("unborn-after-attempt", True, {"unborn": True, "error": "OSError"}, True),
    ("unknown-after-attempt", True, {"unborn": False, "error": "RuntimeError"}, False),
    ("born-then-failed", True, {"unborn": False, "error": "RuntimeError"}, True),
    ("born-then-failed", False, {"unborn": False, "error": "RuntimeError"}, False),
    ("log-refused", True, {"unborn": True, "error": "ValueError"}, True),
], ids=["paused", "reassigned", "unborn", "unknown", "born-stopped", "born-unconfirmed", "log-refused"])
def test_a_failed_kept_start_discharges_its_receipt_only_on_proof_nothing_of_it_runs(pool, kept, step, ends, reply,
                                                                                    discharged):
    kept.steps.append(step)
    kept.ends = ends
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._kept_start(pool.proc, source, _kept_request(pool)) == reply
    assert kept.discharged == ([[str(pool.drive), "task-a", "op-1", "token-1"]] if discharged else [])
    assert len(kept.spawns) == (0 if step == "log-refused" else 1) and worker_starts._COUNT == [0]
    assert kept.closed == ([] if step == "log-refused" else [777])
    assert kept.stops == ([5.0] if step == "born-then-failed" else [])


@pytest.mark.parametrize("ends", [True, False], ids=["stopped", "unconfirmed"])
def test_a_kept_start_its_worker_cannot_adopt_ends_here_its_receipt_discharged_only_on_that_proof(pool, kept, ends):
    kept.steps.append("ok")
    kept.lend, kept.ends = OSError("its worker exited"), ends
    source = worker_starts._source(pool.proc, pool.task, "g1")
    reply = worker_starts._kept_start(pool.proc, source, _kept_request(pool))
    assert reply == {"unborn": False, "error": "its worker could not adopt it" + ("; it was stopped" if ends else "")}
    assert kept.stops == [5.0] and len(kept.discharged) == (1 if ends else 0) and kept.closed == [777]


@pytest.mark.parametrize("generation", ["absent", "asked-to-end"])
def test_a_kept_start_without_a_live_kept_services_job_is_refused_unborn_and_never_born_plain(pool, monkeypatch,
                                                                                            native_guard, generation):
    """On Windows the server's kept start is born only in its generation's kept-services Job. When none can be
    created, or the one asked to end has not settled, it is refused before any birth and its receipt discharged on
    that proof: neither a plain Popen nor a kept birth runs in its place, and no custody row is written."""
    from ouroboros import install_identity, platform_layer, process_custody

    births, discharged, confirmed, closed = [], [], [], []

    def trap(name):
        def born(*args, **kwargs):
            births.append(name)
            raise AssertionError(f"{name} ran in place of a refused kept start")

        return born

    ended = SimpleNamespace(ending=True, settle=lambda timeout: False)
    # Its ledger root's ownership is read on this host first: an install's first touch takes its file lock with this
    # host's own primitive, which the Windows faked below does not have; the refusal under test comes after it.
    install_identity.require_owned_root(pool.drive)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(jobs, "kept_job", lambda *, create=True: None if generation == "absent" else ended)
    monkeypatch.setattr(jobs, "_KeptPopen", trap("kept birth"))
    monkeypatch.setattr(subprocess, "Popen", trap("plain Popen"))
    monkeypatch.setattr(process_custody, "record_process", trap("custody row"))
    monkeypatch.setattr(owner_pause, "operation_start", lambda source=None, wait=True: contextlib.nullcontext())
    monkeypatch.setattr(tool_custody, "external_handoff", lambda kind: lambda: confirmed.append(kind))
    monkeypatch.setattr(tool_custody, "discharge_receipt", discharged.append)
    monkeypatch.setattr(jobs, "open_log", lambda process, value, identity: 777)
    monkeypatch.setattr(worker_starts, "os", SimpleNamespace(close=closed.append, path=os.path))
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._kept_start(pool.proc, source, _kept_request(pool)) == {"unborn": True, "error": "OSError"}
    assert births == [] and source.attempted is True and confirmed == ["supervised_process"]
    assert discharged == [[str(pool.drive), "task-a", "op-1", "token-1"]] and closed == [777]
    assert worker_starts._COUNT == [0]


def test_a_worker_stops_its_own_tasks_launch_and_a_finished_ones_only_with_its_own_authority(pool, monkeypatch):
    from ouroboros import launch_custody

    stops, receipts = [], []
    for tag, lender, task_id in (("own", pool.proc, "task-a"), ("peer", pool.proc, "task-b"),
                                 ("other-worker", SimpleNamespace(pid=pool.proc.pid), "task-a")):
        jobs._LAUNCHES[f"launch-{tag}"] = SimpleNamespace(
            _consumer=partial(worker_starts._kept_consumer_needed, lender, task_id),
            stop_launch=lambda timeout, tag=tag: stops.append((f"launch-{tag}", timeout)) or True)
    jobs._LAUNCHES["launch-not-lent"] = SimpleNamespace(_consumer=None)
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._kept_stop_own(pool.proc, source, {"launch": "launch-own", "timeout": 600}) == {
        "ok": True, "ended": True}
    for launch in ("launch-peer", "launch-other-worker", "launch-not-lent", "launch-none", 7, None):
        assert worker_starts._kept_stop_own(pool.proc, source, {"launch": launch}) == {
            "ended": False, "error": "no launch of this task is held here"}
    with monkeypatch.context() as patch:
        patch.setitem(workers.RUNNING["task-a"], "phase_generation", "g2")
        assert worker_starts._kept_stop_own(pool.proc, source, {"launch": "launch-own"})["ended"] is False
    assert stops == [("launch-own", worker_starts._STOP_SEC)]

    def stop_kept_service(root, launch, **options):
        receipts.append((root, launch, options))
        return {"outcome": "stopped"}

    monkeypatch.setattr(launch_custody, "stop_kept_service", stop_kept_service)
    assert worker_starts._kept_stop(pool.proc, source, {"launch": _LAUNCH, "reason": "done", "timeout": 999}) == {
        "ok": True, "receipt": {"outcome": "stopped"}}
    assert receipts == [(pool.drive, _LAUNCH, {"reason": "done", "actor": "agent:task-a", "finished_producer": True,
                                               "timeout_sec": worker_starts._STOP_SEC})]


@pytest.fixture
def swept_kept(pool, kept, monkeypatch, native_guard):
    """Run the real publication/retention predicates with a fake ledger and a launch lent at g1."""
    from ouroboros import launch_custody, owned_shutdown

    kept.steps.append("ok")
    source = worker_starts._source(pool.proc, pool.task, "g1")
    reply = worker_starts._kept_start(pool.proc, source, _kept_request(pool))
    assert reply["ok"] is True
    row = {"pid": reply["pid"], "scope_marker": _MARKER, "scope": "session", "purpose": "service:web"}
    signals, ledger = [], [row]
    job = SimpleNamespace(settled=True, members=lambda: 0 if job.settled else 1,
                          request=lambda *, timeout: signals.append(timeout))

    def settle(_timeout):
        job.settled = True
        return True

    job.settle = settle
    held = SimpleNamespace(_consumer=source.kept_consumer, _launch_job=job, _publication_pending=False,
                           _settlement_published=False, _kept_root=pool.drive, _kept_drive=pool.drive,
                           _ouroboros_custody=row)
    held.stop_launch = partial(jobs._KeptPopen.stop_launch, held)
    jobs._LAUNCHES[_LAUNCH] = held

    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: pool.drive)
    monkeypatch.setattr(owned_shutdown, "forget_ledgered_rows", lambda *args, **kwargs: ledger.clear() or True)
    monkeypatch.setattr(launch_custody.pc, "_read_ledger_strict", lambda _: (True, list(ledger)))
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **kw: SimpleNamespace(rows=[], records=[]))
    monkeypatch.setattr(launch_custody, "_publish_job_exit",
                        lambda *args: {**row, "windows_job_settled": True})
    return SimpleNamespace(held=held, job=job, reply=reply, ledger=ledger, signals=signals,
                           sweep=partial(launch_custody.retire_settled_jobs, pool.drive))


@pytest.mark.parametrize("natural_exit", [True, False], ids=["settled-before-pause", "members-still-live"])
def test_the_same_resumed_task_stops_its_service_by_name_through_the_real_assignment_gate(
        pool, swept_kept, monkeypatch, natural_exit):
    from ouroboros import platform_layer
    from ouroboros.tools import services

    service = swept_kept
    service.job.settled = natural_exit
    row = workers.RUNNING.pop("task-a")
    workers.PENDING.append(pool.task)
    workers.WORKERS[0].busy_task_id = None
    service.sweep()
    assert jobs.held_launch(_LAUNCH) is service.held  # even after a settled row was compacted
    assert bool(service.ledger) == (not natural_exit)

    seen = set()

    def dispatch(request):
        return worker_starts._answer(pool.proc, json.dumps(request).encode(), seen)

    stale = {"op": "kept_stop_own", "task_id": "task-a", "generation": "g1", "launch": _LAUNCH}
    assert dispatch({**stale, "rid": "parked"})["error"] == "not this worker's current assignment"
    workers.PENDING.clear()
    workers.RUNNING["task-a"] = {**row, "phase_generation": "g2"}
    workers.WORKERS[0].busy_task_id = "task-a"
    for rid, ack in (("stale-stop", False), ("stale-ack", True)):
        assert dispatch({**stale, "rid": rid, "acknowledged": ack})["error"] == "not this worker's current assignment"
    if not natural_exit:
        ack = dispatch({**stale, "generation": "g2", "rid": "before-proof", "acknowledged": True})
        assert ack["error"] == "no exit proof to acknowledge"
    assert service.signals == [] and service.held._consumer is not None

    pipe = _worker(monkeypatch, dispatch, dispatch)
    worker_starts.note_assignment({"id": "task-a", "_phase_generation": "g2"})
    monkeypatch.setattr(subprocess, "Handle", int, raising=False)
    child = worker_starts._ServerChild(["web"], service.reply)
    child.returncode = 0  # the service's leader exited; descendants may still be alive in the Job
    ctx = SimpleNamespace(task_id="task-a")
    key = services._service_key(ctx, "web")
    record = services.ServiceRecord("web", key, "task-a", ["web"], "/work", pool.drive / "web.log", child)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(services, "_SERVICES", {key: record})
    monkeypatch.setattr(services, "_status_payload", lambda _: {"state": "exited"})
    monkeypatch.setattr(services, "_finalize_host_stop_payload", lambda *args: False)
    assert services._stop_service_launch(ctx, "web").outcome == services.STOP_CONFIRMED
    assert key not in services._SERVICES, "the confirmed same launch releases the name for the next start"
    assert [request["generation"] for request in pipe.sent] == ["g2", "g2"]
    assert pipe.sent[1]["acknowledged"] is True and service.held._consumer is None
    assert service.signals == ([] if natural_exit else [5.0])  # stop_held_child's budget, carried through the pipe
    service.sweep()
    assert jobs.held_launch(_LAUNCH) is None


@pytest.mark.parametrize("release", ["task-ended", "worker-exited"])
def test_a_sweep_drops_proof_once_the_lending_worker_or_its_task_ends(pool, swept_kept, release):
    service = swept_kept
    service.sweep()
    assert not service.ledger and jobs.held_launch(_LAUNCH) is service.held
    if release == "task-ended":
        workers.RUNNING.clear()
    else:
        pool.proc.exitcode = 0
    service.sweep()
    assert jobs.held_launch(_LAUNCH) is None and service.signals == []


@pytest.fixture
def gate(monkeypatch):
    """Pause's launch gate as a recorder of what ran inside it."""
    world = SimpleNamespace(events=[])

    @contextlib.contextmanager
    def operation_start(source=None, wait=True):
        world.events.append(("enter", source.task_id))
        yield
        world.events.append(("leave", source.task_id))

    monkeypatch.setattr(owner_pause, "operation_start", operation_start)
    return world


def test_the_owned_engine_and_a_tunnel_start_here_admitted_first_and_again_at_birth(pool, gate, monkeypatch):
    """This server's own manager starts them for the asking task: admitted before its preparation, never under that
    gate, and handed the same source, which its spawn admits again at the process's birth (``spawn_supervised``). A
    refusal at either point is typed and starts nothing; the manager's own failure keeps its code; a failure that may
    follow a birth is never called a refusal."""
    from ouroboros import claudexor_daemon, remote_engines

    outcomes = [None, ClaudexorUnavailable("daemon_spawn_failed", "no binary", status_code=503),
                worker_starts._unborn("its task was stopped: nothing more starts for it"), RuntimeError("after it")]

    class Manager:
        def ensure_running(self, *, startup_wait_sec, start_source, deadline=None):
            gate.events.append(("start", startup_wait_sec, start_source))
            if (outcome := outcomes.pop(0)) is not None:
                raise outcome

    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", Manager)
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._engine(pool.proc, source, {"wait": 9999}) == {"ok": True} and source.attempted
    assert gate.events == [("enter", "task-a"), ("leave", "task-a"), ("start", worker_starts._ENGINE_SEC, source)]
    assert worker_starts._engine(pool.proc, source, {"wait": None}) == {"code": "daemon_spawn_failed",
                                                                        "error": "no binary", "status": 503}
    assert worker_starts._engine(pool.proc, source, {"wait": 1}) == {
        "code": "daemon_start_cancelled", "error": "its task was stopped: nothing more starts for it", "status": 503}
    with pytest.raises(RuntimeError, match="after it"):
        worker_starts._engine(pool.proc, source, {"wait": 1})
    tunnels, binding = [], ["gpu.example", "/srv/engine"]

    def tunnel(name, *, new_work, binding, start_source):
        tunnels.append((name, new_work, binding, start_source))
        if name == "stopped":
            raise worker_starts._unborn("its task was stopped: nothing more starts for it")

    monkeypatch.setattr(remote_engines, "tunnel", tunnel)
    request = {"name": "gpu", "new_work": False, "binding": binding}
    assert worker_starts._tunnel(pool.proc, source, request) == {"ok": True}
    assert worker_starts._tunnel(pool.proc, source, {**request, "name": "stopped"}) == {
        "code": "remote_engine_offline", "error": "its task was stopped: nothing more starts for it", "status": 0}
    assert tunnels == [("gpu", False, binding, source), ("stopped", False, binding, source)]
    events = len(gate.events)
    for malformed in ({"name": ""}, {"binding": None}, {"binding": binding[:1]}, {"binding": [binding[0], 1]}):
        assert worker_starts._tunnel(pool.proc, source, {**request, **malformed}) == {
            "code": "remote_engine_offline", "error": "a tunnel request this server does not take"}
    assert len(gate.events) == events and len(tunnels) == 2
    workers.RUNNING["task-a"]["phase_generation"] = "g2"  # its worker moved on: nothing starts for it
    moved = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._engine(pool.proc, moved, {"wait": 1})["code"] == "daemon_start_cancelled"
    assert worker_starts._tunnel(pool.proc, moved, request)["code"] == "remote_engine_offline"
    assert [event[1] for event in gate.events if event[0] == "start"] == [300.0, None, 1.0, 1.0]
    assert len(tunnels) == 2 and moved.attempted is False


def test_an_engine_start_past_its_callers_deadline_on_arrival_is_refused_and_never_admitted(pool, gate, monkeypatch):
    """A caller's deadline the server reads as passed, or cannot read, starts nothing and is never admitted. A live
    one goes to the manager for every probe and wait of that start (``ensure_running``), admitted first with a wait;
    by its birth that source's admission no longer waits (``admission_wait``)."""
    from ouroboros import claudexor_daemon

    starts = []

    class Manager:
        def ensure_running(self, *, startup_wait_sec, start_source, deadline=None):
            starts.append((startup_wait_sec, start_source.admission_wait, deadline))

    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", Manager)
    now = time.monotonic()
    for deadline in (now - 1, now, "soon", True, [now + 60], float("inf")):
        source = worker_starts._source(pool.proc, pool.task, "g1")
        assert worker_starts._engine(pool.proc, source, {"wait": 5, "deadline": deadline}) == {
            "code": "daemon_start_cancelled", "status": 503,
            "error": "its caller's deadline passed before this server took it, or is unreadable: nothing starts"}
        assert source.attempted is False and source.admission_wait is True
    assert gate.events == [] and starts == []
    caller = time.monotonic() + 60
    source = worker_starts._source(pool.proc, pool.task, "g1")
    assert worker_starts._engine(pool.proc, source, {"wait": 5, "deadline": caller}) == {"ok": True}
    assert starts == [(5.0, False, caller)] and source.deadline == caller and source.attempted is True
    assert gate.events == [("enter", "task-a"), ("leave", "task-a")]


@pytest.mark.parametrize("passed", ["preparation", "birth-stop-read", "first-stop-read", "within-it"])
def test_an_engine_birth_is_admitted_again_without_waiting_and_never_past_its_callers_deadline(pool, chokepoint,
                                                                                               monkeypatch, passed):
    """The engine's birth (``spawn_supervised``) checks its caller's deadline again on this host's monotonic clock:
    once its preparation outlasted it, nothing is born and its duty is discharged; within it, the engine is born. That
    admission does not wait for Pause's launch lock, either before preparation or at birth."""
    from ouroboros import claudexor_daemon

    clock, born = [100.0], []

    class Child:
        pid = 4246

    def popen(cmd, **options):
        born.append(cmd)
        return Child()

    class Preparing:
        def ensure_running(self, *, startup_wait_sec, start_source, deadline=None):
            if passed == "first-stop-read":
                pytest.fail("manager preparation began after the first Stop read spent the allowance")
            if passed == "preparation":
                clock[0] = deadline  # its preparation took what was left of its caller's deadline
            chokepoint.spawn(start_source=start_source)

    stop_reads = []

    def read_stop(*args):
        stop_reads.append(clock[0])
        if (passed == "first-stop-read" or passed == "birth-stop-read" and len(stop_reads) == 2):
            clock[0] = 101.0
        return ""

    chokepoint.popen = popen
    monkeypatch.setattr(worker_starts, "_ended", read_stop)
    monkeypatch.setattr(worker_starts, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", Preparing)
    source = worker_starts._source(pool.proc, pool.task, "g1")
    reply = worker_starts._engine(pool.proc, source, {"wait": 5, "deadline": 101.0})
    if passed == "first-stop-read":
        assert chokepoint.waits == [False] and chokepoint.confirmed == 0
    else:
        assert chokepoint.waits == [False, False] and chokepoint.confirmed == 1
    if passed != "within-it":
        assert reply == {"code": "daemon_start_cancelled", "status": 503,
                         "error": "its caller's deadline passed: nothing starts for it"}
        assert born == [] and chokepoint.recorded == []
    else:
        assert reply == {"ok": True} and born == [["svc"]] and len(chokepoint.recorded) == 1


def test_an_updates_fence_waits_for_accepted_starts_then_ends_the_kept_job(monkeypatch):
    stops = []
    monkeypatch.setattr(jobs, "stop_kept_job", lambda deadline, *, within_deadline: stops.append((deadline, within_deadline)))
    monkeypatch.setattr(worker_starts, "_FENCE_SEC", 0.05)
    worker_starts._COUNT[0] = 1
    assert worker_starts.fence_kept_starts() == ["kept_start_in_flight"] and stops == []

    def answered():
        time.sleep(0.05)
        with worker_starts._INFLIGHT:
            worker_starts._COUNT[0] = 0
            worker_starts._INFLIGHT.notify_all()

    monkeypatch.setattr(worker_starts, "_FENCE_SEC", 5.0)
    thread = threading.Thread(target=answered)
    thread.start()
    try:
        assert worker_starts.fence_kept_starts() == [] and len(stops) == 1 and stops[0][1] is True
    finally:
        thread.join(5)
    monkeypatch.setattr(jobs, "stop_kept_job", lambda *a, **k: {"state": "unconfirmed", "error": "a member runs"})
    assert worker_starts.fence_kept_starts() == ["kept_services:unconfirmed: a member runs"]


def test_update_does_not_request_a_kept_stop_if_the_last_reply_used_its_entire_window(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(worker_starts, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(jobs, "stop_kept_job", lambda *a, **k: pytest.fail("no budget for a pre-signal census"))

    def wait_for(predicate, timeout):
        assert timeout == worker_starts._FENCE_SEC
        clock[0] += timeout
        return True  # the condition became true, but there is no time left to start another operation

    monkeypatch.setattr(worker_starts._INFLIGHT, "wait_for", wait_for)
    assert "stop window ended" in worker_starts.fence_kept_starts()[0]


class _ServerEnd:
    """The server's end of a worker's pipe: the worker exits once it has asked everything."""

    def __init__(self, proc, *requests, send_error=None):
        self.proc, self.requests, self.send_error, self.sent, self.closed = proc, list(requests), send_error, [], 0

    def poll(self, timeout):
        if not self.requests:
            self.proc.exitcode = 0
        return bool(self.requests)

    def recv_bytes(self, maxlength):
        return json.dumps(self.requests.pop(0)).encode()

    def send_bytes(self, payload):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(json.loads(payload))

    def close(self):
        self.closed += 1


def test_the_server_answers_its_worker_until_it_exits_and_withdraws_an_answer_that_never_arrived(pool, monkeypatch):
    withdrawn = []
    monkeypatch.setattr(worker_starts, "_withdraw", lambda proc, reply: withdrawn.append(reply))
    monkeypatch.setattr(worker_starts, "_OPS", {"echo": lambda proc, source, request: {"ok": True, "handle": 5}})
    request = {"rid": "r1", "op": "echo", "task_id": "task-a", "generation": "g1"}
    end = _ServerEnd(pool.proc, request, dict(request))
    worker_starts._serve(pool.proc, end)
    assert end.sent == [{"rid": "r1", "ok": True, "unborn": True, "handle": 5},
                        {"rid": "r1", "ok": False, "unborn": True, "error": "replayed request"}]
    assert end.closed == 1 and withdrawn == [] and pool.proc.exitcode == 0
    pool.proc.exitcode = None
    broken = _ServerEnd(pool.proc, {**request, "rid": "r2"}, send_error=BrokenPipeError())
    worker_starts._serve(pool.proc, broken)
    assert withdrawn == [{"rid": "r2", "ok": True, "unborn": True, "handle": 5}] and broken.closed == 1

    class Refused:
        def __init__(self, **options):
            pass

        def start(self):
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(worker_starts, "threading", SimpleNamespace(Thread=Refused))
    lost = _ServerEnd(pool.proc)
    with pytest.raises(RuntimeError, match="new thread"):
        worker_starts.serve(pool.proc, lost)
    assert lost.closed == 1


def test_handles_cross_only_with_the_access_each_side_needs(monkeypatch, native_guard):
    """The worker's log comes here only as the regular file it named: a handle value it closed and reused for another
    file, or for a pipe, is refused and closed. The handle lent back waits and reads an exit, never ends the service;
    an answer that never arrived takes its handle back and ends its start."""
    events, closed = [], []
    winapi = sys.modules["_winapi"]
    for name, value in (("DUPLICATE_CLOSE_SOURCE", 1), ("DUPLICATE_SAME_ACCESS", 2), ("GetCurrentProcess", lambda: -1),
                        ("DuplicateHandle", lambda *args: events.append(("dup", *args)) or 44),
                        ("CloseHandle", lambda handle: events.append(("close", handle)))):
        monkeypatch.setattr(winapi, name, value, raising=False)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=lambda handle, flags: handle + 100))
    infos = [SimpleNamespace(st_mode=mode, st_dev=1, st_ino=ino) for mode, ino in (
        (0o100644, 2), (0o100644, 3), (0o010644, 2))]  # the named file, another file, then a pipe
    monkeypatch.setattr(jobs, "os", SimpleNamespace(O_WRONLY=os.O_WRONLY, close=closed.append, path=os.path,
                                                    fstat=lambda fd: infos.pop(0)))
    monkeypatch.setattr(jobs, "stop_launch", lambda launch, timeout: events.append(("stop", launch, timeout)))
    proc = SimpleNamespace(sentinel=900)
    assert jobs.open_log(proc.sentinel, 1005, [1, 2]) == 144 and events == [("dup", 900, 1005, -1, 0, False, 2)]
    for _ in range(2):
        with pytest.raises(ValueError, match="not the regular file its worker named"):
            jobs.open_log(proc.sentinel, 1005, [1, 2])
    assert closed == [144, 144] and infos == []
    del events[:]
    assert jobs.lend_handle(proc.sentinel, 55) == 44
    assert events == [("dup", -1, 55, 900, 0x00101000, False, 0)] and not jobs._LIMITED & 0x0001
    del events[:]
    worker_starts._withdraw(proc, {"ok": False, "error": "refused"})
    worker_starts._withdraw(proc, {"handle": True, "launch": _LAUNCH})
    assert events == []
    worker_starts._withdraw(proc, {"ok": True, "handle": 5, "launch": _LAUNCH})
    assert events == [("dup", 900, 5, -1, 0, False, 3), ("close", 44), ("stop", _LAUNCH, 5.0)]


# --- the chokepoint's accounting -----------------------------------------------------------------------------------

@pytest.fixture
def chokepoint(monkeypatch, tmp_path, native_guard):
    """``spawn_supervised`` over a fake duty, Pause gate and launch rule: what ran in the gate, what was confirmed."""
    from ouroboros import launch_custody, process_custody

    world = SimpleNamespace(events=[], pause=None, popen=None, confirmed=0, recorded=[], waits=[])

    def external_handoff(kind):
        def confirmed():
            world.confirmed += 1

        confirmed.receipt = ("/drive", "task-a", "op-1", "token-1")
        return confirmed

    @contextlib.contextmanager
    def operation_start(source=None, wait=True):
        world.events.append("gate")
        world.waits.append(wait)
        if world.pause is not None:
            raise world.pause
        yield
        world.events.append("ungate")

    monkeypatch.setattr(tool_custody, "external_handoff", external_handoff)
    monkeypatch.setattr(owner_pause, "operation_start", operation_start)
    monkeypatch.setattr(launch_custody, "worker_job_popen", lambda purpose, scope, marker, receipt: world.popen)
    monkeypatch.setattr(process_custody, "record_process", lambda root, **row: world.recorded.append(row) or {"r": 1})
    world.spawn = lambda **options: process_custody.spawn_supervised(
        ["svc"], drive_root=tmp_path, purpose="service:web", scope="session", owner_task_id="task-a",
        new_process_group=False, scope_marker=_MARKER, **options)
    return world


@pytest.mark.parametrize("gated", [True, False], ids=["server-start", "local-start"])
def test_a_start_its_server_answers_is_awaited_off_the_gate_a_local_one_inside_it(chokepoint, gated):
    class Child:
        pid = 4242

    def popen(cmd, **options):
        chokepoint.events.append("popen")
        child = Child()
        if gated:
            child._ouroboros_custody = {"pid": 4242}  # in its server's custody already
        return child

    popen.gates_itself = gated
    chokepoint.popen = popen
    proc = chokepoint.spawn(start_source=SimpleNamespace(admit=lambda: chokepoint.events.append("admit")))
    order = ["gate", "admit", "ungate", "popen"] if gated else ["gate", "admit", "popen", "ungate"]
    assert chokepoint.events == order
    assert len(chokepoint.recorded) == (0 if gated else 1) and chokepoint.confirmed == 1
    assert proc._ouroboros_custody == ({"pid": 4242} if gated else {"r": 1})


@pytest.mark.parametrize("failure, confirmed", [
    ("pause-at-gate", 1), ("refused-at-admit", 1), ("server-refused", 1), ("server-paused", 0), ("unknown", 0)])
def test_a_supervised_start_discharges_its_duty_only_when_nothing_of_it_can_run(chokepoint, failure, confirmed):
    """A server's refusal is unborn; its Pause answer was already discharged there; a lost or failed answer stays
    owed. A Pause keeps its typed result, never stamped as a start that did not run."""
    errors = {"server-refused": worker_starts._unborn("its server did not start it"), "unknown": RuntimeError("lost"),
              "server-paused": owner_pause.OwnerPauseRefused("owner_paused", held=True)}

    def popen(cmd, **options):
        chokepoint.events.append("popen")
        raise errors[failure]

    def admit():
        if failure == "refused-at-admit":
            raise worker_starts._unborn("its task no longer holds this worker")

    popen.gates_itself = True
    chokepoint.popen = popen
    if failure == "pause-at-gate":
        chokepoint.pause = owner_pause.OwnerPauseRefused("owner_paused", held=True)
    with pytest.raises((OSError, owner_pause.OwnerPauseRefused, RuntimeError)) as failed:
        chokepoint.spawn(start_source=SimpleNamespace(admit=admit))
    assert chokepoint.confirmed == confirmed and ("popen" in chokepoint.events) == (failure in errors)
    if isinstance(failed.value, owner_pause.OwnerPauseRefused):
        assert not hasattr(failed.value, "process_not_started")


@pytest.mark.parametrize("plain, failure, confirmed", [
    (False, "unborn", 1), (False, "os", 0), (False, "runtime", 0), (True, "os", 1), (True, "runtime", 0)],
    ids=["boundary-refused", "boundary-os", "boundary-unknown", "plain-os", "plain-unknown"])
def test_a_local_start_raised_from_inside_its_popen_stays_owed_unless_that_popen_proved_it_unborn(
        chokepoint, monkeypatch, plain, failure, confirmed):
    """A start born in this process is attempted before its Popen is called, so a raise from inside that call may
    follow a birth: only its creation boundary's own word (``process_not_started``, as ``kept_popen`` refuses) or
    plain Popen's OS refusal discharges its duty."""
    errors = {"unborn": worker_starts._unborn("no kept-services Job can be created here"),
              "os": FileNotFoundError("no such program"), "runtime": RuntimeError("after its creation")}

    def popen(cmd, **options):
        chokepoint.events.append("popen")
        raise errors[failure]

    if plain:
        monkeypatch.setattr(subprocess, "Popen", popen)
    else:
        chokepoint.popen = popen
    with pytest.raises((OSError, RuntimeError)):
        chokepoint.spawn(start_source=SimpleNamespace(admit=lambda: chokepoint.events.append("admit")))
    assert chokepoint.events == ["gate", "admit", "popen"] and chokepoint.confirmed == confirmed
    assert chokepoint.recorded == []


@pytest.mark.parametrize("send_error", [None, BrokenPipeError()], ids=["never-sent", "send-failed"])
def test_a_routed_start_never_sent_is_discharged_and_one_whose_send_failed_stays_owed_and_is_not_asked_again(
        chokepoint, kept_start_popen, monkeypatch, send_error):
    """Through the chokepoint: a request its worker never began to send proves nothing started; one whose send
    raised may have reached its server, which may start it, so its duty stays owed and nothing is asked again."""
    pipe = _worker(monkeypatch, _reply(ok=True), send_error=send_error)
    unsent = pipe.closed = send_error is None
    chokepoint.popen = kept_start_popen
    with pytest.raises((OSError, RuntimeError)) as failed:
        chokepoint.spawn(cwd="/work", env={"A": "1"}, stdout=_LOG, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    assert chokepoint.confirmed == (1 if unsent else 0) and pipe.sends == (0 if unsent else 1) and pipe.sent == []
    assert (getattr(failed.value, "process_not_started", None) is True) is unsent
    assert chokepoint.events == ["gate", "ungate"] and chokepoint.recorded == []


def test_a_kept_launch_whose_custody_fails_is_ended_by_its_own_job_never_a_tree_walk(chokepoint, monkeypatch):
    from ouroboros import process_custody

    stops = []

    class Launch:
        pid = 4244

        def __init__(self):
            self._ouroboros_launch_stop = True

        def stop_launch(self, timeout):
            stops.append(timeout)
            return True

    def refused(root, **row):
        raise OSError("ledger full")

    chokepoint.popen = lambda cmd, **options: Launch()
    monkeypatch.setattr(process_custody, "record_process", refused)
    monkeypatch.setattr(process_custody, "kill_process_tree", lambda proc: stops.append("tree"))
    with pytest.raises(RuntimeError, match="durable custody"):
        chokepoint.spawn()
    assert stops == [5.0] and chokepoint.confirmed == 1


def _born_then_refused() -> OSError:
    """What ``_ContainedPopen`` raises for a child created but never resumed: its boundary's word that it exists."""
    error = OSError("tracked child 4245 could not be resumed; its end was requested before it ran")
    error.process_not_started = False
    return error


@pytest.mark.parametrize("failure, confirmed", [("admit", 1), ("os", 1), ("type", 0), ("runtime", 0), ("born", 0)])
def test_a_command_start_stays_owed_unless_its_popen_proved_it_unborn(chokepoint, monkeypatch, failure, confirmed):
    """``workspace_executor._handed_off_popen`` and ``shell_process._tracked_subprocess_run``: an error after the
    Popen began, other than its own OS refusal, may follow a birth, so its duty stays owed; a creation boundary's own
    word that a process exists is kept as it said it, never rewritten as a refusal."""
    from ouroboros import workspace_executor
    from ouroboros.tools import shell_process

    errors = {"os": FileNotFoundError("no such program"), "type": TypeError("bad argument"),
              "runtime": RuntimeError("after its creation"), "born": _born_then_refused()}

    def popen(cmd, **options):
        raise errors[failure]

    def admit():
        if failure == "admit":
            raise TimeoutError("its deadline passed")

    monkeypatch.setattr(subprocess, "Popen", popen)
    with pytest.raises((OSError, TypeError, RuntimeError)) as failed:
        workspace_executor._handed_off_popen("workspace_process", ["git", "status"], admit=admit)
    assert chokepoint.confirmed == confirmed
    assert getattr(failed.value, "process_not_started", None) is {"os": True, "born": False}.get(failure)
    if failure != "admit":
        monkeypatch.setattr(shell_process, "contained_popen", lambda popen_cls, cmd, **options: popen(cmd))
        with pytest.raises((OSError, TypeError, RuntimeError)):
            shell_process._tracked_subprocess_run(["git", "status"], text=True)
        assert chokepoint.confirmed == 2 * confirmed


@pytest.mark.parametrize("statement", [True, None, False], ids=["refused", "plain-os", "born"])
@pytest.mark.parametrize("producer", ["work_domain", "extension", "skill"])
def test_a_tracked_start_its_boundary_says_was_born_stays_owed_and_is_never_reported_unborn(
        chokepoint, monkeypatch, tmp_path, producer, statement):
    """``work_domain.run_in_work``, an extension child and a skill script start through ``contained_popen``. A child
    it created but could not resume raises with ``process_not_started`` False: it existed, so its duty stays owed,
    its launch's record stays for settlement, no pre-exec cause is published and an extension call records its
    dispatch. Its own refusal, or plain Popen's OS refusal, still proves nothing was born."""
    from ouroboros import execution_domain, work_domain
    from ouroboros import extension_process_runner as runner
    from ouroboros.tools import shell_process, skill_exec

    error = _born_then_refused() if statement is False else OSError("refused before its creation")
    if statement:
        error.process_not_started = True
    abandoned, facts = [], []

    def contained_popen(popen_cls, *args, **options):
        raise error

    launch = SimpleNamespace(argv=["docker", "exec", "work"], env={}, require_cli=lambda: None, adopt=lambda: None,
                             abandon=lambda: abandoned.append(producer))

    def start_extension():
        with runner._child_process({"skill_name": "probe"}, skill_dir=tmp_path, drive_root=tmp_path,
                                   repo_dir=tmp_path, env={}):
            pytest.fail("its start raised")

    if producer == "work_domain":
        monkeypatch.setattr(execution_domain, "attached_launch", lambda *args: launch)
        monkeypatch.setattr(shell_process, "contained_popen", contained_popen)
        start = lambda: work_domain.run_in_work(["true"])  # noqa: E731
    elif producer == "extension":
        monkeypatch.setattr(runner, "contained_popen", contained_popen)
        start = start_extension
    else:
        monkeypatch.setattr(skill_exec, "_attached", lambda cmd, cwd, env: launch)
        monkeypatch.setattr(skill_exec, "contained_popen", contained_popen)
        monkeypatch.setattr(skill_exec, "_publish_process_facts", lambda **fields: facts.append(fields))
        start = lambda: skill_exec._run_skill_subprocess(  # noqa: E731
            ["true"], cwd=str(tmp_path), env={}, timeout_sec=5, stdout_cap=64, stderr_cap=64)
    with pytest.raises(OSError) as failed:
        start()
    unborn = statement is not False
    assert failed.value is error and chokepoint.confirmed == (1 if unborn else 0)
    assert abandoned == ([producer] if unborn and producer != "extension" else [])
    assert [fact["pre_exec_failure"] for fact in facts] == (["OSError"] if unborn and producer == "skill" else [])
    if producer == "extension":
        assert runner.extension_child_was_spawned(error) is not unborn
        assert not list((runner.skill_state_dir(tmp_path, "probe") / "extension_calls").iterdir())


@pytest.mark.parametrize("inside", [True, False], ids=["gated-worker", "server"])
def test_a_callers_own_suspended_start_keeps_its_flags_and_only_that_caller_resumes_it(monkeypatch, tmp_path,
                                                                                       native_guard, inside):
    """Peer SSH (``peer_ssh_exec``) is neither a server start nor wrapped: its plain Popen keeps the caller's suspended
    creation flags, and its own ``on_spawn`` (its Job, then its one resume) runs before custody I/O, inside a gated
    worker, whose strict Job already holds it, as in the server. Nothing of it is asked of a server."""
    from ouroboros import platform_layer, process_custody
    from ouroboros.peer_ssh_exec import CUSTODY_PURPOSE_PREFIX

    pipe, steps = _Pipe(), []
    flags = platform_layer.WINDOWS_CREATE_SUSPENDED | 0x200

    class Child:
        pid = 4243

    def popen(cmd, **options):
        steps.append(("popen", options["creationflags"]))
        return Child()

    monkeypatch.setattr(jobs, "_ENTERED", [pipe] if inside else [])
    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(owner_pause, "operation_start", lambda source=None, wait=True: contextlib.nullcontext())
    monkeypatch.setattr(tool_custody, "external_handoff", lambda kind: lambda: steps.append("confirmed"))
    monkeypatch.setattr(process_custody, "record_process", lambda root, **row: steps.append("ledgered") or {"r": 1})
    proc = process_custody.spawn_supervised(
        ["ssh"], drive_root=tmp_path, purpose=f"{CUSTODY_PURPOSE_PREFIX}0123456789abcdef", scope="session",
        new_process_group=False, creationflags=flags, on_spawn=lambda child: steps.append("contained-then-resumed"))
    assert steps == [("popen", flags), "contained-then-resumed", "ledgered", "confirmed"]
    assert proc._ouroboros_custody == {"r": 1} and pipe.sent == []


# --- what a gated worker asks its server, by caller --------------------------------------------------------------

class _Latched(Exception):
    """The manager's own path: its latch read, reached only outside a gated worker."""


@pytest.fixture
def manager(monkeypatch):
    """The owned engine's manager with no live engine and no startup in progress: anything past its server's ask in
    a gated worker (runtime preparation, a spawn) fails the test."""
    from ouroboros import claudexor_daemon as owned
    from ouroboros import claudexor_runtime

    daemon, asks = owned.OwnedClaudexorDaemon(), []

    def never(*args, **kwargs):
        raise AssertionError("a gated worker neither prepares nor starts an engine")

    def latched():
        raise _Latched()

    monkeypatch.setattr(owned, "attach_home", lambda: None)
    monkeypatch.setattr(owned, "run_cap_from_env", lambda: None)
    monkeypatch.setattr(owned, "verify_owned_home", lambda **_kw: "")
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=None))
    monkeypatch.setattr(owned.served_runtime, "select_daemon_runtime", never)
    monkeypatch.setattr(daemon, "_spawn", never)
    monkeypatch.setattr(daemon, "_refuse_latched_spawn", latched)
    monkeypatch.setattr(daemon, "_classify_liveness", lambda **_kw: (None, "absent", ""))
    monkeypatch.setattr(daemon, "_startup_pids", lambda: set())
    monkeypatch.setattr(daemon, "_wait_for_start", lambda generation, wait: ("joined", generation, wait))
    real = worker_starts.ensure_server_engine
    monkeypatch.setattr(worker_starts, "ensure_server_engine", lambda wait, attach: asks.append((wait, attach)) or 7.5)
    return SimpleNamespace(daemon=daemon, asks=asks, real=real)


def test_a_gated_workers_cold_engine_start_is_its_servers_and_it_joins_what_is_left_of_that_wait(manager,
                                                                                                monkeypatch):
    """Its server is asked with the caller's wait (or the default) and the attaching caller's allowance; the join
    gets only the seconds that one deadline has left (``ensure_server_engine``), never a second full wait."""
    from ouroboros import claudexor_daemon as owned

    with pytest.raises(_Latched):  # outside a gated worker the manager's own path runs, unchanged
        manager.daemon.ensure_running(startup_wait_sec=20)
    monkeypatch.setattr(jobs, "_ENTERED", ["pipe"])
    assert manager.daemon.ensure_running(startup_wait_sec=20) == ("joined", 0, 7.5)
    assert manager.daemon.ensure_running() == ("joined", 0, 7.5)
    attach = manager.daemon._attach
    assert manager.asks == [(20, attach), (owned._SPAWN_WAIT_SEC, attach)]
    monkeypatch.setattr(jobs, "_ENTERED", [])
    monkeypatch.setattr(worker_starts, "ensure_server_engine", manager.real)
    monkeypatch.setenv(worker_starts.ATTACH_ONLY_ENV, "1")  # that worker's vision child: it only attaches
    with pytest.raises(ClaudexorUnavailable) as attach_only:
        manager.daemon.ensure_running(startup_wait_sec=20)
    assert attach_only.value.code == "attach_only_engine" and len(manager.asks) == 2


def test_a_servers_engine_start_for_a_worker_holds_that_callers_deadline_for_each_probe_and_wait(manager,
                                                                                                 monkeypatch):
    """``ensure_running(deadline=)``: for that one call on the server's thread, the worker's caller's deadline bounds
    each probe and wait as an attaching caller's does (``_classify_liveness``, ``_wait_for_start``); it is gone after
    the call, whatever the call raised."""
    from ouroboros import claudexor_daemon as owned

    daemon, seen = manager.daemon, []
    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: 100.0))

    def probe(**_kw):
        seen.append(("probe", daemon._attach.deadline))
        return None, "absent", ""

    def join(generation, wait):
        seen.append(("join", daemon._attach.deadline))
        if len(seen) > 2:
            raise ClaudexorUnavailable("daemon_starting", "still starting", status_code=503)
        return "joined"

    monkeypatch.setattr(daemon, "_classify_liveness", probe)
    monkeypatch.setattr(daemon, "_startup_pids", lambda: {4247})  # a start in progress: this call joins it
    monkeypatch.setattr(daemon, "_wait_for_start", join)
    assert daemon.ensure_running(startup_wait_sec=5, deadline=123.0) == "joined"
    with pytest.raises(ClaudexorUnavailable):
        daemon.ensure_running(startup_wait_sec=5, deadline=124.0)
    assert seen == [("probe", 123.0), ("join", 123.0), ("probe", 124.0), ("join", 124.0)]
    assert daemon._attach.deadline is None


def test_a_forwarded_engine_never_probes_if_descriptor_preparation_spends_the_allowance(manager, native_guard,
                                                                                        monkeypatch):
    from ouroboros import claudexor_daemon as owned
    from ouroboros.gateways import claudexor

    clock, closed = [100.0], []

    def discover(path):
        clock[0] = 101.0
        return object()

    def gateway(endpoint):
        return SimpleNamespace(close=lambda: closed.append(endpoint), handshake=lambda **kw: pytest.fail("late probe"))

    daemon = manager.daemon
    monkeypatch.setattr(daemon, "_classify_liveness", owned.OwnedClaudexorDaemon._classify_liveness.__get__(daemon))
    monkeypatch.setattr(owned, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(owned, "owned_daemon_provisioned", lambda: True)
    monkeypatch.setattr(claudexor, "discover_daemon_at", discover)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", gateway)
    with pytest.raises(ClaudexorUnavailable) as expired:
        daemon.ensure_running(deadline=101.0, startup_wait_sec=0)
    assert expired.value.code == "daemon_startup_unknown" and len(closed) == 1


def test_an_attaching_caller_rejoins_a_start_still_starting_but_never_re_asks_an_unknown_one(manager, monkeypatch):
    """Through the attaching caller (``ensure_owned_gateway``): its server's 'still starting' is asked again within
    that caller's own allowance, the same deadline crossing each time; an answer lost once its request left is
    ``daemon_startup_unknown`` and ends the call, so a start that may run is never asked for twice."""
    from ouroboros import claudexor_daemon as owned
    from ouroboros import delegate_recovery

    starting = _reply(code="daemon_starting", error="still starting", status=503)
    pipe = _worker(monkeypatch, starting, starting, EOFError())
    monkeypatch.setattr(worker_starts, "ensure_server_engine", manager.real)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: manager.daemon)
    monkeypatch.setattr(owned, "_caller_allowance", lambda: 30.0)
    monkeypatch.setattr(owned, "_ADMISSION_POLL_SEC", 0.01)
    monkeypatch.setattr(delegate_recovery, "owner_restart_in_progress", lambda root: False)
    with pytest.raises(ClaudexorUnavailable) as unknown:
        owned.ensure_owned_gateway()
    assert unknown.value.code == "daemon_startup_unknown" and pipe.sends == 3 and pipe.answers == []
    deadlines = {request["deadline"] for request in pipe.sent}
    assert len(deadlines) == 1 and None not in deadlines, "one caller's deadline, never a fresh window per ask"
    assert manager.daemon._attach.deadline is None


def test_a_gated_workers_remote_tunnel_is_its_servers_and_taken_only_on_this_binding(monkeypatch):
    from ouroboros import remote_engines

    def never(*args, **kwargs):
        raise AssertionError("a gated worker opens no forward of its own")

    row = {"name": "gpu", "ssh_host": "gpu.example", "engine_home": "/srv/engine"}
    live = {"ssh_host": "gpu.example", "engine_home": "/srv/engine", "store": "s", "principal": "p"}
    reads, asks = [], []
    fresh = [dict(row)]
    monkeypatch.setattr(remote_engines, "engine_connection", lambda name, settings=None, *, new_work=True: dict(row))
    monkeypatch.setattr(remote_engines, "_forwarded_row", lambda name, new_work: fresh[0])
    monkeypatch.setattr(remote_engines, "published", lambda name, root=None: reads.pop(0))
    monkeypatch.setattr(remote_engines, "_alive", lambda current: True)
    monkeypatch.setattr(remote_engines, "_tunnel_dir", never)
    monkeypatch.setattr(worker_starts, "ensure_server_tunnel",
                        lambda name, new_work, binding, **kw: asks.append((name, new_work, binding)))
    monkeypatch.setattr(jobs, "_ENTERED", ["pipe"])
    reads[:] = [None, live]
    read = ("gpu.example", "/srv/engine")  # the binding this worker read, which its server's row must still name
    assert remote_engines.tunnel("gpu", new_work=False) == live and asks == [("gpu", False, read)]
    reads[:] = [None, {**live, "ssh_host": "elsewhere"}]
    with pytest.raises(ClaudexorUnavailable) as repointed:
        remote_engines.tunnel("gpu")
    assert repointed.value.code == "remote_engine_offline" and asks[-1] == ("gpu", True, read)
    reads[:] = [None]
    with pytest.raises(ClaudexorUnavailable, match="this path opens none"):
        remote_engines.tunnel("gpu", attach=False)  # a terminal path asks nobody to open one
    assert len(asks) == 2 and reads == []
    reads[:] = [None, live]
    fresh[0] = {**row, "ssh_host": "moved.example"}
    with pytest.raises(ClaudexorUnavailable) as changed_after_reply:
        remote_engines.tunnel("gpu")
    assert changed_after_reply.value.code == "remote_engine_changed"
    monkeypatch.setattr(jobs, "_ENTERED", [])
    monkeypatch.setenv(worker_starts.ATTACH_ONLY_ENV, "1")
    reads[:] = [None, live]
    assert remote_engines.tunnel("gpu") == live and len(asks) == 3 and reads == []


def test_forwarded_tunnel_uses_current_settings_and_does_not_resurrect_a_row_on_read_failure(monkeypatch, tmp_path):
    from ouroboros import config, remote_engines

    path = tmp_path / "settings.json"
    monkeypatch.setattr(config, "SETTINGS_PATH", path)
    key = remote_engines.ENGINE_CONNECTIONS_KEY
    row = {"name": "gpu", "ssh_host": "gpu.example", "enabled": False}
    monkeypatch.setenv(key, json.dumps([row]))
    path.write_text("{}")
    assert remote_engines._forwarded_row("gpu", False)["ssh_host"] == "gpu.example"  # authorized launch input
    path.write_text(json.dumps({key: [{**row, "ssh_host": "moved.example"}]}))
    assert remote_engines._forwarded_row("gpu", False)["ssh_host"] == "moved.example"
    with pytest.raises(ClaudexorUnavailable) as disabled:
        remote_engines._forwarded_row("gpu", True)
    assert disabled.value.code == "remote_engine_disabled"
    path.write_text("{")
    with pytest.raises(ClaudexorUnavailable) as unknown:
        remote_engines._forwarded_row("gpu", False)
    assert unknown.value.code == "remote_engine_settings_unavailable" and "gpu.example" not in str(unknown.value)


@pytest.mark.parametrize("case", ["worker-read-another", "re-pointed-while-waiting", "re-pointed-after-that-check",
                                  "unchanged", "refused-at-birth"])
def test_a_servers_tunnel_stops_and_opens_nothing_for_a_read_its_row_no_longer_names(monkeypatch, tmp_path, case):
    """A worker's request whose binding the server's row no longer names, or an attach whose row was re-pointed while
    it waited for the connection's lock, is refused before the earlier forward is stopped or another opened: an earlier
    read never replaces a tunnel of another destination. One re-pointed after that check, while the earlier forward
    stopped, opens nothing for its old read: the session's launch reads the row again (``_open_tunnel``). An unchanged
    row attaches, its start's source reaching the forward's birth, where a refusal is noted as what ended the
    attach."""
    from ouroboros import platform_layer, remote_engines

    rows, acts, source = [{"name": "gpu", "ssh_host": "gpu.example", "engine_home": "/srv/engine"}], [], object()

    def acquire(path, **options):
        acts.append("lock")
        if case == "re-pointed-while-waiting":
            rows[0] = {**rows[0], "ssh_host": "moved.example"}
        return "held"

    def open_tunnel(row, still, start_source, within):
        still("any earlier tunnel was stopped and none was opened")  # as at its session's launch
        acts.append(("open", row["ssh_host"], start_source))
        if case == "refused-at-birth":
            raise worker_starts._unborn("its task was stopped: nothing more starts for it")
        return {"engine_version": "1", "store": "s"}

    monkeypatch.setattr(remote_engines, "engine_connection", lambda name, settings=None, *, new_work=True: rows[0])
    monkeypatch.setattr(remote_engines, "_forwarded_row", lambda name, new_work: rows[0])
    monkeypatch.setattr(remote_engines, "published", lambda name, root=None: None)
    monkeypatch.setattr(remote_engines, "_tunnel_dir", lambda name, root=None: tmp_path / name)
    monkeypatch.setattr(remote_engines, "_STATUS", {})
    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire)
    monkeypatch.setattr(platform_layer, "release_exclusive_file_lock", lambda path, held: acts.append("unlock"))

    def stop_tunnel(name, **options):
        acts.append("stop")
        if case == "re-pointed-after-that-check":  # a save lands while the earlier forward stops
            rows[0] = {**rows[0], "ssh_host": "moved.example"}
        return {}

    monkeypatch.setattr(remote_engines, "_stop_tunnel", stop_tunnel)
    monkeypatch.setattr(remote_engines, "_stop_refusal", lambda name, outcome, *, reason: None)
    monkeypatch.setattr(remote_engines, "_unpublish", lambda name, root=None, **options: acts.append("unpublish") or True)
    monkeypatch.setattr(remote_engines, "_open_tunnel", open_tunnel)
    binding = ["elsewhere.example" if case == "worker-read-another" else "gpu.example", "/srv/engine"]
    if case == "unchanged":
        assert remote_engines.tunnel("gpu", binding=binding, start_source=source) == {"engine_version": "1",
                                                                                     "store": "s"}
        assert acts == ["lock", "stop", "unpublish", ("open", "gpu.example", source), "unlock"]
        assert remote_engines._STATUS["gpu"]["state"] == "connected"
        return
    with pytest.raises((ClaudexorUnavailable, OSError)) as refused:
        remote_engines.tunnel("gpu", binding=binding, start_source=source)
    if case == "refused-at-birth":
        assert refused.value.process_not_started is True
        assert acts == ["lock", "stop", "unpublish", ("open", "gpu.example", source), "unlock"]
        assert {key: remote_engines._STATUS["gpu"][key] for key in ("state", "code")} == {"state": "failed",
                                                                                          "code": "OSError"}
        return
    if case == "re-pointed-after-that-check":
        assert refused.value.code == "remote_engine_changed" and "none was opened" in str(refused.value)
        assert acts == ["lock", "stop", "unpublish", "unlock"], "the earlier forward stopped, none opened for it"
        assert {key: remote_engines._STATUS["gpu"][key] for key in ("state", "code")} == {
            "state": "failed", "code": "remote_engine_changed"}
        return
    assert refused.value.code == "remote_engine_changed" and remote_engines._STATUS == {}
    assert acts == ([] if case == "worker-read-another" else ["lock", "unlock"]), "nothing stopped, nothing opened"


@pytest.mark.parametrize("op", ["engine", "tunnel"])
@pytest.mark.parametrize("when", ["prepared", "at-birth"])
def test_prepared_owner_restart_refuses_forwarded_birth_but_not_kept_stop(pool, chokepoint, monkeypatch, op, when):
    import multiprocessing

    from ouroboros import claudexor_daemon, launch_custody, remote_engines, server_restart

    restart, prepares = threading.Event(), []
    monkeypatch.setattr(multiprocessing, "parent_process", lambda: None)
    monkeypatch.setattr(server_restart, "DATA_DIR", pool.drive)
    monkeypatch.setattr(server_restart, "_OWNER_STOP_BEGAN", restart)

    def prepare(*args, start_source, **kwargs):
        prepares.append(op)
        restart.set()  # the manual door prepared before _stop_owned_work reached this worker
        chokepoint.spawn(start_source=start_source)

    if when == "prepared":
        restart.set()
    chokepoint.popen = lambda *args, **kwargs: pytest.fail("a prepared Restart must prevent birth")
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda: SimpleNamespace(ensure_running=prepare))
    monkeypatch.setattr(remote_engines, "tunnel", prepare)
    monkeypatch.setattr(launch_custody, "stop_kept_service", lambda *args, **kwargs: {"outcome": "stopped"})

    def answer(operation, **fields):
        frame = {"op": operation, "rid": "test", "task_id": "task-a", "generation": "g1", **fields}
        return worker_starts._answer(pool.proc, json.dumps(frame).encode(), set())

    reply = answer(op, name="gpu", binding=["gpu.example", "/srv/engine"], wait=5)
    assert reply["code"] == ("daemon_start_cancelled" if op == "engine" else "remote_engine_offline")
    assert reply["unborn"] and "its server is restarting" in reply["error"] and not chokepoint.recorded
    assert prepares == ([] if when == "prepared" else [op]) and chokepoint.confirmed == int(when == "at-birth")
    assert answer("kept_stop", launch=_LAUNCH)["receipt"] == {"outcome": "stopped"}


@pytest.mark.parametrize("changed", ["at-its-launch", "before-forward", "before-it-is-published", "provisional-write",
                                     "after-its-handshake", "final-write", "stop-unconfirmed", "unpublish-unconfirmed",
                                     "store-busy", "store-busy-stop-unconfirmed", "never"])
def test_a_tunnel_session_is_launched_and_published_only_while_its_row_names_what_was_read(
    monkeypatch, tmp_path, pool, chokepoint, changed,
):
    """A save can land at the actual birth after the Stop read, during the forward's preparation, or at either write.
    Use the real supervised birth admission with a fake native spawn; nothing calls SSH or opens a network port."""
    from ouroboros import config, install_identity, platform_layer, remote_engines, store, utils

    events, writes, reasons, exited = [], [], [], []
    rows = [{"name": "gpu", "ssh_host": "gpu.example", "engine_home": "/srv/engine"}]
    control = tmp_path / "control"
    control.touch()
    source = worker_starts._source(pool.proc, pool.task, "g1")
    source.admission_wait = False
    refusal = remote_engines._unavailable("remote_engine_stop_unconfirmed", "its stop is not confirmed")
    busy = store.StoreBusy("test launch admission contention", reason="contention")
    stop_unknown = changed in {"stop-unconfirmed", "store-busy-stop-unconfirmed"}

    def within(limit):
        if changed.startswith("store-busy") and events == [("spawn", "gpu.example")]:
            # The real check takes operation_start(wait=False), which can raise this StoreBusy.
            source.check_active()
        return limit

    def move():
        rows[0] = {**rows[0], "ssh_host": "moved.example"}

    def still(done):
        remote_engines._bound("gpu", rows[0], ("gpu.example", "/srv/engine"), done)

    def stop_read(*args):
        if changed == "at-its-launch":
            move()
        return ""

    def popen(argv, **options):
        assert options["creationflags"] == getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200)
        events.append(("spawn", argv[-1]))
        return SimpleNamespace(pid=4242, poll=lambda: 0 if exited else None)

    def run_tracked(argv, *, before_spawn=None, **options):
        if argv[0] == "forward" and changed == "before-forward":
            move()  # ``tracked_start`` has admitted its carrier and is finishing its preparation
        if before_spawn:
            before_spawn()
        events.append(argv[0])
        if argv[0] == "forward" and changed in {"before-it-is-published", "stop-unconfirmed"}:
            move()
        return SimpleNamespace(stderr=b"")

    def publish(path, value, **options):
        writes.append(dict(value))
        if changed == ("final-write" if "store" in value else "provisional-write") or (
                changed == "unpublish-unconfirmed" and "store" in value):
            move()

    def unpublish(name, **options):
        events.append("unpublish")
        if changed == "unpublish-unconfirmed":
            return False
        control.unlink()
        return True

    def stop_refusal(name, outcome, *, reason):
        reasons.append(reason)
        assert bool(outcome["unconfirmed"]) == stop_unknown
        return refusal if stop_unknown else None

    def stop_tunnel(name):
        events.append("stop")
        if not stop_unknown:
            exited.append(True)
        return {"unconfirmed": []}  # a missing ledger row alone cannot prove the held master stopped

    class Gateway:
        _store_identity, engine_version, engine_build_sha = "store-1", "1", "abc"

        def __init__(self, descriptor):
            events.append(("handshake", descriptor["port"]))

        def handshake(self, *, timeout_sec=None):
            if changed == "after-its-handshake":
                move()

        def close(self):
            pass

    chokepoint.popen = popen
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(install_identity, "require_owned_root", lambda root: root)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "_windows_breakaway_flags", lambda: pytest.fail("a tunnel must not break away"))
    monkeypatch.setattr(worker_starts, "_ended", stop_read)
    monkeypatch.setattr(utils, "atomic_write_json", publish)
    if changed.startswith("store-busy"):
        operation_start = owner_pause.operation_start

        def operation(source, *, wait=True):
            if events:  # only the first check after the supervised birth; not its admission
                assert wait is False
                raise busy
            return operation_start(source, wait=wait)

        monkeypatch.setattr(owner_pause, "operation_start", operation)
    for name, value in (("_HELD", {}), ("_tunnel_dir", lambda name, root=None: tmp_path / name),
                        ("control_path", lambda home: str(control)), ("_ssh_executable", lambda: "ssh"),
                        ("master_options", lambda path, log: []), ("master_pid", lambda stderr: 4242),
                        ("control_argv", lambda host, command, *extra: [command, *extra]), ("run_tracked", run_tracked),
                        ("logged", lambda *args, **options: b""), ("observed_host_key", lambda log, name: "host-key"),
                        ("_descriptor", lambda host, step: {"remote_token_path": "/t", "remote_host": "127.0.0.1",
                                                            "remote_port": 9}),
                        ("_token", lambda host, path, step: "token"), ("_free_port", lambda: 5555),
                        ("_write_private", lambda path, data: events.append("token")),
                        ("RemoteEngineGateway", Gateway), ("_stop_refusal", stop_refusal),
                        ("_stop_tunnel", stop_tunnel),
                        ("_unpublish", unpublish)):
        monkeypatch.setattr(remote_engines, name, value)
    session = [("spawn", "gpu.example"), "check", "forward"]
    if changed == "never":
        assert remote_engines._open_tunnel(dict(rows[0]), still, source, within)["store"] == "store-1"
        assert events == [*session, "token", ("handshake", 5555)] and reasons == []
        assert chokepoint.waits == [False] and len(chokepoint.recorded) == 1
        assert [write.get("store") for write in writes] == [None, "store-1"] and control.exists()
        return
    with pytest.raises((ClaudexorUnavailable, store.StoreBusy)) as refused:
        remote_engines._open_tunnel(dict(rows[0]), still, source, within)
    assert "gpu.example" not in str(refused.value) and "moved.example" not in str(refused.value)
    if changed.startswith("store-busy"):
        assert reasons == ["forward_not_ready"] and not writes and len(chokepoint.recorded) == 1
        assert events == [session[0], "stop"] + ([] if stop_unknown else ["unpublish"])
        assert control.exists() == stop_unknown
        assert (refused.value.__cause__ if stop_unknown else refused.value) is busy
        if stop_unknown:
            assert refused.value is refusal
        return
    if changed == "at-its-launch":
        assert refused.value.code == "remote_engine_changed" and "none was opened" in str(refused.value)
        assert events == [] and writes == [] and reasons == [] and control.exists()
        assert chokepoint.events == ["gate"] and not chokepoint.recorded
        return
    if changed == "before-forward":
        assert refused.value.code == "remote_engine_changed" and events == [*session[:-1], "stop", "unpublish"]
        assert reasons == ["forward_not_ready"] and not writes and not control.exists()
        return
    assert reasons == ["handshake_failed" if changed == "provisional-write" else "publication_failed"]
    if changed == "stop-unconfirmed":  # what may still run stays in custody, its control socket with it
        assert refused.value is refusal and events == [*session, "stop"] and writes == [] and control.exists()
        return
    if changed == "unpublish-unconfirmed":
        assert refused.value.code == "remote_engine_unpublish_unconfirmed" and control.exists()
        assert events == [*session, "token", ("handshake", 5555), "stop", "unpublish"]
        assert [write.get("store") for write in writes] == [None, "store-1"]
        return
    assert refused.value.code == "remote_engine_changed"
    assert not control.exists()
    if changed == "before-it-is-published":
        assert events == [*session, "stop", "unpublish"] and writes == []
    elif changed == "provisional-write":
        assert events == [*session, "token", "stop", "unpublish"] and len(writes) == 1
    else:
        assert events == [*session, "token", ("handshake", 5555), "stop", "unpublish"]
        assert [write.get("store") for write in writes] == ([None, "store-1"] if changed == "final-write" else [None])


@pytest.mark.parametrize("gated, subscription", [(False, True), (True, False), (True, True), ("attach-only", True)])
def test_a_gated_workers_vision_child_only_attaches_to_the_engine_its_parent_ensured(monkeypatch, native_guard, gated,
                                                                                    subscription):
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.tools import shell, vision_process

    ensured, envs = [], []
    monkeypatch.setattr(vision_process, "_ensure_engine", lambda model, use_local, **kw: ensured.append((model, use_local)))
    monkeypatch.setattr(shell, "_tracked_subprocess_run", lambda cmd, **options: envs.append(options["env"]) or
                        SimpleNamespace(stdout="", stderr="", returncode=1))
    if gated == "attach-only":
        monkeypatch.setenv(worker_starts.ATTACH_ONLY_ENV, "1")
    elif gated:
        monkeypatch.setattr(jobs, "_ENTERED", ["pipe"])
    with pytest.raises(RuntimeError) as failed:  # no terminal receipt from the fake child
        vision_process.run_vision_child(child_timeout=1.0, subscription=subscription, model_role="vision", model="m",
                                        prompt="one image", images=[])
    assert isinstance(failed.value, ClaudexorModelError) is subscription
    assert ensured == ([("m", False)] if gated is True and subscription else [])
    assert envs[0].get(worker_starts.ATTACH_ONLY_ENV) == ("1" if gated and subscription else None)
    assert (worker_starts.ATTACH_ONLY_ENV in os.environ) is (gated == "attach-only")


@pytest.mark.parametrize("case", ["execution-first", "calendar-first", "unbounded", "late-birth", "pause", "stop",
                                  "expired-payload"])
def test_gated_vlm_keeps_one_deadline_through_the_owned_engine_and_child(pool, chokepoint, monkeypatch, case):
    """Drive the actual VLM wrapper, owned-engine worker and server managers, wire exchange and supervised birth.
    Only the clock, engine responses, wire carrier and process effect are doubles."""
    from ouroboros import claudexor_daemon as owned
    from ouroboros import claudexor_runtime, config, deadline_utils, install_identity, platform_layer
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.tools import shell, vision, vision_process

    clock, replies, births, children = [100.0], [], [], []
    breakaway = getattr(subprocess, "CREATE_BREAKAWAY_FROM_JOB", 0x01000000)
    tick = SimpleNamespace(monotonic=lambda: clock[0], time=lambda: 900.0 + clock[0])
    margin = config.NESTED_SETTLEMENT_MARGIN_SEC
    for module in (owned, deadline_utils, vision, vision_process, worker_starts):
        monkeypatch.setattr(module, "time", tick)
    monkeypatch.setattr(config, "runtime_environ", dict)
    monkeypatch.setattr(vision, "_vision_execution_window",
                        lambda: None if case == "unbounded" else (12.0 if case == "calendar-first" else 5.0))
    worker, server = owned.OwnedClaudexorDaemon(), owned.OwnedClaudexorDaemon()
    for daemon in (worker, server):
        monkeypatch.setattr(daemon, "_classify_liveness", lambda **kw: (None, "absent", ""))
        monkeypatch.setattr(daemon, "_startup_pids", set)
        monkeypatch.setattr(daemon, "_remember_stop_targets", lambda endpoint: None)
        monkeypatch.setattr(daemon, "_alive_endpoint", lambda **kw: "live" if births else None)
    monkeypatch.setattr(owned, "get_owned_daemon", lambda: worker if jobs.inside_worker_job() else server)
    monkeypatch.setattr(owned, "attach_home", lambda: None)
    monkeypatch.setattr(owned, "run_cap_from_env", lambda: None)
    monkeypatch.setattr(owned, "_require_owned_home", lambda: None)
    monkeypatch.setattr(owned, "_write_ownership_marker", lambda: None)
    monkeypatch.setattr(owned, "_daemon_env", lambda *a, **kw: {})
    monkeypatch.setattr(owned, "owned_config_dir", lambda: pool.drive / "engine")
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", lambda: SimpleNamespace(pin=None))

    def prepare(*args, **kw):
        assert getattr(server._attach, "deadline", None) == (None if case == "unbounded" else 105.0)
        clock[0] += 2
        if case == "pause":
            chokepoint.pause = owner_pause.OwnerPauseRefused("owner_paused", held=True)
        return SimpleNamespace(command=["fixture-engine"], source="managed", version="1", build_sha="one")

    def birth_root(root):
        if case == "late-birth":  # slow receipt prep after the manager's own last check
            clock[0] = 105.0
        return root

    def answer(request):
        with monkeypatch.context() as server_side:
            server_side.setattr(jobs, "_ENTERED", [])
            server_side.setattr(platform_layer, "IS_WINDOWS", True)
            # The real daemon builds its Windows flags before spawn_supervised reaches the fake Popen.
            server_side.setattr(platform_layer, "_windows_breakaway_flags", lambda: breakaway)
            replies.append(worker_starts._answer(pool.proc, json.dumps(request).encode(), set()))
        return replies[-1]

    def spawn(argv, *, creationflags, **kwargs):
        assert creationflags == (getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200) | breakaway)
        births.append((clock[0], argv))
        return SimpleNamespace(pid=11, poll=lambda: None)

    def child(argv, **kwargs):
        children.append((json.loads(Path(argv[-1]).read_text(encoding="utf-8")), kwargs))
        return SimpleNamespace(stdout="", stderr="", returncode=1)

    write = vision_process._private_json

    def write_payload(path, value):
        write(path, value)
        if case == "expired-payload":
            clock[0] = 105.0

    monkeypatch.setattr(owned.served_runtime, "select_daemon_runtime", prepare)
    monkeypatch.setattr(install_identity, "require_owned_root", birth_root)
    monkeypatch.setattr(config, "DATA_DIR", pool.drive)
    monkeypatch.setattr(shell, "_tracked_subprocess_run", child)
    monkeypatch.setattr(vision_process, "_private_json", write_payload)
    chokepoint.popen = spawn
    pipe = _worker(monkeypatch, answer)
    call = partial(vision._vision_query_with_timeout, None, model="claudexor::fixture=vision", prompt="image",
                   images=[], _deadline_ts=None if case == "unbounded" else
                   1000.0 + 2 * margin + (5.0 if case == "calendar-first" else 12.0),
                   model_poll_control=lambda: "cancelled" if case == "stop" else None)
    if case in {"pause", "stop"}:
        with pytest.raises(ModelWaitInterrupted, match="owner_pause|cancelled"):
            call()
        assert pipe.sends == int(case == "pause") and not births and not children
        if case == "pause":
            assert replies[0]["pause"] == "owner_paused" and replies[0]["held"] is True
        return
    if case == "late-birth":
        with pytest.raises(ClaudexorUnavailable) as unknown:
            call()
        assert unknown.value.code == "daemon_startup_unknown" and not children and not births
        assert replies[0]["code"] == "daemon_start_cancelled" and chokepoint.confirmed == 1
    elif case == "expired-payload":
        with pytest.raises(TimeoutError, match="before child dispatch"):
            call()
        assert len(births) == 1 and not children
    else:
        with pytest.raises(ClaudexorModelError, match="no valid terminal receipt"):
            call()
        (payload, args), = children
        assert args["env"][worker_starts.ATTACH_ONLY_ENV] == "1" and births == [(102.0, ["fixture-engine"])]
        if case == "unbounded":
            assert args["timeout"] is None and "_operation_deadline" not in payload
        else:
            assert args["timeout"] == 3.0 + margin and payload["_operation_deadline"] == 105.0
    assert [request["deadline"] for request in pipe.sent] == [None if case == "unbounded" else 105.0]


@pytest.mark.parametrize("where", ["attach-lock", "master-birth"])
def test_gated_vlm_remote_tunnel_spends_that_window_even_at_actual_birth(pool, chokepoint, monkeypatch, where):
    from ouroboros import config, install_identity, platform_layer, remote_engines, remote_ssh
    from ouroboros.tools import shell, vision, vision_process

    clock, replies, actions = [100.0], [], []
    tick = SimpleNamespace(monotonic=lambda: clock[0])
    for module in (remote_engines, remote_ssh, vision, vision_process, worker_starts):
        monkeypatch.setattr(module, "time", tick)
    monkeypatch.setattr(config, "runtime_environ", dict)
    monkeypatch.setattr(config, "DATA_DIR", pool.drive)
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 5.0)
    row = {"name": "gpu", "ssh_host": "gpu.example", "engine_home": "/srv/engine"}
    monkeypatch.setattr(remote_engines, "engine_connection", lambda *a, **kw: dict(row))
    monkeypatch.setattr(remote_engines, "_forwarded_row", lambda *a, **kw: dict(row))
    monkeypatch.setattr(remote_engines, "published", lambda name, root=None: None)
    monkeypatch.setattr(remote_engines, "_STATUS", {})
    monkeypatch.setattr(remote_engines, "control_path", lambda path: str(pool.drive / "control"))
    monkeypatch.setattr(remote_engines, "_ssh_executable", lambda: "fixture-ssh")
    monkeypatch.setattr(remote_engines, "_stop_tunnel", lambda *a, **kw: actions.append("reap-earlier") or {"unconfirmed": []})
    monkeypatch.setattr(shell, "_tracked_subprocess_run", lambda *a, **kw: pytest.fail("late VLM child"))
    chokepoint.popen = lambda *a, **kw: pytest.fail("late SSH master")

    def lock(path, *, timeout_sec, stale_sec):
        assert timeout_sec == 5.0
        clock[0] = 105.0 if where == "attach-lock" else 102.0
        return "held"

    def birth_root(root):
        clock[0] = 105.0
        return root

    def answer(request):
        with monkeypatch.context() as server_side:
            server_side.setattr(jobs, "_ENTERED", [])
            replies.append(worker_starts._answer(pool.proc, json.dumps(request).encode(), set()))
        return replies[-1]

    monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", lock)
    monkeypatch.setattr(platform_layer, "release_exclusive_file_lock", lambda *a: actions.append("unlock"))
    monkeypatch.setattr(install_identity, "require_owned_root", birth_root)
    pipe = _worker(monkeypatch, answer)
    with pytest.raises(ClaudexorUnavailable, match="outcome unknown"):
        vision._vision_query_with_timeout(None, model="claudexor@gpu::fixture=vision", prompt="image", images=[])
    (request,), (reply,) = pipe.sent, replies
    assert request["deadline"] == 105.0 and request["op"] == "tunnel"
    assert request["binding"] == ["gpu.example", "/srv/engine"] and not reply["ok"]
    assert reply["code"] == ("poll_wall_timeout" if where == "attach-lock" else "remote_engine_offline")
    assert actions == (["unlock"] if where == "attach-lock" else ["reap-earlier", "unlock"])
    assert chokepoint.confirmed == (0 if where == "attach-lock" else 1) and not chokepoint.recorded


def test_received_engine_read_timeout_keeps_its_observation_but_a_missing_reply_does_not(pool, gate, monkeypatch):
    from ouroboros import claudexor_daemon

    def not_answering(**kwargs):
        raise ClaudexorUnavailable("daemon_not_answering", "silent listener", status_code=503,
                                   observation_timeout=True, observation_reason="observation_read_timeout")

    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda: SimpleNamespace(ensure_running=not_answering))
    pipe = _worker(monkeypatch, lambda request: worker_starts._answer(pool.proc, json.dumps(request).encode(), set()),
                   EOFError())
    for expected in (("daemon_not_answering", True, "observation_read_timeout"), ("daemon_startup_unknown", False, "")):
        with pytest.raises(ClaudexorUnavailable) as caught:
            worker_starts.ensure_server_engine(5.0)
        exc = caught.value
        assert (exc.code, exc.observation_timeout, exc.observation_reason) == expected and exc.status_code == 503
    assert pipe.sends == 2


def test_gated_vlm_child_does_not_send_on_a_spent_monotonic_window(monkeypatch, tmp_path, capsys):
    from ouroboros import llm, model_wait
    from ouroboros.llm_attempt import require_physical_dispatch_window
    from ouroboros.tools import vision_process

    entered = []

    def query(**kwargs):
        require_physical_dispatch_window()  # the child's real pre-send gate, with no owner waiter
        entered.append(kwargs)
        return "image", {}

    payload = tmp_path / "payload.json"
    payload.write_text(json.dumps({"_receipt_id": "vision-1", "_subscription": True, "_operation_deadline": 105.0}),
                       encoding="utf-8")
    monkeypatch.setattr(model_wait, "monotonic_now", lambda slot=None: 105.0)
    monkeypatch.setattr(llm, "LLMClient", lambda: SimpleNamespace(vision_query=query))
    vision_process.child_main(str(payload))
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["kind"] == "send_refused" and receipt["control_reason"] == "deadline" and not entered


# --- a held launch's stop: its own Job first ---------------------------------------------------------------------

def test_a_held_kept_launch_is_ended_by_its_own_job_and_a_plain_child_by_its_tree(monkeypatch, native_guard):
    from ouroboros import process_scope

    kills = []
    monkeypatch.setattr(process_scope._pl, "IS_WINDOWS", True)
    monkeypatch.setattr(process_scope._pl, "kill_process_tree", kills.append)

    class Plain:
        returncode = None

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            self.returncode = 1
            return 1

    class Launch:
        def __init__(self, ends):
            self._ouroboros_launch_stop, self.ends, self.stops = True, ends, 0

        def poll(self):
            raise AssertionError("a kept launch's stop never reads its leader")

        def stop_launch(self, timeout=10.0):
            self.stops += 1
            return self.ends

    plain, ended, running = Plain(), Launch(True), Launch(False)
    answers = process_scope.end_held_processes([{"key": key, "proc": proc} for key, proc in (
        ("plain", plain), ("ended", ended), ("running", running))])
    assert {key: (answer["facts"]["reach"], answer["facts"]["exit_confirmed"], bool(answer["facts"]["residual"]))
            for key, answer in answers.items()} == {"plain": (["native tree"], True, True),
                                                    "ended": (["launch job"], True, False),
                                                    "running": (["launch job"], False, False)}
    assert kills == [plain] and (ended.stops, running.stops) == (1, 1)


def test_replacement_worker_reads_the_same_kept_job_as_activity_and_can_request_its_stop(pool, monkeypatch, native_guard):
    from ouroboros import launch_custody, owned_shutdown, process_custody

    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: pool.drive)
    monkeypatch.setattr(launch_custody, "_host_log", lambda *a: "")
    stopped, seen = [], set()
    rows = [{"pid": 777, "purpose": f"service:{letter}", "scope": "session", "owner_task": "old-task",
             "scope_marker": "OURO_LAUNCH_SCOPE_" + letter * 32} for letter in "abc"]
    other_root = pool.drive / "foreign-installation"
    for index, (root, count) in enumerate(((pool.drive, 1), (other_root, 1), (pool.drive, -1))):
        jobs._LAUNCHES[process_custody.custody_record_id(rows[index])] = SimpleNamespace(
            _kept_root=root, _ouroboros_custody=rows[index], _launch_job=SimpleNamespace(members=lambda count=count: count))
    custody = launch_custody.LaunchCustody(True, rows, {}, set(), "", b"", [])
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **k: custody)
    activity = launch_custody.kept_services(pool.drive)

    def answer(req):
        with monkeypatch.context() as server:
            server.setattr(jobs, "_ENTERED", [])  # exactly one side can use the native witnesses
            return worker_starts._answer(pool.proc, json.dumps(req).encode(), seen)

    pipe = _worker(monkeypatch, answer, answer, EOFError())
    runtime = launch_custody.kept_services_fact(pool.drive)
    assert pipe.sent[0]["op"] == "kept_observe" and len(pipe.sent[0]["launches"]) == 3 and not seen
    expected = [("a", "running"), ("b", "unknown"), ("c", "unknown")]
    for view in (activity, runtime):
        assert [(s["name"], s["state"]) for s in view["services"]] == expected

    def stop(root, launch, **kwargs):
        assert kwargs["finished_producer"] is True and jobs.inside_worker_job() is False
        stopped.append(launch)
        return {"outcome": "stopped"}

    with monkeypatch.context() as dispatch:
        dispatch.setattr(launch_custody, "stop_kept_service", stop)
        assert worker_starts.server_kept_stop(runtime["services"][0]["launch_id"], "done", 2)["outcome"] == "stopped"
    assert stopped == [_LAUNCH]
    assert all(row["state"] == "unknown" for row in launch_custody.kept_services_fact(pool.drive)["services"])


def test_a_missing_kept_job_cannot_stop_a_reused_pid_at_shutdown_or_update(monkeypatch, tmp_path, native_guard):
    from ouroboros import launch_custody, owned_shutdown, platform_layer, process_custody
    from ouroboros import workspace_executor as executor

    monkeypatch.setitem(vars(platform_layer._kernel32), "GetTickCount64", lambda: 12_345)
    forgotten = []
    path = tmp_path / "state" / "workspace_executor_processes" / "service.json"
    record = {"executor_type": "local", "host_pid": 7, "keep_alive": True, "task_id": "old-task", "scope_marker": _MARKER,
              "name": "web", "record_type": "service"}
    row = executor._launch_row(record)
    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(executor, "IS_WINDOWS", True)
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: tmp_path)
    monkeypatch.setattr(process_custody, "_read_ledger_strict", lambda *a: (True, [row]))
    monkeypatch.setattr(executor, "_load_process_record", lambda path: dict(record))
    monkeypatch.setattr(executor, "_valid_process_record", lambda path, value, check_identity=True: True)
    monkeypatch.setattr(executor, "_owned_process_records", lambda *a, **k: [(path, record)])
    monkeypatch.setattr(executor, "_forget_process", forgotten.append)
    monkeypatch.setattr(executor, "_kill_host_pid", lambda pid: pytest.fail("numeric stop of a reused leader"))
    monkeypatch.setattr(owned_shutdown, "_exit_proven", lambda pid: pytest.fail("leader exit is not Job proof"))
    entry = {"kind": "service", "record_path": str(path)}
    deadline = time.monotonic() + 5
    assert owned_shutdown._stop_executor_record(tmp_path, entry, deadline) is False and forgotten == []
    [live] = executor.kill_all_services(tmp_path, wait=True)  # the API used by Update
    assert live["state"] == "cleanup_pending" and forgotten == []
    row["windows_job_settled"] = True  # a saved exact witness, even with no Job handles left in the next generation
    assert owned_shutdown._stop_executor_record(tmp_path, entry, deadline) is True
    assert forgotten == [path]
    custody = launch_custody.LaunchCustody(True, [row], {}, set(), "", b"", [])
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **k: custody)
    monkeypatch.setattr(process_custody, "_rewrite_ledger", lambda *a, **k: None)
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0.0) == (True, [])
    row.pop("windows_job_settled")
    assert process_custody.quiesce_custodied_services(tmp_path, timeout_sec=0.0) == (False, [f"kept_service:{_LAUNCH}"])


def test_activity_never_captures_when_stop_left_debt_and_the_next_selection_is_empty(monkeypatch, tmp_path, native_guard):
    from ouroboros import launch_custody, owned_shutdown
    from ouroboros.tools import kept_service_outputs

    item = {"launch_id": _LAUNCH, "name": "web", "task_id": "task", "state": "unknown", "log_path": ""}
    selections = [([(item, [{"record_id": _LAUNCH, "drive_root": str(tmp_path)}])], True, ""), ([], True, "")]
    monkeypatch.setattr(launch_custody, "_kept_selection", lambda root: selections.pop(0))
    monkeypatch.setattr(owned_shutdown, "_stamp", lambda *a, **k: [])
    monkeypatch.setattr(owned_shutdown, "_stop_records", lambda *a, **k: [_LAUNCH])
    monkeypatch.setattr(kept_service_outputs, "capture_kept_service_outputs", lambda *a, **k: pytest.fail("no exit proof"))
    answer = launch_custody.stop_kept_service(tmp_path, _LAUNCH, actor="owner", reason="done")
    assert not answer["ok"] and answer["outcome"] == "not_confirmed" and answer["outputs"]["state"] == "not_attempted"


def test_candidate_keeps_a_windows_writer_after_wrapper_exit(monkeypatch, tmp_path, native_guard):
    from ouroboros import body_candidate, launch_custody, owned_shutdown, process_custody, task_status, task_store

    row = {"pid": 777, "owner_task": "old-root", "purpose": "service:web", "scope": "session", "scope_marker": _MARKER}
    entry = {"record_id": _LAUNCH, "owner_task": row["owner_task"], "host_pid": row["pid"], "ledger_entry": row}
    custody = launch_custody.LaunchCustody(True, [row], {}, set(), "", b"", [entry])
    monkeypatch.setattr(owned_shutdown, "installation_root", lambda _: tmp_path)
    monkeypatch.setattr(process_custody, "IS_WINDOWS", True)
    monkeypatch.setattr(process_custody, "_fingerprint_matches", lambda _: False)
    monkeypatch.setattr(process_custody, "_service_group_survives_leader", lambda _: False)
    monkeypatch.setattr(task_status, "load_effective_task_result", lambda _root, task, **_: {"task_id": task})
    monkeypatch.setattr(task_store, "stated_roots", lambda *a: {})
    monkeypatch.setattr(launch_custody, "read_custody", lambda *a, **k: custody)
    answer = {"value": "live"}
    monkeypatch.setattr(launch_custody, "job_observations", lambda root, ids: {_LAUNCH: answer["value"]} if ids else {})
    assert body_candidate.live_lineage_processes(tmp_path, "old-root") == [777]
    assert body_candidate.live_lineage_processes(tmp_path, "another-root") == []
    answer["value"] = "unknown"
    assert body_candidate.live_lineage_processes(tmp_path, "old-root") == [-1]
    answer["value"] = "settled"
    assert body_candidate.live_lineage_processes(tmp_path, "old-root") == []

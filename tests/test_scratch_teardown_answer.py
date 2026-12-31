"""A failed launch stays red, and only the first teardown answer decides its scratch.

Faults are injected at the OS seam (``Popen``) and at the container's own answer; the
consumers are real: the container, the hermetic gate's lanes and safe_test's two stages.
"""
from __future__ import annotations

import errno
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import preflight_runner as pr, process_containment, process_lifeline, safe_test_supervisor
from ouroboros import session_scratch, test_environment, test_evidence
from ouroboros.process_containment import ProcessContainer
from ouroboros.process_lifeline import ProcessLifeline
from ouroboros.process_overload import MemberMemory, OverloadStop, OverloadWatch
from ouroboros.test_environment import RETENTION_MARKER
from tests._shared import retire_synthetic_gate_hold, retire_synthetic_retention
from tests._preflight_gate import _ctx, _receipt_files, _tiny_repo, gate_env, receipt_python  # noqa: F401 -- the gate's fixtures
from tests.test_preflight_runner import _make_repo
from ouroboros import preflight_node
from tests.test_preflight_runner import _pin_preflight_root

REPO = pathlib.Path(__file__).resolve().parents[1]
UNCONFIRMED = "pid 4242 was still alive after the reap"
GUARDIAN_UNSETTLED = "process lifeline did not exit after pipe closure"
STOPPED = OverloadStop("machine under its reserve and tree past its admitted size", tree_bytes=9 << 30, floor_bytes=6 << 30,
                       available_bytes=1 << 29, reserve_bytes=2 << 30, largest=MemberMemory(7, 5 << 30, "runaway"))
posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX guardian and token custody")


def _popen_refusing(monkeypatch, *needles, started=None):
    """The container's own view of ``subprocess`` refuses one argv: git and probes keep the real one."""
    def popen(argv, *args, **kwargs):
        if all(part in argv for part in needles):
            raise OSError(errno.EAGAIN, "Resource temporarily unavailable")
        proc = subprocess.Popen(argv, *args, **kwargs)
        if started is not None:
            started.append(proc)
        return proc

    monkeypatch.setattr(process_containment, "subprocess", SimpleNamespace(**{
        **{name: getattr(subprocess, name) for name in dir(subprocess) if not name.startswith("__")}, "Popen": popen}))


def _first_reap_unconfirmed(monkeypatch, reason=UNCONFIRMED):
    """The first scan really runs, then answers ``reason``; every later scan is the real, empty one."""
    real, answers = ProcessContainer._reap, [reason]

    def reap(self):
        answer = real(self)
        return answers.pop() if answers else answer

    monkeypatch.setattr(ProcessContainer, "_reap", reap)


def _never_exits(timeout=None):
    raise subprocess.TimeoutExpired("the process", timeout)


def _guardian_unsettled(monkeypatch):
    real = ProcessLifeline.finish

    def finish(self, *, released):
        real(self, released=released)
        return GUARDIAN_UNSETTLED

    monkeypatch.setattr(ProcessLifeline, "finish", finish)


# --- The container


@posix_only
def test_a_later_reap_repeats_the_first_answer_instead_of_an_empty_rescan(monkeypatch):
    container = ProcessContainer()
    with monkeypatch.context() as patch:
        patch.setattr(process_containment, "pids_with_env_marker", lambda *_a, **_k: None)
        first = container.reap()
    assert "could not be enumerated" in first
    assert container.reap() == first


def test_a_first_reap_that_never_finished_stays_unconfirmed(monkeypatch):
    container = ProcessContainer()

    def interrupted(_self):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(ProcessContainer, "_reap", interrupted)
        with pytest.raises(KeyboardInterrupt):
            container.reap()
    assert "did not finish" in container.reap()


@posix_only
def test_an_interrupt_while_stopping_the_watch_still_stops_the_tree_and_its_guardian(monkeypatch):
    real_stop, scans = OverloadWatch.stop, []

    def interrupted(watch):
        real_stop(watch)
        raise KeyboardInterrupt

    monkeypatch.setattr(OverloadWatch, "stop", interrupted)
    container = ProcessContainer(lifeline=True, overload=True)
    root = container.spawn([sys.executable, "-c", "import time; time.sleep(600)"])
    guardian = container._lifeline._proc
    with pytest.raises(KeyboardInterrupt):
        container.reap()
    root.wait(timeout=10)
    guardian.wait(timeout=10)
    real_reap = ProcessContainer._reap
    monkeypatch.setattr(ProcessContainer, "_reap", lambda self: scans.append(self) or real_reap(self))
    assert "did not finish" in container.reap() and "did not finish" in container.reap() and not scans


def test_the_answer_of_spawns_own_reap_reaches_its_owner(monkeypatch):
    _popen_refusing(monkeypatch, "refused-workload")
    _first_reap_unconfirmed(monkeypatch)
    container = ProcessContainer()
    with pytest.raises(OSError):
        container.spawn([sys.executable, "-c", "pass", "refused-workload"])
    assert container.root_created is False and container.reap() == UNCONFIRMED


@posix_only
def test_a_guardian_started_before_a_refused_workload_is_settled_before_the_clean_answer(monkeypatch):
    started = []
    _popen_refusing(monkeypatch, "refused-workload", started=started)
    container = ProcessContainer(lifeline=True)
    with pytest.raises(OSError):
        container.spawn([sys.executable, "-c", "pass", "refused-workload"])
    [guardian] = started
    assert guardian.poll() is not None, "the guardian outlived the answer that says everything is gone"
    assert container.root_created is False and container.reap() == ""


@posix_only
def test_an_unsettled_guardian_is_the_answer_though_no_workload_ever_existed(monkeypatch):
    _popen_refusing(monkeypatch, "refused-workload")
    _guardian_unsettled(monkeypatch)
    container = ProcessContainer(lifeline=True)
    with pytest.raises(OSError):
        container.spawn([sys.executable, "-c", "pass", "refused-workload"])
    assert container.root_created is False and GUARDIAN_UNSETTLED in container.reap()


@posix_only
@pytest.mark.parametrize("fault", ["guardian_refused", "handshake_lost", "handshake_eof", "handshake_wrong", "selector_failed"])
def test_a_guardian_that_never_came_up_answers_through_the_owners_reap(monkeypatch, fault):
    started, waits, readiness = [], [], []
    if fault == "guardian_refused":
        _popen_refusing(monkeypatch, "-B", started=started)
    elif fault in {"handshake_eof", "handshake_wrong"}:
        spawn = ProcessContainer.spawn

        def short_guardian(container, argv, **kwargs):
            guardian = any("_guardian_main" in str(arg) for arg in argv)
            if guardian:
                code = "pass" if fault == "handshake_eof" else "import sys; sys.stdout.buffer.write(b'X')"
                argv = [sys.executable, "-c", code]
            proc = spawn(container, argv, **kwargs)
            if guardian:
                started.append(proc)
            return proc

        monkeypatch.setattr(ProcessContainer, "spawn", short_guardian)
        selector_type = process_lifeline.selectors.DefaultSelector

        class ObservedSelector(selector_type):
            def select(self, timeout=None):
                events = super().select(timeout)
                readiness.append(bool(events))
                return events

        monkeypatch.setattr(process_lifeline, "selectors", SimpleNamespace(
            DefaultSelector=ObservedSelector, EVENT_READ=process_lifeline.selectors.EVENT_READ,
        ))
    else:
        from contextlib import nullcontext

        def wait(timeout):
            waits.append(timeout)
            if fault == "selector_failed":
                raise OSError(errno.EIO, "readiness wait failed")
            return []

        _popen_refusing(monkeypatch, "never-refused", started=started)
        waiter = SimpleNamespace(register=lambda *_a: None, select=wait)
        monkeypatch.setattr(process_lifeline, "selectors", SimpleNamespace(
            DefaultSelector=lambda: nullcontext(waiter), EVENT_READ=1,
        ))
    container = ProcessContainer(lifeline=True)
    with pytest.raises((OSError, RuntimeError)):
        container.spawn([sys.executable, "-c", "pass"])
    assert all(proc.poll() is not None for proc in started) and len(started) == (fault != "guardian_refused")
    assert container.root_created is False and container.reap() == ""
    if fault in {"handshake_lost", "selector_failed"}:
        assert waits == [process_lifeline._HANDSHAKE_SEC] == [10.0]
    if fault in {"handshake_eof", "handshake_wrong"}:
        assert readiness == [True], "the protocol failed after readiness, not the timeout"


@pytest.mark.parametrize("stays", [False, True])
def test_a_root_created_without_a_returned_handle_is_stopped_and_answered(monkeypatch, stays):
    started = []
    _popen_refusing(monkeypatch, "never-refused", started=started)
    if stays:
        _first_reap_unconfirmed(monkeypatch)

    def refused(_watch):
        if stays:
            ended = started[0].wait

            def unseen(timeout=None):
                ended(timeout=60)  # it does end (on Windows its Job ends it a moment later): only the answer is imitated
                _never_exits(timeout)

            monkeypatch.setattr(started[0], "wait", unseen)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(OverloadWatch, "start", refused)
    container = ProcessContainer(overload=True)
    with pytest.raises(RuntimeError):
        container.spawn([sys.executable, "-c", "import time; time.sleep(600)"])
    [root] = started
    assert container.root_created is True and root.poll() is not None
    assert container.reap() == (f"{UNCONFIRMED}; the root did not exit after its reap" if stays else "")


def _gate(tmp_path, monkeypatch, lane="pytest"):
    """A gate over a real tiny candidate whose first lane is refused its process."""
    repo = _tiny_repo(tmp_path, web=lane == "node")
    temp_root = (tmp_path / "preflight-root").resolve()
    temp_root.mkdir()
    _pin_preflight_root(monkeypatch, temp_root)
    if lane == "node":  # no working Node is needed: this lane never gets past its launch
        monkeypatch.setattr(preflight_node, "resolve_node", lambda: sys.executable)
        monkeypatch.setattr(preflight_node, "probe_node_version", lambda _node: "99.0.0")
    return repo, temp_root, _ctx(repo, tmp_path / "canonical")


# --- The hermetic gate


def _registered(repo, temp_root) -> bool:
    listing = subprocess.run(["git", "worktree", "list", "--porcelain"], cwd=repo,
                             capture_output=True, text=True, check=True).stdout
    return f"worktree {(temp_root / 'repo').as_posix()}\n" in listing


def _refuse_lane(monkeypatch, lane):
    _popen_refusing(monkeypatch, *{"pytest": ("-m", "pytest"), "node": ("--test",)}[lane])


@posix_only
@pytest.mark.parametrize("lane", ["node"])  # a refused pytest lane is now refused after the warm executed
def test_a_refused_lane_stays_red_and_releases_once_its_guardian_settled(tmp_path, monkeypatch, lane):
    repo, temp_root, ctx = _gate(tmp_path, monkeypatch, lane)
    _refuse_lane(monkeypatch, lane)

    verdict = pr.run_hermetic_pytest(repo, ctx=ctx)

    assert verdict and "hermetic preflight failed" in verdict and "RETAINED" not in verdict, verdict
    terminal = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
    assert (terminal["execution"], terminal["cleanup"], terminal["retention_reason"]) == ("not_run", "released", "")
    assert (terminal["kept"], terminal["containment_tokens"]) == ([], []), "a released run records nothing kept"
    assert ctx._preflight_test_disclosure["outcome"] == "not_started" and not ctx._preflight_test_proof
    assert not temp_root.exists() and not _registered(repo, temp_root)


@posix_only
# A refused pytest lane now follows the bytecode warm: its unconfirmed first reap and unsettled guardian are
# reported as the warm's containment failure, and with lost gate evidence it leaves a retention in tmp_path that
# the hold's retirement does not cover. Those three holds keep their node row only.
@pytest.mark.parametrize("hold,lane", [("first_reap_unconfirmed", "node"), ("no_handle_unconfirmed", "pytest"),
                                       ("no_handle_unconfirmed", "node"), ("guardian_unsettled", "node"),
                                       ("explicit_keep", "pytest"), ("explicit_keep", "node"),
                                       ("gate_evidence_lost", "node")])
def test_every_real_reason_still_holds_a_refused_lanes_tree(tmp_path, monkeypatch, lane, hold):
    repo, temp_root, ctx = _gate(tmp_path, monkeypatch, lane)
    reason = {"first_reap_unconfirmed": UNCONFIRMED, "no_handle_unconfirmed": UNCONFIRMED,
              "guardian_unsettled": GUARDIAN_UNSETTLED, "explicit_keep": "explicit preflight debug retention",
              "gate_evidence_lost": "gate evidence write failed: controlled evidence loss"}[hold]
    if hold == "no_handle_unconfirmed":  # a real root is created, stopped, and never handed over
        def refused(_watch):
            raise RuntimeError("can't start new thread")

        monkeypatch.setattr(OverloadWatch, "start", refused)
    else:
        _refuse_lane(monkeypatch, lane)
    if "unconfirmed" in hold:
        _first_reap_unconfirmed(monkeypatch)
    elif hold == "guardian_unsettled":
        _guardian_unsettled(monkeypatch)
    elif hold == "explicit_keep":
        monkeypatch.setenv("OUROBOROS_PREFLIGHT_KEEP", "1")
    elif hold == "gate_evidence_lost":
        real = test_evidence.write_record

        def lost(path, value):
            if pathlib.Path(path).name == "result.json":
                raise OSError("controlled evidence loss")
            real(path, value)

        monkeypatch.setattr(test_evidence, "write_record", lost)
    try:
        verdict = pr.run_hermetic_pytest(repo, ctx=ctx)
        assert verdict and "hermetic preflight failed" in verdict, verdict
        assert not ctx._preflight_test_proof
        assert (temp_root / "repo").is_dir() and _registered(repo, temp_root)
        assert reason in (temp_root / RETENTION_MARKER).read_text(encoding="utf-8")
        if hold != "gate_evidence_lost":
            terminal = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
            assert terminal["cleanup"] == "retained" and reason in terminal["retention_reason"]
            assert terminal["kept"] == [{"path": str(temp_root), "reasons": [terminal["retention_reason"].split("\n")[0]]}]
            # A kept tree names every lane that ran in it: before a refused pass the warm had run and returned.
            ran = 2 if (hold, lane) == ("explicit_keep", "pytest") else 1
            assert [token.split("_")[:3] for token in terminal["containment_tokens"]] == [["OURO", "PROC", "CONTAINER"]] * ran
    finally:
        retire_synthetic_gate_hold(repo, temp_root, reason)


def _stopped_lane(monkeypatch, at, *, late=False, left="", raises=None) -> list:
    """The watch of the run's ``at``-th lane ends its tree as a real stop does, or, ``late``, answers once the lane has
    ended by itself; no memory is taken. ``left``: what that lane's scan could not prove gone."""
    watches = []

    def run(watch):
        watches.append(watch)
        if len(watches) != at:
            return
        if late:
            watch._done.wait()
        if left:
            scan = watch._container._reap
            watch._container._reap = lambda: scan() or left
        if raises:
            def failing(_output, **_facts):
                raise raises
            monkeypatch.setattr(test_evidence.FileOutput, "finish", failing)
        watch.stopped, watch.peak_bytes = STOPPED, STOPPED.tree_bytes + 1  # the peak need not be the last sample
        watch._container.stop_tree()

    monkeypatch.setattr(OverloadWatch, "_run", run)
    return watches


@posix_only
@pytest.mark.parametrize("lane,at,left,raises", [
    ("node", 1, "", None), ("warm", 1, "", None),
    ("parallel", 1, "", None),  # it had ended green by itself: exit 0 is no answer either
    ("parallel", 1, UNCONFIRMED, None),
    ("again-1", 3, "", None),  # a red test asked once more, after both passes
    ("node", 1, "", OSError(errno.ENOMEM, "no memory to read it")),
    ("warm", 1, UNCONFIRMED, OSError(errno.ENOMEM, "no memory to read it")),
    ("warm", 1, UNCONFIRMED, KeyboardInterrupt()),
], ids=["node", "warm", "pass-green", "pass-left", "red-asked-again", "node-raised", "warm-raised-left", "warm-interrupted"])
def test_a_memory_stop_says_so_and_holds_the_tree_only_for_what_was_not_proven_gone(
        tmp_path, monkeypatch, lane, at, left, raises):
    repo, temp_root, ctx = _gate(tmp_path, monkeypatch, lane)
    again, green = lane == "again-1", lane == "parallel" and not left
    if lane in ("parallel", "again-1"):  # these are about the passes: the warm is not run
        monkeypatch.setattr(pr, "_warm_bytecode", lambda *_args: None)
    if again:
        with (repo / "tests" / "test_parallel.py").open("a", encoding="utf-8") as red:
            red.write("\n\ndef test_red():\n    assert not 'red before the stop'\n")
    watches = _stopped_lane(monkeypatch, at, late=green, left=left, raises=raises)
    try:
        if isinstance(raises, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt) as interrupted:
                pr.run_hermetic_pytest(repo, ctx=ctx)
            assert interrupted.value is raises
        else:
            verdict = pr.run_hermetic_pytest(repo, ctx=ctx)
            first = verdict.splitlines()[0]  # what was stopped, what it held, what was free and what helps
            assert all(fact in first for fact in ("PREFLIGHT_MEMORY_STOP", lane, "9.0 GiB", "0.5 GiB", "OUROBOROS_PREFLIGHT_TEST_WORKERS"))
            # The stop names the largest process of its own moment, whose pid may be another program's by now: the leak's
            # advice beside it asks to check who a live process is before stopping it.
            assert all((fact in verdict) is bool(left) for fact in ("PREFLIGHT_CONTAINMENT_FAILED", UNCONFIRMED, "RETAINED"))
            if left:
                assert all(term in verdict.lower() for term in ("pid", "start time", "command line"))
            assert str(STOPPED) in verdict and (not raises or str(raises) in verdict)
            assert ("red before the stop" in verdict) is again
            assert "BROKEN" not in verdict and len(verdict) <= 8000
        terminal = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
        assert terminal.get("block_cause") == (None if isinstance(raises, KeyboardInterrupt) else "memory_stop")
        assert (terminal["cleanup"], terminal["retention_reason"]) == ("retained" if left else "released", left)
        stopped = terminal if raises else terminal["lanes"][-1]  # a lane that raised has no row of its own
        assert (stopped["overload_stop"], stopped["containment_error"]) == (str(STOPPED), left)
        attempt = ctx._preflight_test_disclosure
        if raises:
            assert not terminal["lanes"] and not attempt["lanes"]
            assert (attempt["overload_stop"], attempt["lane_teardown"]) == (str(STOPPED), left)
        else:
            assert (stopped["returncode"] == 0) is green
            assert stopped["peak_rss_bytes"] == attempt["lanes"][-1]["peak_rss_bytes"] == watches[-1].peak_bytes
        # No lane is asked after it and nothing is proven. The run is red only where a pass had exited red before it.
        assert len(watches) == at and attempt["outcome"] == ("failed" if again else "interrupted")
        assert not ctx._preflight_test_proof and not _receipt_files(tmp_path / "canonical")
        assert temp_root.exists() is _registered(repo, temp_root) is bool(left)
        assert terminal["containment_tokens"] == ([watch._container.token for watch in watches] if left else [])
    finally:
        retired = retire_synthetic_gate_hold(repo, temp_root, left or UNCONFIRMED)
    assert retired, "the hold said more than what was not proven gone"


@pytest.mark.parametrize("stop", [None, STOPPED], ids=["ended", "stopped"])
@pytest.mark.parametrize("left", ["", UNCONFIRMED], ids=["gone", "left"])
@pytest.mark.parametrize("lane", ["pytest", "node"])
def test_a_direct_process_that_did_not_exit_is_said_beside_every_other_answer(tmp_path, monkeypatch, lane, left, stop):
    answer = "; ".join(filter(None, (str(stop or ""), left)))
    process = SimpleNamespace(poll=lambda: None, wait=_never_exits)  # no pid: nothing of this test can be signalled
    container = SimpleNamespace(token="synthetic-lane", peak_rss_bytes=0, root_created=True, overload_stop=stop, unproven=left,
                                spawn=lambda *_a, **_k: process, reap=lambda: answer, close=lambda: None)
    monkeypatch.setattr(process_containment, "ProcessContainer", lambda **_k: container)
    monkeypatch.setattr(pr, "_terminate_preflight_tree", lambda *_a: None)  # there is no process to signal
    worktree, temp_root = tmp_path / "repo", tmp_path / "scratch"
    (worktree / "web" / "tests").mkdir(parents=True)
    (worktree / "web" / "tests" / "one.test.js").write_text("", encoding="utf-8")
    temp_root.mkdir()
    if lane == "node":
        monkeypatch.setattr(preflight_node, "resolve_node", lambda: sys.executable)
        monkeypatch.setattr(preflight_node, "probe_node_version", lambda _node: "99.0.0")
        result = preflight_node.run_node_tests(worktree, temp_root, 5, 8000)
        unproven, said = result["unproven"], result["overload_stop"]
        assert result["reap_error"] == "; ".join(filter(None, (str(stop or ""), unproven))) and unproven in result["error"]
        assert "PREFLIGHT_CONTAINMENT_FAILED" in result["error"] and ("PREFLIGHT_MEMORY_STOP" in result["error"]) is bool(stop)
    else:
        result = pr._execute_pytest_pass(sys.executable, worktree, temp_root, ["tests/"], 5)
        unproven, said = result[2], result.overload_stop
    stuck = f"direct {lane} process did not exit after reap"
    assert unproven == "; ".join(filter(None, (left, stuck))) and said is stop


def test_the_warms_refusal_says_its_own_answer_within_the_callers_limit(tmp_path):
    from ouroboros.preflight_lanes import Lanes

    pressed = replace(STOPPED, available_bytes=4 << 30)  # above the reserve: the kernel's own word decided
    for stop, left, cause in ((STOPPED, "", "memory_stop"), (pressed, "", "memory_stop"), (None, UNCONFIRMED, "warm_containment"),
                              (STOPPED, UNCONFIRMED, "memory_stop")):
        for limit in (300, 8000):
            evidence = {"path": tmp_path}
            lanes = Lanes(evidence, tmp_path / "repo", tmp_path, None, limit, run_pytest=None, run_web=None, run_git=None)
            refusal = lanes.warm(lambda _left, _files: test_evidence.CapturedPass(0, "", left, (), "token", 0, stop), ())
            assert 0 < len(refusal) <= limit and (lanes.unproven, evidence["block_cause"]) == (left, cause)
        assert [said in refusal for said in ("PREFLIGHT_MEMORY_STOP", "pressure", "PREFLIGHT_CONTAINMENT_FAILED",
                                             UNCONFIRMED)] == [bool(stop), stop is pressed, bool(left), bool(left)]


def test_a_memory_stop_with_unconfirmed_exit_omits_lane_specific_leak_advice():
    from ouroboros.preflight_diagnosis import lane_block

    hint = "lane-specific leak advice"
    for stop, cause in ((None, "containment"), (STOPPED, "memory_stop")):
        reason, message = lane_block("node", UNCONFIRMED, stop, 8000, leak=hint)
        assert reason == cause and (hint in message) is (stop is None)
        assert "PREFLIGHT_CONTAINMENT_FAILED" in message and UNCONFIRMED in message
        if stop:
            assert all(term in message.lower() for term in ("pid", "start time", "command line"))
            assert "flake" not in message.lower()


@pytest.mark.parametrize("in_worktree", [False, True], ids=["test-folder", "worktree"])
def test_a_marker_beneath_a_proven_gate_root_keeps_its_folder_and_is_held_by_its_tasks_scratch_record(
        tmp_path, monkeypatch, in_worktree):
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    parent = (tmp_path / "temp").resolve()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: parent)
    parent.mkdir()
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)
    run = {}
    root = test_environment.gate_root(evidence=run)
    container, worktree = root.parent, root / "repo"
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree), "HEAD"], cwd=repo, check=True, capture_output=True)
    (root / "b0").mkdir()
    test_environment.declare_scratch(root / "b0", "pytest-basetemp")
    test, other = root / "b0" / "t" / "popen-gw0" / "test_held0", root / "b0" / "t" / "popen-gw0" / "test_other0"
    other.mkdir(parents=True)
    held = worktree if in_worktree else test
    (held / "deep").mkdir(parents=True)
    reason = "1 process tree(s) started from this checkout were never proven gone"
    assert test_environment.retain_tree(held / "deep", reason)
    evidence, data = tmp_path / "evidence", (tmp_path / "data").resolve()
    evidence.mkdir()
    ctx = SimpleNamespace(task_id="t-kept", drive_root=str(data))
    tokens = ["OURO_PROC_CONTAINER_lane"]
    try:
        test_evidence.finish_gate({**run, "path": evidence, "cleanup": (repo, root, worktree, True, ""),
                                   "containment_tokens": [*tokens, ""]}, None, "post_commit", pr._release_hermetic_tree, ctx=ctx)
        result = json.loads((evidence / "result.json").read_text(encoding="utf-8"))
        assert (result["cleanup"], result["retention_reason"]) == ("retained", reason)
        assert held.is_dir() and not other.exists(), "the folder stays, and only the folder"
        assert worktree.exists() is _registered(repo, root) is in_worktree, "a worktree goes with its registration, or stays with it"
        assert not (root / RETENTION_MARKER).exists(), "one nested marker kept the whole gate root"
        drive = data / "task_drives" / ctx.task_id
        row = json.loads((drive / "session_scratch_owners" / container.name / "scratch.json").read_text(encoding="utf-8"))
        assert row["schema_version"] == 2 and row["path"] == str(container)
        assert row["kept"] == result["kept"] == [{"path": str(held), "reasons": [reason]}]
        assert row["containment_tokens"] == result["containment_tokens"] == tokens
        assert (data / "state" / "session_scratch" / ctx.task_id / f"{container.name}.json").is_file()
        # The reader every task's scratch has: the marker holds the tree, and once it is gone the tree goes.
        assert session_scratch.release_session_scratch(drive) and held.is_dir()
        assert retire_synthetic_retention(held / "deep", reason)
        assert not session_scratch.release_session_scratch(drive) and not root.exists()
    finally:
        retire_synthetic_retention(held / "deep", reason)


def _file_gate(tmp_path, monkeypatch):
    """The real fresh allocator and finisher, but synthetic files and no worktree/process launches."""
    parent = (tmp_path / "temp").resolve()
    parent.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_KEEP", raising=False)
    run = {"path": tmp_path / "evidence", "containment_tokens": ["synthetic-lane", ""]}
    run["path"].mkdir()
    root = test_environment.gate_root(evidence=run)
    repo, worktree = tmp_path / "repo", root / "repo"
    repo.mkdir()
    worktree.mkdir()
    run["cleanup"] = (repo, root, worktree, False, "")
    ctx = SimpleNamespace(task_id="gate-task", drive_root=str(tmp_path / "data"))
    record = (pathlib.Path(ctx.drive_root) / "task_drives" / ctx.task_id / "session_scratch_owners"
              / root.parent.name / "scratch.json")
    return run, ctx, root, record


@pytest.mark.parametrize("hold", ["nested", "root", "debug", "release-error"])
def test_new_gate_carries_its_issued_nonce_through_finish_and_the_real_custody_reader(tmp_path, monkeypatch, hold):
    from ouroboros import owner_keep, task_custody, work_domain
    from ouroboros.workspace_preflight import release_finished_scratch
    from tests._store_shared import seed_result

    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    container, identity = root.parent, dict(run["scratch_ownership"])
    held = root / "held" if hold == "nested" else root
    held.mkdir(exist_ok=True)
    (held / "payload").write_bytes(b"NEW-GATE")
    reason = f"synthetic gate hold: {hold}"
    if hold != "release-error":
        test_environment.retain_tree(held, reason)
    if hold == "debug":
        monkeypatch.setenv("OUROBOROS_PREFLIGHT_KEEP", "1")
    release = pr._release_hermetic_tree
    if hold == "release-error":
        def release(*_args):
            raise OSError(reason)
    test_evidence.finish_gate(run, None, "pre_commit", release, ctx=ctx)
    row = json.loads(record.read_text())
    result = json.loads((run["path"] / "result.json").read_text())
    assert {key: row[key] for key in identity} == identity
    assert row["kept"] == result["kept"] and row["containment_tokens"] == ["synthetic-lane"]
    before = record.read_bytes(), (container / session_scratch.SCRATCH_MARKER).read_bytes()
    lstat = work_domain.lstat

    def renumbered(path):
        seen = lstat(path)
        return SimpleNamespace(st_mode=seen.st_mode, st_dev=seen.st_dev + 1, st_ino=seen.st_ino) if path == container else seen

    monkeypatch.setattr(work_domain, "lstat", renumbered)
    assert session_scratch.recorded_scratch(record) == container
    # A repeated finish re-notes this same record, never replacing its nonce or former facts.
    test_evidence.finish_gate(run, None, "pre_commit", release, ctx=ctx)
    assert (record.read_bytes(), (container / session_scratch.SCRATCH_MARKER).read_bytes()) == before
    data = pathlib.Path(ctx.drive_root)
    seed_result(data, ctx.task_id, {"status": "completed"})
    monkeypatch.setattr(session_scratch, "task_hold", lambda *_a: "")  # no process census: synthetic ended owner
    owner_keep.set_owner_keep(data, ctx.task_id, keep=True, source={"basis": "test"})
    assert [h["class"] for h in release_finished_scratch(data, lambda _t: False)["holds"]] == ["owner_keep"]
    owner_keep.set_owner_keep(data, ctx.task_id, keep=False, source={"basis": "test"})
    assert release_finished_scratch(data, lambda _t: False)["released"]
    retired = task_custody.remove_custody_trash(data)
    assert [h["class"] for h in retired["holds"]] == ["producer_retained"]
    assert (held / "payload").read_bytes() == b"NEW-GATE"
    # These exact markers were made above, never old retained data or an unknown process.
    for marker in (root / RETENTION_MARKER, held / RETENTION_MARKER, container / RETENTION_MARKER):
        marker.unlink(missing_ok=True)
    assert task_custody.remove_custody_trash(data)["removed"] == 1 and not container.exists()


def test_a_released_new_gate_removes_its_workspace_and_verified_outside_container(tmp_path, monkeypatch):
    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    test_evidence.finish_gate(run, None, "pre_commit", pr._release_hermetic_tree, ctx=ctx)
    assert not root.parent.exists() and not record.exists()
    assert json.loads((run["path"] / "result.json").read_text())["cleanup"] == "released"


@pytest.mark.parametrize("held", [True, False], ids=["release-holds", "absence-unconfirmed"])
def test_gate_cannot_remove_container_on_unconfirmed_workspace_absence(tmp_path, monkeypatch, held):
    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    worktree, container = root / "repo", root.parent
    source = tmp_path / "source"
    source.mkdir()
    repo = _make_repo(source, {"payload": "gate bytes"})
    subprocess.run(["git", "worktree", "add", "--detach", str(worktree), "HEAD"],
                   cwd=repo, check=True, capture_output=True)
    run["cleanup"] = (repo, root, worktree, True, UNCONFIRMED if held else "")
    owner = container / test_environment.PREFLIGHT_OWNER_MARKER
    owner.write_text(json.dumps({"pid": 123, "birth": "synthetic", "repo": str(repo), "materializing": False}),
                     encoding="utf-8")
    nonce = container / session_scratch.SCRATCH_MARKER
    owner_facts, nonce_bytes = json.loads(owner.read_text()), nonce.read_bytes()
    lstat, released, failed = os.lstat, False, False

    def unreadable_once(path, *args, **kwargs):
        nonlocal failed
        if released and not failed and os.fspath(path) == os.fspath(root):
            failed = True
            raise OSError(errno.EIO, "workspace observation failed")
        return lstat(path, *args, **kwargs)

    def release(*args):
        nonlocal released
        answer = pr._release_hermetic_tree(*args)
        released = True
        return answer

    try:
        with monkeypatch.context() as fault:
            fault.setattr(os, "lstat", unreadable_once)
            test_evidence.finish_gate(run, None, "pre_commit", release, ctx=ctx)
        assert json.loads(owner.read_text()) == {**owner_facts,
            "task_keep": {"root": ctx.drive_root, "task_id": ctx.task_id}}
        assert nonce.read_bytes() == nonce_bytes
        assert session_scratch.recorded_scratch(record) == container
        data = pathlib.Path(ctx.drive_root)
        assert (data / "state" / "session_scratch" / ctx.task_id / f"{container.name}.json").is_file()
        result = json.loads((run["path"] / "result.json").read_text())
        assert result["cleanup"] == "retained"
        assert _registered(repo, root) is held
        if held:
            assert UNCONFIRMED in result["retention_reason"]
            assert (worktree / "payload").read_text() == "gate bytes"
        else:
            assert failed and not root.exists()
            assert "workspace observation failed" in result["retention_reason"]
    finally:
        if held:
            retire_synthetic_gate_hold(repo, root, UNCONFIRMED)
        else:
            retire_synthetic_retention(container, f"scratch release failed: {OSError(errno.EIO, 'workspace observation failed')}")


@pytest.mark.parametrize("via", ["sweep", "trash", "finish"])
def test_busy_preflight_payload_keeps_both_proofs_until_retry(tmp_path, monkeypatch, via):
    from ouroboros import maintenance_jobs, task_custody
    from ouroboros.workspace_preflight import release_finished_scratch
    from tests._store_shared import seed_result

    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    container, data = root.parent, pathlib.Path(ctx.drive_root)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: container.parent)
    monkeypatch.setattr(maintenance_jobs, "runner_alive", lambda _row: False)
    source = tmp_path / "source"
    source.mkdir()
    repo = _make_repo(source, {"file": "synthetic"})
    run["cleanup"] = (repo, *run["cleanup"][1:])
    owner, nonce = container / test_environment.PREFLIGHT_OWNER_MARKER, container / session_scratch.SCRATCH_MARKER
    owner.write_text(json.dumps({"pid": 123, "birth": "synthetic", "repo": str(repo), "materializing": False}),
                     encoding="utf-8")
    nonce_bytes = nonce.read_bytes()
    busy = container / "payload"
    busy.mkdir()
    gone, kept = busy / "removed-before-error", busy / "still-busy"
    gone.write_bytes(b"gone")
    kept.write_bytes(b"keep until retry")

    def finish(release):
        test_evidence.finish_gate(run, None, "pre_commit", release, ctx=ctx)

    def first_error(*_args):
        raise OSError(errno.EBUSY, "workspace release interrupted after reap")

    if via != "finish":
        finish(first_error)
        assert session_scratch.recorded_scratch(record) == container
    proofs = owner.read_bytes(), nonce_bytes  # task ownership is bound only by a retained finish
    if via == "trash":
        seed_result(data, ctx.task_id, {"status": "completed"})
        monkeypatch.setattr(session_scratch, "task_hold", lambda *_a: "")
        assert release_finished_scratch(data, lambda _t: False)["released"]
        assert [h["class"] for h in task_custody.remove_custody_trash(data)["holds"]] == ["producer_retained"]
        (container / RETENTION_MARKER).unlink()  # remove only the synthetic retain note
        [record] = (data / "state" / "custody_trash").rglob("scratch.json")

    def sweep():
        old = time.time() - 25 * 3600
        os.utime(container, (old, old))  # after loss of a child, wait out the same age gate again
        return test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data)

    rmtree = shutil.rmtree

    def fail_mid_payload(path, *args, **kwargs):
        assert pathlib.Path(path) != container, "whole-container rmtree can destroy both proofs before a busy child"
        if pathlib.Path(path) == busy:
            gone.unlink()
            raise OSError(errno.EBUSY, "interrupted after deleting one payload file")
        return rmtree(path, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(shutil, "rmtree", fail_mid_payload)
        if via == "sweep":
            assert sweep() == 0
        elif via == "trash":
            report = task_custody.remove_custody_trash(data)
            assert report["removed"] == 0 and [h["class"] for h in report["holds"]] == ["removal_failed"]
        else:
            finish(pr._release_hermetic_tree)
            outcome = json.loads((run["path"] / "result.json").read_text())
            assert outcome["cleanup"] == "retained" and outcome["retention_reason"].startswith("scratch release failed:")
            assert not root.exists(), "the fault was in the outer container, not the workspace"
    assert not gone.exists() and kept.read_bytes() == b"keep until retry"
    if via == "finish":
        assert json.loads(owner.read_text()) == {**json.loads(proofs[0]),
            "task_keep": {"root": ctx.drive_root, "task_id": ctx.task_id}}
        assert nonce.read_bytes() == nonce_bytes
    else:
        assert (owner.read_bytes(), nonce.read_bytes()) == proofs
    assert session_scratch.recorded_scratch(record) == container
    if via == "trash":
        assert task_custody.remove_custody_trash(data)["removed"] == 1
    else:
        assert (container / RETENTION_MARKER).is_file()
        assert sweep() == 1
    assert not container.exists()


@pytest.mark.parametrize("case", ["before-add", "keep-after-add", "wrong-store", "taskless"])
def test_unfinished_preflight_is_swept_only_with_its_opening_custody(tmp_path, monkeypatch, case):
    from ouroboros import install_identity, maintenance_jobs, owner_keep
    from ouroboros.session_scratch_removal import bind_preflight_task
    from tests._store_shared import seed_result

    parent, repo, data = (tmp_path / name for name in ("temp", "source", "data"))
    for folder in (parent, repo, data):
        folder.mkdir()
    repo = _make_repo(repo, {"file": "git worktree bytes"})
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: parent)
    monkeypatch.setattr(test_environment, "session_scratch_parent", lambda: parent)
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_KEEP", raising=False)
    ctx = None if case == "taskless" else SimpleNamespace(
        task_id="gate-task", budget_drive_root=str(data), drive_root=str(tmp_path / "execution"))
    run = {"path": tmp_path / "evidence"}
    with install_identity.acting_as(data):
        install_id = install_identity.initialize_install()["id"]
        if ctx is not None:
            seed_result(data, ctx.task_id, {"status": "completed"})
        root = pr._open_preflight_root(run, repo, ctx)
        container, worktree = root.parent, root / "repo"
        owner = container / test_environment.PREFLIGHT_OWNER_MARKER
        payload = root / "diagnostic"
        payload.write_bytes(b"not yet finalized")
        if case == "keep-after-add":
            rc, stderr, unproven = pr._add_hermetic_worktree(repo, worktree)
            # Git can report successful worktree preparation on stderr.
            assert rc == 0, stderr
            assert unproven == ""
            assert _registered(repo, root)
            assert (worktree / "file").read_bytes() == b"git worktree bytes"
            stamp = owner.read_bytes()
            assert json.loads(stamp)["materializing"] is False
            assert json.loads(stamp)["task_keep"] == {
                "root": str(data.resolve()), "task_id": ctx.task_id, "install_id": install_id}
            bind_preflight_task(container, data, ctx.task_id)  # same binder the finisher uses
            assert owner.read_bytes() == stamp

        old = time.time() - 25 * 3600
        os.utime(container, (old, old))
        liveness = True
        monkeypatch.setattr(maintenance_jobs, "runner_alive", lambda _row: liveness)
        assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data) == 0
        liveness = None
        assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data) == 0
        liveness = False
        assert not run["path"].exists() and not (data / "state" / "session_scratch").exists()
        if case == "keep-after-add":
            assert owner_keep.set_owner_keep(data, ctx.task_id, keep=True, source={"basis": "test"})["status"] == "kept"
            assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data) == 0
            assert _registered(repo, root) and payload.read_bytes() == b"not yet finalized"
            assert owner.read_bytes() == stamp
            assert owner_keep.set_owner_keep(data, ctx.task_id, keep=False, source={"basis": "test"})["status"] == "released"
        elif case == "wrong-store":
            foreign = tmp_path / "foreign"
            foreign.mkdir()
            with monkeypatch.context() as fault:
                fault.setattr(owner_keep, "gate", lambda *_a, **_kw: pytest.fail("foreign store reached Keep gate"))
                assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=foreign) == 0
            assert not list(foreign.iterdir()) and payload.read_bytes() == b"not yet finalized"
        elif case == "taskless":
            monkeypatch.setattr(owner_keep, "gate", lambda *_a, **_kw: pytest.fail("taskless sweep read a task"))
        assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data) == 1
        assert not container.exists() and not _registered(repo, root)


@pytest.mark.parametrize('owner_kind', ['task-stamp', 'stamp-without-note', 'legacy-task-note',
                                        'legacy-without-note', 'failed-handoff', 'failed-retirement', 'taskless'])
def test_aged_failed_preflight_respects_keep_before_git_and_payload(tmp_path, monkeypatch, owner_kind):
    from ouroboros import maintenance_jobs, owner_keep, workspace_preflight
    from ouroboros.task_custody import _STAGING_DIR
    from tests._store_shared import seed_result

    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    container, data, worktree = root.parent, pathlib.Path(ctx.drive_root), root / 'repo'
    monkeypatch.setattr(test_environment, 'session_scratch_parent', lambda: container.parent)
    monkeypatch.setattr(maintenance_jobs, 'runner_alive', lambda _row: False)
    source = tmp_path / 'source'
    source.mkdir()
    repo = _make_repo(source, {'file': 'git worktree contents'})
    subprocess.run(['git', 'worktree', 'add', '--detach', str(worktree), 'HEAD'],
                   cwd=repo, check=True, capture_output=True)
    run['cleanup'] = (repo, root, worktree, True, '')
    owner = container / test_environment.PREFLIGHT_OWNER_MARKER
    stamp = {'pid': 123, 'birth': 'synthetic', 'repo': str(repo), 'materializing': False}
    if owner_kind == 'taskless':
        stamp['task_keep'] = {'root': str(data.resolve()), 'task_id': None}
    owner.write_text(json.dumps(stamp), encoding='utf-8')
    payload = container / 'probe.log'
    payload.write_bytes(b'unreleased diagnostics')

    release_error = OSError(errno.EBUSY, 'failed release after the runner returned')

    def failed_release(*_args):
        raise release_error

    with monkeypatch.context() as fault:
        if owner_kind == 'failed-handoff':
            write = test_evidence.write_record

            def fail_scratch_record(path, value):
                if pathlib.Path(path).resolve() == record.resolve():
                    raise OSError(errno.EBUSY, 'could not publish scratch to the task drive')
                return write(path, value)

            fault.setattr(test_evidence, 'write_record', fail_scratch_record)
        test_evidence.finish_gate(run, None, 'pre_commit', failed_release, ctx=None if owner_kind == 'taskless' else ctx)
    assert json.loads((run['path'] / 'result.json').read_text())['cleanup'] == 'retained'
    if owner_kind.startswith('legacy-'):  # the prior writer published the record without this stamp field
        owner.write_text(json.dumps(stamp), encoding='utf-8')
    note = data / 'state' / 'session_scratch' / ctx.task_id / f'{container.name}.json'
    if owner_kind.endswith('without-note'):
        note.unlink()  # reproduce loss of the best-effort index; the original record is still owned
    if owner_kind in {'taskless', 'failed-handoff', 'stamp-without-note', 'legacy-without-note'}:
        assert not note.exists()
    now = time.time() - 25 * 3600
    os.utime(container, (now, now))

    def sweep():
        return test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data)

    if owner_kind != 'taskless':
        seed_result(data, ctx.task_id, {'status': 'completed'})
        if owner_kind == 'failed-retirement':
            with monkeypatch.context() as fault:
                fault.setattr(session_scratch, 'task_hold', lambda *_a: '')
                fault.setattr(workspace_preflight, '_publish_released', failed_release)
                retirement = workspace_preflight.release_finished_scratch(data, lambda _t: False)
            assert retirement['errors'] and not record.exists() and note.exists()
            [staged] = (data / _STAGING_DIR).rglob('scratch.json')
            assert session_scratch.recorded_scratch(staged) == container
        if owner_kind == 'failed-handoff':
            assert not record.exists()
            assert json.loads(owner.read_text())['task_keep']['task_id'] == ctx.task_id
        elif owner_kind != 'failed-retirement':
            assert session_scratch.recorded_scratch(record) == container
        kept = owner_keep.set_owner_keep(data, ctx.task_id, keep=True, source={'basis': 'test'})
        assert kept['status'] == 'kept'
        if owner_kind not in {'failed-handoff', 'failed-retirement'}:
            assert str(container) in kept['retained']
        proofs = owner.read_bytes(), (container / session_scratch.SCRATCH_MARKER).read_bytes()
        assert sweep() == 0
        assert _registered(repo, root) and (worktree / 'file').is_file() and payload.read_bytes() == b'unreleased diagnostics'
        assert (owner.read_bytes(), (container / session_scratch.SCRATCH_MARKER).read_bytes()) == proofs
        assert owner_keep.set_owner_keep(data, ctx.task_id, keep=False, source={'basis': 'test'})['status'] == 'released'
        if owner_kind == 'legacy-without-note':
            assert sweep() == 0  # even after release, missing evidence still does not prove a taskless origin
            assert _registered(repo, root) and payload.read_bytes() == b'unreleased diagnostics'
            assert retire_synthetic_retention(container, f'scratch release failed: {release_error}')
            return
    else:
        assert not record.exists()
        monkeypatch.setattr(owner_keep, 'is_kept', lambda *_a: pytest.fail('taskless sweep read a task'))
    assert sweep() == 1 and not _registered(repo, root) and not container.exists()


@pytest.mark.parametrize('mismatch', ['identity-free-root', 'taskless-root', 'install-id'])
def test_preflight_sweep_does_not_take_custody_from_a_different_store(tmp_path, monkeypatch, mismatch):
    from ouroboros import install_identity, maintenance_jobs, owner_keep

    _run, ctx, root, _record = _file_gate(tmp_path, monkeypatch)
    container, data = root.parent, pathlib.Path(ctx.drive_root).resolve()
    other = tmp_path / 'other-data'
    other.mkdir()
    monkeypatch.setattr(test_environment, 'session_scratch_parent', lambda: container.parent)
    monkeypatch.setattr(maintenance_jobs, 'runner_alive', lambda _row: False)
    source = tmp_path / 'source'
    source.mkdir()
    repo = _make_repo(source, {'file': 'kept Git worktree bytes'})
    subprocess.run(['git', 'worktree', 'add', '--detach', str(root / 'repo'), 'HEAD'],
                   cwd=repo, check=True, capture_output=True)
    binding = {'root': str(other), 'task_id': None if mismatch == 'taskless-root' else ctx.task_id}
    if mismatch == 'install-id':
        with install_identity.acting_as(data):
            old = install_identity.initialize_install()['id']
        assert old and install_identity.recorded_id(data) == old
        binding.update(root=str(data), install_id='older-installation-id')
    owner = container / test_environment.PREFLIGHT_OWNER_MARKER
    owner.write_text(json.dumps({'pid': 123, 'birth': 'synthetic', 'repo': str(repo),
                                 'materializing': False, 'task_keep': binding}), encoding='utf-8')
    preflight_marks = (owner, container / session_scratch.SCRATCH_MARKER)
    original = tuple(mark.read_bytes() for mark in preflight_marks)
    monkeypatch.setattr(owner_keep, 'gate', lambda *_a, **_kw: pytest.fail('unproven owner reached Keep gate'))
    old = time.time() - 25 * 3600
    os.utime(container, (old, old))
    assert test_evidence.sweep_abandoned_preflight_trees(repo, data_root=data) == 0
    assert _registered(repo, root) and (root / 'repo' / 'file').read_text() == 'kept Git worktree bytes'
    assert tuple(mark.read_bytes() for mark in preflight_marks) == original
    assert not list(other.iterdir())


@pytest.mark.parametrize("fault", ["carrier-lost", "nonce-changed", "record-write"])
def test_an_unknown_or_failed_new_gate_writer_never_invents_ownership_or_removes_the_retained_tree(
        tmp_path, monkeypatch, capsys, fault):
    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    container = root.parent
    if fault != "carrier-lost":
        test_environment.retain_tree(root, "synthetic hold")
    (root / "payload").write_bytes(b"KEPT")
    if fault == "carrier-lost":
        run.pop("scratch_ownership")
    elif fault == "nonce-changed":
        (container / session_scratch.SCRATCH_MARKER).write_bytes(b"f" * 32 + b"\n")
    else:
        write = test_evidence.write_record

        def failed(path, value):
            if pathlib.Path(path).name == "scratch.json":
                raise OSError("synthetic record write failure")
            return write(path, value)
        monkeypatch.setattr(test_evidence, "write_record", failed)
    test_evidence.finish_gate(run, None, "pre_commit", pr._release_hermetic_tree, ctx=ctx)
    assert not record.exists() and (root / "payload").read_bytes() == b"KEPT"
    assert "PREFLIGHT_EVIDENCE_INCOMPLETE" in capsys.readouterr().err
    assert not list((tmp_path / "data").rglob("scratch.json")), "no legacy fallback or root adoption"
    result = json.loads((run["path"] / "result.json").read_text())
    assert result["diagnostics_incomplete"] and result["evidence_errors"]
    reason = result["retention_reason"]
    assert reason == "synthetic hold" or reason.startswith("gate scratch identity unconfirmed:")
    assert retire_synthetic_retention(root, "synthetic hold", reason, "hermetic preflight: synthetic hold")


@pytest.mark.parametrize("fault", ["unwritable", "unpublished"])
@pytest.mark.parametrize("held", [False, True], ids=["removal-failed", "already-held"])
def test_a_whole_root_keep_without_a_confirmed_marker_is_unconfirmed_and_gets_no_deletable_record(
        tmp_path, monkeypatch, capsys, held, fault):
    run, ctx, root, record = _file_gate(tmp_path, monkeypatch)
    (tmp_path / "source").mkdir()
    repo = _make_repo(tmp_path / "source", {"a.txt": "a\n"})
    worktree = root / "repo"
    worktree.rmdir()
    git = ["git", "-C", str(repo), "worktree"]
    subprocess.run([*git, "add", "-q", "--detach", str(worktree), "HEAD"], check=True, capture_output=True)
    subprocess.run([*git, "lock", "--reason", "operator hold", str(worktree)], check=True, capture_output=True)
    (root / "payload").write_bytes(b"KEPT")
    hold = "synthetic lane never proven gone" if held else ""
    run.update(execution="executed", cleanup=(repo, root, worktree, True, hold))
    marker = root / RETENTION_MARKER
    if fault == "unwritable":
        marker.mkdir()  # a real refusal to append, on any OS and uid
    else:
        def unreadable(_declaration):
            raise PermissionError("synthetic unreadable declaration above the root")
        monkeypatch.setattr(test_environment, "_declared_scratch", unreadable)
    try:
        test_evidence.finish_gate(run, "synthetic red", "pre_commit", pr._release_hermetic_tree, ctx=ctx)
        result = json.loads((run["path"] / "result.json").read_text(encoding="utf-8"))
        assert (result["verdict"], result["execution"], result["cleanup"]) == ("synthetic red", "executed", "unconfirmed")
        reason = result["retention_reason"]
        assert reason.startswith(hold if held else "git worktree removal failed: ")
        assert held or "operator hold" in reason
        assert reason.endswith("; retention marker not confirmed")
        if fault == "unpublished":  # written, but never told to the enclosing layers
            said = [hold, f"hermetic preflight: {hold}"] if held else [reason.removesuffix("; retention marker not confirmed")]
            assert retire_synthetic_retention(root, *said)
        assert result["kept"] == [] and not record.exists()
        stderr = capsys.readouterr().err
        assert f"PREFLIGHT_CLEANUP_UNCONFIRMED {root.parent}: {reason}" in stderr
        assert "PREFLIGHT_RETAINED" not in stderr
        assert (root / "payload").read_bytes() == b"KEPT" and (worktree / "a.txt").is_file()
    finally:
        if marker.is_dir():
            marker.rmdir()
        subprocess.run([*git, "unlock", str(worktree)], check=True, capture_output=True)
        subprocess.run([*git, "remove", "--force", str(worktree)], check=True, capture_output=True)


@pytest.mark.parametrize("mismatch", [False, True])
def test_a_former_kept_gate_record_stays_v1_byte_for_byte_and_still_holds_a_device_mismatch(
        tmp_path, monkeypatch, mismatch):
    parent = (tmp_path / "temp").resolve()
    root = parent / "obs-old-gate"
    root.mkdir(parents=True)
    (root / "payload").write_bytes(b"LEGACY")
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: parent)
    data = tmp_path / "data"
    ctx = SimpleNamespace(task_id="old-task", drive_root=str(data))
    record = data / "task_drives" / ctx.task_id / "session_scratch_owners" / root.name / "scratch.json"
    record.parent.mkdir(parents=True)
    seen = root.lstat()
    row = {"schema_version": 1, "path": str(root), "identity": [seen.st_dev, seen.st_ino + mismatch],
           "kept": [{"path": str(root), "reasons": ["former facts"]}], "containment_tokens": ["old-token"]}
    test_evidence.write_record(record, row)  # the former writer's exact shape is the negative control
    before = record.read_bytes()
    if mismatch:
        with pytest.raises(session_scratch.ScratchIdentityMismatch):
            test_evidence.record_kept_scratch(ctx, root, [], ["new-token"])
        assert session_scratch.release_session_scratch(record.parents[2])[0]["class"] == "identity_unverified"
    else:
        test_evidence.record_kept_scratch(ctx, root, [], ["new-token"])
        assert session_scratch.recorded_scratch(record) == root
    assert record.read_bytes() == before and (root / "payload").read_bytes() == b"LEGACY"
    assert not (root / session_scratch.SCRATCH_MARKER).exists(), "no opportunistic v1 migration"


# --- Retiring a hold the test itself manufactured


def _held_gate(tmp_path, marker: bytes):
    """A real worktree registered under a gate root whose marker holds ``marker``."""
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    temp_root = (tmp_path / "preflight-root").resolve()
    temp_root.mkdir()
    subprocess.run(["git", "worktree", "add", "--detach", str(temp_root / "repo"), "HEAD"],
                   cwd=repo, check=True, capture_output=True)
    (temp_root / RETENTION_MARKER).write_bytes(marker)
    return repo, temp_root


SYNTHETIC = f"{UNCONFIRMED}\nhermetic preflight: {UNCONFIRMED}\n".encode()


def test_a_synthetic_gate_hold_is_retired_with_its_worktree(tmp_path):
    repo, temp_root = _held_gate(tmp_path, SYNTHETIC)
    for nested in (temp_root / "repo" / "tests", temp_root / "logs"):
        nested.mkdir(exist_ok=True)
        assert test_environment.retain_tree(nested, "nested hold")
        assert not retire_synthetic_gate_hold(repo, temp_root, UNCONFIRMED)
        assert (temp_root / RETENTION_MARKER).read_bytes() == SYNTHETIC
        assert (nested / RETENTION_MARKER).read_text(encoding="utf-8") == "nested hold\n"
        assert (temp_root / "repo").is_dir() and _registered(repo, temp_root)
        assert retire_synthetic_retention(nested, "nested hold")
    assert retire_synthetic_gate_hold(repo, temp_root, UNCONFIRMED) is True
    assert not (temp_root / RETENTION_MARKER).exists() and not (temp_root / "repo").exists()
    assert not _registered(repo, temp_root)


@pytest.mark.parametrize("marker", [
    pytest.param(SYNTHETIC + b"pid 77 is still alive\n", id="mixed"),
    pytest.param(b"pid 77 is still alive\n", id="changed"),
    pytest.param(b"\xff\xfe not a reason\n", id="unreadable"),
    pytest.param(SYNTHETIC, id="removal_failed"),
])
def test_a_hold_the_test_cannot_prove_synthetic_keeps_marker_and_worktree(tmp_path, marker):
    repo, temp_root = _held_gate(tmp_path, marker)
    worktree = temp_root / "repo"
    removal_failed = marker == SYNTHETIC
    if removal_failed:  # --force once cannot remove a locked worktree
        subprocess.run(["git", "worktree", "lock", str(worktree)], cwd=repo, check=True, capture_output=True)
    try:
        assert retire_synthetic_gate_hold(repo, temp_root, UNCONFIRMED) is False
        assert (temp_root / RETENTION_MARKER).read_bytes() == marker
        assert worktree.is_dir() and _registered(repo, temp_root)
    finally:  # everything above was manufactured here
        subprocess.run(["git", "worktree", "unlock", str(worktree)], cwd=repo, capture_output=True)
        subprocess.run(["git", "worktree", "remove", "--force", str(worktree)], cwd=repo, capture_output=True)
        (temp_root / RETENTION_MARKER).unlink(missing_ok=True)


# --- safe_test


def _launcher(tmp_path, *options, command=None):
    evidence = tmp_path / "evidence"
    return subprocess.run(
        [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py"), "--temp-parent", str(tmp_path),
         "--evidence-dir", str(evidence), *options, "--", *(command or [str(tmp_path / "no-such-command")])],
        cwd=REPO, capture_output=True, text=True, timeout=120), evidence


def _only_result(evidence):
    [run] = [path for path in pathlib.Path(evidence).glob("run-*") if (path / "result.json").is_file()]
    return run, json.loads((run / "result.json").read_text(encoding="utf-8"))


def test_the_launcher_reports_a_missing_command_red_and_releases_its_root(tmp_path):
    result, evidence = _launcher(tmp_path)
    run, record = _only_result(evidence)
    final, root = result.stderr.splitlines()[-1].split(" ", 1)
    assert result.returncode == 2 and final == "SAFE_TEST_RELEASED" and not pathlib.Path(root).exists(), result.stderr
    assert "SAFE_TEST_ERROR FileNotFoundError" in result.stderr
    assert record["execution"] == "not_run" and "FileNotFoundError" in record["launch_error"]
    assert (record["returncode"], record["evidence_error"], record["containment_error"]) == (2, "", "")
    assert (record["retention_reason"], record["cleanup"]["retained"]) == ("", [])
    assert "FileNotFoundError" in json.loads(next(run.glob("command-*/result.json")).read_text())["launch_error"]


def test_the_launchers_explicit_keep_retains_a_missing_commands_root(tmp_path):
    result, evidence = _launcher(tmp_path, "--keep")
    _run, record = _only_result(evidence)
    final, root = result.stderr.splitlines()[-1].split(" ", 1)
    try:
        assert result.returncode == 2 and final == "SAFE_TEST_RETAINED", result.stderr
        assert record["retention_reason"] == "debug retention" and record["execution"] == "not_run"
    finally:
        retire_synthetic_retention(root, "debug retention")


def test_a_green_command_whose_child_wrote_bytecode_still_releases_its_root(tmp_path):
    """The launcher declares the bytecode prefix it creates: a child that compiles a module under
    `PYTHONPYCACHEPREFIX` (test processes, nested runners) leaves nothing undeclared, so the root is released."""
    code = ("import os, pathlib; pyc = pathlib.Path(os.environ['PYTHONPYCACHEPREFIX']) / 'pkg' / 'mod.cpython-310.pyc'; "
            "pyc.parent.mkdir(parents=True); pyc.write_bytes(b'0'); print(os.environ['PYTHONPYCACHEPREFIX'])")
    result, evidence = _launcher(tmp_path, command=[sys.executable, "-c", code])
    _run, record = _only_result(evidence)
    final, root = result.stderr.splitlines()[-1].split(" ", 1)
    assert result.returncode == 0 and final == "SAFE_TEST_RELEASED" and not pathlib.Path(root).exists(), result.stderr
    assert result.stdout.strip().splitlines()[-1].startswith(root) and record["retention_reason"] == ""


def _stage_two(tmp_path, monkeypatch):
    root, checkout = tmp_path / "run", tmp_path / "checkout"
    checkout.mkdir()
    test_environment.isolated_environment(root, checkout)
    monkeypatch.setenv("OUROBOROS_TEST_TEMP_ROOT", str(root))
    return root, checkout, test_evidence.diagnostic_directory(tmp_path / "evidence", "launch")


COMMAND = [sys.executable, "-c", "import time; time.sleep(600)", "refused-workload"]


def _no_handle(monkeypatch):
    """The real root is created, then the container cannot hand it over."""
    def attach(*_a):
        raise RuntimeError("controlled custody failure")

    monkeypatch.setattr(ProcessLifeline, "attach", attach)


@posix_only
@pytest.mark.parametrize("fault,execution", [("refused", "not_run"), ("no_handle", "attempted")])
def test_stage_two_releases_a_failed_launch_once_its_reap_is_clean(tmp_path, monkeypatch, fault, execution):
    root, checkout, parent = _stage_two(tmp_path, monkeypatch)
    if fault == "refused":
        _popen_refusing(monkeypatch, "refused-workload")
    else:
        _no_handle(monkeypatch)
    assert safe_test_supervisor.main(root, checkout, COMMAND, evidence_parent=parent) == 2
    _run, record = _only_result(parent)
    assert (record["execution"], record["evidence_error"], record["retention_reason"]) == (execution, "", "")
    assert record["launch_error"] and not root.exists()
    assert (record["kept"], record["containment_tokens"]) == ([], []), "a released run records nothing kept"


@posix_only
@pytest.mark.parametrize("hold,reason", [
    ("first_reap_unconfirmed", UNCONFIRMED), ("guardian_unsettled", GUARDIAN_UNSETTLED), ("evidence_lost", "evidence/cleanup incomplete: controlled evidence loss"),
])
def test_every_real_reason_still_holds_a_failed_launchs_scratch(tmp_path, monkeypatch, hold, reason):
    root, checkout, parent = _stage_two(tmp_path, monkeypatch)
    if hold == "no_handle_unconfirmed":
        _no_handle(monkeypatch)
    else:
        _popen_refusing(monkeypatch, "refused-workload")
    if "unconfirmed" in hold:
        _first_reap_unconfirmed(monkeypatch)
    elif hold == "guardian_unsettled":
        _guardian_unsettled(monkeypatch)
    elif hold == "evidence_lost":
        real = safe_test_supervisor.write_record

        def lost(path, value):
            if pathlib.Path(path).name == "result.json":
                raise OSError("controlled evidence loss")
            real(path, value)

        monkeypatch.setattr(safe_test_supervisor, "write_record", lost)
    try:
        assert safe_test_supervisor.main(root, checkout, COMMAND, evidence_parent=parent, keep=hold == "keep") == 2
        assert root.is_dir() and reason in (root / RETENTION_MARKER).read_text(encoding="utf-8")
        if hold != "evidence_lost":
            _run, record = _only_result(parent)
            assert reason in record["retention_reason"] and record["launch_error"]
            assert record["kept"] == [{"path": str(root), "reasons": [record["retention_reason"].split("\n")[0]]}]
            assert [token.split("_")[:3] for token in record["containment_tokens"]] == [["OURO", "PROC", "CONTAINER"]]
    finally:
        retire_synthetic_retention(root, reason)


def test_a_source_gap_inside_the_scratch_holds_a_failed_launch(tmp_path, monkeypatch):
    root, _unused, parent = _stage_two(tmp_path, monkeypatch)
    test_environment.declare_scratch(root, "body-process")
    source = root / "source"
    source.mkdir()
    _popen_refusing(monkeypatch, "refused-workload")

    def capture_gap(*_args):
        raise OSError("controlled capture failure")

    monkeypatch.setattr(safe_test_supervisor, "source_evidence", capture_gap)
    gap = "test source evidence incomplete: recipe not recorded (OSError: controlled capture failure)"
    try:
        assert safe_test_supervisor.main(root, source, COMMAND, evidence_parent=parent) == 2
        _run, record = _only_result(parent)
        assert source.is_dir() and record["source_gap"] and "retention marker" in record["retention_reason"]
        assert gap in (root / RETENTION_MARKER).read_text(encoding="utf-8")
    finally:
        retire_synthetic_retention(root, gap, f"retention marker or unreadable subtree: {root / RETENTION_MARKER}")

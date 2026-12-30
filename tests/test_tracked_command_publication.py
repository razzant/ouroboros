"""Tracked children against the generation's stop: admission, publication and the honest outcome.

Every producer starts its child through ``shell_process.tracked_start``. Real sleepers stand in for
the children; a hold on Popen's RETURN puts a start in flight exactly where the stop meets it (the
OB1656 witness schedules). Only children these tests started are signalled, and each is reaped. The
restart exit's own finalization (``exit_finalization``) is the one start a finished stop admits: the
real deferred Restore over isolated Git and store roots, and Panic still ending it.
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import extension_process_runner, owned_shutdown
from ouroboros.marketplace import isolated_deps
from ouroboros.platform_layer import subprocess_new_group_kwargs
from ouroboros.tools import shell_process, skill_exec, skill_preflight
from supervisor import git_ops, git_ops_reset, update_merge
from tests._shared import calls_function, wait_test_child_stop
from tests._store_switch_fixtures import git, switch_root as _switch_root, target_repo as _switch_target_repo
from tests._tracked_process_fixtures import fake_tree_read

switch_root, target_repo = _switch_root, _switch_target_repo  # real store roots; ``old`` lacks the stores

SLEEP = [sys.executable, "-c", "import time; time.sleep(60)"]


def test_tracked_registry_publishers_start_through_tracked_start():
    """A bounded helper the tracked registry names (``_active_subprocesses``) counts its start before
    Popen, is refused once the generation's stop door began and publishes the returned handle, all
    through ``shell_process.tracked_start``; a raw ``add`` can hide a child from that stop."""
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    offenders = []
    for base in ("ouroboros", "supervisor"):
        for path in (repo_root / base).rglob("*.py"):
            rel = path.relative_to(repo_root).as_posix()
            if rel in ("ouroboros/tools/shell_process.py", "ouroboros/tools/shell.py"):
                continue  # the registry's owner and its facade
            text = path.read_text(encoding="utf-8", errors="replace")
            if "_active_subprocesses.add(" in text or (
                    "_active_subprocesses.discard(" in text and "tracked_start()" not in text):
                offenders.append(rel)
    assert not offenders, f"tracked children published without shell_process.tracked_start: {offenders}"


@pytest.fixture
def registry(monkeypatch, tmp_path):
    """This test's view of the one tracked registry; every child it started is reaped afterwards."""
    saved = set(shell_process._active_subprocesses)
    shell_process._active_subprocesses.clear()
    monkeypatch.setattr(shell_process, "_panic_requested", False)
    monkeypatch.setattr(shell_process, "_spawning_subprocesses", 0)
    monkeypatch.setattr(owned_shutdown, "_stop_budget_sec", lambda: 5.0)
    started, data = [], tmp_path / "data"
    data.mkdir()
    yield SimpleNamespace(started=started, data=data, errors=[])
    for proc in started:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)
        # Settled only once its containment measures empty, never at the root's exit: a Windows venv python.exe is a
        # redirector whose interpreter child ends a moment after it (``_tree_remains``).
        _wait(lambda proc=proc: shell_process.retire_tracked(proc), why=lambda proc=proc: f"tree of {proc.pid} still runs")
    shell_process._active_subprocesses.clear()
    shell_process._active_subprocesses.update(saved)


def _wait(predicate, timeout=10.0, why=lambda: ""):
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, f"condition not reached {why()}"
        time.sleep(0.01)


def _producer(reg, hold=None, cmd=SLEEP, scope=contextlib.nullcontext):
    """A minimal tracked producer: count, Popen (born contained, as every producer's child is), optionally pause
    before publishing, publish."""
    def run():
        try:
            with scope(), shell_process.tracked_start() as publish:
                proc = shell_process.contained_popen(subprocess.Popen, cmd, stdin=subprocess.DEVNULL,
                                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                                     **subprocess_new_group_kwargs())
                reg.started.append(proc)
                if hold is not None:
                    assert hold.wait(30), "the test never released the publication"
                publish(proc)
        except BaseException as exc:  # recorded for the assertion, never swallowed silently
            reg.errors.append(exc)

    thread = threading.Thread(target=run, name="tracked-producer", daemon=True)
    thread.start()
    return thread


def _stopped(proc):
    return wait_test_child_stop(proc.pid, timeout_sec=5)["child_stopped"]


def test_a_begun_stop_or_emergency_latch_refuses_a_start_before_its_popen(registry, monkeypatch):
    popen = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: popen.append(a))
    owned_shutdown.begin_owned_stop(registry.data)
    with pytest.raises(shell_process.CommandAdmissionClosed, match="stop has begun") as refused:
        with shell_process.tracked_start():
            subprocess.Popen(SLEEP)
    assert refused.value.process_not_started is True and shell_process._spawning_subprocesses == 0
    monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", owned_shutdown._Stop())
    monkeypatch.setattr(shell_process, "_panic_requested", True)
    with pytest.raises(shell_process.CommandAdmissionClosed, match="Emergency Stop"):
        with shell_process.tracked_start():
            subprocess.Popen(SLEEP)
    assert popen == [] and shell_process._spawning_subprocesses == 0


def test_the_stop_waits_for_a_start_in_flight_and_its_starter_ends_the_late_child(registry):
    hold = threading.Event()
    producer = _producer(registry, hold)
    _wait(lambda: registry.started and shell_process._spawning_subprocesses == 1)
    child = registry.started[0]
    owned_shutdown.begin_owned_stop(registry.data)
    outcome = {}
    stop = threading.Thread(target=lambda: outcome.update(owned_shutdown.stop_owned_work(registry.data)))
    stop.start()
    time.sleep(0.3)
    assert stop.is_alive(), "the stop waits for the publication its count still owes"
    assert child.poll() is None and child not in shell_process._active_subprocesses
    hold.set()
    stop.join(10)
    producer.join(10)
    assert not stop.is_alive() and not registry.errors
    assert _stopped(child), "published into a begun stop: its own starter ended it"
    assert outcome["state"] == "completed" and outcome["memory_unconfirmed"] == {}
    assert child not in shell_process._active_subprocesses and shell_process._spawning_subprocesses == 0


@pytest.mark.parametrize("case", ["measured_stop", "unconfirmed_job", "fallback_root_only", "fallback_measured_job",
                                  "git_refusal", "panic_request"])
def test_late_git_job_publication_preserves_the_ordinary_stop_exit(monkeypatch, tmp_path, case):
    """Real publication and Git classification, with only a stand-in Job and no process or signal."""
    from ouroboros import platform_layer
    from ouroboros.review_copy_write import OWNED_STOP_EXIT

    job, handle, tracked, requests = object(), object(), set(), []
    fallback = case.startswith("fallback_")
    unconfirmed = case in {"unconfirmed_job", "fallback_root_only"}

    class Git:
        pid, _handle = 2**31 - 2, handle
        returncode = stdin = stdout = stderr = None

        def __init__(self):
            self._ouroboros_job = job  # contained_popen publishes the witness on the instance

        def poll(self):
            return self.returncode

        def communicate(self, **_kwargs):
            # A normal Git refusal looks like the old late publication's default exit code.
            if self.returncode is None:
                self.returncode = 1
            return b"", b"fixture"

    proc, door = Git(), {"stopping": False}

    def spawn(*_args, **_kwargs):
        assert shell_process._spawning_subprocesses == 1 and not tracked
        if case == "panic_request":
            shell_process._panic_requested = True
        else:
            door["stopping"] = case != "git_refusal"
        return proc

    def terminate(handle, code=1):
        assert handle is job and proc in tracked and shell_process._spawning_subprocesses == 1
        requests.append(("job", code))
        if fallback:
            return "fixture Job termination refused"
        proc.returncode = code
        return ""

    def terminate_root(target, code):
        assert fallback and target is handle and proc in tracked
        requests.append(("handle", code))
        proc.returncode = code

    def measure(target):
        assert target is job
        return None if unconfirmed else proc.returncode is None

    def unexpected(*_args, **_kwargs):
        pytest.fail("the Job double must not reach a process spawn, walk, or POSIX signal")

    for module in (shell_process, platform_layer):
        monkeypatch.setattr(module, "IS_WINDOWS", True)
        monkeypatch.setattr(module, "retained_child_group", unexpected)
        monkeypatch.setattr(module, "kill_process_tree", unexpected)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", unexpected)
    monkeypatch.setattr(platform_layer, "terminate_job", terminate)
    monkeypatch.setitem(sys.modules, "_winapi", SimpleNamespace(TerminateProcess=terminate_root))
    monkeypatch.setattr(git_ops, "subprocess", SimpleNamespace(
        Popen=unexpected, PIPE=subprocess.PIPE, TimeoutExpired=subprocess.TimeoutExpired,
        SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(shell_process, "_panic_requested", False)
    monkeypatch.setattr(shell_process, "_spawning_subprocesses", 0)
    monkeypatch.setattr(shell_process, "_active_subprocesses", tracked)
    monkeypatch.setattr(shell_process, "stop_begun", lambda: door["stopping"])
    monkeypatch.setattr(shell_process, "maintain_tracked_children", lambda: None)
    monkeypatch.setattr(shell_process, "contained_popen", spawn)
    monkeypatch.setattr(shell_process, "job_has_running_member", measure)

    def run():
        return git_ops._run_git_process_bounded(
            ["fixture-git", "worktree", "add"], cwd=tmp_path, timeout=1, text=False,
            require_settled=True, stop_code=OWNED_STOP_EXIT)

    if case not in {"git_refusal", "panic_request"}:
        with pytest.raises(subprocess.SubprocessError, match=f"rc {OWNED_STOP_EXIT}") as outcome:
            run()
        assert outcome.value.tree_ended is not unconfirmed
        assert requests == [("job", OWNED_STOP_EXIT)] + ([("handle", OWNED_STOP_EXIT)] if fallback else [])
    else:
        assert run() == (1, b"", b"fixture")
        assert requests == ([("job", 1)] if case == "panic_request" else [])
    assert tracked == ({proc} if unconfirmed else set())
    assert shell_process._spawning_subprocesses == 0


def test_a_start_still_inside_popen_at_the_deadline_keeps_the_outcome_unconfirmed(registry, monkeypatch):
    monkeypatch.setattr(owned_shutdown, "_stop_budget_sec", lambda: 0.4)
    hold = threading.Event()
    producer = _producer(registry, hold)
    _wait(lambda: registry.started and shell_process._spawning_subprocesses == 1)
    child = registry.started[0]
    report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 0.2)
    assert report == {"state": "unconfirmed", "pids": [], "unpublished": 1}
    outcome = owned_shutdown.stop_owned_work(registry.data)
    assert outcome["state"] == "unconfirmed" and outcome["unconfirmed"] == [], "no durable record names it"
    # Its owner waits until the same deadline, so at it the owner is unfinished or has its own report.
    assert outcome["memory_unconfirmed"]["commands"] in ({"state": "unfinished"}, report)
    assert child.poll() is None, "the finite deadline cannot reach an unpublished child"
    hold.set()
    producer.join(10)
    assert _stopped(child), "the late publication meets the stop and its starter ends the child"
    _wait(lambda: shell_process.unsettled_tracked_children() is None,
          why=lambda: f"its tree is still unsettled: {shell_process.unsettled_tracked_children()}")
    joined = owned_shutdown.stop_owned_work(registry.data)  # a later door joins; it never claims completion
    assert joined["state"] == "unconfirmed"


def test_a_publication_during_the_kill_loop_keeps_its_name_until_its_exit(registry, monkeypatch):
    """The witnessed erasure: a child published after the snapshot was dropped by a registry-wide clear."""
    early = shell_process.contained_popen(subprocess.Popen, SLEEP, **subprocess_new_group_kwargs())
    registry.started.append(early)
    shell_process._active_subprocesses.add(early)
    hold = threading.Event()
    producer = _producer(registry, hold)
    _wait(lambda: len(registry.started) == 2 and shell_process._spawning_subprocesses == 1)
    late = registry.started[1]
    end, entered = shell_process._end_tree, []

    def end_then_let_the_late_start_publish(proc):
        end(proc)  # the stop's per-child end: a POSIX group kill, or a Windows child's own Job
        if proc is early and not entered:
            entered.append(proc)
            hold.set()  # the late child is published while this loop still runs
            _wait(lambda: late in shell_process._active_subprocesses)

    monkeypatch.setattr(shell_process, "_end_tree", end_then_let_the_late_start_publish)
    outcome = owned_shutdown.stop_owned_work(registry.data)
    producer.join(10)
    assert entered == [early] and _stopped(early) and _stopped(late)
    assert outcome["state"] == "completed" and outcome["memory_unconfirmed"] == {}
    assert not shell_process._active_subprocesses, "only handles whose exit was observed left the registry"


def test_an_unconfirmed_kill_keeps_its_handle_and_says_so(registry, monkeypatch):
    monkeypatch.setattr(owned_shutdown, "_stop_budget_sec", lambda: 0.4)
    child = shell_process.contained_popen(subprocess.Popen, SLEEP, **subprocess_new_group_kwargs())
    registry.started.append(child)
    shell_process._active_subprocesses.add(child)
    monkeypatch.setattr(shell_process, "_end_tree", lambda proc: None)  # a request that ends nothing, POSIX group or Job
    report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 0.3)
    assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
    assert child in shell_process._active_subprocesses and child.poll() is None, "a sent request is no exit proof"
    outcome = owned_shutdown.stop_owned_work(registry.data)
    # Its owner confirms until the same deadline, so at it the owner is unfinished or has its own report.
    assert outcome["state"] == "unconfirmed" and outcome["unconfirmed"] == []
    assert outcome["memory_unconfirmed"]["commands"] in ({"state": "unfinished"}, report)
    assert child in shell_process._active_subprocesses


def test_a_failed_spawn_settles_its_count_and_keeps_its_own_error(registry):
    with pytest.raises(FileNotFoundError):
        with shell_process.tracked_start() as publish:
            publish(shell_process.contained_popen(subprocess.Popen, [str(registry.data / "missing-binary")], **subprocess_new_group_kwargs()))
    assert shell_process._spawning_subprocesses == 0 and not shell_process._active_subprocesses


def test_panic_requests_never_wait_for_a_start_or_any_registry_lock(registry):
    child = shell_process.contained_popen(subprocess.Popen, SLEEP, **subprocess_new_group_kwargs())
    registry.started.append(child)
    shell_process._active_subprocesses.add(child)
    hold = threading.Event()
    _producer(registry, hold)  # a start held inside its Popen, never published here
    _wait(lambda: shell_process._spawning_subprocesses == 1)
    with shell_process._subprocess_lock, shell_process._start_settled:
        started = time.monotonic()
        receipts = shell_process.kill_all_tracked_subprocesses(request_only=True)
        assert time.monotonic() - started < 0.5
    assert [row["pid"] for row in receipts if row["requested"]] == [child.pid] and _stopped(child)
    hold.set()
    _wait(lambda: shell_process._spawning_subprocesses == 0)
    assert _stopped(registry.started[1]), "published after the latch: its starter requested the kill"


# Each producer of the tracked registry, called as its own consumers call it, with the door already
# begun: each refuses before Popen and answers in its own contract.
def _refused_run_command(tmp_path):
    with pytest.raises(shell_process.CommandAdmissionClosed) as refused:
        shell_process._tracked_subprocess_run(SLEEP, timeout=5)
    assert refused.value.process_not_started is True


def _refused_skill(tmp_path):
    with pytest.raises(shell_process.CommandAdmissionClosed):
        skill_exec._run_skill_subprocess(SLEEP, cwd=str(tmp_path), env=dict(os.environ), timeout_sec=5,
                                         stdout_cap=1000, stderr_cap=1000)


def _refused_extension(tmp_path):
    runner = extension_process_runner
    with pytest.raises(shell_process.CommandAdmissionClosed) as refused:
        runner._run_child({"skill_name": "admission"}, skill_dir=tmp_path, drive_root=tmp_path,
                          repo_dir=tmp_path, env={}, timeout_sec=2)
    assert runner.extension_child_was_spawned(refused.value) is False, "no child: no physical dispatch"


def _refused_preflight(tmp_path):
    result = skill_preflight._run_check(SLEEP, tmp_path)
    assert (result["returncode"], result["timeout"], result["pre_exec_failure"]) == (None, False, "CommandAdmissionClosed")


def _refused_isolated_deps(tmp_path):
    with pytest.raises(shell_process.CommandAdmissionClosed):
        isolated_deps._run(SLEEP, cwd=tmp_path, env=dict(os.environ), timeout_sec=5)


def _refused_update_smoke(tmp_path):
    with pytest.raises(shell_process.CommandAdmissionClosed):
        update_merge._run_update_smoke(SLEEP)


def _refused_git(tmp_path):
    code, _out, err = git_ops._run_git_process_bounded(["git", "status"], timeout=5, cwd=tmp_path)
    assert code == 127 and "admission is closed" in err


def _refused_dependency_sync(tmp_path, monkeypatch):
    req = tmp_path / "requirements-runtime.lock"
    req.write_text("example==1\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
    monkeypatch.setattr("ouroboros.platform_layer.pip_install_target_args", lambda _exe: ["--target", str(tmp_path / "env")])
    ok, detail = git_ops_reset.sync_runtime_dependencies("test")
    assert not ok and "CommandAdmissionClosed" in detail


PRODUCERS = {
    "run_command": _refused_run_command, "skill_exec": _refused_skill, "extension": _refused_extension,
    "skill_preflight": _refused_preflight, "isolated_deps": _refused_isolated_deps,
    "update_smoke": _refused_update_smoke, "git": _refused_git,
    "dependency_sync": _refused_dependency_sync,
}


@pytest.mark.parametrize("producer", sorted(PRODUCERS))
def test_every_producer_refuses_after_the_door_in_its_own_contract(registry, monkeypatch, tmp_path, producer):
    popen = []

    def no_popen(*args, **kwargs):
        popen.append(args)
        raise AssertionError("no Popen after the door")

    for module in (subprocess, skill_exec, skill_preflight):  # the two module-level ``from subprocess import Popen``
        monkeypatch.setattr(module, "Popen", no_popen)
    owned_shutdown.begin_owned_stop(registry.data)
    run = PRODUCERS[producer]
    run(tmp_path, monkeypatch) if run.__code__.co_argcount == 2 else run(tmp_path)
    assert popen == [] and shell_process._spawning_subprocesses == 0


def test_the_remaining_producers_publish_only_through_the_shared_start():
    """Source shape: each producer function enters ``tracked_start`` and none adds to the set itself."""
    import ast
    import inspect
    import textwrap

    producers = (shell_process._tracked_subprocess_run, skill_exec._run_skill_subprocess,
                 extension_process_runner._child_process.__wrapped__, skill_preflight._run_check, isolated_deps._run,
                 update_merge._run_update_smoke,
                 git_ops._run_git_process_bounded, git_ops._attach_detached_head_locked, git_ops_reset.sync_runtime_dependencies)
    for function in producers:
        source = textwrap.dedent(inspect.getsource(function))
        for seam in ("tracked_start", "contained_popen", "retire_tracked"):
            assert calls_function(ast.parse(source), seam), (function.__qualname__, seam)
        assert "_active_subprocesses.discard(" not in source
        assert "_active_subprocesses.add(" not in source, function.__qualname__


@pytest.mark.parametrize("owner", ["bounded_git", "prepared_git", "prepare_reader", "update_smoke", "dependency_sync"])
@pytest.mark.parametrize("witness", ["acquired", "expired", "lost", "panic", "only_requested"])
def test_supervisor_timeout_retries_only_a_busy_witness_in_the_existing_drain_window(
    registry, monkeypatch, tmp_path, caplog, owner, witness,
):
    """The real owners and shared kill/retire logic over a clock, process and witness double. No OS process."""
    from io import BytesIO
    from ouroboros import platform_layer, process_containment, process_logging, startup_migrations, update_channels

    module = {"bounded_git": git_ops, "prepared_git": git_ops, "prepare_reader": git_ops,
              "update_smoke": update_merge, "dependency_sync": git_ops_reset}[owner]
    clock = SimpleNamespace(now=100.0)
    clock.monotonic = lambda: clock.now
    naps = []

    def settle_wait(delay):
        assert witness == "only_requested" and clock.now + delay <= 110.0
        naps.append(delay)
        clock.now += delay

    clock.sleep = settle_wait
    for timed in (module, shell_process, process_containment):
        monkeypatch.setattr(timed, "time", clock)
    monkeypatch.setattr(shell_process, "maintain_tracked_children", lambda: None)

    def unexpected(*_args, **_kwargs):
        pytest.fail("must use the retained witness, not any real process or signal")

    for layer in (shell_process, platform_layer):
        monkeypatch.setattr(layer, "kill_process_tree", unexpected)
        monkeypatch.setattr(layer, "request_process_tree_kill", unexpected)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", unexpected)
    attempts, joins, operations, rows = [], [], [], []
    run_bound = 120 if owner == "dependency_sync" else 45
    kill_requested = witness in {"acquired", "only_requested"}

    class Child:
        def __init__(self):
            self._ouroboros_group_held = True
            self.returncode = None
            self.stdin = BytesIO()
            self.stdout = BytesIO(b"start: ok\nprepare: ok\n")
            self.stderr = BytesIO()

        def poll(self):
            return self.returncode

        def wait(self, *, timeout):
            assert self in shell_process._active_subprocesses
            operations.append(("wait", timeout))
            if timeout == run_bound and witness == "panic":
                monkeypatch.setattr(shell_process, "_panic_requested", True)
            if timeout == run_bound or not kill_requested:
                raise subprocess.TimeoutExpired(["fixture"], timeout)
            self.returncode = -9
            return self.returncode

        def communicate(self, *, input=None, timeout):
            operations.append((input, timeout))
            self.wait(timeout=timeout)
            return b"", b""

    child = Child()
    fake_tree_read(monkeypatch, child, remains=witness != "acquired")

    def retained(proc, *, kill=False, wait=0.0, busy=None, kill_before=None, release=False, measured=False):
        assert proc is child
        if release:
            assert measured and witness == "acquired"
            proc._ouroboros_group_held = None
            return True
        assert kill
        attempts.append((wait, kill_before))
        if wait == 0:
            if witness != "lost":
                busy.append(True)
            return False
        clock.now += wait if witness == "expired" else 4
        return kill_requested

    monkeypatch.setattr(shell_process, "retained_child_group", retained)
    monkeypatch.setattr(module, "subprocess", SimpleNamespace(
        Popen=lambda *_a, **_kw: child, PIPE=subprocess.PIPE, STDOUT=subprocess.STDOUT,
        TimeoutExpired=subprocess.TimeoutExpired, CalledProcessError=subprocess.CalledProcessError,
        SubprocessError=subprocess.SubprocessError))
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", registry.data)

    if owner in {"prepared_git", "prepare_reader"}:
        import queue

        busy_reader = owner == "prepare_reader"

        class Replies:
            def get(self, timeout):
                assert timeout == run_bound
                if witness == "panic":
                    monkeypatch.setattr(shell_process, "_panic_requested", True)
                raise queue.Empty

        class Reader:
            def __init__(self, *, target, daemon):
                self.target, self.alive = target, busy_reader

            def start(self):
                if not self.alive:
                    self.target()

            def join(self, timeout=None):
                if timeout is not None:
                    joins.append(timeout)
                    clock.now += min(1, timeout)
                    self.alive = timeout < 1

            def is_alive(self):
                return self.alive

        monkeypatch.setattr(git_ops, "selected_git", lambda: "git")
        monkeypatch.setattr(git_ops, "_detached_repair_blocked", lambda: False)
        monkeypatch.setattr(git_ops, "rescue_git_capture", lambda cmd: (int("symbolic-ref" in cmd), "", ""))
        monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: run_bound)
        with monkeypatch.context() as local:
            local.setattr(threading, "Thread", Reader)
            if busy_reader:
                local.setattr(queue, "Queue", Replies)
            ok, detail = git_ops._attach_detached_head_locked("fixture", "a" * 40)
        assert not ok and ("Empty" if busy_reader else "TimeoutExpired") in detail
        expected = ([] if witness == "expired" else [None]) if busy_reader else [b"commit\n", None]
        assert [data for data, _ in operations if data != "wait"] == expected, \
            "do not retry the transaction or wait anew for abort"
    elif owner == "bounded_git":
        with pytest.raises(subprocess.SubprocessError) as failed:
            git_ops._run_git_process_bounded(["fixture"], timeout=run_bound, cwd=tmp_path, require_settled=True)
        assert failed.value.tree_ended is (witness == "acquired")
    elif owner == "update_smoke":
        result = update_merge._run_update_smoke(["fixture"], timeout_sec=run_bound)
        assert (result["returncode"], result["ok"]) == (124, False)
        assert result["stderr"].endswith("exit confirmed" if witness == "acquired" else "exit unconfirmed")
    else:
        monkeypatch.setattr(git_ops_reset, "_installs_nothing", lambda: "")
        monkeypatch.setattr(git_ops_reset, "_foreign", lambda _: "")
        monkeypatch.setattr(git_ops_reset, "_dependency_install_plan", lambda _: (["fixture"], "lock", tmp_path / "lock"))
        monkeypatch.setattr(git_ops_reset, "_dependency_fingerprint", lambda *_: "fingerprint")
        monkeypatch.setattr(startup_migrations, "watermarks", lambda _: {})
        monkeypatch.setattr(startup_migrations, "stamp", lambda *_a, **_kw: pytest.fail("a timed-out pip never stamps"))
        monkeypatch.setattr(process_logging, "relayed_child_output", contextlib.nullcontext)
        monkeypatch.setattr(git_ops, "append_jsonl", lambda _, row: rows.append(row))
        ok, detail = git_ops_reset.sync_runtime_dependencies("test")
        assert not ok and str(run_bound) in detail, "keep the original timeout, not the cleanup wait"
        assert ("exit unconfirmed" in detail) is (witness != "acquired")
        assert [(row["type"], row["error"]) for row in rows] == [("deps_sync_error", detail)]

    assert attempts == [(0.0, None)] + ([(10.0, 110.0)] if witness not in {"lost", "panic"} else [])
    remaining = 0 if witness == "expired" else 6 if kill_requested else 10
    if owner == "prepare_reader":
        assert joins == [remaining]
        expected_waits = [remaining - 1] if remaining else []
    else:
        assert joins == [], "an already finished reader spends none of the cleanup budget"
        expected_waits = [run_bound, remaining]
    assert [delay for step, delay in operations if step == "wait"] == expected_waits
    assert getattr(child, "_ouroboros_kill_requested", False) is kill_requested
    assert (child in shell_process._active_subprocesses) is (witness != "acquired")
    assert bool(naps) is (witness == "only_requested")


@pytest.mark.parametrize("remains", [False, True, None], ids=["empty", "live", "unknown"])
@pytest.mark.parametrize("producer", [*sorted(PRODUCERS), "skill_callback_failure"])
def test_every_producer_retires_only_an_empty_tree(registry, monkeypatch, tmp_path, producer, remains):
    """Run each real owner/consumer around an explicit Popen+containment double."""
    import io
    from ouroboros import tool_custody

    confirmed = []
    monkeypatch.setattr(tool_custody, "external_handoff", lambda kind: lambda: confirmed.append(kind))

    class Child:
        pid = 765432
        returncode = 0
        args = ["test-owned-command"]
        stdin = None
        stdout = io.BytesIO(b"output")
        stderr = io.BytesIO()
        def poll(self):
            return self.returncode
        def wait(self, timeout=None):
            return self.returncode
        def communicate(self, **kwargs):
            return ("output", "") if producer in ("run_command", "git", "update_smoke") else (b"output", b"")

    child = Child()
    state = {"remains": remains}
    read = shell_process._tree_remains
    monkeypatch.setattr(shell_process, "_tree_remains", lambda p, **kw: state["remains"] if p is child else read(p, **kw))
    # Patch the birth seam only. No global Popen replacement can intercept a census or unrelated subprocess.
    for module in (shell_process, skill_exec, skill_preflight, extension_process_runner):
        monkeypatch.setattr(module, "contained_popen", lambda *a, **kw: child)
    monkeypatch.setattr(skill_exec, "_kill_process_group", lambda p, **_kw: None)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", registry.data)
    try:
        if producer == "run_command":
            result = shell_process._tracked_subprocess_run(["test"], text=True)
            assert (result.returncode, result.stdout) == (0, "output")
        elif producer in ("skill_exec", "skill_callback_failure"):
            def failed():
                raise RuntimeError("callback failed")
            kwargs = dict(cwd=str(tmp_path), env={}, timeout_sec=5, stdout_cap=4096, stderr_cap=4096)
            if producer == "skill_callback_failure":
                with pytest.raises(RuntimeError, match="callback failed"):
                    skill_exec._run_skill_subprocess(["test"], on_spawn=failed, **kwargs)
            else:
                assert skill_exec._run_skill_subprocess(["test"], **kwargs)[0] == 0
        elif producer == "extension":
            with extension_process_runner._child_process({"skill_name": "retirement"}, skill_dir=tmp_path,
                    drive_root=registry.data, repo_dir=tmp_path, env={}) as handle:
                assert handle.proc is child
        elif producer == "skill_preflight":
            assert skill_preflight._run_check(["test"], tmp_path)["returncode"] == 0
        elif producer == "isolated_deps":
            assert isolated_deps._run(["test"], cwd=tmp_path, env={}, timeout_sec=5)["returncode"] == 0
        elif producer == "update_smoke":
            assert update_merge._run_update_smoke(["test"])["ok"]
        elif producer == "git":
            assert git_ops._run_git_process_bounded(["test"], timeout=5, cwd=tmp_path) == (0, "output", "")
        else:
            req = tmp_path / "requirements-runtime.lock"
            req.write_text("test==1\n")
            monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
            assert git_ops_reset.sync_runtime_dependencies("retirement")[0]
        assert (child in shell_process._active_subprocesses) is (remains is not False)
        if producer in ("run_command", "skill_exec", "skill_callback_failure", "extension"):
            assert bool(confirmed), "root receipts settle independently of retained tree custody"
        if remains is not False:
            from ouroboros.tool_custody import local_producers_settled
            assert not local_producers_settled(), "worker retirement must keep its process/Job handles"
        state["remains"] = False
        assert shell_process.retire_tracked(child)
        if producer in ("run_command", "skill_exec", "skill_callback_failure", "extension"):
            assert len(confirmed) == 1, "settlement discharges the original receipt once"
    finally:
        state["remains"] = False
        assert shell_process.retire_tracked(child)


@pytest.mark.parametrize("path, remains", [
    ("normal", False), ("normal", True), ("timeout", None), ("cleanup_failure", True), ("spawn_failure", None),
    ("go", True),
])
def test_script_payload_lease_follows_tracked_tree(registry, monkeypatch, tmp_path, path, remains):
    """Keep replacement excluded after the real skill handler returns, until measured tree retirement."""
    import io
    from ouroboros.extension_registry_state import live_skill_replacement_guard
    from tests._skill_review_shared import _build_script_skill as _build_skill, _valid_script_manifest
    from tests.test_skill_exec import _make_ctx, _mark_reviewed_and_enabled

    ctx = _make_ctx(tmp_path)
    skills = tmp_path / "skills"
    name = "lease-fixture"
    skill_dir = _build_skill(skills, name, manifest=_valid_script_manifest(name, runtime="go" if path == "go" else "python"))
    _mark_reviewed_and_enabled(ctx.drive_root, skill_dir, name)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills))
    monkeypatch.setattr(skill_exec, "_resolve_runtime_binary", lambda _: (sys.executable, ""))
    monkeypatch.setattr(skill_exec, "_bound_timeout", lambda _seconds: 5 if path == "go" else 0)

    class Child:
        pid = 765432
        returncode = 0 if path in {"normal", "go"} else None

        def __init__(self):
            self.stdout, self.stderr = io.BytesIO(b"fixture output"), io.BytesIO()

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            if path == "cleanup_failure":
                raise subprocess.TimeoutExpired("fixture", timeout)
            self.returncode = 0
            return self.returncode

    children, kills, pending = [], [], {}

    def writer_status(skill=name):
        with live_skill_replacement_guard(ctx.drive_root, skill) as refusal:
            return refusal

    def spawn(_popen, _argv, **kwargs):
        assert pathlib.Path(kwargs["cwd"]) == skill_dir
        assert writer_status() == "skill_in_use"
        if path == "spawn_failure":
            raise FileNotFoundError("fixture runtime")
        child = Child()
        children.append(child)
        pending[child] = remains
        return child

    def request(proc, **_kwargs):
        assert proc in children and writer_status() == "skill_in_use"
        kills.append(proc)
        return True

    monkeypatch.setattr(skill_exec, "contained_popen", spawn)
    monkeypatch.setattr(skill_exec, "_kill_process_group", request)
    monkeypatch.setattr(shell_process, "_tree_remains", lambda proc, **_: pending[proc])
    try:
        result = skill_exec._handle_skill_exec(ctx, skill=name, script="hello.py")
        assert {"normal": "fixture output", "go": "fixture output", "timeout": "SKILL_EXEC_TIMEOUT",
                "cleanup_failure": "SKILL_EXEC_TIMEOUT", "spawn_failure": "SKILL_EXEC_ERROR"}[path] in result
        assert len(kills) == int(path in {"timeout", "cleanup_failure"})
        assert len(children) == {"spawn_failure": 0, "go": 2}.get(path, 1)
        kept = path != "spawn_failure" and remains is not False
        assert shell_process._active_subprocesses == (set(children) if kept else set())
        assert writer_status("unrelated") == ""
        if kept:
            assert writer_status() == "skill_in_use", "handler return must not release a retained tree's lease"
            child = children[0]
            assert not shell_process.retire_tracked(child)
            assert writer_status() == "skill_in_use"
            with monkeypatch.context() as panic:
                panic.setattr(shell_process, "_panic_requested", False)
                panic.setattr(shell_process, "request_process_tree_kill", lambda proc: proc)
                assert set(shell_process.kill_all_tracked_subprocesses(request_only=True)) == set(children)
                assert writer_status() == "skill_in_use"
            if path == "go":
                pending[child] = False
                assert shell_process.retire_tracked(child) and shell_process.retire_tracked(child)
                assert writer_status() == "skill_in_use", "both Go phases own the lease separately"
    finally:
        for child in children:
            child.returncode = 0
            pending[child] = False
        assert shell_process.unsettled_tracked_children() is None
    assert writer_status() == ""


def _bound(data, name, target):
    """Run ``target`` inside a real tool-operation binding (as a task's tool call carries it)."""
    from ouroboros import owner_pause

    source = SimpleNamespace(task_id="ob1656-task", drive_root=str(data), task_metadata={}, task_lifecycle_bound=False)
    with owner_pause.tool_handoff(source, name):
        return target()


@pytest.mark.skipif(os.name == "nt", reason="native POSIX witness; Windows Job branches are simulated separately")
@pytest.mark.parametrize("producer", sorted(PRODUCERS))
def test_every_real_producer_preserves_a_redirected_background_child(registry, monkeypatch, tmp_path, producer):
    from ouroboros.tools import shell as shell_facade

    pid_file = tmp_path / "child.pid"
    script = ("import pathlib,subprocess,sys; "
        "p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],"
        "stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); "
        f"pathlib.Path({str(pid_file)!r}).write_text(str(p.pid)); "
        "print('output',flush=True)")
    born = []
    original = shell_process.contained_popen

    def spawn(popen_cls, _argv, **kwargs):
        proc = original(popen_cls, [sys.executable, "-c", script], **kwargs)
        born.append(proc)
        return proc

    for module in (shell_process, skill_exec, skill_preflight, extension_process_runner):
        monkeypatch.setattr(module, "contained_popen", spawn)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", registry.data)
    try:
        if producer == "run_command":
            assert shell_process._tracked_subprocess_run(["test"], timeout=5).returncode == 0
        elif producer == "skill_exec":
            assert skill_exec._run_skill_subprocess(["test"], cwd=str(tmp_path), env=dict(os.environ),
                timeout_sec=5, stdout_cap=4096, stderr_cap=4096)[0] == 0
        elif producer == "extension":
            with extension_process_runner._child_process({"skill_name": "retirement"}, skill_dir=tmp_path,
                    drive_root=registry.data, repo_dir=tmp_path, env=dict(os.environ)) as handle:
                assert handle.proc.wait(timeout=5) == 0
        elif producer == "skill_preflight":
            assert skill_preflight._run_check(["test"], tmp_path)["returncode"] == 0
        elif producer == "isolated_deps":
            assert isolated_deps._run(["test"], cwd=tmp_path, env=dict(os.environ), timeout_sec=5)["returncode"] == 0
        elif producer == "update_smoke":
            assert update_merge._run_update_smoke(["test"])["ok"]
        elif producer == "git":
            assert git_ops._run_git_process_bounded(["test"], timeout=5, cwd=tmp_path)[0] == 0
        else:
            (tmp_path / "requirements-runtime.lock").write_text("test==1\n")
            monkeypatch.delenv("OUROBOROS_PYTEST_ACTIVE")
            assert git_ops_reset.sync_runtime_dependencies("retirement")[0]
        [proc] = born
        child = int(pid_file.read_text())
        assert proc.returncode == 0 and proc in shell_process._active_subprocesses
        assert shell_process._tree_remains(proc) is True
        assert not wait_test_child_stop(child, timeout_sec=0.1)["child_stopped"]
        # The public shell facade and ordinary stop consume the same retained owner.
        assert proc in shell_facade._active_subprocesses
        assert shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 5) is None
        assert wait_test_child_stop(child, timeout_sec=5)["child_stopped"]
    finally:
        for proc in born:
            shell_process._end_tree(proc)  # only the waitable, identity-matched child/group
            proc.wait(timeout=5)
            assert shell_process.retire_tracked(proc)


def _held_popen(monkeypatch, marker, hold, seen):
    """Hold Popen's return for the one marked command: the child runs, unpublished, until released."""
    init = subprocess.Popen.__init__

    def held(popen, *args, **kwargs):
        init(popen, *args, **kwargs)
        argv = args[0] if args else kwargs.get("args")
        if isinstance(argv, (list, tuple)) and marker in argv:
            seen.append(popen)
            assert hold.wait(30), "the test never released the publication"

    monkeypatch.setattr(subprocess.Popen, "__init__", held)


@pytest.mark.parametrize("producer", ["run_command", "skill_exec", "extension"])
def test_a_real_producer_published_into_the_stop_is_ended_by_its_starter(registry, monkeypatch, producer):
    runner = extension_process_runner
    module = {"run_command": shell_process, "skill_exec": skill_exec, "extension": runner}[producer]
    marker = f"ob1656-{producer}"
    cmd = [sys.executable, "-c", "import time; time.sleep(60)", marker]
    hold, commands_done = threading.Event(), threading.Event()
    phases, results, command_owners = {}, [], []
    data = registry.data
    spawn, retire = module.contained_popen, module.retire_tracked
    wait = shell_process._start_settled.wait
    kill, end_tree = shell_process._kill_process_group, shell_process._end_tree
    exit_observed, start_step = shell_process._exit_observed, owned_shutdown._start
    child = deadline = None

    def reap_own(proc):
        if not vars(proc).get("_ouroboros_tree_settled"):
            end_tree(proc)
            proc.wait(timeout=5)
            _wait(lambda: retire(proc), why=lambda: f"tree of {proc.pid} still runs")

    def hold_own_start(popen_cls, argv, **kwargs):
        if threading.current_thread() is not thread:
            return spawn(popen_cls, argv, **kwargs)
        if producer == "extension":
            assert list(argv[1:3]) == ["-m", "ouroboros.extension_process_runner"], argv
            argv = cmd  # only this test's extension invocation gets the sleeper
        else:
            assert list(argv) == cmd, argv
        proc = spawn(popen_cls, argv, **kwargs)
        registry.started.append(proc)  # own the handle before any wait or publication
        if hold.wait(30) and "pending" in phases:
            return proc
        reap_own(proc)  # a start finishing after the initial wait still must not escape
        raise RuntimeError("publication released without reaching the command owner's wait")

    def produce():
        try:
            if producer == "run_command":
                results.append(_bound(data, "run_command", lambda: shell_process._tracked_subprocess_run(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=30)))
            elif producer == "skill_exec":
                results.append(_bound(data, "run_skill", lambda: skill_exec._run_skill_subprocess(
                    cmd, cwd=str(data.parent), env=dict(os.environ), timeout_sec=30, stdout_cap=1000, stderr_cap=1000)))
            else:
                results.append(runner._run_child({"skill_name": "ob1656"}, skill_dir=data.parent, drive_root=data,
                                                 repo_dir=data.parent, env=dict(os.environ), timeout_sec=30))
        except BaseException as exc:
            results.append(exc)

    thread = threading.Thread(target=produce, name=f"real-{producer}", daemon=True)

    def from_starter(proc):
        return proc is child and threading.current_thread() is thread

    def release_on_wait(timeout=None):
        # The command owner took its first snapshot and its real wait_for predicate was false.
        if not hold.is_set():
            phases["pending"] = (shell_process._spawning_subprocesses, child in shell_process._active_subprocesses)
            phases["release_left_s"] = deadline - time.monotonic()
            hold.set()
        return wait(timeout)

    def observe_starter(proc, **how):
        if not from_starter(proc) or "starter" in phases:
            return kill(proc, **how)
        phases["starter"] = (proc in shell_process._active_subprocesses,
                             shell_process._spawning_subprocesses, proc.poll())
        kill(proc, **how)
        # tracked_start has not released its publication count. A later sweep or the
        # producer's retirement cannot be the proof of this first request.
        phases["starter_exit"] = (
            phases["starter"] == (True, 1, None) and time.monotonic() < deadline
            and "stop_sweep" not in phases and exit_observed(proc, deadline)
            and time.monotonic() <= deadline and "stop_sweep" not in phases
        )

    def mark_stop_sweep(proc):
        if proc is child:
            phases["stop_sweep"] = True
        return end_tree(proc)

    def remember_step(name, fn, results=None):
        if name != "owned-stop-commands":
            return start_step(name, fn, results)

        def run():
            try:
                return fn()
            finally:
                commands_done.set()

        worker = start_step(name, run, results)
        command_owners.append(worker)
        return worker

    def retire_after_command_owner(proc, **kwargs):
        # Choose the order after publication without stubbing either observation or retirement.
        if from_starter(proc) and "pending" in phases and not commands_done.wait(15):
            phases["retire_wait_timed_out"] = True
        return retire(proc, **kwargs)

    monkeypatch.setattr(module, "contained_popen", hold_own_start)
    monkeypatch.setattr(module, "retire_tracked", retire_after_command_owner)
    monkeypatch.setattr(shell_process._start_settled, "wait", release_on_wait)
    monkeypatch.setattr(shell_process, "_kill_process_group", observe_starter)
    monkeypatch.setattr(shell_process, "_end_tree", mark_stop_sweep)
    monkeypatch.setattr(owned_shutdown, "_start", remember_step)
    try:
        try:
            thread.start()
            _wait(lambda: registry.started and shell_process._spawning_subprocesses == 1,
                  why=lambda: (results, registry.started))
            [child] = registry.started
            phases["child_pid"] = child.pid
            owned_shutdown.begin_owned_stop(data)
            deadline = owned_shutdown.stop_deadline()
            assert deadline is not None
            outcome = owned_shutdown.stop_owned_work(data)
        finally:
            hold.set()
            for worker in command_owners:
                worker.join(15)  # the outer stop can return at its deadline before its command owner
            commands_done.set()
            if thread.ident is not None:
                thread.join(15)
        assert len(command_owners) == 1 and not any(w.is_alive() for w in (thread, *command_owners)), phases
        assert "retire_wait_timed_out" not in phases, phases
        assert phases.get("pending") == (1, False) and phases["release_left_s"] > 0, phases
        assert phases.get("starter") == (True, 1, None), phases
        assert phases.get("starter_exit") is True, ("first stop did not prove root and tree exit", phases)
        assert child.poll() is not None and child not in shell_process._active_subprocesses, phases
        assert shell_process._spawning_subprocesses == 0, phases
        assert outcome["memory_unconfirmed"].get("commands") is None, (phases, outcome)
        [result] = results
        if producer == "extension":
            # This stand-in never writes an extension protocol result.
            message = "exited abnormally" if child.returncode else "did not write protocol result"
            assert isinstance(result, runner.ExtensionProcessError) and message in str(result), result
            assert runner.extension_child_was_spawned(result) is True
        else:
            if isinstance(result, BaseException):
                raise result
            assert (result.returncode if producer == "run_command" else result[0]) == child.returncode
        joined = owned_shutdown.stop_owned_work(data)
        assert joined.get("memory_unconfirmed", {}).get("commands") is None
    finally:
        for proc in tuple(registry.started):
            reap_own(proc)  # failure cleanup never contributes to the assertions above
        if thread.is_alive():
            thread.join(15)


POSIX_WITNESS = pytest.mark.skipif(os.name == "nt", reason="the retained POSIX group witness and its lock; a Windows Job has neither")


def _ended_child(registry):
    """A real tracked child, published, whose only process has exited and whose group reads empty; the fixture
    reaps it whatever the test finds."""
    child = shell_process.contained_popen(subprocess.Popen, [sys.executable, "-c", "pass"], **subprocess_new_group_kwargs())
    shell_process._active_subprocesses.add(child)
    registry.started.append(child)
    assert child.wait(timeout=30) == 0
    _wait(lambda: shell_process._tree_remains(child) is False, why=lambda: "its one-process group never read empty")
    return child


class _Witness:
    """One handle's witness as these tests order it: its lock, with a stand-in for the child's own starter inside,
    and the reads of its tree that anyone else makes (``reads``).

    Orders are made of events, never of time. ``waits`` holds how each caller asked for the lock while the stand-in
    was inside: 0.0 for a no-wait ask, which the real lock refuses, else the seconds the caller brought, spent on the
    real lock. The stand-in leaves only when a caller waits (``stand_in``) or the test is over (``leave``), never
    because time passed, so a product that does not wait meets the lock held, however long it polls.
    ``step_in_after`` puts the stand-in inside right after that many reads by others (0: from the start; None:
    never). Its own real calls pass (it is inside already), so its whole real retirement can be one stay in the lock."""

    def __init__(self, monkeypatch, child, step_in_after=0, expire=None):
        self.child, self.lock, self.starter, self.on = child, child._ouroboros_group_lock, None, True
        self.expire = expire
        self.waits, self.waited, self.reads, self.retired = [], threading.Event(), [], []
        child._ouroboros_group_lock = self
        read = shell_process._tree_remains

        def recorded(proc, **how):
            answer = read(proc, **how)
            if proc is child and self.on and threading.current_thread() is not self.starter:
                self.reads.append(answer)
                if len(self.reads) == step_in_after:
                    self.lock.acquire()
            return answer

        monkeypatch.setattr(shell_process, "_tree_remains", recorded)
        if step_in_after == 0:
            self.lock.acquire()

    def acquire(self, blocking=True, timeout=-1):
        if threading.current_thread() is self.starter:
            return True
        if self.lock.locked():
            assert not blocking or timeout >= 0, "a caller asked to wait for the witness lock without any bound"
            self.waits.append(timeout if blocking else 0.0)
            if blocking:
                self.waited.set()
                if self.expire is not None:
                    return self.expire(timeout)
        return self.lock.acquire(blocking, timeout)

    def release(self):
        if threading.current_thread() is not self.starter:
            self.lock.release()

    def stand_in(self, retires):
        """The stand-in's thread: once a caller waits for the lock it leaves, after its whole real retirement
        (``retire_tracked``, its answer in ``retired``) when ``retires``."""
        def run():
            self.waited.wait()
            if retires and self.on:
                self.retired.append(shell_process.retire_tracked(self.child))
            if self.lock.locked():
                self.lock.release()

        self.starter = threading.Thread(target=run, name="starter", daemon=True)
        self.starter.start()

    def leave(self):
        """Whatever the test found: the stand-in is gone and the handle has its own lock back, free."""
        self.on = False
        self.waited.set()
        if self.starter is not None:
            self.starter.join(60)
        if self.lock.locked():
            self.lock.release()
        self.child._ouroboros_group_lock = self.lock


@POSIX_WITNESS
@pytest.mark.parametrize("starter", ["leaves", "retires"])
def test_the_stop_waits_for_a_witness_lock_its_childs_starter_is_inside(registry, monkeypatch, starter):
    """The child's own starter is inside the handle's witness lock when the stop reads the same handle: the order the
    witness above met on Linux (CI 47362783978: ``unconfirmed`` for a child that had ended, seconds before the
    deadline). The stop waits on that lock, inside its own deadline. ``leaves``: the starter was reading and steps
    out; the stop measures the group itself. ``retires``: the starter's whole measured retirement (the real
    ``retire_tracked``) completes while the stop waits, and the stop meets the proof that retirement left. Either way
    the exit is confirmed and the handle has left the registry when the stop returns."""
    child = _ended_child(registry)
    witness = _Witness(monkeypatch, child)
    witness.stand_in(retires=starter == "retires")
    try:
        report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 60)
        assert report is None, "the child ended and its group was measured empty: the stop confirms it"
        assert child not in shell_process._active_subprocesses and vars(child).get("_ouroboros_tree_settled") is True
        assert witness.waited.is_set() and witness.reads == [False, False], "it waited for the lock, then read the end"
    finally:
        witness.leave()
    assert witness.retired == ([True] if starter == "retires" else [])


@POSIX_WITNESS
def test_a_measured_release_reads_as_the_end_before_its_settle_mark(registry, monkeypatch):
    """The child's own starter retires it (the real ``retire_tracked``) and stands between its release and its settle
    mark, the next statement; the stop reads the handle there. The starter released a tree it had just measured empty
    and said so (``measured``), under the handle's lock, so the consumed witness is itself the proof: the stop
    confirms the exit, finishes the retirement and names nothing."""
    child = _ended_child(registry)
    release, released, go_on, retired = shell_process.retained_child_group, threading.Event(), threading.Event(), []

    def release_then_stand(proc, **how):
        done = release(proc, **how)
        if how.get("release") and threading.current_thread() is starter:
            released.set()
            go_on.wait()
        return done

    monkeypatch.setattr(shell_process, "retained_child_group", release_then_stand)
    starter = threading.Thread(target=lambda: retired.append(shell_process.retire_tracked(child)), name="starter", daemon=True)
    starter.start()
    try:
        assert released.wait(60), "the starter never reached its release"
        assert not vars(child).get("_ouroboros_tree_settled") and child in shell_process._active_subprocesses
        report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 60)
        assert report is None, "its starter measured the group empty and released it: the stop confirms that exit"
        assert child._ouroboros_group_held is None, "consumed by a measured retirement, never the False of a lost witness"
        assert child not in shell_process._active_subprocesses and vars(child).get("_ouroboros_tree_settled") is True
    finally:
        go_on.set()
        starter.join(60)
    assert retired == [True]


@POSIX_WITNESS
@pytest.mark.parametrize("starter", ["leaves", "retires"])
@pytest.mark.parametrize("turn", ["measurement", "release"])
def test_the_stop_retires_a_child_it_confirmed_while_its_starter_is_inside_the_lock(registry, monkeypatch, turn, starter):
    """The stop measured the child's group empty, and only then is the child's own starter inside the handle's
    witness lock: at the ``measurement`` the stop's retirement of that handle makes, or at its ``release``. A
    retirement refused there used to be ignored: the confirmed child stayed in the registry, and the stop's late
    no-wait probe (``unsettled_tracked_children``) named it again (review R35, A1). The stop waits there, inside its
    deadline, as it waits when it confirms: the starter ``leaves``, or ``retires`` the handle itself meanwhile, and
    the child has left the registry when the stop returns, so the late probe finds nothing."""
    child = _ended_child(registry)
    witness = _Witness(monkeypatch, child, step_in_after=1 if turn == "measurement" else 2)
    witness.stand_in(retires=starter == "retires")
    try:
        report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 60)
        assert report is None, "the stop measured the group empty before its starter stepped in: it confirms the exit"
        assert child not in shell_process._active_subprocesses and vars(child).get("_ouroboros_tree_settled") is True
        assert shell_process.unsettled_tracked_children() is None, "the late probe finds nothing left to name"
        # A release the starter's lock refused drops its sample: after the wait the tree is measured once more.
        assert witness.waited.is_set() and witness.reads == [False, False] + [False] * (turn == "release"), \
            "its retirement waited for the lock"
    finally:
        witness.leave()
    assert witness.retired == ([True] if starter == "retires" else [])


@POSIX_WITNESS
def test_a_retirement_that_waited_for_the_lock_measures_again_and_keeps_a_group_that_came_alive(registry, monkeypatch):
    """A membership sample is never carried across a wait (review R36, A1). The stop measured the child's group empty;
    its release then met the child's starter inside the lock, and while it waited a member of the group came alive
    (job control can move a process of the session back into its group). Released on the sample taken before the
    wait, the handle would be dropped and its tree read as ended with a member running. Measured again after the
    wait, the tree says live: nothing is consumed, the child stays registered and the stop names it."""
    from ouroboros import process_containment

    child = _ended_child(registry)
    witness = _Witness(monkeypatch, child, step_in_after=2)
    census = process_containment.process_group_has_live_members
    witness.stand_in(retires=False)
    try:
        with monkeypatch.context() as during:  # alive from the wait on, and only until the stop has answered
            during.setattr(process_containment, "process_group_has_live_members",
                           lambda pgid: True if witness.waited.is_set() else census(pgid))
            report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 60)
        assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}, "a live group keeps its name"
        assert child in shell_process._active_subprocesses and not vars(child).get("_ouroboros_tree_settled")
        assert child._ouroboros_group_held is True, "nothing was consumed on the sample taken before the wait"
        assert witness.reads == [False, False, True] and witness.waits[0] == 0.0, \
            "the release asked without waiting; after the wait the tree was measured again"
    finally:
        witness.leave()


@POSIX_WITNESS
def test_the_generations_stop_completes_when_its_retirement_met_the_childs_starter(registry, monkeypatch):
    """The same order through the generation's one stop (``owned_shutdown.stop_owned_work``), whose every caller,
    the first included, also runs the late no-wait probe: the commands owner confirmed the child, its retirement met
    the child's starter inside the witness lock and waited. The outcome is ``completed`` for the first caller and for
    one who joins; a restart exit reading it is not refused its switch."""
    monkeypatch.setattr(owned_shutdown, "_stop_budget_sec", lambda: 60.0)  # a watchdog: no order here is made of time
    child = _ended_child(registry)
    owned_shutdown.begin_owned_stop(registry.data)
    witness = _Witness(monkeypatch, child, step_in_after=1)
    witness.stand_in(retires=False)
    try:
        outcome = owned_shutdown.stop_owned_work(registry.data)
        assert outcome["memory_unconfirmed"].get("commands") is None and outcome["state"] == "completed", outcome
        assert child not in shell_process._active_subprocesses and witness.waited.is_set()
        joined = owned_shutdown.stop_owned_work(registry.data)
        assert joined["state"] == "completed" and joined["memory_unconfirmed"] == {}, joined
    finally:
        witness.leave()


@POSIX_WITNESS
def test_a_retirement_without_a_deadline_refused_at_its_release_keeps_the_handle(registry, monkeypatch):
    """A caller that brings no deadline (a starter, an idle or late probe, Panic's settle pass) has no time to wait
    for the handle's other owner. Its release, refused, ends there: nothing consumed, nothing settled, the handle
    still registered for the next reader, never retired on the word of a lock it did not get."""
    child = _ended_child(registry)
    witness = _Witness(monkeypatch, child, step_in_after=1)  # inside right after the retirement's own sample
    try:
        assert shell_process.retire_tracked(child) is False, "refused at its release and with no time to wait: kept"
        assert child in shell_process._active_subprocesses and child._ouroboros_group_held is True
        assert not vars(child).get("_ouroboros_tree_settled")
        assert witness.reads == [False] and witness.waits == [0.0], "one sample, one ask without waiting"
    finally:
        witness.leave()


@POSIX_WITNESS
def test_a_release_refused_inside_a_free_lock_is_not_asked_again(registry, monkeypatch):
    """Only the lock's own refusal is another owner on the handle. A release that got the lock and failed there (here
    the consuming ``waitpid`` is denied) is no contention: one attempt, no wait, and the child is named at once with
    its witness still held, however much of the deadline is left (review R39: asked again as if contended, it spun
    until the deadline)."""
    child = _ended_child(registry)
    witness = _Witness(monkeypatch, child, step_in_after=None)  # nobody is ever inside its lock
    real, denied = os.waitpid, []

    def waitpid(pid, flags):
        if pid == child.pid:
            denied.append(flags)
            raise PermissionError(1, "the consuming wait is denied")
        return real(pid, flags)

    try:
        with monkeypatch.context() as during:
            during.setattr(os, "waitpid", waitpid)
            deadline = time.monotonic() + 30
            report = shell_process.kill_all_tracked_subprocesses(deadline=deadline)
            returned = time.monotonic()
        assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
        assert child in shell_process._active_subprocesses and child._ouroboros_group_held is True
        assert not vars(child).get("_ouroboros_tree_settled")
        assert len(denied) == 1 and witness.reads == [False, False] and witness.waits == [], "one attempt, no wait"
        assert deadline - returned > 15, "watchdog: it did not spend its deadline asking again"
    finally:
        witness.leave()


_NEVER_LEAVES = {"inside before the stop reads": (0, []), "steps in once the stop confirmed": (1, [False, None]),
                 "steps in at the stop's release": (2, [False, False])}  # no sample is taken once the deadline came


@POSIX_WITNESS
@pytest.mark.parametrize("owner", list(_NEVER_LEAVES))
def test_an_owner_that_never_leaves_the_lock_keeps_the_child_unconfirmed_at_the_deadline(registry, monkeypatch, owner):
    """Fail-closed at the end of the wait: another owner holds the handle's witness lock and never leaves (before the
    stop's confirming read, before its retirement measures, or at its release, which asks without waiting and, refused,
    waits for the owner; the deadline comes first, and it measures no more). The stop waits for that lock once, for what its deadline still
    allows and not past it; then the tree is unknown: named, kept in the registry, its witness still held, nothing
    settled, never an exit. Nobody else waits for that owner: the late probe, a stop without a deadline (Panic's
    settle pass) and Panic's request are refused at once, and the first two name the child."""
    child = _ended_child(registry)
    step_in_after, reads = _NEVER_LEAVES[owner]
    from ouroboros import platform_process_target, process_containment

    clock = SimpleNamespace(now=100.0, monotonic=lambda: clock.now)
    for module in (shell_process, process_containment):
        monkeypatch.setattr(module, "time", clock)
    monkeypatch.setattr(platform_process_target, "monotonic", clock.monotonic)

    def expire(wait):
        clock.now += wait + 0.001  # the scheduler gave control back just after the deadline
        return False

    witness = _Witness(monkeypatch, child, step_in_after=step_in_after, expire=expire)
    budget = 0.5
    try:
        deadline = clock.monotonic() + budget
        report = shell_process.kill_all_tracked_subprocesses(deadline=deadline)
        assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
        assert child in shell_process._active_subprocesses and child._ouroboros_group_held is True
        assert not vars(child).get("_ouroboros_tree_settled")
        assert witness.reads == reads, "an unknown is not asked again"
        assert clock.monotonic() == pytest.approx(deadline + 0.001)
        assert [wait for wait in witness.waits if wait] == [budget], "one wait, exactly the remaining budget"
        asks = len(witness.waits)
        assert shell_process.unsettled_tracked_children() == report, "the late probe names it"
        assert shell_process.kill_all_tracked_subprocesses() == report, "so does a stop that has no deadline"
        [receipt] = shell_process.kill_all_tracked_subprocesses(request_only=True)
        assert receipt["requested"] is False, "Panic's request is refused, never queued"
        assert len(witness.waits) >= asks + 3 and not any(witness.waits[asks:]), "each asked, and none of them waited"
    finally:
        witness.leave()


@pytest.mark.parametrize("left_by_the_owner, retired", [(None, True), (False, False)], ids=["a measured retirement", "a lost witness"])
def test_at_the_expired_deadline_only_a_committed_measured_retirement_counts(monkeypatch, left_by_the_owner, retired):
    """A wait for the handle's other owner that ran the deadline out: no new sample is taken, and only the proof a
    measured retirement wrote under the lock (None) reads as ended. A witness merely lost meanwhile (False) says nothing
    about the tree, so the handle is kept (review R42: with a plain falsy check there the lost witness was retired)."""
    from ouroboros import process_containment
    held, left, samples = {"_ouroboros_group_held": True}, iter([5.0, 5.0, 0.0]), []
    monkeypatch.setattr(process_containment, "seconds_left", lambda _deadline: next(left))

    def refused_by_the_lock(busy):
        busy.append(True)
        return False

    def the_owner_leaves(_left):
        held["_ouroboros_group_held"] = left_by_the_owner

    assert process_containment.consumed_on_a_fresh_sample(
        lambda: samples.append("read") or False, refused_by_the_lock, the_owner_leaves, held, 1.0) is retired
    assert samples == ["read"], "nothing is measured once the deadline came"


@POSIX_WITNESS
@pytest.mark.parametrize("unknown", ["reaped unseen", "reaped after its exit was seen", "birth unread at creation"])
def test_a_witness_that_cannot_vouch_is_unknown_at_once(registry, monkeypatch, unknown):
    """Not contention: the leader was reaped by someone else (before its Popen saw the exit, so the witness field is
    already False; or after, when the field still says held and only the identity read fails), or its birth could not
    be read when it was created. Nobody is on the handle and nothing will answer later, so the stop reads once and
    neither waits nor asks again: unknown, kept and named, never an exit. (Polling every unknown beside a held
    witness field cost the stop its whole grace and could lose the name: review R35, A3.)"""
    with monkeypatch.context() as at_creation:
        if unknown.startswith("birth"):
            at_creation.setattr(shell_process, "process_kernel_birth", lambda pid: None)
            at_creation.setattr(shell_process, "_proc_start_ticks", lambda pid: 0)  # on Linux the ticks alone would do
        child = shell_process.contained_popen(subprocess.Popen, [sys.executable, "-c", "pass"], **subprocess_new_group_kwargs())
    shell_process._active_subprocesses.add(child)
    try:
        if unknown == "reaped unseen":
            os.waitpid(child.pid, 0)  # its exit status is consumed outside its owner
            assert child.poll() == 0 and child._ouroboros_group_held is False, "the witness is gone, not released"
        else:
            assert child.wait(timeout=30) == 0 and child._ouroboros_group_held is True
            if unknown.startswith("reaped"):
                os.waitpid(child.pid, 0)
        witness = _Witness(monkeypatch, child, step_in_after=None)  # nobody is ever inside its lock
        try:
            deadline = time.monotonic() + 10
            report = shell_process.kill_all_tracked_subprocesses(deadline=deadline)
            assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
            assert child in shell_process._active_subprocesses, "an unknown tree keeps its name"
            assert not vars(child).get("_ouroboros_tree_settled") and child._ouroboros_group_held is not None
            assert witness.reads == [None] and witness.waits == [], "one read; nothing waited for, nothing asked again"
            assert time.monotonic() < deadline, "watchdog: an unknown costs the stop none of its deadline"
        finally:
            witness.leave()
    finally:
        if unknown.startswith("birth"):  # its leader is still waitable: with the birth it has, the fixture retires it
            from ouroboros.process_identity import process_kernel_birth

            child._ouroboros_group_birth = process_kernel_birth(child.pid)
            registry.started.append(child)


def test_the_stops_read_spends_only_what_its_deadline_still_allows(monkeypatch):
    """``awaited_remains``, the stop's read, under a controlled clock. Each read is handed what the deadline still
    allows on a handle's witness lock. A live tree gets the 50 ms cadence, a late poll with time to retire,
    and a zero-wait read at the exact boundary. Unknown and no deadline need only one read, without sleeping."""
    from ouroboros import process_containment

    clock, reads = SimpleNamespace(now=0.0, sleeps=[]), []

    def sleep(seconds):
        assert len(clock.sleeps) < 50, "the wait never ends"
        clock.sleeps.append(round(seconds, 3))
        clock.now += seconds

    def answering(answer):
        def read(wait):
            assert len(reads) < 50, "the read never ends (this clock only moves when it sleeps)"
            reads.append((round(clock.now, 3), round(wait, 3)))
            return answer

        return read

    monkeypatch.setattr(process_containment, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    assert process_containment.awaited_remains(answering(True), 0.125) is True
    assert reads == [(0., .125), (.05, .075), (.1, .025), (.12, .005), (.125, 0.)]
    assert clock.sleeps == [.05, .05, .02, .005]
    del reads[:], clock.sleeps[:]
    assert process_containment.awaited_remains(answering(None), 1.0) is None, "an unknown is never asked again"
    assert process_containment.awaited_remains(answering(True), None) is True, "no deadline, no wait"
    assert reads == [(0.125, 0.875), (0.125, 0.0)] and clock.sleeps == []


_MEMBER = "import pathlib, sys, time\nend = time.monotonic() + 60\nwhile not pathlib.Path(sys.argv[1]).exists() and time.monotonic() < end: time.sleep(0.01)"
_ROOT_LEAVING_A_MEMBER = ("import subprocess, sys; print(subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]], "
                          "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).pid, flush=True)")


@POSIX_WITNESS
def test_a_finalizers_release_is_no_proof_that_the_tree_ended(registry, tmp_path):
    """A handle's finalizer (``_RetainedPopen.__del__``) consumes an exited leader's status and measures nothing: here
    one member of its group still runs. That release must not leave what a measured retirement leaves (the None
    ``_tree_remains`` answers as an ended tree): the tree reads unknown, and the stop keeps and names it. The test
    harness keeps every Popen a test starts (``tests/_test_folders.note_child``), so the collector never finalizes
    this handle inside the test: the test calls the finalizer itself, the same code the collector would run."""
    may_end = tmp_path / "member-may-end"
    child = shell_process.contained_popen(subprocess.Popen, [sys.executable, "-c", _ROOT_LEAVING_A_MEMBER, _MEMBER, str(may_end)],
                                          stdout=subprocess.PIPE, **subprocess_new_group_kwargs())
    member = int(child.stdout.readline())
    child.stdout.close()
    try:
        assert child.wait(timeout=30) == 0 and shell_process._tree_remains(child) is True, "a member of its group still runs"
        shell_process._active_subprocesses.add(child)
        child.__del__()
        assert shell_process._tree_remains(child) is None, "an unmeasured release never reads as an ended tree"
        report = shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic() + 10)
        assert report == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
        assert child in shell_process._active_subprocesses and not vars(child).get("_ouroboros_tree_settled")
        assert child._ouroboros_group_held is False, "consumed without a measurement: a witness that is gone"
        assert not wait_test_child_stop(member, timeout_sec=0.1)["child_stopped"], "the member no release measured"
    finally:
        may_end.touch()
        assert wait_test_child_stop(member, timeout_sec=30)["child_stopped"]


# The restart exit (``server._check_restart``) takes the stop's census, then ``store_switch.switch_at_restart``
# exports, retires the stores and consumes the intent before the door owner's rescue and reset Git start.
def _restart_exit_census(data):
    """What the restart watcher hands the seam: the generation's one stop, begun and finished first."""
    owned_shutdown.begin_owned_stop(data, cause="restart_requested")
    return {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": owned_shutdown.stop_owned_work(data)}


@pytest.mark.parametrize(("tree", "status"), [
    ("old", "switched"), ("new", "no_intent"), ("missing_blob", "target_unreadable"),
    ("missing_bindings", "target_unreadable"),
])
def test_already_landed_head_is_qualified_once_after_child_admission_closes(
        registry, switch_root, target_repo, tree, status, monkeypatch, caplog):
    from ouroboros import projects_registry, store, store_bindings, store_switch, usage_store

    root, (repo, old, new) = switch_root, target_repo
    head = old if tree in ("old", "missing_bindings") else new
    git(repo, "checkout", "-q", "--detach", head)
    projects_registry.bind_task_to_project(root, "t1", "alpha", origin={"absent": "system"})
    if status == "target_unreadable":
        rel = "ouroboros/store.py"
        if tree == "missing_bindings":  # already store-less, but a required read is still unknown
            rel = "ouroboros/store_bindings.py"
            (repo / rel).write_bytes(b"# bindings reader")
            git(repo, "add", rel)
            git(repo, "commit", "-qm", "bindings reader")
            head = git(repo, "rev-parse", "HEAD")
        oid = git(repo, "rev-parse", f"{head}:{rel}")
        (repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(repo / ".git" / "missing-blob")
        assert store_switch.restart_preflight(root, repo) == ""
        assert not store_bindings.completed_export(root)
        assert projects_registry.bind_task_to_project(root, "t2", "alpha", origin={"absent": "system"})

    read, requests = store_switch.read_target_files, []

    def observe(directory, commit, paths):
        assert owned_shutdown.stop_begun() and commit == head
        paths = tuple(paths)
        requests.append(paths)
        return read(directory, commit, paths)

    census = _restart_exit_census(root)
    assert census["owned_stop"]["state"] == "completed"
    assert store_switch.rev_parse(repo, "HEAD") == ""  # ordinary callers cannot start Git after the stop
    monkeypatch.setattr(store_switch, "read_target_files", observe)
    result = store_switch.switch_at_restart(root, repo, census, restart_drained=True)
    assert result["status"] == status, result
    assert store_switch.no_switch_intent(root) and git(repo, "rev-parse", "HEAD") == head
    required = sorted(f"ouroboros/{module}.py" for module in (
        "store", "usage_store", "evidence_packs", "dialogue_store", "store_bindings"))
    assert [sorted(batch) for batch in requests if set(required).intersection(batch)] == [required]
    if status == "target_unreadable":
        assert "Could not verify readers" in caplog.text
        rows = (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8")
        assert rows.count('"target_unreadable"') == 2
        assert not (root / store_switch.RECEIPT_REL).exists() and (root / usage_store.STORE_REL).exists()
        assert not store_bindings.completed_export(root) and not store_bindings.legacy_path(root).exists()
        assert projects_registry.bind_task_to_project(root, "t3", "alpha", origin={"absent": "system"})
    else:
        assert store_bindings.legacy_path(root).exists()
    assert (store.probe(root)[0] == "absent") == (tree == "old")
    with pytest.raises(shell_process.CommandAdmissionClosed, match="stop has begun"):
        with shell_process.tracked_start():
            pytest.fail("the restart exit left admission open")


def _deferred_restore(monkeypatch, root, repo, old):
    """The real Restore door over isolated roots defers a store-less target; the owner's edit awaits rescue."""
    from ouroboros import store_switch

    for name, value in {"REPO_DIR": repo, "DRIVE_ROOT": root}.items():
        monkeypatch.setattr(git_ops, name, value)
    monkeypatch.setattr(git_ops, "update_state", lambda mutate, **_kw: mutate({}))  # the checkout projection
    (repo / "ouroboros" / "task_results.py").write_text("# owner edit\n", encoding="utf-8")
    ok, _message, deferred = store_switch.switch_or_reset(
        root, repo, target_sha=old, target_ref="v-old", reason="ui_rollback", door="ui_rollback",
        reset=lambda: pytest.fail("a store-less target moves at the restart exit"))
    assert ok and deferred
    census = _restart_exit_census(root)
    assert census["owned_stop"]["state"] == "completed" and owned_shutdown.stop_begun()
    return census


def test_a_deferred_restore_moves_the_checkout_at_the_restart_exit_after_its_stop(registry, switch_root, target_repo,
                                                                                 monkeypatch):
    from ouroboros import store, store_switch

    root, (repo, old, new) = switch_root, target_repo
    outcome = store_switch.switch_at_restart(root, repo, _deferred_restore(monkeypatch, root, repo, old))
    assert outcome["status"] == "switched", outcome
    assert git(repo, "rev-parse", "HEAD") == old and store.probe(root)[0] == "absent"
    [keep] = git(repo, "branch", "--list", "--format=%(refname:short)", "rollback-keep-*").split()
    assert git(repo, "rev-parse", keep) == new, "the previous HEAD is kept"
    [rescue] = (root / "archive" / "rescue").iterdir()
    assert "+# owner edit" in (rescue / "changes.diff").read_text(encoding="utf-8"), "the bounded rescue Git ran"
    assert shell_process.unsettled_tracked_children() is None and not shell_process._active_subprocesses
    with pytest.raises(shell_process.CommandAdmissionClosed, match="stop has begun"):
        with shell_process.tracked_start():  # this thread's admission is closed again after the seam
            pytest.fail("no start after the restart exit's finalization")


def test_panic_during_the_restart_exit_restore_never_waits_and_moves_nothing(registry, switch_root, target_repo,
                                                                            monkeypatch):
    from ouroboros import store_switch

    root, (repo, old, new) = switch_root, target_repo
    census = _deferred_restore(monkeypatch, root, repo, old)
    hold, seen, outcome = threading.Event(), [], {}
    _held_popen(monkeypatch, "--binary", hold, seen)  # the rescue diff: admitted, running, not yet published
    exit_thread = threading.Thread(target=lambda: outcome.update(store_switch.switch_at_restart(root, repo, census)))
    exit_thread.start()
    _wait(lambda: seen and shell_process._spawning_subprocesses == 1, timeout=60)
    with shell_process._subprocess_lock, shell_process._start_settled:
        started = time.monotonic()
        shell_process.kill_all_tracked_subprocesses(request_only=True)
        assert time.monotonic() - started < 0.5, "Panic never waits for the exit's finalization"
    hold.set()
    exit_thread.join(60)
    assert not exit_thread.is_alive() and outcome["status"] == "switch_failed", outcome
    assert git(repo, "rev-parse", "HEAD") == new, "Panic is never bypassed: the reset did not run"
    assert shell_process._spawning_subprocesses == 0 and shell_process.unsettled_tracked_children() is None


def test_panic_after_the_restart_exit_rescue_refuses_the_final_reset(registry, switch_root, target_repo, monkeypatch):
    """Panic lands after Restore's rescue completed and before its final reset, whose ``git_capture`` waits
    without a bound: that reset is refused before its Popen and the checkout stays (the R4 change-coupling
    reviewer's reproduction, rebuilt from its description)."""
    from ouroboros import store_switch

    root, (repo, old, new) = switch_root, target_repo
    census = _deferred_restore(monkeypatch, root, repo, old)
    rescue, argvs = git_ops._create_rescue_snapshot, []

    def rescue_then_panic(*args, **kwargs):
        rescued = rescue(*args, **kwargs)
        shell_process.kill_all_tracked_subprocesses(request_only=True)
        return rescued

    init = subprocess.Popen.__init__

    def recorded(popen, *args, **kwargs):
        argvs.append(list(args[0] if args else kwargs.get("args")))
        init(popen, *args, **kwargs)

    monkeypatch.setattr(git_ops, "_create_rescue_snapshot", rescue_then_panic)
    monkeypatch.setattr(subprocess.Popen, "__init__", recorded)
    outcome = store_switch.switch_at_restart(root, repo, census)
    [snapshot] = (root / "archive" / "rescue").iterdir()
    assert "+# owner edit" in (snapshot / "changes.diff").read_text(encoding="utf-8"), "Panic came after the rescue"
    assert outcome["status"] == "switch_failed" and "Emergency Stop" in outcome["message"], outcome
    assert not [argv for argv in argvs if argv[:3] == ["git", "reset", "--hard"]], "no reset started after Panic"
    assert git(repo, "rev-parse", "HEAD") == new, "Panic is never bypassed: the checkout stays"
    assert shell_process._spawning_subprocesses == 0 and shell_process.unsettled_tracked_children() is None


def test_panic_never_waits_for_an_unbounded_git_start_and_its_starter_ends_it(registry, monkeypatch, tmp_path):
    """``git_capture`` without a timeout still starts through ``tracked_start``: Panic while that Git is
    admitted but inside its Popen takes no lock or wait, and the late publication hands the tree to the kill. The
    alias's shell already runs when Panic comes, so only a kill of the whole tree releases the capture's pipes.

    UNRESOLVED on Windows, a product failure rather than a fixture's (CI 41634598146, job 125912568384): without a Job
    the request ends the published root alone, its settle pass addresses a root already gone, and the capture waits."""
    marker = "ob-late-panic-git"
    hold, seen, results = threading.Event(), [], []
    _held_popen(monkeypatch, marker, hold, seen)
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    capture = threading.Thread(target=lambda: results.append(git_ops.git_capture(
        ["git", "-c", f"alias.{marker}=!touch tree.ready; sleep 60", marker])), name="unbounded-git", daemon=True)
    capture.start()
    try:
        _wait(lambda: seen)
        _wait(lambda: (tmp_path / "tree.ready").exists(), timeout=120.0)  # Git's own start, not the bound under test
        child = seen[0]
        registry.started.append(child)
        assert shell_process._spawning_subprocesses == 1, "the unbounded Git start is admitted and counted"
        with shell_process._subprocess_lock, shell_process._start_settled:
            started = time.monotonic()
            receipts = shell_process.kill_all_tracked_subprocesses(request_only=True)
            assert time.monotonic() - started < 0.5, "Panic never waits for an unbounded Git start"
        assert receipts == [] and child.poll() is None, "not yet published: Panic had nothing of it to name"
    finally:
        hold.set()
    capture.join(30)
    assert not capture.is_alive() and results[0][0] != 0, "the published Git tree was ended, not waited out"
    assert _stopped(child) and child not in shell_process._active_subprocesses
    assert shell_process._spawning_subprocesses == 0


def _git_version(cwd):
    return git_ops._run_git_process_bounded(["git", "--version"], timeout=30, cwd=cwd)


def test_only_the_finalizing_thread_starts_after_the_stop_and_its_child_stays_named(registry, tmp_path):
    _restart_exit_census(registry.data)
    refused = []
    with shell_process.exit_finalization():
        with shell_process.tracked_start() as publish:  # admitted and published, never handed to the stop
            child = publish(shell_process.contained_popen(subprocess.Popen, SLEEP, **subprocess_new_group_kwargs()))
            registry.started.append(child)
        assert child.poll() is None and child in shell_process._active_subprocesses
        code, out, _err = _git_version(tmp_path)  # the rescue's own bounded runner settles and forgets its child
        assert code == 0 and out.startswith("git version")
        other = threading.Thread(target=lambda: refused.append(_git_version(tmp_path)))
        other.start()
        other.join(10)
    assert refused[0][0] == 127 and "admission is closed" in refused[0][2], "another thread's start stays refused"
    with pytest.raises(shell_process.CommandAdmissionClosed, match="stop has begun"):
        with shell_process.tracked_start():
            pytest.fail("this thread is refused again after the block")
    assert shell_process._spawning_subprocesses == 0 and shell_process._active_subprocesses == {child}


def test_a_failed_finalizing_start_settles_and_names_nothing(registry, tmp_path):
    _restart_exit_census(registry.data)
    with shell_process.exit_finalization():
        with pytest.raises(FileNotFoundError):
            with shell_process.tracked_start() as publish:
                publish(shell_process.contained_popen(subprocess.Popen, [str(tmp_path / "missing-binary")], **subprocess_new_group_kwargs()))
        code, _out, err = git_ops._run_git_process_bounded(["git", "status"], timeout=30, cwd=tmp_path / "gone")
    assert code == 127 and err, "no Git process started"
    assert shell_process._spawning_subprocesses == 0 and not shell_process._active_subprocesses
    assert shell_process.unsettled_tracked_children() is None


def test_panic_refuses_a_finalizing_start_before_its_popen(registry, monkeypatch, tmp_path):
    from ouroboros import store_switch

    _restart_exit_census(registry.data)
    shell_process.kill_all_tracked_subprocesses(request_only=True)
    popen = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: popen.append(a))
    with shell_process.exit_finalization():
        with pytest.raises(shell_process.CommandAdmissionClosed, match="Emergency Stop"):
            with shell_process.tracked_start():
                subprocess.Popen(SLEEP)
        code, _out, err = git_ops._run_git_process_bounded(["git", "status"], timeout=30, cwd=tmp_path)
        assert store_switch.rev_parse(tmp_path, "HEAD") == ""
    assert code == 127 and "Emergency Stop" in err
    assert popen == [] and shell_process._spawning_subprocesses == 0


def test_panic_never_waits_for_a_finalizing_start_and_ends_what_it_published(registry):
    _restart_exit_census(registry.data)
    with shell_process.exit_finalization(), shell_process.tracked_start() as publish:
        running = publish(shell_process.contained_popen(subprocess.Popen, SLEEP, **subprocess_new_group_kwargs()))
        registry.started.append(running)
    hold = threading.Event()
    _producer(registry, hold, scope=shell_process.exit_finalization)  # admitted, held inside its Popen
    _wait(lambda: len(registry.started) == 2 and shell_process._spawning_subprocesses == 1)
    with shell_process._subprocess_lock, shell_process._start_settled:
        started = time.monotonic()
        receipts = shell_process.kill_all_tracked_subprocesses(request_only=True)
        assert time.monotonic() - started < 0.5
    assert [row["pid"] for row in receipts if row["requested"]] == [running.pid] and _stopped(running)
    hold.set()
    _wait(lambda: shell_process._spawning_subprocesses == 0)
    assert _stopped(registry.started[1]), "published after the latch: its finalizing starter requested the kill"
    assert not registry.errors

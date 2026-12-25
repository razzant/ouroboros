"""Stop requests, measured retirement and generation outcomes without signalling any OS process."""
from __future__ import annotations

import io
import subprocess
import threading
from types import SimpleNamespace

import pytest

from ouroboros import owned_shutdown, platform_layer, platform_process_target, process_containment
from ouroboros.tools import shell_process as commands
from tests._store_switch_fixtures import Owner, git, switch_root as _switch_root, target_repo as _target_repo

switch_root = _switch_root
target_repo = _target_repo


class _WitnessLock:
    def __init__(self, on_retry=None):
        self.busy = on_retry is not None
        self.on_retry = on_retry
        self.waits = []

    def acquire(self, blocking=True, timeout=-1):
        if self.busy:
            if not blocking:
                return False
            assert timeout > 0, "a busy witness must never get an unbounded wait"
            self.waits.append(timeout)
            if self.on_retry(timeout) is False:
                return False
            self.busy = False
        return True

    def release(self):
        pass


class _Command:
    def __init__(self, pid, on_retry=None):
        self.pid = self._ouroboros_pgid = pid
        self.args, self.returncode, self.reads = ["synthetic-command"], None, []
        self._ouroboros_group_birth = "123.test"
        self._ouroboros_group_held = True
        self._ouroboros_group_lock = _WitnessLock(on_retry)

    def poll(self):
        return self.returncode

    def wait(self, timeout):
        if self.returncode is None:
            raise subprocess.TimeoutExpired(self.args, timeout)
        return self.returncode

    def communicate(self, timeout):
        self.reads.append(timeout)
        self.wait(timeout)
        return b"kept text", b""


@pytest.fixture
def native(monkeypatch):
    """Give real retained-witness code synthetic kernel answers. No signal, census, Popen or waitpid can escape."""
    tasks, requests, births = {}, [], {}
    for module in (commands, platform_layer):
        monkeypatch.setattr(module, "IS_WINDOWS", False)
    monkeypatch.setattr(commands, "_active_subprocesses", set())
    monkeypatch.setattr(commands, "_spawning_subprocesses", 0)
    monkeypatch.setattr(commands, "_start_settled", threading.Condition())
    monkeypatch.setattr(commands, "_panic_requested", False)
    monkeypatch.setattr(commands, "_quiet_frontier", None)
    monkeypatch.setattr(platform_layer, "IS_MACOS", False)
    monkeypatch.setattr(platform_layer, "_proc_start_ticks", lambda pid: births[pid])
    monkeypatch.setattr(platform_layer, "observe_child_exit",
                        lambda pid, _flags: (pid if tasks[pid].poll() is not None else 0, 0))
    monkeypatch.setattr(platform_process_target, "os", SimpleNamespace(WNOHANG=1, waitpid=lambda pid, _f: (pid, 0)))
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda pid: tasks[pid].poll() is None)
    monkeypatch.setattr(process_containment, "process_groups_have_live_members",
                        lambda pids: {pid: tasks[pid].poll() is None for pid in pids})
    for module in (commands, platform_layer):
        monkeypatch.setattr(module, "kill_process_tree", lambda *_a, **_kw: pytest.fail("unwitnessed fallback"))
    monkeypatch.setattr(platform_layer, "kill_pid_tree", lambda *_a, **_kw: pytest.fail("unwitnessed PID"))

    def make(on_retry=None):
        pid = 7_000_000 + len(tasks)
        tasks[pid], births[pid] = _Command(pid, on_retry), 123
        commands._active_subprocesses.add(tasks[pid])
        return tasks[pid]

    def request(pid):
        child = tasks[pid]
        requests.append((pid, getattr(child, "_ouroboros_kill_requested", False)))
        child.returncode = -9
        return True

    monkeypatch.setattr(platform_layer, "kill_process_group_id", request)
    return SimpleNamespace(make=make, births=births, requests=requests)


def _clock(monkeypatch):
    clock = SimpleNamespace(now=0.)
    def sleep(wait):
        clock.now += wait
    time = SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep)
    for module in (commands, owned_shutdown, process_containment):
        monkeypatch.setattr(module, "time", time)
    monkeypatch.setattr(platform_process_target, "monotonic", time.monotonic)
    return clock


def test_stop_retries_a_busy_witness_only_after_requesting_the_other_tree(native, monkeypatch):
    _clock(monkeypatch)
    free = native.make()

    def unlock(_wait):
        assert native.requests == [(free.pid, False)], "the other tree must get its request first"
        assert not getattr(busy, "_ouroboros_kill_requested", False), "the first refusal sent nothing"

    busy = native.make(unlock)
    # Deliberately encounter the busy witness first. The native boundary asserts the two exact identities.
    class BusyFirst(set):
        def copy(self):
            return (busy, free)

    monkeypatch.setattr(commands, "_active_subprocesses", BusyFirst([busy, free]))
    assert commands.kill_all_tracked_subprocesses(deadline=1.) is None
    assert native.requests == [(free.pid, False), (busy.pid, False)] and not commands._active_subprocesses


@pytest.mark.parametrize("deadline", [1., .02], ids=["normal-budget", "shorter-than-a-poll"])
def test_two_busy_witnesses_each_get_a_retry_even_if_one_stays_busy(native, monkeypatch, deadline):
    clock = _clock(monkeypatch)

    def held(wait):
        clock.now += wait
        return False

    stuck, free_next = native.make(held), native.make(lambda _wait: None)

    class StuckFirst(set):
        def copy(self):
            return (stuck, free_next)

    monkeypatch.setattr(commands, "_active_subprocesses", StuckFirst([stuck, free_next]))
    assert commands.kill_all_tracked_subprocesses(deadline=deadline) == {
        "state": "unconfirmed", "pids": [stuck.pid], "unpublished": 0}
    assert native.requests == [(free_next.pid, False)] and clock.now == deadline


@pytest.mark.parametrize("ending", ["timeout", "stop-now"])
@pytest.mark.parametrize("witness", ["released", "changed", "after-bound"])
def test_command_interruption_retries_only_a_still_owned_witness_within_the_drain(native, monkeypatch, ending, witness):
    clock = _clock(monkeypatch)

    def unlock(_wait):
        assert native.requests == [] and not getattr(child, "_ouroboros_kill_requested", False)
        clock.now = 5. if witness == "after-bound" else 4.
        if witness == "changed":
            native.births[child.pid] = 999

    child = native.make(unlock)
    stop = (lambda: True) if ending == "stop-now" else None
    expected = commands.CommandStopped if stop else subprocess.TimeoutExpired
    with pytest.raises(expected) as caught:
        commands.communicate_or_stop(child, 10, stop, tracked=True)
    sent = witness == "released"
    assert child._ouroboros_group_lock.waits == [5.]
    assert child.reads[-1] == (0. if witness == "after-bound" else 1.)  # no fresh drain budget
    assert caught.value.kill_requested is sent
    assert native.requests == ([(child.pid, False)] if sent else [])
    assert getattr(child, "_ouroboros_kill_requested", False) is sent
    if not sent:
        assert child in commands._active_subprocesses and child.poll() is None


def test_neither_panic_command_phase_waits_or_leaves_a_kill_for_the_witness_owner(native):
    child = native.make(lambda _wait: pytest.fail("Panic cannot wait for a witness lock"))
    [receipt] = commands.kill_all_tracked_subprocesses(request_only=True)
    assert not receipt["requested"] and receipt["scope"] == "group"
    assert commands.kill_all_tracked_subprocesses() == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
    assert native.requests == [] and child in commands._active_subprocesses
    child._ouroboros_group_lock.busy = False
    assert platform_process_target.retained_child_group(child), "the next reader has no implicit side effect"
    assert native.requests == [] and not getattr(child, "_ouroboros_kill_requested", False)


@pytest.mark.parametrize("released", [True, False], ids=["retry-lands", "still-busy"])
def test_preflight_git_add_shares_its_existing_drain_and_keeps_unproven_tree(native, monkeypatch, tmp_path, released):
    from ouroboros import preflight_runner, test_evidence

    clock = _clock(monkeypatch)
    monkeypatch.setattr(preflight_runner, "time", commands.time)
    marked = []

    def unlock(wait):
        assert wait == 10 and native.requests == []
        clock.now += 4 if released else wait
        return released

    child = native.make(unlock)
    monkeypatch.setattr(preflight_runner.subprocess, "Popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(test_evidence, "stamp_preflight_owner", lambda *_a, materializing, **_kw: marked.append(materializing))
    rc, words, unproven = preflight_runner._add_hermetic_worktree(tmp_path, tmp_path / "stage" / "repo", timeout=3)
    assert rc == 124 and child.reads == [3, 6 if released else 0]
    assert words.endswith("termination requested" if released else "termination request unconfirmed")
    assert native.requests == ([(child.pid, False)] if released else [])
    assert bool(unproven) is not released and marked == ([True, False] if released else [True])


@pytest.mark.parametrize("producer", ["pip", "smoke", "worktree-add", "bounded-git", "prepared-git"])
@pytest.mark.parametrize("drained", [2., 10.], ids=["time-left", "deadline-spent"])
def test_timeout_retirement_gets_only_the_leftover_drain_and_the_kill_fact(native, monkeypatch, tmp_path, producer, drained):
    """Use the real retirement with a held witness and a slow exiting member, never an OS child."""
    import contextlib

    from ouroboros import preflight_runner, process_logging, test_evidence
    from supervisor import git_ops, git_ops_reset, update_merge

    clock, child = _clock(monkeypatch), native.make()
    for module in (git_ops, git_ops_reset, update_merge, preflight_runner):
        monkeypatch.setattr(module, "time", commands.time)
    monkeypatch.setattr(commands, "contained_popen", lambda *_a, **_k: child)
    waits, marked = [], []

    def unlock(wait):
        assert wait == 10 - drained
        clock.now += .25

    def reap(timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise subprocess.TimeoutExpired(child.args, timeout)
        assert child._ouroboros_kill_requested and timeout == 10
        clock.now += drained
        child._ouroboros_group_lock = _WitnessLock(unlock)
        child.returncode = 0  # only the actual request, not -SIGKILL, tells retirement to keep sampling
        return 0

    child.wait = reap

    def communicate(timeout, input=None):
        reap(timeout)
        return "", b""

    child.communicate = communicate
    child.stdin, child.stdout, child.stderr = io.BytesIO(), io.BytesIO(b"start: ok\nprepare: ok\n"), io.BytesIO()
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda _pid: clock.now < drained + .28)
    if producer == "pip":
        monkeypatch.setattr(git_ops_reset, "_go", lambda: SimpleNamespace(
            REPO_DIR=tmp_path, DRIVE_ROOT=tmp_path, append_jsonl=lambda *_a: None, utc_now_iso=lambda: "time"))
        monkeypatch.setattr(git_ops_reset, "_installs_nothing", lambda: "")
        monkeypatch.setattr(git_ops_reset, "_foreign", lambda _: "")
        monkeypatch.setattr(git_ops_reset, "_dependency_install_plan", lambda _: (["fixture"], "fixture", tmp_path / "lock"))
        monkeypatch.setattr(git_ops_reset, "_dependency_fingerprint", lambda *_a: "fixture")
        monkeypatch.setattr(process_logging, "relayed_child_output", lambda: contextlib.nullcontext(io.BytesIO()))
        ok, detail = git_ops_reset.sync_runtime_dependencies("fixture")
        assert not ok
        unsettled = "exit unconfirmed" in detail
    elif producer == "smoke":
        monkeypatch.setattr(update_merge, "_g", SimpleNamespace(REPO_DIR=tmp_path))
        answer = update_merge._run_update_smoke(["fixture"], timeout_sec=3)
        assert (answer["ok"], answer["returncode"]) == (False, 124)
        unsettled = "exit unconfirmed" in answer["stderr"]
    elif producer == "bounded-git":
        with pytest.raises(subprocess.SubprocessError) as caught:
            git_ops._run_git_process_bounded(["fixture"], timeout=3, cwd=tmp_path, require_settled=True)
        unsettled = not caught.value.tree_ended
    elif producer == "prepared-git":
        from ouroboros import update_channels

        monkeypatch.setattr(git_ops, "current_repo_dir", lambda: tmp_path)
        monkeypatch.setattr(git_ops, "selected_git", lambda: "git")
        monkeypatch.setattr(git_ops, "host_git_env", dict)
        monkeypatch.setattr(git_ops, "_detached_repair_blocked", lambda: False)
        monkeypatch.setattr(git_ops, "rescue_git_capture", lambda cmd: (int("symbolic-ref" in cmd), "", ""))
        monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 3)
        ok, detail = git_ops._attach_detached_head_locked("fixture", "a" * 40)
        assert not ok and "TimeoutExpired" in detail
        unsettled = child in commands._active_subprocesses
    else:
        monkeypatch.setattr(test_evidence, "stamp_preflight_owner", lambda *_a, materializing, **_kw: marked.append(materializing))
        rc, detail, unproven = preflight_runner._add_hermetic_worktree(tmp_path, tmp_path / "temp/repo", timeout=3)
        assert rc == 124 and detail.endswith("termination requested")
        unsettled = bool(unproven)
        assert marked == ([True] if unsettled else [True, False])
    assert native.requests == [(child.pid, False)] and waits == [120 if producer == "pip" else 3, 10]
    assert unsettled is (drained == 10)
    assert child._ouroboros_group_lock.waits == ([] if unsettled else [8.])
    assert (child in commands._active_subprocesses) is unsettled
    assert (clock.now == 10) if unsettled else (drained + .28 <= clock.now < 10)


@pytest.mark.parametrize("exit_by", ["owner-retirement", "late-notification", "natural-exit", "scheduler-late",
                                    "measurement-late"])
def test_ordinary_stop_wakes_on_retirement_and_still_polls_natural_exit(native, monkeypatch, exit_by):
    clock = _clock(monkeypatch)
    monkeypatch.setattr(commands, "stop_begun", lambda: True)
    child, wakes = native.make(), []
    deadline = .05
    exit_at = .022 if exit_by == "owner-retirement" else .041
    notified = exit_by in ("owner-retirement", "late-notification")
    monkeypatch.setattr(commands, "_end_tree", lambda _child: False)  # request does not prove the tree ended
    if notified:
        child.returncode = 0  # the root was already gone, leaving a live member
        monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda _pid: clock.now < exit_at)
    else:
        def poll():
            if clock.now < exit_at:
                return None
            if exit_by == "measurement-late":
                clock.now = deadline + .001  # an otherwise positive read finished too late
            return 0

        monkeypatch.setattr(child, "poll", poll)

    class OrderedCondition(threading.Condition):
        def wait(self, timeout=None):
            if notified and clock.now < exit_at <= clock.now + timeout:
                clock.now = exit_at
                assert commands.retire_tracked(child)  # another owner commits its real measured retirement
                assert wakes == [exit_at]
                return True
            clock.now += timeout
            if exit_by == "scheduler-late":
                clock.now = deadline + .001  # no sample at the scheduled wake was possible
            return False

        def notify_all(self):
            wakes.append(clock.now)
            super().notify_all()

    monkeypatch.setattr(commands, "_start_settled", OrderedCondition())
    outcome = commands.kill_all_tracked_subprocesses(deadline=deadline)
    if exit_by.endswith("-late"):
        assert outcome == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
        assert clock.now == deadline + .001 and child in commands._active_subprocesses
    else:
        assert outcome is None and child not in commands._active_subprocesses
        assert clock.now == pytest.approx(exit_at if notified else .045)


def test_a_start_published_during_the_registry_snapshot_cannot_disappear(native, monkeypatch):
    child = native.make()

    class Publication(set):
        def copy(self):
            snapshot = super().copy()
            self.add(child)
            commands._spawning_subprocesses = 0  # the old ordering could meet publication in neither read
            return snapshot

    monkeypatch.setattr(commands, "_spawning_subprocesses", 1)
    monkeypatch.setattr(commands, "_active_subprocesses", Publication())
    assert commands.unsettled_tracked_children() == {"state": "unconfirmed", "pids": [], "unpublished": 1}
    assert commands.unsettled_tracked_children() == {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}


def _at_deadline(monkeypatch, root, *, on_time, other=None, residual=None, measure=None, snapshot=None):
    """Exercise the real first/joined stop with only the memory owners and their scheduler scripted."""
    from ouroboros import launch_custody, workspace_executor

    stop, calls = owned_shutdown._Stop(), []
    stop.deadline = 1.
    monkeypatch.setattr(owned_shutdown, "_GENERATION_STOP", stop)
    with monkeypatch.context() as scope:
        clock = _clock(scope)
        scope.setattr(launch_custody, "name_ledger_debt", lambda *_a: {})
        scope.setattr(workspace_executor, "_services_snapshot", lambda: ())
        scope.setattr(owned_shutdown, "_stamp", lambda *_a, **_kw: [])
        if measure is None:
            scope.setattr(commands, "unsettled_tracked_children", lambda: residual)

        def result():
            calls.append("commands")
            if measure is not None:
                clock.now = .972 if measure[0] else 1.028
                assert commands.retire_tracked(measure[1])
            clock.now = .972 if on_time else 1.028
            return snapshot

        def owners(_root, _deadline):
            return [("commands", result), ("kept_job", lambda: other)]

        class ScheduledThread:
            def __init__(self, *, name, target, daemon):
                self.name, self.target = name, target

            def start(self):
                if self.name != "owned-stop-commands":
                    self.target()  # independent owner got its own turn before the command's last proof

            def join(self, timeout):
                assert timeout == max(0., stop.deadline - clock.now)
                if self.name == "owned-stop-commands":
                    self.target()  # actual _start publishes after any injected interruption
                clock.now = max(clock.now, stop.deadline)

            def is_alive(self):
                return (on_time or measure is not None) and self.name == "owned-stop-commands"

        scope.setattr(owned_shutdown, "_memory_owners", owners)
        scope.setattr(owned_shutdown, "threading", SimpleNamespace(Thread=ScheduledThread))
        first = owned_shutdown.stop_owned_work(root)
        joined = owned_shutdown.stop_owned_work(root)
    assert calls == ["commands"] and first == joined
    return first


@pytest.mark.parametrize("on_time", [True, False])
def test_stop_accepts_only_an_owner_receipt_published_by_the_deadline(monkeypatch, tmp_path, on_time):
    outcome = _at_deadline(monkeypatch, tmp_path, on_time=on_time)
    assert outcome["state"] == ("completed" if on_time else "unconfirmed"), outcome
    assert outcome["memory_unconfirmed"] == ({} if on_time else {"commands": {"state": "unfinished"}})


def test_late_named_residuals_refine_a_placeholder_without_erasing_other_debt(monkeypatch, tmp_path):
    late = {"state": "unconfirmed", "pids": [42], "unpublished": 1}
    kept = {"state": "unconfirmed", "pids": [81]}
    outcome = _at_deadline(monkeypatch, tmp_path, on_time=False, other=kept, residual=late)
    assert outcome["state"] == "unconfirmed" and outcome["memory_unconfirmed"] == {"commands": late, "kept_job": kept}


@pytest.mark.parametrize("timely", [True, False], ids=["owner-published-late", "proof-itself-late"])
@pytest.mark.parametrize("kept", [None, {"state": "unconfirmed", "pids": [81]}], ids=["alone", "other-owner"])
def test_generation_uses_timed_last_retirement_when_command_owner_has_not_reported(native, monkeypatch, tmp_path,
                                                                                   timely, kept):
    child = native.make()
    child.returncode = 0  # synthetic, with no signal; it still needs whole-tree retirement
    outcome = _at_deadline(monkeypatch, tmp_path, on_time=False, other=kept, measure=(timely, child))
    expected = {} if timely else {"commands": {"state": "unfinished"}}
    if kept is not None:
        expected["kept_job"] = kept
    assert outcome["memory_unconfirmed"] == expected
    assert outcome["state"] == ("unconfirmed" if expected else "completed")


@pytest.mark.parametrize("timely", [True, False])
def test_only_timely_retirement_supersedes_the_command_owners_named_snapshot(native, monkeypatch, tmp_path, timely):
    child = native.make()
    child.returncode = 0
    snapshot = {"state": "unconfirmed", "pids": [child.pid], "unpublished": 0}
    other = {"state": "unconfirmed", "pids": [81]}
    outcome = _at_deadline(monkeypatch, tmp_path, on_time=False, measure=(timely, child), other=other, snapshot=snapshot)
    expected = {"kept_job": other} if timely else {"kept_job": other, "commands": snapshot}
    assert outcome["state"] == "unconfirmed" and outcome["memory_unconfirmed"] == expected


def test_late_probe_drops_only_exact_handles_retired_during_its_read(native, monkeypatch):
    seen, owed = native.make(), native.make()
    retire = commands.retire_tracked

    class OrderedSnapshot(set):
        def copy(self):
            return seen, owed

    def reader(proc, **kwargs):
        if proc is owed:
            seen.returncode = 0
            assert retire(seen)  # the exact earlier handle retired while the probe worked on another
        return retire(proc, **kwargs)

    monkeypatch.setattr(commands, "_active_subprocesses", OrderedSnapshot([seen, owed]))
    monkeypatch.setattr(commands, "retire_tracked", reader)
    assert commands.unsettled_tracked_children() == {"state": "unconfirmed", "pids": [owed.pid], "unpublished": 0}


def test_prepared_git_root_exit_cannot_drop_its_live_tree_from_the_stop_frontier(native, monkeypatch, tmp_path):
    from ouroboros import update_channels
    from supervisor import git_ops

    _clock(monkeypatch)
    monkeypatch.setattr(git_ops, "time", commands.time)

    child = native.make()
    commands._active_subprocesses.remove(child)  # its producer publishes it
    child.stdin, child.stdout = io.BytesIO(), io.BytesIO(b"start: ok\nprepare: ok\n")

    def commit(*, input=None, timeout):
        if input is None:
            assert timeout == 10 and child.returncode == 0
            return b"", None  # the cleanup drain, after the prepared transaction's reply
        assert input == b"commit\n" and timeout == 5
        child.returncode = 0
        return b"commit: ok\n", None

    child.communicate = commit
    started = []
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: tmp_path)
    monkeypatch.setattr(git_ops, "selected_git", lambda: "fixture-git")
    monkeypatch.setattr(git_ops, "rescue_git_capture", lambda argv: (1 if argv[1] == "symbolic-ref" else 0, "", ""))
    monkeypatch.setattr(git_ops, "_detached_repair_blocked", lambda: False)
    monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 5)

    def fake_popen(*_a, **_kw):
        return child

    monkeypatch.setattr(git_ops, "subprocess", SimpleNamespace(Popen=fake_popen, PIPE=-1, STDOUT=-2))
    monkeypatch.setattr(commands, "contained_popen", lambda popen, argv, **_kw: started.append((popen, argv)) or child)
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda pid: pid == child.pid)
    assert git_ops._attach_detached_head_locked("fixture", "a" * 40) == (True, "")
    assert started == [(fake_popen, ["fixture-git", "update-ref", "--no-deref", "--stdin"])]
    assert native.requests == []  # successful Commit must not request the tree's end
    assert child in commands._active_subprocesses and child.stdin.closed and child.stdout.closed
    monkeypatch.setattr(commands, "stop_begun", lambda: True)
    monkeypatch.setattr(commands, "stop_deadline", lambda: 1.)
    with commands._start_settled:
        commands._record_quiet_frontier()
    assert not commands.tracked_commands_quiet_by(1.)
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda _pid: False)
    assert commands.retire_tracked(child) and commands.tracked_commands_quiet_by(1.)


def _stub_prepared_git(monkeypatch, tmp_path, child):
    from ouroboros import update_channels
    from supervisor import git_ops

    commands._active_subprocesses.remove(child)  # let the actual producer publish it
    child.stdin, child.stdout = io.BytesIO(), io.BytesIO(b"start: ok\nprepare: ok\n")
    starts = []

    def spawn(argv, **_kwargs):
        starts.append(argv)
        return child

    monkeypatch.setattr(commands, "stop_begun", lambda: False)
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: tmp_path)
    monkeypatch.setattr(git_ops, "selected_git", lambda: "fixture-git")
    monkeypatch.setattr(git_ops, "rescue_git_capture", lambda argv: (1 if argv[1] == "symbolic-ref" else 0, "", ""))
    monkeypatch.setattr(git_ops, "_detached_repair_blocked", lambda: False)
    monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 5)
    monkeypatch.setattr(git_ops, "subprocess", SimpleNamespace(
        Popen=spawn, PIPE=-1, STDOUT=-2, TimeoutExpired=subprocess.TimeoutExpired,
    ))
    return git_ops, starts


@pytest.mark.parametrize("phase", ["Prepare", "Commit"])
@pytest.mark.parametrize("witness", ["released", "foreign", "after-bound"])
def test_prepared_git_timeout_requests_the_exited_leaders_owned_tree(native, monkeypatch, tmp_path, phase, witness):
    import queue

    clock = _clock(monkeypatch)
    descendant_live, joins, exchanges = True, [], []

    def unlock(wait):
        assert wait == 10 and not native.requests and child.poll() == 0 and descendant_live
        clock.now += wait if witness == "after-bound" else 4
        if witness == "foreign":
            native.births[child.pid] = 999

    child = native.make(unlock)
    git_ops, starts = _stub_prepared_git(monkeypatch, tmp_path, child)
    monkeypatch.setattr(git_ops, "time", commands.time)

    def signal_group(pid):
        nonlocal descendant_live
        assert pid == child.pid and child in commands._active_subprocesses
        native.requests.append((pid, getattr(child, "_ouroboros_kill_requested", False)))
        descendant_live = False
        return True

    monkeypatch.setattr(platform_layer, "kill_process_group_id", signal_group)
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda pid: pid == child.pid and descendant_live)
    queue_get = queue.Queue.get

    def get_reply(replies, *, timeout):
        assert timeout == 5
        if phase == "Prepare":
            child.returncode = 0  # leader exited, reader still blocked by the descendant
        return queue_get(replies, block=False)

    def communicate(*, input=None, timeout):
        exchanges.append((input, timeout))
        if input == b"commit\n":
            assert phase == "Commit" and timeout == 5
            child.returncode = 0  # leader exited, but communicate cannot drain stdout
        if descendant_live:
            raise subprocess.TimeoutExpired(child.args, timeout)
        return b"", None

    class Reader:
        def __init__(self, *, target, daemon):
            assert daemon
            self.target = target
            self.alive = False

        def start(self):
            self.alive = phase == "Prepare"
            if not self.alive:
                self.target()

        def join(self, timeout=None):
            if phase == "Prepare":
                assert timeout is not None
                joins.append(timeout)
                clock.now += min(timeout, 2) if not descendant_live else timeout
                if not descendant_live and timeout >= 2:
                    self.alive = False

        def is_alive(self):
            return self.alive

    monkeypatch.setattr(queue.Queue, "get", get_reply)
    monkeypatch.setattr(threading, "Thread", Reader)
    child.communicate = communicate
    ok, reason = git_ops._attach_detached_head_locked("fixture", "a" * 40)
    assert not ok and reason.startswith("Empty:" if phase == "Prepare" else "TimeoutExpired:")
    assert starts == [["fixture-git", "update-ref", "--no-deref", "--stdin"]]
    assert child._ouroboros_group_lock.waits == [10]
    sent = witness == "released"
    assert native.requests == ([(child.pid, False)] if sent else [])
    assert getattr(child, "_ouroboros_kill_requested", False) is sent
    assert (child in commands._active_subprocesses) is not sent
    assert child.stdin.closed is sent and child.stdout.closed is sent
    if phase == "Prepare":
        assert joins == [0 if witness == "after-bound" else 6]
        assert exchanges == ([(None, 4)] if sent else [])
    else:
        assert exchanges == [(b"commit\n", 5), (None, 0 if witness == "after-bound" else 6)]


def test_prepared_git_reader_start_failure_aborts_without_joining(native, monkeypatch, tmp_path):
    _clock(monkeypatch)
    child = native.make()
    git_ops, starts = _stub_prepared_git(monkeypatch, tmp_path, child)
    monkeypatch.setattr(git_ops, "time", commands.time)
    exchanges = []

    class RefusedReader:
        def __init__(self, **_kwargs):
            pass

        def start(self):
            raise RuntimeError("reader refused")

        def is_alive(self):
            return False

        def join(self, **_kwargs):
            pytest.fail("never join an unstarted reader")

    def communicate(*, input=None, timeout):
        exchanges.append((input, timeout))
        child.returncode = 0
        return b"", None

    monkeypatch.setattr(threading, "Thread", RefusedReader)
    child.communicate = communicate
    assert git_ops._attach_detached_head_locked("fixture", "a" * 40) == (False, "RuntimeError: reader refused")
    assert starts == [["fixture-git", "update-ref", "--no-deref", "--stdin"]]
    assert exchanges == [(b"abort\n", 5), (None, 10)] and not native.requests
    assert child not in commands._active_subprocesses and child.stdin.closed and child.stdout.closed


@pytest.mark.parametrize("on_time", [True, False])
def test_restore_consumes_the_generations_receipt_not_a_later_empty_registry(monkeypatch, switch_root, target_repo,
                                                                         on_time):
    from ouroboros import store_switch

    repo, old, new = target_repo
    store_switch.record_switch_intent(switch_root, target_sha=old, target_ref="v-old", reason="test", door="ui_rollback")
    owner = Owner(repo)
    monkeypatch.setattr(store_switch, "switching_owner", lambda _door: owner)
    stop = _at_deadline(monkeypatch, switch_root, on_time=on_time)
    observed = store_switch.switch_at_restart(switch_root, repo, {
        "worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": stop}, restart_drained=True)
    assert observed["status"] == ("switched" if on_time else "refused"), observed
    assert git(repo, "rev-parse", "HEAD") == (old if on_time else new)
    if not on_time:
        assert "owned_work_unconfirmed" in observed["blockers"] and not owner.calls


@pytest.mark.parametrize("on_time", [True, False])
def test_reset_handoff_consumes_the_same_stop_receipt(monkeypatch, switch_root, on_time):
    from ouroboros import store_switch
    from supervisor import state_initialization

    monkeypatch.setattr(state_initialization, "_requested_reset", None)
    state_initialization.request_runtime_reset(switch_root, launch_protection=lambda: "local")
    stop = _at_deadline(monkeypatch, switch_root, on_time=on_time)
    observed = store_switch.switch_at_restart(switch_root, None, {
        "worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": stop}, restart_drained=True)
    assert observed["status"] == ("reset_requested" if on_time else "reset_interrupted"), observed
    if not on_time:
        assert "owned_work_unconfirmed" in state_initialization.reset_status(switch_root)["error"]


@pytest.mark.parametrize("on_time", [True, False])
def test_body_adoption_arms_only_on_the_timely_stop_receipt(monkeypatch, tmp_path, on_time):
    from ouroboros import body_adoption
    from tests._body_adoption_fixtures import EXITED, Scene

    scene = Scene(tmp_path, monkeypatch)
    scene.commit()
    scene.authorize()
    assert body_adoption.bind_restart(lambda **_kw: (True, "ok"), scene.data, "adopt it")()[0]
    stop = _at_deadline(monkeypatch, scene.data, on_time=on_time)
    phase = body_adoption.arm(scene.data, worker_exits=EXITED, live_children=[], owned_stop=stop, owner_restart=False)
    assert phase == ("armed" if on_time else "authorized")
    assert scene.pointer().exists() is on_time

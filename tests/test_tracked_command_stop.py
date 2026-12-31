"""The tracked command wait reads an in-process turn's Stop now (R4), and nothing else changes.

``shell_process._tracked_subprocess_run`` waited in one ``communicate(timeout)``, so a command of an inline
Presence or direct-chat turn ran its whole requested time after Stop now (the turn's Stop kills no process).
With a ``stop`` reader the same requested timeout is waited in ``communicate`` slices; Stop now kills the
command's process group as the timeout does and keeps what it already wrote. Without a reader (an ordinary pooled worker,
whose Stop is the worker kill) the wait is the one ``communicate(timeout)`` it was. Natural exit, the requested
timeout and Panic keep their meaning. Real child processes; no clock or Popen is faked.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import shlex
import signal
import subprocess
import sys
import time
from datetime import timedelta
from types import SimpleNamespace

import pytest

from ouroboros.platform_layer import pid_provably_gone
from ouroboros.tools import shell_process
from ouroboros.tools.shell_process import CommandStopped, _tracked_subprocess_run, turn_stop_reader
from tests._review_session_route_shared import (  # noqa: F401 — the owned gateway stays offline
    FakeGateway, _owned_gateway_uses_each_test_transport, fake_route)
from tests._slow_git import posix_git, slow_git  # noqa: F401
from tests._task_controls import ask_to_stop, copies_recorded, forget, last_turn_asked, running, wrap_up
from tests._writable_review_shared import author, writable_engine  # noqa: F401

# The commands are `sh -c` scripts reporting their own and a background child's pid ($$, $!): POSIX pids only.
posix_sh = pytest.mark.skipif(os.name != "posix", reason="uses sh and its POSIX pids")


def _gone(*pids, within=5.0):
    deadline = time.monotonic() + within
    while not all(pid_provably_gone(pid) for pid in pids) and time.monotonic() < deadline:
        time.sleep(0.05)
    return all(pid_provably_gone(pid) for pid in pids)


def _run(tmp_path, script, **kwargs):
    return _tracked_subprocess_run(["sh", "-c", script], cwd=str(tmp_path), stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, text=True, **kwargs)


@posix_sh
def test_stop_now_kills_the_whole_group_and_keeps_the_output_so_far(tmp_path):
    started = time.monotonic()
    with pytest.raises(CommandStopped) as stopped:
        _run(tmp_path, "echo before; sleep 30 & echo $! > child.pid; echo $$ > shell.pid; wait; echo after",
             timeout=60, stop=lambda: time.monotonic() - started > 1.0)
    assert time.monotonic() - started < 5, "within a poll of the Stop, not the 30 s the command asked for"
    assert "before" in stopped.value.output and "after" not in stopped.value.output
    shell, child = (int((tmp_path / name).read_text()) for name in ("shell.pid", "child.pid"))
    assert _gone(shell, child), ("the background grandchild went with its group, and its leader was retired",
                                 _stat_rows(shell, child))
    assert not any(proc.poll() is None for proc in shell_process._active_subprocesses)


def _stat_rows(*pids):
    """state, ppid, pgid of each pid still in /proc (Linux), for a recurrence's own evidence."""
    rows = {}
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat", "rb") as handle:
                rows[pid] = handle.read().rpartition(b")")[2].split()[:3]
        except OSError as exc:
            rows[pid] = type(exc).__name__
    return rows


def _census_live_first(monkeypatch, reads):
    """The group census answers "live" for the first ``reads`` reads of each group, as it does while a just-SIGKILLed
    member is still exiting (state not yet Z), then reads the real /proc again."""
    from ouroboros import process_containment

    real, seen = process_containment.process_group_has_live_members, []

    def census(pgid):
        seen.append(pgid)
        return True if seen.count(pgid) <= reads else real(pgid)

    monkeypatch.setattr(process_containment, "process_group_has_live_members", census)
    return seen


@posix_sh
@pytest.mark.parametrize("still_live", [False, True], ids=["member-still-exiting", "group-stays-live"])
def test_stop_now_retires_its_killed_group_once_the_census_settles_and_never_while_it_reads_live(
        tmp_path, monkeypatch, still_live):
    """After Stop now's own group kill a member may still be exiting when the census first reads it: retirement reads
    again within the settle bound and then consumes the leader (the census settled), but a group the census keeps
    reading live stays retained with its leader waitable, the stop still prompt (liveness stays fail-closed)."""
    from ouroboros.platform_layer import observe_child_exit
    from ouroboros.process_containment import KILLED_GROUP_SETTLE_SEC

    seen = _census_live_first(monkeypatch, 10**6 if still_live else 1)
    started = time.monotonic()
    with pytest.raises(CommandStopped):
        _run(tmp_path, "sleep 30 & echo $$ > shell.pid; wait", timeout=60, stop=lambda: time.monotonic() - started > 1.0)
    assert time.monotonic() - started < 3 + KILLED_GROUP_SETTLE_SEC
    shell = int((tmp_path / "shell.pid").read_text())
    retained = [proc for proc in shell_process._active_subprocesses if proc.pid == shell]
    if not still_live:
        assert seen.count(shell) >= 2 and not retained and _gone(shell), "a second read settled the killed group"
        return
    assert seen.count(shell) >= 2, "the settle bound read again before giving up"
    assert retained and observe_child_exit(shell)[0] == shell, "a group still reading live keeps its leader"
    proc, again = retained[0], time.monotonic()
    assert not shell_process.retire_tracked(proc) and not shell_process.retire_tracked(proc, killed=False)
    assert time.monotonic() - again < 0.5, "the settle window never reopens: later probes of a live tree add no wait"
    monkeypatch.undo()
    held = shell_process._held(proc)
    held.pop("_ouroboros_settle_until")
    # The ordinary stop's own deadline is its only wait: a tree it saw empty that reads live again at retirement adds
    # none, even with the handle's settle window unopened, and stays named.
    from ouroboros import process_containment
    flips = iter([False])
    monkeypatch.setattr(process_containment, "process_group_has_live_members", lambda _pgid: next(flips, True))
    stopping = time.monotonic()
    shell_process.kill_all_tracked_subprocesses(deadline=time.monotonic())
    assert time.monotonic() - stopping < 0.5 and proc in shell_process._active_subprocesses
    monkeypatch.undo()
    # An owner that knows only that its root died of the kill (the Git owners retire with a plain call) settles the
    # same way: a first read that still says live is read again inside the handle's window.
    held.pop("_ouroboros_settle_until", None)
    seen = _census_live_first(monkeypatch, 2)
    assert not shell_process.retire_tracked(proc, killed=False) and seen.count(shell) == 1, "the no-wait probe reads once"
    assert shell_process.retire_tracked(proc) and seen.count(shell) >= 3 and _gone(shell)


@posix_sh
def test_without_a_reader_the_wait_is_the_one_communicate_it_was(tmp_path, monkeypatch):
    waits = []
    communicate = subprocess.Popen.communicate

    def recorded(self, *args, **kwargs):
        if self.args[:1] == ["sh"]:
            waits.append(kwargs.get("timeout"))
        return communicate(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", recorded)
    done = _run(tmp_path, "echo one; sleep 0.5; echo two", timeout=30)
    assert (done.returncode, done.stdout.split()) == (0, ["one", "two"])
    assert waits == [30], "no slices, no reader"
    with pytest.raises(subprocess.TimeoutExpired) as expired:
        _run(tmp_path, "sleep 5", timeout=1)
    assert expired.value.timeout == 1


@posix_sh
def test_a_reader_that_never_fires_keeps_natural_exit_and_the_requested_timeout(tmp_path):
    done = _run(tmp_path, "echo one; sleep 1; echo two", timeout=30, stop=lambda: False)
    assert (done.returncode, done.stdout.split()) == (0, ["one", "two"]), "all output, across slices"
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as expired:
        _run(tmp_path, "sleep 30 & echo $! > child.pid; wait", timeout=2, stop=lambda: False)
    assert expired.value.timeout == 2 and 1.5 < time.monotonic() - started < 10
    assert _gone(int((tmp_path / "child.pid").read_text())), "the timeout still kills the group"


@posix_sh
@pytest.mark.parametrize("reader", [None, lambda: False], ids=["pooled", "in-process"])
def test_the_requested_timeout_keeps_what_the_command_wrote(tmp_path, reader):
    """The deadline ends the work as Stop now does, whichever wait ran: the group kill, then one bounded read whose
    streams ride on the timeout, each line once."""
    with pytest.raises(subprocess.TimeoutExpired) as expired:
        _run(tmp_path, "echo before; echo trouble >&2; sleep 30 & echo $! > child.pid; wait; echo after",
             timeout=1.5, stop=reader)
    assert (expired.value.output, expired.value.stderr, expired.value.timeout) == ("before\n", "trouble\n", 1.5)
    assert _gone(int((tmp_path / "child.pid").read_text())), "the timeout still kills the group"


@posix_sh
@pytest.mark.parametrize("reader", [None, lambda: False], ids=["pooled", "in-process"])
def test_a_descendant_holding_the_pipes_outside_the_group_bounds_the_read_and_keeps_what_arrived(tmp_path, reader):
    """A descendant that left the command's group still holds its pipes after the kill: the read after it ends within
    its 5 s bound, and what arrived before the kill still rides on the timeout."""
    holder = tmp_path / "holder.pid"
    detached = (f"{shlex.quote(sys.executable)} -c 'import os, pathlib, time; os.setsid(); "
                "pathlib.Path(\"holder.pid\").write_text(str(os.getpid())); time.sleep(30)'")
    started = time.monotonic()
    try:
        with pytest.raises(subprocess.TimeoutExpired) as expired:
            _run(tmp_path, f"echo before; echo trouble >&2; {detached} & "
                           "while [ ! -s holder.pid ]; do sleep 0.05; done; sleep 30", timeout=3, stop=reader)
        assert time.monotonic() - started < 20, "the read after the kill is bounded, far short of the holder's 30 s"
        assert not pid_provably_gone(int(holder.read_text())), "the holder outlived the kill: the case really ran"
        streams = [shell_process._stream_text(stream) for stream in (expired.value.output, expired.value.stderr)]
        assert streams == ["before\n", "trouble\n"]
    finally:
        if holder.exists():
            with contextlib.suppress(ProcessLookupError):
                os.kill(int(holder.read_text()), signal.SIGKILL)  # the one pid this test detached


@posix_sh
@pytest.mark.parametrize("ending", ["pooled-deadline", "in-process-deadline", "stop-now"])
def test_the_wait_reaps_its_killed_child_while_a_detached_descendant_keeps_the_pipe(tmp_path, ending):
    """The wait as an executor's raw child meets it: after the caller's own kill the bounded read times out on a pipe a
    detached descendant holds, and the killed child is still reaped before the wait raises, so its exit code is known
    to the caller's memory facts and custody retirement (``pid_provably_gone`` reads an unreaped zombie as alive).
    Stop now still observes that exit."""
    holder = tmp_path / "holder.pid"
    detached = (f"{shlex.quote(sys.executable)} -c 'import os, pathlib, time; os.setsid(); "
                "pathlib.Path(\"holder.pid\").write_text(str(os.getpid())); time.sleep(30)'")
    proc = subprocess.Popen(["sh", "-c", f"echo before; {detached} & while [ ! -s holder.pid ]; do sleep 0.05; done; "
                             "sleep 30"], cwd=str(tmp_path), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)
    stop = {"pooled-deadline": None, "in-process-deadline": lambda: False,
            "stop-now": lambda: holder.exists() and bool(holder.read_text())}[ending]
    try:
        with pytest.raises(CommandStopped if ending == "stop-now" else subprocess.TimeoutExpired) as ended:
            shell_process.communicate_or_stop(proc, 30 if ending == "stop-now" else 3, stop,
                                              lambda: os.killpg(proc.pid, signal.SIGKILL))  # the group only
        assert not pid_provably_gone(int(holder.read_text())), "the holder outlived the kill: the case really ran"
        assert proc.returncode == -signal.SIGKILL and pid_provably_gone(proc.pid), "reaped, not left a zombie"
        assert ending != "stop-now" or ended.value.exit_observed is True
    finally:
        if holder.exists():
            with contextlib.suppress(ProcessLookupError, ValueError):
                os.kill(int(holder.read_text()), signal.SIGKILL)  # the one pid this test detached
        proc.stdout.close()
        proc.stderr.close()


@posix_sh
@pytest.mark.parametrize(("reader", "closes"),[(None, False), (lambda: False, False), (lambda: False, True)],
                         ids=["pooled", "in-process", "in-process-pipes-closed-early"])
def test_a_failed_read_after_the_kill_keeps_what_earlier_waits_carried(tmp_path, monkeypatch, caplog, reader, closes):
    """The read after the kill is best effort: when it raises, each stream keeps the latest value an earlier wait
    carried, also when later slices read nothing because the command closed its pipes and kept running."""
    killed, kill, communicate = [], shell_process._kill_process_group, subprocess.Popen.communicate
    monkeypatch.setattr(shell_process, "_kill_process_group", lambda proc, **kw: killed.append(proc) or kill(proc, **kw))

    def failing_after_the_kill(self, *args, **kwargs):
        if any(self is proc for proc in killed):
            raise OSError("injected read fault")
        return communicate(self, *args, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "communicate", failing_after_the_kill)
    close = "sleep 1; exec >&- 2>&-; " if closes else ""
    try:
        with caplog.at_level(logging.DEBUG, logger=shell_process.__name__), \
                pytest.raises(subprocess.TimeoutExpired) as expired:
            _run(tmp_path, f"echo before; echo trouble >&2; {close}sleep 30 & echo $! > child.pid; wait",
                 timeout=2, stop=reader)
        streams = [shell_process._stream_text(stream) for stream in (expired.value.output, expired.value.stderr)]
        assert streams == ["before\n", "trouble\n"]
        assert "No output read after the command's end" in caplog.text
        assert _gone(int((tmp_path / "child.pid").read_text())), "the kill ran before the read"
    finally:
        for proc in killed:  # the failed read left the parent's ends open
            proc.stdout.close()
            proc.stderr.close()


@posix_sh
def test_panic_still_ends_a_command_whose_wait_reads_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(shell_process, "_panic_requested", False)  # restored after the test
    started = time.monotonic()

    def panic_once_running():
        if time.monotonic() - started > 1.0 and not shell_process._panic_requested:
            shell_process.kill_all_tracked_subprocesses(request_only=True)
        return False

    done = _run(tmp_path, "sleep 30", timeout=60, stop=panic_once_running)
    assert done.returncode != 0 and time.monotonic() - started < 10


@pytest.mark.parametrize("worker_slot_held", [False, True], ids=["inline", "pooled-presence"])
def test_only_an_in_process_turn_gets_a_stop_reader_and_only_stop_now_stops(tmp_path, worker_slot_held):
    assert turn_stop_reader(SimpleNamespace()) is None
    assert turn_stop_reader(SimpleNamespace(model_wait_context=SimpleNamespace(worker_slot_held=True))) is None
    reader = turn_stop_reader(_turn(tmp_path, worker_slot_held=worker_slot_held))
    assert callable(reader) and reader() is False  # no open intent: no stop
    _intents(tmp_path, {"t1": {"stop_policy": "finalize_then_cancel", "request_id": "r1"}})
    assert reader() is False, "Wrap up is not an immediate kill"
    _intents(tmp_path, {"t1": {"stop_policy": "immediate", "request_id": "r1"}})
    assert reader() is True


def _intents(root, rows):
    (root / "state").mkdir(parents=True, exist_ok=True)
    text = rows if isinstance(rows, str) else json.dumps({"intents": rows})
    (root / "state" / "cancel_intents.json").write_text(text, encoding="utf-8")


def _turn(root, task_id="t1", *, worker_slot_held=False, **task):
    return SimpleNamespace(model_wait_context=SimpleNamespace(
        worker_slot_held=worker_slot_held, canonical_root=root, task_id=task_id, task={"_presence_turn": True, **task}))


def _errors_of_one_read(caplog, read):
    caplog.clear()
    with caplog.at_level(logging.ERROR, logger="ouroboros.cancel_intents"):
        answer = read()
    return answer, len([record for record in caplog.records if record.levelno >= logging.ERROR])


@pytest.mark.parametrize("damage", ["unreadable-projection", "this-row-malformed"])
def test_a_read_that_cannot_see_this_turns_row_is_unknown_never_no_stop(tmp_path, caplog, damage):
    """Parent 17:45: a read failure is unknown, never "no Stop", and no later poll is promised to clear it; the
    Presence wrapper still answers False. Each poll is one read, so the damage is disclosed once per poll."""
    from supervisor.owner_stop import in_process_stop_now, presence_stop_now

    _intents(tmp_path, "{not json" if damage == "unreadable-projection"
             else {"t1": "not a row", "t2": {"stop_policy": "immediate", "request_id": "r2"}})
    assert _errors_of_one_read(caplog, lambda: in_process_stop_now(_turn(tmp_path))) == (None, 1)
    assert presence_stop_now(_turn(tmp_path)) is False


def test_another_rows_damage_leaves_this_turns_own_state_readable(tmp_path, caplog):
    """A malformed row of another task hides neither this turn's immediate intent nor its absence."""
    from supervisor.owner_stop import in_process_stop_now, presence_stop_now

    _intents(tmp_path, {"t2": "not a row"})
    assert _errors_of_one_read(caplog, lambda: in_process_stop_now(_turn(tmp_path))) == (False, 1)
    assert presence_stop_now(_turn(tmp_path)) is False
    _intents(tmp_path, {"t1": {"stop_policy": "immediate", "request_id": "r1"}, "t2": "not a row"})
    assert _errors_of_one_read(caplog, lambda: in_process_stop_now(_turn(tmp_path))) == (True, 1)
    assert presence_stop_now(_turn(tmp_path)) is True


@pytest.mark.parametrize("task_id", ["", "   ", None])
def test_a_turn_without_an_identity_is_unknown_not_no_stop(tmp_path, task_id):
    """Astra 31Oct: with no task id there is no row to read, so the answer stays unknown even beside a readable projection."""
    from supervisor.owner_stop import in_process_stop_now

    _intents(tmp_path, {"t1": {"stop_policy": "immediate", "request_id": "r1"}})
    assert in_process_stop_now(_turn(tmp_path, task_id=task_id)) is None


@posix_sh
def test_an_unknown_stop_stops_nothing(tmp_path):
    """An unknown reader stops nothing: the command runs to its own end."""
    from supervisor.owner_stop import in_process_stop_now

    _intents(tmp_path, "{not json")
    done = _run(tmp_path, "sleep 1; echo done", timeout=30, stop=lambda: in_process_stop_now(_turn(tmp_path)))
    assert (done.returncode, done.stdout.strip()) == (0, "done")


@posix_sh
def test_a_local_executor_command_stops_through_its_own_tree_kill(tmp_path):
    from ouroboros import workspace_executor as executor

    ref = executor.normalize_executor_ref({"type": "local", "id": "local-test", "network": "host",
                                           "workspace_host_path": str(tmp_path), "workspace_backend_path": "/workspace"})
    started = time.monotonic()
    with pytest.raises(CommandStopped) as stopped:
        executor.execute(SimpleNamespace(drive_root=tmp_path),
                         ["sh", "-c", "echo before; sleep 30 & echo $! > child.pid; wait; echo after"], tmp_path, 60,
                         executor=ref, stop=lambda: time.monotonic() - started > 1.0)
    assert time.monotonic() - started < 5 and stopped.value.exit_observed is True
    assert "before" in stopped.value.output and "after" not in stopped.value.output
    assert _gone(int((tmp_path / "child.pid").read_text()))
    assert executor._owned_process_records(tmp_path, "foreground") == [], "an observed exit settles its record"


@pytest.mark.parametrize("confirmed", [True, False], ids=["backend-confirmed", "backend-unknown"])
def test_a_container_command_stops_through_its_owned_pidfile_never_the_container(tmp_path, monkeypatch, confirmed):
    """A controlled Docker CLI stand-in (no daemon here; the live backend is a disclosed gap): Stop now runs the
    timeout's own pidfile stop inside the container and then ends the host CLI. A stop the backend confirms is
    an observed exit and retires its record; an unconfirmed one stays unknown and keeps the record's custody."""
    from ouroboros import workspace_executor as executor

    calls = []
    real_popen, real_run = subprocess.Popen, subprocess.run

    class Cli:  # the host's `docker exec` process
        pid, returncode, args = 987654321, None, ["docker", "exec"]

        def communicate(self, timeout=None):
            if self.returncode is None:
                raise subprocess.TimeoutExpired(self.args, timeout)
            return "partial output\n", ""

        def poll(self):
            return self.returncode

        def wait(self, timeout=None):
            return self.returncode

    def popen(argv, **kwargs):
        if argv[0] != "docker":
            return real_popen(argv, **kwargs)
        calls.append(("start", argv))
        return Cli()

    def run(argv, **kwargs):
        if argv[0] != "docker":
            return real_run(argv, **kwargs)
        calls.append(("probe", argv))
        if not confirmed:
            raise OSError("backend unreachable")
        return subprocess.CompletedProcess(argv, 0, "completed", "")

    def kill_cli(proc):
        proc.returncode = -9

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(executor, "kill_process_tree", kill_cli)
    monkeypatch.setattr(executor, "_host_fingerprint", lambda _pid: {})
    monkeypatch.setattr(executor, "_panic_requested", False)
    monkeypatch.setattr(executor, "_FOREGROUND", {})
    ref = executor.normalize_executor_ref({"type": "docker_exec", "container_name": "box", "network": "host",
                                           "workspace_host_path": str(tmp_path), "workspace_backend_path": "/work"})
    with pytest.raises(CommandStopped) as stopped:
        executor._execute_docker(ref, ["long-job"], "/work", 60, drive_root=tmp_path, stop=lambda: True)
    assert stopped.value.exit_observed is confirmed and stopped.value.output == "partial output\n"
    probes = [argv for kind, argv in calls if kind == "probe"]
    assert probes and "printf completed" in probes[0][-1], "the owned pidfile's group stop ran first"
    assert all(argv[:2] == ["docker", "exec"] for argv in probes), "never docker kill/stop/rm of the container"
    assert bool(executor._owned_process_records(tmp_path, "foreground")) is not confirmed


@posix_sh
@pytest.mark.parametrize("worker_slot_held", [False, True], ids=["inline", "pooled-presence"])
def test_verify_and_record_records_a_stopped_check_as_failed_with_what_it_wrote(tmp_path, monkeypatch, worker_slot_held):
    from ouroboros.outcomes import verification_receipts_path
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    system, workspace, data = (tmp_path / name for name in ("system", "workspace", "data"))
    for path in (system, workspace, data):
        path.mkdir()
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))
    ctx = ToolContext(repo_dir=system, drive_root=data, workspace_root=workspace, workspace_mode="external",
                      task_id="verify-stop")
    ctx.model_wait_context = _turn(data, "verify-stop", worker_slot_held=worker_slot_held).model_wait_context
    registry = ToolRegistry(system, data)
    registry.set_context(ctx)
    _intents(data, {"verify-stop": {"stop_policy": "immediate", "request_id": "r1"}})
    started = time.monotonic()
    result = registry.execute_result("verify_and_record", {
        "contract_kind": "explicit_command", "cwd": str(workspace), "expected": "finished",
        "check": ["sh", "-c", "echo started; sleep 30; echo finished"]})
    assert time.monotonic() - started < 10
    assert "FAIL: check ended by Stop now; its exit was observed" in result.text
    [receipt] = [json.loads(line) for line in verification_receipts_path(data, "verify-stop").read_text().splitlines()]
    assert (receipt["status"], receipt["returncode"], receipt["matched"]) == ("fail", None, None)
    assert receipt["summary"].startswith("check ended by Stop now") and "finished" not in receipt["summary"]


@pytest.mark.parametrize(("worker_slot_held", "tool"), [
    pytest.param(False, "run_command", id='inline-run_command'),
    pytest.param(True, "run_script", id='pooled-presence-run_script'),
])
def test_a_stopped_command_is_the_calling_tools_typed_failure_with_its_masked_output(tmp_path, monkeypatch, tool, worker_slot_held):
    """Stop now's host kill is never a success: the calling tool's typed ``SHELL_ERROR`` with everything the command
    wrote, its selected secret masked, and the host kill on the process-facts channel once its exit was observed. The
    command itself records the immediate intent after its first line, so the kill always lands after that output."""
    from ouroboros import config
    from ouroboros.tools.process_facts import consume_last_process_facts
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    system, workspace, data = (tmp_path / name for name in ("system", "workspace", "data"))
    for path in (system, workspace, data / "state"):
        path.mkdir(parents=True)
    secret = "synthetic-stopped-command-secret"
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))
    monkeypatch.setattr(config, "SETTINGS_PATH", data / "settings.json")
    config.SETTINGS_PATH.write_text(json.dumps({"CUSTOM_KEY": secret}), encoding="utf-8")
    ctx = ToolContext(repo_dir=system, drive_root=data, workspace_root=workspace, workspace_mode="external",
                      task_id="command-stop")
    ctx.model_wait_context = _turn(data, "command-stop", worker_slot_held=worker_slot_held).model_wait_context
    registry = ToolRegistry(system, data)
    from ouroboros.tools import control

    assert control.load_settings is config.load_settings
    assert control.load_settings(strict=True)["CUSTOM_KEY"] == secret
    registry.set_context(ctx)
    intent = json.dumps({"intents": {"command-stop": {"stop_policy": "immediate", "request_id": "r1"}}})
    program = (f"import os, pathlib, time; print('started ' + os.environ['TOKEN'], flush=True); "
               f"pathlib.Path({str(data / 'state' / 'cancel_intents.json')!r}).write_text({intent!r}); "
               "time.sleep(30); print('finished')")
    args = {"cwd": str(workspace), "env_from_settings": {"TOKEN": "CUSTOM_KEY"}, "timeout_sec": 60}
    args.update({"script": program, "interpreter": sys.executable} if tool == "run_script"
                else {"cmd": [sys.executable, "-c", program]})
    started = time.monotonic()
    result = registry.execute_result(tool, args)
    assert time.monotonic() - started < 10, "within a poll of the Stop, not the 30 s the command asked for"
    assert (result.status, result.code) == ("error", "SHELL_ERROR"), result.text
    assert result.text.startswith(f"⚠️ SHELL_ERROR ({tool}): Stop now ended this turn while the command ran")
    assert "its exit was observed" in result.text
    assert "started ***" in result.text and "finished" not in result.text and secret not in result.text
    facts = consume_last_process_facts()
    assert facts["killed_by_host"] is True and "timed_out" not in facts and "exit_code" not in facts


def test_a_poll_that_timed_out_before_the_command_ended_keeps_nothing_alive():
    """Only the wait that reaches its deadline keeps its exception (to re-raise it whole): an earlier poll's timeout
    leaves no cycle through the wait's frame, so a command that ends well is freed at once, with no garbage collection,
    and a deadline still re-raises the wait's own exception with the requested timeout."""
    import gc
    import weakref

    class Proc:
        args = ["probe"]

        def __init__(self, polls_before_end):
            self.left = polls_before_end

        def communicate(self, timeout=None):
            if self.left:
                self.left -= 1
                raise subprocess.TimeoutExpired(self.args, timeout, output=b"partial")
            return b"partial and the rest", b""

        def poll(self):
            return 0

    proc = Proc(polls_before_end=1)
    alive = weakref.ref(proc)
    gc.disable()
    try:
        assert shell_process.communicate_or_stop(proc, 30, lambda: None, lambda: True) == (b"partial and the rest", b"")
        del proc
        assert alive() is None, "an earlier poll's timeout keeps the finished command alive"
    finally:
        gc.enable()

    with pytest.raises(subprocess.TimeoutExpired) as ended:
        shell_process.communicate_or_stop(Proc(polls_before_end=10**6), 0.05, lambda: None, lambda: True)
    assert ended.value.timeout == 0.05 and ended.value.args == (["probe"], 0.05), repr(ended.value)


def _private_review(author, drive, *, owner_deadline_at=""):  # noqa: F811
    """One writable seat's review of ``author``'s staged change, as a function that runs it (again)."""
    from ouroboros import review_checking as rc
    from ouroboros.review_execution import SessionInvocation, review_session_route, run_delegated_review_session

    source = rc.freeze_checking_source(author, data_root=drive, subject=rc.SUBJECT_INDEX)
    return lambda: run_delegated_review_session(
        prompt="review the frozen subject", root=str(author), custody_drive=drive,
        invocation=SessionInvocation(task_id="task-1", surface="multi_model_review", slot_id="t1", timeout_sec=60.0,
                                     operation_id="op-1", session_route=review_session_route(), retry_state={},
                                     access="full", checking_source=source, owner_deadline_at=owner_deadline_at))


@contextlib.contextmanager
def _panel_seat(ctx, drive):
    """This thread is a seat of a panel an ordinary pooled task runs: its waits are its operation's own."""
    from ouroboros import model_wait, review_operation

    with running(ctx, drive, "task-1") as author_wait:
        operation = review_operation.ReviewOperation(
            parent=author_wait, request=SimpleNamespace(surface="multi_model_review", retry_key="k", reconcile_only=False),
            task_id="task-1", result_root=drive)
        with review_operation.bind_review_operation(operation), model_wait.operation_wait_scope(operation.wait):
            yield


@posix_git
@pytest.mark.parametrize("ending", ["stop", "wrap_up", "window", "deadline"])
def test_a_reviewers_unfinished_private_copy_ends_with_git_and_everything_git_started(
        author, tmp_path, writable_engine, monkeypatch, slow_git, ending):  # noqa: F811
    """The seat answers as it does before any start, sends nothing, and the same review then runs in a whole copy. What
    ends the copy is heard without opening a single task document while Git writes."""
    import threading

    from ouroboros import deadline_utils, review_checking as rc, review_session_preparation as preparation, store, task_results
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.task_results import write_task_result

    drive, opened, seat = tmp_path / "drive", [], threading.get_ident()
    write_task_result(drive, "task-1", "running", root_task_id="task-1")
    home, now = rc.seat_dir(drive, "task-1", "op-1"), deadline_utils.utc_now
    review = _private_review(author, drive, owner_deadline_at=(now() + timedelta(hours=1)).isoformat())

    def counted(real):
        def read(*args, **kwargs):
            if threading.get_ident() == seat and slow_git.writing and not pid_provably_gone(slow_git.pids()[0]):
                opened.append(args)
            return real(*args, **kwargs)
        return read
    monkeypatch.setattr(task_results, "read_document", counted(task_results.read_document))
    monkeypatch.setattr(store.Txn, "body_text", counted(store.Txn.body_text))
    slow_git.mode("waiting")
    window, ctx = contextlib.nullcontext(), SimpleNamespace(task_id="task-1", drive_root=drive, task_metadata={})
    if ending == "window":
        began = time.monotonic()
        window = preparation.review_first_start_window(
            60.0, began, lambda: time.monotonic() + (120 if slow_git.writing else 0))
    elif ending == "deadline":  # the machine slept through it: no clock of the seat's own has moved
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: now() + timedelta(hours=2 if slow_git.writing else 0))
    else:
        slow_git.once_writing(lambda: ask_to_stop(drive, "task-1") if ending == "stop" else
                              wrap_up(drive, "task-1", monkeypatch))
    with _panel_seat(ctx, drive), window, pytest.raises(ReviewRouteUnavailable) as refused:
        review()
    timed = ending in ("window", "deadline")
    assert refused.value.code == ("deadline_exhausted" if timed else "stopped"), refused.value
    assert not timed or "time ran out while the reviewer's code copy was being written" in str(refused.value)
    assert _gone(*slow_git.pids()) and FakeGateway.instances[-1].start_requests == []
    assert not (home / "area.noindex").exists() and len(list(home.parent.glob(".next-*"))) == 1
    [copy] = copies_recorded(drive)
    assert (copy["outcome"], copy["cause"]) == (
        ("time_over", "execution_deadline") if timed else ("stopped", "stopped"))
    assert 0 <= copy["write_seconds"] <= copy["seconds"]  # an interrupted write is measured too
    assert opened == [], "a running task's document is no question to ask four times a second"
    assert ending != "wrap_up" or last_turn_asked(drive, "task-1")
    slow_git.mode("plain")
    monkeypatch.setattr(deadline_utils, "utc_now", now)
    forget(drive)  # the owner starts the stopped review again: a new run of the same operation
    review()
    assert len(FakeGateway.instances[-1].start_requests) == 1


def test_a_private_copy_whose_git_could_not_start_is_refused_by_its_own_name(
        author, tmp_path, writable_engine, monkeypatch):  # noqa: F811
    """A server that is ending starts no more commands: the seat has no copy, and nobody pressed Stop."""
    from ouroboros import work_domain
    from ouroboros.review_execution import ReviewRouteUnavailable

    drive, real = tmp_path / "drive", work_domain.run
    review = _private_review(author, drive)

    def ending(cmd, **options):
        if "read-tree" in cmd:
            raise shell_process.CommandAdmissionClosed("this server generation is ending")
        return real(cmd, **options)
    monkeypatch.setattr(work_domain, "run", ending)
    with pytest.raises(ReviewRouteUnavailable) as refused:
        review()
    assert refused.value.code == "review_checking_copy_unavailable" and "generation is ending" in str(refused.value)
    assert FakeGateway.instances[-1].start_requests == []
    assert [copy["outcome"] for copy in copies_recorded(drive)] == ["failed"]


def test_a_stop_that_closes_gits_start_right_after_the_last_question_is_heard(tmp_path, monkeypatch):
    from ouroboros import work_domain
    from ouroboros.review_copy_write import copy_git
    from ouroboros.tools.review_checkout import checkout_watch

    ctx = SimpleNamespace(task_id="t1", drive_root=tmp_path, task_metadata={})

    def closed(*_args, stop, **_options):
        assert stop() is False
        ask_to_stop(tmp_path, "t1")
        raise shell_process.CommandAdmissionClosed("closed before its start")
    monkeypatch.setattr(work_domain, "run", closed)
    with running(ctx, tmp_path, "t1", pooled=False), pytest.raises(shell_process.CommandStopped) as ended:
        copy_git(["git", "read-tree"], cwd=tmp_path, env={}, timeout=5, stop=checkout_watch(tmp_path, "t1", ctx))
    assert ended.value.process_not_started is True


@pytest.mark.parametrize("heard", [True, False])
def test_a_copys_git_that_a_work_folder_never_started_is_a_stop_only_when_one_was_heard(tmp_path, monkeypatch, heard):
    """Its container's gate raises the same closed admission as a local start, past the local run."""
    from ouroboros import work_domain
    from ouroboros.review_copy_write import copy_git

    def closed(*_args, **_kwargs):
        raise shell_process.CommandAdmissionClosed("closed before its start")

    monkeypatch.setattr(work_domain, "run", closed)
    with pytest.raises(shell_process.CommandStopped if heard else work_domain.WorkDomainRefused) as ended:
        copy_git(["git", "status"], cwd=tmp_path, env={}, timeout=5, stop=lambda: heard)
    assert ended.value.process_not_started is True

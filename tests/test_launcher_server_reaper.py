"""Launcher-owned reaping of same-install stray server processes.

No test in this file signals a real process: the signal and descendant-discovery
seams are always spied, and process enumeration is always faked.
"""

import inspect
import logging
import os
import re
import sys
import threading
import types

import pytest

from ouroboros import launcher_server_reaper as reaper
from ouroboros import process_containment as containment

REPO = os.path.normpath("/opt/Ouroboros/repo")
DATA = os.path.normpath("/opt/Ouroboros/data")
OURS = f"{os.path.normpath('/opt/Ouroboros/python/bin/python3')} {os.path.join(REPO, 'server.py')}"


def _install_fakes(monkeypatch, pids, commands, env_states, groups=None, proc=True):
    """Fake the three live-state readers the finder uses, on a host with (``proc``) or without a byte-exact
    environment source: the test host's own /proc decides nothing.

    ``env_states`` maps pid -> {(key, value): state}; a missing entry answers
    ABSENT, which (like UNREADABLE) is not a proof.
    """
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: proc)
    monkeypatch.setattr(
        reaper, "_candidate_commands", lambda: {pid: commands.get(pid, "") for pid in pids},
    )
    # Revalidation re-reads the live command through the platform layer.
    monkeypatch.setattr(
        "ouroboros.platform_layer.process_command",
        lambda pid: commands.get(pid, ""),
    )
    monkeypatch.setattr(
        "ouroboros.platform_layer.process_group_id",
        lambda pid: (groups or {}).get(pid, pid),
    )
    monkeypatch.setattr(
        reaper, "pid_environment_assignment_state",
        lambda pid, key, value: env_states.get(pid, {}).get(
            (key, value), containment.ENV_ASSIGNMENT_ABSENT
        ),
    )
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", False)
    # No getpid/getppid stubbing: `reaper.os` IS the interpreter-wide os module,
    # so patching it would leak into every other caller in-process. Fake pids
    # instead sit far above any OS pid range (Linux pid_max 4194304), so they
    # can never collide with the runner's real identity.


def _proof(data_dir=DATA):
    return {
        (reaper.MANAGED_MARKER_ENV, reaper.MANAGED_MARKER_VALUE): (
            containment.ENV_ASSIGNMENT_PRESENT
        ),
        (reaper.DATA_DIR_ENV, data_dir): containment.ENV_ASSIGNMENT_PRESENT,
    }


# ---------------------------------------------------------------------------
# Finder: what counts as proof
# ---------------------------------------------------------------------------

def test_both_env_assignments_are_required_before_a_pid_is_proven(monkeypatch):
    """The marker alone, or the data dir alone, is not a licence to kill: a
    direct run of this checkout that exported our data dir is still not managed."""
    _install_fakes(
        monkeypatch,
        pids=[9990101, 9990102, 9990103],
        commands={9990101: OURS, 9990102: OURS, 9990103: OURS},
        env_states={
            9990101: _proof(),
            9990102: {(reaper.DATA_DIR_ENV, DATA): containment.ENV_ASSIGNMENT_PRESENT},
            9990103: {
                (reaper.MANAGED_MARKER_ENV, reaper.MANAGED_MARKER_VALUE): (
                    containment.ENV_ASSIGNMENT_PRESENT
                )
            },
        },
    )
    proven, unproven = reaper.find_same_install_server_pids(REPO, DATA)
    assert proven == [9990101]
    assert sorted(unproven) == [9990102, 9990103]


def test_an_unreadable_environment_is_spared_not_killed(monkeypatch):
    """macOS `ps -E` omits an environment it may not read, and /proc returns
    EACCES for a nondumpable process. Unanswered is never answered-yes."""
    _install_fakes(
        monkeypatch,
        pids=[9990201],
        commands={9990201: OURS},
        env_states={
            9990201: {
                (reaper.MANAGED_MARKER_ENV, reaper.MANAGED_MARKER_VALUE): (
                    containment.ENV_ASSIGNMENT_UNREADABLE
                ),
                (reaper.DATA_DIR_ENV, DATA): containment.ENV_ASSIGNMENT_UNREADABLE,
            }
        },
    )
    proven, unproven = reaper.find_same_install_server_pids(REPO, DATA)
    assert proven == [] and unproven == [9990201]


def test_a_different_data_directory_is_not_our_generation(monkeypatch):
    _install_fakes(
        monkeypatch,
        pids=[9990301],
        commands={9990301: OURS},
        env_states={9990301: _proof(data_dir="/opt/Ouroboros/other-data")},
    )
    proven, unproven = reaper.find_same_install_server_pids(REPO, DATA)
    assert proven == [] and unproven == [9990301]


def test_sibling_installs_and_dev_clones_are_never_enumerated(monkeypatch):
    """A second packaged install and a development checkout run a DIFFERENT
    server.py path, so they are not candidates however their env reads."""
    sibling = "/Users/o/Ouroboros/python/bin/python3 /Users/o/Ouroboros/repo/server.py"
    dev = "/usr/bin/python3 /home/dev/src/ouroboros/server.py"
    _install_fakes(
        monkeypatch,
        pids=[9990401, 9990402],
        commands={9990401: sibling, 9990402: dev},
        env_states={9990401: _proof(), 9990402: _proof()},
    )
    proven, unproven = reaper.find_same_install_server_pids(REPO, DATA)
    assert proven == [] and unproven == []


def test_self_parent_caller_exclusions_and_known_groups_are_skipped(monkeypatch):
    """The launcher, its parent, an explicitly excluded pid and anything sharing
    a known process group are part of a tree we already account for."""
    me, parent = os.getpid(), os.getppid()
    _install_fakes(
        monkeypatch,
        pids=[me, parent, 9990501, 9990502, 9990503],
        commands={pid: OURS for pid in (me, parent, 9990501, 9990502, 9990503)},
        env_states={pid: _proof() for pid in (me, parent, 9990501, 9990502, 9990503)},
        # 9990502 shares the caller-excluded pid's group; 9990503 stands alone.
        groups={me: me, parent: parent, 9990501: 9990501, 9990502: 9990501, 9990503: 9990503},
    )
    proven, unproven = reaper.find_same_install_server_pids(
        REPO, DATA, exclude_pids=[9990501],
    )
    assert proven == [9990503] and unproven == []


def test_candidate_enumeration_uses_one_unbranded_full_width_ps_read(monkeypatch):
    """ps, not a pattern-scoped pgrep: candidate selection must not depend on
    the install path containing any particular word (REPO_DIR is configurable);
    -u scopes to this user, -ww defeats BSD truncation."""
    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return types.SimpleNamespace(
            stdout="  777 python3 /x/server.py\nnot-a-pid oops\n", returncode=0,
        )

    monkeypatch.setattr(reaper, "os", types.SimpleNamespace(getuid=lambda: 501))
    monkeypatch.setattr(reaper.subprocess, "run", fake_run)
    assert reaper._candidate_commands() == {777: "python3 /x/server.py"}
    assert seen["cmd"] == ["ps", "-ww", "-u", "501", "-o", "pid=,command="]


def test_a_missing_ps_is_enumeration_failure_not_a_clean_answer(monkeypatch):
    """No ps, or a ps error (nonzero rc), must be distinguishable from an empty
    result: nothing was checked."""
    def missing_run(cmd, **kwargs):
        raise FileNotFoundError("ps")

    monkeypatch.setattr(reaper.subprocess, "run", missing_run)
    assert reaper._candidate_commands() is None

    def erroring_run(cmd, **kwargs):
        return types.SimpleNamespace(stdout="", returncode=1)

    monkeypatch.setattr(reaper.subprocess, "run", erroring_run)
    assert reaper._candidate_commands() is None


@pytest.mark.parametrize("proc", [True, False])
def test_reap_names_an_enumeration_failure_instead_of_reading_clean(monkeypatch, caplog, proc):
    """With /proc or without it: a sweep that did not look says so at every call."""
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", False)
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: proc)
    monkeypatch.setattr(reaper, "_candidate_commands", lambda: None)
    with caplog.at_level(logging.WARNING, logger=reaper.log.name):
        assert reaper.reap_same_install_strays(REPO, DATA) == []
    assert any("could not enumerate" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("proc", [True, False])
def test_a_whitespace_repo_path_disables_the_sweep_with_one_named_warning(monkeypatch, caplog, proc):
    """The exact-token proof cannot represent a whitespace path; silence would
    hide that such an install is never swept."""
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", False)
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: proc)
    with caplog.at_level(logging.WARNING, logger=reaper.log.name):
        assert reaper.reap_same_install_strays("/opt/Our Oboros/repo", DATA) == []
    assert any("whitespace" in r.getMessage() for r in caplog.records)
    assert reaper.find_same_install_server_pids("/opt/Our Oboros/repo", DATA) == ([], [])


def test_process_command_requests_unlimited_width(monkeypatch):
    """BSD ps truncates without -ww, and the identity rule matches exact argv
    tokens — a packaged interpreter path is long enough to push the server.py
    argument off a truncated line."""
    from ouroboros import platform_layer

    seen = {}

    def fake_run(cmd, **kwargs):
        seen["cmd"] = cmd
        return types.SimpleNamespace(stdout="python3 /x/server.py\n", returncode=0)

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer.subprocess, "run", fake_run)
    assert platform_layer.process_command(1234).endswith("server.py")
    assert "-ww" in seen["cmd"]


def test_the_finder_never_reads_the_custody_ledger():
    """Missing ledger entries are the defect being repaired, so consulting the
    ledger would spare exactly the strays that matter."""
    source = inspect.getsource(reaper)
    source = source[source.index("def _path_forms("):]  # the finder and its reap; the close finalizer above reads it
    assert "def find_same_install_server_pids(" in source and "def reap_same_install_strays(" in source
    assert "process_ledger" not in source
    assert "process_custody" not in source


# ---------------------------------------------------------------------------
# Reap: kill mechanics
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def synthetic_tree(monkeypatch):
    # No live table or process descriptors, including on the native Linux path.
    monkeypatch.setattr(reaper._pl, "linux_process_children", lambda: {})
    monkeypatch.setattr(reaper._pl.HeldPid, "acquire", lambda target: target)
    monkeypatch.setattr(reaper._pl.HeldPid, "runs", lambda target: True)
    monkeypatch.setattr(reaper._pl, "deliver_signal", lambda *_a, **_kw: pytest.fail("unexpected native signal"))


def _spy_kill(monkeypatch):
    killed = []
    # The enforcement gate needs a byte-exact env source; the test host may
    # not have /proc, and no test reads real kernel state anyway.
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: True)
    monkeypatch.setattr(
        "ouroboros.platform_layer.collect_descendant_pids", lambda pid: [],
    )
    # The proven root and the descendants captured before it are signalled directly.
    monkeypatch.setattr(reaper, "_signal_pid", lambda pid: killed.append(pid) or True)
    # Confirmed-dead follows the signal: liveness is answered from the spy so
    # no test outcome depends on which real pids exist on this machine.
    monkeypatch.setattr(reaper, "_pid_gone", lambda pid: pid in killed)
    monkeypatch.setattr(reaper, "_SETTLE_SEC", 0)
    monkeypatch.setattr(reaper, "_CONFIRM_DEADLINE_SEC", 0)
    return killed


def test_proven_strays_are_tree_killed_and_unproven_ones_are_spared(monkeypatch, caplog):
    killed = _spy_kill(monkeypatch)
    _install_fakes(
        monkeypatch,
        pids=[9990601, 9990602],
        commands={9990601: OURS, 9990602: OURS},
        env_states={9990601: _proof()},
    )
    with caplog.at_level(logging.WARNING, logger=reaper.log.name):
        survivors = reaper.reap_same_install_strays(REPO, DATA, "startup")
    # Three bounded passes, each re-proving the pid that never dies in this fake.
    assert set(killed) == {9990601}
    assert killed.count(9990601) == reaper.REAP_PASSES
    assert survivors == [9990601]
    assert 9990602 not in killed
    assert any("9990602" in record.getMessage() for record in caplog.records)


def test_a_pid_that_dies_between_proof_and_signal_is_not_killed(monkeypatch):
    """Revalidation happens immediately before the signal; a pid whose command
    line no longer matches may have been recycled onto a stranger."""
    killed = _spy_kill(monkeypatch)
    commands = {9990701: OURS}
    _install_fakes(
        monkeypatch, pids=[9990701], commands=commands, env_states={9990701: _proof()},
    )

    real_revalidate = reaper._revalidate_and_kill

    def vanishing(pid, server_paths, data_dir_values, retained_descendant_roots=None):
        commands[pid] = ""  # exited between the scan and the signal
        return real_revalidate(pid, server_paths, data_dir_values)

    monkeypatch.setattr(reaper, "_revalidate_and_kill", vanishing)
    assert reaper.reap_same_install_strays(REPO, DATA) == []
    assert killed == []


def test_a_fork_between_passes_is_caught_by_the_rescan(monkeypatch):
    """A stray forking mid-sweep hands its child the same cmdline and the same
    inherited environment, so the child is proven on the next pass."""
    killed = []
    live = {9990801: OURS}
    monkeypatch.setattr(reaper, "_candidate_commands", lambda: dict(live))
    monkeypatch.setattr(
        "ouroboros.platform_layer.process_command", lambda pid: live.get(pid, ""),
    )
    monkeypatch.setattr("ouroboros.platform_layer.process_group_id", lambda pid: pid)
    monkeypatch.setattr(
        reaper, "pid_environment_assignment_state",
        lambda pid, key, value: (
            containment.ENV_ASSIGNMENT_PRESENT if pid in live
            else containment.ENV_ASSIGNMENT_ABSENT
        ),
    )
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", False)
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: True)
    monkeypatch.setattr(
        "ouroboros.platform_layer.collect_descendant_pids", lambda pid: [],
    )
    monkeypatch.setattr(reaper, "_pid_gone", lambda pid: pid not in live)
    monkeypatch.setattr(reaper, "_SETTLE_SEC", 0)
    monkeypatch.setattr(reaper, "_CONFIRM_DEADLINE_SEC", 0)

    def forking_signal(pid):
        killed.append(pid)
        live.pop(pid, None)
        if pid == 9990801:
            live[9990802] = OURS  # the fork inherits everything
        return True

    monkeypatch.setattr(reaper, "_signal_pid", forking_signal)
    survivors = reaper.reap_same_install_strays(REPO, DATA)
    assert killed == [9990801, 9990802]
    assert survivors == []


def test_the_sweep_is_bounded_and_reports_survivors(monkeypatch):
    """A pid that refuses to die must not become an unbounded kill loop."""
    killed = _spy_kill(monkeypatch)
    _install_fakes(
        monkeypatch, pids=[9990901], commands={9990901: OURS}, env_states={9990901: _proof()},
    )
    assert reaper.reap_same_install_strays(REPO, DATA) == [9990901]
    assert len(killed) == reaper.REAP_PASSES


def test_windows_sweeps_nothing(monkeypatch):
    """The kill-on-close Job Object already reaps orphans there."""
    killed = _spy_kill(monkeypatch)
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", True)
    assert reaper.reap_same_install_strays(REPO, DATA) == []
    assert reaper.find_same_install_server_pids(REPO, DATA) == ([], [])
    assert killed == []


# ---------------------------------------------------------------------------
# Launcher wiring
# ---------------------------------------------------------------------------

def test_the_sweep_runs_per_generation_after_record_cleanup_and_no_port_sweep(monkeypatch):
    """Behavioural: the per-generation helper runs the record cleanup, then the stray
    sweep, and hands BOTH kinds of unresolved PIDs to the caller; no port is swept."""
    import launcher

    calls: list = []
    monkeypatch.setattr(
        launcher, "_cleanup_recorded_server_process", lambda reason: calls.append(("record", reason)) or [17]
    )
    monkeypatch.setattr(
        launcher, "_reap_same_install_strays",
        lambda reason: calls.append(("sweep", reason)) or [4242, 17],
    )

    unresolved = launcher._pre_generation_cleanup()

    assert calls == [("record", "startup"), ("sweep", "startup")]
    assert unresolved == [17, 4242]
    # The lifecycle loop consumes exactly this helper before any start.
    loop_src = inspect.getsource(launcher.agent_lifecycle_loop)
    assert loop_src.index("_pre_generation_cleanup()") < loop_src.index("proc = start_agent(port)")


def test_a_proven_survivor_skips_start_agent_for_that_generation(monkeypatch):
    """Behavioural: with an unresolved predecessor reported, the generation must not start —
    the loop logs, waits, and comes back around instead of calling start_agent."""
    import threading

    import launcher

    started: list = []
    shutdown = threading.Event()

    def fake_cleanup():
        # First generation reports a survivor; ending the loop here keeps the
        # test to exactly one iteration.
        shutdown.set()
        return [4242]

    monkeypatch.setattr(launcher, "_shutdown_event", shutdown)
    monkeypatch.setattr(launcher, "_pre_generation_cleanup", fake_cleanup)
    monkeypatch.setattr(launcher, "start_agent", lambda port: started.append(port))
    monkeypatch.setattr(launcher.time, "sleep", lambda seconds: None)

    launcher.agent_lifecycle_loop(1)

    assert started == [], "an unresolved predecessor must suppress start_agent"


def test_main_leaves_predecessor_cleanup_to_the_lifecycle_loop():
    """main() runs no preflight copy of its own: each generation's loop resolves its predecessor.

    main() may still stop the generation its own startup recorded when that startup is quit,
    aborted or fails; those calls name their teardown reason, never the preflight's "startup"."""
    import launcher

    src = inspect.getsource(launcher.main)
    assert "_pre_generation_cleanup(" not in src and "_reap_same_install_strays(" not in src
    reasons = set(re.findall(r"_cleanup_recorded_server_process\(([^)]*)\)", src))
    assert reasons <= {'"startup_quit"', '"startup_abort"', '"startup_failure"'}, reasons


# ---------------------------------------------------------------------------
# Env-assignment primitive
# ---------------------------------------------------------------------------

@pytest.mark.skipif(sys.platform == "win32", reason="POSIX /proc and ps -E semantics")
def test_env_assignment_state_answers_for_our_own_pid():
    """Smoke test against live kernel state: an assignment this process cannot be
    carrying must never come back PRESENT, on either the /proc or the `ps -E` path."""
    state = containment.pid_environment_assignment_state(
        os.getpid(), "OUROBOROS_REAPER_PROBE_UNSET", "unit-test-placeholder",
    )
    assert state in (
        containment.ENV_ASSIGNMENT_ABSENT, containment.ENV_ASSIGNMENT_UNREADABLE,
    )


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX /proc and ps -E semantics")
def test_env_assignment_state_never_answers_present_for_an_impossible_pid():
    assert containment.pid_environment_assignment_state(
        -1, "OUROBOROS_REAPER_PROBE_UNSET", "unit-test-placeholder",
    ) != containment.ENV_ASSIGNMENT_PRESENT


def test_env_assignment_state_is_unreadable_on_windows(monkeypatch):
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", True)
    assert containment.pid_environment_assignment_state(
        os.getpid(), "PATH", os.environ.get("PATH", ""),
    ) == containment.ENV_ASSIGNMENT_UNREADABLE


def test_a_command_merely_mentioning_the_server_path_is_not_a_candidate(monkeypatch):
    """Substring hits are not identity: an editor or log tool naming the path, or
    a longer filename sharing the prefix, is neither killable nor spared-listed —
    only the launcher's `<python> <repo>/server.py` spawn shape is this
    install's server."""
    _install_fakes(
        monkeypatch,
        pids=[9990621, 9990622, 9990623],
        commands={
            9990621: f"vim {REPO}/server.py",
            9990622: f"/opt/Ouroboros/python/bin/python3 {REPO}/server.py.bak",
            9990623: f"tail -f {REPO}/server.py.log",
        },
        env_states={pid: _proof() for pid in (9990621, 9990622, 9990623)},
    )
    assert reaper.find_same_install_server_pids(REPO, DATA) == ([], [])


def test_a_sweep_aborted_mid_work_reports_survivors_not_clean(monkeypatch, caplog):
    """An exception after a pid was proven must not read as swept-clean: the
    caller would start the exact colliding generation the sweep exists to
    prevent."""
    killed = _spy_kill(monkeypatch)
    _install_fakes(
        monkeypatch, pids=[9990631], commands={9990631: OURS}, env_states={9990631: _proof()},
    )

    def exploding(pid, server_paths, data_dir_values, retained_descendant_roots=None):
        raise RuntimeError("mid-sweep failure")

    monkeypatch.setattr(reaper, "_revalidate_and_kill", exploding)
    with caplog.at_level(logging.WARNING, logger=reaper.log.name):
        assert reaper.reap_same_install_strays(REPO, DATA) == [9990631]
    assert killed == []
    assert any("aborted mid-work" in r.getMessage() for r in caplog.records)


def test_a_signalled_pid_still_alive_is_a_survivor_not_a_kill(monkeypatch, caplog):
    """The platform signal primitive swallows per-pid errors, so only a
    liveness read can say what the signal achieved; a pid logged as reaped
    while it survived would contradict the survivor report from the same generation."""
    signalled = []
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: True)
    monkeypatch.setattr(
        "ouroboros.platform_layer.collect_descendant_pids", lambda pid: [],
    )
    monkeypatch.setattr(reaper, "_signal_pid", lambda pid: signalled.append(pid) or True)
    monkeypatch.setattr(reaper, "_pid_gone", lambda pid: False)
    monkeypatch.setattr(reaper, "_SETTLE_SEC", 0)
    monkeypatch.setattr(reaper, "_CONFIRM_DEADLINE_SEC", 0)
    _install_fakes(
        monkeypatch, pids=[9990641], commands={9990641: OURS}, env_states={9990641: _proof()},
    )
    with caplog.at_level(logging.INFO, logger=reaper.log.name):
        assert reaper.reap_same_install_strays(REPO, DATA) == [9990641]
    assert signalled and all(pid == 9990641 for pid in signalled)
    assert not any("Reaped" in r.getMessage() for r in caplog.records)


def _without_proc(monkeypatch, commands):
    """A /proc-less POSIX host (macOS). ps -E mixes argv into the environment column, so a KEY=value argv token
    reads as an assignment: no environment is read at all, and every road to a signal is a failure here."""
    signalled, listings = [], []
    _install_fakes(monkeypatch, pids=list(commands), commands=commands, env_states={}, proc=False)
    listed = reaper._candidate_commands
    monkeypatch.setattr(reaper, "_candidate_commands", lambda: listings.append("ps") or listed())
    monkeypatch.setattr(reaper, "pid_environment_assignment_state",
                        lambda *a: pytest.fail("a ps environment read is no proof: none is made"))
    monkeypatch.setattr(reaper, "_revalidate_and_kill", lambda *a, **kw: pytest.fail("no kill path without /proc"))
    monkeypatch.setattr(reaper, "_signal_pid", signalled.append)
    return signalled, listings


def _two_sweeps(caplog):
    """Two sweeps against one root, as two launchers (or generations) run them: the second says what the first did."""
    said = []
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.DEBUG, logger=reaper.log.name):
            assert reaper.reap_same_install_strays(REPO, DATA, "startup") == []
        said.append([record.getMessage() for record in caplog.records])
    assert said[0] == said[1], "no state: every sweep answers alike"
    return said[0]


def test_without_proc_a_clean_host_says_nothing_and_signals_nothing(monkeypatch, caplog):
    """The Mac line: written at every start before, even with nothing to report; now only a candidate is news."""
    signalled, listings = _without_proc(monkeypatch, {
        9991001: f"/usr/bin/python3 {os.path.normpath('/elsewhere/repo/server.py')}", 9991002: f"vim {REPO}/server.py"})
    assert _two_sweeps(caplog) == []
    assert signalled == [] and listings == ["ps", "ps"], "one listing per sweep"


def test_without_proc_a_same_install_candidate_is_named_and_never_signalled(monkeypatch, caplog):
    signalled, listings = _without_proc(monkeypatch, {9991101: OURS})
    said = _two_sweeps(caplog)
    assert len(said) == 1 and "9991101" in said[0] and "no byte-exact environment source (/proc)" in said[0]
    assert signalled == [] and listings == ["ps", "ps"], "nothing proven: no second pass lists again"


@pytest.mark.parametrize("case", ["launch", "already reaped", "unheld", "recorded", "root reused", "table unreadable"])
def test_linux_server_stop_uses_only_the_launch_and_held_descendants(monkeypatch, case):
    """A PID that changed parents between enumeration and hold is never asked. Refusing a hold
    spares its whole branch. The captured stop does not poll a Popen that may be in wait()."""
    from ouroboros import launcher_bootstrap

    pl = reaper._pl
    server, child, stranger, missing, below = range(9991111, 9991116)
    opened, sent, released = [], [], []
    monkeypatch.setattr(pl, "IS_LINUX", True)
    monkeypatch.setattr(pl, "IS_WINDOWS", False)
    monkeypatch.setattr(launcher_bootstrap, "stop_bootstrap_commands", lambda: [])
    monkeypatch.setattr(pl, "linux_process_children", lambda: None if case == "table unreadable" else {
        server: [child, stranger, missing], missing: [below]})
    monkeypatch.setattr(pl, "linux_process_stat", lambda pid: (1, [b"S", 1 if pid == stranger else server]))

    def acquire(target):
        opened.append(int(target))
        target.held = None if target == missing else int(target)
        return target

    def request(target, *, graceful):
        if target != server or case == "recorded":
            assert isinstance(target, pl.HeldPid) and target.held == target
        sent.append(int(target))
        return pl.SIGNAL_SENT

    monkeypatch.setattr(pl.HeldPid, "acquire", acquire)
    monkeypatch.setattr(pl.HeldPid, "runs", lambda target: target.held is not None and
                        not (target == server and case == "root reused"))
    monkeypatch.setattr(pl.HeldPid, "__exit__", lambda target, *_: released.append(int(target)))
    monkeypatch.setattr(pl, "deliver_signal", request)
    notes = []
    if case in {"recorded", "root reused"}:
        assert reaper.stop_recorded_linux_server(server, set(), lambda: server in opened) is (case == "recorded")
    else:
        raw = types.SimpleNamespace(pid=server, stdin=None, stdout=None, returncode=0 if case == "already reaped" else None)
        proc = raw if case == "unheld" else pl.LinuxChild(raw)
        reaper.request_captured_stops(lambda: (proc, None), notes)
        assert any("unconfirmed" in line for line, _ in notes)
    assert sent == ([] if case in {"root reused", "already reaped", "unheld"} else
                    [server] if case == "table unreadable" else [server, child])
    assert below not in opened
    assert sorted(released) == sorted(opened)


@pytest.mark.parametrize("exited", [False, True])
def test_linux_panic_during_a_poll_without_pidfds_or_wnowait(monkeypatch, exited):
    """Panic in the gap between waitpid and returncode neither waits nor signals a recycled number."""
    import launcher

    pl = reaper._pl
    raw = types.SimpleNamespace(pid=9991151, returncode=None, stdin=None, stdout=None, args=["server"])
    sent, notes = [], []
    for module in (launcher, pl):
        monkeypatch.setattr(module, "IS_LINUX", True)
        monkeypatch.setattr(module, "IS_WINDOWS", False)
    monkeypatch.delattr(os, "WNOWAIT", raising=False)
    monkeypatch.setattr(launcher.subprocess, "Popen", lambda *a, **kw: raw)
    monkeypatch.setattr(pl, "deliver_signal", lambda pid, **kw: sent.append((pid, kw["graceful"])) or pl.SIGNAL_SENT)
    proc = launcher._hidden_popen(raw.args)

    def poll():
        assert not proc.owns_pid()
        reaper.stop_linux_server(proc, set(), notes)
        assert not sent
        if exited:
            raw.returncode = 42

    raw.poll = poll
    assert proc.poll() == (42 if exited else None)
    assert sent == ([] if exited else [(raw.pid, False)])
    assert notes and "unconfirmed" in notes[0][0]
    raw.poll = lambda: setattr(raw, "returncode", 42)
    assert proc.wait() == 42
    proc.terminate()
    reaper.stop_linux_server(proc, set(), notes)
    assert sent == ([] if exited else [(raw.pid, False)])


def test_descendants_are_captured_before_the_root_signal(monkeypatch):
    """SIGKILLing the root reparents its children to init, after which no
    parent-walk can find them: capture must precede the signal, and the
    captured children must be signalled too."""
    order = []
    monkeypatch.setattr(reaper._pl, "IS_LINUX", False)  # Linux parent and descriptor proof is exercised above
    monkeypatch.setattr(
        "ouroboros.platform_layer.collect_descendant_pids",
        lambda pid: order.append(("enum", pid)) or [9990902],
    )
    monkeypatch.setattr(reaper, "_signal_pid", lambda pid: order.append(("kill", pid)))
    monkeypatch.setattr(reaper, "_pid_gone", lambda pid: True)
    monkeypatch.setattr(reaper, "_SETTLE_SEC", 0)
    monkeypatch.setattr(reaper, "_CONFIRM_DEADLINE_SEC", 0)
    monkeypatch.setattr(reaper, "_env_proof_available", lambda: True)  # a /proc host, whatever this one is
    monkeypatch.setattr(
        "ouroboros.platform_layer.process_command", lambda pid: OURS,
    )
    monkeypatch.setattr(
        reaper, "pid_environment_assignment_state",
        lambda pid, key, value: containment.ENV_ASSIGNMENT_PRESENT,
    )

    server_paths = reaper.install_server_path_forms(REPO)
    data_dir_values = reaper._path_forms(DATA)
    assert reaper._revalidate_and_kill(9990901, server_paths, data_dir_values) is True
    assert order == [("enum", 9990901), ("kill", 9990901), ("kill", 9990902)]


def test_descendant_discovery_uses_the_shared_platform_seam():
    """The reaper owns identity policy, while generic tree discovery stays in
    platform_layer so its OS behavior cannot drift into a second copy."""
    source = inspect.getsource(reaper)
    assert "_pl.collect_descendant_pids(pid," in source
    assert "def _descendants(" not in source


def _saved_panic_watch(monkeypatch, tmp_path, *, at_start, server=None, lifecycle=None, begun=True, before=lambda _flag: None):
    """``watch_saved_panic`` over a real data folder: ``(what it did, its events)``; the stop and the exit are recorders."""
    from ouroboros import config, launcher_bootstrap, platform_layer, server_control

    done, written, shutdown, exiting = [], [], threading.Event(), reaper.PanicExit()

    def stop(_mind, *, data_dir, panic_exit_code, log):
        done.append((data_dir, panic_exit_code, shutdown.is_set()))
        assert server_control._panic_input_saved(data_dir)  # as the real one does before its exit

    flag = tmp_path / "state" / "panic_stop.flag"
    flag.parent.mkdir(exist_ok=True)
    before(flag)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(reaper, "SAVED_PANIC_GRACE_SEC", 0.05)
    monkeypatch.setenv("OUROBOROS_PANIC_AT_START", at_start(flag))
    monkeypatch.setattr(platform_layer, "kill_process_tree", lambda proc: done.append(("server", proc.pid)))
    monkeypatch.setattr(reaper, "stop_linux_server", lambda proc, *args: done.append(("server", proc.pid))
                        if proc.poll() is None else None)
    monkeypatch.setattr(platform_layer, "request_process_tree_kill", lambda proc, **_kw: done.append(("server", proc.pid)))
    monkeypatch.setattr(launcher_bootstrap, "stop_bootstrap_commands", lambda **_kw: done.append("bootstrap") or [])
    monkeypatch.setattr(server_control, "_PANIC_INPUTS", {})
    monkeypatch.setattr(server_control, "_write_panic_flag", written.append)
    monkeypatch.setattr(server_control, "execute_panic_stop", stop)
    starting = lifecycle and threading.Thread(target=lifecycle, args=(shutdown, done), daemon=True)
    if starting and begun:
        starting.start()
    watch = reaper.watch_saved_panic(shutdown, lambda: (server, None), exiting, lambda: starting)
    return types.SimpleNamespace(done=done, written=written, shutdown=shutdown, exiting=exiting, flag=flag, watch=watch,
                           starting=starting)


def _place_panic(flag):
    """As ``core-control panic`` and ``installation_stop.write_panic_input`` do: a new file takes the name."""
    placing = flag.with_name(".placing")
    placing.write_bytes(b"panic")
    os.replace(placing, flag)


def _as_start_saw_it(flag):
    entry = os.stat(flag)
    return f"{entry.st_ino} {int(entry.st_mtime)}"


@pytest.mark.parametrize("state", ["core hangs", "app is built", "build never ends", "build not begun", "nothing yet"])
def test_a_stop_saved_beside_a_launcher_without_a_tray_is_carried_out_there(monkeypatch, tmp_path, state):
    """Android's Stop while the core starts, or hangs: nothing answers it, and its file alone reaches the launcher. The
    build of the phone's app before the core sees the latch by itself, so its tree is ended first, in a bounded time."""
    let_go = threading.Event()

    def build(shutdown, done):
        shutdown.wait(20)
        let_go.wait(20 if state == "build never ends" else 0.8)
        done.append("app build")

    if state == "build never ends":
        monkeypatch.setattr(reaper, "BUILD_STOP_WAIT_SEC", 0.05)
    phone = _saved_panic_watch(monkeypatch, tmp_path, at_start=lambda _flag: "none", begun=state != "build not begun",
                               lifecycle=build if "buil" in state else None,
                               server=types.SimpleNamespace(pid=71, poll=lambda: None) if state == "core hangs" else None)
    _place_panic(phone.flag)
    phone.watch.join(10)
    let_go.set()
    if phone.starting and phone.starting.ident:
        phone.starting.join(10)
    built = {"app is built": ["app build", (tmp_path, 0, True)], "build never ends": [(tmp_path, 0, True), "app build"]}
    assert phone.done == [*([("server", 71)] if state == "core hangs" else []), "bootstrap",
                          *built.get(state, [(tmp_path, 0, True)])]
    assert phone.exiting.is_set(), "every other end of this launcher yields to it"
    assert phone.written == [], "a Start pressed meanwhile knows this very file; another one would stop it"


@pytest.mark.parametrize("told", [True, False], ids=["start-says", "launcher-looks"])
def test_the_stop_a_start_answers_ends_nothing_and_a_later_one_does(monkeypatch, tmp_path, told):
    """Start after a Stop: its file still stands, boot then empties it in place. A press after Start is another file,
    also when it gets the first one's inode number back."""
    phone = _saved_panic_watch(monkeypatch, tmp_path, before=_place_panic, at_start=_as_start_saw_it if told else lambda _f: "")
    assert not phone.watch.join(1.3) and phone.watch.is_alive() and phone.done == []
    phone.flag.write_bytes(b"")  # received
    assert not phone.watch.join(1.3) and phone.watch.is_alive() and phone.done == []
    phone.flag.write_bytes(b"panic")  # a new file with the same inode number
    os.utime(phone.flag, (1, 1))
    phone.watch.join(10)
    assert phone.done == ["bootstrap", (tmp_path, 0, True)]


@pytest.mark.parametrize("received", [False, True])
def test_a_stop_pressed_between_start_and_the_launchers_first_look_counts(monkeypatch, tmp_path, received):
    """Also when the core that was starting took it for the one its Start answers and emptied it: then it is saved again."""
    seen = []

    def pressed_twice(flag):
        _place_panic(flag)
        os.utime(flag, (1, 1))
        seen.append(_as_start_saw_it(flag))
        _place_panic(flag)  # seconds later, this process still loading
        if received:
            flag.write_bytes(b"")

    phone = _saved_panic_watch(monkeypatch, tmp_path, before=pressed_twice, at_start=lambda _flag: seen[0])
    phone.watch.join(10)
    assert phone.done == ["bootstrap", (tmp_path, 0, True)]
    assert phone.written == ([tmp_path] if received else [])


@pytest.mark.parametrize("end", ["panic", "quit"])
def test_a_launcher_that_is_already_ending_is_not_stopped_twice(monkeypatch, tmp_path, end):
    """The server took the same press and ended: its launcher's own Panic exit is the one. A Quit ends the watch."""
    phone = _saved_panic_watch(monkeypatch, tmp_path, at_start=lambda _flag: "none",
                               server=types.SimpleNamespace(pid=71, poll=lambda: None))
    if end == "panic":
        monkeypatch.setattr(reaper, "SAVED_PANIC_GRACE_SEC", 30)
        assert phone.exiting.claim()  # the lifecycle thread's
        _place_panic(phone.flag)
    phone.shutdown.set()
    phone.watch.join(10)
    assert not phone.watch.is_alive() and phone.done == []

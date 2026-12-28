"""Launcher process cleanup: startup stray discovery and final recorded-owner teardown.

``kill_runtime_orphans`` is the close/Panic finalizer for recorded server and
companions; ``QuitEngineStop`` then ends the owned engine on an explicit Quit only;
``PanicExit`` names the one thread that runs a Panic exit; ``yield_to_panic_exit`` keeps every other end of the
launcher from running beside it; ``watch_saved_panic`` carries out a Panic that reaches a launcher without a window as
a saved file;
``end_process`` is the terminal exit, decided with the launcher's own Panic acceptance.
The discovery sweep described below runs only at startup.

A launcher that holds the single-instance pid lock is, by that lock, the only actor entitled to run
a managed server against this data directory — so any OTHER process running THIS install's
`server.py` under THIS launcher's stamped environment is a leftover generation, not a peer. This
module finds those processes from live kernel state and kills them; `launcher.py` owns only the
thin wrapper and the call sites.

A pid is PROVEN only on three live facts, all read fresh: the exact `<REPO_DIR>/server.py` path in
its command line, `OUROBOROS_DATA_DIR=<our data dir>` in its environment, and
`OUROBOROS_MANAGED_BY_LAUNCHER=1` in its environment. `start_agent` stamps both assignments, so
every launcher-started generation carries them, while a direct or dev run of the same checkout does
not and is spared with a warning. An environment that cannot be READ is never a licence to kill.

Server selection deliberately does not require custody: missing server entries are the defect this
sweep repairs. The caller supplies shared-daemon roots only to spare their descendant branches.
Enforcement requires a byte-exact environment source, so kills happen only on /proc hosts (the
field-incident platform). Elsewhere (macOS, a /proc-less POSIX host) the sweep still lists this user's
processes once and names every same-install candidate as spared, since the ps -E fallback mixes argv
into the environment column, which must never authorize a kill; it says nothing when there is none.
Windows does not sweep: its orphans already die with the launcher's kill-on-close Job Object.

CONTRACT (disclosed residual): the lock-implies-orphan inference assumes PID_FILE and DATA_DIR
derive from one APP_ROOT, which every packaged install satisfies. An owner who deliberately
decouples them via environment overrides — two launchers holding DIFFERENT lock files over the
SAME data directory — is outside this contract: such a topology already corrupts the shared
state files that the single-instance lock exists to protect, with or without this sweep.
"""

from __future__ import annotations

import logging
import os
import pathlib
import re
import subprocess
import threading
import time
from typing import Iterable, List, Optional, Set, Tuple

# Module-object access (not from-imports): tests monkeypatch these names on platform_layer.
from ouroboros import platform_layer as _pl
from ouroboros.process_containment import (
    ENV_ASSIGNMENT_PRESENT,
    pid_environment_assignment_state,
)

log = logging.getLogger(__name__)

# Both stamped by `launcher.start_agent`; both required before anything is signalled.
MANAGED_MARKER_ENV = "OUROBOROS_MANAGED_BY_LAUNCHER"
MANAGED_MARKER_VALUE = "1"
DATA_DIR_ENV = "OUROBOROS_DATA_DIR"

# A stray can fork between the scan and the signal and the child inherits both the cmdline and the
# environment, so one pass proves nothing. Bounded so a pid that refuses to die cannot turn this
# into an unbounded kill loop — the caller is told about survivors instead.
REAP_PASSES = 3
_SETTLE_SEC = 0.05
# How long a signalled pid gets to actually die before it is counted a survivor.
_CONFIRM_DEADLINE_SEC = 1.0
PANIC_EXIT_WAIT_SEC = 30.0  # another exit's longest wait for the Panic exit that owns the process
SAVED_PANIC_GRACE_SEC = 5.0  # a server that took the Panic itself has ended by then (``watch_saved_panic``)
BUILD_STOP_WAIT_SEC = 3.5  # the phone app's build, told by the same latch, has ended by then (as above)


def end_process(code: int, local=None) -> None:
    """The launcher's terminal exit, one decision with its own Panic's acceptance (``local``: the desktop
    ``Background``, whose ``request_panic`` accepts under ``_terminal``; None headless, where nothing accepts one).
    A press accepted before it owns the exit: its coordinator requests its stops, then ends the process within its own
    bounds (``execute_panic_stop``), so this thread waits for that exit and never cuts it. A press after it waits on
    the lock until the exit: never accepted. The lock is held for that look and the exit only (#5015)."""
    if local is not None:
        with local._terminal:
            if not local.panic.is_set():
                os._exit(code)
        while True:
            time.sleep(PANIC_EXIT_WAIT_SEC)
    os._exit(code)


def yield_to_panic_exit(exiting: threading.Event, local=None) -> None:
    """What every other end of the launcher asks before its teardown, and again after a stop that waited: once the
    lifecycle's Panic exit owns the process (``launcher._panic_exit``), this thread only waits for its exit.
    No cleanup runs beside it, and no return ends its daemon thread early. An exit that never gets there (a disk that
    hangs) is ended here after ``PANIC_EXIT_WAIT_SEC``, by the same decision (``end_process``, ``local`` as there): a
    Panic this launcher accepted meanwhile is never cut before its own exit (#5015)."""
    if exiting.is_set():
        time.sleep(PANIC_EXIT_WAIT_SEC)
        end_process(0, local)


class PanicExit(threading.Event):
    """Which one thread runs the launcher's Panic exit (``launcher._panic_exit``); set, every other end yields to it
    (``yield_to_panic_exit``). ``claim`` is the only way in: the first caller owns it, any other waits for its exit.
    A stop that reaps an exit 99 leaves that exit to the lifecycle thread, which may still be alive and already out of
    its loop. So the stop (``owe``) and that thread's last step (``around``) both decide under this one lock, and
    whichever comes second takes the exit: never both, never neither. Of two stops with that thread gone, ``claim``
    picks one (#5015)."""

    def __init__(self) -> None:
        super().__init__()
        self._turn = threading.Lock()
        self._owner: Optional[int] = None
        self._owed = self._left = False

    def claim(self) -> bool:
        self.set()
        with self._turn:
            self._owner = self._owner or threading.get_ident()
            return self._owner == threading.get_ident()

    def owe(self) -> bool:
        """A stop reaped an exit 99: True once the lifecycle thread has left, so the stop's caller takes the exit."""
        with self._turn:
            self._owed = True
            return self._left

    def around(self, loop, take):
        """The lifecycle thread's target: ``loop``, then its last step, ``take(True)`` for an exit a stop left it."""
        def run(*args) -> None:
            try:
                loop(*args)
            finally:
                with self._turn:
                    self._left, owed = True, self._owed and self._owner is None
                if owed:
                    take(True)
        return run


def _linux_tree(root, spared, request_root, notes):
    """Hold descendants before root exit breaks the chain. Check each link under its own pidfd and
    check the root last. A missing table or descriptor never withholds the root request."""
    if spared and root in spared:
        notes.append((f"Linux server {int(root)} is excluded, stop unconfirmed", None))
        return False
    targets, unknown, ready = {}, [], []
    try:
        try:
            children = _pl.linux_process_children() if spared is not None else None
            if children is None:
                unknown.append("process table or daemon roots unavailable")
            pending = [root]
            while pending:
                parent = pending.pop()
                for pid in (children or {}).get(parent, ()):
                    if pid in spared or pid in targets or pid in (1, os.getpid(), root):
                        continue
                    target = targets[pid] = _pl.HeldPid(pid).acquire()
                    try:
                        if (target.runs() and int(_pl.linux_process_stat(pid)[1][1]) == parent
                                and (parent == root or parent.runs())):
                            ready.append(target)
                            pending.append(target)
                            continue
                    except (OSError, ValueError, IndexError):
                        pass
                    unknown.append(pid)
        except Exception as exc:
            unknown.append(type(exc).__name__)
        asked = request_root()  # proof through the last parent read, before the root can be reaped
        if asked is None:
            notes.append((f"Linux server {int(root)} and descendants unconfirmed", None))
            return False
        if not asked:
            unknown.append(int(root))
        for target in ready:
            if not _signal_pid(target):
                unknown.append(int(target))
        if unknown:
            notes.append((f"Linux server tree stop unconfirmed for {unknown}", None))
        return True
    finally:
        for target in targets.values():
            target.__exit__()


def stop_linux_server(proc, spared, notes=None):
    """Only the owner that coordinates signals with reap can vouch for the launcher's child."""
    report = [] if notes is None else notes
    if isinstance(proc, _pl.LinuxChild) and proc.returncode is None:
        _linux_tree(proc.pid, spared, proc.request, report)
    else:
        report.append((f"Linux server {proc.pid} no longer held, tree stop unconfirmed", None))
    if notes is None:
        for line, _ in report:
            log.warning(line)


def stop_recorded_linux_server(pid, spared, proven):
    notes = []
    with _pl.HeldPid(pid) as target:
        def request_root():
            return _signal_pid(target) if proven() and target.runs() else None

        asked = _linux_tree(pid, spared, request_root, notes)
    for line, _ in notes:
        log.warning(line)
    return asked


def request_captured_stops(child, notes: list) -> None:
    """Panic's stop requests for what this launcher itself started: its server's tree, then its bootstrap commands. Each
    is asked whatever became of the other; ``notes`` takes the lines to log later."""
    try:
        proc, job = child()
        if proc is not None and _pl.IS_LINUX and not _pl.IS_WINDOWS:
            stop_linux_server(proc, set(), notes)
        elif proc is not None and proc.poll() is None:
            if _pl.IS_WINDOWS:
                stopped = _pl.request_process_tree_kill(proc, job_handle=job)
                notes.append((f"Panic captured server stop: {stopped}", None))
            else:
                # Capture descendants before server exit orphans workers' separate-session children.
                _pl.kill_process_tree(proc)
    except Exception as exc:
        notes.append(("Captured server stop request failed; installation Panic continues.", exc))
    finally:  # the bootstrap requests too, before the coordinator: a frozen POSIX child has no guardian (#5015)
        try:
            from ouroboros.launcher_bootstrap import stop_bootstrap_commands

            notes.append((f"Bootstrap stop requests: {stop_bootstrap_commands()}", None))
        except Exception as exc:
            notes.append(("Bootstrap stop request failed; installation Panic continues.", exc))


def _panic_placed(path) -> tuple:
    """The file at Panic's name: its inode, the whole second it was written and whether it holds anything; () for none."""
    try:
        entry = os.lstat(path)
    except OSError:
        return ()
    return entry.st_ino, int(entry.st_mtime), entry.st_size > 0


def watch_saved_panic(shutdown, child, exiting, lifecycle) -> threading.Thread:
    """Android's launcher has no window or tray to press Panic in: it carries out one that reaches it as its saved input.
    Stop saves that (``android/bootstrap/core-control``) before it asks the core, which may still be starting, or hang.

    Every such input is a new file at the one name; boot only empties the one it received, in place. So a file other
    than the one that stood when Start was pressed (``OUROBOROS_PANIC_AT_START``) is a Panic pressed since, received or
    not. A server that took it itself ends within the grace, and this launcher by it; else the stop here is a tray
    Panic's, with this launcher's own exit code. ``child``: its server's Popen and Job; ``exiting``: which thread owns
    the Panic exit; ``lifecycle``: the thread that starts its servers, None before the first."""
    from ouroboros.config import DATA_DIR
    from ouroboros.installation_stop import panic_input_path
    from ouroboros.server_control import _bounded, execute_panic_stop, panic_input_stands

    path = panic_input_path(DATA_DIR)
    pressed = os.environ.get("OUROBOROS_PANIC_AT_START", "")  # empty: nobody could tell, so this looks itself
    named = re.fullmatch(r"(\d+) (\d+)", pressed)
    stood = () if pressed == "none" else (int(named[1]), int(named[2]), True) if named else _panic_placed(path)

    def pressed_since() -> bool:
        now = _panic_placed(path)
        return bool(now) and (not stood or now[0] != stood[0] or now[2] and now[1] != stood[1])

    def serving() -> bool:
        server = child()[0]
        return server is not None and server.poll() is None

    def run() -> None:
        while not pressed_since():
            if shutdown.wait(1.0):
                return
        if served := serving():
            shutdown.wait(SAVED_PANIC_GRACE_SEC)
        if not exiting.claim():
            return
        shutdown.set()
        notes = [("Saved Panic: this launcher stops the installation.", None)]
        request_captured_stops(child, notes)
        if not served and (starting := lifecycle()) and starting.is_alive():
            starting.join(BUILD_STOP_WAIT_SEC)  # it may build the phone's app: at that latch it ends the build, then itself
        if (standing := _panic_placed(path)) and standing[2]:  # saved again, it would stop a Start pressed meanwhile
            panic_input_stands(DATA_DIR)
        _bounded(lambda: [log.error(line, exc_info=exc) for line, exc in notes], 0.5)
        execute_panic_stop(None, data_dir=DATA_DIR, panic_exit_code=0, log=log)

    watch = threading.Thread(target=run, name="ouroboros-saved-panic", daemon=True)
    watch.start()
    return watch


def kill_runtime_orphans(data_dir, cleanup_recorded_server, *, reason: str, log, bounded: bool = False) -> None:
    """Final cleanup shared by every close and Panic, separate from the startup stray sweep.

    Journal the trigger here: stop_agent usually consumed the server row already.
    It ends what is proven this installation's own: the recorded server, the companions whose ledger row
    proves them by birth, this process's own children. A listener on a port, or a number from a file, is
    nobody's proof. Boot-time Quit never calls this cleanup. ``bounded``: the limited close (the stopped or
    recovery window's, or one over an unreadable Panic input) reads the ledger within its cap (#5015).
    """
    log.info("Tearing down runtime orphans (%s)", reason)
    try:  # an unreadable record raises exactly when reads under state/ fail: the rest of the cleanup still runs (#5015)
        cleanup_recorded_server(reason, bounded)
    except Exception:
        log.error("Recorded server cleanup failed (%s); companions and children are still stopped", reason,
                  exc_info=True)
    try:
        from ouroboros.process_custody import stop_recorded_companions

        stop_recorded_companions(data_dir, log, bounded=bounded)
    except Exception:
        log.warning("Companion cleanup failed (%s); children are still stopped", reason, exc_info=True)
    for child in __import__("multiprocessing").active_children():
        try:
            child.kill()  # the captured child handle, not a name from disk
            log.info("Requested stop of orphaned child pid=%d", child.pid)
        except (ProcessLookupError, PermissionError, OSError):
            pass


POSIX_STARTERS = "not confirmed: POSIX workers leave their server's session and no Job holds them"
SERVER_GAP = "the captured server's exit is unconfirmed"


class QuitEngineStop:
    """Quit's last stop: this installation's own Claudexor engine, before the PID lock goes.

    Only an owner's exit sets ``requested``: the desktop closer an owner gesture started (window close,
    the indicator's Quit, Cmd+Q, sign-out; ``Background.exit_launcher``) or a signal a headless launcher's
    handler accepted. Restart, Update, a settings or onboarding recycle (the same ``quit`` pipe), a crash,
    launcher EOF, hiding, a lost indicator or window, Panic and a signal before that handler never do,
    so the engine keeps outliving its server there.

    A server's death does not end its workers, and a worker can still start the engine. On Windows
    every retirement, under the launcher's publication lock (``retire``), terminates the generation's
    Job and confirms each member's process signalled before closing it, so a Quit whose server stop waits
    on that lock, or comes later, meets no starter; a forced stop's earlier terminate holds the members
    first (``force``). POSIX workers leave their server's session and no Job holds them:
    their exit stays unconfirmed and is disclosed, never inferred from the server's process group.
    The lifecycle thread is joined, so a start published after the stop's grace is stopped first.
    Whatever stays unconfirmed is disclosed (``disclosed``), and the stop still runs.

    The stop is a private ``OwnedClaudexorDaemon`` instance's cooperative ``stop_outcome``, never this
    process's singleton: a Panic accepted meanwhile still finds no manager here, requests the ledgered
    engine stop at once (``execute_panic_stop``) and settles with its own manager. Runs of every program
    on this engine end with it; a foreign home is never stopped. One outcome per launcher: a second
    caller waits for it.
    """

    CONFIRM_SEC = 5.0

    def __init__(self, grace: float = 0.0) -> None:
        self.requested = threading.Event()
        self.lifecycle: Optional[threading.Thread] = None
        self.grace = grace  # the launcher's stop grace: a late-published start's own stop may take it
        self.windows = _pl.IS_WINDOWS
        self.disclosed: Optional[List[str]] = None  # what the decided stop could not confirm
        self._lock = threading.Lock()
        self._gaps: List[str] = []
        self._held: dict = {}  # the published generation's Job members, from before its first terminate to its retire
        self._outcome: Optional[str] = None

    def force(self, job, *, terminate=None) -> None:
        """A forced stop's terminate of the published generation's Windows Job, under the launcher's publication lock:
        its members are held first, so that generation's ``retire`` (this stop's, or the lifecycle's after a later
        exit) awaits each one, never a list this terminate already emptied. ``None``: no published Job, no call."""
        if job is not None:
            self._hold(job)
            (terminate or _pl.terminate_job)(job)

    def retire(self, job, *, terminate=None, close=None, panic: bool = False) -> None:
        """A retired generation's Windows Job, under the launcher's publication lock: terminate it, confirm every
        member exited, then close it, so neither a later Quit nor one waiting on this lock stops the engine beside
        a starter still terminating. Its members are held from before the first terminate (this one or ``force``'s),
        each until its process signals (``platform_layer.job_members_running``), never on an exit code or an empty
        list alone. A generation that exited by Panic is only terminated and closed, its held members released:
        Panic's exit never waits here. Never raises; an unconfirmed drain stays a gap Quit discloses."""
        if job is None:
            return
        problem = ""
        try:
            if not panic:
                self._hold(job)
            problem = str((terminate or _pl.terminate_job)(job) or "")
            deadline = time.monotonic() + self.CONFIRM_SEC
            while not (panic or problem) and _pl.job_members_running(job, self._held) is not False:
                if time.monotonic() >= deadline:
                    problem = "a generation Job member did not confirm its exit"
                time.sleep(0.05)
        except Exception as exc:
            problem = f"generation Job unreadable ({type(exc).__name__})"
        finally:
            _pl.release_job_members(self._held)
        try:
            closed = str((close or _pl.close_job)(job) or "")
        except Exception as exc:
            closed = f"generation Job close failed ({type(exc).__name__})"
        for gap in (problem, closed):
            self._disclose(gap)

    def _hold(self, job) -> None:
        """Before a terminate, every member the Job lists now is held; one that cannot be held stays a gap, whatever
        the others' state (``job_members_running`` answers None). Holding proves the end of what a read listed, not of
        a process born after one read and delisted before the next."""
        try:
            if _pl.job_members_running(job, self._held) is None:
                self._disclose("a generation Job member was unreadable before its terminate")
        except Exception as exc:
            self._disclose(f"generation Job unreadable before its terminate ({type(exc).__name__})")

    def _disclose(self, gap: str) -> None:
        if gap:  # disclosed now, and again by a later Quit's stop
            log.warning("Generation Job retirement: %s; its starters' exit is unconfirmed", gap)
            if gap not in self._gaps:
                self._gaps.append(gap)

    def stop_engine(self, *, server_stopped: bool) -> str:
        """``not_requested`` without Quit; else the engine stop outcome, decided once. An exit decides again when
        an owner's Quit arrives after an earlier call: an unconfirmed server stop stays disclosed for that call."""
        if not server_stopped and SERVER_GAP not in self._gaps:
            self._gaps.append(SERVER_GAP)
        if not self.requested.is_set():
            return "not_requested"
        with self._lock:
            if self._outcome is None:
                self._outcome = self._stop()
            return self._outcome

    def _stop(self) -> str:
        started = time.monotonic()
        gaps = []
        try:
            if self.lifecycle is not None:
                self.lifecycle.join(timeout=self.grace + self.CONFIRM_SEC)
                if self.lifecycle.is_alive():
                    gaps.append("the lifecycle thread did not finish")
        except Exception as exc:  # the close body must still reach the stop and the PID lock's release
            gaps.append(f"the lifecycle thread unreadable ({type(exc).__name__})")
        gaps += self._gaps
        self.disclosed = gaps + ([] if self.windows else [POSIX_STARTERS])
        if gaps:
            log.warning("Quit: generation starters unconfirmed (%s); an engine they start after this stop may "
                        "survive", "; ".join(gaps))
        try:  # an import failure too is an unconfirmed stop, never an exception past the PID lock's release
            from ouroboros.claudexor_daemon import OwnedClaudexorDaemon

            outcome = OwnedClaudexorDaemon().stop_outcome()
        except Exception as exc:
            log.critical("Quit: owned Claudexor stop raised %s; custody is unconfirmed", type(exc).__name__)
            outcome = "unconfirmed"
        log.info("Quit: owned Claudexor stop %s after %.1fs; generation starters %s", outcome,
                 time.monotonic() - started, "UNCONFIRMED" if gaps else "drained" if self.windows else POSIX_STARTERS)
        return outcome


def _path_forms(base, leaf: str = "") -> Set[str]:
    """The literal and the symlink-resolved spelling of a path. A command line or an environment
    carries whatever spelling the launcher passed, which `resolve()` may not reproduce (``/var`` vs
    ``/private/var``), so both are accepted as the same install."""
    path = pathlib.Path(base)
    forms = {str(path / leaf) if leaf else str(path)}
    try:
        resolved = path.resolve()
        forms.add(str(resolved / leaf) if leaf else str(resolved))
    except OSError:
        pass
    return forms


def _candidate_commands() -> "Optional[dict]":
    """``pid -> full command line`` for THIS user's processes from ONE ``ps`` read, or ``None``
    when enumeration itself failed — which must never read as a clean sweep: nothing was checked.

    ``ps`` (not a pattern-scoped ``pgrep``): candidate selection must not depend on the install
    path containing any particular word — REPO_DIR is configurable, and the exact-token matcher is
    the real filter. ``-u <uid>``: other accounts run their own legitimate installs and are
    unsignallable anyway. ``-ww``: BSD ps truncates otherwise and the matcher needs exact argv."""
    try:
        out = subprocess.run(  # POSIX-only here; the launcher's spawns ask for no window anyway
            ["ps", "-ww", "-u", str(os.getuid()), "-o", "pid=,command="],
            **_pl.merge_hidden_kwargs({"capture_output": True, "text": True, "timeout": 5}),
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    commands: dict = {}
    for line in (out.stdout or "").splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) != 2:
            continue
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        if pid > 0:
            commands[pid] = parts[1]
    return commands


def install_server_path_forms(repo_dir) -> Set[str]:
    """The spellings of THIS install's server.py a live command line may carry."""
    return _path_forms(repo_dir, "server.py")


def command_names_our_server(command: str, server_paths: Set[str]) -> bool:
    """Whether a live command line IS this install's server: an exact argv token equal to
    ``<REPO_DIR>/server.py`` directly after a python-named interpreter token — the launcher's only
    spawn shape. A bare substring test would also match editors, pagers or log tools whose
    arguments merely mention the path; those are not server generations and must not even appear
    as spared candidates. A sibling install, a bench clone and a dev checkout carry different
    paths and never match. Shared with the startup stray check so its ``scope`` labels agree with
    what this sweep would actually treat as a server."""
    tokens = (command or "").split()
    for i in range(1, len(tokens)):
        if tokens[i] in server_paths and pathlib.PurePath(tokens[i - 1]).name.lower().startswith("python"):
            return True
    return False


def _runs_our_server(pid: int, server_paths: Set[str]) -> bool:
    return command_names_our_server(_pl.process_command(pid) or "", server_paths)


def _is_launcher_managed(pid: int, data_dir_values: Set[str]) -> bool:
    """Whether ``pid``'s live environment carries BOTH launcher assignments, read byte-exactly.

    ABSENT and UNREADABLE are equally not-a-proof: a direct run of this checkout lacks the marker,
    and an environment that could not be read has answered nothing. A host without a byte-exact
    source proves nothing and reads nothing: whatever its ps fallback answered, it is no proof."""
    if not _env_proof_available():
        return False
    if (pid_environment_assignment_state(pid, MANAGED_MARKER_ENV, MANAGED_MARKER_VALUE)
            != ENV_ASSIGNMENT_PRESENT):
        return False
    return any(
        pid_environment_assignment_state(pid, DATA_DIR_ENV, value) == ENV_ASSIGNMENT_PRESENT
        for value in data_dir_values
    )


def find_same_install_server_pids(
    repo_dir, data_dir, exclude_pids: "Optional[Iterable[int]]" = None, candidates: "Optional[dict]" = None,
) -> "Tuple[List[int], List[int]]":
    """``(proven, unproven)`` pids running this install's ``server.py``, from live kernel state.

    ``proven`` carries all three facts and may be killed; ``unproven`` matches the path only and is
    reported so a spared process is never invisible (on a host without /proc, every match).
    ``candidates``: this user's processes as a listing the caller has just read, else read here."""
    if _pl.IS_WINDOWS:
        return [], []
    server_paths = _path_forms(repo_dir, "server.py")
    data_dir_values = _path_forms(data_dir)
    if any(" " in path for path in server_paths):
        # The exact-token proof cannot represent a whitespace path, so nothing
        # could ever be proven; the caller (reap) names this once per sweep.
        return [], []
    if candidates is None:
        candidates = _candidate_commands()
    if candidates is None:
        # Enumeration itself failed: nothing was CHECKED, which is different from
        # nothing found. Raising (instead of returning empty) routes a MID-sweep
        # failure into reap's aborted-mid-work path, so pids already proven in
        # this sweep are still reported as survivors; the systemic no-ps case
        # is answered by reap's pre-check with its own named warning.
        raise RuntimeError("process enumeration unavailable")
    known = {os.getpid(), os.getppid()}
    known.update(int(pid) for pid in (exclude_pids or ()) if int(pid) > 0)
    known_groups: Set[int] = set()
    for pid in known:
        if pid > 0:
            try:
                known_groups.add(_pl.process_group_id(pid))
            except Exception:
                continue
    known_groups.discard(0)
    proven: List[int] = []
    unproven: List[int] = []
    for pid, command in sorted(candidates.items()):
        if pid in known or not command_names_our_server(command, server_paths):
            continue
        try:
            if _pl.process_group_id(pid) in known_groups:
                continue  # part of a tree we already know about
        except Exception:
            pass
        (proven if _is_launcher_managed(pid, data_dir_values) else unproven).append(pid)
    return proven, unproven


def _env_proof_available() -> bool:
    """Whether this host offers a byte-exact environment source (/proc). The ps -E fallback
    appends the environment to the SAME column as the argv, so an argv token spelled
    ``KEY=value`` is indistinguishable from a real assignment — that is not a kill-grade
    proof. Capability probe, not platform sniffing: a /proc-less POSIX host answers no."""
    return os.path.isdir("/proc/self")


def _signal_pid(pid: int) -> bool:
    return _pl.deliver_signal(pid, graceful=False) in (_pl.SIGNAL_SENT, _pl.SIGNAL_ABSENT)


def _pid_gone(pid: int) -> bool:
    """Positive nonexistence via the platform layer: EPERM means the process EXISTS and a
    survivor must block the boot — the liveness read treats it as present, so a colliding
    generation never starts next to a live one it merely may not signal."""
    return _pl.pid_provably_gone(pid)


def _revalidate_and_kill(
    pid: int, server_paths: Set[str], data_dir_values: Set[str],
    retained_descendant_roots: "Optional[Set[int]]" = None,
) -> bool:
    """Only kernel-proven strays. Linux holds the root before proof and every descendant before signalling."""
    def proven():
        return _runs_our_server(pid, server_paths) and _is_launcher_managed(pid, data_dir_values)

    if _pl.IS_LINUX:
        if not stop_recorded_linux_server(pid, retained_descendant_roots or set(), proven):
            return False
    else:
        descendants = _pl.collect_descendant_pids(pid, **(
            {"exclude_pids": retained_descendant_roots} if retained_descendant_roots else {}))
        if not proven():
            return False
        _signal_pid(pid)
        for child in descendants:
            _signal_pid(child)
    deadline = time.time() + _CONFIRM_DEADLINE_SEC
    while True:
        if _pid_gone(pid):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(_SETTLE_SEC)


def reap_same_install_strays(
    repo_dir, data_dir, reason: str = "startup",
    exclude_pids: "Optional[Iterable[int]]" = None,
    retained_descendant_roots: "Optional[Set[int]]" = None,
) -> List[int]:
    """Kill proven same-install strays; return the proven pids still alive after the last pass.

    A non-empty return is the caller's signal that starting another generation would collide. Without
    /proc nothing is proven (``_is_launcher_managed``): one listing, its candidates named, no signal."""
    if _pl.IS_WINDOWS:
        return []
    server_paths = _path_forms(repo_dir, "server.py")
    data_dir_values = _path_forms(data_dir)
    if any(" " in path for path in server_paths):
        log.warning(
            "Same-install stray sweep disabled (%s): the repo path contains whitespace, which the "
            "exact-token identity proof cannot represent — no process was checked.", reason,
        )
        return []
    listing = _candidate_commands()  # the first pass's own: each later pass reads again (a fork between passes)
    if listing is None:
        log.warning(
            "Same-install stray sweep could not enumerate processes (%s) — nothing was checked, "
            "which is not a clean sweep.", reason,
        )
        return []
    killed: Set[int] = set()
    proven_seen: Set[int] = set()
    unproven_seen: Set[int] = set()
    survivors: List[int] = []
    try:
        for attempt in range(REAP_PASSES):
            proven, unproven = find_same_install_server_pids(repo_dir, data_dir, exclude_pids, listing)
            listing = None
            proven_seen.update(proven)
            # Accumulated across passes: a spared process that first appears on
            # pass 2 or 3 (a fork of an unproven direct run mid-sweep) must be
            # just as visible as one seen up front.
            unproven_seen.update(unproven)
            if not proven:
                break
            for pid in sorted(proven):
                if _revalidate_and_kill(pid, server_paths, data_dir_values, retained_descendant_roots):
                    killed.add(pid)
            time.sleep(_SETTLE_SEC)
        else:
            # The pass budget ran out with pids still proven: read survivors FRESH rather than
            # inferring them from the last kill attempt, which cannot see what the signal achieved.
            survivors, _ = find_same_install_server_pids(repo_dir, data_dir, exclude_pids)
    except Exception:
        # A sweep interrupted mid-work must not read as swept-clean: everything proven in this
        # sweep and not confirmed dead is reported as surviving, so the caller cannot start a
        # colliding generation on the strength of an exception.
        log.warning("Same-install stray sweep aborted mid-work (%s)", reason, exc_info=True)
        survivors = sorted(proven_seen - killed)
    if unproven_seen:
        why = ("a direct run of this checkout, or an environment that could not be read" if _env_proof_available()
               else "this host has no byte-exact environment source (/proc), and its ps fallback cannot tell an "
               "argv token from a real assignment, so no process is killed here")
        log.warning("Sparing same-install server process(es) with no launcher proof (%s): %s — %s.", reason,
                    sorted(unproven_seen), why)
    if killed:
        log.info("Reaped same-install stray server process(es) (%s): %s", reason, sorted(killed))
    return sorted(survivors)

"""Launcher process cleanup: startup stray discovery and final recorded-owner teardown.

``kill_runtime_orphans`` is the close/Panic finalizer for recorded server and
companions; ``QuitEngineStop`` then ends the owned engine on an explicit Quit only;
``PanicExit`` names the one thread that runs a Panic exit; ``yield_to_panic_exit`` keeps every other end of the
launcher from running beside it;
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

import json
import logging
import os
import pathlib
import subprocess
import threading
import time
import uuid
from collections import deque
from typing import Iterable, List, Optional, Set, Tuple

# Module-object access (not from-imports): tests monkeypatch these names on platform_layer.
from ouroboros import platform_layer as _pl
from ouroboros.platform_process_target import ENDED_JOBS_ENV, SERVER_JOB_ENV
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


def kill_runtime_orphans(data_dir, cleanup_recorded_server, *, reason: str, log, ports: bool = True,
                         proven=None) -> None:
    """Final cleanup shared by close/Panic, separate from the startup stray sweep.

    Journal the trigger here: stop_agent usually consumed the server row already.
    Main/Host Service listeners die with their server; companion PIDs/ports remain
    the disclosed legacy exception. Boot-time Quit never calls this cleanup.
    ``ports=False`` (the stopped or recovery window's close, or a close over an unreadable
    Panic input/receipt without evidence of Panic): the limited close. It stops only what is proven this
    installation's own: the companions ``proven`` stops (the launcher passes
    ``stop_proven_companions``: pinned between two proofs by measured identity, never a PID;
    none without it), and no listener on a recorded port (#5015).
    """
    log.info("Tearing down runtime orphans (%s)", reason)
    try:  # an unreadable record raises exactly when reads under state/ fail: the rest of the cleanup still runs (#5015)
        cleanup_recorded_server(reason)
    except Exception:
        log.error("Recorded server cleanup failed (%s); companions and children are still stopped", reason,
                  exc_info=True)
    try:
        companions = json.loads((data_dir / "state" / "extension_companions.json").read_text(encoding="utf-8"))
        if isinstance(companions, dict) and not ports:
            if proven is not None:
                proven(data_dir, companions, log)
        elif isinstance(companions, dict):
            for item in companions.values():
                if not isinstance(item, dict):
                    continue
                try:
                    _pl.force_kill_pid(int(item.get("pid") or 0))
                except (TypeError, ValueError, ProcessLookupError, PermissionError, OSError):
                    pass
                for companion_port in item.get("ports") or []:
                    try:
                        _pl.kill_process_on_port(int(companion_port))
                    except (TypeError, ValueError, OSError):
                        pass
    except FileNotFoundError:
        pass
    except Exception:
        if not ports:
            log.warning("Recorded companions cannot be read (%s): unconfirmed, none is stopped", reason, exc_info=True)
    for child in __import__("multiprocessing").active_children():
        try:
            if ports:
                _pl.force_kill_pid(child.pid)
            else:
                child.kill()  # the captured child handle, not a name from disk
            log.info("Requested stop of orphaned child pid=%d", child.pid)
        except (ProcessLookupError, PermissionError, OSError):
            pass


POSIX_STARTERS = "not confirmed: POSIX workers leave their server's session and no Job holds them"
SERVER_GAP = "the captured server's exit is unconfirmed"


def _joined_since(first, now) -> str:
    """Why a drained generation Job's accounting leaves its drain unconfirmed, or "": the total of processes ever in
    it is still what its first hold read (none joined since) and it counts none active. ``first``/``now``:
    ``(total, active)``; an unread one proves nothing."""
    if not (first and now):
        return "the generation Job's process count was unreadable"
    if now[0] != first[0]:
        return "a process joined the generation Job after its first census"
    return "" if now[1] == 0 else "the generation Job still counts an active process"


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
        self._unheld = False  # that generation's pre-hold missed a member: its retirement proves nothing
        self._counts: Optional[tuple] = None  # its Job's (total, active) processes at its first hold; () unread
        self._named = ""  # the name ``server_env`` gave the generation being started
        self._ended: deque = deque(maxlen=16)  # names of the generation Jobs a retirement proved empty
        self._outcome: Optional[str] = None

    def server_env(self) -> dict:
        """Windows: a server's start names its Job (a fresh name) and the earlier ones proven empty, so it can settle
        what a dead predecessor kept running there (``launch_custody._generation_ended``). One lifecycle thread starts
        a generation only after retiring the last, so a retirement consumes its own generation's name."""
        if not self.windows:
            return {}
        self._named = uuid.uuid4().hex
        return {SERVER_JOB_ENV: self._named, ENDED_JOBS_ENV: " ".join(self._ended)}

    def force(self, job, *, terminate=None) -> None:
        """A forced stop's terminate of the published generation's Windows Job, under the launcher's publication lock:
        its members are held first, so that generation's ``retire`` (this stop's, or the lifecycle's after a later
        exit) awaits each one, never a list this terminate already emptied. ``None``: no published Job, no call."""
        if job is not None:
            self._hold(job)
            (terminate or _pl.terminate_job)(job)

    def retire(self, job, *, terminate=None, close=None, panic: bool = False) -> bool:
        """A retired generation's Windows Job, under the launcher's publication lock: terminate it, confirm every
        member exited, then close it, so neither a later Quit nor one waiting on this lock stops the engine beside
        a starter still terminating. Its members are held from before the first terminate (this one or ``force``'s),
        each until its process signals (``platform_layer.job_members_running``), never on an exit code or an empty
        list alone; then the Job's accounting, read at that first hold, must count no process joined since and none
        active (``platform_layer.job_process_counts``, read again while unread inside the drain's deadline): one born
        after a read and delisted before the next is on no list. A generation that exited by Panic is only terminated
        and closed, its held members released: Panic's exit never waits or reads here. Never raises; an unconfirmed
        drain stays a gap Quit discloses. True only for a drain so proven, without Panic: its name goes to the next
        start (``server_env``)."""
        if job is None:
            return False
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
            while not (panic or problem):  # every member held signalled: none joined since the first hold, none active
                counts = _pl.job_process_counts(job)  # unread, it loses nothing held: read again until the deadline
                if counts or not self._counts or time.monotonic() >= deadline:
                    problem = _joined_since(self._counts, counts)
                    break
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
        proven, named = not (panic or problem or self._unheld), self._named
        self._unheld, self._named, self._counts = False, "", None
        if proven and named:
            self._ended.append(named)
        return proven

    def _hold(self, job) -> None:
        """Before the first terminate, read accounting then hold every listed member. Keep that evidence (including
        any gap): later reads retry against the same handles and total without taking another pre-terminate census."""
        if self._counts is not None:
            return
        self._counts = ()  # the first count stays unread even if its call raises
        try:
            self._counts = _pl.job_process_counts(job) or ()
            if _pl.job_members_running(job, self._held) is None:
                self._unheld = True
                self._disclose("a generation Job member was unreadable before its terminate")
        except Exception as exc:
            self._unheld = True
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


def _signal_pid(pid: int) -> None:
    """Force-kill one pid via the platform layer; every failure mode is answered by the
    liveness read that follows (the primitive swallows per-pid errors)."""
    _pl.force_kill_pid(pid)


def _pid_gone(pid: int) -> bool:
    """Positive nonexistence via the platform layer: EPERM means the process EXISTS and a
    survivor must block the boot — the liveness read treats it as present, so a colliding
    generation never starts next to a live one it merely may not signal."""
    return _pl.pid_provably_gone(pid)


def _revalidate_and_kill(
    pid: int, server_paths: Set[str], data_dir_values: Set[str],
    retained_descendant_roots: "Optional[Set[int]]" = None,
) -> bool:
    """Re-prove ``pid`` from live state and signal the PROVEN ROOT with NOTHING in between: any
    lookup in that gap is a window for the pid to exit and be recycled onto a stranger —
    descendants are therefore captured before revalidation, then the root is signalled directly
    before those captured children. Trees, never process groups: server workers hold their own
    sessions and a reused pgid reaches bystanders.

    True means CONFIRMED DEAD, not merely signalled: the kill primitives swallow per-pid errors,
    so only a liveness read after the signal can say what it achieved — a pid logged as reaped
    while it survived would contradict the survivor report from the same generation."""
    # Descendants are captured BEFORE the root signal: SIGKILLing the root
    # reparents its children to init, after which no parent-walk finds them. A
    # fork landing after this capture is the next pass's job — that is what the
    # bounded rescans exist for.
    descendants = _pl.collect_descendant_pids(pid, **(
        {"exclude_pids": retained_descendant_roots} if retained_descendant_roots else {}
    ))
    if not _runs_our_server(pid, server_paths) or not _is_launcher_managed(pid, data_dir_values):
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

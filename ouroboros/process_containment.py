"""Process containment for the hermetic commit gate (v6.88 two-pass work).

`ProcessContainer` is DETECTION for a spawned tree that outlives its root — an
honest membership answer at teardown, not a kill guarantee. Env-token membership
(`OURO_PROC_CONTAINER_<uuid>`) is read from live kernel state (`/proc` environ on
Linux, `ps -E` on macOS); Windows membership is a kill-on-close Job Object. The
OS-primitive helpers (group kill, Job Object ABI, force kill, resume) stay in
`ouroboros.platform_layer`; this module owns the containment POLICY built on them.
"""

from __future__ import annotations

import errno
import logging
import os
import signal
import subprocess
import time
import uuid
from typing import List, Optional

# Module-object access (not from-imports): tests and callers monkeypatch these
# names on platform_layer, and rebinding them here would freeze the originals.
from ouroboros import platform_layer as _pl
from ouroboros import process_identity as _pi

log = logging.getLogger(__name__)


# `ProcessContainer` token prefix. Deliberately NOT in the scrubbed `OUROBOROS_*` namespace: a
# nested container must keep the OUTER token so an outer reap sees the whole tree; uuids compose.
CONTAINMENT_ENV_PREFIX = "OURO_PROC_CONTAINER_"

# This is launcher authority, not ordinary task configuration. The launcher
# starts its managed server through its own direct Popen seam; contained
# children must never inherit the marker and turn an arbitrary checkout into a
# destructive-bootstrap target.
_LAUNCHER_AUTHORITY_ENV = "OUROBOROS_MANAGED_BY_LAUNCHER"
_LAUNCHER_REPO_AUTHORITY_ENV = "OUROBOROS_MANAGED_REPO_DIR"


# Tri-state membership: UNREADABLE is deliberately NOT a "no" — reading a nondumpable member as a
# non-member is how a live descendant would leave containment without exiting.
MARKER_MEMBER = "member"
MARKER_ABSENT = "absent"
MARKER_UNREADABLE = "unreadable"


def pid_marker_state(pid: int, marker: str) -> str:
    """Tri-state membership for ONE pid from live kernel state: ABSENT means ANSWERED-not-a-member;
    UNREADABLE means unanswerable — a leak only for an attributed member. Windows: ABSENT (job = membership)."""
    if _pl.IS_WINDOWS or not marker or int(pid) <= 0:
        return MARKER_ABSENT
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{int(pid)}/environ", "rb") as handle:
                data = handle.read()
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH, errno.ENOTDIR):
                return MARKER_ABSENT  # the pid is gone
            return MARKER_UNREADABLE  # nondumpable, or another user's process
        return MARKER_MEMBER if marker.encode("utf-8", "replace") in data else MARKER_ABSENT
    try:
        out = subprocess.run(["ps", "-E", "-ww", "-p", str(int(pid)), "-o", "command="],
                             capture_output=True, text=True, timeout=10)
    except Exception:
        # No usable `ps` on a system with no /proc: unanswered, not answered "no".
        return MARKER_UNREADABLE
    if out.returncode != 0:
        # `ps -p` fails only when there is no such process, so this is the liveness probe too.
        return MARKER_ABSENT
    if marker in (out.stdout or ""):
        return MARKER_MEMBER
    # ALIVE, and `ps` showed no token. Unlike /proc's EACCES, `ps -E` reports a process whose
    # environment it may not read by OMITTING it — identical to one that never carried the token.
    # Unanswered, then, and unanswered is a leak: it stops a nondumpable member leaving quietly.
    return MARKER_UNREADABLE


# Tri-state env ASSIGNMENT, a different question from `pid_marker_state`'s membership: the caller
# KILLS on the answer, so PRESENT is the only affirmative and both ABSENT and UNREADABLE deny it.
ENV_ASSIGNMENT_PRESENT = "present"
ENV_ASSIGNMENT_ABSENT = "absent"
ENV_ASSIGNMENT_UNREADABLE = "unreadable"


def pid_environment_assignment_state(pid: int, key: str, value: str) -> str:
    """Whether ``pid``'s LIVE environment carries exactly ``key=value``.

    ABSENT means answered-not-carried; UNREADABLE means unanswerable. Windows is always UNREADABLE:
    no caller may claim a Windows proof from this."""
    if _pl.IS_WINDOWS or not key or int(pid) <= 0:
        return ENV_ASSIGNMENT_UNREADABLE
    assignment = f"{key}={value}"
    if os.path.isdir("/proc"):
        try:
            with open(f"/proc/{int(pid)}/environ", "rb") as handle:
                data = handle.read()
        except OSError as exc:
            if exc.errno in (errno.ENOENT, errno.ESRCH, errno.ENOTDIR):
                return ENV_ASSIGNMENT_ABSENT  # the pid is gone
            return ENV_ASSIGNMENT_UNREADABLE  # nondumpable, or another user's process
        # Split on the NUL delimiter and compare WHOLE entries: a substring test would let
        # `OTHER_KEY=<ours>` or `KEY=<ours>/sub` answer for `KEY=<ours>`.
        entries = data.split(b"\0")
        return (ENV_ASSIGNMENT_PRESENT
                if assignment.encode("utf-8", "replace") in entries
                else ENV_ASSIGNMENT_ABSENT)
    try:
        out = subprocess.run(["ps", "-E", "-ww", "-p", str(int(pid)), "-o", "command="],
                             capture_output=True, text=True, timeout=10)
    except Exception:
        return ENV_ASSIGNMENT_UNREADABLE
    if out.returncode != 0:
        # `ps -p` fails only when there is no such process.
        return ENV_ASSIGNMENT_ABSENT
    if assignment in (out.stdout or "").split():
        return ENV_ASSIGNMENT_PRESENT
    # ALIVE, and `ps -E` showed no such assignment. Unlike /proc's EACCES, `ps -E` reports a process
    # whose environment it may not read by OMITTING it — indistinguishable from one that never
    # carried the assignment (as is a value containing whitespace). Unanswered, not answered "no".
    return ENV_ASSIGNMENT_UNREADABLE


def _stat_fields_live(fields: "list[bytes]") -> bool:
    """Whether parsed Linux ``/proc/<pid>/stat`` suffix fields (after ')') represent a live process.

    A thread-group leader in state ``Z`` with ``num_threads > 1`` (field 20 -> suffix index 17)
    still has executing non-leader threads and is live.
    """
    return fields[0] != b"Z" or (len(fields) > 17 and int(fields[17]) > 1)


def pid_is_zombie(pid: int) -> bool:
    """Whether ``pid`` is an already-exited process still holding a table slot. A SIGKILLed child of
    THIS process keeps its pid, pgid and ``ps`` row until someone ``wait()``s it, and the preflight
    reaps before waiting pytest; a corpse can execute nothing, so counting it only burns time."""
    if _pl.IS_WINDOWS or int(pid) <= 0:
        return False
    if (known := _pi.process_zombie(pid)) is not None:  # macOS: the kernel record its birth comes from, no ``ps``
        return known
    try:
        if os.path.isdir("/proc"):
            # comm is parenthesised and may contain ')', so state is the field after the LAST.
            with open(f"/proc/{int(pid)}/stat", "rb") as handle:
                fields = handle.read().rpartition(b")")[2].split()
            return bool(fields) and not _stat_fields_live(fields)
        out = subprocess.run(["ps", "-o", "state=", "-p", str(int(pid))],
                             capture_output=True, text=True, timeout=10)
        return out.returncode == 0 and (out.stdout or "").strip().startswith("Z")
    except Exception:
        return False


def process_group_has_live_members(pgid: int) -> bool:
    """Whether a recorded service group can still execute; unknown stays alive."""
    return process_group_liveness(pgid) is not False


def process_group_liveness(pgid: int) -> Optional[bool]:
    """Whether a process group has a member that still runs; None when that could not be read.

    Signal-zero sees a zombie-only group as present. Inspect ALL group members,
    because an exited leader can still have a live child. This is a fresh read,
    not a saved process-table snapshot or new authority to signal a group.
    """
    if not _pl.process_group_is_alive(pgid):
        return False
    if not _pl.IS_WINDOWS and os.path.isdir("/proc"):
        return (process_groups_have_live_members({pgid}) or {}).get(pgid)
    try:
        rows = subprocess.run(["ps", "-A", "-o", "pgid=,state="],
                              capture_output=True, text=True, timeout=5)
        if rows.returncode != 0:
            return None
        states = [fields[1] if len(fields) == 2 else "unknown"
                  for line in rows.stdout.splitlines()
                  if (fields := line.split()) and fields[0] == str(pgid)]
        if any(state != "unknown" and not state.startswith("Z") for state in states):
            return True
        if states:
            return None if "unknown" in states else False
    except (OSError, subprocess.TimeoutExpired):
        return None
    # No visible member is not proof that a still-existing group is empty.
    return None if _pl.process_group_is_alive(pgid) else False


_PGID_GONE = object()
_PGID_DENIED = object()


def _linux_group_members(pgids: "set[int]") -> "tuple[dict[int, dict[str, bytes]], set[int], bool]":
    """One /proc listing filtered by kernel ``getpgid``; open ``stat`` only for members.

    Unrelated PIDs that exit before ``getpgid`` are skipped so host-wide churn
    cannot stall command retirement; a denied ``getpgid`` (``EPERM``), a member
    that vanishes before ``stat``, or a PGID mismatch marks the negative read
    incomplete. A zombie thread-group leader with ``num_threads > 1`` counts as
    live because non-leader threads are not listed at top-level ``/proc``.
    """
    members = {pgid: {} for pgid in pgids}
    live = set()
    complete = True
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pgid = _pl.process_group_id(int(name), gone=_PGID_GONE, denied=_PGID_DENIED)
        if pgid is _PGID_DENIED:
            complete = False
            continue
        if pgid is _PGID_GONE or pgid not in members:
            continue
        try:
            with open(f"/proc/{name}/stat", "rb", buffering=0) as handle:
                fields = handle.read(4096).rpartition(b")")[2].split()
        except (FileNotFoundError, ProcessLookupError):
            complete = False  # confirmed member exited mid-read: may have forked an unlisted child
            continue
        if len(fields) < 5:
            raise ValueError("unreadable /proc stat row")
        if int(fields[2]) != pgid:
            complete = False  # process moved groups between getpgid and stat
            continue
        members[pgid][name] = fields[0]
        if _stat_fields_live(fields):
            live.add(pgid)
            if live == pgids:
                break  # positive witnesses need no further enumeration
    return members, live, complete


_QUIET_REREADS = 4  # bounded confirming reads; churn past them stays unknown


def process_groups_have_live_members(pgids: "set[int]") -> Optional[dict[int, bool]]:
    """Read Linux groups without spawning; confirm only apparent-quiet groups.

    Already-absent groups short-circuit via ``killpg(pgid, 0)``. For present
    groups, quiet requires the same nonempty single-thread zombie membership in
    two fresh consecutive reads, the later complete (no denied lookup and no
    vanished or group-changed member).     Residual: a background member that forks and is reaped before ``getpgid``
    on both consecutive reads (or a credential-changed descendant hidden by a
    ``hidepid=2`` mount alongside a visible zombie leader) can escape this
    census and remains covered by task-scope env-marker cleanup at task end.
    macOS and Windows keep their owner/idle/stop retirement paths.
    """
    wanted = {int(pgid) for pgid in pgids if int(pgid) > 0}
    if not wanted:
        return {}
    if _pl.IS_WINDOWS or not os.path.isdir("/proc"):
        return None
    result: dict[int, bool] = {}
    alive: set[int] = set()
    for pgid in wanted:
        if _pl.process_group_is_alive(pgid):
            alive.add(pgid)
        else:
            result[pgid] = False
    if not alive:
        return result
    try:
        previous, prev_live, _ = _linux_group_members(alive)
        for pgid in prev_live:
            result[pgid] = True
        for pgid, rows in previous.items():
            if not rows and pgid not in result and not _pl.process_group_is_alive(pgid):
                result[pgid] = False
        quiet = {pgid for pgid, rows in previous.items() if rows and pgid not in result}
        for reread in range(_QUIET_REREADS):
            if not quiet:
                break
            if reread:
                time.sleep(0.002)  # a just-killed tree's orphans are still being reaped
            current, cur_live, complete = _linux_group_members(quiet)
            for pgid, rows in current.items():
                if pgid in cur_live:
                    result[pgid] = True
                elif not rows:
                    if not _pl.process_group_is_alive(pgid):
                        result[pgid] = False  # reaped during reread; still-present stays unknown
                elif complete and rows == previous[pgid]:
                    result[pgid] = False
            quiet = {pgid for pgid in quiet if pgid not in result}
            previous = current
        return result
    except (OSError, ValueError):
        return None  # unreadable is never an empty tree; no ps fallback here


KILLED_GROUP_SETTLE_SEC = 1.0  # physical bound: SIGKILLed members finishing their exit, not a judgment


def settled_remains(read, held: dict, killed: bool, deadline=None):
    """``read()``: whether an exited root's tree still runs; after a kill, re-read while it says live, inside the
    handle's one settle window.

    A member SIGKILLed a moment ago can still be exiting when the census reads it (state not yet Z), which reads as a
    live witness; one read then left the exited leader retained until some later probe. The window opens at the
    handle's first such read and never reopens, so later probes of a tree that stays live add no wait. Nothing is
    signalled again and liveness stays fail-closed: a tree still live when the window ends stays retained."""
    remains = read()
    if remains is not True or not killed:
        return remains
    until = held.setdefault("_ouroboros_settle_until", time.monotonic() + KILLED_GROUP_SETTLE_SEC)
    until = min(until, deadline) if deadline is not None else until
    while remains is True and (left := seconds_left(until)):
        time.sleep(min(0.01, left))
        remains = read()
    return remains


def seconds_left(deadline) -> float:
    """What a monotonic ``deadline`` still allows; nothing without one, so a caller that has none never waits."""
    return 0.0 if deadline is None else max(0.0, deadline - time.monotonic())


STOP_POLL_SEC = 0.05  # ordinary stop's natural-exit check and contention slice when other witnesses are owed


def awaited_remains(read, deadline, pause=None):
    """``read(wait)`` for the ordinary stop, which confirms until its own ``deadline`` and adds no other wait.

    ``wait`` is what that deadline still allows, and the read spends it in one place: on the handle's witness lock,
    while the child's own starter retires the same handle (every other caller is refused there at once, and that
    refusal looks like a lost witness). A live tree is polled every 50 ms. Reserve the last tenth of a slice for
    retirement, then allow a zero-wait poll at the exact boundary if still live. ``pause(wait)`` can wake earlier
    on the owner's measured retirement. A wake or measurement after the bound cannot certify timely exit;
    the generation can still use a retirement already stamped within it. A POSIX census that answers live
    conservatively is polled like one. Unknown (including a lost witness or exhausted lock wait) ends polling."""
    if deadline is None:
        return read(0.0)
    pause = pause or time.sleep
    lead = STOP_POLL_SEC / 10
    while (left := deadline - time.monotonic()) >= 0:
        if (remains := read(left)) is not True:
            return remains if time.monotonic() <= deadline else None
        if not (left := seconds_left(deadline)):
            return True
        if pause(min(left, STOP_POLL_SEC, max(lead, left - lead))):
            return False if time.monotonic() <= deadline else None
    return None


def consumed_on_a_fresh_sample(sample, consume, await_owner, held: dict, deadline) -> bool:
    """Retire a held witness only on the sample ``sample()`` just gave, never on one carried across a wait.

    ``sample()`` reads the tree (False: measured empty; a batch's reader answers from the batch's census).
    ``consume(busy)`` asks, without waiting, to release the witness as a measured retirement, and tells ``busy`` when
    it was refused by the handle's lock alone. Only that refusal is another owner on the handle: the sample is
    dropped, ``await_owner`` waits for that owner inside what ``deadline``
    still allows (the ordinary stop's own; nothing for a caller without one), and the tree is measured again, because
    a group read empty before the wait can hold a running member after it. A release refused inside the lock (an
    identity or a system call that failed) is no contention and is not asked again. Once the deadline has come no new
    sample is taken: only a measured retirement the other owner committed meanwhile still counts.
    True once the witness is consumed, or gone; False otherwise: the handle stays unsettled and named."""
    while True:
        if sample() is not False:
            return False
        busy: list = []
        if not held.get("_ouroboros_group_held") or consume(busy) or not held.get("_ouroboros_group_held"):
            return True
        if not busy or seconds_left(deadline) <= 0:
            return False
        await_owner(seconds_left(deadline))
        if seconds_left(deadline) <= 0:
            return held.get("_ouroboros_group_held") is None


def _unattributed_candidate(pid: int, since_ticks: int) -> bool:
    """Select plausible unreadable strangers for disclosure, never membership.

    Same euid and a recent start cannot attribute an SSH session or other
    concurrent process to this pass. Known roots, groups and token members
    remain fail-closed separately in ``ProcessContainer._scan``.
    """
    started = _pl._proc_start_ticks(pid)
    if since_ticks > 0 and 0 < started < since_ticks:
        return False
    try:
        with open(f"/proc/{int(pid)}/status", "rb") as handle:
            for line in handle:
                if line.startswith(b"Uid:"):  # real, EFFECTIVE, saved, fs
                    return int(line.split()[2]) == os.geteuid()
    except (OSError, ValueError, IndexError):
        return True
    return True


def pids_with_env_marker(marker: str, pgid: int = 0, since_ticks: int = 0) -> "Optional[List[int]]":
    """Pids that belong to a container, read from live kernel state; ``None`` when the process
    table could NOT be read at all (conflating that with "empty" reports a clean reap).

    TWO positive signals: the kernel-copied ENVIRONMENT token (survives
    setsid/fd-closing/reparenting) and the kernel-held PROCESS GROUP (names
    nondumpable and env-replaced members). Plausible unreadable strangers are
    disclosed, not attributed by their uid or start time.
    The group is an ENUMERATION input only — ``reap`` never signals by pgid."""
    if _pl.IS_WINDOWS or not marker:
        return []
    found: List[int] = []
    if os.path.isdir("/proc"):
        try:
            entries = os.listdir("/proc")
        except OSError:
            return None
        unattributed: List[int] = []
        for name in entries:
            if not name.isdigit():
                continue
            state = pid_marker_state(int(name), marker)
            if (state == MARKER_MEMBER
                    or (pgid and _pl.process_group_id(int(name)) == pgid)):
                found.append(int(name))
            elif state == MARKER_UNREADABLE and _unattributed_candidate(int(name), since_ticks):
                unattributed.append(int(name))
        if unattributed:
            log.warning("Unattributed processes have unreadable environments; not counted as "
                        "container members or signalled: %s. Detached descendants that hid their "
                        "token before observation cannot be ruled out.", unattributed)
        return found
    try:
        out = subprocess.run(["ps", "-E", "-ww", "-Ao", "pid=,pgid=,command="],
                             capture_output=True, text=True, errors="replace", timeout=20)  # one odd byte voids no table
    except Exception:
        return None
    if out.returncode != 0:
        return None
    for line in (out.stdout or "").splitlines():
        head = line.split(maxsplit=2)
        if len(head) < 3 or not head[0].isdigit():
            continue
        if marker in line or (pgid and head[1] == str(int(pgid))):
            found.append(int(head[0]))
    return found


# A member can fork between scans and its child inherits the token, so one quiet scan proves little:
# `reap` needs `_REAP_QUIET_SCANS` scans in a row with nothing live and nothing undeterminable. A
# scan past `_REAP_DEADLINE_SEC` that still shows a member FAILS; the clock never fails a quiet tree,
# whose scans may simply be slow: a quiet scan gets its confirming one however late it ran.
_REAP_QUIET_SCANS = 2
_REAP_DEADLINE_SEC = 10.0
_REAP_SETTLE_SEC = 0.05


def _containment_leak_reason(alive: List[int], undetermined: List[int]) -> str:
    """The failure text ``reap`` returns. Both lists are leaks; they differ only in remediation."""
    parts = []
    if alive:
        parts.append("still alive after a best-effort kill: "
                     + ", ".join(str(pid) for pid in alive))
    if undetermined:
        parts.append("liveness could not be determined (the attributed process environment could not be "
                     "read): " + ", ".join(str(pid) for pid in undetermined))
    return f"the contained tree could not be proven gone within {_REAP_DEADLINE_SEC:.0f}s — {'; '.join(parts)}"


def _joined(*texts: str) -> str:
    """Everything one teardown has to say, in its order: no text replaces another."""
    return "; ".join(text for text in texts if text)


class ProcessContainer:
    """DETECTION for a spawned tree that outlives its root — not a teardown guarantee.

    POSIX offers no guaranteed teardown of a detached descendant (pids are reusable names,
    membership is not kernel-held, a signal can be refused or land on a recycled stranger), so this
    container claims an honest ANSWER instead: ``reap`` resolves membership
    (``pids_with_env_marker``) from the LIVE table at teardown — never from mid-run samples — then
    attempts one bounded best-effort kill sweep and reports every member still alive or
    undeterminable to the caller, which hard-blocks. Residual limit on Linux: a descendant never
    observed as a member that leaves the group and hides/replaces the token; without ``/proc`` (macOS/BSD) one that
    sheds the token and leaves the group. Windows membership is the Job Object (kernel-enforced
    teardown — but only when the API confirms it). Prefer ``spawn`` over ``Popen`` + ``adopt``:
    POSIX ``adopt`` can neither plant the token nor vouch for a pid or group."""

    def __init__(self, *, lifeline: bool = False, overload: bool = False) -> None:
        self._job = None
        self._job_members: Optional[dict] = None  # held from before a Windows memory stop through reap
        # The pid `spawn` started and the group it leads: known WITHOUT having to be read.
        self._root = 0
        self._pgid = 0
        # Whether ``spawn`` ever created its root. ``reap`` consumes ``_root``, never this: a caller
        # whose ``spawn`` raised tells "created, then stopped at launch" from "never created".
        self.root_created = False
        # The root's start time: nothing the container spawned can predate it.
        self._start_ticks = 0
        self._suspended = False
        # Non-empty when containment was never ESTABLISHED: else it reads as "everything reaped".
        self._setup_error = ""
        # Unique per instance: a nested preflight and its outer run never claim each other's.
        self._token = f"{CONTAINMENT_ENV_PREFIX}{uuid.uuid4().hex}"
        # The same name after ``reap`` consumed it: what a record of a kept tree can prove gone later.
        self.token = self._token
        self._protect_owner = lifeline
        self._watch_overload = overload
        self._lifeline = self._watch = None
        self.peak_rss_bytes = 0  # the most the tree held at a sample of its overload watch, read by its first reap
        self._birth = ""
        self._protection_error = ""
        # ``reap``'s first answer as its two facts: the memory stop that ended the run (``process_overload.OverloadStop``)
        # and what was not proven gone (``None`` until that reap starts). Only the second is a reason to keep its folder.
        self.overload_stop = None
        self.unproven: Optional[str] = None

    def containment_env(self) -> "dict[str, str]":
        """Environment entries that make a process and its descendants members. ``spawn`` applies
        these; a caller building its own env for ``Popen`` + ``adopt`` must merge them in."""
        return {self._token: "1"}

    def spawn(self, argv: List[str], *, background: bool = False, **popen_kwargs) -> subprocess.Popen:
        """``Popen`` the process already inside the container, with no gap. The token is merged into
        the caller's ``env`` (defaulting to the inherited one) BEFORE the process exists, so no
        descendant can start outside the membership. On Windows the root is created SUSPENDED too:
        a descendant preceding the job assignment would survive terminate/close. ``adopt`` resumes.
        ``background`` puts the root in the host's background priority class, which its whole tree
        inherits: POSIX nice +10 set on the root's new process group right after it exists (argv stays
        the caller's, no fork hook runs in a threaded owner), Windows ``BELOW_NORMAL_PRIORITY_CLASS``.
        macOS gives a nice process no smaller share; there the server goes first by its own class
        (``platform_darwin_abi.go_before_ordinary_work``)."""
        kwargs = dict(popen_kwargs)
        group_kwargs = dict(_pl.subprocess_new_group_kwargs(background=background))
        flags = int(kwargs.pop("creationflags", 0)) | int(group_kwargs.pop("creationflags", 0))
        kwargs.update(group_kwargs)
        env = kwargs.get("env")
        env = dict(os.environ if env is None else env)
        # Explicit child environments must not sever an enclosing run's custody.
        env.update({key: value for key, value in os.environ.items()
                    if key.startswith(CONTAINMENT_ENV_PREFIX)})
        env.pop(_LAUNCHER_AUTHORITY_ENV, None)
        env.pop(_LAUNCHER_REPO_AUTHORITY_ENV, None)
        kwargs["env"] = {**env, **self.containment_env()}
        if _pl.IS_WINDOWS:
            flags |= getattr(subprocess, "CREATE_SUSPENDED", 0x4)
            self._suspended = True
        if flags:
            kwargs["creationflags"] = flags
        try:
            if self._protect_owner and not _pl.IS_WINDOWS:
                from ouroboros.process_lifeline import ProcessLifeline
                self._lifeline = ProcessLifeline()
                self._lifeline.start(self._token)
            if self._watch_overload:
                from ouroboros.process_overload import OverloadWatch
                from ouroboros.test_parallelism import nested_workers
                self._watch = OverloadWatch(self, nested_workers(kwargs["env"]))
            proc = subprocess.Popen(argv, **kwargs)
        except BaseException:
            self.reap()
            raise
        self.root_created = True
        # Knowledge no scan can re-derive: enumeration claims members by READING them, so a root
        # turning nondumpable before the first scan is in no list. `start_new_session` makes it its
        # own group LEADER (pgid == pid); enumerating any OTHER pgid would report bystanders.
        self._root = int(getattr(proc, "pid", 0) or 0)
        pgid = _pl.process_group_id(self._root)
        self._pgid = pgid if pgid and pgid == self._root else 0
        if background:  # the root is still starting: everything it forks from here inherits the group's priority
            _pl.lower_tree_priority(self._root, self._pgid)
        self._start_ticks = _pl._proc_start_ticks(self._root)
        self.adopt(proc)
        try:
            if self._protect_owner or self._watch_overload:
                self._birth = _pl.process_start_time(self._root)
            if self._lifeline is not None:
                self._lifeline.attach(self._root, self._birth, self._pgid, self._start_ticks)
            if self._watch is not None:
                self._watch.start()
        except BaseException:
            self.reap()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.unproven = _joined(self.unproven, "the root did not exit after its reap")
            raise
        return proc

    def adopt(self, proc: subprocess.Popen) -> None:
        """Take custody of a just-spawned process; call right after ``Popen``. A no-op on POSIX: the
        token can only be planted before the process exists, and only ``spawn`` knows the pid and
        the group it planted it into. A ``Popen`` + ``adopt`` caller must merge
        ``containment_env()`` into the env it passes, or nothing is contained."""
        if _pl.IS_WINDOWS:
            self._job = self._adopt_windows(proc)
            if self._job is None:
                self._setup_error = (
                    "the Windows Job Object could not be created, or the pytest root could not "
                    "be assigned to it, so nothing the run spawned would be kernel-held; the "
                    "still-suspended root was terminated rather than resumed uncontained"
                )

    def _adopt_windows(self, proc: subprocess.Popen):
        """Put ``proc`` in a kill-on-close Job Object; return the handle or None. It is created
        suspended so nothing escapes before assignment, never LEFT suspended (a caller waiting on it
        would deadlock), and never resumed uncontained — an unheld root starts descendants that
        survive terminate/close. A failed create/assign kills the root."""
        pid = int(getattr(proc, "pid", 0) or 0)
        job = _pl.create_kill_on_close_job()
        if job is not None and not _pl.assign_pid_to_job(job, pid):
            _pl.close_job(job)
            job = None
        if job is None:
            self._suspended = False
            _pl.force_kill_pid(pid)
            return None
        if self._suspended:
            self._suspended = False
            # If even the resume fails the process is unusable, so tear it down.
            if not _pl.resume_process(pid):
                _pl.terminate_job(job)
                _pl.close_job(job)
                _pl.force_kill_pid(pid)
                return None
        return job

    def _scan(self, token: str, pgid: int, known: "set[int]", kill: bool, since: int = 0
              ) -> "tuple[List[int], List[int], str]":
        """ONE membership scan: ``(still alive, undeterminable, enumeration error)``. ``kill`` is
        true for the single sweep only. ``known`` is carried across scans and only ever GROWS: once
        a pid has been seen as a member, dropping out of a later enumeration proves nothing — that
        is what a member turning unreadable looks like too."""
        members = pids_with_env_marker(token, pgid, since)
        if members is None:
            return [], [], ("the live process table could not be enumerated, so the container "
                            "cannot say whether the tree it spawned is still running")
        me = os.getpid()
        known.update(pid for pid in members if pid != me)
        alive: List[int] = []
        undetermined: List[int] = []
        for pid in sorted(known):
            if pid == me or pid_is_zombie(pid):
                continue  # exited; only its parent's `wait()` frees the table slot
            state = pid_marker_state(pid, token)
            if state == MARKER_MEMBER:
                alive.append(pid)
                if kill:
                    # NOTHING stands between the revalidation above and this signal: any lookup
                    # in that gap is a window for the pid to be recycled onto a stranger.
                    _pl.force_kill_pid(pid)
            elif pgid and _pl.process_group_id(pid) == pgid:
                # The kernel still places it in the container's own group: alive, and a member
                # however its environment reads. Reported, never signalled — a pgid is a borrowed
                # name, so this pid is not proven ours the way a token-bearer is.
                alive.append(pid)
            elif state == MARKER_UNREADABLE:
                undetermined.append(pid)
        return alive, undetermined, ""

    def stop_tree(self, *, memory_stop: bool = False) -> None:
        """Stop this invocation, keeping attribution alive for the final scan."""
        if _pl.IS_WINDOWS:
            if self._job is None:
                return
            if memory_stop and self._job_members is None:
                # TerminateJobObject can empty the list before the processes signal.
                self._job_members = {}
                gap = ""
                try:
                    if _pl.job_members_running(self._job, self._job_members) is None:
                        gap = "a Windows Job member was unreadable before the memory stop"
                except Exception as exc:
                    gap = f"Windows Job unreadable before the memory stop: {exc}"
                self._protection_error = _joined(self._protection_error, gap)
            self._protection_error = _joined(self._protection_error, _pl.terminate_job(self._job))
        elif self._token:
            from ouroboros.process_lifeline import kill_attributed_tree
            kill_attributed_tree(self._token, self._root, self._birth)

    def interrupt_root(self) -> bool:
        """Let a POSIX command export its KeyboardInterrupt result before tree teardown.

        Only the spawned root is interrupted: signalling its workers too can
        interrupt their cleanup. Birth AND token must still match; Windows keeps
        its Job path. A sent signal proves no exit, so the owner still reaps.
        """
        if _pl.IS_WINDOWS or not self._birth or not self._token or self._root <= 1:
            return False
        if _pl.process_start_time(self._root) != self._birth:
            return False
        if pid_marker_state(self._root, self._token) != MARKER_MEMBER:
            return False
        return _pl.signal_pid(self._root, signal.SIGINT)

    def terminate_tree(self, grace: float) -> None:
        """Ask the attributed tree to stop (SIGTERM), waiting up to ``grace`` seconds for it to go.

        A delivered signal is not an exit: ``reap`` still forces and verifies whatever remains.
        Windows has no tree-wide TERM, so its kill-on-close Job in ``reap`` stays the stop there."""
        if _pl.IS_WINDOWS or not self._token:
            return
        from ouroboros.process_lifeline import kill_attributed_tree
        try:
            kill_attributed_tree(self._token, self._root, self._birth, graceful=True)
        except RuntimeError:
            return  # An unenumerable table is reap's failure to report, not a reason to wait.
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            members = pids_with_env_marker(self._token, self._pgid, self._start_ticks)
            if members is not None and all(pid == os.getpid() or pid_is_zombie(pid) for pid in members):
                return
            time.sleep(0.1)

    def reap(self) -> str:
        """Stop protection, reap, and only then release the independent guardian.

        The first call is the answer. It consumes the token, root and group a later scan would
        need, so a later call (the owner's, after ``spawn``'s own) repeats it: an empty rescan of
        nothing is not evidence. A first call that never finished stays unconfirmed, though an
        interrupt while the watch stops still reaches the tree and guardian cleanup below.
        Any text refuses the run; only ``unproven`` says that something of it may still live."""
        if self.unproven is not None:
            return self._answer()
        self.unproven = "the container's first reap did not finish, so nothing is proven gone"
        watch_error = error = ""
        try:
            if self._watch is not None:
                watch, self._watch = self._watch, None
                try:
                    watch_error = watch.stop()  # its stop request can fail even when the final scan succeeds
                except Exception as exc:
                    self._protection_error = _joined(self._protection_error, f"overload watch stop unconfirmed: {exc}")
                finally:  # a watch that could not be joined still says what it had seen
                    self.overload_stop, self.peak_rss_bytes = watch.stopped, watch.peak_bytes
        finally:
            try:
                # A memory-stopped Job gets its final terminate under the handle cleanup in _reap.
                if (self._protect_owner or self._watch_overload) and not (_pl.IS_WINDOWS and self.overload_stop):
                    try:
                        self.stop_tree()
                    except Exception as exc:
                        error = f"contained tree stop unconfirmed: {exc}"
                try:
                    scan = self._reap()
                except Exception as exc:
                    scan = f"container reap unconfirmed: {exc}"
                if self.overload_stop and not _pl.IS_WINDOWS and scan == "" and (watch_error or error):
                    log.warning("POSIX scan confirmed exit after a stop error: %s", _joined(watch_error, error))
                    watch_error = error = ""
                error = _joined(error, scan)
            finally:
                if self._lifeline is not None:
                    lifeline, self._lifeline = self._lifeline, None
                    try:
                        error = _joined(error, lifeline.finish(released=not error))
                    except Exception as exc:
                        error = _joined(error, f"lifeline release unconfirmed: {exc}")
        self.unproven = _joined(self._protection_error, watch_error, error)
        return self._answer()

    def _answer(self) -> str:
        return _joined(str(self.overload_stop or ""), self.unproven)

    def _confirm_memory_job_exit(self, job) -> str:
        """Await the same process handles the watch took, including members since delisted."""
        if self._job_members is None:
            return "Windows Job members were not observed before the memory stop"
        deadline = time.monotonic() + _REAP_DEADLINE_SEC
        running = awaited_remains(lambda _wait: _pl.job_members_running(job, self._job_members), deadline)
        if running is False:
            return ""
        if running is None and time.monotonic() <= deadline:
            return "a Windows Job member was unreadable after the memory stop"
        return f"a Windows Job member did not confirm exit within {_REAP_DEADLINE_SEC:g}s"

    def _reap(self) -> str:
        """SCAN the container; return "" only when nothing of it is left, else why not. Detection,
        not guaranteed teardown. ONE bounded best-effort kill sweep runs first; after it nothing is
        ever signalled again, so a member is targeted at most once and the unavoidable
        exit-then-reuse race is entered once rather than every 50ms for ten seconds. The rest is
        rescanning. A member still alive, or one whose liveness could not be DETERMINED (unreadable
        environment, unenumerable table, a Windows job that will not confirm its own termination),
        fails naming the pids — "cannot tell" is not "gone". Handles are consumed once."""
        if _pl.IS_WINDOWS:
            if self._setup_error:
                return self._setup_error
            job, self._job = self._job, None
            if job is None:
                return "the memory stop had no Windows Job to verify" if self.overload_stop else ""
            # Teardown happens HERE, where a failure can still reach the verdict. Terminate AND
            # close — kill-on-close backstops a termination that did not take.
            if self.overload_stop is None and self._job_members is None:
                return _joined(_pl.terminate_job(job), _pl.close_job(job))
            try:
                error = _pl.terminate_job(job) or self._confirm_memory_job_exit(job)
            except Exception as exc:
                error = f"Windows Job exit unconfirmed: {exc}"
            finally:
                try:
                    if self._job_members is not None:
                        _pl.release_job_members(self._job_members)
                finally:
                    closed = _pl.close_job(job)
            return _joined(error, closed)
        token, self._token = self._token, ""
        root, self._root = self._root, 0
        pgid, self._pgid = self._pgid, 0
        since, self._start_ticks = self._start_ticks, 0
        if self._setup_error or not token:
            return self._setup_error or ("the memory stop had no token to scan" if self.overload_stop else "")
        # Seeded with the spawned root: a member by construction, not by having been read.
        known: "set[int]" = {root} if root > 0 else set()
        deadline = time.monotonic() + _REAP_DEADLINE_SEC
        alive, undetermined, error = self._scan(token, pgid, known, True, since)  # the ONE sweep
        quiet = 0
        while not error:
            quiet = 0 if alive or undetermined else quiet + 1
            if quiet >= _REAP_QUIET_SCANS:
                return ""
            if not quiet and time.monotonic() >= deadline:
                return _containment_leak_reason(alive, undetermined)
            time.sleep(_REAP_SETTLE_SEC)
            alive, undetermined, error = self._scan(token, pgid, known, False, since)
        return error

    def close(self) -> None:
        """Release the container handle. Inert after ``reap``, which closes it itself."""
        if self._lifeline is not None or self._watch is not None:
            self.reap()
        if _pl.IS_WINDOWS and self._job is not None:
            _pl.close_job(self._job)
            self._job = None

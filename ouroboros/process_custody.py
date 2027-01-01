"""Process custody: supervised spawning plus a durable orphan ledger.

``spawn_supervised`` records a child in ``state/process_ledger.jsonl`` after Popen.
Pool workers record themselves under the ledger lock before taking work.
The reaper (server startup + periodic tick) then
kills ledger entries whose owning generation is gone, and only the process a
row proves by its birth (``_recorded_identity``) — never by command-line
class, so a dev instance can never reap a packaged instance's processes (or
vice versa).

Scopes:
  - ``task``:    dies with its owning task; reapable as soon as the task is no
                 longer running (and always across server generations).
  - ``session``: dies with the server generation (session_id mismatch → reap).
  - ``daemon``:  installation-owned processes (e.g. the shared Claudexor daemon)
                 outlive generations — never killed. Skill COMPANIONS also record
                 daemon scope but are the exception: ``reap_orphaned_processes``
                 ends those of an earlier generation.

This module deliberately lives OUTSIDE platform_layer (primitives-only) and
adds no policy to the panic layers it complements (``_active_subprocesses``,
Windows Job Objects).
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import pathlib
import stat
import subprocess
import time
import uuid
from typing import Any, Dict, List, Optional

from ouroboros.platform_layer import (
    IS_LINUX, IS_WINDOWS,
    current_process_group_id,
    kill_process_group_id,
    kill_process_tree,
    pid_is_alive,
    pid_provably_gone,
    process_command,
    process_group_id,
    process_start_date,
    process_start_time,
    process_start_time_legacy,
    still_running,
    subprocess_new_group_kwargs,
    windows_boot_id,
    windows_end_held,
    windows_end_tree,
    windows_tree_asked,
    windows_tree_owed,
)
from ouroboros.process_containment import pid_is_zombie, process_group_has_live_members
from ouroboros.process_identity import birth_identity, same_birth
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

LEDGER_FILENAME = "process_ledger.jsonl"
LIMITED_LEDGER_CAP = 8 * 1024 * 1024  # the most of the ledger the launcher's limited close reads (#5015)
# One ledger generation per server process; recorded into every entry so the
# reaper can tell "mine" from "previous generation" without guessing.
_SESSION_ID = uuid.uuid4().hex
_THIS_PROCESS = uuid.uuid4().hex  # never adopted: a worker shares its server's session, not the handles it holds
_VALID_SCOPES = ("task", "session", "daemon")


def current_custody_session_id() -> str:
    return _SESSION_ID


def adopt_session_id(value: str) -> None:
    """Adopt a parent process's custody session id.

    Workers started with the 'spawn' multiprocessing method (the default on
    macOS/Windows, and forced on Linux by the Terminal-Bench harness) re-import
    this module and would otherwise generate a fresh ``_SESSION_ID``. Every
    process such a worker records (its task/session-scoped services, executor
    children, local model server) would then look like a *foreign generation*
    to the server's periodic reaper — which kills task- and session-scoped
    foreign entries — so a still-running task's services get SIGKILLed at the
    next reap tick. The worker entrypoint calls this with the server's id.

    The id is passed as a spawn ARGUMENT, never via ambient env: an env var
    would survive ``server_control.restart_current_process`` (which hands the
    server over with ``os.environ.copy()``: exec on POSIX, spawn on Windows),
    making a freshly restarted server adopt the dead generation's id and treat
    leftover processes as same-session survivors — the inverse leak. A spawn
    arg survives neither transfer.
    """
    global _SESSION_ID
    v = str(value or "").strip()
    if v:
        _SESSION_ID = v


def ledger_path(drive_root: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / LEDGER_FILENAME


def _cmd_sha256(cmd: Any) -> str:
    try:
        if isinstance(cmd, (list, tuple)):
            text = "\0".join(str(part) for part in cmd)
        else:
            text = str(cmd or "")
        return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
    except Exception:
        return ""


def _live_cmd_sha256(pid: int) -> str:
    command = process_command(pid)
    if not command:
        return ""
    return hashlib.sha256(command.encode("utf-8", errors="replace")).hexdigest()


def process_fingerprint(pid: int, cmd: Any = None) -> Dict[str, str]:
    """The measured birth (``start_time_boot``) and command of a live PID, as custody rows record them.

    ``start_time`` stays the date an older release compares: rolled back, it strikes every row it cannot match off its
    ledger and leaves the process running. The live command line comes first: the argv we passed may differ from it."""
    legacy, birth = process_start_time_legacy(pid), process_start_time(pid)
    return {"start_time": legacy, **({"start_time_boot": birth} if birth and birth != legacy else {}),
            "cmd_sha256": _live_cmd_sha256(pid) or (_cmd_sha256(cmd) if cmd else "")}


def record_process(
    drive_root: pathlib.Path,
    *,
    pid: int,
    cmd: Any,
    purpose: str,
    scope: str,
    owner_task_id: str = "",
    reap_process_group: bool = True,
    scope_marker: str = "",
    lock_timeout_sec: Optional[float] = None,
) -> Dict[str, Any]:
    """Record a child just after Popen. Self-registration must hold the lock: a concurrent rewrite could lose the row.

    A marked launch records the leader's ``scope_birth`` for owned stop wherever the leader went.
    ``kernel_birth`` supplements the fingerprint for singleton task reads; for ``launch_custody._kept_row``
    ``_kept_leaders`` uses it to identify a kept leader for worker spares and Panic. Empty means unreadable."""
    if scope not in _VALID_SCOPES:
        raise ValueError(f"process custody scope must be one of {_VALID_SCOPES}, got {scope!r}")
    from ouroboros.install_identity import require_owned_root

    drive_root = require_owned_root(drive_root)
    try:
        pgid = process_group_id(pid)
    except Exception:
        pgid = 0
    entry = {
        "ts": utc_now_iso(),
        "pid": int(pid),
        "pgid": int(pid) if reap_process_group and pgid == pid else 0,  # a group it does not lead is its parent's
        "fingerprint": process_fingerprint(pid, cmd),
        "purpose": str(purpose or "")[:200],
        "scope": scope,
        "owner_task": str(owner_task_id or ""),
        "session_id": _SESSION_ID,
    }
    if scope_marker:
        from ouroboros.process_census import birth_text

        entry.update(scope_marker=str(scope_marker), scope_birth=birth_text(pid))
    from ouroboros.launch_custody import _fingerprint_birth, _kept_row, _singleton_task_row

    if (singleton := _singleton_task_row(entry)) or _kept_row(entry):
        from ouroboros.process_identity import process_kernel_birth

        measured = _fingerprint_birth(entry, at_spawn=True) if singleton else None
        entry["kernel_birth"] = measured or process_kernel_birth(pid) or ""
    outcome = {}
    options = {} if lock_timeout_sec is None else {"lock_timeout_sec": lock_timeout_sec, "outcome": outcome}
    if not append_jsonl(ledger_path(drive_root), entry, ensure_record_boundary=True,
                        require_lock=pid == os.getpid(), **options):
        reason = outcome.get("lock_refusal")
        raise OSError("process custody record could not be written" + (f": {reason}" if reason else ""))
    from ouroboros.owned_shutdown import record_ledgered_process

    # The ledger stays the reaper's custody; the installation's ownership set names the row too. A kept launch
    # outlives its worker, and only the set hands it to the stops that end it then: unnamed there, it is no kept
    # service (``spawn_supervised`` ends it with its own handle before anything is promised).
    if not record_ledgered_process(drive_root, entry):
        if _kept_row(entry):
            raise OSError("this kept service could not enter the installation's ownership set, so nothing would "
                          "stop it once its worker exits")
        log.warning("process %s (%s) is ledgered but not in the ownership set", pid, purpose)
    return entry


def spawn_supervised(
    cmd: Any,
    *,
    drive_root: pathlib.Path,
    purpose: str,
    scope: str,
    owner_task_id: str = "",
    new_process_group: bool = True,
    on_spawn: Any = None,
    scope_marker: str = "",
    contain: Any = None,
    **popen_kwargs: Any,
) -> subprocess.Popen:
    """Popen + durable custody record (the single supervised chokepoint).

    The record is written right after ``Popen`` returns, so a spawner that dies
    any time later cannot orphan the child invisibly (the reaper finds it in the
    ledger); a hard kill INSIDE that spawn-to-record window is the disclosed
    residual — such a child is unledgered and the reaper cannot see it.
    ``on_spawn`` publishes the Popen into its existing owner before custody I/O;
    it must not wait or persist. Callback failure follows normal spawn cleanup.
    The returned Popen retains its exact durable row as ``_ouroboros_custody``;
    ``_ouroboros_scope_marker`` names its launch before that row exists.
    ``contain`` (``contained_popen``): on POSIX the exited leader keeps its number, and so proves its group, until the
    owner lets go. Windows starts it as ever.
    """
    from ouroboros.install_identity import require_owned_root

    drive_root = require_owned_root(drive_root)  # refuse before handoff or spawn
    if new_process_group:
        merged = dict(subprocess_new_group_kwargs())
        merged.update(popen_kwargs)
        popen_kwargs = merged
    from ouroboros.owner_pause import operation_start

    from ouroboros.tool_custody import external_handoff
    confirmed = external_handoff("supervised_process")
    proc, start, whole = None, subprocess.Popen, None
    if contain is not None and not IS_WINDOWS:
        start = functools.partial(contain, start)
    try:
        with operation_start():
            proc = start(cmd, **popen_kwargs)  # noqa: S603 — callers pass vetted argv lists
    except BaseException:
        if proc is None:
            confirmed()
        raise
    try:
        if scope_marker:
            proc._ouroboros_scope_marker = scope_marker
        if on_spawn is not None:
            on_spawn(proc)
        proc._ouroboros_custody = record_process(
            drive_root,
            pid=proc.pid,
            cmd=cmd,
            purpose=purpose,
            scope=scope,
            owner_task_id=owner_task_id,
            scope_marker=scope_marker,
        )
    except Exception as exc:
        log.warning("process custody record failed for pid %s (%s)", proc.pid, purpose, exc_info=True)
        if IS_WINDOWS:  # by birth: ``taskkill /T`` would follow the new PID to another program's child
            whole = windows_end_held(proc, force=True)
        else:
            kill_process_tree(proc)
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        ended = proc.poll() is not None and whole is not False  # a tree not seen to end may still write
        if ended:
            confirmed()
        # The caller's report names why and whether its own handle ended the process, on Windows with its tree.
        raise RuntimeError(f"spawned process could not enter durable custody: {exc}"
                           + ("" if ended else "; its end is not confirmed")) from exc
    confirmed()
    return proc


def _recorded_identity(entry: Dict[str, Any]) -> tuple[Optional[bool], Dict[str, str], List[str]]:
    """Whether the process now at a row's PID is the recorded one: True, False or None (cannot tell); with what was
    measured and what of it differs.

    Two validated births of one kind settle it alone: an ``exec`` changes the command, never the birth. A row an older
    release wrote on a Mac holds only ``ps``'s date, and ticks without a boot id come round again after a reboot. Such a
    birth needs the command beside it, to prove the process as much as to refute it. ``ps`` spells the date in the
    asker's language and zone, so it is compared in this process's spelling and in the plain one; another process is
    told only where a date was recorded, both spellings were read, and neither the date nor the command agrees."""
    pid = int(entry.get("pid") or 0)
    recorded = entry.get("fingerprint") if isinstance(entry.get("fingerprint"), dict) else {}
    birth, date, command = (str(recorded.get(key) or "") for key in ("start_time_boot", "start_time", "cmd_sha256"))
    birth = str(entry.get("kernel_birth") or "") or birth
    live = process_start_time(pid) if birth or date else ""
    if not live:
        return None, {}, []
    same, measured = same_birth(live, birth or date), {"start_time": live}
    if same is False or same and birth_identity(live)[0] != "ticks":
        return same, measured, [] if same else ["start_time"]
    dates = () if birth or birth_identity(date) else (process_start_time_legacy(pid), process_start_date(pid))
    measured["cmd_sha256"] = _live_cmd_sha256(pid)
    if not command or not measured["cmd_sha256"]:
        return None, measured, []
    dated, commanded = bool(same or live in (birth, date) or date in dates), command == measured["cmd_sha256"]
    if not dated and not commanded and dates and all(dates):
        return False, measured, ["start_time", "cmd_sha256"]
    return True if dated and commanded else None, measured, []


def process_fingerprint_matches(entry: Dict[str, Any], *, require_measured: bool = False) -> bool:
    """Prove a captured process identity using the custody owner's matching rules."""
    return _fingerprint_matches(entry, require_measured=require_measured)


def _fingerprint_matches(entry: Dict[str, Any], *, require_measured: bool = False) -> bool:
    """The live process at the row's PID is the recorded one or, without ``require_measured``, may still be.

    Sparing a process and keeping its row may rest on "cannot tell". A signal never does: it asks ``require_measured``."""
    pid = int(entry.get("pid") or 0)
    # Absence comes first: asked whether a gone PID is a zombie, macOS has no kernel record and starts ``ps``.
    if pid <= 0 or (not pid_is_alive(pid) and (not IS_WINDOWS or pid_provably_gone(pid))) or pid_is_zombie(pid):
        return False  # Windows: an open refused for a reason nobody knows is not an exit
    same = _recorded_identity(entry)[0]
    return same is True or (same is None and not require_measured)


def measured_identity_mismatch(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Positive evidence that another process holds the row's PID now; empty for the recorded one, for a PID nobody
    holds and for whatever could not be told. One that exited and is not reaped yet still has its birth, so the group
    it led is no more the row's; its command is gone and tells nothing."""
    pid = int(entry.get("pid") or 0)
    if pid <= 0 or not pid_is_alive(pid):
        return {}
    same, measured, mismatches = _recorded_identity(entry)
    if same is not False or ("cmd_sha256" in mismatches and pid_is_zombie(pid)):
        return {}
    return {"recorded": entry.get("fingerprint"), "measured": measured, "mismatches": mismatches}


def record_not_ours(drive_root: Any, entry: Dict[str, Any], evidence: Dict[str, Any], *,
                    lock_timeout_sec: float = 2.0) -> bool:
    """Persist the measured refutation before retiring its ownership record.

    A failed write keeps the record (``False``); the caller's removal is conditional
    and spares a newer registration of the same PID.
    """
    return append_jsonl(pathlib.Path(drive_root) / "logs" / "supervisor.jsonl", {
        "ts": utc_now_iso(), "type": "process_not_ours", "outcome": "not_ours",
        "pid": entry.get("pid"), "pgid": entry.get("pgid"), "purpose": entry.get("purpose"),
        "record_id": entry.get("record_id") or custody_record_id(entry), **evidence,
    }, lock_timeout_sec=lock_timeout_sec)


# Rows a measured launch stop may end by their own marker: services and a memory-gated foreground command.
# Deliberately not the retention set of ``launch_custody._KEPT_PURPOSES``: a foreground command's row is
# its own record's, retired with the command.
_LAUNCH_PURPOSES = ("service:", "workspace_service:", "foreground_command:")


def _led_group(entry: Dict[str, Any]) -> int:
    """Only a leader can name its group. Old worker rows can name the server's group.
    On Linux even a recorded worker leader is stopped through descriptors alone."""
    pid = int(entry.get("pid") or 0)
    return pid if pid == int(entry.get("pgid") or 0) and not (IS_LINUX and str(entry.get("purpose")).startswith("worker:")) else 0


def _service_group_survives_leader(entry: Dict[str, Any]) -> bool:
    """Keep dead/unknown-leader evidence; a measured foreign leader refutes the group."""
    purpose = str(entry.get("purpose") or "")
    return bool(
        (purpose.startswith(_LAUNCH_PURPOSES) or purpose == "maintenance")
        and str(entry.get("scope") or "") in {"task", "session"}
        and (group := _led_group(entry)) > 0
        and not measured_identity_mismatch(entry)
        and process_group_has_live_members(group)
    )


def recorded_tree_owed(entry: Dict[str, Any]) -> bool:
    """Windows: the row's process may have exited, but this server asked for its tree and has not seen that end whole.
    The open handle still keeps its number (``windows_tree_owed``)."""
    return windows_tree_owed(int(entry.get("pid") or 0)) and _recorded_identity(entry)[0] is True


def tree_left_unended(entry: Dict[str, Any]) -> bool:
    """Windows: a stop asked for this launch's tree and nobody has seen it end whole (``held_launches.note_met_leader``).
    It holds the launch and gives no right to signal. The process that said so answers by the handles it still holds.
    To any other the note stays true until the computer starts again, by Windows' own count of its starts
    (``windows_boot_id``) and never by a clock or an age; a count it does not tell ends nothing."""
    note = entry.get("exit_unmeasured") if IS_WINDOWS else None
    if not note:
        return False
    boot, by = (note.get("boot"), note.get("by")) if isinstance(note, dict) else (0, "")
    if by == _THIS_PROCESS:
        return windows_tree_owed(int(entry.get("pid") or 0))
    return not boot or windows_boot_id() in (0, boot)


def trees_left(custody: Any) -> Dict[tuple, Dict[str, Any]]:
    """``tree_left_unended`` over one read of custody (``launch_custody.read_custody``), by custody key: this drive's rows,
    and the ownership set's copies, which alone name a launch of another drive or a note no stop could lock in."""
    copies = (record.get("ledger_entry") for record in custody.records or ())
    return {custody_key(row): row for row in [*custody.rows, *copies] if isinstance(row, dict) and tree_left_unended(row)}


def recorded_alive(entry: Dict[str, Any]) -> bool:
    """What an unmarked row names may still run: its process, what that started, or a service group whose leader is gone."""
    return (_fingerprint_matches(entry) or _service_group_survives_leader(entry) or recorded_tree_owed(entry)
            or tree_left_unended(entry))


def signal_recorded(entry: Dict[str, Any], retained: Any = (), *, at_once: bool = False, wait: float = 2.0,
                    before: Any = None) -> bool:
    """Request the forced end of what one unmarked row names: its process, proven by birth, with the group it leads,
    or, where that group takes no signal, with all below it, each by its own birth (``kill_measured_tree``).
    False: it is not proven and nothing was signalled (once that process is gone, its number may lead another program's
    group), the system took no signal for it, or its Windows tree did not end whole. ``retained``: installation daemon
    roots, spared with their descendants. ``at_once`` (Panic): a Windows root is asked before its children are read, and
    nobody waits; ``wait`` and ``before`` are ``windows_end_tree``'s otherwise."""
    from ouroboros.platform_layer import kill_pid_tree

    pid, group, spared = int(entry.get("pid") or 0), _led_group(entry), {"exclude_pids": set(retained)} if retained else {}
    birth = "" if IS_WINDOWS else process_start_time(pid)  # read first: the proof that follows is of its bearer
    if not _fingerprint_matches(entry, require_measured=True) and not recorded_tree_owed(entry):
        return False
    if IS_WINDOWS:
        same, measured, _ = _recorded_identity(entry)
        return same is True and windows_end_tree(pid, measured["start_time"], retained, wait=0.0 if at_once else wait,
                                                 force=at_once, before=(lambda: True) if at_once else before)
    sent = bool(group) and kill_process_group_id(group, **spared) is not False
    if not sent or (retained and pid_is_alive(pid)):  # a spared root in that group refuses it whole: the others by PID
        sent = kill_pid_tree(pid, **spared, birth=birth) is not False or sent
    return sent


def _instance(entry: Dict[str, Any]) -> str:
    """The id of the one process an unmarked row was written for: a PID passes on, this does not."""
    named = [entry.get(key) for key in ("pid", "purpose", "session_id", "fingerprint")]
    return hashlib.sha256(json.dumps(named, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:32]


def without_superseded(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """``rows`` without the unmarked ones a stop has since recorded as launches (``measured_row``)."""
    launches = {str(row.get("instance")) for row in rows if row.get("instance")}
    return rows if not launches else [row for row in rows if custody_key(row)[0] == "launch" or _instance(row) not in launches]


def custody_key(entry: Dict[str, Any]) -> tuple:
    """The one key both custody stores keep a ledger row under: a launch's own marker
    (``record_process(scope_marker=...)``), an older row's ``instance`` (``held_launches``),
    else the row's PID. A launch's obligation lasts until
    its own stop settles it, so a later process given its leader's PID is another key and neither
    replaces nor settles it; an unmarked row keeps the PID key it always had. Storage and reach
    only: measured pid and birth still decide every signal."""
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX, is_launch_marker

    pid = int(entry.get("pid") or 0)
    marker = str(entry.get("scope_marker") or "")
    name = marker[len(LAUNCH_SCOPE_PREFIX):] if is_launch_marker(marker) else str(entry.get("instance") or "")
    return ("launch", name) if pid > 0 and name else ("pid", pid)


def custody_record_id(entry: Dict[str, Any]) -> str:
    """The ownership set's id of a ledger row: ``launch-<hex>``, or ``pid-<pid>`` for an unmarked row."""
    kind, value = custody_key(entry)
    return f"{kind}-{value}"


def _ledger_bytes(drive_root: pathlib.Path, cap: int = -1) -> bytes:
    """The ledger's bytes without waiting: a regular file (no FIFO) of ``cap`` bytes at most, else OSError (#5015)."""
    with open(ledger_path(drive_root), "rb", opener=lambda n, f: os.open(n, f | getattr(os, "O_NONBLOCK", 0))) as file:
        if not stat.S_ISREG(os.fstat(file.fileno()).st_mode):
            raise OSError("the process ledger is not a regular file")
        if len(snapshot := file.read(cap + 1 if cap >= 0 else -1)) > cap >= 0:  # read first, whatever the cap
            raise OSError(f"the process ledger exceeds {cap} bytes")
    return snapshot


def _read_ledger_records(
    drive_root: pathlib.Path, *, strict: bool, cap: int = -1, snapshot: bytes | None = None
) -> tuple[bool, List[Dict[str, Any]], bytes]:
    """Latest row per custody key and its exact bytes, optionally already read from a confined descriptor."""
    try:
        snapshot = _ledger_bytes(drive_root, cap) if snapshot is None else snapshot
    except FileNotFoundError:
        return not (strict and ledger_path(drive_root).is_symlink()), [], b""
    except OSError:
        return False, [], b""
    entries: List[Dict[str, Any]] = []
    try:
        # Match the compactor's physical JSONL boundaries. Unicode separators
        # inside JSON strings are payload bytes, not new ledger records.
        for raw_line in snapshot.splitlines():
            line = raw_line.decode("utf-8", errors="strict" if strict else "replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                if strict:
                    return False, [], snapshot
                continue
            if not isinstance(obj, dict) or not obj.get("pid"):
                if strict:
                    return False, [], snapshot
                continue
            entries.append(obj)
    except UnicodeError:
        return False, [], snapshot
    # Last record per key wins: a launch's later row (what its stop still owes) replaces its own
    # older one; an unmarked PID re-registered by a newer spawn replaces the older spawn's.
    by_key: Dict[tuple, Dict[str, Any]] = {}
    for entry in entries:
        try:
            by_key[custody_key(entry)] = entry
        except (TypeError, ValueError):
            if strict:
                return False, [], snapshot
            continue
    by_key.pop(("pid", 0), None)
    return True, without_superseded(list(by_key.values())), snapshot


def _read_ledger_strict(drive_root: pathlib.Path) -> tuple[bool, List[Dict[str, Any]]]:
    return _read_ledger_records(drive_root, strict=True)[:2]


def _read_ledger(drive_root: pathlib.Path) -> List[Dict[str, Any]]:
    return _read_ledger_records(drive_root, strict=False)[1]


def stop_recorded_companions(drive_root: pathlib.Path, log, *, earlier: bool = False, bounded: bool = False) -> List[int]:
    """End this installation's companions by their ledger rows, each only where its birth proves it, with the group it
    leads (``signal_recorded``): never a PID or a port some other file names. One that cannot be proven is named in one
    ``log`` line and left running. The launcher's every close and Panic use it, waiting for nothing; ``earlier`` is a
    server's start, which ends what an earlier server left and sees it gone, since its own companions take that place.
    The ledger is read without waiting, one regular file, ``bounded`` within ``LIMITED_LEDGER_CAP`` (#5015)."""
    readable, rows, _ = _read_ledger_records(pathlib.Path(drive_root), strict=False, cap=LIMITED_LEDGER_CAP if bounded else -1)
    if not readable:
        log.warning("Companions left running, if any: the process ledger that names them cannot be read")
    rows = [row for row in rows if str(row.get("purpose") or "").startswith("companion:") and _fingerprint_matches(row)
            and not (earlier and str(row.get("session_id") or "") == _SESSION_ID)]
    asked = [row for row in rows if signal_recorded(row)]
    deadline = time.monotonic() + (_REAP_CONFIRM_SEC if earlier else 0.0)
    while any(map(_fingerprint_matches, asked)) and time.monotonic() < deadline:
        time.sleep(0.05)
    still = list(filter(_fingerprint_matches, asked))
    for said, named in (("stopped", [r for r in asked if r not in still]), ("asked to end, not seen to", still),
                        ("left running, not proven this installation's own", [r for r in rows if r not in asked])):
        if named:
            log.warning("Companions %s: %s", said, "; ".join(f"{row['purpose']} pid={row['pid']}" for row in named))
    return [int(row["pid"]) for row in asked]


def _rewrite_ledger(
    drive_root: pathlib.Path, entries: List[Dict[str, Any]], *,
    previous: Optional[bytes] = None, settled: Any = (),
) -> None:
    """Compact only the observed prefix, preserving concurrent and opaque bytes.

    ``previous=None`` is the explicit replacement form used by isolated fixtures.
    Lifecycle callers pass their raw read snapshot, not the deduplicated view.
    If another rewrite changed that prefix, defer to a fresh sweep. Signals and
    waits stay outside this short transaction so new spawns can enter custody.
    A key whose rows it drops leaves the ownership set once the lock is released, only
    while the set still holds one of those exact rows: a row appended for the key in
    between (a launch's late owed identities) keeps its record. ``settled``: the rows this
    sweep closes; what a pass of its own appended (``settle_launch``) goes with its launch while the launch's last
    row is still that row, and so does a launch only the set named, which has no line to drop. A pass appends under a
    launch's key alone: a PID row that came since is a new registration and stays, however equal to the one judged.
    """
    path = ledger_path(drive_root)
    dropped: List[Dict[str, Any]] = []
    try:
        from ouroboros.utils import jsonl_append_lock_path, replace_atomic
        from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

        lock_path = jsonl_append_lock_path(path)
        lock_fd = acquire_exclusive_file_lock(lock_path, timeout_sec=2.0, stale_sec=10.0, owner_aware_stale=True)
        if lock_fd is None:
            from ouroboros.platform_lock_stamp import stamped_pid
            log.warning("process ledger rewrite skipped: append lock unavailable (stamp_pid=%s)", stamped_pid(lock_path))
            return
        try:
            observed: Dict[tuple, List[Dict[str, Any]]] = {}
            named: set = set()
            if previous is None:
                payload = "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries).encode("utf-8")
            else:
                current = path.read_bytes() if path.exists() else b""
                if not current.startswith(previous):
                    return
                survivors = {custody_key(entry): entry for entry in entries}
                kept = []
                for line in reversed(previous.splitlines(keepends=True)):
                    row, key = _ledger_line(line)
                    if key is None:
                        kept.append(line)  # unparseable rows remain literal bytes, never deletion authority
                        continue
                    observed.setdefault(key, []).append(row)
                    if survivors.pop(key, None) == row:  # only the last observed row of a key can survive
                        kept.append(line)
                        named.add(key)
                tail = [(line, *_ledger_line(line)) for line in current[len(previous):].splitlines(keepends=True)]
                last = {key: row for _line, row, key in tail if key}
                ended = {key for row in settled if (key := custody_key(row))[0] == "launch" and last.get(key) == row}
                for _line, row, key in tail:
                    if key in ended:
                        observed.setdefault(key, []).append(row)
                named.update(last.keys() - ended)
                payload = b"".join(reversed(kept)) + b"".join(line for line, _row, key in tail if key not in ended)
                for row in settled:
                    if row and custody_key(row) not in named:
                        observed.setdefault(custody_key(row), []).append(row)
                if payload == current:
                    payload = None  # nothing to compact: an absent ledger stays absent
            if payload is not None:
                tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
                tmp.write_bytes(payload)
                replace_atomic(tmp, path)
            dropped = [row for key, rows in observed.items() if key not in named for row in rows]
        finally:
            release_exclusive_file_lock(lock_path, lock_fd)
    except Exception:
        log.debug("process ledger rewrite failed", exc_info=True)
    if dropped:
        from ouroboros.owned_shutdown import forget_ledgered_rows

        forget_ledgered_rows(drive_root, dropped)  # the ledger's close path is the set's too


def _ledger_line(line: bytes) -> tuple:
    """One ledger line's row and custody key; ``(None, None)`` for bytes that name no row."""
    try:
        row = json.loads(line)
        key = custody_key(row) if isinstance(row, dict) and row.get("pid") else None
    except (TypeError, ValueError, UnicodeError):
        return None, None
    return (row, key) if key and key != ("pid", 0) else (None, None)


# A spawner names itself to the Python entrypoints it launches, in the child's
# own env and never in its os.environ. A bare container server is PID 1, and
# PID 1 also adopts orphans, so a child's parent PID alone cannot tell a live
# spawner from an adoption.
PARENT_PID_ENV = "OUROBOROS_PARENT_PID"


def lifeline_parent_env() -> Dict[str, str]:
    """Overlay this LAST onto a child env so no manifest or leftover names another parent."""
    return {PARENT_PID_ENV: str(os.getpid())}


def _orphaned_at_start(ppid: int) -> bool:
    """True when the spawner was gone before the lifeline started.

    A ``multiprocessing`` child ignores the env: PID 1 is its live spawner only
    as its own multiprocessing parent under spawn/fork. A forkserver child's
    ppid is the forkserver, so PID 1 there is always an adoption. A plain child
    whose spawner named itself must still have that parent (an import-delay
    reparent to a subreaper included); a legacy spawner names nobody and keeps
    the old ``ppid <= 1`` refusal. Anything unreadable keeps that refusal too.
    """
    try:
        import multiprocessing

        parent = multiprocessing.parent_process()
        if parent is not None:
            if ppid != 1:
                return ppid <= 0
            method = getattr(type(multiprocessing.current_process()), "_start_method", None)
            return not (parent.pid == 1 and method in ("spawn", "fork"))
        named = os.environ.get(PARENT_PID_ENV)
        return (ppid <= 0 or ppid != int(named)) if named else ppid <= 1
    except Exception:
        return ppid <= 1


def _multiprocessing_parent_sentinel() -> Optional[int]:
    """The spawner's sentinel fd inside a ``multiprocessing`` child, else None.

    Every start method hands the child the read end of a pipe whose only write
    end lives in the process that called ``Process.start()`` and stays open for
    the child's lifetime (``popen_fork``/``popen_spawn_posix`` keep it in the
    Popen finalizer; ``popen_forkserver`` dups one exactly "as a sentinel of the
    parent process used by the child"). EOF therefore means the SPAWNER died,
    under forkserver included -- there the ppid is the forkserver, which
    outlives a dead supervisor for as long as any worker holds its alive pipe.
    """
    try:
        import multiprocessing

        parent = multiprocessing.parent_process()
        return None if parent is None else int(parent.sentinel)
    except Exception:
        return None


def start_parent_lifeline(*, poll_sec: float = 5.0, label: str = "", stop_socket=None, before_exit=None) -> None:
    """Daemon watchdog: group-suicide when the spawning parent dies (POSIX).

    For OUR python entrypoints only (workers, extension runner, claude child):
    when the parent dies the child would otherwise keep burning CPU/budget
    invisibly. Inside a ``multiprocessing`` child the watched parent is the
    spawner's sentinel (EOF on its death under fork, spawn and forkserver
    alike); a plain subprocess falls back to its ppid, which changes when the
    parent dies (orphans go to init/launchd or the nearest subreaper). A ppid
    change still fires inside a multiprocessing child too: under forkserver it
    means the forkserver died, and nobody is left to tell the supervisor how
    this worker ends. Arbitrary-argv services and skills cannot get a watchdog
    injected -- they are covered by the ledger + reaper instead.
    """
    if os.name == "nt" and stop_socket is None:
        return  # ordinary Windows children are covered by Job Objects

    import threading
    import time as _time
    from multiprocessing.connection import wait as _mp_wait

    def _suicide(ready=()) -> None:
        try:
            # EOF/parent death is ordinary lifetime cleanup, not owner Panic:
            # it must preserve installation daemons in their separate groups.
            emergency = stop_socket is not None and stop_socket in ready and stop_socket.recv(1) == b"!"
            if emergency and before_exit is not None:
                # Callback imports, locks and even a stuck Popen cannot hold
                # this watchdog. All local owners get a bounded request chance.
                request = threading.Thread(target=before_exit, daemon=True)
                request.start()
                request.join(timeout=0.5)
        finally:
            try:
                # No imports, logging handlers, descendant scans or persistence
                # between the callback deadline and hard exit. Our own live
                # session leader is positive identity, not a guessed PID/group.
                if current_process_group_id() == os.getpid():
                    kill_process_group_id(os.getpid())
            finally:
                os._exit(1)

    initial_ppid = os.getppid()
    orphaned = _orphaned_at_start(initial_ppid)
    sentinel = _multiprocessing_parent_sentinel()
    watched = ([sentinel] if sentinel is not None else []) + ([stop_socket] if stop_socket is not None else [])
    ready = []
    try:
        ready = _mp_wait(watched, timeout=0) if watched else []
        died_early = orphaned or bool(ready)
    except Exception:
        sentinel, died_early = None, orphaned
    if died_early:
        # The parent died before we even got here (import-delay race after an
        # abrupt supervisor kill). These entrypoints are always spawned by a
        # live Ouroboros parent, so an orphan at startup is already a leak.
        _suicide(ready)
        return

    def _watch() -> None:
        nonlocal sentinel
        while True:
            if sentinel is None:
                ready = _mp_wait([stop_socket], timeout=poll_sec) if stop_socket is not None else []
                if ready:
                    _suicide(ready)
                else:
                    _time.sleep(poll_sec)
            else:
                try:
                    ready = _mp_wait(watched, timeout=poll_sec)
                except Exception:
                    # An unusable sentinel (closed fd) must not kill a live
                    # task: degrade to the ppid watch rather than guess.
                    sentinel, ready = None, []
                if ready:
                    _suicide(ready)
            if os.getppid() != initial_ppid:
                _suicide()

    threading.Thread(target=_watch, daemon=True, name=f"parent-lifeline-{label or 'child'}").start()


def live_kept_service_pids(drive_root: pathlib.Path) -> "set[int]":
    """PIDs of still-alive, deliberately-kept (session-scope) services a worker kill spares.

    Used by the cancel/hard-timeout and idle-retirement worker kills to spare
    ``keep_alive`` / ``service_teardown=keep`` services that are children of the
    worker: tree-killing the worker would otherwise destroy services a verifier or
    the owner still needs, even though the keep contract says they outlive the task.
    This drive's own ledger keeps its rule (``_ledger_kept_pids``); a kept launch the
    ownership set names that this rule leaves out (a forked task's) is spared by its
    leader's recorded kernel birth (``launch_custody.kept_service_spare``). Never stop authority.
    """
    from ouroboros.launch_custody import kept_service_spare

    return kept_service_spare(drive_root).pids


def _ledger_kept_pids(drive_root: pathlib.Path) -> "set[int]":
    """The live, fingerprint-matching session-scoped service rows of ``drive_root``'s own ledger."""
    pids: set[int] = set()
    try:
        for entry in _read_ledger(pathlib.Path(drive_root)):
            if str(entry.get("scope") or "") != "session":
                continue
            # Both the in-process service path (purpose "service:<name>") and the
            # local-executor path (purpose "workspace_service:<name>") record
            # deliberately-kept services; spare both.
            if not str(entry.get("purpose") or "").startswith(("service:", "workspace_service:")):
                continue
            if not _fingerprint_matches(entry):
                continue
            pid = int(entry.get("pid") or 0)
            if pid > 0:
                pids.add(pid)
    except Exception:
        return pids
    return pids


def live_daemon_root_pids(
    drive_root: pathlib.Path, *, retained_purposes: Optional[set[str]] = None,
    purposes: Optional[set[str]] = None, strict: bool = False, cap: int = -1,
) -> "set[int]":
    """PIDs of still-alive installation-owned (``daemon``-scope) ledger roots.

    Used by every worker tree-kill to spare a process whose lifetime belongs to
    the installation, not to the worker that happened to spawn it: the shared
    Claudexor daemon is such a root when a task worker was the first to need it,
    and its paid runs outlive that worker and the server generation alike. Only
    live, fingerprint-matching ``daemon`` rows qualify; ``kill_pid_tree`` spares
    an excluded pid together with its own descendants, so the delegated harness
    runs under the daemon survive too. Sparing is the safe direction — a row the
    reaper would keep is a row a worker teardown must not kill. Lifecycle admission
    may restrict ``purposes`` and require a readable ledger with ``strict=True`` (of ``cap`` bytes at most);
    absence is empty, corruption is unknown. Neither form grants signal authority.
    """
    pids: set[int] = set()
    try:
        if strict:
            readable, entries = _read_ledger_records(pathlib.Path(drive_root), strict=True, cap=cap)[:2]
            if not readable:
                raise OSError("process custody ledger is unreadable or corrupt")
        else:
            entries = _read_ledger(pathlib.Path(drive_root))
        for entry in entries:
            if purposes is not None and entry.get("purpose") not in purposes:
                continue
            retained = entry.get("purpose") in (retained_purposes or set())
            if (entry.get("scope") != "daemon" and not retained) or not _fingerprint_matches(entry):
                continue
            pid = int(entry.get("pid") or 0)
            if pid > 0:
                pids.add(pid)
    except Exception:
        if strict:
            raise
        return pids
    return pids


def spared_daemon_roots(drive_root: Any) -> "Optional[set[int]]":
    """Live installation-daemon roots an owned stop never reaches through a parent chain.

    The installation of ``drive_root`` (a child drive maps to its parent), read strictly:
    ``None`` when its ledger is missing or cannot be read, so the caller holds what only a
    parent chain reaches instead of guessing that no daemon root is among it."""
    try:
        from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
        from ouroboros.owned_shutdown import installation_root

        root = installation_root(drive_root)
        if not ledger_path(root).exists():
            return None
        return live_daemon_root_pids(root, retained_purposes={CUSTODY_PURPOSE}, strict=True)
    except Exception:
        return None


def _owned_service_row(entry: Dict[str, Any]) -> bool:
    """A service launch that recorded its own identity (``record_process(scope_marker=...)``): its stop
    ends by that identity (``process_scope.end_owned_processes``). A maintenance child's the same, and
    an older row's once its leader was measured (``measured_row``); an ``instance`` without that birth
    (``note_met_leader``) keeps the stop of an unmarked row. The
    marker alone makes a launch: a leader birth the registration could not read only withholds the
    leader's own signal authority (``process_scope._unmeasured_leaders``), never its marker's reach."""
    from ouroboros.process_census import is_launch_marker

    purpose = str(entry.get("purpose") or "")
    return (not IS_WINDOWS and (purpose == "maintenance" or purpose.startswith(_LAUNCH_PURPOSES))
            and (is_launch_marker(str(entry.get("scope_marker") or "")) or bool(entry.get("instance") and entry.get("scope_birth"))))


def _launch_target(entry: Dict[str, Any], copy: Any = ()) -> Dict[str, Any]:
    """``copy``: what the launch's ownership copy names, folded in like a pending copy: held unless the row names it."""
    from ouroboros.process_census import launch_token

    pid, birth = int(entry.get("pid") or 0), str(entry.get("scope_birth") or "")
    if not birth and pid > 0 and "start_time" in (measured_identity_mismatch(entry).get("mismatches") or ()):
        # A measured BIRTH that differs refutes the leader: that pid is another process, no leader left to
        # judge (the marker reach still applies). A command-only change after an ``exec`` keeps the same pid
        # and birth: it stays the unmeasured leader, held unknown and unsignalled, never proven ended.
        pid = 0
    known = [item for item in entry.get("known_members") or [] if isinstance(item, dict)]
    return {"key": id(entry), "pid": pid, "birth": birth, **launch_token(entry), "markers": [str(entry.get("scope_marker") or "")],
            "leads": bool(_led_group(entry)), "known": owed_after(known, (), copy, stale=True) if copy else known}


def _owned_copies(drive_root: Any, entries: List[Dict[str, Any]]) -> Optional[Dict[int, Dict[str, Any]]]:
    """The ownership set's copy of each launch row asked about, ``{id(entry): its row}``. The set merges the pending
    copies a stop writes when it cannot take the ledger lock, so each judge of a launch reads that stop's answer with
    the row. One strict set read, no census, only these launches' pending files. ``None`` when it failed: unknown,
    never "owes nothing". A launch's id is its own across every drive of the installation."""
    wanted = {custody_record_id(entry): entry for entry in entries if custody_key(entry)[0] == "launch"}
    if not wanted:
        return {}
    try:
        from ouroboros.owned_shutdown import owned_records

        copies = {record["record_id"]: record["ledger_entry"]
                  for record in owned_records(drive_root, strict=True, only=set(wanted))
                  if isinstance(record.get("ledger_entry"), dict)}
    except Exception as exc:
        log.warning("ownership copies of %s could not be read: %s", drive_root, exc)
        return None
    return {id(entry): copies[rid] for rid, entry in wanted.items() if rid in copies}


def _copy_names(copy: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [item for item in (copy or {}).get("known_members") or [] if isinstance(item, dict)]


def end_service_rows(drive_root: Any, entries: List[Dict[str, Any]], *, retained: Any = (),
                     drives: Optional[Dict[int, Any]] = None) -> Dict[int, Dict[str, Any]]:
    """End the recorded reach of several launch rows in one pass, the identities each still owes included (its
    ownership copy's too), sparing ``retained`` and the installation's daemon roots (unknown roots hold what only
    a parent chain reaches); ``{id(entry): outcome}``, each already reconciled into its custody (``settle_launch``).
    ``drives``: the drive of a row whose ledger is not ``drive_root``'s."""
    from ouroboros.process_scope import end_owned_processes

    if not entries:
        return {}
    roots, copies = spared_daemon_roots(drive_root), _owned_copies(drive_root, entries) or {}
    return end_owned_processes([{**_launch_target(entry, _copy_names(copies.get(id(entry)))),
                                 "custody": ((drives or {}).get(id(entry), drive_root), entry)} for entry in entries],
                               spared=None if roots is None else roots | set(retained), graceful=False)


def _launch_row_of(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The launch row an ownership-set stop target names: its ledger row, or the row of a local executor record's marker."""
    if entry.get("kind") in ("service", "foreground"):
        from ouroboros import workspace_executor as executor

        path = pathlib.Path(entry["record_path"])
        record = executor._load_process_record(path)
        return (executor._launch_row(record) if record is not None and executor._recorded_launch(record)
                and executor._valid_process_record(path, record, check_identity=False) else None)
    row = entry.get("ledger_entry")
    return row if entry.get("kind") == "supervised" and isinstance(row, dict) and _owned_service_row(row) else None


def record_launch_purpose(record: Dict[str, Any]) -> str:
    """The ledger purpose of a durable executor record's launch row: a service keeps ``workspace_service:``, a
    memory-gated foreground command ``foreground_command:`` (``_LAUNCH_PURPOSES``)."""
    kind = "foreground_command" if record.get("record_type") == "foreground" else "workspace_service"
    return f"{kind}:{record.get('name') or record.get('id')}"


def record_birth_matches(record: Dict[str, Any]) -> bool:
    """A launch record's leader is still the process it recorded: pid and birth (``canonical_birth`` on both sides).
    Service records and memory-gated command records alike: the command was registered as its gate shim and has
    exec'd its argv since, so its command line no longer names it; a birth survives an exec and is not reused."""
    from ouroboros.process_census import birth_text, canonical_birth

    return canonical_birth(birth_text(int(record.get("host_pid") or 0))) == canonical_birth(record.get("host_birth"))


def settle_foreground_records(drive_root: Any, *, wait: bool) -> List[Dict[str, Any]]:
    """Kill the durable foreground records (``workspace_executor.kill_all_foreground``). A memory-gated command's
    record keeps its launch identity (marker + birth): one measured pass ends everything that marker reaches, the
    leaf's members even after the leader died, like a service's. Panic's no-census settle (``wait=False``) keeps
    the identity-checked kill."""
    from ouroboros import workspace_executor as executor
    from ouroboros.process_scope import end_held_processes

    records = executor._owned_process_records(drive_root, "foreground", launches=wait)
    marked = [(path, record) for path, record in records if wait and executor._recorded_launch(record)]
    together = end_held_processes([], others=executor._record_targets(marked), others_spared=spared_daemon_roots(drive_root),
                                  graceful=False) if marked else {}
    return executor._settle_records(records, wait=wait, together=together)


def launch_stop_pass(root: Any, entries: List[Dict[str, Any]], retained: Any) -> Optional[Dict[str, Any]]:
    """One pass (one census, one wait) for every launch of an exit's stop targets, one target per launch whichever of
    its records it names; each record's step reads that launch's one outcome (``launch_pass_outcome``), already
    reconciled with the launch's custody, instead of deciding on its own."""
    import threading

    from ouroboros.owned_shutdown import _require_owned_entry

    rows: Dict[tuple, Dict[str, Any]] = {}
    drives: Dict[int, Any] = {}
    ledgers: Dict[str, Dict[tuple, Dict[str, Any]]] = {}
    for entry in entries:
        try:
            row = _launch_row_of(entry)
            if row is None:
                continue
            _require_owned_entry(root, entry)
        except Exception:
            continue  # its own step refuses it too
        drive = entry.get("drive_root") or root
        row = latest_launch_row(drive, row, ledgers)  # the record's copy may lag what the ledger names
        row = rows.setdefault(custody_key(row), row)
        drives[id(row)] = drive
    if not rows:
        return None
    shared: Dict[str, Any] = {"rows": rows, "done": threading.Event(), "ended": {}}

    def run() -> None:
        try:
            shared["ended"].update(end_service_rows(root, list(rows.values()), retained=retained, drives=drives))
        finally:
            shared["done"].set()

    shared["run"] = run
    return shared


def launch_pass_outcome(root: Any, entry: Dict[str, Any], row: Dict[str, Any], deadline: float, retained: Any,
                        shared: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The one outcome of ``row``'s launch from a stop's pass (one of its own when it has none); ``None``: unfinished."""
    if shared is None:
        shared = launch_stop_pass(root, [entry], retained)
        if shared is None:
            return None
        shared["run"]()
    shared["done"].wait(max(0.0, deadline - time.monotonic()))
    named = shared["rows"].get(custody_key(row))
    return None if named is None else shared["ended"].get(id(named))


def owed_after(current: Any, judged: Any, observed: Any, *, stale: bool = False) -> List[Dict[str, Any]]:
    """Only a stop that judged an identity can discharge it. Preserve both stores' holds and birth
    requirements. An identity only a stale copy names stays held until its chain is judged."""
    from ouroboros.process_census import merge_members

    return merge_members(current, observed, judged, stale=stale)


def _lock_wait() -> float:
    """A stop's wait for the ledger lock: 2 s, or what is left of a running shutdown's one grace
    (``owned_shutdown.stop_deadline``), so one wait per service never adds up beyond it."""
    from ouroboros.owned_shutdown import stop_deadline

    deadline = stop_deadline()
    return 2.0 if deadline is None else max(0.0, min(2.0, deadline - time.monotonic()))


def custody_lock_budget() -> Any:
    """Remaining ledger lock budget, one ``_lock_wait`` shared by every launch in this publication step."""
    until = time.monotonic() + _lock_wait()
    return lambda: max(0.0, until - time.monotonic())


def latest_launch_row(drive_root: Any, fallback: Dict[str, Any], ledgers: Dict[str, Any]) -> Dict[str, Any]:
    """The ledger's latest row of ``fallback``'s launch, else ``fallback``. ``ledgers``: one read per drive for a batch."""
    drive = str(drive_root)
    if drive not in ledgers:
        ledgers[drive] = {custody_key(row): row for row in _read_ledger(pathlib.Path(drive))}
    return ledgers[drive].get(custody_key(fallback), fallback)


def _publish_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], judged: Any,
                  lock_timeout_sec: Optional[float], **noted: Any) -> tuple:
    """``_reconcile_owed``, whose failure is one launch's alone: ``(None, False)``, never the batch's signals."""
    try:
        return _reconcile_owed(drive_root, entry, known, judged, lock_timeout_sec, **noted)
    except Exception:
        log.warning("owed identities of process %s could not be published", entry.get("pid"), exc_info=True)
        return None, False


def _owed_names(items: Any) -> set:
    from ouroboros.process_census import member_key, member_marks

    return {(member_key(item), bool(item.get("held")), "linux_birth" in item,
             frozenset(member_marks(item["markers"])) if "markers" in item else None)
            for item in items or [] if isinstance(item, dict)}


def _reconcile_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], judged: Any,
                    lock_timeout_sec: Optional[float], unmeasured: bool = False) -> tuple:
    """One stop's answer ``known`` into its launch's custody: the launch's latest row (by its marker, so a stop still
    registering needs no row of its own) and its ownership copy (``_owned_copies``) meet it in ``owed_after`` with
    ``judged``. When both, read strictly, say the result already, that row is the answer and no lock is asked for.
    Otherwise they meet again UNDER the ledger's append lock, and one row and the set's copy are written unless they
    say it by then: the lock spans read and append so a parallel stop's member cannot be erased by a stale append. A
    row the ledger no longer holds covers nothing and, with nothing owed, is not written back. Returns ``(row, durable)``.
    ``row``: what the launch has now; ``None`` when that is not known: an unreadable store, or a change without its lock
    or append. ``durable``: a later judge reads ``known``. Without the lock or a readable ledger nothing is discharged:
    the answer, added to what the launch already owed, lands as a pending ownership copy (it only adds; an identity only
    it names is held) unless the ledger names it all. No store and no row: ``(entry, True)`` or, owing, ``(None, False)``.
    ``unmeasured`` stays on the row as ``exit_unmeasured`` (``settle_launch``, ``held_launches.note_met_leader``): a fact
    beside ``known_members``, whose identities alone carry the right to stop, on Windows with the start of the computer
    and the process it is true for (``tree_left_unended``); the first to say it stays. An older row's birth measured
    since joins it."""
    from ouroboros.owned_shutdown import record_ledgered_process
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.utils import jsonl_append_lock_path

    facts: Dict[str, Any] = {}  # what neither store's row of this launch says yet

    def meet(*, strict: bool, locked: bool) -> tuple:
        nonlocal unmeasured, facts
        copies = _owned_copies(drive_root, [entry])  # read first: a publisher writes the ledger, then its copy
        readable, rows, _ = _read_ledger_records(pathlib.Path(drive_root), strict=strict)
        stored = next((row for row in rows if custody_key(row) == custody_key(entry)), None)
        copy = (copies or {}).get(id(entry))
        unmeasured = unmeasured or bool((copy or {}).get("exit_unmeasured"))  # noted without the lock: only there yet
        latest = stored or copy or (entry if entry.get("purpose") else None)
        current = owed_after((latest or {}).get("known_members"), (), _copy_names(copy), stale=True)
        settled = readable and locked
        owed = owed_after(current, judged if settled else (), known, stale=not settled)
        # The copy's word too: a child only it names, ended since, is a debt to discharge there. ``entry`` is no store's.
        said = (stored or {}).get("known_members"), () if latest is entry else current
        facts = {}
        if unmeasured and (latest is entry or not (latest or {}).get("exit_unmeasured")):
            facts["exit_unmeasured"] = ((copy or {}).get("exit_unmeasured") or entry.get("exit_unmeasured")
                                        or not IS_WINDOWS or {"boot": windows_boot_id(), "by": _THIS_PROCESS})
        if entry.get("instance") and entry.get("scope_birth") and not (latest or {}).get("scope_birth"):
            facts["scope_birth"] = entry["scope_birth"]
        same = not facts and all(_owed_names(names) == _owed_names(owed) for names in said)
        return readable, stored, copies, latest, owed, same

    readable, stored, copies, latest, owed, same = meet(strict=True, locked=True)  # as if it held the lock
    # The set again, unchanged: a stop without the lock leaves its child only there, also between the two reads.
    if readable and stored is not None and copies is not None and same and _owned_copies(drive_root, [entry]) == copies:
        return stored, True
    path = ledger_path(drive_root)
    lock_path = jsonl_append_lock_path(path)
    wait = _lock_wait() if lock_timeout_sec is None else lock_timeout_sec
    lock_fd = acquire_exclusive_file_lock(lock_path, timeout_sec=wait, stale_sec=10.0, owner_aware_stale=True)
    try:
        readable, stored, copies, latest, owed, same = meet(strict=False, locked=lock_fd is not None)
        if latest is None:
            return (entry, True) if not known and not unmeasured else (None, False)
        row = {"ts": utc_now_iso(), **{key: value for key, value in latest.items() if key != "ts"},
               "known_members": owed, **facts}
        written = lock_fd is not None and readable and (same or append_jsonl(
            path, row, ensure_record_boundary=True, lock_held=True, lock_timeout_sec=0.0))
    finally:
        if lock_fd is not None:
            release_exclusive_file_lock(lock_path, lock_fd)
    durable = written or (readable and stored is not None and same)
    try:
        if not durable:
            log.warning("owed identities of process %s are not reconciled in the ledger: kept as a pending "
                        "ownership copy", entry.get("pid"))
            durable = record_ledgered_process(drive_root, row, contended=True)
            if not durable:
                log.critical("owed identities of process %s were not recorded anywhere", entry.get("pid"))
        elif written and not same:
            record_ledgered_process(drive_root, row, judged=judged, timeout_sec=wait)
    except Exception:
        log.warning("owed identities of process %s are not in the ownership set", entry.get("pid"), exc_info=True)
    return ((latest if same and latest is not entry else row) if written and copies is not None else None), durable


def note_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], *, judged: Any = (),
              lock_timeout_sec: Optional[float] = None, **noted: Any) -> Optional[Dict[str, Any]]:
    """Reconcile a stop's answer into its launch's custody (``_publish_owed``): the launch's row as now persisted, or
    ``None`` when the caller must keep the launch unconfirmed."""
    return _publish_owed(drive_root, entry, known, judged, lock_timeout_sec, **noted)[0]


def write_ahead(custody: tuple, members: List[Dict[str, Any]], lock_timeout_sec: Optional[float] = None) -> bool:
    """Make what could outlive a stop's signal durable before that signal (``process_scope._write_ahead``); it
    discharges nothing and appends nothing the ledger already names. False when nothing a later judge reads names it."""
    return _publish_owed(*custody, members, (), lock_timeout_sec)[1]


def settle_launch(custody: tuple, outcome: Dict[str, Any], judged: List[Dict[str, Any]], lock_wait: Any) -> None:
    """Finish one pass over a launch (``process_scope.end_owned_processes``): its answer meets the launch's custody, and
    ``outcome`` then says what is really left, for every record of the launch alike. An identity another stop recorded
    outside what this pass ``judged`` is read once more: provably gone it is discharged, otherwise it stays owed and
    the launch stays unconfirmed, so nothing retires around it; custody that cannot be reconciled confirms nothing.
    A maintenance launch whose leader this pass still met, and whose end it could not confirm, is noted
    ``exit_unmeasured``: once that leader is gone no later pass can ask what it knew, so none may waive the group. An
    end is confirmed only beside the group's own liveness: one that still answers to the number, or cannot be read, is
    unverified, kept and never signalled. A pass without the leader's birth judged no group; one that judged it met a
    table that did not show it whole, and that is a failed reading, which nothing waives."""
    from ouroboros.held_launches import met_leader_unconfirmed
    from ouroboros.process_census import member_key
    from ouroboros.process_scope import UNVERIFIED_CENSUS, UNVERIFIED_GROUP, gone_identities

    drive_root, entry = custody
    if (outcome["exit_confirmed"] and (group := _led_group(entry)) not in outcome["groups_reused"]
            and _service_group_survives_leader(entry)):
        outcome["exit_confirmed"] = False
        outcome["unverified"].append({"pid": group, "birth": "", "reason": (
            UNVERIFIED_CENSUS if "group" in outcome["reach"] else UNVERIFIED_GROUP)})
    known = outcome["known_members"]
    row = note_owed(drive_root, entry, known, judged=judged, lock_timeout_sec=lock_wait(),
                    **({"unmeasured": True} if met_leader_unconfirmed(entry, outcome) else {}))
    answered = set(map(member_key, known))
    others = [item for item in _copy_names(row) if member_key(item) not in answered]
    gone = gone_identities(others) if others else []
    if gone:
        row = note_owed(drive_root, entry, known, judged=[*judged, *gone], lock_timeout_sec=lock_wait())
    if row is None:
        outcome.update(exit_confirmed=False, custody="unavailable")
        return
    owed = _copy_names(row)
    outcome.update(known_members=owed, row=row)
    if owed and outcome["exit_confirmed"]:
        outcome.update(exit_confirmed=False, custody="owed")


def pending_process_stops(drive_root: pathlib.Path, purposes: "set[str]") -> List[str]:
    """Read unresolved custody for stop diagnostics, never as signal authority."""
    readable, entries = _read_ledger_strict(drive_root)
    if not readable:
        return ["process custody ledger unreadable"]
    pending = []
    for entry in entries:
        if entry.get("purpose") not in purposes:
            continue
        pid, group = int(entry.get("pid") or 0), _led_group(entry)
        if (_fingerprint_matches(entry) or (group and process_group_has_live_members(group))
                or recorded_tree_owed(entry) or tree_left_unended(entry)):
            pending.append(f"process {pid} remains alive or unconfirmed")
    return pending


def process_stop_snapshot(drive_root: pathlib.Path, purposes: "set[str]") -> List[Dict[str, Any]]:
    """Capture this stop's ledger rows before an asynchronous shutdown request, one whose root has exited beside a
    Windows tree this process still owes included."""
    readable, entries = _read_ledger_strict(pathlib.Path(drive_root))
    if not readable:
        raise OSError("process custody ledger is unreadable or corrupt")
    return [entry for entry in entries if entry.get("purpose") in purposes
            and (_fingerprint_matches(entry) or recorded_tree_owed(entry))]


def stop_ledgered_processes(
    drive_root: pathlib.Path, purposes: "set[str]", *, timeout_sec: float = 5.0,
    unconfirmed: Optional[List[str]] = None,
    expected_entries: Optional[List[Dict[str, Any]]] = None,
) -> List[int]:
    """Kill the installation's own processes of the named purposes, any scope.

    The lifecycle owner's explicit stop (Panic): identity is the recorded row
    under THIS drive root with a confirmed live fingerprint — never a command-
    line class, a process name or a port, so a foreign daemon that recycled our
    descriptor port is never signalled. Legacy ``session`` rows of the same
    purpose are stopped too: the process is ours whichever generation recorded
    it. A stopped row leaves the ledger with a ``process_stopped`` supervisor
    row; a row that fails identity stays for the reaper to judge. Returns the
    stopped pids; optional diagnostics retain failed signals and known children
    even after their leader exits. Each eligible row gets its own exit window.
    """
    drive_root = pathlib.Path(drive_root)
    stopped: List[int] = []
    survivors: List[Dict[str, Any]] = []
    _, entries, previous = _read_ledger_records(drive_root, strict=False)
    failures = unconfirmed if unconfirmed is not None else []
    for entry in entries:
        purpose, pid = str(entry.get("purpose") or ""), int(entry.get("pid") or 0)
        birth = "" if IS_WINDOWS or purpose not in purposes else process_start_time(pid)  # read before its proof
        if (purpose not in purposes
                or (expected_entries is not None and entry not in expected_entries)
                or not (_fingerprint_matches(entry, require_measured=True) or recorded_tree_owed(entry))):
            survivors.append(entry)
            continue
        pgid = _led_group(entry)
        from ouroboros.platform_layer import collect_descendant_pids, kill_pid_tree

        # there the tree's own end answers for them; here each is awaited by its birth, not by a number that passes on
        children = {} if IS_WINDOWS else {
            child: born for child in collect_descendant_pids(pid) if (born := process_start_time(child))}
        deadline = time.monotonic() + max(0.0, timeout_sec)
        try:
            # Harness children lead their own groups: the tree is captured first with its births, and its own group is
            # asked while its proven leader still holds that number, never after it.
            if IS_WINDOWS:
                if not signal_recorded(entry, at_once=timeout_sec <= 0, wait=timeout_sec) and not windows_tree_asked(pid):
                    raise OSError("nobody of its tree could be asked to end")  # else only its exit is unconfirmed
            else:
                kill_pid_tree(pid, include_process_group=pgid > 0, birth=birth)
        except Exception:
            log.warning("Failed to stop ledgered process %s", pid, exc_info=True)
            failures.append(f"process {pid} signal failed")
            survivors.append(entry)
            continue
        while True:
            alive = (
                _fingerprint_matches(entry) or recorded_tree_owed(entry)
                or (pgid > 0 and process_group_has_live_members(pgid))
                or any(not pid_is_zombie(child) for child in still_running(children))
            )
            if not alive or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        if alive:
            log.warning("process %s stop is unconfirmed; custody retained", pid)
            failures.append(f"process {pid} tree exit unconfirmed")
            survivors.append(entry)
            continue
        stopped.append(pid)
        append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(),
            "type": "process_stopped",
            "pid": pid,
            "pgid": pgid,
            "purpose": purpose,
            "scope": str(entry.get("scope") or ""),
            "recorded_session": str(entry.get("session_id") or ""),
            "reason": "owner_stop",
        })
    if stopped:
        _rewrite_ledger(drive_root, survivors, previous=previous)
    return stopped


def quiesce_custodied_services(
    drive_root: pathlib.Path, *, timeout_sec: float = 5.0
) -> tuple[bool, List[str]]:
    """End task/session services and maintenance before replacing files. Leave other rows untouched for the sweep.

    ``end_service_rows`` ends all identified launches in one pass, even after their leaders died or their PIDs were
    reused. A measured stranger refutes the leader, never the launch: record ``process_not_ours`` only once the launch
    ended. An older row joins the pass if its leader proves the group (``measured_row``); otherwise ``signal_recorded``
    needs its own proof. A target stays in custody and blocks the replacement, named with
    what its stop recorded, until its end and the row's own liveness both confirm; so does a store that cannot be read,
    and any launch of the installation whose Windows tree was not seen to end (``trees_left``): it may still write.
    One kind does not block: earlier maintenance of which only a number is left (``unproven_group``) keeps its row, is
    never signalled and is journaled ``process_group_unproven``. Maintenance whose leader this attempt still met is not
    that kind, now or on any retry: the row says so before anything is signalled (``note_met_leader``)."""
    from ouroboros.held_launches import end_recorded, measured_row, met_leader, note_met_leader, noted_row, unproven_group
    from ouroboros.launch_custody import read_custody

    drive_root = pathlib.Path(drive_root)
    custody = read_custody(drive_root)
    if not custody.readable:
        return False, ["custody_ledger:unreadable"]
    if custody.blind:  # it may name a live process: no replacement over what cannot be read
        return False, [f"custody_ownership:unknown: {custody.blind}"]
    targets: List[Dict[str, Any]] = []
    survivors: List[Dict[str, Any]] = []
    blockers: List[str] = []
    unattributed: List[Dict[str, Any]] = []
    settled: List[Dict[str, Any]] = []
    rows = []
    for row in custody.rows:
        purpose, scope = str(row.get("purpose") or ""), str(row.get("scope") or "")
        if scope in {"task", "session"} and (purpose == "maintenance" or purpose.startswith(_LAUNCH_PURPOSES)):
            rows.append((met_leader(row), measured_row(row), row))
        else:
            survivors.append(row)  # not ours to measure
    stored = {id(entry): row for _met, entry, row in rows}  # what the ledger holds stays until its end is confirmed
    met = {id(entry) for there, entry, _row in rows if there}
    left = trees_left(custody)

    for _met, entry, _row in rows:
        if id(entry) not in met and unproven_group(entry):
            unattributed.append(entry)
        elif _owned_service_row(entry) or recorded_alive(entry) or custody_key(entry) in left:
            targets.append(entry)  # a launch whatever its leader pid names now: its own reach is read below
        else:
            mismatch = measured_identity_mismatch(entry)
            if mismatch and not record_not_ours(drive_root, entry, mismatch):
                survivors.append(entry)
                blockers.append(f"custody_identity_unrecorded:{int(entry.get('pid') or 0)}")
            else:
                settled.append(entry)  # an ``instance`` only the ownership set still names goes with its row

    noted = {id(entry): note_met_leader(drive_root, entry) for entry in targets if id(entry) in met}

    def unnoted(entry: Dict[str, Any]) -> bool:  # nothing of it is signalled
        return not noted.get(id(entry), (None, True))[1]

    def unended(row: Dict[str, Any]) -> str:
        return ("its stop was refused or did not end it whole" if recorded_tree_owed(row) else
                "what it started was not seen to end; restart the computer, then update")

    measured = [entry for entry in targets if _owned_service_row(entry) and not unnoted(entry)]
    unproven = {id(entry) for entry in targets if not _owned_service_row(entry) and (
        unnoted(entry) or not end_recorded(drive_root, entry, noted=noted))}
    ended = end_service_rows(drive_root, measured, retained=live_daemon_root_pids(drive_root)) if measured else {}
    unattributed += (waived := [entry for entry in measured if unproven_group(entry, ended[id(entry)])])
    targets = [entry for entry in targets if entry not in waived]
    deadline = time.monotonic() + max(0.0, float(timeout_sec))
    while time.monotonic() < deadline and any(recorded_alive(entry) for entry in targets):
        time.sleep(0.05)
    left = trees_left(custody)
    for entry in targets:
        outcome = ended.get(id(entry))  # a launch row's answer; an older row's end is its liveness below
        unseen = left.pop(custody_key(entry), None)
        if unnoted(entry) or (outcome is not None and not outcome["exit_confirmed"]) or unseen or recorded_alive(entry):
            survivors.append(entry)
            facts = outcome or {}
            said = [*(["its stop could not be recorded first, so nothing was stopped"] if unnoted(entry) else
                      [unended(unseen)] if unseen else
                      [] if id(entry) not in unproven else ["its stop was refused or did not end it whole"]
                      if _fingerprint_matches(entry, require_measured=True) or recorded_tree_owed(entry)
                      else ["not proven ours, so not stopped"]),
                    *(["did not end"] if facts.get("survivors") else []),
                    *(["census_failed"] if facts.get("census_failed") else []),
                    *sorted({item["reason"] for item in facts.get("unverified") or []}),
                    *([f"custody {facts['custody']}"] if facts.get("custody") else [])]
            blockers.append(f"custody_service:{int(entry.get('pid') or 0)} ({entry.get('purpose')}): "
                            + (", ".join(said) or "did not end, or its end could not be read"))
            continue
        mismatch = measured_identity_mismatch(entry) if outcome is not None else {}
        if mismatch and not record_not_ours(drive_root, entry, mismatch):
            survivors.append(entry)  # its end is confirmed; the stranger on its pid is not recorded yet
            blockers.append(f"custody_identity_unrecorded:{int(entry.get('pid') or 0)}")
            continue
        settled.append((outcome or {}).get("row") or noted_row(drive_root, entry, noted))
        if outcome["ended"] if outcome is not None else id(entry) not in unproven:  # nothing of ours ended: only forgotten
            append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(),
                "type": "process_reaped_for_update",
                "pid": int(entry.get("pid") or 0),
                "pgid": int(entry.get("pgid") or 0),
                "purpose": entry.get("purpose"),
            })
    blockers += [f"custody_service:{int(row['pid'])} ({row.get('purpose')}): {unended(row)}" for row in left.values()]
    for entry in unattributed:
        done = (ended.get(id(entry)) or {}).get("ended") or []  # what the pass proved this launch's own beside that number
        append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "process_group_unproven", "pid": int(entry["pid"]), "pgid": int(entry["pgid"]),
            "purpose": entry.get("purpose"), "record_id": custody_record_id(entry),
            "recorded_session": str(entry.get("session_id") or ""), "signalled": bool(done), "ended": done})
    _rewrite_ledger(drive_root, [stored.get(id(entry), entry) for entry in [*survivors, *unattributed]],
                    previous=custody.previous, settled=settled)
    return not blockers, blockers


_REAP_CONFIRM_SEC = 2.0


def _reaped_row(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {"ts": utc_now_iso(), "type": "process_reaped", "pid": int(entry.get("pid") or 0),
            "pgid": int(entry.get("pgid") or 0), "purpose": entry.get("purpose"),
            "scope": str(entry.get("scope") or "task"), "owner_task": str(entry.get("owner_task") or ""),
            "stale_session": str(entry.get("session_id") or "")}


def reap_orphaned_processes(
    drive_root: pathlib.Path,
    *,
    running_task_ids: Optional[Any] = None,
    retained_purposes: Optional[set[str]] = None,
) -> List[int]:
    """Kill ledgered processes whose owning generation/task is gone.

    ``running_task_ids`` is the live-owner set, or a zero-arg callable that
    produces it — read AFTER the ledger, never before (see below). ``None``
    still means UNKNOWN: no task-owner decision is taken at all.

    Rules:
      - dead pid, or a measured other process on it → prune the entry, never kill; a process that cannot
        be told from the recorded one keeps its entry and is not signalled; a requested kill counts once it ended;
      - current session's entries → keep (their owners are alive);
        EXCEPT task-scoped entries whose owner task is no longer running;
      - previous generations: task/session scopes → kill group + reap event;
        daemon scope → keep (installation-owned lifecycles).
      - a service launch's row (``_owned_service_row``, from the one selection, so a launch only
        an ownership copy names too: ``launch_custody.read_custody``) follows the same owners, but no dead or
        reused leader pid prunes it: its stop ends by launch identity in ONE pass, and only a
        confirmed end retires the row; a reaped pid and event name what that stop actually ended.
        A maintenance launch of this generation whose leader is gone has no owner left either.
      - an older service or maintenance row joins that pass while its leader proves its group (``measured_row``); one
        whose leader is gone and whose group number still answers is kept and never signalled. Earlier maintenance
        whose leader this sweep still met is noted before any of that (``held_launches.met_leader``), and so is every
        Windows launch before its first process is asked, a companion aside: its supervisor starts another beside it.
      - ``retained_purposes`` lets the lifecycle owner preserve legacy records
        of its installation-owned process, only after fingerprint identity
        matches. The ledger's drive root and exact recorded process remain the
        provenance; a purpose name alone never rescues a stale/recycled row.
      - skill COMPANIONS (purpose ``companion:<skill>:<name>``, recorded under
        daemon scope) are the exception to daemon-keep: one of another generation
        ends, since its supervisor is gone and this one's starts its own. The
        current generation's are its supervisor's alone (``CompanionSupervisor``).

    Beside the ledger, the sweep reads the ownership set once too (#6017): a record whose ledger row is
    already gone, whose process its recorded birth proves gone and which owes no stop, leaves the set
    (``owned_shutdown.forget_records_of_gone_rows``). A record that cannot be judged stays.
    """
    drive_root = pathlib.Path(drive_root)
    from ouroboros.held_launches import end_recorded, measured_row, met_leader, note_met_leader, noted_row
    from ouroboros.launch_custody import read_custody

    custody = read_custody(drive_root, strict=False)
    entries, previous = custody.rows, custody.previous
    if not custody.readable:
        return []
    # #6017: the set outlives a ledger row whose removal was lost, and no sweep used to start from the set.
    # Where the ledger is swept it is read too, and a proven-gone, no-stop record of a gone row leaves it.
    from ouroboros.owned_shutdown import forget_records_of_gone_rows
    forget_records_of_gone_rows(drive_root)
    if not entries:
        return []
    # CANDIDATES FIRST, LIVENESS SECOND. A candidate exists ⇒ its owner was registered
    # earlier (admission takes ``_queue_lock`` before any spawn), so an owner absent
    # from this LATER snapshot is really gone — while a set read BEFORE the ledger
    # reaps a task admitted during the read (the sweep runs off the loop thread).
    if callable(running_task_ids):
        running_task_ids = running_task_ids()
    retained_roots = {
        int(entry["pid"]) for entry in entries
        if ((entry.get("scope") == "daemon" and not str(entry.get("purpose") or "").startswith("companion:"))
            or entry.get("purpose") in (retained_purposes or set()))
        and _fingerprint_matches(entry)
    }
    reaped: List[int] = []
    survivors: List[Dict[str, Any]] = []
    measured: List[Dict[str, Any]] = []
    stopping: List[Dict[str, Any]] = []
    stored: Dict[int, Dict[str, Any]] = {}  # what the ledger holds of a row this pass measured
    noted: Dict[int, tuple] = {}  # as ``note_met_leader`` answered
    settled: List[Dict[str, Any]] = []
    unseen = trees_left(custody)
    for entry in entries:
        met = met_leader(entry)
        pid = int(entry.get("pid") or 0)
        scope = str(entry.get("scope") or "task")
        same_session = str(entry.get("session_id") or "") == _SESSION_ID
        leader_matches = _fingerprint_matches(entry) or recorded_tree_owed(entry)
        group_survives = not leader_matches and _service_group_survives_leader(entry)
        launch = _owned_service_row(entry)  # custody of its marker outlives its leader and that leader's pid
        if not leader_matches and custody_key(entry) in unseen:
            survivors.append(entry)  # nobody left to signal here, and its end is not proven
            continue
        if not leader_matches and not group_survives and not launch:
            mismatch = measured_identity_mismatch(entry)
            if mismatch and not record_not_ours(drive_root, entry, mismatch):
                survivors.append(entry)
            else:
                settled.append(entry)
            continue  # dead, or a recorded refutation with no surviving service group
        if leader_matches and entry.get("purpose") in (retained_purposes or set()):
            survivors.append(entry)
            continue
        owner_task = str(entry.get("owner_task") or "")
        purpose = str(entry.get("purpose") or "")
        task_owner_gone = (
            scope == "task"
            and running_task_ids is not None
            and owner_task
            and owner_task not in running_task_ids
        )
        left = launch and purpose == "maintenance" and pid_provably_gone(pid)
        if (scope == "daemon" and not purpose.startswith("companion:")) or (same_session and not task_owner_gone and not left):
            survivors.append(entry)
            continue
        row = measured_row(entry)
        if met and not noted.setdefault(id(entry), note_met_leader(drive_root, row))[1]:
            log.warning("Ledgered process %s (%s) is not signalled: its leader could not be recorded first", pid, purpose)
            survivors.append(entry)
            continue
        if _owned_service_row(row):
            measured.append(row)  # ended below, with the others, in one pass
            stored[id(row)] = entry
            continue
        if group_survives:
            survivors.append(entry)  # only its number is left: nothing to signal, and a server's start has nobody to tell
            continue
        try:
            if signal_recorded(entry, retained_roots) if scope == "daemon" else end_recorded(
                    drive_root, entry, retained=retained_roots, noted=noted):
                stopping.append(entry)
                continue
            log.warning("Ledgered process %s (%s) is not proven ours, could not be recorded first, or did not end; its "
                        "record is kept", pid, purpose)
            survivors.append(entry)
        except Exception:
            log.warning("Failed to reap ledgered process %s", pid, exc_info=True)
            survivors.append(entry)
    deadline = time.monotonic() + _REAP_CONFIRM_SEC  # one window for all: the sweep runs on the start's own path
    while (alive := [entry for entry in stopping if recorded_alive(entry) or custody_key(entry) in trees_left(custody)]
           ) and time.monotonic() < deadline:
        time.sleep(0.05)
    for entry in stopping:
        if entry in alive:  # requested, not ended: its row stays for the next sweep
            log.warning("Ledgered process %s did not end; its record is kept", entry.get("pid"))
            survivors.append(entry)
            continue
        settled.append(noted_row(drive_root, entry, noted))
        reaped.append(int(entry["pid"]))
        append_jsonl(drive_root / "logs" / "supervisor.jsonl", _reaped_row(entry))
    ended = end_service_rows(drive_root, measured, retained=retained_roots)
    for entry in measured:
        outcome = ended[id(entry)]
        mismatch = measured_identity_mismatch(entry) if outcome["exit_confirmed"] else {}
        if not outcome["exit_confirmed"] or (mismatch and not record_not_ours(drive_root, entry, mismatch)):
            survivors.append(entry)  # owed: the next sweep ends what is left, what the pass recorded included
            continue
        settled.append(outcome.get("row") or {})
        if outcome["ended"]:  # a launch with nothing left is only forgotten: no end to claim
            reaped.extend(outcome["ended"])
            append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
                **_reaped_row(entry), "reach": "launch identity", "ended": outcome["ended"]})
    _rewrite_ledger(drive_root, [stored.get(id(entry), entry) for entry in survivors], previous=previous, settled=settled)
    return reaped

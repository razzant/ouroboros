"""Process custody: supervised spawning plus a durable orphan ledger.

Every long-lived OS process Ouroboros spawns should go through
``spawn_supervised`` so its identity lands in ``data/state/process_ledger.jsonl``
BEFORE it can be orphaned. The reaper (server startup + periodic tick) then
kills ledger entries whose owning generation is gone, matching processes by a
STRICT (pid, start_time, cmd_sha256) fingerprint — never by command-line
class, so a dev instance can never reap a packaged instance's processes (or
vice versa).

Scopes:
  - ``task``:    dies with its owning task; reapable as soon as the task is no
                 longer running (and always across server generations).
  - ``session``: dies with the server generation (session_id mismatch → reap).
  - ``daemon``:  installation-owned processes (e.g. the shared Claudexor daemon)
                 outlive generations — never killed. Skill COMPANIONS also record
                 daemon scope but are the exception: ``reap_orphaned_processes``
                 reaps them on owner-uninstall or a foreign generation.

This module deliberately lives OUTSIDE platform_layer (primitives-only) and
adds no policy to the panic layers it complements (``_active_subprocesses``,
port sweeps, Windows Job Objects all stay).
"""

from __future__ import annotations

import contextlib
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
    IS_WINDOWS,
    current_process_group_id,
    kill_process_group_id,
    kill_process_tree,
    pid_is_alive,
    process_command,
    process_group_id,
    process_start_time,
    process_start_time_legacy,
    subprocess_new_group_kwargs,
)
from ouroboros.process_containment import pid_is_zombie, process_group_has_live_members
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

LEDGER_FILENAME = "process_ledger.jsonl"
LIMITED_LEDGER_CAP = 8 * 1024 * 1024  # the most of the ledger the launcher's limited close reads (#5015)
# One ledger generation per server process; recorded into every entry so the
# reaper can tell "mine" from "previous generation" without guessing.
_SESSION_ID = uuid.uuid4().hex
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
    """The measured birth/command identity of a live PID, as custody rows record it."""
    return {
        # DOWNGRADE-SAFE split: the unversioned field keeps the legacy ``ps``
        # spelling an N-1 reader still understands (a rollback that reads a
        # boot-qualified token here would mismatch every row and prune it
        # WITHOUT killing, orphaning the process forever), while the current
        # reader prefers the boot-qualified sibling below. One extra ``ps``
        # per SPAWN (the write path always paid it before /proc-first); the
        # hot sweep path stays subprocess-free.
        "start_time": (legacy_start := process_start_time_legacy(pid)),
        **(
            {"start_time_boot": boot_start}
            if (boot_start := process_start_time(pid)) and boot_start != legacy_start
            else {}
        ),
        # The LIVE command line (what the OS reports) is the reap-time
        # comparison anchor; the argv we passed may differ cosmetically.
        "cmd_sha256": _live_cmd_sha256(pid) or _cmd_sha256(cmd),
    }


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
) -> Dict[str, Any]:
    """Append a custody record for an already-spawned process.

    A launch with its own ``scope_marker`` (a service) also records it and the leader's census
    birth (``scope_birth``): the identity its owned stop ends by, wherever the leader went. A kept
    launch (``launch_custody._kept_row``) also records its leader's validated kernel birth
    (``kernel_birth``, ``""`` when unreadable: unknown), the one identity a later worker kill or
    Panic proves it by (``launch_custody._kept_leaders``), and, born in this Windows server, its
    generation's facts (``platform_process_target.kept_job_birth``)."""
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
        "pgid": int(pgid or 0) if reap_process_group else 0,
        "fingerprint": process_fingerprint(pid, cmd),
        "purpose": str(purpose or "")[:200],
        "scope": scope,
        "owner_task": str(owner_task_id or ""),
        "session_id": _SESSION_ID,
    }
    if scope_marker:
        from ouroboros.process_census import birth_text

        entry.update(scope_marker=str(scope_marker), scope_birth=birth_text(pid))
    from ouroboros.launch_custody import _kept_row

    if _kept_row(entry):
        from ouroboros.platform_process_target import kept_job_birth
        from ouroboros.process_identity import process_kernel_birth

        entry["kernel_birth"] = process_kernel_birth(pid) or ""
        entry.update(kept_job_birth(scope_marker))
    if not append_jsonl(ledger_path(drive_root), entry):
        raise OSError("process custody record could not be written")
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
    start_source: Any = None,
    **popen_kwargs: Any,
) -> subprocess.Popen:
    """Popen + durable custody record (the single supervised chokepoint).

    The record is written right after ``Popen`` returns, so a spawner that dies
    any time later cannot orphan the child invisibly (the reaper finds it in the
    ledger); a hard kill INSIDE that spawn-to-record window is the disclosed
    residual — such a child is unledgered and the reaper cannot see it.
    ``on_spawn`` publishes the Popen into its existing owner before custody I/O;
    it must not wait or persist. Callback failure follows normal spawn cleanup.
    The returned Popen retains its exact durable row as ``_ouroboros_custody``.
    """
    from ouroboros.install_identity import require_owned_root

    drive_root = require_owned_root(drive_root)  # refuse before handoff or spawn
    if new_process_group:
        popen_kwargs = {**subprocess_new_group_kwargs(), **popen_kwargs}
    from ouroboros.launch_custody import worker_job_popen
    from ouroboros.owner_pause import operation_start
    from ouroboros.tool_custody import external_handoff, start_unborn
    confirmed = external_handoff("supervised_process")
    proc, attempted = None, False
    try:  # a gated worker's kept start is admitted here, its server's answer awaited off this lock (``server_popen``)
        popen = worker_job_popen(purpose, scope, scope_marker, confirmed) or subprocess.Popen
        with operation_start(start_source, wait=getattr(start_source, "admission_wait", True)):
            getattr(start_source, "admit", bool)()  # a server's start for a worker's task re-checks that assignment
            if not (gated := getattr(popen, "gates_itself", False)):
                attempted = True  # before the call: a raise from inside it may follow a birth
                proc = popen(cmd, **popen_kwargs)  # noqa: S603
        if gated:
            attempted = True
            proc = popen(cmd, **popen_kwargs)  # noqa: S603
    except BaseException as exc:
        if proc is None and (not attempted or start_unborn(exc, popen)):
            confirmed()  # proven: nothing started, so its duty is discharged
        raise
    kept_job = "_launch_job" in vars(proc)  # only the server's native Popen owns the witness
    try:
        if kept_job:
            from ouroboros.launch_custody import name_kept_job

            name_kept_job(proc, drive_root, getattr(start_source, "kept_consumer", None))
        if on_spawn is not None:
            on_spawn(proc)
        if "_ouroboros_custody" not in vars(proc):  # a server-born start arrives in its server's custody
            proc._ouroboros_custody = record_process(drive_root, pid=proc.pid, cmd=cmd, purpose=purpose, scope=scope,
                                                     owner_task_id=owner_task_id, scope_marker=scope_marker)
    except Exception as exc:
        log.warning("process custody record failed for pid %s (%s)", proc.pid, purpose, exc_info=True)
        from ouroboros.platform_process_target import stop_held_child

        ended, session = False, popen_kwargs.get("start_new_session") is True
        with contextlib.suppress(Exception):  # a session is ended by measured identity while its leader is unreaped
            ended = stop_held_child(proc, kill=(lambda held: _end_session(held, scope_marker)) if session
                                    else kill_process_tree, session=session)
        if ended:
            confirmed()
        # The caller's report names why and whether its own handle ended the process.
        raise RuntimeError(f"spawned process could not enter durable custody: {exc}"
                           + ("" if ended else "; its end is not confirmed")) from exc
    finally:
        if kept_job:
            proc._publication_pending = False
    confirmed()
    return proc


def _end_session(proc: Any, marker: str) -> bool:
    """A failed registration's own POSIX session, its leader seen unreaped under Popen's wait lock
    (``stop_held_child``): one pass by measured identity (``process_scope.end_owned_processes``, KILL at once) from
    the leader's birth read now, over its group, descendants in any group and its own launch marker. A shared
    installation or task marker gives no authority over other processes. True only once the pass ended the live
    leader and everything else it reached. A leader that exited first left its children to another parent, so their
    end remains unknown. With no birth or no table its group alone gets the native kill, by the number its unreaped
    leader still reserves and still leads (as ``peer_ssh_exec`` stops): unknown too."""
    from ouroboros.process_census import birth_text, is_launch_marker
    from ouroboros.process_scope import end_owned_processes

    birth = birth_text(proc.pid)
    markers = [marker] if is_launch_marker(marker) else []
    judged = end_owned_processes([{"key": 0, "pid": proc.pid, "birth": birth, "markers": markers}],
                                 graceful=False)[0] if birth else {"census_failed": True}
    if judged["census_failed"]:
        if process_group_id(proc.pid) == proc.pid:
            kill_process_group_id(proc.pid)
        return False
    return judged["exit_confirmed"] is True and proc.pid in judged["ended"]


def _legacy_start_matches(pid: int, recorded: str, current: str) -> bool:
    """Compare a recorded LEGACY spelling against a live boot-qualified token.

    Runs solely AFTER the direct equalities already failed, so the one extra ``ps``
    stays off the reaper's hot path and a genuinely different process still fails
    every form. ``recorded`` is the ``ps -o lstart=`` field (the spelling the ledger
    keeps writing for downgrade safety) or, from the one host class with no usable
    ``ps``, a bare tick count — which ``process_start_time_legacy`` reproduces there,
    so that shape resolves too. What this helper deliberately does NOT do is treat a
    bare tick as the tick-half of a boot-qualified live token: ticks recur across
    reboots, and a token carrying no boot id must never authorize a kill (a mismatch
    prunes; it does not kill).

    Residual, stated rather than hidden: the ``"<ticks>."`` separator form, minted
    only when the boot id AND ``ps`` both fail, string-matches its cross-boot twin on
    the direct equality BEFORE this helper is consulted. That is why the separator
    form is the mint order's last resort rather than the boot-id-less default.
    """
    ticks, sep, _ = current.partition(".")
    if not (sep and ticks.isdigit()):
        # The current token IS the legacy ``ps`` form (no /proc, or the boot id was
        # unreadable so ``ps`` won the mint order): re-running ``ps`` would return the
        # byte-identical value that already failed the equality above, and a bare-tick
        # row deliberately does NOT resolve here — see below.
        return False
    # A token carrying NO boot id must never authorize a kill: boot-relative ticks
    # recur across reboots, and a recycled pid + the same command hash is exactly the
    # cross-boot collision this change exists to refuse. The one host class that ever
    # MINTS bare ticks (no usable ``ps``) still resolves through
    # ``process_start_time_legacy``, whose own fallback IS ``str(ticks)`` there; on a
    # ``ps``-capable host a bare-tick row compares against the ``ps`` spelling, fails,
    # and is PRUNED — the safe direction (prune, never kill).
    return bool(recorded) and process_start_time_legacy(pid) == recorded


def process_fingerprint_matches(entry: Dict[str, Any], *, require_measured: bool = False) -> bool:
    """Prove a captured process identity using the custody owner's matching rules."""
    return _fingerprint_matches(entry, require_measured=require_measured)


def _fingerprint_matches(entry: Dict[str, Any], *, require_measured: bool = False) -> bool:
    """STRICT identity: the live process must still BE the recorded one.

    pid alive + same start_time (when we have one) + same command hash (when
    we have one). A recycled pid fails this and is left alone. We never match
    by command-line class. The start-time comparison is DUAL-FORMAT on Linux:
    the cheap current representation first, and the pre-upgrade spelling only
    once that mismatched (see ``_legacy_start_matches``). Explicit stop sets
    ``require_measured``: both recorded dimensions must match these exact live
    observations; retention alone may tolerate unavailable measurements.
    """
    pid = int(entry.get("pid") or 0)
    if pid <= 0 or not pid_is_alive(pid) or pid_is_zombie(pid):
        return False
    fp = entry.get("fingerprint") if isinstance(entry.get("fingerprint"), dict) else {}
    recorded_boot = str(fp.get("start_time_boot") or "")
    recorded_start = str(fp.get("start_time") or "")
    recorded_cmd = str(fp.get("cmd_sha256") or "")
    if require_measured and not ((recorded_boot or recorded_start) and recorded_cmd):
        return False
    if IS_WINDOWS and not (recorded_boot or recorded_start):
        # Before native Windows observations this hash came from submitted argv,
        # not the live command spelling. Keep its old liveness-only retention;
        # it never supplies the measured identity required to signal a process.
        return not require_measured
    if recorded_boot or recorded_start:
        live_start = process_start_time(pid)
        if require_measured and not live_start:
            return False
        if live_start and not (
            # Preferred: the exact boot-qualified token of a row written by THIS line.
            (recorded_boot and live_start == recorded_boot)
            # Same-form equality (macOS/BSD ``ps`` rows, and every pre-upgrade row
            # whose spelling the live mint still produces).
            or live_start == recorded_start
            # Compatibility spellings: a boot-qualified live token against the
            # legacy ``ps`` field (boot id became readable mid-generation, or a
            # pre-upgrade row) — one ``ps``, only on this already-mismatched path,
            # and ONLY for rows carrying no boot sibling: a mismatched recorded
            # boot token is POSITIVE evidence of another boot, and on a ``ps``-less
            # host the legacy helper degrades to bare ticks, which would let a
            # cross-boot recycled pid resolve through the fallback. Refuted boot
            # evidence prunes; it never re-qualifies through a weaker spelling.
            or (not recorded_boot and _legacy_start_matches(pid, recorded_start, live_start))
        ):
            return False
    if recorded_cmd:
        live_cmd = _live_cmd_sha256(pid)
        if require_measured and not live_cmd:
            return False
        if live_cmd and live_cmd != recorded_cmd:
            return False
        if not live_cmd and not recorded_start:
            # Windows: no command line and no start time — liveness is all we
            # have (same degradation as workspace_executor records).
            return True
    return True


def measured_identity_mismatch(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Positive evidence of a recycled identity, never an unavailable observation.

    Compare the same birth spellings as the matcher. A failed legacy measurement
    cannot refute an older row; pre-native Windows command hashes were submitted
    argv and cannot refute anything without a recorded birth either.
    """
    pid = int(entry.get("pid") or 0)
    if pid <= 0 or not pid_is_alive(pid) or pid_is_zombie(pid):
        return {}
    fp = entry.get("fingerprint") if isinstance(entry.get("fingerprint"), dict) else {}
    boot, start, command = (str(fp.get(key) or "") for key in
                            ("start_time_boot", "start_time", "cmd_sha256"))
    if IS_WINDOWS and not (boot or start):
        return {}
    measured, mismatches = {}, []
    if boot or start:
        live = process_start_time(pid)
        measured["start_time"] = live
        if live and live not in {boot, start}:
            ticks, sep, _ = live.partition(".")
            if not boot and sep and ticks.isdigit():
                # Match the old ps spelling only when it can actually be read.
                legacy = process_start_time_legacy(pid)
                measured["start_time_legacy"] = legacy
                if legacy and legacy != start:
                    mismatches.append("start_time")
            else:
                mismatches.append("start_time")
    if command:
        measured["cmd_sha256"] = _live_cmd_sha256(pid)
        if measured["cmd_sha256"] and measured["cmd_sha256"] != command:
            mismatches.append("cmd_sha256")
    return {"recorded": fp, "measured": measured, "mismatches": mismatches} if mismatches else {}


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


def retire_refuted_leader(drive_root: Any, entry: Dict[str, Any], record: Dict[str, Any], deadline: float) -> bool:
    """``record_not_ours`` for an executor record whose live leader a measurement refutes: its validated
    ``host_birth`` differs, or its native ``host_command_sha256`` (``process_command`` is measured at
    registration) differs while no birth matches. Unknown or equal keeps the record (``False``); never signals."""
    from ouroboros import workspace_executor as executor
    from ouroboros.process_identity import birth_identity, process_kernel_birth, same_birth

    pid, recorded, measured = int(entry.get("pid") or 0), {}, {}
    if birth_identity(str(record.get("host_birth") or "")):
        recorded["birth"], measured["birth"] = str(record["host_birth"]), process_kernel_birth(pid) or ""
    if record.get("host_command_sha256"):
        recorded["cmd_sha256"] = str(record["host_command_sha256"])
        measured["cmd_sha256"] = executor._process_command_sha256(pid)
    same = same_birth(measured.get("birth"), recorded.get("birth"))
    mismatches = [] if same is True else [key for key, value in measured.items()
                                          if value and value != recorded[key] and (key != "birth" or same is False)]
    return bool(mismatches) and record_not_ours(drive_root, entry, {
        "recorded": recorded, "measured": measured, "mismatches": mismatches},
        lock_timeout_sec=max(0.0, min(2.0, deadline - time.monotonic())))


# Rows a measured launch stop may end by their own marker: services and a memory-gated foreground command.
# Deliberately not the retention set of ``launch_custody._KEPT_PURPOSES``: a foreground command's row is
# its own record's, retired with the command.
_LAUNCH_PURPOSES = ("service:", "workspace_service:", "foreground_command:")


def _service_group_survives_leader(entry: Dict[str, Any]) -> bool:
    """Keep dead/unknown-leader evidence; a measured foreign leader refutes the group."""
    purpose = str(entry.get("purpose") or "")
    scope = str(entry.get("scope") or "")
    pgid = int(entry.get("pgid") or 0)
    return bool(
        (purpose.startswith(_LAUNCH_PURPOSES) or purpose == "maintenance")
        and scope in {"task", "session"}
        and pgid > 0
        and not (pgid == int(entry.get("pid") or 0) and measured_identity_mismatch(entry))
        and process_group_has_live_members(pgid)
    )


def _exit_proven(pid: int) -> bool:
    from ouroboros.platform_layer import pid_provably_gone

    # A corpse its parent reaps between reads is gone by the last read. Unreadable is not absent.
    return pid <= 0 or pid_provably_gone(pid) or pid_is_zombie(pid) or pid_provably_gone(pid)


def custody_key(entry: Dict[str, Any]) -> tuple:
    """The one key both custody stores keep a ledger row under: a launch's own marker
    (``record_process(scope_marker=...)``), else the row's PID. A launch's obligation lasts until
    its own stop settles it, so a later process given its leader's PID is another key and neither
    replaces nor settles it; an unmarked row keeps the PID key it always had. Storage and reach
    only: measured pid and birth still decide every signal."""
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX, is_launch_marker

    pid = int(entry.get("pid") or 0)
    marker = str(entry.get("scope_marker") or "")
    return ("launch", marker[len(LAUNCH_SCOPE_PREFIX):]) if pid > 0 and is_launch_marker(marker) else ("pid", pid)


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
    drive_root: pathlib.Path, *, strict: bool, cap: int = -1
) -> tuple[bool, List[Dict[str, Any]], bytes]:
    """The latest row per custody key (``custody_key``) and the exact bytes that produced it (``_ledger_bytes``)."""
    try:
        snapshot = _ledger_bytes(drive_root, cap)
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
    return True, list(by_key.values()), snapshot


def _read_ledger_strict(drive_root: pathlib.Path) -> tuple[bool, List[Dict[str, Any]]]:
    return _read_ledger_records(drive_root, strict=True)[:2]


def _read_ledger(drive_root: pathlib.Path) -> List[Dict[str, Any]]:
    return _read_ledger_records(drive_root, strict=False)[1]


def stop_proven_companions(drive_root: pathlib.Path, companions: dict, log) -> list:
    """The launcher's limited close of its recorded companions (``kill_runtime_orphans``, #5015). Their record names
    a PID, no birth; this ledger's row of that start (same PID and purpose) proves it by measured birth and command,
    before and after its pin; the stop goes to that pin, never the PID. Others alive: one ``log`` line, left running."""
    from ouroboros.platform_layer import capture_process_stop_target, request_process_tree_kill
    try:  # with no companion the ledger is not opened
        rows, unread = (_limited_ledger_rows(drive_root) if companions else {}), ""
    except Exception as exc:  # a FIFO, a folder, an oversize or unreadable ledger proves nothing
        rows, unread = {}, f"process ledger not read: {type(exc).__name__}: {exc}"
    requests, unconfirmed = [], []
    for item in companions.values():
        pid, purpose, why = 0, str(item)[:200], unread or "no matching custody row"
        try:
            pid, purpose = int(item.get("pid") or 0), f"companion:{item.get('skill_name')}:{item.get('name')}"
            row = rows.get((pid, purpose[:200]))  # as ``record_process`` writes it
            if row is not None and process_fingerprint_matches(row, require_measured=True):
                why = "its pin failed"
                target = capture_process_stop_target(pid)
                if not process_fingerprint_matches(row, require_measured=True):
                    why = "another identity once pinned"
                elif (request := request_process_tree_kill(target)).get("requested"):
                    requests.append(request)
                    continue
                else:
                    why = f"its pin cannot be signalled: {request.get('error', '')}"
        except Exception as exc:  # a malformed item or a failed measurement: unconfirmed; the others still looked at
            why = f"{why}: {type(exc).__name__}"
        try:
            named = pid <= 0 or pid_is_alive(pid)
        except Exception:
            named = True
        if named:
            unconfirmed.append(f"{purpose} pid={pid} ({why})")
    if unconfirmed:
        log.warning("Recorded companions left running, not stopped as this installation's own: %s",
                    "; ".join(unconfirmed))
    return requests


def _limited_ledger_rows(drive_root: pathlib.Path) -> dict:
    """``(pid, purpose)``: the latest row; read without waiting, one regular file of ``LIMITED_LEDGER_CAP`` at most."""
    try:
        snapshot = _ledger_bytes(drive_root, LIMITED_LEDGER_CAP)
    except FileNotFoundError:
        return {}
    latest = {key: row for row, key in map(_ledger_line, snapshot.splitlines()) if key}
    return {(int(row["pid"]), str(row.get("purpose") or "")): row for row in latest.values()}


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
    between (a launch's late owed identities) keeps its record. ``settled``: the rows
    this sweep's confirmed passes left (``settle_launch``); what such a pass appended
    goes with its launch while the launch's last row is still that row, and so does a
    launch only the set named, which has no line to drop.
    """
    path = ledger_path(drive_root)
    dropped: List[Dict[str, Any]] = []
    try:
        from ouroboros.utils import jsonl_append_lock_path, replace_atomic
        from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

        lock_path = jsonl_append_lock_path(path)
        lock_fd = acquire_exclusive_file_lock(lock_path, timeout_sec=2.0, stale_sec=10.0, owner_aware_stale=True)
        if lock_fd is None:
            log.warning("process ledger rewrite skipped: append lock unavailable")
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
                ended = {custody_key(row) for row in settled if last.get(custody_key(row)) == row}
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
    means the forkserver died, which the supervisor already reads as this
    worker's exit 255. Arbitrary-argv services and skills cannot get a watchdog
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
    ends by that identity (``process_scope.end_owned_processes``). Older rows keep their group stop. The
    marker alone makes a launch: a leader birth the registration could not read only withholds the
    leader's own signal authority (``process_scope._unmeasured_leaders``), never its marker's reach."""
    from ouroboros.process_census import is_launch_marker

    return (not IS_WINDOWS and str(entry.get("purpose") or "").startswith(_LAUNCH_PURPOSES)
            and is_launch_marker(str(entry.get("scope_marker") or "")))


def _launch_target(entry: Dict[str, Any], copy: Any = ()) -> Dict[str, Any]:
    """``copy``: what the launch's ownership copy names, folded in like a pending copy: held unless the row names it."""
    pid, birth = int(entry.get("pid") or 0), str(entry.get("scope_birth") or "")
    if not birth and pid > 0 and "start_time" in (measured_identity_mismatch(entry).get("mismatches") or ()):
        # A measured BIRTH that differs refutes the leader: that pid is another process, no leader left to
        # judge (the marker reach still applies). A command-only change after an ``exec`` keeps the same pid
        # and birth: it stays the unmeasured leader, held unknown and unsignalled, never proven ended.
        pid = 0
    known = [item for item in entry.get("known_members") or [] if isinstance(item, dict)]
    return {"key": id(entry), "pid": pid, "birth": birth, "markers": [str(entry.get("scope_marker") or "")],
            "known": owed_after(known, (), copy, stale=True) if copy else known}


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
    exec'd its argv since, so its command hash no longer names it; a birth survives an exec and is not reused."""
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
    return [executor._settle_durable_record(path, record, wait=wait, ended=together.get(str(path)))
            for path, record in records]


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
    """What a launch still owes once one stop's answer ``observed`` meets the identities ``current`` names (what
    other stops of that launch recorded meanwhile). Only a stop that judged an identity can discharge it: one in
    ``judged`` (the exact identities that stop measured) and left out of its answer. Every other identity stays,
    and one either side holds stays held. ``stale``: ``observed`` may be older than ``current`` (a contended
    copy), so one only it names comes back held, without signal authority until a stop judges its chain."""
    from ouroboros.process_census import canonical_birth

    def name(item: Dict[str, Any]) -> tuple:
        return int(item.get("pid") or 0), canonical_birth(item.get("birth"))

    current = [item for item in current or [] if isinstance(item, dict)]
    named, held = {name(item) for item in current}, {name(item) for item in current if item.get("held")}
    judged = {name(item) for item in judged or () if isinstance(item, dict)}
    answer = [{**item, "held": True}
              if not item.get("held") and (name(item) in held or stale and name(item) not in named) else item
              for item in observed or [] if isinstance(item, dict)]
    answered = {name(item) for item in answer}
    return answer + [item for item in current if name(item) not in answered and name(item) not in judged]


def _lock_wait() -> float:
    """A stop's wait for the ledger lock: 2 s, or what is left of a running shutdown's one grace
    (``owned_shutdown.stop_deadline``), so one wait per service never adds up beyond it."""
    from ouroboros.owned_shutdown import stop_deadline

    deadline = stop_deadline()
    return 2.0 if deadline is None else max(0.0, min(2.0, deadline - time.monotonic()))


def custody_lock_budget() -> Any:
    """One pass's wait for the ledger lock, shared by all its publications, so a held lock costs it one ``_lock_wait``
    however many launches it publishes: returns what is left of it."""
    until = time.monotonic() + _lock_wait()
    return lambda: max(0.0, until - time.monotonic())


def latest_launch_row(drive_root: Any, fallback: Dict[str, Any], ledgers: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ledger's latest row of ``fallback``'s launch, else ``fallback``. ``ledgers``: one read per drive for a batch."""
    ledgers = {} if ledgers is None else ledgers
    drive = str(drive_root)
    if drive not in ledgers:
        ledgers[drive] = {custody_key(row): row for row in _read_ledger(pathlib.Path(drive))}
    return ledgers[drive].get(custody_key(fallback), fallback)


def _publish_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], judged: Any,
                  lock_timeout_sec: Optional[float]) -> tuple:
    """``_reconcile_owed``, whose failure is one launch's alone: ``(None, False)``, never the batch's signals."""
    try:
        return _reconcile_owed(drive_root, entry, known, judged, lock_timeout_sec)
    except Exception:
        log.warning("owed identities of process %s could not be published", entry.get("pid"), exc_info=True)
        return None, False


def _owed_names(items: Any) -> set:
    from ouroboros.process_census import canonical_birth

    return {(int(item.get("pid") or 0), canonical_birth(item.get("birth")), bool(item.get("held")))
            for item in items or [] if isinstance(item, dict)}


def _reconcile_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], judged: Any,
                    lock_timeout_sec: Optional[float]) -> tuple:
    """One stop's answer ``known`` into its launch's custody, UNDER the ledger's append lock: one locked read of the
    launch's latest row (by its marker, so a stop still registering needs no row of its own) and of its ownership
    copy (``_owned_copies``), ``owed_after`` with ``judged``, and, only when the ledger does not already name exactly
    that, one appended row and the set's copy. A row the ledger no longer holds covers nothing. The lock spans read and
    append so a parallel stop's member cannot be erased by a stale append. Returns ``(row, durable)``. ``row``: the
    launch's row as now persisted (the latest itself when nothing changed); ``None`` when it could not be reconciled:
    the ledger or the copy could not be read, the lock was unavailable or the append failed. ``durable``: a later judge
    reads ``known``. Without the lock or a readable ledger nothing is discharged, and the answer, added to what the
    launch already owed, lands as a pending ownership copy (the existing lock-free channel, which only adds: an
    identity only it names is held) unless the ledger read already names all of it. A launch no store names and whose
    row is unknown takes nothing: ``(entry, True)`` when it owes nothing, else ``(None, False)``."""
    from ouroboros.owned_shutdown import record_ledgered_process
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.utils import jsonl_append_lock_path

    path = ledger_path(drive_root)
    lock_path = jsonl_append_lock_path(path)
    wait = _lock_wait() if lock_timeout_sec is None else lock_timeout_sec
    lock_fd = acquire_exclusive_file_lock(lock_path, timeout_sec=wait, stale_sec=10.0, owner_aware_stale=True)
    try:
        readable, rows, _ = _read_ledger_records(pathlib.Path(drive_root), strict=False)
        stored = next((row for row in rows if custody_key(row) == custody_key(entry)), None)
        copies = _owned_copies(drive_root, [entry])
        copy = (copies or {}).get(id(entry))
        latest = stored or copy or (entry if entry.get("purpose") else None)
        if latest is None:
            return (entry, True) if not known else (None, False)
        current = owed_after(latest.get("known_members"), (), _copy_names(copy), stale=True)
        settled = lock_fd is not None and readable
        owed = owed_after(current, judged, known) if settled else owed_after(current, (), known, stale=True)
        row = {"ts": utc_now_iso(), **{key: value for key, value in latest.items() if key != "ts"},
               "known_members": owed}
        changed = _owed_names((stored or {}).get("known_members")) != _owed_names(owed)
        written = settled and (not changed or append_jsonl(
            path, row, ensure_record_boundary=True, lock_held=True, lock_timeout_sec=0.0))
    finally:
        if lock_fd is not None:
            release_exclusive_file_lock(lock_path, lock_fd)
    durable = written or (readable and stored is not None and not changed)
    try:
        if not durable:
            log.warning("owed identities of process %s are not reconciled in the ledger: kept as a pending "
                        "ownership copy", entry.get("pid"))
            durable = record_ledgered_process(drive_root, row, contended=True)
            if not durable:
                log.critical("owed identities of process %s were not recorded anywhere", entry.get("pid"))
        elif written and changed:
            record_ledgered_process(drive_root, row, judged=judged, timeout_sec=wait)
    except Exception:
        log.warning("owed identities of process %s are not in the ownership set", entry.get("pid"), exc_info=True)
    return ((row if changed else latest) if written and copies is not None else None), durable


def note_owed(drive_root: Any, entry: Dict[str, Any], known: List[Dict[str, Any]], *, judged: Any = (),
              lock_timeout_sec: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Reconcile a stop's answer into its launch's custody (``_publish_owed``): the launch's row as now persisted, or
    ``None`` when the caller must keep the launch unconfirmed."""
    return _publish_owed(drive_root, entry, known, judged, lock_timeout_sec)[0]


def write_ahead(custody: tuple, members: List[Dict[str, Any]], lock_timeout_sec: Optional[float] = None) -> bool:
    """Make what could outlive a stop's signal durable before that signal (``process_scope._write_ahead``); it
    discharges nothing and appends nothing the ledger already names. False when nothing a later judge reads names it."""
    return _publish_owed(*custody, members, (), lock_timeout_sec)[1]


def settle_launch(custody: tuple, outcome: Dict[str, Any], judged: List[Dict[str, Any]], lock_wait: Any) -> None:
    """Finish one pass over a launch (``process_scope.end_owned_processes``): its answer meets the launch's custody, and
    ``outcome`` then says what is really left, for every record of the launch alike. An identity another stop recorded
    outside what this pass ``judged`` is read once more: provably gone it is discharged, otherwise it stays owed and
    the launch stays unconfirmed, so nothing retires around it; custody that cannot be reconciled confirms nothing."""
    from ouroboros.process_scope import gone_identities

    drive_root, entry = custody
    known = outcome["known_members"]
    row = note_owed(drive_root, entry, known, judged=judged, lock_timeout_sec=lock_wait())
    answered = {(int(item["pid"]), str(item.get("birth"))) for item in known}
    others = [item for item in (row or {}).get("known_members") or []
              if isinstance(item, dict) and (int(item["pid"]), str(item.get("birth"))) not in answered]
    gone = gone_identities(others) if others else []
    if gone:
        row = note_owed(drive_root, entry, known, judged=[*judged, *gone], lock_timeout_sec=lock_wait())
    if row is None:
        outcome.update(exit_confirmed=False, custody="unavailable")
        return
    owed = [item for item in row.get("known_members") or [] if isinstance(item, dict)]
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
        pid, pgid = int(entry.get("pid") or 0), int(entry.get("pgid") or 0)
        if _fingerprint_matches(entry) or (pgid > 0 and process_group_has_live_members(pgid)):
            pending.append(f"process {pid} remains alive or unconfirmed")
    return pending


def process_stop_snapshot(drive_root: pathlib.Path, purposes: "set[str]") -> List[Dict[str, Any]]:
    """Capture this stop's ledger rows before an asynchronous shutdown request."""
    readable, entries = _read_ledger_strict(pathlib.Path(drive_root))
    if not readable:
        raise OSError("process custody ledger is unreadable or corrupt")
    return [entry for entry in entries if entry.get("purpose") in purposes and _fingerprint_matches(entry)]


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
        purpose = str(entry.get("purpose") or "")
        if (purpose not in purposes
                or (expected_entries is not None and entry not in expected_entries)
                or not _fingerprint_matches(entry, require_measured=True)):
            survivors.append(entry)
            continue
        pid = int(entry.get("pid") or 0)
        pgid = int(entry.get("pgid") or 0)
        from ouroboros.platform_layer import collect_descendant_pids, kill_pid_tree

        children = collect_descendant_pids(pid)
        deadline = time.monotonic() + max(0.0, timeout_sec)
        try:
            # Harness children lead their own groups. Capture and stop the PID
            # tree before its parent dies, then sweep the original group too.
            kill_pid_tree(pid)
            if pgid > 0:
                kill_process_group_id(pgid)
        except Exception:
            log.warning("Failed to stop ledgered process %s", pid, exc_info=True)
            failures.append(f"process {pid} signal failed")
            survivors.append(entry)
            continue
        while True:
            alive = (
                _fingerprint_matches(entry) or (pgid > 0 and process_group_has_live_members(pgid))
                or any(pid_is_alive(child) and not pid_is_zombie(child) for child in children)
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
    """Verify ledgered writers before repo replacement through the shared launch-custody selection."""
    from ouroboros.launch_custody import quiesce_services

    return quiesce_services(pathlib.Path(drive_root), timeout_sec)


def reap_orphaned_processes(
    drive_root: pathlib.Path,
    *,
    running_task_ids: Optional[Any] = None,
    live_owner_skills: Optional[set] = None,
    enforce_companion_reap: bool = False,
    retained_purposes: Optional[set[str]] = None,
) -> List[int]:
    """Kill ledgered processes whose owning generation/task is gone.

    ``running_task_ids`` is the live-owner set, or a zero-arg callable that
    produces it — read AFTER the ledger, never before (see below). ``None``
    still means UNKNOWN: no task-owner decision is taken at all.

    Rules:
      - dead pid / fingerprint mismatch → prune the entry, never kill;
      - current session's entries → keep (their owners are alive);
        EXCEPT task-scoped entries whose owner task is no longer running;
      - previous generations: task/session scopes → kill group + reap event;
        daemon scope → keep (installation-owned lifecycles).
      - a service launch's row (``_owned_service_row``, from the one selection, so a launch only
        an ownership copy names too: ``launch_custody.read_custody``) follows the same owners, but no dead or
        reused leader pid prunes it: its stop ends by launch identity in ONE pass, and only a
        confirmed end retires the row; a reaped pid and event name what that stop actually ended.
      - ``retained_purposes`` lets the lifecycle owner preserve legacy records
        of its installation-owned process, only after fingerprint identity
        matches. The ledger's drive root and exact recorded process remain the
        provenance; a purpose name alone never rescues a stale/recycled row.
      - skill COMPANIONS (purpose ``companion:<skill>:<name>``, recorded under
        daemon scope) are the exception to daemon-keep: reap when the owner skill
        is UNINSTALLED (not in ``live_owner_skills``) OR the entry is from a
        FOREIGN generation (``CompanionSupervisor.start()`` always re-spawns a
        fresh pid, so a fingerprint-matching companion from another generation is
        a stale duplicate that also blocks the re-spawn on a port conflict).
        Same-session companions are killed only when their owner is uninstalled.
        ``live_owner_skills`` (installed skill names, disk-derived) is passed in
        to keep this module policy-free; if None **or empty** the companion
        clause keeps everything (fail-safe — never mass-kill on missing info; an
        explicitly empty set is normalized to None below, so no caller can
        trigger a companion mass-reap by passing an empty install set). Transient
        not-live states (disabled / review / deps) are ``stop_skill``'s job, not
        the reaper's. ``enforce_companion_reap=False`` (default) is LOG-ONLY:
        records a ``process_would_reap`` event instead of killing — a safe first
        rollout; flip to True to enforce.
    """
    drive_root = pathlib.Path(drive_root)
    # Fail-safe (defense-in-depth): an explicitly EMPTY live_owner_skills means
    # UNKNOWN (keep-all), NOT "every skill uninstalled". The only production
    # producer (server._installed_skill_names) already coalesces an empty/failed
    # discovery to None; normalizing here too guarantees no caller can trigger a
    # companion mass-reap by handing in an empty set.
    if live_owner_skills is not None and not live_owner_skills:
        live_owner_skills = None
    from ouroboros.launch_custody import read_custody, retire_settled_jobs, windows_kept_row

    if IS_WINDOWS:
        retire_settled_jobs(drive_root)

    custody = read_custody(drive_root, strict=False, windows_legacy=True)
    entries, previous = custody.rows, custody.previous
    if not custody.readable or not entries:
        return []
    # A line this lenient read skipped may be a kept launch's later row: no Windows kept row leaves past it, a settled
    # one included (``retire_settled_jobs`` reads strictly); the others are still reaped, and those bytes stay.
    gap = custody.blind or IS_WINDOWS and any(
        line.strip() and not _ledger_line(line)[1] for line in previous.splitlines())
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
    for entry in entries:
        if IS_WINDOWS and (id(entry) in custody.unknown or windows_kept_row(entry)):
            named = gap or id(entry) in custody.copies or id(entry) in (custody.legacy or {})
            if entry.get("windows_job_settled") is not True or named or id(entry) in custody.unknown:
                survivors.append(entry)
            continue
        pid = int(entry.get("pid") or 0)
        scope = str(entry.get("scope") or "task")
        same_session = str(entry.get("session_id") or "") == _SESSION_ID
        # CHEAP PATH for the current generation's own session processes. The branch
        # further down keeps every same-session session entry regardless of what the
        # fingerprint said (``task_owner_gone`` is task-scope-only), so for a LIVE pid
        # the cheap path only ever KEEPS: an alive-but-RECYCLED same-session pid is
        # retained one generation (foreign next generation -> full fingerprint ->
        # prune), never killed. The skipped fingerprint only cost a `ps` per row on
        # every 600s tick (the startup sweep sees prior-generation rows as
        # foreign-session, so it saves nothing there). This is the hot majority of the ledger:
        # worker-pool members, the SyncManager, the local-model
        # server and keep-services are all scope="session".
        #
        # A DEAD pid deliberately FALLS THROUGH instead of pruning here: a session
        # service whose leader died while its process group is still alive is preserved
        # today by ``_service_group_survives_leader``, and a prune-on-dead shortcut would
        # throw that evidence away. Companions are excluded so the daemon-scope companion
        # rules below stay the only authority on them even for a malformed session-scope
        # row. This path only ever KEEPS — it can never authorize a kill.
        if (
            scope == "session"
            and same_session
            and pid > 0
            and not str(entry.get("purpose") or "").startswith("companion:")
            and pid_is_alive(pid)
            and not pid_is_zombie(pid)
        ):
            survivors.append(entry)
            continue
        leader_matches = _fingerprint_matches(entry)
        group_survives = not leader_matches and _service_group_survives_leader(entry)
        launch = _owned_service_row(entry)
        if not leader_matches and not group_survives and not launch:
            mismatch = measured_identity_mismatch(entry)
            if mismatch and not record_not_ours(drive_root, entry, mismatch):
                survivors.append(entry)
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
        # Skill companions (purpose "companion:<skill>:<name>", daemon scope):
        # reap when the owner skill is uninstalled OR the entry is from a foreign
        # generation (start() always re-spawns → another generation's companion
        # is a stale duplicate). Fail-safe: keep when the live set is unknown or
        # the purpose can't be parsed. Same-session companions are killed only
        # when their owner is uninstalled; foreign-generation ones always are.
        if purpose.startswith("companion:"):
            parts = purpose.split(":", 2)
            owner_skill = parts[1] if (len(parts) >= 3 and parts[0] == "companion") else ""
            owner_uninstalled = (
                bool(owner_skill)
                and live_owner_skills is not None
                and owner_skill not in live_owner_skills
            )
            reapable = (
                live_owner_skills is not None
                and bool(owner_skill)
                and (owner_uninstalled or not same_session)
            )
            if not reapable:
                survivors.append(entry)
                continue
            if not enforce_companion_reap:
                # First-rollout safety: record the intent, do NOT kill yet.
                append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
                    "ts": utc_now_iso(),
                    "type": "process_would_reap",
                    "pid": pid,
                    "pgid": int(entry.get("pgid") or 0),
                    "purpose": purpose,
                    "owner_skill": owner_skill,
                    "reason": "owner_uninstalled" if owner_uninstalled else "foreign_generation",
                    "stale_session": str(entry.get("session_id") or ""),
                })
                survivors.append(entry)
                continue
            # enforce → fall through to the kill block below
        elif scope == "daemon" or (same_session and not task_owner_gone):
            survivors.append(entry)
            continue
        if launch:
            measured.append(entry)  # ended below, with the others, in one pass
            continue
        try:
            pgid = int(entry.get("pgid") or 0)
            if pgid > 0:
                kill_process_group_id(pgid, **({"exclude_pids": retained_roots} if retained_roots else {}))
            if pgid <= 0 or (retained_roots and pid_is_alive(pid)):
                from ouroboros.platform_layer import kill_pid_tree

                kill_pid_tree(pid, exclude_pids=retained_roots)
            reaped.append(pid)
            append_jsonl(drive_root / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(),
                "type": "process_reaped",
                "pid": pid,
                "pgid": int(entry.get("pgid") or 0),
                "purpose": entry.get("purpose"),
                "scope": scope,
                "owner_task": owner_task,
                "stale_session": str(entry.get("session_id") or ""),
            })
        except Exception:
            log.warning("Failed to reap ledgered process %s", pid, exc_info=True)
            survivors.append(entry)
    ended = end_service_rows(drive_root, measured, retained=retained_roots)
    settled: List[Dict[str, Any]] = []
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
                "ts": utc_now_iso(), "type": "process_reaped", "pid": int(entry.get("pid") or 0),
                "pgid": int(entry.get("pgid") or 0), "purpose": entry.get("purpose"),
                "scope": str(entry.get("scope") or "task"), "owner_task": str(entry.get("owner_task") or ""),
                "stale_session": str(entry.get("session_id") or ""), "reach": "launch identity",
                "ended": outcome["ended"]})
    _rewrite_ledger(drive_root, survivors, previous=previous, settled=settled)
    return reaped

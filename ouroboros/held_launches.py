"""What proves a launch's process group, and what is still known once that proof is gone: an exited child whose owner
holds its number (``contained_popen``), and an earlier server's maintenance row that has only a number. Both kinds end
through ``process_custody``'s one ledger row and one pass; nothing here signals by number."""

from __future__ import annotations

import contextlib
import logging
import pathlib
import threading
import time
from typing import Any, Dict, List, Optional

from ouroboros import process_custody as pc
from ouroboros.platform_process_target import windows_end_tree, windows_tree_owed
from ouroboros.process_containment import process_group_liveness

log = logging.getLogger(__name__)

# One pass over held children at a time: a lane thread that sees its child exit under another thread's pass waits for
# that pass to say how it ended, instead of letting the number go between its signal and its answer.
_PASS = threading.Lock()
_WINDOWS_PASS_SEC = 2.0  # how long one pass waits for what its Windows children started, all of them together
_ASKED_LOOK_SEC = 0.25  # how long one step of Panic looks for the Windows ends it asked for, all of them together


def measured_row(entry: Dict[str, Any]) -> Dict[str, Any]:
    """An older release's service or maintenance row, while its leader (its corpse too) is there to prove its group, as
    a launch: with that leader's birth and an ``instance`` of its own, so its stop is the measured one and what that
    stop still owes outlives the leader and its PID. It claims no marker: none was planted. Any other row as it is."""
    from ouroboros.process_census import birth_text

    pid, purpose = pc._led_group(entry), str(entry.get("purpose") or "")
    if (pc.IS_WINDOWS or pid <= 0 or not (purpose == "maintenance" or purpose.startswith(pc._LAUNCH_PURPOSES))
            or pc._owned_service_row(entry) or not pc.pid_is_alive(pid) or pc._recorded_identity(entry)[0] is not True):
        return entry
    birth = birth_text(pid)
    if not birth or pc._recorded_identity(entry)[0] is not True:  # read between two proofs: the same process's own
        return entry
    return {**entry, "instance": entry.get("instance") or pc._instance(entry), "scope_birth": birth}


def met_leader(entry: Dict[str, Any]) -> bool:
    """A maintenance row whose first process is still there, or may be: asked before anything else about that row is
    read. Once that process is gone nobody can ask what it knew, so whoever met it says so (``note_met_leader``)."""
    pid = int(entry.get("pid") or 0)
    return (not pc.IS_WINDOWS and entry.get("purpose") == "maintenance" and pid > 0
            and not pc.pid_provably_gone(pid) and not pc.measured_identity_mismatch(entry))


def _as_launch(entry: Dict[str, Any]) -> Dict[str, Any]:
    """``entry`` under a key of its own: an unmarked row gets its ``instance``, so a later process with that PID neither
    takes nor clears what is said of it."""
    return entry if pc.custody_key(entry)[0] == "launch" else {**entry, "instance": pc._instance(entry)}


def note_met_leader(drive_root: Any, entry: Dict[str, Any], lock_timeout_sec: Optional[float] = None) -> tuple:
    """Put ``exit_unmeasured`` on this very launch before anything of it is signalled or passed by: ``(row, durable)``
    as ``_reconcile_owed`` answers. A fact, no right to stop; not ``durable``: nothing may be signalled. A pass that
    confirms the end closes the row, and so does a later one that finds the leader gone and its group empty; on Windows
    only a tree seen to end whole does (``process_custody.tree_left_unended``)."""
    return pc._publish_owed(drive_root, _as_launch(entry), [], (), lock_timeout_sec, unmeasured=True)


def noted_row(drive_root: Any, entry: Dict[str, Any], noted: Dict[int, tuple]) -> Dict[str, Any]:
    """The row a sweep settles once it has confirmed the end of ``entry``: as its note left it (``noted``: ``id(entry)`` to
    what ``note_met_leader`` answered), read again where no store but a pending copy took that note, else ``entry``."""
    row, durable = noted.get(id(entry), (None, False))
    return row or durable and pc.note_owed(drive_root, _as_launch(entry), []) or entry


def met_leader_unconfirmed(entry: Dict[str, Any], outcome: Dict[str, Any]) -> bool:
    """A pass over a maintenance launch met its leader and could not confirm the end (``process_custody.settle_launch``)."""
    if outcome["exit_confirmed"] or entry.get("purpose") != "maintenance":
        return False
    pid = int(entry.get("pid") or 0)
    return pid in outcome["ended"] or pid in outcome["already_gone"] or not pc.pid_provably_gone(pid)


def unproven_group(entry: Dict[str, Any], outcome: Optional[Dict[str, Any]] = None) -> bool:
    """An earlier generation's maintenance row of which only a number is left: its leader is provably gone, a live group
    answers to that number, and nothing shows it is this launch's own: no recorded or marked member, no stop that met
    the leader and could not confirm its end, no failed read (``outcome``: a launch row's pass). Its owner died
    with its server and its number may be another program's by now, so it is neither signalled nor waited for. A
    service, a row of this generation and whatever could not be read are never such a row."""
    from ouroboros.process_scope import UNVERIFIED_GROUP

    if (pc.IS_WINDOWS or entry.get("purpose") != "maintenance" or entry.get("scope") != "session" or entry.get("owner_task")
            or str(entry.get("session_id") or "") in ("", pc._SESSION_ID) or entry.get("known_members")
            or entry.get("exit_unmeasured")):
        return False
    if outcome is None:
        if pc._owned_service_row(entry):
            return False
    elif (outcome["census_failed"] or outcome["survivors"] or outcome["known_members"] or outcome.get("custody")
          or (outcome.get("row") or {}).get("exit_unmeasured")
          or {item["reason"] for item in outcome["unverified"]} != {UNVERIFIED_GROUP}):
        return False
    group = pc._led_group(entry)
    return group > 0 and pc.pid_provably_gone(group) and process_group_liveness(group) is True


def remember_launch_members(drive_root: Any) -> tuple:
    """Before workers end: name in each launch's custody (``_write_ahead``) the live members that only its group or a
    parent chain shows, whatever drive of the installation keeps it (a helper's service lies on the helper's own). An
    exited leader proves its group only while the worker that started it holds it, and a chain lasts as long as its
    links; a member named here proves itself after. One table read, none without a launch, within the stop's own bound:
    a shorter one would refuse an update whose stop could still read the table. Answers ``(failed,
    unproven)``: why what the table shows may stay unnamed (an ordinary update then ends no worker), and which
    services' groups nothing in it proves, only told: their rows block an update by themselves. A launch whose own
    record cannot be read counts only while something of it may still run: a helper's broken folder whose processes
    ended holds up no update."""
    from ouroboros import process_scope as scope
    from ouroboros.launch_custody import read_custody

    custody = read_custody(drive_root, strict=False, every_drive=True)
    gaps = [note for note in (custody.blind, "" if custody.readable else "the process ledger cannot be read") if note]
    launches = [entry for entry in custody.rows if pc._owned_service_row(entry) and pc._led_group(entry)]
    if not launches:
        return "; ".join(gaps), ""
    if (spared := pc.spared_daemon_roots(drive_root)) is None:
        return "; ".join([*gaps, "the installation's daemon roots cannot be read"]), ""
    drives = {pc.custody_key(record["ledger_entry"]): record.get("drive_root") for record in custody.records
              if isinstance(record.get("ledger_entry"), dict)}
    _, prepared, terms = scope._owned_reach([
        {**pc._launch_target(entry, custody.copies.get(id(entry)) or ()),
         "custody": (pathlib.Path(drives.get(pc.custody_key(entry)) or drive_root), entry)} for entry in launches], spared)
    env_rows, share = terms.pop("env_rows"), scope._grace_share()
    rows = scope.census(terms["markers"], **({} if share is None else {"timeout": min(5.0, share)}),
                        **({} if env_rows is None else {"env_rows": env_rows}))
    if rows is None:
        return "; ".join([*gaps, "the process table cannot be read"]), ""
    view = scope.scope_members(rows, **terms)
    if refused := scope._write_ahead(prepared, False, pc.custody_lock_budget())(view):
        gaps.append(f"custody could not name process {', '.join(map(str, sorted(refused)))}")
    unread = {item.get("target") for item in view["captured_unverified"]}
    alive = {key for pid, row in view["members"].items() if row.state == scope.IDENTITY_ALIVE
             for key in view["origins"].get(pid, ())}

    def loose(entry: Dict[str, Any]) -> bool:
        return id(entry) in unread or not entry.get("scope_birth") and pc._service_group_survives_leader(entry)

    def names(entries: Any) -> str:
        return ", ".join(sorted({f"{entry['purpose']} pid={entry['pid']}" for entry in entries}))

    if unknown := names(entry for entry in launches if id(entry) in custody.unknown and (
            id(entry) in alive or loose(entry) or pc.recorded_alive(entry))):
        gaps.append(f"the own record of {unknown} cannot be read")
    return "; ".join(gaps), names(entry for entry in launches if (
        entry["purpose"] != "maintenance" and loose(entry)))  # maintenance is the server's own: no worker proves it


def _noting(drive_root: Any, entry: Dict[str, Any], noted: Dict[int, tuple], lock_wait: Any) -> Any:
    """What an ordinary Windows stop calls before its first request (``windows_end_tree``): the launch's row says that its
    tree has not been seen to end, and nobody is asked until a store holds that. The handles that prove what a root
    started end with this process: whoever ended it in between would leave an exited root and a row with nothing left."""
    def put() -> bool:
        if not noted.get(id(entry), (None, False))[1]:
            noted[id(entry)] = note_met_leader(drive_root, entry, lock_wait() if lock_wait else None)
        return noted[id(entry)][1]

    return put


def _discharge(drive_root: Any, entry: Dict[str, Any], lock_timeout_sec: Optional[float] = None) -> None:
    """This process has seen the launch's Windows tree end whole: what it noted goes, with the row. Another process's note
    stays: what that one's stop had cut loose before, no table shows this one."""
    row = pc.note_owed(drive_root, _as_launch(entry), [], lock_timeout_sec=lock_timeout_sec)
    if row and row.get("exit_unmeasured") and not pc.tree_left_unended(row):
        _retire_launch(pathlib.Path(drive_root), row, measured=True)


def end_windows_child(drive_root: Any, proc: Any, *, force: bool, wait: float = 2.0, lock_wait: Any = None) -> bool:
    """``windows_end_held`` for a child of this process, by its launch's row where it has one: noted before anybody of its
    tree is asked, or once it has exited beside something still in doubt, and closed when that tree has ended whole."""
    from ouroboros import platform_layer

    entry = vars(proc).get("_ouroboros_custody") if drive_root else None
    put = _noting(drive_root, entry, {}, lock_wait) if entry else None
    whole = platform_layer.windows_end_held(proc, force=force, wait=wait, before=put)
    if entry and whole:
        _discharge(drive_root, entry, lock_wait() if lock_wait else None)
    elif entry and proc.poll() is not None:
        put()
    return whole


def end_recorded(drive_root: Any, entry: Dict[str, Any], *, named: Optional[Dict[str, Any]] = None, retained: Any = (),
                 noted: Optional[Dict[int, tuple]] = None, at_once: bool = False, lock_wait: Any = None) -> bool:
    """``process_custody.signal_recorded`` for a process only a record names, on Windows noted and closed as
    ``end_windows_child`` does it. ``named``: the row that proves the process, where ``entry`` only names its launch.
    ``noted``: a sweep's own, which settles its rows itself. ``at_once`` (Panic): the request goes first, and only what
    one short look after it does not see ended is noted."""
    named = named or entry
    if not pc.IS_WINDOWS:
        return pc.signal_recorded(named, retained)
    pid = int(named.get("pid") or 0)
    if at_once:
        whole = pc.signal_recorded(named, retained, at_once=True)
        if not whole and windows_tree_owed(pid):
            note_asked_trees([(drive_root, entry)], retained)
            whole = not windows_tree_owed(pid)
        return whole
    put = _noting(drive_root, entry, {} if noted is None else noted, lock_wait)
    whole = pc.signal_recorded(named, retained, before=put)
    if whole and noted is None:
        _discharge(drive_root, entry, lock_wait() if lock_wait else None)
    elif not whole and windows_tree_owed(pid) and pc.pid_provably_gone(pid):
        put()
    return whole


def note_asked_trees(asked: List[tuple], retained: Any = ()) -> None:
    """After a step of Panic has asked everybody it names (``(drive root, Popen or custody row)``): one short look, for
    all of them together, at which Windows trees ended, and the note of each that is still owed. Never before that
    step's last request, and no wait for a lock."""
    until, owed = time.monotonic() + _ASKED_LOOK_SEC, []
    for root, one in asked if pc.IS_WINDOWS else ():
        pid, row = (one.get("pid"), one) if isinstance(one, dict) else (one.pid, vars(one).get("_ouroboros_custody"))
        if windows_tree_owed(pid):
            owed.append((root, pid, row))
            with contextlib.suppress(Exception):
                windows_end_tree(pid, "", retained, wait=max(0.0, until - time.monotonic()), force=True, before=lambda: True)
    for root, pid, row in owed:
        try:
            if row and root and not windows_tree_owed(pid):
                _discharge(root, row, 0.0)
            elif not row or not root or not note_met_leader(root, row, 0.0)[1]:
                log.critical("what process %s started is not proven ended, and no record says so", pid)
        except Exception:
            log.critical("the record of what process %s started could not be settled", pid, exc_info=True)


def still_ending(proc: Any) -> bool:
    """A held child that runs, or whose Windows tree a stop has asked for and not seen end: its own exit is not that."""
    return proc.poll() is None or pc.IS_WINDOWS and windows_tree_owed(getattr(proc, "pid", 0))


def end_held_launches(children: List[tuple]) -> None:
    """End those children this process holds (``(drive root, Popen)``) that are ``still_ending``, and what each started:
    the held launches in one measured pass, any other child by its own tree. A held child is never signalled before the table
    was read and what could outlive it is durable: what it started in a session of its own is found only through it,
    and no marker shows on a macOS system program. An unread table therefore leaves it running for the next pass, as a
    failed one does. A launch still entering custody has no row yet: it is found by its marker. Windows has no held
    launches: each process there ends by its own birth, the child itself last, and the same doubts leave it running, a
    row that could not say so first among them (``end_windows_child``)."""
    from ouroboros import platform_layer
    from ouroboros.process_scope import end_held_processes

    with _PASS:
        running = [(root, proc) for root, proc in children if still_ending(proc)]
        launches = [(root, proc, vars(proc).get("_ouroboros_scope_marker")) for root, proc in running
                    if vars(proc).get("_ouroboros_group_held") and vars(proc).get("_ouroboros_scope_marker")]
        deadline, lock_wait = time.monotonic() + _WINDOWS_PASS_SEC, pc.custody_lock_budget() if pc.IS_WINDOWS else None
        for root, proc in running:
            if not any(proc is launch for _drive, launch, _marker in launches):
                with contextlib.suppress(Exception):
                    if pc.IS_WINDOWS:  # ``taskkill /T`` would follow the number to another program's child
                        end_windows_child(root, proc, force=False, wait=max(0.0, deadline - time.monotonic()),
                                          lock_wait=lock_wait)
                    else:
                        platform_layer.kill_process_tree(proc)
        try:
            if launches:
                end_held_processes([{"key": id(proc), "proc": proc, "markers": [marker], "drive_root": root, "custody": (
                    root, vars(proc).get("_ouroboros_custody") or {"pid": proc.pid, "scope_marker": marker})}
                    for root, proc, marker in launches], graceful=False, unread_kill=False)
        except Exception:
            log.warning("Not every held child could be ended", exc_info=True)


def settle_held_launch(drive_root: Any, proc: Any, *, interrupted: bool = False, final: bool = False) -> bool:
    """Close the custody of an exited child whose number its owner still holds (``contained_popen``), before it lets go:
    until then the group is certainly this launch's. After an exit of its own an empty group retires the launch's row
    at once, without a census; whatever still runs there, or could not be read, gets the measured pass, and only a
    confirmed end retires the row. A child that was ``interrupted``, or died of a signal, before a pass measured it may
    have left something no empty group shows: its row says ``exit_unmeasured`` first, and stays for the next sweep.
    ``final``: the owner is stopping for good, so this waits for no other pass, which is then left to answer, and starts
    none for such a child. Afterwards the number may be anybody's, so what is left is owed by what is on the row: False
    while a doubt about it could not be written, the number still held, for the caller to ask again. A child that is
    running, or that nobody held, is left alone."""
    from ouroboros.platform_layer import retained_child_group

    if vars(proc).get("_ouroboros_group_held", False) is False or proc.poll() is None:
        return True
    entry, turn, told = getattr(proc, "_ouroboros_custody", None), _PASS.acquire(blocking=not final), True

    def doubt() -> bool:
        nonlocal entry
        row, durable = pc._publish_owed(drive_root, entry, [], (), None, unmeasured=True)
        entry = row or entry
        return durable

    try:
        held = vars(proc).get("_ouroboros_group_held", False)  # None: a confirmed stop has measured it and let go
        if held is False:
            return True
        ended, cut = held is None, bool(held) and (interrupted or (proc.poll() or 0) < 0)
        if not turn:  # another pass may be on this very child: its answer closes the row, this one only adds the doubt
            if entry and not ended:
                doubt()
            return False
        try:
            if cut:
                told = not entry or doubt()
            else:
                ended = ended or process_group_liveness(proc.pid) is False
            if entry and told and not ended and not (cut and final):
                outcome = pc.end_service_rows(drive_root, [entry])[id(entry)]
                ended, told = outcome["exit_confirmed"], outcome.get("custody") != "unavailable"
            if entry and ended and not cut:
                _retire_launch(pathlib.Path(drive_root), entry, measured=held is None)
        except Exception:
            log.warning("custody of ended process %s could not be closed; its record is kept", proc.pid, exc_info=True)
            told = not entry or ended or doubt()
        finally:
            if held and told:
                retained_child_group(proc, release=True, measured=ended and not cut, wait=1.0)
        return told
    finally:
        if turn:
            _PASS.release()


def _retire_launch(drive_root: pathlib.Path, entry: Dict[str, Any], *, measured: bool) -> None:
    """Drop one ended launch's row; one that still owes a member stays for a pass that reads its marker, and so does one
    that owes a measurement (``exit_unmeasured``), unless a later pass ``measured`` it through its live leader. A noted
    ``entry`` that no lock let into the ledger goes from the ownership set, the one store that names it."""
    for attempt in range(3):  # a parallel compaction moves the prefix: read again
        rows, previous = pc._read_ledger_records(drive_root, strict=False)[1:]
        row = next((row for row in rows if pc.custody_key(row) == pc.custody_key(entry)),
                   entry if measured and not attempt and entry.get("exit_unmeasured") else None)
        if row is None or row.get("known_members") or row.get("exit_unmeasured") and not measured:
            return
        pc._rewrite_ledger(drive_root, [other for other in rows if other is not row], previous=previous, settled=[row])

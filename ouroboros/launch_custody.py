"""One selection of what service launches exist and what each still owes, for every custody consumer.

A launch's debt lives in three stores that lag each other by design: its drive's ledger, the installation's ownership
document, and the pending copies a stop writes when it cannot take the ledger lock. No store is the whole, so every
consumer combines them by LAUNCH before it filters by owner: a stale copy cannot hide what the ledger names, and a
compacted ledger cannot hide what only a copy names. An unreadable store is reported, never read as empty.
No new store. Reading the stores and observing their processes do not authorize a signal.

Kept services (``start_service(keep_alive=True)``, a task's ``service_teardown=keep``) are one such selection: the
session-scope service launches a task left running, read here for every reader (Activity › Background, the Runtime
section, ``stop_service(service_id=...)``, the spare of a worker kill, Panic's request), whatever worker started them,
and stopped through the one owned stop.
"""

from __future__ import annotations

import logging
import pathlib
import re
import stat
import sys
import time
from itertools import chain
from typing import Any, Dict, List, Literal, NamedTuple, Optional, TypedDict

from ouroboros import process_custody as pc
from ouroboros.utils import file_identity

log = logging.getLogger(__name__)


class LaunchCustody(NamedTuple):
    readable: bool  # the ledger of the drive asked about
    rows: List[Dict[str, Any]]  # its latest row per key, then every launch only another store or drive names
    copies: Dict[int, List[Dict[str, Any]]]  # {id(row): what the launch's ownership copy names}
    unknown: set  # id(row) of each launch whose stores could not be read whole
    blind: str  # why a launch no row here names may exist (the set unreadable, a damaged copy nothing attributes)
    previous: bytes  # the ledger bytes its rows came from, for that ledger's compaction
    records: List[Dict[str, Any]]  # the ownership set as read
    damaged: frozenset[str] = frozenset()  # pending record ids, including unmarked writers


def read_custody(drive_root: Any, *, strict: bool = True, every_drive: bool = False, watch=None,
                 ledger_reads=None, checkpoint=None, pid_versions=None, owners=None) -> LaunchCustody:
    """A launch's row is its own drive's latest (one read per drive) or, once that is gone, its ownership copy's; what
    the copy names beside it comes with it (``process_custody._launch_target``). Rows are as stored, so a sweep's
    survivors still match its ledger. Without ``every_drive`` a launch of another drive stays out: a sweep compacts
    only this drive's ledger. What cannot be read makes its launch ``unknown``; what no row can attribute (a damaged
    copy of a launch nothing else names, an unreadable set) makes the selection ``blind`` for every owner. ``watch`` sees
    each carrier (shared, or a launch's own ledger) before its read; ``owners`` takes other works' launches as their copies say."""
    from ouroboros.owned_shutdown import PENDING_DIRNAME, _ledgered_launch, installation_root, owned_processes_path, owned_records

    here = pathlib.Path(drive_root).resolve(strict=False)
    if watch is not None:
        owner_set = owned_processes_path(installation_root(here))
        watch(pc.ledger_path(here), owner_set, owner_set.with_name(PENDING_DIRNAME), shared=True)
    readable, stored, previous = pc._read_ledger_records(pathlib.Path(drive_root), strict=strict)
    rows = list(stored)
    ledgers = {here: (readable, {pc.custody_key(row): row for row in rows})}
    copies: Dict[int, List[Dict[str, Any]]] = {}
    unknown: set = set()
    blind = "Windows process records lost; restart Windows to exclude prior writers" if pc.WINDOWS_GAP.match(previous) else ""
    records: List[Dict[str, Any]] = []
    damaged: set = set()
    try:
        records = owned_records(drive_root, strict=True, only=set(), damaged=damaged, pid_versions=pid_versions)
    except Exception as exc:
        log.warning("ownership set of %s could not be read: %s", drive_root, exc)
        blind = "the ownership set cannot be read: state/owned_processes.json, or a copy waiting beside it, may name more launches, and a restart does not repair it"
        unknown.update(id(row) for row in rows if pc.custody_key(row)[0] == "launch")
    for record in records:
        if checkpoint is not None:
            checkpoint()
        if not _ledgered_launch(record):
            continue
        copy = record["ledger_entry"]
        key = pc.custody_key(copy)
        local = key in ledgers[here][1]
        owner = str(copy.get("owner_task") or record.get("owner_task") or record.get("task_id") or "")
        others = every_drive and owners is not None and owner and owner not in owners  # its copy tells whose a damaged one is
        home = here if local or others else pathlib.Path(record.get("drive_root") or here).resolve(strict=False)
        if home != here and not every_drive:
            continue
        if home not in ledgers:
            if watch is not None:
                watch(pc.ledger_path(home))
            found, other, _bytes = pc._read_ledger_records(home, strict=strict)
            ledgers[home] = (found, {pc.custody_key(row): row for row in other})
        found, by_key = ledgers[home]
        row = by_key.get(key, copy)
        if not local:
            rows.append(row)
        copies[id(row)] = pc._copy_names(copy)
        if not found:
            unknown.add(id(row))
    launches = {pc.custody_record_id(row): row for row in rows if pc.custody_key(row)[0] == "launch"}
    for record_id in damaged:
        if record_id in launches:
            unknown.add(id(launches[record_id]))
        elif record_id.startswith("launch-"):
            blind = f"a pending ownership copy ({record_id}) cannot be read, and no other store says whose launch it is"
    if ledger_reads is not None:
        ledger_reads.update(ledgers)  # let a folder reader reuse its already addressed ledger
    return LaunchCustody(readable, pc.without_superseded(rows), copies, unknown, blind, previous, records, frozenset(damaged))


def unsettled_rows(drive_root: Any, owners: Any, *, gaps: Optional[List[str]] = None, member_rows=None) -> List[tuple]:
    """Writers still held: ``(row, "live" | "unknown" | "unreadable")``. Read only, never a stop.
    Raises when the drive's ledger cannot be read, or when nothing else answers and a launch may exist that no row
    attributes. Tree readers supply the canonical member records already read in their census: a helper's
    own ledger can be its only record. A single-drive reader also sees installation-wide registrations."""
    found, notes, readable = writer_selection(drive_root, owners, member_rows=member_rows)
    if not readable:
        raise OSError("process_custody_unreadable")
    if gaps is not None:
        gaps.extend(notes)
    elif notes and not found:
        raise OSError(f"process_custody_unknown: {'; '.join(notes)}")
    return found


def writer_selection(drive_root: Any, owners=None, *, keep=None, member_rows=None) -> tuple[list[tuple], list[str], bool]:
    """Writer holds, gaps and primary-ledger readability. None is the whole-profile Reset check."""
    pid_versions: list[dict] = []
    ledgers = {}
    custody = read_custody(drive_root, every_drive=True, ledger_reads=ledgers, pid_versions=pid_versions)
    if not custody.readable:
        return [], [], False
    notes = [custody.blind] if custody.blind else []
    execution = _writer_execution_rows(drive_root, owners, member_rows, ledgers, notes) if member_rows else ()
    other, found, reused = [], [], set()
    for row in _writer_rows(custody, owners, pid_versions, execution):
        if keep is not None and not keep(row):
            continue
        if not _singleton_task_row(row):
            other.append(row)
        elif (state := _singleton_task_state(row)) == "reused":
            reused.add(row["pid"])
        elif state != "settled":
            found.append((row, state))
    for row, state in unsettled_selection(drive_root, other, custody):
        # A damaged publication can be the sole reason a vanished launch still holds.
        found.append((row, "unreadable" if state == "unknown" and id(row) in custody.unknown else state))
    damaged = {int(rid[4:]) for rid in custody.damaged if re.fullmatch(r"pid-[0-9]{1,10}", rid)}
    if reused & damaged or (owners is None and any(
            _singleton_task_state({"pid": pid}) != "settled" for pid in damaged - reused)):
        notes.append("a pending process ownership copy cannot be read")
    if owners is None and reused:
        # Reset has no bounded member selection to account for the replacement.
        notes.append("a process number was reused and its replacement's profile custody is unknown")
    return found, notes, True


def _writer_drives(root, paths, notes):
    """Prove each installation spelling once; never resolve a recorded child or use it as the IO root."""
    from ouroboros.config import resolve_data_dir
    from ouroboros.confined_files import native_name
    from ouroboros.task_custody import child_layout_owner

    aliases = {str(root): True}
    configured = str(resolve_data_dir())

    def binds(prefix):
        name = str(prefix)
        if not prefix.is_absolute() and name != configured:  # the writer's cwd is otherwise unknown
            return False
        if name not in aliases:
            try:
                aliases[name] = prefix.samefile(root)
            except (OSError, ValueError):
                aliases[name] = False
        return aliases[name]

    for path in paths:
        if str(path) in (str(root), configured) and binds(path):
            continue
        # Recognize the child lexically even after its folder has been retired.
        suffix = next((tail for tail in (path.parts[-4:], path.parts[-2:]) if child_layout_owner(tail)), ())
        if suffix and all(map(native_name, suffix)) and binds(path.parents[len(suffix) - 1]):
            yield root.joinpath(*suffix)
        elif suffix or not binds(path):  # an older spelling of the installation itself needs no extra read
            notes.append("a task execution ledger address is outside its layout")


def _writer_execution_rows(drive_root, owners, member_rows, ledgers, notes):
    """One strict read per recorded execution drive, including a retry's shared store. No history walk."""
    from ouroboros.confined_files import open_confined_file
    from ouroboros.owned_shutdown import installation_root
    from ouroboros.task_custody import child_drive_candidates

    here = pathlib.Path(drive_root).resolve(strict=False)
    root = installation_root(drive_root)
    paths = (path for owner in owners for path in child_drive_candidates(member_rows.get(owner, {})))
    for drive in sorted(set(_writer_drives(root, paths, notes)) - {here}):
        if drive in ledgers:
            readable, by_key = ledgers[drive]
            rows = by_key.values()
        else:
            try:
                with open_confined_file(root, pc.ledger_path(drive).relative_to(root).parts)[0] as handle:
                    readable, rows, _ = pc._read_ledger_records(drive, strict=True, snapshot=handle.read())
            except FileNotFoundError:
                continue
            except OSError:
                readable = False
        if not readable:
            notes.append("a task execution ledger cannot be read")
            continue
        yield from (row for row in rows if row.get("scope") == "task" and row.get("owner_task") in owners)


def _writer_rows(custody, owners, pid_versions, execution):
    """Only launch IDs identify a generation. Compare PID copies without the ledger's timestamp."""
    copies = (copy for record in chain(custody.records, pid_versions)
              if record.get("kind") == "supervised" and isinstance(copy := record.get("ledger_entry"), dict)
              and copy.get("owner_task") == record.get("owner_task") and _singleton_task_row(copy))
    seen, launches = {}, set()
    for row in chain(custody.rows, execution, copies):
        if owners is not None and str(row.get("owner_task") or "") not in owners:
            continue
        key = pc.custody_key(row)
        if key[0] == "launch":
            if key in launches:
                continue
            launches.add(key)
        elif _singleton_task_row(row):
            comparable = {key: value for key, value in row.items() if key != "ts"}
            versions = seen.setdefault(key, [])
            if comparable in versions:
                continue
            versions.append(comparable)
        yield row


PROCESS_EXIT_UNCONFIRMED = "process exit has not been confirmed"


def unconfirmed_process_blocker(row: dict, state: str) -> dict[str, Any]:
    """An observed record with unknown exit, distinct from a failed custody read."""
    detail = (f"launch of process {row.get('pid')} unobserved" if pc._owned_service_row(row)
              else PROCESS_EXIT_UNCONFIRMED)
    kind = "process_custody_unreadable" if state == "unreadable" else "process_exit_unconfirmed"
    return {"kind": kind, "pid": row.get("pid"), "detail": detail}


def _singleton_task_row(entry: dict) -> bool:
    """A task PID that alone answers for its row, on Windows too: no launch, no group, no stop's note beside it."""
    purpose = str(entry.get("purpose") or "")
    return (entry.get("scope") == "task" and bool(entry.get("owner_task"))
            and not any(entry.get(key) for key in ("scope_marker", "known_members", "exit_unmeasured"))
            and purpose != "maintenance" and not purpose.startswith(pc._LAUNCH_PURPOSES))


def _fingerprint_birth(entry: dict, *, at_spawn: bool = False) -> str | None:
    """Reuse the sampled token; only at spawn may we qualify Linux ticks with this boot."""
    from ouroboros.process_identity import birth_identity

    fp = entry.get("fingerprint")
    if isinstance(fp, dict):
        token = fp.get("start_time_boot") or fp.get("start_time")
        if parsed := birth_identity(token):
            if at_spawn and parsed[0] == "ticks":
                from ouroboros import platform_layer as pl

                # Retry a transient boot-id failure without resampling the PID.
                if pl.IS_LINUX and (boot := pl._proc_boot_id()):
                    qualified = f"{parsed[1]}.{boot}"
                    if birth_identity(qualified):
                        return qualified
            return token
    return None


def _singleton_task_state(entry: dict) -> str:
    """Judge the recorded helper, not whichever program currently holds its PID (#5784)."""
    from ouroboros.platform_layer import process_group_id
    from ouroboros.process_identity import birth_identity, observe_process, same_birth

    pid = entry.get("pid")
    if type(pid) is not int or not 0 < pid < (2**32 if pc.IS_WINDOWS else 2**31):
        return "unknown"
    birth, live = observe_process(pid)
    if live is False:
        return "settled"
    recorded = entry.get("kernel_birth") or _fingerprint_birth(entry)
    same = same_birth(birth, recorded)
    if same is False:
        return "reused"
    # Boot-relative ticks alone can coincide after reboot.
    if same is True and birth_identity(birth)[0] != "ticks":
        return "live" if live is True else "unknown"
    if (not pc.IS_WINDOWS and entry.get("pgid") == pid and entry.get("purpose") in (
            "memory_view", "query_data", "skill_publish_scanner_version", "skill_publish_scanner_ruleset",
            "skill_publish_scanner_detect")):
        # These POSIX spawns use start_new_session; the scanner supplies it explicitly.
        # Only a measured different positive group refutes the recorded session leader.
        pgid = process_group_id(pid)
        if pgid > 0 and pgid != pid:
            return "reused"
    return "unknown"


def unsettled_selection(drive_root: Any, entries: List[Dict[str, Any]], custody: LaunchCustody, *,
                        read_spared_roots=None) -> List[tuple]:
    """The rows of a selection whose processes may still run. A launch row is judged by its whole recorded reach in ONE
    census for all of them (``process_scope.observe_owned_processes``): an owed or marker-only member keeps it live
    after its leader died, and a reused leader PID is not the launch. What could not be read leaves no launch settled.
    The writer census has already separated singleton helpers. Other rows keep their PID or group. A caller sharing
    ``read_spared_roots`` may use the result only to retain custody, not as proof of settlement."""
    from ouroboros.process_scope import observe_owned_processes

    launches = [entry for entry in entries if pc._owned_service_row(entry)]
    states: Dict[Any, str] = {}
    if launches:
        states = observe_owned_processes([pc._launch_target(entry, custody.copies.get(id(entry))) for entry in launches],
                                         spared=(read_spared_roots or pc.spared_daemon_roots)(drive_root))
        states = {key: "unknown" if state == "settled" and key in custody.unknown else state
                  for key, state in states.items()}
    found, left = [], pc.trees_left(custody)
    for entry in entries:
        if id(entry) in states:
            if states[id(entry)] != "settled":
                found.append((entry, states[id(entry)]))
        elif (noted := pc.tree_left_unended(entry) or pc.custody_key(entry) in left) or pc.recorded_alive(entry):
            # a PID given to another process since is not this row's; what a noted one started was not seen to end
            found.append((entry, "unknown" if noted and not pc._fingerprint_matches(entry) else "live"))
    return found


def _legacy_retention(entry, identity):
    from ouroboros.process_census import IDENTITY_ALIVE, IDENTITY_ZOMBIE

    pid = int(entry["pid"])
    if pid <= 0:
        return "unreadable"
    # A PID absent from a restricted table is not a positive exit observation.
    ended = ((identity is not None and identity.state == IDENTITY_ZOMBIE)
             or ((identity is None or identity.state != IDENTITY_ALIVE) and _exit_proven(pid)))
    if not ended and pc.process_fingerprint_matches(entry, require_measured=True):
        return "live"
    if not pc.IS_WINDOWS and pc._service_group_survives_leader(entry):
        return "live"
    if not (pc.tree_left_unended(entry) or pc.recorded_tree_owed(entry)) and (
            ended or "start_time" in pc.measured_identity_mismatch(entry).get("mismatches", ())):
        return ""
    return "pending"  # a command change, a failed identity read or a Windows tree not seen to end is not exit


def _executor_retention(record, pid):
    from ouroboros import workspace_executor as executor
    from ouroboros.platform_layer import pid_provably_gone

    if pid > 0 and not pid_provably_gone(pid):
        return "pending"  # legacy local record names a PID, not a group or proven birth
    if record["executor_type"] == "local":
        return "" if pid > 0 else "pending"
    if record["record_type"] == "foreground":
        return "" if record.get("backend_completed") is True else "pending"
    return {"running": "live", "exited": ""}.get(executor._docker_pid_state(
        str(record["container_name"]), str(record["backend_pid"])), "pending")


def retained_processes(drive_root, custody, *, matches, watch=None, checkpoint=lambda: None, read_spared_roots=None):
    """Read-only retirement facts ``(owner, pid, live|pending|unreadable)``. Absence of a ledger
    copy or a launch marker does not undo an executor, a legacy row or a pending stop; a local executor
    entry whose own record file is gone (``owned_shutdown._record_gone``) answers by its recorded PID alone. This
    selection is for folder retention only; it grants neither stop scope nor signal authority."""
    from ouroboros import workspace_executor as executor
    from ouroboros.owned_shutdown import _record_gone
    from ouroboros.process_census import read_identities

    if not custody.readable or custody.blind:
        raise OSError("process custody is not readable")
    rows = [row for row in custody.rows if row.get("owner_task") and matches(row["owner_task"], "")]
    known_launches = {(pc.custody_key(row), row["owner_task"]) for row in rows if pc._owned_service_row(row)}
    named = {pc.custody_record_id(row) for row in custody.rows}
    named.update(str(entry.get("record_id") or "") for entry in custody.records if entry.get("owner_task") or entry.get("task_id"))
    if custody.damaged - named:
        raise OSError("a damaged pending record has no known owner")
    owners = {id(row): str(row["owner_task"]) for row in rows}
    found = []
    for entry in custody.records:
        checkpoint()
        owner = str(entry.get("owner_task") or entry.get("task_id") or "")
        if not owner or not matches(owner, str(entry.get("root_task_id") or "")):
            continue
        pid = int(entry.get("host_pid") or 0)
        record_id = entry.get("record_id")
        if record_id in custody.damaged:
            found.append((owner, pid, "unreadable"))
        if entry.get("executor_type") == "local" and _record_gone(entry):
            if leftover := _executor_retention(entry, pid):
                found.append((owner, pid, leftover))
            continue  # a stop stamped on it has nothing left to stop by
        if entry.get("unconfirmed_since"):
            found.append((owner, pid, "pending"))
        ledger = entry.get("ledger_entry")
        if isinstance(ledger, dict):
            if watch is not None:
                watch(owner, pc.ledger_path(pathlib.Path(entry.get("drive_root") or drive_root).resolve(strict=False)))
            key = pc.custody_key(ledger), owner
            if key not in known_launches:
                rows.append(ledger)
                owners[id(ledger)] = owner
                if pc._owned_service_row(ledger):
                    known_launches.add(key)
            continue
        if entry.get("kind") not in {"foreground", "service"}:
            continue
        path = pathlib.Path(entry["record_path"]) if entry.get("record_path") else None
        if path is not None and watch is not None:
            watch(owner, path)
        record = executor._load_process_record(path) if path is not None else None
        if (not record or not executor._valid_process_record(path, record, check_identity=False)
                or record.get("task_id") != owner or record.get("record_type") != entry["kind"]):
            found.append((owner, 0, "unreadable"))
        elif executor._recorded_launch(record):
            row = executor._launch_row(record)
            key = pc.custody_key(row), owner
            if key not in known_launches:
                rows.append(row)
                owners[id(row)] = owner
                known_launches.add(key)
        elif state := _executor_retention(record, int(record.get("host_pid") or 0)):
            found.append((owner, pid, state))

    launches = [row for row in rows if pc._owned_service_row(row)]
    legacy = [row for row in rows if not pc._owned_service_row(row)]
    checkpoint()
    # Never look for a legacy process by path or command. One addressed POSIX
    # sample covers the old PIDs; Windows uses its native positive absence read.
    identities = {} if pc.IS_WINDOWS or not legacy else read_identities(int(row["pid"]) for row in legacy)
    shared = {"read_spared_roots": read_spared_roots} if read_spared_roots is not None else {}
    for row, state in unsettled_selection(drive_root, launches, custody, **shared):
        # An unobserved launch still holds the copy, but its old leader is not a confirmed live process.
        pid, reason = (int(row["pid"]), "live") if state == "live" else (0, "pending")
        found.append((owners[id(row)], pid, reason))
    for row in rows:
        if id(row) in custody.unknown or pc.custody_record_id(row) in custody.damaged:
            found.append((owners[id(row)], 0, "unreadable"))
    for row in legacy:
        checkpoint()
        pid = int(row["pid"])
        if state := _legacy_retention(row, identities.get(pid)):
            found.append((owners[id(row)], pid, state))
    return list(dict.fromkeys(found))


def name_ledger_debt(root: Any, timeout_sec: float) -> Dict[str, Any]:
    """Debt only the canonical ledger names (its ownership writes failed, or its row landed after its record retired)
    joins the set, so an exit's one stop ends it and its report counts it. One read; normally nothing to add. Returns
    what the exit cannot count, empty otherwise: ``records``, launches whose copy no store took either (their ledger
    rows keep them for the next start's sweep), and ``error``, why the selection could not be read whole."""
    from ouroboros.owned_shutdown import record_ledgered_process

    unwritten: List[str] = []
    try:
        custody = read_custody(root)
        named = {record.get("record_id") for record in custody.records}
        for row in [] if custody.blind else custody.rows:
            if row.get("known_members") and pc._owned_service_row(row) and pc.custody_record_id(row) not in named:
                if not record_ledgered_process(root, row, timeout_sec=timeout_sec):
                    unwritten.append(pc.custody_record_id(row))
                timeout_sec = 0.0  # one wait for the lock per exit: the rest go straight to their pending copy
        error = custody.blind or ("" if custody.readable else "the canonical process ledger cannot be read")
    except Exception as exc:
        log.warning("Debt only the ledger names was not read at this exit; the next start's sweep ends it", exc_info=True)
        error = f"{type(exc).__name__}: {exc}"[:200]
    return {key: value for key, value in (("records", unwritten), ("error", error)) if value}


# --------------------------------------------------------------------------- kept services
_KEPT_PURPOSES = ("service:", "workspace_service:")
_LAUNCH_ID = re.compile(r"^(launch-[0-9a-f]{32}|pid-[0-9]{1,10}|service-[0-9a-f]{32})$")
_ADDRESS = re.compile(rb"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1?\]):[0-9]{2,5}")
_ADDRESS_SCAN_BYTES = 64 * 1024
_STOP_SEC = 10.0  # one owner/agent stop's bound; what is not confirmed by then stays stamped for the next start
STOP_OUTCOMES = ("stopped", "not_confirmed", "unknown", "not_found", "refused")
REASON_MAX_CHARS = 1000  # a stop's reason is recorded whole in its event row; a longer one is refused, never cut


class KeptService(TypedDict, total=False):
    """One service a task left running on purpose, as custody knows it now (not the task's ``services_kept`` history).
    ``launch_id``: its durable launch (the ownership set's id), the one a stop names. ``state``: ``running`` (its
    recorded reach still has a live member), ``unknown`` (it could not be read whole) or ``capture_owed`` (it ended,
    but its declared outputs still owe a capture: a stop of it signals nothing and captures them); an ended launch
    that owes nothing is not listed.
    ``since``: when its launch was recorded. ``address``: the first loopback URL its own log printed (scheme, host and
    port only), ``""`` when none or the log is not on this host. ``log_path``: its live log, kept by a stop."""

    launch_id: str
    name: str
    task_id: str
    task_title: str
    state: str
    since: str
    address: str
    log_path: str
    backend: str  # host | local_executor | docker; '' on a capture_owed row: no live launch to name
    pid: int


class KeptServicesResponse(TypedDict):
    """GET /api/services/kept. ``complete`` is False when a custody store could not be read whole: the list may then
    miss a service, and ``note`` says why (an empty incomplete list is unknown, never "none")."""

    services: List[KeptService]
    complete: bool
    note: str


class KeptServiceStopRequest(TypedDict):
    """POST /api/services/kept/{launch_id}/stop: why it is stopped; recorded with the outcome."""

    reason: str


class KeptServiceOutputs(TypedDict, total=False):
    task_id: str
    state: Literal["captured", "incomplete", "none_declared", "unavailable", "not_attempted"]
    registered: bool
    receipt: Literal["recorded", "unconfirmed"]  # output journal, separate from file capture and stop
    detail: str


class KeptServiceStopResponse(TypedDict, total=False):
    """The receipt of one stop of one kept launch. ``outcome``: ``stopped`` (a fresh read after the stop finds none of
    its processes), ``not_confirmed`` (some are still alive or unverified; the stop stays recorded and the next start
    retries it), ``unknown`` (custody could not be read after the stop), ``not_found`` (no kept service with that id
    runs, custody read whole; nothing was signalled), ``unknown`` too when it is not listed but custody could not be
    read whole (nothing was signalled either) or ``refused`` (no reason, a reason over ``REASON_MAX_CHARS``, an
    invalid id, or not this caller's to stop: a root task stops only a finished task's launch). Its log stays where it
    is (``log_path``) until retention archives it under the task that started it. ``outputs``
    (``tools.kept_service_outputs.capture_kept_service_outputs``): once its stop is confirmed, its declared outputs are
    captured into the starting task's artifact store, never the stopper's: ``state`` ``captured``, ``incomplete``
    (its declaration stays: a later stop of the same id retries the capture), ``none_declared``, ``unavailable`` (no
    declaration was recorded: nothing captured) or ``not_attempted`` (its stop is not confirmed; its declaration
    stays). A ``not_found`` launch whose declaration still names owed outputs offers another capture. An unconfirmed
    output receipt keeps the declaration even if the files were captured. ``ok`` requires a confirmed end and either
    ``none_declared`` or ``captured`` with a recorded receipt."""

    ok: bool  # a not_found capture-only retry counts as ended
    outcome: str
    launch_id: str
    name: str
    task_id: str
    actor: str
    reason: str
    detail: str
    log_path: str
    stopped_at: str
    outputs: KeptServiceOutputs


def _kept_row(row: Dict[str, Any]) -> bool:
    return str(row.get("purpose") or "").startswith(_KEPT_PURPOSES) and row.get("scope") == "session"


def _log_address(path: str) -> str:
    """The first loopback URL a dev server printed at its start, or ''."""
    try:
        with open(path, "rb") as handle:
            found = _ADDRESS.search(handle.read(_ADDRESS_SCAN_BYTES))
        return found.group(0).decode("ascii") if found else ""
    except OSError:
        return ""


def _ordinary(info, kind) -> bool:
    return kind(info.st_mode) and not (getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT)


def service_log_directory(path: pathlib.Path) -> bool:
    """Only a missing component is absence; a link, junction or unreadable folder is not."""
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not _ordinary(info, stat.S_ISDIR):
        raise OSError("service log directory is not a plain directory")
    return True


def local_service_log_stamp(path: pathlib.Path) -> tuple:
    info = path.lstat()
    if not _ordinary(info, stat.S_ISREG):
        raise OSError("service log is not a plain file")
    return file_identity(info)


def _local_log_path(drive, task_id, name, executor, launch="") -> pathlib.Path:
    # '~' cannot occur in a service name: a launch's file cannot be another service's plain filename.
    folder = drive / "services" / task_id
    stem = f"{name}.~{launch.removeprefix('launch-')}" if launch else name
    if executor:
        return folder / f"{stem}.executor.log"
    return folder / f"{stem}.log"


def open_local_service_log(drive, task_id, name, scope_marker, *, keep_alive, executor=False):
    """New kept launches always have their own recoverable path. Never open an earlier log for append."""
    from ouroboros.process_census import launch_id

    folder = drive / "services" / task_id
    folder.mkdir(parents=True, exist_ok=True)
    if not keep_alive:
        path = _local_log_path(drive, task_id, name, executor)
        try:
            return path, path.open("xb")
        except FileExistsError:
            pass
    if not (launch := launch_id(scope_marker)):
        raise ValueError("local service log has no launch identity")
    path = _local_log_path(drive, task_id, name, executor, launch)
    return path, path.open("xb")


def service_log_origin(path: pathlib.Path) -> tuple[str, str | None]:
    name, _, nonce = path.stem.rpartition(".~")
    nonce = nonce.removesuffix(".executor")
    if name and re.fullmatch(r"[0-9a-f]{32}", nonce):
        return name, f"launch-{nonce}"
    return path.stem, None  # a task-owned legacy log need not have a proven individual launch id


def _host_log(drive: pathlib.Path, task_id: str, name: str, executor: bool, launch: str, recorded: str) -> str:
    if not task_id or pathlib.Path(task_id).name != task_id or not name or pathlib.Path(name).name != name:
        return ""
    folder = drive / "services" / task_id
    # A legacy exact record still works; absence never lets a launch borrow an earlier writer's bare name.
    path = pathlib.Path(recorded) if recorded else _local_log_path(drive, task_id, name, executor, launch)
    if not launch.startswith("launch-") or path.parent != folder:
        return ""
    try:
        if service_log_directory(folder.parent) and service_log_directory(folder):
            local_service_log_stamp(path)
            return str(path)
    except OSError:
        pass  # no path established; process custody and the stop's authority are separate
    return ""


def _durable_launch(stored: Dict[str, Any]) -> bool:
    """A local executor service record naming its launch by a durable scope marker, on every platform (the POSIX
    measured stop's ``workspace_executor._recorded_launch`` is a different question): that launch's id joins its ledger row."""
    from ouroboros.process_census import is_launch_marker

    return stored.get("executor_type") == "local" and is_launch_marker(str(stored.get("scope_marker") or ""))


def _kept_selection(drive_root: Any) -> tuple:
    """``([(item, stop entries)], complete, note)``: every kept launch whose processes may still run, each with the
    ownership-set records a stop of it acts on (a ledger row's record, a local executor's record of the same launch,
    a Docker executor record). One custody read, one census for every launch row; a Docker backend is probed."""
    from ouroboros import workspace_executor as executor
    from ouroboros.owned_shutdown import installation_root
    from ouroboros.process_custody import custody_key, custody_record_id, ledger_path

    root = installation_root(drive_root)
    custody = read_custody(root, every_drive=True)
    notes = [note for note in (custody.blind, "" if custody.readable else "the process ledger cannot be read") if note]
    drives = {custody_key(record["ledger_entry"]): pathlib.Path(record.get("drive_root") or root)
              for record in custody.records if isinstance(record.get("ledger_entry"), dict)}
    by_id = {str(record.get("record_id") or ""): record for record in custody.records}
    rows = [row for row in custody.rows if _kept_row(row)]
    row_keys = {custody_key(row) for row in rows}
    attached: Dict[tuple, Dict[str, Any]] = {}
    docker: List[tuple] = []
    for record in custody.records:
        if record.get("kind") != "service":
            continue
        path = pathlib.Path(str(record.get("record_path") or ""))
        stored = executor._load_process_record(path)
        if stored is None or not stored.get("keep_alive"):
            continue
        if _durable_launch(stored):  # its ledger row and this record are one launch, on every platform
            launch = executor._launch_row(stored)
            if custody_key(launch) not in row_keys:  # the ledger lost its row: the record's own copy stands in
                rows.append(launch)
                row_keys.add(custody_key(launch))
                drives[custody_key(launch)] = path.parents[2]
            attached[custody_key(launch)] = {**record, "_stored": stored}
        else:
            docker.append((record, stored))
    states = dict((id(row), state) for row, state in unsettled_selection(root, rows, custody)) if rows else {}
    found: List[tuple] = []
    for row in rows:
        if id(row) not in states:
            continue  # settled: nothing it reaches is alive
        key = custody_key(row)
        drive = drives.get(key, root)
        rid = custody_record_id(row)
        purpose = str(row.get("purpose") or "")
        name = purpose.split(":", 1)[1]
        task_id = str(row.get("owner_task") or "")
        record = by_id.get(rid) or {"record_id": rid, "kind": "supervised", "drive_root": str(drive),
                                    "record_path": str(ledger_path(drive)), "ledger_entry": row,
                                    "owner_task": task_id, "scope": "session", "purpose": purpose}
        entries = [record]
        local = attached.get(key)
        if local is not None:
            entries.append({key_: value for key_, value in local.items() if key_ != "_stored"})
        is_executor = purpose.startswith("workspace_service:")
        recorded = str((local or {}).get("_stored", {}).get("backend_log_path") or "")
        log_path = _host_log(drive, task_id, name, is_executor, rid, recorded)
        found.append(({"launch_id": rid, "name": name, "task_id": task_id,
                       "state": "running" if states[id(row)] == "live" else "unknown",
                       "since": str(row.get("ts") or (local or {}).get("birth") or ""),
                       "address": _log_address(log_path) if log_path else "", "log_path": log_path,
                       "backend": "local_executor" if local or is_executor else "host",
                       "pid": int(row.get("pid") or 0)}, entries))
    for record, stored in docker:
        if stored.get("executor_type") == "local":
            alive = executor._host_pid_matches_record(stored)
            state = "running" if alive else ("" if _exit_proven(int(stored.get("host_pid") or 0)) else "unknown")
        else:
            probed = executor._docker_pid_state(str(stored.get("container_name") or ""), str(stored.get("backend_pid") or ""))
            state = {"running": "running", "exited": ""}.get(probed, "unknown")
        if not state:
            continue
        found.append(({"launch_id": str(record.get("record_id") or ""), "name": str(stored.get("name") or ""),
                       "task_id": str(stored.get("task_id") or ""), "state": state,
                       "since": str(stored.get("created_at") or ""), "address": "", "log_path": "",
                       "backend": "docker" if stored.get("executor_type") == "docker_exec" else "local_executor",
                       "pid": int(stored.get("host_pid") or 0)}, [record]))
    return found, not notes, "; ".join(notes)


def _kept_launches(root: pathlib.Path) -> tuple:
    """``(rows, indexed, custody, gaps, owing)``: the kept launch rows (``_kept_row``) of this installation's ledger and of
    every launch its ownership set names on another drive, in ONE read of the set and each named ledger (``custody``:
    ``read_custody``, lenient lines), no census and no signal. ``indexed``: the record ids the set names; ``gaps``: why
    a kept launch may be missing; ``owing``: ``id(row)`` of each row that names a member its leader left."""
    custody = read_custody(root, strict=False, every_drive=True)
    rows = [row for row in custody.rows if _kept_row(row) and int(row.get("pid") or 0) > 0]
    gaps = [note for note in (custody.blind, "" if custody.readable else "the process ledger cannot be read") if note]
    owing = {id(row) for row in rows if row.get("known_members") or custody.copies.get(id(row))}  # some store names a member of it
    return rows, {str(record.get("record_id") or "") for record in custody.records}, custody, gaps, owing


def _kept_leaders(rows: List[Dict[str, Any]]) -> Dict[int, Optional[bool]]:
    """``{id(row): True | False | None}`` for kept launch rows that recorded their leader's kernel birth
    (``process_custody.record_process``): True while the process on the row's pid has that validated birth
    (``process_identity.same_birth``; it survives an ``exec``), False once it provably exited or another validated
    birth of that kind holds the pid, None when no such answer can be read. A pid, a ``ps`` start second, a command or
    a launch id alone proves nothing. Never signals."""
    from ouroboros.process_identity import process_kernel_birth, same_birth

    leaders: Dict[int, Optional[bool]] = {}
    for row in rows:
        pid = int(row["pid"])
        same = same_birth(process_kernel_birth(pid), str(row.get("kernel_birth") or ""))
        leaders[id(row)] = same if same is not None else (False if _exit_proven(pid) else None)
    return leaders


class KeptSpare(NamedTuple):
    pids: set  # kept leaders a worker kill spares, with their descendants
    blind: str  # why a kept launch may be missed now (a store gap, a leader whose identity could not be read)


def kept_service_spare(drive_root: Any) -> KeptSpare:
    """What a worker kill that keeps services spares (``process_custody.live_kept_service_pids``: a cancelled or timed
    out task's worker, an idle worker retiring). The rows of ``drive_root``'s own ledger keep their rule
    (``process_custody._ledger_kept_pids``); a kept launch of this release (its row records ``kernel_birth``) that the
    ownership set names and that rule leaves out, a forked task's among them, is spared only by its leader's kernel
    birth (``_kept_leaders``). An older row stays as it was. Sparing grants no stop authority. Never raises: what could
    not be read is ``blind``, on which idle retirement, the one kill that may wait, defers."""
    from ouroboros.owned_shutdown import installation_root

    pids = pc._ledger_kept_pids(pathlib.Path(drive_root))
    try:
        rows, indexed, custody, gaps, _ = _kept_launches(installation_root(drive_root))
        rows = [row for row in rows if "kernel_birth" in row and pc.custody_record_id(row) in indexed
                and int(row["pid"]) not in pids]
        leaders = _kept_leaders(rows)
        pids |= {int(row["pid"]) for row in rows if leaders[id(row)] is True}
        unread = sorted(pc.custody_record_id(row) for row in rows if leaders[id(row)] is None or id(row) in custody.unknown)
        if unread:
            gaps.append(f"kept launch(es) {', '.join(unread)} may run: their leader or their stores could not be read")
        return KeptSpare(pids, "; ".join(gaps))
    except Exception as exc:
        log.warning("kept services of %s could not be read", drive_root, exc_info=True)
        return KeptSpare(pids, f"kept services could not be read: {type(exc).__name__}")


_PANIC_RECORD_STOP_SEC = 0.2  # the record stop's share of Panic's request window; what it leaves stays stamped


def panic_stop_kept(drive_root: Any) -> Dict[str, Any]:
    """Panic's request for the kept launches no Popen here holds (ARCHITECTURE §9 "Panic path").

    A kept launch outlives the worker that started it, so no worker tree or Popen reaches it once that worker retired,
    and on macOS a platform binary hides its markers from the scope census. A launch the ownership set names, that
    neither this process's service nor executor table holds (their native requests do) and whose leader its kernel birth
    proves (``_kept_leaders``) or whose custody names a member that leader left is stamped ``stop_requested_at`` with no
    lock wait (a contended stamp lands as a pending copy), so ``finish_unconfirmed_stops`` retries what the hard exit cuts
    short, then ended by the exit's own record stop (``owned_shutdown._stop_records``: its measured identity, owed members
    and daemon roots), never by a signal of its own. On POSIX that stop reads the process table first, and may wait for a
    ledger lock, so its first signal can come after the hard exit; the census and the stamp remain. Never joined past
    Panic's deadline. ``completed``: every target's exit confirmed by a strict re-read of the set; ``unconfirmed`` names
    what stays recorded, and any launch whose Windows tree a stop did not see end (``process_custody.trees_left``: from
    the same read, and no right to signal); ``unknown`` adds ``note``: a store, leader or stamp it could not read or write."""
    from ouroboros.owned_shutdown import _stamp, _stop_records, installation_root, owned_records
    from ouroboros.process_census import launch_id

    root = installation_root(drive_root)
    rows, indexed, custody, gaps, owing = _kept_launches(root)
    tables = [getattr(sys.modules.get(name), "_SERVICES", {}).copy().values()  # one never loaded here holds none
              for name in ("ouroboros.tools.services", "ouroboros.workspace_executor")]
    held = {launch_id(record.scope_marker) for record in tables[0]}
    held |= {launch_id(record.scope_marker) for record in tables[1] if record.local_proc is not None}
    wanted = indexed - held
    rows = [row for row in rows if ("kernel_birth" in row or id(row) in owing) and pc.custody_record_id(row) in wanted]
    leaders = _kept_leaders([row for row in rows if "kernel_birth" in row])
    ids = {pc.custody_record_id(row) for row in rows if leaders.get(id(row)) or id(row) in owing}
    unread = sorted(pc.custody_record_id(row) for row in rows if leaders.get(id(row), False) is None or id(row) in custody.unknown)
    try:
        targets = _stamp(root, "stop_requested_at", lambda entry: entry.get("record_id") in ids, timeout_sec=0.0) if ids else []
    except Exception:
        log.warning("Panic could not stamp the kept launches of %s", root, exc_info=True)
        targets = []
    remaining = _stop_records(root, targets, time.monotonic() + _PANIC_RECORD_STOP_SEC, at_once=True) if targets else []
    unstamped = sorted(ids - {entry["record_id"] for entry in targets})
    if ids:  # the stop's own last read is lenient, and a contended stamp's pending write is not checked: read strictly
        try:
            named = {str(record.get("record_id") or ""): record for record in owned_records(root, strict=True)}
            remaining = sorted(ids & set(named))
            unstamped = [record_id for record_id in remaining
                         if not (named[record_id].get("stop_requested_at") or named[record_id].get("unconfirmed_since"))]
        except Exception:
            gaps.append("the ownership set cannot be re-read after the stop")
    remaining = sorted({*remaining, *map(pc.custody_record_id, pc.trees_left(custody).values())})
    gaps += [*([f"kept launch(es) {', '.join(unread)}: their leader or their stores could not be read"] if unread
               else []), *([f"not stamped: {', '.join(unstamped)}"] if unstamped else [])]
    return {"state": "unknown" if gaps else "unconfirmed" if remaining else "completed",
            "requested": sorted(entry["record_id"] for entry in targets), "unconfirmed": remaining,
            **({"note": "; ".join(gaps)} if gaps else {})}


def _exit_proven(pid: int) -> bool:
    from ouroboros.owned_shutdown import _exit_proven as proven

    return proven(pid)


def _owed_ended(drive_root: Any, running: set, complete: bool) -> List[KeptService]:
    """Ended kept launches whose declared outputs still owe a capture (``kept_service_outputs.outstanding_declarations``):
    ``capture_owed``, or ``unknown`` while custody could not be read whole (it may still run)."""
    from ouroboros.owned_shutdown import installation_root
    from ouroboros.tools.kept_service_outputs import KEPT_DECLARATION, outstanding_declarations

    owed: List[KeptService] = []
    for path, declaration in outstanding_declarations(installation_root(drive_root)):
        facts = declaration if isinstance(declaration, dict) else {}
        launch_id = str(facts.get("launch_id") or path.name[:-len(KEPT_DECLARATION)])
        if launch_id in running:
            continue
        owed.append({"launch_id": launch_id, "name": str(facts.get("name") or ""),
                     "task_id": str(facts.get("task_id") or path.parent.name),
                     "state": "capture_owed" if complete else "unknown", "since": str(facts.get("declared_at") or ""),
                     "address": "", "log_path": "", "backend": "", "pid": 0})
    return owed


def kept_services(drive_root: Any) -> KeptServicesResponse:
    """What kept services run now, and the ended ones whose declared outputs still owe a capture, for every reader;
    never a stop. An unreadable store is said, never an empty list."""
    try:
        found, complete, note = _kept_selection(drive_root)
        services = [item for item, _entries in found]
        services += _owed_ended(drive_root, {item["launch_id"] for item in services}, complete)
    except Exception as exc:
        log.warning("kept services could not be read", exc_info=True)
        return {"services": [], "complete": False, "note": f"custody could not be read: {type(exc).__name__}"}
    return {"services": services, "complete": complete, "note": note}


def kept_services_fact(drive_root: Any) -> Optional[Dict[str, Any]]:
    """The Runtime section's ``kept_services``: present only when one runs or the selection is incomplete."""
    view = kept_services(drive_root)
    if not view["services"] and view["complete"]:
        return None
    fact: Dict[str, Any] = {"services": [{key: item[key] for key in ("launch_id", "name", "task_id", "state", "since",
                                                                     "address") if item.get(key)}
                                         for item in view["services"]],
                            "stop": "stop_service(service_id=<launch_id>, reason=...) from a root task once the task "
                                    "that started it has finished (a capture_owed one: captures its outputs); the owner: "
                                    "Activity › Background"}
    if not view["complete"]:
        fact["incomplete"] = view["note"]
    return fact


def _producer_unfinished(root: pathlib.Path, task_id: str) -> str:
    """Why the task that started a kept launch is not proven finished, or ``""``. Finished: its effective result
    (retries included) is terminal AND a fresh queue view shows neither its worker nor a helper of its tree still
    running (its result is written before its post-task work ends). Unreadable, stale or absent is not finished."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES
    from ouroboros.task_status import (
        load_effective_task_result,
        task_has_live_queue_ownership,
        task_subtree_has_live_queue_rows,
    )

    if not task_id:
        return "the task that started it is not recorded"
    try:
        status = str(load_effective_task_result(root, task_id, materialize_artifacts=False).get("status") or "")
    except Exception as exc:  # noqa: BLE001 — unreadable is not finished
        return f"its task {task_id} cannot be read ({type(exc).__name__})"
    if status not in _TRULY_TERMINAL_STATUSES:
        return f"its task {task_id} has not finished ({status or 'no result recorded'})"
    if task_has_live_queue_ownership(root, task_id) or task_subtree_has_live_queue_rows(root, task_id):
        return (f"its task {task_id} or a helper of it may still run (the queue lists it, or no fresh queue view "
                "proves otherwise)")
    return ""


def stop_kept_service(drive_root: Any, launch_id: str, *, reason: str, actor: str, finished_producer: bool = False,
                      timeout_sec: float = _STOP_SEC) -> KeptServiceStopResponse:
    """Stop ONE kept launch by its durable id: the owner's Activity Stop and a root task's ``stop_service(service_id=)``
    land here. ``finished_producer`` (the root task's door; the owner keeps the broader authority): only a launch whose
    task is proven finished (``_producer_unfinished``) is stopped, else ``refused`` with nothing signalled. The stop is
    the exit's own (``owned_shutdown._stop_records``: measured launch identity, owed members, daemon roots spared),
    stamped first so a crash leaves it for the next start; the outcome is a fresh read after it, never the stop's own
    claim. Its log stays where it is and its declared outputs go to the task that started it; an ended launch whose
    declaration no capture consumed has it captured now. Nothing else is started, restarted or signalled."""
    from ouroboros.owned_shutdown import _stamp, _stop_records, installation_root
    from ouroboros.tools.kept_service_outputs import capture_kept_service_outputs, unconsumed_declaration
    from ouroboros.utils import append_jsonl, utc_now_iso

    reason, launch_id = str(reason or "").strip(), str(launch_id or "").strip()
    receipt: KeptServiceStopResponse = {"ok": False, "launch_id": launch_id, "actor": actor,
                                        "reason": reason if len(reason) <= REASON_MAX_CHARS else "",
                                        "stopped_at": utc_now_iso()}
    if not reason or len(reason) > REASON_MAX_CHARS or not _LAUNCH_ID.fullmatch(launch_id):
        return {**receipt, "outcome": "refused", "detail": (
            "a reason is required" if not reason else f"the reason is longer than {REASON_MAX_CHARS} characters"
            if len(reason) > REASON_MAX_CHARS else "not a kept service launch id")}
    root = installation_root(drive_root)
    try:
        found, complete, note = _kept_selection(root)
        match = next(((item, entries) for item, entries in found if item["launch_id"] == launch_id), None)
        pending = unconsumed_declaration(root, launch_id) if match is None and complete else None
    except Exception as exc:
        return {**receipt, "outcome": "unknown", "detail": f"custody could not be read: {type(exc).__name__}"}
    producer = match[0]["task_id"] if match is not None else pending[1] if pending else ""
    unfinished = _producer_unfinished(root, producer) if finished_producer and (match or pending) else ""
    if unfinished:
        receipt.update(task_id=producer, outcome="refused", detail=(
            f"{unfinished}; a root task stops only a service a finished task left running (its own services: "
            "stop_service(name=...)); nothing was signalled"))
    elif match is None and not complete:  # absent from a partial read is unknown, never "not running"
        receipt.update(outcome="unknown", detail=f"not listed, but custody could not be read whole ({note}); "
                                                 "nothing was signalled")
    elif match is None and pending:  # ended without a complete capture: an earlier stop's, or by itself
        receipt.update(task_id=pending[1], outcome="not_found",
                       outputs=capture_kept_service_outputs(pending[0], pending[1], launch_id, actor=actor,
                                                            reason=reason),
                       detail="no process of this launch is running; nothing was signalled; see the output capture result")
    elif match is None:
        receipt.update(outcome="not_found", detail="no kept service with this launch id is running; nothing was signalled")
    else:
        item, entries = match
        receipt.update(name=item["name"], task_id=item["task_id"], log_path=item["log_path"])
        drive = pathlib.Path(entries[0].get("drive_root") or root)
        ids = {entry["record_id"] for entry in entries}
        _stamp(root, "stop_requested_at", lambda entry: entry.get("record_id") in ids)
        _stop_records(root, entries, time.monotonic() + max(0.0, float(timeout_sec)))
        try:
            after, complete, note = _kept_selection(root)
            still = next((left for left, _entries in after if left["launch_id"] == launch_id), None)
        except Exception as exc:
            still, complete, note = None, False, f"custody could not be read: {type(exc).__name__}"
        receipt["outputs"] = {"task_id": item["task_id"], "state": "not_attempted",
                              "detail": "declared outputs are captured once its stop is confirmed; its declaration "
                                        "stays, and a later stop of this launch id captures them once it has ended"}
        if still is not None:
            receipt.update(outcome="not_confirmed", detail=(
                f"its processes are not confirmed ended ({still['state']}); the stop stays recorded and the next "
                "start retries it"))
        elif not complete:
            receipt.update(outcome="unknown", detail=f"after the stop {note}")
        else:
            receipt["outputs"] = capture_kept_service_outputs(drive, item["task_id"], launch_id, actor=actor,
                                                              reason=reason)
            receipt.update(outcome="stopped", detail="no process of this launch is running; its log is kept for retention")
    outputs = receipt.get("outputs", {})
    receipt["ok"] = outputs.get("state") == "none_declared" or (
        outputs.get("state") == "captured" and outputs.get("receipt") == "recorded")
    try:
        append_jsonl(
            root / "logs" / "events.jsonl", {"ts": receipt["stopped_at"], "type": "kept_service_stop",
                                              **{key: value for key, value in receipt.items() if key != "ok"}},
            ensure_record_boundary=True, require_lock=True,
        )
    except Exception:
        log.warning("kept service stop of %s is not recorded in events", launch_id, exc_info=True)
    return receipt

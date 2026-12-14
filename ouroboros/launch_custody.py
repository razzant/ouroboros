"""One selection of what service launches exist and what each still owes, for every custody consumer.

A launch's debt lives in three stores that lag each other by design: its drive's ledger, the installation's ownership
document, and the pending copies a stop writes when it cannot take the ledger lock. No store is the whole, so every
consumer combines them by LAUNCH before it filters by owner: a stale copy cannot hide what the ledger names, and a
compacted ledger cannot hide what only a copy names. A store that cannot be read is reported, never read as empty. No
new store: this reads the two that exist, and it neither signals nor reads a process.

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
import time
from typing import Any, Dict, List, NamedTuple, Optional

try:
    from typing import TypedDict
except ImportError:  # pragma: no cover - Python 3.10 compatibility.
    from typing_extensions import TypedDict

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
    legacy: Optional[Dict[int, tuple[pathlib.Path, Dict[str, Any]]]] = None  # exact Windows executor sources


def read_custody(drive_root: Any, *, strict: bool = True, every_drive: bool = False,
                 windows_legacy: bool = False) -> LaunchCustody:
    """A launch's row is its own drive's latest (one read per drive) or, once that is gone, its ownership copy's; what
    the copy names beside it comes with it (``process_custody._launch_target``). Rows are as stored, so a sweep's
    survivors still match its ledger. Without ``every_drive`` a launch of another drive stays out: a sweep compacts
    only this drive's ledger. What cannot be read makes its launch ``unknown``; what no row can attribute (a damaged
    copy of a launch nothing else names, an unreadable set) makes the selection ``blind`` for every owner.
    Ordinary Windows recovery also reads indexed legacy executor files; Panic's selection does not."""
    from ouroboros.owned_shutdown import _ledgered_launch, owned_records

    here = pathlib.Path(drive_root).resolve(strict=False)
    readable, stored, previous = pc._read_ledger_records(pathlib.Path(drive_root), strict=strict)
    rows = list(stored)
    ledgers = {here: (readable, {pc.custody_key(row): row for row in rows})}
    selected = {(here, key): row for key, row in ledgers[here][1].items()}
    copies: Dict[int, List[Dict[str, Any]]] = {}
    unknown: set = set()
    blind = ""
    records: List[Dict[str, Any]] = []
    damaged: set = set()
    try:
        records = owned_records(drive_root, strict=True, only=set(), damaged=damaged)
    except Exception as exc:
        log.warning("ownership set of %s could not be read: %s", drive_root, exc)
        blind = "the ownership set cannot be read: it may name more launches"
        unknown.update(id(row) for row in rows if pc.custody_key(row)[0] == "launch")

    def select(home, copy):
        key = pc.custody_key(copy)
        if home not in ledgers:  # a Windows launch's home ledger is its one proof: never another installation's
            found, other, _bytes = (False, [], b"") if pc.IS_WINDOWS and not _owned(home) else \
                pc._read_ledger_records(home, strict=strict)
            ledgers[home] = (found, {pc.custody_key(row): row for row in other})
        found, by_key = ledgers[home]
        if (home, key) not in selected:
            row = selected[home, key] = by_key.get(key, copy)
            rows.append(row)
        row = selected[home, key]
        if not found:
            unknown.add(id(row))
        return row

    for record in records:
        if not _ledgered_launch(record):
            continue
        copy = record["ledger_entry"]
        local = not pc.IS_WINDOWS and pc.custody_key(copy) in ledgers[here][1]
        home = here if local else pathlib.Path(record.get("drive_root") or here).resolve(strict=False)
        if home == here or every_drive:
            row = select(home, copy)
            copies[id(row)] = pc._copy_names(copy)
            if (windows_kept_row(row) or windows_kept_row(copy)) and not _same_launch(row, copy):
                unknown.add(id(row))  # a kept row answers for its copy only as that same launch

    legacy = {}
    if windows_legacy and pc.IS_WINDOWS:
        from ouroboros.workspace_executor import _launch_row

        for record in records:
            if record.get("kind") != "service" or record.get("executor_type") != "local":
                continue
            home = pathlib.Path(record.get("drive_root") or here).resolve(strict=False)
            if home != here and not every_drive:
                continue
            try:
                source = _legacy_executor_source(record, home)
                if source is None:
                    continue
                path, stored = source
                derived = {**_launch_row(stored), "ts": stored.get("created_at", "")}
            except (OSError, TypeError, ValueError):
                blind = f"local executor record {record.get('record_id')} cannot be verified"
                continue
            if pc.custody_key(derived)[0] != "launch":
                blind = f"local executor record {record.get('record_id')} has no launch identity"
                continue
            row = select(home, derived)
            if not _same_launch(row, derived):
                unknown.add(id(row))
            legacy[id(row)] = (path, stored)
        by_marker = {}
        for (_home, key), row in selected.items():
            if key[0] == "launch" and (other := by_marker.setdefault(key, row)) is not row:
                unknown.update((id(other), id(row)))  # no home can borrow another's proof or choose its stop
    launches = {pc.custody_record_id(row): row for row in rows if pc.custody_key(row)[0] == "launch"}
    for record_id in damaged:
        if record_id in launches:
            unknown.add(id(launches[record_id]))
        elif record_id.startswith("launch-") or (windows_legacy and pc.IS_WINDOWS and record_id.startswith("service-")):
            blind = f"a pending ownership copy ({record_id}) cannot be read, and no other store says whose launch it is"
    return LaunchCustody(readable, rows, copies, unknown, blind, previous, records, legacy)


def _legacy_executor_source(record: Dict[str, Any], home: pathlib.Path) -> Optional[tuple]:
    """Read the indexed local file, without borrowing a different path, registration or PID's proof."""
    from ouroboros.install_identity import check_store_root, StoreError
    from ouroboros.owned_shutdown import _executor_entry
    from ouroboros.workspace_executor import _PROCESS_STATE_DIR, _load_process_record, _valid_process_record

    path = pathlib.Path(record.get("record_path") or "")
    if path.parent != home / "state" / _PROCESS_STATE_DIR or path.stem != record.get("record_id"):
        raise ValueError("local executor record has a different home or id")
    try:
        check_store_root(path.parent, write=False)
        local_service_log_stamp(path)  # regular file, not a reparse point
    except StoreError as exc:
        raise ValueError("executor record is not local to this installation") from exc
    except FileNotFoundError:
        return None  # the file went before the index entry
    stored = _load_process_record(path)
    if not stored or not _valid_process_record(path, stored, check_identity=False):
        raise ValueError("local executor record is not readable and valid")
    current = _executor_entry(path, stored)
    if any(record.get(k) != current[k] for k in ("kind", "executor_type", "host_pid", "birth", "task_id")):
        raise ValueError("local executor record was replaced")
    if "keep_alive" in stored and type(stored["keep_alive"]) is not bool:
        raise ValueError("invalid kept-service scope")
    return (path, stored) if stored.get("keep_alive") else None


def _owned(home: pathlib.Path) -> bool:
    """Read-only (``check_store_root``): a home another installation owns, or whose ownership cannot be read, is not."""
    from ouroboros.install_identity import check_store_root, StoreError

    try:
        check_store_root(home, write=False)
    except (StoreError, OSError):
        return False
    return True


def _same_launch(row: Dict[str, Any], named: Dict[str, Any]) -> bool:
    birth, expected = (entry.get("scope_birth") or entry.get("kernel_birth") for entry in (row, named))
    return (all(row.get(k) == named.get(k) for k in ("scope_marker", "pid", "purpose", "scope", "owner_task"))
            and not (birth and expected and birth != expected))


def unsettled_rows(drive_root: Any, owners: Any, *, gaps: Optional[List[str]] = None) -> List[tuple]:
    """What ``owners``' launches and older rows may still run: ``(row, "live" | "unknown")``. Read only, never a stop.
    Raises when the drive's ledger cannot be read, or when nothing else answers and a launch may exist that no row
    attributes. A reader filtering by member needs both the named launches and any unattributed gap."""
    custody = read_custody(drive_root, every_drive=True, windows_legacy=True)
    if not custody.readable:
        raise OSError("process_custody_unreadable")
    found = unsettled_selection(drive_root, [row for row in custody.rows if str(row.get("owner_task") or "") in owners],
                                custody)
    if custody.blind:
        if gaps is not None:
            gaps.append(custody.blind)
        elif not found:
            raise OSError(f"process_custody_unknown: {custody.blind}")
    return found


def unsettled_selection(drive_root: Any, entries: List[Dict[str, Any]], custody: LaunchCustody, *,
                        read_spared_roots=None) -> List[tuple]:
    """The rows of a selection whose processes may still run. A launch row is judged by its whole recorded reach in ONE
    census for all of them (``process_scope.observe_owned_processes``): an owed or marker-only member keeps it live
    after its leader died, and a reused leader PID is not the launch. What could not be read leaves no launch settled.
    An older row keeps its leader PID or surviving group. A caller sharing ``read_spared_roots`` may use the
    result only to retain custody, not as proof of settlement."""
    from ouroboros.platform_layer import pid_is_alive as alive  # the readers' own call-time lookup, as before
    from ouroboros.process_scope import observe_owned_processes

    launches = [entry for entry in entries if pc._owned_service_row(entry)]
    states: Dict[Any, str] = {}
    if launches:
        states = observe_owned_processes([pc._launch_target(entry, custody.copies.get(id(entry))) for entry in launches],
                                         spared=(read_spared_roots or pc.spared_daemon_roots)(drive_root))
    windows = [entry for entry in entries if windows_kept_row(entry) and id(entry) not in custody.unknown]
    states.update(_windows_launch_states(drive_root, windows))
    found = []
    for entry in entries:
        if pc.IS_WINDOWS and id(entry) in custody.unknown:
            found.append((entry, "unknown"))  # the selected shape cannot override a Windows ownership gap
        elif id(entry) in states:
            state = states[id(entry)]
            if state != "settled" or id(entry) in custody.unknown:
                found.append((entry, "unknown" if state == "settled" else state))
        elif alive(int(entry.get("pid") or 0)) or pc._service_group_survives_leader(entry):
            found.append((entry, "live"))
    return found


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
    stays). A ``not_found`` launch whose declaration is still unconsumed (an earlier capture was incomplete or not
    attempted, or it ended by itself) has it captured then. ``ok`` is True only when the launch is confirmed ended and
    its outputs are ``captured`` or ``none_declared``."""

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
    outputs: Dict[str, Any]  # {task_id, state, detail}


def _kept_row(row: Dict[str, Any]) -> bool:
    return str(row.get("purpose") or "").startswith(_KEPT_PURPOSES) and row.get("scope") == "session"


def windows_kept_row(row: Dict[str, Any]) -> bool:
    """A Windows kept launch needs Job evidence: a legacy row without a witness is unknown, not a PID target."""
    return pc.IS_WINDOWS and _kept_row(row)


def name_kept_job(proc: Any, drive_root: pathlib.Path, consumer: Any) -> None:
    """These coordinates come from the admitted writer, never from an observation or stop request."""
    from ouroboros.owned_shutdown import installation_root

    proc._kept_drive = drive_root.resolve(strict=False)
    proc._kept_root = installation_root(drive_root)
    proc._consumer = consumer


def _windows_launch_states(drive_root: Any, rows: List[Dict[str, Any]]) -> Dict[int, str]:
    from ouroboros import platform_process_target as jobs
    from ouroboros.owned_shutdown import installation_root
    from ouroboros.worker_starts import server_kept_observation

    if not rows:
        return {}
    root = installation_root(drive_root)
    wanted = {pc.custody_record_id(row) for row in rows if row.get("windows_job_settled") is not True}
    if jobs.inside_worker_job():
        observed = server_kept_observation(wanted)
    else:
        observed = job_observations(root, wanted)
    now: Dict[str, Any] = {}
    return {id(row): ("settled" if row.get("windows_job_settled") is True else observed[launch]
                      if (launch := pc.custody_record_id(row)) in observed else
                      "settled" if _generation_ended(row, now) else "unknown") for row in rows}


def _generation_ended(row: Dict[str, Any], now: Optional[Dict[str, Any]] = None) -> bool:
    """A kept launch no server holds ended with its generation: the launcher proved the Job holding that server empty
    (named to this server at its start, ``QuitEngineStop.retire``), or this kernel's tick count is below a count its
    row saved at or after its birth (``kept_job_birth``, a sweep's sample: ``_settle_or_anchor``): no kernel counts
    down, so a later boot began. Nothing else proves it: not a PID, a session, a deadline or a larger count."""
    from ouroboros import platform_process_target as jobs

    job, saved = row.get("server_job"), row.get("uptime_ms")
    if isinstance(job, str) and job in jobs._ENDED_JOBS:
        return True
    return _valid_ticks(saved) and (ticks := _ticks(now)) is not None and ticks < saved


def _valid_ticks(ticks: Any) -> bool:
    return type(ticks) is int and 0 <= ticks < 2**64


def _ticks(now: Optional[Dict[str, Any]]) -> Optional[int]:
    """This kernel's ``GetTickCount64`` (monotonic through sleep, hibernation and a fast start, untouched by the wall
    clock, restarted by a boot), read once per pass keeping ``now``; None when unread."""
    from ouroboros import platform_process_target as jobs

    if now is not None and "uptime_ms" in now:
        return now["uptime_ms"]
    ticks = jobs.uptime_ms()
    measured = ticks if _valid_ticks(ticks) else None
    return measured if now is None else now.setdefault("uptime_ms", measured)


def job_observations(root: pathlib.Path, launches: Any) -> Dict[str, str]:
    """Query only exact launches of this installation that the server actually holds and has ledgered."""
    from ouroboros.platform_process_target import held_launch

    observed: Dict[str, str] = {}
    for launch in launches:
        proc = held_launch(launch)
        if proc is not None and getattr(proc, "_kept_root", None) == root and hasattr(proc, "_ouroboros_custody"):
            members = proc._launch_job.members()
            observed[launch] = "live" if members > 0 else "settled" if members == 0 else "unknown"
    return observed


def stop_windows_kept(drive_root: Any, row: Dict[str, Any], deadline: float,
                      now: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """One physical stop by Job (or an already settled exit), then hand its exact proof to the existing ledger.
    A failed publication keeps the record; a missing Job or failed census can never authorize a signal by PID.
    A launch no server here holds is never signalled: only its generation's proven end (``now``) settles it."""
    from ouroboros.owned_shutdown import installation_root
    from ouroboros.platform_process_target import held_launch

    drive = pathlib.Path(drive_root).resolve(strict=False)
    proc = held_launch(pc.custody_record_id(row))
    if proc is not None:
        if getattr(proc, "_kept_root", None) != installation_root(drive) or proc._kept_drive != drive:
            return None
        if (stamped := getattr(proc, "_ouroboros_custody", None)) is not None and not _same_launch(stamped, row):
            return None
        if not proc.stop_launch(max(0.0, deadline - time.monotonic())):
            return None
    readable, rows = pc._read_ledger_strict(drive)
    if not readable:
        return None
    key = pc.custody_key(row)
    latest = next((entry for entry in rows if pc.custody_key(entry) == key), None)
    if latest is not None and not _same_launch(latest, row):
        return None
    if latest is None:  # do not recreate a marker that has lost its last ledger row
        return None
    return (_publish_job_exit(drive, latest, deadline)
            if proc is not None or latest.get("windows_job_settled") is True or _generation_ended(latest, now) else None)


def _publish_job_exit(drive: pathlib.Path, row: Dict[str, Any], deadline: float) -> Optional[Dict[str, Any]]:
    from ouroboros.utils import utc_now_iso

    if row.get("windows_job_settled") is True:
        return row
    proof = {**row, "windows_job_settled": True, "ts": utc_now_iso()}
    return proof if _append_kept_row(drive, row, proof, deadline) else None


def _append_kept_row(drive, expected, update, deadline, source=None):
    """Compare-and-append under the existing ledger lock, including the source when introducing a legacy key. A ledger
    another installation owns is refused before its lock (``require_owned_root``): a copied pointer writes nothing."""
    from ouroboros.install_identity import require_owned_root, StoreError
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.utils import append_jsonl, jsonl_append_lock_path

    try:
        require_owned_root(drive)
    except (StoreError, OSError):
        return False
    path = pc.ledger_path(drive)
    lock = jsonl_append_lock_path(path)
    fd = acquire_exclusive_file_lock(lock, timeout_sec=max(0.0, min(2.0, deadline - time.monotonic())),
                                     stale_sec=10.0, owner_aware_stale=True)
    if fd is None:
        return False
    try:
        readable, rows = pc._read_ledger_strict(drive)
        key = pc.custody_key(update)
        latest = next((row for row in rows if pc.custody_key(row) == key), None)
        if not readable or latest != expected:
            return False
        if source:
            from ouroboros.workspace_executor import _load_process_record

            if _load_process_record(source[0]) != source[1]:
                return False
        return append_jsonl(path, update, ensure_record_boundary=True, lock_held=True)
    finally:
        release_exclusive_file_lock(lock, fd)


def _settle_or_anchor(home: Any, row: Dict[str, Any], deadline: float, now: Dict[str, Any],
                      homes: Dict[str, Any], source: Optional[tuple] = None) -> Optional[Dict[str, Any]]:
    """The sweep's and the Update fence's one provenance for a kept launch: its home ledger's latest row (its record's
    ``drive_root``, else the drive a ledger-only row was read from; one read per home per pass). A held launch stops by
    its Job, a proven end is published there. Otherwise that row keeps this kernel's count: once if it saved none,
    then only one above twice its own, so its largest sample lets a later boot's smaller count prove its end; keeping
    one proves nothing. Appended under the ledger's lock only while that row is still its launch's last there (nothing
    written since is overwritten), its ``ts`` kept; a malformed count stays untouched. Only a verified, still-named
    legacy executor source can supply a missing row; it adds no ``launch-*`` ownership record."""
    from ouroboros.platform_process_target import held_launch

    if held_launch(pc.custody_record_id(row)) is not None:
        return stop_windows_kept(home, row, deadline, now)
    drive = pathlib.Path(home).resolve(strict=False)
    key = str(drive)
    if key not in homes:
        readable, rows = pc._read_ledger_strict(drive)
        homes[key] = {pc.custody_key(item): item for item in rows} if readable else None
    if (ledger := homes[key]) is None:
        return None
    prior = ledger.get(pc.custody_key(row))
    if prior is None:
        if source is None:
            return None  # no unreachable marker from an index copy alone
        from ouroboros.workspace_executor import _launch_row

        latest = {**_launch_row(source[1]), "ts": source[1].get("created_at", "")}
    else:
        latest = prior
    if not _same_launch(latest, row):
        return None
    if latest.get("windows_job_settled") is True or _generation_ended(latest, now):
        return stop_windows_kept(drive, latest, deadline, now)
    ticks, saved = _ticks(now), latest.get("uptime_ms")
    if ticks is not None and ("uptime_ms" not in latest or (_valid_ticks(saved) and ticks > 2 * saved)):
        _append_kept_row(drive, prior, {**latest, "uptime_ms": ticks}, deadline, source)
    return None


def retire_settled_jobs(drive_root: Any) -> None:
    """The existing custody sweep moves naturally settled Jobs to their confirmed durable state, then compacts.
    Unpublished failed births whose own Jobs settled have nothing to publish. No wait, new timer or history sweep.
    A launch no server here holds settles only by its generation's proven end; its record goes from its own home."""
    from ouroboros.owned_shutdown import forget_ledgered_rows, installation_root
    from ouroboros.platform_process_target import held_launch, held_launches, release_settled_launch

    root = installation_root(drive_root)
    ledgers: Dict[pathlib.Path, Optional[dict]] = {}
    for launch, proc in held_launches():
        if proc._publication_pending:
            continue  # a wrapper may already have exited before the start has named it to its consumer
        drive = getattr(proc, "_kept_drive", None)
        if drive is not None and getattr(proc, "_kept_root", None) != root:
            continue
        if proc._launch_job.members() != 0:
            continue
        if proc._settlement_published:
            release_settled_launch(launch)
            continue
        if drive is None:
            continue
        if drive not in ledgers:
            readable, rows = pc._read_ledger_strict(drive)
            ledgers[drive] = {pc.custody_record_id(row): row for row in rows} if readable else None
        ledger = ledgers[drive]
        if ledger is None:
            continue
        row = getattr(proc, "_ouroboros_custody", None)
        latest = ledger.get(launch)
        if row is None or latest is None:
            if row is None and latest is None:  # the launch never entered durable custody
                release_settled_launch(launch, published=True)
            continue
        if not _same_launch(latest, row) or any(latest.get(key) != row.get(key) for key in (
                "session_id", "server_job", "scope_birth", "kernel_birth")):
            continue  # an empty Job proves only the launch this holder recorded
        if held_launch(launch) is not proc:
            continue
        proved = _publish_job_exit(drive, latest, time.monotonic())
        if proved is not None and forget_ledgered_rows(drive, [row, latest, proved], timeout_sec=0.0):
            release_settled_launch(launch, published=True)
    custody = read_custody(drive_root, every_drive=True, windows_legacy=True)
    records = _records_by_key(custody)
    now, homes = {}, {}  # this kernel's readings and each home's latest rows: one read each per sweep
    for row in custody.rows:
        launch = pc.custody_record_id(row) if windows_kept_row(row) else ""
        if not launch or id(row) in custody.unknown or held_launch(launch) is not None:
            continue
        record = records.get(pc.custody_key(row)) or {}
        source = (custody.legacy or {}).get(id(row))
        home = source[0].parents[2] if source else record.get("drive_root") or drive_root
        proved = _settle_or_anchor(home, row, time.monotonic(), now, homes, source)
        if proved is not None and record and not custody.blind:
            forget_ledgered_rows(home, [row, proved, record["ledger_entry"]], timeout_sec=0.0)


def _records_by_key(custody: LaunchCustody) -> Dict[Any, Dict[str, Any]]:
    """Each launch's ownership record by its row's custody key: its home ledger (``drive_root``) and its copy."""
    from ouroboros.owned_shutdown import _ledgered_launch

    return {pc.custody_key(record["ledger_entry"]): record
            for record in custody.records if record.get("drive_root") and _ledgered_launch(record)}


def quiesce_services(drive: pathlib.Path, timeout_sec: float) -> tuple[bool, List[str]]:
    """The Update writer fence consumes the same selection. Windows kept writers use only their own Job proof, which
    goes to their home ledger as in the sweep (``_settle_or_anchor``; this drive's compaction drops a forked copy and
    keeps its record); legacy POSIX writers keep the shared census and exact ledger reconciliation."""
    from ouroboros.platform_layer import kill_pid_tree, pid_provably_gone
    from ouroboros.utils import append_jsonl, utc_now_iso

    custody = read_custody(drive, every_drive=pc.IS_WINDOWS, windows_legacy=True)
    if not custody.readable:
        return False, ["custody_ledger:unreadable"]
    if custody.blind:
        return False, [f"custody_ownership:unknown: {custody.blind}"]
    targets, survivors, blockers, settled = [], [], [], []
    records = _records_by_key(custody)

    def live(entry: Dict[str, Any]) -> bool:
        return pc._fingerprint_matches(entry) or pc._service_group_survives_leader(entry)

    deadline, now, homes = time.monotonic() + max(0.0, float(timeout_sec)), {}, {}
    for entry in custody.rows:
        if pc.IS_WINDOWS and id(entry) in custody.unknown:
            survivors.append(entry)
            kind = "kept_service" if windows_kept_row(entry) else "custody_ownership:unknown"
            blockers.append(f"{kind}:{pc.custody_record_id(entry)}")
            continue
        if windows_kept_row(entry):
            source = (custody.legacy or {}).get(id(entry))
            home = source[0].parents[2] if source else (records.get(pc.custody_key(entry)) or {}).get("drive_root") or drive
            proof = _settle_or_anchor(home, entry, deadline, now, homes, source)
            if proof is None:
                survivors.append(entry)
                blockers.append(f"kept_service:{pc.custody_record_id(entry)}")
            else:  # a proof some record still names stays in its ledger until the sweep forgets that record
                (survivors if source or id(entry) in custody.copies else settled).append(proof)
            continue
        purpose = str(entry.get("purpose") or "")
        in_scope = (purpose.startswith(pc._LAUNCH_PURPOSES) or purpose == "maintenance") and entry.get("scope") in {
            "task", "session"}
        if pc.IS_WINDOWS and in_scope and purpose.startswith(_KEPT_PURPOSES):
            # The worker fence ended ordinary worker-owned services first. A still named unheld executor isn't a
            # license to terminate a reused numeric PID, even if its old command is still common on this host.
            if not pid_provably_gone(int(entry.get("pid") or 0)):
                survivors.append(entry)
                blockers.append(f"custody_service:{int(entry.get('pid') or 0)}")
            continue
        if in_scope and (pc._owned_service_row(entry) or live(entry)):
            targets.append(entry)
        elif live(entry):
            survivors.append(entry)
        elif (mismatch := pc.measured_identity_mismatch(entry)) and not pc.record_not_ours(drive, entry, mismatch):
            survivors.append(entry)
            blockers.append(f"custody_identity_unrecorded:{int(entry.get('pid') or 0)}")

    measured = [entry for entry in targets if pc._owned_service_row(entry)]
    for entry in targets:
        if not pc._owned_service_row(entry):
            if pgid := int(entry.get("pgid") or 0):
                pc.kill_process_group_id(pgid)
            else:
                kill_pid_tree(int(entry.get("pid") or 0))
    ended = pc.end_service_rows(drive, measured, retained=pc.live_daemon_root_pids(drive)) if measured else {}
    while time.monotonic() < deadline and any(live(entry) for entry in targets):
        time.sleep(0.05)
    for entry in targets:
        outcome = ended.get(id(entry))
        if (outcome is not None and not outcome["exit_confirmed"]) or live(entry):
            survivors.append(entry)
            blockers.append(f"custody_service:{int(entry.get('pid') or 0)}")
            continue
        mismatch = pc.measured_identity_mismatch(entry) if outcome is not None else {}
        if mismatch and not pc.record_not_ours(drive, entry, mismatch):
            survivors.append(entry)  # its own reach is gone; still owe the record that refutes its former leader
            blockers.append(f"custody_identity_unrecorded:{int(entry.get('pid') or 0)}")
            continue
        if outcome is not None and outcome.get("row"):
            settled.append(outcome["row"])
        if outcome is None or outcome["ended"]:
            append_jsonl(drive / "logs" / "supervisor.jsonl", {
                "ts": utc_now_iso(), "type": "process_reaped_for_update", "pid": int(entry.get("pid") or 0),
                "pgid": int(entry.get("pgid") or 0), "purpose": entry.get("purpose"),
            })
    pc._rewrite_ledger(drive, survivors, previous=custody.previous, settled=settled)
    return not blockers, blockers


def kept_service_help(blockers: List[str]) -> str:
    """The owner's next step past a ``kept_service:`` fence blocker: a held launch stops by its Job; an unheld one is
    proven ended only by a later boot's smaller count (``_generation_ended``), which no step can promise."""
    if not pc.IS_WINDOWS or not any(str(item).startswith("kept_service:") for item in blockers):
        return ""
    return (" Ouroboros could not confirm that a service a task kept running has stopped. If it is listed in"
            " Activity › Background, select Stop and try Update again. If the stop stays unconfirmed, restart Windows"
            " (not just Ouroboros; Shut down with Fast Startup does not count). Reopen Ouroboros soon after and try"
            " again. A reboot can prove the exit only if Ouroboros saved an earlier uptime for that launch and the"
            " new uptime is lower.")


def worker_job_popen(purpose: str, scope: str, scope_marker: str = "", receipt: Any = None) -> Any:
    """``spawn_supervised``'s Popen on Windows for a start that outlives its starter; None for the plain Popen. Every
    Windows pool worker is gated, so elsewhere this is the server (an inline carrier included): a kept service is born
    in its kept-services Job and its own (``platform_process_target.kept_popen``), or refused unborn, never plain.
    Inside a gated worker, whose strict Job ends all it starts, its server starts a kept service
    (``worker_starts.server_popen``; ``receipt``: the start's durable duty) and a daemon root is refused: the owned
    engine and a remote tunnel ask that server first."""
    from ouroboros.platform_layer import IS_WINDOWS
    from ouroboros.platform_process_target import inside_worker_job, kept_popen

    kept = _kept_row({"purpose": purpose, "scope": scope})
    if not inside_worker_job():
        return kept_popen(scope_marker) if kept and IS_WINDOWS else None
    if kept:
        from ouroboros.worker_starts import server_popen

        return server_popen(purpose, scope_marker, receipt)
    return _refused_daemon if scope == "daemon" else None


def _refused_daemon(cmd: Any, **_kwargs: Any) -> Any:
    from ouroboros.worker_starts import _unborn

    raise _unborn("a daemon root outlives its worker: only its server starts one")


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
    custody = read_custody(root, every_drive=True, windows_legacy=True)
    notes = [note for note in (custody.blind, "" if custody.readable else "the process ledger cannot be read") if note]
    drives = {custody_key(record["ledger_entry"]): pathlib.Path(record.get("drive_root") or root)
              for record in custody.records if isinstance(record.get("ledger_entry"), dict)}
    by_id = {str(record.get("record_id") or ""): record for record in custody.records}
    rows = [row for row in custody.rows if _kept_row(row)]
    row_keys = {custody_key(row) for row in rows}
    attached: Dict[tuple, Dict[str, Any]] = {}
    docker: List[tuple] = []
    legacy_files = {path: stored for path, stored in (custody.legacy or {}).values()}
    for record in custody.records:
        if record.get("kind") != "service":
            continue
        path = pathlib.Path(str(record.get("record_path") or ""))
        stored = legacy_files.get(path) or executor._load_process_record(path)
        if stored is None or not stored.get("keep_alive"):
            continue
        if _durable_launch(stored):  # its ledger row and this record are one launch, on every platform
            launch = executor._launch_row(stored)
            if custody_key(launch) not in row_keys:  # the ledger lost its row: the record's own copy stands in
                rows.append(launch)
                row_keys.add(custody_key(launch))
                drives[custody_key(launch)] = path.parents[2]
            if windows_kept_row(launch):
                drives.setdefault(custody_key(launch), path.parents[2])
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
            if pc.IS_WINDOWS:
                state = "unknown"  # unmarked local legacy record; a PID cannot describe the kept service's reach
            else:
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
    """``(rows, indexed, unknown, gaps)``: the kept launch rows (``_kept_row``) of this installation's ledger and of
    every launch its ownership set names on another drive, in ONE read of the set and each named ledger
    (``read_custody``, lenient lines), no census and no signal. ``indexed``: the record ids the set names; ``unknown``:
    ``id(row)`` of each row whose stores could not be read whole; ``gaps``: why a kept launch may be missing."""
    custody = read_custody(root, strict=False, every_drive=True)
    rows = [row for row in custody.rows if _kept_row(row) and int(row.get("pid") or 0) > 0]
    gaps = [note for note in (custody.blind, "" if custody.readable else "the process ledger cannot be read") if note]
    return rows, {str(record.get("record_id") or "") for record in custody.records}, custody.unknown, gaps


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
        rows, indexed, unknown, gaps = _kept_launches(installation_root(drive_root))
        rows = [row for row in rows if "kernel_birth" in row and pc.custody_record_id(row) in indexed
                and int(row["pid"]) not in pids]
        leaders = _kept_leaders(rows)
        pids |= {int(row["pid"]) for row in rows if leaders[id(row)] is True}
        unread = sorted(pc.custody_record_id(row) for row in rows if leaders[id(row)] is None or id(row) in unknown)
        if unread:
            gaps.append(f"kept launch(es) {', '.join(unread)} may run: their leader or their stores could not be read")
        return KeptSpare(pids, "; ".join(gaps))
    except Exception as exc:
        log.warning("kept services of %s could not be read", drive_root, exc_info=True)
        return KeptSpare(pids, f"kept services could not be read: {type(exc).__name__}")


_PANIC_RECORD_STOP_SEC = 0.2  # the record stop's share of Panic's request window; what it leaves stays stamped


def panic_stop_kept(drive_root: Any) -> Dict[str, Any]:
    """Panic's request for the kept launches no Popen here holds (ARCHITECTURE §9 "Panic path").

    A kept launch outlives the worker that started it, so no worker tree or Popen reaches it once that worker
    retired, and on macOS a platform binary hides its markers from the scope census. A launch of this release that
    the ownership set names, that neither this process's service nor executor table holds (their native requests
    do) and whose leader its kernel birth proves (``_kept_leaders``) is stamped ``stop_requested_at`` with no lock
    wait (a contended stamp lands as a pending copy), so ``finish_unconfirmed_stops`` retries what the hard exit cuts
    short, then ended by the exit's own record stop (``owned_shutdown._stop_records``: its measured identity, owed
    members and daemon roots), never by a signal of its own. That stop reads the process table first, and may wait
    for a ledger lock, so its first signal can come after the hard exit; the census and the stamp remain. Never
    joined past Panic's deadline. ``completed``: every target's exit confirmed by a strict re-read of the set;
    ``unconfirmed`` names what stays recorded; ``unknown`` adds ``note``: a store, a leader or a stamp it could not
    read or write."""
    from ouroboros import workspace_executor as executor
    from ouroboros.owned_shutdown import _stamp, _stop_records, installation_root, owned_records
    from ouroboros.process_census import launch_id
    from ouroboros.tools import services

    root = installation_root(drive_root)
    rows, indexed, unknown, gaps = _kept_launches(root)
    held = {launch_id(record.scope_marker) for record in services._SERVICES.copy().values()}
    held |= {launch_id(record.scope_marker) for record in executor._SERVICES.copy().values()
             if record.local_proc is not None}
    wanted = indexed - held
    rows = [row for row in rows if "kernel_birth" in row and pc.custody_record_id(row) in wanted]
    leaders = _kept_leaders(rows)
    ids = {pc.custody_record_id(row) for row in rows if leaders[id(row)] is True}
    unread = sorted(pc.custody_record_id(row) for row in rows if leaders[id(row)] is None or id(row) in unknown)
    try:
        targets = (_stamp(root, "stop_requested_at", lambda entry: entry.get("record_id") in ids, timeout_sec=0.0)
                   if ids else [])
    except Exception:
        log.warning("Panic could not stamp the kept launches of %s", root, exc_info=True)
        targets = []
    remaining = _stop_records(root, targets, time.monotonic() + _PANIC_RECORD_STOP_SEC) if targets else []
    unstamped = sorted(ids - {entry["record_id"] for entry in targets})
    if ids:  # the stop's own last read is lenient, and a contended stamp's pending write is not checked: read strictly
        try:
            named = {str(record.get("record_id") or ""): record for record in owned_records(root, strict=True)}
            remaining = sorted(ids & set(named))
            unstamped = [record_id for record_id in remaining
                         if not (named[record_id].get("stop_requested_at") or named[record_id].get("unconfirmed_since"))]
        except Exception:
            gaps.append("the ownership set cannot be re-read after the stop")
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
    from ouroboros.platform_process_target import inside_worker_job

    if inside_worker_job():  # the server holds the launch's own Job: it stops it, with this task's authority
        from ouroboros.worker_starts import server_kept_stop

        return {**receipt, **server_kept_stop(launch_id, reason, timeout_sec)}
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
                       detail="no process of this launch is running; nothing was signalled; no capture had consumed "
                              "its output declaration, so its declared outputs were captured now (see outputs)")
        receipt["ok"] = receipt["outputs"]["state"] in ("captured", "none_declared")
    elif match is None:
        receipt.update(outcome="not_found", detail="no kept service with this launch id is running; nothing was signalled")
    else:
        item, entries = match
        receipt.update(name=item["name"], task_id=item["task_id"], log_path=item["log_path"])
        drive = pathlib.Path(entries[0].get("drive_root") or root)
        ids = {entry["record_id"] for entry in entries}
        _stamp(root, "stop_requested_at", lambda entry: entry.get("record_id") in ids)
        remaining = _stop_records(root, entries, time.monotonic() + max(0.0, float(timeout_sec)))
        try:
            after, complete, note = _kept_selection(root)
            still = next((left for left, _entries in after if left["launch_id"] == launch_id), None)
        except Exception as exc:
            still, complete, note = None, False, f"custody could not be read: {type(exc).__name__}"
        receipt["outputs"] = {"task_id": item["task_id"], "state": "not_attempted",
                              "detail": "declared outputs are captured once its stop is confirmed; its declaration "
                                        "stays, and a later stop of this launch id captures them once it has ended"}
        if still is not None or ids.intersection(remaining):
            state = still["state"] if still is not None else "custody remains"
            receipt.update(outcome="not_confirmed", detail=(
                f"its processes are not confirmed ended ({state}); the stop stays recorded and the next "
                "start retries it"))
        elif not complete:
            receipt.update(outcome="unknown", detail=f"after the stop {note}")
        else:
            receipt["outputs"] = capture_kept_service_outputs(drive, item["task_id"], launch_id, actor=actor,
                                                              reason=reason)
            receipt.update(ok=receipt["outputs"]["state"] in ("captured", "none_declared"), outcome="stopped",
                           detail="no process of this launch is running; its log is kept for retention")
    try:
        append_jsonl(root / "logs" / "events.jsonl", {"ts": receipt["stopped_at"], "type": "kept_service_stop",
                                                       **{key: value for key, value in receipt.items() if key != "ok"}})
    except Exception:
        log.warning("kept service stop of %s is not recorded in events", launch_id, exc_info=True)
    return receipt

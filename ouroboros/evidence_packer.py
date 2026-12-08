"""Evidence packing passes the maintenance child runs (``ouroboros/maintenance.py``, job ``evidence_packing``);
storage protocol: docs/PERSISTENCE.md, evidence pack row.

A terminal task can pack once no review or council can still read a loose source
(``evidence_packs.task_packable``): a pending council alone is not a loose reader if its remaining
seats are proven tool-less packets. No money or delivery
fact is consulted, because packing moves verified bytes, never content, and anything written for the
task later becomes its next generation. Loose blobs stay for the tasks whose row is live or under an
open review or council when the pass takes its keep-set (read once through their indexes, before the
first unlink: ``PackSweep``); a blob a manifest names after that may leave with a task the pass packs and
is then read from that task's verified pack. A pass's census is the tasks whose rows were written terminal
since the position its last pass recorded (``tasks.terminal_seq``) plus the candidates that pass left
unfinished; a position holds only along the chain of bodies it was recorded in (``census_body_matches``: an
older body's writes stamp no ``terminal_seq``), else (``census_since``) the pass looks at every task row, in
pages, the last written first, and then at the folders no row knows. A page's candidates are packed before
the next page is read, and its end is a saved place (``saved_walk``), so a killed child repeats one page.
"""
from __future__ import annotations

import contextlib
import datetime
import hashlib
import json
import logging
import os
import pathlib
import sqlite3
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros import evidence_pack_publication as publication
from ouroboros import evidence_packs as packs
from ouroboros import store
from ouroboros.store_capture import capture
from ouroboros.utils import atomic_write_json, fsync_folder, replace_atomic, utc_now_iso

log = logging.getLogger(__name__)
# ``packed`` = new generations written; ``examined`` = candidates processed; ``verified_bytes`` = raw bytes re-read;
# ``missing`` = referenced records neither loose nor packed; ``live``/``reading``/``storeless`` = folders still
# holding loose evidence because their task runs / is terminal under an open review / has no store row;
# ``deferred`` = candidates whose unlink waited for a held custody lock, a moved stamp, a row no longer packable or
# a store phase that refuses deletion (retried next pass).
COUNTERS = ("packed", "examined", "swept", "candidates", "raw", "compressed", "verified_bytes",
            "unlinked", "kept", "busy", "faults", "archived", "missing", "live", "reading", "storeless", "deferred")


_ROW_COLUMNS = ("status", "write_seq", "updated_at", "review_collection_pending", "plan_collection_pending")
_PACKET_ONLY = "pending_packets_only"  # sweep projection, never a task column or council outcome
_LEGACY_WAVE = "legacy_wave_pending"  # sweep projection holding the row (``_legacy_wave_readers``), never a column
CENSUS_PAGE = 256  # task rows one read takes; never where a pass ends


class PlanReaderProof(NamedTuple):
    """A positive loose-reader classification, valid only for the captured selector and row."""

    task_id: str
    write_seq: int
    selector: Optional[int]
    review_selector: Optional[int]
    fact: str | int

    def matches(self, task_id: str, row: tuple) -> bool:
        return (task_id, row[1], row[3], row[4]) == (self.task_id, self.write_seq, self.review_selector, self.selector)


def _terminal(row: Optional[tuple]) -> bool:
    from ouroboros.task_status import SETTLED_STATUSES

    return row is not None and str(row[0] or "") in SETTLED_STATUSES


def _packable(row: Optional[tuple]) -> bool:
    proof = plan_reader_proof(row)
    return row is not None and packs.row_packable(row[0], 0 if proof else row[3], 0 if proof else row[4])


def _pending_packets_only(projected: Any) -> bool:
    """Only a well-formed plan with exclusively tool-less pending seats is proof.
    Native API review is not a packet; a lost or unidentified external launch is not terminal."""
    from ouroboros import plan_record

    try:
        record = plan_record.validate_record(projected)
    except (TypeError, ValueError, RecursionError):
        return False
    seats = [seat for _, seat in plan_record.pending_participants(record)]
    return bool(seats) and all(
        seat.get("route") == "api_chat" and seat.get("retrieves") is False
        and isinstance(slot := seat.get("slot"), dict) and slot.get("slot_id") == seat.get("seat_id")
        and slot.get("route") == "api_chat" and slot.get("delivery") == "packet" for seat in seats)


def plan_reader_proof(row: Optional[tuple]) -> Optional[PlanReaderProof]:
    return row[4] if row is not None and isinstance(row[4], PlanReaderProof) else None


def plan_reader_row(txn: store.Txn, task_id: str, proof: Optional[PlanReaderProof] = None) -> Optional[tuple]:
    """Read the addressed row at the barrier; no body read or decode under it."""
    row = txn.row(str(task_id), *_ROW_COLUMNS)
    if proof is not None and row is not None and proof.matches(task_id, row):
        return (*row[:4], proof)
    return row


def _project_plan_readers(root: pathlib.Path, rows: dict, known: Optional[dict] = None,
                          looked: Optional[dict] = None) -> dict:
    """Classify an addressed 1/NULL from its exact body, not from the absence of a typed flag; an earlier-schema
    wave still owing a seat holds it (``_LEGACY_WAVE``). Reuse only positive proofs for the same write and selector;
    parse after the store read closes. LOOKED (a pass's portion): each row whose seats were read, with its folders as
    statted before that read and its owed seats' call files as statted before theirs when a wave holds it
    (``moved_holds``: an outcome written after the read moves them), else ``None``."""
    from ouroboros import obligations, plan_record

    for task, row in rows.items():
        if not (_terminal(row) and row[3] in (0, None) and row[1] > 0 and (row[3] is None or row[4] in (1, None))):
            continue
        proof = plan_reader_proof(known.get(task)) if known is not None else None
        if proof is not None and proof.matches(task, row):
            rows[task] = (*row[:4], proof)
            continue
        folders = _folders(root, task) if looked is not None else None
        body = _row_body(root, task, row)
        if body is None:
            if looked is not None:
                looked[task] = _hold_snapshot(folders)
            continue
        if row[3] is None and obligations.review_collection_pending(body):
            continue  # a legacy filesystem reviewer may still need the absolute checkpoint name
        waiting = _legacy_wave_readers(root, task, body)
        if looked is not None:
            looked[task] = None if waiting is None else _hold_snapshot(folders, *waiting)
        if waiting is not None:
            rows[task] = (*row[:4], _LEGACY_WAVE)
            continue
        plan = body.get(plan_record.PLAN_RECORD_KEY)
        if row[4] == 0 or (row[4] is None and _legacy_without_plan_readers(plan)):
            fact = 0
        elif _pending_packets_only(plan):
            fact = _PACKET_ONLY
        else:
            continue
        rows[task] = (*row[:4], PlanReaderProof(task, row[1], row[4], row[3], fact))
    return rows


def _row_body(root: pathlib.Path, task: str, row: tuple) -> Optional[Dict[str, Any]]:
    """The body of exactly ROW's write (``None``: another write or status since, or unreadable)."""
    from ouroboros.store_hot_facts import own_document

    with store.open_store(root, write=False) as txn:
        captured = txn.conn.execute("SELECT body FROM task_bodies JOIN tasks USING (task_id) WHERE task_id=? AND "
                                    "write_seq=?", (task, row[1])).fetchone()
    body, _ = own_document(task, captured[0] if captured else None)
    return body if body is not None and body.get("status") == row[0] else None


def _hold_legacy_waves(root: pathlib.Path, rows: dict, tasks, stamps: Dict[str, str]) -> Tuple[dict, dict]:
    """A 0/0 row is packable by its selectors, which never read an earlier-schema ``plan_review_state``: of TASKS,
    the candidates whose stamp moved (so an unchanged history reads no body), ``(held, deferred)``, each with its
    folders as its census stamp (STAMPS) saw them, before the reads below (``moved_holds``: an outcome written after
    them moves those): held, each whose body's wave still owes a seat (``_legacy_wave_readers``, its owed seats' call
    files too), read again whenever a census addresses it; deferred, each whose exact body is not at hand (a write
    since, such as a cost refresh, or an unreadable body), which proves no reader absent. Both wait unpacked."""
    held, deferred = {}, {}
    for task in tasks:
        row = rows.get(task)
        if row is None or row[3] != 0 or row[4] != 0:
            continue
        body = _row_body(root, task, row)
        waiting = None if body is None else _legacy_wave_readers(root, task, body)
        if body is None or waiting is not None:
            rows[task] = (*row[:4], _LEGACY_WAVE)
            folders = json.loads(stamps[task])[-4:]  # a stamp ends in ``_folders``
            (deferred if body is None else held)[task] = _hold_snapshot(folders, *(waiting or ([], True)))
    return held, deferred


def _hold_snapshot(folders: list, receipts: tuple | list = (), retry: bool = True) -> list | dict:
    files = [*folders, *receipts]
    return {"files": files, "retry": True} if retry else files


def _legacy_wave_readers(root: pathlib.Path, task: str, body: Dict[str, Any]) -> Optional[Tuple[list, bool]]:
    """What the earlier schema's open wave (``plan_record.import_legacy_v2``: never rewritten) still waits for:
    ``None`` when it owes no seat, else each owed seat's call files (``_receipts``) as statted before its outcome was
    read, and whether any proof read was temporarily unavailable. A seat not recorded as reading its packet alone
    (an agent session, an API seat whose retrieval no row
    states; a custody without its rows owes one) is owed while its own operation has no complete outcome
    (``_operation_settled``). Such a reader may hold a loose file's absolute name, as a current pending seat may; the
    frozen state never says it ended."""
    from ouroboros import plan_record
    from ouroboros.task_results import PLAN_REVIEW_STATE_KEY

    wave = plan_record.import_legacy_v2(body.get(PLAN_REVIEW_STATE_KEY)).get("pending_wave") or {}
    if not wave:
        return None
    owed: Optional[list] = None if wave.get("actors") else []
    retry = False
    retry_key = str(wave.get("retry_key") or "")
    for actor in wave.get("actors") or ():
        if actor.get("route") == "api_chat" and actor.get("retrieves") is False:
            continue
        seen = _receipts(root, task, str(actor.get("operation_id") or ""))  # before its read: one written then moves
        settled = _operation_settled(root, task, actor, retry_key,
                                     any(len(entry) > 2 and not entry[0].endswith("_prompt.json") for entry in seen))
        if settled is not True:
            retry |= settled is None
            owed = [*(owed or ()), *seen]
    return None if owed is None else (owed, retry)


def _receipts(root: pathlib.Path, task: str, operation: str) -> list:
    """Stat named call files in the same retained placements as the reader. Keep the two ordinary child spellings
    even if absent so a later publication there wakes the hold. A stat grants no read and proves no outcome."""
    from ouroboros.observability import call_manifest_path
    from ouroboros.source_retention import retained_task_roots

    if not operation:
        return []
    try:
        root = root.resolve()
        name = call_manifest_path(root, task, operation).parent.name
        drives = (root, root / "state" / "headless_tasks" / name / "data", root / "task_drives" / name,
                  *retained_task_roots(root, task))
        return [_entry(root, call_manifest_path(drive, task, f"{operation}_{suffix}"))
                for drive in dict.fromkeys(drives) for suffix in ("response", "error", "prompt")]
    except ValueError:  # a root no call is addressed under (``read_call_payload`` refuses it too): its folders wake it
        return []


def _operation_settled(root: pathlib.Path, task: str, actor: Dict[str, Any], retry_key: str = "",
                       manifest_seen: bool = False) -> Optional[bool]:
    """A legacy seat's producer ended, as the wave's own collector reads it from disk
    (``tools.plan_review.collect_legacy_contributions``: ``review_operation.recorded_review_assignment``, then
    ``recover_review_producer``), never asking an engine: the seat's retained prompt proves its assignment (this task,
    the plan review, the wave's RETRY_KEY, the seat and binding it recorded); its operation's call (the response, else
    the error; a retained root's too) is producer-complete and bound to exactly that assignment and to the invocation
    the seat recorded (``review_dispatch.recorded_invocation_tokens``), a session's to its exact delegated invocation
    (``review_session_custody``); and its outcome is neither in flight nor of lost custody
    (``review_custody.finalize_review_actor``): the completion flag alone ends nothing. ``None`` marks an unreadable
    proof eligible for the narrow retry look, not an end; a held store defers the pass."""
    from ouroboros.observability import read_call_payload
    from ouroboros.review_custody import finalize_review_actor
    from ouroboros.review_dispatch import recorded_invocation_tokens, review_operation_binding
    from ouroboros.review_operation import recorded_review_assignment
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.review_session_custody import validate_producer_invocation

    operation = str(actor.get("operation_id") or "")
    for suffix in ("response", "error") if operation else ():
        try:
            try:
                manifest, payload, _ref = read_call_payload(root, task_id=task, call_id=f"{operation}_{suffix}")
            except FileNotFoundError:
                continue
            binding, outcome = manifest.get("review_operation_binding"), payload.get("producer_outcome")
            complete = manifest.get("producer_complete") is True and isinstance(outcome, dict)
            if not (complete and isinstance(binding, dict) and outcome.get("recovery_binding") == binding):
                return False
            request, slot = recorded_review_assignment(root, task_id=task, surface="plan_review", row=actor,
                                                       retry_key=retry_key)
            token = str(binding.get("pending_invocation_id") or "")
            expected = review_operation_binding(request, slot, operation)
            if str(getattr(slot.route, "value", slot.route)) == "agent_session":
                validate_producer_invocation(root, token, expected, payload, outcome, error_source=suffix == "error",
                                             retry_unavailable=True)
            seat = ReviewActorRecord(**outcome)
            seat.usage = dict(payload.get("usage") or {})
            finalize_review_actor(seat, operation_id=operation, late=True)
        except store.StoreBusy:
            raise  # a held store defers the whole pass, as at its other reads
        except (OSError, store.StoreError, sqlite3.Error):
            return None  # a dependency can become readable without moving these call files
        except Exception:  # a proof unread or refused now: unknown, never an end
            return False
        tokens = recorded_invocation_tokens(actor)
        return ({key: value for key, value in binding.items() if key != "pending_invocation_id"} == expected
                and (outcome.get("operation_id"), outcome.get("slot_id")) == (operation, slot.slot_id)
                and (not tokens or tokens == {token})
                and seat.operation_state not in {"in_flight", "custody_lost"} and not seat.late_result_pending)
    return None if manifest_seen else False  # a named receipt can predate availability of its CAS body


def _legacy_without_plan_readers(plan: Any) -> bool:
    from ouroboros import plan_record

    try:
        return not any(plan_record.pending_participants(plan_record.validate_record(plan)))
    except (TypeError, ValueError, RecursionError):
        return False


def task_rows(root: pathlib.Path, ids, *, plan_readers: bool = True) -> Dict[str, Optional[tuple]]:
    """Fetch only the addressed rows; discovery need not decode any council evidence."""
    ids = sorted(set(ids))
    with store.open_store(root, write=False) as txn:
        found = {record["task_id"]: tuple(record[name] for name in _ROW_COLUMNS) for record in
                 txn.conn.execute(f"SELECT task_id, {', '.join(_ROW_COLUMNS)} FROM tasks WHERE task_id IN "
                                  "(SELECT value FROM json_each(?))", (json.dumps(ids),))}
    rows = {task: found.get(task) for task in ids}
    return _project_plan_readers(root, rows) if plan_readers else rows


def census_page(root: pathlib.Path, before: Optional[int] = None) -> List[Tuple[int, str, tuple]]:
    """``(place, task, row)`` of the next ``CENSUS_PAGE`` task rows below place BEFORE. A place is the rowid: a
    written row takes the store's next one (``Txn.store_task``), so the work last written comes first, whatever
    the history; and a row nothing wrote keeps its place, or a lower one after a vacuum, so a walk down the
    places meets each such row."""
    with store.open_store(root, write=False) as txn:
        captured = capture(txn.conn, f"SELECT rowid AS place, task_id, {', '.join(_ROW_COLUMNS)} FROM tasks "
                           "WHERE rowid<? ORDER BY rowid DESC LIMIT ?",
                           (2 ** 63 - 1 if before is None else before, CENSUS_PAGE), ("place", "task_id", *_ROW_COLUMNS))
    return sorted(((place, task, tuple(row)) for place, task, *row in captured.tuples()), reverse=True)


def task_stamps(root: pathlib.Path, task_id: str, *, txn=None, plan_proof=None) -> str:
    """One task's stamp; unlink must still see the same row fact as the census."""
    with (store.open_store(root, write=False) if txn is None else contextlib.nullcontext(txn)) as txn:
        row = plan_reader_row(txn, str(task_id), plan_proof)
    return _stamp(root, task_id, row)


def _stamp(root: pathlib.Path, task_id: str, row: Optional[tuple]) -> str:
    """The facts the rule reads: the row's status and reader facts (``None``: no row) and the two evidence
    directories' identity (``_folders``), built from facts already read: no store access, so no transaction spans its
    ``stat`` calls."""
    proof = plan_reader_proof(row)
    stamps: list = [("status", None if row is None else str(row[0] or "")), ("review", None if row is None else row[3]),
                    ("plan", proof.fact if proof else None if row is None else row[4])]
    if proof:
        # The proof is of this row's write alone; a later write under the same selector moves the stamp. A row
        # without one (0, a settled council) has no such fact: a checkpoint that came during the pass is told by
        # its file (``_pack_portion``).
        stamps.append(("plan_proof", proof.write_seq, proof.selector))
    return json.dumps(stamps + _folders(root, task_id), sort_keys=True, separators=(",", ":"))


def _folders(root: pathlib.Path, task_id: str) -> list:
    """The identity of the task's two evidence folders, calls and checkpoints (``[name, 0]``: not there or not
    statted): a manifest or checkpoint written there moves it; the packer's unlinks of blobs never touch either."""
    from ouroboros.artifacts import task_artifact_dir_path

    art = task_artifact_dir_path(root, task_id, create=False)
    sh = art / "source_handles"
    return [_entry(root, path) for path in (
        root / "observability" / "calls" / task_id,
        art.joinpath(*packs.CHECKPOINTS_REL.parts),
        sh / "sources.sqlite", sh / "sources.sqlite-wal")]


def _entry(root: pathlib.Path, path: pathlib.Path) -> list:
    """PATH's identity under ROOT: ``[name, inode, size, mtime_ns]``, or ``[name, 0]`` when not there or not statted."""
    try:
        stat = path.stat()
        if path.name.endswith("-wal") and stat.st_size == 0:
            return [str(path.relative_to(root)), 0]  # an empty WAL left by a checkpoint is no write
        return [str(path.relative_to(root)), stat.st_ino, stat.st_size, stat.st_mtime_ns]
    except OSError:
        return [str(path.relative_to(root)), 0]


def moved_holds(root: pathlib.Path, held: Any, *, retry: bool = False) -> List[str]:
    """Of the tasks a pass left waiting for a legacy reader or their exact body (the job row's ``held``: each with
    its ``_folders`` and its owed seats' call files, ``_receipts``, as statted before its seats were read, saved with
    each place a census saves), those where any of these changed since, by stats alone: a seat's outcome written, even
    during that read or within its folder's timestamp granularity, a checkpoint stored, the folders gone. Each is
    looked at again. The existing retry look rechecks exact unavailable proofs; unchanged incomplete/bad proofs
    launch no pass. Old list snapshots remain readable."""
    if not isinstance(held, dict):
        return []
    root = pathlib.Path(root)
    moved = []
    for task, snapshot in held.items():
        seen = snapshot.get("files") if isinstance(snapshot, dict) else snapshot
        if not isinstance(seen, list) or _restat(root, seen) != seen:
            moved.append(str(task))
        elif retry and isinstance(snapshot, dict) and snapshot.get("retry") and _legacy_proof_readable(root, str(task)):
            moved.append(str(task))
    return sorted(moved)


def _legacy_proof_readable(root: pathlib.Path, task: str) -> bool:
    """Recheck only an addressed deferred proof, never using manifest readability alone as proof of settlement."""
    row = task_rows(root, [task], plan_readers=False)[task]
    if not _terminal(row):
        return False
    body = _row_body(root, task, row)
    return body is not None and _legacy_wave_readers(root, task, body) is None


def _restat(root: pathlib.Path, seen: Any) -> Optional[list]:
    """SEEN's entries (``_entry``) statted again by their names (``None``: not entries this version wrote, so moved)."""
    try:
        return [_entry(root, root / str(name)) for name, *_rest in seen]
    except (TypeError, ValueError):
        return None


def _calls_entry(root: pathlib.Path, task_id: str, stamp: str) -> Optional[list]:
    """The task's calls folder as ``stamp`` saw it (``_stamp``): a manifest written there moves it, while the
    packer's own unlinks (blobs, checkpoint handles) never touch that folder."""
    key = str((root / "observability" / "calls" / task_id).relative_to(root))
    return next((entry for entry in json.loads(stamp) if entry[0] == key), None)


def _is_directory(path: pathlib.Path) -> bool:
    """Path.is_dir silences I/O errors on some Python versions. Only missing paths mean no evidence."""
    import stat

    try:
        return stat.S_ISDIR(path.stat().st_mode)
    except (FileNotFoundError, NotADirectoryError):
        return False


def _loose_task_ids(root: pathlib.Path, stop: Optional[Callable[[], bool]] = None, known=frozenset()) -> set:
    """The evidence folders, listed; those of KNOWN tasks are passed by name, unprobed."""
    from ouroboros import task_source_views as tsv

    ids = set()
    for directory, checkpoints in ((root / "observability" / "calls", False),
                                   (root / "task_results" / "artifacts", True)):
        if stop is not None and stop():
            return ids
        with contextlib.suppress(FileNotFoundError), os.scandir(directory) as entries:
            for entry in entries:
                if stop is not None and stop():
                    return ids
                if entry.name not in known and entry.is_dir(follow_symlinks=False) and (not checkpoints or
                        _is_directory(pathlib.Path(entry.path) / "source_handles" / "context_checkpoints")
                        or tsv.has_packable_container(entry.path)):
                    ids.add(entry.name)
    return ids


def swept_stamps(root: pathlib.Path, *, discovery: bool = False, ids=None) -> Optional[Dict[str, str]]:
    """Per task, the stamps the last sweep recorded (``ids``: those tasks' rows only, by key); ``None``
    when the cache is unavailable."""
    if not packs.packs_dir(root).is_dir():
        return {}
    query, params = "SELECT task_id, stamps FROM swept", ()
    if ids is not None:
        query, params = query + " WHERE task_id IN (SELECT value FROM json_each(?))", (json.dumps(sorted(ids)),)
    try:
        with packs.open_index(root, **({"wait_sec": 0} if discovery else {})) as conn:
            return {row["task_id"]: row["stamps"] for row in conn.execute(query, params)}
    except store.StoreBusy:
        if discovery:
            raise  # advisory discovery skips this pass instead of waiting or spawning on contention
        return None
    except (store.StoreError, sqlite3.Error, OSError) as exc:
        if discovery and isinstance(exc, sqlite3.OperationalError) and store.busy(exc):
            raise store.StoreBusy("evidence index read busy", reason="contention") from exc
        return None


def record_swept(root: pathlib.Path, task_id: str, stamps: str) -> None:
    _record_swept(root, {task_id: stamps})


def _record_swept(root: pathlib.Path, stamps: Dict[str, str]) -> None:
    if stamps:
        with contextlib.suppress(store.StoreError, sqlite3.Error, OSError):
            with packs.open_index(root, write=True) as conn:
                conn.executemany("INSERT OR REPLACE INTO swept VALUES (?,?)", sorted(stamps.items()))


def _task_loose(root: pathlib.Path, task_id: str) -> bool:
    """``_loose_task_ids``' rule for one task: a calls folder, a checkpoint folder under its artifacts, or a
    ``sources.sqlite`` with something to pack."""
    from ouroboros import task_source_views as tsv
    from ouroboros.artifacts import task_artifact_dir_path

    art = task_artifact_dir_path(root, task_id, create=False)
    try:
        return (_is_directory(root / "observability" / "calls" / task_id) or
                _is_directory(art.joinpath(*packs.CHECKPOINTS_REL.parts)) or tsv.has_packable_container(art))
    except (OSError, sqlite3.Error, ValueError):
        return True  # candidate, not an absence: the pass lists the task, retaining a fault by name


def _loose_of(root: pathlib.Path, task_ids, stop: Optional[Callable[[], bool]] = None) -> set:
    """Those of TASK_IDS with loose evidence (two stats each); never a listing."""
    from ouroboros.task_results import validate_task_id

    ids = set()
    for task_id in task_ids:
        if stop is not None and stop():
            break
        try:
            task_id = validate_task_id(task_id)
        except ValueError:
            continue
        if _task_loose(root, task_id):
            ids.add(task_id)
    return ids


def _addressed_pages(root: pathlib.Path, since: Optional[int], owed=(), *,
                     through: Optional[int] = None, stop: Optional[Callable[[], bool]] = None) -> Iterator[List[str]]:
    """Owed names first, then bounded newest-first pages of the captured terminal-write interval."""
    from ouroboros.task_store import terminal_write_page

    stopped = stop or (lambda: False)
    if stopped():
        return
    upper = terminal_revision(root) if since is not None and through is None else through
    pending = list(dict.fromkeys(owed))
    for start in range(0, len(pending), CENSUS_PAGE):
        if stopped():
            return
        yield pending[start:start + CENSUS_PAGE]
    if since is None or upper is None:
        return
    seen = set(pending)
    while since < upper and not stopped():
        page = terminal_write_page(root, since, upper, CENSUS_PAGE)
        if not page:
            break
        yield [task for task, _ in page if task not in seen]
        upper = page[-1][1] - 1  # terminal_written assigns a unique counter value to each row


def packing_body_stamp(previous: Any, sha: str) -> dict:
    """One census chain across compatible boots; a writer unaware of this field replaces it."""
    stamp = utc_now_iso()
    token = previous.get("packing_census_v1") if isinstance(previous, dict) else None
    return {"sha": sha, "at": stamp, "packing_census_v1": token or f"{sha}@{stamp}"}


def store_body(root: pathlib.Path) -> Optional[Dict[str, Any]]:
    """The store's body fact, ``meta.last_store_body`` (``store_import._ensure``: the HEAD that last booted
    on the store, rewritten only when it differs): one meta read, the fact a position is recorded under."""
    with store.open_store(root, write=False) as txn:
        body = txn.meta("last_store_body")
    return dict(body) if isinstance(body, dict) else None


def census_since(row: Dict[str, Any], counter: int, body: Optional[Dict[str, Any]]) -> Optional[int]:
    """The counter position the job row's last pass covered, when the rows written since can be
    addressed: this body's pass records ``census`` beside ``terminal`` (the same value), ``pending``
    as the ids it left and ``body`` as the store's body fact (BODY: the fact now), so a pass of a body
    that stamps no ``terminal_seq`` (it moves ``terminal`` alone and counts ``pending``), a store restored
    from a copy (the counter below the position) and a body outside this chain booted on the store since
    (``census_body_matches``: its writes moved the counter without a stamp, whether or not its packer ran)
    all read as ``None``: a whole census is owed, as at the first run."""
    census, pending = row.get("census"), row.get("pending")
    if (isinstance(census, int) and census == row.get("terminal") and 0 <= census <= int(counter)
            and (not pending or isinstance(pending, list)) and census_body_matches(row.get("body"), body)):
        return census
    return None


def census_body_matches(previous: Any, current: Any) -> bool:
    """An exact boot or the uninterrupted chain both writers marked as addressable."""
    return previous == current or (isinstance(previous, dict) and isinstance(current, dict)
                                   and bool(previous.get("packing_census_v1"))
                                   and previous["packing_census_v1"] == current.get("packing_census_v1"))


def saved_walk(row: Dict[str, Any], counter: int, body: Optional[Dict[str, Any]]) -> Optional[Dict[str, int]]:
    """Where an earlier pass left a whole census (the job row's ``cursor``): a row at place ``before`` or above was
    looked at since its last write, waits by name (``pending``) or brings itself back by its terminal write, past
    ``terminal``. Only a place to look from, never leave to delete; ``None`` (no cursor, another writer's chain, a
    counter that went back): from the last written row."""
    cursor = row.get("cursor")
    if not isinstance(cursor, dict) or not census_body_matches(cursor.get("body"), body):
        return None
    place = {key: cursor.get(key) for key in ("terminal", "before")}
    if any(type(value) is not int or value < 0 for value in place.values()) or place["terminal"] > counter:
        return None
    return place


def pending_plan_backfill(txn, *, check: bool = False, after: str = ""):
    """Only indexed terminal council rows that an older census could have left held: whether any is past AFTER
    (``check``), else the next page of them (``CENSUS_PAGE``, in task id order), so a pass's short write reads one
    page and the job row keeps where it got (``backfill_position``)."""
    from ouroboros.task_status import SETTLED_STATUSES

    statuses = sorted(SETTLED_STATUSES)
    rows = txn.conn.execute(
        "SELECT task_id FROM tasks INDEXED BY tasks_plan_collection WHERE plan_collection_pending=1 AND task_id>? "
        f"AND status IN ({','.join('?' for _ in statuses)}) ORDER BY task_id LIMIT ?",
        (after, *statuses, 1 if check else CENSUS_PAGE))
    return rows.fetchone() is not None if check else [row[0] for row in rows]


def backfill_position(row: Dict[str, Any]) -> Optional[str]:
    """Where the job row's backfill of held council rows got: ``None`` once done (``packet_reader_backfill``
    true), else the last task id a pass took (``""``: not begun)."""
    done = row.get("packet_reader_backfill")
    return None if done is True else done if isinstance(done, str) else ""


def owed_ids(row: Dict[str, Any]) -> Tuple[str, ...]:
    """The candidates the job row's last pass left unfinished (``pending``: deferred, busy or faulted)."""
    pending = row.get("pending")
    return tuple(str(task) for task in pending) if isinstance(pending, list) else ()


def _changed_stamps(root: pathlib.Path, *, rows: Optional[dict] = None, ids: Optional[set] = None,
                    stop: Optional[Callable[[], bool]] = None, since: Optional[int] = None,
                    owed=()) -> Iterator[Tuple[str, str]]:
    """Tasks with loose evidence whose status or directories changed since a sweep recorded them, with
    their stamps; an owed task is yielded whatever its stamp (another attempt is what it is owed).
    The rows come from ONE short read that is closed before the directory probes."""
    root = pathlib.Path(root)
    if ids is None and since is not None:
        owed = dict.fromkeys(owed)
        for names in _addressed_pages(root, since, owed, stop=stop):
            if stop is not None and stop():
                return
            yield from _changed_stamps(root, ids=_loose_of(root, names, stop), rows=rows, stop=stop, owed=owed)
        return
    if ids is None:
        ids = _loose_task_ids(root) if stop is None else _loose_task_ids(root, stop)
    if not ids or (stop is not None and stop()):
        return
    rows_were_missing = rows is None
    if rows_were_missing:
        rows = task_rows(root, ids, plan_readers=stop is None)
    if stop is not None and stop():
        return
    swept = swept_stamps(root, discovery=rows_were_missing and stop is not None, ids=ids)
    owed = owed if isinstance(owed, (dict, set, frozenset)) else set(owed)
    for task in sorted(ids):
        if stop is not None and stop():
            return
        row = rows.get(task)
        stamp = _stamp(root, task, row)
        possible_packet = (rows_were_missing and stop is not None and _terminal(row)
                           and row[3] != 1 and (row[4] in (1, None) or row[3] is None))
        if possible_packet or swept is None or task in owed or swept.get(task) != stamp:
            yield task, stamp


def changed_stamps(root: pathlib.Path, **census) -> Dict[str, str]:
    """Full child census; never reuse the parent's advisory discovery as unlink authority."""
    return dict(_changed_stamps(root, **census))


def packing_pending(root: pathlib.Path, stop: Callable[[], bool], *, since: Optional[int] = None, owed=()) -> bool:
    """Advisory, stop-aware look for a first candidate: archives and an index awaiting its rebuild first
    (pass-level work: ``packs.index_owed`` takes stats, opens nothing of the packs), then only the first
    changed stamp of the census (``since``/``owed`` as ``run_pass``: the rows written terminal since
    the position and the owed candidates; without a position, every loose folder).

    The packing lane does not ask it: its one pass reads its candidates itself, page by page
    (``maintenance._packing_pass``). Contended stores raise; index reconstruction belongs to the pass
    (``pack_sweep``), not this reader. Never called in the server.
    """
    if stop():
        return False
    if archive_pending(root) is not False or packs.index_owed(root) or publication_pending(root):
        return not stop()  # a listing refused now is no proof of no segments
    with store.acquisition_budget(0):
        changed = next(_changed_stamps(root, stop=stop, since=since, owed=owed), None)
    return changed is not None and not stop()


def changed_tasks(root: pathlib.Path, **census) -> List[str]:
    return sorted(changed_stamps(root, **census))


def archive_pending(root: pathlib.Path) -> Optional[bool]:
    """Whether usage segments wait for their archive; ``None``: the folder refuses its listing now or is a file,
    never "none" (the pass that meets it is a fault and stays pending; only a retry look starts one for it)."""
    try:
        return bool(publication.listed(pathlib.Path(root) / packs.USAGE_ARCHIVE_REL, "segment_ep", ".jsonl", (FileNotFoundError,)))
    except OSError:
        return None


def publication_pending(root: pathlib.Path) -> bool:
    return publication.pending(packs.packs_dir(root))


def sidecar_retry(root: pathlib.Path) -> Optional[Dict[str, Any]]:
    """The witness (``index_retry.recorded_witness``) of the sidecars ROOT's usable index was built without: each as
    it was statted before the last read that failed; ``None``: none, or the index is owed its rebuild, a debt of its
    own (``packs.index_owed``). A usable index that cannot say now (held past the wait, a refused read) is a fault
    witness, never none: the retry look asks again (``index_retry.sidecars_read``, ``_child_held``)."""
    from ouroboros import evidence_index_retry as index_retry

    try:
        with packs.open_index(root) as conn:
            recorded = dict(conn.execute(index_retry.FAULT_SQL).fetchall())
    except (OSError, sqlite3.Error, store.StoreError) as exc:
        return None if packs.index_owed(root) else {"kind": "fault", "class": type(exc).__name__}
    return index_retry.recorded_witness(packs.packs_dir(root), recorded)


def _finish_publication(root: pathlib.Path, *, held: Optional[Dict[str, Any]] = None) -> None:
    """With ``packs_sweep.lock`` held by the caller, finish each sealed pair by its own receipt; no inventory, no
    decompression. A pair this look cannot finish (a rename another program refuses, a debt it could not confirm)
    keeps its receipt and is that pair's recorded fault, never the pass's; contention on the index lock, which every
    pair shares, defers the pass (``StoreBusy``), and any other failure is raised. ``held``: the receipts an earlier
    pass left (``publication.snapshot``, the job row's ``publication_faults``); one still exactly so is not tried
    again before the retry look, while a new or changed one is. A ``storage_pack`` row the disk refuses is raised once
    every pair had its turn, never another pair's precondition; a pair whose receipt is gone when its step raised
    (cleared after its names, sync and rows or confirmed debt; or held aside) ended, and what failed after that (its
    row, the receipt's sync) is raised the same way: a receipt back after a crash is finished again."""
    directory = packs.packs_dir(root)
    now, refused = (publication.snapshot(directory) if held else {}), None
    for marker in publication.receipts(directory):
        if held and marker.name in held and held[marker.name] == now.get(marker.name):
            continue
        try:
            _finish_pair(root, directory, marker)
        except (OSError, sqlite3.Error) as exc:
            if not _receipt_waits(marker):
                refused = refused or exc
                continue
            log.warning("Evidence pack publication %s could not be finished now", marker.name, exc_info=True)
            try:
                packs.record_storage_pack(root, phase="publication_fault", task_id="", receipt=marker.name,
                                          exception_class=type(exc).__name__)
            except OSError as failed:
                refused = refused or failed
    if refused is not None:
        raise refused


def _receipt_waits(marker: pathlib.Path) -> bool:
    """Whether a pair's receipt is still there; one that cannot be looked at now counts as there."""
    try:
        return publication.has_receipt(marker)
    except OSError:
        return True


def _finish_pair(root: pathlib.Path, directory: pathlib.Path, marker: pathlib.Path) -> None:
    from ouroboros.task_results import validate_task_id

    try:
        receipt = publication.Receipt.read(marker)
        if receipt is None:
            return
        if validate_task_id(receipt.task) != receipt.task:
            raise ValueError("noncanonical publication owner")
        pack_path = directory / packs.pack_name(receipt.task, receipt.generation)
        map_path = directory / packs.sidecar_name(receipt.task, receipt.generation)
        if marker.name != pack_path.name:
            raise ValueError("publication receipt names another pair")
        _, staged_map = receipt.sources(pack_path, map_path)
        sidecar = packs.read_sidecar(map_path, raw=staged_map.read_bytes())
        if (sidecar["task_id"], sidecar["generation"], sidecar["packed_total"]) != (
                receipt.task, receipt.generation, receipt.pack_size):
            raise ValueError("publication map does not describe the sealed pack")
        fsync_folder(marker.parent)  # a previous seal may have installed the receipt before its sync failed
        with packs._index_rebuild_lock(root):  # the same physical lock retry witness as index repair
            for source, target in zip(receipt.sources(pack_path, map_path), (pack_path, map_path), strict=True):
                if source != target:
                    replace_atomic(source, target)
            fsync_folder(directory)  # retry even when both final names were already present
    except (ValueError, packs.SidecarCorrupt) as exc:
        held = publication.hold(directory, marker)
        packs.record_storage_pack(root, phase="publication_held", task_id="", receipt=held, reason=str(exc))
        return
    # The pair's rows, or a confirmed rebuild debt whose rebuild reads this map (``index_upsert``): only then is the
    # receipt cleared. Contention or an unconfirmed debt keeps it for the next look.
    packs.index_upsert(root, pack_path, sidecar)
    publication.clear(directory, marker)
    packs.record_storage_pack(root, phase="publication_recovered", task_id=receipt.task, generation=receipt.generation)


def terminal_revision(root: pathlib.Path) -> int:
    """The dispatcher's fact for the packing rule: how many times a terminal row was written, the
    counter the store keeps where it writes rows (``store.TERMINAL_WRITES``): one meta read, whatever
    the history holds. A task closing, or a closed task written again (late evidence rides a row
    write), moves it; a live task's writes do not, so the child is never spawned for them."""
    with store.open_store(root, write=False) as txn:
        return int(txn.meta(store.TERMINAL_WRITES) or 0)


def _timestamp(value) -> float:
    try:
        return datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _newest_pack_time(root: pathlib.Path) -> float:
    """Read the expensive index-wide ordering anchor once per sweep."""
    try:
        with packs.open_index(root) as conn:
            value = conn.execute("SELECT max(verified_at) FROM packs").fetchone()[0]
    except (store.StoreError, sqlite3.Error, OSError):
        return 0.0
    return _timestamp(value)


def ordered_candidates(root: pathlib.Path, packable: List[str], *, rows: Optional[dict] = None,
                       measure: bool = True, newest_pack: Optional[float] = None) -> List[Tuple[str, int]]:
    """Packable tasks with their loose raw size: the ones whose result changed after the packer's newest
    verified pack (the index's ``packs.verified_at``: no sidecar is read) first, newest result first, then
    the backfill by descending raw size. An index that cannot say leaves every candidate in the backfill."""
    from ouroboros.task_store import signature

    if not packable:  # nothing to order: the index is not opened
        return []
    if newest_pack is None:  # a standalone caller reads the fact itself; a sweep reads it once and passes it
        newest_pack = _newest_pack_time(root)
    recent, backfill = [], []
    for task in packable:
        try:
            raw = sum(int(m["size"]) for m in packs.loose_members(root, task)) if measure else 0
        except OSError:
            raw = 0  # where a shared blob lies is unknown now: the task's own pack_task meets it and stays owed
        row = rows.get(task) if rows is not None else None
        revision = row[1:] if row is not None else signature(root, task)
        touched = _timestamp(revision[1]) if revision else 0
        (recent if newest_pack and touched > newest_pack else backfill).append((task, raw, touched))
    recent.sort(key=lambda item: (-item[2], item[0]))
    backfill.sort(key=lambda item: (-item[1], item[0]))
    return [(task, raw) for task, raw, _ in recent + backfill]


def keep_rows(root: pathlib.Path, *, txn=None) -> Dict[str, tuple]:
    """The rows whose loose blobs a pass keeps (``PackSweep.collect_keep``): the tasks not settled
    (``task_status.NONTERMINAL_STATUSES``) and tasks under open reviews or councils, from the status,
    review and plan indexes in one short read, whatever the census covers."""
    from ouroboros.task_status import NONTERMINAL_STATUSES

    live = sorted(NONTERMINAL_STATUSES)
    # Each term on its own index, joined as a union: under the statistics the maintenance child's ANALYZE writes,
    # SQLite plans the plain disjunction as a scan of every task (tests/test_store_capture_readers.py).
    manager = store.open_store(root, write=False) if txn is None else contextlib.nullcontext(txn)
    with manager as txn:
        rows = {record["task_id"]: tuple(record[name] for name in _ROW_COLUMNS) for record in txn.conn.execute(
            f"SELECT task_id, {', '.join(_ROW_COLUMNS)} FROM tasks WHERE task_id IN (SELECT task_id FROM tasks "
            f"WHERE unlikely(status IN ({','.join('?' * len(live))})) UNION SELECT task_id FROM tasks "
            "WHERE unlikely(review_collection_pending=1) UNION SELECT task_id FROM tasks INDEXED BY tasks_review_collection "
            "WHERE review_collection_pending IS NULL UNION SELECT task_id FROM tasks "
            "WHERE unlikely(plan_collection_pending=1) UNION SELECT task_id FROM tasks INDEXED BY tasks_plan_collection "
            "WHERE plan_collection_pending IS NULL)", live)}
    return rows


def _legacy_keep_rows(txn) -> tuple[dict, bool]:
    """An indexed superset independent of this pass's addressed pages; NULL owes bounded derivation."""
    from ouroboros.store_hot_facts import legacy_plan_reader_backfill

    pending, damaged = legacy_plan_reader_backfill(txn)
    if pending:
        return {}, True  # no body walk; hold only shared unlinks while the ordinary derivation runs
    rows = {record[0]: tuple(record[1:]) for record in txn.conn.execute(
        f"SELECT task_id, {', '.join(_ROW_COLUMNS)} FROM tasks INDEXED BY tasks_legacy_plan_readers "
        "WHERE legacy_plan_reader=1 AND review_collection_pending=0 AND plan_collection_pending=0")}
    for task in damaged:
        row = txn.row(task, *_ROW_COLUMNS)
        if row is not None and _packable(row):
            rows[task] = (*row[:4], _LEGACY_WAVE)  # exact damaged input: keep its named paths, not all history
    return rows, False


class PackSweep:
    """The keep-set of one pass: blobs the manifests of tasks whose row is live or under an open review/council
    (``keep_rows``) reference, read once, outside the deletion locks and before the pass's first unlink
    (``take_keep``: the first pack is written without it). A blob such a task shares with a packed one stays loose
    until the sharer's own pass. The census is never refreshed: a blob a manifest names after it may leave with a
    task this pass packs and is then read from that task's verified pack, as a terminal task resumed after the
    census reads its packed blobs from the pack. Store-less folders are neither packed nor kept. A sharer whose
    manifests cannot be read now has references no one knows (``unknown``): every loose blob stays for that pass,
    while packs are still published and checkpoint handles, which no other task names, still leave. While the
    legacy keep-rows are still being backfilled the pass is ``unknown`` too; ``refresh_legacy_backfill``, asked
    before each portion's candidates, adds their rows once the backfill completes and only ever grows the keep-set."""
    def __init__(self, root: pathlib.Path) -> None:
        self.root = root
        self.keep: set = set()
        self.unknown = False
        self._manifest_unknown = False
        self.legacy_backfill = False
        self.legacy_rows: dict = {}
        self.legacy_holds: dict = {}
        self.sharers: set = set()
        self.rows: Optional[Dict[str, Optional[tuple]]] = None  # whose references the keep-set holds; None: not taken
        self.taking = False
        self.portion: Dict[str, Optional[tuple]] = {}  # the rows this portion's candidates were chosen by
        self.newest_pack: Optional[float] = None  # the index's ordering fact, read once per sweep (None: not yet)

    def take_keep(self) -> None:
        if self.rows is not None:
            return
        self.taking = True  # a failure here is the pass's, never the candidate's that asked (``_pack_portion``)
        self._manifest_unknown = False
        with store.open_store(self.root, write=False) as txn:
            rows = keep_rows(self.root, txn=txn)
            self.legacy_rows, self.legacy_backfill = _legacy_keep_rows(txn)
        self.unknown = self.legacy_backfill
        self.collect_keep({**rows, **self.legacy_rows})
        self.taking = False

    def refresh_legacy_backfill(self) -> None:
        """Additively fold legacy keep-rows once backfill completes while keeping prior holds."""
        if self.rows is None or not self.legacy_backfill:
            return
        with store.open_store(self.root, write=False) as txn:
            legacy_rows, backfill = _legacy_keep_rows(txn)
        if backfill:
            return
        self.legacy_backfill = False
        self.legacy_rows = legacy_rows
        if extra := {t: r for t, r in legacy_rows.items() if t not in self.rows}:
            self.collect_keep(extra)
        self.unknown = self._manifest_unknown

    def collect_keep(self, new_rows: Dict[str, Optional[tuple]]) -> None:
        keep, rows = set(self.keep), dict(self.rows or {})
        for task, row in new_rows.items():
            if row is None or (_packable(row) and task not in self.legacy_rows):
                continue
            try:
                refs: Optional[list] = packs.manifest_blob_refs(self.root, task)
            except OSError as exc:  # a held or refused manifest: its blobs are unknown, not absent
                refs = None
                packs.record_storage_pack(self.root, phase="fault", task_id=task, exception_class=type(exc).__name__)
                log.warning("The manifests of %s could not be read; every loose blob stays this pass", task,
                            exc_info=True)
            if refs == []:
                continue  # only a task with actual shared references needs a body proof here
            if task in self.legacy_rows and _packable(row):
                folders = _folders(self.root, task)
                body = _row_body(self.root, task, row)
                waiting = None if body is None else _legacy_wave_readers(self.root, task, body)
                if body is not None and waiting is None:
                    continue
                self.legacy_holds[task] = _hold_snapshot(folders, *(waiting or ([], True)))
                rows[task] = (*row[:4], _LEGACY_WAVE)
            else:
                rows[task] = _project_plan_readers(self.root, {task: row}, self.portion)[task]
            if not _packable(rows[task]):
                self.sharers.add(task)
                if refs is None:
                    self._manifest_unknown = True
                keep.update(sha for _, sha, _ in refs or ())
        self.keep, self.rows = keep, rows
        self.unknown = self._manifest_unknown or self.legacy_backfill

    def holds(self, task: str) -> bool:
        """Whether the keep-set holds TASK's own references: its blobs wait for the next pass's."""
        return task in self.sharers


def finish_publication(root: pathlib.Path, *, sweep: Optional[PackSweep] = None,
                       held: Optional[Dict[str, Any]] = None) -> None:
    """Complete the named pair even while a space witness holds the independent cache rebuild. Under a
    claimed sweep (``sweep``) the acquisition is the caller's; alone it takes the lock itself (``held``: as in
    ``_finish_publication``)."""
    if sweep is not None:
        _finish_publication(root, held=held)
        return
    with store.name_lock(root, "packs_sweep.lock", timeout_sec=packs.INDEX_WAIT_SEC):
        _finish_publication(root, held=held)


CHILD_INDEX = "evidence_child_index"  # obligations set of the parent: retained child drives whose index it owes
ENROLLMENTS = pathlib.Path("state") / "evidence_enrollments"  # a read's enrollment the held store refused, by address
CLAIM = "claim"  # a CHILD_INDEX record's key while one repair looks at its child (``repair_children``)
TAKEN = "taken-"  # a drain's own copy, ``taken-<token>-<hash>.json``: a name no read writes and no other drain reuses
UNSETTLED = {"kind": "fault", "class": "unsettled"}  # a pass's sidecar witness from its claim until it reads its own


def _enrollments(root: pathlib.Path) -> Optional[List[pathlib.Path]]:
    """The enrollments a read left for the lane (``enroll_observed_child``), those a drain took (``TAKEN``) among
    them; a missing folder has no files, ``None`` means the listing could not establish what remains."""
    try:
        return [path for path in sorted((pathlib.Path(root) / ENROLLMENTS).iterdir()) if path.suffix == ".json"]
    except FileNotFoundError:
        return []
    except OSError:
        return None


def child_index_pending(root: pathlib.Path) -> bool:
    """Recorded debt, a waiting enrollment or an unreadable listing leaves the child phase unconfirmed."""
    enrollments = _enrollments(root)
    if enrollments is None or enrollments:
        return True
    try:
        with store.open_store(root, write=False) as txn:
            return txn.conn.execute("SELECT 1 FROM obligations WHERE set_name=? LIMIT 1", (CHILD_INDEX,)).fetchone() is not None
    except (store.StoreError, sqlite3.Error):
        return True  # no proof the child phase finished


def owe_child_index(root: pathlib.Path, drive: pathlib.Path) -> None:
    """Boot's addressed record (``store_journal.prepare_children``) of a retained child drive whose index is owed
    (``packs.index_owed``). A child has no packing lane, so the parent's rebuilds it at this address, never by a walk
    of the descendants. The debt itself is the child's own mark or missing file: a record lost to a refused write
    is made again by the next boot that sees it. An existing record keeps the cause it already waits for."""
    # The walk names drives under the physical root, whatever spelling of it the caller holds.
    address = pathlib.Path(drive).relative_to(pathlib.Path(root).resolve()).as_posix()
    with store.open_store(root, write=True) as txn:
        row = txn.get_row(CHILD_INDEX, address)
        if row is None or CLAIM in row:  # a claimed record outlives the repair that claimed it (``_enroll``)
            txn.put_row(CHILD_INDEX, address, {key: value for key, value in (row or {}).items() if key != CLAIM})


def _child_drive(root: pathlib.Path, address: str,
                 custody: Optional[contextlib.ExitStack] = None) -> Optional[pathlib.Path]:
    """A recorded address, accepted only as a chain of own child layouts, each opened as a real directory of its
    parent (``task_custody.own_child_drives``: confined, no link) before the next is asked. ``None``: the address
    names no such layout, or the layout is proven absent. A layout that cannot be opened now raises ``OSError``:
    unknown, never absent. Nothing is read at an address before this accepts it. With ``custody`` each link is
    opened under its owner's custody lock (``task_custody_lock``, taken without waiting into that stack; a held one
    raises ``CustodyBusy``), the lock that settlement moves the link under. A link's lock lives in the drive one
    link further out (``canonical_owner_root``), which the lock already held keeps in place: no lock is taken in a
    drive this walk has not accepted, so a retired link is proven absent and nothing is created where it was."""
    from ouroboros.task_custody import CustodyBusy, child_layout_owner, own_child_drives, task_custody_lock

    parts, drive = pathlib.PurePosixPath(address).parts, root
    if not parts or pathlib.PurePosixPath(address).is_absolute():
        return None
    while parts:
        size = next((size for size in (2, 4) if len(parts) >= size and child_layout_owner(parts[:size])), 0)
        if not size:
            return None
        try:
            owner = child_layout_owner(parts[:size])
            if custody is not None and not custody.enter_context(task_custody_lock(drive, owner, timeout_sec=0)):
                raise CustodyBusy(f"a settlement holds the custody of {owner}")
            layouts = own_child_drives(drive, owner, strict=True)
        except ValueError:  # no task id owns this spelling
            return None
        found = next((path for path in layouts if path.parts[-size:] == parts[:size]), None)
        if found is None:
            return None
        drive, parts = found, parts[size:]
    return drive


def _child_packs(root: pathlib.Path, address: str) -> Optional[pathlib.Path]:
    """The accepted child drive that has a packs folder of its own, else ``None`` (nothing is owed there);
    ``OSError``: cannot be looked at now."""
    from ouroboros.confined_files import real_directory

    drive = _child_drive(root, address)
    return drive if drive is not None and real_directory(packs.packs_dir(drive)) else None


def enroll_observed_child(drive: pathlib.Path, *, canonical: Optional[pathlib.Path] = None,
                          recorded: Optional[Dict[str, Any]] = None) -> None:
    """An actual index debt a read observed on an admitted root. Never derive the writable parent from the reader's
    path. A retained child's owed index (``packs.index_owed``) is recorded owed; an index a read by sha found missing
    the sidecars its meta rows record unread (``recorded``) gets their witness (``index_retry.recorded_witness``), in
    the child's record or, on the main root itself, as the packing job's ``sidecar_retry``, so the retry look reads
    those names again (``_enroll``). Never waits: a parent store held now leaves the address and witness in one file
    under the parent's ``state/`` (``ENROLLMENTS``), which makes the lane due and which it records
    (``drain_enrollments``), so a quiet install needs no later read; a later lookup can retry any other refusal."""
    from ouroboros import evidence_index_retry as index_retry
    from ouroboros.confined_files import physical_path, root_spellings
    from ouroboros.install_identity import canonical_root

    try:
        spellings = root_spellings(canonical if canonical is not None else canonical_root())
        parent, child = spellings[0], physical_path(spellings, drive.absolute())
        if parent != child and not child.is_relative_to(parent):
            return
        witness = None if recorded is None else index_retry.recorded_witness(packs.packs_dir(child), recorded)
        address = "" if parent == child else child.relative_to(parent).as_posix()
        if not address and witness is None:
            return  # the main root's own debt is its mark (``packs.index_owed``)
        if address and (_child_packs(parent, address) != child or not (packs.index_owed(child) or witness)):
            return
        try:
            with store.acquisition_budget(0):
                _enroll(parent, address, witness)
        except store.StoreBusy:
            entry = {"address": address, "retry": witness}  # named by its exact words: a different one never shares
            (parent / ENROLLMENTS).mkdir(exist_ok=True)  # a name a drain removes, the same one rewrites it idempotently
            name = hashlib.sha256(json.dumps(entry, sort_keys=True).encode()).hexdigest()[:24] + ".json"
            atomic_write_json(parent / ENROLLMENTS / name, entry, fsync=True)
    except (OSError, ValueError, sqlite3.Error, store.StoreError):
        log.debug("Could not enroll observed child index debt", exc_info=True)


def _joined(now: Any, seen: Any) -> Any:
    """A recorded witness NOW with the sidecar names only SEEN has (its own stamps stay: a changed one is due); a debt
    waiting for any other cause is NOW as it is, its repair reads the index's own names again (``sidecar_retry``)."""
    if not all(isinstance(each, dict) and each.get("kind") == "sidecar" for each in (now, seen)):
        return now
    return {**now, "names": {**seen["names"], **now["names"]}}


def _enroll(parent: pathlib.Path, address: str, witness: Optional[Dict[str, Any]]) -> None:
    """Record one observed debt in the parent's store: the main root's (``address`` empty) as the packing job's
    ``sidecar_retry``, a child's as its ``CHILD_INDEX`` record (``{}`` while its index is owed, else the witness). One
    already recorded keeps its cause and gains the names it lacks (``_joined``); one a repair has claimed (``CLAIM``)
    loses that claim, so the repair's outcome, which may predate this observation, never retires or replaces it.
    ``store.StoreBusy``: the store is held."""
    from ouroboros import maintenance_jobs

    job = "evidence_packing"
    if not address:
        now = (maintenance_jobs.job(parent, job) or {}).get("sidecar_retry")
        if not now or _joined(now, witness) != now:
            with store.open_store(parent, write=True) as txn:  # joined to the row as it is at this write
                now = maintenance_jobs.record_in(txn, job).get("sidecar_retry")
                maintenance_jobs.record_in(txn, job, sidecar_retry=_joined(now, witness) if now else witness)
        return
    with store.open_store(parent, write=False) as txn:
        row = txn.get_row(CHILD_INDEX, address)
    if row is not None and CLAIM not in row and _joined(row.get("retry"), witness) == row.get("retry"):
        return
    owed = packs.index_owed(parent / address)
    with store.open_store(parent, write=True) as txn:
        row = txn.get_row(CHILD_INDEX, address)
        if row is None:
            txn.put_row(CHILD_INDEX, address, {} if owed else {"retry": witness})
        elif row.get("retry") or CLAIM in row:
            row = {key: value for key, value in row.items() if key != CLAIM}
            txn.put_row(CHILD_INDEX, address, {**row, "retry": _joined(row["retry"], witness)} if row.get("retry") else row)


def drain_enrollments(root: pathlib.Path) -> None:
    """The lane's half of a read's enrollment the held store refused: each file is first taken (renamed to a name of
    this drain's own, ``TAKEN``, which no read writes and no other drain reuses), so the same words a read leaves
    again meanwhile make a new file that stays for the next look, and another drain overlapping this one takes that
    file under its own name; then it is recorded as that read would have (``_enroll``), a child's only at an address
    still accepted as its own layout with packs (``_child_packs``), and this drain's copy removed once recorded or
    proven to name nothing; one the store still refuses, or that cannot be read now, stays (taken: the next drain
    reads it in place). Equal words before a drain takes them share one file, by their name."""
    root = pathlib.Path(root)
    for listed in _enrollments(root) or ():  # a refused listing leaves its files and does not hold the recorded debts
        taken = listed.name.startswith(TAKEN)
        path = listed if taken else listed.with_name(f"{TAKEN}{os.urandom(8).hex()}-{listed.name}")
        try:
            if not taken:
                os.replace(listed, path)  # a fresh name: never another drain's copy
            entry = json.loads(path.read_text(encoding="utf-8"))
            address, witness = str(entry["address"]), entry.get("retry")
            if not address or _child_packs(root, address) is not None:
                _enroll(root, address, witness if isinstance(witness, dict) else None)
        except (store.StoreError, sqlite3.Error, OSError):
            continue
        except (ValueError, KeyError, TypeError, AttributeError):
            pass  # no address: nothing to record
        with contextlib.suppress(OSError):
            path.unlink()


def _child_held(drive: pathlib.Path, facts: Dict[str, Any], *, retry_fault: bool) -> bool:
    """Whether an accepted child's record waits for its cause to change: a retry witness of its own index (space,
    lock), its packer's sweep lock still held, a transient fault between reconcile looks, or a sidecar its index was
    built without, unchanged by stats and, at a retry look or the repair (``retry_fault``), still unreadable."""
    from ouroboros import evidence_index_retry as index_retry

    retry = facts.get("retry")
    if not isinstance(retry, dict):
        return False
    if retry.get("lock") == "sweep":
        return index_retry.blocked(retry, directory=packs.packs_dir(drive), lock=drive / "state" / "packs_sweep.lock",
                                   stale_sec=packs._INDEX_LOCK_STALE_SEC)
    if retry.get("kind") == "fault":
        return not retry_fault
    if retry.get("kind") == "sidecar":  # an index owed again since (a read's mark, boot's tier repair) is never held
        directory = packs.packs_dir(drive)  # a stat look; the retry look and the repair read the names themselves
        return not (packs.index_owed(drive) or index_retry.sidecars_changed(directory, retry)
                    or retry_fault and index_retry.sidecars_read(directory, retry, packs.read_sidecar))
    return packs.index_retry_blocked(drive, retry)


def child_index_due(root: pathlib.Path, *, retry_fault: bool = False) -> bool:
    """One read of the parent's records, then stats at each accepted address: a retained child's owed index whose
    cause no longer holds it, or a record whose address is proven to owe nothing (retired by the pass). An address
    that cannot be looked at now starts nothing; its record stays and the next look asks again."""
    from ouroboros import obligations

    root = pathlib.Path(root)
    enrollments = _enrollments(root)
    if enrollments or (enrollments is None and retry_fault):
        return True  # the lane records visible files; a refusal alone starts a pass only on a retry look
    try:
        records = obligations.members(root, CHILD_INDEX)
    except store.StoreError:
        return False  # the store answers later; the records stay

    def due(address: str, facts: Dict[str, Any]) -> bool:
        try:
            drive = _child_packs(root, address)
            return drive is None or not _child_held(drive, facts, retry_fault=retry_fault)
        except OSError:
            return False

    return any(due(address, facts) for address, facts in records.items())


def repair_children(root: pathlib.Path, stop: Optional[Callable[[], bool]] = None) -> int:
    """Rebuild each recorded child's owed index (``packs.ensure_index``: nothing when usable again) under that
    child's own ``packs_sweep.lock``; the lane runs it after releasing the parent's, so a child's rebuild never
    holds the parent's lane, and a child's packer holding its own lock keeps the record with that lock's witness.
    A record is retired only when its child owes nothing or its address is proven to name no own child layout; a
    blocked rebuild keeps its physical witness, an index built without an unreadable sidecar that file's
    (``sidecar_retry``); other faults, a held custody among them, retry at reconcile or the next due pass.
    The repair claims the record before it looks (``CLAIM``, a token of its own) and writes its outcome only while
    that claim stands: an observation recorded since (``_enroll``, boot's ``owe_child_index``) drops the claim, so the
    record stays as that observation left it, due to the next look. An address that cannot be looked at now, or a
    record the store does not let this repair claim now, stays as it is; an address found absent is claimed too and
    looked at again under that claim before its record retires. Short store writes."""
    from ouroboros import obligations

    root, rebuilt = pathlib.Path(root), 0
    drain_enrollments(root)  # a read's records first, so a child it names is repaired in this same look
    try:
        records = obligations.members(root, CHILD_INDEX)
    except store.StoreError:
        return 0
    for address, facts in records.items():
        if stop is not None and stop():
            break
        retry: Any = None
        claim: Optional[str] = None
        try:
            drive = _child_packs(root, address)
            if drive is not None and _child_held(drive, facts, retry_fault=True):
                continue
            claim = _claim(root, address)
            if claim is None:
                continue
            if drive is None:  # absence is looked at again under the claim, before the record retires
                drive = _child_packs(root, address)
            if drive is None:
                packs.record_storage_pack(root, phase="child_absent", task_id="", child=address)
            else:
                built, retry = _repair_child(root, address, drive)
                rebuilt += built
        except OSError:  # unknown, never absence: the record stays as it is
            log.warning("The retained child %s could not be looked at; its index record stays", address, exc_info=True)
            continue
        with contextlib.suppress(store.StoreError):  # a refused write leaves the record as it was, for a later look
            with store.open_store(root, write=True) as txn:
                if (txn.get_row(CHILD_INDEX, address) or {}).get(CLAIM) != claim:
                    continue  # observed again since the claim: that record stays, due to the next look
                if retry is None:
                    txn.delete_row(CHILD_INDEX, address)
                else:
                    txn.put_row(CHILD_INDEX, address, {"retry": retry})
    return rebuilt


def _claim(root: pathlib.Path, address: str) -> Optional[str]:
    """Mark ADDRESS's record as this repair's own (``CLAIM``) before the repair looks at the child; ``None``: the
    record is gone or the store refuses the write now (the record stays for a later look)."""
    claim = os.urandom(8).hex()
    with contextlib.suppress(store.StoreError), store.open_store(root, write=True) as txn:
        row = txn.get_row(CHILD_INDEX, address)
        if row is not None:
            txn.put_row(CHILD_INDEX, address, {**row, CLAIM: claim})
            return claim
    return None


_CUSTODY_BUSY = {"kind": "fault", "class": "CustodyBusy"}  # a settlement holds a link: the next reconcile asks again


def _repair_child(root: pathlib.Path, address: str, drive: pathlib.Path) -> Tuple[bool, Optional[Dict[str, Any]]]:
    """One accepted child: ``(whether its index was rebuilt, what its record waits for)``; ``None``: owes nothing.
    Settlement moves a drive to the trash only under its owner's custody lock (``task_custody``), so the rebuild
    accepts the address again link by link, each under its custody taken without waiting (``_child_drive``), before
    its first write: a drive retired in between is proven absent and nothing (``state/``, a lock, an index) is
    created where it was, nor in what was moved."""
    from ouroboros import evidence_index_retry as index_retry
    from ouroboros.confined_files import real_directory
    from ouroboros.task_custody import CustodyBusy

    try:
        with contextlib.ExitStack() as custody:
            if _child_drive(root, address, custody) != drive or not real_directory(packs.packs_dir(drive)):
                packs.record_storage_pack(root, phase="child_absent", task_id="", child=address)
                return False, None
            with store.name_lock(drive, "packs_sweep.lock", timeout_sec=0):
                built = packs.ensure_index(drive) is not None
                missing = sidecar_retry(drive)  # read before the custody is released
    except packs.IndexRebuildBlocked as exc:
        return False, exc.retry
    except CustodyBusy:
        return False, dict(_CUSTODY_BUSY)
    except store.StoreBusy:
        state = index_retry.lock_state(drive / "state" / "packs_sweep.lock", packs._INDEX_LOCK_STALE_SEC)
        return False, {"kind": "lock", "lock": "sweep", "identity": state} if state else {}
    except (OSError, sqlite3.Error, store.StoreError) as exc:
        packs.record_storage_pack(root, phase="fault", task_id="", child=address, exception_class=type(exc).__name__)
        return False, {"kind": "fault", "class": type(exc).__name__}
    # Owed again since: the record stays due; built without an unreadable sidecar: it waits for that file to change.
    return built, {} if packs.index_owed(drive) else missing


@contextlib.contextmanager
def claim_sweep(root: pathlib.Path) -> Iterator[PackSweep]:
    """The packing lane's one acquisition, taken before its owner is published: the maintenance job
    writes its runner row only once this is held, so a contender waits for the lock instead of
    overwriting the active owner's facts. Preparing the claimed sweep (``prepare_sweep``) is the
    pass's own first work, never a claim's side effect: the space and lock checks decide first
    whether a pass runs at all."""
    with store.name_lock(root, "packs_sweep.lock", timeout_sec=packs.INDEX_WAIT_SEC):
        yield PackSweep(root)


def prepare_sweep(root: pathlib.Path, sweep: PackSweep, *, held: Optional[Dict[str, Any]] = None) -> PackSweep:
    """A claimed sweep becomes a pass: finish a named publication (``held``: as in ``_finish_publication``), build the
    index every sidecar a pass publishes waits behind, drop the journal of a pass by an earlier body. Under the claim."""
    _finish_publication(root, held=held)
    packs.ensure_index(root)
    with contextlib.suppress(OSError):
        (packs.packs_dir(root) / ".publications").unlink()  # the journal of a pass by an earlier body
    return sweep


@contextlib.contextmanager
def pack_sweep(root: pathlib.Path) -> Iterator[PackSweep]:
    """Serialize packer passes: first the index's one builder (``packs.ensure_index``: every sidecar a
    pass publishes waits behind it). A manifest's publication takes no lock the pass holds: the keep-set
    is the pass's census alone."""
    with claim_sweep(root) as sweep:
        prepare_sweep(root, sweep)
        yield sweep


def _portions(root: pathlib.Path, since: Optional[int], owed, walk: Optional[Dict[str, int]],
              stop: Callable[[], bool], *, through: Optional[int] = None
              ) -> Iterator[Tuple[set, Dict[str, Optional[tuple]], Optional[int]]]:
    """What a pass looks at, in order: ``(loose tasks, their rows, the place to save once they are done)``. First
    the addressed ones; without a position (SINCE) then every task row, page by page, down from where WALK got,
    a page's rows older than every probe of its folders; and last the folders no row knows."""
    known: set = set()
    frontier = walk["terminal"] if since is None and walk else since
    for names in _addressed_pages(root, frontier, owed, through=through, stop=stop):
        ids = _loose_of(root, names, stop)
        if stop():
            return
        if since is None:
            known.update(ids)
        if ids:
            yield ids, task_rows(root, ids, plan_readers=False), None
    before, more = walk["before"] if walk else None, since is None
    while more and not stop():
        page = census_page(root, before)
        rows = {task: row for _, task, row in page if task not in known}
        known.update(rows)
        loose = _loose_of(root, rows, stop)
        before, more = page[-1][0] if page else 0, len(page) == CENSUS_PAGE
        if not stop():
            yield loose, {task: rows[task] for task in loose}, before if more else None
    if since is not None or stop():
        return
    # The folders no page saw are checked against tasks in bounded batches outside the directory walk:
    # a whole txn.task_ids() under one read transaction holds a rollback-journal store against every other
    # writer for the whole history. A folder whose row came since is that row's, not storeless; the saved
    # page boundary and the storeless count are unchanged.
    names = sorted(_loose_task_ids(root, stop, known))
    for start in range(0, len(names), CENSUS_PAGE):
        if stop():
            return
        rows = task_rows(root, names[start:start + CENSUS_PAGE], plan_readers=False)
        storeless = {task for task, row in rows.items() if row is None}
        if storeless and not stop():
            yield storeless, dict.fromkeys(storeless), None


def _pack_portion(root: pathlib.Path, ids: set, rows: Dict[str, Optional[tuple]], report: Dict[str, Any], *,
                  sweep: PackSweep, owed, stop: Optional[Callable[[], bool]]) -> bool:
    """One portion of a pass, from its rows (the baseline: older than every fact read below) to its last candidate;
    ``False``: stopped before that."""
    looked: Dict[str, Any] = {}  # whose seats were read, each still held with its stats from before
    rows = sweep.portion = _project_plan_readers(root, rows, sweep.rows, looked)
    report["live"] += sum(1 for row in rows.values() if row is not None and not _terminal(row))
    report["reading"] += sum(1 for row in rows.values() if _terminal(row) and not _packable(row))
    report["storeless"] += sum(1 for row in rows.values() if row is None)
    # A live, reviewed or store-less folder is recorded at its census stamp, which moves with its status
    # and review fact; a packed task is recorded as its own unlinks left its directories (below), so a
    # later census over unchanged history finds nothing, and a row written terminal again brings the
    # task back whatever its stamp moved (``_addressed_pages``).
    revisions = changed_stamps(root, rows=rows, ids=ids, owed=owed, stop=stop)
    if stop is not None and stop():
        return False
    held, deferred = _hold_legacy_waves(root, rows, [task for task in revisions if _packable(rows.get(task))],
                                        revisions)
    report["reading"], report["deferred"] = report["reading"] + len(held), report["deferred"] + len(deferred)
    # A task looked at again waits only for what it was found waiting for now, by its folders and owed call files as
    # statted before its seats were read (``moved_holds``); one whose exact body was not at hand is not recorded as
    # looked at either, so the next look reads it again.
    looked.update(held)
    looked.update(deferred)
    report["held"] = {task: folders for task, folders in report["held"].items()
                      if task not in revisions and task not in looked}
    report["held"].update(sorted((task, folders) for task, folders in looked.items() if folders is not None))
    packable = {task for task in revisions if _packable(rows.get(task))}
    # A held row is recorded with its hold (``_LEGACY_WAVE``), a fact no census stamp of the plain row repeats, so a
    # later write that addresses it (a rewritten body that owes nothing) reads that body again.
    waiting = {task: _stamp(root, task, rows[task]) if task in held else stamp
               for task, stamp in revisions.items() if task not in packable and task not in deferred}
    _record_swept(root, waiting)
    report["swept"] += len(waiting)
    if packable and sweep.newest_pack is None:
        sweep.newest_pack = _newest_pack_time(root)
    if packable:
        sweep.refresh_legacy_backfill()
    candidates = ordered_candidates(root, packable, rows=rows, measure=stop is None, newest_pack=sweep.newest_pack)
    report["candidates"] += len(candidates)
    for task, raw in candidates:  # each reads its own sidecars by name (``published_generations``), never all
        if stop is not None and stop():
            return False  # caller must not advance the census
        try:
            outcome = packs.pack_task(root, task, revision=revisions[task], sweep=sweep)
        except Exception as exc:
            if sweep.taking:
                raise  # no keep-set, no unlink
            report["faults"] += 1
            report["unfinished"].append(task)
            packs.record_storage_pack(root, phase="fault", task_id=task, exception_class=type(exc).__name__)
            log.warning("Evidence pack of %s failed", task, exc_info=True)
            continue
        report["examined"] += 1
        for sharer, snapshot in sweep.legacy_holds.items():
            if sharer not in looked:
                report["held"].setdefault(sharer, snapshot)
        sweep.legacy_holds.clear()  # the census now owns these addressed wakeups
        report["packed"] += int(outcome.get("generation") is not None)
        report["raw"] += int(outcome.get("raw") or 0)
        report["compressed"] += int(outcome.get("packed") or 0)
        for key in ("unlinked", "kept", "busy", "verified_bytes", "missing", "deferred"):
            report[key] += int(outcome.get(key) or 0)
        # A blob kept for a live sharer does not re-queue this task: the sharer's own pass unlinks it
        # once it closes (its stamp moves then); busy files, deferred candidates, a task the keep-set itself
        # still counts as a sharer (its reader ended since) and blobs kept for a sharer whose references could not
        # be read (``PackSweep.unknown``: no sharer's pass will take them) retry. A finished candidate is recorded as
        # its unlinks left its directories, outside every lock, unless late evidence (a manifest it wrote after the
        # census moved its calls folder; a checkpoint is loose although every one this pass packed is unlinked: a
        # council's last reply is stored after the row that settles it) is not in this pass's pack: the task then
        # stays owed to the next pass. The checkpoints are listed after the stamp, so one stored later moves it.
        finished = (not any(outcome.get(key) for key in ("busy", "deferred")) and not sweep.holds(task)
                    and not (sweep.unknown and outcome.get("kept")))
        stamp = _stamp(root, task, rows.get(task)) if finished else ""
        try:
            finished = (finished and _calls_entry(root, task, stamp) == _calls_entry(root, task, revisions[task])
                        and not packs.loose_checkpoints(root, task))
        except OSError as exc:  # incomplete final listing is not proof the task has no loose checkpoint
            report["faults"] += 1
            packs.record_storage_pack(root, phase="fault", task_id=task, exception_class=type(exc).__name__)
            finished = False
        if finished:
            record_swept(root, task, stamp)
            report["swept"] += 1
        else:
            report["unfinished"].append(task)
    return True


def try_usage_archive(root: pathlib.Path, stop=None) -> tuple[int, bool | Exception]:
    """One independent usage phase. The caller publishes its diagnostics after other phases get their turn."""
    if stop is not None and stop():
        return 0, True
    try:
        report = packs.archive_usage_segments(root, stop=stop)
    except Exception as exc:
        return 0, exc
    return report["archived"], bool(report["pending"])


def run_pass(root: pathlib.Path, *, sweep=None, since: Optional[int] = None, owed=(),
             stop: Optional[Callable[[], bool]] = None, walk: Optional[Dict[str, int]] = None,
             saved: Optional[Callable[[int, Dict[str, Any]], None]] = None,
             through: Optional[int] = None, held: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Pack every terminal candidate of the census one task at a time, then the money archive and the
    unpacker. The census is the rows written terminal after the counter stood at ``since`` and the
    ``owed`` candidates (``_addressed_pages``); without a position (``None``: the first run, a
    repair, a recorded position that cannot be read) also every task row, from where an earlier pass got
    (``walk``: ``saved_walk``). Each portion (``_portions``) is packed before the next is looked for; after a
    whole page ``saved`` hears the place it ended at and the report so far. ``unfinished`` names the
    candidates this pass leaves owed (deferred, busy, faulted, or written a manifest after the census); ``held``
    the tasks waiting for a legacy reader or their exact body (``moved_holds``), those of HELD it did not look at
    again among them."""
    root = pathlib.Path(root)
    if sweep is None:
        with claim_sweep(root) as sweep:
            try:
                prepare_sweep(root, sweep)
            except Exception:
                try_usage_archive(root, stop)
                raise
            return run_pass(root, sweep=sweep, since=since, owed=owed, stop=stop, walk=walk, saved=saved,
                            through=through, held=held)
    report: Dict[str, Any] = {"status": "completed", **dict.fromkeys(COUNTERS, 0), "unfinished": [],
                              "held": dict(held or {})}
    owed = dict.fromkeys(owed)
    for ids, rows, place in _portions(root, since, owed, walk, stop or (lambda: False), through=through):
        if not _pack_portion(root, ids, rows, report, sweep=sweep, owed=owed, stop=stop):
            return {**report, "status": "interrupted"}
        if place is not None and saved is not None:
            saved(place, report)
    report["unfinished"].sort()
    if stop is not None and stop():
        return {**report, "status": "interrupted"}
    report["archived"], fault = try_usage_archive(root, stop)
    report["usage_pending"] = bool(fault)
    if isinstance(fault, Exception):
        report["faults"] += 1
        packs.record_storage_pack(root, phase="fault", task_id="", exception_class=type(fault).__name__)
    return report

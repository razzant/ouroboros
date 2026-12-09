"""Custody of a task's own execution drives and unread mail (TZ-1 A, V10).

ONE coordinator decides whether a child execution drive may be deleted:
``settle_child_drive``. The drive prune (off the loop thread) and admission
rollback call it; nothing else removes a task's drive. A drive goes only when,
for EVERY task occupying it (its owner and, say, a timeout retry that kept the
original drive), the caller's supervisor probe proves no live owner (unknown
retains), the DURABLE canonical row is settled with post-work closed, child
copy-back was adopted or is blocked by cancellation, no ref promotion is
pending, and every obligation the drive still holds is in canonical custody:

* every deliverable a canonical row, the child's result or the store's own
  registration records inside the child store (derived FIRST, then checked
  against the store: an absent store or file is a missing source, never
  permission), plus every unrecorded file the store lists;
* the raw QA its store keeps at ``source_handles/test-evidence``, at its exact
  relative paths (``history_retention.carry_raw_evidence``);
* the input closure of the mail addressed to the task (attachments and their
  manifest sources) and of its task contract;
* the child's verification receipts, unioned into the canonical stream;
* every exact unread mailbox line (``unread_mailbox``), held by the canonical row;
* every leftover service log, as its verified private copy in the canonical root (``tools.services``
  prepares the copies off-lock and rechecks their identities before the move, without unlinking sources).

Missing, unreadable or mismatched material RETAINS the drive; a later pass
converges after a restore. A recorded immutable capture is published only from
bytes that verify against it; a mutable file is compared and published by its
CURRENT bytes (agreeing recorded digests prove nothing about them; with its
source gone it is held only by a canonical row whose digest its canonical copy
verifies against and no child-side claim contradicts); a canonical file is never
replaced (a differing copy publishes beside it under a content-named collision);
unrecorded files are carried without inventing rows. Every placement is a
create-only link: a name that appeared after the identity check retains the pass. A pending owner release holds the drive; an exact release receipt prevents republishing those bytes under the original name or its collision alias.

Ownership interlock. Preparation (verification, staging into private unserved
staging) runs without locks and writes nothing served. The probe is re-asked
BEFORE the custody locks (it takes the supervisor's queue lock; a custody holder
never takes that lock). Phase A takes each occupant's custody lock - the lock
every publisher of the canonical store shares (copy-back, ref retry, host
artifact finalization, mailbox cleanup, this settlement) - re-reads the row
against its attempt basis and custody revision, unions receipts, derives the
input closure from the CURRENT mailbox and the durable unread rows (a held
projection is re-verified, an absent one carried), re-checks each destination's
identity, places staged files, and writes ONE same-status row projected from the
row-locked CURRENT, then re-reads it. The maintenance generation is re-asked
after the locks are taken, before receipts, inputs and files move and at the row
commit, and every write owner asks it right before each copy, placement or unlink
(``publication_fence``): a close observed there starts no further effect. Phase B
runs under the caller's ``guard`` - the supervisor's queue lock, which admission and
assignment hold - and, under fresh custody and mail locks, re-takes the occupant
census, re-asks the probe, re-checks every row, mailbox and a Continue's loan of the
drive (``review_state_custody.source_lending_hold``), and only then moves it. Nothing
under the queue lock copies or hashes, so Phase A is not atomic with queue admission:
an owner admitted after its probe can meet the settled attempt's create-only canonical
files, while the attempt basis refuses the row write and Phase B's probe keeps the
drive. Lock order: supervisor queue lock -> task custody lock -> task mail lock ->
task-result row lock -> jsonl append lock. Row projectors and effective reads never
take a lock.

Unread mail (V10): an accepted terminal transition captures the exact mailbox
lines no attempt acknowledged (read before the row lock, unioned under it), and
custody only grows (``merge_unread_mail``): exact bytes are the identity, never a
``msg_id``. Reads here are pure: ``store_artifact_view`` lists the task's own
stores without hashing, copying or registering anything, ranks identity claims
(immutable capture > measured record > registration > listing) apart from the
file's location, and refuses a conflicting identity instead of downgrading it.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import errno
import hashlib
import json
import logging
import os
import pathlib
import shutil
import sqlite3
import threading
import time
import uuid
from typing import Any, Callable, ContextManager, Dict, Iterator, List, Optional, Tuple

from ouroboros.task_results import load_task_result, validate_task_id, write_task_result
from ouroboros.utils import utc_now_iso
from ouroboros.owner_mailbox import _mailbox_path, _MAILBOX_DIR as _OWNER_MAILBOX_DIR
from ouroboros.question_answers import mail_store_key, mail_stores, settle_quiz_mailbox_receipts
from ouroboros.store import StoreBusy, StoreError, WalIndexRefused, close_connections_under

log = logging.getLogger(__name__)

HEADLESS_TASKS_DIR = pathlib.Path("state") / "headless_tasks"
TASK_DRIVES_DIR = pathlib.Path("task_drives")
_ARTIFACTS_DIR = pathlib.Path("task_results") / "artifacts"
_MAILBOX_DIR = pathlib.Path(_OWNER_MAILBOX_DIR)
_STAGING_DIR = pathlib.Path("state") / "custody_staging"
DRIVE_ARRIVALS = "drive_arrivals"  # meta: published drive arrivals (a count); set: the arrivals no lap has looked at yet
_TRASH_DIR = pathlib.Path("state") / "custody_trash"
# The addressed words a sender is owed; controls (hurry, finalize_now, ...) are not mail.
UNREAD_MAIL_KINDS = frozenset({"owner_text", "task_message", "quiz_answer", "quiz_closed", "card_input", "relay_entry"})
OWNER_MAIL_KINDS = frozenset({"owner_text", "quiz_answer", "quiz_closed", "card_input"})  # what the owner authored
# A store's own bookkeeping and non-deliverable subtrees (inputs, media, sources).
_STORE_BOOKKEEPING = frozenset({".artifact_manifest.json", ".artifact_manifest.json.lock",
                                ".scratch_manifest.json", "verification_receipts.jsonl"})
_STORE_INPUT_SUBTREES = frozenset({"attachments", "chat_media", "source_handles"})
_SETTLED = frozenset({"completed", "failed", "cancelled", "rejected_duplicate"})
_INPUT_FIELDS = ("task_contract", "attachment_manifest", "attachment_manifest_ref", "metadata")
# Under the supervisor's queue lock a contended per-task lock means a publisher or sender
# is mid-flight: the drive waits for the next pass instead of the loop waiting for a file.
_INTERLOCK_LOCK_TIMEOUT_SEC = 0.5

LiveProbe = Callable[[str], Optional[bool]]
Guard = Callable[[], ContextManager[bool]]


class _Retained(Exception):
    """A typed reason this drive stays: custody is not proven yet."""


class CustodyBusy(OSError):
    """A publisher could not take the task's custody lock; the cause does not decide the task's outcome."""


class PublicationClosed(OSError):
    """The maintenance generation closed: a fenced publication starts no further write or unlink."""


_PUBLICATION_FENCE: contextvars.ContextVar = contextvars.ContextVar("custody_publication_fence", default=None)


@contextlib.contextmanager
def publication_fence(closed: Optional[Callable[[], bool]]) -> Iterator[None]:
    """Scope a maintenance generation's ``closed()`` over one publication: each write owner
    under it (``artifacts.copy_artifact_file``, ``store_actor_source_bytes``, the observability
    CAS publication, the receipt union, a placement, a mailbox unlink) asks it right before its
    write or unlink, after any lock wait (``fence_publication``). A write already past its
    check finishes; a materialization that fails removes only files it created itself. Nothing
    else is rolled back: the next generation re-derives from what landed. None keeps the scope."""
    token = _PUBLICATION_FENCE.set(closed) if closed is not None else None
    try:
        yield
    finally:
        if token is not None:
            _PUBLICATION_FENCE.reset(token)


def fence_publication() -> None:
    """Raise ``PublicationClosed`` once the enclosing ``publication_fence`` closed; a no-op outside one."""
    closed = _PUBLICATION_FENCE.get()
    if closed is not None and closed():
        raise PublicationClosed("the maintenance generation closed before this write")


def custody_anchor(drive_root: Any, task_id: str) -> pathlib.Path:
    """The canonical data root owning a drive by host layout, else the drive itself.

    Any ``state/headless_tasks/<id>/data`` or ``task_drives/<id>`` drive anchors on its
    canonical root whichever task writes into it (a timeout retry keeps the original
    drive), so every writer of one mailbox takes the same lock.
    """
    validate_task_id(task_id)
    return canonical_owner_root(drive_root)


def canonical_owner_root(drive_root: Any) -> pathlib.Path:
    """``custody_anchor``'s layout rule alone, for writers without a task id."""
    root = pathlib.Path(drive_root).resolve(strict=False)
    if root.name == "data" and len(root.parents) > 3 and root.parents[1].name == "headless_tasks" \
            and root.parents[2].name == "state":
        return root.parents[3]
    if len(root.parents) > 1 and root.parent.name == "task_drives":
        return root.parents[1]
    return root


_HELD_CUSTODY_PATHS = threading.local()


def holds_task_custody_lock(drive_root: Any, task_id: str) -> bool:
    """True when this thread already holds ``task_id``'s custody lock under ``drive_root``."""
    tid = validate_task_id(task_id)
    lock = custody_anchor(drive_root, tid) / "task_results" / f"{tid}.custody.lock"
    return bool(getattr(_HELD_CUSTODY_PATHS, "counts", {}).get(os.path.abspath(str(lock))))


@contextlib.contextmanager
def _task_lock(drive_root: Any, task_id: str, suffix: str, timeout_sec: float) -> Iterator[bool]:
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.install_identity import require_owned_root

    require_owned_root(drive_root)
    tid = validate_task_id(task_id)
    path = custody_anchor(drive_root, tid) / "task_results" / f"{tid}.{suffix}.lock"
    held: Dict[str, Any] = {}
    fd = acquire_exclusive_file_lock(path, timeout_sec=timeout_sec, stale_sec=120.0, poll_sec=0.01,
                                     owner_aware_stale=True, outcome=held)
    if fd is None and held.get("reason") != "contention":
        code, text = held.get("errno"), f"{suffix} lock of {tid} was not taken: platform outcome {held.get('reason') or 'unknown'}"
        raise CustodyBusy(code, f"{text} ({os.strerror(code)})") if isinstance(code, int) else CustodyBusy(text)
    key = os.path.abspath(str(path))
    counts = _HELD_CUSTODY_PATHS.__dict__.setdefault("counts", {}) if (suffix == "custody" and fd is not None) else None
    if counts is not None:
        counts[key] = counts.get(key, 0) + 1
    try:
        yield fd is not None
    finally:
        if counts is not None:
            left = counts.get(key, 1) - 1
            if left > 0:
                counts[key] = left
            else:
                counts.pop(key, None)
        if fd is not None:
            release_exclusive_file_lock(path, fd)


def task_custody_lock(drive_root: Any, task_id: str, *, timeout_sec: float = 5.0) -> ContextManager[bool]:
    """The one per-task serialization of canonical-store PUBLICATION: copy-back and drive
    settlement take it around every file they place and the row write that lists it. It
    lives on the canonical side (``task_results/<id>.custody.lock``), never inside a drive
    that settlement deletes, for the canonical root and every own child drive alike.
    Yields whether acquired; a non-contention refusal raises CustodyBusy with the known platform cause."""
    return _task_lock(drive_root, task_id, "custody", timeout_sec)


def task_mail_lock(drive_root: Any, task_id: str, *, timeout_sec: float = 5.0) -> ContextManager[bool]:
    """The per-task serialization of MAILBOX effects: appends, acknowledgements, mailbox
    cleanup and the final settlement check, so no row lands between a custody read and the
    unlink or move it permits. Short holds only; never held across a copy."""
    return _task_lock(drive_root, task_id, "mail", timeout_sec)


def child_drive_candidates(result: Dict[str, Any]) -> List[pathlib.Path]:
    """The child drive roots a task row names (row, then its metadata), in order, once each."""
    paths: List[pathlib.Path] = []
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    for source in (result, metadata):
        for key in ("child_drive_root", "headless_child_drive_root", "drive_root"):
            text = str(source.get(key) or "").strip()
            if not text:
                continue
            path = pathlib.Path(text)
            if path not in paths:
                paths.append(path)
    return paths


def recorded_execution_drive(row: Dict[str, Any], drive: pathlib.Path, spellings: Any = ()) -> bool:
    """Canonical admission/copy-back facts, compared lexically before child IO;
    ``spellings`` (``confined_files.root_spellings``) unify the configured root's spelling.

    A writable task scratch directory is not evidence that it hosts a task store.
    Callers must supply the canonical row, never a row read from that directory.
    """
    from ouroboros.confined_files import physical_path

    target = physical_path(spellings, drive)
    return any(physical_path(spellings, recorded) == target for recorded in child_drive_candidates(row))


def child_layout_owner(parts: tuple[str, ...]) -> str:
    """Directory owner of a host child layout, compared lexically even after retirement."""
    if len(parts) == 2 and parts[:1] == TASK_DRIVES_DIR.parts and parts[1] != "..":
        return parts[1]
    if len(parts) == 4 and parts[:2] == HEADLESS_TASKS_DIR.parts and parts[3] == "data" and parts[2] != "..":
        return parts[2]
    return ""


def own_child_drives(canonical_root: Any, task_id: str, *, store_row: Optional[Dict[str, Any]] = None,
                     strict: bool = False) -> List[pathlib.Path]:
    """TASK's physical child layouts, never created; no row widens the layouts.

    ``store_row`` (the HTTP artifact view) keeps only layouts its canonical row
    records, before any directory IO: there, scratch existence does not authorize
    a SQLite read. Other callers keep discovering the layouts that exist. ``strict``
    is for a reader whose only source these layouts are: a layout that could not be opened
    raises, unknown and never absent, unless its path is missing or is no directory itself.
    """
    from ouroboros.confined_files import confined_directory, real_directory, root_spellings

    spellings = root_spellings(canonical_root)
    canonical, tid = spellings[0], validate_task_id(task_id)
    drives = (canonical / HEADLESS_TASKS_DIR / tid / "data", canonical / TASK_DRIVES_DIR / tid)

    found = []
    for drive in drives:
        if store_row is not None and not recorded_execution_drive(store_row, drive, spellings):
            continue
        try:
            with confined_directory(canonical, drive.relative_to(canonical).parts):
                found.append(drive)
        except OSError:
            if strict and real_directory(drive):
                raise
            continue
    return found


def task_artifact_stores(canonical_root: Any, task_id: str) -> List[pathlib.Path]:
    """Stores that may serve TASK's files: the canonical one (never resolved further, so
    a path through a symlinked component belongs to no store), then each own drive's."""
    canonical, tid = pathlib.Path(canonical_root).resolve(strict=False), validate_task_id(task_id)
    stores = [canonical / _ARTIFACTS_DIR / tid]
    for drive in own_child_drives(canonical, tid):
        store = drive / _ARTIFACTS_DIR / tid
        stores.append(store)  # location only; every read descends from canonical_root
    return stores


def store_relpath(store: pathlib.Path, raw_path: Any) -> str:
    """POSIX path of a recorded file inside ``store`` (symlinks resolved), else ''."""
    text = str(raw_path or "").strip()
    if not text:
        return ""
    path = pathlib.Path(text).resolve(strict=False)
    return path.relative_to(store).as_posix() if path != store and path.is_relative_to(store) else ""


# ----------------------------------------------------------------- unread mail


def _row_key(row: str) -> str:
    """A captured row's identity: its exact bytes (a ``msg_id`` proves nothing about them)."""
    return "sha:" + hashlib.sha256(row.encode("utf-8")).hexdigest()


def unread_mail_rows(drive_root: Any, task_id: str) -> Tuple[List[str], bool]:
    """Exact mailbox lines of addressed mail no attempt acknowledged, and whether the read
    was complete (a torn or failed read is never proof of emptiness). Reads only.

    The drain delivers the FIRST line of a ``msg_id`` and acknowledges that id; a later
    line reusing the id was never delivered, so it stays unread whatever the ack says."""
    from ouroboros.owner_mailbox import acknowledged_task_message_ids, mailbox_lines

    path = _mailbox_path(drive_root, task_id)
    if not path.exists():
        return [], True
    status: Dict[str, bool] = {}
    acknowledged = acknowledged_task_message_ids(pathlib.Path(drive_root), task_id, _read_status=status)
    complete = bool(status.get("complete"))
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return [], False
    complete = complete and (not content or content.endswith("\n"))
    rows: List[str] = []
    delivered: set = set()
    for line in mailbox_lines(content):
        try:
            entry = json.loads(line)
        except ValueError:
            complete = False
            continue
        if not isinstance(entry, dict):
            complete = False
            continue
        if str(entry.get("kind") or "owner_text") not in UNREAD_MAIL_KINDS:
            continue
        msg_id = str(entry.get("msg_id") or "")
        first = msg_id not in delivered
        if msg_id:
            delivered.add(msg_id)
        if msg_id and first and msg_id in acknowledged:
            continue  # the one delivered line of this id: read
        rows.append(line)
    return rows, complete


def merge_unread_mail(*values: Any) -> Optional[Dict[str, Any]]:
    """Union of ``unread_mailbox`` custody values: exact rows never shrink (the first copy of a line wins), ``inputs``
    (canonical input closures per row) accumulate, ``read_complete`` is the latest capture's (``captured_at``; a later
    complete read covers every row still unread) and stores read whole unite (``mail_stores``). None without a capture."""
    rows: List[str] = []
    keys: set = set()
    inputs: Dict[str, Any] = {}
    complete: Optional[bool] = None
    latest = ""
    for value in values:
        if not isinstance(value, dict):
            continue
        for row in value.get("rows") or []:
            if isinstance(row, str) and (key := _row_key(row)) not in keys:
                keys.add(key)
                rows.append(row)
        if isinstance(value.get("inputs"), dict):
            inputs.update({str(key): item for key, item in value["inputs"].items() if isinstance(item, dict)})
        stamp = str(value.get("captured_at") or "")
        if complete is None or stamp >= latest:
            latest, complete = stamp, value.get("read_complete") is True
    if complete is None:
        return None
    custody = {"schema": 1, "total": len(rows), "rows": rows, "read_complete": complete, "captured_at": latest, **mail_stores(values)}
    return {**custody, "inputs": {key: inputs[key] for key in inputs if key in keys}} if inputs else custody


def owner_mail_rows(drive_root: Any, task_id: str) -> Tuple[List[str], bool]:
    """Exact OWNER-authored mailbox lines, read AND unread, and whether the read was
    complete. Reads only. ``unread_mail_rows`` keeps what no attempt read; this keeps
    what the owner said, since an acknowledged correction's last addressable copy is
    the mailbox the settled cleanup unlinks (owner Batch4, Continue)."""
    from ouroboros.owner_mailbox import mailbox_lines

    path = _mailbox_path(drive_root, task_id)
    if not path.exists():
        return [], True
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return [], False
    complete = not content or content.endswith("\n")
    rows: List[str] = []
    for line in mailbox_lines(content):
        try:
            entry = json.loads(line)
        except ValueError:
            complete = False
            continue
        if not isinstance(entry, dict):
            complete = False
        elif str(entry.get("kind") or "owner_text") in OWNER_MAIL_KINDS | {"relay_entry"}:
            rows.append(line)
    return rows, complete


def capture_owner_mail(root: Any, task_id: str) -> Optional[Dict[str, Any]]:
    """The terminal capture of a ROOT's owner rows (``owner_mailbox``): its own mailbox's and each own child drive's,
    in the ``unread_mailbox`` shape (exact rows, grow-only), naming each store it read whole (``mail_store_key``). It
    is a capture even when empty, proving the mailbox was read at the terminal ("nothing was said", not "not captured").
    Never ACKs; never raises (a failure is ``read_complete=False``, which a Continue refuses as a gap)."""
    rows: List[str] = []
    stores: List[str] = []
    complete = True
    try:
        for drive in [pathlib.Path(root), *own_child_drives(root, task_id)]:
            found, whole = owner_mail_rows(drive, task_id)
            rows.extend(found)
            complete = complete and whole
            stores += [mail_store_key(root, task_id, drive)] if whole else []
    except Exception:
        log.warning("Owner mail capture failed for %s", task_id, exc_info=True)
        complete = False
    return merge_unread_mail({"rows": rows, "read_complete": complete, "captured_at": utc_now_iso(), "stores": stores})


def unread_mail_held(custody: Any, rows: List[str], stores: Any = ()) -> bool:
    """Whether the canonical custody keeps every one of these exact rows and names every one of these stores."""
    held = merge_unread_mail(custody) or {"rows": []}
    return not ({_row_key(row) for row in rows} - {_row_key(row) for row in held["rows"]} or set(stores) - set(held.get("stores", ())))


def capture_unread_mail(root: Any, task_id: str) -> Optional[Dict[str, Any]]:
    """The terminal capture of TASK's unread mail under ROOT: its own mailbox and each own
    child drive's. Never ACKs; never raises (a failure is an incomplete capture); None
    when every mailbox was read completely and held no unread row."""
    rows: List[str] = []
    complete = True
    try:
        for drive in [pathlib.Path(root), *own_child_drives(root, task_id)]:
            found, whole = unread_mail_rows(drive, task_id)
            rows.extend(found)
            complete = complete and whole
    except Exception:
        log.warning("Unread mail capture failed for %s", task_id, exc_info=True)
        complete = False
    if not rows and complete:
        return None
    return merge_unread_mail({"rows": rows, "read_complete": complete, "captured_at": utc_now_iso()})


def unread_mail_notice(custody: Any, *, preview_chars: int = 300, limit: int = 10) -> str:
    """One bounded host line naming the unread mail a result holds and where its exact rows are."""
    from ouroboros.dialogue_provenance import unread_mail_line
    from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE

    held = merge_unread_mail(custody)
    if not held or not held["rows"]:
        return ""
    shown = []
    for row in held["rows"][:limit]:
        try:
            entry = json.loads(row)
        except (TypeError, ValueError):
            entry = {}
        entry = entry if isinstance(entry, dict) else {}
        default_source = "owner" if (entry.get("kind") or "owner_text") in OWNER_MAIL_KINDS else "not recorded"
        shown.append(unread_mail_line(entry, preview_chars=preview_chars, default_source=default_source,
                                      program=entry.get("provenance") == PROVENANCE_AGENT_NOTE))
    more = held["total"] - len(shown)
    return (f"[UNREAD_MAILBOX] {held['total']} message(s) written to this task's mailbox were never read by "
            "its model" + ("" if held["read_complete"] else " (the last mailbox read was incomplete)") + ":\n"
            + "\n".join(shown) + (f"\n- ... {more} more" if more > 0 else "")
            + "\nExact rows: get_task_result(include_authority=True) -> authority.unread_mailbox.rows.")


def _attachment_bearing(entry: Any) -> bool:
    return isinstance(entry, dict) and bool(entry.get("attachment_manifest") or "attachment_manifest_ref" in entry)


def _input_keys(rows: List[str]) -> set:
    """Keys of the exact rows that carry inputs (attachments inline or by manifest ref)."""
    keys = set()
    for line in rows:
        try:
            if _attachment_bearing(json.loads(line)):
                keys.add(_row_key(line))
        except ValueError:
            continue
    return keys


def _mail_fields(current: Dict[str, Any], rows: List[str], inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The ``unread_mailbox`` refresh CURRENT still owes for these exact ROWS and their canonical
    input closures (every input-bearing row needs one), {} when it already holds them. A refresh
    that still lacks a closure leaves the owed state visible to the caller's re-read."""
    held = merge_unread_mail(current.get("unread_mailbox"))
    have = (held or {}).get("inputs") or {}
    if unread_mail_held(held, rows) and all(key in have for key in {*(inputs or {}), *_input_keys(rows)}):
        return {}
    capture = {"rows": rows, "read_complete": True, "captured_at": utc_now_iso()}
    return {"unread_mailbox": merge_unread_mail(held, {**capture, "inputs": inputs or {}})}


def _owner_mail_fields(current: Dict[str, Any], captured: Dict[str, Any]) -> Dict[str, Any]:
    """Deletion requires complete current capture and exact canonical readback, ACKs and the stores it read included."""
    if captured.get("read_complete") is not True:
        raise _Retained("owner_mailbox_unreadable")
    held = current.get("owner_mailbox") or {}
    if held.get("read_complete") is True and unread_mail_held(held, captured["rows"], captured.get("stores") or ()):
        return {}
    return {"owner_mailbox": merge_unread_mail(held, captured)}


def settle_task_mailbox(canonical_root: Any, task_id: str, mailbox_root: Any, *, carry_inputs: bool = True,
                        stop: Optional[Callable[[], bool]] = None) -> bool:
    """Unlink one mailbox, its acks and any intake fact beside them only once the task is settled with post-work and
    input copy closed (``owner_mailbox.settled_mailbox_cleanup_allowed``) and the canonical row
    durably holds every owner row (acknowledged ones included), every unread row
    AND a verified canonical projection of every input-bearing
    row's attachments (a drive's acknowledged inputs are carried through
    ``promote_owner_attachments`` first). Carrying or re-verifying inputs copies and hashes
    under the custody lock, so ``carry_inputs=False`` (the loop thread's task-done seam) keeps
    such a mailbox for the off-loop sweep or the drive settlement. ``stop()`` is the off-loop
    generation's close, fenced over every copy and asked again after each lock wait, at the
    row commit and before the unlinks: a close keeps the mailbox. A no-op retry rewrites
    nothing. Returns whether the mailbox and its intake fact are gone, never a fact that stayed."""
    from ouroboros.owner_mailbox import promote_owner_attachments, retire_intake, settled_mailbox_cleanup_allowed

    canonical, source = pathlib.Path(canonical_root).resolve(strict=False), pathlib.Path(mailbox_root)
    mailbox = _mailbox_path(mailbox_root, task_id)
    acks, intake = (mailbox.with_name(f"{validate_task_id(task_id)}{end}") for end in (".acks.jsonl", ".intake.json"))
    with publication_fence(stop):
        try:
            current = load_task_result(canonical, task_id, strict=True) or {}
            if not settled_mailbox_cleanup_allowed(current):
                return False  # the row (or its absence) still owns this mailbox
            inputs: Dict[str, Any] = {}
            if mailbox.exists():
                rows, complete = unread_mail_rows(mailbox_root, task_id)
                if not complete:
                    raise _Retained("unread_mailbox_unreadable")
                if _input_keys(rows) or source.resolve(strict=False) != canonical:
                    if not carry_inputs:
                        return False  # inputs to carry or verify: not on this thread
                    with task_custody_lock(canonical, task_id, timeout_sec=_INTERLOCK_LOCK_TIMEOUT_SEC) as locked:
                        if not locked:
                            return False
                        fence_publication()
                        if source.resolve(strict=False) != canonical:
                            state: Dict[str, Any] = {"pending_refs": [], "unavailable_refs": [], "promoted_source_handle_count": 0}
                            promote_owner_attachments(canonical, source, task_id, state)
                            if state["pending_refs"]:
                                raise _Retained("inputs_uncustodied")
                        inputs = _mail_closure(canonical, source, task_id, current, rows)
            with task_mail_lock(mailbox_root, task_id) as locked:
                if not locked:
                    return False
                fence_publication()
                current = load_task_result(canonical, task_id, strict=True) or {}
                if not settled_mailbox_cleanup_allowed(current):
                    return False
                if mailbox.exists():
                    rows, complete = unread_mail_rows(mailbox_root, task_id)
                    if not complete:
                        raise _Retained("unread_mailbox_unreadable")
                    owner_capture = capture_owner_mail(canonical, task_id)
                    def mail_fields(row):
                        return {**_mail_fields(row, rows, inputs), **_owner_mail_fields(row, owner_capture)}
                    if mail_fields(current):
                        _write_custody_fields(canonical, task_id, current, mail_fields, closed=stop)
                        readback = load_task_result(canonical, task_id, strict=True) or {}
                        if mail_fields(readback):
                            return False  # rows landed since the closure, or inputs are owed: the next call carries them
                    settle_quiz_mailbox_receipts(canonical, task_id, mailbox_root)
                    fence_publication()
                    mailbox.unlink()
                acks.unlink(missing_ok=True)
                return retire_intake(intake)  # a loop's positive close (``conversation_lease.close_root_intake``)
        except (_Retained, OSError, ValueError, TimeoutError, StoreError):
            if stop is None or not stop():
                log.warning("Mailbox of %s kept: its unread rows are not in canonical custody", task_id, exc_info=True)
            return not (mailbox.exists() or intake.exists())


def _write_custody_fields(canonical_root: Any, task_id: str, observed: Dict[str, Any],
                          fields_for: Callable[[Dict[str, Any]], Dict[str, Any]],
                          basis: Optional[tuple] = None, applied: Optional[List[bool]] = None,
                          closed: Optional[Callable[[], bool]] = None) -> None:
    """Same-status write of the custody fields ``fields_for(CURRENT)`` yields for the
    row-locked CURRENT (never a row read earlier): a changed attempt basis aborts, a covered
    projection writes nothing (no timestamp churn), a generation ``closed()`` at the commit
    retains. ``applied`` gets True on a real write."""
    def project(current: Dict[str, Any], _incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if closed is not None and closed():
            raise _Retained("generation_closed")  # re-asked at the commit itself, not only before the walk
        if not current or (basis is not None and attempt_basis(current) != basis):
            return None
        patch = {key: value for key, value in fields_for(current).items() if current.get(key) != value}
        if not patch:
            return None
        if applied is not None:
            applied.append(True)
        return {**patch, "status": current["status"]}

    write_task_result(canonical_root, task_id, str(observed.get("status") or ""), _field_projector=project,
                      strict_existing_dict=True)


# ------------------------------------------------------------ store view (pure)


def _registrations(store: pathlib.Path) -> Dict[str, Dict[str, Any]]:
    """A store's host registrations (recorded identities of top-level files); an existing but
    unreadable manifest is ``_Retained``: its identities cannot be proven absent."""
    from ouroboros.utils import read_json_dict

    path = store / ".artifact_manifest.json"
    document = read_json_dict(path)
    if document is None and (path.exists() or path.is_symlink()):
        raise _Retained("artifact_registration_unreadable")
    manifest = (document or {}).get("artifacts")
    return {str(key): dict(row) for key, row in manifest.items() if isinstance(row, dict)} \
        if isinstance(manifest, dict) else {}


def _identity_rank(row: Dict[str, Any]) -> int:
    """Recorded immutable capture > measured record > unmeasured listing/record."""
    if row.get("immutable") and row.get("sha256"):
        return 3
    return 2 if row.get("sha256") and row.get("measured") is not False else 1


def _conflicting(first: Dict[str, Any], second: Dict[str, Any]) -> bool:
    """Two identity claims (rank >= 2) that name different bytes for one relpath."""
    return _identity_rank(first) >= 2 and _identity_rank(second) >= 2 and (
        first.get("sha256") != second.get("sha256")
        or (isinstance(first.get("size"), int) and isinstance(second.get("size"), int) and first["size"] != second["size"]))


def store_artifact_view(canonical_root: Any, task_id: str, recorded: List[Dict[str, Any]],
                        child_rows: Optional[Dict[pathlib.Path, List[Dict[str, Any]]]] = None) -> List[Dict[str, Any]]:
    """The artifact rows a read shows: ``recorded`` canonical rows, own child stores'
    recorded rows, every own store's registrations (a registration whose file is gone still
    shows its identity) and unmeasured listings (size from stat, ``measured: False``). One
    relpath is one row. Its IDENTITY is the highest-ranked claim wherever it was recorded
    (immutable capture > measured record > listing); two claims that name different bytes
    are a refusal (``status: failed``, the conflict in ``errors``), never a downgrade to the
    weaker one. Its LOCATION is the canonical store's copy when one is listed there, else
    the child's. A helper's returned file is the canonical store's alone: a child's file of
    its name is another, shown once home beside it. Pure: nothing is hashed, copied or registered."""
    from ouroboros.artifacts import collect_task_artifact_records, merge_artifact_records
    from ouroboros.confined_files import confined_directory, lexical_relative, read_confined_json, root_spellings
    from ouroboros.delegate_folder_results import RESULT_KIND

    stores = task_artifact_stores(canonical_root, task_id)
    spellings = root_spellings(canonical_root)  # rows record the configured spelling
    anchor = spellings[0]
    claims: Dict[str, List[Tuple[int, Dict[str, Any]]]] = {}  # rel -> [(store index, row)], in reading order
    free: List[Dict[str, Any]] = []

    def claim(row: Dict[str, Any], *, free_ok: bool) -> None:
        located = next(((index, rel) for index, store in enumerate(stores)
                        if (rel := lexical_relative(store, row.get("path"), spellings))), None)
        if located is None:
            if free_ok:
                free.append(row)
            return
        index, rel = located
        try:  # read as the walk reads: no SQLite lock drops, and a WAL index is refused unread
            with confined_directory(anchor, (*stores[index].relative_to(anchor).parts, *rel.split("/")[:-1])) as held:
                held.open_for_read(rel.rsplit("/", 1)[-1])[0].close()
        except OSError as exc:  # a recorded index, immutable or not, is shared memory no read may serve or verify
            if isinstance(exc, WalIndexRefused) or exc.errno in {errno.ELOOP, errno.EMLINK, errno.ENOTDIR}:
                return  # A linked placement is not an own-store row; a missing identity stays visible.
        claims.setdefault(rel, []).append((index, row))

    for row in recorded:
        if isinstance(row, dict):
            claim(dict(row), free_ok=True)
    for store, rows in (child_rows or {}).items():
        for row in rows:
            if isinstance(row, dict) and lexical_relative(store, row.get("path"), spellings):
                claim(dict(row), free_ok=False)
    for index, store in enumerate(stores):
        document = read_confined_json(anchor, (*store.relative_to(anchor).parts, ".artifact_manifest.json"))
        registered = (document or {}).get("artifacts")
        registered = registered if isinstance(registered, dict) else {}
        for name, row in registered.items():
            if isinstance(row, dict):
                claim({**row, "path": str(store / name)}, free_ok=False)
        for row in collect_task_artifact_records(store.parents[2], task_id, measure=False, anchor=anchor):
            claim(row, free_ok=False)

    rows: List[Dict[str, Any]] = []
    for rel, placed in claims.items():
        if any(index == 0 and row.get("kind") == RESULT_KIND for index, row in placed):
            placed = [(index, row) for index, row in placed if index == 0]
        identity = max((row for _index, row in placed), key=_identity_rank)
        listed = [(index, row) for index, row in placed if row.get("measured") is False]
        location = min(listed, default=(0, identity), key=lambda item: item[0])[1]
        row = {**identity, "path": location["path"], "name": identity.get("name") or location.get("name")}
        row.update({"relpath": rel} if "/" in rel else {})
        conflicts = sorted({str(other.get("sha256")) for _index, other in placed if _conflicting(identity, other)})
        if conflicts:
            row.update(status="failed", errors=[*(row.get("errors") or []), "recorded identities conflict for "
                       f"this file: {identity.get('sha256')} against {', '.join(conflicts)}"])
        rows.append(row)
    return merge_artifact_records(free, rows)


# ----------------------------------------------------------------- settlement


def attempt_basis(row: Dict[str, Any]) -> tuple:
    """Status plus the real attempt identity of a row (never status and ts alone)."""
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return (row.get("status"), row.get("task_attempt"), row.get("_attempt"), row.get("started_at"),
            metadata.get("attempt"), metadata.get("task_attempt"), row.get("child_drive_root"))


def custody_revision(row: Dict[str, Any]) -> str:
    """A digest of the fields custody publishes, so a concurrent publisher's write between
    two looks at the row is seen even under the same status and attempt."""
    fields = {key: row.get(key) for key in ("artifacts", "artifact_bundle", "child_ref_promotion", "unread_mailbox",
                                             "payload_release", *_INPUT_FIELDS)}
    return hashlib.sha256(json.dumps(fields, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _identity(path: pathlib.Path) -> Optional[tuple]:
    """A destination's on-disk identity without following links; None when absent."""
    try:
        observed = path.lstat()
    except FileNotFoundError:
        return None
    return (observed.st_dev, observed.st_ino, observed.st_size, observed.st_mtime_ns, observed.st_ctime_ns)


def _occupants(drive: pathlib.Path, task_id: str) -> List[str]:
    """Every task whose result, store or mailbox lives in DRIVE (a timeout retry keeps the
    original drive); a name that is not a task id retains the drive."""
    from ouroboros.task_store import task_ids

    ids = {task_id}
    try:
        ids.update(task_ids(drive))
    except StoreError as exc:
        raise _Retained("drive_occupant_unknown") from exc
    for directory, suffix in ((drive / _ARTIFACTS_DIR, ""), (drive / _MAILBOX_DIR, ".jsonl")):
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            name = entry.name
            if suffix and (not name.endswith(suffix) or name.endswith(".acks.jsonl")):
                continue
            if not suffix and not entry.is_dir():
                continue
            stem = name[: -len(suffix)] if suffix else name
            try:
                ids.add(validate_task_id(stem))
            except ValueError as exc:
                raise _Retained("drive_occupant_unknown") from exc
    return sorted(ids)


def _verified(path: pathlib.Path, expected: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """The measured identity of a regular canonical file matching EXPECTED (sha/size when
    it names them), else None."""
    from ouroboros.artifacts import stream_artifact_file

    if not path.is_file() or path.is_symlink():
        return None
    try:
        return stream_artifact_file(path, expected=expected)
    except (OSError, ValueError):
        return None


def _collision(dest: pathlib.Path, digest: str) -> pathlib.Path:
    """Where different bytes publish beside a canonical file that keeps its name."""
    stem, dot, suffix = dest.name.rpartition(".")
    return dest.with_name(f"{stem}.{digest[:8]}.{suffix}" if dot and stem else f"{dest.name}.{digest[:8]}")


def _obligations(source: pathlib.Path, current: Dict[str, Any], child: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Every recorded deliverable inside the child store SOURCE, by relpath, derived from the
    canonical row, the child's result and the store's registrations BEFORE the store is
    looked at; the highest-ranked identity wins, two immutable captures that disagree are a
    conflict."""
    recorded: Dict[str, Dict[str, Any]] = {}
    registrations = [{**row, "path": str(source / name)} for name, row in _registrations(source).items()] \
        if source.is_dir() else []
    rows = [*registrations, *(child.get("artifacts") or []), *(current.get("artifacts") or [])]
    for row in rows:
        rel = store_relpath(source, row.get("path")) if isinstance(row, dict) else ""
        if not rel:
            continue
        if rel.rsplit("/", 1)[-1] in _STORE_BOOKKEEPING:
            raise _Retained("artifact_obligation_reserved")
        seen = recorded.get(rel)
        if seen is not None and _conflicting(seen, row) and (seen.get("immutable") or row.get("immutable")):
            raise _Retained("artifact_identity_conflict")
        if seen is None or _identity_rank(row) >= _identity_rank(seen):
            recorded[rel] = dict(row)
    return recorded


def _listed(source: pathlib.Path) -> Dict[str, pathlib.Path]:
    """The regular files SOURCE holds outside its bookkeeping and input subtrees."""
    from ouroboros.artifacts import iter_artifact_tree
    from ouroboros.store import is_wal_index  # a leftover WAL index: shared memory, never read nor copied

    if not (source.exists() or source.is_symlink()):
        return {}
    if source.resolve(strict=False) != source:
        raise _Retained("child_artifact_store_unsafe")
    listed: Dict[str, pathlib.Path] = {}
    try:
        for path in iter_artifact_tree(source):
            rel = path.relative_to(source).as_posix()
            if (path.is_symlink() or not path.is_file() or path.name in _STORE_BOOKKEEPING
                    or rel.split("/", 1)[0] in _STORE_INPUT_SUBTREES or is_wal_index(path)):
                continue
            listed[rel] = path
    except OSError as exc:
        raise _Retained("child_artifact_store_unreadable") from exc
    return listed


def _child_store_plan(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, current: Dict[str, Any],
                      child: Dict[str, Any], staging: pathlib.Path) -> List[Dict[str, Any]]:
    """Stage uncustodied obligations as ``{rel, row?, staged?, dest_identity}``; no served writes.
    ``row`` is None for unrecorded files. Missing, unreadable or mismatched bytes retain the drive."""
    from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
    from ouroboros.payload_release_state import task_release_state

    source, target = drive / _ARTIFACTS_DIR / task_id, canonical / _ARTIFACTS_DIR / task_id
    listed = _listed(source)
    recorded = _obligations(source, current, child)
    if target.resolve(strict=False) != target:
        raise _Retained("canonical_store_unsafe")
    releases = task_release_state(current, target)
    released, pending = releases.released, releases.pending
    plan: List[Dict[str, Any]] = []
    for rel in sorted(set(recorded) | set(listed)):
        row = recorded.get(rel)
        dest = target.joinpath(*rel.split("/"))
        if dest.parent.resolve(strict=False) != target.joinpath(*rel.split("/")[:-1]) or dest.is_symlink():
            raise _Retained("canonical_store_unsafe")  # a linked component would redirect the write
        try:
            address = releases.address(rel)
            if address in pending:
                raise _Retained("payload_release_pending")
            if row is not None and releases.collision(source / rel, dest, row):
                continue  # the canonical row already carries this identity; preserve its accepted metadata
        except OSError as exc:
            raise _Retained(str(exc)) from exc
        if address in released:
            # Receipt-matching bytes keep the row, never republish the file; else the collision path below.
            if (expected := releases.released_source(listed, rel, address, row, dest, plan)) is None:
                continue
        elif row is not None and row.get("immutable"):
            if not (isinstance(row.get("size"), int) and row.get("sha256")):
                raise _Retained("artifact_identity_incomplete")
            if held := releases.held_copy(row, dest):
                plan.append({"rel": held, "row": row, "dest_identity": _identity(target.joinpath(*held.split("/")))})
                continue
            if rel not in listed:
                raise _Retained("artifact_source_missing")
            expected = row
        else:
            expected = None
            if rel not in listed:
                # A recorded mutable file whose source is gone is held only by a canonical row
                # recording a digest its canonical copy verifies against AND that no child-side
                # claim contradicts: anything less is convenient metadata, not preserved proof.
                canonical_row = releases.canonical_rows.get(rel)
                if canonical_row is None or not canonical_row.get("sha256") or _verified(dest, canonical_row) is None \
                        or (row is not None and row.get("sha256") and row["sha256"] != canonical_row["sha256"]):
                    raise _Retained("artifact_source_missing")
                continue  # copy-back published it; the stale child-path row is superseded
            try:
                observed = stream_artifact_file(listed[rel])  # the child's bytes NOW, whatever any record says
            except OSError as exc:
                raise _Retained("child_artifact_store_unreadable") from exc
            if dest.is_file() and _verified(dest, observed) is not None:  # already published (the usual case)
                if row is not None:
                    plan.append({"rel": rel, "row": {**row, **observed}, "dest_identity": _identity(dest)})
                continue
        staged = staging / str(len(plan))
        staged.parent.mkdir(parents=True, exist_ok=True)
        try:
            measured = copy_artifact_file(listed[rel], staged, expected=expected)
        except OSError as exc:
            raise _Retained("artifact_source_mismatch" if expected is not None else "child_artifact_store_unreadable") from exc
        if address in released or dest.exists() or dest.is_symlink():  # released name stays absent; conflicts go beside
            beside = _collision(dest, measured["sha256"])
            beside_rel = releases.address(store_relpath(target, beside))
            if beside_rel in pending:
                raise _Retained("payload_release_pending")
            if releases.released_beside(beside_rel, measured, row, beside, staged, plan):
                continue
            if beside.exists() or beside.is_symlink():
                if _verified(beside, measured) is None:
                    raise _Retained("artifact_identity_conflict")
                staged.unlink(missing_ok=True)
                if row is not None:
                    plan.append({"rel": beside_rel, "row": {**row, **measured}, "dest_identity": _identity(beside)})
                continue
            dest = beside
        plan.append({"rel": store_relpath(target, dest), "row": {**row, **measured} if row is not None else None,
                     "staged": staged, "dest_identity": None})
    return plan


def _publish(canonical: pathlib.Path, task_id: str, plan: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Under the custody lock: re-check every destination's identity against preparation,
    place staged files create-only (a hard link fails on an existing name where a rename
    would replace it; the name that appeared meanwhile retains the pass), each placement
    fenced by the generation, and return the canonical rows they now back."""
    target = canonical / _ARTIFACTS_DIR / task_id
    rows = []
    for item in plan:
        dest = target.joinpath(*item["rel"].split("/"))
        if _identity(dest) != item["dest_identity"] or dest.parent.resolve(strict=False) != dest.parent:
            raise _Retained("destination_changed")
        if item.get("staged") is not None:
            fence_publication()  # per placement: a close stops the rest; placed files stay create-only
            dest.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(item["staged"], dest)
            except FileExistsError as exc:
                raise _Retained("destination_changed") from exc
            os.unlink(item["staged"])
            item["dest_identity"] = _identity(dest)
        if item.get("row") is None:
            continue
        row = {key: value for key, value in item["row"].items() if key not in {"copy_status", "copy_error", "measured"}}
        row.update(path=str(dest), name=dest.name)
        row.update({"relpath": item["rel"]} if "/" in item["rel"] else {})
        if item.get("staged") is not None:
            row.update(status="ready", errors=[])
        rows.append(row)
    return rows


def _custody_fields(current: Dict[str, Any], source: pathlib.Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """CURRENT's artifact rows with every row inside the child store replaced by its canonical
    publication (lifecycle fields untouched; the bundle re-derives from the rows)."""
    from ouroboros.artifacts import merge_artifact_records
    from ouroboros.outcomes import artifact_bundle_from_result

    kept = [row for row in current.get("artifacts") or [] if isinstance(row, dict)
            and not store_relpath(source, row.get("path"))]
    artifacts = merge_artifact_records(kept, rows)
    if artifacts == current.get("artifacts") or (not artifacts and not current.get("artifacts")):
        return {}
    # Re-derived from the lifecycle status and the rows, never from the superseded bundle's own status.
    bundle = artifact_bundle_from_result({**current, "artifacts": artifacts, "artifact_bundle": None})
    return {"artifacts": artifacts, "artifact_bundle": bundle}


def _verify_readback(row: Dict[str, Any], source: pathlib.Path, rows: List[Dict[str, Any]]) -> None:
    listed = {(str(item.get("path")), item.get("sha256")) for item in row.get("artifacts") or [] if isinstance(item, dict)}
    if any((item["path"], item.get("sha256")) not in listed for item in rows):
        raise _Retained("canonical_listing_missing")
    if any(store_relpath(source, item.get("path")) for item in row.get("artifacts") or [] if isinstance(item, dict)):
        raise _Retained("canonical_listing_references_child")


def copied_child_drive(row: Dict[str, Any]) -> Optional[pathlib.Path]:
    """The drive named by copy-back's promotion mark, without accessing its old location."""
    promotion, source = row.get("child_ref_promotion"), str(row.get("headless_child_drive_root") or "")
    if (source and isinstance(promotion, dict) and type(promotion.get("schema_version")) is int
            and promotion["schema_version"] == 1 and promotion.get("status") in {"complete", "incomplete"}):
        return pathlib.Path(source)
    return None


def _copied_back(drive: pathlib.Path, row: Dict[str, Any]) -> bool:
    source = copied_child_drive(row)
    return source is not None and source.resolve(strict=False) == drive


def _pending_refs_under(row: Dict[str, Any], drive: pathlib.Path) -> bool:
    promotion = row.get("child_ref_promotion")
    if not isinstance(promotion, dict) or promotion.get("status") == "complete":
        return False
    return any(isinstance(ref, dict) and str(ref.get("path") or "")
               and pathlib.Path(str(ref["path"])).resolve(strict=False).is_relative_to(drive)
               for ref in promotion.get("pending_refs") or [])


def _projection_verified(canonical: pathlib.Path, task_id: str, projection: Any) -> bool:
    """Whether a recorded input projection still resolves in the canonical store to files that
    verify against their captured identity (its key in the row proves nothing)."""
    from ouroboros.artifacts import resolve_attachment_manifest, stream_artifact_file

    try:
        for item in resolve_attachment_manifest(canonical, task_id, projection):
            if item.get("status") != "rejected":
                stream_artifact_file(pathlib.Path(item["abs_path"]), expected=item)
    except (OSError, ValueError, TypeError, KeyError):
        return False
    return True


def _carry_row_inputs(canonical: pathlib.Path, source: pathlib.Path, task_id: str, entry: Dict[str, Any]) -> Dict[str, Any]:
    """One row's attachments (inline, or its >25-row manifest source) into the canonical store
    through the attachment owners, as ONE closure from one store: the canonical store when it
    resolves and verifies whole, else SOURCE (a canonical manifest with a member missing is no
    closure). Each member verifies against the captured identity; a canonical file with other
    bytes is never replaced and fails the store. Returns the canonical, resolvable projection;
    a closure neither store supplies whole raises."""
    from ouroboros.artifacts import (attachment_manifest_projection, materialize_inherited_attachment_manifest,
                                     resolve_attachment_manifest)

    failure: Optional[Exception] = None
    for owner in (canonical, source):
        fence_publication()  # a closed generation tries no further store
        try:
            copied, error = materialize_inherited_attachment_manifest(
                resolve_attachment_manifest(owner, task_id, entry), canonical, task_id)
            if error:
                raise OSError(error)
            return attachment_manifest_projection(canonical, task_id, copied)
        except (OSError, ValueError, TypeError) as exc:
            failure = exc
    raise OSError(f"no store supplies the whole input closure of {task_id}: {failure}") from failure


def _mail_closure(canonical: pathlib.Path, source: pathlib.Path, task_id: str, current: Dict[str, Any],
                  rows: List[str]) -> Dict[str, Any]:
    """The verified canonical input projection of every input-bearing row among ROWS and the
    durable unread rows CURRENT holds, keyed by exact row: a held projection is re-verified,
    an absent or failing one is carried now (``_carry_row_inputs``). Raises ``_Retained``."""
    held = merge_unread_mail(current.get("unread_mailbox")) or {}
    inputs: Dict[str, Any] = {}
    try:
        for line in [*(held.get("rows") or []), *rows]:
            key = _row_key(line)
            if key in inputs or not _attachment_bearing(entry := json.loads(line)):
                continue
            projection = (held.get("inputs") or {}).get(key)
            if not (isinstance(projection, dict) and _projection_verified(canonical, task_id, projection)):
                projection = _carry_row_inputs(canonical, source, task_id, entry)
            inputs[key] = projection
    except (OSError, ValueError, TypeError) as exc:
        raise _Retained("inputs_uncustodied") from exc
    return inputs


def _input_closure(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, current: Dict[str, Any],
                   rows: List[str]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Under the custody lock: the mail closure (``_mail_closure``) plus the task contract's own
    closure and the drive's acknowledged inputs through the existing attachment owners.
    Returns ``(row fields to write, unread_mailbox inputs)``; a copy that fails retains."""
    from ouroboros.artifacts import promote_task_attachment_refs

    inputs = _mail_closure(canonical, drive, task_id, current, rows)
    state = {"schema_version": 1, "status": "complete", "promoted_ref_count": 0, "promoted_source_handle_count": 0,
             "pending_refs": [], "unavailable_refs": []}
    snapshot = copy.deepcopy(current)
    promote_task_attachment_refs(canonical, drive, task_id, snapshot, state)
    if state["pending_refs"]:
        raise _Retained("inputs_uncustodied")
    return {key: snapshot[key] for key in _INPUT_FIELDS if snapshot.get(key) != current.get(key)}, inputs


def _prepare_occupant(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *, live: LiveProbe,
                      staging: pathlib.Path, admission_rollback: bool, stop=None,
                      adopt_budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Everything outside the locks: liveness, durable settledness, copy-back, pending refs and
    private staging; nothing served is written. Raises ``_Retained``."""
    from ouroboros.owner_mailbox import settled_mailbox_cleanup_allowed
    from ouroboros.task_results import cancellation_blocks_child_result

    _require_not_live([task_id], live)
    try:
        current = load_task_result(canonical, task_id, strict=True) or {}
        child = load_task_result(drive, task_id, strict=True) or {}
    except (OSError, ValueError, StoreError) as exc:
        raise _Retained("task_result_unreadable") from exc
    status = str(current.get("status") or "")
    if isinstance(current.get("owner_keep"), dict):
        raise _Retained("owner_keep")
    if admission_rollback and not child and not current.get("started_at") \
            and status not in {"running", "interrupted"}:
        return {"task_id": task_id, "current": current, "plan": [], "rollback": True, "live": live,
                "basis": attempt_basis(current), "revision": custody_revision(current)}
    if status not in _SETTLED:
        raise _Retained("canonical_not_settled")  # only the DURABLE row settles; a projection is not custody
    if not settled_mailbox_cleanup_allowed(current):
        raise _Retained("post_work_open")
    cancelled = cancellation_blocks_child_result(current)
    if str(child.get("status") or "") in _SETTLED and not cancelled and not _copied_back(drive, current):
        from ouroboros.workspace_residual import try_adopt_unadopted_drive
        adopt_res = try_adopt_unadopted_drive(canonical, drive, task_id, stop=stop, budget=adopt_budget)
        if adopt_res != "adopted":
            raise _Retained("adoption_deferred" if adopt_res == "deferred" else "child_result_unadopted")
        current = load_task_result(canonical, task_id, strict=True) or {}
        if not cancellation_blocks_child_result(current) and not _copied_back(drive, current):
            raise _Retained("child_result_unadopted")
    if _pending_refs_under(current, drive):
        raise _Retained("child_refs_pending")  # retry_pending_child_ref_promotions owns the retry
    from ouroboros.history_retention import call_inventory_custodied
    calls = _calls_revision(drive, task_id)  # read BEFORE the check judges it: any later change keeps the drive
    if not call_inventory_custodied(canonical, drive, task_id, current, stop=stop):
        raise _Retained("call_inventory_pending")
    if not unread_mail_rows(drive, task_id)[1]:
        raise _Retained("unread_mailbox_unreadable")  # a torn mailbox stages nothing (the closure is Phase A's)
    plan = _child_store_plan(canonical, drive, task_id, current, child, staging / task_id)
    return {"task_id": task_id, "current": current, "plan": plan, "basis": attempt_basis(current), "live": live,
            "revision": custody_revision(current), "call_inventory_mtime_ns": calls}


def _calls_revision(drive: pathlib.Path, task_id: str) -> Optional[int]:
    """THIS drive's call inventory revision (its calls folder's mtime), None when it has none. The
    row's recorded revision may be another drive's: a task can own a helper and a direct drive."""
    try:
        return (drive / "observability" / "calls" / task_id).stat().st_mtime_ns
    except FileNotFoundError:
        return None


def _receipts_identity(drive: pathlib.Path, task_id: str) -> Optional[tuple]:
    from ouroboros.outcome_receipt_store import verification_receipts_path

    return _identity(verification_receipts_path(drive, task_id))


def _secure_occupant(canonical: pathlib.Path, drive: pathlib.Path, prepared: Dict[str, Any],
                     closed: Callable[[], bool]) -> int:
    """Phase A, under the occupant's custody lock: re-check the row, union receipts, carry the
    input closure and raw QA, publish, write once from the row-locked CURRENT and verify the
    re-read row; ``closed()`` is re-asked before each of those effects. Records the revision
    Phase B must still see. Returns files published."""
    from ouroboros.history_retention import raw_evidence_custodied
    from ouroboros.outcome_receipt_store import publish_verification_receipt_union

    def fence() -> None:
        if closed():
            raise _Retained("generation_closed")  # observed under the lock: no further effect

    task_id = prepared["task_id"]
    fence()
    current = load_task_result(canonical, task_id, strict=True) or {}
    if attempt_basis(current) != prepared["basis"] or custody_revision(current) != prepared["revision"]:
        raise _Retained("canonical_changed")
    if prepared.get("rollback"):
        prepared["revision_after"] = prepared["revision"]
        return 0
    rows, complete = unread_mail_rows(drive, task_id)
    if not complete:
        raise _Retained("unread_mailbox_unreadable")  # a torn mailbox stops before any file moves
    owner_capture = capture_owner_mail(canonical, task_id)
    _owner_mail_fields(current, owner_capture)  # refuse incomplete reads before publication
    prepared["receipts"] = _receipts_identity(drive, task_id)
    if prepared["receipts"] is not None and not publish_verification_receipt_union(canonical, task_id, drive):
        raise _Retained("verification_receipts_uncustodied")
    fence()
    prepared["input_fields"], prepared["inputs"] = _input_closure(canonical, drive, task_id, current, rows)
    fence()
    carried = raw_evidence_custodied(canonical, drive, task_id, current)
    if carried is None:
        raise _Retained("raw_evidence_uncustodied")  # the gap is on the row, the retry owner's now
    fence()
    from ouroboros.task_source_export import child_container_error_reason, merge_child_container
    c_stamps: List[Any] = []
    carried += merge_child_container(canonical, drive, task_id, stamp_out=c_stamps,
                                     error_cls=lambda exc: _Retained(child_container_error_reason(exc)))
    prepared["container_stamp"] = c_stamps[0] if c_stamps else None
    source = drive / _ARTIFACTS_DIR / task_id
    published = _publish(canonical, task_id, prepared["plan"])

    def fields_for(row: Dict[str, Any]) -> Dict[str, Any]:
        return {**_custody_fields(row, source, published), **_mail_fields(row, rows, prepared["inputs"]),
                **_owner_mail_fields(row, owner_capture), **prepared["input_fields"]}

    settle_quiz_mailbox_receipts(canonical, task_id, drive, lock=True)
    _write_custody_fields(canonical, task_id, current, fields_for, basis=prepared["basis"], closed=closed)
    readback = load_task_result(canonical, task_id, strict=True) or {}
    if attempt_basis(readback) != prepared["basis"]:
        raise _Retained("canonical_changed")
    _verify_readback(readback, source, published)
    if _owner_mail_fields(readback, owner_capture) or _mail_fields(readback, rows, prepared["inputs"]):
        raise _Retained("unread_mailbox_uncustodied")
    if any(readback.get(key) != value for key, value in prepared["input_fields"].items()):
        raise _Retained("inputs_uncustodied")
    if _pending_refs_under(readback, drive):
        raise _Retained("child_refs_pending")
    prepared["revision_after"] = custody_revision(readback)
    return carried + sum(1 for item in prepared["plan"] if item.get("staged") is not None)


def _recheck_occupant(canonical: pathlib.Path, drive: pathlib.Path, prepared: Dict[str, Any]) -> None:
    """Phase B, under the interlock and fresh custody and mail locks: the row, the mailbox
    and the receipts are exactly what Phase A left (bounded reads, no copy or hash)."""
    task_id = prepared["task_id"]
    current = load_task_result(canonical, task_id, strict=True) or {}
    if isinstance(current.get("owner_keep"), dict):
        raise _Retained("owner_keep")  # the writer saves it under this very lock: no keep can follow this move
    if attempt_basis(current) != prepared["basis"] or custody_revision(current) != prepared["revision_after"]:
        raise _Retained("canonical_changed")
    rows, complete = unread_mail_rows(drive, task_id)
    if not complete:
        raise _Retained("unread_mailbox_unreadable")
    if prepared.get("rollback"):
        if rows or current.get("started_at") or load_task_result(drive, task_id, strict=True):
            raise _Retained("admission_rollback_evidence")
        return
    if (_owner_mail_fields(current, capture_owner_mail(canonical, task_id))
            or _mail_fields(current, rows, prepared["inputs"])):
        raise _Retained("unread_mailbox_uncustodied")  # late mail: the next pass unions and carries it
    if _receipts_identity(drive, task_id) != prepared["receipts"]:
        raise _Retained("verification_receipts_uncustodied")
    if _pending_refs_under(current, drive):
        raise _Retained("child_refs_pending")
    if _calls_revision(drive, task_id) != prepared["call_inventory_mtime_ns"]:
        raise _Retained("call_inventory_changed")  # The next pass re-arms retention outside the queue lock.
    from ouroboros.task_source_export import child_container_error_reason, child_container_stamp
    try:
        if child_container_stamp(drive, task_id) != prepared.get("container_stamp"):
            raise _Retained("child_container_changed")
    except (ValueError, OSError) as exc:
        raise _Retained(child_container_error_reason(exc)) from exc


def _require_not_live(task_ids: List[str], live: LiveProbe) -> None:
    """Every named occupant proven not live; a live or unknown one keeps the drive."""
    for task_id in task_ids:
        alive = live(task_id)
        if alive is not False:
            raise _Retained("liveness_unknown" if alive is None else "task_live")


# Retentions a later pass would meet again until an input of the settlement changes; the rest
# (a live or unknown owner, a busy lock, a closed generation, a race, an unreadable row, an
# I/O error) is attempted again on the next pass.
TRANSIENT_RETENTIONS = frozenset({"liveness_unknown", "task_live", "generation_closed", "custody_busy",
                                   "mailbox_busy", "store_busy", "canonical_changed", "drive_occupant_changed", "copy_source_in_use",
                                   "call_inventory_changed", "task_result_unreadable", "review_environment_held", "copy_records_unreadable", "copy_records_changed",
                                   "review_custody_active", "review_state_unreadable", "kept_service_capture_owed", "service_logs_uncustodied",
                                   "adoption_deferred", "child_container_changed"})


def settlement_basis(parent: pathlib.Path, task_id: str, task_dir: pathlib.Path, drive: pathlib.Path) -> list:
    """What a retained settlement's verdict was read from, cheaply: the canonical row's signature,
    the drive's, its store's (the database and its WAL log, where a commit lives until a
    checkpoint), its call inventory's and both mailboxes' identities, and the release that judged
    it. Any change makes the next pass attempt the drive again."""
    from ouroboros import __version__
    from ouroboros.store import log_identity
    from ouroboros.task_store import signature

    def identity(path: pathlib.Path) -> Any:
        try:
            stat = path.lstat()
        except OSError as exc:
            return type(exc).__name__
        return [stat.st_ino, stat.st_size, stat.st_mtime_ns]

    c_db = drive / _ARTIFACTS_DIR / task_id / "source_handles" / "sources.sqlite"
    return json.loads(json.dumps([
        signature(parent, task_id), identity(task_dir), identity(drive / "state" / "current.sqlite"),
        log_identity(drive / "state" / "current.sqlite"), identity(c_db), log_identity(c_db),
        identity(drive / "observability" / "calls" / task_id), identity(_mailbox_path(parent, task_id)),
        identity(_mailbox_path(drive, task_id)), str(__version__)], default=str))


def layout_basis(parent: pathlib.Path, base: pathlib.Path, days: int) -> Dict[str, Any]:
    """What can give a layout's lap work again, cheaply: the layout directory's identity (a drive
    added or removed moves its mtime), the published drive arrivals (``DRIVE_ARRIVALS``: when the
    directory moved together with them, the pass looks only at the drives published,
    ``arrived_drives``; a directory moved without one is a change nobody published, walked whole),
    the store's terminal-write counter (a task closing, or a closed task written again: the receipts
    a retained verdict waits on ride row writes; when it moved, the pass looks only at the rows
    written since, ``task_store.terminal_writes_since``), the server generation (one full lap per
    boot), the retention setting and the release that judged the last lap. A drive younger than
    retention is not here: its instant is kept beside the basis."""
    from ouroboros import __version__
    from ouroboros.maintenance_retirement import STARTUP
    from ouroboros.store import TERMINAL_WRITES, open_store

    try:
        info = base.lstat()
        directory: Any = [info.st_ino, info.st_mtime_ns]
    except OSError as exc:
        directory = type(exc).__name__
    with open_store(parent, write=False) as txn:
        terminal, startup, arrivals = txn.meta(TERMINAL_WRITES), txn.meta(STARTUP), txn.meta(DRIVE_ARRIVALS)
    return json.loads(json.dumps({"directory": directory, "terminal": terminal, "startup": startup,
                                  "arrivals": arrivals, "days": int(days), "release": str(__version__)}, default=str))


def record_drive_arrival(canonical: pathlib.Path, base: pathlib.Path, task_id: str) -> bool:
    """A drive creator's publication once its drive exists under the layout directory BASE: the
    layout's next lap looks at this drive alone instead of walking the layout (``layout_basis``,
    ``drive_pruning._prune_drives``). Best-effort, never the creator's failure and never its wait: a store
    that is absent (a root nothing imported yet), busy, migrating, retired or foreign takes no row,
    and the layout directory's moved mtime makes the next lap walk whole, as every lap did before the
    publication existed. The write spends no acquisition budget: a missed publication costs one whole
    walk, a wait would cost every task creation up to the store's. Returns whether it landed."""
    from ouroboros.store import acquisition_budget, open_store, probe

    tid = validate_task_id(task_id)
    try:
        if probe(canonical)[0] != "present":
            return False
        with acquisition_budget(0), open_store(canonical, write=True) as txn:
            txn.set_meta(DRIVE_ARRIVALS, int(txn.meta(DRIVE_ARRIVALS) or 0) + 1)
            txn.put_row(DRIVE_ARRIVALS, f"{base.name}/{tid}", {"layout": base.name, "task_id": tid})
        return True
    except (StoreError, OSError):  # StoreForeign (install_identity) is a StoreError
        log.debug("the arrival of drive %s under %s was not published", tid, base.name, exc_info=True)
        return False


def arrived_drives(parent: pathlib.Path, base: pathlib.Path) -> List[str]:
    """The drives published as arrived under BASE that no lap has looked at yet (``DRIVE_ARRIVALS`` rows,
    O(drives created since the last lap); the lap that looks at them forgets them, ``forget_arrivals``).
    Read after ``layout_basis``: a publication landing between the two reads is looked at now, and the
    next lap, seeing its count alone moved, finds nothing left to look at."""
    from ouroboros.store import open_store

    with open_store(parent, write=False) as txn:
        rows = txn.set_rows(DRIVE_ARRIVALS)
    return sorted({str(facts["task_id"]) for facts in rows.values()
                   if facts.get("layout") == base.name and facts.get("task_id")})


def forget_arrivals(txn: Any, base_name: str, task_ids: List[str]) -> None:
    """The lap looked at these published arrivals of the layout named BASE_NAME: their rows go, in the
    transaction that records the lap's facts."""
    for task_id in task_ids:
        txn.delete_row(DRIVE_ARRIVALS, f"{base_name}/{task_id}")


def rested_verdict(rested: Optional[Dict[str, Any]], parent: pathlib.Path, task_id: str, task_dir: pathlib.Path,
                   drive: pathlib.Path) -> Optional[Dict[str, Any]]:
    """A retained drive's durable verdict while nothing it was read from changed (``settlement_basis``):
    the pass skips it instead of copying and hashing an unproven custody again."""
    verdict = (rested or {}).get(task_id)
    return verdict if verdict is not None and verdict.get("basis") == settlement_basis(parent, task_id, task_dir, drive) else None


def forget_departed(rested: Optional[Dict[str, Any]], layout: str, names: List[str]) -> None:
    """Verdicts of drives that left a layout go with them."""
    for name in [key for key, verdict in (rested or {}).items() if verdict.get("layout") == layout and key not in names]:
        del rested[name]


def record_rest(rested: Optional[Dict[str, Any]], layout: str, parent: pathlib.Path, task_id: str,
                task_dir: pathlib.Path, drive: pathlib.Path, outcome: Dict[str, Any]) -> None:
    """Keep a retained drive's verdict; a removed, transiently retained or failed one owes another look."""
    if rested is None:
        return
    reason = str(outcome.get("reason") or "")
    if outcome["status"] == "removed" or reason in TRANSIENT_RETENTIONS or reason.startswith("custody_error"):
        rested.pop(task_id, None)
    else:
        rested[task_id] = {"layout": layout, "reason": reason, "basis": settlement_basis(parent, task_id, task_dir, drive)}


def settle_child_drive(canonical_root: Any, task_id: str, drive: Any, *, live: Optional[LiveProbe],
                       guard: Optional[Guard] = None, stop: Optional[Callable[[], bool]] = None,
                       admission_rollback: bool = False, report: Optional[Dict[str, Any]] = None,
                       owed: Any = None, adopt_budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The one decision to delete one of TASK's own execution drives; see the module docstring.

    ``live(task_id)`` is the caller's supervisor probe (True live, False proven not live,
    None unknown); without one nothing is deleted. ``guard()`` is the supervisor's
    ownership interlock (its queue lock, yielding False once the generation closed): the
    final census, probe and move happen inside it. ``stop()`` closes a maintenance
    generation between phases. ``admission_rollback`` additionally lets a never-started
    task's drive go without a settled row. Returns ``{"status": "removed" | "retained",
    "reason", "published"}`` and, given a prune ``report``, records a kept drive and Phase B's step seconds
    (``under_q_sec``, on the event of a pass that writes its ``headless_task_drive_prune`` event, never its job row). ``owed``: the pass's one
    read of the kept-output debts (``owed_declarations``) for the first gate; the move rechecks with its own.
    """
    canonical = pathlib.Path(canonical_root).resolve(strict=False)
    tid = validate_task_id(task_id)
    drive = pathlib.Path(drive).resolve(strict=False)
    base = drive.parent if drive.parent.name == tid and drive.name == "data" else drive
    outcome: Dict[str, Any] = {"status": "retained", "reason": "", "published": 0}
    under_q: List[float] = []  # Phase B's steps under the guard (rechecks, locks, move): the pass's ``under_q_sec``
    staging = canonical / _STAGING_DIR / f"{tid}-{uuid.uuid4().hex[:12]}"
    closed = stop or (lambda: False)
    try:
        if drive not in own_child_drives(canonical, tid):
            raise _Retained("not_own_drive")
        if live is None:
            raise _Retained("liveness_unknown")
        from ouroboros.review_state_custody import source_lending_hold
        from ouroboros.tools.kept_service_outputs import owed_output_hold
        from ouroboros.workspace_preflight import review_scratch_held
        if hold := ("review_environment_held" if review_scratch_held(canonical, drive) else source_lending_hold(
                canonical, drive) or ("kept_service_capture_owed" if owed_output_hold(canonical, base, owed=owed) else "")):
            raise _Retained(hold)
        occupants = _occupants(drive, tid)
        prepared = [_prepare_occupant(canonical, drive, occupant, live=live, staging=staging,
                                      admission_rollback=admission_rollback and occupant == tid, stop=closed,
                                      adopt_budget=adopt_budget)
                    for occupant in occupants]
        if closed():
            raise _Retained("generation_closed")
        _require_not_live([item["task_id"] for item in prepared], live)
        from ouroboros.tools.services import drive_service_logs_current, preserve_drive_service_logs
        with publication_fence(closed):
            logs = preserve_drive_service_logs(canonical, drive, occupants)
        if logs is None:
            raise _Retained("service_logs_uncustodied")
        with contextlib.ExitStack() as stack:  # Phase A: publication, per occupant, every write fenced
            stack.enter_context(publication_fence(closed))
            for item in prepared:
                if not stack.enter_context(task_custody_lock(canonical, item["task_id"])):
                    raise _Retained("custody_busy")
            for item in prepared:
                outcome["published"] += _secure_occupant(canonical, drive, item, closed)
        if hold := "generation_closed" if closed() else source_lending_hold(canonical, drive):
            raise _Retained(hold)  # read again after Phase A's long work: Phase B only compares the copy records with it
        # Phase A may have published custody onto the canonical row. Prepare the
        # supervisor's signed ownership read AFTER that publication, outside its
        # queue lock; Phase B still rejects any subsequent change or new owner.
        _require_not_live([item["task_id"] for item in prepared], live)
        with contextlib.ExitStack() as phase_b:  # Phase B: the move, under the guard
            allowed = phase_b.enter_context(guard() if guard is not None else contextlib.nullcontext(True))
            phase_b.callback(lambda: under_q.append(time.monotonic()))  # its last step ends as the guard is left
            under_q.append(time.monotonic())
            if not allowed:
                raise _Retained("generation_closed")
            if _occupants(drive, tid) != occupants:
                raise _Retained("drive_occupant_changed")
            if hold := ("review_environment_held" if review_scratch_held(canonical, drive) else
                        "kept_service_capture_owed" if owed_output_hold(canonical, base) else ""):
                raise _Retained(hold)
            _require_not_live([item["task_id"] for item in prepared], live)
            under_q.append(time.monotonic())
            with contextlib.ExitStack() as stack:
                for item in prepared:
                    if not stack.enter_context(task_custody_lock(canonical, item["task_id"],
                                                                 timeout_sec=_INTERLOCK_LOCK_TIMEOUT_SEC)):
                        raise _Retained("custody_busy")
                    if not stack.enter_context(task_mail_lock(canonical, item["task_id"],
                                                              timeout_sec=_INTERLOCK_LOCK_TIMEOUT_SEC)):
                        raise _Retained("mailbox_busy")
                if hold := ("generation_closed" if closed() else source_lending_hold(canonical, drive, forget=True)):
                    raise _Retained(hold)  # closed while the locks were awaited, or lent by a Continue under its owner's lock: no move
                for item in prepared:
                    _recheck_occupant(canonical, drive, item)
                under_q.append(time.monotonic())
                trash = canonical / _TRASH_DIR / f"{tid}-{uuid.uuid4().hex[:12]}"
                trash.parent.mkdir(parents=True, exist_ok=True)
                try:  # this pass itself read the drive's store; Windows moves no folder with an open file
                    close_connections_under(base)
                except StoreBusy as exc:
                    raise _Retained("store_busy") from exc
                if not drive_service_logs_current(drive, occupants, logs):
                    raise _Retained("service_logs_uncustodied")
                if closed():
                    raise _Retained("generation_closed")
                os.replace(base, trash)
        outcome.update(status="removed")  # the moved drive is deleted by the maintenance child (remove_custody_trash)
    except _Retained as retained:
        # A fenced write surfaces as its caller's own failure reason: a closed generation names the close.
        outcome["reason"] = "generation_closed" if closed() else str(retained)
    except StoreBusy:
        outcome["reason"] = "generation_closed" if closed() else "store_busy"
    except (OSError, ValueError, TimeoutError, StoreError, sqlite3.Error) as exc:
        outcome["reason"] = "generation_closed" if closed() else f"custody_error: {type(exc).__name__}"
        if not closed():
            log.warning("Child drive %s kept: custody could not be proven", drive, exc_info=True)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if report is not None and len(under_q) > 1:
        report.setdefault("under_q_sec", []).append({"task_id": tid, **{step: round(b - a, 3) for step, a, b in zip(
            ("rechecks", "locks", "move"), under_q, under_q[1:])}})
    if report is not None:
        if outcome["published"]:
            report.setdefault("custodied", []).append({"task_id": tid, "published": outcome["published"]})
        if outcome["status"] != "removed":
            kept = {"task_id": tid, "reason": outcome["reason"]}
            report.setdefault("skipped", []).append(kept)
            report.setdefault("custody_pending", []).append(kept)
    return outcome


def _remove_entry(entry: pathlib.Path) -> None:
    """A moved drive or a crashed settlement's staging goes whole: the removal grants owner write and
    list bits inside the tree (never through a link), so read-only folders do not strand it."""
    if entry.is_dir() and not entry.is_symlink():
        from ouroboros.force_remove import force_rmtree as _force_rmtree

        _force_rmtree(entry)
    else:
        entry.unlink(missing_ok=True)


def sweep_custody_leftovers(canonical_root: Any, *, min_age_sec: float = 3600.0) -> None:
    """Remove the staging a crashed settlement left behind (older than ``min_age_sec``, so a
    running settlement keeps its own); staging is a private copy, unserved and unreferenced. A release's
    entry ('+' in its name: a scratch record, the only one, or files the owner released, the only originals)
    is never swept: the next release pass publishes it (``payload_release.recover``) instead."""
    root = pathlib.Path(canonical_root) / _STAGING_DIR
    if not root.is_dir() or root.is_symlink():
        return
    for entry in root.iterdir():
        try:
            if "+" not in entry.name and time.time() - entry.lstat().st_mtime >= min_age_sec:
                _remove_entry(entry)
        except OSError:
            continue


def custody_trash_scan(canonical_root: Any) -> Tuple[List[Tuple[str, Optional[List[int]]]], bool]:
    """``(entries, complete)``: each listed name with its identity, and whether enumeration proved the
    names whole. An unreadable identity is ``None``: its name is still present. Only complete
    enumeration proves that a name not in the listing is gone."""
    root = pathlib.Path(canonical_root) / _TRASH_DIR
    entries: List[Tuple[str, Optional[List[int]]]] = []
    if root.is_symlink():
        return entries, False  # a denied listing is not a proved-empty one
    try:
        listing = os.scandir(root)
    except FileNotFoundError:
        return entries, True
    except NotADirectoryError:
        return entries, False
    with listing:
        for entry in listing:
            try:
                stat = os.lstat(entry.path)  # preserve the remover's identity, including on Windows
            except OSError:
                entries.append((entry.name, None))
            else:
                entries.append((entry.name, [stat.st_ino, stat.st_mtime_ns]))
    return entries, True


def custody_trash_entries(canonical_root: Any) -> List[Tuple[str, List[int]]]:
    """Readable ``(name, identity)`` pairs; callers that need absence evidence use the scan."""
    return [(name, identity) for name, identity in custody_trash_scan(canonical_root)[0] if identity is not None]


def remove_custody_trash(canonical_root: Any, *, stop: Optional[Callable[[], bool]] = None,
                         before_unlink: Optional[Callable[[pathlib.Path], None]] = None,
                         notify_retirement: bool = True,
                         listing: Optional[Dict[str, List[str]]] = None) -> Dict[str, Any]:
    """Delete the drives settlements moved aside: each was fully custodied before its move, and
    nothing serves or references it, so no age or liveness applies. The maintenance child runs this,
    off the serving process. Returns the count removed, stuck and held entries that survived
    (``name -> identity``; the child retries it at its next run, a changed identity makes the job due)
    and ``holds``. An entry goes only once its scratch is released and each record a producer's retention
    marker keeps (#2708) has moved into its own ``<id>+scratch-<token>/`` entry, held, re-read every run,
    as ``producer_retained`` (the marker's words, since it was written) until the marker is gone
    (``session_scratch.release_trash_entry``). A failed release or handoff, or a removal it survived, keeps
    the entry whole, its records included, as the hold ``removal_failed`` (its name and the failure).
    BEFORE_UNLINK(entry) is the caller's debt record: it runs before each unlink attempt, and a failure of it
    unlinks nothing more. NOTIFY_RETIREMENT (the default) schedules the removed sources' retirement here; the
    trash lane passes False because it books that same fact in the transaction that writes its row — one owner
    for one fact, while a direct caller keeps its own notification. LISTING, when given, is filled by this
    pass with ``initial`` (the whole enumeration before processing) and ``gone`` (the names already counted
    removed by this pass). A Stop ends processing, not the earlier enumeration. The report is unchanged."""
    from ouroboros.session_scratch import _trash_read_view, aggregate_holds, release_trash_entry
    from ouroboros.tools.kept_service_outputs import owed_declarations

    report: Dict[str, Any] = {"removed": 0, "stuck": {}, "holds": []}
    held: List[Any] = []
    root = pathlib.Path(canonical_root) / _TRASH_DIR
    owed = owed_declarations(canonical_root)  # one selection for the whole pass: every entry reads the same debts
    reads, members, live = _trash_read_view(canonical_root)
    try:
        if root.is_symlink():
            raise OSError(f"custody trash listing denied: {root} is a symlink")
        entries = list(root.iterdir())
    except FileNotFoundError:
        entries = []
    except NotADirectoryError:
        return report if notify_retirement else {**report, "incomplete": True}
    except OSError:
        if notify_retirement:
            raise
        log.warning("Custody trash listing incomplete", exc_info=True)
        return {**report, "incomplete": True}
    if listing is not None:
        listing.update(initial=[entry.name for entry in entries], gone=[])
    for entry in entries:
        if stop is not None and stop():
            break
        holding, failed = False, ""
        try:  # the scratch release and every retained record's handoff are the conditions of the removal
            holding, retained = release_trash_entry(canonical_root, entry, owed=owed, reads=reads, live=live, members=members)
        except Exception as exc:  # whatever failed, the entry and every record still in it wait
            failed = f"{entry.name}: {type(exc).__name__}"
            held += [(row["class"], row["example"], row["since"]) for row in getattr(exc, "retained", ())]
            log.warning("Custody trash entry %s kept: its scratch release did not complete", entry.name, exc_info=True)
        else:
            held += [(row["class"], row["example"], row["since"]) for row in retained]
            if not holding:
                if before_unlink is not None:
                    before_unlink(entry)  # outside the suppress: a failed debt record unlinks nothing
                with contextlib.suppress(OSError):
                    _remove_entry(entry)
        try:
            stat = entry.lstat()
            report.setdefault("held" if holding else "stuck", {})[entry.name] = [stat.st_ino, stat.st_mtime_ns]
            if not holding:
                held.append(("removal_failed", failed or f"{entry.name}: survived its removal", stat.st_mtime))
        except FileNotFoundError:
            report["removed"] += 1
            if listing is not None:
                listing["gone"].append(entry.name)
        except OSError as exc:
            report["stuck"][entry.name] = [type(exc).__name__]
            held.append(("removal_failed", f"{entry.name}: {type(exc).__name__}", None))
    report["holds"] = aggregate_holds(held)
    if report["removed"] and notify_retirement:  # the bytecode the removed sources left is owed to retirement now
        from ouroboros.maintenance_retirement import artifact_changed

        artifact_changed(canonical_root, immediate=True)
    return report

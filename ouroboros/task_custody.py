"""Custody of a task's own execution drives and unread mail (TZ-1 A, V10).

ONE coordinator decides whether a child execution drive may be deleted:
``settle_child_drive``. The drive prune (off the loop thread) and admission
rollback call it; nothing else removes a task's drive. A drive goes only when,
for EVERY occupant (a retry can share the drive), the supervisor proves no live
owner, ``drive_use`` clears the related work and process custody (except for
never-started rollback), the canonical row is settled with post-work closed, child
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
runs under the caller's ``guard`` (the queue lock that admission and assignment hold).
The fresh family proof, SQLite census and closing handles precede it. The census
must still attest the same execution-store evidence after its checkpoint. When other work
moved something under that proof (``drive_use.Overtaken``), the guard and every lock are left
and proof and Phase B are taken again (``drive_use.MOVE_PROOFS`` in all). Custody
and mail locks protect the occupant and Continue's loans; an addressed store
barrier protects the family's rows, a Continue's claim among them, through the
rename, and no lock of another task's is awaited for it. Nothing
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
from functools import partial
from typing import Any, Callable, ContextManager, Dict, Iterator, List, Optional, Tuple

from ouroboros.task_results import load_task_result, validate_task_id, write_task_result
from ouroboros.utils import utc_now_iso
from ouroboros.owner_mailbox import _mailbox_path, _MAILBOX_DIR as _OWNER_MAILBOX_DIR
from ouroboros.question_answers import mail_store_key, mail_stores, settle_quiz_mailbox_receipts
from ouroboros.unanswered_owner_mail import owner_words_closed
from ouroboros.store import (
    StoreBusy, StoreError, WalIndexRefused, acquisition_budget, prepare_store_move, store_path,
)
from ouroboros.confined_files import lexical_relative, physical_path
from ouroboros.workspace_capture_result import (
    capture_reservations, copied_replica_addresses, current_capture_matches, history_matches_bytes, rebuild_artifact_bundle,
    relocated_capture_rows, restored_store_spellings,
)

log = logging.getLogger(__name__)

HEADLESS_TASKS_DIR = pathlib.Path("state") / "headless_tasks"
TASK_DRIVES_DIR = pathlib.Path("task_drives")
_ARTIFACTS_DIR = pathlib.Path("task_results") / "artifacts"
_MAILBOX_DIR = pathlib.Path(_OWNER_MAILBOX_DIR)
# Custody trash and abandoned staging are removed by their retirement owner; the names stay importable here.
from ouroboros.maintenance_retirement import (  # noqa: F401
    _STAGING_DIR, _TRASH_DIR, custody_trash_entries, custody_trash_scan, remove_custody_trash,
    sweep_custody_leftovers,
)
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
                     strict: bool = False, spellings=()) -> List[pathlib.Path]:
    """Discover the task's existing child drives; never create or widen those layouts.

    For the HTTP artifact view, filter by the canonical ``store_row`` before opening
    directories: scratch existence alone does not authorize a SQLite read.
    Without ``store_row``, discover existing layouts. In strict mode, failure to
    open a real directory raises rather than treating it as absent.
    """
    from ouroboros.confined_files import confined_directory, real_directory, root_spellings

    spellings = spellings or (root_spellings(canonical_root) if store_row is None else restored_store_spellings(canonical_root))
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


def _unread_mail_line(entry: Dict[str, Any], *, preview_chars: int, program: bool) -> str:
    """An automatic unread-mail notice is not an exact source reader."""
    from ouroboros.dialogue_provenance import author_words, declared_author, late_program_locator
    from ouroboros.presence_message_facts import forwarded_by

    theirs = (entry.get("kind") or "owner_text") in OWNER_MAIL_KINDS
    source = str(entry.get("source_task_id") or (f"{forwarded_by(entry)}owner" if theirs else "not recorded"))
    if program:
        note = entry["agent_note"] if isinstance(entry.get("agent_note"), dict) else {}
        address = str(note.get("row_address") or "").strip()
        if note.get("late_result") is True or note.get("late_report_ref") or note.get("late_result_origin"):
            return "- " + late_program_locator(address)
        source = author_words(declared_author(note, "author") or {"label": "not recorded"})
        if address:
            source += f"; source {address}"
    text = str(entry.get("text") or "")
    extra = f" [... {len(text) - preview_chars} more chars]" if len(text) > preview_chars else ""
    return f"- {entry.get('ts') or '?'} {entry.get('kind') or 'owner_text'} from {source}: {text[:preview_chars]}{extra}"


def unread_mail_notice(custody: Any, *, preview_chars: int = 300, limit: int = 10) -> str:
    """One bounded host line naming the unread mail a result holds and where its exact rows are."""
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
        shown.append(_unread_mail_line(entry, preview_chars=preview_chars, program=entry.get("provenance") == PROVENANCE_AGENT_NOTE))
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
                        stop: Optional[Callable[[], bool]] = None, bridge: Any = None, lane: bool = False) -> bool:
    """Unlink one mailbox, its acks and any intake fact beside them only once the task is settled with post-work and
    input copy closed (``owner_mailbox.settled_mailbox_cleanup_allowed``) and the canonical row durably holds every
    owner row (acknowledged ones included), every unread row AND a verified canonical projection of every input-bearing
    row's attachments (a drive's acknowledged inputs are carried through ``promote_owner_attachments`` first). Carrying
    or re-verifying inputs copies and hashes under the custody lock, so ``carry_inputs=False`` (the loop thread's
    task-done seam) keeps such a mailbox for the off-loop sweep or the drive settlement. ``stop()`` is the off-loop
    generation's close, fenced over every copy and asked again after each lock wait, at the row commit and before the
    unlinks: a close keeps the mailbox. A no-op retry rewrites nothing. Before the unlink it settles the words the turn left
    unanswered (``unanswered_owner_mail``), keeping the mailbox when the journal declines a receipt or a witness is
    unreadable now, while one of the turn's own accepted answers may still be queued for the consumer or inside its
    dispatch (the lane's own settlement too), and — off the event lane (``lane=False``, the default) — while its
    producer is not proven past or this process does not serve the live queue (a maintenance child, a worker: the
    server's sweep or drive settlement repeats it); ``bridge`` is the live bus a caller holds for those receipts —
    the task-done seam's or the server sweep's own — the split-drive settlements pass none (durable only). Returns
    whether the mailbox and its intake fact are gone, never a
    fact that stayed."""
    from ouroboros.owner_mailbox import promote_owner_attachments, retire_intake, settled_mailbox_cleanup_allowed
    from ouroboros.unanswered_owner_mail import producer_may_send, settle_unanswered_owner_words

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
            # Read ahead of the mail lock (and outside custody): Phase B takes Q before both.
            may_send = None if lane else producer_may_send(task_id)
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
                        current = load_task_result(canonical, task_id, strict=True) or {}
                        if mail_fields(current):
                            return False  # rows landed since the closure, or inputs are owed: the next call carries them
                    if settle_unanswered_owner_words(canonical, task_id, bridge=bridge, lane=lane,
                                                     may_send=may_send, result=current) is None:
                        return False  # a receipt the journal declined, or an answer not proven past: the mailbox stays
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
                          basis: Optional[tuple] = None, closed: Optional[Callable[[], bool]] = None) -> None:
    """Same-status write of the custody fields ``fields_for(CURRENT)`` yields for the row-locked CURRENT (never a row
    read earlier): a changed attempt basis aborts, a generation ``closed()`` at the commit retains, and a covered
    projection writes nothing: no timestamp churn. No swarm receipt reads these fields (``repair_open_receipt``)."""
    wrote = [False]  # the projector's last run produced a patch (the store may run it more than once for one write)
    def project(current: Dict[str, Any], _incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        wrote[0] = False
        if closed is not None and closed():
            raise _Retained("generation_closed")  # re-asked at the commit itself, not only before the walk
        if not current or (basis is not None and attempt_basis(current) != basis):
            return None
        patch = {key: value for key, value in fields_for(current).items() if current.get(key) != value}
        wrote[0] = bool(patch)
        return {**patch, "status": current["status"]} if patch else None

    write_task_result(canonical_root, task_id, str(observed.get("status") or ""), _field_projector=project,
                      strict_existing_dict=True, _refresh_swarm_receipt=False)
    if wrote[0]:
        from ouroboros.swarm_receipt import repair_open_receipt
        repair_open_receipt(canonical_root, task_id)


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
    """Project canonical and own-child records, registrations (even without files), and unmeasured stat listings.
    Per relpath, identity ranks immutable capture > measured record > listing; conflicts yield ``status: failed``.
    Canonical returns and history exclude child namesakes; canonical history takes identity precedence.
    Prefer the canonical listed location, then a child listing, else the identity's recorded path.
    No hashing, copying or registration.
    """
    from ouroboros.artifacts import collect_task_artifact_records, merge_artifact_records
    from ouroboros.confined_files import confined_directory, read_confined_json
    from ouroboros.delegate_folder_results import RESULT_KIND

    stores = task_artifact_stores(canonical_root, task_id)
    spellings = restored_store_spellings(canonical_root)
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
        except OSError as exc:  # neither a linked placement nor an index can serve bytes
            if index == 0 and row.get("kind") == "workspace_capture_history":
                if row.get("status") in (None, "ready"):
                    row["status"] = "missing" if isinstance(exc, FileNotFoundError) else "unavailable"
            elif isinstance(exc, WalIndexRefused) or exc.errno in {errno.ELOOP, errno.EMLINK, errno.ENOTDIR}:
                return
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
        if any(index == 0 and row.get("kind") in {RESULT_KIND, "workspace_capture_history"} for index, row in placed):
            placed = [(index, row) for index, row in placed if index == 0]
        identity = max(placed, key=lambda item: (item[0] == 0 and item[1].get("kind") == "workspace_capture_history",
                                                _identity_rank(item[1])))[1]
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


def _store_occupants(drive: pathlib.Path, *, rollback_for: str = "") -> List[str]:
    from ouroboros.task_store import task_ids

    if rollback_for and load_task_result(drive, rollback_for, strict=True):
        raise _Retained("admission_rollback_evidence")
    try:
        return task_ids(drive)
    except StoreBusy:
        raise
    except StoreError as exc:
        raise _Retained("drive_occupant_unknown") from exc


def _occupants(drive: pathlib.Path, task_id: str, *, stored: Optional[List[str]] = None) -> List[str]:
    """Every task whose result, store or mailbox lives in DRIVE (a timeout retry keeps the
    original drive); a name that is not a task id retains the drive."""
    ids = {task_id, *(_store_occupants(drive) if stored is None else stored)}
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


def drive_use_observation(probe, drive: pathlib.Path, task_id: str):
    """Observe the drive with its actual occupants, including physical retries sharing it."""
    from ouroboros.drive_use import Use

    try:
        return probe.observe(drive, _occupants(drive, task_id))
    except _Retained as exc:
        return Use(reason=str(exc))
    except StoreBusy:
        return Use(reason="store_busy")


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


def _obligations(source: pathlib.Path, current: Dict[str, Any], child: Dict[str, Any], spellings) -> Dict[str, Dict[str, Any]]:
    """Derive child-store obligations by relpath from registrations and both result rows, not the file listing.
    Keep the highest-ranked claim; refuse conflicting identities if either is immutable.
    """
    recorded: Dict[str, Dict[str, Any]] = {}
    registrations = [{**row, "path": str(source / name)} for name, row in _registrations(source).items()] \
        if source.is_dir() else []
    rows = [*registrations, *(child.get("artifacts") or []), *(current.get("artifacts") or [])]
    for row in rows:
        rel = lexical_relative(source, row.get("path"), spellings) if isinstance(row, dict) else ""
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
                      child: Dict[str, Any], staging: pathlib.Path, *, spellings=()) -> List[Dict[str, Any]]:
    """Stage uncustodied obligations as ``{rel, row?, staged?, dest_identity}``; no served writes.
    ``row`` is None for unrecorded files. Missing, unreadable or mismatched bytes retain the drive."""
    from ouroboros.artifacts import copy_artifact_file, stream_artifact_file
    from ouroboros.payload_release_state import task_release_state
    source, target = drive / _ARTIFACTS_DIR / task_id, canonical / _ARTIFACTS_DIR / task_id
    listed = _listed(source)
    spellings = spellings or restored_store_spellings(canonical)
    recorded = _obligations(source, current, child, spellings)
    if target.resolve(strict=False) != target:
        raise _Retained("canonical_store_unsafe")
    releases = task_release_state(current, target)
    earlier = capture_reservations(target, current, spellings)
    replica_addresses = copied_replica_addresses(source, target, current, child, spellings)
    plan: List[Dict[str, Any]] = []

    def keep_copy(rel, row, observed):
        address, history = earlier(rel)
        if history is not None and not history_matches_bytes(history, observed):
            return False
        # Exact history already has its row; only recheck the destination under custody.
        plan.append({"rel": address or rel, "row": {**row, **observed} if row is not None and history is None else None,
                     "dest_identity": _identity(target / (address or rel))})
        return True

    for rel in sorted(set(recorded) | set(listed)):
        row, address = recorded.get(rel), replica_addresses.get(rel, rel)
        dest = target / address
        reserved, prior = earlier(address)
        collision_base = target / reserved if reserved else dest
        if dest.parent.resolve(strict=False) != dest.parent or dest.is_symlink():
            raise _Retained("canonical_store_unsafe")  # a linked component would redirect the write
        try:
            address = releases.address(address)
            if address in releases.pending:
                raise _Retained("payload_release_pending")
            if row is not None and rel not in replica_addresses and releases.collision(source / rel, dest, row):
                continue  # the canonical row already carries this identity; preserve its accepted metadata
        except OSError as exc:
            raise _Retained(str(exc)) from exc
        expected = row if rel in replica_addresses or (row or {}).get("immutable") else None
        if address in releases.released:
            # Receipt-matching bytes keep the row, never republish the file; else the collision path below.
            if (expected := releases.released_source(listed, rel, address, row, dest, plan)) is None:
                continue
        elif expected is not None:
            if not (isinstance(expected.get("size"), int) and expected.get("sha256")):
                raise _Retained("artifact_identity_incomplete")
            held = releases.held_copy(expected, collision_base, prior)
            alias = "" if held or prior or rel in replica_addresses else releases.copied_collision(source / rel, dest, expected)
            if (held or alias) and keep_copy(held or alias, None if alias else row, expected):
                continue
        elif rel not in listed:
            # The canonical copy may supersede a stale child path, not a contradictory child claim.
            saved = releases.canonical_rows.get(address)
            if (reserved and not current_capture_matches(prior, saved or {})) or not saved or not saved.get("sha256") or _verified(dest, saved) is None \
                    or (row and row.get("sha256") and row["sha256"] != saved["sha256"]):
                raise _Retained("artifact_source_missing")
            continue
        else:
            try:
                observed = stream_artifact_file(listed[rel])  # the child's bytes NOW, whatever any record says
                candidate = _collision(collision_base, observed["sha256"]) if reserved and not current_capture_matches(prior, observed) else collision_base
                candidate_rel = releases.address(store_relpath(target, candidate))
            except OSError as exc:
                raise _Retained("child_artifact_store_unreadable") from exc
            if (candidate_rel not in releases.positions and _verified(candidate, observed) is not None
                    and keep_copy(candidate_rel, row, observed)):
                continue
        if rel not in listed:
            raise _Retained("artifact_source_missing")
        staged = staging / str(len(plan))
        staged.parent.mkdir(parents=True, exist_ok=True)
        try:
            measured = copy_artifact_file(listed[rel], staged, expected=expected)
        except OSError as exc:
            raise _Retained("artifact_source_mismatch" if expected is not None else "child_artifact_store_unreadable") from exc
        if current_capture_matches(prior, measured) and releases.address(reserved) not in releases.positions:
            plan.append({"rel": reserved, "row": None, "staged": staged, "dest_identity": None})  # absent current slot only
            continue
        if reserved or address in releases.released or os.path.lexists(dest):  # historical absence also owns its name
            beside = _collision(collision_base, measured["sha256"])
            beside_rel = releases.address(store_relpath(target, beside))
            if beside_rel in releases.pending:
                raise _Retained("payload_release_pending")
            if releases.released_beside(beside_rel, measured, row, beside, staged, plan):
                continue
            if earlier(beside_rel)[0] or os.path.lexists(beside):
                if _verified(beside, measured) is None or not keep_copy(beside_rel, row, measured):
                    raise _Retained("artifact_identity_conflict")
                staged.unlink(missing_ok=True)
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


def _custody_fields(current: Dict[str, Any], source: pathlib.Path, rows: List[Dict[str, Any]], spellings=()) -> Dict[str, Any]:
    """Rebase file custody, not capture authority; the bundle re-derives from the resulting rows."""
    from ouroboros.artifacts import merge_artifact_records

    artifacts = merge_artifact_records(*relocated_capture_rows(current, source, rows, spellings))
    if artifacts != (current.get("artifacts") or []):
        return {"artifacts": artifacts, "artifact_bundle": rebuild_artifact_bundle({**current, "artifacts": artifacts})}
    return {}


def _verify_readback(row: Dict[str, Any], source: pathlib.Path, rows: List[Dict[str, Any]], spellings) -> None:
    listed = {(physical_path(spellings, item.get("path")), item.get("sha256")) for item in row.get("artifacts") or [] if isinstance(item, dict)}
    if any((pathlib.Path(item["path"]), item.get("sha256")) not in listed for item in rows):
        raise _Retained("canonical_listing_missing")
    if any(lexical_relative(source, item.get("path"), spellings) for item in row.get("artifacts") or [] if isinstance(item, dict)):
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


def _rollback_without_launch(row: Dict[str, Any]) -> bool:
    return (not row.get("started_at") and row.get("task_attempt") is None
            and row.get("admitted_dispatch_attempt") is None and row.get("admitted_dispatch") in (None, "", "none"))


def _prepare_occupant(canonical: pathlib.Path, drive: pathlib.Path, task_id: str, *, live: LiveProbe,
                      staging: pathlib.Path, admission_rollback: bool, stop=None, spellings,
                      adopt_budget: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Everything outside the locks: liveness, durable settledness, copy-back, pending refs and
    private staging; nothing served is written. Raises ``_Retained``."""
    from ouroboros.owner_mailbox import settled_mailbox_cleanup_allowed
    from ouroboros.task_results import cancellation_blocks_child_result

    _require_not_live([task_id], live)
    try:
        if admission_rollback:
            current, stamp = load_task_result(canonical, task_id, strict=True, signed=True)
        else:
            current, stamp = load_task_result(canonical, task_id, strict=True), None
        current = current or {}
        child = load_task_result(drive, task_id, strict=True) or {}
    except (OSError, ValueError, StoreError) as exc:
        raise _Retained("task_result_unreadable") from exc
    status = str(current.get("status") or "")
    if isinstance(current.get("owner_keep"), dict):
        raise _Retained("owner_keep")
    token = current.get("_admission_refusal_token")
    refused = (status == "failed" and current.get("admission_outcome") == "never_admitted"
               and isinstance(token, str) and bool(token.strip()) and stamp is not None)
    if admission_rollback and not child and _rollback_without_launch(current) and (refused or status in {"", "scheduled"}):
        return {"task_id": task_id, "current": current, "plan": [], "rollback": True, "live": live,
                "refusal_stamp": stamp if refused else None, "refusal_token": token if refused else None,
                "basis": attempt_basis(current), "revision": custody_revision(current)}
    if status not in _SETTLED:
        raise _Retained("canonical_not_settled")  # only the DURABLE row settles; a projection is not custody
    if not settled_mailbox_cleanup_allowed(current):
        raise _Retained("post_work_open")
    if not owner_words_closed(canonical, task_id, getattr(live, "words", None), result=current):
        raise _Retained("owner_receipt_owed")  # a declined receipt of words the turn left unanswered: the next pass
    cancelled = cancellation_blocks_child_result(current)
    if str(child.get("status") or "") in _SETTLED and not cancelled and not _copied_back(drive, current):
        from ouroboros.workspace_residual import try_adopt_unadopted_drive
        adopt_res = try_adopt_unadopted_drive(spellings[1 if len(spellings) > 1 else 0], drive, task_id, stop=stop, budget=adopt_budget)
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
    plan = _child_store_plan(canonical, drive, task_id, current, child, staging / task_id, spellings=spellings)
    return {"task_id": task_id, "current": current, "plan": plan, "basis": attempt_basis(current), "live": live,
            "revision": custody_revision(current), "call_inventory_mtime_ns": calls}


def _calls_revision(drive: pathlib.Path, task_id: str) -> Optional[int]:
    """THIS drive's call inventory revision (its calls folder's mtime), None when it has none. The
    row's recorded revision may be another drive's: a task can own a helper and a direct drive."""
    from ouroboros.observability import call_inventory_mtime, call_manifest_directory

    return call_inventory_mtime(call_manifest_directory(drive, task_id))


def _receipts_identity(drive: pathlib.Path, task_id: str) -> Optional[tuple]:
    from ouroboros.outcome_receipt_store import verification_receipts_path

    return _identity(verification_receipts_path(drive, task_id))


def _secure_occupant(canonical: pathlib.Path, drive: pathlib.Path, prepared: Dict[str, Any],
                     closed: Callable[[], bool], spellings) -> int:
    """Phase A, under the occupant's custody lock: re-check the row, union receipts, carry the
    input closure and raw QA, publish, write once from the row-locked CURRENT and verify the
    re-read row; ``closed()`` is re-asked before each of those effects. Records the revision
    Phase B must still see. Returns files published."""
    from ouroboros.history_retention import raw_evidence_custodied, retry_recovery_memory_export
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
        return {**_custody_fields(row, source, published, spellings), **_mail_fields(row, rows, prepared["inputs"]),
                **_owner_mail_fields(row, owner_capture), **prepared["input_fields"]}

    settle_quiz_mailbox_receipts(canonical, task_id, drive, lock=True)
    _write_custody_fields(canonical, task_id, current, fields_for, basis=prepared["basis"], closed=closed)
    readback = load_task_result(canonical, task_id, strict=True) or {}
    if attempt_basis(readback) != prepared["basis"]:
        raise _Retained("canonical_changed")
    _verify_readback(readback, source, published, spellings)
    if _owner_mail_fields(readback, owner_capture) or _mail_fields(readback, rows, prepared["inputs"]):
        raise _Retained("unread_mailbox_uncustodied")
    if any(readback.get(key) != value for key, value in prepared["input_fields"].items()):
        raise _Retained("inputs_uncustodied")
    if _pending_refs_under(readback, drive):
        raise _Retained("child_refs_pending")
    prepared["revision_after"] = custody_revision(retry_recovery_memory_export(canonical, drive, readback, spellings))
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
        if (rows or not _rollback_without_launch(current) or prepared["refusal_stamp"] is not None and (
                current.get("admission_outcome") != "never_admitted"
                or current.get("_admission_refusal_token") != prepared["refusal_token"])):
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
TRANSIENT_RETENTIONS = frozenset({"liveness_unknown", "task_live", "generation_closed", "custody_busy", "memory_export_pending",
                                   "mailbox_busy", "store_busy", "canonical_changed", "drive_occupant_changed", "copy_source_in_use",
                                   "call_inventory_changed", "task_result_unreadable", "review_environment_held", "copy_records_unreadable", "copy_records_changed",
                                   "review_custody_active", "review_state_unreadable", "kept_service_capture_owed", "service_logs_uncustodied",
                                   "adoption_deferred", "child_container_changed", "owner_receipt_owed"})


def settlement_basis(parent: pathlib.Path, task_id: str, task_dir: pathlib.Path, drive: pathlib.Path) -> list:
    """What a retained settlement's verdict was read from, cheaply: the canonical row's signature,
    the drive's, its store's (the database and its WAL log, where a commit lives until a
    checkpoint), its call inventory's and both mailboxes' identities, and the release that judged
    it. Any change makes the next pass attempt the drive again."""
    from ouroboros import __version__
    from ouroboros.observability import call_manifest_directory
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
        identity(call_manifest_directory(drive, task_id)), identity(_mailbox_path(parent, task_id)),
        identity(_mailbox_path(drive, task_id)), str(__version__)], default=str))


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
    from ouroboros.drive_use import HOLDS

    reason = str(outcome.get("reason") or "")
    if outcome["status"] == "removed" or reason in TRANSIENT_RETENTIONS or reason in HOLDS or reason.startswith("custody_error"):
        rested.pop(task_id, None)
    else:
        rested[task_id] = {"layout": layout, "reason": reason, "basis": settlement_basis(parent, task_id, task_dir, drive)}


def settle_child_drive(canonical_root: Any, task_id: str, drive: Any, *, live: Optional[LiveProbe],
                       guard: Optional[Guard] = None, stop: Optional[Callable[[], bool]] = None,
                       admission_rollback: bool = False, report: Optional[Dict[str, Any]] = None,
                       owed: Any = None, adopt_budget: Optional[Dict[str, Any]] = None,
                       use: Any = None, related_cutoff: Optional[float] = None) -> Dict[str, Any]:
    """The one decision to delete one of TASK's own execution drives; see the module docstring.

    ``live(task_id)`` is the caller's supervisor probe (True live, False proven not live, None unknown); without one
    nothing is deleted. ``guard()`` is the supervisor's ownership interlock (its queue lock, yielding False once the
    generation closed): file census, addressed rechecks and rename under it; database prep and process reads off it.
    ``stop()`` closes a maintenance generation between phases. ``admission_rollback`` excepts one never-started occupant.
    Returns ``{"status": "removed" | "retained", "reason", "published"}``, plus ``detail`` ``drive_use.SHARED_MOVED`` when
    the installation-wide process carriers overtook the last proof it may take (``drive_use.renewed``). A prune
    ``report`` also gets a kept drive, the moved entry (``trash``) and step seconds (``under_q_sec`` per entry of the
    guard, ``move_phases_sec``, in the ``headless_task_drive_prune`` event, not the job row). ``owed``: the pass's one read
    of the kept-output debts (``owed_declarations``) for the first gate; the move rechecks with its own.
    ``use`` is the pass's selection cache; ``related_cutoff`` still applies to the family's fresh end time.
    """
    spellings = restored_store_spellings(canonical_root)
    canonical = spellings[0]
    tid = validate_task_id(task_id)
    from ouroboros import drive_use

    drive = pathlib.Path(drive).resolve(strict=False)
    base = drive.parent if drive.parent.name == tid and drive.name == "data" else drive
    outcome: Dict[str, Any] = {"status": "retained", "reason": "", "published": 0}
    under_q: List[List[float]] = []  # per entry of the guard, Phase B's steps under it (rechecks, locks, move)
    phases: Dict[str, float] = {}
    staging = canonical / _STAGING_DIR / f"{tid}-{uuid.uuid4().hex[:12]}"
    closed = stop or (lambda: False)

    @contextlib.contextmanager
    def measured(phase: str) -> Iterator[None]:
        began = time.monotonic()
        try:
            yield
        finally:
            phases[phase] = phases.get(phase, 0.0) + (time.monotonic() - began)

    try:
        if drive not in own_child_drives(canonical, tid):
            raise _Retained("not_own_drive")
        if live is None:
            raise _Retained("liveness_unknown")
        drive_identity = (_identity(base), _identity(drive))
        from ouroboros.review_state_custody import source_lending_hold
        from ouroboros.tools.kept_service_outputs import owed_output_hold
        from ouroboros.workspace_preflight import review_scratch_held
        if hold := ("review_environment_held" if review_scratch_held(canonical, drive) else source_lending_hold(
                canonical, drive) or ("kept_service_capture_owed" if owed_output_hold(canonical, base, owed=owed) else "")):
            raise _Retained(hold)
        occupants = _occupants(drive, tid)
        selection = use or drive_use.DriveUse(canonical, live, before_publish=True, stop=closed)

        def prepare(occupant, *, rollback=False):
            return _prepare_occupant(canonical, drive, occupant, live=live, staging=staging,
                                     admission_rollback=rollback, stop=closed, spellings=spellings,
                                     adopt_budget=adopt_budget)

        prepared = [prepare(tid, rollback=True)] if admission_rollback and occupants == [tid] else []
        rollback = tid if prepared and prepared[0].get("rollback") else ""
        if not rollback and (hold := selection.observe(drive, occupants).reason):
            if hold in (drive_use.RELATED_ACTIVE, drive_use.OPEN_START_UNANSWERED):
                _require_not_live(occupants, live)  # name a live occupant as such, not as its relative
            raise _Retained(hold)
        if not prepared:
            prepared = [prepare(occupant) for occupant in occupants]
        if closed():
            raise _Retained("generation_closed")
        _require_not_live(occupants, live)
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
                outcome["published"] += _secure_occupant(canonical, drive, item, closed, spellings)
        if closed():
            raise _Retained("generation_closed")
        # Phase A may have secured a late owner row: close its unanswered words before any observation the move carries into Q.
        for item in prepared:
            if not owner_words_closed(canonical, item["task_id"], getattr(live, "words", None)):
                raise _Retained("owner_receipt_owed")  # a receipt or a lane-held answer is still owed: the next pass
        refusal = prepared[0].get("refusal_stamp") if rollback else None

        def proven_move() -> None:
            probe = selection.for_move() if not rollback or refusal is not None else None
            if probe is None:
                proof = drive_use.Use()
            elif refusal is not None:
                proof = probe.observe_refusal(drive, tid, refusal)
            else:
                proof = probe.observe(drive, occupants)
            if proof.reason:
                raise _Retained(proof.reason)
            if related_cutoff is not None and proof.related and proof.ended > related_cutoff:
                raise _Retained("canonical_changed")  # the next selection records the new retention instant
            if hold := source_lending_hold(canonical, drive):
                raise _Retained(hold)  # read again as late as it may be: Phase B only compares the copy records with it
            _require_not_live(occupants, live)  # latest single-use reads for the Phase B supervisor probe
            with contextlib.ExitStack() as phase_b:
                if closed():
                    raise _Retained("generation_closed")
                phase_b.enter_context(getattr(live, "drained", contextlib.nullcontext)(base))  # the serving process's handles there
                trash = canonical / _TRASH_DIR / f"{tid}-{uuid.uuid4().hex[:12]}"
                with measured("trash_mkdir"):
                    trash.parent.mkdir(parents=True, exist_ok=True)
                database = store_path(drive)
                census = partial(_store_occupants, drive, rollback_for=rollback)

                def checked_census():
                    stored = census()
                    if probe is not None and (hold := drive_use.execution_store_hold(drive, occupants, proof)):
                        raise _Retained(hold)
                    return stored

                stamp, stored, recheck_store = phase_b.enter_context(
                    prepare_store_move(base, database, checked_census, measure=measured))
                with measured("interlock_wait"):
                    allowed = phase_b.enter_context(guard() if guard is not None else contextlib.nullcontext(True))
                under_q.append(marks := [time.monotonic()])
                phase_b.callback(lambda marks=marks: marks.append(time.monotonic()))  # its last step ends as the guard is left
                phase_b.enter_context(acquisition_budget(0))
                if not allowed:
                    raise _Retained("generation_closed")
                # A store absent during preparation must still prove empty (legacy import and
                # quarantine checks); the move fence refuses a file-backed lease if one appeared.
                if _occupants(drive, tid, stored=stored if stamp is not None else census()) != occupants:
                    raise _Retained("drive_occupant_changed")
                if hold := ("review_environment_held" if review_scratch_held(canonical, drive) else
                            "kept_service_capture_owed" if owed_output_hold(canonical, base) else ""):
                    raise _Retained(hold)
                _require_not_live(occupants, live)
                marks.append(time.monotonic())
                with contextlib.ExitStack() as stack:
                    for occupant in occupants:
                        if not stack.enter_context(task_custody_lock(canonical, occupant, timeout_sec=_INTERLOCK_LOCK_TIMEOUT_SEC)):
                            raise _Retained("custody_busy")
                    for occupant in occupants:
                        if not stack.enter_context(task_mail_lock(canonical, occupant, timeout_sec=_INTERLOCK_LOCK_TIMEOUT_SEC)):
                            raise _Retained("mailbox_busy")
                    if hold := ("generation_closed" if closed() else source_lending_hold(canonical, drive, forget=True)):
                        raise (drive_use.Overtaken if hold == "copy_records_changed" else _Retained)(hold)  # or closed, or lent, meanwhile
                    for item in prepared:
                        _recheck_occupant(canonical, drive, item)
                    marks.append(time.monotonic())
                    with measured("service_logs_recheck"):
                        if not drive_service_logs_current(drive, occupants, logs):
                            raise _Retained("service_logs_uncustodied")
                    stands = lambda: recheck_store() == stamp and (_identity(base), _identity(drive)) == drive_identity
                    with measured("store_stamp_recheck"):
                        if not stands():
                            raise _Retained("drive_occupant_changed")
                        if probe is not None and (hold := probe.sources_changed(proof)):
                            raise (drive_use.Overtaken if hold == drive_use.SHARED_MOVED else _Retained)(hold)
                    if probe is not None:  # last: no writer of the canonical store waits while a large family's files are compared
                        if hold := probe.recheck(proof, stack.enter_context(drive_use.barrier(canonical))):
                            raise _Retained(hold)
                    goes_on = getattr(live, "goes_on", lambda: not closed())  # asked of the serving process, where the pass runs apart
                    if not goes_on() or not stands():  # the drive itself once more, after the rows
                        raise _Retained("generation_closed" if closed() else "drive_occupant_changed")
                    with measured("rename"):
                        os.replace(base, trash)
                    if report is not None and "trash" in report:  # at the move: whatever fails later, the drive is this entry
                        report["trash"][tid] = trash.name

        drive_use.renewed(proven_move)
        outcome.update(status="removed")  # the moved drive is deleted by the maintenance child (remove_custody_trash)
    except (_Retained, drive_use.Overtaken) as retained:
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
    if outcome["reason"] == drive_use.SHARED_MOVED:  # only shared carriers moved under the reads and proofs this move took
        outcome.update(reason=drive_use.PROCESS_PENDING, detail=drive_use.SHARED_MOVED)
    if report is not None:
        for marks in under_q:
            report.setdefault("under_q_sec", []).append({"task_id": tid, **{step: round(b - a, 3) for step, a, b in zip(
                ("rechecks", "locks", "move"), marks, marks[1:])}})
        if phases:
            report.setdefault("move_phases_sec", []).append({"task_id": tid, **{k: round(v, 3) for k, v in phases.items()}})
        if outcome["published"]:
            report.setdefault("custodied", []).append({"task_id": tid, "published": outcome["published"]})
        if outcome["status"] != "removed":
            for rows in ("skipped", "custody_pending"):
                report.setdefault(rows, []).append({"task_id": tid, **{key: outcome[key] for key in ("reason", "detail") if key in outcome}})
    return outcome

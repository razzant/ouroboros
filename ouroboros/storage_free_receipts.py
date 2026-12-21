"""Recent, request-addressed Free replies and the Dashboard's last-request maintenance job.

Pages have their own bounded lane and never replace that job or evict effect replies.
Admission-only refusals leave the job intact. These are recent replies, not a replay fence.
"""
from __future__ import annotations

import logging
import re
import sqlite3
import threading
from collections import Counter, deque
from pathlib import Path

from ouroboros import maintenance_jobs, store
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
REQUEST_JOB = "storage_free"
RECEIPT_UNREADABLE = "receipt_unreadable"
INVALID_REQUEST = "invalid_request"
_JOB_KEY = maintenance_jobs.PREFIX + REQUEST_JOB
_EFFECT = "storage-free/effect/"
_PAGE = "storage-free/page/"
_RETAINED_REPLIES = 128
_PUBLISHERS = threading.BoundedSemaphore(4)
_PUBLISH_LOCK = threading.Lock()
_PENDING_EFFECTS: deque = deque()  # final answers only, never operations
_PENDING_PAGES: deque = deque()
_WRITING_EFFECTS: Counter = Counter()  # the at most four answers publishers have taken off the queue


def valid_request_id(value):
    return isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value) is not None


def _legacy_effect(txn, request_id):
    row = txn.meta(_JOB_KEY)
    if row is not None and not isinstance(row, dict):
        raise ValueError("unreadable Free job receipt")
    return row if row and row.get("request_id") == request_id else None


def read_receipt(root, request_id, *, wait_sec=0):
    """Indexed keys only. A pre-addressed effect is readable if the last job still names this request."""
    if not valid_request_id(request_id):
        raise ValueError("invalid Free request id")
    with store.open_store(root, write=False, wait_sec=wait_sec) as txn:
        for prefix in (_EFFECT, _PAGE, _JOB_KEY):
            record = _legacy_effect(txn, request_id) if prefix == _JOB_KEY else txn.meta(prefix + request_id)
            if record is None:
                continue
            if (not isinstance(record, dict) or record.get("request_id") != request_id
                    or record.get("state") not in ("done", "failed") or prefix == _PAGE and
                    (record.get("page_only") is not True or record["state"] == "done" and not isinstance(record.get("page"), dict))):
                raise ValueError("unreadable Free request receipt")
            return record
    return None


def effect_answered(root, request_id) -> bool | None:
    """Fence redelivery while an answer is being published, and after it lands. Unreadable is not absent."""
    root = Path(root)
    with _PUBLISH_LOCK:
        if _WRITING_EFFECTS[root, request_id] or any(
                folder == root and row["request_id"] == request_id for folder, row in _PENDING_EFFECTS):
            return True
    try:
        with store.open_store(root, write=False, wait_sec=0) as txn:
            return txn.meta(_EFFECT + request_id) is not None or _legacy_effect(txn, request_id) is not None
    except (OSError, ValueError, AttributeError, sqlite3.Error, store.StoreError):
        return None


def queue_receipt(root, receipt, *, page_only=False):
    """Keep bounded replies off the supervisor tick while SQLite is busy; never queue an action."""
    lane = _PENDING_PAGES if page_only else _PENDING_EFFECTS
    with _PUBLISH_LOCK:
        if len(lane) == _RETAINED_REPLIES:
            log.warning("Free receipt backlog expired %s", lane.popleft()[1]["request_id"])
        lane.append((Path(root), receipt))
        if _PUBLISHERS.acquire(blocking=False):
            try:
                threading.Thread(target=_publish_pending, name="storage-free-receipt", daemon=True).start()
            except RuntimeError:
                _PUBLISHERS.release()  # the next submission can start a writer; no storage I/O here
                log.warning("Free receipt writer could not start", exc_info=True)


def _publish_pending():
    while True:
        with _PUBLISH_LOCK:
            if not (_PENDING_EFFECTS or _PENDING_PAGES):
                _PUBLISHERS.release()  # transfer writer duty atomically with checking the queues
                return
            page_only = not _PENDING_EFFECTS
            root, receipt = (_PENDING_PAGES if page_only else _PENDING_EFFECTS).popleft()
            key = (root, receipt["request_id"])
            if not page_only:
                _WRITING_EFFECTS[key] += 1
        try:
            if (write_receipt(root, receipt, page_only=page_only) == "busy"
                    and write_receipt(root, receipt, page_only=page_only) == "busy"):
                log.warning("Free receipt %s not recorded: its store is busy", receipt["request_id"])
        finally:
            if not page_only:
                with _PUBLISH_LOCK:
                    _WRITING_EFFECTS[key] -= 1
                    if not _WRITING_EFFECTS[key]:
                        del _WRITING_EFFECTS[key]


def finish_receipt(root, receipt, notify):
    """The operation thread can publish directly. If its writer timed out, hand off the exact answer, not the action."""
    if write_receipt(root, receipt) == "busy":
        queue_receipt(root, receipt)
    if notify is not None:
        from ouroboros.storage_free_view import request_sentence

        try:
            notify(request_sentence(receipt))
        except Exception:
            log.debug("storage_free request notice not delivered", exc_info=True)


def _admission_only(receipt):
    return isinstance(receipt, dict) and receipt.get("refusal") in (RECEIPT_UNREADABLE, INVALID_REQUEST)


def write_receipt(root, receipt, *, page_only=False):
    """A malformed or unverifiable delivery did not enter Free; an existing or late result wins."""
    request_id = receipt["request_id"]
    if not valid_request_id(request_id):
        return
    prefix = _PAGE if page_only else _EFFECT
    key = prefix + request_id
    admission_only = _admission_only(receipt)
    try:
        with store.open_store(root, write=True) as txn:
            existing = txn.meta(key)
            if existing is not None and (page_only or admission_only or not _admission_only(existing)):
                return
            if page_only:
                receipt = {**receipt, "page_only": True}
            elif (legacy := _legacy_effect(txn, request_id)) is not None:
                receipt = legacy  # give the existing result an address before another job replaces it
            elif not admission_only:
                txn.set_meta(_JOB_KEY, {**receipt, "updated_at": utc_now_iso()})
            txn.set_meta(key, receipt)
            # Range over the bounded reply keys, not across unrelated metadata or bodies.
            txn.conn.execute("DELETE FROM meta WHERE key IN (SELECT key FROM meta WHERE key >= ? AND key < ? "
                             "ORDER BY rowid DESC LIMIT -1 OFFSET ?)",
                             (prefix, prefix[:-1] + "0", _RETAINED_REPLIES))
    except store.StoreBusy:
        return "busy"
    except Exception:
        log.warning("storage_free receipt not recorded", exc_info=True)

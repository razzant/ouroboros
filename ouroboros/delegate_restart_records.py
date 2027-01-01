"""Restart transaction files and coherent, decision-local reads.

The active pointer names a record's immutable identity. The serving process
serializes its small receipt mutations here; the direct spawn's file lock
and the launcher's observed exit still own the cross-process handoff.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import threading
from contextlib import contextmanager
from functools import cached_property
from typing import Any, Mapping

from ouroboros import temp_sweep  # noqa: F401 — atomic_write_json needs it even after a checkout change
from ouroboros.installation_stop import confirm_absent
from ouroboros.utils import atomic_write_json, utc_now_iso, write_bytes_atomic

RESTART_IDENTITY = ("transaction_id", "supervisor_pid", "prepared_at")
EXIT_ACK = "normal_exit_acknowledged"
RETURN_BOUND = "return_bound"  # older bodies must not treat a received ACK as a fresh permission
transition = threading.RLock()
active_restores: set[pathlib.Path] = set()  # process-local barrier, not another persisted door
RECEIVER_ENV = "OUROBOROS_RESTART_RECEIVER_GENERATION"
TRANSFER_ENV = "OUROBOROS_PLANNED_RESTART_TRANSACTION_ID"
LAUNCHER_ACK = "launcher_waitpid"
LAUNCHER_OFFER_PREFIX = "launcher-return-"
QUIZ_RETURN_NAMES = "quiz_reader_task_ids"
QUIZ_UNSEEN_EXCLUDED = "quiz_reader_unseen_excluded"
UPDATE_CONFIRMED = "update_confirmed_at"  # only on an update's receipt: empty until the next boot confirms that update


def receiver_revoked() -> bool:
    return os.environ.get(RECEIVER_ENV) == "-"  # a non-returning Restore ended this receiver without replacing its process


def transaction_path(root: Any, transaction_id: str) -> pathlib.Path:
    return pathlib.Path(root) / "state" / "delegate_recovery_transactions" / f"{transaction_id}.json"


def active_path(root: Any) -> pathlib.Path:
    return transaction_path(root, "active")


def identity(row: Mapping) -> dict:
    return {key: row[key] for key in RESTART_IDENTITY}


def matches(pointer: Mapping, row: Mapping) -> bool:
    return bool(pointer.get("transaction_id") and all(key in pointer and pointer[key] == row.get(key)
                                                       for key in RESTART_IDENTITY))


def carried_id(row: dict, field: str = "carried_from") -> str:
    link = row.get(field)
    value = link.get("transaction_id") if isinstance(link, dict) else None
    return value if (isinstance(value, str) and value not in ("", "active", row.get("transaction_id"))
                     and "/" not in value and "\\" not in value) else ""


def acknowledged(row: dict) -> bool:
    return row.get("status") in (EXIT_ACK, RETURN_BOUND) and row.get("exit_code") == 42


def unsaid_update(row: Mapping) -> dict:
    """What an older version left out of an update's receipt. One received while an update's marker is still here owes
    that update's word, as it would from the present writer (``restart_returns.record_named_returns``)."""
    from ouroboros.settings_tier_boot import read_marker

    told = UPDATE_CONFIRMED in row or row.get("door") == "owner_restart"
    return {} if told or read_marker()[0] == "absent" else {UPDATE_CONFIRMED: ""}


def record_launcher_exit(root: Any, row: dict, *, bind_successor: bool) -> None:
    # The old reader must not see a consumable ACK before the selected child has taken it.
    offer = LAUNCHER_OFFER_PREFIX + row["transaction_id"] if bind_successor else ""
    row.update(status="prepared" if bind_successor else EXIT_ACK, exit_code=42,
               exit_acknowledged_at=utc_now_iso(), ack_source=LAUNCHER_ACK)
    # Updating the active receipt creates no new artifact. Keep retirement out of the handoff.
    _write_receipt(root, row)
    if offer:
        os.environ[TRANSFER_ENV] = offer


def read(root: Any, transaction_id: str, *, strict: bool = False) -> dict:
    """Absence is empty only once confirmed. A parse error is not an I/O failure."""
    path = transaction_path(root, transaction_id)
    for attempt in range(2 if strict else 1):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not data:
                raise ValueError("not a nonempty object")
            if strict:
                if not isinstance(data.get("status", ""), str):
                    raise ValueError("status is not a string")
                for key in ("task_ids", "applied_task_ids", "return_ids", "queue_ids", "queue_return_seen",
                            QUIZ_RETURN_NAMES, QUIZ_UNSEEN_EXCLUDED):
                    _names(data, key)
                tuple(_pending_names(data))
            return data
        except FileNotFoundError:
            if strict and not attempt:
                continue
            if strict:
                confirm_absent(path)
        except ValueError as exc:
            if strict and not attempt:
                continue  # a passing read glitch does not prove damage
            if strict:
                raise ValueError(f"Restart transaction malformed: {path}: {exc}") from exc
        except OSError as exc:
            if strict:
                raise OSError(exc.errno, exc.strerror or str(exc), str(path)) from exc
        break
    return {}


@contextmanager
def direct_restart_transaction(root: Any, transaction_id: str, *, strict: bool = False):
    """Serialize spawn publication and receipt. Only receiving boot refuses to serve on an unreadable proof."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    launcher = transaction_id.startswith(LAUNCHER_OFFER_PREFIX)
    transaction_id = transaction_id.removeprefix(LAUNCHER_OFFER_PREFIX)
    if not transaction_id:
        yield {}
        return
    path = transaction_path(root, transaction_id).with_suffix(".lock")
    fd = acquire_exclusive_file_lock(path, timeout_sec=5.0, owner_aware_stale=True)
    try:
        try:
            if fd is None:
                raise TimeoutError(f"Restart proof still locked by its publisher: {path}")
            row = RestartLook(root).active
        except (OSError, ValueError):
            if strict:
                raise
            logging.getLogger(__name__).warning("Direct restart proof unreadable; no work is transferred by it",
                                                exc_info=True)
            row = {}
        valid = (row.get("transaction_id") == transaction_id
                 and row.get("status") == "prepared" and not row.get("returns_restored_at")
                 and row.get("expected_exit_code") == 42
                 and launcher == (row.get("ack_source") == LAUNCHER_ACK))
        yield row if valid else {}
    finally:
        release_exclusive_file_lock(path, fd)


class RestartLook:
    """Local to one decision, never retained across attempts or passed to a worker."""

    def __init__(self, root: Any) -> None:
        self.root, self._rows = root, {}
        self.boot = False
        self.handoff_basis: tuple[dict, dict] | None = None
        self._name_sets: dict = {}

    def read(self, transaction_id: str) -> dict:
        if any(sep in transaction_id for sep in ("/", "\\")):
            raise ValueError("Restart receipt must have a local transaction id")
        if transaction_id not in self._rows:
            try:
                self._rows[transaction_id] = read(self.root, transaction_id, strict=True)
            except (OSError, ValueError) as exc:
                self._rows[transaction_id] = exc
        result = self._rows[transaction_id]
        if isinstance(result, Exception):
            raise result
        return result

    def carried(self, row: dict, field: str = "carried_from") -> dict:
        if not (source_id := carried_id(row, field)):
            return {}
        link = row[field]
        if not all(key in link for key in RESTART_IDENTITY):
            return {}
        source = self.read(source_id)
        return source if matches(link, source) else {}

    def forwarded(self, row: dict, *, has_ack: bool, as_link: bool) -> dict:
        """Resolve only the queue this exact door can carry. A prepared door has not granted new names."""
        coalesced = has_ack and "queue_return_seen" in row
        link = identity(row) if coalesced else row["carried_from"]
        try:
            source = self.carried(row)
            if not acknowledged(source):
                return {}
            if coalesced:
                return self.queue_selection(row, source)
            if source.get("returns_restored_at"):
                return independent_names(row, source) if has_ack else {}
            if "carried_from" not in source:
                return source
            link = identity(source)  # forwarding a door's own names must keep their exclusion
            prior = self.carried(source)
            if "queue_return_seen" in source:
                return self.queue_selection(source, prior)
            return (independent_names(source, prior)
                    if acknowledged(prior) and prior.get("returns_restored_at") else {})
        except OSError:
            if as_link:
                return identity(link)  # carried() validated the address before reading it
            raise

    def queue_selection(self, row: dict, source: dict, visited=frozenset()) -> dict:
        """Own choices plus the part of the acknowledged queue the door could not yet see (#5136)."""
        if not acknowledged(source) or row["transaction_id"] in visited:
            return {}
        if source.get("returns_restored_at"):
            if (row.get("generation"), row.get("supervisor_pid")) != (
                    source.get("return_generation"), source.get("return_pid")):
                return independent_names(row, source)
        elif "queue_return_seen" in source:
            source = self.queue_selection(source, self.carried(source), visited | {row["transaction_id"]})
        elif "carried_from" in source:
            source = self.forwarded(source, has_ack=True, as_link=False)
        if not source:
            return {}
        seen = set(_names(row, "queue_return_seen"))
        fields = ("task_ids", "return_ids", "queue_ids")
        own = {key: set(_names(row, key)) for key in fields}
        # An unspent handover may still have the older RUNNING shape on disk. Keep its lane for
        # rows explicitly selected again too; exact wait locators never match by task id alone.
        decided = seen if source.get("returns_restored_at") else seen - set().union(*own.values())
        older = {**source, "task_ids": named_tasks(source)}
        selected = {key: sorted(own[key] | (set(_names(older, key)) - decided)) for key in fields}
        handoffs = set(_names(row, "pending_handoffs"))
        handoffs.update(pending_name(source["transaction_id"], name) for name in older["task_ids"] if name not in seen)
        handoffs.update(locator for locator, _previous, task_id in _pending_names(source) if task_id not in seen)
        selection = {**row, **selected, "pending_handoffs": sorted(handoffs)}
        selection[QUIZ_RETURN_NAMES] = sorted((quiz_return_names(row) | quiz_return_names(source))
                                             & return_task_names(selection))
        return selection

    @cached_property
    def active(self) -> dict:
        if not (pointer := self.read("active")):
            return {}
        transaction_id = pointer.get("transaction_id")
        if not isinstance(transaction_id, str) or not transaction_id or transaction_id == "active":
            raise ValueError(f"Restart transaction pointer malformed: {active_path(self.root)}")
        row = self.read(transaction_id)
        if not matches(pointer, row):
            raise ValueError(f"Restart transaction pointer has no matching record: {active_path(self.root)}")
        return row

    def previous_pointer(self) -> dict | bytes:
        try:
            return self.read("active")
        except ValueError:
            return active_path(self.root).read_bytes()  # keep the bytes of a malformed pointer on undo

    def decision(self) -> dict:
        if not self.boot and restore_in_progress(self.root):
            raise OSError(f"Restore has not settled this process's restart receipt: {active_path(self.root)}")
        return self.active

    def names(self, row: dict, key: str) -> set[str]:
        cache_key = id(row), key
        if cache_key not in self._name_sets:
            self._name_sets[cache_key] = row, set(_names(row, key))
        return self._name_sets[cache_key][1]

    def read_pending_origins(self, row: dict) -> None:
        for transaction_id in pending_transactions(row):
            try:
                self.read(transaction_id)
            except ValueError:
                continue  # malformed proof refuses only this locator; an unanswered read retries the decision


def named_tasks(row: dict) -> list:
    """Applied names stay on the receipt, outside the pre-binding reader's grant field."""
    return row.get("applied_task_ids", row.get("task_ids", []))


def return_task_names(row: dict) -> set[str]:
    return set(named_tasks(row)) | set(_names(row, "return_ids")) | set(_names(row, "queue_ids")) | {
        name for _, _, name in _pending_names(row)}


def quiz_return_names(row: dict) -> set[str]:
    """Names which need this reader, including an older positive receipt without individual attribution."""
    from supervisor.update_quiz_turn import QUIZ_READER

    if QUIZ_RETURN_NAMES in row:
        return set(_names(row, QUIZ_RETURN_NAMES)) & return_task_names(row)
    return return_task_names(row) if row.get(QUIZ_READER) is True else set()


def pending_name(transaction_id: str, task_id: str) -> str:
    """A door reselects this locator, not any historical handoff with the same task id."""
    return json.dumps([transaction_id, task_id], separators=(",", ":"))


def _names(row: dict, key: str) -> list[str]:
    names = row.get(key, [])
    if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
        raise ValueError(f"Malformed {key} in restart receipt {row.get('transaction_id')}")
    return names


def _pending_names(row: dict):
    for name in _names(row, "pending_handoffs"):
        pair = json.loads(name)
        if not (isinstance(pair, list) and len(pair) == 2 and all(isinstance(part, str) and part for part in pair)):
            raise ValueError(f"Malformed pending handoff in restart receipt {row.get('transaction_id')}")
        yield name, pair[0], pair[1]


def pending_transactions(row: dict) -> set[str]:
    """Each still-selected locator keeps the receipt that first named it."""
    return {transaction for _, transaction, _ in _pending_names(row)}


def handoff_names(selection: dict) -> dict[str, set[str]]:
    """File addresses by task, with the origins the effective receipt actually names."""
    from ouroboros.task_results import validate_task_id

    names: dict[str, set[str]] = {}
    own = ((None, selection["transaction_id"], task_id) for task_id in named_tasks(selection))
    for _, origin, task_id in (*own, *_pending_names(selection)):
        try:
            if validate_task_id(task_id) == task_id:
                names.setdefault(task_id, set()).add(origin)
        except ValueError:
            continue  # a damaged name does not name a holder or veto its siblings
    return names


def selected_handoff(look: RestartLook, origin: dict, selection: dict, *, manual: bool, task_id: str = "") -> dict:
    """Own names or exact renewed locators. The caller proves the transition; spending is not selection."""
    if not selection:
        return {}
    same = matches(origin, selection)
    selected_names = selection if same else origin
    key = "applied_task_ids" if "applied_task_ids" in selected_names else "task_ids"
    renewed = look.names(selection, "pending_handoffs") if not same else ()
    if task_id:
        names = [task_id] if task_id in look.names(selected_names, key) and (
            same or pending_name(origin["transaction_id"], task_id) in renewed) else []
    else:
        names = _names(selected_names, key)
        if not same:
            names = [name for name in names if pending_name(origin["transaction_id"], name) in renewed]
    if not names:
        return {}
    return {**selection, "task_ids": names, "door": "owner_restart" if manual else selection.get("door")}


def independent_names(row: dict, spent: dict) -> dict:
    """A door can reselect live rows; an unproved overlap with another applier counts for nothing."""
    fields = ("task_ids", "return_ids", "queue_ids", "pending_handoffs")
    spent = {**spent, "task_ids": named_tasks(spent)}
    own = {key: _names(row, key) for key in fields if key in row}
    earlier = {name for key in fields for name in _names(spent, key)}
    # The preparer applied this very receipt. The new door named its own rows, even if the write
    # that spent the earlier receipt came after it chose them. Do not borrow any old names here.
    if row.get("generation") and row.get("supervisor_pid") and (row["generation"], row["supervisor_pid"]) == (
            spent.get("return_generation"), spent.get("return_pid")):
        return row if any(own.values()) else {}
    fresh = {key: [name for name in names if name not in earlier] for key, names in own.items()}
    return {**row, **fresh} if any(fresh.values()) else {}


def _write_receipt(root: Any, row: dict) -> None:
    row["updated_at"] = utc_now_iso()
    atomic_write_json(transaction_path(root, row["transaction_id"]), row, fsync=True)


def write(root: Any, row: dict) -> None:
    _write_receipt(root, row)
    from ouroboros.maintenance_retirement import artifact_changed

    artifact_changed(root)


def publish(root: Any, row: dict, *, previous: dict | bytes) -> None:
    """Publish payload then pointer: if the pointer write's result is unknown, keep both records."""
    write(root, row)
    try:
        atomic_write_json(active_path(root), identity(row), fsync=True)
    except OSError:
        # Failure can follow the name change. Restore only if the name now proves this was our publication.
        if read(root, "active", strict=True) == identity(row):
            restore_pointer(root, row, previous)
        raise


def restore_pointer(root: Any, guard: dict, previous: dict | bytes) -> None:
    """Undo a pre-checkout guard only on its own pointer; never erase a later door."""
    with transition:
        if read(root, "active", strict=True) != identity(guard):
            raise OSError("Restore's restart guard changed before undo")
        if isinstance(previous, bytes):
            write_bytes_atomic(active_path(root), previous, fsync=True)
        elif previous:
            atomic_write_json(active_path(root), previous, fsync=True)
        else:
            active_path(root).unlink()


def fence_legacy_grants(look: RestartLook, origins: set[str], fenced: list) -> None:
    """Fence only the caller's named ACKs: an older reader checks task_ids, not the pointer or spend."""
    for name in sorted(origins - {"active"}):
        row = look.read(name)
        if row.get("status") == EXIT_ACK and row.get("task_ids"):
            path = transaction_path(look.root, name)
            original = path.read_bytes()
            if json.loads(original) != row:
                raise OSError(f"Restart receipt changed while preparing Restore: {path}")
            safe = dict(row)
            safe.setdefault("applied_task_ids", safe.pop("task_ids"))
            fenced.append((path, original, safe))  # even an unanswered rename must be checked on undo
            atomic_write_json(path, safe, fsync=True)


def undo_legacy_grants(fenced: list) -> None:
    failure = None
    for path, original, safe in reversed(fenced):
        try:
            current = path.read_bytes()
            if current != original:
                if json.loads(current) != safe:
                    raise OSError(f"Restore's legacy grant fence changed before undo: {path}")
                write_bytes_atomic(path, original, fsync=True)
        except (OSError, ValueError) as exc:
            failure = exc  # still attempt to restore the other receipts
    if failure is not None:
        raise OSError(f"Legacy restart grants could not be restored exactly: {failure}") from failure


def restore_in_progress(root: Any) -> bool:
    return pathlib.Path(root).absolute() in active_restores

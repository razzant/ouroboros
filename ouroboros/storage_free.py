"""Storage → Free: one owner of the preview, optional count and run (CLIENT_CONTRACT §15, Temporary space).

The passive preview reads retirement facts without filling the drive projection. Only the complete named list admits
removal. Its ordinary pool is finished work folders, proven copies and declared temporary environments. An optional
count publishes a new revision of the same ids and groups; an unfinished count leaves that plan intact. Local listing
Git reads are bounded and held by this owner, not individually written to the process ledger. Work-domain Git remains
under the work executor. Stop follows one operation through discovery, naming, counting or removal.

A run rechecks the chosen ids through existing retirers and Keep at zero retention wait; background terms are unchanged.
Moves to custody trash invite its own remover immediately, pending until the exact entry goes. The record of a scratch
handoff can move without its scratch. Copies are judged and removed under their own locks; there is no global pause.
The owner alone can choose the saved groups or explicit discards, which need a loss acknowledgement and, for folders
only offered after a full count, that measured version. Entry words and loss explanations are client projections.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import os
import pathlib
import shutil
import subprocess
import threading
import time
import uuid
from datetime import datetime, timezone
from functools import partial
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros.storage_free_receipts import (  # noqa: F401 -- legacy job name
    RECEIPT_UNREADABLE, REQUEST_JOB, effect_answered, finish_receipt, queue_receipt, write_receipt,
)
from ouroboros.storage_free_view import (  # noqa: F401 -- public re-exports
    StorageFree, StorageFreeCancelRequest, StorageFreeEntry, StorageFreeGroup, StorageFreeItem, StorageFreeItemsResponse,
    StorageFreeKept, StorageFreeManual, StorageFreeMeasureRequest, StorageFreePool, StorageFreeRequest, StorageFreeRun, StorageFreeStop, RUN_EVIDENCE, VIEWS,
    counted_plan, group_view, held_offer, loss, manual_ids, needs_count, ordinary_ids, outcomes, page, pool, rank_plan,
    REQUEST_PAGE_SIZE, plan_request_refusal, request_sentence, run_view, version_of,
)
from ouroboros.utils import utc_now_iso
from ouroboros.work_domain_commands import CommandOwner, own_commands

log = logging.getLogger(__name__)

GROUP_WORK_FOLDERS = "work_folders"
GROUP_WORKING_COPIES = "working_copies"
GROUP_REVIEW_EVIDENCE = "review_evidence"
GROUP_REVIEW_CHECKOUTS = "review_checkouts"
GROUP_LOST_COPIES = "lost_copies"
GROUP_SERVICE_FOLDERS = "service_folders"
GROUP_RESULT_PINS = "result_pins"
GROUP_STORED_PAYLOADS = "stored_payloads"  # heavy files of finished work the mind proposed; the owner's choice alone
GROUPS = (GROUP_WORK_FOLDERS, GROUP_WORKING_COPIES, GROUP_REVIEW_EVIDENCE, GROUP_REVIEW_CHECKOUTS,
          GROUP_LOST_COPIES, GROUP_SERVICE_FOLDERS, GROUP_RESULT_PINS, GROUP_STORED_PAYLOADS)
# A retirer's typed reason -> the owner's reason (the client's sentences): results or messages
# still being saved (late mail and call records that moved under the pass included: the next pass
# carries them), in use again, busy right now, the task record or its mailbox unreadable, a restart.
_KEPT_REASONS = {
    "results_pending": ("child_result_unadopted", "child_refs_pending", "call_inventory_pending", "call_inventory_changed",
                        "inputs_uncustodied", "unread_mailbox_uncustodied", "verification_receipts_uncustodied",
                        "raw_evidence_uncustodied", "service_logs_uncustodied", "kept_service_capture_owed", "artifact_source_missing",
                        "canonical_changed", "drive_occupant_changed", "canonical_not_settled", "post_work_open",
                        "artifacts_not_terminal", "child_drive_mismatch", "adoption_deferred", "child_container_changed",
                        "owner_receipt_owed"),
    "in_use": ("task_live", "liveness_unknown", "owner_processes_live", "owner_not_terminal", "task_not_terminal", "parent_not_terminal",
               "not_proven_over", "custody_held", "owner_paused", "review_custody_active", "seat_checking", "operation_live", "review_environment_held", "copy_source_in_use",
               "task_not_proven_over", "tree_live", "tree_unsettled", "review_open", "custody_open", "continuable",
               "related_work_active", "continuation_pending", "task_process_exit_unconfirmed"),
    "busy": ("custody_busy", "mailbox_busy", "store_busy", "busy", "record_busy", "release_pending", "copy_records_changed"),
    "unreadable_record": ("task_result_unreadable", "unread_mailbox_unreadable", "record_unreadable", "review_state_unreadable", "marker_unreadable",
                          "tree_unreadable", "tree_unresolved", "census_unknown", "custody_unreadable", "continuation_unverified",
                          "related_work_unreadable", "task_process_custody_unreadable", "drive_occupant_unknown",
                          "proposal_unreadable", "released_source_unproven", "copy_records_unreadable", "child_artifact_store_unreadable", "child_artifact_store_unsafe", "artifact_registration_unreadable"),
    "capture_unproven": ("capture_unproven", "capture_incomplete", "unlistable_directory", "populated_gitlink"),
    "retained_evidence": ("retained_process_environment", "undeclared_environment", "producer_retained", "release_unexplained"),
    "changed": ("changed", "nothing_unsaved", "nested_repository", "commits_unprotected", "payload_changed", "payload_missing",
                "payload_shared", "payload_linked", "payload_not_regular", "payload_protected", "payload_unreadable",
                "retained_changed", "retained_by_other_offer", "retained_is_released", "release_partial"),
    "unproven_excluded_inputs": ("unproven_excluded_inputs",),
    "checkout_ownership_unproven": ("checkout_ownership_unproven",),
    "checkout_git_locked": ("checkout_git_locked",),
    "owner_keep": ("owner_keep",),
    "restart": ("generation_closed",),
}
_RETIRER_STAMPS = ("scratch_retention", "retiring", "retirement", "removal_failed", "removal_failed_identity")  # no change of ownership
_WHOLE_POOL = object()


class _Stopped(BaseException):
    """Control unwind, not a failed copy proof. Keep a child whose exit was not observed."""

    def __init__(self, *, unconfirmed: bool = False, interrupted: bool = False) -> None:
        self.unconfirmed = unconfirmed
        self.interrupted = interrupted  # an item recorded on unwind, but not completely processed


class _Candidate:
    __slots__ = ("group", "key", "path", "layout", "inside_wait", "bytes", "unreadable", "name", "task", "row",
                 "owner", "kind", "ordinary", "reason", "cause", "cause_path", "eligible_after", "manual")

    def __init__(self, group: str, key: str, path: pathlib.Path, layout: str, *, inside_wait: bool = False,
                 task: str = "", row: Optional[Dict[str, Any]] = None, owner: str = "") -> None:
        self.group, self.key, self.path, self.layout, self.inside_wait = group, key, path, layout, inside_wait
        self.bytes: Optional[int] = None  # None until sized, and when the folder could not be listed
        self.unreadable = 0  # entries inside it the sizing could not read
        self.name = key
        self.task = task  # the owner task its name is read from; none: the folder's name
        self.row = row or {}  # a copy record (G2 copies, G7 pins); a leftover's identity as listed
        self.owner = owner or task  # the task whose keep holds it; a leftover's name may carry one
        self.kind = {GROUP_WORK_FOLDERS: "work_folder", GROUP_WORKING_COPIES: "working_copy"}.get(group, "other")
        self.ordinary = group in (GROUP_WORK_FOLDERS, GROUP_WORKING_COPIES)  # the ordinary action's pool
        self.reason: Optional[str] = None  # why it stays out of the pool
        self.cause: Optional[str] = None  # the retirer's exact code, beside the compatible category
        self.eligible_after: Optional[str] = None
        self.manual: Optional[Dict[str, Any]] = None  # ``discard_offer``'s answer, its largest paths and ``unsaved_count``,
        # when the owner may discard it by hand
        self.cause_path: Optional[str] = None  # the folder inside it its cause names (one Git could not list)

    def sized(self, size: Optional[int], unreadable: int) -> "_Candidate":
        """This object with its counted size, as a copy: a published plan never changes under a page being read."""
        twin = copy.copy(self)
        twin.bytes, twin.unreadable = size, unreadable
        return twin


def _sorted_into(root: pathlib.Path, group: Dict[str, Any], verdict: str, candidate: "_Candidate", reason: str = "") -> None:
    """A lister's verdict: offered, or named with its reason; in use or unreadable (shown, never freed)."""
    from ouroboros.owner_keep import OWNER_KEEP, is_kept

    if verdict == "offer" and is_kept(root, candidate.owner):
        verdict, reason = "in_use", OWNER_KEEP
    if verdict == "offer":
        group["candidates"].append(candidate)
        return
    group["unreadable" if verdict == "unreadable" else "in_use"] += 1
    candidate.reason = (reason if reason in _KEPT_REASONS else _reason(reason)) if reason else (
        "unreadable_record" if verdict == "unreadable" else verdict if verdict == OWNER_KEEP else "in_use")
    candidate.cause = reason or None
    candidate.ordinary = False
    group["excluded"].append(candidate)


def _eligible_after(instant: Optional[float], days: int) -> Optional[str]:
    if instant is None:
        return None
    return datetime.fromtimestamp(float(instant) + days * 86400, tz=timezone.utc).isoformat()


def _run_finished(run: pathlib.Path) -> bool:
    """A test-run record whose run ended: its result is written, or its supervisor is provably gone."""
    from ouroboros.platform_layer import pid_provably_gone

    if (run / "result.json").is_file():
        return True
    try:
        pid = json.loads((run / "owner.json").read_text(encoding="utf-8")).get("supervisor_pid")
        return isinstance(pid, int) and not isinstance(pid, bool) and pid_provably_gone(pid)
    except (OSError, ValueError, AttributeError):
        return False


def _ask_trash() -> None:
    """Ask the maintenance child's trash lane to look now: deleting what a run moved into the custody trash is its job.
    Coalesced and cheap, so asked from the first move on and again at the run's end; never a retry of a stuck entry.
    Only a nudge: the lane keeps its own cadence, so an ask that fails never changes the run or its record."""
    from ouroboros import maintenance

    try:
        maintenance.child.request(lane="trash")
    except Exception:
        log.debug("The trash lane was not asked to look", exc_info=True)


def _failure(exc: BaseException) -> str:
    """Why a listing or a count stopped: an authored sentence (one naming the setting that decides included), else
    only the exception's type."""
    from ouroboros.launch_roots import WorkRootUnavailable

    return str(exc) if isinstance(exc, (RuntimeError, WorkRootUnavailable)) else type(exc).__name__


def _free_bytes(root: pathlib.Path) -> Optional[int]:
    try:
        return shutil.disk_usage(root).free
    except OSError:
        return None


NOT_STARTED = "The system could not start it now; try again."  # no thread under resource pressure (``start_failed``)


def _name_items(root: pathlib.Path, items: List["_Candidate"], checkpoint: Callable[[], None]) -> None:
    """Every listed object's name: its task's title when it has one, else the folder's; one display read
    (no bulky evidence) per page of ids."""
    from ouroboros.task_store import display_documents

    tasks = sorted({item.task for item in items if item.task})
    documents: Dict[str, Dict[str, Any]] = {}
    for start in range(0, len(tasks), 500):
        checkpoint()
        try:
            documents.update((task, json.loads(text)) for task, text in display_documents(root, tasks[start:start + 500]).items())
        except Exception:
            log.debug("Task titles unreadable: folder names stand", exc_info=True)
    for item in items:
        checkpoint()
        document = documents.get(item.task) or {}
        item.name = str(document.get("title") or document.get("suggested_name") or item.task or item.path.name).strip() or item.path.name


def _reason(raw: str) -> str:
    raw = str(raw or "")
    if raw.startswith("custody_error"):
        return "unreadable_record" if "ValueError" in raw else "other"
    raw = raw.removeprefix("continued_")  # a Continue successor's closure holds as the work's own (``tree_hold``)
    for reason, codes in _KEPT_REASONS.items():
        if raw in codes:
            return reason
    return "other"


def generation_closed() -> bool:
    """The server's supervisor generation is closing or closed (lifespan teardown, a restart; a fresh lifespan opens
    the next): no count, listing or run starts, and a running one stops between items. False outside a server."""
    try:
        from ouroboros.server_maintenance import _stop_requested

        return bool(_stop_requested())
    except Exception:
        return False


class FreeSpace:
    """The server's one free-space owner: a preview, then a run, one at a time (module docstring).
    ``live`` is the supervisor's liveness probe and ``guard`` its ownership interlock; both resolve
    to the supervisor's own at call time unless a test supplies them."""

    def __init__(self, *, live: Optional[Callable[[str], Optional[bool]]] = None, guard: Any = None,
                 offered: tuple = GROUPS) -> None:
        self._lock = threading.Lock()
        self._stopped = threading.Event()
        self._cancel = threading.Event()
        self._live, self._guard, self._offered = live, guard, tuple(offered)
        self._thread: Optional[threading.Thread] = None
        self._operation: Optional[str] = None  # the id of what ``_thread`` lists, counts or runs (``free.operation``)
        self._admitting: Optional[threading.Thread] = None  # the thread inside an admission (``_admission``)
        self._process = None
        self._survivors: list = []  # earlier children not seen to exit (``_release``); replaced whole, never edited
        self._unseen: list = []  # this operation's children among the survivors
        self._unconfirmed_exits = 0  # operation total; individual items compare their own before/after
        self._state: str = "idle"
        self._plan: Optional[Dict[str, Any]] = None
        self._run: Optional[Dict[str, Any]] = None
        self._error: Optional[str] = None
        self._progress = {"done": 0, "total": 0}
        self._stage: Optional[str] = None
        self._last_stop: Optional[StorageFreeStop] = None
        self._request: Optional[Dict[str, Any]] = None  # the mind's request this preview/run serves
        self._last_admitted_request = None  # includes the window before the writer records its terminal reply

    # ---- the probe and the interlock ------------------------------------------------------

    def _probe(self) -> Callable[[str], Optional[bool]]:
        if self._live is not None:
            return self._live
        from supervisor.queue import task_settlement_liveness

        return task_settlement_liveness

    def _interlock(self, stop: Callable[[], bool]) -> Any:
        if self._guard is not None:
            return lambda: self._guard(stop=stop)
        from supervisor.queue import task_settlement_interlock

        return lambda: task_settlement_interlock(stop=stop)

    def _closed(self) -> bool:
        """The owner's Stop, the server's stop, or a closed supervisor generation."""
        return self._cancel.is_set() or self._stopped.is_set() or generation_closed()

    def _checkpoint(self, *, unconfirmed: bool = False) -> None:
        if self._closed():
            raise _Stopped(unconfirmed=unconfirmed)

    @contextlib.contextmanager
    def _admission(self) -> Iterator[bool]:
        """The lock for one listing or run admission, refused after the server's stop or in a closed generation.
        While it decides (the selection checked, the thread started) the exit census names the deciding thread, so a
        restart never reads an admission in progress as idle (``live_children``)."""
        with self._lock:
            self._admitting = None if self._stopped.is_set() or generation_closed() else threading.current_thread()
            try:
                yield self._admitting is not None
            finally:
                self._admitting = None

    # ---- the projection ---------------------------------------------------------------------

    def projection(self, data_root: Any) -> StorageFree:
        root = pathlib.Path(data_root)
        with self._lock:
            state, plan, run, error, operation = self._state, self._plan, self._run, self._error, self._operation
            progress, stage, stop = dict(self._progress), self._stage, self._last_stop
            if state == "ready" and self._request is not None and self._busy():
                state, plan = "listing", None  # the mind's request decides on this list first: no choice of it is offered
            if state in ("listing", "measuring", "running") and operation and self._cancel.is_set():
                stop = {"operation": operation, "phase": state, "state": "requested"}
        groups = [group_view(group) for group in plan["groups"]] if plan else []
        shown = run_view(*self._settled(root, run), _free_bytes(root), say_payloads=True) if run else None
        view: StorageFree = {
            "state": state,  # type: ignore[typeddict-item]
            "plan": plan["id"] if plan else None,
            "revision": plan["revision"] if plan else 0,
            "version": version_of(plan) if plan else None,
            "operation": operation if state in ("listing", "measuring", "running") else None,
            "started_at": (plan or {}).get("started_at"),
            "finished_at": (plan or {}).get("finished_at"),
            "done": shown["done"] if shown and state == "running" else progress["done"], "total": progress["total"],
            "groups": groups,
            "pool": pool(plan) if plan else None,
            "run": shown,
            "error": error,
            **({"stage": stage} if state == "listing" and stage else {}), **({"stop": stop} if stop else {}),
        }
        return view

    def items(self, data_root: Any, plan_id: Any, view: Any, cursor: Any, limit: Any, version: Any) -> Dict[str, Any]:
        """One page of ``view`` of the held plan, or ``{"error": <reason code>}``: no disk walk per page."""
        root = pathlib.Path(data_root)
        with self._lock:
            plan, run = self._plan, self._run  # published whole at ready, and whole again by each count
        if view not in VIEWS or not isinstance(cursor, int) or cursor < 0 or not isinstance(limit, int) or not 1 <= limit <= 500:
            return {"error": "bad_view"}
        if plan is None or str(plan_id or "") != plan["id"]:
            return {"error": "preview_outdated"}
        if view != "outcomes" and version and str(version) != version_of(plan):
            return {"error": "view_changed"}
        rows = outcomes(*self._settled(root, run)) if view == "outcomes" and run else None
        answer = page(plan, str(view), rows, cursor, limit)
        return {"error": "view_changed"} if version and str(version) != answer["version"] else answer

    def _settled(self, root: pathlib.Path, run: Dict[str, Any]) -> Tuple[Dict[str, Any], Tuple[List[str], ...]]:
        """Credit removal once a whole enumeration proves absence: an entry listed without a readable identity, or unseen in
        an incomplete listing, is deleting; a recorded hold or failed removal is stuck, as is a scratch handoff gone while its
        scratch stands (handed on, held; unread: deleting). This run's moves are exact entries (``run["trash"]``), others by task."""
        from ouroboros.payload_release_state import operation_outcome
        from ouroboros.task_custody import custody_trash_scan
        from ouroboros.work_domain import present
        from ouroboros.workspace_preflight import _RELEASE_MARK

        for item in run["items"]:
            if item.layout != "payload" or not item.row.get("operation"):
                continue
            with self._lock:
                if not any(item.key in run[name] for name in ("kept_items", "moved", "removed", "failed")):
                    continue  # the worker has not reported this choice yet
            try:
                fact = operation_outcome(root, item.row)
            except Exception:
                fact = {"state": "pending", "bytes": 0, "cause": "record_unreadable"}
            if not fact:
                continue
            # Reconcile the same reported choice; concurrent readers must not duplicate its classification.
            with self._lock:
                category = run["kept_items"].pop(item.key, None)
                if category:
                    run["kept"][category] = max(0, run["kept"].get(category, 1) - 1)
                for name in ("moved", "removed", "failed"):
                    run[name][:] = [key for key in run[name] if key != item.key]
                item.cause = fact["cause"] or None
                if fact["state"] == "moved":
                    item.bytes = run["sizes"][item.key] = fact["bytes"]
                    run["moved"].append(item.key)
                else:
                    self._keep(run, item, fact["cause"])
        # Include moves just confirmed by recovery. Only a move reported before the scan can be proven absent by it.
        seen = set(run["moved"])
        try:
            entries, complete = custody_trash_scan(root) if seen else ([], True)
        except OSError:
            entries, complete = [], False
        survived = self._survived_trash(root) if entries else {}
        with self._lock:  # pair each poll with the moves published by _tick, not an earlier progress reading
            snapshot = {**run, **{key: run[key].copy() for key in ("moved", "trash", "removed", "failed", "kept", "kept_items")}}
        moved, exact = snapshot["moved"], set(snapshot["trash"].values())
        named = {name: name if name in exact or _RELEASE_MARK in name else name.rsplit("-", 1)[0] for name, _identity in entries}
        waiting = {named[name] for name, identity in entries if identity is None or survived.get(name) != identity}
        blocked = {named[name] for name, identity in entries if identity is not None and survived.get(name) == identity}
        for key, paths in run["scratch"].items():  # a hold can move just the record, leaving the scratch in place
            name = snapshot["trash"].get(key)
            if not complete or key not in seen or name in named:
                continue
            states = {present(path) for path in paths}
            if True in states:
                blocked.add(name)
            elif None in states:
                waiting.add(name)
        places = {key: snapshot["trash"].get(key) or key.split(":", 1)[-1] for key in moved}  # exact: one task may own two
        deleting = [key for key in moved if key not in seen or places[key] in waiting]
        pending = set(deleting)  # lookups by set: thousands of moves meet every poll
        stuck = [key for key in moved if key not in pending and places[key] in blocked]
        held = set(stuck)
        if not complete:
            return snapshot, (snapshot["removed"], [key for key in moved if key not in held], stuck)
        removed = [key for key in moved if key not in pending and key not in held] + snapshot["removed"]
        return snapshot, (removed, deleting, stuck)

    @staticmethod
    def _survived_trash(root: pathlib.Path) -> Dict[str, Any]:
        """The ``custody_trash`` job's record of entries that survived its removal, stuck or held (name ->
        the identity it saw); nothing when the row is absent or the store cannot be read now."""
        try:
            from ouroboros import maintenance_jobs

            row = maintenance_jobs.job(root, "custody_trash") or {}
            return {name: identity for key in ("held", "stuck") if isinstance(row.get(key), dict)
                    for name, identity in row[key].items()}
        except Exception:
            return {}

    # ---- lifecycle --------------------------------------------------------------------------

    def _busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _busy_elsewhere(self) -> bool:
        """A request's start may call back from the preview thread itself."""
        return self._busy() and self._thread is not threading.current_thread()

    def _go(self, state: str, target: Callable[..., None], args: tuple, total: int = 0) -> bool:
        """Start the one worker thread in STATE, under the admission lock: a fresh Stop, no error, its own progress and
        ``operation`` (the mind's run, started from its own listing, keeps that listing's: one Stop reaches both).
        False when the system refuses a thread: nothing runs, and what stood before stands."""
        before = (self._state, self._error, self._progress, self._thread,
                  self._operation, self._unseen, self._unconfirmed_exits)
        if self._thread is not threading.current_thread():
            self._cancel.clear()
            self._operation, self._unseen, self._unconfirmed_exits = uuid.uuid4().hex[:12], [], 0
        self._state, self._error, self._progress = state, None, {"done": 0, "total": total}
        self._thread = threading.Thread(target=target, args=args, name=f"storage-free-{state}", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:  # no thread under resource pressure: no state may claim a worker
            (self._state, self._error, self._progress, self._thread,
             self._operation, self._unseen, self._unconfirmed_exits) = before
            return False
        self._stage, self._last_stop = None, None
        return True

    def preview(self, data_root: Any, repo_dir: Any) -> bool:
        """Start one preview unless one lists, counts or a run runs; False means the caller joined it, or no thread
        could start (the tray then says so as a failed listing)."""
        return not self._begin(pathlib.Path(data_root), pathlib.Path(repo_dir), None)

    def _begin(self, root: pathlib.Path, repo_dir: pathlib.Path, request: Optional[Dict[str, Any]]) -> str:
        """One listing and whose it is, decided under one admission: the owner's preview never serves the mind's
        request, and the mind's request never rides a listing the owner started. "" when it started, else why not."""
        with self._admission() as admitted:
            if request and self._last_admitted_request == request["request_id"]:
                return "duplicate"
            if not admitted or self._busy():
                return "busy"
            if not self._go("listing", self._list, (root, repo_dir)):
                self._state, self._plan, self._run, self._error = "failed", None, None, NOT_STARTED
                return "start_failed"
            self._request, self._plan, self._run = request, None, None  # the listing publishes only under this lock
            if request:
                self._last_admitted_request = request["request_id"]
        return ""

    def measure(self, data_root: Any, repo_dir: Any, plan_id: Any) -> Dict[str, Any]:
        """Count the sizes of the held plan's objects, nothing else: ``{"started": bool, "reason": str}``. The plan,
        its ids and the owner's choices stay; a complete count replaces the sizes at once (``_measure``)."""
        with self._admission() as admitted:
            if not admitted or self._busy():
                return {"started": False, "reason": "busy"}
            plan = self._plan
            if plan is None or self._state != "ready" or str(plan_id or "") != plan["id"]:
                return {"started": False, "reason": "preview_outdated"}
            if not self._go("measuring", self._measure, (pathlib.Path(data_root), pathlib.Path(repo_dir), plan)):
                self._error = NOT_STARTED  # the plan stands, the count says why it did not run
                return {"started": False, "reason": "start_failed"}
        return {"started": True, "reason": ""}

    def start(self, data_root: Any, repo_dir: Any, plan_id: Any, groups: Any, items: Any = None, manual: Any = None,
              accept_loss: Any = False, version: Any = None, *, request: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Free the previewed objects under PLAN_ID: exact ITEMS of the pool, whole GROUPS, or the exact
        MANUAL discards with ACCEPT_LOSS exactly true, read under VERSION (``_exact_manual``):
        ``{"started": bool, "reason": str}``. Any bad id refuses the whole request before any effect."""
        if sum(form is not None for form in (items, groups, manual)) > 1 or (request is not None and items is None):
            return {"started": False, "reason": "selection_conflict"}
        chosen = [str(group) for group in groups] if isinstance(groups, list) else None
        with self._admission() as admitted:
            if request is not None and self._last_admitted_request == request["request_id"]:
                return {"started": False, "reason": "duplicate"}
            if not admitted or self._busy_elsewhere():
                return {"started": False, "reason": "busy"}
            if self._plan is None or self._state != "ready" or str(plan_id or "") != self._plan["id"]:
                return {"started": False, "reason": "preview_outdated"}
            selected: Optional[set] = None
            if manual is not None:
                refusal, discards = self._exact_manual(self._plan, manual, accept_loss, version)
                if refusal:
                    return {"started": False, "reason": refusal}
                return self._launch(len(discards), pathlib.Path(data_root), self._plan, [], None, discards)
            if items is not None:
                if request is not None and version is not None and version != version_of(self._plan):
                    return {"started": False, "reason": "view_changed"}
                refusal, selected, chosen = self._exact(self._plan, items)
                if refusal:
                    return {"started": False, "reason": refusal}
            elif not chosen or set(chosen) - {group["id"] for group in self._plan["groups"]}:
                return {"started": False, "reason": "unknown_group" if chosen else "nothing_selected"}
            total = len(selected) if selected is not None else sum(len(group["candidates"])
                                                                   for group in self._plan["groups"] if group["id"] in chosen)
            answer = self._launch(total, pathlib.Path(data_root), self._plan, chosen, selected)
            if answer["started"] and request is not None:  # the worker cannot publish observations before this lock opens
                self._request, self._last_admitted_request = request, request["request_id"]
            return answer

    def _launch(self, total: int, *run: Any) -> Dict[str, Any]:
        """Start the run under the admission lock, unless the server stopped or the generation closed while the
        selection was checked (the census named the admission meanwhile, and nothing starts after Stop), or the
        owner's Stop reached the listing whose request asks for this run (#3991): that Stop is not cleared here."""
        if self._stopped.is_set() or generation_closed():
            return {"started": False, "reason": "busy"}
        if self._thread is threading.current_thread() and self._cancel.is_set():
            return {"started": False, "reason": "stopped"}
        if not self._go("running", self._free, run, total):
            return {"started": False, "reason": "start_failed"}  # the plan stands; nothing was touched
        return {"started": True, "reason": ""}

    @staticmethod
    def _exact(plan: Dict[str, Any], items: Any) -> Tuple[str, set, List[str]]:
        """Exact ordinary pool ids and their groups in plan order, or why selection is refused."""
        if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
            return "unknown_item", set(), []
        if not items:
            return "nothing_selected", set(), []
        selected = set(items)
        found = [(item, lane, group["id"]) for group in plan["groups"] for lane in ("candidates", "excluded")
                 for item in group[lane] if item.key in selected]
        if len(found) != len(selected) or {item.key for item, _, _ in found} != selected:
            return "unknown_item", set(), []
        if any(not item.ordinary or lane != "candidates" for item, lane, _ in found):
            return "not_offered", set(), []
        return "", selected, list(dict.fromkeys(group_id for _, _, group_id in found))

    @staticmethod
    def _exact_manual(plan: Dict[str, Any], ids: Any, accept_loss: Any, version: Any = None) -> Tuple[str, set]:
        """The exact discards, or why they are refused: only ``view=manual`` ids, only with the loss accepted, only on
        the pages it was read from (a VERSION sent must be the plan's; a copy whose loss names a counted folder inside
        it needs one, since another count may name other bytes), and never a copy whose folder waits for Count."""
        if accept_loss is not True:
            return "loss_not_accepted", set()
        if not isinstance(ids, list) or any(not isinstance(item, str) for item in ids):
            return "unknown_item", set()
        if not ids:
            return "nothing_selected", set()
        known = {item.key: item for group in plan["groups"] for item in [*group["candidates"], *group["excluded"]]}
        if any(item not in known for item in ids):
            return "unknown_item", set()
        if set(ids) - manual_ids(plan):
            return "not_offered", set()
        chosen = [known[item].manual for item in ids]
        if version is not None and version != version_of(plan):
            return "view_changed", set()
        if any(needs_count(offer) for offer in chosen):
            return "not_offered", set()  # offered once Count sizes it whole
        return ("view_changed", set()) if version is None and any(offer.get("nested") for offer in chosen) else ("", set(ids))

    # ---- the mind's request (owner Q3 = A, 05.11.2026) --------------------------------------

    def request(self, data_root: Any, repo_dir: Any, *, actor: str, request_id: str,
                dry_run: bool = False, notify: Optional[Callable[[str], Any]] = None,
                refusal_writer: Optional[Callable] = None, exact: Any = _WHOLE_POOL) -> Dict[str, Any]:
        """List/run the ordinary pool or act on exact ids of the held plan. Both reuse Free's Keep and custody checks.
        Settle this request by id and notify Main when an admitted request ends."""
        root = pathlib.Path(data_root)
        with self._lock:
            if self._last_admitted_request == request_id:
                return {"started": False, "reason": "duplicate"}
        answered = effect_answered(root, request_id)
        if answered:
            return {"started": False, "reason": "duplicate"}
        request = {"request_id": request_id, "actor": actor, "dry_run": dry_run,
                   "notify": notify, "requested_at": utc_now_iso()}
        if answered is None:
            refusal = RECEIPT_UNREADABLE
        elif exact is _WHOLE_POOL:
            refusal = self._begin(root, pathlib.Path(repo_dir), request)
        else:
            refusal = plan_request_refusal(exact) or ("selection_conflict" if dry_run or exact["action"] != "remove" else "")
            if not refusal:
                request.update(plan_id=exact["plan_id"], items=exact["items"])
                refusal = self.start(root, repo_dir, exact["plan_id"], None, items=exact["items"],
                                     version=exact.get("version"), request=request)["reason"]
        if refusal and refusal != "duplicate":
            writer = refusal_writer or (queue_receipt if refusal == RECEIPT_UNREADABLE else write_receipt)
            writer(root, {"request_id": request_id, "actor": actor, "state": "failed",
                          "refusal": refusal, "requested_at": request["requested_at"]})
        return {"started": not refusal, "reason": refusal}

    def _continue_request(self, root: pathlib.Path, repo_dir: pathlib.Path, plan: Optional[Dict[str, Any]]) -> None:
        """After the request's preview: start its run, or settle a dry run / an empty pool / a failed listing / the
        owner's Stop before the run began (the plan then stays for the owner to read)."""
        with self._lock:
            request = self._request
        if request is None:
            return
        if plan is None:
            self._finish_request(root, {"state": "failed", "refusal": "preview_failed", "error": self._error})
            return
        summary = {"pool": pool(plan), "groups": [group_view(group) for group in plan["groups"]]}
        if request["dry_run"]:
            self._finish_request(root, {"state": "done", "preview": summary,
                                        "page": page(plan, "pool", None, 0, REQUEST_PAGE_SIZE)})
            return
        items = sorted(ordinary_ids(plan))
        with self._lock:
            request["preview"] = summary  # before the run starts: it may finish and write the receipt first
        started = self.start(root, repo_dir, plan["id"], None, items=items) if items else {"started": False, "reason": "nothing_selected"}
        if not started["started"]:  # stopped, or no thread for the run: a failure; an empty pool: done
            failed = started["reason"] in ("stopped", "start_failed")
            self._finish_request(root, {"state": "failed" if failed else "done", "refusal": started["reason"]})

    def _finish_request(self, root: pathlib.Path, facts: Dict[str, Any]) -> None:
        """Record the request's receipt once, then tell Main (the mind's run is the owner's to see)."""
        with self._lock:
            request, self._request = self._request, None
            if request is not None and self._state == "ready" and self._cancel.is_set():
                self._stop_finished("listing")  # the complete list stands, its pending request did not run
                facts.update(state="failed", refusal="stopped")
            if request is not None and self._last_stop:  # this request's Stop as the tray says it, an unconfirmed exit kept
                facts["stop"] = dict(self._last_stop)
        if request is None:
            return
        notify = request.pop("notify", None)
        finish_receipt(root, {**request, **facts, "finished_at": utc_now_iso()}, notify)

    def cancel(self, operation: Any = None) -> bool:
        """Stop the listing (nothing is kept), the count (the plan stays as it was) or the run (what was freed stays
        freed); a request's run that has not begun yet never begins. OPERATION (``free.operation``) stops only that
        one: a Stop meant for one that ended never reaches the next; none named stops whatever runs."""
        with self._lock:
            active = self._state in ("listing", "measuring", "running") or (self._state == "ready" and self._request is not None)
            current = self._operation if active and self._busy() else None
            if current is None or (operation is not None and operation != current):
                return False
            self._cancel.set()
            process = self._process
        self._signal(process)
        return True

    def _stop_finished(self, phase: Any, unconfirmed: bool = False) -> None:
        """Under the owner lock, publish the end for the same operation that accepted Stop, however it ended (stopped,
        failed or done). Its own child not seen to exit keeps it ``exit_unconfirmed`` whichever path reports it."""
        if self._operation and self._cancel.is_set():
            unconfirmed = unconfirmed or bool(self._unconfirmed_exits) or any(
                child is not None and self._running(child) for child in (self._process, *self._unseen))
            self._last_stop = {"operation": self._operation, "phase": phase,
                               "state": "exit_unconfirmed" if unconfirmed else "stopped"}

    def stop(self) -> None:
        self._stopped.set()  # never under the lock a page request holds: Panic must not wait
        for process in (self._process, *self._survivors):  # the counting thread publishes each child, then rechecks Stop
            self._signal(process)

    def _publish(self, process: Any) -> None:  # at Popen's return, before its custody record: no lock, no I/O
        self._process = process  # Stop and Cancel set their flag, then read this; a flag already set ends it here
        if self._cancel.is_set() or self._stopped.is_set():
            self._signal(process)

    def _release(self) -> None:
        """The published child's read ended: forget it, unless not seen to exit (a kill refused, a custody record or a read
        failed before its wait): then it stays in the exit census and under the server's Stop until it exits, never under a
        later operation's Cancel. Kept before it is unpublished: a Stop meanwhile reads one or the other."""
        with self._lock:
            process = self._process
            self._survivors = [child for child in (*self._survivors, process) if child is not None and self._running(child)]
            if any(child is process for child in self._survivors):
                self._unseen = [*self._unseen, process]  # this operation's: its Stop may not say "stopped"
            self._process = None

    def live_children(self) -> list:
        """Exit census after Stop: the counting child or Git read and any earlier one not seen to exit, else the
        listing, counting or run thread, else a thread inside an admission."""
        process, thread, admitting = self._process, self._thread, self._admitting
        if children := [child for child in (process, *self._survivors) if child is not None and self._running(child)]:
            return children
        if thread is not None and thread.is_alive():
            return [thread]
        return [admitting] if admitting is not None else []

    @staticmethod
    def _running(child: Any) -> bool:
        """Not seen to exit: its poll answers None, or cannot answer (an exit it cannot confirm is no exit)."""
        with contextlib.suppress(Exception):
            return child.poll() is None
        return True

    @staticmethod
    def _signal(process) -> None:
        if process is not None:
            if hasattr(process, "_ouroboros_group_held") or getattr(process, "_ouroboros_containment_attempted", False):
                from ouroboros.tools.shell_process import _kill_process_group
                _kill_process_group(process)  # no witness wait in a request; the reading owner can retry
                return
            with contextlib.suppress(OSError):
                process.kill()

    # ---- the preview ------------------------------------------------------------------------

    def _phase(self, stage: str, total: int = 0) -> None:
        self._checkpoint()
        with self._lock:
            self._stage, self._progress = stage, {"done": 0, "total": total}

    def _checked(self, rows: Any, stage: str = "") -> Iterator[Any]:
        if stage:
            self._phase(stage, len(rows))
        for done, row in enumerate(rows, 1):
            self._checkpoint()
            yield row
            if stage:
                with self._lock:
                    self._progress["done"] = done

    def _candidates(self, root: pathlib.Path) -> List[Dict[str, Any]]:
        from ouroboros import body_candidate, owner_keep, worktree_removal
        from ouroboros.workspace_residual import IndexControl, discard_offer, is_nested_repository_entry, plain_copy_verdict
        from ouroboros.copy_environments import environment_verdict, scratch_owner
        from ouroboros.headless import HEADLESS_TASKS_DIR, TASK_DRIVES_DIR, drive_candidates
        from ouroboros.private_copy_read import _copy_owner, made_here, read_records
        from ouroboros.retention import age_cutoff, get_gc_retention_days
        from ouroboros.review_state_custody import source_loan_probe
        from ouroboros.session_scratch import PRODUCER_RETAINED, entry_task_id, retention_hold, scratch_records
        from ouroboros.subagent_worktrees import (
            _record_file, _record_name, _records_dir, _resolve_root, _task_proven_over, snapshot_released,
        )
        from ouroboros.task_status import FINAL_STATUSES
        from ouroboros.test_environment import SCRATCH_MARKER
        from ouroboros.tools.kept_service_outputs import owed_declarations, owed_output_hold

        self._phase("work_folders")
        owed = owed_declarations(root)  # one read of the kept-output debts for this whole preview
        live = self._probe()
        days = get_gc_retention_days()
        cutoff = age_cutoff(days)
        groups: List[Dict[str, Any]] = []

        def new_group(group_id: str) -> Dict[str, Any]:
            return {"id": group_id, "candidates": [], "excluded": [], "in_use": 0, "unreadable": 0}

        if GROUP_WORK_FOLDERS in self._offered:
            from ouroboros.drive_use import DriveUse
            from ouroboros.task_custody import drive_use_observation

            group = new_group(GROUP_WORK_FOLDERS)
            use = DriveUse(root, live, stop=self._closed)
            lent = source_loan_probe(root)  # the retirer's loan gate: the loans are read once for every folder below
            for layout, base in (("headless", root / HEADLESS_TASKS_DIR), ("direct", root / TASK_DRIVES_DIR)):
                if not base.is_dir():
                    continue
                for task_id, status, at, inside, fact in drive_candidates(base, root, cutoff, self._closed, record=False):
                    if self._closed():
                        raise _Stopped()
                    item = _Candidate(GROUP_WORK_FOLDERS, f"{layout}:{task_id}", base / task_id, layout, inside_wait=inside, task=task_id)
                    item.eligible_after = _eligible_after(at, days)
                    # No readable row: shown, never freed.
                    alive = use.liveness(task_id) if fact and status in FINAL_STATUSES else False
                    cause = "task_result_unreadable" if not fact else "task_not_terminal" if status not in FINAL_STATUSES else (
                        "liveness_unknown" if alive is None else "task_live" if alive else "")
                    if not cause:
                        drive = item.path / "data" if layout == "headless" else item.path
                        proof = drive_use_observation(use, drive, task_id)
                        cause = proof.reason or lent(drive)
                        if proof.related and proof.ended:
                            item.eligible_after = _eligible_after(max(at or 0, proof.ended), days)
                            item.inside_wait |= proof.ended > cutoff
                    _sorted_into(root, group, "unreadable" if not fact else "in_use" if cause else "offer", item, cause)
            groups.append(group)
        self._phase("copy_records")
        read = read_records(root, checkpoint=self._checkpoint)
        rows = read.rows
        inventory = {"run": partial(self._read_git, root), "index_control": IndexControl(self._checkpoint, self._read_work)}
        open_ids: Optional[set] = None
        if any(row.get("kind") == "delegated_exec" for row in rows):
            try:
                from ouroboros.delegate_custody import open_snapshot_ids

                open_ids = open_snapshot_ids(root)
            except Exception:
                log.debug("Delegated custody unreadable: snapshots stay out of the preview", exc_info=True)
        copies_group: Optional[Dict[str, Any]] = None
        if GROUP_WORKING_COPIES in self._offered:
            group = copies_group = new_group(GROUP_WORKING_COPIES)
            for row in self._checked(rows, "working_copies"):
                path = pathlib.Path(str(row.get("path") or ""))
                if not row.get("path") or not path.exists():
                    continue  # nothing on disk to free; the cadence forgets the row
                kind, task_id = str(row.get("kind") or ""), str(row.get("task_id") or "")
                if kind == "delegated_exec":
                    # Offered by the retirer's own proof (D6): a snapshot whose task is not proven
                    # over, or that custody holds, is in use; unreadable custody is shown, never freed.
                    snapshot = str(row.get("snapshot_id") or "")
                    item = _Candidate(GROUP_WORKING_COPIES, f"snapshot:{snapshot}", path, "delegated", task=task_id, row=row)
                    item.eligible_after = _eligible_after(float(row.get("created_at") or 0), 0)
                    kept = owner_keep.is_kept(root, task_id)  # the proof reads the keep too: name it, not "in use"
                    _sorted_into(root, group, "in_use" if kept else "unreadable" if open_ids is None else "offer"
                                 if snapshot_released(row, open_ids, data_dir=root, live=live, owed=owed) else "in_use", item,
                                 owner_keep.OWNER_KEEP if kept else "")
                    continue
                item = _Candidate(GROUP_WORKING_COPIES, f"{kind or 'plain'}:{_record_name(path)}", path, kind or "plain",
                                  task=task_id, row=row)
                made = max(float(row.get("created_at") or 0), float(row.get("used_at") or 0))  # the pass's term, early or not:
                item.eligible_after = _eligible_after(made, 0 if made + days * 86400 > time.time() and worktree_removal.early_release(row, root, live) else days)
                over = body_candidate._recorded_terminal(task_id, root) and not body_candidate.live_lineage_processes(
                    root, task_id) and not (kind == "body_candidate" and body_candidate._capture_owed(row, root, owed))
                reason, verdict = "", {}
                if over and kind == "body_candidate":
                    if body_candidate._retained_scratch(row, classify=True, record_witness=False):
                        reason = "retained_evidence"
                    elif row.get("retiring"):
                        with own_commands(CommandOwner(self._checkpoint, self._closed, inventory["run"], self._read_work)):
                            reason = worktree_removal.candidate_retry_refusal(row, path, body_candidate.PIN_PREFIX)
                    else:
                        work = body_candidate.unique_work(row, **inventory)
                        if gitlinks := work.get("held_gitlinks"):
                            reason, item.cause_path = "populated_gitlink", gitlinks[0]
                        elif not work.get("readable"):
                            reason = "capture_incomplete"
                        elif any(is_nested_repository_entry(path, rel) for rel in work.get("ignored") or ()):
                            reason = "unproven_excluded_inputs"
                elif over:
                    over = live(task_id) is False
                    verdict = plain_copy_verdict(row, root, owed=owed, **inventory) if over else {}
                    reason = "" if verdict.get("remove", True) else verdict["reason"]
                    item.cause_path = verdict.get("unlistable_directory")
                if reason and owner_keep.is_kept(root, task_id):  # the keep is what holds it now
                    reason, item.cause_path = "owner_keep", None
                _sorted_into(root, group, "in_use" if not over or reason else "offer", item, reason)
                if reason == "capture_unproven":
                    item.cause = verdict.get("cause") or item.cause  # e.g. the folder Git could not list
                    # The verdict's Git read, no second listing or size walk (the marker check still walks)
                    offer = discard_offer(row, root, live, _resolve_root(None, path), work=verdict.get("work"), walk=False, **inventory)
                    item.manual = None if offer["refusal"] else held_offer(offer)  # for the plan's life: the largest paths only
            groups.append(group)
        self._phase("other_folders")
        if {GROUP_REVIEW_EVIDENCE, GROUP_REVIEW_CHECKOUTS} & set(self._offered):
            from ouroboros import review_checking_prune as seats

            seat_causes: dict = {}
            homes = seats.finished_seat_homes(root, live, self._closed, causes=seat_causes)  # one proof per seat task (per home for a pseudo owner) for both groups
            if GROUP_REVIEW_EVIDENCE in self._offered:
                group = new_group(GROUP_REVIEW_EVIDENCE)
                for home, verdict, task_id in self._checked(homes):
                    _sorted_into(root, group, verdict, _Candidate(GROUP_REVIEW_EVIDENCE, f"seat:{home.name}", home, "seat", task=task_id),
                                 seat_causes.get(home, ""))
                groups.append(group)
            if GROUP_REVIEW_CHECKOUTS in self._offered:
                group = new_group(GROUP_REVIEW_CHECKOUTS)
                causes: dict = {}
                for entry, verdict in self._checked(seats.orphan_review_checkouts(root, live, homes, causes=causes, stop=self._closed)):
                    _sorted_into(root, group, verdict, _Candidate(GROUP_REVIEW_CHECKOUTS, f"checkout:{entry.name}", entry, "checkout"), causes.get(entry, ""))
                groups.append(group)
        from ouroboros.unindexed import COPIES

        # Older copies sit at the root, new ones in COPIES: one name can stand in both, so an id is the full path (``_record_name``).
        # The root may be a folder with the owner's own work: what bears no sign of Ouroboros (``made_here``) is not listed at all.
        folders = [_resolve_root(), _resolve_root() / COPIES]
        listing = {entry: made for folder in folders if folder.is_dir() and not folder.is_symlink()
                   and {GROUP_LOST_COPIES, GROUP_SERVICE_FOLDERS} & set(self._offered)
                   for entry in self._checked(sorted(folder.iterdir())) if entry.name != COPIES and (made := made_here(entry, root))}
        recorded = {str(pathlib.Path(str(row["path"])).resolve(strict=False)) for row in self._checked(rows) if row.get("path")}
        named_unreadable: set = set()
        if GROUP_LOST_COPIES in self._offered:
            # A copy's record precedes its folder, so a folder no record names is no copy being made.
            group = new_group(GROUP_LOST_COPIES)
            for entry in self._checked(listing):
                if entry.name.endswith(".env") or str(entry.resolve(strict=False)) in recorded:
                    continue
                item = _Candidate(GROUP_LOST_COPIES, f"lost:{_record_name(entry)}", entry, "lost", owner=_copy_owner(entry.name),
                                  row={"made": listing[entry]})
                if read.unlistable or read.import_pending or _record_file(entry, root).name in read.unreadable:
                    named_unreadable.add(_record_file(entry, root).name)
                    _sorted_into(root, group, "unreadable", item)  # a record may name it: unread is not unregistered
                    continue
                alive = live(item.owner)
                _sorted_into(root, group, "in_use" if alive is not False else "offer", item,
                             "liveness_unknown" if alive is None else "task_live" if alive else "")
            groups.append(group)
        if copies_group is not None:  # a record whose folder this listing did not reach is still named
            for name in sorted(read.unreadable - named_unreadable):
                _sorted_into(root, copies_group, "unreadable",
                             _Candidate(GROUP_WORKING_COPIES, f"record:{name}", _records_dir(root) / name, "record"))
        if GROUP_SERVICE_FOLDERS in self._offered:
            group = new_group(GROUP_SERVICE_FOLDERS)
            for entry in self._checked(listing):  # a copy's environment folder beside it, once the copy is gone
                if entry.name.endswith(".env") and not os.path.lexists(entry.with_name(entry.name[:-len(".env")])):
                    declared = str((scratch_owner(entry) or {}).get("task_id") or "")
                    item = _Candidate(GROUP_SERVICE_FOLDERS, f"env:{_record_name(entry)}", entry, "env", task=declared,
                                      owner=declared or _copy_owner(entry.name[:-len(".env")]), row={"made": listing[entry]})
                    owes = owed_output_hold(root, entry, owed=owed)
                    why = owes or environment_verdict(entry, root, live)
                    if not why:  # the ordinary pool's own kind: a declared environment
                        item.ordinary, item.kind = True, "environment"
                        item.eligible_after = _eligible_after((entry / SCRATCH_MARKER).stat().st_mtime, days)
                    _sorted_into(root, group, "in_use" if owes or live(item.owner) is not False else "offer", item,
                                 why if owes or why == "in_use" else "")
            for runs in (folder / ".test-evidence" for folder in folders):  # runs inside copies without a task drive
                for run in self._checked(sorted(runs.iterdir()) if runs.is_dir() and not runs.is_symlink() else ()):
                    if made := made_here(run, root):
                        _sorted_into(root, group, "offer" if _run_finished(run) else "in_use", _Candidate(
                            GROUP_SERVICE_FOLDERS, f"test_run:{_record_name(run)}", run, "test_run", row={"made": made}))
            # A producer-retained session scratch is owner-removable only after its marker's
            # words and the loss are shown in the existing explicit-discard form.  One row per
            # handoff entry keeps the trash remover's whole-entry boundary intact.
            producer_entries: Dict[pathlib.Path, List[Dict[str, Any]]] = {}
            for row in self._checked(scratch_records(root, include_holds=False)):  # no task's hold is judged for a trash row
                record = pathlib.Path(str(row.get("record") or ""))
                if row.get("holder") != "trash" or not row.get("valid") or not row.get("path") or len(record.parents) < 3:
                    continue
                entry = record.parents[2]
                if entry.parent.name != "custody_trash" or not entry.is_dir() or entry.is_symlink():
                    continue
                hold = retention_hold(pathlib.Path(str(row["path"])))
                if hold is not None and hold["class"] == PRODUCER_RETAINED and not owed_output_hold(root, row["path"], owed=owed):
                    producer_entries.setdefault(entry, []).append({**row, "example": hold["example"]})
            for entry, held in sorted(producer_entries.items(), key=lambda pair: pair[0].name):  # ``rows`` stays the copies'
                examples = [str(row.get("example") or "producer-retained session scratch") for row in held]
                loss = "; ".join(dict.fromkeys(examples))
                paths = list(dict.fromkeys(row["path"] for row in held))  # what the entry holds, and what its size is
                item = _Candidate(GROUP_SERVICE_FOLDERS, f"producer_retained:{entry.name}", entry, "producer_retained",
                                  task=entry_task_id(entry.name), row={"loss": loss, "scratch_paths": paths})
                item.reason, item.cause, item.kind = "retained_evidence", PRODUCER_RETAINED, "scratch"
                item.manual = {"signature": None, "unsaved_count": 0, "unsaved_bytes": 0, "unsaved": [],
                               "keep_branch": False, "producer_retained": True, "loss": loss, "paths": paths}
                group["excluded"].append(item)
            groups.append(group)
        if GROUP_RESULT_PINS in self._offered:
            # Held by custody (no disposition) while its task is over and its checkout is gone: only the pins remain.
            group = new_group(GROUP_RESULT_PINS)
            for row in self._checked(rows):
                snap = str(row.get("snapshot_id") or "")
                if row.get("kind") != "delegated_exec" or not (row.get("baseline_ref") or row.get("result_ref")) \
                        or os.path.lexists(str(row.get("path") or "")) or (open_ids is not None and snap not in open_ids):
                    continue  # a checkout is G2's; a snapshot custody releases goes with the custody GC
                verdict = "unreadable" if open_ids is None else "offer" if _task_proven_over(
                    str(row.get("task_id") or ""), root, live) else "in_use"
                _sorted_into(root, group, verdict, _Candidate(GROUP_RESULT_PINS, f"pins:{snap}", pathlib.Path(
                    str(row.get("path") or "")), "pins", task=str(row.get("task_id") or ""), row=row))
            groups.append(group)
        if GROUP_STORED_PAYLOADS in self._offered:  # each proposal one manual object (``payload_release.free_group``)
            from ouroboros.payload_release import free_group
            self._checkpoint()
            groups.append(free_group(root, live, new_group(GROUP_STORED_PAYLOADS), lambda key, path, task: _Candidate(
                GROUP_STORED_PAYLOADS, key, path, "payload", task=task)))
        return groups

    def _sizes(self, root: pathlib.Path, repo_dir: pathlib.Path, items: List[_Candidate]) -> Dict[int, Tuple[Optional[int], int]]:
        """Every item's size and unreadable entries, by ``id``: each folder in the count child, each pin pair
        through Git. A marked scratch handoff is the size of the scratch it holds, summed (unknown when any part
        is), never of its small entry. The items stay as they are: ``_measure`` publishes sized copies."""
        from ouroboros.startup_historical_audit import read_job_lines, spawn_maintenance_job
        from ouroboros.storage import PURPOSE

        sizes: Dict[int, Tuple[Optional[int], int]] = {}
        by_path: Dict[str, List[_Candidate]] = {}
        owed: Dict[int, List[Any]] = {}  # per item: [parts still to size, bytes so far (None: unknown), unreadable]
        with self._lock:
            self._progress = {"done": 0, "total": len(items)}
        for item in items:
            if item.layout == "pins":
                sizes[id(item)] = (self._pins_size(root, item.row), 0)
                with self._lock:
                    self._progress["done"] += 1
                continue
            parts = item.row["scratch_paths"] if item.layout == "producer_retained" else [str(item.path)]
            owed[id(item)] = [len(parts), 0, 0]
            for part in parts:
                by_path.setdefault(str(part), []).append(item)
        if not by_path:
            return sizes
        self._checkpoint()  # nothing starts after a Stop
        try:  # published by the spawn itself: a refused custody record raises with the child perhaps alive
            process = spawn_maintenance_job(root, repo_dir, PURPOSE, args=("--size-paths",), stdin=subprocess.PIPE, on_spawn=self._publish)
            if self._closed():
                self._signal(process)
            try:  # one JSON string per line: ASCII on the pipe, the exact path back (storage.main)
                process.stdin.write("".join(f"{json.dumps(path)}\n" for path in by_path).encode("ascii"))
                process.stdin.close()
            except (OSError, ValueError):
                pass

            def on_line(raw: bytes) -> None:
                try:
                    line = json.loads(raw)
                except ValueError:
                    return
                if not isinstance(line, dict):
                    return
                if line.get("event") == "size" and str(line.get("path")) in by_path:
                    size = line.get("bytes")
                    size = size if isinstance(size, int) and not isinstance(size, bool) else None
                    for item in by_path[str(line["path"])]:
                        part = owed[id(item)]
                        part[0] -= 1
                        part[1] = None if size is None or part[1] is None else part[1] + size
                        part[2] += line.get("unreadable") if isinstance(line.get("unreadable"), int) else 0
                        if part[0] == 0:
                            sizes[id(item)] = (part[1], part[2])
                            with self._lock:
                                self._progress["done"] += 1
                elif "status" in line and line.get("status") != "finished":
                    raise RuntimeError(str(line.get("message") or "The sizes could not be read."))

            exit_code = read_job_lines(process, on_line, self._signal)
        finally:  # a Stop outranks the count's own failure and says whether its child was seen to exit
            child = self._process
            self._release()
            self._checkpoint(unconfirmed=child is not None and self._running(child))
        if exit_code != 0:
            raise RuntimeError("The sizes could not be read.")
        return sizes

    def _pins_size(self, root: pathlib.Path, row: Dict[str, Any]) -> Optional[int]:
        """Bytes that go once these pins do: what only they reach (Git 2.31+), or None when Git cannot say within 120 s."""
        from ouroboros import body_git_store, subagent_worktrees

        refs = [str(row.get(key) or "") for key in ("baseline_ref", "result_ref") if row.get(key)]
        cmd = ["git", "rev-list", "--disk-usage", "--objects", *refs, "--not", *(f"--exclude={ref}" for ref in refs), "--all"]
        where, env = str(row.get("git_dir") or row.get("target_root") or "."), subagent_worktrees.isolated_git_env()
        try:
            done = None if body_git_store.term(row.get("git_dir") or os.path.join(where, ".git")) == "never" else self._read_git(
                root, cmd, purpose="storage_free_pins", cwd=where, env={**env, "GIT_OPTIONAL_LOCKS": "0"},
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, timeout=120)
            size = 0 if not done else int(done.stdout) if done.returncode == 0 and (done.stdout or "").strip().isdigit() else None
        except Exception:
            log.debug("Pins of %s not sized", row.get("snapshot_id"), exc_info=True)
            size = None
        self._checkpoint()  # a normal return can race Stop; do not replace an already witnessed _Stopped
        return size

    @contextlib.contextmanager
    def _watch_command(self):
        """Record unknown exit before best-effort readers can swallow it. A completed effect returns its result."""
        from ouroboros.work_domain import exit_unconfirmed

        if self._closed():
            stopped = _Stopped()
            stopped.process_not_started = True
            raise stopped
        try:
            yield
        except Exception as exc:
            unconfirmed = exit_unconfirmed(exc) or getattr(exc, "tree_ended", None) is False
            self._unconfirmed_exits += unconfirmed
            if self._closed():
                stopped = _Stopped(unconfirmed=unconfirmed)
                stopped.tree_ended = getattr(exc, "tree_ended", None)
                stopped.process_not_started = getattr(exc, "process_not_started", None) is True
                raise stopped from exc  # retain proof while unwinding past best-effort readers
            raise

    def _read_work(self, argv, *, stop=None, **options):
        """A mapped command's CLI and backend both belong to this operation's Stop."""
        from ouroboros import work_domain

        with self._watch_command():
            stopped = self._closed if stop is None else lambda: self._closed() or stop() is True
            return work_domain._confirmed(work_domain.run_in_work(argv, stop=stopped, **options), argv[0])

    def _read_git(self, root: pathlib.Path, cmd: list, *, purpose="storage_free_listing", timeout=300, **options) -> subprocess.CompletedProcess:
        """One owned Git tree per read, including pin sizing; mapped reads also own the container group."""
        from ouroboros import work_domain
        from ouroboros.install_identity import require_owned_root
        from ouroboros.platform_layer import merge_hidden_kwargs, subprocess_new_group_kwargs
        from ouroboros.process_custody import record_process
        from ouroboros.tools.shell_process import CommandStopped, communicate_or_stop, contained_popen, retire_tracked, tracked_start

        def local(words, *, timeout, input=None, check=False, capture_output=False, **kwargs):
            if capture_output:
                kwargs.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            kwargs.setdefault("stdin", subprocess.DEVNULL if input is None else subprocess.PIPE)
            self._checkpoint()
            pins_root = require_owned_root(root) if purpose == "storage_free_pins" else None
            try:
                with tracked_start() as publish:
                    flags = merge_hidden_kwargs({**subprocess_new_group_kwargs(), **kwargs})
                    self._checkpoint()
                    proc = contained_popen(subprocess.Popen, words, **flags)
                    self._publish(publish(proc))
                if pins_root is not None:
                    try:
                        record_process(pins_root, pid=proc.pid, cmd=words, purpose=purpose, scope="session")
                    except Exception as exc:
                        try:
                            communicate_or_stop(proc, 0, lambda: True, tracked=True)
                        except CommandStopped as ended:
                            exc.exit_observed = ended.exit_observed
                        raise
                out, err = communicate_or_stop(proc, timeout, self._closed, tracked=True, input_data=input)
                if not retire_tracked(proc):
                    exc = OSError("Git output arrived, but its process tree did not confirm exit")
                    exc.exit_observed = False
                    raise exc
                result = subprocess.CompletedProcess(words, proc.returncode, out, err)
                if check:
                    result.check_returncode()
                return result
            finally:
                self._release()

        with self._watch_command():
            result = work_domain.run(cmd, local_run=local, stop=self._closed, timeout=timeout, **options)
            if result.returncode:
                self._checkpoint()
            return result  # a confirmed effect must reach its caller before another checkpoint

    def _measure(self, root: pathlib.Path, repo_dir: pathlib.Path, plan: Dict[str, Any]) -> None:
        """Count every object PLAN offers and every one it offers by hand (a payload offer is sized by its files
        already), and each folder inside a copy offered by hand: its loss names those bytes once read whole, else the
        folder waits for the next count. A complete count is published at once as the plan's next revision: the
        same objects, as copies with their sizes. Stop or a failure publishes nothing: the plan stays as it was. A Stop
        this count accepted ends it as stopped even when it also failed: the failure is only logged."""
        counted = [item for group in plan["groups"] for item in group["candidates"]] + [
            item for group in plan["groups"] for item in group["excluded"] if item.manual and item.layout != "payload"]
        parts = {id(item): [(rel, _Candidate(item.group, item.key, item.path / rel, "nested")) for rel in item.manual["nested"]]
                 for item in counted if item.manual and item.manual.get("nested")}
        ready = None
        error, unconfirmed = None, False
        try:
            sizes = self._sizes(root, repo_dir, counted + [part for listed in parts.values() for _rel, part in listed])
            self._checkpoint()
            ready = counted_plan(plan, sizes, parts)
        except _Stopped as exc:
            unconfirmed = exc.unconfirmed
        except Exception as exc:
            log.warning("Storage free count failed", exc_info=True)
            error = _failure(exc)
        with self._lock:
            if ready is not None and not self._closed():
                self._plan = ready
            elif self._closed():
                self._stop_finished("measuring", unconfirmed)
                error = None
            self._state, self._error = "ready", error

    def _list(self, root: pathlib.Path, repo_dir: pathlib.Path) -> None:
        """Discovery only: every object named and sorted, ready with no size (``measure`` counts on request). A Stop
        this listing accepted ends it as stopped even when it also failed: nothing is published either way."""
        started, unconfirmed = utc_now_iso(), False
        try:
            groups = self._candidates(root)
            self._phase("names")
            _name_items(root, [item for group in groups for item in [*group["candidates"], *group["excluded"]]], self._checkpoint)
            self._checkpoint()
            ready = rank_plan({"id": uuid.uuid4().hex[:12], "revision": 0, "started_at": started,
                               "finished_at": utc_now_iso(), "groups": groups})
            with self._lock:
                self._checkpoint()  # #3991: a Stop during naming publishes nothing
                self._plan, self._state = ready, "ready"
        except _Stopped as exc:
            unconfirmed = exc.unconfirmed
        except Exception as exc:
            log.warning("Storage free preview failed", exc_info=True)
            with self._lock:
                failed = not self._closed()
                if failed:
                    self._state, self._plan, self._error = "failed", None, _failure(exc)
            if failed:
                self._continue_request(root, repo_dir, None)
                return
        else:
            self._continue_request(root, repo_dir, ready)  # the mind's request, if this preview served one
            return
        with self._lock:
            self._state, self._plan = "idle", None
            self._stop_finished("listing", unconfirmed)
        self._finish_request(root, {"state": "failed", "refusal": "stopped"})

    # ---- the run ----------------------------------------------------------------------------

    def _free(self, root: pathlib.Path, plan: Dict[str, Any], chosen: List[str], selected: Optional[set] = None,
              discards: Optional[set] = None) -> None:
        from ouroboros.store import supervisor_row

        started = time.monotonic()
        # The run's own copies: a cause it meets or the bytes a release moved never change the plan's pages or order.
        lists = {group["id"]: [copy.copy(item) for item in group["candidates"] if selected is None or (item.ordinary and item.key in selected)]
                 for group in plan["groups"] if group["id"] in chosen}
        manual = [copy.copy(item) for group in plan["groups"] for item in group["excluded"] if item.key in (discards or ())]
        for item in manual:
            if item.layout == "payload":
                item.row = item.row.copy()  # release stamps this run's operation on the row
        items = [item for listed in lists.values() for item in listed] + manual
        run: Dict[str, Any] = {"groups": chosen, "selected": len(items), "done": 0, "moved": [], "trash": {}, "removed": [],
                               "kept": {}, "kept_items": {}, "failed": [], "items": items,
                               "scratch": {item.key: item.row["scratch_paths"] for item in manual if item.layout == "producer_retained"},
                               "sizes": {item.key: item.bytes for item in items}, "free_before": _free_bytes(root),
                               "stopped": False, "error": None}
        with self._lock:
            self._run = run
        unconfirmed = False
        try:
            with own_commands(CommandOwner(self._checkpoint, self._closed, partial(self._read_git, root),
                                           self._read_work, self._watch_command)):
                for group_id, listed in lists.items():
                    free = {GROUP_WORK_FOLDERS: self._free_drives, GROUP_WORKING_COPIES: self._free_copies,
                            GROUP_REVIEW_EVIDENCE: self._free_seats, GROUP_REVIEW_CHECKOUTS: self._free_checkouts,
                            GROUP_RESULT_PINS: self._free_pins}.get(group_id, self._free_leftovers)
                    free(root, listed, run)
                self._free_manual(root, manual, run)
                self._checkpoint()
        except _Stopped as exc:
            run["stopped"] = run["done"] < run["selected"] or exc.interrupted
            unconfirmed = exc.unconfirmed
        except Exception as exc:
            log.warning("Storage free run failed", exc_info=True)
            run["stopped"], run["error"] = (True, None) if self._closed() else (False, type(exc).__name__)
        if run["moved"]:
            _ask_trash()  # once more as the run ends, stopped or failed alike: what moved is the trash lane's to delete
        with self._lock:
            self._state = "stopped" if run["stopped"] else "failed" if run["error"] else "done"
            self._stop_finished("running", unconfirmed)  # a Stop accepted after the last item too: the run stays done
            self._plan = {**plan, "finished_at": utc_now_iso()}
        run, settled = self._settled(root, run)
        view = run_view(run, settled, _free_bytes(root))
        with self._lock:
            actor = str((self._request or {}).get("actor") or "owner")
        self._record(root, view, time.monotonic() - started, settled, list(run["failed"]), dict(run["kept_items"]),
                     {item.key: {"unsaved_count": item.manual["unsaved_count"], "unsaved_bytes": loss(item.manual)[0]}
                      for item in manual},
                     {item.key: item.cause for item in run["items"] if item.key in run["kept_items"] and item.cause}, actor=actor)
        supervisor_row(root, "storage_free", {"phase": self._state, "actor": actor, "duration_seconds": round(time.monotonic() - started, 2),
                                               **{key: view[key] for key in ("groups", "selected", "removed", "removed_bytes",
                                                                             "deleting", "deleting_bytes", "bytes_complete", "stuck",
                                                                             "kept", "failed", "not_started", "free_before",
                                                                             "free_after")}})
        self._finish_request(root, {"state": "failed" if run["error"] else "done",
                                    "outcome": {**view, "kept_items": dict(run["kept_items"])}})

    @staticmethod
    def _record(root: pathlib.Path, view: StorageFreeRun, seconds: float, settled: Tuple[List[str], ...],
                failed: List[str], kept_ids: Dict[str, str], discards: Optional[Dict[str, Any]] = None,
                causes: Optional[Dict[str, str]] = None, actor: str = "owner") -> None:
        try:
            from ouroboros.server_maintenance import _prune_event

            # The folders by the ids the preview named them with (a work folder: ``layout:task_id``), as the
            # cadence's own prune names what it removed: who removed a task's folder is then one search.
            removed, deleting, stuck = settled
            _prune_event("storage_free", RUN_EVIDENCE, report={
                **view, "actor": actor, "duration_seconds": round(seconds, 2), "removed_ids": removed, "deleting_ids": deleting,
                "stuck_ids": stuck, "failed_ids": failed, "kept_ids": kept_ids,
                **({"kept_causes": causes} if causes else {}),
                **({"manual_discards": discards} if discards else {})})
        except Exception:
            log.debug("storage_free event not recorded", exc_info=True)

    def _tick(self, run: Dict[str, Any], count: int, moved: Tuple[str, ...] = (), trash: Optional[Dict[str, str]] = None,
              stays: Tuple[Tuple[_Candidate, str], ...] = (), removed: Tuple[str, ...] = ()) -> None:
        """Progress and what it counts, under one lock: the moves, the TRASH entries they became, what was REMOVED at
        once, and what STAYS with its reason. A read never sees one without the others."""
        with self._lock:
            run["moved"].extend(moved)
            run["trash"].update(trash or {})
            run["removed"].extend(removed)
            for item, reason in stays:
                self._keep(run, item, reason)
            run["done"] = self._progress["done"] = count

    @staticmethod
    def _keep(run: Dict[str, Any], item: _Candidate, reason: str) -> None:
        """One object stays with its reason; a removal that failed for no named reason is ``failed``."""
        item.cause = reason or None
        reason = reason if reason in _KEPT_REASONS or reason == "other" else _reason(reason)
        if reason == "other":
            run["failed"].append(item.key)
            return
        run["kept"][reason] = run["kept"].get(reason, 0) + 1
        run["kept_items"][item.key] = reason

    def _free_drives(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        from ouroboros.headless import prune_headless_task_drives, prune_task_drives

        live, stop = self._probe(), self._closed
        guard = self._interlock(stop)
        by_layout: Dict[str, Dict[str, _Candidate]] = {"headless": {}, "direct": {}}
        for item in candidates:
            by_layout[item.layout][item.key.split(":", 1)[1]] = item
        attempted = run["done"]
        for layout, prune in (("headless", prune_headless_task_drives), ("direct", prune_task_drives)):
            selected = by_layout[layout]
            if not selected:
                continue
            if stop():
                raise _Stopped()
            reached: Dict[str, str] = {}  # every drive a row named, judged once: "" moved, else why it stays
            offsets = dict.fromkeys(("pruned", "skipped", "errors"), 0)
            last: Dict[str, Any] = {key: [] for key in offsets}

            def publish(report: Dict[str, Any]) -> None:
                """Judge only the cumulative report's new rows, then publish moves and what stays before waking the trash
                lane. A move stands: a later row for that drive changes nothing."""
                nonlocal last
                last, fresh, trash = report, {}, report.get("trash") or {}
                for key, start in offsets.items():
                    for row in report[key][start:]:
                        task_id = row["task_id"]
                        if task_id not in selected or task_id in reached or task_id in fresh:
                            continue
                        # Its own trash entry is a move whatever the row says; gone without one, the cadence settled it first.
                        fresh[task_id] = "" if key == "pruned" or task_id in trash or not selected[task_id].path.exists() else (
                            str(row.get("reason") or "other") if "error" not in row else
                            "unreadable_record" if "ValueError" in str(row["error"]) else "other")
                moved = {selected[task_id].key: trash.get(task_id) for task_id, why in fresh.items() if not why}
                self._tick(run, attempted + len(reached) + len(fresh), tuple(moved), {key: name for key, name in moved.items() if name},
                           tuple((selected[task_id], why) for task_id, why in fresh.items() if why))
                reached.update(fresh)
                offsets.update({key: len(report[key]) for key in offsets})
                if moved:
                    _ask_trash()  # from the first drive moved into the trash, while the rest are still settled

            try:
                report = prune(root, retention_days=0, only=list(selected), live=live, guard=guard, stop=stop, budget=None, progress=publish)
            except BaseException:
                publish(last)  # what the pass settled before it failed is the run's
                raise
            publish(report)  # its last rows, a Stop's included
            if report["deferred"]:
                raise _Stopped()
            unnamed = [{"task_id": task_id} for task_id in selected if task_id not in reached]  # gone before it was listed, or failed
            publish({**report, "skipped": [*report["skipped"], *unnamed]})
            attempted += len(reached)

    def _free_copies(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """Rejudge and retire each copy under its record lock; an accepted Stop starts no next copy."""
        from ouroboros.work_domain import present
        from ouroboros.subagent_worktrees import (
            SubagentWorktreeRegistryCorrupt, WorktreeOpsLockBusy, find_execution_snapshot, prune_execution_snapshots, prune_orphans,
        )

        live = self._probe()
        open_ids: Optional[set] = None
        if any(item.layout == "delegated" for item in candidates):
            try:
                from ouroboros.delegate_custody import open_snapshot_ids

                open_ids = open_snapshot_ids(root)
            except Exception:
                open_ids = None  # unreadable custody: no snapshot is freed
        for item in candidates:
            self._checkpoint()
            path, reasons = str(item.row.get("path") or ""), {}
            with self._copy_effect(run, item, reasons):
                try:
                    if item.layout == "delegated":
                        snapshot = item.key.split(":", 1)[1]
                        if open_ids is not None and find_execution_snapshot(snapshot, root) == item.row:
                            prune_execution_snapshots(open_ids, data_dir=root, only=[snapshot], live=live, reasons=reasons)
                    else:
                        prune_orphans(data_dir=root, retention_days=0, live=live, only_rows={path: item.row}, reasons=reasons)
                except WorktreeOpsLockBusy:
                    reasons[path] = "record_busy"
                except SubagentWorktreeRegistryCorrupt:
                    reasons[path] = "record_unreadable"
                if not reasons.get(path):  # Stop before any fresh proof, not before counting a returned refusal.
                    self._checkpoint()
                if not self._closed() and present(item.path) is not False:
                    reasons[path] = self._copy_stays(root, item, item.task, live, reasons.get(path, ""))

    @contextlib.contextmanager
    def _copy_effect(self, run, item, reasons):
        """Count confirmed absence even if Git unregister was stopped. A partial/unknown effect is not untouched."""
        from ouroboros.work_domain import present

        path, before = str(item.row.get("path") or item.path), self._unconfirmed_exits
        try:
            yield
        except (Exception, _Stopped) as exc:
            gone = present(item.path) is False
            if gone or self._unconfirmed_exits != before or reasons.get(path) == "other":
                self._settle(run, item, "" if gone else "other")
                if not gone and isinstance(exc, _Stopped):
                    exc.interrupted = True
            raise
        self._settle(run, item, "" if present(item.path) is False else reasons.get(path) or "other")
        self._checkpoint()  # Stop after a settled item cannot interrupt it.

    def _free_manual(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """The owner's exact discards, one retirer call per copy: a copy that stays says the retirer's reason."""
        from ouroboros import payload_release
        from ouroboros.workspace_residual import discard_unsaved_copy
        from ouroboros.subagent_worktrees import SubagentWorktreeRegistryCorrupt, WorktreeOpsLockBusy

        live = self._probe()
        for item in candidates:
            self._checkpoint()
            if item.layout == "producer_retained":  # its exact entry: a moved drive's keeps its suffix (``_settled``)
                self._settle(run, item, self._free_producer_retained(root, item), moved=True, trash={item.key: item.path.name})
                continue
            if item.layout == "payload":  # the owner's exact choice (``payload_release``): only what moved counts
                reason, size = payload_release.settle(root, item, live, self._interlock(self._closed), owner=self._request is None)
                if moved := item.row.get("published"):
                    item.bytes = run["sizes"][item.key] = size
                    item.cause = reason or None  # a partial batch says so beside its outcome
                self._settle(run, item, "" if moved else reason, moved=True)
                continue
            path, reasons = str(item.row.get("path") or ""), {}
            with self._copy_effect(run, item, reasons):
                try:
                    discard_unsaved_copy(item.row, item.manual["signature"], data_dir=root, live=live, reasons=reasons,
                                         nested=item.manual.get("nested"))
                except WorktreeOpsLockBusy:
                    reasons[path] = "record_busy"
                except SubagentWorktreeRegistryCorrupt:
                    reasons[path] = "record_unreadable"

    @staticmethod
    def _free_producer_retained(root: pathlib.Path, item: _Candidate) -> str:
        """Accept the owner's explicit loss choice: the marker is the producer's hold, and removing it is the
        owner's acceptance. Exactly this handoff entry then goes like a moved drive, by the maintenance
        child's custody-trash remover off the serving process: the entry is touched, so its new identity
        makes that job due, and its settle asks the child. Deleting (or stuck) until the child settles it."""
        from ouroboros import store
        from ouroboros.session_scratch import owner_records, recorded_scratch
        from ouroboros.test_environment import retention_markers
        from ouroboros.workspace_preflight import _RELEASE_MARK

        # Until split, exclude the trash remover's handoff between recheck and marker removal. Never wait for it.
        split = _RELEASE_MARK in item.path.name
        try:
            with contextlib.nullcontext() if split else store.name_lock(root, "custody_trash.lock", timeout_sec=0):
                held = {str(recorded_scratch(owner / "scratch.json")) for owner in owner_records(item.path)}
                paths = item.row["scratch_paths"]
                if not set(paths) <= held:
                    return "changed"
                for scratch in paths:
                    for marker in retention_markers(pathlib.Path(scratch)):
                        marker.unlink(missing_ok=True)
                with contextlib.suppress(FileNotFoundError):  # gone already: the child settled it meanwhile
                    os.utime(item.path)
        except store.StoreBusy:
            return "custody_busy"
        except (OSError, ValueError, KeyError, TypeError):  # a record unread or unproven keeps its marker
            return "other"
        return ""

    @staticmethod
    def _copy_stays(root: pathlib.Path, item: _Candidate, task_id: str, live: Callable[[str], Optional[bool]], named: str = "") -> str:
        """Why a copy the retirer left stays: the owner kept it, its record changed beyond the retirer's own
        stamps, the retirer named a reason (``named``, as it does for every refusal of a plain copy), else in use.
        ``other``: a removal that failed."""
        from ouroboros import delegate_custody
        from ouroboros.owner_keep import OWNER_KEEP, is_kept
        from ouroboros.private_copy_read import record_at
        from ouroboros.subagent_worktrees import _task_proven_over, snapshot_released

        def owned(row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
            return {key: value for key, value in (row or {}).items() if key not in _RETIRER_STAMPS}

        if is_kept(root, task_id):
            return OWNER_KEEP
        try:
            if owned(record_at(item.path, root)) != owned(item.row):
                return "changed"
        except (OSError, ValueError):
            return "unreadable_record"
        if named:
            return named
        if item.layout == "delegated":
            try:
                if delegate_custody.custody_log_unreadable(root):
                    return "unreadable_record"
                return "other" if snapshot_released(item.row, delegate_custody.open_snapshot_ids(root), data_dir=root, live=live) else "in_use"
            except Exception:
                return "unreadable_record"
        if not _task_proven_over(task_id, root, live):
            return "in_use"
        return "other"

    def _settle(self, run: Dict[str, Any], item: _Candidate, reason: str, *, moved: bool = False, trash: Optional[Dict[str, str]] = None) -> None:
        """One attempted item: removed, or moved into the trash (whose lane is asked once the run says so; TRASH names
        its exact entry), when ``reason`` is empty, else kept."""
        gone = () if reason else (item.key,)
        self._tick(run, run["done"] + 1, gone if moved else (), trash if gone and moved else None, removed=() if moved else gone,
                   stays=((item, reason),) if reason else ())
        if gone and moved:
            _ask_trash()

    def _free_seats(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """G3: each seat home, re-checked under its seat lock, moves into the custody trash."""
        from ouroboros.review_checking_prune import retire_seat_home

        live, proven = self._probe(), {}
        for item in candidates:
            if self._closed():
                raise _Stopped()
            try:
                reason = retire_seat_home(root, item.path, live, proven) if item.path.is_dir() else ""
            except ValueError:
                reason = "unreadable_record"
            except OSError:
                reason = "other"
            self._settle(run, item, reason, moved=True)

    def _free_checkouts(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """G4: re-judged once under the review prune's pass lock, then removed one by one."""
        from ouroboros.review_checking_prune import retire_orphan_checkouts
        from ouroboros.tools.shell_process import CommandStopped

        outcome = {}
        try:
            retire_orphan_checkouts(root, [item.path for item in candidates], self._probe(), self._closed, outcome=outcome)
        except CommandStopped as exc:
            raise _Stopped(unconfirmed=not exc.exit_observed, interrupted=getattr(exc, "interrupted", False)) from exc
        finally:
            for item in candidates:
                if (reason := outcome.get(item.path)) is not None:
                    self._settle(run, item, "unreadable_record" if reason == "unreadable" else reason)
        self._checkpoint()

    def _free_leftovers(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """G5/G6: folders in the copies' root, each re-checked, then removed in this thread (a linked
        worktree also leaves its repository's registration)."""
        from ouroboros.copy_environments import retire_environment
        from ouroboros.owner_keep import gate
        from ouroboros.private_copy_read import checkout_registration, made_here
        from ouroboros.review_checking import CheckingAreaUnavailable, _remove_checking_area
        from ouroboros.subagent_worktrees import _deletable, _resolve_root
        from ouroboros.tools.kept_service_outputs import owed_output_hold

        live, copies = self._probe(), _resolve_root()
        for item in candidates:
            if self._closed():
                raise _Stopped()
            path, name = item.path, item.path.name
            if item.ordinary and item.layout == "env":  # the declared environment: the one rule the background goes by
                try:
                    self._settle(run, item, retire_environment(path, root, live, copies) if os.path.lexists(path) else "")
                except OSError:
                    self._settle(run, item, "other")
                continue
            registration = checkout_registration(path, root) if item.layout == "lost" else "absent"
            if item.layout == "test_run":
                holds = not _run_finished(path)
            else:
                holds = live(item.owner) is not False or registration == "registered" or (
                    item.layout == "env" and os.path.lexists(path.with_name(name[:-len(".env")])))
            reason = "unreadable_record" if registration == "unknown" else "in_use" if holds else ""
            with self._copy_effect(run, item, outcomes := {str(path): reason}):
                if not reason and os.path.lexists(path):
                    try:
                        with gate(root, item.owner, timeout_sec=0) as why:
                            if not why and not _deletable(path, copies):
                                raise CheckingAreaUnavailable(f"{path} is not inside the copies' root")
                            why = why or (owed_output_hold(root, path) if item.layout == "env" else "")
                            if not why and made_here(path, root) != item.row["made"]:
                                why = "changed"  # the folder the owner saw listed is gone: what stands here now is another
                            outcomes[str(path)] = why
                            if not why:
                                _remove_checking_area(path)
                    except (CheckingAreaUnavailable, OSError):
                        outcomes[str(path)] = "other"

    def _free_pins(self, root: pathlib.Path, candidates: List[_Candidate], run: Dict[str, Any]) -> None:
        """G7: each held result's two pins, dropped under its disposition and record locks."""
        from ouroboros.worktree_removal import release_result_pins

        live = self._probe()
        for item in candidates:
            self._checkpoint()
            attempted = []
            try:
                reason = release_result_pins(root, item.row, live, before_delete=lambda: attempted.append(True))
            except _Stopped as exc:
                if attempted:
                    self._settle(run, item, "other")
                    exc.interrupted = True
                raise
            except Exception:
                log.warning("Pins of %s were not released", item.key, exc_info=True)
                reason = "other"
            self._settle(run, item, reason)
            self._checkpoint()


free = FreeSpace()


__all__ = [
    "GROUPS", "GROUP_LOST_COPIES", "GROUP_RESULT_PINS", "GROUP_REVIEW_CHECKOUTS", "GROUP_REVIEW_EVIDENCE", "GROUP_SERVICE_FOLDERS",
    "GROUP_WORKING_COPIES", "GROUP_WORK_FOLDERS", "FreeSpace", "StorageFree", "StorageFreeCancelRequest", "StorageFreeGroup",
    "StorageFreeItem", "StorageFreeEntry", "StorageFreeItemsResponse", "StorageFreeKept", "StorageFreeManual",
    "StorageFreeMeasureRequest", "StorageFreePool", "StorageFreeRequest", "StorageFreeRun", "free",
]

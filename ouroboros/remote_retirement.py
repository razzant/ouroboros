"""When a remote run's host folder goes: the retirement the reconcile sweep makes (``REMOTE_COPY_RETIRED``).

A remote run's host folder (``remote_workspace.run_folder``: its staged copy, or a remote workspace run's ``inputs/``
and ``refs/``; a declared workspace itself is the host owner's and never touched) stays while the run's own row holds
it (``_row_hold``: not settled, its result not yet disposed, a superseded run's result not yet captured here, files
still waiting on the host for the owner's Let them go), a reviewer seat's capture is owed, the owner keeps the task or
a continuation may still use it, which a folder copy's never does (``copy_hold``). The durable reconcile sweep
(``delegate_custody_reconcile``) registers a row for its engine's pass once its removal is due (``copy_due``), once
files a captured run left there only for want of room here may come (``room_owed``), or once the owner let go every
file an evidence-only folder copy's capture named as waiting on its host (``disposal_owed``). That pass first collects
such a copy as the body would, which discards the engine's copy it held, then retires the folders whose retention has
ended (``retire_settled_copies``). Staging and the way back are ``remote_workspace``'s.
"""

from __future__ import annotations

import logging
import posixpath
import shlex
import shutil
import time
from typing import Any, Callable, Dict, List, Mapping, Tuple

from ouroboros import remote_workspace as rw
from ouroboros.gateways.claudexor import ClaudexorUnavailable

log = logging.getLogger(__name__)

# A host folder whose removal was not confirmed is asked again only after this long (doubling per failure, capped),
# keyed by its invocation: a sweep never repeats an SSH command that just failed. Process-local; the next asks once.
_RETIRE_RETRY_SEC, _RETIRE_RETRY_MAX_SEC = 300.0, 6 * 3600.0
_RETIRE_DUE: Dict[str, Tuple[float, float]] = {}
RUNLESS_DUTIES = "remote_runless_retirements"
RUNLESS_RETIRED = "remote_runless_retired"
RUNLESS_SENDER_RETURNED = "remote_runless_sender_returned"


def _pause(invocation_id: str) -> None:
    """Ask this host folder's step again only after a pause that doubles per failure, capped (``_RETIRE_DUE``)."""
    step = min(max(_RETIRE_DUE.get(invocation_id, (0.0, 0.0))[1] * 2, _RETIRE_RETRY_SEC), _RETIRE_RETRY_MAX_SEC)
    _RETIRE_DUE[invocation_id] = (time.monotonic() + step, step)


def retire_staged(ref: Mapping[str, Any], key: str, *, runless: bool = False,
                  admitted: Callable[[], bool] | None = None) -> bool | None:
    """Remove one invocation's host folder (a staged copy, or a remote workspace run's ``inputs/`` and ``refs/``;
    the declared workspace itself is the host owner's and never touched). Only the re-proven bound folder is touched.
    False leaves cleanup unconfirmed; None means its sweep lost admission before dispatching the removal."""
    from ouroboros.remote_engines import run_ssh
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    if not ref.get("remote_root"):
        return True  # this connection stages nothing: no folder of ours exists there
    host = None
    try:
        host = rw._bound_host(ref) if admitted is None else rw._bound_host(ref, attach=admitted)
        path = rw.run_folder(host["remote_root"], key)
        folder = shlex.quote(path)
        # A lost staging transport can leave its host-side unpacker running. It owns .incoming-* until it exits.
        quiet = _runless_removal_guard(ref, path, folder) if runless else ""
        if quiet is None:
            return False
        if admitted is not None and not admitted():  # binding proof can outlive the sweep's generation
            return None
        run_ssh(host, f"{quiet}rm -rf {folder}", timeout_sec=REMOTE_ENGINE_SSH_COMMAND_SEC,
                what=f"Removing the staged copy on {host['connection']}")
    except ClaudexorUnavailable as exc:
        if (host is None and exc.code != "remote_engine_stop_unconfirmed"
                and admitted is not None and not admitted()):
            return None  # lost admission resolving the binding, not an attempted removal
        log.warning("The staged copy %s on %s was not removed", key, ref.get("connection"), exc_info=True)
        return False
    return True


def _runless_removal_guard(ref, path, quoted):
    workspace = posixpath.normpath(str(ref.get("workspace") or ""))
    root = posixpath.normpath(path)
    if workspace == root or workspace.startswith(root + "/"):
        return None  # a declared workspace is not our staging directory
    parent = shlex.quote(posixpath.dirname(path))
    return (f'[ ! -L {parent} ] && [ ! -L {quoted} ] || exit 75; '
            f'for pending in {quoted}/.incoming-*; do [ ! -e "$pending" ] && [ ! -L "$pending" ] || exit 75; done; ')


def runless_duty(request: dict, failure: dict, phase: str) -> dict | None:
    """An addressed projection of a committed claimed closure, never a scan of refused history."""
    from ouroboros.delegate_invocation import CLAIM_RETURNED, MODE, RECEIPT
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_deadline import proven_ref

    ref = recorded_ref(request)
    receipt = failure.get(RECEIPT) or {}
    if not (request.get(MODE) is True and is_remote_ref(ref) and proven_ref(ref)
            and failure.get("definite") is True and not failure.get("run_id") and failure.get("event_id")
            and (receipt.get("status") in ("refused", "turn_sealed") or not receipt and (
                 failure.get(CLAIM_RETURNED) is True or failure.get("expected_phase") == "staging"
                 or failure.get("basis") == "the intact claim slot was never filled"))):
        return None
    return {"closure_event_id": failure["event_id"], "staged": phase in ("staging", "posting")}


def returned_staging(key, event, duty, request, failure, saved) -> bool:
    """Only the exact owner of a staging Stop's closed empty slot can mark that staging callback gone."""
    from ouroboros.delegate_invocation import CLAIM, CLAIM_SENDER, MODE

    return (event.get("closure_event_id") == duty["closure_event_id"] == failure.get("event_id")
            and failure.get("expected_phase") == "staging" and failure.get("reason") == "remote_start_not_sent"
            and request.get(MODE) is True and request.get("invocation_id") == key
            and event.get("task_id") == request.get("task_id") and saved.get("request") == request
            and saved.get("state") == "failed_definite" and saved.get(CLAIM, ...) is None
            and not saved.get("legacy_gap")
            and bool(event.get(CLAIM_SENDER)) and event[CLAIM_SENDER] == (
                saved.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)))


def _runless_current(drive_root, key, duty):
    """One addressed recheck after taking Keep, including rollback/import disagreement and a late run binding."""
    from ouroboros import store
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED, CLAIM_SENDER, INVOCATIONS, RECEIPT, bound_runs
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.gateways.claudexor_start_claims import valid_closure, valid_identity
    from ouroboros.review_operation import controller_state

    with store.open_store(drive_root, write=False) as txn:
        if txn.get_row(RUNLESS_DUTIES, key) != duty:
            return None
        refused = txn.get_row("custody_refused", key) or {}
        request, failure = refused.get("request") or {}, refused.get("failure") or {}
        saved = txn.get_row(INVOCATIONS, key) or {}
        if not (failure.get("event_id") == duty["closure_event_id"] and saved.get("state") == "failed_definite"
                and saved.get("request") == request and request.get("invocation_id") == key
                and failure.get("task_id") == request.get("task_id") and not saved.get("legacy_gap")
                and txn.get_row("custody_open", f"invocation:{key}") is None and not bound_runs(txn, key)):
            return None
    if RECEIPT in failure:
        claim, receipt = saved.get(CLAIM), failure[RECEIPT]
        return (request, failure) if (isinstance(claim, dict) and valid_identity(claim)
                                     and claim["store_id"] == recorded_ref(request).get("store")
                                     and receipt == saved.get(RECEIPT) and valid_closure(receipt, claim)) else None
    returned = any(row.get(CLAIM_RETURNED) is True for row in (saved, failure)) or duty.get("sender_returned") is True
    if (saved.get(CLAIM, ...) is None and not saved.get(RECEIPT) and (
            returned or controller_state(saved.get(CLAIM_SENDER) or request.get(CLAIM_SENDER)) == "dead")):
        return request, failure
    return None


def _end_runless(key, ref, why, admitted) -> bool:
    """End only the still-runless permission under its original installation lock and binding."""
    from ouroboros import remote_deadline as deadline
    from ouroboros.remote_identity import installation_id

    with deadline._held():
        status, row = deadline._load(key)
        if status == "absent":
            return True
        if (row is None or row.get("invocation_id") != key or row.get("_intents_unknown")
                or row.get("run_id") or row.get("accepted_job") or not deadline.bound_to(row, ref)
                or row.get("installation_id") != installation_id()
                or any(row["engine_ref"].get(field) != ref.get(field) for field in ("remote_root", "workspace"))):
            return False
        if row.get("state") != "terminal":
            row.update(state="terminal", ended=why)
            return deadline._write(row, admitted=admitted)
        # A previous write may have landed before its live marker was removed.
        if not admitted():
            return False
        deadline._marker(None, deadline._path(key).stem).unlink(missing_ok=True)
        return True


def retire_runless(drive_root: Any, admitted) -> list[dict]:
    """Only admitted maintenance serves this sparse set. No caller/Reset/Panic performs this cleanup."""
    from ouroboros import delegate_custody as custody, store
    from ouroboros.delegate_invocation import RECEIPT
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.owner_keep import gate

    with store.open_store(drive_root, write=False) as txn:
        duties = txn.set_rows(RUNLESS_DUTIES)
    finished = []
    for key, duty in duties.items():
        if not admitted():
            break
        if _RETIRE_DUE.get(key, (0.0, 0.0))[0] > time.monotonic():
            continue
        try:
            with store.open_store(drive_root, write=False) as txn:
                request = (txn.get_row("custody_refused", key) or {}).get("request") or {}
            if not (task := request.get("task_id")):
                continue
            with gate(drive_root, task) as kept:
                if kept or not (current := _runless_current(drive_root, key, duty)):
                    continue
                request, failure = current
                if request.get("task_id") != task or not admitted():
                    continue
                ref = recorded_ref(request)
                if not _end_runless(key, ref, failure.get("reason") or "refused", admitted):
                    if not admitted():
                        break
                    _pause(key)
                    continue
                # A sealed turn is itself retained work and may keep referring to its inputs.
                remove = duty["staged"] and (failure.get(RECEIPT) or {}).get("status") != "turn_sealed"
                if not admitted():  # before SSH, or before discharging a duty that needs no SSH
                    break
                if remove:
                    removed = retire_staged(ref, key, runless=True, admitted=admitted)
                    if removed is None:
                        break
                    if not removed:
                        _pause(key)
                        continue
                # A confirmed removal still gets its receipt if Stop arrived during SSH.
                result = {"invocation_id": key, "task_id": task, "action": RUNLESS_RETIRED,
                          "closure_event_id": duty["closure_event_id"]}
                if custody.emit(drive_root, custody.RECONCILED, result):
                    finished.append(result)
                    _RETIRE_DUE.pop(key, None)
                else:
                    _pause(key)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            _pause(key)
            log.warning("Runless remote cleanup %s remains owed", key, exc_info=True)
    return finished


def owns_remote_copy(row: Any) -> bool:
    """Whether a custody row still holds a remote run's host folder (``REMOTE_COPY_RETIRED`` not yet written)."""
    return ((getattr(row, "engine_ref", None) or {}).get("kind") == "remote" and bool(getattr(row, "run_id", ""))
            and bool(getattr(row, "invocation_id", "")) and not getattr(row, "remote_copy_retired", False))


def _row_hold(row: Any) -> str:
    """What the run's own row says keeps its host folder; a superseded run's, until its result is captured here; an
    evidence-only folder copy's, as a snapshot's, until its result is disposed (``directory_discard_owed``)."""
    from ouroboros.delegate_collection import directory_discard_owed
    from ouroboros.remote_returns import hold

    folder = (getattr(row, "resource_ref", None) or {}).get("workspace_kind") == "directory"
    undisposed = (row.snapshot_id and not row.patch_disposed) or (folder and directory_discard_owed(row))
    return ("not_settled" if not row.settled else
            "result_not_disposed" if undisposed else
            "result_not_returned" if row.superseded_by and not row.patch_captured else
            hold(str(getattr(row, "invocation_id", "") or "")))


def copy_hold(drive_root: Any, row: Any, *, live_task_ids: Any = None, recoverable_handles: Any = ()) -> str:
    """Why a remote run's host folder must stay (``""``: its retention has ended), from the run's own lifecycle. An
    evidence-only folder copy's continuation never uses it (``delegate_folder_results.folder_evidence`` staged by
    ``remote_directory``, ``remote_source``): it stages its own, and its engine makes every directory run a new
    envelope, a predecessor's never adopted (Claudexor's ``candidateEnvelope``). Every other hold stays its own."""
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_folder_results import folder_evidence, remote_source
    from ouroboros.owner_keep import is_kept
    from ouroboros.review_checking_prune import seat_capture_owed

    try:
        folder = ((row.resource_ref or {}).get("workspace_kind") == "directory" and folder_evidence(row)
                  and bool(remote_source(row)))
        return _row_hold(row) or (
            # a reviewer seat's work comes home through its own capture (``review_checking``), receipt first
            "review_capture_owed" if seat_capture_owed(drive_root, row) else
            "owner_keep" if is_kept(drive_root, row.task_id) else
            "continuable" if not folder and still_continuable(drive_root, row, live_task_ids,
                                                              recoverable_handles=recoverable_handles) else "")
    except Exception:  # an unreadable fact never authorizes a removal
        return "unreadable"


def room_owed(drive_root: Any, row: Any) -> bool:
    """Whether files a captured run left on its host only for want of room here may come into its capture now
    (``remote_returns.bring_waiting_home``): its host copy holds them, it settled and its capture was made, it is no
    reviewer seat (whose outputs stay named in its own copy), no failed try pauses it, and this Mac has room for one
    of them (``remote_returns.room_for_waiting``). Read here alone; an unreadable fact says no."""
    from ouroboros import remote_returns as returns

    try:
        return bool(owns_remote_copy(row) and row.settled and row.patch_captured
                    and not getattr(row, "review_owned", False)
                    and _RETIRE_DUE.get(row.invocation_id, (0.0, 0.0))[0] <= time.monotonic()
                    and returns.room_for_waiting(drive_root, row))
    except Exception:  # an unreadable fact never opens the host
        return False


def disposal_owed(drive_root: Any, row: Any) -> bool:
    """Whether an evidence-only folder copy's held discard may go now: its capture named files that waited on its host,
    the owner has since let them all go (``delegate_folder_results.waiting_let_go``), its whole output is kept, its
    result is not yet disposed (``directory_discard_owed``) and no failed try pauses it. Read here alone; an
    unreadable fact says no."""
    from ouroboros.delegate_collection import directory_discard_owed
    from ouroboros.delegate_folder_results import waiting_let_go

    try:
        return bool(owns_remote_copy(row) and row.settled and row.patch_captured and row.output_complete
                    and directory_discard_owed(row)
                    and _RETIRE_DUE.get(row.invocation_id, (0.0, 0.0))[0] <= time.monotonic()
                    and waiting_let_go(drive_root, row))
    except Exception:  # an unreadable fact never opens the host
        return False


def copy_due(drive_root: Any, row: Any, **facts: Any) -> str:
    """``copy_hold``, or ``retry_not_due`` while an unconfirmed removal pauses (the sweep then opens no engine)."""
    paused = _RETIRE_DUE.get(row.invocation_id, (0.0, 0.0))[0] > time.monotonic()
    return "retry_not_due" if paused else copy_hold(drive_root, row, **facts)


def _recorded_hold(drive_root: Any, row: Any) -> str:
    """The recorded facts re-read at the effect, under the run's disposition lock and the owner's Keep gate: the row
    as custody holds it now, and no continuation claim pending on it (claims are written under the same lock)."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run as current_run

    fresh = current_run(drive_root, row.run_id)
    if fresh is None or not owns_remote_copy(fresh) or _row_hold(fresh):
        return "custody_changed"
    if any(str(item.get("continuation_of") or "") == row.run_id for item in custody.pending_invocations(drive_root)):
        return "continuation_pending"
    return ""


def _dispose(drive_root: Any, row: Any, gateway: Any) -> Tuple[Any, Dict[str, Any]]:
    """Collect a folder copy whose waiting files the owner let go (``disposal_owed``) as the body would
    (``delegate_collection.collect_terminal`` on this pass's engine): its saved capture's results are already the task's
    files, nothing is captured again, and its held discard goes. The row as custody holds it after, and the outcome."""
    from ouroboros.delegate_collection import collect_terminal
    from ouroboros.delegate_custody_current import run as current_run

    base = {"run_id": row.run_id, "task_id": row.task_id}
    try:
        shown = collect_terminal(drive_root, row.run_id, gateway=gateway)
    except Exception as exc:  # an unconfirmed collection leaves the row as custody holds it
        log.warning("Disposing the folder copy of run %s failed", row.run_id, exc_info=True)
        shown = {"reason": type(exc).__name__}
    fresh = current_run(drive_root, row.run_id) or row
    if fresh.patch_disposed:
        return fresh, {**base, "action": "remote_result_disposed", "disposition": fresh.patch_disposed}
    _pause(row.invocation_id)
    note = (shown.get("workspace_capture") or {}).get("note") if isinstance(shown, dict) else ""
    return fresh, {**base, "action": "remote_copy_kept", "reason": "disposal_unconfirmed",
                   **({"note": note} if note else {})}


def retire_settled_copies(drive_root: Any, rows: List[Any], *, live_task_ids: Any = None,
                          recoverable_handles: Any = (), gateway: Any = None) -> List[Dict[str, Any]]:
    """Retire the host folders of remote runs whose retention has ended (``copy_hold``: settled, its result disposed,
    and captured here when a successor superseded it, not kept, not continuable). The decision is taken again at the
    effect under the run's disposition lock (where a continuation claims it) and the owner's Keep gate. A removal that
    is not confirmed writes nothing and is asked again only after a growing pause. The run's final fact snapshots stay
    (``remote_engines.fact_mirror_root``: what its settlement recorded and later readers reopen); its live ones go.
    First, files a captured run left on its host only for want of room here come into its capture once there is room
    (``room_owed``, ``remote_returns.bring_waiting_home``), and with this pass's engine (``gateway``) a folder copy
    whose waiting files the owner let go has its result disposed (``disposal_owed``, ``_dispose``); a try that does not
    bring them all, or leaves that result undisposed, pauses the same way."""
    from ouroboros import delegate_custody as custody
    from ouroboros import remote_returns as returns
    from ouroboros.owner_keep import gate
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    outcomes = []
    for row in rows:
        base = {"run_id": row.run_id, "task_id": row.task_id}
        if room_owed(drive_root, row):
            brought = returns.bring_waiting_home(drive_root, row)
            outcomes.append({**base, "action": "remote_files_returned", **brought})
            if brought["state"] != "returned" or brought["waiting"]:
                _pause(row.invocation_id)
        if gateway is not None and disposal_owed(drive_root, row):
            row, disposed = _dispose(drive_root, row, gateway)
            outcomes.append(disposed)
            if disposed["action"] != "remote_result_disposed":
                continue
        why = copy_due(drive_root, row, live_task_ids=live_task_ids, recoverable_handles=recoverable_handles)
        if why:
            outcomes.append({**base, "action": "remote_copy_kept", "reason": why})
            continue
        lock_path = custody.disposition_lock_path(drive_root, row)
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            held = acquire_exclusive_file_lock(lock_path, timeout_sec=1.0, owner_aware_stale=True)
        except Exception:
            held = None
        if held is None:
            outcomes.append({**base, "action": "remote_copy_kept", "reason": "disposition_busy"})
            continue
        try:
            with gate(drive_root, row.task_id) as kept:
                why = kept or _recorded_hold(drive_root, row)
                if not why and not retire_staged(row.engine_ref, row.invocation_id):
                    _pause(row.invocation_id)
                    why = "removal_unconfirmed"
                if not why:
                    _RETIRE_DUE.pop(row.invocation_id, None)
                    custody.emit(drive_root, custody.REMOTE_COPY_RETIRED, {
                        **base, "invocation_id": row.invocation_id,
                        "connection": str(row.engine_ref.get("connection") or "")})
        finally:
            release_exclusive_file_lock(lock_path, held)
        if why:
            outcomes.append({**base, "action": "remote_copy_kept", "reason": why})
            continue
        _drop_live_snapshots(row)
        outcomes.append({**base, "action": "remote_copy_retired"})
    return outcomes


def _drop_live_snapshots(row: Any) -> None:
    """A retired run's live fact snapshots (``RemoteEngineGateway.mirror_run_facts``); its final ones stay."""
    from ouroboros.remote_engines import fact_mirror_root

    shutil.rmtree(fact_mirror_root(row.engine_ref or {}, row.run_id) / "live", ignore_errors=True)


__all__ = ["copy_due", "copy_hold", "disposal_owed", "owns_remote_copy", "retire_settled_copies", "retire_staged",
           "room_owed"]

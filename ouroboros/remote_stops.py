"""Emergency Stop's owed stops on remote engines: the durable intent, the stop a later start delivers on its own
engine, its discharge before any re-adoption, and an unknown start looked for again on its engine's store, never sent
again.

A remote engine (``remote_engines``) outlives this installation's Panic: Panic stops the owned engine and every local
process, its own SSH forwards included (members of its census, also stopped by their process-ledger identity whatever
Settings name: ``close_forwards``), but a remote engine keeps working until each of our runs there is stopped by its
own control request. Panic tries those requests first and writes the intent beside them, independently of them, on
the custody row every later reader already consults: the ``CONTAINMENT_FAULT`` row with reason
``PANIC_STOP_UNCONFIRMED``, keyed by the run, or, for a start whose answer was lost before a run id came back, by its
invocation (the store keeps it on the open invocation row, ``delegate_custody_current``). Both Panic doors produce it:
the server's own Panic (``panic_stop_work``, best effort, never awaited and never ahead of a local kill) and a
launcher's Panic flag, which the next boot translates before any work is restored (``supervisor.queue_snapshot``) and
again before its receipt is acknowledged (``supervisor.worker_chat_lane``). An installation without a remote engine
connection writes no remote intent. The local forward fallback (``close_forwards``) runs at Panic and before
boot serves, never after its receipt.

Killing our own forward cuts a stop Panic sends even when the engine is reachable, so the stop is expected at the next
start, not during Panic: until then remote work may continue (the owner is told where a remote engine is chosen and
where its owed stops are shown). The maintenance sweep (``delegate_custody_reconcile``) delivers every owed stop on the
run's recorded engine as soon as it answers, with no task asking: an owed run is cancelled whoever owns it and stays
owed until a terminal read-back; an owed start is looked for without a POST (``taskGroupId``, a UUID derived from its
invocation and saved before the POST, read on the store its invocation recorded, and, for a staged copy, its run
folder). Each run or queued job found gets its own owed stop and is cancelled the same way. The engine's group lookup
answers for its currently served generations only, so finding nothing proves nothing: the start stays owed and
visible, and it is looked for again at a bounded pace (``lookup_due``). Every path that gives a task its run again
(``execution_domain.run_gateway``, a retried or continued start) passes through ``discharged`` /
``refuse_owed_start`` first. A sent-unknown start that owes no stop is found the same way by every accepted-start
reader (``locate_started``: a sweep at that pace, an explicit retry, a review seat's rejoin) and bound once, with
nothing cancelled, replayed or sent.

A raw model operation is not owed here: nothing local executes its tool calls after Panic, and its unsettled attempt
row is already the durable fact recovery reads on its own engine. Panic and the boot after a Panic send it one
best-effort cancel; a create whose answer was lost has no handle any route can find, and stays unresolved.
"""

from __future__ import annotations

import logging
import pathlib
import threading
import time
import uuid
from typing import Any, Dict, List, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

# The containment-fault reason of remote work Emergency Stop asked to stop: open until a terminal read-back (a run or a
# queued job) proves it ended; a start without a run id keeps it on its invocation until a lookup finds its run.
PANIC_STOP_UNCONFIRMED = "panic_remote_stop_unconfirmed"
TASK_GROUPS_ROUTE = ("GET", "/v2/task-groups/:id/runs")
_TASK_GROUP_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://ouroboros.local/remote-start")
# One best-effort stop sent while Panic runs: the transport bound of one request through a forward Panic's census is
# ending anyway. Nothing waits for it.
_PANIC_STOP_SEC = 3.0
_BOOT_MODEL_CANCEL_LOCK = threading.Lock()
_BOOT_MODEL_CANCELS: set = set()  # one best-effort batch per identified boot Panic, not a receipt
_RUN_SCAN_PAGES = 5  # newest-first pages of 200 run summaries read to find a staged start by its folder
# A sent-unknown start is looked for on the first pass of each process (the next start's), then again at most this
# often, through the sweep's own attach, whether the last pass reached its engine or not: unchanged history is not
# re-read every tick, and an engine that answers again is asked again without any task or tunnel asking first.
_RELOOK_SEC = 900.0
_LOOKED_UP: Dict[str, float] = {}
# Every remote tunnel is published, and every remote run, start and model operation reaches its engine, through this
# folder of the data root (``remote_engines._tunnel_dir``'s parent, kept equal by test); it is never removed, so its
# absence proves this installation never reached a remote engine there.
TUNNEL_RELATIVE_HOME = "state/remote_engines"
TUNNEL_HOME = tuple(TUNNEL_RELATIVE_HOME.split("/"))


def task_group_id(invocation_id: str) -> str:
    """The ``taskGroupId`` a remote start carries: derived from this installation and its invocation id, so it is
    known before the POST and never names another installation's work on a shared engine."""
    from ouroboros.remote_identity import installation_id

    return str(uuid.uuid5(_TASK_GROUP_NAMESPACE, f"{installation_id()}/{invocation_id}"))


def start_task_group(gateway: Any, request: Mapping[str, Any], key: str, *, workspace: str = "") -> dict:
    """Choose once, before sizing or staging. A workspace run has no copy folder, so Emergency Stop needs
    the group to find a lost start on this store without resending it."""
    one_shot = not any(field in request for field in ("threadId", "delegatedFromRunId", "kind", "_thread_id"))
    if one_shot and key and gateway.serves(*TASK_GROUPS_ROUTE):
        return {"taskGroupId": task_group_id(str(key))}
    if workspace:
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        raise ClaudexorUnavailable("remote_engine_too_old" if one_shot else "remote_workspace_thread_unsupported",
            ("This remote engine cannot find a start again by its task group" if one_shot else
             "A thread turn or delegated start cannot carry the task group a lost answer is "
             "looked for by") + ", so a run in a remote workspace could not be stopped by "
            "Emergency Stop if its answer were lost; nothing was started.")
    return {}


def remote_configured(root: Any = None) -> bool:
    """Whether this installation has remote engine work to attend to: a connection the raw setting names, else (a
    removed last connection leaves its recorded work behind) current custody at ``root`` still holding a remote run,
    start or model operation (``remote_holdings``; unreadable custody counts as holding one, unless the installation
    never reached a remote engine: then nothing is read). A Panic boot of an installation with neither opens nothing
    remote and reads no further than that."""
    from ouroboros.settings_integrity import runtime_setting

    raw = runtime_setting("OUROBOROS_ENGINE_CONNECTIONS", None)
    if bool(raw) and str(raw).strip() not in ("[]", "null"):
        return True
    if root is None:
        return False
    try:
        return remote_holdings(root)
    except Exception:  # unknown is not "none": a stop Emergency Stop may owe is never skipped on a guess
        return True


def remote_holdings(root: Any) -> bool:
    """Whether current custody at ``root`` still holds remote work Emergency Stop may owe a stop to: an open run or a
    start without a run id recorded on a remote engine, or an open model operation there; asked when no connection is
    named, so a removed row's recorded work keeps its stop. An installation that never reached a remote engine
    (no ``TUNNEL_HOME`` folder) holds none, and nothing is read. Current custody only (the held index, the open set,
    open attempts), never history; a read that fails raises."""
    root = pathlib.Path(root)
    if not root.joinpath(*TUNNEL_HOME).is_dir():
        return False
    from ouroboros.delegate_custody_current import open_held_and_pending
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    runs, starts = open_held_and_pending(root)
    return (any(row.run_id and not row.settled and is_remote_ref(row.engine_ref) for row in runs.values())
            or any(is_remote_ref(recorded_ref(record)) for record in starts)
            or bool(_open_remote_operations(root)))


def _fault(record: Any) -> Dict[str, Any]:
    fault = getattr(record, "containment_fault", None)
    if fault is None and isinstance(record, Mapping):
        fault = record.get("containment_fault")
    return fault if isinstance(fault, dict) else {}


def owed(record: Any) -> bool:
    """Whether ``record`` (a run's custody or a pending invocation) carries Emergency Stop's owed remote stop."""
    return _fault(record).get("reason") == PANIC_STOP_UNCONFIRMED


# The source of Settings' connection test (``engine_connections.test_session``): its own non-task operation, named by its
# invocation (no queue task is made). The orphan sweep reads, binds, settles and, once owed, stops its run; a pending
# start of it is only watched (its caller may still be sending), and no task line holds its host copy.
SWEEP_OWNED_SOURCE = "remote_engine_test"


def maintained(record: Any) -> bool:
    """Whether ``record`` (a run's custody or a pending invocation) is a Settings connection test's."""
    source = record.get("source") if isinstance(record, Mapping) else getattr(record, "source", "")
    return source == SWEEP_OWNED_SOURCE


def incident_after(current: Mapping[str, Any], row: Mapping[str, Any]) -> Dict[str, Any]:
    """The one incident a run, or a start without a run id, holds after a CONTAINMENT_FAULT row (both reducers apply
    it: ``delegate_custody._apply``, ``delegate_pending._invocation_fault``): that row, except that the owed stop is
    discharged only by proof (a resolution, a settlement or a closure). A later incident of another reason about the
    same work (a failed read, an unverified cancel, another writer's) never replaces it in that slot, so no reader
    loses the stop; the chain keeps that row as its record."""
    if (current or {}).get("reason") == PANIC_STOP_UNCONFIRMED != row.get("reason"):
        return dict(current)
    return dict(row)


def _detail(ref: Mapping[str, Any]) -> str:
    return (f"Emergency Stop asked the remote engine {ref.get('connection')!r} to stop this work; until its own "
            "engine reads it back stopped, it may still be working there. The stop is delivered when that engine "
            "answers this installation again.")


# --- the intent -----------------------------------------------------------------------------------------------

def _open_remote_runs(root: pathlib.Path) -> List[Any]:
    """Current custody's open remote runs at ``root``; a read failure raises."""
    from ouroboros.delegate_custody_current import open_held_runs
    from ouroboros.execution_domain import is_remote_ref

    return [row for row in open_held_runs(root).values() if row.run_id and not row.settled and is_remote_ref(row.engine_ref)]


def _open_remote_starts(root: pathlib.Path) -> List[Dict[str, Any]]:
    """Current custody's remote starts without a run id at ``root``, read apart from the runs; a failure raises."""
    from ouroboros import delegate_custody as custody
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    return [record for record in custody.pending_invocations(root) if is_remote_ref(recorded_ref(record))]


def record_owed_stops(root: Any, *, runs: Optional[List[Any]] = None,
                      starts: Optional[List[Dict[str, Any]]] = None) -> Dict[str, int]:
    """Durably mark every open remote run and every remote start without a run id as owing a stop (idempotent:
    what already owes one is left as it is), and their permissions as never renewed again (marks written without any
    lock: Panic's step waits for no writer; nothing here reaches an engine). Raises when custody cannot be read; once
    every intent was tried, ``remote_deadline.RecordUnwritten`` names each original run or pending start whose row did
    not land, else the permission marks' own failure: a boot keeps its Panic input, whose flag alone stops every
    renewal until then, and its next attempt writes only what does not owe a stop yet. Panic passes the custody read
    its stop requests were scheduled from (``runs``, ``starts``); what is missing is read here, each side apart, so a
    side that cannot be read keeps the other's intents and raises once they were tried."""
    from ouroboros import delegate_custody as custody
    from ouroboros.execution_domain import recorded_ref

    root = pathlib.Path(root)
    unmarked: Optional[Exception] = None
    try:  # first: no remote permission is renewed again; each engine's confirmed deadline bounds what still runs
        from ouroboros.remote_deadline import mark_owed

        mark_owed(root)
    except Exception as exc:
        unmarked = exc
        log.warning("Remote permissions could not be marked owed; the Panic flag still stops their renewal",
                    exc_info=True)
    unread: Optional[Exception] = None  # one side that cannot be read never costs the other its intents
    if runs is None:
        try:
            runs = _open_remote_runs(root)
        except Exception as exc:
            runs, unread = [], exc
    unlanded: List[str] = []  # as ``remote_deadline.mark_owed``: every other intent is written, then the gap is said
    for row in runs:
        if not owed(row) and not custody.record_containment_fault(
                root, row, PANIC_STOP_UNCONFIRMED, _detail(row.engine_ref), engine_ref=dict(row.engine_ref)):
            unlanded.append(f"run {row.run_id}")
    if starts is None:
        try:
            starts = _open_remote_starts(root)
        except Exception as exc:
            starts, unread = [], unread or exc
    for record in starts:
        if not owed(record) and not custody.emit(root, custody.CONTAINMENT_FAULT, {
                "run_id": "", "invocation_id": str(record["invocation_id"]), "task_id": str(record.get("task_id") or ""),
                "reason": PANIC_STOP_UNCONFIRMED, "detail": _detail(recorded_ref(record))}):
            unlanded.append(f"start {record['invocation_id']}")
    if unlanded:  # a boot keeps its Panic input; what landed now owes its stop, so a retry writes only these
        from ouroboros.remote_deadline import RecordUnwritten

        raise RecordUnwritten("owed stop of " + ", ".join(unlanded)) from (unread or unmarked)
    if unread is not None or unmarked is not None:
        raise unread or unmarked
    return {"runs": len(runs), "starts": len(starts)}


def owed_stop_counts(root: Any) -> Dict[str, Dict[str, int]]:
    """``{connection: {"runs", "starts"}}`` of the stops Emergency Stop still owes on each remote engine (what the
    Remote engines rows show until each is read back stopped). Count both sides of STARTED from one snapshot.
    A start can still be owed beside several independently owed runs; a read failure raises."""
    from ouroboros.delegate_custody_current import open_held_and_pending
    from ouroboros.execution_domain import recorded_ref

    runs, starts = open_held_and_pending(pathlib.Path(root))
    counts: Dict[str, Dict[str, int]] = {}
    for row in runs.values():
        if owed(row) and not row.settled:
            name = str((row.engine_ref or {}).get("connection") or "")
            counts.setdefault(name, {"runs": 0, "starts": 0})["runs"] += 1
    for record in starts:
        if owed(record):
            name = str(recorded_ref(record).get("connection") or "")
            counts.setdefault(name, {"runs": 0, "starts": 0})["starts"] += 1
    return counts


# --- Panic's own request: best effort, unawaited -----------------------------------------------------------

def _schedule(target: Any, name: str, *args: Any) -> bool:
    """Start ``target(*args)`` on a daemon thread of its own; ``False`` (said, never raised) when even that failed."""
    try:
        threading.Thread(target=target, args=args, name=name, daemon=True).start()
        return True
    except Exception:
        log.warning("Panic could not start %s", name, exc_info=True)
        return False


def _panic_stop(kind: str, identity: str, ref: dict) -> None:
    log.info("Panic's remote %s stop %s: %s (no terminal proof)", kind, identity, _best_effort_stop(kind, identity, ref))


def _panic_model_operations(root: pathlib.Path) -> None:
    """The money index read on a thread of its own, so it holds no other remote stop: one stop per open operation."""
    try:
        operations = _open_remote_operations(root)
    except Exception:
        log.warning("Panic could not read model operations for remote stops", exc_info=True)
        return
    for target in operations:
        _schedule(_panic_stop, "panic-remote-operation", *target)


def panic_stop_work(data_dir: Any) -> Dict[str, Any]:
    """Panic's remote step, on its own thread that Panic never joins: one best-effort stop per open remote run and per
    remote start without a run id (its task group read on the store its invocation recorded, then each member found;
    the start is never sent again), each on a thread of its own through its recorded engine's forward if one is still
    open (none is opened, nothing is awaited), scheduled before the durable intent is written from that same custody
    read; open remote model operations are read and stopped on threads of their own. The forwards' own stop beside
    the census may cut any of them: a scheduled stop proves no send, the intent stays owed and the next start delivers
    it (an intent this exit outran is written by the boot from the Panic input)."""
    if not remote_configured(data_dir):
        return {"requested": True, "remote_engines": 0}
    root, runs, starts, scheduled, recorded = pathlib.Path(data_dir), None, None, 0, None
    scanning = _schedule(_panic_model_operations, "panic-remote-model-scan", root)
    try:  # each side read apart: one that cannot be read keeps the other's stops and intents
        runs = _open_remote_runs(root)
        scheduled += sum(_schedule(_panic_stop, "panic-remote-run", "run", row.run_id, dict(row.engine_ref))
                         for row in runs)
    except Exception:
        log.warning("Panic could not read its open remote runs for stops", exc_info=True)
    try:
        from ouroboros.execution_domain import recorded_ref

        starts = _open_remote_starts(root)
        scheduled += sum(_schedule(_panic_stop, "panic-remote-start", "start", str(record["invocation_id"]),
                                   dict(recorded_ref(record))) for record in starts)
    except Exception:
        log.warning("Panic could not read its remote starts for stops", exc_info=True)
    try:
        recorded = record_owed_stops(root, runs=runs, starts=starts)
    except Exception:
        log.warning("Panic could not record every remote stop intent; the next boot records them", exc_info=True)
    return {"requested": True, "owed": recorded, "remote_stops_scheduled": scheduled,
            "remote_model_scan_scheduled": scanning}


def _best_effort_stop(kind: str, identity: str, ref: dict, *, attach: bool = False,
                      timeout_sec: float = _PANIC_STOP_SEC) -> str:
    """One stop request on ``ref``'s engine: a run's cancel; a start's task group read on the store its invocation
    recorded, then each member's cancel (the start itself is never sent); an operation's cancel. What it proves is
    read later, never here: the word says what the engine answered (``accepted`` only for its explicit
    ``accepted: true`` to every cancel sent, ``not_accepted``, ``not_found`` for an empty group, else ``requested``)
    or the refusal's code."""
    from ouroboros.remote_engines import bound_gateway

    try:
        client = bound_gateway(ref, timeout_sec=timeout_sec, attach=attach)
        try:
            if kind == "operation":
                client.cancel_model_operation(identity, reason_code="owner_panic")
                return "requested"
            members = [identity] if kind == "run" else client.task_group_members(
                task_group_id(identity), expected_store=ref.get("store"))[0]
            # each stop is noted beside its permission without waiting for any writer
            said = [client.cancel_run(member, reason="owner_panic", wait=False).get("accepted") for member in members]
        finally:
            client.close()
    except Exception as exc:
        return str(getattr(exc, "code", "") or type(exc).__name__)
    return ("not_found" if not said else "accepted" if all(word is True for word in said)
            else "not_accepted" if False in said else "requested")


def _open_remote_operations(root: Any) -> List[Tuple[str, str, dict]]:
    """``("operation", id, engine_ref)`` of each unsettled model attempt whose request manifest names a remote engine
    and an operation id (a create whose answer was lost names none: no route finds it, so it stays unresolved).

    A stop path's read (Panic's gate among them), so it never imports or creates the money store: an install with
    neither the store nor its journal never had money (``store_switch``'s rule) and holds no operation; a journal
    still waiting for its import (this read passes ``migrate=False``), contention or a damaged store raise: unknown,
    never none."""
    from ouroboros import _usage_open_sets, usage_store
    from ouroboros.execution_domain import is_remote_ref
    from ouroboros.observability import call_manifest_path
    from ouroboros.store_capture import capture
    from ouroboros.usage_ledger import LEDGER_REL
    from ouroboros.utils import read_json_dict

    root = pathlib.Path(root)
    if not (root / usage_store.STORE_REL).exists() and not (root / LEDGER_REL).exists():
        return []
    with usage_store.hold(root, write=False, migrate=False) as txn:
        sql = _usage_open_sets.working_select(txn.conn, "seq, task_id, attempt_id, "
                                             "CASE WHEN task_id IS NULL THEN extra END AS legacy_task", remote=True)
        selected = capture(txn.conn, sql,
                           columns=("seq", "task_id", "attempt_id", "legacy_task"))
    out = []
    for _seq, task_id, attempt_id, extra in sorted(selected.tuples(), key=lambda row: row[0]):
        key = _usage_open_sets.task_key(task_id, extra)
        request = read_json_dict(call_manifest_path(root, key, f"{attempt_id}_model_request")) or {}
        ref, operation = request.get("engine_ref"), str(request.get("operation_id") or "")
        if is_remote_ref(ref) and operation:
            out.append(("operation", operation, dict(ref)))
    return out


def cancel_open_model_operations(root: Any, *, panic_identity: Optional[dict] = None,
                                 active: Any = lambda: True) -> Dict[str, str]:
    """The boot after a Panic (whose own requests its exit may have cut): one best-effort cancel per open remote model operation
    on its recorded engine, attaching when needed; the attempt row stays the durable fact its recovery settles."""
    if not active() or not remote_configured(root):
        return {}
    operations = _open_remote_operations(root)
    if panic_identity:
        key = (pathlib.Path(root).resolve(), tuple(sorted(panic_identity.items())))
        with _BOOT_MODEL_CANCEL_LOCK:
            if not active() or key in _BOOT_MODEL_CANCELS:
                return {}
            _BOOT_MODEL_CANCELS.add(key)  # only the operations observed above; retrying the receipt sends nothing
    outcomes = {identity: _best_effort_stop(kind, identity, ref, attach=True, timeout_sec=30.0)
                for kind, identity, ref in operations}
    for identity, outcome in outcomes.items():
        log.info("Boot Panic remote model operation %s: %s (no terminal proof)", identity, outcome)
    return outcomes


def deliver_owed_stops(root: Any, delivered: set, *, active: Any = lambda: True) -> int:
    """While a boot's saved queue holds the sweep that discharges them (#5136): one best-effort stop, attaching when
    needed, per open remote run and sent start that already owes Emergency Stop's stop, unless its engine accepted an
    earlier one (``delivered``; an empty task group proves no absence, so it is asked again). Nothing is recorded,
    settled, retired or posted: each stays owed until its own engine reads it back stopped. Each side is read apart:
    one that cannot be read keeps the other's stops, then raises. A start group can keep gaining members: it and
    unaccepted stops stay due until the ordinary sweep can take over."""
    from ouroboros.execution_domain import recorded_ref, registration_engine

    root, left, unread, targets = pathlib.Path(root), 0, None, []
    if not root.joinpath(*TUNNEL_HOME).is_dir():  # never reached a remote engine: nothing owes a remote stop
        return 0
    try:
        targets += [("run", row.run_id, dict(row.engine_ref)) for row in _open_remote_runs(root) if owed(row)]
    except Exception as exc:
        unread = exc
    try:  # a start whose POST never left asks no engine
        targets += [("start", str(record["invocation_id"]), dict(recorded_ref(record)))
                    for record in _open_remote_starts(root) if owed(record) and not unsent(record)]
    except Exception as exc:
        unread = unread or exc
    for kind, identity, ref in targets:
        if not active():
            break  # the ordinary sweep is taking over; only an already dispatched stop may finish
        key = (kind, identity, registration_engine({"engine_ref": ref}))
        if key not in delivered:
            word = _best_effort_stop(kind, identity, ref, attach=True, timeout_sec=30.0)
            log.info("An owed remote %s stop %s, held boot: %s (no terminal proof)", kind, identity, word)
            if word == "accepted" and kind == "run":
                delivered.add(key)
            else:
                left += 1
    if unread is not None:
        raise unread
    return left


def _close_publication(root: pathlib.Path, name: str, generation: dict) -> Dict[str, Any]:
    """Clean up only the captured publication, under the same lock as attach and forward renewal."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.remote_engines import _unpublish, published
    from ouroboros.remote_ssh import same_generation
    from ouroboros.runtime_limits import REMOTE_ENGINE_SSH_COMMAND_SEC

    folder = root.joinpath(*TUNNEL_HOME, name)
    kept = {"unpublished": False}
    if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        return {**kept, "publication_cleanup": "unconfirmed"}
    lock = folder / "attach.lock"
    held = acquire_exclusive_file_lock(lock, timeout_sec=0, stale_sec=REMOTE_ENGINE_SSH_COMMAND_SEC * 8,
                                       recover_released=True)
    if held is None:
        return {**kept, "publication_cleanup": "lock_unavailable"}
    try:
        current = None if folder.parent.is_symlink() or folder.is_symlink() else published(name, root)
        if current is None:
            return {**kept, "publication_cleanup": "unconfirmed"}
        if current.get("connection") != name or not same_generation(current, generation):
            return {**kept, "publication_cleanup": "not_current"}
        if _unpublish(name, root, generation=current):
            return {"unpublished": True}
        return {**kept, "publication_cleanup": "unconfirmed"}
    finally:
        release_exclusive_file_lock(lock, held)


def close_forwards(root: Any, names: Optional[List[str]] = None) -> Dict[str, Any]:
    """Panic's local remote step, its boot's for a forward the Panic exit outran, and ``remote_engines.panic_close``:
    per connection (``names``, else each one the process ledger at ``root`` or a published folder names; never
    Settings), only the ledger entries read here for its forward (``tunnel_purpose``, the daemon scope its producer
    records) are stopped, through the measured seam (``expected_entries``) and unwaited; an entry not confirmed
    stopped is said so. Its publication is removed only after rechecking it under an immediately available
    attach.lock, never through a link; a folder without a known publication is left. File cleanup has its own
    outcome. No engine is asked, no tunnel opened.
    ``remote_engines: 0`` only from a ledger read whole and a tunnel home listed whole that name nothing; another
    installation's root is refused before anything is read."""
    from ouroboros import process_custody
    from ouroboros.install_identity import canonical_root, require_owned_root
    from ouroboros.remote_engines import CONNECTION_NAME, _stop_refusal, _stop_tunnel, published, tunnel_purpose

    root = pathlib.Path(root).resolve(strict=False)
    if root != canonical_root():  # this installation's own root needs no identity read, so Panic stays fail-soft
        root = require_owned_root(root)
    known, rows = process_custody._read_ledger_strict(root)
    gaps, entries = [] if known else ["process_custody_unreadable"], {}
    for row in rows if known else process_custody._read_ledger(root):  # a lenient read still names what may run
        name = str(row.get("purpose") or "")[len(tunnel_purpose("")):]
        if row.get("purpose") == tunnel_purpose(name) and row.get("scope") == "daemon" and CONNECTION_NAME.fullmatch(name):
            entries.setdefault(name, []).append(row)
    home, listed = root.joinpath(*TUNNEL_HOME), []
    try:
        if home.is_symlink():
            gaps.append("tunnel_home_is_a_link")
        elif home.is_dir():
            listed = [path.name for path in home.iterdir()
                      if not path.is_symlink() and CONNECTION_NAME.fullmatch(path.name)]
    except OSError:
        gaps.append("tunnel_home_unreadable")
    tunnels: Dict[str, Any] = {}
    for name in sorted(set(entries) | set(listed)) if names is None else [str(name) for name in names]:
        if not CONNECTION_NAME.fullmatch(name):
            continue
        linked = "tunnel_home_is_a_link" in gaps or home.joinpath(name).is_symlink()
        generation = None if linked else published(name, root)
        generation = generation if isinstance(generation, dict) and generation.get("connection") == name else None
        if names is None and not entries.get(name) and generation is None:
            continue  # neither a forward of ours nor a publication it knows: left as it is
        try:
            outcome = _stop_tunnel(name, timeout_sec=0, root=root, expected_entries=entries.get(name, []))
            _stop_refusal(name, outcome, reason="panic")  # noted when unconfirmed; Panic raises nothing
        except Exception as exc:  # one connection never keeps another from its stop
            outcome = {"stopped": [], "unconfirmed": [f"the stop could not be carried out ({type(exc).__name__})"]}
        outcome["unpublished"] = False
        if generation is not None:
            try:
                outcome.update(_close_publication(root, name, generation))
            except OSError:
                log.warning("Remote engine %s publication cleanup is unconfirmed", name, exc_info=True)
                outcome["publication_cleanup"] = "unconfirmed"
        tunnels[name] = outcome
    if not tunnels and not gaps:
        return {"requested": True, "remote_engines": 0}
    return {"requested": True, "tunnels": tunnels, **({"error": "; ".join(gaps)} if gaps else {})}


# --- the gates before a task has its work again ----------------------------------------------------------------

def _root(record: Any) -> pathlib.Path:
    from ouroboros import config

    held = getattr(record, "ledger_root", "") or (record.get("ledger_root") if isinstance(record, Mapping) else "")
    return pathlib.Path(str(held or config.DATA_DIR))


def discharged(record: Any, gateway: Any) -> Any:
    """``gateway`` once the run ``record`` names owes no Emergency Stop: an owed stop is carried out and proven
    terminal first (``cancel_and_verify``), so the caller reads a stopped run, never a live one it would adopt. An
    unproven stop closes ``gateway`` and refuses (``remote_stop_owed``); the intent stays for the sweep."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    def field(name: str) -> str:
        return str(getattr(record, name, "") or (record.get(name) if isinstance(record, Mapping) else "") or "")

    run_id, root = field("run_id"), _root(record)
    if not run_id:
        try:  # a pending start (a review panel's rejoin, a retry) is never re-sent while a stop is owed
            refuse_owed_start(root, field("invocation_id"))
        except Exception:
            gateway.close()
            raise
        return gateway
    try:
        durable = current_run(root, run_id)
    except Exception as exc:
        gateway.close()
        raise ClaudexorUnavailable("remote_stop_unreadable", "Whether Emergency Stop still owes this remote run a "
                                   f"stop could not be read ({type(exc).__name__}); it is not resumed.") from exc
    if durable is None or not owed(durable):
        return gateway
    try:
        outcome = custody.cancel_and_verify(root, gateway, durable, "owner_panic")
    except Exception as exc:
        gateway.close()
        raise ClaudexorUnavailable("remote_stop_owed", "Emergency Stop's stop of this remote run could not be "
                                   f"carried out ({type(exc).__name__}); it is not resumed.") from exc
    if outcome["outcome"] != custody.CANCEL_CONFIRMED:
        custody.record_containment_fault(root, durable, PANIC_STOP_UNCONFIRMED,
                                         f"Emergency Stop's stop is still unconfirmed: {outcome['outcome']}",
                                         engine_ref=dict(durable.engine_ref or {}))
        gateway.close()
        raise ClaudexorUnavailable("remote_stop_owed", "Emergency Stop asked this remote run to stop and its engine "
                                   f"has not confirmed it ({outcome['outcome']}); it is not resumed.")
    return gateway


def owed_start(root: Any, invocation_id: str) -> Optional[Dict[str, Any]]:
    """The pending invocation ``invocation_id`` when it owes Emergency Stop a stop, else ``None``."""
    from ouroboros import delegate_custody as custody

    for record in custody.pending_invocations(root):
        if str(record.get("invocation_id") or "") == str(invocation_id) and owed(record):
            return record
    return None


def refuse_owed_start(root: Any, invocation_id: str) -> None:
    """A retry may replay a pending start only when Emergency Stop owes it nothing: an owed start is looked for by
    the sweep on its own engine's store and is never sent again."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if invocation_id and owed_start(root, invocation_id) is not None:
        raise ClaudexorUnavailable("remote_stop_owed", "Emergency Stop owes this remote start a stop: it is looked up "
                                   "on its own engine and stopped there, never sent again; nothing was started.")


# --- an unknown start, looked for again without a POST -----------------------------------------------------------

def unsent(record: Mapping[str, Any]) -> bool:
    """Whether a remote start's own facts prove its POST never left: it recorded ``staging`` and not ``posting``
    (``REMOTE_START_PHASE``). Without a phase, or past ``staging``, nothing is proven."""
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.delegate_invocation import CLAIM, MODE, RECEIPT

    return record.get("remote_start_phase") == "staging" and (
        not opted_in(record) or record.get(MODE) is True and record.get(CLAIM, ...) is None and not record.get(RECEIPT))


def resolve_unsent_start(drive_root: Any, record: Mapping[str, Any], *,
                         basis: str = "no record that its POST was about to leave this computer; Emergency Stop came "
                                      "first", expected_phase: Optional[str] = "staging", error: Any = None,
                         stop_proof: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A remote start whose POST never left this computer (``unsent``: Emergency Stop or a stop of its owner came
    during staging or the steps before the POST): definitely not started, so nothing is owed on any engine. Closed
    without contacting one; a copy staging may have left on the host is named, not assumed absent. A sweep decides on
    an earlier read, so its closure lands only while that start is still in ``expected_phase``
    (``delegate_pending.remote_phase_admits``): a POST that got there first, or a closure not written, keeps it
    retained and looked for. ``None`` without ``stop_proof`` is the legacy test's own no-send. ``error`` is the
    claimant's own returned staging refusal, after it left all of this invocation's local staging calls.
    For delayed claimed closure, ``stop_proof`` binds the exact phase (``None`` means before staging)."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_invocation import CLAIM_RETURNED
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.remote_workspace import run_folder

    invocation, task = str(record["invocation_id"]), str(record.get("task_id") or "")
    ref = recorded_ref(record)
    may_have_staged = not stop_proof or expected_phase is not None
    try:
        folder = (run_folder(str(ref.get("remote_root") or ""), invocation)
                  if may_have_staged and not ref.get("workspace") else "")
    except Exception:
        folder = ""
    result = {"invocation_id": invocation, "task_id": task, "action": "invocation_closed_unsent",
              "reason": "remote_start_not_sent"}
    if not custody.emit(drive_root, custody.START_FAILED, {
            "run_id": "", "task_id": task, "project_id": str(record.get("project_id") or ""), "invocation_id": invocation,
            "definite": True, "reason": getattr(error, "code", "remote_start_not_sent"), "basis": basis,
            **({CLAIM_RETURNED: True} if error is not None else {}), **({"remote_folder": folder} if folder else {}),
            **({**stop_proof, "engine_ref": ref} if stop_proof else {}),
            **({"expected_phase": expected_phase} if expected_phase or stop_proof else {})}):
        return {**result, "action": "invocation_retained", "reason": "remote_start_close_not_recorded"}
    custody.emit(drive_root, custody.RECONCILED, result)
    return result


def lookup_due(record: Mapping[str, Any]) -> bool:
    """Whether this pass looks for the sent-unknown start ``record``: the first pass of each process, then once
    ``_RELOOK_SEC`` has passed since the last pass that asked. Asking marks the time whatever the answer (found,
    empty, or an engine the sweep could not reach), so the pace is bounded and never stops: no open tunnel is
    required, the sweep attaches to the recorded engine as it does for an owed run."""
    key, now = str(record.get("invocation_id") or ""), time.monotonic()
    last = _LOOKED_UP.get(key)
    if last is not None and now - last < _RELOOK_SEC:
        return False
    _LOOKED_UP[key] = now
    return True


def find_started_runs(gateway: Any, record: Mapping[str, Any]) -> Tuple[List[str], Dict[str, Any]]:
    """``(identities, facts)``: the runs and queued jobs the start ``record`` produced that ``gateway``'s store (the
    one its invocation recorded) lists now: its task group's members and, for a staged copy, the runs anchored at its
    run folder. ``facts`` says what the lookup could not see (members named by neither a run nor a job id, a scan cut
    at its page bound): the engine lists only its currently served generations, so an empty answer is never proof
    that nothing started. Raises the engine's typed refusal."""
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.remote_workspace import run_folder

    ref, invocation = recorded_ref(record), str(record.get("invocation_id") or "")
    found: List[str] = []
    facts: Dict[str, Any] = {"task_group": "unsupported"}
    if gateway.serves(*TASK_GROUPS_ROUTE):
        members, group = gateway.task_group_members(task_group_id(invocation), expected_store=ref.get("store"))
        found += members
        facts = {"task_group": "read", **group}
    if not ref.get("workspace") and ref.get("remote_root"):
        folder = run_folder(str(ref["remote_root"]), invocation).rstrip("/") + "/work"
        summaries = gateway.list_runs(pages=_RUN_SCAN_PAGES)
        for summary in summaries:
            roots = {str((summary.get("project") or {}).get("root") or ""), str(summary.get("executionRoot") or "")}
            run, job = str(summary.get("runId") or ""), str(summary.get("jobId") or "")
            if folder in roots and (run or job):
                found.append(run or job)
                if run and job and run != job:
                    facts.setdefault("job_runs", {})[job] = run
        facts["run_folder_scan"] = "bounded" if len(summaries) >= _RUN_SCAN_PAGES * 200 else "read"
    return list(dict.fromkeys(found)), facts


def kept_answer(invocation_id: str, ref: Any) -> Optional[Dict[str, Any]]:
    """What a refused remote start's own answer said of the job it named, as its permission on this very engine and
    store (``ref``) keeps it (``remote_deadline.start_refusal``), in ``delegate_accepted.named_command``'s words:
    ``{}`` when it keeps none, ``None`` when no such permission can be read, so what an answer said is unknown. Read
    where its start wrote it, the installation's data root, never a custody drive; nothing is asked of the engine."""
    from ouroboros.remote_deadline import bound_to, read

    kept = read(invocation_id) if invocation_id else None
    if kept is None or not bound_to(kept, ref):
        return None
    job, store = str(kept.get("accepted_job") or ""), str(kept.get("accepted_store") or "")
    return {"jobId": job, "state": str(kept.get("accepted_state") or ""), "storeId": store,
            "reported": not store} if job else {}


def _named_run(record: Mapping[str, Any], ref: Mapping[str, Any], facts: Mapping[str, Any]) -> Tuple[str, str]:
    """``(job, listed)``: the job a refused start's own answer named (this read's, ``accepted_after_refusal``, else
    the one its permission keeps, ``kept_answer``) and the name its store lists it by now, its run once one is bound
    (``job_runs``); ``("", "")`` when none was named. ``listed`` counts only when the found identities name it."""
    job = str(record.get("accepted_job") or "") or str((kept_answer(
        str(record.get("invocation_id") or ""), ref) or {}).get("jobId") or "")
    return job, (str((facts.get("job_runs") or {}).get(job) or job) if job else "")


def locate_started(gateway: Any, record: Mapping[str, Any]) -> Any:
    """The accepted-start read of a remote start (``delegate_accepted.locate``, for every reader: a sweep, an explicit
    retry, a review seat's rejoin): its runs on the store its invocation recorded (``find_started_runs``), never the
    body this computer recorded. The first found, or the job a refused start's own answer named (this read's, else the
    one its permission keeps) once its proven store lists it, by its run once one is bound to it (else
    ``unavailable``: not confirmed), is the run its reader binds once (``delegate_accepted.recover``:
    nothing is cancelled, replayed or sent; a start Emergency Stop owes a stop is ``resolve_owed_start``'s), beside the
    job id the store pairs with it (``alias``); any other is named. Nothing found is ``not_found``, no proof that
    nothing started; another store answers for nothing."""
    import json

    from ouroboros.delegate_accepted import Lookup
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ref = recorded_ref(record) or dict(getattr(gateway, "engine_ref", None) or {})
    store = str(getattr(gateway, "store_identity", "") or "")
    belongs = str(record.get("daemon_store_id") or "") or str(ref.get("store") or "")
    if belongs and store != belongs:
        return Lookup("store_mismatch", store_id=store, detail=f"store {store or 'unproven'} answered, but this start "
                      f"belongs to store {belongs}")
    try:
        runs, facts = find_started_runs(gateway, {**record, "engine_ref": ref})
    except ClaudexorUnavailable as exc:
        return Lookup("store_mismatch" if exc.code == "remote_engine_changed" else "unavailable",
                      detail=f"{exc.code}: {exc}"[:500])
    named, held = _named_run(record, ref, facts)  # a later ordinary read binds that same job and no other
    if named and (not store or store != belongs or held not in runs):  # confirmed by its own store, never guessed
        return Lookup("unavailable", store_id=store, detail=f"the job {named} its start's answer named is not confirmed "
                      f"on store {store or 'unproven'}: {json.dumps(facts, sort_keys=True)}")
    if not runs:
        return Lookup("not_found", store_id=store, detail=f"its task group and run folder list nothing now: "
                      f"{json.dumps(facts, sort_keys=True)}")
    first = held or runs[0]
    others = [run for run in runs if run != first]
    alias = next((job for job, run in (facts.get("job_runs") or {}).items() if run == first), "")
    return Lookup("found", store_id=store, run_id=first, facts={"alias": alias} if alias else None,
                  detail=f"also listed for it: {', '.join(others)}" if others else "")


def grant_found(gateway: Any, invocation_id: str, run_id: str) -> str:
    """The permission of a remote start custody has just bound after its answer was lost (``delegate_accepted.recover``,
    ``resolve_owed_start``): it follows that run on its own engine and store (``remote_deadline.bind_found``), so the
    run is renewed, changed, stopped and shown with no second POST. Never in the binding's way: a failure is logged,
    and the run stays under the deadline its start carried, which stops it there."""
    try:
        from ouroboros.remote_deadline import bind_found

        return bind_found(invocation_id, run_id, gateway=gateway)
    except Exception:
        log.warning("Remote start %s: its permission could not follow its found run %s", invocation_id, run_id,
                    exc_info=True)
        return "failed"


def resolve_owed_start(drive_root: Any, gateway: Any, record: Dict[str, Any], *,
                       deliberate_terminal: str = "", attempted: Optional[set[str]] = None) -> List[Dict[str, Any]]:
    """Look up an owed start, never replay it or close on a miss. A claimed start uses its exact settlement;
    attempt its durable Stop before STARTED. Legacy members are reconciled independently even if binding fails.
    Try each proven member at most once per engine pass."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_accepted import bind_started
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.delegate_custody_reconcile import _mark_root_cost, _reconcile_one, recovered_custody
    from ouroboros.delegate_engine_claims import opted_in, settle_saved
    from ouroboros.delegate_pending import request_body
    from ouroboros.execution_domain import is_remote_ref, recorded_ref, same_engine
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    invocation, task = str(record["invocation_id"]), str(record.get("task_id") or "")
    if unsent(record):
        return [resolve_unsent_start(drive_root, record)]
    ref = recorded_ref(record)
    base = {"invocation_id": invocation, "task_id": task}
    store = str(record.get("daemon_store_id") or ref.get("store") or "")
    if not is_remote_ref(ref) or not same_engine(gateway, ref) or (store and gateway.store_identity != store):
        return [{**base, "action": "invocation_retained", "reason": "remote_engine_changed"}]
    if not store:
        return [{**base, "action": "invocation_retained", "reason": "remote_store_unrecorded"}]
    exact = None
    if opted_in(record):  # A current task group cannot substitute for the claim's generation.
        exact, settled = settle_saved(drive_root, gateway, record, bind=False)
        if exact is None:
            return [settled]
        selected = exact.run_id
        runs, facts = [selected], {"start_claim": "accepted", "handle": exact.facts}
        aliases = {alias: selected for key in ("jobId", "runId") if (alias := exact.facts.get(key))}
    else:
        ref = {**ref, "store": store}
        try:
            runs, facts = find_started_runs(gateway, {**record, "engine_ref": ref})
        except ClaudexorUnavailable as exc:
            return [{**base, "action": "invocation_retained", "reason": f"remote_lookup_{exc.code}"}]
        if not runs:
            return [{**base, "action": "invocation_retained", "reason": "remote_start_not_found", "lookup": facts}]
        aliases = facts.get("job_runs") or {}
        runs = list(dict.fromkeys(aliases.get(run_id, run_id) for run_id in runs))
        named, listed = _named_run(record, ref, facts)
        selected = listed if named else runs[0]

    def matches(row):
        return (row.invocation_id == invocation and row.task_id == task and same_engine(gateway, row)
                and str(row.daemon_store_id or recorded_ref(row).get("store") or "") == store
                and (exact is None or recorded_ref(row) == ref))

    unwritten, cancellable = [], []
    already = attempted if attempted is not None else set()
    seen = {aliases.get(identity, identity) for identity in already}
    # Record each member's Stop before any binding or cancel. The exact placeholder survives a terminal read-back
    # and keeps results and money out of ordinary collection until STARTED.
    for run_id in runs:
        try:
            row = current_run(drive_root, run_id)
        except Exception:
            log.warning("Cannot read custody of remote run %s", run_id, exc_info=True)
            unwritten.append(run_id)
            continue
        if row is not None and not matches(row):
            unwritten.append(run_id)
        elif row is not None and (row.settled or (exact is not None and row.terminal_state and not owed(row))):
            continue  # the earlier Stop already has its answer; never reopen it to bind a start
        elif (row is not None and owed(row) and (exact is None or getattr(row, "_pending_stop_binding", False))
              or custody.emit(drive_root, custody.CONTAINMENT_FAULT, {
                  "run_id": run_id, "invocation_id": invocation, "task_id": task, "reason": PANIC_STOP_UNCONFIRMED,
                  "detail": _detail(ref), "engine_ref": ref,
                  **({"_pending_stop_binding": True, "daemon_store_id": exact.store_id} if exact else {})})):
            cancellable.append(run_id)
        else:
            unwritten.append(run_id)

    def reconcile_recorded():
        results = []
        for run_id in sorted(cancellable, key=lambda item: item != selected):
            if run_id in seen:
                continue
            try:
                row = current_run(drive_root, run_id)
            except Exception:
                log.warning("Cannot read back owed stop for remote run %s", run_id, exc_info=True)
                continue
            if row is None or row.settled or not owed(row) or not matches(row):
                continue
            already.add(run_id)
            try:
                result = _reconcile_one(drive_root, gateway, row, deliberate_terminal=deliberate_terminal)
            except Exception:
                log.warning("Could not reconcile owed stop for remote run %s", run_id, exc_info=True)
                result = {"run_id": run_id, "task_id": task, "action": "unreadable"}
            results.append({**result, "invocation_id": invocation,
                            **({"lookup": facts} if run_id == selected else {"stray_of_invocation": True})})
        return results

    stops = reconcile_recorded() if exact else []
    reason = ""
    if unwritten:
        reason = "remote_stop_not_recorded" if exact else "remote_run_stop_unwritten"
    elif exact and cancellable and selected not in seen and selected not in already:
        reason = "remote_stop_unreadable"  # durable intent was not readable enough to attempt the Stop
    elif selected not in runs or facts.get("members_without_identity") or facts.get("read_bound_reached") or (
            facts.get("task_group") != "read" and facts.get("run_folder_scan") == "bounded"):
        reason = "accepted_start_unavailable"
    elif not (body := request_body(drive_root, record)):
        reason = "invocation_request_unrecorded"
    else:
        try:
            entry, shape = recovered_custody(drive_root, gateway, {**record, "request": body}, selected, store)
            state = exact.state if exact else ""
            if exact:
                entry.engine_ref = ref  # match the claim's original reference, not an enriched one
            held = bind_started(drive_root, entry, shape={**shape, "recovered_after_emergency_stop": True,
                                 **({"accepted_start_state": state, "_pending_stop_binding": True} if exact else {})},
                                exclusive=True, observed_state=state)
        except Exception:
            log.warning("Cannot bind owed remote invocation %s", invocation, exc_info=True)
            held = None
        if held is None or not held.custody or not held.durable:
            reason = "accepted_start_unbound"
        elif exact and (not matches(held.custody) or aliases.get(held.custody.run_id, held.custody.run_id) != selected):
            reason = "remote_stop_binding_changed"
        else:
            if not held.adopted:
                _mark_root_cost(drive_root, held.custody)
            grant_found(gateway, invocation, held.custody.run_id)
    retained = [{**base, "action": "invocation_retained", "reason": reason, "lookup": facts,
                **({"unwritten_runs": unwritten} if unwritten and not exact else {})}] if reason else []
    return retained + (stops if exact else reconcile_recorded())


__all__ = ["PANIC_STOP_UNCONFIRMED", "SWEEP_OWNED_SOURCE", "TASK_GROUPS_ROUTE", "TUNNEL_HOME",
           "cancel_open_model_operations", "close_forwards", "deliver_owed_stops", "discharged", "find_started_runs",
           "grant_found",
           "incident_after", "kept_answer", "locate_started", "lookup_due", "maintained", "owed", "owed_start",
           "owed_stop_counts", "panic_stop_work", "record_owed_stops", "refuse_owed_start", "remote_configured",
           "resolve_owed_start", "resolve_unsent_start", "start_task_group", "task_group_id", "unsent"]

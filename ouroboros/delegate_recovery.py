"""Restart receipts for saved work and successor proofs for configured sessions.

Schema-2 ``holders`` (``delegate_recovery_holders``) keep independent bindings,
checkpoints and adopted/deferred/refused status. Transaction/generation/attempt/
authority proofs stay; a bad holder cannot discard a valid sibling. Saved
cognition defers probes/POSTs; replay uses the original pending binding and
keeps wait sources until binding/resolution. Orphan exclusions name handles;
Stop reaches late-bound runs without POSTs.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import threading
import uuid
from dataclasses import asdict
from functools import partial
from typing import Any, Mapping, Optional

from ouroboros import delegate_custody as custody
from ouroboros import delegate_recovery_holders as holders
from ouroboros import delegate_restart_records as records
from ouroboros import delegate_supervision_state as checkpoints
from ouroboros.delegate_restart_records import EXIT_ACK as _EXIT_ACK, RETURN_BOUND as _RETURN_BOUND
from ouroboros.delegate_restart_records import direct_restart_transaction
from ouroboros.delegate_restart_records import matches as _restart_matches
from ouroboros.delegate_restart_records import read as _read_restart_transaction
from ouroboros.delegate_restart_records import transaction_path as _restart_transaction_path
from ouroboros.delegate_restart_records import write as _write_restart_transaction
from ouroboros.installation_stop import confirm_absent
from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.recorded_text import recorded_json
from ouroboros.subagent_work_order import work_order_fingerprint
from ouroboros.utils import append_jsonl, atomic_write_json, sha256_text, utc_now_iso

log = logging.getLogger(__name__)

CAUSE_WORKER_CRASH = "non_signal_worker_crash"
CAUSE_PLANNED_SELF_RESTART = "planned_self_restart"
_ALLOWED_CAUSES = {CAUSE_WORKER_CRASH, CAUSE_PLANNED_SELF_RESTART}
NO_RESUME_CAUSES = (
    "owner_restart", "panic", "external_signal", "worker_signal",
    "deadline", "timeout", "explicit_cancellation", "abrupt_whole_app_loss",
)
PLANNED_RESTART_TRANSACTION_ENV = records.TRANSFER_ENV
PLANNED_RESTART_PARENT_ENV = "OUROBOROS_PLANNED_RESTART_PARENT_HANDLE"
PLANNED_RESTART_BINDING_ENV = "OUROBOROS_PLANNED_RESTART_BINDING_HANDLE"
WINDOWS_PARENT_ACK = "windows_direct_parent_handle"
_restart_parent: Optional[dict[str, Any]] = None  # this process's one observation of an inherited parent
_restart_ack_lock = threading.Lock()  # a reader cannot mistake an in-flight one-shot ACK for an unacknowledged exit


def _canonical_hash(value: Any) -> str:
    return sha256_text(recorded_json(value, sort_keys=True, separators=(",", ":"), default=str))


def authority_fingerprint_from_task(task: Mapping[str, Any]) -> str:
    from ouroboros.contracts.task_constraint import normalize_task_constraint
    from ouroboros.contracts.task_contract import build_task_contract

    contract = build_task_contract(task)
    normalized_constraint = normalize_task_constraint(task.get("task_constraint"))
    constraint = asdict(normalized_constraint) if normalized_constraint is not None else {}

    def _root(value: Any) -> str:
        text = str(value or "").strip()
        return str(pathlib.Path(text).resolve(strict=False)) if text else ""

    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    executor_ref = (task.get("executor_ref") if isinstance(task.get("executor_ref"), dict) and task.get("executor_ref")
                    else meta.get("executor_ref") if isinstance(meta.get("executor_ref"), dict) else {})
    return _canonical_hash({
        "task_id": str(task.get("id") or ""),
        "workspace_root": _root(task.get("workspace_root")),
        "workspace_mode": str(task.get("workspace_mode") or ""),
        "drive_root": _root(task.get("drive_root")),
        "task_constraint": constraint,
        "task_contract": contract,
        "executor_ref": executor_ref,
    })


def authority_fingerprint_from_context(ctx: Any) -> str:
    meta = getattr(ctx, "task_metadata", {})
    meta = meta if isinstance(meta, dict) else {}
    return authority_fingerprint_from_task({
        **meta,
        "id": str(getattr(ctx, "task_id", "") or ""),
        "drive_root": str(getattr(ctx, "drive_root", "") or ""),
        "workspace_root": str(getattr(ctx, "workspace_root", "") or meta.get("workspace_root") or ""),
        "workspace_mode": str(getattr(ctx, "workspace_mode", "") or meta.get("workspace_mode") or ""),
        "task_constraint": getattr(ctx, "task_constraint", None) or meta.get("task_constraint") or {},
        "task_contract": getattr(ctx, "task_contract", None) or meta.get("task_contract") or {},
        "executor_ref": getattr(ctx, "executor_ref", None) or meta.get("executor_ref") or {},
    })


def _path(drive_root: Any, task_id: str) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / "delegate_recovery" / f"{task_id}.json"


def _read(drive_root: Any, task_id: str, *, strict: bool = False) -> dict[str, Any]:
    path = _path(drive_root, task_id)
    try:
        return holders.read_view(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        if strict:
            confirm_absent(path)
        return {}
    except (OSError, ValueError):
        if strict:
            raise
        return {}


def _write(drive_root: Any, row: dict[str, Any]) -> None:
    path = _path(drive_root, str(row.get("task_id") or ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(path, holders.write_view(row))
    from ouroboros.maintenance_retirement import artifact_changed
    artifact_changed(drive_root)


_PROCESS_GENERATION = uuid.uuid4().hex
_LEGACY_RESTART_FLAG = "owner_restart_no_resume.flag"
_LEGACY_RESTART_BYTE = "owner_restart_no_resume"


def active_restart_transaction(root: Any) -> dict:
    try:
        return records.RestartLook(root).active
    except (OSError, ValueError):  # observation, not a receipt mutation or a grant
        return {}


_RECEIVER_ENV = records.RECEIVER_ENV
_HELD_RESTRICTIONS: dict[str, dict] = {}  # per drive root: the owner door this process's restore held, until spent


def _made_here(row: Mapping[str, Any]) -> bool:
    """Whether this process made the record, or the server whose pool it works in did."""
    return (row.get("generation"), row.get("supervisor_pid")) == _receiver()


def _preparing_here(row: dict) -> bool:
    return row.get("status") == "prepared" and _made_here(row)


def _receiver() -> tuple[str, int]:
    from multiprocessing import parent_process

    parent = parent_process()
    return (os.environ.get(_RECEIVER_ENV, ""), parent.pid) if parent is not None else (_PROCESS_GENERATION, os.getpid())


def _received_here(row: Mapping[str, Any]) -> bool:
    return not records.receiver_revoked() and (row.get("return_generation") or None, row.get("return_pid")) == _receiver()


def _mark_received(root: Any, row: dict) -> None:
    # Admission precedes store publication. An already active record needs no GC notification.
    row.update(records.unsaid_update(row), status=_RETURN_BOUND, return_generation=_PROCESS_GENERATION,
               return_pid=os.getpid(), updated_at=utc_now_iso())
    atomic_write_json(_restart_transaction_path(root, row["transaction_id"]), row, fsync=True)


def receive_restart_return(root: Any) -> None:
    """After the old Panic's saved identities are retried and before serving, receive the exit proof, even without a
    provider or readable queue.

    Keep the original ACK fields and names. This receipt is no longer an offer to some later boot (including an
    older body reached by Restore); only a new proved returning door can carry it beyond this process. A record it
    cannot read refuses to serve (``OSError``, its path named); a malformed one proves no return and is admitted:
    the restore holds what it may have restricted (``restart_receipt``)."""
    os.environ[_RECEIVER_ENV] = _PROCESS_GENERATION  # the spawned pool reads the owning server's binding
    if os.environ.get(PLANNED_RESTART_TRANSACTION_ENV):
        _ack_direct_exec_successor(root, receiving=True)
        return  # the direct token never licenses an unrelated active launcher receipt
    try:
        row = records.RestartLook(root).active
    except ValueError as exc:
        log.warning("Restart record malformed, nothing returns by it: %s", exc)
        return
    if ((row.get("status"), row.get("exit_code")) == (_EXIT_ACK, 42)
            and not row.get("returns_restored_at") and spawned_successor_is_current(row)):
        _mark_received(root, row)


def received_restart_door(look: records.RestartLook) -> dict:
    """The received door is still this generation's while its outgoing door is only prepared."""
    row = look.decision()
    incoming = look.carried(row, "received_from") if _preparing_here(row) else row
    return incoming if records.acknowledged(incoming) and _received_here(incoming) else {}


def restart_handoff_source(root: Any, row: dict, *, look: records.RestartLook | None = None, naming: bool = False,
                           require_legacy_successor: bool = False, task_id: str = "") -> dict:
    """Resolve a locator against this receiver's effective selection, not the origin's spend history."""
    legacy = row.get("status") == _EXIT_ACK and not (row.get("return_generation") or row.get("returns_restored_at"))
    if records.receiver_revoked() or not (records.acknowledged(row) or legacy and not naming):
        return {}
    look = look if look is not None else records.RestartLook(root)
    active = look.decision()
    if not naming and legacy and (not active or _restart_matches(row, active)):
        if task_id and task_id not in look.names(row, "task_ids"):
            return {}
        return row if not require_legacy_successor or spawned_successor_is_current(row) else {}
    selected, incoming = (row, received_restart_door(look)) if row.get("returns_restored_at") and _received_here(row) else _handoff_basis(look)
    # Keep the locator for the native question. It cannot lend a pre-Restart physical run after the
    # manual restriction is spent, including when Apply was the door that received its choices.
    manual = bool(incoming.get("door") == "owner_restart"
                  or incoming.get("carried_owner_restart") and not _restart_matches(row, incoming))
    return records.selected_handoff(look, row, selected, manual=manual, task_id=task_id)


def _handoff_basis(look: records.RestartLook) -> tuple[dict, dict]:
    if look.handoff_basis is None:
        incoming = received_restart_door(look)
        # A forwarding door may have applied its carried receipt instead of itself. The applier kept its choices.
        carried = look.carried(incoming) if not incoming.get("returns_restored_at") else {}
        selected = incoming if incoming.get("returns_restored_at") else (
            carried if carried.get("returns_restored_at") and _received_here(carried) else _queue_source(look, active=incoming or look.decision()))
        look.handoff_basis = selected, incoming
    return look.handoff_basis


def _queue_source(look: records.RestartLook, *, as_link: bool = False, active: dict | None = None) -> dict:
    """The door's own proved return or its carried queue; as_link also preserves an unreadable address."""
    row = look.decision() if active is None else active
    if records.receiver_revoked() or not row or row.get("returns_restored_at"):
        return {}
    ack = records.acknowledged(row) and (
        _received_here(row) if row.get("status") == _RETURN_BOUND or row.get("return_generation")
        else spawned_successor_is_current(row))
    if "carried_from" in row and (ack or _preparing_here(row)):
        row = look.forwarded(row, has_ack=ack, as_link=as_link)
    elif not ack:
        return {}
    return records.identity(row) if as_link and row else row


def restart_queue_source(root: Any) -> dict:
    """Passive observation. Neither first acquisition nor replay spends an exit token here."""
    try:
        return _queue_source(records.RestartLook(root))
    except (OSError, ValueError):
        return {}


def _prepared_owner_restart(*, legacy=False, carried=None) -> dict:
    return {"schema": 1, "transaction_id": uuid.uuid4().hex, "door": "owner_restart",
            "status": "prepared", "supervisor_pid": 0 if legacy else os.getpid(),
            "generation": "legacy" if legacy else _PROCESS_GENERATION,
            "door_applied_at": "", "task_ids": [], "prepared_at": utc_now_iso(), "expected_exit_code": 42,
            **(carried or {})}


def prepare_owner_restart(root: Any, *, legacy: bool = False, carried: Optional[dict] = None,
                          look: records.RestartLook | None = None) -> dict:
    """Publish the new door before stopping work. A legacy restriction has no exiting supervisor to ACK."""
    with records.transition:
        look = look if look is not None else records.RestartLook(root)
        row = _prepared_owner_restart(legacy=legacy, carried=carried)
        records.publish(root, row, previous=look.previous_pointer())
        return row


def _legacy_look(path: pathlib.Path, look: Any) -> Any:
    """``look(path)``: ``None`` for a file confirmed absent, ``False`` for one it cannot look at, which is unknown,
    never absent (#5015)."""
    try:
        try:
            return look(path)
        except FileNotFoundError:
            return confirm_absent(path)
    except OSError:
        return False


def import_legacy_restart(root: Any, *, look: records.RestartLook | None = None) -> str:
    """Translate old flags once at boot, never from a work decision. Returns the door that an input this look could not
    read keeps shut, whatever a later look reads there: ``panic`` for Panic's file (it may hold an old restart's bytes
    too), ``owner_restart`` for the old flag; ``""`` when it looked at both (#5015)."""
    from ouroboros.installation_stop import extinguish_input, panic_input_path, read_input

    old_flag = pathlib.Path(root) / "state" / _LEGACY_RESTART_FLAG
    old = _legacy_look(old_flag, pathlib.Path.lstat)
    held = _legacy_look(panic_input_path(root), read_input)  # bytes, never waiting: as every reader of that file
    old_byte = held[1] if held and held[0] == _LEGACY_RESTART_BYTE.encode() else {}
    if old or old_byte:
        with records.transition:
            look = look if look is not None else records.RestartLook(root)
            try:
                row = look.decision()
            except ValueError:
                row = {}
            # A legacy flag cannot rename an unconsumed transaction or overwrite an unread one.
            if not row or row.get("door_applied_at") or (row.get("door") != "owner_restart" and row.get("returns_restored_at")):
                look.active = prepare_owner_restart(root, legacy=True, look=look)
        if old:
            old_flag.unlink(missing_ok=True)
        if old_byte:  # that very file: a Panic written since is another file at the name (#5015)
            extinguish_input(root, old_byte)
    return "panic" if held is False else "owner_restart" if old is False else ""


def boot_door(root, seen: Optional[list] = None, receipt: Optional[dict] = None) -> str:
    """Translate unconsumed installation inputs at snapshot restoration only. ``seen`` receives the Panic input this
    one look decided on (``installation_stop.door_input``), ``receipt`` its restart record (``restart_receipt``); an old
    input it could not read restricts unnamed, ``{"old_input": kind}``, until the start's next look translates it."""
    from ouroboros.installation_stop import door_input

    with records.transition:
        look = records.RestartLook(root)
        unread = import_legacy_restart(root, look=look)
        facts = restart_receipt(root, look=look)
        look.boot = True  # the finalized names are rechecked under Q when applying them, not by a second disk look
    held = door_input(root)
    if seen is not None:
        seen.append(held)
    if receipt is not None:
        receipt.update(facts, look=look, restriction=facts["restriction"] or ({"old_input": unread} if unread else {}))
    if held != {} or unread == "panic":
        return "panic"
    return "owner_restart" if unread or facts["restriction"] else ""


def restart_receipt(root: Any, *, look: records.RestartLook | None = None) -> dict:
    """Proved returns and unconsumed restriction from one strict look. I/O failure waits; malformed bytes prove no
    return, and a legacy door holds restored sleeps and technical pauses once (#5136)."""
    with records.transition:
        look = look if look is not None else records.RestartLook(root)
        link = None
        try:
            link = look.decision().get("carried_from")
            returns, restriction = _queue_source(look), _owner_restriction(look)
        except ValueError as exc:
            log.warning("Restart record malformed: nothing returns by it and restored work is held once: %s", exc)
            look.active = restriction = prepare_owner_restart(root, legacy=True, look=look)
            returns = {}
        look.read_pending_origins(returns)
        unproved = link.get("transaction_id") if isinstance(link, dict) else None
        return {"returns": returns, "restriction": restriction,
                "unproved": unproved if unproved != returns.get("transaction_id") else None}


def _owner_restriction(look: records.RestartLook) -> dict:
    """The unconsumed previous owner door, read strictly. A later door can carry the restriction, independently of
    return ACK."""
    row = look.decision()
    if (_preparing_here(row) or row.get("door") != "owner_restart") and row.get("carried_owner_restart"):
        owner_id = str(row["carried_owner_restart"])
        row = look.read(owner_id)
        if (row.get("transaction_id"), row.get("door")) != (owner_id, "owner_restart"):
            raise ValueError(f"Missing carried owner Restart: {_restart_transaction_path(look.root, owner_id)}")
    if (row.get("door") == "owner_restart" and not row.get("door_applied_at")
            and row.get("status") in {"prepared", _EXIT_ACK, _RETURN_BOUND}
            and (row.get("generation") != _PROCESS_GENERATION or row.get("supervisor_pid") != os.getpid())):
        return row
    return {}


def pending_owner_restart(root: Any) -> dict:
    """``_owner_restriction`` for the readers that wait on it: one they cannot read or parse restricts, unnamed, until
    the restore restates it (``restart_receipt``)."""
    try:
        return _owner_restriction(records.RestartLook(root))
    except (OSError, ValueError) as exc:
        return {"unread": str(exc)}


def owner_restart_held(root: Any, held: Optional[dict] = None) -> dict:
    """The owner restriction this process's restore held (``restart_receipt``), recorded by that restore as ``held``.
    Only it is spent (``consume_owner_restart``): a record first read later never lifts holds nobody applied."""
    key = str(pathlib.Path(root).resolve())
    if held is not None:
        _HELD_RESTRICTIONS[key] = dict(held)
    return _HELD_RESTRICTIONS.get(key, {})


def owner_restart_in_progress(root: Any) -> bool:
    """Server latches, or a worker's own parent's prepared door; never Panic."""
    import multiprocessing

    parent = multiprocessing.parent_process()
    if parent is not None:
        row = active_restart_transaction(root)
        return bool(row.get("door") == "owner_restart" and row.get("status") == "prepared"
                    and not row.get("door_applied_at") and row.get("supervisor_pid") == parent.pid)
    from ouroboros import server_restart

    return bool(pathlib.Path(root) == pathlib.Path(server_restart.DATA_DIR)
                and server_restart._OWNER_STOP_BEGAN.is_set())


def consume_owner_restart(root: Any, row: dict) -> None:
    """Spend the restriction the restore held, once its holds are durable; one it could not name has no record."""
    with records.transition:
        if row.get("transaction_id"):
            current = _read_restart_transaction(root, row["transaction_id"], strict=True)
            if not _restart_matches(row, current):
                raise OSError("The owner Restart this restore held changed before consumption")
            if not current.get("door_applied_at"):
                _write_restart_transaction(root, {**current, "door_applied_at": utc_now_iso()})
        _HELD_RESTRICTIONS.pop(str(pathlib.Path(root).resolve()), None)


def arm_active_planned_restart_transaction(drive_root: Any) -> str:
    """Pass a prepared restart transaction to a direct exec/spawn successor.

    Launcher-managed exits acknowledge the same durable transaction by waiting
    for exit code 42.  A direct server re-exec has no launcher, so it carries
    the already-created transaction id through the existing one-shot
    environment handoff consumed by ``_ack_direct_exec_successor``.
    """
    try:
        row = records.RestartLook(drive_root).active
    except (OSError, ValueError):
        return ""
    if (row.get("status") != "prepared" or row.get("ack_source") == records.LAUNCHER_ACK
            or int(row.get("supervisor_pid") or 0) != os.getpid()):
        return ""
    os.environ[PLANNED_RESTART_TRANSACTION_ENV] = row["transaction_id"]
    return row["transaction_id"]


def acknowledge_observed_restart_exit(
    drive_root: Any, *, supervisor_pid: int, exit_code: int, bind_successor: bool = False,
) -> bool:
    """Launcher-side proof that the exact prepared generation exited with code 42."""

    try:
        row = records.RestartLook(drive_root).active
    except (OSError, ValueError):
        return False
    if (
        row.get("status") != "prepared"
        or row.get("ack_source") == records.LAUNCHER_ACK
        or int(row.get("supervisor_pid") or 0) != int(supervisor_pid)
        or int(exit_code) != 42
    ):
        return False
    records.record_launcher_exit(drive_root, row, bind_successor=bind_successor)
    # History only. The custody store's lazy imports could now belong to a different checkout.
    try:
        event = custody._event_row("delegate_restart_transaction_acknowledged", {
            "restart_transaction_id": row["transaction_id"], "receipt_status": row["status"],
            "supervisor_pid": int(supervisor_pid), "exit_code": 42,
            "task_ids": row.get("task_ids", []), "ack_source": records.LAUNCHER_ACK,
        })
        append_jsonl(custody.event_log_path(drive_root), event, ensure_record_boundary=True,
                     require_lock=True, lock_timeout_sec=0, live=False)  # logs an unconfirmed append itself
    except Exception:
        log.warning("Could not record launcher restart acknowledgement in the event log", exc_info=True)
    return True


def launcher_acknowledger(repo_dir: pathlib.Path):
    """The launcher can keep its writer across a downgrade. Use Restore's witness for the target reader."""
    reader = repo_dir / "ouroboros" / "delegate_restart_records.py"
    try:
        reader.stat()
    except FileNotFoundError:
        confirm_absent(reader)
        return acknowledge_observed_restart_exit
    return partial(acknowledge_observed_restart_exit, bind_successor=True)


def direct_spawn_successor_matches(row: Mapping[str, Any]) -> bool:
    """Only the measured child of this successful supervised spawn may acknowledge it."""
    from ouroboros.process_custody import _fingerprint_matches

    entry = row.get("direct_spawn_successor")
    return bool(isinstance(entry, dict) and entry.get("pid") == os.getpid()
                and entry.get("purpose") == "server_restart_fallback" and entry.get("scope") == "daemon"
                and _fingerprint_matches(entry, require_measured=True))


def spawned_successor_is_current(row: Mapping[str, Any]) -> bool:
    """A spawn acknowledgement lends its returns only to the exact successor it bound."""
    if row.get("ack_source") == WINDOWS_PARENT_ACK:
        from ouroboros.platform_layer import process_start_time

        return (row.get("successor_pid"), row.get("successor_birth")) == (os.getpid(), process_start_time(os.getpid()))
    return row.get("ack_source") != "direct_spawn_successor" or direct_spawn_successor_matches(row)


def bind_restart_successor(drive_root: Any, row: dict[str, Any], proc: Any) -> None:
    """Inside the held transaction, the spawning parent names its one successor.

    POSIX (exec failed): the exact custodied spawn. Windows: this generation's birth
    and the successor's PID/birth, which count only after the successor has observed
    this exact parent's exit 42 through its inherited handle.
    """
    if IS_WINDOWS:
        from ouroboros.platform_layer import process_start_time

        births = process_start_time(os.getpid()), process_start_time(int(proc.pid))
        if not all(births):
            raise ValueError(f"restart transaction {row.get('transaction_id')!r} cannot bind its successor")
        row.update(supervisor_birth=births[0], successor_pid=int(proc.pid), successor_birth=births[1])
    else:
        row["direct_spawn_successor"] = proc._ouroboros_custody
    _write_restart_transaction(drive_root, row)


def observe_restart_parent() -> dict[str, Any]:
    """Wait once for the parent a Windows direct restart passed as an inherited handle.

    Returns its ``pid``, ``birth`` and ``exit_code`` (empty without a handle or an
    observation); later readers share this one result, and children never inherit it.
    """
    global _restart_parent
    if _restart_parent is None:
        _restart_parent, handle = {}, os.environ.pop(PLANNED_RESTART_PARENT_ENV, "")
        binding = os.environ.pop(PLANNED_RESTART_BINDING_ENV, "")
        if binding:
            try:
                from ouroboros.platform_layer import await_restart_binding

                await_restart_binding(int(binding))
            except Exception as exc:
                log.warning("The bootstrap restart binding wait failed: %s", exc)
        if handle:
            try:
                from ouroboros.platform_layer import await_process_handle

                _restart_parent = await_process_handle(int(handle))
            except Exception as exc:
                log.warning("The restart parent handle could not be observed: %s", exc)
    return _restart_parent


def _windows_successor_problem(row: Mapping[str, Any], parent: Mapping[str, Any]) -> str:
    from ouroboros.platform_layer import process_start_time

    if not row:
        return "the transaction is not this restart's active prepared one"
    if parent.get("exit_code") != 42:
        return f"parent exit {parent.get('exit_code', 'unobserved')}"
    if (parent.get("pid"), parent.get("birth")) != (int(row.get("supervisor_pid") or 0), row.get("supervisor_birth")):
        return "the exited parent is not the prepared generation"
    if (row.get("successor_pid"), row.get("successor_birth")) != (os.getpid(), process_start_time(os.getpid())):
        return "this process is not the bound successor"
    return ""


def _transfer_proof(transaction_id: str, row: Mapping[str, Any], parent: Mapping[str, Any]) -> str:
    """This process's acknowledgement source for a valid prepared row, else ``""``.

    Launcher: the observing shell offered this exact name to one startup attempt.
    Direct POSIX: same-PID exec, or the exact custodied spawn after a failed exec. Windows
    accepts neither: only the inherited parent's observed exit 42 and the identities
    that parent bound, read after that wait.
    """
    if transaction_id.startswith(records.LAUNCHER_OFFER_PREFIX):
        return records.LAUNCHER_ACK if row.get("exit_code") == 42 else ""
    if IS_WINDOWS:
        if problem := _windows_successor_problem(row, parent):
            log.warning("Restart %s continuation unproven, its handoffs are not resumed: %s", transaction_id, problem)
            return ""
        return WINDOWS_PARENT_ACK
    if not row:
        return ""
    if "direct_spawn_successor" in row:
        return "direct_spawn_successor" if direct_spawn_successor_matches(row) else ""
    return "direct_exec_successor" if int(row.get("supervisor_pid") or 0) == os.getpid() else ""


def _ack_direct_exec_successor(drive_root: Any, *, receiving: bool = False) -> bool:
    """Consume a named restart at receiving boot; an older direct caller may acknowledge without binding.

    Spend the handoff name only on a known outcome. A proof still locked or unreadable keeps it and refuses this
    boot; a write whose outcome is unknown counts only as the row a strict read then finds.
    """
    with _restart_ack_lock:
        transaction_id = os.environ.get(PLANNED_RESTART_TRANSACTION_ENV, "")
        if not transaction_id or (not receiving and transaction_id.startswith(records.LAUNCHER_OFFER_PREFIX)):
            return False
        parent = observe_restart_parent() if IS_WINDOWS else {}
        try:
            with direct_restart_transaction(drive_root, transaction_id, strict=True) as row:
                if ack_source := _transfer_proof(transaction_id, row, parent):
                    row.update({"status": _EXIT_ACK, "exit_code": 42,
                                "exit_acknowledged_at": utc_now_iso(), "ack_source": ack_source})
                    try:
                        _mark_received(drive_root, row) if receiving else _write_restart_transaction(drive_root, row)
                    except OSError as write_error:
                        try:
                            stored = _read_restart_transaction(drive_root, row["transaction_id"], strict=True)
                        except (OSError, ValueError) as exc:
                            raise write_error from exc  # the write is unknown, not a confirmed malformed input
                        if stored != row:
                            raise
        except ValueError as exc:  # malformed: known to prove nothing
            ack_source = ""
            log.warning("Restart %s proof malformed, nothing returns by it: %s", transaction_id, exc)
        except OSError:
            if receiving:
                raise
            log.warning("Restart %s proof not read yet, its token is kept", transaction_id, exc_info=True)
            return False
        os.environ.pop(PLANNED_RESTART_TRANSACTION_ENV, None)
        if not ack_source:
            return False
        if receiving:
            log.info("Received restart transaction %s via %s", transaction_id, ack_source)
            return True
    custody.emit(drive_root, "delegate_restart_transaction_acknowledged", {
        "restart_transaction_id": transaction_id,
        "supervisor_pid": row["supervisor_pid"], "exit_code": 42,
        "task_ids": list(row.get("task_ids") or []), "ack_source": ack_source,
    })
    return True


def _selected_session(task: Mapping[str, Any]) -> dict[str, Any]:
    snapshot = task.get("configured_subagent") if isinstance(task.get("configured_subagent"), dict) else {}
    route = snapshot.get("route") if isinstance(snapshot.get("route"), dict) else {}
    return snapshot if str(route.get("kind") or "") == "agent_session" else {}


def unsettled_start_ids(
    drive_root: Any, task_id: str, *, rows: Optional[list[dict[str, Any]]] = None, continuing: str = "",
) -> dict[str, list[str]]:
    """Durable run/start obligations from one consistent custody snapshot.

    The store answers from ONE transaction of this task's runs and open requests
    (``task_snapshot``): STARTED moves a start from its request to its run in one
    commit, which two reads could straddle and see in neither; no other task's
    request is decoded. ``rows`` folds an explicit chain snapshot instead.

    A review run is the review substrate's obligation, not the actor's
    delegation slot, so it never blocks the actor's own start; nor does the
    undisposed candidate patch of the run a start is ``continuing``, nor that run
    once its terminal is observed (its accounting finishes in the background, #1969).
    Evidence-only captures owe no apply debt. A readonly continuation leaves a
    candidate patch waiting for its own disposition; it is not a fresh replacement.
    """

    mine = str(task_id or "")
    if rows is not None:
        snapshot = list(rows)
        runs = custody.replay(drive_root, rows=snapshot)
        pending = custody.pending_invocations(drive_root, rows=snapshot)
    else:
        from ouroboros.delegate_custody_current import task_snapshot

        view = task_snapshot(drive_root, mine)
        runs, pending = view["runs"], view["pending"]
    return {
        "open_run_ids": [
            row.run_id for row in runs.values()
            if row.task_id == mine and not row.settled and not row.review_owned
            and not (row.run_id == continuing and row.terminal_state in custody.TERMINAL_STATES)
        ],
        "pending_invocation_ids": [
            str(row.get("invocation_id") or "")
            for row in pending
            if str(row.get("task_id") or "") == mine
            and not custody.review_owned_source(row.get("source"))
        ],
        "undisposed_patch_run_ids": [
            row.run_id for row in runs.values()
            if row.task_id == mine and row.snapshot_id and row.settled
            and custody.candidate_apply_possible(row)
            and not row.patch_disposed and not row.review_owned and row.run_id != continuing
        ],
    }


def reconcile_unrecoverable_task(drive_root: Any, task_id: str) -> None:
    """Fail-soft cancellation/settlement for a task without a valid successor."""

    try:
        from ouroboros import delegate_terminal
        from ouroboros.delegate_custody_reconcile import attach_only_gateway

        result = delegate_terminal.terminal_reconcile_task(  # a release: attach only, no replay
            drive_root, str(task_id or ""), trigger="unrecoverable_successor",
            gateway_factory=attach_only_gateway,
        )
        delegate_terminal.record_terminal_reconciliation(
            drive_root, str(task_id or ""), result,
        )
    except Exception:
        log.debug("Unrecoverable delegate reconciliation failed", exc_info=True)


def prepare_worker_crash_handoff(
    drive_root: Any,
    task: Mapping[str, Any],
    *,
    old_attempt: int,
    new_attempt: int,
    worker_id: int,
    exitcode: Optional[int],
) -> dict[str, Any]:
    """Reserve one same-generation successor and settle anything unprovable.

    A signal death (``exitcode < 0``) reserves nothing (D24, ``worker_signal``): the leaf
    settles as on abrupt loss and the retried attempt continues through ``continue_from``;
    an exit-code death keeps its handoff."""
    if isinstance(exitcode, int) and exitcode < 0:
        return {}
    try:
        row = prepare_handoff(
            drive_root, task, cause=CAUSE_WORKER_CRASH,
            old_attempt=old_attempt, new_attempt=new_attempt,
            worker_id=worker_id, exitcode=exitcode,
        )
    except Exception:
        log.debug("Worker-crash delegate handoff preparation failed", exc_info=True)
        row = {}
    return row


def veto_worker_retry_handoff(
    drive_root: Any, task_id: str, handoff: Mapping[str, Any], admission_block: str,
) -> None:
    if not handoff:
        return
    try:
        veto_handoff(drive_root, task_id, f"retry_admission_blocked:{admission_block}")
    except Exception:
        log.debug("Admission-blocked handoff veto failed", exc_info=True)


def _holder_matches(row: Mapping[str, Any], holder: Any, *, pending: bool) -> bool:
    identity = "pending_invocation_id" if pending else "run_id"
    holder_identity = _holder_value(holder, "invocation_id" if pending else "run_id", pending=pending)
    if holder_identity != str(row.get(identity) or ""):
        return False
    return all(
        _holder_value(holder, name, pending=pending) == str(row.get(name) or "")
        for name in (
            "selected_subagent_id", "config_fingerprint", "authority_fingerprint",
            "work_order_fingerprint", "snapshot_id", "execution_root",
            "baseline_sha", "target_root",
        )
    )


def _saved_handoff_holder(drive_root: Any, row: Mapping[str, Any]) -> tuple[Any, dict, str]:
    """Prove the reserved identity locally, including pending→bound and late settlement.

    One current task snapshot sees both sides of STARTED. Absence from open
    custody alone never loses a settled run. An unreadable store retains the
    reservation; a proved different holder still vetoes it. A pending
    reservation whose exact invocation was definitively refused, or bound and
    settled beside newer custody, is ``saved_invocation_resolved``.
    """
    from ouroboros.delegate_custody_current import task_snapshot

    try:
        view = task_snapshot(drive_root, str(row.get("task_id") or ""))
    except Exception:
        return None, {}, "custody_unreadable"
    runs = [run for run in view["runs"].values() if not run.review_owned]
    pending = [item for item in view["pending"] if not custody.review_owned_source(item.get("source"))]
    pending_id, run_id = str(row.get("pending_invocation_id") or ""), str(row.get("run_id") or "")
    holders = [run for run in runs if (run.run_id == run_id if run_id else
                                      bool(pending_id) and run.invocation_id == pending_id)]
    requests = [item for item in pending if item.get("invocation_id") == pending_id]
    if not holders and len(requests) == 1 and not row.get("settled_terminal"):
        request = requests[0]
        if _holder_matches(row, request, pending=True):
            return None, request, ""
    if len(holders) == 1:
        run = holders[0]
        if ((not row.get("settled_terminal") or run.settled)
                and (not pending_id or run.invocation_id == pending_id)
                and _holder_matches({**row, "run_id": run.run_id}, run, pending=False)):
            return run, {}, ""
    if pending_id and not run_id and not requests and _pending_resolved(drive_root, row, holders):
        return None, {}, "saved_invocation_resolved"
    return None, {}, "saved_holder_binding_mismatch"


def _pending_resolved(drive_root: Any, row: Mapping[str, Any], bound: list) -> bool:
    """Whether the reserved invocation's own exact fate is final; unknown or foreign is not."""
    if bound:
        return (len(bound) == 1 and bound[0].settled
                and _holder_matches({**row, "run_id": bound[0].run_id}, bound[0], pending=False))
    try:
        fate = custody.invocation_record(drive_root, str(row.get("pending_invocation_id") or "")) or {}
    except Exception:
        return False
    return (fate.get("state") == "failed_definite" and fate.get("task_id") == row.get("task_id")
            and _holder_matches(row, {**fate, "invocation_id": row.get("pending_invocation_id")}, pending=True))


def restore_bound_handoff(ctx: Any, run_id: str) -> None:
    """Carry a deferred pending wait only once its exact invocation has a run.

    Until then its cursor, wake and ACK sources remain in the adopted handoff;
    no empty run-id supervision state is written. Called by the actual wait.
    """
    drive = custody.custody_root(ctx)
    row = _read(drive, str(getattr(ctx, "task_id", "") or ""))
    if not row or int(row.get("new_attempt") or 0) != int(getattr(ctx, "task_attempt", None) or 1):
        return
    for holder in row["holders"]:
        if holder.get("status") != "adopted" or holder.get("run_id") or not holder.get("pending_invocation_id"):
            continue
        run, _, error = _saved_handoff_holder(drive, holders.scoped(row, holder))
        if not error and run is not None and run.run_id == run_id:
            _restore_wait_checkpoint(drive, {**holders.scoped(row, holder), "run_id": run_id})
            holder["run_id"] = run_id
            _write(drive, row)


def _holder_value(holder: Any, name: str, *, pending: bool) -> str:
    return (
        str(holder.get(name) or "")
        if pending else str(getattr(holder, name, "") or "")
    )


def _run_probe_error(drive: Any, run: Any, seen: Optional[dict] = None) -> str:
    """Why an unsettled run's exact read on its own engine does not prove it, else "". ``seen`` (an adoption's)
    receives an ended state that read observed of an ordinary run, validated as its own answer in its own store
    (``recovered_cancel_detail``), as ``observed_state``: carried to the first receipt, never recorded or collected."""
    gateway = None
    try:  # the run's own engine (``execution_domain``): another engine's answer proves nothing about it
        from ouroboros import claudexor_daemon
        from ouroboros.delegate_custody_usage import run_names
        from ouroboros.execution_domain import run_gateway
        if run.resume_start_state is not None and run.terminal_state in custody.TERMINAL_STATES and run.terminal_source:
            from ouroboros.delegate_collection import _read_source
            retained = _read_source(drive, run, run.terminal_source)
            if run.run_id in run_names(retained) and custody.summary_of(retained).get("state") == run.terminal_state:
                return ""
            return "saved_terminal_mismatch"
        gateway = run_gateway(run, claudexor_daemon.ensure_owned_gateway)
        detail = gateway.get_run(run.run_id)
        names = run_names(detail)
        if names and run.run_id not in names:
            return "wrong_run"
        if run.resume_start_state is not None:
            from ouroboros.delegate_collection import observe_run
            from ouroboros.delegate_custody_current import run as current_run
            from ouroboros.delegate_resume import ACTIVE, recovered_cancel_detail

            state = custody.summary_of(detail).get("state")
            # The full read proves the recovered run's own answer (``recovered_cancel_detail``):
            # its name and its own store, a silent store id riding the store the gateway itself
            # confirms. A successful exact read also binds an admission-left-unbound row there.
            custody.bind_daemon_store(drive, gateway, run)
            if not recovered_cancel_detail(gateway, run, detail) or state not in ACTIVE | custody.TERMINAL_STATES:
                return "start_state_unobserved"
            # observe_run can return False for an unchanged live run. Its durable binding is the receipt.
            observe_run(drive, run, detail)
            observed = current_run(drive, run.run_id)
            if (not observed or (observed.task_id, observed.invocation_id) != (run.task_id, run.invocation_id)
                    or observed.resume_start_state not in ACTIVE | custody.TERMINAL_STATES):
                return "start_state_unsaved"
            terminal = state if state in custody.TERMINAL_STATES else observed.resume_start_state
            if terminal in custody.TERMINAL_STATES and (observed.terminal_state != terminal or not observed.terminal_source):
                return "terminal_unsaved"
            run.terminal_state, run.settled = observed.terminal_state, observed.settled
        elif seen is not None and (state := str(custody.summary_of(detail).get("state") or "")) in custody.TERMINAL_STATES:
            from ouroboros.delegate_resume import recovered_cancel_detail

            if recovered_cancel_detail(gateway, run, detail):
                seen["observed_state"] = state
        return ""
    except Exception as exc:
        return type(exc).__name__
    finally:
        if gateway is not None:  # pragma: no branch - paired with the acquisition above
            gateway.close()


def _successor_binding_mismatch(row: Mapping[str, Any], task: Mapping[str, Any]) -> str:
    """Re-prove task authority plus the exact leaf binding reserved at handoff.

    The task's first physical invocation, when one exists, is bound to the task
    snapshot.  An explicit same-nanny replacement (or a root-direct leaf) has its
    own later durable actor/work-order binding, so recovery follows that unique
    custody holder rather than retargeting it back to the task's initial actor.
    """

    if "holders" in row:
        # The task may resume when at least one independently proved holder remains.
        failures = [_successor_binding_mismatch(holders.scoped(dict(row), h), task) for h in row["holders"]]
        return "" if any(not error for error in failures) else failures[0] if failures else "holders_missing"
    if str(row.get("authority_fingerprint") or "") != authority_fingerprint_from_task(task):
        return "authority_mismatch"
    binding_source = str(row.get("actor_binding_source") or "task_snapshot")
    if binding_source == "current_custody_holder":
        if all(
            str(row.get(name) or "")
            for name in (
                "selected_subagent_id", "config_fingerprint", "work_order_fingerprint",
            )
        ):
            return ""
        return "current_holder_binding_incomplete"
    if binding_source != "task_snapshot":
        return "actor_binding_source_invalid"
    snapshot = _selected_session(task)
    if str(row.get("config_fingerprint") or "") != str(snapshot.get("config_fingerprint") or ""):
        return "config_mismatch"
    if str(row.get("selected_subagent_id") or "") != str(snapshot.get("selected_subagent_id") or ""):
        return "actor_mismatch"
    if not work_order_fingerprint(task, expected_sha=str(row.get("work_order_fingerprint") or "")):
        return "work_order_mismatch"
    return ""


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    from ouroboros.platform_layer import pid_is_alive

    return bool(pid_is_alive(pid))


def _restore_wait_checkpoint(drive_root: Any, row: Mapping[str, Any]) -> dict[str, Any]:
    """Return a reserved wait to its run's record; give back the payload of the wake that record then owes.

    Every cold return of an attempt adopts its handoff again, so the copy only fills what the record lacks:
    the run's later wake, checkpoint and acknowledgements stay, and a hold that ended stays ended. The record is
    read, filled and saved in one locked pass, so a wake acknowledged meanwhile is neither shown nor put back.
    """
    task_id, run_id = str(row.get("task_id") or ""), str(row.get("run_id") or "")
    path = pathlib.Path(drive_root) / "state" / "delegate_supervision" / f"{task_id}.json"

    def fill(state: dict) -> None:
        state.update({"journal_cursor": max(int(state.get("journal_cursor") or 0), int(row.get("journal_cursor") or 0)),
                      "interaction_acknowledged_ids": sorted(set(state.get("interaction_acknowledged_ids") or [])
                                                             | set(row.get("interaction_acknowledged_ids") or []))})
        for key in ("checkpoint", *checkpoints.TASK_FIELDS):  # an ended hold is absent: only a lost file takes it back
            if key in row and key not in state and (key != "unknown_provider_hold" or not path.exists()):
                state[key] = row[key]
        wake = holders.pending_wake(state, row.get("pending_wake") or {})
        if str(wake.get("attempt_key") or "") != str(row.get("new_attempt") or ""):
            wake = _successor_pending_wake(wake)  # an earlier attempt's loop controls ended with it
        state["pending_wake"] = wake  # what it filtered away is owed no longer, also at the next reservation
        if wake:
            state["status"] = "wake_pending"
        elif state.get("status") != "awake":  # an acknowledged wake stays replayable if this attempt's worker dies
            state["status"] = "adopted"

    state = checkpoints.edit_view(path, drive_root, task_id, run_id, fill)
    return (state["pending_wake"].get("payload") or {}) if state["status"] == "wake_pending" else {}


def _successor_pending_wake(value: Any) -> dict[str, Any]:
    """Remove attempt-local loop controls from a successor's replay payload."""
    wake = dict(value) if isinstance(value, dict) else {}
    payload = wake.get("payload") if isinstance(wake.get("payload"), dict) else {}
    events = payload.get("wake_events") if isinstance(payload.get("wake_events"), list) else []
    if not events:
        return wake
    from ouroboros.delegate_supervision import _LOOP_CONTROL_KINDS, _QUIET_STATUSES

    kept = [
        dict(item) for item in events if isinstance(item, dict)
        and str(item.get("kind") or "") not in _LOOP_CONTROL_KINDS
    ]
    if len(kept) == len(events):
        return wake
    payload = dict(payload)
    if kept:
        payload["wake_events"] = kept
    else:
        payload.pop("wake_events", None)
    told = kept or payload.get("questions") or payload.get("observation_lost")
    if not told and str(payload.get("status") or "") in _QUIET_STATUSES:
        return {}
    return {**wake, "payload": payload}


def _handoff_wait_source(drive_root: Any, task: Mapping[str, Any], attempt: int) -> Optional[dict]:
    """All run checkpoints, plus unbound reservations whose wait sources remain deferred."""
    task_id = str(task.get("id") or "")
    try:
        previous = _read(drive_root, task_id, strict=True)
        state = checkpoints.read(pathlib.Path(drive_root) / "state" / "delegate_supervision" / f"{task_id}.json")
    except (OSError, ValueError, RuntimeError):
        return None
    deferred, blocked = {}, {}
    for holder in previous.get("holders", []):
        if holder.get("status") not in {"adopted", "reserved", "pre_adopted", "deferred"} or not holder.get("pending_invocation_id"):
            continue
        source_attempt = previous.get("new_attempt" if holder.get("status") in {"adopted", "deferred"} else "old_attempt")
        scoped = holders.scoped(previous, holder)
        error = ("pending_wait_owner_mismatch" if previous.get("task_id") != task_id or int(source_attempt or 0) != attempt
                 else _successor_binding_mismatch(scoped, task))
        run, custody_error = None, ""
        if not error:
            run, _, custody_error = _saved_handoff_holder(drive_root, scoped)
            error = custody_error
        if error == "saved_invocation_resolved":
            continue
        if error:
            blocked[holder["pending_invocation_id"]] = {**holder, "status": "deferred", "deferred_reason": error}
            continue
        for key, value in checkpoints.task_facts(previous).items():
            state.setdefault(key, value)
        if run is not None:
            # Resolved old work need not displace the current run's delivered view.
            if not run.settled or holder.get("pending_wake"):
                state["runs"].setdefault(run.run_id, {**holder, "status": "wake_pending" if holder.get("pending_wake") else "adopted"})
        else:
            deferred[holder["pending_invocation_id"]] = dict(holder)
    state.update(deferred_holders=deferred, blocked_holders=blocked, previous=previous)
    return state


def prepare_handoff(
    drive_root: Any, task: Mapping[str, Any], *, cause: str, old_attempt: int, new_attempt: int,
    worker_id: int = 0, exitcode: Optional[int] = None, restart_transaction_id: str = "",
) -> dict[str, Any]:
    """Reserve every exact ordinary holder independently; review custody stays with its panel."""
    if cause not in _ALLOWED_CAUSES or not task.get("id"):
        return {}
    task_id = str(task["id"])
    supervision = _handoff_wait_source(drive_root, task, int(old_attempt))
    if supervision is None or custody.custody_log_unreadable(drive_root):
        return {}
    from ouroboros.delegate_custody_current import task_snapshot

    try:
        view = task_snapshot(drive_root, task_id)
    except Exception:
        return {}
    active = any(not run.settled and not run.review_owned for run in view["runs"].values()) or bool(view["pending"])
    candidates = [(run, False) for run in view["runs"].values() if not run.review_owned
                  and (not run.settled or (run.run_id in supervision["runs"] and
                       (supervision["runs"][run.run_id].get("pending_wake") or not active)))]
    candidates.extend((item, True) for item in view["pending"] if not custody.review_owned_source(item.get("source")))
    reserved = list(supervision["blocked_holders"].values())
    authority = authority_fingerprint_from_task(task)
    for candidate, pending in candidates:
        if pending and candidate.get("invocation_id") in supervision["blocked_holders"]:
            continue
        identity = {key: _holder_value(candidate, key, pending=pending) for key in holders.IDENTITY_FIELDS}
        invocation_id = str(candidate.get("invocation_id") or "") if pending else ""
        run_id = "" if pending else candidate.run_id
        wait = (supervision["deferred_holders"].get(invocation_id, checkpoints.task_facts(supervision)) if pending
                else checkpoints.run_view(supervision, run_id))
        fields = holders.wait_fields(wait, replay_acknowledged=cause == CAUSE_WORKER_CRASH)
        fields["pending_wake"] = _successor_pending_wake(fields["pending_wake"])
        binding_valid = (all(identity[key] for key in ("selected_subagent_id", "config_fingerprint", "work_order_fingerprint"))
                         and identity["authority_fingerprint"] == authority)
        reserved.append({**identity, **fields, "run_id": run_id, "pending_invocation_id": invocation_id,
                         "actor_binding_source": ("task_snapshot" if _selected_session(task)
                             and identity["selected_subagent_id"] == _selected_session(task).get("selected_subagent_id")
                             and identity["config_fingerprint"] == _selected_session(task).get("config_fingerprint")
                             and work_order_fingerprint(task, expected_sha=identity["work_order_fingerprint"]) else "current_custody_holder"),
                         "settled_terminal": not pending and candidate.settled,
                         "status": "reserved" if binding_valid else "refused",
                         **({} if binding_valid else {"veto_reason": "holder_binding_incomplete_or_foreign"})})
    if not any(h.get("status") == "reserved" for h in reserved):
        return {}
    row = {"schema": 2, "task_id": task_id, "status": "reserved", "holders": reserved,
           "cause": cause, "old_attempt": int(old_attempt), "new_attempt": int(new_attempt),
           "worker_id": int(worker_id), "generation": _PROCESS_GENERATION, "supervisor_pid": os.getpid(),
           "exitcode": exitcode, "restart_transaction_id": str(restart_transaction_id or ""),
           "no_resume_veto_causes": list(NO_RESUME_CAUSES), "created_at": utc_now_iso(),
           **checkpoints.task_facts(supervision), **holders.displaced(supervision["previous"], int(old_attempt))}
    _write(drive_root, row)
    return holders.read_view(row)


def _recoverable_rows(drive_root: Any, look: records.RestartLook):
    root = pathlib.Path(drive_root) / "state" / "delegate_recovery"
    if not root.exists():
        return
    for path in root.glob("*.json"):
        row = _read(drive_root, path.stem)
        if row.get("status") not in {"reserved", "pre_adopted", "deferred"}:
            continue
        same_generation_crash = row.get("cause") == CAUSE_WORKER_CRASH and _made_here(row)
        planned_restart = False
        if row.get("cause") == CAUSE_PLANNED_SELF_RESTART:
            tx_id = str(row.get("restart_transaction_id") or "")
            try:
                tx = look.read(tx_id) if tx_id else {}
                planned_restart = _preparing_here(tx) or (not tx and row.get("supervisor_pid") == os.getpid())
                if not planned_restart:
                    source = restart_handoff_source(drive_root, tx, look=look, task_id=path.stem)
                    planned_restart = source.get("door") != "owner_restart" and path.stem in source.get("task_ids", ())
            except ValueError:
                pass  # malformed proof grants no return; other holders still have their own facts
        if (same_generation_crash or planned_restart) and row.get("task_id") == path.stem:
            yield path.stem, row


def recoverable_task_ids(drive_root: Any) -> set[str]:
    return {task_id for task_id, _ in _recoverable_rows(drive_root, records.RestartLook(drive_root))}


def recoverable_handles(drive_root: Any, *, look: records.RestartLook | None = None) -> set[tuple[str, str, str]]:
    """Orphan protection is exact custody, never every run sharing a reserved task id."""
    result = set()
    for task_id, row in _recoverable_rows(drive_root, look if look is not None else records.RestartLook(drive_root)):
        for holder in row.get("holders", []):
            if holder.get("status") not in {"reserved", "pre_adopted", "deferred"}:
                continue
            run, pending, error = _saved_handoff_holder(drive_root, holders.scoped(row, holder))
            if run is not None and not error:
                result.add((task_id, run.run_id, run.invocation_id))
            elif pending and not error:
                result.add((task_id, "", str(pending["invocation_id"])))
            elif error == "custody_unreadable":
                # Retain only the saved identity while the authority is unknown.
                result.add((task_id, str(holder.get("run_id") or ""), str(holder.get("pending_invocation_id") or "")))
    return result


def owner_has_reserved_custody(drive_root: Any, task_id: str) -> bool:
    """An addressed owner in handoff may still act; unlike a sweep inventory, unreadable is not empty."""
    row = _read(drive_root, task_id, strict=True)
    reserved = {"reserved", "pre_adopted", "deferred"}
    return row.get("status") in reserved or any(holder.get("status") in reserved for holder in row.get("holders", ()))


def continuation_handles(drive_root: Any, task_ids: set[str]) -> set[tuple[str, str, str]]:
    """An admitted native wait keeps its own custody, except holders the boot actually refused."""
    from ouroboros.delegate_custody_current import task_snapshot

    result = set()
    for task_id in task_ids:
        view = task_snapshot(drive_root, task_id)
        refused = [h for h in _read(drive_root, task_id).get("holders", ())
                   if h.get("status") == "refused" and h.get("veto_reason") == "startup_work_stopped"]
        run_ids, invocations = ({h.get(key) for h in refused if h.get(key)}
                                for key in ("run_id", "pending_invocation_id"))
        result.update((task_id, run.run_id, run.invocation_id) for run in view["runs"].values()
                      if not run.review_owned and run.run_id not in run_ids and run.invocation_id not in invocations)
        result.update((task_id, "", str(item["invocation_id"])) for item in view["pending"]
                      if not custody.review_owned_source(item.get("source")) and item["invocation_id"] not in invocations)
    return result


def has_planned_restart_handoffs(drive_root: Any) -> bool:
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    transaction = active_restart_transaction(drive_root)
    if transaction.get("status") == "prepared" and transaction.get("supervisor_pid") == os.getpid():
        for task_id in transaction.get("task_ids", []):
            row = load_task_result(drive_root, task_id, strict=True) or {}
            if (row.get("status") not in _TRULY_TERMINAL_STATUSES
                    and (row.get("owner_wait") or {}).get("state") == "waiting"):
                return True
    root = pathlib.Path(drive_root) / "state" / "delegate_recovery"
    if not root.exists():
        return False
    return any(
        (row := _read(drive_root, path.stem)).get("status") in {"reserved", "pre_adopted"}
        and row.get("cause") == CAUSE_PLANNED_SELF_RESTART
        for path in root.glob("*.json")
    )


def prepare_planned_restart_handoffs(
    drive_root: Any,
    running: Mapping[str, Any],
    *,
    restart_transaction_id: str = "",
    additional_task_ids: Optional[set[str]] = None,
    reserve_only: bool = False,
) -> set[str]:
    """Reserve only exact tasks with an unacknowledged wake or a deferred holder (``sleeping`` is the retired
    supervising tick's status, read tolerantly; a nanny asleep on its runs returns through its own sleep)."""
    from ouroboros.working_checkpoint import live_park

    transaction_id = str(restart_transaction_id or uuid.uuid4().hex)
    preserved: set[str] = set(additional_task_ids or ())
    for task_id, meta in dict(running or {}).items():
        task = meta.get("task") if isinstance(meta, dict) else None
        if not isinstance(task, dict):
            continue
        old_attempt = int(meta.get("attempt") or task.get("_attempt") or 1)
        checkpoint = _handoff_wait_source(drive_root, task, old_attempt)
        if not checkpoint or not (checkpoint.get("deferred_holders") or any(
                (state.get("status") in {"sleeping", "wake_pending"} or state.get("pending_wake")) for state in checkpoint.get("runs", {}).values())):
            continue
        if task_id not in preserved:
            try:
                if live_park(drive_root, task_id, old_attempt) == "owner_wait":
                    continue  # an unselected native wait owns the next step, not the delegate checkpoint
            except (OSError, ValueError, TypeError, RuntimeError):
                log.warning("Restart handoff of %s could not read its park", task_id, exc_info=True)
                continue
        row = prepare_handoff(
            drive_root,
            task,
            cause=CAUSE_PLANNED_SELF_RESTART,
            old_attempt=old_attempt,
            new_attempt=old_attempt + 1,
            worker_id=int(meta.get("worker_id") or 0),
            restart_transaction_id=transaction_id,
        )
        if not row or not any(h.get("status") == "reserved" for h in row["holders"]):
            continue
        preserved.add(str(task_id))
    if preserved and not reserve_only:  # normal boot doors publish all their names together in restart_returns
        transaction = {
            "schema": 1, "transaction_id": transaction_id, "status": "prepared",
            "generation": _PROCESS_GENERATION, "supervisor_pid": os.getpid(), "task_ids": sorted(preserved),
            "prepared_at": utc_now_iso(), "expected_exit_code": 42,
        }
        with records.transition:
            look = records.RestartLook(drive_root)
            look.decision()
            records.publish(drive_root, transaction, previous=look.previous_pointer())
        custody.emit(drive_root, "delegate_restart_transaction_prepared", {
            "restart_transaction_id": transaction_id, "supervisor_pid": os.getpid(),
            "task_ids": sorted(preserved), "expected_exit_code": 42,
        })
    return preserved


def pre_adopt_planned_handoffs(
    drive_root: Any, pending_tasks: list[Mapping[str, Any]],
) -> set[str]:
    """Read named proof before probing or writing any holder; a retry never starts or stops a run here."""
    from ouroboros.task_results import validate_task_id
    from ouroboros.work_stop import current_stop

    adopted, proofs, handoffs = set(), {}, {}
    tasks = {task["id"]: task for task in pending_tasks if task.get("id")}
    with records.transition:
        look = records.RestartLook(drive_root)
        try:
            restricted = _owner_restriction(look)
            selected = records.handoff_names(_handoff_basis(look)[0])
        except ValueError:
            return adopted  # startup classifies the damaged active receipt; don't settle holders here
    entries = selected.keys() | tasks.keys()
    if not look.active:  # legacy receipts lacked the active designator; retire unbound reservations best-effort
        try:
            entries.update(path.stem for path in _path(drive_root, "").parent.glob("*.json"))
        except OSError:
            pass
    for task_id in sorted(entries):
        try:
            row = _read(drive_root, validate_task_id(task_id), strict=task_id in selected)
        except (ValueError, TypeError) as exc:
            log.warning("Planned handoff for %s is malformed: %s", task_id, exc)
            continue
        named = str(row.get("restart_transaction_id") or "") in selected.get(task_id, ())
        if row.get("task_id") == task_id and row.get("cause") == CAUSE_PLANNED_SELF_RESTART and (
                row.get("status") in {"reserved", "pre_adopted"}
                or restricted and named and row.get("status") in {"adopted", "deferred"}):
            handoffs[task_id] = row
    if not restricted:
        # The look already pinned the receiving door. An old reservation's unrelated proof must not delay it.
        for tx_id in {str(row["restart_transaction_id"]) for row in handoffs.values() if row.get("restart_transaction_id")}:
            try:
                tx = look.read(tx_id)
                source = restart_handoff_source(drive_root, tx, look=look, require_legacy_successor=True)
            except ValueError:
                log.warning("Cannot pre-adopt work named by malformed restart receipt %s", tx_id)
                continue
            except OSError:
                if any(tx_id in selected.get(task_id, ()) for task_id in handoffs):
                    raise
                continue  # no proof: neither grant nor veto this old reservation
            proofs[tx_id] = tx, set(source.get("task_ids") or []) if source.get("door") != "owner_restart" else set()
    for task_id, row in handoffs.items():
        task = tasks.get(task_id)
        old_pid = int(row.get("supervisor_pid") or 0)
        transaction_id = str(row.get("restart_transaction_id") or "")
        transaction, names = proofs.get(transaction_id, ({}, ()))
        mismatch = ""
        if restricted or current_stop(task):
            mismatch = "startup_work_stopped"
        elif not transaction_id:
            mismatch = "restart_transaction_missing"
        elif transaction_id not in proofs:
            continue  # damaged named history does not cancel this holder or refuse its readable siblings
        elif transaction.get("transaction_id") != transaction_id or transaction.get("status") not in {_EXIT_ACK, _RETURN_BOUND}:
            mismatch = "restart_normal_exit_unproven"
        elif int(transaction.get("supervisor_pid") or 0) != old_pid:
            mismatch = "restart_transaction_pid_mismatch"
        elif int(transaction.get("exit_code") or 0) != 42:
            mismatch = "restart_transaction_exit_mismatch"
        elif task_id not in records.named_tasks(transaction):
            mismatch = "restart_transaction_task_mismatch"
        elif task_id not in names:
            mismatch = "restart_successor_generation_mismatch"
        elif task is None:
            mismatch = "startup_restored_task_missing"
        elif (old_pid != os.getpid()
              # The inherited handle observed this exact generation's exit; its number may be reused.
              and transaction.get("ack_source") != WINDOWS_PARENT_ACK
              and _pid_alive(old_pid)):
            mismatch = "previous_supervisor_generation_not_dead"
        elif int(row.get("new_attempt") or 0) != int(task.get("_attempt") or 1):
            mismatch = "startup_attempt_mismatch"
        own = holders.of_attempt(row, int(task.get("_attempt") or 1)) if task and not restricted else row
        try:
            if own is not row and own:  # it returned itself, held or not: a later Resume still needs what it adopted
                _write(drive_root, own)
            elif mismatch:
                veto_handoff(drive_root, task_id, mismatch, boot_record=row)
            elif _pre_adopt_holders(drive_root, task, row):
                adopted.add(task_id)
        except OSError:
            if task_id in names or transaction_id in selected.get(task_id, ()):
                raise
            log.warning("Old handoff for %s could not be settled", task_id, exc_info=True)
    return adopted


def _pre_adopt_holders(drive_root, task, row) -> bool:
    from ouroboros.owner_wait import governing_continuation

    saved, recovered_proof_owed = bool(governing_continuation(task)), False
    for holder in row["holders"]:
        if holder.get("status") == "refused":
            continue
        scoped = holders.scoped(row, holder)
        run, _, error = _saved_handoff_holder(drive_root, scoped)
        error = _successor_binding_mismatch(scoped, task) or error
        if not error and run is not None and not run.settled and not saved:
            error = "run_unobserved" if _run_probe_error(drive_root, run) else ""
        if error:
            deferred = error in {"custody_unreadable", "run_unobserved"}
            holder.update(status="deferred" if deferred else "refused", deferred_reason=error)
            recovered_proof_owed |= deferred and (error == "custody_unreadable"
                                                  or getattr(run, "resume_start_state", None) is not None)
            continue
        holder.update(status="pre_adopted", pre_adopted_at=utc_now_iso())
        if run is not None:
            holder["run_id"] = run.run_id
    statuses = {h["status"] for h in row["holders"]}
    # A deferred holder remains protected, but a recovered start's unproved first state blocks admission
    # unless a sibling proved its own. An ordinary failed probe is asked again at worker adoption instead.
    row["status"] = ("pre_adopted" if "pre_adopted" in statuses or "deferred" in statuses and not recovered_proof_owed
                     else "reserved" if "deferred" in statuses else "vetoed")
    _write(drive_root, row)
    for holder in (h for h in row["holders"] if h["status"] == "pre_adopted"):
        custody.emit(drive_root, "delegate_recovery_pre_adopted", {
            "task_id": task["id"], "run_id": holder.get("run_id", ""),
            "pending_invocation_id": holder.get("pending_invocation_id", ""),
            "cause": CAUSE_PLANNED_SELF_RESTART, "phase": "before_startup_orphan_sweep"})
    return row["status"] != "vetoed"


def planned_handoff_matches(row: Mapping[str, Any], task: Mapping[str, Any]) -> bool:
    """Exact successor custody; transaction and physical adoption still gate dispatch."""
    return bool(task.get("id") and row.get("task_id") == task["id"]
                and row.get("cause") == CAUSE_PLANNED_SELF_RESTART
                and row.get("status") in {"reserved", "pre_adopted"}
                and int(row.get("new_attempt") or 0) == int(task.get("_attempt") or 1)
                and not _successor_binding_mismatch(row, task))


def planned_handoff_name(drive_root: Any, task: Mapping[str, Any], *, pre_adopted: bool,
                         look: records.RestartLook | None = None) -> str:
    """Disclose the exact locator for admission or re-selection; only admission requires pre-adoption."""
    try:
        task_id = str(task.get("id") or "")
        row = _read(drive_root, task_id)
        if not planned_handoff_matches(row, task) or pre_adopted and row.get("status") != "pre_adopted":
            return ""
        look = look if look is not None else records.RestartLook(drive_root)
        if owner_restart_in_progress(drive_root) or _owner_restriction(look):
            return ""
        transaction_id = str(row.get("restart_transaction_id") or "")
        transaction = look.read(transaction_id) if transaction_id else {}
        source = restart_handoff_source(drive_root, transaction, look=look, naming=not pre_adopted, task_id=task_id)
        if (transaction.get("transaction_id") == transaction_id
                and int(transaction.get("supervisor_pid") or 0) == int(row.get("supervisor_pid") or 0)
                and int(transaction.get("exit_code") or 0) == 42 and source.get("door") != "owner_restart"
                and task_id in source.get("task_ids", ())):
            return records.pending_name(transaction_id, task_id)
    except (OSError, ValueError, TypeError, RuntimeError):
        pass
    return ""


def planned_handoff_resume_allowed(drive_root: Any, task: Mapping[str, Any]) -> bool:
    return bool(planned_handoff_name(drive_root, task, pre_adopted=True))


def veto_handoff(drive_root: Any, task_id: str, reason: str, *, handle: str = "", boot_record=None) -> dict[str, Any]:
    """Refuse the named holders. At boot use the record already read and leave physical custody to its usual sweep."""
    row = _read(drive_root, task_id) if boot_record is None else boot_record
    if not row:
        return {}
    for holder in row["holders"]:
        if handle and handle not in {holder.get("run_id"), holder.get("pending_invocation_id")}:
            continue
        holder.update(status="refused", veto_reason=str(reason or "recovery_mismatch"))
        if boot_record is not None:
            continue  # no external effect to repeat even if the veto's write outcome is unknown
        # A refusal never replays pending work or cancels a different holder.
        run, _, error = _saved_handoff_holder(drive_root, holders.scoped(row, holder))
        try:
            custody.reconcile_task_runs(drive_root, task_id,
                                        run_ids={run.run_id} if not error and run is not None else set())
        except Exception:
            log.debug("Refused holder cleanup deferred", exc_info=True)
    if all(h.get("status") == "refused" for h in row["holders"]):
        row.update(status="vetoed", veto_reason=str(reason))
    _write(drive_root, row)
    return row


def _adoption_problem(drive: Any, row: dict, task: Mapping[str, Any], *, returning: bool = False) -> str:
    from ouroboros.work_stop import current_stop
    from ouroboros.cancel_intents import cancel_pending

    look = records.RestartLook(drive)
    if current_stop(task) or cancel_pending(drive, str(task.get("id") or "")) or _owner_restriction(look):
        return "work_stopped"
    if row.get("cause") not in _ALLOWED_CAUSES or int(row.get("new_attempt") or 0) != int(task.get("_attempt") or 1):
        return "successor_binding_mismatch"
    if returning and any(holder.get("status") == "adopted" for holder in row["holders"]):
        return ""  # the attempt returns to what it adopted under that proof, in any server; other holders owe their own
    if row.get("cause") == CAUSE_WORKER_CRASH:
        return "" if _made_here(row) and not records.receiver_revoked() else "successor_generation_mismatch"
    tx_id = str(row.get("restart_transaction_id") or "")
    if not tx_id:
        return "restart_transaction_missing"
    tx = look.read(tx_id)
    if _preparing_here(tx) and not owner_restart_in_progress(drive):
        return ""  # this server's own door was refused and gave the attempt back: there is no exit to prove
    source = restart_handoff_source(drive, tx, look=look)
    if tx.get("transaction_id") != tx_id or not source or source.get("door") == "owner_restart":
        return "restart_normal_exit_unproven"
    if int(tx.get("supervisor_pid") or 0) != int(row.get("supervisor_pid") or 0):
        return "restart_transaction_pid_mismatch"
    if int(tx.get("exit_code") or 0) != 42:
        return "restart_transaction_exit_mismatch"
    if task.get("id") not in source.get("task_ids", ()):
        return "restart_transaction_task_mismatch"
    return ""


def _adopt_holder(ctx: Any, task: Mapping[str, Any], row: dict, holder: dict, identity: dict, *, saved: bool) -> dict:
    drive = custody.custody_root(ctx)
    scoped = holders.scoped(row, holder)
    error = _successor_binding_mismatch(scoped, task)
    run, pending, custody_error = _saved_handoff_holder(drive, scoped)
    error = error or custody_error
    if error:
        return {**identity, "status": "deferred" if error == "custody_unreadable" else "refused", "reason": error}
    from ouroboros.delegate_accepted import APART, saved_start
    from ouroboros.helper_receipt import recorded_start_metadata

    pending_metadata = recorded_start_metadata(pending)  # a recorded request, not an acceptance observation
    identity.update(pending_metadata)
    said: dict = {}  # what the start's own answer said beside the binding adopted here: its replay's, else as saved
    replayed = bool(pending) and not saved
    if (replayed or saved and holder.get("status") != "adopted") and (problem := _adoption_problem(drive, row, task)):
        return {**identity, "status": "refused", "reason": problem}  # a returning sibling proves no first adoption
    if replayed:  # no task row is substituted for this invocation's immutable saved binding
        from ouroboros.tools.delegate import exact_start
        from ouroboros.delegate_shared import delegate_payload

        pending_id = str(pending["invocation_id"])
        holder.update(status="adopted", adopted_at=utc_now_iso())
        _write(drive, row)  # Persist consumption before the replay's paid boundary.
        retry = {"retry_of": pending_id}
        if pending.get("work_order_source_request"):
            retry["work_order_source_request"] = pending["work_order_source_request"]
        from ouroboros.delegate_pending import request_body
        from ouroboros.evidence_packs import EvidenceUnavailable
        try:
            prompt = (request_body(drive, pending, raise_unavailable=True) or {}).get("prompt")
        except EvidenceUnavailable:  # where the body lies cannot be learned now: the next pass reads it again
            return {**identity, "status": "deferred", "reason": "evidence_unavailable"}
        if not isinstance(prompt, str) or not prompt:
            return {**identity, "status": "refused", "reason": "pending_request_prompt_missing"}
        parsed = delegate_payload(exact_start(ctx, prompt, retry))
        run, pending, error = _saved_handoff_holder(drive, scoped)
        if error or run is None:
            fate = custody.invocation_record(drive, pending_id) or {}
            return {**({"invocation_id": pending_id} if fate.get("state") == "failed_definite" else identity),
                    "status": "refused" if fate.get("state") == "failed_definite" else "deferred",
                    "reason": "pending_recovery_definitely_refused" if fate.get("state") == "failed_definite" else "pending_recovery_deferred",
                    "detail": parsed}
        # Kept for the first receipt: its engine read, and the command it named that this run is not shown to be.
        if run.run_id in (parsed.get("run_id"), (parsed.get("bound_elsewhere") or {}).get("run_id")):
            said = {key: parsed[key] for key in ("lookup", *APART) if isinstance(parsed.get(key), dict)}
    known = saved_start(drive, run.invocation_id, run.run_id) if run is not None else {}
    identity.update(recorded_start_metadata(known))  # still available if the adoption probe defers the holder
    apart = {key: known.pop(key) for key in APART if key in known}
    said = said if replayed else apart
    seen: dict = {}  # an end the probe's exact read below saw, for the first receipt (``_run_probe_error``)
    if run is not None and not run.settled and not saved and _run_probe_error(drive, run, seen):
        return {**identity, "run_id": run.run_id, "status": "deferred", "reason": "run_unobserved", **said}
    run_id = run.run_id if run is not None else ""
    # A bound run answers from its own record; an unbound start has only its reserved copy.
    wake = (_restore_wait_checkpoint(drive, {**scoped, "run_id": run_id}) if run_id
            else (holder.get("pending_wake") or {}).get("payload") or {})
    holder.update(status="adopted", run_id=run_id, adopted_at=utc_now_iso())
    identity["run_id"] = run_id
    _write(drive, row)
    custody.emit(drive, "delegate_run_adopted" if run_id else "delegate_recovery_adopted", {
        "task_id": str(task["id"]), "run_id": run_id,
        "pending_invocation_id": holder.get("pending_invocation_id", ""),
        "cause": row.get("cause"), "new_attempt": row.get("new_attempt"),
        **{key: holder.get(key, "") for key in holders.IDENTITY_FIELDS}})
    return {"status": "adopted", "run_id": run_id, "cause": row.get("cause"),
            **({"liveness": "unobserved"} if saved else {}),
            **({"settled": run.settled, "terminal_state": run.terminal_state,  # the adopted run's own recorded end
                **known, **seen} if run is not None else
               {"pending_invocation_id": pending["invocation_id"], "retry_of": pending["invocation_id"],
                **pending_metadata}),
            **said, **({"wake": wake} if wake else {})}


def adopt_handoff(ctx: Any, task: Mapping[str, Any]) -> dict[str, Any]:
    """Consume every holder's receipt independently, before any configured-session return."""
    from ouroboros.owner_wait import governing_continuation

    drive, task_id, saved = custody.custody_root(ctx), str(task.get("id") or ""), bool(governing_continuation(task))
    try:
        record = _read(drive, task_id, strict=True)
    except (OSError, ValueError):
        return {"status": "recovery_required", "reason": "handoff_unreadable"}
    row = holders.of_attempt(record, int(task.get("_attempt") or 1))
    if record and not row:  # this attempt returned itself and had adopted nothing: only its successor's reservation ends
        veto_handoff(drive, task_id, "attempt_returned_itself", boot_record=record)
    if not row or row.get("status") not in {"reserved", "pre_adopted", "adopted", "deferred"}:
        return {"status": "none"}
    try:
        problem = _adoption_problem(drive, row, task, returning=saved)
    except (OSError, ValueError):
        return {"status": "recovery_required", "reason": "restart_receipt_unreadable"}
    if problem:
        veto_handoff(drive, task_id, problem)
        return {"status": "recovery_required", "reason": problem}
    receipts = []
    for holder in row["holders"]:
        identity = {key: holder.get(key, "") for key in ("run_id", "pending_invocation_id")}
        if holder.get("status") == "refused":
            receipts.append({**identity, "status": "refused",
                             "reason": holder.get("veto_reason", "holder_refused")})
            continue
        returning = saved and holder.get("status") == "adopted"  # this attempt's own: a failed read does not undo that
        try:
            receipt = _adopt_holder(ctx, task, row, holder, identity, saved=saved)
        except Exception:
            receipt = {**identity, "status": "deferred", "reason": "adoption_record_unwritable"}
        if len(row["holders"]) == 1 and receipt.get("reason") == "custody_unreadable":
            return {"status": "recovery_required", "reason": "custody_unreadable"}
        holder["status"] = "adopted" if returning and receipt["status"] == "deferred" else receipt["status"]
        if receipt.get("reason"):
            holder["deferred_reason"] = receipt["reason"]
        receipts.append(receipt)
    row["status"] = ("adopted" if all(h["status"] == "adopted" for h in row["holders"]) else
                     "vetoed" if all(h["status"] == "refused" for h in row["holders"]) else "deferred")
    try:
        _write(drive, row)
    except Exception:
        return {"status": "recovery_required", "reason": "adoption_record_unwritable", "holders": receipts}
    if len(receipts) == 1:
        receipt = receipts[0]
        if receipt["status"] == "adopted":
            return {**receipt, "status": "settled_recovered" if receipt.get("settled") and not saved else "adopted"}
        return {**receipt, "status": "recovery_required"}
    return {"status": "adopted" if any(r["status"] == "adopted" for r in receipts) else "recovery_required",
            "holders": receipts, "cause": row.get("cause"), "liveness": "unobserved" if saved else "per_holder"}


__all__ = [
    "CAUSE_PLANNED_SELF_RESTART",
    "CAUSE_WORKER_CRASH",
    "NO_RESUME_CAUSES",
    "PLANNED_RESTART_PARENT_ENV",
    "PLANNED_RESTART_TRANSACTION_ENV",
    "arm_active_planned_restart_transaction",
    "acknowledge_observed_restart_exit",
    "adopt_handoff",
    "authority_fingerprint_from_context",
    "authority_fingerprint_from_task",
    "bind_restart_successor",
    "has_planned_restart_handoffs",
    "observe_restart_parent",
    "planned_handoff_resume_allowed",
    "prepare_handoff",
    "prepare_planned_restart_handoffs",
    "prepare_worker_crash_handoff",
    "pre_adopt_planned_handoffs",
    "reconcile_unrecoverable_task",
    "recoverable_task_ids",
    "recoverable_handles",
    "restart_queue_source",
    "continuation_handles",
    "unsettled_start_ids",
    "veto_handoff",
    "veto_worker_retry_handoff",
]

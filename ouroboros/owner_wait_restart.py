"""Exact restart selection for a saved native wait, independent of its physical delegates."""
from __future__ import annotations

from ouroboros import delegate_restart_records as records


def native_wait_source(look: records.RestartLook, wait: dict, task_id: str, *, naming=False, reselect=False) -> dict:
    """Current restart choice, or evidence copied into a held native wait before the receipt retires.

    A wait an update stopped is also this very process's while it still serves and no exit answered the receipt: the
    update was given up, or its merge is being resolved. An owner Restart outranks that, and a later boot gains nothing
    by it."""
    from ouroboros.delegate_recovery import (
        _owner_restriction, _preparing_here, _receiver, received_restart_door, restart_handoff_source,
    )

    if not (naming or look.boot or records.receiver_revoked()):
        basis = ((wait.get("refusal") or {}).get("restart_choice") if reselect else
                 wait.get("resume_only_from") if wait.get("resume_receiver") == list(_receiver()) else None)
        # Read the current decision strictly, including Restore's barrier. A plain boot or a
        # prepared Apply can have no incoming receipt; that does not erase the earlier proof.
        if (isinstance(basis, dict) and basis.get("task_id") == task_id and same_native_wait(basis, wait)
                and not records.matches(basis.get("receipt") or {}, received_restart_door(look))):
            return {"door": "owner_restart", "task_ids": [task_id]}
    origin_id = str(wait.get("restart_transaction_id") or "")
    origin = look.read(origin_id) if origin_id else {}
    if not origin_id or origin.get("transaction_id") != origin_id:
        return {}
    if (not (naming or records.receiver_revoked()) and records.UPDATE_CONFIRMED in origin and _preparing_here(origin)
            and look.decision().get("door") != "owner_restart" and not _owner_restriction(look)):
        return {**origin, "task_ids": [task_id]}
    return restart_handoff_source(look.root, origin, look=look, naming=naming, task_id=task_id)


def retained_native_wait_choice(task: dict, look: records.RestartLook | None) -> dict:
    """A read gap can keep an already-proved choice, but cannot mint another."""
    wait = task.get("_owner_wait_resume")
    if not isinstance(wait, dict):
        return {}
    prior = wait.get("refusal")
    if isinstance(prior, dict) and prior.get("restart_choice"):
        return prior["restart_choice"]
    task_id = str(task.get("id") or "")
    # A previous explicit Resume put its proof here when it cleared the refusal.
    # The new refusal may keep that proof, not the previous receiver's selection.
    basis = wait.get("resume_only_from")
    if (isinstance(basis, dict) and task_id and basis.get("task_id") == task_id
            and same_native_wait(basis, wait) and wait.get("task_attempt") == task.get("_attempt", 1)):
        return basis
    try:
        if look is not None and (source := native_wait_source(look, wait, task_id)):
            return {"task_id": task_id, "receipt": records.identity(source), **{key: wait[key] for key in (
                "wait_id", "source_ref", "task_attempt")}}
    except (OSError, ValueError, KeyError):
        pass  # no confirmation of the exact earlier selection; keep only the refusal
    return {}


def same_native_wait(saved: dict, current: dict) -> bool:
    """Carry a choice or restriction only across the same native checkpoint."""
    return bool(saved.get("wait_id") and all(saved.get(key) == current.get(key)
                for key in ("wait_id", "source_ref", "task_attempt")))

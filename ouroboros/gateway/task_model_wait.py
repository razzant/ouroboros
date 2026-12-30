"""Owner decisions for an existing live model wait, over the ordinary mailbox."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import pathlib
from contextlib import nullcontext
from typing import Any
from uuid import uuid4

from starlette.responses import JSONResponse

from ouroboros.deployment_policy import served_wait
from ouroboros.gateway._helpers import json_error
from ouroboros.model_wait import mutate_wait
from ouroboros.task_results import validate_task_id
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

_UNWRITTEN_SETTINGS = "_settings_unwritten_request_id"
_SETTINGS_WRITERS = "_settings_writers"
_MAIN_SAVE_PENDING = "_main_settings_save_request_id"
_MAIN_SAVE_BINDING = "_main_settings_save_binding"
_MAIN_ROLES = ("main", "reviewer:main")


def _announce_retired_claim(root, task, task_id, row):
    """Publish the committed row on the existing UI stream, without giving it a worker clock."""
    from supervisor import queue
    from supervisor.log_addressing import address_task_event
    from supervisor.message_bus import try_get_bridge

    if (bridge := try_get_bridge()) is None:
        return
    try:
        event = {**served_wait(row), "type": "task_model_wait", "ts": utc_now_iso(), "task_id": task_id,
                 "chat_id": task.get("chat_id"), "is_progress": False}
        address_task_event(queue.RUNNING, root, event)
        if event.get("chat_id") is not None:
            bridge.push_log(event)
    except Exception:
        log.debug("Could not publish a retired model-wait claim for %s", task_id, exc_info=True)


def history_wait_row(entry: dict) -> dict | None:
    """A model-wait event is a typed card reference, never prose or completion."""
    if entry.get("type") != "task_model_wait" or not entry.get("wait_id") or not entry.get("task_id"):
        return None
    row = {key: value for key, value in entry.items()
           if key not in {"type", "ts", "task_id", "quota_clock", "is_progress"} and not key.startswith("_")}
    return {"text": "", "role": "system", "ts": str(entry.get("ts") or ""), "is_progress": False,
            "system_type": "task_model_wait", "task_id": str(entry["task_id"]),
            "model_waits": {str(entry["wait_id"]): row}}


def history_wait_overlay(messages: list[dict], owner_limit: int) -> tuple[list[dict], list[dict], bool]:
    """Fold revisions before history chooses and projects the final wait map."""
    other, by_owner = [], {}
    for message in messages:
        if message.get("system_type") != "task_model_wait":
            other.append(message)
            continue
        task_id = message["task_id"]
        current = by_owner.setdefault(task_id, {**message, "model_waits": {}})
        current["ts"] = max(current["ts"], message["ts"])
        for wait_id, row in message["model_waits"].items():
            previous = current["model_waits"].get(wait_id) or {}
            if int(row.get("revision") or 0) > int(previous.get("revision") or 0):
                current["model_waits"][wait_id] = row
    ordered = sorted(by_owner.values(), key=lambda row: row["ts"])
    return other, ordered[-owner_limit:] if owner_limit > 0 else [], len(ordered) > owner_limit


class WaitDecisionRefused(ValueError):
    def __init__(self, reason: str, row: dict | None = None, status: int = 409, text: str = ""):
        super().__init__(reason)
        self.reason = reason
        self.row = row or {}
        self.status = status
        self.text = text or reason  # the sentence a card shows; ``reason`` stays the typed code


def _action(body: dict) -> tuple[str, str, dict]:
    """Validate this decision family before any settings or mailbox side effect."""
    request_id, decision_id = body.get("request_id"), body.get("decision_id")
    if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 128:
        raise WaitDecisionRefused("request_id_required", status=400)
    if not isinstance(decision_id, str):
        raise WaitDecisionRefused("malformed_decision_id", status=400)
    parts = decision_id.split(":", 2)
    if len(parts) != 3 or parts[0] != "model_wait" or not parts[2]:
        raise WaitDecisionRefused("malformed_decision_id", status=400)
    try:
        task_id, wait_id = validate_task_id(parts[1]), validate_task_id(parts[2])
    except ValueError:
        raise WaitDecisionRefused("malformed_decision_id", status=400) from None
    revision = body.get("revision")
    if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
        raise WaitDecisionRefused("revision_required", status=400)
    action = body.get("action")
    common = {"request_id", "decision_id", "revision", "action"}
    action_fields = {"auto_continue": {"auto_continue"},
                     "switch": {"model", "credential_profile_id", "use_local", "persist_role"}, "retry": set()}
    if not isinstance(action, str) or action not in action_fields or set(body) - common - action_fields[action]:
        raise WaitDecisionRefused("invalid_model_wait_action", status=400)
    value = {key: body[key] for key in common if key != "decision_id"}
    if action == "auto_continue":
        if not isinstance(body.get("auto_continue"), bool):
            raise WaitDecisionRefused("auto_continue_must_be_boolean", status=400)
        value["auto_continue"] = body["auto_continue"]
    elif action == "switch":
        if (not isinstance(body.get("model"), str) or not body["model"].strip()
                or not isinstance(body.get("credential_profile_id"), str)
                or not isinstance(body.get("use_local"), bool)
                or not isinstance(body.get("persist_role", False), bool)):
            raise WaitDecisionRefused("invalid_model_selection", status=400)
        value.update(model=body["model"].strip(), credential_profile_id=body["credential_profile_id"].strip(),
                     use_local=body["use_local"], persist_role=body.get("persist_role", False))
    return task_id, wait_id, value


def _saved_on_row(row: dict, request_id: str, *, infer_unclaimed: bool = True) -> bool | None:
    """Settings evidence a client can recover without owning the write."""
    if row.get("saved_request_id") == request_id:
        return True
    if row.get(_UNWRITTEN_SETTINGS) == request_id:
        return None  # an admitted writer may still save, even after a direct reviewer applied the press
    # While open, a separately published claim survives a save rollback. Main writes
    # claim and receipt together, so an open Main row can have lost both.
    pending = row.get("pending_action")
    if (infer_unclaimed and row.get("state") == "waiting" and row.get("role") and row["role"] not in _MAIN_ROLES
            and (pending is None or (isinstance(pending, dict) and pending.get("request_id")
                                     and pending["request_id"] != request_id))):
        return False
    return None


def _read_save_evidence(root, task_id, wait_id, request_id) -> bool | None:
    """Read the exact wait's surviving evidence even if no live controller admits a press."""
    from ouroboros.task_store import handoff_row

    try:
        row = handoff_row(root, task_id, wait_id)
    except Exception:
        log.debug("Could not read model-wait Settings evidence for %s", task_id, exc_info=True)
        return None
    return _saved_on_row(row, request_id) if isinstance(row, dict) and row.get("wait_id") == wait_id else None


def _join_settings_writer(previous, claimed, action):
    """Count writers under the claim's row transaction, before any can wait on Settings."""
    if claimed is not None:
        key = uuid4().hex  # this issuance, even if a client reuses its request ID on a later revision
        return {**claimed, _SETTINGS_WRITERS: [key, 1]}, key
    writers = previous.get(_SETTINGS_WRITERS)
    if writers and previous.get("pending_action") == action and previous.get("saved_request_id") != action["request_id"]:
        key, active = writers
        return {**previous, _SETTINGS_WRITERS: [key, active + 1]}, key
    return None, None  # old claims without a count cannot prove they have no other writers


def _finish_settings_writer(mutate, key, request_id, same_owner, *, lock_refused):
    """Retire this POST's registration and observe the remaining writers in the same row commit."""
    def leave(previous):
        writers = (previous or {}).get(_SETTINGS_WRITERS)
        if writers and writers[0] == key and writers[1] > 0:
            return {**previous, _SETTINGS_WRITERS: [key, writers[1] - 1]}

    try:
        row = mutate(leave)
    except Exception:
        log.debug("Could not settle the model-wait Settings writer", exc_info=True)
        return None
    if row.get("saved_request_id") == request_id:
        return True
    if (row.get(_SETTINGS_WRITERS) == [key, 0] and row.get(_UNWRITTEN_SETTINGS) == request_id
            and not (lock_refused and row.get("state") == "waiting")):
        # A refusal before entering Settings alone leaves a live claim available for replay.
        return False
    return _saved_on_row(row, request_id, infer_unclaimed=same_owner(row))


def _live_task(task_id: str) -> dict:
    from supervisor import queue
    from supervisor.workers import direct_chat_turn
    from ouroboros.cancel_intents import cancel_pending

    with queue._queue_lock:
        meta = queue.RUNNING.get(task_id)
        task = dict(meta.get("task") or {}) if isinstance(meta, dict) else direct_chat_turn(task_id)
        if not task:
            raise WaitDecisionRefused("task_not_live")
        if isinstance(meta, dict):
            task["_attempt"] = int(meta.get("attempt") or task.get("_attempt") or 1)
        if cancel_pending(queue.DRIVE_ROOT, task_id):
            raise WaitDecisionRefused("cancel_pending")
        return task


def _stop_clear(root, task_id, operation_wait):
    """Wrap up keeps a reviewer's confirmed save, but not an ordinary wait's (owner choice, 2026-10-14)."""
    from ouroboros.cancel_intents import cancel_pending, resolve_owner_stop_intent
    from ouroboros.review_operation import operation_stop_state

    try:
        stopped = operation_stop_state(pathlib.Path(root), task_id)
        return not stopped and (operation_wait or not (cancel_pending(root, task_id, strict=True)
                                                       or resolve_owner_stop_intent(root, task_id)[1]))
    except Exception:
        return False  # Immediate stop, Panic or unreadable control open no new save.


def review_wait_view(root, task_id, wait_id):
    """An addressed, passive read for a mounted Main editor whose author may no longer run."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.installation_stop import installation_panic
    from ouroboros.projects_registry import RoomResolver, project_of_room
    from ouroboros.review_operation import review_operation_controller
    from ouroboros.server_control import panic_termination_requested
    from ouroboros.task_results import load_task_result

    try:
        if panic_termination_requested() or installation_panic(root, strict_receipt=True):
            return None
        owner = review_operation_controller(root, task_id, wait_id)
        if owner is None:
            return None

        # The proof is for controls on a live review, not for inclusion in Main's attention list.
        def waiting(row):
            return (row.get("wait_id") == wait_id and row.get("state") == "waiting"
                    and type(row.get("task_attempt")) is int and row["task_attempt"] == owner.attempt
                    and type(row.get("revision")) is int and row["revision"] > 0
                    and type(row.get("requires_owner_action")) is bool)

        with owner.lock:
            result = load_task_result(root, task_id, strict=True) or {}
            row = (result.get("model_waits") or {}).get(wait_id) or {}
            operation = row.get("review_operation") or {}
            if (not waiting(row)
                    or row.get("model_wait_owner_id") != owner.owner_id or operation.get("owner_id") != owner.owner_id
                    or not operation.get("slot_id") or not operation.get("retry_key")):
                return None
            # A local controller can be proven without a pointer; its own waiting row must agree with storage.
            if (local := getattr(owner, "waits", None)) is not None:
                held = local.get(wait_id) or {}
                if (pathlib.Path(owner.canonical_root).resolve() != pathlib.Path(root).resolve()
                        or not waiting(held) or any(held.get(key) != row.get(key) for key in (
                            "model_wait_owner_id", "review_operation", "revision", "requires_owner_action"))):
                    return None
            room = RoomResolver(root, strict=True)(task_id)
            project = project_of_room(root, room) if room else None
            if (room and not project) or (not room and (
                    type(owner.task.get("chat_id")) is not int or owner.task["chat_id"] != WEB_UI_CHAT_ID)):
                return None
            if owner.closed or not _stop_clear(root, task_id, True):
                return None
            return {"task_id": task_id, "chat_id": room or WEB_UI_CHAT_ID,
                    "project_id": project["id"] if project else "", "wait": served_wait(row)}
    except Exception:
        log.debug("Review wait view unavailable for %s", task_id, exc_info=True)
        return None  # a read error proves no control, not that the operation ended


def _mailbox_drive(owner, task, task_id):
    from supervisor.queue import _task_drive_for_task

    return owner.drive_root if owner is not None else _task_drive_for_task(task, task_id)


def _retire_wait_claim(root, task, task_id, wait_id, request_id, owner, mutate, matches, *,
                       recipient_revoked=False, operation_ended=False):
    """Withdraw only the matching, unapplied claim; a revised recipient and an unsent press differ in authority."""
    from ouroboros.owner_mailbox import with_model_wait_letter_absence

    retired = False
    direct_delivery = getattr(owner, "consumes_pending_action", False)

    def retire(previous):
        nonlocal retired
        if not matches(previous) or previous.get("applied_request_id") == request_id:
            return None
        if not recipient_revoked:
            if request_id in (previous.get("saved_request_id"), previous.get("_mail_write_unconfirmed")):
                return None
            if previous["pending_action"].get("persist_role") and previous.get(_UNWRITTEN_SETTINGS) != request_id:
                return None  # this retry's refusal proves nothing about an earlier file replace
        retired = True
        previous.pop("pending_action", None)
        previous.pop("_mail_write_unconfirmed", None)
        previous.pop(_UNWRITTEN_SETTINGS, None)
        previous.pop(_SETTINGS_WRITERS, None)
        previous["revision"] += 1  # fence the old press and supersede every tab's accepted snapshot
        if operation_ended:
            previous.update(state="resolved", resolution="task_ended", requires_owner_action=False)
        return previous

    if recipient_revoked or direct_delivery:
        with owner.lock if owner is not None else nullcontext():
            current = mutate(wait_id, retire)
    else:
        # An exact repeat could have sent the letter already. Prove neither the letter nor its ACK exists
        # through the row write; use the same owner → mail → row lock order as the live controller.
        with owner.lock if owner is not None else nullcontext():
            current = with_model_wait_letter_absence(pathlib.Path(_mailbox_drive(owner, task, task_id)), task_id,
                f"model_wait:{wait_id}:{request_id}", lambda absent: mutate(wait_id, retire if absent else lambda _: None))
    if retired:
        _announce_retired_claim(root, task, task_id, current)
    return current, retired


def _commit_wait_role(mutate, needs_save, commit, boundary, saved_fields, *, can_commit):
    """Keep the row gate on the file replace; its rollback must not reopen the write.

    The Settings lock serializes writers. A separate row commit consumes the pre-write marker
    before any bytes can land. On failure only this writer's boundary can restore that marker
    or recover its exact save receipt. The marker authorizes a write; it is not a refusal.
    """
    request_id = saved_fields["saved_request_id"]

    def publish(previous):
        if needs_save(previous):
            commit()
            previous.pop(_SETTINGS_WRITERS, None)
            return {**previous, **saved_fields}
        return None

    def arm(previous):
        if not needs_save(previous):
            return None
        if previous.get(_UNWRITTEN_SETTINGS) != request_id:
            raise _unconfirmed_settings_save(previous)
        previous.pop(_UNWRITTEN_SETTINGS)
        return previous

    def remember(previous):
        if needs_save(previous):
            if boundary.committed:
                previous.pop(_SETTINGS_WRITERS, None)
                return {**previous, **saved_fields}
            return {**previous, _UNWRITTEN_SETTINGS: request_id}

    armed = mutate(arm)
    if not needs_save(armed):
        return armed
    try:
        return mutate(publish if can_commit() else remember)
    except Exception:
        try:
            mutate(remember)
        except Exception:
            log.debug("Could not record the model-wait Settings outcome", exc_info=True)
        raise  # keep the original failure; this call did not attempt a letter


def _unconfirmed_settings_save(row):
    next_step = ("stop the task from its card to abandon this request." if row.get("pending_action") else
                 "uncheck ‘Also save this role in Settings’ to switch only this task.")
    return WaitDecisionRefused("model_wait_settings_unconfirmed", row, 503,
                               "The earlier save could not be confirmed. Check Models in Settings, or " + next_step)


def _new_wait_claim(previous, action, same_owner, receipt):
    """Build the accepted row, or leave an exact replay untouched."""
    if not previous:
        raise WaitDecisionRefused("model_wait_not_found", status=404)
    if not same_owner(previous):
        raise WaitDecisionRefused("stale_model_wait", previous)
    if receipt(previous):
        return None
    if previous.get("state") != "waiting":
        raise WaitDecisionRefused("stale_model_wait", previous)
    pending = previous.get("pending_action")
    if pending:
        if pending != action:
            reason = "request_id_conflict" if pending.get("request_id") == action["request_id"] else "model_wait_action_pending"
            raise WaitDecisionRefused(reason, previous)
        return None
    if previous.get("revision") != action["revision"]:
        raise WaitDecisionRefused("stale_model_wait", previous)
    from ouroboros.deployment_policy import managed_model_roles
    from ouroboros.gateway.owner_settings import MANAGED_BY_DEPLOYMENT

    role = previous.get("role")
    if action["action"] == "switch" and role in managed_model_roles():
        raise WaitDecisionRefused(MANAGED_BY_DEPLOYMENT, previous, 403,  # Retry and auto-continue stay
                                  "Your organization sets this model; its administrator changes it. Retry or keep waiting.")
    next_row = {**previous, "pending_action": action}
    if action.get("persist_role") and role not in _MAIN_ROLES:
        from ouroboros.gateway.owner_authorship import in_force
        from ouroboros.gateway.owner_settings import _owner_read_settings_raw, _settings_document_present
        from ouroboros.model_slots import apply_model_role_override

        # Judge on the settings in force as the save below reads them: the document as saved.
        _owner_read_settings_raw(raw_out=(raw := {}))
        present = _settings_document_present()
        try:
            apply_model_role_override(in_force(raw if present else None, present=present),
                role=previous["role"], model=action["model"],
                credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
        except ValueError as error:  # its words on the card: why this role cannot keep the choice
            raise WaitDecisionRefused("invalid_role_update", previous, 400, str(error)) from error
        next_row[_UNWRITTEN_SETTINGS] = action["request_id"]
    return next_row


def _save_main_before_claim(mutate, row, claim, action, require_live, request, boundary, prove_unwritten):
    """Only expose a Main claim after the file replace; its private write marker survives row rollback."""
    from ouroboros.gateway.owner_settings import _owner_update_settings, record_settings_change, settings_document_mutation
    from ouroboros.model_slots import apply_model_role_override, model_role_setting_keys

    role, request_id = row["role"], action["request_id"]

    def current_claim(previous):
        if not previous or previous.get("role") != role:
            raise WaitDecisionRefused("stale_model_wait", previous)
        return claim(previous)

    def change(settings):
        nonlocal row
        row = mutate(lambda _: None)
        if current_claim(row) is None:
            return None  # the earlier claim already has a receipt; do not rejudge its Settings
        if row.get(_MAIN_SAVE_PENDING):
            raise _unconfirmed_settings_save(row)
        prove_unwritten()  # under the file lock, on a still-fresh wait with no earlier replacement in doubt
        try:
            return apply_model_role_override(settings, role=role, model=action["model"],
                credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
        except ValueError as error:
            raise WaitDecisionRefused("invalid_role_update", row, 400, str(error)) from error

    def commit_wait(commit):
        nonlocal row
        from ouroboros.model_slots import saved_model_role_binding

        saved_binding = list(saved_model_role_binding(
            role, action["model"], action["use_local"], action["credential_profile_id"]))

        def arm(previous):
            if current_claim(previous) is not None:
                return {**previous, _MAIN_SAVE_PENDING: request_id, _MAIN_SAVE_BINDING: saved_binding}

        def publish(previous):
            next_row = current_claim(previous)
            if next_row is None:
                return None
            next_row.pop(_MAIN_SAVE_BINDING, None)
            if next_row.pop(_MAIN_SAVE_PENDING, None) != request_id:
                raise WaitDecisionRefused("stale_model_wait", previous)
            commit()
            return {**next_row, "saved_request_id": request_id}

        def disarm(previous):
            if previous and previous.get(_MAIN_SAVE_PENDING) == request_id:
                previous.pop(_MAIN_SAVE_PENDING)
                previous.pop(_MAIN_SAVE_BINDING, None)
                return previous

        row = mutate(arm)
        if row.get(_MAIN_SAVE_PENDING) != request_id:
            return False
        try:
            require_live()
            row = mutate(publish)
        finally:
            if not boundary.committed:
                try:
                    mutate(disarm)
                except Exception:
                    log.debug("Could not clear the Main wait's unwritten save marker", exc_info=True)
        return boundary.committed

    with settings_document_mutation():
        record_settings_change(request, _owner_update_settings(change, boundary=boundary, commit_if_current=commit_wait,
            authored_keys=model_role_setting_keys(role), allow_safety_lowering=True, role_options="main"))
    return row


def _review_ended(root, task_id, row):
    """An inconclusive liveness probe can refuse a press but cannot finish a wait."""
    from ouroboros.review_operation import OPERATIONS_FIELD, controller_state
    from ouroboros.task_results import load_task_result

    state = controller_state(row["review_operation"]["controller"])
    if state in ("local", "dead"):
        return True  # The local owner closed under its lock, or the remote process is gone.
    # Admission of a remote decision already proved this exact owner's pointer was present.
    result = load_task_result(root, task_id, strict=True) or {}
    pointers = result.get(OPERATIONS_FIELD)
    return isinstance(pointers, dict) and row["model_wait_owner_id"] not in pointers


def _phase_owner(root, task_id, wait_id, operation_wait):
    from ouroboros.post_task_checkpoint import post_task_model_wait
    from ouroboros.review_operation import review_operation_controller

    # A paid review operation owns its reviewers' waits, during and after
    # the author's turn: only its exact live controller may consume them.
    if operation_wait:
        return review_operation_controller(root, task_id, wait_id)
    return post_task_model_wait(root, task_id)


def _persisted_switch(settings, role, action, fallback_from):
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, _parse_model_list, apply_model_role_override

    updated = apply_model_role_override(settings, role=role, model=action["model"],
                                        credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
    if fallback_from is not None:
        # The writer owns one indexed replacement, not a reorder, even if two models become equal.
        fallback_from[:] = range(len(_parse_model_list(updated[MODEL_ROLE_SETTINGS["fallback"]])))
    return updated


def _decide(root: Any, body: dict, request: Any = None) -> JSONResponse:
    from ouroboros.gateway.owner_settings import (
        BindingRefused, CommitBoundary, SettingsDocumentBusy, SettingsDocumentUnreadable,
        SettingsLockUnavailable, record_settings_change, settings_document_mutation,
    )
    from ouroboros.owner_mailbox import KIND_MODEL_WAIT, write_owner_message
    from ouroboros.remote_recipients import CONFIRMATION_FIELD, RecipientPreview, RecipientsUnconfirmed, current_answer, owner_answer
    from ouroboros.settings_tier_boot import ProcessingUpdatePending

    # The owner's answer about a server engine rides beside the decision (answer_model_wait_decision), never in it.
    body = {key: value for key, value in body.items() if key != CONFIRMATION_FIELD} if isinstance(body, dict) else body
    boundary = CommitBoundary()
    row: dict = {}
    action: dict = {}
    duplicate = False
    claimed = False
    claim_read_failed = False
    save_proof = None
    writer_key = None
    main_role = ""
    mailbox_attempted = False
    owner = None
    operation_wait = False
    attempt = 0

    def live_task():
        if owner is None:
            if operation_wait:
                raise WaitDecisionRefused("task_not_live")  # never the author's mailbox
            current = _live_task(task_id)
            if attempt and int(current.get("_attempt") or 1) != attempt:
                raise WaitDecisionRefused("stale_model_wait", row)
            return current
        current = _phase_owner(root, task_id, wait_id, operation_wait)
        if owner.closed or current is None or (current is not owner and (
                not getattr(owner, "owner_id", "") or getattr(current, "owner_id", "") != owner.owner_id)):
            raise WaitDecisionRefused("task_not_live")
        return owner.task

    def mutate(wait_id, transform):
        nonlocal save_proof
        current = (owner.mutate_row(wait_id, transform) if owner is not None
                   else mutate_wait(root, task_id, wait_id, transform))
        if confirmed_save(current):
            save_proof = True  # a later failed read cannot undo a confirmed save
        return current

    def confirmed_save(current):
        return same_owner(current) and current.get("saved_request_id") == action["request_id"]

    def saved(*, lock_refused=False) -> bool | None:
        if boundary.committed or save_proof is True or (action and confirmed_save(row)):
            return True
        if save_proof is False or not action.get("persist_role"):
            return False
        request_id = action["request_id"]
        if claimed and writer_key:
            return _finish_settings_writer(functools.partial(mutate, wait_id), writer_key, request_id, same_owner,
                                           lock_refused=lock_refused)
        if not claimed or claim_read_failed:
            return _read_save_evidence(root, task_id, wait_id, request_id)
        # A recorded save fact belongs to the press even if its delivery owner changed.
        return _saved_on_row(row, request_id, infer_unclaimed=same_owner(row)) if row.get("wait_id") == wait_id else None

    def same_owner(current):
        return (current and current.get("wait_id") == wait_id and current.get("task_attempt") == attempt
                and str(current.get("model_wait_owner_id") or "") == str(getattr(owner, "owner_id", "") or ""))

    def pending_here(current):
        return same_owner(current) and current.get("state") == "waiting" and current.get("pending_action") == action

    def receipt(current):
        """This exact claim applied by its own controller: request, wait owner and attempt."""
        return bool(same_owner(current) and current.get("applied_request_id") == action["request_id"])

    def retire_claim(**options):
        return _retire_wait_claim(root, task, task_id, wait_id, action["request_id"], owner, mutate, pending_here, **options)

    def claim_as_it_is(*, settings_failed_under_lock=False):
        """After any discard, the claim's current row answers whether its controller applied it."""
        nonlocal row, claim_read_failed, save_proof
        if claimed:
            try:
                if direct_delivery:
                    # The review controller reads the claim itself, not the mailbox.
                    may_retire = action.get("persist_role") and not duplicate
                elif action.get("persist_role"):
                    # A retry refused at the Settings lock may still have an original writer.
                    may_retire = settings_failed_under_lock
                else:
                    may_retire = not duplicate
                confirmed = boundary.committed or save_proof is True
                if may_retire and not (confirmed or mailbox_attempted):
                    row, retired = retire_claim()
                    if retired:
                        save_proof = False  # the fenced claim can no longer authorize any writer
                else:
                    row = mutate(wait_id, lambda previous: None)
                claim_read_failed = False
            except Exception:
                claim_read_failed = True  # keep the last row, not a negative Settings verdict
        return claimed and receipt(row)

    try:
        task_id, wait_id, action = _action(body)
        if (current_answer() or {}).get("media_scope"):  # a claim's recipient carries this work's words wherever it moves
            raise WaitDecisionRefused("recipient_confirmation_invalid", status=400, text=(
                "A model wait does not change media sharing: allow or withdraw it on this work's card. Nothing was changed."))
        from ouroboros.review_operation import names_review_operation

        operation_wait = names_review_operation(root, task_id, wait_id)
        owner = _phase_owner(root, task_id, wait_id, operation_wait)
        task = live_task()
        attempt = int(task.get("_attempt") or 1)
        direct_delivery = getattr(owner, "consumes_pending_action", False)

        def claim(previous):
            nonlocal duplicate, main_role
            next_row = _new_wait_claim(previous, action, same_owner, receipt)
            if next_row is None:
                duplicate = True
            elif action.get("persist_role") and next_row["role"] in _MAIN_ROLES:
                main_role = next_row["role"]
            return next_row

        def first_claim(previous):
            nonlocal writer_key
            next_row = claim(previous)
            if main_role:
                return None  # direct reviewers consume a published action immediately
            if action.get("persist_role") and not receipt(previous):
                next_row, writer_key = _join_settings_writer(previous, next_row, action)
            return next_row

        waiting = mutate(wait_id, lambda previous: None) if action["action"] == "switch" else None
        if same_owner(waiting) and waiting.get("state") == "waiting" and not action["persist_role"]:
            pending = waiting.get("pending_action")
            if (not pending and waiting.get("revision") == action["revision"]) or (current_answer() or {}).get("preview"):
                action = _with_recipient(action, task, waiting, root, task_id)
            elif pending and {key: value for key, value in pending.items() if key != "recipient"} == action:
                action = pending
                try:
                    # Replay cannot change the accepted command or transfer its confirmation to a new recipient.
                    with owner_answer(None):
                        _with_recipient(action, task, waiting, root, task_id)
                except RecipientsUnconfirmed:
                    row, _ = retire_claim(recipient_revoked=True)
                    if not receipt(row):
                        raise WaitDecisionRefused("model_wait_recipient_changed", row, text=
                            "The saved recipient is no longer confirmed for this request. Choose the model again.") from None
        # Claimed no later than its Settings save and before its letter: a wake from that save yields to the claim.
        row = mutate(wait_id, first_claim)
        if main_role:
            def require_live_main():
                live_task()
                if not _stop_clear(root, task_id, operation_wait):
                    raise WaitDecisionRefused("task_not_live", row)

            def prove_unwritten():
                nonlocal save_proof
                save_proof = False

            row = _save_main_before_claim(functools.partial(mutate, wait_id), row, claim, action,
                                          require_live_main, request, boundary, prove_unwritten)
        claimed = True
        applied = receipt(row)
        if not applied:
            if action.get("persist_role"):
                from ouroboros.gateway.owner_settings import _owner_update_settings
                from ouroboros.model_slots import MODEL_ROLE_SETTINGS, model_role_setting_keys

                if row.get("saved_request_id") != action["request_id"]:
                    role = row["role"]

                    def needs_save(previous):
                        if not (pending_here(previous) or receipt(previous)) or previous.get("role") != role:
                            raise WaitDecisionRefused("stale_model_wait", previous)
                        return previous.get("saved_request_id") != action["request_id"] and (
                            direct_delivery or not receipt(previous))

                    def can_commit():
                        try:
                            live_task()
                        except WaitDecisionRefused:
                            if not direct_delivery or not receipt(mutate(wait_id, lambda previous: None)):
                                raise
                        return _stop_clear(root, task_id, operation_wait)

                    def save_role(commit):
                        nonlocal row
                        # This save changes the fallback binding, not its key. Capture the key the locked
                        # document had before replacing it, including a key repaired before the next poll.
                        fallback_watch = {}
                        if role.startswith("fallback:"):
                            from ouroboros.route_choice import api_connection_watch_state

                            fallback_watch["_saved_fallback_connection"] = api_connection_watch_state(
                                action["model"], action["use_local"])

                        row = _commit_wait_role(functools.partial(mutate, wait_id), needs_save, commit, boundary,
                                                {**fallback_watch, "saved_request_id": action["request_id"]},
                                                can_commit=can_commit)
                        return boundary.committed

                    fallback_from = [] if role.startswith("fallback:") else None

                    def transform(settings):
                        nonlocal row
                        row = mutate(wait_id, lambda previous: None)
                        if row.get("saved_request_id") == action["request_id"] and same_owner(row):
                            return None  # the duplicate has no Settings work, even if a later edit moved the slot
                        if direct_delivery and not (pending_here(row) or receipt(row)):
                            live_task()  # a closed controller with a different outcome still refuses as not live
                        if not needs_save(row):
                            return None
                        if row.get(_UNWRITTEN_SETTINGS) != action["request_id"]:
                            raise _unconfirmed_settings_save(row)
                        return _persisted_switch(settings, role, action, fallback_from)

                    with settings_document_mutation():  # a chosen model and locality are authored, the shown default included
                        try:
                            record_settings_change(request, _owner_update_settings(  # the writer's receipt, as Settings
                                transform, boundary=boundary, commit_if_current=save_role, allow_safety_lowering=True,
                                authored_keys=model_role_setting_keys(role), fallback_from=fallback_from,
                                role_options=role.partition(":")[0] if role.partition(":")[0] in MODEL_ROLE_SETTINGS else ""))
                        except Exception:
                            if not direct_delivery:
                                # Prove no letter/ACK and fence the claim before another Settings writer enters.
                                claim_as_it_is(settings_failed_under_lock=True)
                            raise
            # Re-check after the optional settings write. A persistent owner
            # choice may have landed even when cancellation now fences the task.
            with owner.lock if owner is not None else nullcontext():
                if direct_delivery:
                    # A review operation consumes the claimed row itself (the author's
                    # mailbox is not its ingress): its controller already applied it, or
                    # it is still pending before that exact live controller.
                    row = mutate(wait_id, lambda previous: None)
                    applied = receipt(row)
                    if not applied and (row.get("pending_action") != action or owner.closed):
                        # A remote controller closes by consuming this very claim
                        # between the two reads: its durable receipt, read after the
                        # closed observation, answers; any other closure refuses.
                        if pending_here(row) and not duplicate and not action.get("persist_role"):
                            # Read the receipt and retire only our own unconsumed press in one row mutation.
                            row, _ = retire_claim(operation_ended=_review_ended(root, task_id, row))
                        else:
                            row = mutate(wait_id, lambda previous: None)
                        applied = receipt(row)
                        if not applied:
                            raise WaitDecisionRefused("task_not_live", row)
                else:
                    task = live_task()
                    control = {**action, "wait_id": wait_id, "task_attempt": attempt}
                    mailbox_attempted = True
                    # An independent wake may have closed the wait before this append got the mail lock.
                    delivered = write_owner_message(_mailbox_drive(owner, task, task_id), json.dumps(control), task_id, once=True,
                        msg_id=f"model_wait:{wait_id}:{action['request_id']}", kind=KIND_MODEL_WAIT,
                        admit=lambda: pending_here(mutate(wait_id, lambda _: None)))
                    row = mutate(wait_id, lambda previous: {**previous, "_mail_write_unconfirmed": action["request_id"]}
                                 if not delivered and pending_here(previous) else None)
                    applied = receipt(row)
                    if not applied and not pending_here(row):
                        raise WaitDecisionRefused("stale_model_wait", row)
                    if not delivered:
                        raise WaitDecisionRefused("mailbox_write_failed", row, 503)
        return JSONResponse({"ok": True, "decision_id": body["decision_id"], "request_id": action["request_id"],
                             "state": row["state"], "wait": served_wait(row), "duplicate": duplicate, "applied": applied,
                             "saved": saved()},
                            status_code=200 if duplicate else 202)
    except (BindingRefused, ProcessingUpdatePending) as error:
        applied, persisted = claim_as_it_is(), saved()
        return _binding_write_refusal(error, row, served_wait(row), applied, persisted)
    except (RecipientsUnconfirmed, RecipientPreview) as error:  # nothing saved or claimed: the card shows what goes there
        applied = claim_as_it_is()
        return json_error(str(error), 409, ok=False, reason_code=error.code, recipients=error.view,
                          wait=served_wait(row), applied=applied, saved=saved())
    except WaitDecisionRefused as error:
        # Applied, saved and the refusal are separate facts; after a claim its row is read as it now is.
        applied = claim_as_it_is()
        current = row if claimed else error.row
        row = current
        return json_error(error.text, error.status, ok=False, reason_code=error.reason,
                          state=current.get("state", ""), wait=served_wait(current), applied=applied, saved=saved())
    except Exception as error:
        applied = claim_as_it_is()
        message = str(error)
        if not boundary.committed:
            # A pre-write refusal describes this POST; saved() still speaks for the exact request.
            if isinstance(error, SettingsDocumentBusy):
                message = "This attempt did not save your choice because another settings write is still in progress."
            elif isinstance(error, SettingsLockUnavailable):
                message = "This attempt could not lock Settings, so it did not save your choice."
            elif isinstance(error, SettingsDocumentUnreadable):
                message = "Settings could not be read. This attempt did not save your choice. Repair the file before retrying."
        return json_error(message, 503, ok=False, reason_code="model_wait_decision_failed", wait=served_wait(row),
                          applied=applied, saved=saved(lock_refused=isinstance(error, SettingsDocumentBusy)))


def _binding_write_refusal(error, row, wait, applied, persisted):
    from ouroboros.settings_tier_boot import CODE as PROCESSING_PENDING, ProcessingUpdatePending

    updating = isinstance(error, ProcessingUpdatePending)
    message = str(error)
    if not applied and persisted is False and row.get("state") == "waiting" and not row.get("pending_action"):
        message += " To switch only this task, uncheck ‘Also save this role in Settings’."
    return json_error(message, 409 if updating else 400, ok=False,
                      reason_code=PROCESSING_PENDING if updating else "main_binding_invalid",
                      wait=wait, applied=applied, saved=persisted)


def _with_recipient(action: dict, task: dict, current: dict, root: Any, task_id: str) -> dict:
    """A switch of this work only to a model on a server engine: the recipient the owner consented to for this work
    and role rides the claim to its wait (``remote_recipients.judge_work_switch``); unanswered, it refuses first."""
    from ouroboros.remote_recipients import judge_work_switch

    metadata = task.get("metadata") or {}
    found = judge_work_switch(str(current.get("role") or ""), action["model"], action["use_local"],
                              root=task.get("budget_drive_root") or root, task_id=task_id,
                              category=str(task.get("usage_category") or metadata.get("usage_category") or ""),
                              task=task, accepted_recipient=action.get("recipient"))
    return {**action, "recipient": found} if found else action


async def answer_model_wait_decision(root: Any, body: dict, *, request: Any = None) -> tuple[int, dict]:
    """Share the existing wait effect and settings-writer receipts across transports; ``request`` declares a
    saved choice's origin (``owner_settings.record_settings_change``). The owner's ``recipient_confirmation`` rides
    either path (``remote_recipients.owner_answer``)."""
    from ouroboros import remote_recipients

    decide = functools.partial(_decide, request=request)
    if body.get("persist_role") is True:
        from ouroboros.gateway.settings import _run_settings_writer

        response = await _run_settings_writer(decide, root, body)
    else:
        try:
            answer = remote_recipients.normalize_answer(body.get(remote_recipients.CONFIRMATION_FIELD))
        except ValueError as error:
            response = json_error(str(error), 400, ok=False, reason_code="recipient_confirmation_invalid")
        else:
            with remote_recipients.owner_answer(answer):  # the task copies it into the decision's thread
                episode = asyncio.ensure_future(asyncio.to_thread(decide, root, body))
            response = await episode
    payload = json.loads(response.body)
    if payload.get("saved") is False and "applied" not in payload:
        # The shared Settings door can refuse before _decide. Its false is per POST;
        # this decision's receipt is per request. A writer timeout already reports unknown.
        from ouroboros.gateway.owner_settings import settings_writer_fields

        try:
            task_id, wait_id, action = _action(settings_writer_fields(body))
        except WaitDecisionRefused:
            pass  # an invalid decision never names a Settings save
        else:
            payload["saved"] = await asyncio.to_thread(_read_save_evidence, root, task_id, wait_id, action["request_id"])
    return response.status_code, payload

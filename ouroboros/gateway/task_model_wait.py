"""Owner decisions for an existing live model wait, over the ordinary mailbox."""

from __future__ import annotations

import asyncio
import copy
import functools
import json
import pathlib
from contextlib import nullcontext
from typing import Any

from starlette.responses import JSONResponse

from ouroboros.deployment_policy import served_wait
from ouroboros.gateway._helpers import json_error
from ouroboros.model_wait import mutate_wait
from ouroboros.task_results import validate_task_id


def history_wait_row(entry: dict) -> dict | None:
    """A model-wait event is a typed card reference, never prose or completion."""
    if entry.get("type") != "task_model_wait" or not entry.get("wait_id") or not entry.get("task_id"):
        return None
    row = {key: value for key, value in entry.items()
           if key not in {"type", "ts", "task_id", "quota_clock", "is_progress"} and not key.startswith("_")}
    return {"text": "", "role": "system", "ts": str(entry.get("ts") or ""), "is_progress": False,
            "system_type": "task_model_wait", "task_id": str(entry["task_id"]),
            "model_waits": {str(entry["wait_id"]): row}}


def history_wait_overlay(messages: list[dict], owner_limit: int, *, roles=None) -> tuple[list[dict], list[dict], bool]:
    """Fold latest revision per wait, bounded by the existing hydration window."""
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
                current["model_waits"][wait_id] = served_wait(copy.deepcopy(row), roles)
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


def _decide(root: Any, body: dict, request: Any = None) -> JSONResponse:
    from ouroboros.gateway.owner_settings import BindingRefused, CommitBoundary, record_settings_change, settings_document_mutation
    from ouroboros.owner_mailbox import KIND_MODEL_WAIT, write_owner_message
    from ouroboros.remote_recipients import CONFIRMATION_FIELD, RecipientPreview, RecipientsUnconfirmed
    from supervisor.queue import _task_drive_for_task

    # The owner's answer about a server engine rides beside the decision (answer_model_wait_decision), never in it.
    body = {key: value for key, value in body.items() if key != CONFIRMATION_FIELD} if isinstance(body, dict) else body
    boundary = CommitBoundary()
    row: dict = {}
    action: dict = {}
    duplicate = False
    claimed = False
    main_role = ""
    transformation_completed = False
    mailbox_attempted = False
    owner = None
    operation_wait = False
    attempt = 0

    def phase_owner():
        from ouroboros.post_task_checkpoint import post_task_model_wait
        from ouroboros.review_operation import review_operation_controller

        # A paid review operation owns its reviewers' waits, during and after
        # the author's turn: only its exact live controller may consume them.
        if operation_wait:
            return review_operation_controller(root, task_id, wait_id)
        return post_task_model_wait(root, task_id)

    def live_task():
        if owner is None:
            if operation_wait:
                raise WaitDecisionRefused("task_not_live")  # never the author's mailbox
            return _live_task(task_id)
        current = phase_owner()
        if owner.closed or current is None or (current is not owner and (
                not getattr(owner, "owner_id", "") or getattr(current, "owner_id", "") != owner.owner_id)):
            raise WaitDecisionRefused("task_not_live")
        return owner.task

    def mutate(wait_id, transform):
        return owner.mutate_row(wait_id, transform) if owner is not None else mutate_wait(root, task_id, wait_id, transform)

    def saved():
        return boundary.committed or bool(action and row.get("saved_request_id") == action["request_id"])

    def discard_definitely_unapplied():
        nonlocal row
        if not claimed or saved() or transformation_completed or mailbox_attempted:
            return

        def discard(previous):
            if previous and previous.get("pending_action") == action and previous.get("applied_request_id") != action["request_id"]:
                value = dict(previous)
                value.pop("pending_action", None)
                return value
            return None

        row = mutate(wait_id, discard)

    def receipt(current):
        """This exact claim applied by its own controller: request, wait owner and attempt."""
        return bool(action and current.get("applied_request_id") == action["request_id"]
                    and current.get("task_attempt") == attempt
                    and str(current.get("model_wait_owner_id") or "") == str(getattr(owner, "owner_id", "") or ""))

    def claim_as_it_is():
        """After any discard, the claim's current row answers whether its controller applied it."""
        nonlocal row
        discard_definitely_unapplied()
        if claimed:
            try:
                row = mutate(wait_id, lambda previous: None)
            except Exception:
                pass  # the last observed row stays the answer
        return claimed and receipt(row)

    def stop_clear():
        """Whether the owner's separately confirmed Settings save may still land. A reviewer's wait follows
        its operation's own stop state: Wrap up lets the reviewer finish and keeps this save (owner choice,
        2026-10-14); Stop now, Panic, a cancelled result or an unreadable state withhold it. Any other wait
        keeps it only while no Stop intent at all (Wrap up included) is recorded."""
        from ouroboros.cancel_intents import cancel_pending, resolve_owner_stop_intent
        from ouroboros.review_operation import operation_stop_state

        try:
            stopped = operation_stop_state(pathlib.Path(root), task_id)
            if operation_wait:
                return not stopped
            return not (stopped or cancel_pending(root, task_id, strict=True)
                        or resolve_owner_stop_intent(root, task_id)[1])
        except Exception:
            return False
    try:
        task_id, wait_id, action = _action(body)
        from ouroboros.review_operation import names_review_operation

        operation_wait = names_review_operation(root, task_id, wait_id)
        owner = phase_owner()
        task = live_task()
        attempt = int(task.get("_attempt") or 1)

        def claim(previous):
            nonlocal duplicate, main_role
            if not previous:
                raise WaitDecisionRefused("model_wait_not_found", status=404)
            if previous.get("task_attempt") != attempt:
                raise WaitDecisionRefused("stale_model_wait", previous)
            if previous.get("applied_request_id") == action["request_id"]:
                duplicate = True
                return None
            pending = previous.get("pending_action")
            if pending:
                if pending != action:
                    reason = "request_id_conflict" if pending.get("request_id") == action["request_id"] else "model_wait_action_pending"
                    raise WaitDecisionRefused(reason, previous)
                duplicate = True
                return None
            if previous.get("state") != "waiting" or previous.get("revision") != action["revision"]:
                raise WaitDecisionRefused("stale_model_wait", previous)
            from ouroboros.deployment_policy import managed_model_roles
            from ouroboros.gateway.owner_settings import MANAGED_BY_DEPLOYMENT

            if action["action"] == "switch" and previous.get("role") in managed_model_roles():
                raise WaitDecisionRefused(MANAGED_BY_DEPLOYMENT, previous, 403,  # Retry and auto-continue stay
                                          "Your organization sets this model; its administrator changes it. Retry or keep waiting.")
            if action.get("persist_role"):
                from ouroboros.gateway.owner_settings import _owner_read_settings_raw, settings_in_place_of
                from ouroboros.model_slots import apply_model_role_override

                if previous["role"] in ("main", "reviewer:main"):
                    main_role = previous["role"]
                else:  # judged on the settings in force, as the save below writes onto them
                    _owner_read_settings_raw(document_out=(document := {}))
                    try:
                        apply_model_role_override(settings_in_place_of(document), role=previous["role"], model=action["model"],
                            credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
                    except ValueError as error:  # its words on the card: why this role cannot keep the choice
                        raise WaitDecisionRefused("invalid_role_update", previous, 400, str(error)) from error
            return {**previous, "pending_action": action}

        def first_claim(previous):
            next_row = claim(previous)
            return None if main_role else next_row  # direct reviewers consume a published action immediately

        waiting = mutate(wait_id, lambda previous: None) if action["action"] == "switch" else None
        if waiting and not action["persist_role"]:  # this work only: judged before anything is claimed
            action = _with_recipient(action, task, waiting, root, task_id)
        row = mutate(wait_id, first_claim)
        if main_role:
            from ouroboros.gateway.owner_settings import _owner_update_settings
            from ouroboros.model_slots import apply_model_role_override, model_role_setting_keys

            def change(settings):
                try:
                    return apply_model_role_override(settings, role=main_role, model=action["model"],
                        credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
                except ValueError as error:
                    raise WaitDecisionRefused("invalid_role_update", row, 400, str(error)) from error

            def commit_wait(commit):
                nonlocal row
                live_task()
                if not stop_clear():
                    raise WaitDecisionRefused("task_not_live", row)
                # Settings is already locked and validated. Only the actual file replacement happens
                # in the wait's row transaction, before the reviewer can see the switch.
                def publish(previous):
                    if not previous or previous.get("role") != main_role:
                        raise WaitDecisionRefused("stale_model_wait", previous)
                    next_row = claim(previous)
                    if next_row is None:
                        return None
                    commit()
                    return {**next_row, "saved_request_id": action["request_id"]}
                row = mutate(wait_id, publish)
                return boundary.committed

            with settings_document_mutation():
                record_settings_change(request, _owner_update_settings(change, boundary=boundary, commit_if_current=commit_wait,
                    authored_keys=model_role_setting_keys(main_role, pinned=bool(action["credential_profile_id"])),
                    allow_safety_lowering=True))
        claimed = True
        applied = row.get("applied_request_id") == action["request_id"]
        if not applied:
            if action.get("persist_role"):
                from ouroboros.gateway.owner_settings import _owner_update_settings
                from ouroboros.model_slots import apply_model_role_override, model_role_setting_keys

                if row.get("saved_request_id") != action["request_id"]:
                    def save_allowed():
                        nonlocal row
                        try:
                            live_task()
                        except WaitDecisionRefused:
                            if not getattr(owner, "consumes_pending_action", False):
                                raise
                            # A controller consuming the claim itself may apply it while this save
                            # waits for the lock; its row then stops waiting and it reads closed,
                            # so its own receipt stands in for liveness.
                            current = mutate(wait_id, lambda previous: None)
                            if not receipt(current):
                                raise WaitDecisionRefused("task_not_live", current) from None
                            row = current
                        # One stop rule for a live and an applied claim (``stop_clear``).
                        return stop_clear()

                    def transform(settings):
                        nonlocal transformation_completed
                        if not save_allowed():
                            return None  # the decision stands; Settings are not written
                        try:
                            value = apply_model_role_override(
                                settings, role=row["role"], model=action["model"],
                                credential_profile_id=action["credential_profile_id"], use_local=action["use_local"])
                        except ValueError as error:  # judged again under the lock: the card's refusal, not a 503
                            raise WaitDecisionRefused("invalid_role_update", row, 400, str(error)) from error
                        transformation_completed = True
                        return value

                    with settings_document_mutation():  # a chosen model and locality are authored, the shown default included
                        record_settings_change(request, _owner_update_settings(  # the writer's receipt, as Settings
                            transform, boundary=boundary, allow_safety_lowering=True,
                            authored_keys=model_role_setting_keys(row["role"], pinned=bool(action["credential_profile_id"]))))
                    if transformation_completed:
                        row = mutate(wait_id,
                                     lambda previous: {**previous, "saved_request_id": action["request_id"]})
            # Re-check after the optional settings write. A persistent owner
            # choice may have landed even when cancellation now fences the task.
            with owner.lock if owner is not None else nullcontext():
                if getattr(owner, "consumes_pending_action", False):
                    # A review operation consumes the claimed row itself (the author's
                    # mailbox is not its ingress): its controller already applied it, or
                    # it is still pending before that exact live controller.
                    row = mutate(wait_id, lambda previous: None)
                    applied = receipt(row)
                    if not applied and (row.get("pending_action") != action or owner.closed):
                        # A remote controller closes by consuming this very claim
                        # between the two reads: its durable receipt, read after the
                        # closed observation, answers; any other closure refuses.
                        row = mutate(wait_id, lambda previous: None)
                        applied = receipt(row)
                        if not applied:
                            raise WaitDecisionRefused("task_not_live", row)
                else:
                    task = live_task()
                    control = {**action, "wait_id": wait_id, "task_attempt": attempt}
                    mailbox_attempted = True
                    if not write_owner_message(owner.drive_root if owner is not None else _task_drive_for_task(task, task_id), json.dumps(control), task_id,
                                               msg_id=f"model_wait:{wait_id}:{action['request_id']}", kind=KIND_MODEL_WAIT):
                        raise WaitDecisionRefused("mailbox_write_failed", row, 503)
        return JSONResponse({"ok": True, "decision_id": body["decision_id"], "request_id": action["request_id"],
                             "state": row["state"], "wait": served_wait(row), "duplicate": duplicate, "applied": applied,
                             "saved": saved()},
                            status_code=200 if duplicate else 202)
    except BindingRefused as error:
        return json_error(f"{error} To switch only this task, uncheck ‘Also save this role in Settings’.",
                          400, ok=False, reason_code="main_binding_invalid", wait=served_wait(row),
                          applied=False, saved=saved())
    except (RecipientsUnconfirmed, RecipientPreview) as error:  # nothing saved or claimed: the card shows what goes there
        applied = claim_as_it_is()
        return json_error(str(error), 409, ok=False, reason_code=error.code, recipients=error.view,
                          wait=served_wait(row), applied=applied, saved=saved())
    except WaitDecisionRefused as error:
        # Applied, saved and the refusal are separate facts; after a claim its row is read as it now is.
        applied = claim_as_it_is()
        current = row if claimed else error.row
        return json_error(error.text, error.status, ok=False, reason_code=error.reason,
                          state=current.get("state", ""), wait=served_wait(current), applied=applied, saved=saved())
    except Exception as error:
        applied = claim_as_it_is()
        return json_error(str(error), 503, ok=False, reason_code="model_wait_decision_failed", wait=served_wait(row),
                          applied=applied, saved=saved())


def _with_recipient(action: dict, task: dict, current: dict, root: Any, task_id: str) -> dict:
    """A switch of this work only to a model on a server engine: the recipient the owner consented to for this work
    and role rides the claim to its wait (``remote_recipients.judge_work_switch``); unanswered, it refuses first."""
    from ouroboros.remote_recipients import judge_work_switch

    metadata = task.get("metadata") or {}
    found = judge_work_switch(str(current.get("role") or ""), action["model"], action["use_local"],
                              root=task.get("budget_drive_root") or root, task_id=task_id,
                              category=str(task.get("usage_category") or metadata.get("usage_category") or ""), task=task)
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
    return response.status_code, json.loads(response.body)

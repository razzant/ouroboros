"""The owner's work-local primary and processing tier: durable decisions and a text-free wake.

The task document is the authority, including after a worker's acknowledgement
and before its next checkpoint. The queue mirrors that document under Q. Mail
only asks the loop to reread it, so delayed deliveries cannot undo a later act.
A tier act (``action: processing``) is its own decision beside the primary's
(``owner_processing``, ``metadata.processing``): it never resets a fallback, a
wait or the route, and a model act never changes the tier.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping

from ouroboros import route_choice
from ouroboros.utils import utc_now_iso
from ouroboros.model_slots import local_lane_label


class ModelActRefused(ValueError):
    def __init__(self, code: str, status: int = 409, message: str = ""):
        super().__init__(message or code.replace("_", " "))
        self.code, self.status = code, status


_PRIMARY_CHOICES = {"set", "follow", "keep"}
_WORK_SOURCES = ("owner", *route_choice.CITED_LEAD_SOURCES)
_MODEL_METADATA_KEYS = ("lead", "started_recipient")
_ADDITIVE_IDENTITY_KEYS = ("model_role", "model", "use_local_model")
_PROCESSING_METADATA_KEYS = (route_choice.PROCESSING_KEY,)


def work_choice(lead: Mapping | None) -> bool:
    """A lead my human chose for this very work: their model, one their words or press chose, or their own Follow of
    Main. Only their next act changes it. A room's or Main's model the work merely inherited is none."""
    return bool(lead) and (lead.get("source") in _WORK_SOURCES or lead.get("chosen") is True)


def primary_choice_id(control: Mapping) -> str:
    """Only a choice with owner authority protects the work and takes precedence over routing rules."""
    return "" if control.get("own") is True else _primary_request_id(control)


def _primary_request_id(control: Mapping) -> str:
    """The primary to bind, including one I chose myself. Return and Wait carry the same receipt."""
    action = control.get("action")
    if action in _PRIMARY_CHOICES:
        request_id = control.get("request_id")
    elif action in ("return", "wait"):
        request_id = control.get("primary_request_id")
    else:
        return ""
    receipts = control.get("receipts")
    return request_id if isinstance(request_id, str) and isinstance(receipts, Mapping) and request_id in receipts else ""


def replaces_primary(control: Mapping, applied: str | None) -> bool:
    """Does this act carry a primary the reader has yet to apply?

    A Return or Wait can reach the worker before the Set it carries. Compare receipt
    identities, including an earlier Return or Wait for that same choice, across restarts.
    """
    if control.get("request_id") == applied:
        return False
    if control.get("action") in _PRIMARY_CHOICES:
        return True
    choice = _primary_request_id(control)
    if not choice or choice == applied:
        return False
    prior = control["receipts"].get(applied) or {}
    return prior.get("_primary_request_id") != choice


def _mirror_route_metadata(task: dict, stored: Mapping, keys: tuple[str, ...] = _MODEL_METADATA_KEYS,
                           *, additive: tuple[str, ...] = ()) -> None:
    """The queue row learns only the route decisions owned by this act, never prompt blobs or unrelated keys."""
    held = dict(task.get("metadata") or {})
    decided = stored.get("metadata") or {}
    for key in keys:
        if key in decided:
            held[key] = copy.deepcopy(decided[key])
        else:
            held.pop(key, None)
    for key in additive:
        if key in decided:
            held[key] = copy.deepcopy(decided[key])
    task["metadata"] = held


def eligibility(task: Mapping) -> str:
    from ouroboros.task_carrier import is_live_call
    from ouroboros.task_results import resolve_task_lineage

    row = dict(task)
    if is_live_call(row):
        return "live_call_model_unsupported"
    lineage = resolve_task_lineage(str(row.get("id") or row.get("task_id") or ""), **{
        key: row.get(key) for key in ("metadata", "root_task_id", "parent_task_id", "delegation_role",
                                      "original_task_id", "timeout_retry_from")})
    return "" if lineage["is_root_task"] else "not_a_root_task"


def carrier_route(carrier: Mapping) -> tuple[str, bool]:
    if carrier.get("source") == "main":
        return route_choice.following_route("main")
    return str(carrier["model"]), bool(carrier.get("use_local"))


def primary_role(row: Mapping) -> str:
    metadata = row.get("metadata") or {}
    carrier = route_choice.lead_snapshot(metadata.get("lead"))
    if carrier:
        return "main" if carrier["source"] == "main" else "lead"
    role = str(metadata.get("model_role") or "main")
    return role if role in route_choice.MODEL_ROLE_SETTINGS and role != "fallback" else "main"


def recorded_primary(row: Mapping) -> dict:
    """An owner carrier, a start-captured legacy model, or the role a carrier-less root already follows."""
    metadata = row.get("metadata") or {}
    carrier = route_choice.lead_snapshot(metadata.get("lead"))
    role = primary_role(row)
    if carrier and carrier["source"] != "main":
        model, local = carrier_route(carrier)
    elif not carrier and str(metadata.get("model") or "").strip():
        model, local = str(metadata["model"]).strip(), bool(metadata.get("use_local_model"))
    else:
        model, local = route_choice.following_route(role)
    return {"model": model, "use_local": local, "role": role}


def has_saved_receipt(task_id: str, request_id: str, *, root: Any = None) -> bool:
    """Whether ``request_id`` already has a durable model receipt on the live task (skips fresh recipient preview)."""
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q

    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        task = meta.get("task") if isinstance(meta, dict) else None
        if not isinstance(task, dict):
            task = next((row for row in q.PENDING if row.get("id") == task_id), None)
        if not isinstance(task, dict):
            return False
        drive = task.get("budget_drive_root") or task.get("drive_root") or root or q.DRIVE_ROOT
    existing = load_task_result(drive, task_id, strict=True) or {}
    bucket = existing.get("owner_model") or {}
    return request_id in (bucket.get("receipts") or {})


def _live_root(task_id: str) -> tuple[Any, dict, bool, Any]:
    """Under Q: the live root's queue entry, its task, whether it runs, and its drive root; refusals typed."""
    from ouroboros.cancel_intents import cancel_pending
    from ouroboros.task_results import load_task_result
    from supervisor import queue as q
    from supervisor.queue_transitions import settled_status_of

    meta = q.RUNNING.get(task_id)
    task = meta.get("task") if isinstance(meta, dict) else None
    running = isinstance(task, dict)
    if not running:
        task = next((row for row in q.PENDING if row.get("id") == task_id), None)
    if not isinstance(task, dict):
        raise ModelActRefused("task_not_live", 404)
    if refusal := eligibility(task):
        raise ModelActRefused(refusal)
    root = task.get("budget_drive_root") or task.get("drive_root") or q.DRIVE_ROOT
    existing = load_task_result(root, task_id, strict=True)
    if not existing:
        raise ModelActRefused("model_control_unavailable")
    if settled_status_of(existing):
        raise ModelActRefused("task_not_live", 404)
    if refusal := eligibility(existing):
        raise ModelActRefused(refusal)
    if cancel_pending(root, task_id, strict=True):
        raise ModelActRefused("cancel_pending")
    return meta, task, running, root


def admit_processing(task_id: str, body: Mapping) -> tuple[dict, dict]:
    """The owner's tier for this work's own next calls (``""``: Default), under Q like a model act.

    The decision and its receipt live with the task (``owner_processing``) beside the primary's; a
    repeated request answers its original receipt. Nothing else of the route, its fallback or its wait moves."""
    from ouroboros.lead_fact import processing_fields, project_lead
    from ouroboros.route_choice import DEFAULT_PROCESSING, PROCESSING_KEY
    from ouroboros.task_store import patch_document
    from supervisor import queue as q
    from supervisor.queue_transitions import settled_status_of

    tier, request_id = body["processing"], body["request_id"]
    with q._queue_lock:
        _meta, task, running, root = _live_root(task_id)

        def mutate(row):
            if not row or settled_status_of(row):
                raise ModelActRefused("task_not_live", 404)
            receipts = (row.get("owner_processing") or {}).get("receipts") or {}
            if request_id in receipts:
                return None
            metadata = dict(row.get("metadata") or {})
            # Default is a decision too: it is recorded, so nothing later re-reads the room's tier for this work.
            metadata[PROCESSING_KEY] = {"source": "owner", "tier": tier} if tier else dict(DEFAULT_PROCESSING)
            task_view = {**row, "metadata": metadata, "_lead_request_id": (_meta or {}).get("_lead_request_id")}
            projected = project_lead((_meta or {}).get("lead"), task_view, queued=not running)
            receipt = {"ok": True, "task_id": task_id, "applied": "next_step" if running else "at_start",
                       **processing_fields(task_view, projected or (_meta or {}).get("lead"))}
            return {**row, "metadata": metadata,
                    "owner_processing": {"request_id": request_id, "receipts": {**receipts, request_id: receipt}}}

        stored = patch_document(root, task_id, mutate)
        _mirror_route_metadata(task, stored, _PROCESSING_METADATA_KEYS)
        task["owner_processing"] = copy.deepcopy(stored["owner_processing"])
        result = copy.deepcopy(stored["owner_processing"]["receipts"][request_id])
        current = copy.deepcopy(task)
    if q.persist_queue_snapshot(reason="owner_processing") is False:
        raise ModelActRefused("model_queue_publish_failed", 503)
    return result, current


def admit(task_id: str, body: dict, *, source: str = "owner") -> tuple[dict, dict, bool]:
    """Write under Q, returning the durable receipt and the current queue task.

    Receipts live with the task. Even an older request repeated after a newer
    decision returns its original answer without rewriting either carrier.
    """
    mine = source == "mind"  # my own choice in Cyber Pro (``switch_model(primary="set")``): it answers for nobody's words
    if source not in _WORK_SOURCES and not mine:
        raise ValueError("A work model act requires an owner source or my own choice")
    from ouroboros.lead_fact import project_lead
    from ouroboros.route_rules import APPROVAL_KEY, INTENT_KEY, LOCAL_KEY, owner_chose
    from ouroboros.task_store import patch_document
    from supervisor import queue as q
    from supervisor.queue_transitions import settled_status_of

    with q._queue_lock:
        meta, task, running, root = _live_root(task_id)
        fact = (meta.get("lead") or {}) if running else {}
        action, request_id = body["action"], body["request_id"]
        duplicate = False
        recipient = body.get("recipient")
        media_only = (body.get("_media_on_existing_model") and isinstance(recipient, dict)
                      and recipient.get("media_only") is True)

        def mutate(row):
            nonlocal duplicate
            if not row or settled_status_of(row):
                raise ModelActRefused("task_not_live", 404)
            control = row.get("owner_model") or {}
            receipts = control.get("receipts") or {}
            if request_id in receipts:
                duplicate = True
                return None
            from ouroboros import remote_recipients as recipients
            raw_lead = (row.get("metadata") or {}).get("lead")
            carrier = route_choice.lead_snapshot(raw_lead)
            if mine and (refusal := _own_act_refusal(row, carrier, body)):
                raise ModelActRefused(refusal)
            category = str(row.get("usage_category") or (row.get("metadata") or {}).get("usage_category") or "")
            kept = False  # set or keep: the start stamp names the very recipient the new lead reaches
            if action == "wait":
                from ouroboros.task_carrier import owner_wait_surface
                if not owner_wait_surface(task, row):
                    raise ModelActRefused("wait_model_unsupported", message="This turn cannot wait for a model.")
            if action in {"return", "wait", "keep"} and (not running or fact.get("basis") != "fallback"):
                raise ModelActRefused("model_action_state")
            if media_only:
                if (action != "set" or not carrier or (carrier.get("model"), carrier.get("use_local")) != (
                        body["model"], bool(body.get("use_local")))):
                    raise ModelActRefused("model_action_state", message="This work's model choice changed. Review media sharing again.")
                if not recipients.verify_work_recipient(recipient, carrier["model"], use_local=carrier["use_local"]):
                    raise ModelActRefused("model_action_state")
                carrier = recipients.change_work_media(raw_lead, recipient)
                kept = True  # the owner did not change the lead or its start authority
            elif action in {"return", "wait"}:
                # One settings view decides where the primary reaches, what this work keeps for it, and whether its
                # base permission stands. A later send rechecks authority against the live recipient.
                with route_choice.live_route_scope():
                    consents, _ = recipients.kept_consents(raw_lead, None, carrier or {})
                    primary = recorded_primary(row)
                    if refusal := recipients.work_choice_refusal(
                            root, task_id, primary["model"], primary["use_local"], category,
                            own=True, role=primary["role"], task=row, durable=True, use_rules=True):
                        raise recipients.RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, refusal)
                if carrier:
                    carrier = {**carrier, **consents}
            elif action == "follow":
                main_model, main_local = route_choice.following_route("main")
                if refusal := recipients.work_choice_refusal(
                        root, task_id, main_model, main_local, category,
                        own=False, role="main", task=row, durable=True, owner_facing=True):
                    raise recipients.RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, refusal)
                carrier = {"source": "main", "chosen": True}  # their own Follow, told apart from Main inherited
            elif action in {"set", "keep"}:
                if action == "keep" and "_expected_keep" in body:
                    exp_model, exp_local = body["_expected_keep"]
                    if (str(fact.get("model") or ""), bool(fact.get("use_local", False))) != (exp_model, exp_local):
                        raise ModelActRefused("model_action_state")
                chosen = body if action == "set" else fact
                carrier = {"source": source, "model": chosen["model"], "use_local": chosen.get("use_local", False)}
                worded = source in route_choice.CITED_LEAD_SOURCES
                if worded:
                    carrier["cited"] = body["cited"]
                cited = worded or mine  # neither words nor a decision of mine confirm a recipient
                if not cited and isinstance(body.get("recipient"), dict):
                    verified = recipients.verify_work_recipient(body["recipient"], carrier["model"], use_local=carrier["use_local"])
                    if verified is None:
                        raise ModelActRefused("model_action_state")
                    carrier["recipient"] = verified  # confirmed on the card for set or keep
                # Nothing new is confirmed here (words never confirm): the choice stands only on what this work's next send
                # would accept for its lead (its room's or Main's consent, its own card, its start stamp).
                elif refusal := recipients.work_choice_refusal(root, task_id, carrier["model"], carrier["use_local"],
                                                               category, own=True, role="lead", task=row, durable=True):
                    if cited:
                        raise ModelActRefused("remote_recipient_unconfirmed")
                    raise recipients.RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, refusal)
                # What spoke for the very recipient the new lead reaches stays with it; a confirmation made now wins.
                card, kept = recipients.kept_consents(raw_lead, (row.get("metadata") or {}).get(recipients.STARTED_KEY), carrier)
                carrier = {**card, **carrier}
            metadata = {**(row.get("metadata") or {}), **({"lead": carrier} if carrier else {})}
            if action == "follow" or (action in {"set", "keep"} and not kept):
                metadata.pop(recipients.STARTED_KEY, None)
            if media_only:
                act = control  # the same lead stands, beside the rules' approval and intent when they chose it
            else:
                act = {"request_id": request_id, "action": action, **({"own": True} if mine else {}),
                       "recent_recorded": mine or action not in {"set", "keep"}}  # only their choices in their picker
                if action in _PRIMARY_CHOICES:
                    metadata.pop(APPROVAL_KEY, None)
                    if not mine:  # my own choice lifts nothing of their rules
                        owner_chose(metadata)
                        row = {key: value for key, value in row.items() if key != LOCAL_KEY}
                elif prior_choice := _primary_request_id(control):
                    act["primary_request_id"] = prior_choice
                    if control.get("own") is True:
                        act["own"] = True  # the primary remains mine even when my human asks to retry it
                    # Older Return/Wait records kept this link only on the current act. Preserve
                    # that evidence when a repeat replaces it, including after a cold upgrade.
                    prior_id = control.get("request_id")
                    if prior_id != prior_choice and prior_id in receipts and "_primary_request_id" not in receipts[prior_id]:
                        receipts = {**receipts, prior_id: {**receipts[prior_id], "_primary_request_id": prior_choice}}
            view = {"metadata": metadata, "owner_model": {**act, "receipts": receipts},
                    "_lead_request_id": (meta or {}).get("_lead_request_id")}
            projected = project_lead(fact, view, queued=not running)
            if not projected:
                projected = project_lead(task={"metadata": metadata}, queued=True)
            receipt = {"ok": True, "task_id": task_id, "applied": "next_step" if running else "at_start",
                       "decided_at": utc_now_iso(),  # the decision's own time: a later handover is dated by it
                       "lead": projected, **({"_media_only": True} if media_only else {})}
            if not media_only and act.get("primary_request_id"):
                receipt["_primary_request_id"] = act["primary_request_id"]
            return {**row, "metadata": metadata, "owner_model": {**act, "receipts": {**receipts, request_id: receipt}}}

        stored = patch_document(root, task_id, mutate)
        _mirror_route_metadata(task, stored, (*_MODEL_METADATA_KEYS, APPROVAL_KEY, INTENT_KEY), additive=_ADDITIVE_IDENTITY_KEYS)
        if LOCAL_KEY not in stored:
            task.pop(LOCAL_KEY, None)
        task["owner_model"] = copy.deepcopy(stored["owner_model"])
        result = copy.deepcopy(stored["owner_model"]["receipts"][request_id])
        result.pop("_primary_request_id", None)
        current = copy.deepcopy(task)
    if not result.get("_media_only") and not stored["owner_model"].get("recent_recorded", True):
        from ouroboros.gateway.ui_preferences import record_model_recent

        chosen = stored["metadata"]["lead"]
        try:
            record_model_recent(q.DRIVE_ROOT, chosen["model"], chosen["use_local"])
        except Exception as exc:
            raise ModelActRefused("model_recents_pending", 503) from exc
        # A newer decision may commit while this suggestion is written. Only the
        # decision whose suggestion completed is acknowledged; a retry repairs the rest.
        acknowledged = patch_document(root, task_id, lambda row: {
            **row, "owner_model": {**row["owner_model"], "recent_recorded": True}}
            if (row.get("owner_model") or {}).get("request_id") == stored["owner_model"]["request_id"] else None)
        with q._queue_lock:  # mirror only; both disk writes above are outside Q
            if (task["owner_model"]["request_id"] == acknowledged["owner_model"]["request_id"]
                    == stored["owner_model"]["request_id"]):
                task["owner_model"]["recent_recorded"] = current["owner_model"]["recent_recorded"] = True
    # The task document committed before the queue snapshot. A restart can always
    # rebase a stale saved queue/checkpoint from that authority.
    if q.persist_queue_snapshot(reason="owner_model") is False:
        raise ModelActRefused("model_queue_publish_failed", 503)
    return result, current, duplicate


def _own_act_refusal(row: Mapping, carrier: Any, body: Mapping) -> str:
    """Why the model I set myself may not land on this document as it stands now, "" when it may: the work's access has
    left Cyber Pro since the call, my human's own choice for this work landed first, or its rules keep it on this
    computer."""
    from types import SimpleNamespace

    from ouroboros.route_rules import keeps_local
    from ouroboros.tools.control_models import cyber_pro

    work = SimpleNamespace(task_metadata=row.get("metadata") or {})
    if not cyber_pro(work):
        return "own_model_choice_needs_cyber_pro"
    if work_choice(carrier) or primary_choice_id(row.get("owner_model") or {}):  # a Follow from before the lead kept it
        return "owner_choice_binds"
    return "routing_rules_keep_local" if keeps_local(work, body["model"], bool(body.get("use_local")), row=row) else ""


def request(task_id: str, body: Mapping, *, source: str = "owner") -> dict:
    """Both the card and a cited tool ask the supervisor to save, then wake the same decision."""
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, write_owner_message
    from supervisor.queue import _task_drive_for_task

    if body.get("action") == "processing":
        result, task = admit_processing(task_id, body)
        wake = f"owner_processing:{task['owner_processing']['request_id']}"
    else:
        result, task, _duplicate = admit(task_id, body, source=source)
        # An extension is checked directly at send time. It must neither replace nor wake a route decision.
        wake = "" if result.pop("_media_only", False) else f"owner_model:{task['owner_model']['request_id']}"
    if wake and result["applied"] == "next_step" and not write_owner_message(
            _task_drive_for_task(task, task_id), "owner_model", task_id, msg_id=wake, kind=KIND_OWNER_MODEL):
        raise ModelActRefused("model_wake_failed", 503)
    return result


def preserve_carrier(existing: Mapping, fields: dict) -> dict:
    """A worker's older task copy cannot replace a host-owned primary or tier decision. The approval a lead the routing
    rules chose runs on (``route_rules.APPROVAL_KEY``) goes with the document's lead. When creating the document, use
    the incoming pair (a Continue carries it from its predecessor); later writes cannot replace or restore the proof."""
    from ouroboros.route_choice import PROCESSING_KEY
    from ouroboros.route_rules import APPROVAL_KEY, LOCAL_KEY, SOURCE, owner_chose

    held = existing.get("metadata") or {}
    carrier = held.get("lead")
    if carrier is not None and isinstance(fields.get("metadata"), dict):
        fields = {**fields, "metadata": {**fields["metadata"], "lead": copy.deepcopy(carrier)}}
    if isinstance(fields.get("metadata"), dict):
        authoritative = held if existing else fields["metadata"]
        proof, lead = authoritative.get(APPROVAL_KEY), route_choice.lead_snapshot(authoritative.get("lead"))
        fields = {**fields, "metadata": {key: value for key, value in fields["metadata"].items() if key != APPROVAL_KEY}}
        if lead and lead["source"] == SOURCE and isinstance(proof, str) and proof:
            fields["metadata"][APPROVAL_KEY] = proof
    if (existing.get("owner_model") or "started_recipient" in held) and isinstance(fields.get("metadata"), dict):
        fields = {**fields, "metadata": {key: value for key, value in fields["metadata"].items() if key != "started_recipient"}}
        if "started_recipient" in held:
            fields["metadata"]["started_recipient"] = copy.deepcopy(held["started_recipient"])
    if (existing.get("owner_processing") or PROCESSING_KEY in held) and isinstance(fields.get("metadata"), dict):
        fields = {**fields, "metadata": {key: value for key, value in fields["metadata"].items() if key != PROCESSING_KEY}}
        if PROCESSING_KEY in held:  # absent after the owner's Default: an older copy cannot bring it back
            fields["metadata"][PROCESSING_KEY] = copy.deepcopy(held[PROCESSING_KEY])
    if existing.get("owner_processing"):
        fields = {**fields, "owner_processing": copy.deepcopy(existing["owner_processing"])}
    if existing.get("owner_model") and isinstance(fields.get("metadata"), dict) and (
            role := (existing.get("metadata") or {}).get("model_role")):
        fields = {**fields, "metadata": {**fields["metadata"], "model_role": role}}
    if control := existing.get("owner_model"):
        fields = {**fields, "owner_model": copy.deepcopy(control)}
        if primary_choice_id(control):
            fields.pop(LOCAL_KEY, None)
            if isinstance(fields.get("metadata"), dict):
                metadata = dict(fields["metadata"])
                owner_chose(metadata)
                fields["metadata"] = metadata
    return fields


def current_primary(ctx: Any, settings: Mapping | None = None) -> dict:
    """Read the primary as at round entry, before any wait-card override, without settling exclusions on the work."""
    from types import SimpleNamespace
    from ouroboros.compatible_profiles import isolate_preview_exclusions

    primary = dict(ctx.primary_route)
    if isinstance(getattr(ctx, "route_choice", None), dict) and (role := route_choice.follows(route_choice.opening_choice(ctx))):
        preview = SimpleNamespace(task_metadata=getattr(ctx, "task_metadata", {}), model_wait_context=SimpleNamespace())
        with route_choice.live_route_scope(read_only_settings=settings):
            isolate_preview_exclusions(preview, ctx, {})
            route_choice.refresh_primary(preview, primary, role)
    return primary


def primary_target(ctx: Any) -> tuple[str, bool, str]:
    """Exact ``(model, use_local, role)`` that ``primary_action`` binds, honoring ``waiter.overrides[role]``."""
    route = current_primary(ctx)
    waiter = getattr(ctx, "model_wait_context", None)
    chosen = ((getattr(waiter, "overrides", None) or {}).get(route["role"]) or {})
    return str(chosen.get("model") or route["model"]), bool(chosen.get("use_local", route["use_local"])), route["role"]


def primary_action(ctx: Any, action: str, *, target: tuple[str, bool, str] | None = None) -> str:
    """The same symbolic return/wait for the mind's tool and the owner's card."""
    from ouroboros.lead_fact import requested_return

    requested_return(ctx)
    route = ctx.primary_route
    waiter = getattr(ctx, "model_wait_context", None)
    chosen = ((getattr(waiter, "overrides", None) or {}).get(route["role"]) or {})
    ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override = target or primary_target(ctx)
    ctx.route_wait_on_primary = action == "wait"
    ctx.route_choice = route_choice.explicit("wait_card") if chosen else route_choice.opening_choice(ctx)
    return (f"primary route {local_lane_label(ctx.active_model_override, ctx.active_use_local_override)}"
            f" (role {route['role']}; if it refuses: "
            f"{'wait for it; once its content filter stops a request, nothing is there to wait for, so this run ends as interrupted, without configured routes' if action == 'wait' else 'configured routes again'})")


def read_current(ctx: Any) -> dict:
    from ouroboros.task_results import load_task_result

    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    task_id = str(getattr(ctx, "task_id", "") or "")
    return (load_task_result(root, task_id, strict=True) or {}) if root and task_id else {}


def waiting_wake(waiter: Any) -> str | None:
    """A refused call yields to a mailed, durable owner act on this work; Settings moves are passive (``route_choice``)."""
    from pathlib import Path
    from ouroboros.owner_mailbox import KIND_OWNER_MODEL, OwnerMailboxPeek, drain_owner_entries
    from ouroboros.store import StoreBusy, acquisition_budget

    ctx = waiter.tool_context
    if ctx is None:
        return None
    seen = set(getattr(ctx, "_loop_mailbox_seen_ids", ()) or ())
    root = Path(waiter.drive_root)
    applied = getattr(ctx, "_owner_model_applied_id", None)
    try:
        stamp = (OwnerMailboxPeek._fingerprint(root, waiter.task_id, waiter.attempt, seen), applied)
        if stamp == getattr(waiter, "_owner_model_mail_stamp", None):
            return None
        status = {}
        entries = drain_owner_entries(root, waiter.task_id, seen, waiter.attempt,
                                      kinds={KIND_OWNER_MODEL}, _read_status=status)
        with acquisition_budget(0):
            control = read_current(ctx).get("owner_model") or {} if entries else {}
    except (OSError, StoreBusy):
        return None  # leave the read owed; contention is not a task control
    if (request_id := control.get("request_id")) and request_id != applied and any(
            entry["msg_id"] == f"owner_model:{request_id}" for entry in entries):
        return "owner_model"
    if status.get("framed_read"):
        waiter._owner_model_mail_stamp = stamp
    return None


def apply_current(ctx: Any) -> bool:
    """Read the latest durable act, never the value or order of a mail entry.

    Prepares the ordinary round handover. Its successful rebind marks the request
    applied, so a checkpoint cannot acknowledge a handover that never happened.
    """
    from ouroboros.lead_fact import CITING, requested_return
    from ouroboros.route_rules import APPROVAL_KEY, SOURCE, owner_chose

    row = read_current(ctx)
    tier_words = _apply_processing(ctx, row)
    control = row.get("owner_model") or {}
    request_id = control.get("request_id")
    applied = getattr(ctx, "_owner_model_applied_id", None)
    if not request_id or request_id == applied:
        # No new primary to hand over; a new tier still reaches the next call, and the mind hears of it.
        if tier_words:
            ctx._route_facts_pending = " ".join(filter(None, [getattr(ctx, "_route_facts_pending", ""), tier_words]))
    if not request_id:
        return False
    replacing = replaces_primary(control, applied)
    if request_id != applied and getattr(ctx, "primary_route", None):
        # The tool batch can checkpoint before this act binds. A later Wait still needs the original departure.
        requested_return(ctx, replacing=replacing)
    row_meta = row.get("metadata") or {}
    raw_lead = row_meta.get("lead")
    carrier = route_choice.lead_snapshot(raw_lead)
    held = ("recipient" if carrier["source"] == "owner" else "owner_recipient"
            if carrier["source"] in route_choice.CITED_LEAD_SOURCES else "") if carrier else ""
    if held and isinstance(raw_lead, Mapping) and isinstance(raw_lead.get(held), Mapping):
        carrier = {**carrier, held: copy.deepcopy(dict(raw_lead[held]))}  # the owner's card, as the document keeps it
    primary = recorded_primary(row)
    model, local, role = primary["model"], primary["use_local"], primary["role"]
    legacy_model = not carrier and bool(str(row_meta.get("model") or "").strip())
    following = role != "lead" and not legacy_model
    ctx.task_metadata = {**(getattr(ctx, "task_metadata", None) or {})}
    ctx.task_metadata.pop("model_role", None)
    if slot := row_meta.get("model_role"):
        ctx.task_metadata["model_role"] = slot
    if carrier:
        ctx.task_metadata["lead"] = carrier
    else:
        ctx.task_metadata.pop("lead", None)
    ctx.task_metadata.pop(APPROVAL_KEY, None)
    if carrier and carrier["source"] == SOURCE and APPROVAL_KEY in row_meta:
        ctx.task_metadata[APPROVAL_KEY] = row_meta[APPROVAL_KEY]
    mine = control.get("own") is True and control.get("action") in _PRIMARY_CHOICES
    if primary_choice_id(control):
        owner_chose(ctx.task_metadata)  # Return/Wait still keep the owner's preceding choice over the rules
    if "started_recipient" in row_meta:
        ctx.task_metadata["started_recipient"] = copy.deepcopy(row_meta["started_recipient"])
    else:
        ctx.task_metadata.pop("started_recipient", None)
    ctx.task_model_override = None if following else model
    ctx.task_use_local_override = None if following else local
    ctx.task_route_source = (carrier["source"] if carrier else "presence") if not following else None
    ctx.primary_route = primary
    ctx._route_binding = None
    if request_id == applied:
        ctx._owner_model_request_id, ctx._owner_model_primary_changed = None, False
        return False
    action = control["action"]
    if replacing:
        ctx._primary_view = None
        waiter = getattr(ctx, "model_wait_context", None)
        if waiter is not None:
            # An older wait-card choice belongs to the primary it replaced.
            waiter.overrides.pop("lead", None)
            waiter.overrides.pop(role, None)
            if isinstance(getattr(waiter, "recipients", None), dict):
                waiter.recipients.pop("lead", None)
                waiter.recipients.pop(role, None)
    changed_primary = action in _PRIMARY_CHOICES
    if changed_primary:
        ctx.route_choice = route_choice.opening_choice(ctx)
        ctx.active_model_override, ctx.active_use_local_override, ctx.active_role_override = model, local, role
        ctx.route_wait_on_primary = False
    else:
        primary_action(ctx, action)
        model, local = ctx.active_model_override, ctx.active_use_local_override
    if ctx.active_model_override != getattr(ctx, "active_model", None):
        # The same durable writer serves the card and the mind's work switch, with a stamped cite or its own.
        by_tool = action == "set" and carrier and carrier["source"] in ("mind", *route_choice.CITED_LEAD_SOURCES)
        ctx._pending_handover_reason = "mind_switch" if by_tool else "owner_model"
    ctx._owner_model_primary_changed = changed_primary
    ctx._owner_model_decided_at = (control.get("receipts") or {}).get(request_id, {}).get("decided_at")
    ctx._owner_model_request_id = request_id
    words = {"follow": "set this work to follow Main", "return": "requested a return to this work's primary",
             "wait": "requested waiting for this work's primary"}.get(action, "set this work's primary")
    told = getattr(ctx, "_owner_processing_notice", "") or ""
    pending = getattr(ctx, "_route_facts_pending", "") or ""
    tier_said = tier_words or (told if told and told in pending else "")  # a tier act told in an earlier drain
    # My ``switch_model`` on my human's word is my act; Follow, Return, Wait and Keep stay theirs over a cited primary.
    citing = CITING.get(carrier["source"]) if action == "set" and carrier else None
    who = "I" if mine or citing else "My human"
    ctx._route_facts_pending = " ".join(filter(None, [
        f"[ROUTE FACTS] {who} {words}{', ' + citing if citing else ''}: {local_lane_label(model, local)}.", tier_said]))
    return True


def primary_bound(ctx: Any, request_id: str) -> None:
    """A successful rebind retires a replaced lead. A retry keeps it until an accepted answer."""
    if getattr(ctx, "_owner_model_primary_changed", False):
        ctx._lead_return_from = ctx._lead_episode = ctx._lead_role = None
    ctx._owner_model_applied_id = request_id
    ctx._owner_model_request_id, ctx._owner_model_primary_changed, ctx._owner_model_decided_at = None, False, None


def _apply_processing(ctx: Any, row: Mapping) -> str:
    """Mirror the durable tier into the task's metadata, which every next call reads; the route facts of a
    tier act not yet applied, else ''. Applying it moves nothing else: no handover, no fallback, no wait."""
    from ouroboros.route_choice import PROCESSING_KEY, processing_snapshot

    carrier = processing_snapshot((row.get("metadata") or {}).get(PROCESSING_KEY))
    metadata = getattr(ctx, "task_metadata", None)
    if not isinstance(metadata, dict) and carrier:
        metadata = ctx.task_metadata = dict(metadata or {})
    # In place: whoever else holds the work's metadata (a deadline written during a round) keeps sharing it.
    if isinstance(metadata, dict):
        if carrier:
            if metadata.get(PROCESSING_KEY) != carrier:
                metadata[PROCESSING_KEY] = carrier
        elif row:  # the stored row has none: neither has the work (an older copy cannot bring one back)
            metadata.pop(PROCESSING_KEY, None)
    request_id = (row.get("owner_processing") or {}).get("request_id")
    if not request_id or request_id == getattr(ctx, "_owner_processing_applied_id", None):
        return ""
    ctx._owner_processing_applied_id = request_id
    tier = carrier.get("tier", "") if carrier else ""
    ctx._owner_processing_notice = (
        f"[ROUTE FACTS] My human set this work's processing tier to {PROCESSING_WORDS[tier]} from its next call;"
        " the route and model are unchanged." if tier else
        "[ROUTE FACTS] My human returned this work's processing tier to the default from its next call;"
        " the route and model are unchanged.")
    return ctx._owner_processing_notice


# The tiers in the words the owner chose them by (the UI's Flex is the stored ``economy``).
PROCESSING_WORDS = {"standard": "Standard", "fast": "Fast", "economy": "Flex (economy)", "ultrafast": "Ultrafast",
                    "": "the default"}


def restore_current(ctx: Any, messages: list | None = None) -> bool:
    """Restore a newer durable primary; report whether it replaced the saved acting route."""
    if apply_current(ctx):
        from ouroboros.loop_routes import working_messages_on_model_switch

        if messages is not None:
            messages[:] = working_messages_on_model_switch(
                messages, ctx.active_model, ctx.active_model_override,
                source_target=(getattr(ctx, "drive_root", None), getattr(ctx, "task_id", "")))
        ctx.active_model, ctx.active_use_local = ctx.active_model_override, ctx.active_use_local_override
        return True
    return False

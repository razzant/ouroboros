"""Bind an original file to the recipient chosen at input acceptance.

The page witness, addressed replies and physical sends use one endpoint and
account-policy identity. This module does not project media or authorize an
upload; the selected transport rechecks what it can carry at dispatch.
"""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Any

log = logging.getLogger(__name__)

ADMITTED_TO_KEY = "admitted_to"  # on a staged copy's manifest row and its transcript reference (``admitted_to``)


def wire_without_media(target: Any, kind: str = "", mime: str = "", *, read: bool = False) -> str:
    """The wire a resolved target actually sends on, named, when it has no form for an original of this kind and MIME
    type (without a ``kind``, for any original); "" when it carries it. ``read``: a private compatible address not yet
    identified is read once (``llm_ollama.is_ollama``), as its first send would read it; otherwise only what is already
    known decides."""
    from ouroboros.vision_image_limits import wire_carries, wire_name

    wire = wire_name(target, read=read)
    return "" if wire_carries(wire, kind, mime) else wire


def target_wire_without_media(model: str, kind: str = "", mime: str = "", *, read: bool = False) -> str:
    from ouroboros.llm_routing import resolve_target

    try:
        return "" if kind == "image" else wire_without_media(resolve_target(model), kind, mime, read=read)
    except Exception:  # unresolved: its destination key is unconfirmed too, so no original goes (``media_route_key``)
        return ""


def media_consent_refusal(model: str, role: str) -> str:
    """Why a server engine's media consent does not cover ``model`` for ``role`` (``remote_recipients.media_refusal``:
    settings only, before an original is read); "" when it does or the route is no server engine's."""
    from ouroboros.llm_routing import resolve_target
    from ouroboros.model_wait import current_model_wait
    from ouroboros.remote_recipients import media_refusal

    try:
        target = resolve_target(model)
    except Exception:  # unresolved: no key either (``media_route_key``)
        return ""
    return media_refusal(target, role, waiter=current_model_wait())


def chosen_media_route(choice: dict, *, read, role: "str | None" = None, account: Any = None) -> "dict | None":
    """Resolve the owner input's room choice once, using the acceptance's settings snapshot. Its key is the account
    policy the work's sends read (``model_slots.task_model_binding``), which the choice's kind decides, never its model
    name: work following Main sends as Main, work started on a chosen model has a lead that sends on Auto
    (``route_choice.new_work_carriers``). ``role``/``account``: another binding (an addressed work's own). A wire
    without a form for originals keeps its key: each send judges its own file."""
    from ouroboros.route_choice import LEAD_ROLE, following_route
    from ouroboros.vision_image_limits import own_lane_without_media

    if choice.get("kind") == "main":
        model, local = following_route("main", read=read)
        role = role or "main"
    elif choice.get("kind") == "model":
        model, local = choice["model"], choice["use_local"]
        role, account = (role, account) if role else (LEAD_ROLE, "")
    else:
        return None
    if lane := own_lane_without_media(model, local):
        return {"none": f"our {lane} lane does not carry an original"}
    return {"model": model, "key": key} if (key := media_route_key(model, role=role, account=account)) else None


def media_recipient_witness(pin: Any) -> str:
    """An opaque word for one confirmed recipient (``chosen_media_route``'s model and destination key): the page shows
    it beside the model and returns it at Send; neither an address nor a key can be read back from it."""
    if not isinstance(pin, dict) or not pin.get("key"):
        return ""
    said = json.dumps(["media-recipient", str(pin.get("model") or ""), str(pin["key"])], separators=(",", ":"))
    return hashlib.sha256(said.encode("utf-8")).hexdigest()[:24]


def admitted_to(pin: Any) -> dict:
    """What a staged copy keeps by value of its own file's acceptance: an opaque word for the destination the owner's
    Send confirmed, or ``none`` where it confirmed none for whoever holds the copy: a Reply's original stays with the
    one work it addressed. No field without a record. The word sends nothing (``view_media.owner_original``); a frame
    or a page cut from the copy is a picture and never asks for it."""
    if not isinstance(pin, dict) or not pin:
        return {}
    word = "" if pin.get("task_id") else media_recipient_witness({"key": pin.get("key")})
    return {ADMITTED_TO_KEY: word or "none"}


def row_admitted_to(row: Any) -> dict:
    """``admitted_to`` for the files of one held owner row. A card's answer row, and a late answer's recorded without a
    recipient of its own, keep their acceptance in the winner."""
    from ouroboros.quiz_input_facts import late_answer_ref

    row = row if isinstance(row, dict) else {}
    held = row.get("quiz") if row.get("type") == "quiz_answer" else row
    winner = ((late_answer_ref(row.get("late_answer")) or {}).get("answer_snapshot") or {}).get("quiz") or {}
    return admitted_to((held or {}).get("_attachment_route") or winner.get("_attachment_route"))


def chosen_vision_recipient(ctx: Any, requested: str = "", *, kind: str = "", mime: str = "") -> "tuple[dict, str]":
    """``(recipient, refusal)``: the one analyzer the owner chose (``vision_media.media_route``) and its destination
    (endpoint, key or account) from one settings reading, before a file is read or sent: ``model``, ``basis``, ``key``,
    and ``account`` when a wait's choice binds Vision (explicit Auto as well as a pin)."""
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import live_route_scope
    from ouroboros.tools.vision_media import media_route

    chosen: dict = {}
    try:
        with live_route_scope():
            chosen["model"], chosen["basis"], why = media_route(ctx, requested, kind=kind, mime=mime)
            wait = current_model_wait()  # Vision's own account policy, as its send reads it (a wait's choice too)
            overrides = wait.overrides if wait else {}
            if chosen["model"]:
                account = route_binding(chosen["model"], False, "vision", overrides=overrides)[2]
                if "vision" in overrides:
                    chosen["account"] = account
                elif not str(requested or "").strip():
                    from ouroboros.compatible_profiles import (
                        _rewrap_pin, _same_route_dest, carried_excluded_pin, exclusion_stands, settings_pin,
                    )
                    from ouroboros.provider_models import provider_for_model
                    from ouroboros.route_choice import _slot_role_binding

                    slot = _slot_role_binding("vision")
                    if (slot and _same_route_dest(slot, (chosen["model"], False))
                            and provider_for_model(chosen["model"], use_local=False) == "claudexor"):
                        carried = (carried_excluded_pin(getattr(wait, "tool_context", None), "vision",
                                                        (chosen["model"], False), acting=False)
                                   if wait is not None else None)
                        if carried is not None and exclusion_stands(carried, "vision"):
                            account = str(carried)
                            chosen["account"] = (
                                _rewrap_pin(carried, carried.ignored_slot, follow=True)
                                if not getattr(carried, "follow_settings", True) else carried
                            )
                        else:
                            chosen["account"] = settings_pin(
                                account, (chosen["model"], False, account),
                                restore_none=True, follow_settings=True, acting_pin=False)
                chosen["key"] = media_route_key(chosen["model"], role="vision", account=account)
    except Exception as exc:
        return chosen, f"the chosen Vision route could not be read ({type(exc).__name__})"
    if not why and not chosen["key"]:
        why = f"the connection of {chosen['model']} ({chosen['basis']}) could not be confirmed"
    return chosen, why


def recipient_witnesses(routes: Any) -> dict:
    """``{"<model>|<0|1>|<kind>": witness}`` for the routes a page may show, read in one settings snapshot
    (``route_choice.live_route_scope``). ``kind`` is the shown choice's: ``main`` for Main's route as the work following
    it sends, ``model`` for a chosen model as the work it starts sends (``chosen_media_route``). Each word names one
    recipient, so a kind changed between this read and Send withholds the original. The bare ``"<model>|<0|1>"`` of a
    page that names no kind is there only while that name has one recipient here; a route with no confirmed recipient
    has no entry."""
    from ouroboros.route_choice import live_route_scope

    out: dict = {}
    seen: dict = {}
    resolved = set()
    with live_route_scope():
        for route in routes:
            if not isinstance(route, dict) or not route.get("model"):
                continue
            model, local, kind = str(route["model"]), bool(route.get("use_local")), (
                "model" if route.get("kind") == "model" else "main")
            route_id = (model, local, kind)
            if route_id in resolved:
                continue
            resolved.add(route_id)
            try:
                pin = chosen_media_route({"kind": "model", "model": model, "use_local": local}, read=None,
                                         **({} if kind == "model" else {"role": "main"}))
            except Exception:
                pin = None
            if witness := media_recipient_witness(pin):
                out[f"{model}|{int(local)}|{kind}"] = witness
                seen.setdefault(f"{model}|{int(local)}", set()).add(witness)
    return {**out, **{label: next(iter(words)) for label, words in seen.items() if len(words) == 1}}


def own_recipient(choice: Any) -> dict:
    """``{"media_recipients": {"<model>|<0|1>|model": witness}}`` for an answer about one chat alone (a Project's own read,
    the reply to a model save): a state body names no recipient of a room it does not list. ``{}`` for a chat with no
    model of its own, an unconfirmed recipient or an unreadable one; never a name's bare word, which other routes share."""
    if not isinstance(choice, dict) or choice.get("kind") != "model":
        return {}
    try:
        words = {label: word for label, word in recipient_witnesses([choice]).items() if label.endswith("|model")}
    except Exception:  # the read or the committed save still answers
        log.warning("media recipient witness unavailable", exc_info=True)
        return {}
    return {"media_recipients": words} if words else {}


def media_uploads(refs: Any, data_dir: Any) -> bool:
    """Whether accepted upload refs hold a video, audio or PDF original: the kind the store measured, or for a ref its
    view keeps a ``file`` (an AVI or Matroska container), what the stored file's bytes prove
    (``chat_uploads.stored_original``), so a local cut of it keeps the recipient its Send chose."""
    from ouroboros.chat_uploads import stored_original

    return any(isinstance(ref, dict) and ref.get("upload") and (
        ref.get("kind") in ("video", "audio") or ref.get("mime") == "application/pdf"
        or ref.get("kind") == "file" and stored_original(ref, data_dir)[1] in ("video", "audio"))
        for ref in (refs if isinstance(refs, list) else []))


def addressed_media_route(task: dict, task_id: str, refs: Any, data_dir: Any) -> "dict | None":
    """An addressed Reply's original goes to the work's recorded primary, for that physical work alone.

    Read its current task document once, only for an original. A queue carrier is not a routing decision; a ruled
    lead also needs the recipient approval it was chosen with. The document and settings are read off the mail lock.
    The account is read against the route the work sends on: one pinned on another source or engine refuses the file,
    as it refuses that send. An unconfirmed original still has a reference (and the Reply still has its words)."""
    if not media_uploads(refs, data_dir):
        return None
    from ouroboros import route_choice, route_rules, routing_policy, task_store
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import route_binding, task_model_binding
    from ouroboros.usage_admission import task_route
    from ouroboros.usage_origin import payer_root

    unconfirmed = {"task_id": task_id, "none": "the addressed work's route could not be confirmed when it was sent"}
    try:
        row = task_store.read_document(payer_root(task, data_dir), task_id) or {}
        held = row.get("metadata") or {}
        metadata = {**(task.get("metadata") or {}), **held}
        result = row.get(route_rules.RESULT_KEY) or {}
        intent = route_rules.intent(metadata)
        status, steered = result.get("status"), route_rules.owner_act(row)
        kept_here = not steered and (row.get(route_rules.LOCAL_KEY) is True or (intent or {}).get("local_only"))
        if not steered and (row.get(route_rules.HALT_KEY) or (
                intent is not None and (status not in route_rules.STATUSES or not result.get("model")))):
            return {"task_id": task_id, "none": "the addressed work had no settled routing recipient when it was sent"}
        lead = route_choice.lead_snapshot(metadata.get(route_choice.LEAD_KEY))
        selected = status in ("selected", "default")
        ruled = lead is not None and lead["source"] == route_rules.SOURCE
        with route_choice.live_route_scope() as read:
            if route_choice.route_settings_view() is None:
                return unconfirmed  # the ingress's earlier read does not prove this route's snapshot
            if ruled or (selected and not steered and (lead or {}).get("source") != "mind"):  # my own choice left the ruled one
                approval = held.get(route_rules.APPROVAL_KEY)
                if (not approval or not ruled or not selected or lead["model"] != result.get("model")
                        or lead != route_choice.lead_snapshot(held.get(route_choice.LEAD_KEY))
                        or routing_policy.lead_approval(lead) != approval):
                    return unconfirmed
            routed_task = {**task, "metadata": metadata, "task_metadata": metadata}
            model, local, _tier, _web = task_route(routed_task)
            if kept_here and not local:  # a prohibition, unlike a recipient nobody could name
                return {"task_id": task_id, "none": "the addressed work's routing rules keep it on this computer"}
            role, account = task_model_binding(routed_task, send_route=(model, local))
            if account is None:  # the role's own live pin (``media_route_key`` alone would lose its refusal)
                account = route_binding(model, local, role)[2]
            pin = chosen_media_route({"kind": "model", "model": model, "use_local": local}, read=read,
                                     role=role or "main", account=account)
    except ConnectionUnavailable as refused:
        if refused.reason.startswith("account_pinned_on_another_"):
            return {"task_id": task_id, "none": "the addressed work's pinned account was on another source or engine "
                                                "than its model when it was sent"}
        return unconfirmed
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, AttributeError):
        return unconfirmed
    return {**pin, "task_id": task_id} if pin else unconfirmed


def media_route_key(model: str, target: Any = None, *, role: str = "main", account: Any = None) -> str:
    """A concrete API destination or no key; unlike an image refusal cannot fall back to a model name. The account is
    the one its client sends as (``credential_refusal.target_account``): a direct OpenAI key under another organization
    or project is another recipient. A Claudexor route is its engine (connection and configured address), source,
    model and the account policy a send of ``role`` reads (``llm_claudexor_inputs.input_route``; ``account``: its
    override): a pin is its own recipient, Auto stays the engine's choice."""
    from ouroboros.credential_refusal import target_account
    from ouroboros.llm_routing import resolve_target
    from ouroboros.vision_routing import image_route_scope

    try:
        target = resolve_target(model) if target is None else target
        if target.get("provider") == "claudexor":
            from ouroboros.llm_claudexor_inputs import input_route

            said = ["claudexor", *(str(target.get(name) or "") for name in ("connection", "_density_engine", "source",
                    "resolved_model")), input_route(model, model_role=role, model_account_override=account).account]
            return "claudexor|" + hashlib.sha256(json.dumps(said).encode()).hexdigest()[:24]
        scope = image_route_scope(target, catalog=False)
        # A key, or an endpoint configured without one (its no-auth setting, ``llm_routing._kind_target``).
        if scope and (target.get("api_key") or target.get("keyless")) and not str(target.get("connection_document", "")).startswith("unproven:"):
            identity = (target_account(target), target.get("base_url"), target.get("default_headers") or {})
            account = hashlib.sha256(json.dumps(identity, sort_keys=True, default=str).encode()).hexdigest()[:24]
            return "|".join((scope, account, str(target.get("connection") or ""), str(target.get("dispatch_account") or ""),
                             str(target.get("resolved_model") or model)))
    except (OSError, ValueError, RuntimeError):
        pass
    return ""

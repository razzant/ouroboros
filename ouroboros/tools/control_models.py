"""Cited model choices: local suggestions and the existing work, room, new-work and Main writers."""
from __future__ import annotations

import hashlib
import json
import time
import uuid
from typing import NamedTuple

from ouroboros.composer_cognition import (
    main_chat_choice, model_choice_binds, new_room_choice, normalize_model_choice, ordinary_model_choice,
    project_model_choice, read_room,
)
from ouroboros.model_slots import local_lane_label
from ouroboros.tool_access_paths import canonical_data_root
from ouroboros.tools.tool_result import ToolResult, publish_no_effect, _publish_tool_result


def refuse(ctx, text: str) -> str:
    return publish_no_effect(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=text))


class SwitchOutcome(NamedTuple):
    """What one cited switch did to its own target, carried as a value and never read back from its text.

    ``applied``: the durable writer, or the supervisor for this work's primary, confirmed the choice;
    ``requested``: this work's primary change was emitted and its outcome is not yet confirmed; ``refused``:
    nothing changed; ``unconfirmed``: the writer failed and whether it wrote is unknown. ``model`` and
    ``use_local`` name the resolved target of an applied or requested choice."""

    text: str
    state: str
    model: str = ""
    use_local: bool = False


def cyber_pro(ctx) -> bool:
    from ouroboros.config import get_runtime_mode
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.runtime_mode_policy import mode_has_unrestricted_agency

    return mode_has_unrestricted_agency(effective_runtime_mode(get_runtime_mode(), ctx.task_metadata or {}))


def _local_model_name() -> str:
    """The configured local model's own name, the one id with no route of its own (``""`` when none is set)."""
    from ouroboros.settings_integrity import runtime_setting

    local = runtime_setting("LOCAL_MODEL_FILENAME", "") or runtime_setting("LOCAL_MODEL_SOURCE", "")
    return local.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]


def known_models() -> list[dict]:
    """Configured routes and dated host observations; no provider, engine or HTTP call."""
    from ouroboros.config import get_fallback_models
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents
    from ouroboros.llm_capability_policy import recorded_openrouter_catalog
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS
    from ouroboros.openrouter_attribution import is_public_openrouter_api, openrouter_connection_base_url
    from ouroboros.provider_connections import configured_connections
    from ouroboros.provider_models import route_on_connection
    from ouroboros.route_choice import box_checked, following_route
    from ouroboros.route_spec import ROUTE_KIND_API_MODEL
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS
    from ouroboros.settings_integrity import SettingsDocumentUnknown, runtime_catalog_settings, runtime_setting

    # A role's Local box chooses that role's lane, never what its id names: the local lane runs the one configured
    # model whatever id a role keeps. So a role's row is the route its id names (an id stored with its `` (local)``
    # label keeps it, as catalog rows do, but under an unchecked box the label is a network id's own text), and the
    # lane is the configured local model's own row, the one id with no route of its own. A slot without a box names
    # its lane by its label; an empty one follows a role listed here. Rows suggest; which lane a typed id takes is
    # ``resolve_model``'s rule.
    chain_local = box_checked(runtime_setting("USE_LOCAL_FALLBACK", ""), typed=True)
    texts = [following_route(role) if f"USE_LOCAL_{role.upper()}" in SETTINGS_DEFAULTS
             else (runtime_setting(key, ""), True) for role, key in MODEL_ROLE_SETTINGS.items() if role != "fallback"]
    rows = {}
    for model, local in [*texts, *((model, chain_local) for model in get_fallback_models())]:
        try:
            choice = normalize_model_choice({"kind": "model", "model": model,
                                             **({} if local else {"use_local": False})})
        except ValueError:
            continue
        rows.setdefault((choice["model"], choice["use_local"]), {
            "model": choice["model"], "use_local": choice["use_local"], "source": "local configuration"})
    if name := _local_model_name():
        rows.setdefault((name, True), {"model": name, "use_local": True, "source": "local configuration"})
    try:
        raw = runtime_catalog_settings().get(SUBAGENTS_SETTING)
        roster = parse_configured_subagents(raw) if raw else None
    except (ValueError, SettingsDocumentUnknown):
        roster = None  # A broken or unknown roster cannot hide other known routes or deny an exact id.
    for row in roster.items if roster else ():
        if row.route.kind == ROUTE_KIND_API_MODEL:
            try:
                choice = normalize_model_choice({"kind": "model", "model": row.route.target_id})
            except ValueError:
                continue
            rows.setdefault((choice["model"], choice["use_local"]), {
                "model": choice["model"], "use_local": choice["use_local"],
                "source": "configured review-pool row" if row.review_eligible else "configured subagent row"})
    connections = [name for kind, name in configured_connections()
                   if kind == "openrouter" and is_public_openrouter_api(openrouter_connection_base_url(name))]
    if connections:
        models, observed = recorded_openrouter_catalog()
        source = "host's cached OpenRouter catalogue (" + (f"observed {observed}" if observed else "date unavailable") + ")"
        for name in connections:
            for model in models:
                if model:
                    route = route_on_connection(model, "openrouter", name)
                    rows.setdefault((route, False), {"model": route, "use_local": False, "source": source})
    return list(rows.values())


UNLISTED = ("Model id not verified: used as typed. Local configuration and available host-cached catalogues only; "
            "no live catalog check.")


def resolve_model(model: str, *, model_as_typed: bool = False) -> tuple[dict, str]:
    """Known ids pass; suggestions ask for a choice or explicit use of the typed id.

    The chooser searches every query word in a row's route/locality text. A dated
    catalogue is a source of suggestions, not an admission or freshness claim.
    """
    model = str(model or "").strip()
    if not isinstance(model_as_typed, bool):
        raise ValueError("model_as_typed must be a boolean.")
    if model.lower() in {"main", "light"}:
        from ouroboros.route_choice import following_route

        routes = [f"{role.title()}: {local_lane_label(*following_route(role))}" for role in ("main", "light")]
        raise ValueError("Main and Light are roles, not model ids. " + "; ".join(routes)
                         + ". Moving this task between their current routes needs no cite: pass the route to switch_model without owner_words.")
    choice = normalize_model_choice({"kind": "model", "model": model})
    try:
        rows = known_models()
    except (OSError, ValueError, RuntimeError):
        rows = []
    try:
        lane = _local_model_name()
    except (OSError, ValueError, RuntimeError):
        lane = ""
    # The local lane runs the one configured local model whatever id a row keeps on it, so only the caller's own
    # `` (local)`` label or that model's own name chooses it. A catalog row's label (a role's Local box the factory and
    # legacy rows write into its id, or a configured row's) is that row's lane, never the locality of the id named; a
    # subscription with the label stays refused (``normalize_model_choice``).
    exact = [row for row in rows if row["model"] == choice["model"]]
    choice = normalize_model_choice({**choice, "use_local": choice["use_local"] or choice["model"] == lane})
    if exact:
        return choice, f"Route found in {exact[0].get('source', 'local configuration')}; no live catalog check."
    words = model.lower().split()
    matches = [row for row in rows if all(word in (row["model"] + (" local" if row["use_local"] else "")).lower()
                                                for word in words)]
    if matches:
        matches.sort(key=lambda row: (
            not row["model"].rsplit("::", 1)[-1].rsplit("/", 1)[-1].lower().startswith(tuple(words)),
            row["model"].lower(), row["use_local"]))
        candidates = list(dict.fromkeys(f"{local_lane_label(row['model'], row['use_local'])} "
                                        f"[{row.get('source', 'local configuration')}]" for row in matches[:12]))
        more = f"\n{len(matches) - 12} more matched; use a more specific name." if len(matches) > 12 else ""
        suggestions = "Matching known routes:\n- " + "\n- ".join(candidates) + more
        if model_as_typed:
            return choice, "Model id not verified: used as typed. " + suggestions + "\nNo live catalog check."
        raise ValueError("Model id is not verified. " + suggestions
                         + "\nPass an exact known route or model_as_typed=true to use this id as typed. No live catalog check.")
    return choice, UNLISTED


def _cited_choice(basis):
    return {"source": "owner_press" if basis["source"] == "owner_press" else "owner_words", "cited": basis["cited"]}


def own_choice_refusal(ctx) -> str:
    """Why this work may not take a model by my own decision (``switch_model(primary="set")``), "" where it may: in
    Cyber Pro alone, marked as mine on its card (the owner's decision of 21 December 2026), and never over the model my
    human chose for this very work."""
    from ouroboros.lead_fact import attempt_source
    from ouroboros.owner_model import work_choice
    from ouroboros.route_choice import BINDING_REFUSAL, lead_snapshot

    if not cyber_pro(ctx):
        return ("primary='set' is my own choice of this work's model, and only Cyber Pro allows it. Here cite your human's "
                "words, press or its row address in owner_words, or pass Main's or Light's model without primary.")
    picked = getattr(getattr(ctx, "model_wait_context", None), "overrides", None) or {}  # their picks on this work's wait cards:
    choice = getattr(ctx, "route_choice", None) or {}
    theirs = (work_choice(lead_snapshot((getattr(ctx, "task_metadata", None) or {}).get("lead")))
              or (getattr(ctx, "primary_route", None) or {}).get("role") in picked  # one for the primary, or one acting now
              or "wait_card" in (choice.get("source"), attempt_source(choice)))
    return BINDING_REFUSAL.format(where="this work") if theirs else ""


def beyond_main_and_light(asked: str = "") -> str:
    """``switch_model``'s answer to a call that names no model, or one (``asked``) that a bare call does not take: Main's
    and Light's names are what such a call reaches, never the whole list. It names the roads to every other model and
    grants none: whether this very work may take one is answered by the call that takes it."""
    from ouroboros.provider_connections import configured_connections
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route

    near = ", ".join(dict.fromkeys(local_lane_label(*following_route(role)) for role in ("main", "light")))
    roads = ("Your choice of another model binds like your human's if you cite their words or press in owner_words "
             "(scope='work' for this work, 'room' for its room, 'new' or 'main'). Cyber Pro also allows uncited "
             "primary='set'. Each call checks permission.")
    if not asked:
        return (f"A call without anyone's word moves this work between the models of Main and Light: {near}. Pass model and/or "
                "effort to switch, or primary='return'/'wait' to go back to this turn's primary route. These are not all it can "
                f"run on. {roads} Part of a name lists the known routes that match it.")
    try:
        choice, found = resolve_model(asked)
        route = parse_model_route(choice["model"], use_local=choice["use_local"])
        if found == UNLISTED:
            found = "No list of this host names that id, which says nothing against it."
        if route.kind not in ("local", "claudexor") and (route.kind, route.connection) not in configured_connections():
            found += f" No {route.kind} connection serves here now: Settings → Accounts and keys adds one."
    except ValueError as exc:  # a role's name, or words that known routes match
        found = str(exc)
    return f"Nothing was switched: a call without anyone's word takes only {near}. {roads} {found}"


def _new_room_choice(ctx, choice: dict, scope: str, cited: bool) -> tuple[dict, str]:
    """``(event fields, reply words)`` for a room the start would register. It begins on the work's model, unless the
    start keeps that to the work (``scope`` ``work``) or this caller may not set a room's model as
    ``switch_model(scope="room")`` may. The cited choice binds the new room only if the start names that scope
    (``new_room``): words for the work choose nothing for later work in it."""
    from ouroboros.consciousness_authority import observe_argument_refusal
    from ouroboros.lead_fact import is_integrating_focus

    ordinary = "a room this start creates begins on the model new rooms get."
    if scope == "work":
        return {}, f"Only this work takes this model: {ordinary}"
    if not is_integrating_focus(ctx) or observe_argument_refusal(
            getattr(ctx, "task_metadata", None) or {}, "switch_model", {"scope": "room"}):
        return {}, f"Only this work takes this model: you may not set a room's model here, so {ordinary}"
    chosen = cited and scope == "new_room"
    return ({"room_choice": {"model_choice": choice, **({} if chosen else {"model_choice_copied": True})}},
            "If this start creates the room, " + ("your cited choice binds the room too" if chosen else
                                                  "the room starts on this model without a binding choice")
            + "; a room registered meanwhile keeps its own.")


def start_choice(ctx, model: str, basis: dict | None, project_id: str, *, model_as_typed: bool = False,
                 model_scope: str = "", private: bool = False, mine: bool = False, owner_basis: dict | None = None,
                 presence_carrier: bool = False) -> tuple[dict, str]:
    """``(the start's event metadata, reply words)`` of the model a start names for its destination ``project_id``: the
    room it will live in, which may not exist yet (the start registers it then); ``ValueError`` refuses the start.
    ``model_scope`` says what the model is for where the start creates that room (``_new_room_choice``); no start gives
    a model to a room that exists. An inactive Project is no destination and no new room."""
    if model_scope not in (None, "", "work", "new_room"):
        raise ValueError("model_scope must be 'work', 'new_room' or empty. Nothing was scheduled.")
    if model_scope and not model:
        raise ValueError("model_scope says what the named model is for: name model too, or omit both. Nothing was scheduled.")
    # A start from a Presence carrier that is not the owner's private one speaks for that place: its conversation goes
    # with the work, so consciousness' consent must stand where it runs too, on a model of its own or on Main's.
    place = bool(presence_carrier) and not private
    from ouroboros.consciousness_authority import WORK_KIND_CONSCIOUSNESS, is_consciousness_origin
    from ouroboros.remote_recipients import work_choice_refusal
    from ouroboros.route_choice import BINDING_REFUSAL, following_route
    eff_pid = "" if presence_carrier and "capability_ceiling" in (getattr(ctx, "task_contract", {}) or {}) else project_id
    meta = getattr(ctx, "task_metadata", None) or {}
    caller_cons = is_consciousness_origin(meta) or meta.get("work_kind") == WORK_KIND_CONSCIOUSNESS
    is_cons = (bool(mine) and not private) or (not private and caller_cons and not (isinstance(owner_basis, dict) and owner_basis.get("basis") == "cited"))
    if not model and not place:  # routing rules for owner work do not pass to the mind's own starts
        from ouroboros.route_rules import start_intent
        return ({}, "") if is_cons else start_intent(ctx, project_id)
    if not model:  # its Project's ordinary model (a new one's, as it will begin), else Main's, wherever Main runs now
        def refused(model, use_local):
            return work_choice_refusal(canonical_data_root(ctx), "", model, use_local, project_id=eff_pid,
                                       consciousness=is_cons, place=True)
        try:
            room = read_room(canonical_data_root(ctx), eff_pid, unregistered=True)
        except (OSError, ValueError):
            room = None  # closed or unread: admission answers for it
        choice = ordinary_model_choice(project_model_choice(room or new_room_choice())) if room is not None else {}
        own = choice.get("kind") == "model"
        if own and not refused(choice["model"], choice["use_local"]):
            return {}, ""
        if refusal := refused(*following_route("main")):
            raise ValueError(refusal)
        return ({"lead": {"source": "main"}}, "That Project's model runs on a server engine not confirmed or not available for work "
                "from a messenger: this work runs on Main's model.") if own else ({}, "")
    if not basis and not cyber_pro(ctx):
        raise ValueError("Nothing was scheduled. Outside Cyber Pro your model choice requires owner_words (your human's "
                         "exact words, the label they pressed or the row address of either). Omit model to use the room's.")
    choice, note = resolve_model(model, model_as_typed=model_as_typed)
    if refusal := work_choice_refusal(canonical_data_root(ctx), "", choice["model"], choice["use_local"],
                                      project_id=eff_pid, consciousness=is_cons, place=place, main_chat=not place):
        raise ValueError(refusal)
    lead = {**(_cited_choice(basis) if basis else {"source": "mind"}), "model": choice["model"], "use_local": choice["use_local"]}
    try:  # the same room for binding as for consent; ``{}`` is one this start registers: nothing there binds yet
        project = read_room(canonical_data_root(ctx), eff_pid, unregistered=True)
    except OSError as exc:  # neither a room nor its absence is known
        raise ValueError(f"The project registry cannot be read now ({type(exc).__name__}): whether room {eff_pid!r} "
                         "exists is unknown. Nothing was scheduled.") from exc
    if project is not None and not project:
        room_choice, words = _new_room_choice(ctx, choice, model_scope, bool(basis))
        return {"lead": lead, **room_choice}, f"{note} {words}"
    if project is not None:
        note += (f" Room {eff_pid!r} exists and its own choice stays, whatever this work takes: "
                 f"switch_model(scope='room', project_id={eff_pid!r}) is what changes it.")
    elif model_scope == "new_room":
        note += " This start creates no room: the model is this work's alone."
    if basis:
        return {"lead": lead}, note
    # Without a room the work starts in the Main chat. A model saved for that chat is my human's own choice there
    # (never a copy, and never Main the role's model): it binds like a room's. A Main chat that follows Main binds
    # nothing, as before.
    room = project_model_choice(project) if project is not None else main_chat_choice()["model_choice"]
    chosen = model_choice_binds(project) if project is not None else room["kind"] == "model"
    if room["kind"] == "model" and (room["model"], room["use_local"]) == (choice["model"], choice["use_local"]):
        return {"lead": {"source": "room", "model": room["model"], "use_local": room["use_local"],
                         **({} if chosen else {"copied": True})}}, note
    if chosen or room["kind"] == "rules":  # their routing rules bind as their model does; one it only began with not
        where = "this room" if project is not None else "the Main chat"
        raise ValueError(BINDING_REFUSAL.format(where=where))  # a room's again at admission, Main chat's here only
    return {"lead": lead}, note


LOCAL_ONLY_REFUSAL = ("This work's routing rules keep it on this computer: only your human's own model choice for it "
                      "sends it to a model elsewhere. Nothing was switched.")


def tactical_switch_refusal(ctx, model: str, use_local: bool, *, role: str = "") -> str:
    """Refusal of this work's own switch ("" when allowed). An ordinary switch and Return judge the same actual role:
    the one this turn's calls run in, its primary's (``owner_model.primary_target``); with no recorded primary, ``lead``.
    Only Return/Wait supply an explicit role and can use the rules' approval of that exact primary."""
    from ouroboros.remote_recipients import work_choice_refusal
    from ouroboros.route_rules import keeps_local

    if keeps_local(ctx, model, use_local):  # local-only routing rules: the cloud only by my human's own choice
        return LOCAL_ONLY_REFUSAL
    primary = getattr(ctx, "primary_route", None)
    check_role = role or (str(primary.get("role") or "") if isinstance(primary, dict) else "")
    meta = getattr(ctx, "task_metadata", None) or {}
    tid = str(getattr(ctx, "task_id", "") or "")
    root = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    rtid = str(getattr(ctx, "root_task_id", "") or meta.get("root_task_id") or "")
    refusal = work_choice_refusal(root, tid, model, use_local, str(meta.get("usage_category") or ""), own=True,
                                  role=check_role, waiter=getattr(ctx, "model_wait_context", None), use_rules=bool(role),
                                  task={"id": tid, "root_task_id": rtid, "metadata": meta} if tid or meta else None)
    return refusal or _subscription_switch_refusal(ctx, model, use_local, check_role)


def _subscription_switch_refusal(ctx, model: str, use_local: bool, role: str) -> str:
    """Check the proposed fit's account, without probing or dispatching the model."""
    from ouroboros.capability_evidence import model_account_options
    from ouroboros.config import runtime_settings
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import task_model_binding, task_model_role
    from ouroboros.provider_models import provider_for_model
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    if provider_for_model(model, use_local=use_local) != "claudexor":
        return ""
    settings, _, _ = apply_runtime_provider_defaults(runtime_settings())
    task = {"model_role": role, "task_metadata": ctx.task_metadata}
    plan = getattr(ctx, "context_fit_plan", None)
    overrides = getattr(getattr(ctx, "model_wait_context", None), "overrides", None) or {}
    card = overrides.get(role or task_model_role(task, context_fit_plan=plan)) or {}
    hint = " Check the model and account in Settings → Models. Nothing was switched."
    if card.get("model_account_override") is not None and (
            card.get("model"), bool(card.get("use_local"))) != (model, use_local):
        return "The explicit subscription account choice belongs to a different route." + hint
    try:
        role, account = task_model_binding(task, context_fit_plan=plan, overrides=overrides,
                                           send_route=(model, use_local), settings=settings)
        model_account_options(model, role=role, credential_profile_id=account, settings=settings)
    except ConnectionUnavailable as exc:
        return f"The selected subscription route cannot use this role's account ({exc.reason.replace('_', ' ')})." + hint
    return ""


def request_work_model(ctx, choice: dict) -> SwitchOutcome:
    """The worker emits; only the supervisor's durable writer can change the primary."""
    from ouroboros.tools.control_events import _emit_control_event, _PROMOTE_CONFIRM_TIMEOUT_SEC, _PROMOTE_CONFIRM_POLL_SEC
    from ouroboros.tool_call_log import current_tool_call_id
    from ouroboros.task_results import load_task_result
    from ouroboros.lead_fact import CITING
    from ouroboros.owner_model import apply_current, eligibility
    from ouroboros.owner_mailbox import drain_owner_entries, KIND_TASK_MESSAGE
    from ouroboros.settings_tier_boot import CODE as PROCESSING_PENDING

    actor = str(ctx.task_id or "")
    stored = load_task_result(canonical_data_root(ctx), actor)
    target = {"model": choice["model"], "use_local": choice["use_local"]}
    if not stored or eligibility(stored):
        return SwitchOutcome(refuse(ctx, "This work has no eligible durable root for a primary change."), "refused")
    call_id = current_tool_call_id() or uuid.uuid4().hex
    nonce = hashlib.sha256(json.dumps([actor, "switch_model", call_id]).encode()).hexdigest()
    event = {"type": "mind_task_control", "action": "switch_model", "task_id": actor,
             "actor_task_id": actor, "action_nonce": nonce, "model": choice["model"],
             "use_local": choice["use_local"], "cited": choice.get("cited", ""), "cited_source": choice["source"],
             "reason": "I chose this work's primary" + (f", {CITING[choice['source']]}." if choice["source"] in CITING else ".")}
    mode = _emit_control_event(ctx, event)
    if mode == "serialization_failed":
        return SwitchOutcome(refuse(ctx, "Model request was not emitted. The primary has not changed."), "refused")
    deadline = time.monotonic() + (_PROMOTE_CONFIRM_TIMEOUT_SEC if mode == "live" else 0)
    while True:
        entries = drain_owner_entries(canonical_data_root(ctx), actor, include_acknowledged=True,
                                      kinds={KIND_TASK_MESSAGE})
        for entry in entries:
            if entry.get("msg_id") != "mind-control:" + nonce:
                continue
            outcome = json.loads(entry["text"])["outcome"]
            text = json.dumps(outcome, ensure_ascii=False)
            if not outcome.get("ok"):
                failure = ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=text)
                if outcome.get("error") == PROCESSING_PENDING and outcome.get("saved") is False:
                    return SwitchOutcome(publish_no_effect(ctx, failure), "refused")
                # A failed wake or queue publication may follow the durable primary write.
                return SwitchOutcome(_publish_tool_result(ctx, failure), "unconfirmed")
            apply_current(ctx)
            return SwitchOutcome(text, "applied", **target)
        if time.monotonic() >= deadline:
            return SwitchOutcome(json.dumps({
                "ok": True, "status": "requested", "action_nonce": nonce,
                "note": "Primary change requested; not yet confirmed. The supervisor's outcome arrives in your task mailbox."}),
                "requested", **target)
        time.sleep(_PROMOTE_CONFIRM_POLL_SEC)


def cited_switch(ctx, *, model: str, owner_words: str, scope: str, project_id: object, effort: str = "",
                 model_as_typed: bool = False, match_model: str = "") -> str:
    """The tool reply of ``cited_switch_outcome``."""
    return cited_switch_outcome(ctx, model=model, owner_words=owner_words, scope=scope, project_id=project_id,
                                effort=effort, model_as_typed=model_as_typed, match_model=match_model).text


def own_switch_outcome(ctx, **asked) -> SwitchOutcome:
    """``switch_model(model=…, primary="set")``: this work's primary by my own decision, through the cited choice's writer."""
    return cited_switch_outcome(ctx, **asked, own=True)


def cited_switch_outcome(ctx, *, model: str, owner_words: str, scope: str, project_id: object, effort: str = "",
                         model_as_typed: bool = False, match_model: str = "", own: bool = False) -> SwitchOutcome:
    """Only an integrating focus can carry the owner's room, new-work or Main choice.

    ``own``: this work's primary by my own decision (``own_choice_refusal``), through the same writer.
    ``new`` saves the model new work starts on in the Main chat, which a new room starts on: the composer
    capsule's own writer, so words about everything new and a pick there are one choice. ``main`` stays the
    separate, explicit write of Main the role. Presence is an integrating focus too: at Full autonomy its
    confirmed place-owner cite may choose any scope. Dispatch enforces the level before this handler.
    Delegated actors keep their own acting model and effort controls.
    """
    from ouroboros.lead_fact import is_integrating_focus
    from ouroboros.owner_words import cited_owner_basis
    from ouroboros.gateway.ui_preferences import record_model_recent
    from ouroboros.gateway.owner_effort import BindingRefused, _write_main_route, write_main_chat_model
    from ouroboros.gateway.owner_settings import settings_document_mutation
    from ouroboros.composer_cognition import update_project_model_choice, update_projects_model_choice
    from ouroboros.settings_tier_boot import ProcessingUpdatePending
    from ouroboros.tools.control_routing import _inherited_project_scope
    from ouroboros.deployment_policy import DeploymentPolicyRefusal
    from ouroboros.remote_recipients import RecipientsUnconfirmed
    from ouroboros.route_rules import keeps_local
    from ouroboros.safety_config import SupervisorOwnerRefusal

    def refused(text: str) -> SwitchOutcome:
        return SwitchOutcome(refuse(ctx, text), "refused")

    if scope in {"room", "new", "main"} and not is_integrating_focus(ctx):
        return refused("Only an integrating work can set a room's model, new work's or Main. Ask the work that delegated you to carry your human's choice.")
    basis, error = (None, own_choice_refusal(ctx)) if own else cited_owner_basis(ctx, owner_words, call_speech=True)
    if own and error:
        return refused(error)
    if not own and (error or not basis):
        hint = (" In Cyber Pro you may make your own room or Main change through its existing writer; this tool carries your human's words."
                if cyber_pro(ctx) and scope in {"room", "new", "main"} else "")
        return refused("This model choice requires verified owner_words. " + (error or "Cite their exact words, the label they pressed or its row address.") + hint)
    def finished(text):
        if effort:
            from ouroboros.tools.control_runtime import _effort_switch

            applied, effort_note = _effort_switch(ctx, effort)
            if applied:
                ctx.active_effort_override = applied
            text += "\n" + (f"effort={applied}. " if applied else "") + effort_note
        return text

    if match_model and scope != "room":
        return refused("match_model belongs to scope='room' only.")
    root = canonical_data_root(ctx)
    batch_rooms = False
    try:
        choice, note = (({"kind": "main"}, "") if scope in {"room", "new"} and str(model).strip() in {"", "main"}
                        else resolve_model(model, model_as_typed=model_as_typed))
        if scope == "room":
            if isinstance(project_id, (list, tuple)):
                batch_rooms = True
            elif isinstance(project_id, str) and project_id.strip() == "*":
                project_id = "*"
                batch_rooms = True
            elif match_model:
                pid_clean = str(project_id or "").strip()
                if not pid_clean:
                    return refused("With match_model, pass project_id='*' (all open rooms) or a list of open room ids.")
                project_id = [pid_clean]
                batch_rooms = True
            else:
                try:
                    project_id = (str(project_id or "").strip() if isinstance(project_id, str) else "") or _inherited_project_scope(ctx)
                except (OSError, RuntimeError, ValueError) as exc:  # a busy store is a RuntimeError
                    return refused(f"This work's room could not be read ({type(exc).__name__}: {exc}). Nothing was saved.")
                if not project_id:
                    return refused("This work has no room. Name project_id, pass project_id='*' for all open rooms, "
                                   "use scope='new' for new work in Main and new rooms, or scope='main' for Main itself.")
    except ValueError as exc:
        return refused(str(exc))
    target = ({"model": choice["model"], "use_local": choice["use_local"]} if choice.get("kind") == "model"
              else {})  # a room or new work following Main names no model of its own
    if scope == "work":
        from ouroboros.remote_recipients import work_choice_refusal  # words never confirm a server recipient

        metadata = getattr(ctx, "task_metadata", None) or {}
        tid = str(ctx.task_id or "")
        if refusal := work_choice_refusal(root, tid, choice["model"], choice["use_local"],
                                          str(metadata.get("usage_category") or ""),
                                          task={"id": tid, "metadata": metadata} if tid or metadata else None,
                                          own=True, role="lead"):  # what its next send accepts; words add nothing
            return refused(refusal + " Words in chat confirm nothing new; your human confirms a new recipient on this work's card.")
        if own and keeps_local(ctx, choice["model"], choice["use_local"]):
            return refused(LOCAL_ONLY_REFUSAL)
        outcome = request_work_model(ctx, {**choice, **(_cited_choice(basis) if basis else {"source": "mind"})})
        if outcome.state in ("applied", "requested"):
            return outcome._replace(text=finished(outcome.text + "\n" + note))
        return outcome
    result = None
    origin = {"surface": "tool", "actor": "ouroboros", "actor_task_id": ctx.task_id}
    try:
        with settings_document_mutation():
            if scope == "room":
                if batch_rooms:
                    result = update_projects_model_choice(root, project_id, choice, match_model=match_model)
                else:
                    previous, saved = update_project_model_choice(root, project_id, choice)
                    result = {"ok": True, "project_id": project_id, "model_choice": saved, "previous_model_choice": previous}
            elif scope == "new":
                previous, saved = write_main_chat_model(None, choice, origin=origin)
                result = {"ok": True, "scope": "new", "model_choice": saved, "previous_model_choice": previous}
            else:
                result = _write_main_route(None, choice, origin=origin)
            if choice["kind"] == "model" and (not batch_rooms or int((result or {}).get("updated_count") or 0) > 0):
                record_model_recent(root, choice["model"], choice["use_local"])
    except (BindingRefused, ProcessingUpdatePending) as exc:
        return refused(str(exc))
    except ValueError as exc:
        if result is None:
            return refused(f"{exc} Nothing was saved.")
        detail = "Model choice saved; recent suggestion could not be recorded. " + json.dumps(result)
        return SwitchOutcome(_publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                                                                  text=f"{detail} (ValueError)")),
                             "applied", **target)
    except RecipientsUnconfirmed as exc:  # cited words never confirm what goes to a server engine
        return refused(f"{exc} Your human confirms it where they choose that model: the room's or Main chat's model "
                       "sheet, or Settings for Main the role; a request in chat cannot confirm it.")
    except SupervisorOwnerRefusal:  # an empty Light leaves the checker on Main, so it would move with Main
        return refused("The Safety Supervisor follows Main here, and words in chat cannot change who checks; nothing "
                       "was saved. Your human changes Main in Settings → Models.")
    except DeploymentPolicyRefusal:
        return SwitchOutcome(publish_no_effect(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
            text="Model write refused by deployment policy; nothing was saved.")), "refused")
    except Exception as exc:
        # Suggestion failure cannot turn a completed write into a no-effect refusal.
        detail = ("Model choice saved; recent suggestion could not be recorded. " + json.dumps(result)
                  if result else "Model write was not confirmed; read the current choice before retrying.")
        return SwitchOutcome(_publish_tool_result(ctx, ToolResult(status="error", code="TOOL_REPORTED_FAILURE",
                                                                  text=f"{detail} ({type(exc).__name__})")),
                             "applied" if result else "unconfirmed", **(target if result else {}))
    return SwitchOutcome(finished(json.dumps(result, ensure_ascii=False) + ("\n" + note if note else "")),
                         "applied", **target)

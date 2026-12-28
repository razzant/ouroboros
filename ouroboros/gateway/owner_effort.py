"""Save the composer's effort, live Subagents choice, chat model and processing tier for its room."""

from __future__ import annotations

import json
from contextlib import nullcontext
from typing import Any, Dict, Mapping

from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from ouroboros.composer_cognition import (
    MAIN_CHAT_MODEL_KEY, MAIN_CHAT_PROCESSING_KEY, MAIN_CHAT_RULES_KEY, RULES_ULTRAFAST_REFUSAL, ChatRouteUnconfirmed,
    chat_consent_word, main_chat_choice, main_chat_route_setting, main_chat_saved, main_cognition, model_choice_token,
    normalize_model_choice, request_project_id, update_project_cognition, update_project_model_choice_with_processing,
    update_project_processing_choice,
)
from ouroboros.gateway._helpers import request_drive_root, request_json_or, request_profile_scope
from ouroboros.gateway.owner_settings import (
    BindingRefused,
    _owner_audit,
    _owner_update_settings,
    owner_write_guard,
    record_settings_change,
    settings_document_digest,
    settings_document_mutation,
    unsaved_error,
)
from ouroboros.provider_connections import api_connection_for_model as _api_connection
from ouroboros.room_choices import RoomProfileChanged, UnreadableRoomChoices
from ouroboros.settings_scales import EFFORT_FORMAT_KEY, EFFORT_RANGE_KEYS, EFFORT_SCALE, effort_range, effort_rank

# The body's fields, in the order of ``EFFORT_RANGE_KEYS`` (min, recommended = TASK, max).
RANGE_FIELDS = ("min", "recommended", "max")


def owner_composer_routes() -> list[Route]:
    """The four composer capsules' owner writes (Model's tier its own), for Main or the named room.

    Their paths and handlers stay together here; the gateway mounts the family.
    Context's writer retains its settings/capability authority in ``settings``.
    """
    from ouroboros.gateway.settings import api_owner_context_mode
    from ouroboros.gateway.model_routing import model_routing_routes

    return [
        Route("/api/owner/context-mode", endpoint=api_owner_context_mode, methods=["POST"]),
        Route("/api/owner/effort-range", endpoint=api_owner_effort_range, methods=["POST"]),
        Route("/api/owner/subagents-mode", endpoint=api_owner_subagents_mode, methods=["POST"]),
        Route("/api/owner/chat-model", endpoint=api_owner_chat_model, methods=["POST"]),
        Route("/api/owner/chat-processing", endpoint=api_owner_chat_processing, methods=["POST"]),
        Route("/api/owner/chat-processing/batch", endpoint=api_owner_chat_processing_batch, methods=["POST"]),
        *model_routing_routes(),
    ]


def effort_range_refusal(body: Any) -> str:
    """A complete triple of tiers with min ≤ max; primary recommended is independent."""
    if not isinstance(body, dict):
        return "JSON body must be an object with min, recommended and max."
    tiers: Dict[str, str] = {}
    for field in RANGE_FIELDS:
        value = str(body.get(field) or "").strip().lower()
        if value not in EFFORT_SCALE:
            return f"'{field}' must be one of: {', '.join(EFFORT_SCALE)}."
        tiers[field] = value
    if effort_rank(tiers["min"]) > effort_rank(tiers["max"]):
        return "The subagent range must be ordered min ≤ max."
    return ""


@owner_write_guard
async def api_owner_effort_range(request: Request) -> JSONResponse:
    """Persist the owner's effort range; every participant started afterwards reads it."""
    from ouroboros.gateway.settings import _run_settings_writer

    body = await request_json_or(request, {})
    # Off the event loop, under the document lock (held inside), like every settings writer.
    return await _run_settings_writer(_api_owner_effort_range_sync, request, body)


def _api_owner_effort_range_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros.config import apply_settings_to_env

    refusal = effort_range_refusal(body)
    if refusal:
        return unsaved_error(refusal, 400, code="effort_range_invalid")
    try:
        project_id = request_project_id(body)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="effort_range_invalid")
    values = {key: str(body[field]).strip().lower() for key, field in zip(EFFORT_RANGE_KEYS, RANGE_FIELDS)}
    current = effort_range(values)

    def _set_range(current: Dict[str, Any]) -> Dict[str, Any]:
        current.update(values)
        current[EFFORT_FORMAT_KEY] = 1
        return current

    with settings_document_mutation():
        if project_id:
            try:
                old, cognition = update_project_cognition(request_drive_root(request), project_id, effort_range=current)
            except ValueError as exc:
                return unsaved_error(str(exc), 404, code="project_unavailable")
            previous = old["effort_range"]
        else:
            previous = main_cognition()["effort_range"]
            digest = settings_document_digest()
            _owner_update_settings(_set_range, digest, authored_keys=EFFORT_RANGE_KEYS)
            apply_settings_to_env(values, keys=values)
            cognition = main_cognition()
    _owner_audit(request, "effort_range", {"project_id": project_id, "effort_range": current, "previous_effort_range": previous})
    return JSONResponse({"ok": True, "project_id": project_id, "effort_range": current, "cognition": cognition})


@owner_write_guard
async def api_owner_subagents_mode(request: Request) -> JSONResponse:
    from ouroboros.gateway.settings import _run_settings_writer

    return await _run_settings_writer(_api_owner_subagents_mode_sync, request, await request_json_or(request, {}))


def _api_owner_subagents_mode_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros.config import VALID_SUBAGENTS_MODES, apply_settings_to_env

    mode = str(body.get("mode") or "").strip().lower() if isinstance(body, dict) else ""
    if mode not in VALID_SUBAGENTS_MODES:
        return unsaved_error("Mode must be off, auto or swarm.", 400, code="subagents_mode_invalid")
    try:
        project_id = request_project_id(body)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="subagents_mode_invalid")
    with settings_document_mutation():
        if project_id:
            try:
                old, cognition = update_project_cognition(request_drive_root(request), project_id, subagents_mode=mode)
            except ValueError as exc:
                return unsaved_error(str(exc), 404, code="project_unavailable")
            previous = old["subagents_mode"]
        else:
            previous = main_cognition()["subagents_mode"]
            values = {"OUROBOROS_SUBAGENTS_MODE": mode}
            _owner_update_settings(lambda current: {**current, **values}, settings_document_digest(), authored_keys=tuple(values))
            apply_settings_to_env(values, keys=values)
            cognition = main_cognition()
    _owner_audit(request, "subagents_mode", {"project_id": project_id, "subagents_mode": mode, "previous_subagents_mode": previous})
    return JSONResponse({"ok": True, "project_id": project_id, "subagents_mode": mode, "cognition": cognition})


@owner_write_guard
async def api_owner_chat_model(request: Request) -> JSONResponse:
    """Save the model new work starts on in the named room, or in the Main chat; no role's model moves."""
    from ouroboros.gateway.settings import _run_settings_writer

    return await _run_settings_writer(_api_owner_chat_model_sync, request, await request_json_or(request, {}))


def named_connection(condition: Any) -> str:
    from ouroboros.gateway.owner_settings import CONNECTION_CONDITION

    return str((condition or {}).get(CONNECTION_CONDITION, "")).partition("#")[0]


def destination_refusal(condition: Any, connection: str, carries_ultrafast: bool) -> str:
    """For a read the lock found current: the revision must name the API ``connection`` the write's route sends to
    (none where it has none), and is required where that route carries Ultrafast; "" when it does."""
    named = named_connection(condition)
    if named and named != connection:
        return "Main's binding names another connection than its route's."
    if not named and connection and carries_ultrafast:
        return "Ultrafast on an API connection needs that connection's revision as shown."
    return ""


MAIN_BINDING_KEYS = {"OUROBOROS_MODEL", "USE_LOCAL_MAIN", "OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_MODEL_PROCESSING_PREFERENCES"}
MAIN_CONFIRMATION = ("Confirm Ultrafast for this model and account in Settings → Models, "
                     "or choose Standard or Default for Main first.")


def _effective_main_route(settings: dict) -> dict:
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import box_checked
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    normalized = apply_runtime_provider_defaults(settings)[0]
    model = str(normalized.get("OUROBOROS_MODEL") or "").strip()
    # The old unheaded spelling of a local Main (``qwen3 (local)``) keeps its label's lane; a headed id, its box's.
    legacy = model.endswith(" (local)") and parse_model_route(model, use_local=False).model == model
    return _active_main_route(normalized, use_local_override=None if legacy else box_checked(normalized.get("USE_LOCAL_MAIN")))


def _main_destination(settings: dict) -> list:
    """``[model, use_local, pin]`` Main's own work runs on in ``settings``, as its Ultrafast rule names a destination:
    the active route on its box's lane, so a headed id that ends in `` (local)`` (``kind::``, a named engine's) is a
    network id under an unticked box, while the old unheaded spelling of a local Main stays local, with its pinned
    subscription account (``""``: Auto, an API route or the local lane)."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option

    route = _effective_main_route(settings)
    pin = model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=settings) if route["provider"] == "claudexor" else ""
    return [route["model"], route["use_local"], pin or ""]


def check_main_ultrafast(stored: dict, proposed: dict, condition: dict | None) -> None:
    """Compare the confirmed destination with what this locked write would actually enable or transfer."""
    from ouroboros.gateway.owner_settings import (
        CONNECTION_CONDITION, SettingsChangedElsewhere, connection_revision, settings_in_place_of,
    )

    after = settings_in_place_of(proposed)
    if _main_tier(after) != "ultrafast":
        return
    before = settings_in_place_of(stored)
    target = _main_destination(after)
    model, local, pin = target
    connection = _api_connection(model, local)
    if connection:
        # A supplied revision already matched the locked read. An ordinary credentials save carries none.
        shown = (condition[CONNECTION_CONDITION] if named_connection(condition) == connection
                 else connection_revision(stored, connection, effective=before))
        if connection_revision(proposed, connection, effective=after) != shown:
            raise BindingRefused("Save the connection with Main on Standard or Default, then confirm Ultrafast "
                                 "for the updated connection in Settings → Models.")
    if _main_tier(before) == "ultrafast" and target == _main_destination(before):
        return
    if not condition or not MAIN_BINDING_KEYS <= condition.keys():
        raise BindingRefused(MAIN_CONFIRMATION)
    try:
        chosen = json.loads(condition.get("ultrafast", ""))
    except (TypeError, ValueError):
        chosen = None
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model

    engine = claudexor_engine(model, use_local=local) if pin else ""
    if (not isinstance(chosen, list) or len(chosen) != (6 if engine else 5)
            or chosen[:3] != target or type(chosen[1]) is not bool):
        raise BindingRefused(MAIN_CONFIRMATION)
    if refusal := destination_refusal(condition, connection, True):
        raise BindingRefused(refusal)
    store, fingerprint = chosen[3:5]
    if pin:
        if not all(isinstance(value, str) and value for value in (store, fingerprint)):
            raise BindingRefused("The catalog could not identify this pinned account. Refresh it, choose Auto, or choose Standard.")
        source, native_model = parse_claudexor_model(model)
        if engine:
            from ouroboros.gateway.engine_connections import observed_remote_main_pin

            if chosen[5] not in ("listed", "unknown"):
                raise BindingRefused(MAIN_CONFIRMATION)
            observed = observed_remote_main_pin(engine, source, native_model, pin, settings=after)
        else:
            from ouroboros.gateway.models import observed_profile

            observed = observed_profile(source, pin)
        if observed != tuple(chosen[3:]):
            raise SettingsChangedElsewhere("The pinned account changed or could not be verified. Reopen Models and choose again.")
    elif store != "" or fingerprint != "":
        raise BindingRefused("Auto and API routes do not bind an individual subscription account.")


def _main_tier(current: Dict[str, Any]) -> str:
    """Main's own tier in the document the lock read (an unreadable map holds none; its token binds the write)."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, model_role_option

    try:
        return str(model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=current) or "")
    except ValueError:
        return ""


# A page loaded before the Main chat kept its own model and tier sends these two writes with no scope of their own:
# there a body without ``project_id`` meant Main the role (its model with Main's binding tokens, its tier bare).
STALE_COMPOSER = "Reload the page: this composer saves its chat's own model and tier now, never Main's."
MAIN_CHAT_SCOPE = "main_chat"


def _scope_refusal(body: dict, project_id: str) -> str:
    """Why a composer write names no single scope, or ``""``. A room is named by its ``project_id`` alone, as it
    always was; the Main chat by ``scope: "main_chat"``. A body with neither is the older page's write of Main the
    role: it is refused with the way out, never answered as saved over another setting."""
    if project_id:
        return "A room's write names its project_id alone." if "scope" in body else ""
    return "" if body.get("scope") == MAIN_CHAT_SCOPE else STALE_COMPOSER


def _room_choice_refusal(exc: ValueError) -> JSONResponse:
    if isinstance(exc, UnreadableRoomChoices):
        return unsaved_error(str(exc), 409, code="project_choices_unreadable")
    return unsaved_error(str(exc), 404, code="project_unavailable")


def _api_owner_chat_model_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros.remote_recipients import current_answer
    from ouroboros.tools.vision_media_recipient import own_recipient

    if not isinstance(body, dict):
        return unsaved_error("JSON body must be an object with a kind.", 400, code="chat_model_invalid")
    if "if_unchanged" in body:
        return unsaved_error(STALE_COMPOSER, 400, code="chat_model_invalid")
    try:
        choice = normalize_model_choice({key: value for key, value in body.items() if key != "project_id"})
        project_id = request_project_id(body)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="chat_model_invalid")
    if refusal := _scope_refusal(body, project_id):
        return unsaved_error(refusal, 400, code="chat_model_invalid")
    revision = body.get("routing_revision")
    if ("routing_revision" in body and (choice["kind"] != "rules" or not isinstance(revision, str) or not revision)
            or choice["kind"] == "rules" and any(key in body for key in ("model", "use_local", "fallback", "fallback_copied"))):
        return unsaved_error("Choose Rules with the routing revision shown in Settings, not with a model or fallback.",
                             400, code="chat_model_invalid")
    if not project_id:
        try:  # the Main chat's own text holds the pair, or nothing is written (``main_chat_route_setting``)
            main_chat_route_setting(choice)
        except ValueError as exc:
            return unsaved_error(str(exc), 400, code="chat_model_invalid")
    with settings_document_mutation():
        if project_id:
            if choice["kind"] == "rules":
                from ouroboros.config import load_settings
                from ouroboros.routing_policy import require_room_rules

                require_room_rules(load_settings(), revision)
            try:  # its own model on a server engine: the owner's consent lands in this same room write
                previous, choice, room_tier, room_tier_copied = update_project_model_choice_with_processing(
                    request_drive_root(request), project_id, choice)
            except ValueError as exc:
                return _room_choice_refusal(exc)
        else:
            previous, choice, room_tier = _write_main_chat_model_with_processing(request, choice, routing_revision=revision)
            room_tier_copied = False
        extra_processing = ({} if room_tier is None else
                            {"processing_choice": room_tier, "processing_choice_copied": room_tier_copied})
        result = {"ok": True, "project_id": project_id, "model_choice": choice, "previous_model_choice": previous,
                  "choice_token": model_choice_token(project_id, choice), **extra_processing}
        if choice["kind"] == "model" and not (current_answer() or {}).get("media_scope"):  # a media answer picks no model
            from ouroboros.gateway.ui_preferences import record_model_recent
            from ouroboros.gateway.owner_settings import CommitBoundary, post_commit_failure_response

            try:
                record_model_recent(request_drive_root(request), choice["model"], choice["use_local"])
            except Exception as exc:
                boundary = CommitBoundary()
                boundary.commit()
                boundary.at("model recents")
                return post_commit_failure_response(exc, boundary)
    _owner_audit(request, "chat_model", result)
    return JSONResponse({**result, **own_recipient(choice)})


@owner_write_guard
async def api_owner_chat_processing(request: Request) -> JSONResponse:
    """Save the processing tier of new work in the named room, or in the Main chat; ``""`` is Default."""
    from ouroboros.gateway.settings import _run_settings_writer

    return await _run_settings_writer(_api_owner_chat_processing_sync, request, await request_json_or(request, {}))


def _api_owner_chat_processing_sync(request: Request, body: Any) -> JSONResponse:
    from ouroboros.model_slots import normalize_call_tier

    from ouroboros.gateway.client_contracts import OwnerChatProcessingRequest
    from ouroboros.gateway.schema import validate_ingress

    if isinstance(body, dict) and "if_unchanged" in body:
        return unsaved_error(STALE_COMPOSER, 400, code="chat_processing_invalid")
    if errors := validate_ingress(body, OwnerChatProcessingRequest):  # the card's tier writer's grammar too
        return unsaved_error(errors[0], 400, code="chat_processing_invalid")
    try:
        project_id = request_project_id(body)
        tier = normalize_call_tier(body["processing"])
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="chat_processing_invalid")
    if refusal := _scope_refusal(body, project_id):
        return unsaved_error(refusal, 400, code="chat_processing_invalid")
    try:
        asked = _chat_confirmation(body.get("confirmed")) if tier == "ultrafast" and not project_id else None
        with settings_document_mutation():
            if project_id:
                try:
                    previous, tier = update_project_processing_choice(request_drive_root(request), project_id, tier)
                except ChatRouteUnconfirmed:
                    raise
                except ValueError as exc:
                    return _room_choice_refusal(exc)
            else:
                previous, tier = write_main_chat_processing(request, tier, confirmed=asked)
    except ChatRouteUnconfirmed as exc:
        return unsaved_error(str(exc), 409, code="settings_changed_elsewhere")
    result = {"ok": True, "project_id": project_id, "processing_choice": tier, "previous_processing_choice": previous}
    _owner_audit(request, "chat_processing", result)
    return JSONResponse(result)


async def api_owner_chat_processing_batch(request: Request) -> JSONResponse:
    """Use a distinct route: a server with only the single-room writer must never accept a batch."""
    from ouroboros.gateway._helpers import run_sync_to_completion
    from ouroboros.gateway.onboarding_host import _reset_interrupted_response

    if (refusal := _reset_interrupted_response(request, settings_write=True)) is not None:
        return refusal
    return await run_sync_to_completion(_chat_processing_batch, request, await request_json_or(request, {}))


def _chat_processing_batch(request: Request, body: Any) -> JSONResponse:
    from ouroboros.composer_cognition import project_processing_batch
    from ouroboros.gateway._helpers import json_error
    from ouroboros.gateway.client_contracts import OwnerChatProcessingBatchRequest
    from ouroboros.gateway.schema import validate_ingress
    from ouroboros.settings_integrity import SettingsIntegrityError

    if errors := validate_ingress(body, OwnerChatProcessingBatchRequest):
        return unsaved_error(errors[0], 400, code="chat_processing_invalid")
    profile = request_profile_scope(request)
    try:
        result = project_processing_batch(request_drive_root(request), body, profile_scope=profile)
    except RoomProfileChanged as exc:
        return unsaved_error(str(exc), 409, code="profile_scope_changed" if profile else "profile_scope_unavailable")
    except SettingsIntegrityError as exc:
        return unsaved_error(str(exc), 409, code="settings_snapshot_immutable")
    except UnreadableRoomChoices as exc:
        return _room_choice_refusal(exc)
    except ValueError as exc:
        return unsaved_error(str(exc), 400, code="chat_processing_invalid")
    except OSError:
        return json_error("Could not confirm the Project choices. Read them again.", 503,
                          code="project_choices_unconfirmed", saved=None)
    if result.get("updated_count"):
        _owner_audit(request, "chat_processing_batch", {"operation": body["action"], **result})
    return JSONResponse(result)


def _write_main_chat(request: Request | None, key: str, value: str, origin: dict | None, *,
                     confirmed: list | None = None, rules: bool = False, routing_revision: str | None = None) -> dict:
    """One of the Main chat's own two settings, written under the document's lock; a repeat of a server choice checks its recipient
    under the lock. Neither is a role's key, so Main's model, account, window and tier stay as they are. ``confirmed``: what
    an Ultrafast was asked for, which that locked read judges before anything lands (``keep_chat_ultrafast``), a
    tier already saved included. Returns the chat's choice as that read held it."""
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.remote_recipients import current_answer, main_chat_choice_is_confirmed, main_chat_choice_write

    held: dict = {}
    model_choice = key == MAIN_CHAT_MODEL_KEY
    remote = model_choice and bool(claudexor_engine(value))
    answered = model_choice and current_answer() is not None

    def transform(current):
        held.update(main_chat_choice(current))
        if rules:
            from ouroboros.routing_policy import require_room_rules

            require_room_rules(current, routing_revision)
            if current.get(MAIN_CHAT_RULES_KEY) is True:
                return None
            return {**current, MAIN_CHAT_RULES_KEY: True}
        if (not model_choice and confirmed is not None and current.get(MAIN_CHAT_RULES_KEY) is True):
            raise ChatRouteUnconfirmed(RULES_ULTRAFAST_REFUSAL)
        if (not answered and confirmed is None and str(current.get(key) or "") == value
                and (not model_choice or current.get(MAIN_CHAT_RULES_KEY) is not True)
                and (not remote or main_chat_choice_is_confirmed(current))):
            return None
        return {**current, key: value, **({MAIN_CHAT_RULES_KEY: False} if model_choice else {})}

    transform.chat_ultrafast = confirmed  # server-made: no request names it
    with main_chat_choice_write() if remote or answered else nullcontext():
        receipt = _owner_update_settings(transform, settings_document_digest(),
                                         authored_keys=(MAIN_CHAT_RULES_KEY,) if rules else (key,))
    record_settings_change(request, receipt, origin=origin)
    return held


def _write_main_chat_model_with_processing(request: Request | None, choice: dict, *, origin: dict | None = None,
                                           routing_revision: str | None = None) -> tuple[dict, dict, str | None]:
    """Save the choice. A Rules pick returns the tier left by that same write, without a new settings read."""
    current = normalize_model_choice(choice)
    held = _write_main_chat(request, MAIN_CHAT_MODEL_KEY, main_chat_route_setting(current), origin,
                            rules=current["kind"] == "rules", routing_revision=routing_revision)
    previous, tier = held["model_choice"], held["processing_choice"]
    if current["kind"] == "rules":
        from ouroboros.composer_cognition import ordinary_model_choice

        current["fallback"] = ordinary_model_choice(previous)
        # A Rules save can only clear Ultrafast; it leaves every ordinary tier as the lock read it.
        return previous, current, "" if tier == "ultrafast" else tier
    return previous, current, None


def write_main_chat_model(request: Request | None, choice: dict, *, origin: dict | None = None,
                          routing_revision: str | None = None) -> tuple[dict, dict]:
    """The Main chat's writer for ``switch_model(scope="new")``: ``(previous, saved)``."""
    previous, current, _ = _write_main_chat_model_with_processing(request, choice, origin=origin,
                                                                  routing_revision=routing_revision)
    return previous, current


ROUTE_NOT_ASKED = ("The model or profile new work runs on here is not the one Ultrafast was asked for, so it was not "
                   "set. Choose Ultrafast again.")
CONNECTION_NOT_SHOWN = ("Ultrafast on an API connection needs that connection's revision as shown. "
                        "Reopen the model sheet and choose Ultrafast again.")
CONNECTION_MOVED = ("The connection this model is sent through changed after Ultrafast was asked for, so it was "
                    "not set. Choose Ultrafast again.")


def _chat_destination(settings: Mapping, choice: Mapping | None = None) -> list:
    """``[model, use_local, pin]`` new work in the Main chat runs on in ``settings``: its own model on Auto, else
    Main's destination (``_main_destination``). ``choice``: the chat's model choice where the caller holds it."""
    choice = main_chat_saved(settings)[0] if choice is None else choice
    return ([choice["model"], bool(choice["use_local"]), ""] if choice["kind"] == "model"
            else _main_destination(dict(settings)))


def chat_ultrafast_route(settings: Mapping, choice: Mapping, consent: str) -> tuple[list, str] | None:
    """The confirmed route and, for API, the random revision that still identifies its connection. A read only;
    a missing or changed connection cannot come back on the old word. Named profiles need no engine witness."""
    from ouroboros.provider_connections import live_connection_account

    if choice["kind"] == "rules":
        return None
    try:
        destination = _chat_destination(settings, choice)
        account = ""
        if _api_connection(*destination[:2]):
            account = live_connection_account(destination[0])
            if not account:
                return None
        return (destination, account) if consent and consent == chat_consent_word(destination, account) else None
    except Exception:  # no destination is named: nothing is confirmed
        import logging

        logging.getLogger(__name__).warning("The Main chat's destination could not be read; its Ultrafast is withheld",
                                            exc_info=True)
        return None


def _chat_confirmation(confirmed: Any) -> list:
    """What a Main chat's Ultrafast was asked for, ``[model, use_local, account, connection revision]``, from the
    request's ``confirmed`` (``work_contracts.ConfirmedChatUltrafast``): the destination by name and, on an API
    route, its connection as shown. Names only: no account behind a profile is identified, so nothing is asked of
    the engine. The locked write compares destination and revision with its own read (``keep_chat_ultrafast``).
    ``ChatRouteUnconfirmed`` otherwise."""
    from ouroboros.gateway.owner_settings import CONNECTION_CONDITION, connection_condition_valid

    confirmed = confirmed if isinstance(confirmed, dict) else {}
    model, local, account = (confirmed.get(key) for key in ("model", "use_local", "account"))
    if not (isinstance(model, str) and model and type(local) is bool and isinstance(account, str)):
        raise ChatRouteUnconfirmed(ROUTE_NOT_ASKED)
    revision = confirmed.get(CONNECTION_CONDITION, "")
    if not isinstance(revision, str) or (revision and not connection_condition_valid(revision)):
        raise ChatRouteUnconfirmed(CONNECTION_NOT_SHOWN)
    return [model, local, account, revision]


def write_main_chat_processing(request: Request | None, tier: Any, *, confirmed: list | None = None,
                               origin: dict | None = None) -> tuple[str, str]:
    """Save the Main chat's own processing tier for new work there (``""``: Default). ``(previous, saved)``.

    Ultrafast is its owner's consent to one destination's price: ``confirmed`` is what they were asked for
    (``_chat_confirmation``), and the write's one locked read judges it (``keep_chat_ultrafast``).
    ``ChatRouteUnconfirmed`` or the settings writer's own refusal otherwise."""
    from ouroboros.model_slots import normalize_call_tier

    current = normalize_call_tier(tier)
    if current == "ultrafast" and confirmed is None:
        raise ChatRouteUnconfirmed(ROUTE_NOT_ASKED)
    # The locked writer stamps the destination's word using its own current connection revision.
    held = _write_main_chat(request, MAIN_CHAT_PROCESSING_KEY, current, origin,
                            confirmed=confirmed if current == "ultrafast" else None)
    return held["processing_choice"], current


def keep_chat_ultrafast(stored: dict, proposed: dict, revisions: dict, confirmed: list | None = None) -> None:
    """The Main chat's Ultrafast, judged on the write's one locked read, ``stored``, and the document as it would
    land, ``proposed`` (changed in place).

    It stands on one destination: the model, locality and profile name its new work runs on (``_chat_destination``,
    the resolver Main's own rule uses) and what that route's API connection sends to, compared by the connection's
    revision in this process and never stored. Only the chat's own write sets it, with the destination and revision
    its owner was asked for (``confirmed``, ``_chat_confirmation``): ``ChatRouteUnconfirmed`` where the read holds
    another. The saved word also names the planned random API revision, never the confirmation receipt (which is
    process-local). Other writes only preserve the word when route and API connection are unchanged. Admitted work
    never reads the chip again; its API calls compare their own connection (``route_choice.task_processing``)."""
    from ouroboros.gateway.owner_settings import connection_revision, settings_in_place_of

    saved = proposed.get(MAIN_CHAT_PROCESSING_KEY)
    if not isinstance(saved, str) or saved.partition("@")[0] != "ultrafast":
        return
    if proposed.get(MAIN_CHAT_RULES_KEY) is True:
        proposed[MAIN_CHAT_PROCESSING_KEY] = ""
        return
    try:
        before, after = settings_in_place_of(stored), settings_in_place_of(proposed)
        destination = _chat_destination(after)
        connection = _api_connection(destination[0], destination[1])
        shown = connection_revision(stored, connection, effective=before) if connection else ""
        same = (_chat_destination(before) == destination
                and (connection_revision(proposed, connection, effective=after) if connection else "") == shown)
    except Exception as exc:  # an account map or connection that cannot be read names no destination
        if confirmed is not None:
            raise ChatRouteUnconfirmed("Main's account could not be read, so Ultrafast was not set.") from exc
        import logging

        logging.getLogger(__name__).warning("The Main chat's destination could not be read; its Ultrafast ends",
                                            exc_info=True)
        proposed[MAIN_CHAT_PROCESSING_KEY] = ""
        return
    if confirmed is not None:
        if not same or confirmed[:3] != destination:
            raise ChatRouteUnconfirmed(ROUTE_NOT_ASKED)
        if confirmed[3] != shown:
            raise ChatRouteUnconfirmed(CONNECTION_MOVED if connection and confirmed[3].partition("#")[0] == connection
                                       else CONNECTION_NOT_SHOWN)
        revision = revisions["after"].get(connection, "")
        if connection and not revision:
            raise ChatRouteUnconfirmed("This API connection has no saved revision, so Ultrafast was not set.")
        account = f"api:{connection}#{revision}" if connection else ""
        proposed[MAIN_CHAT_PROCESSING_KEY] = f"ultrafast@{chat_consent_word(destination, account)}"
    elif not (same and stored.get(MAIN_CHAT_PROCESSING_KEY) == saved and (
            not connection or revisions["before"].get(connection) == revisions["after"].get(connection))):
        proposed[MAIN_CHAT_PROCESSING_KEY] = ""


def _write_main_route(request: Request | None, choice: dict, *, origin: dict | None = None) -> dict:
    """Main's role writer owns the save (a cited ``switch_model(scope="main")``; Settings › Models has its own):
    only same-source subscription pins on the same engine survive, and a manual window goes with a changed model."""
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.model_slots import (
        MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, apply_model_role_override,
        model_role_option, normalize_model_role_options,
    )
    from ouroboros.provider_models import claudexor_engine, parse_claudexor_model, provider_for_model
    from ouroboros.route_choice import box_checked

    result = {"ok": True, "project_id": ""}

    def transform(current):
        old = _active_main_route(current, use_local_override=box_checked(current.get("USE_LOCAL_MAIN")))
        model, local = choice["model"], choice["use_local"]
        subscription = provider_for_model(model, use_local=local) == "claudexor"
        pin = str(model_role_option(MODEL_ACCOUNTS_KEY, "main", settings=current) or "")
        try:
            keep = (subscription and not old["use_local"] and old["provider"] == "claudexor"
                    and parse_claudexor_model(model)[0] == parse_claudexor_model(old["model"])[0]
                    and claudexor_engine(model, use_local=False) == claudexor_engine(old["model"], use_local=False))
        except ValueError:  # an unreadable saved route keeps no pin; the new choice is saved as chosen
            keep = False
        updated = apply_model_role_override(current, role="main", model=model,
                                            credential_profile_id=pin if keep else "", use_local=local)
        reset = False
        if model != old["model"]:
            windows, _ = normalize_model_role_options(MODEL_CONTEXT_WINDOWS_KEY, current.get(MODEL_CONTEXT_WINDOWS_KEY))
            if "main" in windows:
                reset = bool(windows.pop("main"))
                updated[MODEL_CONTEXT_WINDOWS_KEY] = normalize_model_role_options(MODEL_CONTEXT_WINDOWS_KEY, windows)[1]
        result.update(main_route={"model": model, "use_local": local},
                      previous_main_route={key: old[key] for key in ("model", "use_local")},
                      account="kept" if pin and keep else "auto" if subscription else "none", window_reset=reset)
        return updated

    record_settings_change(request, _owner_update_settings(
        transform, settings_document_digest(), authored_keys=("OUROBOROS_MODEL", "USE_LOCAL_MAIN"),
        role_options="main"), origin=origin)
    return result


__all__ = ["RANGE_FIELDS", "api_owner_chat_model", "BindingRefused", "destination_refusal", "api_owner_chat_processing", "api_owner_effort_range",
           "api_owner_subagents_mode", "effort_range_refusal", "write_main_chat_model", "write_main_chat_processing"]

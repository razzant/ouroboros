"""Saved Context, Effort, Subagents and model choice of Main and each registered Project room.

A new Project copies Main's saved Context, Effort and Subagents once (``new_room_cognition``; owner 29.11.2026:
the selected Context, never the Low a window gave one work or a retired auto-Low); a legacy row frozen
at migration keeps Main's Context and Effort, its Subagents Auto, and a recovered row its saved cognition or
Main's. Reads stay read-only; every settings writer freezes legacy rooms before changing Main.
Registry writers take their Main snapshot before the registry lock, never acquiring settings under it.
Actor lifetimes and room resolution belong to the task-settings owner.

The model new work starts on is each room's own. A Project keeps it on its registry row (``model_choice``;
absent, the room follows the configured Main), the Main chat in two settings of its own (``MAIN_CHAT_MODEL_KEY``,
``MAIN_CHAT_PROCESSING_KEY``) that no role reads. A new Project starts with a concrete model of its own
(``new_room_choice``): the one its start was allowed to name for it, else the one new work in the Main chat would
run on at that moment, and copies Main Chat's ordinary tier (or Main's ordinary tier when the room starts on Main's
route, never Ultrafast) once with ``processing_choice_copied``. It is the room's from then on, on Auto and its
route's own window; Main's binding (its account and window) is never carried. ``model_choice_copied`` marks a model
its owner did not choose for that room, until they choose there; following Main is a choice they make too.
``processing_choice_copied`` marks a tier seed copied at creation: switching to another model or rejoining Main drops
it in one tap, while choosing any tier in the room (including claiming the shown seed) clears the marker and binds it
as the room's own choice. Admission and the work's lead belong to ``route_choice``; absent a room tier, work keeps
default resolution (Main's tier for work that follows Main, the route's default for a model of the room's own).

The Main chat's Ultrafast is its owner's consent to one destination's price, named as they were shown it: the
model, its locality and the subscription profile its new work is pinned to (``""``: Auto, an API connection or the
local model). Only the chat's confirmed write saves it (``gateway.owner_effort``), with one word for that
destination (no key and nothing made from one). A settings write that moves the destination or its API connection
lands with the tier Default (``keep_chat_ultrafast``), and a read finds it in force only while the word names where
new work would run now (``chat_ultrafast_route``): otherwise new work takes the ordinary mode, said as withheld.
Work carries the destination and, where applicable, the API revision or server identity.
Only its own calls to that destination ask Ultrafast (``route_choice.task_processing``), independently of later
chip picks. A named profile follows its name and Auto its source's pool; neither identifies an individual account.
A changed or unproven API connection takes the ordinary tier without inheriting old consent.
Fast in either composer and Ultrafast in a Project keep the payment source of the choice. Reads never infer one
from a model. New work carries the saved place, including the API revision or server identity. An unplaced legacy
tier waits for another choice. No new room copies a withheld tier or Ultrafast.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

from ouroboros import room_choices
from ouroboros.context_mode_compat import normalize_context_mode, owner_declared_low
from ouroboros.model_slots import ACCELERATED_TIERS, tier_on_route
from ouroboros.room_choices import MAIN_REFERENCE, normalize_model_choice
from ouroboros.room_choices import MODEL_CHOICE_KINDS, _room_choice_matches  # noqa: F401 -- existing callers
from ouroboros.settings_scales import EFFORT_FORMAT_KEY, EFFORT_RANGE_KEYS, effort_range, normalize_subagents_mode

log = logging.getLogger(__name__)

COGNITION_KEYS = ("OUROBOROS_CONTEXT_MODE", *EFFORT_RANGE_KEYS, "OUROBOROS_SUBAGENTS_MODE")
# The Main chat's own model (a route label, blank: follows Main) and tier (blank: Default) for new work there.
MAIN_CHAT_MODEL_KEY, MAIN_CHAT_PROCESSING_KEY = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
MAIN_CHAT_RULES_KEY = "OUROBOROS_MAIN_CHAT_RULES"


def _tolerant_choice(raw: Any, where: str) -> dict:
    try:
        return normalize_model_choice(raw)
    except ValueError:
        import logging

        logging.getLogger(__name__).warning("Unreadable model choice in %s; the room follows Main", where)
        return dict(MAIN_REFERENCE)


def _tolerant_tier(raw: Any, where: str) -> str:
    from ouroboros.model_slots import normalize_call_tier

    try:
        return normalize_call_tier(raw)
    except ValueError:
        import logging

        logging.getLogger(__name__).warning("Unreadable processing choice in %s; Default", where)
        return ""


def project_model_choice(project: Mapping[str, Any]) -> dict:
    """A Project's saved choice; a row without one follows Main."""
    return _tolerant_choice(project.get("model_choice"), f"Project {project.get('id')!r}")


def ordinary_model_choice(choice: Mapping[str, Any]) -> dict:
    """The room route that remains available when its routing policy does not choose a lead."""
    if choice.get("kind") == "rules":
        return dict(choice.get("fallback") or MAIN_REFERENCE)
    return dict(choice)


def _project_processing(project: Mapping[str, Any]) -> dict:
    try:
        return room_choices.processing(project)
    except ValueError:
        log.warning("Unreadable processing choice in Project %r", project.get("id"))
        return {"processing_choice": "", "processing_choice_copied": False}


def project_processing(project: Mapping, choice: Mapping) -> dict:
    """Read a room once. A legacy choice has no proven source. Rules exclude Ultrafast."""
    facts = _project_processing(project)
    if choice["kind"] == "rules" and facts["processing_choice"] == "ultrafast":
        return {"processing_choice": "", "processing_choice_copied": False}
    if facts["processing_choice"] in ACCELERATED_TIERS:
        facts.setdefault("processing_chosen_on", [])
    return facts


def shown_processing(saved: Mapping, target: room_choices.ProcessingTarget) -> dict:
    """The ordinary route, including under Rules. Every send checks its actual lead again."""
    tier = saved["processing_choice"]
    effective = tier_on_route(tier, saved.get("processing_chosen_on"), target.route)
    if tier in ACCELERATED_TIERS and (not target.token or target.account_for(tier) != saved.get("processing_connection", "")
                                     or target.recipient != saved.get("processing_recipient", "")):
        effective = ""
    return {"processing_choice": effective, **({"processing_withheld": tier} if tier and not effective else {})}


def project_processing_fields(project: Mapping[str, Any], *, main=None, accounts=None) -> dict:
    """What the composer shows, including the opaque condition to return on a new accelerated choice."""
    choice = project_model_choice(project)
    target = room_choices.processing_target(choice, main, accounts=accounts)
    saved = project_processing(project, choice)
    return {**shown_processing(saved, target), "processing_target": target.token,
            **({"processing_choice_copied": True} if saved["processing_choice_copied"] else {})}


RULES_ULTRAFAST_REFUSAL = "Ultrafast requires a concrete recipient. Choose a model before confirming it."


class ChatRouteUnconfirmed(ValueError):
    """The recipient of the accelerated choice was not confirmed. Nothing was saved."""


def require_target(target: room_choices.ProcessingTarget, shown: str) -> None:
    if not target.token:
        raise ChatRouteUnconfirmed("This connection could not be confirmed. Check it in Settings and choose again.")
    if shown != target.token:
        raise ChatRouteUnconfirmed("The model or connection changed. Reopen the model sheet and choose again.")


def main_chat_saved(settings: Mapping[str, Any]) -> tuple[dict, str, str]:
    """The model, tier and saved word (Fast's place or Ultrafast's consent)."""
    route = str(settings.get(MAIN_CHAT_MODEL_KEY) or "").strip()
    local = route.endswith(" (local)")
    choice = (_tolerant_choice({"kind": "model", "model": route.removesuffix(" (local)"), "use_local": local},
                               "the Main chat") if route else dict(MAIN_REFERENCE))
    if settings.get(MAIN_CHAT_RULES_KEY) is True:
        choice = {"kind": "rules", "fallback": choice}
    saved = settings.get(MAIN_CHAT_PROCESSING_KEY)
    word, _, consent = saved.partition("@") if isinstance(saved, str) else (saved, "", "")
    tier = _tolerant_tier(word, "the Main chat")
    return choice, (tier if tier in ACCELERATED_TIERS or not consent else ""), consent


def chat_route(settings: Mapping[str, Any], choice: Mapping[str, Any] | None = None) -> list:
    """The ordinary route of the Main chat, independent of a running work or an eventual Rules decision."""
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    ordinary = ordinary_model_choice(main_chat_saved(settings)[0] if choice is None else choice)
    if ordinary["kind"] == "model":
        return [ordinary["model"], ordinary["use_local"]]
    model, local = following_route("main", read=apply_runtime_provider_defaults(dict(settings))[0].get)
    # A legacy unheaded local label still names this computer. A headed network id retains its suffix.
    legacy = model.endswith(" (local)") and parse_model_route(model, use_local=False).model == model
    return [model, local or legacy]


def main_chat_choice(settings: Mapping[str, Any] | None = None, *, withheld: bool = False, main=None) -> dict:
    """The choice new work carries. The composer (withheld=True) gets the effective choice and no private binding."""
    if settings is None:
        from ouroboros import config

        settings = config.load_settings()
    choice, tier, word = main_chat_saved(settings)
    result = {"model_choice": choice, "processing_choice": tier}
    target = None
    if withheld or tier == "ultrafast":
        route = main if main is not None else chat_route(settings, choice)
        target = room_choices.processing_target(choice, route, settings=settings)
        if withheld:
            result["processing_target"] = target.token
        if target.fast_connection and not target.account_for(tier):
            target = target._replace(token="")  # a temporary offer can confirm only ordinary Fast
    if tier == "ultrafast":
        from ouroboros.gateway.owner_effort import chat_ultrafast_route

        bound = chat_ultrafast_route(settings, choice, word, target=target)
        if bound is None:
            result["processing_choice"] = ""
            if withheld:
                result["processing_withheld"] = tier
        elif not withheld:
            result["processing_route"], connection, recipient = bound
            if connection:
                result["processing_connection"] = connection
            if recipient:
                result["processing_recipient"] = recipient
    elif tier == "fast":
        try:
            facts = room_choices.chat_binding(word)
        except (ValueError, RecursionError):
            result["processing_choice"] = ""
        else:
            result.update(shown_processing({**result, **facts}, target) if withheld else facts)
    return result


def chat_consent_word(destination: list, connection: str = "") -> str:
    """What Main chat Ultrafast was confirmed for, including the API revision or server identity where applicable.

    Neither a credential, a credential derivative nor the account signed into a profile is part of the word."""
    names = list(destination[:3])
    if connection:
        names.append(connection)
    said = json.dumps(names, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(said.encode("utf-8")).hexdigest()[:24]


def main_chat_route_setting(choice: Mapping[str, Any]) -> str:
    """A normalized choice as ``MAIN_CHAT_MODEL_KEY`` stores it: its route labelled local, blank for Main's reference.
    That label is the lane there (``main_chat_saved``), so a network id that itself ends in it is ``ValueError``,
    before anything is written: never a blank, which would follow Main. A room's row keeps that pair."""
    from ouroboros.model_slots import own_lane_text

    if choice.get("kind") != "model":
        return ""
    if text := own_lane_text(choice["model"], choice["use_local"]):
        return text
    raise ValueError(f"{choice['model']!r} ends in “ (local)”, which the Main chat's model reads as this computer's "
                     "runtime; nothing was saved. A room can keep it as its own model.")


def new_room_choice(settings: Mapping[str, Any] | None = None, assigned: Mapping[str, Any] | None = None) -> dict:
    """Copy one model and ordinary tier from the Main chat. A start may assign a different model.
    Following Main copies its ordinary tier only when the chat has none in force and the start still uses Main.
    A seed drops on a model change. No grant, account, window or Ultrafast is ever copied."""
    if settings is None:
        from ouroboros import config

        settings = config.load_settings()
    chat_choice, tier, _consent = main_chat_saved(settings)
    choice = ordinary_model_choice(chat_choice)
    follows = choice["kind"] == "main"
    if tier == "fast":
        chat = main_chat_choice(settings)
        original = room_choices.processing_target(choice, chat_route(settings, choice), settings=settings)
        tier = shown_processing(chat, original)["processing_choice"]
    given = assigned if isinstance(assigned, Mapping) else {}
    named, copied = _tolerant_choice(given.get("model_choice"), "a new room's start"), True
    from ouroboros.provider_models import parse_model_route

    def _main_start_choice() -> dict:
        model, use_local = chat_route(settings, MAIN_REFERENCE)
        if use_local:
            from ouroboros.local_model import configured_local_model

            if local := configured_local_model(settings):
                model = local[0]
        return _tolerant_choice({"kind": "model", "model": model, "use_local": use_local}, "Main")

    def _matches_main_route(candidate: Mapping[str, Any]) -> bool:
        main_choice = _main_start_choice()
        if candidate.get("kind") != "model" or main_choice.get("kind") != "model":
            return False
        a = parse_model_route(candidate.get("model"), use_local=bool(candidate.get("use_local")))
        b = parse_model_route(main_choice.get("model"), use_local=bool(main_choice.get("use_local")))
        if a.local or b.local:
            return a.local == b.local
        return (a.kind, a.connection, a.model) == (b.kind, b.connection, b.model)

    copy_main_tier = follows and not tier
    if named["kind"] == "model":
        choice, copied = named, given.get("model_choice_copied") is True
        copy_main_tier = copy_main_tier and _matches_main_route(named)
    elif choice["kind"] != "model":
        choice = _main_start_choice()
    model = {"model_choice": choice, **({"model_choice_copied": True} if copied else {})} if choice["kind"] == "model" else {}
    if copy_main_tier:
        room_choices.copy_main_processing(model, settings, choice)
    elif tier and tier != "ultrafast":
        facts = {"processing_choice": tier, "processing_choice_copied": True}
        if tier == "fast":
            if not model:
                return model
            target = room_choices.processing_target(choice, settings=settings)
            if not shown_processing(chat, target)["processing_choice"]:
                return model
            facts.update(room_choices.tier_fields(chat))
        room_choices.write_processing(model, facts)
    return model


def model_choice_binds(project: Mapping[str, Any] | None) -> bool:
    """Whether the room's model is its owner's choice for that room: one it only started with is not."""
    return (project is not None and project_model_choice(project)["kind"] == "model"
            and project.get("model_choice_copied") is not True)


def model_choice_token(project_id: str, choice: Mapping[str, Any]) -> str:
    """A saved model choice as one opaque word: its writer answers with it, and a message sent as new work names
    it as the condition its acceptance compares (``saved_choice``). It says nothing of the tier."""
    said = [str(project_id or ""), choice.get("kind"), choice.get("model", ""), bool(choice.get("use_local"))]
    if choice.get("kind") == "rules":
        said.extend((ordinary_model_choice(choice), choice.get("fallback_copied") is True))
    return hashlib.sha256(json.dumps(said, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()[:24]


def saved_choice(drive_root: Any, project_id: str = "", *, project: Mapping[str, Any] | None = None,
                 settings: Mapping[str, Any] | None = None) -> dict:
    """The model and tier new work starts on in the named Project, or in the Main chat, as saved now, with the
    model's token; ``model_choice_copied`` beside a room's model its owner did not choose there. ``ValueError`` when the
    Project is unavailable. ``project``: its strict registry row where the caller's own read already holds it, so the
    registry is not read a second time; it meets the same rule."""
    if project is None:
        project = read_room(drive_root, project_id)
    else:
        from ouroboros.projects_registry import PROJECT_ACTIVE

        if project.get("id") != project_id or project.get("lifecycle") != PROJECT_ACTIVE:
            raise ValueError(f"Project {project_id!r} is unavailable")
    if project is None:
        saved = main_chat_choice(settings)
    else:
        choice = project_model_choice(project)
        saved = {"model_choice": choice, **project_processing(project, choice)}
        if choice["kind"] == "model" and project.get("model_choice_copied") is True:
            saved["model_choice_copied"] = True
        if not saved["processing_choice_copied"]:
            saved.pop("processing_choice_copied")
    return {**saved, "choice_token": model_choice_token(project_id, saved["model_choice"])}


class ModelChoiceChanged(ValueError):
    """A message sent as new work named a saved model choice that is no longer the room's: refused before
    anything was saved or handed over. ``reason_code`` is the typed fact a page acts on."""

    reason_code = "model_choice_changed"


MODEL_CHOICE_NOTICE_TEMPLATES = {
    "ws_model_choice_unconfirmed": ("The model for new work here could not be confirmed, so nothing was sent. "
                                   "Check the model, then send again."),
    "ws_model_choice_changed": ("The model for new work here was changed elsewhere before this message was saved. "
                               "Nothing was sent: check the model, then send again."),
}


def _room_saved_choice(root, chat_id: int, *, settings=None) -> dict:
    from ouroboros.project_admission import reserved_project_for_chat

    project = reserved_project_for_chat(root, chat_id) if chat_id != 1 else None
    if project is not None and not project:
        raise ValueError(f"Chat {chat_id!r} is not a room")
    project_id = str(project["id"]) if project else ""  # the destination it read, for a rules choice's intent
    return {**saved_choice(root, project_id, project=project, settings=settings), "project_id": project_id}


def new_work_choice(root, chat_id: int, text: str, reply: Any, token: Any, *, settings=None) -> dict | None:
    """What a web message sent as new work starts on: the room's saved model and tier as this first acceptance reads
    them, kept on the accepted row so every later reader takes the same answer. The frame only names the choice its
    owner's pick was answered with (``composer_cognition.model_choice_token``): one that is no longer saved raises
    ``ModelChoiceChanged``. ``None`` for a frame that asks for none and for words this chat does not answer
    (``answered_elsewhere``): neither spends the choice. ``accepted_web_choices`` first asks whether a letter's
    author still reads, once for the pick and the file."""
    from ouroboros.work_reply import answered_elsewhere

    if not isinstance(token, str) or not token or answered_elsewhere(text, reply):
        return None
    try:
        saved = _room_saved_choice(root, chat_id, settings=settings)
    except Exception as exc:
        raise ModelChoiceChanged(MODEL_CHOICE_NOTICE_TEMPLATES["ws_model_choice_unconfirmed"]) from exc
    if saved["choice_token"] != token:
        raise ModelChoiceChanged(MODEL_CHOICE_NOTICE_TEMPLATES["ws_model_choice_changed"])
    extra = {}
    if saved["model_choice"]["kind"] == "rules":  # what the rules' intent keeps of this acceptance (``route_rules``)
        from ouroboros.route_choice import live_route_scope
        from ouroboros.route_rules import saved_local_only, saved_routing_absent
        from ouroboros.routing_policy import policy_revision

        # An empty revision alone cannot distinguish no policy from an unreadable one. Keep the three facts from one view.
        with live_route_scope() if settings is None else nullcontext():
            extra = {"routing_revision": policy_revision(settings), "routing_room": str(saved.get("project_id") or ""),
                     **({"routing_local_only": True} if saved_local_only(settings) else {}),
                     **({"routing_policy_absent": True} if saved_routing_absent(settings) else {})}
    if saved.get("model_choice_copied") is True:
        extra["model_choice_copied"] = True
    tier = saved["processing_choice"]
    if tier in ACCELERATED_TIERS:
        from ouroboros.route_choice import PROCESSING_KEY, room_processing

        # A rollback can replay the pending dispatch. Older readers take a bare tier to other payers.
        extra[PROCESSING_KEY] = room_processing(saved)
        tier = ""
    return {"model_choice": saved["model_choice"], "processing_choice": tier, **extra}


def accepted_web_choices(root, chat_id, text, reply, token, attachments, shown=None):
    """Bind the room choice and the original's recipient when the owner sends. A letter's author can take the words
    without spending the room's pick; they get the original only if their addressed route matches the displayed one."""
    from ouroboros.owner_commands import read_command
    from ouroboros.peer_letter_reply import captured
    from ouroboros.tools.vision_media_recipient import media_uploads
    from ouroboros.work_reply import accepted_reply_attachment_route, letter_author, letter_author_reads

    if read_command(text).name:  # a host command, in a Reply too, chooses neither and waits for no read below
        return None, None
    letter = bool(captured(reply))
    original = media_uploads(attachments, root)
    quoted = reply.get("work_task_id") if isinstance(reply, dict) else None
    if not quoted and (token is not None or original) and letter_author_reads(root, reply):
        quoted = letter_author(reply)

    if not original:
        return (None if quoted else new_work_choice(root, chat_id, text, reply, token)), None
    from ouroboros.route_choice import live_route_scope

    with live_route_scope() as read:
        if quoted:
            pin = accepted_reply_attachment_route(root, quoted, attachments, reply=reply)
            if letter and pin and pin.get("key"):
                room_pin = _as_shown(accepted_room_attachment_route(root, chat_id, read=read), shown) or {}
                if (pin["model"], pin["key"]) != (room_pin.get("model"), room_pin.get("key")):
                    pin = {"task_id": pin["task_id"], "none":
                           "the letter's author could not be confirmed as the recipient shown at Send"}
            return None, pin
        assigned = new_work_choice(root, chat_id, text, reply, token, settings=_route_settings())
        return assigned, _as_shown(accepted_room_attachment_route(root, chat_id, assigned=assigned, read=read), shown)


def _route_settings():
    from ouroboros.route_choice import route_settings_view

    view = route_settings_view()
    return view[0] if view is not None else None


def accepted_room_attachment_route(root, chat_id, *, assigned=None, read=None):
    """Recipient in an owner ingress's live settings scope. The door proves which room it accepts for. Under the owner's
    model rules nobody is named: their plugin may choose the work's lead, never who gets an original."""
    from ouroboros.tools.vision_media_recipient import chosen_media_route

    if (settings := _route_settings()) is None:
        return None  # no current route was confirmed from an unreadable Settings document
    try:
        saved = assigned or _room_saved_choice(root, chat_id, settings=settings)
        if saved["model_choice"]["kind"] == "rules":
            return {"none": "no model was picked by name in the chat; pick one to send the original"}
        return chosen_media_route(saved["model_choice"], read=read)
    except (OSError, ValueError, RuntimeError):
        return None  # unavailable recipient means no native original, not a lost message


def _as_shown(pin, shown):
    """``pin`` when the window showed its model and that model's recipient at Send, else why the original is withheld:
    another one, or none. The recipient is the host's opaque word for one destination (``/api/state``,
    ``vision_media_recipient.recipient_witnesses``): the same model name on another endpoint, key or account, or sent as
    another role (Main's, or a chosen model's lead on Auto, read from the room's choice now), is another recipient."""
    from ouroboros.tools.vision_media_recipient import media_recipient_witness

    shown = shown if isinstance(shown, dict) else {}
    said = "a local model" if shown.get("use_local") is True else str(shown.get("model") or "")
    if not isinstance(pin, dict) or not pin.get("model"):  # the rules, our own lane or nothing confirmed
        if isinstance(pin, dict) and pin.get("none") or not shown.get("witness"):
            return pin
        return {"none": f"the window showed {said or 'a recipient'} when it was sent, and the room's own could not be confirmed"}
    if said != pin["model"]:
        return {"none": f"the window showed {said or 'no model'} when it was sent, and the room's model is now {pin['model']}"}
    if (witness := str(shown.get("witness") or "")) and witness == media_recipient_witness(pin):
        return pin
    return {"none": f"the connection of {said} the window showed when it was sent was "
                    f"{'another' if witness else 'not confirmed'} (endpoint, key or account)"}


def read_room(drive_root: Any, project_id: str = "", *, unregistered: bool = False) -> Mapping[str, Any] | None:
    """The active Project's strict registry row, or None for work without a room (Main). ``unregistered``: an id no
    Project holds answers ``{}``, the room a start would register; one held by a closing or gone Project never does."""
    if not project_id:
        return None
    from ouroboros import projects_registry as registry

    project = registry.get_reserved_project(drive_root, project_id, strict=True)
    if project is None and unregistered:
        return {}
    if project is None or project.get("lifecycle") != registry.PROJECT_ACTIVE:
        raise ValueError(f"Project {project_id!r} is unavailable")
    return project


def read_model_choice(drive_root: Any, project_id: str = "") -> dict:
    """The Project's strict registry choice, or a recorded follow for work without a room."""
    project = read_room(drive_root, project_id)
    return project_model_choice(project) if project is not None else dict(MAIN_REFERENCE)


def _update_room(drive_root: Any, project_id: str, change) -> Any:
    """Change one active row under the registry's existing write lock; ``change(row)`` returns its answer."""
    from ouroboros import projects_registry as registry

    with registry._file_write_lock(registry._registry_path(drive_root)):
        data = registry._load(drive_root, strict=True, project_id=project_id)
        project = next((row for row in data["projects"] if row["id"] == project_id
                        and row.get("lifecycle") == registry.PROJECT_ACTIVE), None)
        if project is None:
            raise ValueError(f"Project {project_id!r} is unavailable")
        answer = change(project)
        registry._save(drive_root, data)
    return answer


def _apply_project_model_choice(project: dict, previous: dict, current: dict, *, preserve_legacy: bool) -> tuple[dict, dict]:
    """Apply a choice whose recipient was checked on this locked row."""
    from ouroboros.remote_recipients import current_answer

    if (current_answer() or {}).get("media_scope"):  # the saved model's audio, PDF and video alone: no choice was made
        return previous, previous
    saved = _project_processing(project)
    room_choices.advance_generation(project)
    if current["kind"] == "rules":
        current = {"kind": "rules", "fallback": ordinary_model_choice(previous),
                   **({"fallback_copied": True} if project.get("model_choice_copied") is True
                      or previous.get("fallback_copied") is True else {})}
    project.pop("model_choice_copied", None)  # every other write here is a choice made for this room
    if (current != previous and saved["processing_choice_copied"]
            or saved["processing_choice"] == "ultrafast" and "rules" in (previous["kind"], current["kind"])):
        room_choices.write_processing(project, {"processing_choice": ""})
    elif saved["processing_choice"] in ACCELERATED_TIERS:
        # Preserve its recorded place, or explicitly mark an older choice unplaced, even on downgrade.
        if preserve_legacy and project.get("processing_choice") in ACCELERATED_TIERS:
            from ouroboros.settings_tier_boot import ProcessingUpdatePending

            if current != previous:
                raise ProcessingUpdatePending()
        else:
            room_choices.write_processing(project, saved)
    elif current != previous:
        project.pop("processing_choice_copied", None)
    if current == MAIN_REFERENCE:
        project.pop("model_choice", None)
    else:
        project["model_choice"] = current
    return previous, current


def update_project_model_choice_with_processing(drive_root: Any, project_id: str,
                                                choice: Mapping[str, Any]) -> tuple[dict, dict, dict]:
    """Return the saved row's tier fields, resolving Main outside the registry lock."""
    from ouroboros.remote_recipients import judge_room_choice, room_choice_engines
    from ouroboros.settings_tier_boot import preserving

    current = normalize_model_choice(choice)
    known = room_choice_engines(current)
    preserve_legacy = preserving(drive_root)

    def change(project):
        judge_room_choice(project, current, known=known)
        return (*_apply_project_model_choice(project, project_model_choice(project), current,
                                             preserve_legacy=preserve_legacy), project)
    previous, saved, row = _update_room(drive_root, project_id, change)
    return previous, saved, project_processing_fields(row)


def update_project_model_choice(drive_root: Any, project_id: str, choice: Mapping[str, Any]) -> tuple[dict, dict]:
    """Save this room's model choice. An explicit room tier stays, while a copied tier seed
    (``processing_choice_copied``) drops when switching models or rejoining Main. Every door (the composer,
    a request in chat) writes here: a model of its own on a server engine is judged on the row as this write
    reads it, and the owner's consent lands in the same write (``remote_recipients.judge_room_choice``)."""
    return update_project_model_choice_with_processing(drive_root, project_id, choice)[:2]


def _batch_registry(drive_root: Any) -> dict:
    """Check the registry and preserve every unrelated field, including legacy rows without defaults."""
    from ouroboros.project_admission import _strict_admission_snapshot

    try:
        return _strict_admission_snapshot(drive_root, allow_missing=True, identity_only=True, preserve_raw=True)[0]
    except (OSError, ValueError) as exc:
        raise room_choices.UnreadableRoomChoices("Cannot read the Project registry.") from exc


def update_projects_model_choice(drive_root: Any, project_ids: Any, choice: Mapping[str, Any], *,
                                 match_model: str = "") -> dict:
    """Choose for open active rooms, validating the full selection and every consent before applying it.

    A same-model choice can still turn a starting copy into an explicit binding. Keep the original counts
    by model, and the exact prior facts of every changed binding (including a lost tier seed) by room.
    """
    from ouroboros import projects_registry as registry
    from ouroboros.remote_recipients import judge_room_choice, room_choice_engines
    from ouroboros.settings_tier_boot import preserving

    current = normalize_model_choice(choice)
    if current["kind"] == "rules":
        raise ValueError("Choose Rules separately for each room.")
    match_clean = str(match_model or "").strip()
    known = room_choice_engines(current)
    preserve_legacy = preserving(drive_root)
    with registry._file_write_lock(registry._registry_path(drive_root)):
        data = _batch_registry(drive_root)
        matched, skipped = room_choices.select(data["projects"], project_ids, match_clean)
        for project, _ in matched:
            judge_room_choice(project, current, known=known)

        updated = claimed = 0
        previous_counts, before, sample_ids = {}, {}, []
        for project, saved in matched:
            previous = saved["model_choice"]
            if previous == current and not saved["model_choice_copied"]:
                continue
            _apply_project_model_choice(project, previous, current, preserve_legacy=preserve_legacy)
            room_choices.group(before, project["id"], **saved)
            claimed += saved["model_choice_copied"]
            if previous != current:
                updated += 1
                label = room_choices.choice_label(previous)
                previous_counts[label] = previous_counts.get(label, 0) + 1
                if len(sample_ids) < 20:
                    sample_ids.append(project["id"])
        if before:
            registry._save(drive_root, data)

    return {"ok": True, "scope": "room", "model_choice": current, **skipped,
            "updated_count": updated, "unchanged_count": len(matched) - updated,
            "copied_cleared_count": claimed, "before": list(before.values()),
            "previous_counts": previous_counts, "sample_project_ids": sample_ids,
            **({"match_model": match_clean} if match_clean else {})}


def update_project_processing_choice(drive_root: Any, project_id: str, tier: Any, *,
                                     if_target: str = "", shown: dict | None = None) -> tuple[str, str]:
    """A new acceleration requires the target from the displayed row. Reselection is also a choice."""
    from ouroboros.model_slots import normalize_call_tier
    from ouroboros.provider_connections import settings_snapshot
    from ouroboros.route_choice import following_route, live_route_scope, witnessed_settings_snapshot
    from ouroboros.settings_tier_boot import require_ready

    current = normalize_call_tier(tier)
    require_ready(drive_root, accelerated=current in ACCELERATED_TIERS)

    def change(row):
        choice = project_model_choice(row)
        previous = project_processing(row, choice)["processing_choice"]
        room_choices.advance_generation(row)
        if current == "ultrafast" and choice["kind"] == "rules":
            raise ChatRouteUnconfirmed(RULES_ULTRAFAST_REFUSAL)
        facts = {"processing_choice": current}
        target = room_choices.processing_target(choice, main)
        if current in ACCELERATED_TIERS:
            if (target.fast_connection or target.recipient or ordinary_model_choice(choice)["kind"] == "main") and (
                    _route_settings() is None or witnessed_settings_snapshot() != settings_snapshot()):
                raise ChatRouteUnconfirmed("The connection could not be confirmed. Reopen the model sheet and choose again.")
            require_target(target, if_target)
            if target.fast_connection and not target.account_for(current):
                raise ChatRouteUnconfirmed("This tier needs a saved API connection. Check it in Settings.")
            facts.update(target.binding(current))
        room_choices.write_processing(row, facts, cleared=True)
        if shown is not None:
            shown.update(processing_target=target.token)
        return previous, current

    with live_route_scope() as read:
        main = following_route("main", read=read)
        return _update_room(drive_root, project_id, change)


def project_processing_batch(drive_root: Any, body: dict, *, profile_scope: str) -> dict:
    """Set all or none. Restore and bind compare each named room independently, even after closure.
    Only bind can keep the generation. A lost bind response can be recovered with the identical request."""
    from ouroboros import projects_registry as registry
    from ouroboros.provider_connections import settings_snapshot
    from ouroboros.route_choice import following_route, live_route_scope, witnessed_settings_snapshot
    from ouroboros.settings_integrity import guard_settings_snapshot_mutation
    from ouroboros.settings_tier_boot import require_ready

    if not isinstance(profile_scope, str) or not profile_scope.strip():
        raise room_choices.RoomProfileChanged("The server could not confirm the data profile.")
    action = body["action"]
    if (action not in ("read", "set", "restore", "bind") or (action == "bind" and set(body) != {"action", "rooms"})
            or {"project_id", "scope", "confirmed", "if_unchanged", "recipient_confirmation",
                "if_target", "processing_target"} & body.keys()):
        raise ValueError("Use read, set, restore or bind with Project rooms only.")
    groups = {}
    if action == "read":
        if "project_ids" not in body or "rooms" in body or "processing" in body:
            raise ValueError("Read needs project_ids and optionally match_model.")
        data = _batch_registry(drive_root)
        matched, skipped = room_choices.select(data["projects"], body["project_ids"],
                                                body.get("match_model", "").strip(), read=True)
        with live_route_scope() as read:
            main, accounts = following_route("main", read=read), {}
            for row, state in matched:
                room_choices.group(groups, row["id"], profile_scope=profile_scope, expected=state,
                                   closed="closed" in row, **room_choices.batch_target(state["model_choice"], main, accounts))
        return {"ok": True, "rooms": list(groups.values()), **skipped}

    fast = body.get("processing") == "fast"
    with live_route_scope() if fast else nullcontext() as read:
        main = following_route("main", read=read) if fast else None
        targets = room_choices.processing_targets(body, profile_scope, main)
        if fast:
            stamp, readable = witnessed_settings_snapshot(), _route_settings() is not None
    require_ready(drive_root, accelerated=fast or action == "bind" or action == "restore" and any(
        desired.get("processing_choice") == "fast" for _, desired in targets.values()))
    guard_settings_snapshot_mutation()
    with registry._file_write_lock(registry._registry_path(drive_root)):
        data = _batch_registry(drive_root)
        by_id = {row["id"]: row for row in data["projects"]}
        conflicts, changed, unchanged = [], 0, 0
        moved = fast and (not readable or stamp != settings_snapshot())
        for pid, (expected, desired) in targets.items():
            project = by_id.get(pid)
            if moved and desired and (desired.get("processing_connection") or desired.get("processing_recipient")
                                      or ordinary_model_choice(expected["model_choice"])["kind"] == "main"):
                desired = None
            result = room_choices.compare_processing(project, action, expected, desired)
            if result == "update":
                if action != "bind":
                    room_choices.advance_generation(project)
                room_choices.write_processing(project, desired, cleared=True)
                changed += 1
            elif result == "unchanged":
                unchanged += 1
                if action != "bind":
                    continue
            else:
                conflicts.append({"project_id": pid, "reason": result})
                continue
            room_choices.group(groups, pid, profile_scope=profile_scope, expected=room_choices.snapshot(project),
                               **({} if action == "bind" else {"previous": room_choices.tier_fields(expected)}))
        if conflicts and action == "set":
            changed, groups = 0, {}
        if changed:
            registry._save(drive_root, data)
    return {"ok": not conflicts, "updated_count": changed, "unchanged_count": unchanged,
            "conflicts": conflicts, "rooms": list(groups.values())}


def cognition_from_settings(settings: Mapping[str, Any]) -> dict:
    return {"context_mode": normalize_context_mode(settings.get("OUROBOROS_CONTEXT_MODE", "max")),
            "effort_range": effort_range(settings),
            "subagents_mode": normalize_subagents_mode(settings.get("OUROBOROS_SUBAGENTS_MODE"))}


def cognition_overrides(cognition: Mapping[str, Any]) -> dict:
    """The non-secret room values; snapshot callers retain only Context/Effort."""
    effort = cognition["effort_range"]
    return {"OUROBOROS_CONTEXT_MODE": cognition["context_mode"],
            "OUROBOROS_SUBAGENTS_MODE": normalize_subagents_mode(cognition.get("subagents_mode")),
            **{key: effort[field] for key, field in zip(EFFORT_RANGE_KEYS, ("min", "recommended", "max"))}}


def main_cognition(settings: Mapping[str, Any] | None = None) -> dict:
    from ouroboros import config
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK

    settings = config.load_settings() if settings is None else settings
    with SETTINGS_ENV_LOCK:
        projected = dict(os.environ)
        config.apply_settings_to_env(settings, environ=projected)
    raw_mode = projected.get("OUROBOROS_CONTEXT_MODE") or settings.get("OUROBOROS_CONTEXT_MODE", "max")
    cognition = {**cognition_from_settings(projected), "context_mode": normalize_context_mode(raw_mode)}
    # A retired auto-Low or bare-env Low view is not an owner choice; a fresh unconfigured install's Low is.
    if (cognition["context_mode"] == "low"
            and not owner_declared_low(projected.get("OUROBOROS_CONTEXT_MODE_AUTO_LOW"))
            and (projected.get("OUROBOROS_CONTEXT_MODE") or config.SETTINGS_PATH.exists())):
        cognition["context_mode"] = "max"
    return cognition


def new_room_cognition(baseline: Mapping[str, Any]) -> dict:
    """A new room's cognition: a copy of Main's as ``main_cognition`` reads it, its saved Context included
    (owner 29.11.2026)."""
    return copy.deepcopy(dict(baseline))


def project_cognition(project: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict:
    """Legacy rows use the pre-migration baseline; saved choices never follow Main."""
    saved = project.get("cognition")
    return (cognition_from_settings(cognition_overrides(saved)) if isinstance(saved, Mapping)
            else {**copy.deepcopy(dict(baseline)), "subagents_mode": "auto"})


def read_cognition(drive_root: Any, project_id: str = "", *, settings: Mapping[str, Any] | None = None) -> dict:
    baseline = main_cognition(settings)  # settings before registry: the write order, too
    if not project_id:
        return baseline
    from ouroboros.projects_registry import get_project

    project = get_project(drive_root, project_id, strict=True)
    if project is None:
        raise ValueError(f"Project {project_id!r} is unavailable")
    return project_cognition(project, baseline)


def _seed_rows(data: dict, baseline: Mapping[str, Any]) -> bool:
    changed = False
    for row in data["projects"]:
        if "cognition" not in row:
            row["cognition"] = {**copy.deepcopy(dict(baseline)), "subagents_mode": "auto"}
            changed = True
    return changed


def ensure_project_cognition(drive_root: Any, *, baseline: Mapping[str, Any] | None = None) -> None:
    """Freeze existing rooms before Main changes, or during ordinary boot reconcile."""
    from ouroboros import projects_registry as registry

    path = registry._registry_path(drive_root)
    if not path.exists():
        return
    baseline = main_cognition() if baseline is None else baseline
    with registry._file_write_lock(path):
        data = registry._load(drive_root, strict=True, project_id="")
        if _seed_rows(data, baseline):
            registry._save(drive_root, data)


def ensure_project_processing_migrated(drive_root: Any, raw_settings: Mapping[str, Any] | None = None) -> int:
    """One-time upgrade migration for retired ``OUROBOROS_PROCESSING_PREFERENCE`` on concrete Project rooms.

    Copies a valid non-empty legacy global tier onto active concrete Project rooms whose ``processing_choice`` is
    blank and has never been explicitly cleared. Model edits share the choice generation but do not choose a tier.
    Leaves the watermark unstamped when targeting another data root or when settings/registry cannot be read cleanly,
    and preserves a pending tier in ``state/migrations.json`` if primary ``projects.json`` recovery is still in flight.
    """
    from ouroboros import config, projects_registry as registry
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, normalize_processing_preference
    from ouroboros.project_admission import could_be_first_registry
    from ouroboros.settings_integrity import read_settings_json_strict
    from ouroboros.settings_tier_boot import preserving
    from ouroboros.startup_migrations import stamp, watermarks
    from ouroboros.utils import update_json_locked

    # A supplied pre-image comes from the settings writer, already under its lock.
    # Only the standalone boot migration may fetch a missing reader capability.
    allow_git = raw_settings is None
    marks = watermarks(drive_root)
    if marks.get("retired_global_processing_rooms_v1"):
        return 0
    if raw_settings is None:
        if Path(drive_root).resolve() != Path(config.DATA_DIR).resolve():
            return 0  # another installation's root: never copy this process's settings or stamp it done
        try:
            raw_settings = read_settings_json_strict(config.SETTINGS_PATH, behind_writer=True)
        except FileNotFoundError:
            raw_settings = {}
        except Exception:
            return 0  # unreadable / in-progress write: leave watermark unstamped for the next boot
        # Re-read watermarks after settings.json so a concurrent save that recorded pending and purged
        # the retired key is observed before deciding whether the migration has nothing left to copy.
        marks = watermarks(drive_root)
        if marks.get("retired_global_processing_rooms_v1"):
            return 0
    saved = raw_settings.get(PROCESSING_PREFERENCE_KEY) if isinstance(raw_settings, Mapping) else None
    legacy = ""
    for value in (saved, marks.get("retired_global_processing_rooms_pending")):
        try:
            legacy = normalize_processing_preference(value)
        except ValueError:
            continue
        if legacy:
            break
    migrated = 0
    path = registry._registry_path(drive_root)
    if legacy:
        legacy_fast = legacy == "fast" and preserving(drive_root, allow_git=allow_git)
        if not path.exists():
            if not could_be_first_registry(drive_root):
                if marks.get("retired_global_processing_rooms_pending") != legacy:
                    stamp(drive_root, retired_global_processing_rooms_pending=legacy)
                return 0  # recoverable primary loss: keep pending tier until registry recovery completes
        else:
            with registry._file_write_lock(path):
                data = registry._load(drive_root, strict=True, project_id="")
                for row in data["projects"]:
                    if (room_choices.active(row) and row.get("processing_choice", "") == ""
                            and room_choices.saved_snapshot(row)["model_choice"]["kind"] == "model"
                            and "processing_accelerated" not in row and not row.get("processing_choice_cleared")):
                        if legacy_fast:
                            row["processing_choice"] = legacy  # exactly what a rolled-back reader's migration would save
                        else:
                            room_choices.write_processing(row, {"processing_choice": legacy})
                        migrated += 1
                if migrated:
                    registry._save(drive_root, data)
        done_marks: dict[str, Any] = {"retired_global_processing_rooms_v1": 1}
        if marks.get("retired_global_processing_rooms_pending"):
            done_marks["retired_global_processing_rooms_pending"] = ""
        stamp(drive_root, **done_marks)
        return migrated
    # Atomically stamp completion only if no concurrent settings writer recorded a pending tier meanwhile.
    target = Path(drive_root) / "state" / "migrations.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    update_json_locked(
        target,
        lambda current: (current if current.get("retired_global_processing_rooms_v1")
                         or current.get("retired_global_processing_rooms_pending")
                         else {**current, "retired_global_processing_rooms_v1": 1}),
        strict_existing_dict=True,
    )
    return 0


def preserve_project_cognition(settings: Mapping[str, Any], settings_path: Path, *,
                               saved: Mapping[str, Any] | None = None,
                               tier_chosen: bool = False,
                               data_dir: Any = None) -> None:
    """Settings-write prologue; the caller already owns the settings file lock. A write leaving each document key
    Main's cognition reads as ``saved`` holds it cannot move it, whatever the environment supplies: no registry read."""
    from ouroboros import config
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, normalize_processing_preference
    from ouroboros.startup_migrations import stamp, watermarks

    if isinstance(saved, Mapping) and PROCESSING_PREFERENCE_KEY in saved:
        migration_root = Path(data_dir) if data_dir is not None else settings_path.parent
        try:
            ensure_project_processing_migrated(migration_root, raw_settings=saved)
        except Exception as exc:
            # Never abort an unrelated settings write when the project registry or watermark file is corrupt/locked.
            # Persist the pending tier in migrations.json when writable; if migrations.json itself is unreadable,
            # retain the retired key in the outgoing document so the next healthy boot still has the source tier.
            pending_recorded = False
            try:
                legacy = normalize_processing_preference(saved.get(PROCESSING_PREFERENCE_KEY))
            except ValueError:
                legacy = ""
            if legacy:
                try:
                    if not watermarks(migration_root).get("retired_global_processing_rooms_v1"):
                        stamp(migration_root, retired_global_processing_rooms_pending=legacy)
                    pending_recorded = True
                except Exception:
                    pending_recorded = False
                # If the rooms still need this seed, only a write that made no conflicting choice can put it back.
                if not pending_recorded and isinstance(settings, dict) and PROCESSING_PREFERENCE_KEY not in settings:
                    if tier_chosen:
                        from ouroboros.settings_integrity import SettingsPublicationRefused
                        raise SettingsPublicationRefused("room_tier_unrecorded", (  # the client says "Not saved"
                            "Projects still need the old processing tier. Repair state/migrations.json before "
                            "changing tiers. You can save other settings now."))
                    settings[PROCESSING_PREFERENCE_KEY] = legacy
            log.warning("Deferred retired global processing room migration during settings write: %s", exc)

    if saved is not None and all(saved.get(key) == settings.get(key) for key in (
            *COGNITION_KEYS, "OUROBOROS_CONTEXT_MODE_AUTO_LOW", EFFORT_FORMAT_KEY)):
        return
    loaded = config.load_settings_lock_held()
    current = main_cognition(loaded)
    if current != cognition_from_settings({**loaded, **settings}):
        # The file's parent is its actual data root, including isolated readers
        # that replace SETTINGS_PATH without replacing the module's DATA_DIR.
        ensure_project_cognition(settings_path.parent, baseline=current)


def update_project_cognition(drive_root: Any, project_id: str, *, context_mode: str | None = None,
                             effort_range: Mapping[str, str] | None = None,
                             subagents_mode: str | None = None) -> tuple[dict, dict]:
    """Update just this room's decision under the registry's existing write lock."""
    baseline = main_cognition()

    def change(project: dict) -> tuple[dict, dict]:
        previous = project_cognition(project, baseline)
        current = copy.deepcopy(previous)
        if context_mode is not None:
            current["context_mode"] = context_mode
        if effort_range is not None:
            current["effort_range"] = dict(effort_range)
        if subagents_mode is not None:
            current["subagents_mode"] = subagents_mode
        project["cognition"] = current
        return previous, current
    return _update_room(drive_root, project_id, change)


def request_project_id(body: Mapping[str, Any]) -> str:
    """Exact optional room identity; never sanitize a different id into this one."""
    from ouroboros.project_facts import explicit_project_id_ok

    value = body.get("project_id", "")
    if not isinstance(value, str) or (value and not explicit_project_id_ok(value)):
        raise ValueError("project_id must name an existing Project, or be empty for Main")
    return value

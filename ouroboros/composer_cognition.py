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
Work admitted on it carries both the destination and, for API, the settings writer's random connection revision.
Only its own calls to that destination ask Ultrafast (``route_choice.task_processing``), independently of later
chip picks. A named profile follows its name and Auto its source's pool; neither identifies an individual account.
A changed or unproven API connection takes the ordinary tier without inheriting old consent.
A new room copies every other tier and never Ultrafast.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import re
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Mapping

from ouroboros.context_mode_compat import normalize_context_mode, owner_declared_low
from ouroboros.settings_scales import EFFORT_FORMAT_KEY, EFFORT_RANGE_KEYS, effort_range, normalize_subagents_mode

log = logging.getLogger(__name__)

COGNITION_KEYS = ("OUROBOROS_CONTEXT_MODE", *EFFORT_RANGE_KEYS, "OUROBOROS_SUBAGENTS_MODE")
# The Main chat's own model (a route label, blank: follows Main) and tier (blank: Default) for new work there.
MAIN_CHAT_MODEL_KEY, MAIN_CHAT_PROCESSING_KEY = "OUROBOROS_MAIN_CHAT_MODEL", "OUROBOROS_MAIN_CHAT_PROCESSING"
MAIN_CHAT_RULES_KEY = "OUROBOROS_MAIN_CHAT_RULES"
# A room follows Main (its owner's choice, and a row without one) or has one route; a reference is never a pin.
MAIN_REFERENCE = {"kind": "main"}
MODEL_CHOICE_KINDS = ("main", "model", "rules")
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")


def normalize_model_choice(raw: Any) -> dict:
    """The canonical room choice; ``ValueError`` names what is wrong. Empty is Main's reference.

    A route is checked against the one route grammar only: the catalog suggests, it never admits, so an
    unknown or unlisted model stays the owner's choice, and a route Settings holds for Main, however long,
    is the same route in a room that begins on it and in the leads it gives. Locality is its own field (a
    `` (local)`` label becomes it, except where the choice states the network lane: a network id may itself end
    so, ``parse_model_route``); a subscription route is never local."""
    if raw is None or raw == "":
        return dict(MAIN_REFERENCE)
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raise ValueError("The model choice must be a JSON object") from None
    if not isinstance(raw, Mapping):
        raise ValueError("The model choice must be an object with a kind")
    kind = raw.get("kind")
    if kind == "main":
        return {"kind": kind}
    if kind == "rules":
        fallback = raw.get("fallback")
        if isinstance(fallback, Mapping) and fallback.get("kind") == "model":
            return {"kind": kind, "fallback": normalize_model_choice(fallback),
                    **({"fallback_copied": True} if raw.get("fallback_copied") is True else {})}
        return {"kind": kind, "fallback": dict(MAIN_REFERENCE)}
    if kind != "model":
        raise ValueError("The model choice kind must be main, model or rules")
    from ouroboros.provider_models import parse_claudexor_model, parse_model_route

    model, use_local = raw.get("model"), raw.get("use_local", False)
    if not isinstance(model, str) or not model.strip() or _CONTROL.search(model):
        raise ValueError("A chosen model is a route of printable characters")
    if not isinstance(use_local, bool):
        raise ValueError("use_local must be true or false")
    # Only a stated network lane is passed on: on a stated local one the parser names any text local, which would
    # skip the refusal of a local subscription below. A removed label leaves the route it labelled, read as written.
    parts = parse_model_route(model, use_local=False if raw.get("use_local") is False else None)
    if parts.local:
        model, use_local = parts.model.strip(), True
        parts = parse_model_route(model, use_local=False)
    elif not parts.valid or not parts.model.strip():
        raise ValueError(f"{model.strip()!r} is not a model route")
    model = model.strip()
    if parts.kind == "claudexor":
        parse_claudexor_model(model)
        if use_local:
            raise ValueError("A subscription model never runs on the local lane")
    return {"kind": "model", "model": model, "use_local": use_local}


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


def _project_saved_tier(project: Mapping[str, Any]) -> str:
    return _tolerant_tier(project.get("processing_choice"), f"Project {project.get('id')!r}")


def project_processing_choice(project: Mapping[str, Any]) -> str:
    """The Project's own tier for new work. A legacy Ultrafast beside Rules names no recipient."""
    tier = _project_saved_tier(project)
    return "" if tier == "ultrafast" and project_model_choice(project)["kind"] == "rules" else tier


RULES_ULTRAFAST_REFUSAL = "Ultrafast requires a concrete recipient. Choose a model before confirming it."


class ChatRouteUnconfirmed(ValueError):
    """The chat's Ultrafast was not confirmed for the recipient of new work; nothing was saved."""


def main_chat_saved(settings: Mapping[str, Any]) -> tuple[dict, str, str]:
    """The Main chat's settings as saved: its model choice, its tier's word and the consent word an Ultrafast was
    saved with (``""`` for any other tier). Whether that Ultrafast is in force is ``main_chat_choice``'s answer."""
    route = str(settings.get(MAIN_CHAT_MODEL_KEY) or "").strip()
    # The stored local label is the choice's locality (``main_chat_route_setting``), never part of the model's name.
    local = route.endswith(" (local)")
    choice = (_tolerant_choice({"kind": "model", "model": route.removesuffix(" (local)"), "use_local": local},
                               "the Main chat") if route else dict(MAIN_REFERENCE))
    if settings.get(MAIN_CHAT_RULES_KEY) is True:
        choice = {"kind": "rules", "fallback": choice}
    saved = settings.get(MAIN_CHAT_PROCESSING_KEY)
    word, _, consent = saved.partition("@") if isinstance(saved, str) else (saved, "", "")
    tier = _tolerant_tier(word, "the Main chat")
    return choice, (tier if tier == "ultrafast" or not consent else ""), consent  # only Ultrafast is saved with a word


def main_chat_choice(settings: Mapping[str, Any] | None = None, *, withheld: bool = False) -> dict:
    """The Main chat's ``model_choice`` and ``processing_choice`` for new work there, read from the settings document
    as it is now (or from ``settings``, a read of it the caller already holds). Never Main the role's own binding.

    A saved Ultrafast answers only while its consent names where that work would run now
    (``gateway.owner_effort.chat_ultrafast_route``: the same model, locality and profile), and then names that
    destination (``processing_route``: ``[model, use_local, account]``) for the work's carrier; otherwise the tier
    reads Default, and ``withheld`` adds ``processing_withheld: "ultrafast"`` so the page can say why."""
    if settings is None:
        from ouroboros import config

        settings = config.load_settings()
    choice, tier, consent = main_chat_saved(settings)
    bound = None
    if tier == "ultrafast":
        from ouroboros.gateway.owner_effort import chat_ultrafast_route

        bound = chat_ultrafast_route(settings, choice, consent)
        if bound is None:
            return {"model_choice": choice, "processing_choice": "",
                    **({"processing_withheld": "ultrafast"} if withheld else {})}
    result = {"model_choice": choice, "processing_choice": tier}
    if bound:
        result["processing_route"], connection = bound
        if connection:
            result["processing_connection"] = connection
    return result


def chat_consent_word(destination: list, connection: str = "") -> str:
    """What Main chat Ultrafast was confirmed for, by name and (API only) random saved revision.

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
    """The row fields a new Project starts with, once, from one settings read: a concrete model and the Main chat's
    visible ordinary tier. The model is ``assigned``, what its start was allowed to name for the room
    (``control_models.start_choice``), else what new work in the Main chat would run on: its own choice, or Main's
    route where it follows Main (the resolver every route consumer shares, never a momentary fallback), marked as not
    chosen for this room. When the Main chat follows Main with no tier of its own and no unrelated concrete model was
    assigned for the room, Main's ordinary tier (never Ultrafast) is copied once and marked ``processing_choice_copied``
    so choosing Main or another model in that room drops the seed in one tap. A Main whose route names no model choice
    leaves the room following it. Ultrafast is never copied, nor is any consent to a server engine."""
    if settings is None:
        from ouroboros import config

        settings = config.load_settings()
    chat_choice, tier, _consent = main_chat_saved(settings)
    # Any ordinary tier copied from Main Chat (or Main) at room creation is a seed until the room's owner chooses there.
    choice, tier_copied = ordinary_model_choice(chat_choice), bool(tier and tier != "ultrafast")
    given = assigned if isinstance(assigned, Mapping) else {}
    named, copied = _tolerant_choice(given.get("model_choice"), "a new room's start"), True
    from ouroboros.gateway.models import _local_model_entry
    from ouroboros.gateway.owner_effort import _effective_main_route
    from ouroboros.provider_models import parse_model_route

    def _main_start_choice() -> dict:
        main = _effective_main_route(dict(settings))
        local = _local_model_entry(dict(settings)) if main["use_local"] else None
        return _tolerant_choice({"kind": "model", "model": local["id"] if local else main["model"],
                                 "use_local": main["use_local"]}, "Main")

    def _matches_main_route(candidate: Mapping[str, Any]) -> bool:
        main_choice = _main_start_choice()
        if candidate.get("kind") != "model" or main_choice.get("kind") != "model":
            return False
        a = parse_model_route(candidate.get("model"), use_local=bool(candidate.get("use_local")))
        b = parse_model_route(main_choice.get("model"), use_local=bool(main_choice.get("use_local")))
        if a.local or b.local:
            return a.local == b.local
        return (a.kind, a.connection, a.model) == (b.kind, b.connection, b.model)

    copy_main_tier = False
    if named["kind"] == "model":
        choice, copied = named, given.get("model_choice_copied") is True
        copy_main_tier = ordinary_model_choice(chat_choice)["kind"] == "main" and not tier and _matches_main_route(named)
    elif choice["kind"] != "model":
        choice = _main_start_choice()
        copy_main_tier = not tier
    if copy_main_tier:
        from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, PROCESSING_PREFERENCES, model_role_option

        try:
            main_tier = str(model_role_option(MODEL_PROCESSING_PREFERENCES_KEY, "main", settings=dict(settings)) or "")
        except ValueError:
            main_tier = ""
        if main_tier in PROCESSING_PREFERENCES:
            tier, tier_copied = main_tier, True
    model = {"model_choice": choice, **({"model_choice_copied": True} if copied else {})} if choice["kind"] == "model" else {}
    processing = ({"processing_choice": tier, **({"processing_choice_copied": True} if tier_copied else {})}
                  if tier and tier != "ultrafast" else {})
    return {**model, **processing}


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
        saved = {"model_choice": project_model_choice(project), "processing_choice": project_processing_choice(project)}
        if saved["model_choice"]["kind"] == "model" and not model_choice_binds(project):
            saved["model_choice_copied"] = True
        if saved["processing_choice"] and project.get("processing_choice_copied") is True:
            saved["processing_choice_copied"] = True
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
    # An Ultrafast confirmed for one destination is assigned with it, so the work asks it of that one alone.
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
    return {"model_choice": saved["model_choice"], "processing_choice": saved["processing_choice"], **extra,
            **{key: saved[key] for key in ("model_choice_copied", "processing_route", "processing_connection") if key in saved}}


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


def _apply_project_model_choice(project: dict, current: dict) -> tuple[dict, dict, str, bool]:
    from ouroboros.remote_recipients import current_answer, judge_room_choice

    previous = project_model_choice(project)
    judge_room_choice(project, current)  # refuses before anything changes
    if (current_answer() or {}).get("media_scope"):  # the saved model's audio, PDF and video alone: no choice was made
        return previous, previous, project_processing_choice(project), project.get("processing_choice_copied") is True
    if current["kind"] == "rules":
        current = {"kind": "rules", "fallback": ordinary_model_choice(previous),
                   **({"fallback_copied": True} if project.get("model_choice_copied") is True
                      or previous.get("fallback_copied") is True else {})}
    project.pop("model_choice_copied", None)  # every other write here is a choice made for this room
    if current != previous and project.pop("processing_choice_copied", None) is True:
        # A tier copied once from Main drops when the room rejoins Main or moves to another model.
        project.pop("processing_choice", None)
    if "rules" in (previous["kind"], current["kind"]) and _project_saved_tier(project) == "ultrafast":
        # No recipient is bound by the rules. A legacy tier left on a ruled room must not come back on exit either.
        project.pop("processing_choice", None)
        project.pop("processing_choice_copied", None)
    if current == MAIN_REFERENCE:
        project.pop("model_choice", None)
    else:
        project["model_choice"] = current
    return previous, current, project_processing_choice(project), project.get("processing_choice_copied") is True


def update_project_model_choice_with_processing(drive_root: Any, project_id: str,
                                                choice: Mapping[str, Any]) -> tuple[dict, dict, str, bool]:
    """Save this room's model choice and return ``(previous, current, processing_choice, processing_choice_copied)``
    from the same registry write lock, avoiding a second read after commit."""
    current = normalize_model_choice(choice)
    return _update_room(drive_root, project_id, lambda project: _apply_project_model_choice(project, current))


def update_project_model_choice(drive_root: Any, project_id: str, choice: Mapping[str, Any]) -> tuple[dict, dict]:
    """Save this room's model choice. An explicit room tier stays, while a copied tier seed
    (``processing_choice_copied``) drops when switching models or rejoining Main. Every door (the composer,
    a request in chat) writes here: a model of its own on a server engine is judged on the row as this write
    reads it, and the owner's consent lands in the same write (``remote_recipients.judge_room_choice``)."""
    previous, current, _, _ = update_project_model_choice_with_processing(drive_root, project_id, choice)
    return previous, current


def _room_choice_matches(previous: Mapping[str, Any], match_model: str) -> bool:
    """Whether a concrete ``kind == 'model'`` room choice matches ``match_model`` (exact route or lane/connection prefix).

    Never matches ``{"kind": "main"}`` rooms so batch filters cannot silently detach rooms following Main.
    Local-lane rooms match only ``local``/``local::`` or exact ``<model> (local)`` filters.
    """
    if previous.get("kind") != "model":
        return False
    needle = str(match_model or "").strip()
    if not needle:
        return True
    model = str(previous.get("model") or "").strip()
    use_local = bool(previous.get("use_local"))
    low_needle = needle.lower()
    if low_needle in ("local", "local::"):
        return use_local or model.lower().startswith("local::") or model.endswith(" (local)")
    if use_local:
        if low_needle.startswith("local::"):
            rest = needle.split("::", 1)[1].strip()
            return bool(rest) and (model == rest or model.startswith(rest) if rest.endswith("/") else model == rest or model.startswith(rest + "/"))
        return needle == f"{model} (local)"
    if model == needle:
        return True
    from ouroboros.provider_connections import PROVIDER_KINDS
    from ouroboros.provider_models import parse_model_route

    parsed = parse_model_route(model, use_local=False)
    if not parsed.valid:
        return False
    # Normalize "<kind>@default" / "<kind>@default::..." to built-in default connection filters.
    norm_needle = needle
    default_only = False
    if "@" in norm_needle:
        head, tail = norm_needle.split("@", 1)
        if head.lower() in PROVIDER_KINDS:
            if tail.lower() == "default":
                norm_needle, default_only = head.lower(), True
            elif tail.lower().startswith("default::"):
                norm_needle, default_only = f"{head.lower()}::{tail.split('::', 1)[1]}", True
    low_norm = norm_needle.lower()
    if "::" not in norm_needle and "/" not in norm_needle and "@" not in norm_needle:
        return parsed.kind == low_norm and (not default_only or not parsed.connection)
    if low_norm.endswith("::"):
        prefix_head = norm_needle[:-2]
        if "@" in prefix_head:
            k, c = prefix_head.split("@", 1)
            return parsed.kind == k.lower() and parsed.connection == c
        return parsed.kind == prefix_head.lower() and not parsed.connection
    if "@" in norm_needle and "::" not in norm_needle:
        k, c = norm_needle.split("@", 1)
        return parsed.kind == k.lower() and parsed.connection == c
    if "::" in norm_needle:
        head, rest = norm_needle.split("::", 1)
        rest = rest.strip()
        if "@" in head:
            k, c = head.split("@", 1)
            if parsed.kind != k.lower() or parsed.connection != c:
                return False
        else:
            if parsed.kind != head.lower() or parsed.connection:
                return False
        if not rest:
            return True
        if rest.endswith(("/", "=", ":")):
            return parsed.model.startswith(rest)
        return parsed.model == rest or parsed.model.startswith(rest + "/") or parsed.model.startswith(rest + "=")
    # Bare route or prefix (default OpenRouter storage e.g. "anthropic/claude-opus-5.5" or "anthropic/").
    if parsed.kind == "openrouter" and not parsed.connection:
        if norm_needle.endswith("/"):
            return parsed.model.startswith(norm_needle)
        return parsed.model == norm_needle or parsed.model.startswith(norm_needle + "/")
    return False


def _choice_label(choice: Mapping[str, Any]) -> str:
    if choice.get("kind") == "rules":
        return "rules"
    if choice.get("kind") != "model":
        return "main"
    model = str(choice.get("model") or "").strip()
    return f"{model} (local)" if choice.get("use_local") else model


def update_projects_model_choice(
    drive_root: Any,
    project_ids: Any,
    choice: Mapping[str, Any],
    *,
    match_model: str = "",
) -> dict:
    """Atomically update multiple active rooms' ``model_choice`` under a single registry write lock.

    ``project_ids`` is ``"*"`` (every ``PROJECT_ACTIVE`` room; archived/closed rows skipped and counted)
    or a non-empty list of explicit active room ids (missing/inactive ids raise ``ValueError``).
    When ``match_model`` is non-empty, only rooms with concrete ``kind == "model"`` matching it are
    updated; rooms following Main (``kind == "main"``) are never detached and are counted in
    ``following_main_skipped_count``. Runs ``judge_room_choice`` on every matched row before mutating
    any row (all-or-nothing).
    """
    from ouroboros import projects_registry as registry
    from ouroboros.remote_recipients import judge_room_choice

    current = normalize_model_choice(choice)
    if current["kind"] == "rules":
        raise ValueError("Choose Rules separately for each room.")
    match_clean = str(match_model or "").strip()
    wildcard = project_ids == "*"
    explicit_ids: list[str] = []
    if not wildcard:
        if not isinstance(project_ids, (list, tuple)) or not project_ids:
            raise ValueError("project_id must be a room id, a non-empty list of room ids, or '*'.")
        seen: set[str] = set()
        for raw in project_ids:
            if not isinstance(raw, str) or not raw.strip():
                raise ValueError("Each project_id entry must be a non-empty string.")
            pid = raw.strip()
            if pid not in seen:
                seen.add(pid)
                explicit_ids.append(pid)

    with registry._file_write_lock(registry._registry_path(drive_root)):
        data = registry._load(drive_root, strict=True)
        rows = data.get("projects") or []
        archived_skipped = 0
        if wildcard:
            candidates = []
            for row in rows:
                if row.get("lifecycle") == registry.PROJECT_ACTIVE:
                    candidates.append(row)
                else:
                    archived_skipped += 1
        else:
            active_by_id = {
                row["id"]: row for row in rows
                if isinstance(row, dict) and row.get("id") and row.get("lifecycle") == registry.PROJECT_ACTIVE
            }
            missing = [pid for pid in explicit_ids if pid not in active_by_id]
            if missing:
                raise ValueError(f"Project {missing[0]!r} is unavailable")
            candidates = [active_by_id[pid] for pid in explicit_ids]

        following_main_skipped = 0
        matched: list[dict] = []
        for project in candidates:
            prev = project_model_choice(project)
            if match_clean:
                if prev.get("kind") != "model":
                    following_main_skipped += 1
                    continue
                if not _room_choice_matches(prev, match_clean):
                    continue
            matched.append(project)

        # All-or-nothing recipient/consent check BEFORE mutating any room.
        for project in matched:
            judge_room_choice(project, current)

        updated_count = 0
        unchanged_count = 0
        copied_cleared_count = 0
        previous_counts: dict[str, int] = {}
        sample_ids: list[str] = []
        for project in matched:
            copied_before = "model_choice_copied" in project
            previous, saved, _, _ = _apply_project_model_choice(project, current)
            if copied_before and "model_choice_copied" not in project:
                copied_cleared_count += 1
            if previous == saved:
                unchanged_count += 1
            else:
                updated_count += 1
                lbl = _choice_label(previous)
                previous_counts[lbl] = previous_counts.get(lbl, 0) + 1
                if len(sample_ids) < 20:
                    sample_ids.append(str(project.get("id") or ""))
        if updated_count > 0 or copied_cleared_count > 0:
            registry._save(drive_root, data)

    return {
        "ok": True,
        "scope": "room",
        "model_choice": current,
        "updated_count": updated_count,
        "unchanged_count": unchanged_count,
        "archived_skipped_count": archived_skipped,
        "following_main_skipped_count": following_main_skipped,
        "previous_counts": previous_counts,
        "sample_project_ids": sample_ids,
        **({"match_model": match_clean} if match_clean else {}),
    }


def update_project_processing_choice(drive_root: Any, project_id: str, tier: Any) -> tuple[str, str]:
    """Save just this room's processing tier (``""``: Default); its model choice stays."""
    from ouroboros.model_slots import normalize_call_tier

    current = normalize_call_tier(tier)

    def change(project: dict) -> tuple[str, str]:
        if current == "ultrafast" and project_model_choice(project)["kind"] == "rules":
            raise ChatRouteUnconfirmed(RULES_ULTRAFAST_REFUSAL)
        previous = project_processing_choice(project)
        project.pop("processing_choice_copied", None)
        if current:
            project["processing_choice"] = current
        else:
            project.pop("processing_choice", None)
        return previous, current
    return _update_room(drive_root, project_id, change)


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
    blank, guarded by ``state/migrations.json`` so it runs at most once per install and never overwrites later edits.
    Leaves the watermark unstamped when targeting another data root or when settings/registry cannot be read cleanly,
    and preserves a pending tier in ``state/migrations.json`` if primary ``projects.json`` recovery is still in flight.
    """
    from ouroboros import config, projects_registry as registry
    from ouroboros.model_slots import PROCESSING_PREFERENCE_KEY, normalize_processing_preference
    from ouroboros.project_admission import could_be_first_registry
    from ouroboros.settings_integrity import read_settings_json_strict
    from ouroboros.startup_migrations import stamp, watermarks
    from ouroboros.utils import update_json_locked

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
    legacy = ""
    if isinstance(raw_settings, Mapping) and PROCESSING_PREFERENCE_KEY in raw_settings:
        try:
            legacy = normalize_processing_preference(raw_settings.get(PROCESSING_PREFERENCE_KEY))
        except ValueError:
            legacy = ""
    if not legacy and marks.get("retired_global_processing_rooms_pending"):
        try:
            legacy = normalize_processing_preference(marks.get("retired_global_processing_rooms_pending"))
        except ValueError:
            legacy = ""
    migrated = 0
    path = registry._registry_path(drive_root)
    if legacy:
        if not path.exists():
            if not could_be_first_registry(drive_root):
                if marks.get("retired_global_processing_rooms_pending") != legacy:
                    stamp(drive_root, retired_global_processing_rooms_pending=legacy)
                return 0  # recoverable primary loss: keep pending tier until registry recovery completes
        else:
            with registry._file_write_lock(path):
                data = registry._load(drive_root, strict=True, project_id="")
                for row in data["projects"]:
                    if ((row.get("lifecycle") or registry.PROJECT_ACTIVE) == registry.PROJECT_ACTIVE
                            and project_model_choice(row)["kind"] == "model"
                            and not project_processing_choice(row)):
                        row["processing_choice"] = legacy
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

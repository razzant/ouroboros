"""What goes to a server engine: shown before it is chosen, consented in the same write, checked against the actual
target before anything is sent.

The recipient (``IDENTITY``) is one server engine as this Mac reaches it and the model source used there: the connection
name, its SSH address and engine home, the store and SSH principal its check proved when the owner trusted it
(``remote_engines.trust_store``) and the source of ``claudexor@<engine>::<source>=<model>``, the provider that answers.
Two sources on one engine and store are two recipients; a re-pointed engine or another store is another one. Trust
(``OUROBOROS_ENGINE_TRUST``) admits the agent sessions the owner places there (``remote_placement``), nothing more.

What goes there is a scope (``SCOPES``), consented for one complete recipient in one place:

- ``main``, ``safety``, ``light``, ``vision``, ``consciousness``: Main's route and each role whose empty slot follows
  it (``route_choice.following_route``), in ``OUROBOROS_ENGINE_SCOPES``, a list of ``{IDENTITY..., "scope"}`` that only
  the settings writers' judgement mints; ``main_chat`` there is only for new Main-chat work on its own model;
- ``room``: one room's own model, in that room's registry row (``ROOM_KEY``), written with its choice;
- ``work`` and ``work_safety`` (its checks): one work alone, a role switched on its wait card (held by its wait,
  ``model_wait``, handed to the check by ``llm_claudexor``) or its own model set on its card (``metadata.lead``'s
  ``recipient``, ``owner_model``; a later choice of that very recipient keeps it, beside cited words as
  ``owner_recipient``). A consent for a work's conversation never carries its checks' data.
- Routing rules: the chosen lead and its inheriting supervisor reach only the current recipient for the recorded
  lead approval. The rules grant neither a manual model choice nor permission for another role.

An earlier or incomplete record confers nothing and is never completed.
Audio, PDF and video require an explicit extension for the same recipient and scope. Existing grants, the rules' lead
approval among them, authorize their original data. The owner requests the extension with
``recipient_confirmation.media_scope``.

Saving. ``judge_settings_write`` runs in ``config.prepare_settings_for_persist`` under the document lock for every
settings writer, ``judge_room_choice`` inside the room's own registry write (``composer_cognition``), and
``judge_work_switch`` before a wait card or a work's card accepts a move of that work alone. Each previews what would
newly go to an active engine (trusted, accepting new sessions) with no consent there: per recipient, each scope that
starts going and what it carries, and, where Safety's checks would go there or its own checker moves onto such an
engine (no new data, still the owner's choice), the checker it has now and the one it would get, nothing preselected.
Unanswered, nothing is saved or
claimed (409 ``remote_recipient_unconfirmed`` with the preview); ``recipient_confirmation`` ``{"fingerprint",
"checker"?}`` on the same request answers it and the consent lands in the same write as the change. An answer to
another composition is refused with the new one, even when the new one needs none. ``{"preview": true}`` answers the
preview and writes nothing; ``engine`` names what already routes to that engine with no consent. Only an owner door
carries an answer (``owner_answer``); a stored consent is never taken from a request. A confirmed recipient authorizes
nothing else: Safety's guard judges a moved checker by the door's own authority, so ``send`` saves only through a door
that has it (Settings' Safety-model writer). The Main chat's model choice does not move Safety. ``keep`` sets Safety's
slot to the checker it has now, route and options unchanged, a server's only while its checks stay confirmed there.

Sending. ``admit_send`` runs before a model operation's upload to a server engine (``llm_claudexor``), on the
recipient its gateway reached (the tunnel's address and home, the store its handshake proved) and the target's source.
The purpose is where the call runs, not only its label: inside a Safety check (``checking``) every call is ``safety``,
its fallbacks and repair included; ``main``, ``reviewer:main`` and the following roles are their own; ``lead`` is its
work's (its room's row, and Main's while that room follows Main; with no room, Main's or, for consciousness work,
consciousness'); a nanny's is its parent's; an agent's or reviewer's row placed there needs the engine's trust alone
(``remote_engines.admit_new_work``); any other purpose is refused. A work's room is read once per decision by the
host's one room rule (``_room_now``), so a helper lives where its root does. A work that speaks for a place
(``_speaks_for_place``) carries that conversation: consciousness' consent there, the one listing place conversations,
must stand beside its own, and only a start stamp that stood for that place counts; the owner's private work that
merely began there needs its own alone. A record that cannot be read now refuses; nothing answers from an older view.
A refused check holds its action (``safety``).
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import re
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

SCOPES_KEY = "OUROBOROS_ENGINE_SCOPES"
MAIN_CHAT_SCOPE = "main_chat"  # a chat choice, not a model role
ROOM_KEY = "model_recipients"  # a room's registry row: the recipients its own model may reach
STARTED_KEY = "started_recipient"  # host-stamped start confirmation for this work's own recipient
OWNER_RECIPIENT_KEY = "owner_recipient"  # in a cited lead: the owner's card confirmation it kept, apart from the words
WORK_MEDIA_KEY = "media_recipient"  # extends an inherited grant without giving the work a base grant
CONFIRMATION_FIELD = "recipient_confirmation"  # a request flag beside the change, never a setting
UNCONFIRMED = "remote_recipient_unconfirmed"
SEND_REFUSAL = "remote_scope_unconfirmed"
MEDIA_REFUSAL = "remote_media_unconfirmed"
CHECKER_CHOICES = ("keep", "send")
IDENTITY = ("engine", "ssh_host", "engine_home", "store", "principal", "source")
#: What a work may point one check at (``owner_citation.shown_rows``).
_SHOWN_WORDS = ("; a work can also show its checks a message or a card answer of yours from another conversation, a private "
                "one included, with what you wrote in that chat after it and how it was changed")
#: What each scope carries there, as the owner reads it before confirming.
SCOPES: Dict[str, str] = {
    "main": "Main's conversations, work in Main on its own model, the rooms that follow Main (a room set to follow it "
            "later too) and reviews run on Main's model, with the memory each can read, other rooms' memory included",
    MAIN_CHAT_SCOPE: "New work on the Main chat's own model and its inheriting nannies: its conversation and memory, "
                     "which can include other rooms' memory. Not Safety, other model roles or Projects.",
    "safety": "Safety checks of actions in every room and place: each action as the check reads it (what it would "
              "send or change, and where), the messages that led to it, your rules and the places' notes, and earlier "
              "verdicts" + _SHOWN_WORDS,
    "light": "Light's short jobs: memory drafts, names and translations, each with the text it needs",
    "vision": "Image reading: the images and the request about them",
    "consciousness": "Background consciousness and its turns in places: its wakes, the place conversations it answers "
                     "and the memory it reads",
    "room": "This room's work on its own model: its conversations and the memory it can read, which can include other "
            "rooms' memory",
    "work": "This work's calls in this role until it ends: its conversation and the memory it can read",
    "work_safety": "This work's Safety checks until it ends: each action as the check reads it, the messages that led to "
                   "it, your rules and the places' notes" + _SHOWN_WORDS,
}
SETTINGS_SCOPES = ("main", "safety", "light", "vision", "consciousness", MAIN_CHAT_SCOPE)
MEDIA_SCOPES = ("main", "vision", MAIN_CHAT_SCOPE, "room", "work")
_MEDIA_CARRIES = "Audio, PDF and video sent for this model to read, with the request about them"
FOLLOWING_ROLES = ("light", "safety", "vision", "consciousness")  # the slots an empty value lets follow Main
_FIELD_MAX = 400
_FINGERPRINT = re.compile(r"[0-9a-f]{32}")
_NO_BASE = ("This work may no longer send this model anything on that server engine, and Media sharing only adds files to that "
            "permission. Choose the model again and confirm what goes there first. Nothing was saved.")
_CHANGED = "What goes to a server engine changed since it was shown: look at it again. Nothing was saved."
_ANSWER: contextvars.ContextVar = contextvars.ContextVar("ouroboros_recipient_answer", default=None)
_CHECKING: contextvars.ContextVar = contextvars.ContextVar("ouroboros_recipient_checking", default=False)
_MAIN_CHAT_CHOICE: contextvars.ContextVar = contextvars.ContextVar("ouroboros_main_chat_choice", default=False)
_REVIEW_ROW: contextvars.ContextVar = contextvars.ContextVar("ouroboros_recipient_review_row", default=None)


class RecipientsUnconfirmed(Exception):
    """A change that would send what the owner has not consented to a server engine: nothing is saved. ``view`` is
    the preview to show; never a ``ValueError`` (a room's writer reads those as an unavailable room)."""

    code = UNCONFIRMED

    def __init__(self, view: Dict[str, Any], message: str = ""):
        self.view = view
        super().__init__(message or unconfirmed_words(view))


class RecipientPreview(Exception):
    """A ``{"preview": true}`` answer: the preview of the change, which is not saved."""

    code = "remote_recipient_preview"

    def __init__(self, view: Dict[str, Any]):
        self.view = view
        super().__init__("Preview only: nothing was saved.")


# --- the recipient and the consents ------------------------------------------------------------------------------

def recipient(engine: Any, ssh_host: Any, engine_home: Any, store: Any, principal: Any,
              source: Any) -> Optional[Dict[str, str]]:
    """A complete recipient, else ``None`` (a part unknown is never filled in)."""
    return complete(dict(zip(IDENTITY, (engine, ssh_host, engine_home, store, principal, source))))


def complete(raw: Any) -> Optional[Dict[str, str]]:
    """``raw``'s recipient when every part is printable text, else ``None``."""
    values = [raw.get(key) for key in IDENTITY] if isinstance(raw, Mapping) else []
    if not values or not all(isinstance(value, str) and value and len(value) <= _FIELD_MAX and value.isprintable()
                             for value in values):
        return None
    return dict(zip(IDENTITY, values))


def same(one: Optional[Mapping[str, Any]], other: Optional[Mapping[str, Any]]) -> bool:
    return one is not None and other is not None and all(one.get(key) == other.get(key) for key in IDENTITY)


def normalize_grants(raw: Any) -> Tuple[List[Dict[str, str]], str]:
    """``(grants, note)`` of ``OUROBOROS_ENGINE_SCOPES``: each complete ``{IDENTITY..., "scope"}``; ``note`` says what
    confers nothing (an earlier form, an unreadable value, an incomplete entry)."""
    if raw is None or raw == "":
        return [], ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return [], f"{SCOPES_KEY} is unreadable; it confers nothing."
    if not isinstance(raw, list):
        return [], f"{SCOPES_KEY} is in an earlier form; it confers nothing until confirmed again."
    grants: List[Dict[str, str]] = []
    for item in raw:
        found = complete(item)
        scope = item.get("scope") if isinstance(item, Mapping) else None
        if found and scope in SETTINGS_SCOPES:
            _merge_grant(grants, {**found, "scope": scope, **_media_field(item)})
    dropped = len(raw) - len(grants)
    return grants, (f"{SCOPES_KEY}: {dropped} entries are incomplete and confer nothing." if dropped else "")


def _media_field(record: Mapping[str, Any]) -> Dict[str, Any]:
    return {"media": True} if record.get("media") is True else {}


def _matches(one: Mapping[str, Any], other: Optional[Mapping[str, Any]], media: bool = False) -> bool:
    return same(one, other) and (not media or one.get("media") is True)


def _merge_grant(grants: list, entry: dict) -> None:
    for grant in grants:
        if grant.get("scope") == entry.get("scope") and same(grant, entry):
            if entry.get("media") is False:
                grant.pop("media", None)
            else:
                grant.update(_media_field(entry))
            return
    grants.append(entry)


def granted(grants: List[Mapping[str, Any]], found: Optional[Mapping[str, Any]], scope: str, *, media: bool = False) -> bool:
    return any(grant.get("scope") == scope and _matches(grant, found, media) for grant in grants)


def room_consents(project: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The complete recipients a room's own model may reach (``ROOM_KEY``)."""
    raw = project.get(ROOM_KEY) if isinstance(project, Mapping) else None
    return [{**found, **_media_field(item)} for item in raw if (found := complete(item))] if isinstance(raw, list) else []


# --- engines and routes as settings tell them ---------------------------------------------------------------------

def engines(settings: Optional[Mapping[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Each saved engine: label, SSH address, engine home, the store and SSH principal its trust is bound to ("" while
    untrusted) and whether it accepts new sessions. Read from settings (``None``: this process's): no host contacted."""
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME, engine_connection_rows, trust_store

    return {str(row["name"]): {"engine": str(row["name"]), "label": str(row.get("label") or "").strip() or str(row["name"]),
                               "ssh_host": str(row.get("ssh_host") or ""),
                               "engine_home": str(row.get("engine_home") or DEFAULT_ENGINE_HOME),
                               "store": trust_store(row), "principal": str(row.get("trusted_principal") or ""),
                               "enabled": row.get("enabled", True) is not False}
            for row in engine_connection_rows(settings)}


def _source(model: str) -> str:
    from ouroboros.provider_models import parse_claudexor_model

    try:
        return parse_claudexor_model(model)[0]
    except ValueError:
        return ""


def _remote_engine(model: str, use_local: Optional[bool] = None) -> str:
    """The server engine ``model`` names on its lane (``None``: a typed text or a row, whose label is its lane)."""
    from ouroboros.provider_models import claudexor_engine
    return claudexor_engine(model, use_local=use_local)

def _unavailable(engine: str) -> str:
    return f"The server engine {engine!r} is unavailable (unconfigured, untrusted or switched off). Nothing was changed."

def _engine_active(known: Mapping[str, Mapping[str, Any]], found: Mapping[str, Any]) -> bool:
    facts = known.get(str(found.get("engine") or ""))
    return bool(facts and facts["enabled"] and facts["store"] and all(facts[k] == found.get(k) for k in ("ssh_host", "engine_home", "store", "principal")))

def _scope_active(settings: Optional[Mapping[str, Any]], known: Mapping[str, Mapping[str, Any]], scope: str, found: Mapping[str, Any], *, media: bool = False) -> bool:
    grants = _standing(normalize_grants(_reader(settings)(SCOPES_KEY) or None)[0], known)
    return granted(grants, found, scope, media=media) and any(route["scope"] == scope and same(route["recipient"], found) for route in routes(settings))


def configured_recipient(connection: str, source: str) -> Optional[Dict[str, str]]:
    """Resolve a trusted engine's stable identity from current local settings; no gateway or catalog I/O."""
    return _configured_recipient(engines(_live_settings()), connection, source)


def _configured_recipient(known: Mapping[str, Mapping[str, Any]], connection: str, source: str) -> Optional[Dict[str, str]]:
    if not (facts := known.get(connection)) or not facts["enabled"]:
        return None
    return recipient(connection, facts["ssh_host"], facts["engine_home"], facts["store"], facts["principal"], source)

def _reaches(known: Mapping[str, Mapping[str, Any]], model: str, use_local: bool) -> Optional[Dict[str, str]]:
    """The recipient ``model`` reaches on an active engine (trusted, accepting new sessions), else ``None``."""
    return _configured_recipient(known, _remote_engine(model, use_local), _source(model))


def route_recipient(model: str, settings: Mapping[str, Any]) -> tuple[Optional[Dict[str, str]], str]:
    """Recipient and saved label for a route on a trusted engine, without contacting the engine."""
    known = engines(settings)
    found = _reaches(known, model, False)
    return (found, known[found["engine"]]["label"]) if found else (None, "")


def _reader(settings: Optional[Mapping[str, Any]]) -> Callable[[str], Any]:
    if settings is not None:
        return settings.get
    from ouroboros.settings_integrity import runtime_setting

    return lambda key: runtime_setting(key, "")


def _follows(role: str, read) -> str:
    """The role ``role`` follows because its own slot is empty: ``light`` (Safety on Light's slot), ``main``, or ""."""
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    if role == "main" or str(read(MODEL_ROLE_SETTINGS[role]) or "").strip():
        return ""
    return "light" if role == "safety" and str(read(MODEL_ROLE_SETTINGS["light"]) or "").strip() else "main"


def _checker_managed() -> bool:
    """A deployment's checker walks its own routes only, which never name an owner's engine (``deployment_policy``)."""
    try:
        from ouroboros.deployment_policy import checker

        return checker() is not None
    except Exception:  # an unreadable policy shows Safety's own route: more is said, never less
        log.warning("Deployment checker unreadable; Safety's route is shown as the settings name it", exc_info=True)
        return False


def routes(settings: Optional[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Main and each role that follows it whose route reaches an active server engine now:
    ``{"scope", "role", "model", "follows", "recipient"}``."""
    from ouroboros.route_choice import following_route

    read, known, found = _reader(settings), engines(settings), []
    for role in ("main", *FOLLOWING_ROLES):
        if role == "safety" and _checker_managed():
            continue
        model, local = following_route(role, read=read)
        reached = _reaches(known, model, local)
        if reached:
            found.append({"scope": role, "role": role, "model": model, "follows": _follows(role, read), "recipient": reached})
    if chat := _main_chat_recipient(settings, known):
        found.append(chat)
    return found


def _main_chat_route(settings: Optional[Mapping[str, Any]]) -> Tuple[str, bool]:
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY, main_chat_saved

    choice = main_chat_saved({MAIN_CHAT_MODEL_KEY: _reader(settings)(MAIN_CHAT_MODEL_KEY)})[0]
    return str(choice.get("model") or ""), bool(choice.get("use_local"))


def _main_chat_recipient(settings: Optional[Mapping[str, Any]], known: Mapping[str, Mapping[str, Any]]) -> dict | None:
    model, local = _main_chat_route(settings)
    found = _reaches(known, model, local)
    return {"scope": MAIN_CHAT_SCOPE, "role": "lead", "model": model, "recipient": found} if found else None



def main_chat_choice_is_confirmed(settings: Mapping[str, Any]) -> bool:
    """Before a repeated pick can be a no-op, its complete, enabled recipient and grant must still be current."""
    known = engines(settings)
    if route := _main_chat_recipient(settings, known):
        return granted(normalize_grants(settings.get(SCOPES_KEY))[0], route["recipient"], MAIN_CHAT_SCOPE)
    return False


def _standing(grants: List[Dict[str, str]], known: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, str]]:
    """The grants still bound to a trusted engine as it is (address, home, store, SSH principal); another drops."""
    return [grant for grant in grants if (facts := known.get(grant["engine"])) and all(
        facts[key] == grant[key] for key in ("ssh_host", "engine_home", "store", "principal"))]


# --- the preview -------------------------------------------------------------------------------------------------

def _shown(known: Mapping[str, Mapping[str, Any]], sends: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The preview of ``sends`` (each with its ``recipient``), one entry per recipient, bound by a fingerprint."""
    grouped: Dict[tuple, Dict[str, Any]] = {}
    for send in sends:
        found = send["recipient"]
        entry = grouped.setdefault(tuple(found[key] for key in IDENTITY),
                                   {**found, "label": known[found["engine"]]["label"], "sends": []})
        entry["sends"].append({key: value for key, value in send.items() if key != "recipient" and (value or key == "media")})
    view: Dict[str, Any] = {"needed": bool(sends), "recipients": list(grouped.values())}
    return view


def preview(before: Mapping[str, Any], after: Mapping[str, Any], *, engine: str = "", authority: bool = False,
            following: Tuple[str, ...] | Callable[[], Tuple[str, ...]] = (), pinnable: bool = True,
            options_note: str = "", media_scope: str = "") -> Dict[str, Any]:
    """What a settings change from ``before`` to ``after`` (effective settings) newly sends with no consent: each
    route that starts reaching an active engine's recipient there (or, asked by ``engine``, every route reaching it
    unconsented); ``checker`` when Safety is among them or its checker itself moves onto an active engine (``needed``
    says only whether new data goes); ``fingerprint`` binding all of it ("" when nothing is asked). ``following``
    names the rooms that follow Main, or a callable that does; it is read only when Main's scope is actually sent,
    so an unrelated settings record never reads the room registry."""
    known = engines(after)
    grants = _standing(normalize_grants(before.get(SCOPES_KEY))[0], known)
    old = {_key(route) for route in routes(before)}
    sends = []
    for route in routes(after):
        scope, found = route["scope"], route["recipient"]
        # A role with no model of its own reads no original (``vision_media.media_route``): it has no extension to give.
        selected = scope == media_scope and not route.get("follows") and (not engine or found["engine"] == engine)
        base = granted(grants, found, scope)
        rich = not granted(grants, found, scope, media=True) if selected else None
        ordinary = (found["engine"] == engine if engine and not media_scope else _key(route) not in old)
        if selected or (not base and ordinary):
            if scope == "main" and callable(following):
                following = following()
            sends.append({**route, **_carries(scope, base, rich),
                          "rooms_following": list(following) if scope == "main" else []})
    view = _shown(known, sends)
    if any(send["scope"] == "safety" for send in sends) or _checker_moves_there(before, after, known):
        view["checker"] = _checker(before, after, authority, pinnable)
    if options_note:
        view["options_note"] = options_note
    view["fingerprint"] = _fingerprint(view) if sends or "checker" in view else ""
    return view


def _carries(scope: str, base: bool, media: Optional[bool]) -> Dict[str, Any]:
    if media is None:
        return {"carries": SCOPES[scope]}
    if not media:
        return {"carries": "Remove permission for audio, PDF and video for this choice. Any separate permissions stay as they are.", "media": False}
    return {"carries": _MEDIA_CARRIES if base else f"{SCOPES[scope]}. {_MEDIA_CARRIES}", "media": True}


def _checker_moves_there(before: Mapping[str, Any], after: Mapping[str, Any],
                         known: Mapping[str, Mapping[str, Any]]) -> bool:
    """Whether Safety's checker itself moves onto an active engine (say, another model of a provider its checks are
    already confirmed for there): no new data goes, yet keeping or moving the checker stays the owner's answer."""
    from ouroboros.route_choice import following_route

    if _checker_managed():
        return False
    moved = following_route("safety", read=after.get)
    return moved != following_route("safety", read=before.get) and _reaches(known, *moved) is not None


def _key(route: Mapping[str, Any]) -> tuple:
    return (route["scope"], *(route["recipient"][key] for key in IDENTITY))


def _checker(before: Mapping[str, Any], after: Mapping[str, Any], authority: bool, pinnable: bool) -> Dict[str, Any]:
    """The checker Safety has now (``readiness``: ``configured``, ``missing`` or ``unknown`` as far as this Mac can
    tell) and the two answers: ``keep`` it as it is, or ``send`` the checks there (where the door may move the checker,
    or confirming the recipient moves nothing), each with why not."""
    from ouroboros.provider_models import model_has_credentials_in_settings, provider_for_model
    from ouroboros.route_choice import following_route

    model, local = following_route("safety", read=before.get)
    server = _remote_engine(model, local)
    if local:
        readiness = "configured" if str(before.get("LOCAL_MODEL_SOURCE") or "").strip() else "missing"
    elif provider_for_model(model, use_local=False) == "claudexor":
        readiness = "unknown"  # an engine's accounts are its own fact
    else:
        readiness = "configured" if model_has_credentials_in_settings(model, dict(before), use_local=False) else "missing"
    why = _not_kept(before, after, model, server, readiness, pinnable, local=local)
    moved = following_route("safety", read=after.get)  # ``next``: the checker this change would give it
    stays = following_route("safety", read=before.get) == moved
    out: Dict[str, Any] = {"previous": {"model": model, "use_local": bool(local), "follows": _follows("safety", before.get),
                                        "readiness": readiness}, "next": {"model": moved[0], "use_local": bool(moved[1])},
                           "keep": not why, "send": bool(authority) or stays}
    if why:
        out["keep_reason"] = why
    if not out["send"]:
        out["send_reason"] = "Safety's checker moves only through its own owner settings, which this change cannot use."
    return out


def _not_kept(before: Mapping[str, Any], after: Mapping[str, Any], model: str, server: str, readiness: str,
              pinnable: bool, *, local: bool = False) -> str:
    """Why the checker Safety has now cannot stay ("" when it can): a change that itself sets Safety's model or options,
    a checker that could not answer, one Safety's own slot cannot name (``_keep_checker`` writes it there), or one on a
    server engine that would take no new work after the change or whose checks were never confirmed for that
    recipient."""
    if not pinnable:
        return "This change itself sets or resets Safety's model or its options, so keeping the checker it has now is not part of it."
    if not local and model.endswith(" (local)"):  # Safety's own slot reads that label as this computer's runtime
        return (f"Its network model {model!r} ends in “ (local)”, which Safety's own model setting reads as this "
                "computer's runtime, so it cannot be kept there by this change. Choose Safety's model in Settings › "
                "Models first, or send the checks with this change.")
    if readiness == "missing":
        return "It has no key or local runtime here, so it could not answer."
    if not server:
        return ""
    known = engines(after)
    reached = _reaches(known, model, False)
    if reached is None:
        return f"Its engine {server!r} takes no new work now (untrusted, switched off or removed), so it cannot stay there."
    if not granted(_standing(normalize_grants(before.get(SCOPES_KEY))[0], known), reached, "safety"):
        return (f"Its checks were never confirmed for {server!r} with {reached['source']!r}, so they cannot stay there "
                "without that confirmation.")
    return ""


def _fingerprint(view: Mapping[str, Any]) -> str:
    """The digest of everything a preview shows, so an answer binds that exact composition."""
    shown = {"recipients": view.get("recipients", []), "checker": view.get("checker")}
    if view.get("options_note"):
        shown["options_note"] = view["options_note"]
    text = json.dumps(shown, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


_PIN_KEYS = ("OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_MODEL_CONTEXT_WINDOWS",
             "OUROBOROS_MODEL_PROCESSING_PREFERENCES")  # what keeping the checker writes (model_slots' keys)
_ROUTE_NAMES = {"main": "Main", "light": "Light", "safety": "Safety checks", "vision": "Image reading",
                "consciousness": "Background consciousness", MAIN_CHAT_SCOPE: "Main chat"}


def unconfirmed_words(view: Mapping[str, Any]) -> str:
    """One owner-facing sentence for a refused change (the preview carries the rest)."""
    parts = []
    for found in view.get("recipients") or ():
        names = [str(send.get("room_name") or "") if send.get("scope") == "room" else "This work" if send.get("scope")
                 == "work" else _ROUTE_NAMES.get(str(send.get("scope")), str(send.get("role"))) for send in found.get("sends") or ()]
        parts.append(f"{found.get('label') or found.get('engine')} · {found.get('source')}: {', '.join(names)}")
    if not parts:
        return ("This change moves where Safety checks actions: keep the checker it has now, or move its checks with "
                "it. Nothing was saved.") if view.get("checker") else _CHANGED
    return ("This change sends to a server engine what you have not confirmed there (" + "; ".join(parts)
            + "). Confirm it, or choose otherwise. Nothing was saved.")


# --- the owner's answer ------------------------------------------------------------------------------------------

def normalize_answer(raw: Any) -> Optional[Dict[str, Any]]:
    """The owner's ``recipient_confirmation``: ``None`` when absent, else ``{"preview", "fingerprint", "checker",
    "engine"}``; ``ValueError`` names a malformed one (nothing is judged on it)."""
    from ouroboros.remote_engines import CONNECTION_NAME

    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) - {"preview", "fingerprint", "checker", "engine", "media_scope"}:
        raise ValueError(f"{CONFIRMATION_FIELD} must be an object: preview, fingerprint, checker, engine, media_scope.")
    wants = raw.get("preview", False)
    fingerprint, checker, engine = (raw.get(key, "") for key in ("fingerprint", "checker", "engine"))
    if wants not in (True, False) or not all(isinstance(value, str) for value in (fingerprint, checker, engine)):
        raise ValueError(f"{CONFIRMATION_FIELD}: preview is true or false; fingerprint, checker and engine are text.")
    if fingerprint and not _FINGERPRINT.fullmatch(fingerprint):
        raise ValueError(f"{CONFIRMATION_FIELD}.fingerprint must be the one a preview gave.")
    if checker not in ("", *CHECKER_CHOICES) or (engine and not CONNECTION_NAME.fullmatch(engine)):
        raise ValueError(f"{CONFIRMATION_FIELD}: checker is keep or send; engine names a saved engine.")
    if wants == bool(fingerprint) or (wants and checker):
        raise ValueError(f"{CONFIRMATION_FIELD} asks for a preview (preview: true) or answers one (its fingerprint).")
    media_scope = raw.get("media_scope", "")
    if media_scope not in ("", *MEDIA_SCOPES):
        raise ValueError(f"{CONFIRMATION_FIELD}.media_scope must name the model choice being confirmed.")
    return {"preview": wants, "fingerprint": fingerprint, "checker": checker, "engine": engine, **(
        {"media_scope": media_scope} if media_scope else {})}


def _selected_media(*scopes: str) -> str:
    scope = (_ANSWER.get() or {}).get("media_scope", "")
    if scope and scope not in scopes:
        raise RecipientsUnconfirmed({"needed": False, "recipients": [], "fingerprint": ""}, _CHANGED)
    return scope


def current_answer() -> Optional[Dict[str, Any]]:
    """The owner's answer the writes judged now carry (``owner_answer``), else ``None``."""
    return _ANSWER.get()


@contextlib.contextmanager
def owner_answer(answer: Optional[Dict[str, Any]]) -> Iterator[None]:
    """An owner door's answer (``normalize_answer``) for the judgements inside: set from the request by the seam of
    every settings writer door (``gateway.settings._run_settings_writer``) and the wait card's, never by a task."""
    token = _ANSWER.set(answer)
    try:
        yield
    finally:
        _ANSWER.reset(token)


def _answered(view: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The owner's answer to ``view``: a preview asked raises it; an unconfirmed or changed one refuses; ``None`` when
    nothing needs an answer."""
    answer = _ANSWER.get()
    if answer and answer["preview"]:
        raise RecipientPreview(view)
    given = answer["fingerprint"] if answer else ""
    if given and given != view["fingerprint"]:  # an answer to another composition, even one needing none now
        raise RecipientsUnconfirmed(view, _CHANGED)
    if not view["fingerprint"]:
        return None
    if not given:
        raise RecipientsUnconfirmed(view)
    return answer


def confirm_routing_recipients(recipients: list[dict], fingerprint: str) -> None:
    """The standard Settings confirmation envelope for all exact destinations of a routing profile."""
    view = {"needed": bool(recipients), "recipients": recipients, "fingerprint": fingerprint}
    answer = current_answer()
    if answer and (answer["engine"] or answer["checker"] or answer.get("media_scope")):  # no profile carries an original
        raise RecipientsUnconfirmed(view, "Confirm this routing profile's recipients. Nothing was saved.")
    if recipients and not answer:
        raise RecipientsUnconfirmed(view, "Review where this routing profile sends data. Nothing was saved.")
    _answered(view)


# --- the three writers' judgements --------------------------------------------------------------------------------

def _effective(document: Mapping[str, Any], *, present: bool = True, network: bool = False) -> Dict[str, Any]:
    """The settings a document runs on (defaults, environment, proposals, deployment policy), as routes read them."""
    from ouroboros import config
    from ouroboros.server_runtime import apply_runtime_provider_defaults

    raw = dict(document)
    if network:
        # Resolve proposals too without temporary Local choices, not just the lane on the resulting route.
        raw.update(dict.fromkeys(("USE_LOCAL_MAIN", "USE_LOCAL_LIGHT", "USE_LOCAL_CONSCIOUSNESS", "USE_LOCAL_FALLBACK"), False))
    return apply_runtime_provider_defaults(config.settings_of_document(raw, present=present))[0]


def _saved_settings() -> Dict[str, Any]:
    from ouroboros import config
    from ouroboros.settings_integrity import read_settings_json_strict

    stored = read_settings_json_strict(config.SETTINGS_PATH)
    return _effective(stored or {}, present=isinstance(stored, dict))


def _following_rooms() -> Tuple[str, ...]:
    """The active rooms that follow Main now, by name (shown with Main's scope; unreadable: none named)."""
    from ouroboros import config
    from ouroboros import projects_registry as registry
    try:
        rows = registry.list_reserved_projects(config.SETTINGS_PATH.parent)
    except Exception:
        log.warning("Rooms unreadable: Main's preview names none of them", exc_info=True)
        return ()
    return tuple(str(row.get("name") or row.get("id") or "") for row in rows
                 if row.get("lifecycle") == registry.PROJECT_ACTIVE and _follows_main(row))


def _may_reach_a_server(*documents: Mapping[str, Any]) -> bool:
    """Whether any engine is saved (in a document, or an operator's variable standing in): else nothing can go."""
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY
    from ouroboros.settings_integrity import read_environ

    values = [document.get(ENGINE_CONNECTIONS_KEY) for document in documents]
    values.append(read_environ().get(ENGINE_CONNECTIONS_KEY))
    return any(value not in (None, "", [], "[]") for value in values)


def _keep_stored(prepared: Dict[str, Any], stored: Mapping[str, Any]) -> None:
    """The record as stored: a request never authors it."""
    if SCOPES_KEY in stored:
        prepared[SCOPES_KEY] = stored[SCOPES_KEY]
    else:
        prepared.pop(SCOPES_KEY, None)


def _checker_route(settings: Mapping[str, Any]) -> tuple:
    """Safety's resolved route and its options (``safety_config``): what keeping the checker leaves unchanged."""
    from ouroboros.safety_config import safety_configuration

    return safety_configuration(dict(settings))[:3]


def _keep_checker(prepared: dict, before: dict, removed: set, *, stored: Mapping) -> bool:
    """Pin the checker and its options only if they still resolve as before. A retained common tier
    fills gaps without authoring a row. Only a separate Fast entry needs a slot for its payer proof."""
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY, fast_roles, launch_fast_roles,
                                       local_lane_label, normalize_model_role_options, retained_processing_pair)
    from ouroboros.safety_config import _fast_row
    from ouroboros.settings_launch_inputs import has_role_map_layer, without_unset, write_role_map_edits

    try:
        previous = _checker_route(before)
        model, local, values = previous
        prepared[_PIN_KEYS[0]] = local_lane_label(model, local)
        kept = retained_processing_pair(prepared)
        effective = _effective(without_unset(prepared, removed))  # a launch entry stays inherited if it serves the pinned route
        for key, value in zip(_PIN_KEYS[1:], values):
            if kept and key == MODEL_PROCESSING_PREFERENCES_KEY:
                if (value == "fast" and _fast_row(before) in (fast_roles(stored) | launch_fast_roles(stored))
                        and "safety" not in launch_fast_roles(prepared)):
                    write_role_map_edits(prepared, prepared, {key: {"safety": value}})
                continue
            layered = key not in prepared or has_role_map_layer(prepared, key)
            options = normalize_model_role_options(key, (effective if layered else prepared).get(key))[0]
            empty = 0 if type(value) is int else ""
            if options.get("safety", empty) == value:
                continue  # Safety's own entry already says it: nothing more is written
            if layered or value:
                write_role_map_edits(prepared, prepared, {key: {"safety": value}})
            else:  # Only a whole map can express Auto by omission.
                options.pop("safety", None)
                prepared[key] = normalize_model_role_options(key, options)[1]
        return _checker_route(_effective(without_unset(prepared, removed))) == previous
    except ValueError:
        log.warning("Safety's checker could not be kept as it is", exc_info=True)
        return False


def _clear_rebound_options(prepared: Dict[str, Any], before: Mapping[str, Any], after: Mapping[str, Any],
                           removed: set, explicit_options: Mapping[str, str]) -> str:
    """Drop carried choices only where the stored network binding moves, including through Light to Safety."""
    from ouroboros.model_slots import (MODEL_ACCOUNTS_KEY, MODEL_CONTEXT_WINDOWS_KEY, MODEL_ROLE_SETTINGS,
                                       _parse_model_list, normalize_model_role_options)
    from ouroboros.provider_models import parse_model_route, subscription_binding_mismatch
    from ouroboros.route_choice import following_route
    from ouroboros.settings_launch_inputs import has_role_map_layer, write_role_map_edits

    def binding(model):
        route = parse_model_route(model, use_local=False)
        return route.kind, route.connection, _source(model) if route.kind == "claudexor" else ""

    def model_of(role, settings):
        return following_route(role, read=settings.get)[0]

    def drops_account(old_model, new_model):
        """Whether an account saved for ``old_model`` may not name one for ``new_model``: a subscription's never
        crosses, and an API role's dormant one reaches only what a send takes unconfigured (This Mac, not Claude)."""
        old, new = (parse_model_route(model, use_local=False) for model in (old_model, new_model))
        return old.kind == "claudexor" or (new.kind == "claudexor" and bool(subscription_binding_mismatch(new, old)))

    moved = [role for role in ("main", *FOLLOWING_ROLES)
             if binding(model_of(role, before)) != binding(model_of(role, after))]
    old_models, new_models = (_parse_model_list(settings.get(MODEL_ROLE_SETTINGS["fallback"]))
                              for settings in (before, after))
    old_chain, new_chain = ([binding(model) for model in models] for models in (old_models, new_models))
    positions = [i for i in range(max(len(old_chain), len(new_chain))) if old_chain[i:i + 1] != new_chain[i:i + 1]]
    cleared = {}
    for key, label in ((MODEL_ACCOUNTS_KEY, "account"), (MODEL_CONTEXT_WINDOWS_KEY, "manual window")):
        if key in removed or (not moved and not positions):
            continue
        old, _ = normalize_model_role_options(key, before.get(key))
        new, _ = normalize_model_role_options(key, after.get(key))
        chosen = explicit_options.get(key)
        empty = 0 if key == MODEL_CONTEXT_WINDOWS_KEY else ""
        edits = {role: empty for role in moved if chosen not in ("", role) and new.get(role) and new[role] == old.get(role)
                 and (key != MODEL_ACCOUNTS_KEY or drops_account(model_of(role, before), model_of(role, after)))}
        if positions and chosen not in ("", "fallback"):
            previous, kept = old.get("fallback", []), list(new.get("fallback", []))
            for i in positions:
                if (i < len(kept) and kept[i] and kept[i:i + 1] == previous[i:i + 1]
                        and (key != MODEL_ACCOUNTS_KEY or drops_account(
                            *(models[i] if i < len(models) else "" for models in (old_models, new_models))))):
                    kept[i] = empty
                    edits["fallback"] = kept
        if edits:
            for role in edits:
                cleared.setdefault(role, []).append(label)
            if key not in prepared or has_role_map_layer(prepared, key):
                write_role_map_edits(prepared, prepared, {key: edits})
            else:
                # The effective map can contain a deployment's checker in place of the profile's own.
                saved = normalize_model_role_options(key, prepared[key])[0]
                kept = {role: value for role, value in saved.items() if role not in edits}
                if "fallback" in edits:
                    kept["fallback"] = edits["fallback"]
                prepared[key] = normalize_model_role_options(key, kept)[1]
    if not cleared:
        return ""
    names = "; ".join(f"{_ROUTE_NAMES.get(role, 'Fallback models')}: {' and '.join(options)}" for role, options in cleared.items())
    return (f"These choices won't follow to another source or engine ({names})."
            + (" Keeping the current Safety checker also keeps its options." if "safety" in cleared else ""))


def _clear_carried_fast(prepared: dict, stored: Mapping | None, removed: set, explicit: Mapping[str, str]) -> None:
    """A role moving to another payer drops Fast. Replacing a key or engine behind an unchanged
    route invalidates its proof in carried_role_fast, leaving the declared tier under owner control."""
    from ouroboros.model_slots import (MODEL_PROCESSING_PREFERENCES_KEY as key, _configured_option_route,
                                       normalize_model_role_options)
    from ouroboros.provider_connections import _saved_fields
    from ouroboros.provider_models import PROVIDER_KINDS, parse_model_route, same_payment_source
    from ouroboros.safety_config import SAFETY_RECHECK_MODEL_KEY as checker, SAFETY_RECHECK_PROCESSING_KEY as second
    from ouroboros.settings_integrity import settings_read_environ, skill_environ
    from ouroboros.settings_launch_inputs import has_role_map_layer, without_unset, write_role_map_edits

    document, launch = stored or {}, skill_environ()
    if not any(document.get(k) or launch.get(k) for k in (key, second)):
        return
    with settings_read_environ(launch):
        before = _effective(document, present=stored is not None)
        after = _effective(without_unset(prepared, removed))

    def reset(start, end, saved):
        if saved and start == end:
            return None
        if start != end and not same_payment_source(start, end):
            return ""
        route = parse_model_route(end[0], use_local=end[1])
        if route.kind == "claudexor" and route.connection:
            from ouroboros.remote_placement import processing_recipient

            changed = processing_recipient(route.connection, before) != processing_recipient(route.connection, after)
        else:
            changed = route.valid and route.kind in PROVIDER_KINDS and _saved_fields(before, route) != _saved_fields(after, route)
        if changed:
            # A launch-only tier would otherwise automatically authorize the replacement key.
            return "fast" if start == end else ""
        return None

    if second not in removed and not explicit.get(second) and before.get(second) == after.get(second) == "fast":
        if (tier := reset((before.get(checker), None), (after.get(checker), None), second in document)) is not None:
            prepared[second] = tier
    if key in removed or explicit.get(key) == "":
        return
    # The old global tier's projected fill is not an authored row.
    old = saved_roles = normalize_model_role_options(key, document.get(key))[0]
    if key not in document or has_role_map_layer(document, key):
        old = normalize_model_role_options(key, launch.get(key))[0] | old
    new = normalize_model_role_options(key, after.get(key))[0]
    edits = {}
    for role, value in old.items():
        if explicit.get(key) == role:
            continue
        if role == "fallback":
            kept = list(new.get(role, []))
            positions = [i for i, tier in enumerate(value) if tier == "fast" and kept[i:i + 1] == [tier]]
            starts, ends = ([_configured_option_route(f"fallback:{i}", view) for i in positions]
                            for view in (before, after))
            # A permutation of Fast rows keeps each row's choice, even if their tier array didn't change.
            if sorted(starts) == sorted(ends):
                starts = ends
            for i, start, end in zip(positions, starts, ends):
                if (tier := reset(start, end, role in saved_roles)) is not None:
                    kept[i] = tier
                    edits[role] = kept
        elif value == new.get(role) == "fast":
            start, end = (_configured_option_route(role, view) for view in (before, after))
            if (tier := reset(start, end, role in saved_roles)) is not None:
                edits[role] = tier
    if edits:
        write_role_map_edits(prepared, prepared, {key: edits})


def judge_settings_write(stored: Optional[Mapping[str, Any]], prepared: Dict[str, Any], *,
                         authority: bool = False, unset: Iterable[str] = (),
                         explicit_options: Optional[Mapping[str, str]] = None) -> None:
    """``config.prepare_settings_for_persist``'s judgement of ``prepared`` replacing ``stored`` (``None``: no document
    yet), under the settings lock, as it lands (``unset`` removed afterwards); ``authority``: the door may move
    Safety's checker. Refuses or previews before anything is saved, else writes the record: the grants still standing
    and those the owner's answer confirmed."""
    from ouroboros.model_slots import retained_processing_pair
    from ouroboros.remote_placement import carry_agent_fast
    from ouroboros.settings_launch_inputs import without_unset

    document, removed = (dict(stored) if isinstance(stored, Mapping) else {}), {*unset, SCOPES_KEY}
    carry_agent_fast(prepared, document, removed)
    main_chat_only = _MAIN_CHAT_CHOICE.get()
    if not main_chat_only:
        _clear_carried_fast(prepared, stored, removed, explicit_options or {})
    local_only = not main_chat_only and not _ANSWER.get() and not _may_reach_a_server(document, prepared)
    if local_only:
        from ouroboros.model_slots import MODEL_ROLE_SETTINGS

        route_keys = tuple(MODEL_ROLE_SETTINGS[role] for role in ("main", *FOLLOWING_ROLES, "fallback"))
        if not removed.intersection(route_keys) and all(prepared.get(key) == document.get(key) for key in route_keys):
            _keep_stored(prepared, document)
            return
    present = isinstance(stored, Mapping)
    candidate = without_unset(prepared, removed)
    options_note = "" if main_chat_only else _clear_rebound_options(
        prepared, _effective(document, present=present, network=True), _effective(candidate, network=True),
        removed, explicit_options or {})
    if local_only:
        _keep_stored(prepared, document)
        return
    before = _effective(document, present=present)
    after = _effective(candidate)
    known = engines(after)
    kept_checker = None
    if main_chat_only:
        view = _main_chat_preview(before, after, known)
    else:
        pinnable = not removed & set(_PIN_KEYS) and str(before.get(_PIN_KEYS[0]) or "") == str(after.get(_PIN_KEYS[0]) or "")
        view = preview(before, after, engine=(_ANSWER.get() or {}).get("engine", ""), authority=authority,
                       following=_following_rooms, pinnable=pinnable, options_note=options_note,
                       media_scope=_selected_media("main", "vision"))
        checker = view.get("checker", {})
        if checker.get("keep") and retained_processing_pair(prepared):
            kept_checker = dict(prepared)
            if not _keep_checker(kept_checker, before, removed, stored=document):
                checker.update(keep=False, keep_reason=(
                    "Keeping this checker would change how it runs. Choose Safety's model and processing tier in "
                    "Settings › Models first, or send its checks with this change if offered."))
                view["fingerprint"] = _fingerprint(view)
    answer = _answered(view)
    if answer and answer["checker"] and "checker" not in view:  # an answer about Safety where none was asked
        raise RecipientsUnconfirmed(view, _CHANGED)
    confirmed = [{**{key: found[key] for key in IDENTITY}, "scope": send["scope"],
                  **({"media": send["media"]} if "media" in send else {})}
                 for found in view["recipients"] for send in found["sends"]] if answer else []
    if answer and "checker" in view:
        choice, checker = answer["checker"], view["checker"]
        if choice not in CHECKER_CHOICES:
            raise RecipientsUnconfirmed(view, "Choose where Safety's checks go: keep the checker it has now, or send "
                                              "them there too. Nothing was saved.")
        if not checker[choice]:
            raise RecipientsUnconfirmed(view, f"{checker.get(choice + '_reason', '')} Nothing was saved.")
        if choice == "keep":
            if kept_checker is not None:
                prepared.update(kept_checker)
            elif not _keep_checker(prepared, before, removed, stored=document):
                raise RecipientsUnconfirmed(view, "Safety's checker cannot be kept exactly as it is (its model, place "
                                                  "and options). Nothing was saved.")
            confirmed = [grant for grant in confirmed if grant["scope"] != "safety"]
    _write_grants(prepared, document, known, confirmed)


def _main_chat_preview(before: Mapping[str, Any], after: Mapping[str, Any],
                       known: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """The composer may confirm only this chat's lead, including a repeated pick after a grant ceased to stand. A media
    answer is for the choice saved now, whole: Rules chosen since keep the same model only as their fallback."""
    from ouroboros.composer_cognition import main_chat_saved

    route = _main_chat_recipient(after, known)
    if route is None and (engine := _remote_engine(*_main_chat_route(after))):
        raise RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, _unavailable(engine))
    grants = normalize_grants(before.get(SCOPES_KEY))[0]
    selects_media = _selected_media(MAIN_CHAT_SCOPE)
    if selects_media and main_chat_saved(before)[0] != main_chat_saved(after)[0]:
        raise RecipientsUnconfirmed({"needed": False, "recipients": [], "fingerprint": ""}, _CHANGED)
    sends = []
    if route:
        base = granted(grants, route["recipient"], MAIN_CHAT_SCOPE)
        media = not granted(grants, route["recipient"], MAIN_CHAT_SCOPE, media=True) if selects_media else None
        if media is not None or not base:
            sends.append({**route, **_carries(MAIN_CHAT_SCOPE, base, media)})
    view = _shown(known, sends)
    view["fingerprint"] = _fingerprint(view) if sends else ""
    return view


def _write_grants(prepared: Dict[str, Any], stored: Mapping[str, Any], known: Mapping[str, Mapping[str, Any]],
                  confirmed: List[Dict[str, str]]) -> None:
    current = normalize_grants(stored.get(SCOPES_KEY))[0]
    standing = [dict(grant) for grant in _standing(current, known)]
    for grant in confirmed:
        _merge_grant(standing, grant)
    if standing == current:
        _keep_stored(prepared, stored)  # unchanged, or a value that confers nothing and nothing replaces: as left
    else:
        prepared[SCOPES_KEY] = json.dumps(standing, sort_keys=True, separators=(",", ":"))


def room_choice_engines(choice: Mapping[str, Any]) -> dict:
    """One engine view for the whole room edit, before the registry lock. Local and API choices need none."""
    if choice.get("kind") == "model" and _remote_engine(choice["model"], choice["use_local"]):
        return engines(_saved_settings())
    return {}


def judge_room_choice(project: Dict[str, Any], choice: Mapping[str, Any], *, known: Optional[dict] = None) -> None:
    """Inside the room's own registry write (``composer_cognition.update_project_model_choice``), on its row as that
    lock reads it: its own model reaching an active engine's recipient this room has not consented to is previewed
    and refused unanswered; answered, the consent joins the row (``ROOM_KEY``) in the same write. A choice does
    not withdraw any earlier room grant. Nothing else is granted: no other room, no role."""
    model = str(choice.get("model") or "") if choice.get("kind") == "model" else ""
    engine = _remote_engine(model, bool(choice.get("use_local")))
    if known is None:
        known = room_choice_engines(choice)
    found = _reaches(known, model, False) if engine else None
    if engine and found is None:
        raise RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, _unavailable(engine))
    consents = room_consents(project)
    base = any(same(found, item) for item in consents)
    selects_media = _selected_media("room")
    if selects_media:
        from ouroboros.composer_cognition import project_model_choice

        current = project_model_choice(project)
        if current.get("kind") != "model" or current.get("model") != model or bool(current.get("use_local")) != bool(choice.get("use_local")):
            raise RecipientsUnconfirmed({"needed": False, "recipients": [], "fingerprint": ""}, _CHANGED)
    media = not any(_matches(item, found, True) for item in consents) if selects_media else None
    sends = [] if found is None or (media is None and base) else [{
        "scope": "room", "role": "lead", "model": choice["model"], "room": str(project.get("id") or ""),
        "room_name": str(project.get("name") or project.get("id") or ""), "recipient": found,
        **_carries("room", base, media)}]
    view = _shown(known, sends)
    view["fingerprint"] = _fingerprint(view) if sends else ""
    if _answered(view):
        _merge_grant(consents, {**found, **({"media": media} if media is not None else {})})
        project[ROOM_KEY] = consents


def judge_work_switch(role: str, model: str, use_local: bool, *, root: Any, task_id: str, category: str = "",
                      own: bool = True, task: Optional[Mapping[str, Any]] = None,
                      accepted_recipient: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, str]]:
    """Before this work alone moves ``role`` to ``model`` (a wait card's switch, the work card's model): the
    recipient the owner's answer consented to, with its ``purpose`` (``safety`` for this work's checks, ``work`` for
    the rest of its calls), which the act then carries; ``None`` when nothing new goes there. This work's own
    consents count (``own``) as its next send reads them; the work card's writer keeps what spoke for that very recipient
    (``kept_consents``). ``own=False`` counts the room's and settings' alone. An exact replay can carry its own
    previously confirmed recipient, but only while it still names the active recipient and the same purpose."""
    engine = _remote_engine(model, use_local)
    known = engines(settings := _saved_settings()) if engine else {}
    found = _reaches(known, model, use_local) if engine else None
    if engine and found is None:
        raise RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, _unavailable(engine))
    purpose = send_purpose(role, in_check=False)
    consent_purpose = "safety" if purpose == "safety" else "work"
    if accepted_recipient is not None:
        if same(complete(accepted_recipient), found) and accepted_recipient.get("purpose") == consent_purpose:
            return dict(accepted_recipient)
        raise RecipientsUnconfirmed({"needed": True, "recipients": [], "fingerprint": ""}, _CHANGED)
    meta = task.get("metadata") if isinstance(task, Mapping) and isinstance(task.get("metadata"), Mapping) else {}
    rtid = str((task.get("root_task_id") if isinstance(task, Mapping) else "") or meta.get("root_task_id") or task_id)
    scope = "work_safety" if purpose == "safety" else "work"
    media = None
    if _selected_media("work" if purpose == "lead" else "") and found:
        from ouroboros.route_choice import lead_snapshot

        choice = lead_snapshot(meta.get("lead")) or {}
        if (choice.get("model"), bool(choice.get("use_local"))) != (model, use_local):
            raise RecipientsUnconfirmed({"needed": False, "recipients": [], "fingerprint": ""}, _CHANGED)
        raw_lead = meta.get("lead")
        card = _card_recipient(raw_lead)
        media = not (same(_work_media(raw_lead), found) or (card is not None and _matches(card, found, True)))
    stands = found is None or (bool(purpose) and _consented(found, purpose, settings, known, root, task_id, category,
                                                             own=own, task=task, role=role, room_task_id=rtid,
                                                             ruled_model=model if media is not None else ""))
    if media and not stands:  # the files switch is no choice of a model: confirming the words too would make it one
        raise RecipientsUnconfirmed({"needed": False, "recipients": [], "fingerprint": ""}, _NO_BASE)
    sends = [] if found is None or (stands and media is None) else [{
        "scope": scope, "role": role, "model": model, "recipient": found, **_carries(scope, stands, media)}]
    view = _shown(known, sends)
    view["fingerprint"] = _fingerprint(view) if sends else ""
    if not _answered(view):
        return None
    return {**found, "purpose": consent_purpose, **_media_field(sends[0]),
            **({"media_only": True} if media is not None else {})}


# --- sending -------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def main_chat_choice_write() -> Iterator[None]:
    """Mark the composer's narrow write. Only the usual owner answer and locked judge grant access."""
    token = _MAIN_CHAT_CHOICE.set(True)
    try:
        yield
    finally:
        _MAIN_CHAT_CHOICE.reset(token)


@contextlib.contextmanager
def checking() -> Iterator[None]:
    """A Safety check's model calls (``safety._safety_model_call``): whatever their label, they carry a check."""
    token = _CHECKING.set(True)
    try:
        yield
    finally:
        _CHECKING.reset(token)


def send_purpose(role: str, *, in_check: Optional[bool] = None) -> str:
    """The standing scope named by a role. A catalog label alone names no scope or placement."""
    if _CHECKING.get() if in_check is None else in_check:
        return "safety"
    text = str(role or "").strip()
    if text == "reviewer:main":  # the built-in seat; a catalog seat colliding with this role carries its origin
        return "main"
    text = text.lower()
    return text if text in ("main", "lead", *FOLLOWING_ROLES) else ""


@contextlib.contextmanager
def seated_review(slot: Any) -> Iterator[None]:
    """A review seat's own sends (its executor's and its packet's cold probe) bind its selected catalog row."""
    selected = getattr(slot, "subagent_id", "")
    binding = ((slot.model_role, slot.model) if selected and selected == slot.slot_id and not slot.use_local else None)
    token = _REVIEW_ROW.set(binding)
    try:
        yield
    finally:
        _REVIEW_ROW.reset(token)


def _selected_recipient(model: str, found: Mapping[str, str], use_local: Optional[bool] = None) -> bool:
    return _remote_engine(model, use_local) == found["engine"] and _source(model) == found["source"]


def _agent_purpose(role: str, found: Mapping[str, str], waiter: Any, carrier: Optional[Mapping[str, Any]] = None, task_id: str = "") -> str:
    """A placed API row uses engine trust. An inherited nanny uses the parent's ordinary scope, not the leaf's Engine."""
    if (getattr(waiter, "overrides", None) or {}).get(role):
        return ""  # only the wait's own confirmation can authorize a changed catalog route
    if role.startswith("reviewer:"):
        binding = _REVIEW_ROW.get()
        return "agent" if binding and binding[0] == role and _selected_recipient(binding[1], found, False) else ""
    raw = getattr(waiter, "task", None)
    task = raw if isinstance(raw, Mapping) else carrier
    cid = str(task.get("id") or task.get("task_id") or "") if isinstance(task, Mapping) else ""
    if not role.startswith("subagent:") or not isinstance(task, Mapping) or (task_id and cid and cid != task_id):
        return ""
    from ouroboros.supervisor_route import supervisor_binding
    cognitive, supervisor_role = supervisor_binding(dict(task))
    metadata = task.get("task_metadata", task.get("metadata", {})) or {}
    if cognitive:
        if role != supervisor_role:
            return ""
        if cognitive["chosen_by"] == "delegator":
            actor = cognitive["selected_supervisor_snapshot"]
        elif followed := cognitive.get("follows_role"):
            return send_purpose(followed, in_check=False)  # this role follows the live binding, not today's leaf
        elif _selected_recipient(cognitive["model"], found, cognitive["use_local_model"]):
            return send_purpose(cognitive["source_role"], in_check=False)
        else:
            return ""
    else:
        actor = task.get("configured_subagent", metadata.get("configured_subagent")) or {}
    route, placement = actor.get("route") or {}, actor.get("placement") or {}
    selected = actor.get("selected_subagent_id")
    return "agent" if (selected and role == f"subagent:{selected}" and route.get("kind") == "api_model"
                        and placement.get("engine") == found["engine"]
                        and _selected_recipient(str(route.get("target_id") or ""), found)) else ""


def _room_row(root: Any, project_id: Any) -> Optional[Dict[str, Any]]:
    """A room by id as the registry reads now: its row while active, ``{}`` once closed or gone (a bare id names no
    room), ``None`` for no id; an unreadable registry raises."""
    from ouroboros import projects_registry as registry

    if not project_id:
        return None
    project = registry.get_reserved_project(root, project_id, strict=True)
    return project if project and project.get("lifecycle") == registry.PROJECT_ACTIVE else {}


def _room_now(root: Any, task_id: str, record: Any, room_task_id: str = "") -> Optional[Dict[str, Any]]:
    """Where a work lives now (``_room_row``) by the host's one room rule (``settings_integrity._actor_project``): the
    nearest binding up its lineage, its root's (a helper is never bound itself; a moved work's root is), then the
    registered room it was admitted to (a scheduled or API run is scoped, never bound; a derived scope names none).
    What goes where follows memory: a Presence work's room counts too; a thin record takes the root the send names."""
    from ouroboros.settings_integrity import _actor_project, _actor_scope

    facts = {**(record if isinstance(record, Mapping) else {}), "id": task_id}
    facts["root_task_id"] = facts.get("root_task_id") or room_task_id
    scope = _actor_scope(facts, root)
    return _room_row(scope[0], _actor_project(scope, scheduled_room=True))


def _room_key(room: Optional[Mapping[str, Any]]) -> Optional[str]:
    """The id of the room a work lives in now: "" for none, ``None`` for one closed, gone or unread."""
    return "" if room is None else str(room.get("id") or room.get("project_id") or "") or None


def _follows_main(room: Mapping[str, Any]) -> bool:
    """A room with no choice of its own follows Main; one whose saved choice cannot be read is never taken to."""
    from ouroboros.composer_cognition import normalize_model_choice, ordinary_model_choice

    try:
        return ordinary_model_choice(normalize_model_choice(room.get("model_choice"))).get("kind") == "main"
    except ValueError:
        return False


def _room_admits(room: Optional[Mapping[str, Any]], found: Mapping[str, Any], settings: Optional[Mapping[str, Any]],
                 known: Mapping[str, Mapping[str, Any]], *, media: bool = False) -> bool:
    """An active room's own consent, or Main's grant while that room follows Main; a closed, gone or unread room
    admits nothing and inherits nothing."""
    return bool(room) and (any(_matches(item, found, media) for item in room_consents(room))
                           or (_follows_main(room) and _scope_active(settings, known, "main", found, media=media)))


def _speaks_for_place(record: Any) -> bool:
    """Whether a work speaks for a place: a Presence speaker, or work acting for its binding (a lost carrier under its
    ceiling too), whose context carries that place's conversation (``dialogue_provenance``). The owner's own work
    related to a place, a private start or answer from there, acts for none."""
    from ouroboros.dialogue_provenance import presence_task_binding

    return isinstance(record, Mapping) and (bool(record.get("_presence_turn"))
                                            or presence_task_binding(record) is not None)


def _task_record(root: Any, task_id: str, waiter: Any = None, task: Optional[Mapping[str, Any]] = None, *, durable: bool = False) -> Optional[Mapping[str, Any]]:
    if durable and isinstance(task, Mapping):
        cid = str(task.get("id") or task.get("task_id") or "")
        return task if (cid == task_id if task_id else not cid) else None
    from ouroboros.task_results import load_task_result
    if root and task_id and (row := load_task_result(root, task_id, strict=True)) is not None:
        return row
    cand = task if isinstance(task, Mapping) else getattr(waiter, "task", None)
    return cand if isinstance(cand, Mapping) and bool(task_id) and str(cand.get("id") or cand.get("task_id") or "") == task_id else None

def _lead_origin_scope(record: Optional[Mapping[str, Any]]) -> str:
    from ouroboros.consciousness_authority import WORK_KIND_CONSCIOUSNESS, WORK_KIND_OWNER, is_consciousness_origin
    meta = record.get("metadata") if isinstance(record, Mapping) and isinstance(record.get("metadata"), Mapping) else None
    if meta is None or str(record.get("project_id") or meta.get("project_id") or "").strip():
        return ""
    source = (meta.get("lead") or {}).get("source") if isinstance(meta.get("lead"), Mapping) else ""
    if source in ("place", "circle") or is_consciousness_origin(meta) or str(meta.get("work_kind") or "").strip() == WORK_KIND_CONSCIOUSNESS or str(meta.get("model_role") or "").strip().lower() == "consciousness":
        return "consciousness" if (not source or source in ("place", "circle", "main", "owner", "owner_words", "owner_press", "mind")) else ""
    if source and source not in ("main", "owner", "owner_words", "owner_press", "mind"):
        return ""
    return "main" if (str(meta.get("work_kind") or "").strip() == WORK_KIND_OWNER or meta.get("owner_ingress") or meta.get("origin_message_ref") or source) else ""


def _main_chat_call(root: Any, record: Optional[Mapping[str, Any]]) -> bool:
    """An owner call has a speech route, not the Main-chat text lead's start stamp."""
    from ouroboros.settings_integrity import _actor_scope

    if not isinstance(record, Mapping):
        return False
    meta = record.get("metadata") or {}
    if (meta.get("execution_transport") or {}).get("kind") != "live_conversation":
        return False
    _, actor = _actor_scope(record, root)
    return actor["chat_id"] in (1, "1") and not (actor["scheduled"] or actor["autonomous"])


def _started_consent(record: Optional[Mapping[str, Any]], found: Mapping[str, Any], purpose: str, task_id: str,
                     where: Optional[str] = None, place: bool = False) -> bool:
    """THIS work's host start stamp for ``found``, only while the work lives in the room it was stamped in (``room``;
    "": none, as in Main or at a place; ``where``: ``_room_key`` of where it lives now). Moved since, it speaks for
    nothing: the new room's own consent decides (``_consented``), else nothing of the work goes there. A stamp naming
    no room, or a room closed, gone or unread, confers none, nor one of another physical task. For a work that speaks
    for a place (``place``) only a stamp that place's consent stood for counts (marked ``place``, or a place turn's
    own ``consciousness``); an ordinary Main or room stamp never does."""
    raw = (record.get("metadata") or {}).get(STARTED_KEY) if isinstance(record, Mapping) and isinstance(record.get("metadata"), Mapping) else None
    if purpose == "safety" or not task_id or not (isinstance(raw, Mapping) and raw.get("purpose") == "work" and str(raw.get("task_id") or "") == task_id and same(complete(raw), found)):
        return False
    scope, room = str(raw.get("scope") or ""), raw.get("room")
    if scope == MAIN_CHAT_SCOPE:
        return purpose == "lead" and where == room == "" and not place
    # A work speaking for a place on Main's route in a room with its own choice was stamped on that room's grant and the
    # place's (``room``, ``place``): it stands for this work's own ordinary calls there, the only ones ``_consented``
    # passes ``place`` for, never a review or any global role.
    room_main = purpose == "main" and place and scope == "room"
    if not (scope in ("main", "consciousness", "room") if purpose == "lead" else scope == purpose or room_main) or not isinstance(
            room, str) or (scope == "room" and not room):
        return False  # an earlier stamp names no room: its room is never assumed
    if place and raw.get("place") is not True and scope != "consciousness":
        return False  # an ordinary stamp never stood for that place's conversation
    return room == where

def _card_recipient(raw: Any) -> Optional[Dict[str, str]]:
    """The owner's own card confirmation a lead holds: its ``recipient`` on the owner's card act; on a cited choice only
    the one kept beside the words (``OWNER_RECIPIENT_KEY``, ``kept_consents``), never a field the words carry."""
    from ouroboros.route_choice import CITED_LEAD_SOURCES, lead_snapshot
    carrier = lead_snapshot(raw)
    field = "" if not carrier else "recipient" if carrier["source"] == "owner" else OWNER_RECIPIENT_KEY if carrier["source"] in CITED_LEAD_SOURCES else ""
    rec = raw.get(field) if field else None
    found = complete(rec) if isinstance(rec, Mapping) and rec.get("purpose") == "work" else None
    return {**found, **_media_field(rec)} if found and _selected_recipient(carrier["model"], found, carrier["use_local"]) else None

def _work_media(raw: Any) -> Optional[Dict[str, str]]:
    from ouroboros.route_choice import lead_snapshot

    lead = lead_snapshot(raw)
    found = complete(raw.get(WORK_MEDIA_KEY)) if lead else None
    return found if found and _selected_recipient(lead.get("model", ""), found, lead.get("use_local", False)) else None


def change_work_media(raw: dict, confirmed: Mapping[str, Any]) -> dict:
    """Apply the media-only answer to the same lead, independently of its text/image authority."""
    updated = {key: value for key, value in raw.items() if key != WORK_MEDIA_KEY}
    card = _card_recipient(raw)
    if same(card, confirmed):
        field = "recipient" if raw["source"] == "owner" else OWNER_RECIPIENT_KEY
        updated[field] = {**complete(confirmed), "purpose": "work", **_media_field(confirmed)}
    elif confirmed.get("media") is True:
        updated[WORK_MEDIA_KEY] = complete(confirmed)
    return updated


def _ruled_approval(record: Any, role: str, model: str) -> Optional[str]:
    """This exact lead's approval, or its frozen inheritance; empty withholds, None leaves ordinary consent alone."""
    from ouroboros.route_choice import LEAD_KEY, LEAD_ROLE, lead_snapshot
    from ouroboros.route_rules import APPROVAL_KEY, SOURCE

    if not model or not isinstance(record, Mapping):
        return None
    if role.startswith("subagent:"):
        from ouroboros.supervisor_route import supervisor_binding

        cognitive, supervisor_role = supervisor_binding(dict(record))
        if (role == supervisor_role and cognitive.get("source_role") == LEAD_ROLE
                and cognitive.get("model") == model and cognitive.get("use_local_model") is False
                and cognitive.get("chosen_by") != "delegator" and not cognitive.get("follows_role")
                and APPROVAL_KEY in cognitive):
            return str(cognitive[APPROVAL_KEY])
        return None
    meta = record.get("metadata") or {}
    lead = lead_snapshot(meta.get(LEAD_KEY))
    if (role in ("", LEAD_ROLE) and lead and lead["source"] == SOURCE
            and lead["model"] == model and not lead["use_local"]):
        return str(meta.get(APPROVAL_KEY) or "")
    return None


def _consented(found: Dict[str, str], purpose: str, settings: Optional[Mapping[str, Any]], known: Mapping[str, Mapping[str, Any]],
               root: Any, task_id: str, category: str, *, own: bool = True, waiter: Any = None,
               task: Optional[Mapping[str, Any]] = None, room_task_id: str = "", durable: bool = False,
               role: str = "", media: bool = False, ruled_model: str = "") -> bool:
    """Active scope route+grant, active room consent, or (with ``own``) THIS work's own saved confirmation. Main's grant
    covers Main and the rooms following it: this work's ``main`` or ``lead`` calls in a room with its own choice need
    that room's consent or its own start stamp for that very room (a review on Main's model keeps Main's; a wait card's
    consent for the role is judged before). Its room is read once, where it lives now (``_room_now``: its root's for a
    helper). A work that speaks for a place needs consciousness' consent there too for any grant to count, and only a
    stamp that stood for that place; its card stays its owner's own confirmation. Only actual sends, a return to a
    work's primary and a media answer about that same primary supply ``ruled_model``, never a proposal to change it.
    The rules' approval is that primary's base grant alone: an original (``media``) still needs the owner's extension."""
    if not _engine_active(known, found):
        return False
    if media and (purpose not in ("main", "lead", "vision") or role == "reviewer:main"):
        return False
    lives = bool(root and task_id) and (purpose == "lead" or (purpose == "main" and role != "reviewer:main"))
    if not lives and purpose not in SETTINGS_SCOPES:
        return False
    record = _task_record(root, task_id, waiter, task, durable=durable) if lives else None
    room = _room_now(root, task_id, record, room_task_id) if lives else None  # where this work lives now
    place = lives and (_speaks_for_place(record) or (room_task_id not in ("", task_id)  # a thin helper: its root's
                                                     and _speaks_for_place(_task_record(root, room_task_id))))
    placed = not place or _scope_active(settings, known, "consciousness", found)  # the consent listing places
    if purpose in SETTINGS_SCOPES:
        follows = room is None or bool(room and _follows_main(room))  # Main's grant covers only rooms following Main
        if placed and (_scope_active(settings, known, purpose, found, media=media) if follows else any(
                _matches(item, found, media) for item in room_consents(room))):  # else that room's own consent
            return True
        if media or not (own and purpose in ("main", "consciousness") and task_id):
            return False
        if not lives:  # a role of its own or a review on Main's model: its stamp, read only now
            record = _task_record(root, task_id, waiter, task, durable=durable)
            room = _room_now(root, task_id, record, room_task_id) if root else {}
        return _started_consent(record, found, purpose, task_id, _room_key(room), place)
    ruled = own and (approval := _ruled_approval(record, role, ruled_model)) is not None
    if ruled:
        from ouroboros.routing_policy import lead_approval

        # The task document must hold the approval. A waiting packet's legacy ``id`` alone is not that receipt.
        # Even a separately approved room scope cannot make a stale ruled primary follow a replaced engine.
        stands = (placed and bool(approval) and record.get("task_id") == task_id
                  and same(found, _reaches(known, ruled_model, False))
                  and lead_approval({"model": ruled_model, "use_local": False}, settings=settings or {}) == approval)
        if not (stands and media):
            return stands
        # The plugin's pick confirms no original: that takes the owner's own extension for this recipient, judged below.
    # Only inherited nanny cognition can produce `lead` on a subagent role (`_agent_purpose`). An owner call
    # has no text-lead stamp to lend; the Main chat's *active* consent must cover this exact recipient.
    nanny_in_main = (own and role.startswith("subagent:") and room is None and not place
                     and room_task_id not in ("", task_id))
    parent = _task_record(root, room_task_id, durable=durable) if nanny_in_main else None
    if _main_chat_call(root, parent):
        return _scope_active(settings, known, MAIN_CHAT_SCOPE, found, media=media)
    start = (record.get("metadata") or {}).get(STARTED_KEY) if isinstance(record, Mapping) else None
    started = _started_consent(record, found, "lead", task_id, _room_key(room), place)
    origin = _lead_origin_scope(record) if room is None else ""
    chat_start = media and started and isinstance(start, Mapping) and start.get("scope") == MAIN_CHAT_SCOPE
    if chat_start and _scope_active(settings, known, MAIN_CHAT_SCOPE, found, media=True):
        return True
    if not chat_start and placed and (_room_admits(room, found, settings, known, media=media) if room is not None else
                                     bool(origin) and _scope_active(settings, known, origin, found, media=media)):
        return True
    if not own:
        return False
    if parent is not None:
        # A nanny admitted on its parent's lead reads that same chat. Other children do not produce this purpose.
        start = (parent.get("metadata") or {}).get(STARTED_KEY) if isinstance(parent, Mapping) else None
        if (isinstance(start, Mapping) and start.get("scope") == MAIN_CHAT_SCOPE and not _speaks_for_place(parent)
                and _started_consent(parent, found, "lead", room_task_id, "")
                and (not media or _scope_active(settings, known, MAIN_CHAT_SCOPE, found, media=True))):
            return True
    from ouroboros.task_results import load_task_result

    saved = record if durable else load_task_result(root, task_id, strict=True)
    raw_lead = ((saved or {}).get("metadata") or {}).get("lead")
    card = _card_recipient(raw_lead)
    base = ruled or started or same(card, found)
    if media:
        if not placed or not (same(_work_media(raw_lead), found) or (card and _matches(card, found, True))):
            return False
        return base or (_room_admits(room, found, settings, known) if room is not None else
                        bool(origin) and _scope_active(settings, known, origin, found))
    return base

def _live_settings() -> Optional[Dict[str, Any]]:
    """Live effective settings (None: no saved document yet); an unreadable existing document raises."""
    from ouroboros.route_choice import route_settings_view
    view = route_settings_view()
    if view is None:
        raise RuntimeError("the settings document cannot be read now")
    return view[0] or None


def _work_consent(role: str, found: Dict[str, str], waiter: Any, *, media: bool = False) -> bool:
    """This work's own consent for ``role`` (a wait card's switch, held by its wait): its recipient for the purpose the
    call has now (a check's data only under a ``safety`` consent), while the switch still names it."""
    held = (getattr(waiter, "recipients", None) or {}).get(role) if waiter is not None else None
    purpose = "safety" if send_purpose(role) == "safety" else "work"
    switch = (getattr(waiter, "overrides", None) or {}).get(role) or {}
    return (isinstance(held, Mapping) and held.get("purpose") == purpose and _matches(held, found, media)
            and _selected_recipient(str(switch.get("model") or ""), found, bool(switch.get("use_local"))))


def _sent_model(target: Mapping[str, Any]) -> str:
    """The route a send names, as a held policy pin and the rules' approval of its lead know it."""
    return str((target.get("capability_route") or {}).get("model") or target.get("usage_model") or "")


def admit_send(gateway: Any, target: Mapping[str, Any], role: str, *, waiter: Any = None, media: bool = False) -> None:
    """Before a model operation's upload to the server engine ``target`` names, through ``gateway``: its purpose
    must be consented for the recipient actually reached (``waiter``: this work's wait, holding a wait card's consent);
    else ``ClaudexorUnavailable`` (``remote_scope_unconfirmed``) and nothing is sent. A prepared request's policy pin may
    narrow the reached gateway; for a server lead it never substitutes for this work's current consent."""
    from ouroboros.routing_policy import admit_subscription_gateway

    engine = str(target.get("connection") or "")
    role = str(role or "").strip()
    admit_subscription_gateway(gateway, _sent_model(target), role)  # enforce any already-held pin; never count it as work consent
    if not engine or (role in ("model_router", "plugin_tool") and not media):
        return  # a router or a plugin's tool stands on its own confirmed recipient, which covers no original
    tunnel = getattr(gateway, "tunnel", None) or {}
    found = recipient(engine if tunnel.get("connection") == engine else "", tunnel.get("ssh_host"),
                      tunnel.get("engine_home"), getattr(gateway, "store_identity", ""), tunnel.get("principal"),
                      target.get("source"))
    _require_send(found, target, role, waiter, media)


def media_refusal(target: Mapping[str, Any], role: str, *, waiter: Any = None) -> str:
    """Before reading or encoding originals, check the configured remote recipient without opening its gateway."""
    if not target.get("connection") or target.get("provider", "claudexor") != "claudexor":
        return ""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    try:
        _require_send(None, target, role, waiter, True, configured=True)
    except ClaudexorUnavailable as error:
        return str(error)
    return ""


def _require_send(found, target, role, waiter, media, *, configured=False) -> None:
    from ouroboros.usage_accounting import current_usage_scope

    engine = str(target.get("connection") or "")
    role = str(role or "").strip()
    purpose = send_purpose(role)
    scope = current_usage_scope()
    try:  # this work's own consent is for exactly this role; any other is its purpose's
        if configured or found is not None:
            known = engines(settings := _live_settings())
            if configured:
                found = _configured_recipient(known, engine, str(target.get("source") or ""))
            if found is not None and _engine_active(known, found):
                if _work_consent(role, found, waiter, media=media):
                    return
                own_id = str(getattr(scope, "task_id", "") or getattr(scope, "root_task_id", "") or "")
                agent_purpose = "" if purpose else _agent_purpose(role, found, waiter, task_id=own_id)
                purpose = purpose or agent_purpose
                room_id = str(getattr(scope, "root_task_id", "") or own_id)  # its root's room: a helper is never bound
                if (not media and purpose == "agent") or (bool(purpose) and _consented(
                        found, purpose, settings, known, getattr(scope, "drive_root", None), own_id,
                        str(getattr(scope, "category", "") or ""), waiter=waiter, room_task_id=room_id, role=role, media=media,
                        ruled_model=_sent_model(target))):
                    return
        why = "is not confirmed for"
    except Exception:
        log.warning("Consent for a server engine unreadable; nothing is sent there", exc_info=True)
        why = "cannot be checked now for"
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if media:
        raise ClaudexorUnavailable(MEDIA_REFUSAL, f"Media sharing {why} {engine!r} with the source "
                                   f"{target.get('source')!r}. Confirm audio, PDF and video where you choose this model.")
    words = {"main": "Main's conversation", "lead": "This work", "safety": "This Safety check", "light": "Light's job",
             "vision": "Image reading", "consciousness": "Background consciousness"}.get(purpose, "A call of this kind")
    raise ClaudexorUnavailable(SEND_REFUSAL, f"{words} {why} the engine {engine!r} with the source "
                               f"{target.get('source')!r} as it is now, so nothing was sent there. It is confirmed "
                               "where that model is chosen (Main's or a room's model sheet, a work's card or its wait "
                               "card); "
                               "for Main and the roles that follow it also with Review what goes there on the "
                               "engine's page in Settings › Claudexor engines.")


def work_choice_refusal(root: Any, task_id: str, model: str, use_local: bool, category: str = "", *, own: bool = False,
                        role: str = "", waiter: Any = None, task: Optional[Mapping[str, Any]] = None,
                        project_id: str = "", consciousness: bool = False, durable: bool = False,
                        place: bool = False, main_chat: bool = False, owner_facing: Optional[bool] = None,
                        use_rules: bool = False) -> str:
    """Refusal sentence for a remote start, cited switch, tactical switch or card return/wait ("" when allowed). A start
    that will speak for a place (``place``) needs consciousness' consent there beside its own, as its sends will."""
    if not (engine := _remote_engine(model, use_local)):
        return ""
    try:
        known = engines(settings := _live_settings())
        if (found := _reaches(known, model, use_local)) is None:
            return _unavailable(engine)
        if not task_id:
            placed = not place or _scope_active(settings, known, "consciousness", found)  # the place it would speak for
            if placed and (_room_admits(_room_row(root, project_id), found, settings, known) if project_id else
                           _scope_active(settings, known, "consciousness" if consciousness else "main", found)):
                return ""
            if (main_chat and not (project_id or place or consciousness)
                    and (model, use_local) == _main_chat_route(settings)
                    and _scope_active(settings, known, MAIN_CHAT_SCOPE, found)):
                return ""
        else:
            check_role = str(role or "").strip()
            if own and check_role and _work_consent(check_role, found, waiter):
                return ""
            purpose = send_purpose(check_role, in_check=False) if check_role else "lead"
            ap = "" if purpose or not (own and check_role) else _agent_purpose(check_role, found, waiter, task, task_id)
            if ap == "agent":
                return ""
            wt = getattr(waiter, "task", None)
            rtid = str((wt.get("root_task_id") if isinstance(wt, Mapping) else "") or (task.get("root_task_id") if isinstance(task, Mapping) else "") or task_id)
            if (purpose := purpose or ap) and _consented(found, purpose, settings, known, root, task_id, category, own=own, waiter=waiter,
                                                         task=task, room_task_id=rtid, durable=durable, role=check_role,
                                                         ruled_model=model if use_rules else ""):
                return ""
    except Exception:
        log.warning("Consent for a server engine unreadable; the request is refused", exc_info=True)
    for_owner = own if owner_facing is None else owner_facing
    return ("This work's route reaches a server engine that requires confirmation for this context (or a valid saved confirmation for this work on the same recipient). Nothing changed."
            if for_owner else "This work's model would send its conversation to a server engine that is not confirmed for it. Your human confirms that where they choose the model (this room's or Main's model sheet, this work's card); a request in chat cannot confirm it. Nothing changed.")

def verify_work_recipient(raw: Any, model: str, *, use_local: bool = False, purpose: str = "work") -> Optional[Dict[str, str]]:
    """The recipient a card act confirmed, with its media answer, while ``model`` reaches that very one on an active
    engine; else None. What a saved lead keeps is ``kept_consents``."""
    if purpose != "work" or use_local or not isinstance(raw, Mapping) or raw.get("purpose") != "work":
        return None
    found = complete(raw)
    if not found or not same(found, _reaches(engines(_live_settings()), model, False)):
        return None
    return {**found, "purpose": "work", **_media_field(raw)}

def kept_consents(raw_lead: Any, stamp: Any, carrier: Mapping[str, Any]) -> Tuple[Dict[str, Dict[str, str]], bool]:
    """What of this work's own consents stays with ``carrier``, its next lead or the same one after Return or Wait: the
    owner's card confirmation and media extension in ``raw_lead`` and its start ``stamp``, each only while it names the
    very recipient that carrier's model reaches now on an active engine. The card stays the owner's: ``recipient`` on
    the owner's own card act, beside a cited choice ``OWNER_RECIPIENT_KEY``, apart from its words. The extension still
    grants no send alone (``_consented``). A model on no server engine keeps none and reads nothing."""
    from ouroboros.route_choice import CITED_LEAD_SOURCES

    model, local = str(carrier.get("model") or ""), bool(carrier.get("use_local"))
    if not _remote_engine(model, local):
        return {}, False
    found = _reaches(engines(_live_settings()), model, local)
    source = carrier.get("source")
    field = "recipient" if source == "owner" else OWNER_RECIPIENT_KEY if source in CITED_LEAD_SOURCES else ""
    held = _card_recipient(raw_lead) if field else None
    started = complete(stamp) if isinstance(stamp, Mapping) and stamp.get("purpose") == "work" else None
    card = {field: {**held, "purpose": "work"}} if same(held, found) else {}
    if same(extension := _work_media(raw_lead), found):
        card[WORK_MEDIA_KEY] = extension
    return card, same(started, found)


def started_recipient(model: str, use_local: bool, *, scope: str = "main", settings: Optional[Mapping[str, Any]] = None,
                      room: Optional[Mapping[str, Any]] = None, task_id: str = "",
                      project_id: str = "", place: bool = False) -> Optional[Dict[str, str]]:
    """Host stamp of a started work's active, currently consented remote recipient (None when non-remote or unconsented),
    naming the room it starts in (``project_id``, else the room row's id; none for Main): it speaks for this work only
    while the work lives there (``_started_consent``). A work that speaks for a place (``place``) is stamped only while
    that place's consent (consciousness') stands there too, and its stamp says so."""
    tid = str(task_id or "").strip()
    where = str(project_id or ((room.get("project_id") or room.get("id")) if isinstance(room, Mapping) else "") or "").strip()
    if not tid or not _remote_engine(model, use_local) or (room is not None and not where):
        return None
    known = engines(cfg := _live_settings() if settings is None else settings)
    if (found := _reaches(known, model, use_local)) is None:
        return None
    if scope == MAIN_CHAT_SCOPE:
        # The admission of a host-assigned chat route can outlive another pick. The standing grant is still for
        # exactly this trusted, enabled engine and source. Work that speaks elsewhere cannot take this stamp.
        ok = not (where or place) and granted(normalize_grants(_reader(cfg)(SCOPES_KEY))[0], found, scope)
    else:
        ok = (any(same(found, item) for item in room_consents(room)) if room is not None else (
            scope in SETTINGS_SCOPES and _scope_active(cfg, known, scope, found))) and (
            not place or _scope_active(cfg, known, "consciousness", found))
    return {**found, "purpose": "work", "scope": "room" if room is not None else scope, "task_id": tid,
            "room": where, **({"place": True} if place else {})} if ok else None

def resolve_place_model(model: str, *, settings: Optional[Mapping[str, Any]] = None, task_id: str = "") -> Tuple[str, bool, Optional[Dict[str, str]], str, str]:
    """Resolve a place/circle ``model`` once: ``(routed, use_local, started_stamp, refusal_code, refusal_message)``."""
    from ouroboros.route_choice import following_route
    text = str(model or "").strip()
    if _remote_engine(text):
        return text, False, None, "place_remote_model_unsupported", "Places and circles do not take a server engine model directly; configure Background consciousness in Settings."
    if text not in ("", "main", "light"):
        return text, False, None, "", ""
    try:
        cfg = _live_settings() if settings is None else settings
        routed, local = following_route(text or "consciousness", read=_reader(cfg))
    except Exception:
        log.warning("Settings unreadable while resolving place model %r", text, exc_info=True)
        return "", False, None, "place_remote_recipient_unconfirmed", "Settings are unreadable while checking this place model route."
    if not _remote_engine(routed, local):
        return routed, bool(local), None, "", ""
    if (found := _reaches(known := engines(cfg), routed, local)) is None or not _scope_active(cfg, known, "consciousness", found):
        who = f"The {text!r} alias" if text else "Background consciousness"
        return routed, False, None, "place_remote_recipient_unconfirmed", f"{who} currently reaches a server engine ({routed}) that is not currently active and confirmed for Background consciousness and places."
    tid = str(task_id or "").strip()
    stamp = {**found, "purpose": "work", "scope": "consciousness", "task_id": tid, "room": ""}  # a place is no room
    return routed, False, (stamp if tid else None), "", ""

def place_model_refusal(model: str, *, settings: Optional[Mapping[str, Any]] = None) -> Tuple[str, str]:
    """Validate a place/circle model before saving: never literal remote; aliases only if active for consciousness."""
    return ("", "") if not (text := str(model or "").strip()) else resolve_place_model(text, settings=settings)[3:]


def engine_facts(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Dict[str, List[str]]]:
    """For ``/api/state``: each active engine's scopes that Main and its following roles reach there now with no
    consent (rooms say theirs in their own sheet). Settings only; no host contacted."""
    grants = normalize_grants(_reader(settings)(SCOPES_KEY) or None)[0]
    out: Dict[str, Dict[str, List[str]]] = {}
    for route in routes(settings):
        if not granted(grants, route["recipient"], route["scope"]):
            scopes = out.setdefault(route["recipient"]["engine"], {"unconfirmed": []})["unconfirmed"]
            if route["scope"] not in scopes:
                scopes.append(route["scope"])
    return out


__all__ = [
    "CHECKER_CHOICES", "CONFIRMATION_FIELD", "FOLLOWING_ROLES", "IDENTITY", "MAIN_CHAT_SCOPE", "OWNER_RECIPIENT_KEY", "ROOM_KEY", "STARTED_KEY", "RecipientPreview",
    "RecipientsUnconfirmed", "SCOPES", "SCOPES_KEY", "SEND_REFUSAL", "SETTINGS_SCOPES", "UNCONFIRMED", "admit_send", "main_chat_choice_write",
    "checking", "complete", "configured_recipient", "current_answer", "engine_facts", "engines", "granted", "judge_room_choice", "judge_settings_write", "media_refusal",
    "judge_work_switch", "kept_consents", "normalize_answer", "normalize_grants", "owner_answer", "place_model_refusal", "preview", "recipient",
    "resolve_place_model", "room_consents", "routes", "same", "send_purpose", "started_recipient", "unconfirmed_words", "verify_work_recipient", "work_choice_refusal",
]

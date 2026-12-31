"""Which Claudexor engine a new agent session runs on: this Mac's built-in engine or a saved server engine.

Three places can name an engine, and the first that does wins (``resolve_computer``: no room level and no header switch):

1. the request itself: the typed ``computer`` argument of ``schedule_subagent`` / ``delegate_start`` (never parsed
   from prose), confirmed once on the job’s owner quiz before it may start;
2. the agent's own Engine: ``OUROBOROS_SUBAGENT_COMPUTERS`` ``{subagent_id: name}``, a top-level key beside the
   Agents roster (like ``OUROBOROS_MODEL_ACCOUNTS``), so ``OUROBOROS_SUBAGENTS`` keeps its bytes and an older
   Ouroboros still reads the roster;
3. Settings: ``OUROBOROS_NEW_SESSIONS_COMPUTER`` ("" = this Mac).

A room keeps its chosen model, and a model route that names its engine (``claudexor@<name>::``) runs there; neither
is a placement. ``local`` names this Mac's engine explicitly wherever a name is accepted (a connection is never called
``local``). An absent Settings value is unset. A name at any level is the owner's choice: a start on a computer that
is removed, switched off or unreachable is refused, never moved; a placement setting that cannot be read refuses the
new start too (``placement_unreadable``), since reading it as unset would move it to this Mac unseen.

Only agent sessions and subscription models served through Claudexor move. A model paid by key, the local model and
a route that already names an engine keep where they run; Main never moves (a remote Main is chosen explicitly as
the ``claudexor@<name>::…`` source). One rule places a row in every role it serves (``onto_engine``): a delegated
start (request, agent, Settings), a review or deep-review seat (its agent's own Engine only, ``seat_route``) and a
nanny's cognition from a named row. A row's account pin is an account of This Mac's engine (Settings › Agents
lists that engine's), so it rides only there; on another computer the row asks that computer's Auto account, never
a same-named one. The Safety Supervisor's second check reads only on This Mac's engine or a key: its row on another
computer is refused before anything is sent (``second_check_refusal``). A continuation runs where its predecessor
ran (``place_delegated``).

The PR era stored a session's computer as ``route.engine`` inside the roster row. Such a row still reads (the
parser keeps the field), its pin counting as that engine's account until then (``with_computers``: never This Mac's,
whatever a request or the agent's Engine names), and every settings write moves the computer into
``OUROBOROS_SUBAGENT_COMPUTERS`` and writes the row without it or that pin (``carry_legacy_computers``).
What a start of a row gets, beside its saved choice, is the catalog's and ``inspect_subagent``'s fact (``row_runs_on``).
"""

from __future__ import annotations

import json
import logging
import uuid
from functools import lru_cache
from typing import Any, Dict, Mapping, NamedTuple, Optional, Tuple

log = logging.getLogger(__name__)

COMPUTERS_KEY = "OUROBOROS_SUBAGENT_COMPUTERS"
AGENT_FAST = "_agent_fast"  # server-owned evidence, keyed like the computer choices
AGENT_REVISIONS = "_agent_processing_revisions"  # last change per saved assignment, including a reset
NEW_SESSIONS_KEY = "OUROBOROS_NEW_SESSIONS_COMPUTER"
LOCAL = "local"  # this Mac's engine, said explicitly
PLACEMENT_KEYS = (COMPUTERS_KEY, NEW_SESSIONS_KEY)
# What a remote engine refuses of a new session (``remote_engines.RemoteEngineGateway``).
REMOTE_SESSION_LIMITS = ("plan turns and other thread sessions", "workspace='in_place'",
                         "a folder that is not a Git project, except a No-folder Project's evidence-only investigation")
ORDER_SENTENCE = "Who decides where it runs: a request in chat first, then the agent, then Settings."


def _name_error(value: Any, *, local_ok: bool) -> str:
    from ouroboros.remote_engines import _RESERVED_NAMES, CONNECTION_NAME

    if not isinstance(value, str):
        return "must be a computer name"
    if value == LOCAL and local_ok:
        return ""
    if not CONNECTION_NAME.fullmatch(value) or value in _RESERVED_NAMES:
        return "must name a connected computer" + (" or 'local'" if local_ok else "")
    return ""


def normalize_computer(raw: Any, *, key: str = NEW_SESSIONS_KEY) -> Tuple[str, str]:
    """``(name, error)`` of one stored choice: "" (this computer / unset), ``local`` or a connection name."""
    value = "" if raw is None else raw
    if isinstance(value, str):
        value = value.strip()
    if value == "":
        return "", ""
    error = _name_error(value, local_ok=True)
    return ("", f"{key} {error}.") if error else (value, "")


def normalize_subagent_computers(raw: Any, *, keep_clear: bool = False) -> Tuple[Dict[str, str], str, str]:
    """``(mapping, canonical_text, error)``; ``keep_clear`` retains explicit clears for the write prologue only."""
    key = COMPUTERS_KEY
    if raw is None or raw == "":
        return {}, "{}", ""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {}, "{}", f"{key} must be a JSON object {{agent id: computer}}."
    if not isinstance(raw, dict):
        return {}, "{}", f"{key} must be an object {{agent id: computer}}."
    out: Dict[str, str] = {}
    for agent, name in raw.items():
        if not isinstance(agent, str) or not agent.strip():
            return {}, "{}", f"{key}: an agent id must be a non-empty string."
        if name in (None, ""):
            if keep_clear and name == "":
                out[agent.strip()] = ""
            continue
        if error := _name_error(name, local_ok=True):
            return {}, "{}", f"{key}[{agent!r}] {error}."
        out[agent.strip()] = name
    return out, json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":")), ""


def _read(settings: Optional[Mapping[str, Any]], key: str) -> Any:
    if settings is None:
        from ouroboros.settings_integrity import runtime_setting

        return runtime_setting(key, None)
    return settings.get(key)


def subagent_computers(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, str]:
    mapping, _text, error = normalize_subagent_computers(_read(settings, COMPUTERS_KEY))
    if error:
        log.warning("Agent computers unreadable, every agent reads as unset: %s", error)
    return mapping


def new_sessions_computer(settings: Optional[Mapping[str, Any]] = None) -> str:
    """The Settings default ("" or ``local``: this computer)."""
    name, error = normalize_computer(_read(settings, NEW_SESSIONS_KEY))
    if error:
        log.warning("New sessions computer unreadable, read as this computer: %s", error)
    return name


def _placeable(route: Mapping[str, Any]) -> bool:
    """Whether any level could move this route (``place_helper``): an agent session, or a subscription model of this
    computer's engine. A model paid by key, the local model and a route naming its engine need no placement."""
    from ouroboros.provider_models import parse_model_route

    if route.get("kind") == "agent_session":
        return True
    parsed = parse_model_route(str(route.get("target_id") or "")) if route.get("kind") == "api_model" else None
    return bool(parsed is not None and parsed.kind == "claudexor" and parsed.valid and not parsed.connection)


def _engine(name: str) -> str:
    return "" if name in ("", LOCAL) else name


def processing_recipient(name: str, settings: Optional[Mapping[str, Any]] = None) -> str:
    """Compare the complete trusted remote identity without copying its SSH details into an actor."""
    from ouroboros.delegate_start_claims import _recipient_digest
    from ouroboros.remote_recipients import engines
    from ouroboros.route_choice import route_settings_view

    if settings is None:
        view = route_settings_view()
        if not view:
            return ""
        settings = view[0]
    row = engines(settings).get(name)
    if not row or not row["enabled"]:
        return ""
    return _recipient_digest({"kind": "remote", "connection": name, **row})


def processing_recipients(settings: Mapping) -> dict:
    """Settings tokens cover a change behind a name, including a newly trusted recipient."""
    from ouroboros.delegate_start_claims import _recipient_digest
    from ouroboros.remote_recipients import engines

    return {name: _recipient_digest({"kind": "remote", "connection": name, **row}) if row["enabled"] else ""
            for name, row in engines(settings).items()}


def with_computers(config: Any, settings: Mapping[str, Any], *, for_comparison: bool = False) -> Any:
    """``config`` (``ConfiguredSubagents``, as parsed from the saved roster) with each session row's ``route.engine``
    its own Computer, in memory only: the roster serializer never writes it back (``route_spec_dict(...,
    placement=False)``). A PR-era row's own ``route.engine`` stays where the key names nothing, and the pin it saved
    beside that engine is marked as that engine's account (``route.pin_engine``), whatever the key or a request later
    names. It names rows (their handles and identity); the pin and an API row's target stay as saved, since where a
    start or a seat runs, and on which account, is decided per start (``place_delegated``, ``seat_route``).
    For comparison only, a placeable API row has the same Engine facet and a draft clear overrides a legacy engine.
    These comparison routes are not dispatched or serialized."""
    from dataclasses import replace

    if config is None or not getattr(config, "items", None):
        return config
    mapping = (normalize_subagent_computers(settings.get(COMPUTERS_KEY), keep_clear=True)[0]
               if for_comparison else subagent_computers(settings))
    rows = []
    for row in config.items:
        chosen = mapping.get(row.subagent_id)
        if row.route.is_session and row.route.engine and row.route.credential_profile_id:
            row = replace(row, route=replace(row.route, pin_engine=row.route.engine))  # that server's, never This Mac's
        if chosen is not None and (row.route.is_session or (for_comparison and _placeable(
                {"kind": row.route.kind, "target_id": row.route.target_id}))):
            row = replace(row, route=replace(row.route, engine=_engine(chosen), workspace=""))
        rows.append(row)
    return replace(config, items=tuple(rows))


def _split_target(model: Any) -> Tuple[str, str]:
    """``(plain_route, engine)``: ``claudexor@<name>::x`` as ``("claudexor::x", name)``; any other text unchanged."""
    from ouroboros.provider_models import parse_model_route

    text = str(model or "").strip()
    route = parse_model_route(text)
    if route.kind != "claudexor" or not route.connection or not route.valid:
        return text, ""
    return f"claudexor::{route.model.strip()}", route.connection


def _target_engine(route: Mapping[str, Any]) -> str:
    """The computer an ``api_model`` row's ``claudexor@<name>::`` target names (never saved so again)."""
    if route.get("kind") not in ("api_model", "api_chat"):
        return ""
    return _split_target(route.get("target_id"))[1]


def _roster_rows(raw: Any) -> list:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError:
            return []
    items = raw.get("items") if isinstance(raw, dict) else None
    return [row for row in items if isinstance(row, dict)] if isinstance(items, list) else []


def stored_places(stored: Optional[Mapping[str, Any]]) -> Dict[str, Tuple[str, str]]:
    """``{agent id: (computer, pin)}`` of each row the stored roster places itself (a PR-era ``route.engine`` or a
    ``claudexor@<name>::`` target), with the account pin saved beside it ("" when none): what the next write moves
    beside the roster by stable id (``carry_legacy_computers``), whatever a draft of that row says."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    places: Dict[str, Tuple[str, str]] = {}
    for row in _roster_rows((stored or {}).get(SUBAGENTS_SETTING)):
        route = row.get("route") if isinstance(row.get("route"), dict) else {}
        engine = route.get("engine") or _target_engine(route)
        if isinstance(engine, str) and engine and isinstance(row.get("subagent_id"), str):
            pin = route.get("credential_profile_id")
            places[row["subagent_id"].strip()] = (engine, pin.strip() if isinstance(pin, str) else "")
    return places


def writer_computers(roster: str, settings: Mapping[str, Any], stored: Optional[Mapping[str, Any]]) -> Dict[str, str]:
    """The ``{agent id: computer}`` the next settings write keeps beside ``roster``: ``carry_legacy_computers`` on a
    copy of ``settings``, against the ``stored`` document it will meet."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    probe = {**settings, SUBAGENTS_SETTING: roster}
    carry_legacy_computers(probe, stored)
    return subagent_computers(probe)


def stored_first(settings: Mapping[str, Any], stored: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """``settings`` where each roster row the stored roster already places carries no placement of its own: for a
    stable id the saved provenance wins, and a draft's copy never overrides it (``carry_legacy_computers`` lets the
    later side win and counts a posted engine as naming the pin). A row not on disk keeps what it was sent with."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    raw = settings.get(SUBAGENTS_SETTING)
    places = stored_places(stored)
    if not places or raw in (None, ""):
        return dict(settings)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) else json.loads(json.dumps(raw))
    except (TypeError, ValueError):
        return dict(settings)
    for row in _roster_rows(parsed):
        route = row.get("route")
        if isinstance(route, dict) and str(row.get("subagent_id") or "").strip() in places:
            for key in ("engine", "workspace", "pin_engine"):
                route.pop(key, None)
    return {**settings, SUBAGENTS_SETTING: json.dumps(parsed) if isinstance(raw, str) else parsed}


def carry_legacy_computers(settings: Dict[str, Any], stored: Optional[Mapping[str, Any]] = None, *,
                           keep_clear: bool = False) -> bool:
    """Settings-write prologue: a roster row carrying ``route.engine`` or an ``api_model`` target
    ``claudexor@<name>::…`` (in this write, else in the stored file) has the computer
    moved into ``OUROBOROS_SUBAGENT_COMPUTERS`` unless the agent already names a computer there, and this write's
    roster loses the field and the account pin saved beside it: an account of that engine, where a row's pin now
    names This Mac's (``onto_engine``). A writer that already dropped the field (Settings › Agents never sends it
    back) and returns the very pin the stored row saved beside it loses that pin too; a pin this write chose anew is
    the owner's account of This Mac and stays. ``True`` when anything moved. ``route.workspace`` (the project-on-a-server
    mode, off in this version) is dropped with it."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    rows_of = _roster_rows

    found: Dict[str, str] = {}
    left: Dict[str, str] = {}  # the pin a stored PR-era row saved beside its engine: that engine's account
    for stored_side, source in ((True, (stored or {}).get(SUBAGENTS_SETTING)), (False, settings.get(SUBAGENTS_SETTING))):
        for row in rows_of(source):
            route = row.get("route") if isinstance(row.get("route"), dict) else {}
            # A remote target this write sends itself is refused (``placement_save_error``), never moved quietly.
            engine = route.get("engine") or (_target_engine(route) if stored_side else "")
            if isinstance(engine, str) and engine and isinstance(row.get("subagent_id"), str):
                found[row["subagent_id"].strip()] = engine
                if stored_side and isinstance(route.get("credential_profile_id"), str):
                    left[row["subagent_id"].strip()] = route["credential_profile_id"].strip()
    base = settings.get(COMPUTERS_KEY, (stored or {}).get(COMPUTERS_KEY))
    mapping, text, error = normalize_subagent_computers(base, keep_clear=True)
    if error:
        return False  # an unreadable placement map is refused by its own validator, never wiped quietly
    final_text = text if keep_clear else normalize_subagent_computers(mapping)[1]
    if not found and "" not in mapping.values():
        if COMPUTERS_KEY in settings and settings[COMPUTERS_KEY] != final_text:
            settings[COMPUTERS_KEY] = final_text
            return True
        return False
    for agent, engine in found.items():
        if not _name_error(engine, local_ok=False):
            mapping.setdefault(agent, engine)
    settings[COMPUTERS_KEY] = normalize_subagent_computers(mapping, keep_clear=keep_clear)[1]
    if not found:
        return True
    raw = settings.get(SUBAGENTS_SETTING)
    if raw not in (None, ""):
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else json.loads(json.dumps(raw))
        except ValueError:
            return True  # an unreadable roster is refused by its own parser, not here
        for row in rows_of(parsed):
            if isinstance(row.get("route"), dict):
                route = row["route"]
                named = route.pop("engine", None)
                route.pop("workspace", None)
                agent = str(row.get("subagent_id") or "").strip()
                if _target_engine(route) and agent in found:  # a stored PR-era target
                    named, route["target_id"] = True, _split_target(route["target_id"])[0]
                pin = str(route.get("credential_profile_id") or "").strip()
                # That engine's account, never This Mac's: also when the writer dropped the engine and sends back the
                # pin the stored row saved beside it. A pin this write chose anew is This Mac's and stays.
                if pin and (named or left.get(agent) == pin):
                    route["credential_profile_id"] = ""
        settings[SUBAGENTS_SETTING] = json.dumps(parsed, ensure_ascii=False) if isinstance(raw, str) else parsed
    return True


def remote_route_error(body: Mapping[str, Any], stored: Optional[Mapping[str, Any]] = None) -> str:
    """Why a save names a model on another engine where only Main and a room's model may (one sentence), "" when
    it does not: an Agents row (an older Ouroboros drops the whole roster on it; an agent's computer is its own
    key) or any other model role, the fallback chain included; with the role's local box off a trailing `` (local)`` is
    part of its id and hides nothing. Safety's own slot saved again exactly as ``stored`` holds it (a checker kept on a
    server, ``remote_recipients``) names nothing new; its sends are judged there."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS
    from ouroboros.provider_models import claudexor_engine
    from ouroboros.route_choice import box_checked
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    saved = stored or {}
    for role, key in MODEL_ROLE_SETTINGS.items():
        box = f"USE_LOCAL_{role.upper()}"
        has_box = box in SETTINGS_DEFAULTS
        if role == "main" or (key not in body and not (has_box and box in body)):
            continue
        model = body.get(key, saved.get(key))  # a partial save can change only the lane of the saved role
        if role == "safety" and isinstance(stored, Mapping) and str(model or "") == str(saved.get(key) or ""):
            continue
        network = has_box and not box_checked(body.get(box, saved.get(box)))
        for item in str(model or "").split(","):
            if claudexor_engine(item, use_local=False if network else None):
                return (f"{key}: a model on another computer is chosen for Main or a room only; this role runs on "
                        "this computer's engine or a key. Nothing was saved.")
    recheck_key = "OUROBOROS_MODEL_SAFETY_RECHECK"
    if recheck_key in body and claudexor_engine(str(body.get(recheck_key) or "")):
        return (f"{recheck_key}: a model on another computer is chosen for Main or a room only; the second check runs "
                "on this computer's engine or a key. Nothing was saved.")
    raw = body.get(SUBAGENTS_SETTING)
    try:
        parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
    except ValueError:
        return ""
    items = parsed.get("items") if isinstance(parsed, dict) else None
    for row in items if isinstance(items, list) else []:
        route = row.get("route") if isinstance(row, dict) and isinstance(row.get("route"), dict) else {}
        if _target_engine(route):
            return (f"{SUBAGENTS_SETTING}: agent {row.get('subagent_id')!r} names a model on another computer; an "
                    f"agent's computer is its own setting ({COMPUTERS_KEY}). Nothing was saved.")
    return ""


def placement_save_error(body: Dict[str, Any], stored: Mapping[str, Any], *, restored: Optional[Mapping[str, Any]] = None) -> Tuple[str, str]:
    """``(message, code)`` refusing a settings save's computer keys, ``("", "")`` when it may go; valid values are
    made canonical in ``body``. Only the shape is judged: a name later removed refuses the starts that reach it, so a
    save never depends on a host answering."""
    from ouroboros.remote_engines import TRUST_KEY, bind_saved_trust

    trust, said = bind_saved_trust(body, stored)  # the owner's consent to the store this Mac proved, never a flag
    if said:
        return said + " Nothing was saved.", "engine_trust_unproven"
    if trust is not None:
        body[TRUST_KEY] = trust
    if error := remote_route_error({**body, **restored} if restored else body, stored):
        return error, "remote_route_role_invalid"
    if COMPUTERS_KEY in body:
        _mapping, text, error = normalize_subagent_computers(body[COMPUTERS_KEY], keep_clear=True)
        if error:
            return error, "subagent_computers_invalid"
        body[COMPUTERS_KEY] = text
    if NEW_SESSIONS_KEY in body:
        name, error = normalize_computer(body[NEW_SESSIONS_KEY], key=NEW_SESSIONS_KEY)
        if error:
            return error, "new_sessions_computer_invalid"
        body[NEW_SESSIONS_KEY] = name
    return "", ""


def resolve_computer(subagent_id: str, route: Mapping[str, Any], settings: Optional[Mapping[str, Any]] = None,
                     *, requested: str = "", agent_only: bool = False) -> Tuple[str, str, str]:
    """``(engine, basis, refusal)``: which level chose the engine ("" = this computer) or could not be read.
    Read and parse each needed level once: a higher choice including ``local`` skips lower levels, and unread
    never means unset. Review seats and second checks never inherit the Settings default."""
    if not _placeable(route):
        return "", "none", ""
    if requested:
        return _engine(requested), "request", ""
    mapping, _text, error = normalize_subagent_computers(_read(settings, COMPUTERS_KEY))
    basis = "agent"
    name = mapping.get(str(subagent_id or ""), "") or str(route.get("engine") or "")
    if not error and not name and not agent_only:
        basis = "settings"
        name, error = normalize_computer(_read(settings, NEW_SESSIONS_KEY))
    if error:
        advice = "." if agent_only else " or name the computer in this request."
        return "", basis, f"placement_unreadable: {error} Nothing started; fix it in Settings › Claudexor engines{advice}"
    return (_engine(name), basis, "") if name else ("", "none", "")


# --- where a new helper runs ----------------------------------------------------------------------------------------

def on_engine(model: str, engine: str) -> str:
    """``model`` on ``engine``: a subscription route of this computer's engine as the same source and model there; ""
    for any other route (an API key, the local lane, a route naming an engine, one the grammar cannot split)."""
    from ouroboros.provider_models import claudexor_route, parse_claudexor_model, parse_model_route

    route = parse_model_route(model)
    if not engine or route.kind != "claudexor" or not route.valid or route.connection:
        return ""
    try:
        source, native = parse_claudexor_model(model)
    except ValueError:
        return ""
    return claudexor_route(engine, source, native)


def onto_engine(route: Mapping[str, Any], engine: str) -> Optional[Dict[str, Any]]:
    """THE rule of a saved row's route on ``engine`` ("" = This Mac's), in every role the row serves: a session gets (or
    loses) ``engine``; a subscription route of This Mac's engine names ``engine`` in its target; ``None`` for a route no
    engine moves (a model paid by key stays direct, the local model, a route naming its engine). The row's pin is an
    account of This Mac's engine (Settings › Agents lists that engine's), or of the engine a PR-era row saved it beside
    (``pin_engine``), so it rides only there: elsewhere the route asks that computer's Auto account, never a same-named
    account of another engine."""
    if not _placeable(route):
        return None
    placed = {key: value for key, value in route.items() if key not in ("engine", "workspace", "pin_engine")}
    if route.get("kind") == "agent_session":
        placed.update({"engine": engine} if engine else {})
    elif engine:
        placed["target_id"] = on_engine(str(route.get("target_id") or ""), engine)
        if not placed["target_id"]:
            return None
    if placed.get("credential_profile_id") and engine != str(route.get("pin_engine") or ""):
        placed["credential_profile_id"] = ""
    return placed


def payment_route(route: Mapping[str, Any]) -> Tuple[str, bool, str]:
    """The placed destination, including its account choice ("" for Auto). A session names its engine too."""
    pin = str(route.get("credential_profile_id") or "")
    if route.get("kind") == "api_model":
        from ouroboros.subagent_runtime import configured_actor_route

        return (*configured_actor_route({"route": route}, {}), pin)
    from ouroboros.provider_models import claudexor_route
    from ouroboros.subagents import parse_subagent_harness

    harness = parse_subagent_harness(route.get("target_id")) if route.get("kind") == "agent_session" else None
    model = claudexor_route(str(route.get("engine") or ""), harness.route_id, harness.model) if harness else ""
    return model, False, pin


def session_processing(preference: str, route_id: str, engine: dict, *, chosen_on: Any, recipient: Any = None,
                       model: str = "", profile_id: str = "") -> str:
    """Check the program and the opened gateway, including an Auto model and a continuation on its prior store."""
    from ouroboros.delegate_start_claims import _recipient_digest
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.model_slots import ACCELERATED_TIERS, normalize_call_tier
    from ouroboros.provider_models import claudexor_route
    from ouroboros.supervisor_route import agent_tier_on_route

    preference = normalize_call_tier(preference)
    if preference not in ACCELERATED_TIERS:
        return preference
    if not (isinstance(engine, dict) and route_id):
        return ""
    ref = recorded_ref(engine)
    if is_remote_ref(ref):
        if not recipient or recipient != _recipient_digest(ref):
            return ""
        name = ref["connection"]
    elif engine:  # managed work and peer engines are distinct from the built-in one
        return ""
    else:
        name = ""
    return agent_tier_on_route(preference, chosen_on, (claudexor_route(name, route_id, model), False, profile_id))


def session_on_engine(actor: dict, engine: dict) -> dict:
    source = actor.get("processing_source") or {}
    route = actor["route"]
    tier = session_processing(actor.get("processing_preference", ""), route.route_id, engine,
                              model=getattr(route, "model", ""), profile_id=getattr(route, "profile_id", ""),
                              chosen_on=source.get("processing_chosen_on"), recipient=source.get("processing_recipient"))
    return {**actor, "processing_preference": tier}


def agent_payment_route(row: Any, settings: Mapping[str, Any]) -> Tuple[str, bool]:
    """Where the row's own tier was chosen. Neither a one-job request nor the default for new sessions edits it."""
    try:
        return payment_route(_route_of(seat_route(row.subagent_id, row.route, settings)))[:2]
    except ValueError:  # a requested computer can still place the run, but the row proves no source
        return "", False


def _paired_ids(raw: Any) -> dict[str, None]:
    """The empty tier *present* in the row pairs it with its server-owned choice. The old writer
    drops empty tiers and writes a bare 'fast' on reselection. Neither can revive a stale companion."""
    return dict.fromkeys(key for row in _roster_rows(raw)
                         if row.get("processing_preference") == "" and isinstance(key := row.get("subagent_id"), str))


# Handles, seats and starts can read every row of the same serialized roster. Cache only its
# marker positions. The evidence itself and mutable drafts are always read from the caller.
_paired_text_ids = lru_cache(maxsize=1)(_paired_ids)


def _fast_index(settings: Mapping) -> dict[str, None]:
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    raw = settings.get(SUBAGENTS_SETTING)
    return _paired_text_ids(raw) if isinstance(raw, str) else _paired_ids(raw)


def agent_fast_choices(settings: Mapping) -> dict:
    saved = settings.get(AGENT_FAST)
    if not isinstance(saved, dict) or not saved:
        return {}
    return {key: saved[key] for key in _fast_index(settings)
            if isinstance(saved.get(key), dict) and saved[key].get("processing_chosen_on")}


def _catalog_tiers(settings: Mapping, choices: dict, tier: str) -> dict:
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    if not choices:
        return {}
    raw = settings[SUBAGENTS_SETTING]
    catalog = json.loads(raw) if isinstance(raw, str) else json.loads(json.dumps(raw))
    for row in _roster_rows(catalog):
        if isinstance(row.get("subagent_id"), str) and row["subagent_id"] in choices:
            row["processing_preference"] = tier
    return {SUBAGENTS_SETTING: json.dumps(catalog, ensure_ascii=False, separators=(",", ":"))}


def agent_catalog_view(settings: Mapping) -> Mapping:
    """The editor and agent identities see the selection, even when its connection is away."""
    choices = agent_fast_choices(settings)
    return {**settings, **_catalog_tiers(settings, choices, "fast")} if choices else settings


def agent_fast_source(settings: Mapping, key: str) -> dict:
    saved = settings.get(AGENT_FAST)
    choice = saved.get(key) if isinstance(saved, dict) else None
    return choice if isinstance(choice, dict) and choice.get("processing_chosen_on") and key in _fast_index(settings) else {}


def agent_token_facts(settings: Mapping, document: Mapping, *, revisions: dict | None = None) -> tuple[tuple, dict | None]:
    """An existing Fast (including an unbound one) makes all API revisions part of the restore
    guard. Otherwise only a new API Fast pick depends on them: its dispatch token alone can
    match again after replacing a key and putting the same bytes back."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.provider_connections import recorded_revisions, settings_snapshot
    from ouroboros.remote_recipients import engines

    if revisions is None:
        revisions = recorded_revisions(settings_snapshot()) or {}
    try:
        protected = bool(agent_fast_choices(settings) or (settings.get(SUBAGENTS_SETTING) and _fast_rows(settings)))
    except ValueError:
        protected = True  # An unreadable roster cannot rule out a Fast assignment.
    computers = settings.get(COMPUTERS_KEY)
    facts = (document.get(AGENT_FAST), {} if computers is None else computers, engines(settings),
             revisions if protected else {})
    if document.get(AGENT_REVISIONS):
        facts += (document[AGENT_REVISIONS],)
    return facts, None if protected else revisions


def _catalog_rows(raw: Any) -> tuple[dict, dict]:
    from ouroboros.configured_subagents import parse_configured_subagents

    rows, fast = {}, {}
    for row in parse_configured_subagents(raw).items:
        rows[row.subagent_id] = row
        if row.processing_preference == "fast":
            fast[row.subagent_id] = row
    return rows, fast


# Share the immutable rows between the read token and the editor's Fast status. Payment evidence
# never enters the cache, and mutable drafts still go through the parser on each call.
_text_rows = lru_cache(maxsize=1)(_catalog_rows)


def _agent_rows(settings: Mapping, *, fast_only: bool = False) -> dict:
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    raw = agent_catalog_view(settings).get(SUBAGENTS_SETTING)
    rows, fast = _text_rows(raw) if isinstance(raw, str) else _catalog_rows(raw)
    return fast if fast_only else rows


def _fast_rows(settings: Mapping) -> dict:
    return _agent_rows(settings, fast_only=True)


def carry_agent_fast(prepared: dict, stored: Mapping, removed: set) -> None:
    """An ordinary save can keep or retire the old choice. Only the locked owner writer can make one."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    prepared.pop(AGENT_FAST, None)
    previous = agent_fast_choices(stored)
    if not previous or SUBAGENTS_SETTING in removed:
        return
    try:
        old = _fast_rows(stored)
        new = _fast_rows({**prepared, AGENT_FAST: previous})
    except ValueError:  # the roster writer diagnoses unreadable rows
        return
    retained = {key: choice for key, choice in previous.items() if key in old and key in new}
    if retained:
        prepared[AGENT_FAST] = retained
        prepared.update(_catalog_tiers(prepared, retained, ""))


def agent_processing_revisions(document: Mapping) -> dict[str, str]:
    """Only saved ids and writer-minted opaque values, never payment evidence or a proposed roster."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING

    saved = document.get(AGENT_REVISIONS)
    if not isinstance(saved, dict) or not saved:
        return {}
    return {key.strip(): value for row in _roster_rows(document.get(SUBAGENTS_SETTING))
            if isinstance(key := row.get("subagent_id"), str) and isinstance(value := saved.get(key.strip()), str)
            and len(value) == 32 and all(c in "0123456789abcdef" for c in value)}


class _Assignment(NamedTuple):
    row: Any
    computer: str
    recipient: str
    fast: Optional[dict]


def _assignments(document: Mapping) -> dict[str, _Assignment]:
    """Compare the same logical row through spelling changes and the inline-computer migration."""
    normalized = dict(document)
    carry_legacy_computers(normalized, document)
    try:
        rows = _agent_rows(normalized)
    except ValueError:
        return {}  # absent or unreadable, never evidence for a replacement row
    places = subagent_computers(normalized)
    recipients = processing_recipients(normalized) if places else {}
    choices = agent_fast_choices(normalized)
    return {key: _Assignment(row, places.get(key, ""), recipients.get(places.get(key, ""), ""), choices.get(key))
            for key, row in rows.items()}


def revise_agent_processing(prepared: dict, stored: Mapping, selected: tuple, *, owner_write: bool) -> None:
    """After removals and Fast binding, under the settings lock. Only a changed or explicitly chosen
    assignment gets a revision. Dropping an id drops its revision, recreating it always mints another."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.model_slots import FAST_BIND_PREFIX

    prepared.pop(AGENT_REVISIONS, None)
    if not selected and not prepared.get(SUBAGENTS_SETTING):
        return
    revisions = agent_processing_revisions(stored)
    before, after = _assignments(stored), _assignments(prepared)
    for key in selected:
        if key not in after or after[key].row.processing_preference == "fast":
            raise ValueError("Choose Standard, Economy or the default for the named agent.")
        _check_agent_owner(after[key].row, owner_write)
    for key, assignment in after.items():
        if key not in selected and before.get(key) == assignment:
            continue
        revisions[key] = uuid.uuid4().hex
        choice = assignment.fast
        if (choice and key in before and choice == before[key].fast
                and str(choice.get("choice_id")).startswith(FAST_BIND_PREFIX)):
            # A changed assignment ends the operator's undo. The original payer stays put.
            prepared[AGENT_FAST][key] = {**choice, "choice_id": uuid.uuid4().hex}
    if kept := {key: value for key, value in revisions.items() if key in after}:
        prepared[AGENT_REVISIONS] = kept


def _check_agent_owner(row: Any, owner_write: bool) -> None:
    if row and row.rechecks_flags and not owner_write:
        from ouroboros import config
        from ouroboros.safety_config import SupervisorOwnerRefusal

        if not config.runtime_mode_at_least(config.get_runtime_mode(), "cyber_pro"):
            tier = "Fast" if row.processing_preference == "fast" else "processing"
            raise SupervisorOwnerRefusal(f"Use /api/owner/safety-model to choose {tier} for the second checker.")


def bind_agent_fast(document: dict, subagent_id: str, connection_plan: dict, *, confirmed_connection: str = "",
                    owner_write: bool = False, bind_id: str = "", effective: Mapping | None = None) -> None:
    """Bind one explicit Settings choice to its confirmed connection under lock."""
    from ouroboros.model_slots import FAST_BIND_PREFIX
    from ouroboros.provider_connections import api_connection_for_model, fast_payer
    from ouroboros.provider_models import claudexor_engine, payment_source

    row = _fast_rows(document).get(subagent_id)
    _check_agent_owner(row, owner_write)
    route = agent_payment_route(row, document) if row else ("", False)
    name = api_connection_for_model(*route)
    if not payment_source(*route) or name != confirmed_connection:
        raise ValueError("Reload the agent and choose Fast on its current connection.")
    evidence = {"processing_chosen_on": list(route)}
    if name:
        # A first save can mint a revision. A prior confirmed revision cannot be transferred to a new key.
        revisions = connection_plan["after"]
        payer = fast_payer(route, revisions=revisions, settings=effective, document=document)
        if not payer or connection_plan["before"].get(name, revisions.get(name)) != revisions.get(name):
            raise ValueError("Save the API connection first, then choose Fast again.")
        if payer[2].startswith("api:"):
            evidence["processing_connection"] = payer[2]
        if payer[-1].startswith("proc:"):
            evidence["processing_launch"] = payer[-1]
    elif engine := claudexor_engine(route[0], use_local=route[1]):
        proof = processing_recipient(engine, document)
        if not proof:
            raise ValueError("Choose a trusted computer before choosing Fast.")
        evidence["processing_recipient"] = proof
    # A repeat choice on the same payer must invalidate a pending conditional restore.
    choice = FAST_BIND_PREFIX + bind_id if bind_id else uuid.uuid4().hex
    document[AGENT_FAST] = {**agent_fast_choices(document), subagent_id: {**evidence, "choice_id": choice}}
    document.update(_catalog_tiers(document, document[AGENT_FAST], ""))


def agent_fast_status(settings: Mapping, *, revisions: dict | None = None, document: Mapping | None = None) -> dict:
    """What Settings can display without disclosing an API revision or the computer's identity."""
    from ouroboros.supervisor_route import actor_processing, row_processing

    try:
        rows = _fast_rows(settings)
    except ValueError:
        return {}
    result = {}
    for key, row in rows.items():
        snapshot = row_processing(row, settings)
        if not snapshot.get("processing_chosen_on"):
            result[key] = "unbound"
        else:
            active = actor_processing(snapshot, agent_payment_route(row, settings), settings=settings,
                                      revisions=revisions, document=document)
            result[key] = "active" if active else "held"
    return result


def place_helper(snapshot: Any, *, engine: str, basis: str, account: str = "") -> Any:
    """The actor snapshot a delegated start freezes, placed on ``engine`` ("" = this computer) by ``onto_engine``:
    a session row gets (or loses) ``route.engine``, an API row on a subscription route of This Mac's engine gets that
    route there, and the row's pin rides only on This Mac, whatever engine the roster overlay already named
    (``with_computers``). An ``account`` given is asked there instead; ``placement`` records the basis, the engine and
    a pin left behind. Any other snapshot (an API key, the local model, a model that names its engine), and one that
    runs on This Mac as saved, is returned as it is."""
    route = snapshot.get("route") if isinstance(snapshot, Mapping) else None
    placed = onto_engine(route, engine) if isinstance(route, Mapping) else None
    if placed is None:
        return snapshot
    if account:
        placed["credential_profile_id"] = account
    if not engine and placed == dict(route):
        return snapshot
    pin = str(route.get("credential_profile_id") or "")
    left = pin if pin != str(placed.get("credential_profile_id") or "") else ""
    return {**snapshot, "route": placed,
            "placement": {"by": basis, "engine": engine, **({"row_account": left} if left else {})}}


def place_delegated(ctx: Any, snapshot: Any, continue_from: Any = None, *, computer: Any = None) -> Any:
    """The snapshot a delegated start (``schedule_subagent``, ``delegate_start``) freezes. A continuation runs where
    its predecessor ran (its engine and the account it asked there); a fresh start where ``resolve_computer`` says,
    with ``computer`` the request's own typed choice (``ValueError`` names a malformed one). An unread predecessor
    places nothing: its start refuses on that same read."""
    token = str(continue_from or "").strip()
    if token:
        from ouroboros.delegate_continuation import predecessor_for_start

        return place_continuation(snapshot, predecessor_for_start(ctx, token))
    if not isinstance(snapshot, Mapping):
        return snapshot
    requested, error = normalize_computer(computer, key="computer")
    if error:
        raise ValueError(error)
    route = snapshot.get("route") if isinstance(snapshot.get("route"), Mapping) else {}
    engine, basis, unread = resolve_computer(snapshot.get("selected_subagent_id") or "", route, requested=requested)
    if unread:
        raise ValueError(unread)
    return snapshot if basis == "none" else place_helper(snapshot, engine=engine, basis=basis)


def computer_request_parameters() -> dict:
    """Both ordinary doors publish the same owner-confirmation contract."""
    return {
        "computer": {"type": "string", "description": "Only when my human wants this new work on another computer: 'local' or the name of a trusted engine. They confirm it on a card. Omitted: the computer set in Agents or Settings, without a card."},
        "computer_confirmation": {"type": "string", "description": "The id the refusal named, once my human has pressed Run once on that card; the rest of the call stays the same. Without computer the work would start on another machine than they chose. Neither field goes with a run that exists already."},
    }


def place_continuation(snapshot: Any, prior: Any) -> Any:
    """Use the same predecessor as the inherited tier, plan and effort."""
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    route = snapshot.get("route") if isinstance(snapshot, Mapping) else None
    ref = recorded_ref(prior)
    engine = str(ref.get("connection") or "") if is_remote_ref(ref) else ""
    if prior is None or not isinstance(route, Mapping):
        return snapshot
    row_engine = str(route.get("engine") or "")
    # This Mac's continuation of This Mac's run keeps the row as saved; once either side is another computer (or the
    # pin is a PR-era server's), the run goes where its predecessor ran and asks the account it asked there.
    placed = onto_engine(route, engine) if engine or row_engine or route.get("pin_engine") else None
    if placed is None:
        return snapshot
    asked = str(getattr(prior, "profile_id", "") or "")
    if asked or "credential_profile_id" in placed:
        placed["credential_profile_id"] = asked
    if placed == dict(route):
        return snapshot
    pin = str(route.get("credential_profile_id") or "")
    return {**snapshot, "route": placed, "placement": {"by": "predecessor", "engine": engine,
                                                       **({"row_account": pin} if pin and pin != asked else {}),
                                                       **({"row_engine": row_engine} if row_engine != engine and
                                                          row_engine else {})}}


def seat_route(subagent_id: str, route: Any, settings: Optional[Mapping[str, Any]] = None) -> Any:
    """The route (a ``RouteSpec``, memory only) a review or deep-review seat of a saved row runs: where its agent's own
    Engine says, never the Settings default nor a request (a review names no computer), by ``onto_engine``, so the
    seat runs where Settings › Agents shows that agent, on that computer's Auto account away from This Mac. A row no
    engine moves (a key, the local model) is returned as it is; a placement that cannot be read refuses the seat
    (``ValueError``), never runs it here."""
    from dataclasses import replace

    current = _route_of(route)
    engine, _basis, unread = resolve_computer(subagent_id, current, settings, agent_only=True)
    if unread:
        raise ValueError(unread)
    placed = onto_engine(current, engine)
    if placed is None:
        return route
    return replace(route, target_id=str(placed["target_id"]), engine=str(placed.get("engine") or ""), workspace="",
                   credential_profile_id=str(placed.get("credential_profile_id") or ""))


def second_check_refusal(row: Any, settings: Optional[Mapping[str, Any]] = None) -> str:
    """Why the Safety Supervisor's second check cannot read on ``row`` ('' when it reads here, as it always has). The
    check keeps its permission and the data it reads on This Mac's engine or the row's key: a row whose agent runs on
    another computer (its own Engine, or a route that names one) is refused before anything is sent, never read here
    in its place, and so is one whose placement cannot be read. The Settings default never moves it."""
    route = {"kind": row.route.kind, "target_id": row.route.target_id}
    named = _split_target(row.route.target_id)[1] or str(row.route.engine or "")
    if not named:
        named, _basis, unread = resolve_computer(row.subagent_id, route, settings, agent_only=True)
        if unread:
            return unread
    return (f"its agent {row.subagent_id!r} runs on {named}, and the second check reads a flagged step only on this "
            "computer's engine or a key; nothing was sent") if named else ""


def save_route_error(body: Mapping[str, Any], stored: Optional[Mapping[str, Any]] = None) -> str:
    """The one save judgement of where a route may name another computer (``remote_route_error``: Main and a room's
    model only; an agent's computer is its own setting) for every writer that saves routes: Settings, the model-wait
    card's saved choice (``model_slots.apply_model_role_override``), the Safety Supervisor's owner endpoint and
    onboarding. A PR-era row the stored file holds moves beside the roster as every write moves it
    (``carry_legacy_computers``, on a copy here), so only what the save itself names is judged."""
    probe = dict(body)
    carry_legacy_computers(probe, stored)
    return remote_route_error(probe, stored)


def _route_of(route: Any) -> Dict[str, Any]:
    """A saved row's ``RouteSpec`` as the route mapping ``_placeable`` and ``onto_engine`` read."""
    return {"kind": route.kind, "target_id": route.target_id, "credential_profile_id": route.credential_profile_id,
            **{key: getattr(route, key) for key in ("engine", "pin_engine") if getattr(route, key, "")}}


def assignment_facets(subagent_id: str, route: Any, settings: Mapping[str, Any], *,
                      review: bool = False) -> Optional[Dict[str, str]]:
    """Effective engine and pin for comparison, from the actual placement rules. None means unread."""
    current = _route_of(route)
    engine, _basis, unread = resolve_computer(subagent_id, current, settings, agent_only=review)
    if unread:
        return None
    placed = onto_engine(current, engine)
    return ({} if placed is None else {"engine": engine, "workspace": "",
                                      "credential_profile_id": str(placed.get("credential_profile_id") or "")})


def row_runs_on(subagent_id: str, route: Any, settings: Mapping[str, Any], *, review: bool = False) -> Dict[str, Any]:
    """What an ordinary start of a saved row with no request gets, beside its saved choice (the handle and the saved
    pin stay their own facts): ``runs_on`` (the computer; absent for this computer) and ``runs_on_by`` (``agent`` or
    ``settings``); ``account: auto`` with the saved pin as ``row_account`` when that pin is no account where the start
    runs (``onto_engine``). When the level that decides cannot be read, ``runs_on`` is null with ``runs_on_by:
    placement_unreadable`` (such a start refuses): the saved pin stays apart and no account is claimed. For a
    reviewer, ``review_runs_on`` names where its seat sits when that is known and differs (``local``: This Mac), since
    a seat takes its agent's own Engine only (``seat_route``). Read from settings: no host is contacted."""
    engine, basis, unread = resolve_computer(subagent_id, _route_of(route), settings)
    facts: Dict[str, Any] = {"runs_on": None, "runs_on_by": "placement_unreadable"} if unread else (
        {"runs_on": engine, "runs_on_by": basis} if engine else {})
    pin = str(getattr(route, "credential_profile_id", "") or "")
    if pin and (unread or engine != str(getattr(route, "pin_engine", "") or "")):
        facts.update({} if unread else {"account": "auto"}, row_account=pin)
    if review and basis == "settings" and (unread or engine):
        facts["review_runs_on"] = LOCAL  # reaching Settings already proved the seat's own row names no computer
    return facts


def catalog_facts(rows: Any) -> Dict[str, Any]:
    """The Available-subagents fact beside rows that start on another computer (``row_runs_on``): every such computer
    once, in row order, with what a session there refuses. No account is claimed for them all: each row says the one
    its start asks. ``{}`` when every row starts on this Mac."""
    names = list(dict.fromkeys(str(row.get("runs_on")) for row in rows or () if row.get("runs_on")))
    return {"computers": {"names": names, "refused_there": list(REMOTE_SESSION_LIMITS)}} if names else {}


def place_start(ctx: Any, snapshot: Any, options: Dict[str, Any], *, request: Optional[Mapping[str, Any]] = None) -> Tuple[Any, Any]:
    """Place an explicit delegate_start; the admitted choice crosses only the private call stack."""
    from ouroboros.delegate_start_claims import place_start as _place_start

    return _place_start(ctx, snapshot, options, request=request)


def state_view(settings: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``/api/state``'s ``computers``: the Settings default, every agent's own Engine and the saved engines
    (``name``, ``label``, ``enabled``, ``trusted``: consent bound to a proven store, ``remote_engines.trust_store``;
    ``unconfirmed``: scopes Main and its following roles route there now with no consent,
    ``remote_recipients.engine_facts``); read from settings only, no host is contacted."""
    from ouroboros.remote_engines import engine_connection_rows, trust_store
    from ouroboros.remote_identity import this_computer_name
    from ouroboros.remote_recipients import engine_facts

    try:
        pending = engine_facts(settings)
    except Exception:  # a projection read: the engines stay listed, their pending scopes unread
        log.warning("Engine scopes unreadable for the computers projection", exc_info=True)
        pending = {}
    engines = [{"name": str(row["name"]), "label": str(row.get("label") or "").strip() or str(row["name"]),
                "enabled": row.get("enabled", True) is not False, "trusted": bool(trust_store(row)),
                **pending.get(str(row["name"]), {})}
               for row in engine_connection_rows(settings)]
    return {"this_computer": this_computer_name(), "new_sessions": new_sessions_computer(settings),
            "agents": subagent_computers(settings), "engines": engines, "order": ORDER_SENTENCE}


__all__ = [
    "COMPUTERS_KEY", "LOCAL", "NEW_SESSIONS_KEY", "ORDER_SENTENCE", "PLACEMENT_KEYS", "REMOTE_SESSION_LIMITS",
    "AGENT_REVISIONS", "agent_processing_revisions", "revise_agent_processing",
    "AGENT_FAST", "agent_catalog_view", "agent_fast_choices", "agent_fast_source", "agent_fast_status", "agent_payment_route", "agent_token_facts",
    "assignment_facets", "bind_agent_fast",
    "carry_agent_fast", "carry_legacy_computers", "catalog_facts", "new_sessions_computer", "payment_route",
    "place_continuation", "session_on_engine", "session_processing",
    "normalize_computer", "normalize_subagent_computers", "on_engine", "onto_engine", "place_delegated", "place_helper",
    "place_start", "row_runs_on", "save_route_error", "seat_route", "second_check_refusal",
    "placement_save_error", "processing_recipient", "processing_recipients", "remote_route_error", "resolve_computer",
    "state_view", "stored_first", "stored_places", "subagent_computers", "with_computers", "writer_computers",
]

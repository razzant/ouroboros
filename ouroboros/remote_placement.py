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
from typing import Any, Dict, Mapping, Optional, Tuple

log = logging.getLogger(__name__)

COMPUTERS_KEY = "OUROBOROS_SUBAGENT_COMPUTERS"
NEW_SESSIONS_KEY = "OUROBOROS_NEW_SESSIONS_COMPUTER"
LOCAL = "local"  # this Mac's engine, said explicitly
PLACEMENT_KEYS = (COMPUTERS_KEY, NEW_SESSIONS_KEY)
# What a remote engine refuses of a new session (``remote_engines.RemoteEngineGateway``).
REMOTE_SESSION_LIMITS = ("plan turns and other thread sessions", "workspace='in_place'",
                         "a folder that is not a Git project")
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
    from ouroboros.remote_engines import (ENGINE_CONNECTIONS_KEY, TRUST_KEY, bind_saved_trust,
                                          normalize_engine_connections)
    from ouroboros.remote_server_ui import ENGINE_WEB_ORIGINS_KEY, prune_saved_web_origins

    if ENGINE_CONNECTIONS_KEY in body and (error := normalize_engine_connections(body[ENGINE_CONNECTIONS_KEY])[1]):
        return error, "engine_connections_invalid"
    trust, said = bind_saved_trust(body, stored)  # the owner's consent to the store this Mac proved, never a flag
    if said:
        return said + " Nothing was saved.", "engine_trust_unproven"
    if trust is not None:
        body[TRUST_KEY] = trust
    web_origins, web_error, web_code = prune_saved_web_origins(body, stored)
    if web_error:
        return web_error + " Nothing was saved.", web_code
    if web_origins is not None:
        body[ENGINE_WEB_ORIGINS_KEY] = web_origins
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
        return _place_continuation(ctx, snapshot, token)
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
        "computer": {"type": "string", "description": "Use only for a new job my human wants on another computer ('local' or a trusted engine). Omit to use Agents or Settings; no card is needed then."},
        "computer_confirmation": {"type": "string", "description": "After Run once, repeat the same call with this exact host-returned quiz ID. Never omit the computer to retry a refusal. Neither selector applies to an existing session or retry."},
    }


def _place_continuation(ctx: Any, snapshot: Any, token: str) -> Any:
    route = snapshot.get("route") if isinstance(snapshot, Mapping) else None
    try:
        from ouroboros.delegate_custody import custody_root
        from ouroboros.delegate_custody_current import runs as current_runs
        from ouroboros.execution_domain import is_remote_ref, recorded_ref

        prior = current_runs(custody_root(ctx), "run_id=?", (token,)).get(token)
        ref = recorded_ref(prior) if prior is not None else {}
    except Exception:
        return snapshot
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
    from ouroboros.remote_server_ui import web_bindings_for_rows

    try:
        pending = engine_facts(settings)
    except Exception:  # a projection read: the engines stay listed, their pending scopes unread
        log.warning("Engine scopes unreadable for the computers projection", exc_info=True)
        pending = {}
    rows = engine_connection_rows(settings)
    bindings = web_bindings_for_rows(rows, settings)
    engines = []
    for row in rows:
        name = str(row["name"])
        entry: Dict[str, Any] = {
            "name": name,
            "label": str(row.get("label") or "").strip() or name,
            "enabled": row.get("enabled", True) is not False,
            "trusted": bool(trust_store(row)),
            **pending.get(name, {}),
        }
        if name in bindings:
            entry["ui_origin"], entry["ui_binding"] = bindings[name]
        engines.append(entry)
    return {"this_computer": this_computer_name(), "new_sessions": new_sessions_computer(settings),
            "agents": subagent_computers(settings), "engines": engines, "order": ORDER_SENTENCE}


__all__ = [
    "COMPUTERS_KEY", "LOCAL", "NEW_SESSIONS_KEY", "ORDER_SENTENCE", "PLACEMENT_KEYS", "REMOTE_SESSION_LIMITS",
    "assignment_facets", "carry_legacy_computers", "catalog_facts", "new_sessions_computer",
    "normalize_computer", "normalize_subagent_computers", "on_engine", "onto_engine", "place_delegated", "place_helper",
    "place_start", "row_runs_on", "save_route_error", "seat_route", "second_check_refusal",
    "placement_save_error", "remote_route_error", "resolve_computer",
    "state_view", "stored_first", "stored_places", "subagent_computers", "with_computers", "writer_computers",
]

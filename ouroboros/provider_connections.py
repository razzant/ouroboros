"""Named API connections: the ``OUROBOROS_CONNECTIONS`` rows and how a route reads
the connection it names.

A route string names its connection (``provider_models.parse_model_route``): a
kind's built-in connection reads that kind's flat settings, a named one reads its
row, which carries the same fields (``provider_models.PROVIDER_KINDS``). The only
way to switch a built-in connection off is a secret-free override row
``{"kind": K, "name": "default", "enabled": false}``. Nothing here picks, orders or
rotates connections: an unknown, disabled or mismatched one is refused before
dispatch (``llm_attempt.ConnectionUnavailable``), never served by another key.
The Settings projections and the save-time shape check sit beside that reader.

Revision. Which saved connection an attempt dispatched on is a fact a later turn can compare (a late answer's
letter: ``extension_late_result``): ``connection_dispatch_account``, a random revision the settings writer
recorded for that very document in ``state/connection_revisions.json`` (``record_connection_revisions``); never
derived from a credential or the file, and unknown without such a record.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS, BUILTIN_CONNECTION, CONNECTIONS_KEY, DIRECT_PROVIDER_DEFAULTS, MODEL_SETTING_KEYS,
    OPENAI_RESPONSES_DIRECT_DEFAULTS, COMPATIBLE_LEGACY_PAIR, PROVIDER_CREDENTIAL_GROUPS, PROVIDER_KINDS,
    RouteParts, choice_error, compatible_endpoint, compatible_endpoint_configured, connection_id,
    openai_api_surface, parse_model_route,
)
from ouroboros.compatible_profiles import canonical_row, endpoint_refusal, profile_address, profile_error, profile_of, row_error
from ouroboros.settings_integrity import runtime_setting

log = logging.getLogger(__name__)
Reader = Callable[..., Any]  # read(flat_setting_key, default) -> the raw saved value
_ROW_META = ("kind", "name", "label", "enabled")
# A named row's fields beyond its kind's: OpenRouter's provider routing, a compatible key's explicit profile
# (``compatible_profiles``; an older Settings can refuse a profile it does not know).
_ROW_EXTRAS = {"openrouter": {"provider_routing"}, "openai-compatible": {"profile"}}
_SURFACE_KEY = PROVIDER_KINDS["openai"].flat_key("api_surface")
# The built-in compatible address: the dedicated key and the legacy one it falls back to (``compatible_endpoint``).
_COMPATIBLE_ADDRESS = PROVIDER_KINDS["openai-compatible"].flat_key("base_url")
_COMPATIBLE_ADDRESS_KEYS = (_COMPATIBLE_ADDRESS, COMPATIBLE_LEGACY_PAIR[_COMPATIBLE_ADDRESS])


def connection_rows(raw: Any) -> tuple[dict, ...]:
    """The saved rows (a JSON string, e.g. an operator's variable, is parsed); non-objects drop."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            return ()
    return tuple(dict(row) for row in raw if isinstance(row, dict)) if isinstance(raw, (list, tuple)) else ()


def settings_view(settings: Mapping[str, Any] | None = None) -> tuple[Reader, tuple[dict, ...]]:
    """``(read, rows)`` of an explicit settings mapping, else of this process's runtime view."""
    if settings is None:
        return runtime_setting, connection_rows(runtime_setting(CONNECTIONS_KEY, None))
    return settings.get, connection_rows(settings.get(CONNECTIONS_KEY))


def _text(value: Any) -> str:
    return str(value or "").strip()


def _enabled(row: Mapping[str, Any]) -> bool:
    return str(row.get("enabled", True)).strip().lower() not in {"false", "0", "no", "off"}


def find_row(rows: Iterable[Mapping[str, Any]], kind: str, name: str) -> dict | None:
    """The first saved row of ``kind`` named ``name`` (``default`` = the built-in override row)."""
    return next((dict(row) for row in rows if _text(row.get("kind")) == kind and _text(row.get("name")) == name), None)


def _ready(kind: str, get: Callable[..., Any]) -> bool:
    return any(all(_text(get(field)) for field in group) for group in PROVIDER_KINDS[kind].ready)


def _keyed(kind: str) -> bool:
    """Whether ``kind`` is made ready by a secret (each ready group holds one), not by an endpoint."""
    secrets = {field for field, _flat, secret in PROVIDER_KINDS[kind].fields if secret}
    return all(secrets & set(group) for group in PROVIDER_KINDS[kind].ready)


def unavailable(route: RouteParts, reason: str) -> Exception:
    from ouroboros.llm_attempt import ConnectionUnavailable

    return ConnectionUnavailable(connection_id(route.kind, route.connection), reason)


def connection_values(route: RouteParts, read: Reader, rows: Iterable[Mapping[str, Any]]) -> Callable[..., Any]:
    """Raw field reader ``get(row_field, default="")`` for the connection ``route`` names.

    The built-in connection reads its kind's flat settings through ``read``; a named
    one reads its row, which must exist for that kind, be enabled and carry its
    credential or endpoint. Anything else raises ``ConnectionUnavailable`` with the
    reason ``missing``, ``disabled``, ``kind_mismatch`` or ``invalid``; a row there and
    on but without its key, ``credential_refusal.CredentialMissing`` (no wait)."""
    rows = tuple(rows)
    spec = PROVIDER_KINDS.get(route.kind)
    if spec is None or not route.valid:
        raise unavailable(route, "invalid")
    if not route.connection:
        if not _enabled(find_row(rows, route.kind, BUILTIN_CONNECTION) or {}):
            raise unavailable(route, "disabled")
        return lambda field, default="": read(spec.flat_key(field), default) if spec.flat_key(field) else default
    row = find_row(rows, route.kind, route.connection)
    if row is None:
        named_elsewhere = any(_text(other.get("name")) == route.connection for other in rows)
        raise unavailable(route, "kind_mismatch" if named_elsewhere else "missing")
    if not _enabled(row):
        raise unavailable(route, "disabled")
    require_connection_credential(route, read, rows)
    if profile_of(row):  # it sends to the one endpoint its key is bound to, in that spelling
        row = canonical_row(row)
    return lambda field, default="": row.get(field, default)


def _profile_refusal(route: RouteParts, rows: tuple[dict, ...]) -> str:
    """Why a named profiled key (``compatible_profiles``) cannot send, or '': ``invalid`` for a profile this body does
    not know, ``credential`` without its key (no profile's endpoint has a no-auth setting), ``not_a_<profile>_endpoint``
    at an address that is not its own (a document Settings did not write); each refuses before any request."""
    row = find_row(rows, route.kind, route.connection) if route.connection else None
    if not row or route.kind != "openai-compatible":
        return ""
    if profile_error(row.get("profile", "")):
        return "invalid"
    if profile := profile_of(row):
        return ("credential" if not _text(row.get("api_key")) else "" if profile_address(profile, row.get("base_url"))
                else endpoint_refusal(profile))
    return ""


def _has_credential(route: RouteParts, read: Reader, rows: tuple[dict, ...], *, launch: bool = True) -> bool:
    """Whether the connection carries its credential/endpoint, enabled or not. The built-in GigaChat also has the launch
    token its client would send with (``credential_refusal``: the one rule both ask), which is no setting:
    ``launch=False`` asks what ``read`` alone holds."""
    if _profile_refusal(route, rows):
        return False
    if route.connection:
        row = find_row(rows, route.kind, route.connection)
        return row is not None and _ready(route.kind, row.get)
    if route.kind == "openai-compatible":  # the built-in pair keeps the legacy OPENAI_* derivation
        return compatible_endpoint_configured(lambda key: _text(read(key, "")))
    spec = PROVIDER_KINDS[route.kind]
    if _ready(route.kind, lambda field: read(spec.flat_key(field), "")):
        return True
    from ouroboros.credential_refusal import gigachat_auth_ready

    return launch and route.kind == "gigachat" and gigachat_auth_ready({})


def require_connection_credential(route: RouteParts, read: Reader, rows: tuple[dict, ...]) -> None:
    """Raise the connection's typed refusal for an absent credential or endpoint."""
    if _has_credential(route, read, rows):
        return
    refusal = _profile_refusal(route, rows)
    if _keyed(route.kind) or refusal == "credential":
        from ouroboros.credential_refusal import CredentialMissing

        raise CredentialMissing(route.kind, route.connection, route.model)
    raise unavailable(route, refusal or "missing")


def connection_configured(route: RouteParts, read: Reader, rows: Iterable[Mapping[str, Any]], *,
                          launch: bool = True) -> bool:
    """Whether the connection ``route`` names can serve now: enabled, with its credential/endpoint (``launch``:
    ``_has_credential``)."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    rows = tuple(rows)
    try:
        connection_values(route, read, rows)
    except ConnectionUnavailable:
        return False
    return _has_credential(route, read, rows, launch=launch)


def connection_routes(rows: Iterable[Mapping[str, Any]]) -> list[RouteParts]:
    """Every connection in owner order: per kind its built-in one, then its named rows as saved."""
    rows = tuple(rows)
    routes: list[RouteParts] = []
    for kind in PROVIDER_KINDS:
        routes.append(RouteParts(kind, "", ""))
        for row in rows:
            name = _text(row.get("name"))
            parsed = parse_model_route(f"{kind}@{name}::")
            if (_text(row.get("kind")) == kind and parsed.valid and parsed.connection
                    and all(route.connection != name or route.kind != kind for route in routes)):
                routes.append(RouteParts(kind, name, ""))
    return routes


def configured_connections(settings: Mapping[str, Any] | None = None) -> list[tuple[str, str]]:
    """``(kind, name)`` of every connection that can serve now, in owner order (``name`` '' = built-in). GigaChat's
    launch token is access, not a choice: it stands here where nothing else serves, no key, built-in or named, saved or
    in that same environment, and no Main on this computer; beside one it takes no role by itself (a model that names
    GigaChat still runs on it)."""
    from ouroboros.settings_integrity import read_environ

    def serving(read: Reader, rows: tuple[dict, ...], launch: bool) -> list[tuple[str, str]]:
        return [(route.kind, route.connection) for route in connection_routes(rows)
                if connection_configured(route, read, rows, launch=launch)]

    (read, rows), environ = settings_view(settings), read_environ()

    def merged(key: str, default: Any = "") -> Any:  # the environment's, which a document's reader merges in later
        return environ.get(key, default) if (value := read(key, None)) in (None, "") else value

    beside = (_text(merged("USE_LOCAL_MAIN")).lower() in {"1", "true", "yes", "on"}
              or serving(merged, (*rows, *connection_rows(environ.get(CONNECTIONS_KEY))), False))
    return serving(read, rows, not beside)


def model_connection_profile(model: str, settings: Mapping[str, Any] | None = None,
                             use_local: bool | None = None) -> str:
    """The explicit profile of the named row ``model`` routes to, ready or not ('' without one); never its model ID.
    ``use_local`` is the caller's lane, read as ``parse_model_route`` reads it (None: the legacy label decides)."""
    route = parse_model_route(model, use_local=use_local)
    if not (route.valid and route.connection):
        return ""
    _read, rows = settings_view(settings)
    return profile_of(find_row(rows, route.kind, route.connection))


def connection_display(kind: str, name: str, rows: Iterable[Mapping[str, Any]]) -> str:
    """The picker label of a connection: ``OpenRouter``, ``OpenRouter · Claude credits``."""
    spec = PROVIDER_KINDS[kind]
    if not name:
        return spec.label
    return f"{spec.label} · {_text((find_row(rows, kind, name) or {}).get('label')) or name}"


def connections_meta(settings: Mapping[str, Any], document: Mapping[str, Any],
                     launched: Iterable[str] = ()) -> list[dict]:
    """``GET /api/settings`` ``_meta.connections``: every connection as the picker shows it.

    ``source`` says where its credential is read from now: the saved document, the environment (a key the
    document leaves unset, GigaChat's launch token), or nowhere yet. A compatible
    endpoint that refused prompt-cache hints and was learned without them carries
    ``cache_hints: {refused, learned_at}`` for the connection's repair namespace
    (``request_wire_contract.endpoint_cache_hint_refusal``);
    a private one carries ``unidentified``: its ``/v1`` admission at the endpoint it has (``consent``, ``prior``
    or none), the Ollama read at its address and what its own last check identified there
    (``llm_ollama_guard.connection_facts``). A named row whose id is in ``launched`` (``launch_connection_ids``)
    carries ``launch_backed: true``, whether or not the document now saves a row for it."""
    read, rows = settings_view(settings)
    launched = set(launched)
    saved = document if isinstance(document, Mapping) else {}
    saved_read, saved_rows = saved.get, connection_rows(saved.get(CONNECTIONS_KEY))
    out = []
    for route in connection_routes(rows):
        name = route.connection
        row = find_row(rows, route.kind, name or BUILTIN_CONNECTION) or {}
        configured = _has_credential(route, read, rows)
        in_document = (find_row(saved_rows, route.kind, name) is not None if name
                       else _has_credential(route, saved_read, saved_rows, launch=False))
        label = _text(row.get("label")) if name else ""
        out.append({
            "kind": route.kind, "name": name, "label": label, "builtin": not name, "enabled": _enabled(row),
            "configured": configured,
            "source": "none" if not configured else "settings" if in_document else "environment",
            "id": connection_id(route.kind, name), "display": connection_display(route.kind, name, rows),
            **(_compatible_facts(route, read, row) if route.kind == "openai-compatible" and configured else {}),
            **({"launch_backed": True} if name and connection_id(route.kind, name) in launched else {}),
        })
    return out


def launch_connection_ids(environ: Mapping[str, Any] | None = None) -> set[str]:
    """The ids of the named rows the operator's own launch ``OUROBOROS_CONNECTIONS`` supplies (``environ``, by default
    ``settings_integrity.skill_environ``: never a value this process tree projected). Settings offers Turn off for
    these rows, even when a saved choice also names one. Ids only, no values."""
    from ouroboros.settings_integrity import skill_environ

    source = skill_environ() if environ is None else environ
    return {connection_id(kind, name) for row in connection_rows(source.get(CONNECTIONS_KEY))
            if (kind := _text(row.get("kind"))) in PROVIDER_KINDS
            and (name := _text(row.get("name"))) and name != BUILTIN_CONNECTION}


def direct_provider_defaults(provider: str, settings: Mapping[str, Any] | None = None, connection: str | None = "") -> dict:
    """The factory profile a direct provider's connection proposes (slots, catalog, deep review, Provider Test):
    an OpenAI connection explicitly on Responses proposes the Responses profile; every other one, a never-chosen
    or unreadable OpenAI surface included, keeps its kind's table."""
    if provider == "openai" and connection is not None:
        from ouroboros.llm_attempt import ConnectionUnavailable

        read, rows = settings_view(settings)
        try:
            surface = openai_api_surface(connection_values(RouteParts("openai", connection, ""), read, rows)("api_surface"))
        except (ConnectionUnavailable, ValueError):
            surface = ""
        if surface == "responses":
            return OPENAI_RESPONSES_DIRECT_DEFAULTS
    return DIRECT_PROVIDER_DEFAULTS.get(provider, {})


def seed_new_api_surfaces(after: dict, before: Mapping[str, Any]) -> list[str]:
    """Save a genuinely new OpenAI connection on Responses (the owner's choice of 16.11.2026); return what was seeded.

    New means it could not serve before this write and can after it, with no API chosen: the built-in key absent
    from the settings and environment the write started from (and not the legacy compatible pair's key), or a
    named row the write adds. A connection that already existed keeps what it reads: a never-chosen API stays
    Chat Completions, whatever the edit."""
    from ouroboros.provider_models import legacy_openai_base

    seeded: list[str] = []
    read_before, rows_before = settings_view(before)
    read_after, rows_after = settings_view(after)
    builtin = RouteParts("openai", "", "")
    if (not _text(after.get(_SURFACE_KEY)) and not legacy_openai_base(after)
            and _has_credential(builtin, read_after, rows_after) and not _has_credential(builtin, read_before, rows_before)):
        after[_SURFACE_KEY] = "responses"
        seeded.append(_SURFACE_KEY)
    rows = after.get(CONNECTIONS_KEY)
    for row in rows if isinstance(rows, list) else ():
        name = _text(row.get("name")) if isinstance(row, dict) else ""
        if (name and name != BUILTIN_CONNECTION and _text(row.get("kind")) == "openai"
                and not _text(row.get("api_surface")) and find_row(rows_before, "openai", name) is None):
            row["api_surface"] = "responses"
            seeded.append(connection_id("openai", name))
    return seeded


def _compatible_address(route: RouteParts, read: Reader, row: Mapping[str, Any]) -> str:
    """Where a compatible connection sends: a named row's own address, the built-in pair's (the legacy one too)."""
    return _text(row.get("base_url")) if route.connection else compatible_endpoint(lambda key: _text(read(key, "")))[1]


def compatible_addresses(settings: Mapping[str, Any] | None = None) -> list[tuple[str, str]]:
    """``(connection id, base URL)`` of every compatible connection that can serve now, in owner order."""
    read, rows = settings_view(settings)
    return [(connection_id(route.kind, route.connection),
             _compatible_address(route, read, find_row(rows, route.kind, route.connection) or {}))
            for route in connection_routes(rows)
            if route.kind == "openai-compatible" and connection_configured(route, read, rows)]


def served_compatible_addresses(document: Mapping[str, Any] | None) -> list[tuple[str, str]]:
    """``compatible_addresses`` of what the loader reads once ``document`` is the saved one (``None``: no file):
    that document under the launch environment, without the values this process tree mirrored there from an
    earlier document (``settings_integrity.skill_environ``). Those stand in until the next projection, and
    would show a connection the document has just dropped as still served."""
    from ouroboros import config
    from ouroboros.settings_integrity import settings_read_environ, skill_environ

    with settings_read_environ(skill_environ()):
        return compatible_addresses(config.settings_of_document(document, present=document is not None))


def canonical_builtin_consent(settings: dict, written: Mapping[str, Any]) -> None:
    """The built-in compatible key's consent as a write saves it, in place (``llm_ollama_guard.consent_token``):
    the id of the endpoint it names, never that URL. Only what ``written`` names: a value the document
    or the launch holds stays as its author wrote it. A row's is made so by ``normalize_connections``.

    A blank consent a write saves is a withdrawal, and a blank saved value can never outweigh a non-empty
    launch environment (``config.settings_of_document``): where the launch itself holds a consent — not this
    tree's own projection of a saved one — the write stores the explicit revocation word instead
    (``CONSENT_REVOKED``), which every reader reads as no consent, so a launch-environment consent has an
    honest status and a way back. A write that leaves no address in force takes the stored consent with it,
    so a removed connection never leaves one dangling; rotating the key under a standing address keeps it —
    consent belongs to the endpoint, not the credential."""
    from ouroboros.llm_ollama_guard import CONSENT_FIELD, CONSENT_REVOKED, consent_token
    from ouroboros.settings_integrity import projected_proposals, read_environ

    key = PROVIDER_KINDS["openai-compatible"].flat_key(CONSENT_FIELD)

    def blanked() -> None:
        environ = read_environ()
        launch = environ.get(key)
        settings[key] = CONSENT_REVOKED if _text(launch) and launch != projected_proposals(environ).get(key) else ""

    if key in written:
        text = _text(settings.get(key))
        if text == CONSENT_REVOKED:
            return  # an explicit revocation travels unchanged
        address_touched = any(name in written for name in _COMPATIBLE_ADDRESS_KEYS)
        if text and not (address_touched and not compatible_endpoint(lambda name: _text(settings.get(name)))[1]):
            settings[key] = consent_token(text)
        else:
            blanked()  # withdrawn, or granted beside an address this same write empties: nothing stands to cover
        return
    # A write that empties the address in force (either pair) takes the stored consent with it, so a removed
    # connection never leaves one dangling; rotating the key under a standing address keeps it — consent
    # belongs to the endpoint, not the credential.
    if (any(name in written for name in _COMPATIBLE_ADDRESS_KEYS)
            and not compatible_endpoint(lambda name: _text(settings.get(name)))[1]):
        blanked()


def _compatible_facts(route: RouteParts, read: Reader, row: Mapping[str, Any]) -> dict:
    from ouroboros.llm_ollama_guard import CONSENT_FIELD, connection_facts
    from ouroboros.request_wire_contract import endpoint_cache_hint_refusal

    get = row.get if route.connection else lambda field: read(PROVIDER_KINDS[route.kind].flat_key(field), "")
    base_url = _compatible_address(route, read, row)
    learned = endpoint_cache_hint_refusal(route.kind, base_url, profile=profile_of(row))
    return {**({"cache_hints": {"refused": True, "learned_at": learned}} if learned else {}),
            **connection_facts(connection_id(route.kind, route.connection), base_url, get(CONSENT_FIELD))}


def _subagent_routes(raw: Any) -> list[tuple[str, str]]:
    """``(row id, target)`` of each API row of a saved ``OUROBOROS_SUBAGENTS`` catalog, read leniently."""
    try:
        payload = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
    except ValueError:
        return []
    items = payload.get("items") if isinstance(payload, dict) else None
    return [(_text(item.get("subagent_id")), _text((item.get("route") or {}).get("target_id")))
            for item in items or () if isinstance(item, dict) and isinstance(item.get("route"), dict)
            and item["route"].get("kind") in {"api_model", "api_chat"}]


def _named_routes(settings: Mapping[str, Any]) -> list[tuple[str, str, str]]:
    """``(setting, entry, model route)`` of every route the settings name: each role, fallback and API agent row."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS

    named = []
    for key in dict.fromkeys((*MODEL_ROLE_SETTINGS.values(), *MODEL_SETTING_KEYS)):
        models = [model.strip() for model in str(settings.get(key) or "").split(",") if model.strip()]
        # A chain entry is named by its 1-based position, so the receipt can say "Fallback 2".
        named += [(key, str(index + 1) if len(models) > 1 or "FALLBACK" in key else "", model)
                  for index, model in enumerate(models)]
    return named + [(SUBAGENTS_SETTING, row_id, target) for row_id, target in _subagent_routes(settings.get(SUBAGENTS_SETTING))]


def model_routes(settings: Mapping[str, Any]) -> list[str]:
    """Every model route the settings name, once, in their order."""
    return list(dict.fromkeys(model for _setting, _entry, model in _named_routes(settings)))


def connection_references(settings: Mapping[str, Any]) -> list[dict]:
    """Settings choices that still name an unavailable API key, including Main chat's own choice.

    Roles with a Local box use that lane; boxless choices (including Second check) read the suffix.
    This is the save receipt's projection; ``model_routes`` keeps its independent inventory.
    """
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, model_role_local_key
    from ouroboros.route_choice import box_checked

    read, rows = settings_view(settings)
    boxes = {key: box for role, key in MODEL_ROLE_SETTINGS.items() if (box := model_role_local_key(role))}
    boxes["OUROBOROS_MODEL_FALLBACK"] = model_role_local_key("fallback")
    named = _named_routes(settings)
    if main_chat := _text(settings.get(MAIN_CHAT_MODEL_KEY)):
        named.append((MAIN_CHAT_MODEL_KEY, "", main_chat))
    out = []
    for setting, entry, model in named:
        local = box_checked(settings.get(box)) if (box := boxes.get(setting)) else None
        route = parse_model_route(model, use_local=local)
        if route.kind not in PROVIDER_KINDS:
            continue
        try:
            connection_values(route, read, rows)
        except ConnectionUnavailable as exc:
            out.append({"setting": setting, **({"entry": entry} if entry else {}), "route": model,
                        "connection": exc.connection, "reason": exc.reason})
    return out


def routing_rule_error(what: str, value: Any) -> str:
    """Why this value of ``what`` is not saved as an OpenRouter provider rule: it would be none, and nobody would say so."""
    from ouroboros.llm_route_options import ROUTING_RULE_SHAPE, routing_rule

    return f"{what} {ROUTING_RULE_SHAPE}" if routing_rule(value) is None else ""


def normalize_connections(raw: Any) -> tuple[list[dict], str]:
    """``(rows, error)`` for a saved ``OUROBOROS_CONNECTIONS``: the shape every reader
    relies on, or the first problem as one owner-facing sentence (nothing saved)."""
    from ouroboros.llm_ollama_guard import CONSENT_FIELD, consent_token

    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else []
        except ValueError:
            return [], f"{CONNECTIONS_KEY} must be a JSON list of connection rows."
    if not isinstance(raw, list):
        return [], f"{CONNECTIONS_KEY} must be a list of connection rows."
    rows, seen = [], set()
    for index, row in enumerate(raw):
        where = f"{CONNECTIONS_KEY}[{index}]"
        if not isinstance(row, dict):
            return [], f"{where} must be an object."
        kind, name = _text(row.get("kind")), _text(row.get("name"))
        spec = PROVIDER_KINDS.get(kind)
        if spec is None:
            return [], f"{where}: unknown kind {kind!r}; use one of {', '.join(PROVIDER_KINDS)}."
        if not (name == BUILTIN_CONNECTION or parse_model_route(f"{kind}@{name}::").valid):
            return [], f"{where}: name must be 1-32 lowercase letters, digits, '-' or '_', starting with a letter or digit."
        if (kind, name) in seen:
            return [], f"{where}: {connection_id(kind, name)} is defined twice."
        seen.add((kind, name))
        if not isinstance(row.get("enabled", True), bool):
            return [], f"{where}: enabled must be true or false."
        fields = {field for field, _flat, _secret in spec.fields}
        allowed = {"kind", "name", "enabled"} if name == BUILTIN_CONNECTION else (
            set(_ROW_META) | fields | _ROW_EXTRAS.get(kind, set()))
        unknown = sorted(set(row) - allowed)
        if unknown:
            return [], (f"{where}: the built-in {spec.label} connection's row carries only kind, name and enabled; "
                        f"its credential stays in its own setting (got {', '.join(unknown)})."
                        if name == BUILTIN_CONNECTION else f"{where}: unknown field(s) {', '.join(unknown)}.")
        for field in fields | {"label"}:
            if field in row and not isinstance(row[field], (str, bool) if field == "verify_ssl_certs" else str):
                return [], f"{where}: {field} must be text."
            if error := choice_error(kind, field, row.get(field)):
                return [], f"{where}: {field} {error}."
        if error := routing_rule_error(f"{where}: provider_routing", row.get("provider_routing")):
            return [], error
        if "profile" in row and (error := row_error({**row, "kind": kind})):
            return [], f"{where}: {error}."
        # A consent is saved as the id of the endpoint it names, never that URL.
        consent = {CONSENT_FIELD: consent_token(row[CONSENT_FIELD])} if _text(row.get(CONSENT_FIELD)) else {}
        rows.append(canonical_row({**row, **consent, "kind": kind, "name": name}))
    return rows, ""


# --- the saved connection an attempt dispatched on -----------------------------------------------------------------
# A provider name proves no connection and a credential may not become an identity (no digest of one is kept). The
# fact is the settings writer's own record: under its lock, once its bytes landed, it names that document and gives
# each connection the document saves a random revision. A connection keeps its revision through a write that leaves
# its saved fields as they were in the document the record named, so a restart or another process reads the same one;
# any change gives a new one. A document the record does not name (an edit outside this writer, a writer that keeps no
# record, one saved before the first recorded save) names no connection: unknown stays unknown. An endpoint Ouroboros
# supplies (a kind's official address, a shipped default) is no saved field.

_REVISION = re.compile(r"[0-9a-f]{32}")
_REVISION_RECORD_VERSION = 1
_RECORD: tuple = ()  # (the record file's identity, its parsed record)


def settings_snapshot() -> tuple | None:
    """The saved settings document's file identity (path, inode, modification time, size): what tells the document a
    record names from any later one, never a revision itself. A replacement or an edit in place moves it, a restart or
    another process reads it unchanged; None without a document. No device number: a volume's may differ across boots
    and containers while the file stays the same."""
    from ouroboros import config
    from ouroboros.settings_integrity import settings_file_stamp

    return settings_file_stamp(config.SETTINGS_PATH)


def _revisions_path() -> Path:
    from ouroboros import config

    return config.DATA_DIR / "state" / "connection_revisions.json"


def _revision_record() -> dict:
    """The writer's record, reread only when its file changed; {} when absent or of another shape."""
    global _RECORD
    path = _revisions_path()
    try:
        found = path.stat()
    except OSError:
        return {}
    identity = (str(path), found.st_ino, found.st_mtime_ns, found.st_size)
    held = _RECORD
    if held and held[0] == identity:
        return held[1]
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not (isinstance(record, dict) and record.get("version") == _REVISION_RECORD_VERSION
            and isinstance(record.get("document"), list) and isinstance(record.get("revisions"), dict)):
        record = {}
    _RECORD = (identity, record)
    return record


def _saved_fields(document: Mapping[str, Any], route: RouteParts) -> Any:
    """What ``document`` itself saves for one connection, compared in memory and never kept: a named connection's row,
    a built-in one's non-blank flat settings with its override row; None when it saves none of its own.
    A display label is not part of the transport or its payer."""
    rows = connection_rows(document.get(CONNECTIONS_KEY))
    row = find_row(rows, route.kind, route.connection or BUILTIN_CONNECTION)
    fields = {key: value for key, value in row.items() if key != "label"} if row else None
    if route.connection:
        return fields
    saved = {key: document[key] for key in PROVIDER_CREDENTIAL_GROUPS[route.kind]
             if document.get(key) not in (None, "")}
    if route.kind == "openai-compatible" and _text(saved.get(_COMPATIBLE_ADDRESS)):
        # The dedicated address never borrows the legacy pair. The editor still guards both.
        for key in COMPATIBLE_LEGACY_PAIR.values():
            saved.pop(key, None)
    return (saved, fields) if saved else None


def saved_credential_fields(document: Mapping) -> frozenset[str]:
    """Flat field names and whole row identities supplied by the file, before any launch fallback."""
    from ouroboros import config
    from ouroboros.secret_masking import strip_masked_secrets
    from ouroboros.settings_launch_inputs import launch_row_id

    fields = config.coerce_settings_raw({k: document[k] for k in ALL_PROVIDER_CREDENTIAL_KEYS & document.keys()})
    strip_masked_secrets(fields, known_setting_keys=config.SETTINGS_DEFAULTS)
    saved = {key for key, value in fields.items() if value not in (None, "")}
    # Pair selection strips this address; spaces alone must not hide the launch-backed legacy pair.
    if not _text(fields.get(_COMPATIBLE_ADDRESS)):
        saved.discard(_COMPATIBLE_ADDRESS)
    saved.update(launch_row_id(CONNECTIONS_KEY, row) for row in connection_rows(document.get(CONNECTIONS_KEY)))
    return frozenset(saved)


def launch_connection_inputs(route: RouteParts, environ: Mapping | None = None) -> set[str]:
    """All potential operator inputs, even when the particular document supersedes them."""
    from ouroboros.settings_integrity import skill_environ

    if environ is None:
        environ = skill_environ()
    keys = () if route.connection else PROVIDER_CREDENTIAL_GROUPS.get(route.kind, ())
    inputs = {key for key in keys if _text(environ.get(key))}
    if find_row(connection_rows(environ.get(CONNECTIONS_KEY)), route.kind, route.connection or BUILTIN_CONNECTION):
        inputs.add(CONNECTIONS_KEY)
    return inputs


def connection_dispatch_account(route: RouteParts, snapshot: tuple) -> str:
    """``api:<connection>#<revision>``: the saved connection a live resolve of ``route`` read, when every read fell
    between two equal ``settings_snapshot`` readings (the caller's check) and the settings writer's record names that
    very document with a revision for this connection. '' otherwise: no record, a record of another document, a
    malformed one or one without this connection, no saved document read (none, or unreadable), or an operator's
    variable that could stand in for one of the connection's settings. Nothing then proves which credential the call
    read, and its letter stays readable by its id."""
    from ouroboros.route_choice import route_settings_view
    view = route_settings_view()
    if not (view and view[0]) or launch_connection_inputs(route):
        return ""
    name = connection_id(route.kind, route.connection)
    record = _revision_record()
    revision = record["revisions"].get(name) if record.get("document") == list(snapshot) else None
    return f"api:{name}#{revision}" if isinstance(revision, str) and _REVISION.fullmatch(revision) else ""


def api_connection_for_model(model: str, use_local: bool) -> str:
    """The model's API connection picker id, or empty for a local or subscription model."""
    route = parse_model_route(model, use_local=use_local)
    return connection_id(route.kind, route.connection) if route.valid and route.kind in PROVIDER_KINDS else ""


def live_connection_account(model: str) -> str:
    """A saved API connection's non-secret revision, or empty when its identity is unproven."""
    snapshot = settings_snapshot()
    if snapshot is None:
        return ""
    account = connection_dispatch_account(parse_model_route(model, use_local=False), snapshot)
    return account if settings_snapshot() == snapshot else ""


def processing_revision(revision: str, *, target: Mapping | None = None) -> str:
    """Scope a raw API witness to the OpenAI SDK account, preserving its wire shape.

    At dispatch use the pair frozen on the target, even after the environment moved.
    Include the empty pair too. A legacy raw revision never recorded an SDK account.
    Health, history and the settings writer retain the original connection revision.
    """
    if not re.match(r"^(?:api:|proc:[^:]+:)openai(?:@|#|:)", revision):
        return revision
    from hashlib import sha256
    from ouroboros.net_transport import openai_sdk_account

    if revision.startswith("api:"):
        name, _, nonce = revision.partition("#")
        prefix, suffix = name + "#", ""
    else:
        prefix, nonce, rest = revision.split(":", 2)
        prefix, suffix = prefix + ":", ":" + rest
    data = json.dumps([nonce, openai_sdk_account(target)], sort_keys=True).encode()
    return prefix + sha256(data).hexdigest()[:len(nonce)] + suffix


def live_processing_revision(model: str) -> str:
    """Fast alone accepts a generation witness when no dispatch account is recorded."""
    from ouroboros.route_health import live_connection_revision_key

    return processing_revision(live_connection_revision_key(model))


def temporary_fast_revision(model: str, stamp: tuple | None, proof: list | None = None) -> str:
    """Bind a launch choice to the document actually used to prepare this send.

    A saved key can shadow a launch key. The transport still uses a temporary
    witness then, so check the same SDK pair against the durable proof first.
    """
    from ouroboros.route_health import connection_revision_key

    doc = "document:" + ":".join(map(str, stamp[1:])) if stamp else ""
    revision = connection_revision_key(model, connection_document=doc)
    if proof and proof[-1].startswith("proc:"):
        # Keep the account and boot already verified by fast_payer.
        return proof[-1].removesuffix(":env") + ":" + (doc or "env")
    if proof and proof[0] == "openai":
        from ouroboros.net_transport import openai_sdk_account

        target = {"sdk_account": openai_sdk_account()}
        name = api_connection_for_model(model, False)
        saved = (recorded_revisions(stamp) or {}).get(name)
        if not saved or proof[-1] != processing_revision(f"api:{name}#{saved}", target=target):
            return ""
        return processing_revision(revision, target=target)
    return processing_revision(revision)


def fast_revision_on_target(target: Mapping) -> str:
    """A request-local override has no settings witness. Never parse a billing label as a route."""
    from ouroboros.route_health import connection_revision_key

    actual = target.get("dispatch_account")
    if not actual and not target.get("_explicit_settings"):
        model = (target.get("capability_route") or {}).get("model")
        actual = model and connection_revision_key(model, connection_document=target.get("connection_document", ""))
    return processing_revision(actual, target=target) if isinstance(actual, str) else ""


def processing_account(target: Mapping) -> str:
    """Who pays for an acceleration on this resolved target, in the form ``model_slots.processing_on_target`` compares:
    a remote engine's digest its gateway checks, or the saved connection scoped to the frozen OpenAI organization and
    project. '' without proof; an engine on this computer is named by its profile (``dispatch_account``) alone."""
    if target.get("provider") == "claudexor":
        digest = target.get("_processing_recipient")
        return f"remote:{digest}" if digest else ""
    return processing_revision(str(target.get("dispatch_account") or ""), target=target)


def return_payer(route: Mapping) -> str | None:
    """Who must pay for the acceleration a letter's captured route asks for (``extension_late_result``).

    None: nothing is accelerated, or the recorded account already names the payer (a local model, a profile of this
    computer's engine). '': an older letter kept no witness and its account may cover several payers (OpenAI projects,
    engines behind one name). Any other older letter's connection revision is its payer."""
    from ouroboros.model_slots import ACCELERATED_TIERS
    from ouroboros.provider_models import claudexor_engine

    provider = route.get("provider")
    if (route.get("processing_preference") not in ACCELERATED_TIERS or route.get("use_local")
            or (provider == "claudexor" and not claudexor_engine(str(route.get("model") or ""), use_local=False))):
        return None
    return route.get("processing_account") or (
        "" if provider in ("claudexor", "openai") else str(route.get("dispatch_account") or ""))


def returned_tier(route: Mapping, tier: str | None, context: Any) -> str | None:
    """The tier a returning letter's physical send must carry: its own, or the Default where that acceleration's payer
    is unproven or is not the one this send resolved (``PhysicalAttemptContext.processing_account``)."""
    payer = return_payer(route)
    return tier if payer is None or (payer and getattr(context, "processing_account", "") == payer) else ""


def connection_account_matches(account: Any, model: str, use_local: bool) -> bool:
    name = api_connection_for_model(model, use_local)
    prefix = f"api:{name}#"
    return bool(name and isinstance(account, str) and account.startswith(prefix) and _REVISION.fullmatch(account[len(prefix):]))


def refused_dispatch_account(error: Any, model: str, use_local: bool = False) -> str:
    """Read the refused attempt's saved connection revision, independent of its fit. A key repaired while trying
    other routes wakes its wait at once. Without proof for ``model``'s connection, watch from wait entry instead."""
    capture = getattr(error, "physical_attempt_capture", None)
    account = getattr(capture, "connection_revision", "")
    return account if connection_account_matches(account, model, use_local) else ""


def plan_connection_revisions(read: tuple | None, before: Mapping[str, Any], proposed: Mapping[str, Any]) -> dict:
    """The locked writer plans revisions before publishing, so consent can name the same random identity the
    dispatch reader will see. Only unchanged fields of a witnessed document keep an earlier revision."""
    from ouroboros import config

    prior = _revision_record() if read is not None else {}
    earlier = prior["revisions"] if read is not None and prior.get("document") == list(read) else {}
    old, new = config.coerce_settings_raw(before), config.coerce_settings_raw(proposed)
    revisions = {}
    for route in connection_routes(connection_rows(new.get(CONNECTIONS_KEY))):
        fields = _saved_fields(new, route)
        if fields is None:
            continue
        name = connection_id(route.kind, route.connection)
        kept = earlier.get(name) if _saved_fields(old, route) == fields else None
        revisions[name] = kept if isinstance(kept, str) and _REVISION.fullmatch(kept) else uuid.uuid4().hex
    return {"before": earlier, "after": revisions}


def recorded_revisions(snapshot: tuple | None) -> dict | None:
    """Saved API payers paired with exactly the document we read; never borrow a newer file's proof."""
    record = _revision_record() if snapshot else {}
    return record["revisions"] if snapshot and record.get("document") == list(snapshot) else None


def recorded_role_fast(snapshot: tuple | None) -> dict[str, list[str]]:
    """Fast choices witnessed on this document. A writer predating them cannot confer one by echoing the tier."""
    record = _revision_record() if snapshot else {}
    rows = record.get("role_fast")
    if not isinstance(rows, dict) or record.get("document") != list(snapshot or ()):
        return {}
    return {role: payer for role, payer in rows.items()
            if isinstance(payer, list) and payer and all(isinstance(part, str) for part in payer)}


def fast_payer(place: tuple, *, revisions: dict | None = None, snapshot: tuple | None = None,
               settings: Mapping | None = None, document: Mapping | None = None,
               environ: Mapping | None = None) -> list[str]:
    """One role's payer on the writer's proposed or the reader's witnessed document. A launch input binds
    only this server generation. Keep any saved revision too, so a credential edit ends that choice."""
    from ouroboros.provider_models import payment_source

    source = list(payment_source(*place))
    if source and source[0] == "claudexor" and source[1]:
        from ouroboros.remote_placement import processing_recipient

        recipient = processing_recipient(source[1], settings)
        return [*source, recipient] if recipient else []
    name = api_connection_for_model(*place)
    if not name or not source:
        return source
    if revisions is None:
        revisions = recorded_revisions(snapshot)
        if revisions is None:
            return []
    sdk = None
    if source[0] == "openai":
        from ouroboros.net_transport import openai_sdk_account

        sdk = {"sdk_account": openai_sdk_account()}
    revision = revisions.get(name)
    has_revision = isinstance(revision, str) and _REVISION.fullmatch(revision) is not None
    if has_revision:
        source.append(processing_revision(f"api:{name}#{revision}", target=sdk))
    route = parse_model_route(place[0], use_local=place[1])
    launch = launch_connection_inputs(route, environ)
    if launch:
        from ouroboros.route_choice import witnessed_credential_fields
        from ouroboros.settings_launch_inputs import launch_row_id

        saved = saved_credential_fields(document) if document is not None else witnessed_credential_fields(snapshot)
        if saved is None or (not route.connection and not has_revision and saved.intersection(PROVIDER_CREDENTIAL_GROUPS[route.kind])):
            return []  # No matching read, or a saved part of this connection has no revision.
        launch.difference_update(saved)
        if CONNECTIONS_KEY in launch:
            # Only a row that survived list exclusions and has no whole saved replacement is inherited.
            row = find_row(settings_view(settings)[1], route.kind, route.connection or BUILTIN_CONNECTION)
            if not row or launch_row_id(CONNECTIONS_KEY, row) in saved:
                launch.discard(CONNECTIONS_KEY)
        if route.kind == "openai-compatible" and (_COMPATIBLE_ADDRESS in saved or _COMPATIBLE_ADDRESS in launch):
            launch.difference_update(COMPATIBLE_LEGACY_PAIR.values())
    if launch:
        from ouroboros.route_health import connection_revision_key

        source.append(processing_revision(connection_revision_key(place[0]), target=sdk))
    return source if len(source) > 2 else []


def record_connection_revisions(written: Mapping[str, Any], revisions: dict, *, role_fast: dict | None = None,
                                preserve_tier_encoding: bool = False, payload: bytes | None = None) -> None:
    """Publish the planned revisions under the writer lock, only for this exact saved document. Never raises."""
    from ouroboros import config
    from ouroboros.utils import atomic_write_json

    try:
        snapshot = settings_snapshot()
        if payload is None:
            payload = config.serialize_settings(dict(written), preserve_tier_encoding=preserve_tier_encoding).encode("utf-8")
        if snapshot is None or config.SETTINGS_PATH.read_bytes() != payload or settings_snapshot() != snapshot:
            return  # another write already replaced these bytes
        path = _revisions_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(path, {"version": _REVISION_RECORD_VERSION, "document": list(snapshot),
                                 "revisions": revisions, **({"role_fast": role_fast} if role_fast else {})})
    except Exception:
        log.warning("Settings saved; the record of their connection revisions was not updated", exc_info=True)


def publish_connection_revisions(written: Mapping, revisions: dict, fast: dict, *,
                                 preserve_tier_encoding: bool = False, payload: bytes | None = None) -> None:
    """A Fast save succeeds only with both its choice and its connection revision on the committed document."""
    from ouroboros.remote_placement import agent_fast_choices, agent_fast_status

    options = {"preserve_tier_encoding": True} if preserve_tier_encoding else {}
    if payload is not None:
        options["payload"] = payload
    record_connection_revisions(written, revisions, **({"role_fast": fast} if fast else {}), **options)
    if not fast:
        # Even an API key supplied entirely at launch needs a witnessed document.
        api_agents = {key for key, choice in agent_fast_choices(written).items()
                      if choice.get("processing_connection") or choice.get("processing_launch")}
        if not api_agents:
            return
    stamp = settings_snapshot()
    record = _revision_record()
    if (not stamp or record.get("document") != list(stamp) or record.get("revisions") != revisions
            or record.get("role_fast", {}) != fast or settings_snapshot() != stamp):
        if not fast:
            # A replaced key or expired launch would leave the old choice inactive even on success.
            from ouroboros import config

            planned = agent_fast_status(config.settings_of_document(written), revisions=revisions, document=written)
            if all(planned.get(key) == "held" for key in api_agents):
                return
        raise RuntimeError("Settings saved, but the selected Fast connections could not be recorded.")


def carry_connection_revisions(read: tuple | None, written: dict, *, before: dict | None = None,
                               payload: bytes | None = None) -> None:
    """Locked non-owner writers carry only existing evidence. Only the two raw, route-neutral upgrades omit before."""
    if not read or (before is None and settings_snapshot() == read):
        return
    record = _revision_record()
    if record.get("document") != list(read):
        return
    revisions, fast = record["revisions"], recorded_role_fast(read)
    if before is not None:
        plan = plan_connection_revisions(read, before, written)
        revisions = {name: rev for name, rev in plan["after"].items() if rev == plan["before"].get(name)}
        if fast:
            from ouroboros.model_slots import carried_role_fast, fast_roles
            from ouroboros.remote_recipients import _effective
            from ouroboros.settings_integrity import settings_read_environ, skill_environ

            environ = skill_environ()
            with settings_read_environ(environ):
                old, new = _effective(before), _effective(written)
            fast = carried_role_fast(fast, fast_roles(written) & fast_roles(new), old, new, revisions,
                                     previous=before, written=written, environ=environ)
    if before is None:  # A raw compatibility upgrade retained the previous tier spelling.
        publish_connection_revisions(written, revisions, fast, preserve_tier_encoding=True)
    else:
        publish_connection_revisions(written, revisions, fast, **({"payload": payload} if payload is not None else {}))

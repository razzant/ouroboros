"""Secret-loading helpers that never print credential values."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
from typing import Any, Iterable, Mapping

from ouroboros.provider_connections import connection_rows, connection_values
from ouroboros.provider_models import (
    ALL_PROVIDER_CREDENTIAL_KEYS,
    BUILTIN_CONNECTION,
    COMPATIBLE_LEGACY_PAIR,
    CONNECTIONS_KEY,
    PROVIDER_CREDENTIAL_GROUPS,
    PROVIDER_KINDS,
    RouteParts,
    connection_id,
    parse_model_route,
)


SECRET_KEYS = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "MINIMAX_API_KEY",
    "DEEPSEEK_API_KEY",
    "ZAI_API_KEY",
    "GITHUB_TOKEN",
)
# A benchmark grant is a benchmark policy decision, not a side effect of provider registration.
GRANTABLE_PROVIDER_KINDS = frozenset({
    "openrouter", "openai", "anthropic", "deepseek", "zai", "minimax", "cloudru", "gigachat", "openai-compatible",
})
STRIP_ONLY_PROVIDER_KINDS = frozenset(PROVIDER_KINDS) - GRANTABLE_PROVIDER_KINDS
STRIP_ONLY_PROVIDER_KEYS = frozenset(
    key for kind in STRIP_ONLY_PROVIDER_KINDS for key in PROVIDER_CREDENTIAL_GROUPS[kind]
)
# A saved row's identity and display fields (``provider_connections.normalize_connections``); the rest are its settings.
_ROW_META = ("kind", "name", "label", "enabled")
# The OpenAI-compatible built-in connection's dedicated endpoint and the legacy pair it replaces.
_COMPATIBLE_ADDRESS = PROVIDER_KINDS["openai-compatible"].flat_key("base_url")
_COMPATIBLE_KEY = PROVIDER_KINDS["openai-compatible"].flat_key("api_key")
_LEGACY_ADDRESS = COMPATIBLE_LEGACY_PAIR[_COMPATIBLE_ADDRESS]
_LEGACY_KEY = COMPATIBLE_LEGACY_PAIR[_COMPATIBLE_KEY]
LEGACY_OPENAI_KEYS = frozenset(COMPATIBLE_LEGACY_PAIR.values())
# Seeding withheld a saved legacy address. The launch projection needs that fact, not the URL.
_LEGACY_ADDRESS_WITHHELD = "OUROBOROS_BENCH_LEGACY_ADDRESS_WITHHELD"


def omit_strip_only_credentials(settings: dict) -> None:
    """Remove strip-only flat keys and named rows from a fresh benchmark settings projection."""
    for key in STRIP_ONLY_PROVIDER_KEYS:
        settings.pop(key, None)
    if CONNECTIONS_KEY in settings:
        raw = settings[CONNECTIONS_KEY]
        rows = connection_rows(raw)
        kept = [row for row in rows if str(row.get("kind") or "").strip() not in STRIP_ONLY_PROVIDER_KINDS]
        if len(kept) != len(rows):
            settings[CONNECTIONS_KEY] = json.dumps(kept, ensure_ascii=False) if isinstance(raw, str) else kept


def _row_identity(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row.get("kind") or "").strip(), str(row.get("name") or "").strip()


def roster_routes(settings: Mapping[str, Any]) -> list[str]:
    """The model routes of the roster's API rows a run can take. While delegation is on (the roster's
    switch and the run's Subagents mode) that is every enabled row; off, only the rows marked for review,
    which seat the automatic review pool either way (``reviewer_slot_config._pool_rows``). An unmarked row
    ``review_change`` could still name ad hoc declares nothing. A roster the runtime refuses runs nothing."""
    from ouroboros.configured_subagents import SUBAGENTS_SETTING, parse_configured_subagents
    from ouroboros.route_spec import ROUTE_KIND_API_MODEL
    from ouroboros.settings_scales import normalize_subagents_mode

    raw = settings.get(SUBAGENTS_SETTING)
    if raw in (None, ""):
        return []
    try:
        roster = parse_configured_subagents(raw)
    except (TypeError, ValueError):
        return []
    delegating = roster.enabled and normalize_subagents_mode(settings.get("OUROBOROS_SUBAGENTS_MODE")) != "off"
    return [row.route.target_id for row in roster.items
            if row.enabled and row.route.kind == ROUTE_KIND_API_MODEL and (delegating or row.review_eligible)]


def _routes(models: Iterable[str]) -> list[RouteParts]:
    return [route for route in map(parse_model_route, models) if route.valid]


def _declared_routes(plan: Mapping[str, Any]) -> list[RouteParts]:
    return _routes(model for models in plan["providers"].values() for model in models)


def _connection_disabled(kind: str, name: str, rows: tuple[dict, ...]) -> bool:
    """Use the runtime's off decision, distinct from an absent credential or endpoint."""
    from ouroboros.llm_attempt import ConnectionUnavailable

    try:
        connection_values(RouteParts(kind, name, ""), lambda _key, default="": default, rows)
    except ConnectionUnavailable as exc:
        return exc.reason == "disabled"
    return False


def legacy_openai_grant_keys(settings: Mapping[str, Any], *, official: bool, compatible: bool) -> frozenset[str]:
    """Without a legacy address the key is official; with one only the compatible lane may take the pair."""
    if str(settings.get(_LEGACY_ADDRESS) or "").strip():
        return (LEGACY_OPENAI_KEYS if compatible and not str(settings.get(_COMPATIBLE_ADDRESS) or "").strip()
                else frozenset())
    return frozenset({_LEGACY_KEY}) if official else frozenset()


def flat_credential_keys(routes: Iterable[RouteParts], fail_open: bool, settings: Mapping[str, Any]) -> set[str]:
    """Grant enabled built-in route groups, preserving the address binding of the legacy OpenAI key."""
    rows = connection_rows(settings.get(CONNECTIONS_KEY))
    kinds = GRANTABLE_PROVIDER_KINDS if fail_open else {route.kind for route in routes if not route.connection}
    enabled = {kind for kind in kinds & GRANTABLE_PROVIDER_KINDS if not _connection_disabled(kind, "", rows)}
    keys = {key for kind in enabled for key in PROVIDER_CREDENTIAL_GROUPS[kind]}
    return (keys - LEGACY_OPENAI_KEYS) | legacy_openai_grant_keys(
        settings, official="openai" in enabled, compatible="openai-compatible" in enabled)


def declared_settings_view(settings: Mapping[str, Any], environ: Mapping[str, Any], *,
                           sources_out: dict[str, Any] | None = None) -> dict:
    """Combine saved settings and accepted launch inputs, without minting declarations from proposals.
    A saved key counts under the name the canonical slot rename gives it (``migrate_legacy_slot_keys``):
    a legacy spelling declares its renamed slot, whose saved blank still takes priority. The rest of the
    raw-read normalization stays out of membership: a factory roster it mints is a default, not authored.
    ``sources_out`` receives the inputs the settings loader actually took from launch."""
    from ouroboros.config import settings_of_document
    from ouroboros.model_slots import migrate_legacy_slot_keys
    from ouroboros.settings_integrity import settings_read_environ

    accepted: dict[str, Any] = {}
    with settings_read_environ(environ):
        effective = settings_of_document(dict(settings), sources_out=accepted)
    if sources_out is not None:
        sources_out.update(accepted)
    authored = migrate_legacy_slot_keys(dict(settings)).keys()
    return {key: effective[key] for key in authored | accepted.keys() if key in effective}


def _same_launch_address(launch: str, effective: str) -> bool:
    if launch == effective:
        return True
    # The compatible SDK ensures a trailing slash before appending its paths. Accept only that
    # spelling change, not a different host, tenant path, userinfo, query, or fragment.
    base, slashed = sorted((launch, effective), key=len)
    if (slashed != base + "/" or base.endswith("/")
            or any(ch in "?#\\" or ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in base)):
        return False

    from httpx import InvalidURL, URL

    def sdk_address(url: URL) -> tuple:
        # Parse each spelling first: dot-segment normalization can leave different slash counts.
        path = url.raw_path
        return (url.scheme, url.userinfo, url.raw_host, url.port,
                path if path.endswith(b"/") else path + b"/")

    try:
        base_url, slashed_url = URL(base), URL(slashed)
        return (base_url.scheme in ("http", "https") and bool(base_url.host)
                and (base_url.port is None or 0 < base_url.port <= 65535)
                and sdk_address(base_url) == sdk_address(slashed_url))
    except (InvalidURL, ValueError):
        return False


def run_flat_credential_keys(settings: Mapping[str, Any], environ: Mapping[str, Any]) -> set[str]:
    """A roster cannot authorize a new flat key; keep an inherited address if a saved key relies on it."""
    from ouroboros.provider_models import provider_credential_plan

    sources: dict[str, Any] = {}
    view = declared_settings_view(settings, environ, sources_out=sources)
    plan = provider_credential_plan(view)
    keys = flat_credential_keys(_declared_routes(plan), plan["fail_open"], view)
    if (_LEGACY_KEY not in sources and str(view.get(_LEGACY_KEY) or "").strip()
            and str(view.get(_LEGACY_ADDRESS) or "").strip()):
        keys.add(_LEGACY_ADDRESS)  # the env filter cannot remove a key already in the run's document
    if settings.get(_LEGACY_ADDRESS_WITHHELD) is True:
        # The launch key is not official, and the omitted binding cannot authorize a launch pair.
        keys.difference_update(LEGACY_OPENAI_KEYS)
    for key, address in ((_COMPATIBLE_KEY, _COMPATIBLE_ADDRESS), (_LEGACY_KEY, _LEGACY_ADDRESS)):
        # If the loader accepted the launch key, its explicit launch address binds it even when the file wins.
        launch_address = str(environ.get(address) or "").strip()
        if key in sources and launch_address and not _same_launch_address(
                launch_address, str(view.get(address) or "").strip()):
            keys.discard(key)
    return keys


def grant_provider_credentials(live: Mapping[str, Any], out: dict, plan: Mapping[str, Any],
                               overrides: Mapping[str, Any]) -> None:
    """Narrow the declared slot/search plan to the credentials this run needs, without enlarging it.

    A runnable roster row can select a key inside that boundary but cannot add a provider's flat
    settings or admit the connection list by itself. Keep the first selected row as the runtime
    reads it, with only identity and state for disabled rows and built-in choices. Explicit
    overrides stand apart from automatic copying; strip-only providers never get credentials."""
    declared = _declared_routes(plan)
    routes = [*declared, *_routes(roster_routes(out))]
    if CONNECTIONS_KEY not in overrides:
        # The former plan admitted the list for a named slot/search route. A strip-only route
        # was not such a route; recognizing it now must not admit other connections' secrets.
        allow_named = any(route.connection and route.kind not in STRIP_ONLY_PROVIDER_KINDS for route in declared)
        named = {(route.kind, route.connection) for route in routes if allow_named and route.connection}
        raw = live.get(CONNECTIONS_KEY)
        picked: list[dict] = []
        seen: set[tuple[str, str]] = set()
        for row in connection_rows(raw):
            ident = _row_identity(row)
            if ident[0] not in GRANTABLE_PROVIDER_KINDS or ident in seen:
                continue
            seen.add(ident)
            if ident[1] == BUILTIN_CONNECTION:
                if "enabled" not in row:
                    continue
            elif ident not in named:
                continue
            elif not _connection_disabled(*ident, rows=(row,)):
                picked.append(row)
                continue
            picked.append({key: row[key] for key in ("kind", "name", "enabled")})
        if picked:
            out[CONNECTIONS_KEY] = json.dumps(picked, ensure_ascii=False) if isinstance(raw, str) else picked

    selected = {**live, **overrides, CONNECTIONS_KEY: out.get(CONNECTIONS_KEY)}
    keys = flat_credential_keys(declared, plan["fail_open"], selected)
    # A deliberate override can supply a key or address, but never silently borrow the other legacy half.
    if len(LEGACY_OPENAI_KEYS.intersection(overrides)) == 1 and any(
            str(carrier.get(_LEGACY_ADDRESS) or "").strip() for carrier in (live, selected)):
        keys.difference_update(LEGACY_OPENAI_KEYS)
    # Forgetting a withheld address would let launch mistake a private key for an official one or
    # revive a pair shadowed by a dedicated endpoint. Carry only the fact of withholding, not the address.
    if (_LEGACY_ADDRESS not in keys and not LEGACY_OPENAI_KEYS.intersection(overrides)
            and str(selected.get(_LEGACY_ADDRESS) or "").strip()):
        out[_LEGACY_ADDRESS_WITHHELD] = True
    for key in sorted(keys):
        if key not in overrides and live.get(key) not in (None, ""):
            out[key] = live[key]
    omit_strip_only_credentials(out)


def settings_path(default_home: pathlib.Path | None = None) -> pathlib.Path:
    home = default_home or pathlib.Path(__file__).resolve().parents[4]
    return pathlib.Path(os.environ.get("OUROBOROS_SETTINGS_PATH") or home / "data" / "settings.json")


def load_secret_env(path: pathlib.Path | None = None) -> dict[str, str]:
    """``SECRET_KEYS`` from the environment, else from the live settings file. A provider key that file
    keeps only for a built-in connection it turned off (no lane reads it) stays behind."""
    values: dict[str, str] = {}
    for key in SECRET_KEYS:
        value = os.environ.get(key)
        if value:
            values[key] = value
    settings_file = path or settings_path()
    try:
        loaded = json.loads(settings_file.read_text(encoding="utf-8"))
    except Exception:
        loaded = {}
    if isinstance(loaded, dict):
        read = flat_credential_keys((), True, loaded)
        legacy_address = str(loaded.get(_LEGACY_ADDRESS) or "").strip()
        ambient_address = str(os.environ.get(_LEGACY_ADDRESS) or "").strip()
        if ambient_address and ambient_address != legacy_address:
            read.discard(_LEGACY_KEY)  # do not bind a file key to a different inherited endpoint
        for key in SECRET_KEYS:
            value = loaded.get(key)
            if not value or key in values:
                continue
            if key not in ALL_PROVIDER_CREDENTIAL_KEYS or key in read:
                values[key] = str(value)
                if key == _LEGACY_KEY and legacy_address:
                    values[_LEGACY_ADDRESS] = legacy_address
    return values


def redacted_env_summary(env: dict[str, str], keys: Iterable[str] | None = None) -> dict[str, bool]:
    return {key: bool(env.get(key)) for key in (SECRET_KEYS if keys is None else keys)}


def credential_fingerprint(value: Any) -> str:
    """Stable, non-reversible identity for a credential value — NEVER the value itself.

    A truncated SHA-256 over a high-entropy API key is not brute-forceable, and it is what
    lets an auditor answer the only question that matters across two runs: was this the SAME
    key?  Empty/absent values fingerprint to the empty string, not to the hash of ""."""
    text = str(value or "")
    if not text:
        return ""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def isolated_credential_grants(
    cfg: dict,
    *,
    include_claude_sdk_defaults: bool = True,
) -> dict:
    """Describe, by FINGERPRINT and never by value, which provider credentials a benchmark
    settings mapping actually carries — and which its declared model slots called for.

    ``planned_keys`` is the derivation (``ouroboros.provider_models.provider_credential_plan``,
    which reads the same prefix->provider registry ``llm._resolve_remote_target`` routes on);
    ``granted`` (flat keys) and ``granted_connections`` (each saved row: its connection, its
    ``enabled`` and its other fields) are the truth about the file. The two are reported
    separately on purpose: a caller may hand an explicit credential override the slots did not
    ask for, and an auditor must SEE that rather than infer it. Prevention without evidence is
    half a fix."""
    from ouroboros.provider_models import provider_credential_plan

    settings = cfg or {}
    plan = provider_credential_plan(
        settings,
        include_claude_sdk_defaults=include_claude_sdk_defaults,
    )
    present = {
        key: settings.get(key)
        for key in sorted(ALL_PROVIDER_CREDENTIAL_KEYS)
        if str(settings.get(key) or "").strip()
    }
    connections = []
    for row in connection_rows(settings.get(CONNECTIONS_KEY)):
        kind, name = _row_identity(row)
        connections.append({
            "connection": connection_id(kind, "" if name == BUILTIN_CONNECTION else name),
            "enabled": row.get("enabled", True),
            "fields": credential_disclosure(row, sorted(key for key in row if key not in _ROW_META)),
        })
    return {
        "schema": "ouroboros.benchmark.provider_credentials.v1",
        "declared_model_slots": plan["declared_model_slots"],
        "providers": plan["providers"],
        "planned_keys": plan["planned_keys"],
        "fail_open": plan["fail_open"],
        "granted": credential_disclosure(present, sorted(present)),
        "granted_connections": connections,
    }


def credential_disclosure(env: dict[str, Any], keys: Iterable[str] | None = None) -> dict[str, dict[str, Any]]:
    """Fingerprint-level extension of ``redacted_env_summary``: ``{key: {present, fingerprint}}``.

    Same mechanism, one rung more auditable — a bare ``True`` cannot distinguish "the run
    reached the declared bucket" from "the run reached some other key that happened to be in
    the live settings file"."""
    names = sorted(env) if keys is None else list(keys)
    return {
        str(key): {
            "present": bool(str(env.get(key) or "").strip()),
            "fingerprint": credential_fingerprint(env.get(key)),
        }
        for key in names
    }

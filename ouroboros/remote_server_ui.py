"""Optional Ouroboros server web UI origins linked to configured SSH engines.

Each configured remote Claudexor engine row in ``OUROBOROS_ENGINE_CONNECTIONS`` keeps its
strict backward-compatible schema (so an older Ouroboros body still reads every saved
engine). An engine's optional Ouroboros web UI origin lives beside those rows in the
sibling JSON-object setting ``OUROBOROS_ENGINE_WEB_ORIGINS`` keyed by engine ``name``:

    {"<name>": {"origin": "https://ouro.example" | "http://127.0.0.1:9000",
                "target": {"ssh_host": "...", "engine_home": "~/.claudexor/v3",
                           "store": "...", "principal": "..."}}}

Invariants:
- An SSH engine alone never implies a web UI address: absent means unlinked.
- Origins follow the same strict rule as ``launcher_remote_policy`` (``https://`` or
  strict loopback ``http://``, root path only, no query/fragment/credentials/control chars).
- Every entry is bound to the engine's exact target identity
  ``(ssh_host, engine_home, store, principal)``: label edits and ``enabled`` toggles keep
  the link; removing the engine, changing its ``ssh_host`` or ``engine_home``, untrusting
  it, or rebinding its trust ``(store, principal)`` prunes the link so an address never
  silently transfers to a different server (including across untrust -> retrust).
- Reads fail closed per engine: one malformed sibling entry evaluates to ``""`` without
  breaking valid siblings and is preserved untouched on unrelated saves.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, Mapping, Optional, Tuple
from urllib.parse import urlsplit

ENGINE_WEB_ORIGINS_KEY = "OUROBOROS_ENGINE_WEB_ORIGINS"
_ENTRY_KEYS = frozenset({"origin", "target"})
_TARGET_KEYS = frozenset({"ssh_host", "engine_home", "store", "principal"})


def _valid_target_part(value: Any) -> bool:
    return (
        isinstance(value, str)
        and bool(value.strip())
        and value == value.strip()
        and not any(ord(ch) < 32 or ord(ch) == 127 for ch in value)
    )


def _valid_trust_part(value: Any, max_len: int) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= max_len
        and not any(ord(ch) < 33 or ord(ch) == 127 for ch in value)
    )


def normalize_web_origin(raw: Any) -> Tuple[str, str]:
    """``(canonical_origin, error)`` for a bare Ouroboros server web UI origin.

    Accepts only ``https://`` origins or strict loopback ``http://`` origins with no
    credentials, no non-root path, no query string, no fragment, and no control chars.
    """
    from ouroboros.launcher_remote_policy import format_origin, is_loopback_host

    if not isinstance(raw, str):
        return "", "Ouroboros server address must be a text URL."
    # Reject raw control characters (including trailing newlines/tabs) and backslashes BEFORE trimming.
    if "\\" in raw or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw):
        return "", "Ouroboros server address cannot contain backslashes or control characters."
    text = raw.strip()
    if not text:
        return "", "Enter the Ouroboros server address."
    if any(ch.isspace() for ch in text):
        return "", "Ouroboros server address cannot contain spaces."
    try:
        parsed = urlsplit(text)
    except ValueError:
        return "", "Enter a valid Ouroboros server address."
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"https", "http"}:
        return "", "Ouroboros server address must start with https:// (or http:// for a local tunnel)."
    if parsed.username is not None or parsed.password is not None:
        return "", "Ouroboros server address cannot include a username or password."
    hostname = (parsed.hostname or "").strip().lower()
    if not hostname:
        return "", "Ouroboros server address must include a host name."
    try:
        port = parsed.port
    except ValueError:
        return "", "Ouroboros server address has an invalid port."
    effective_port = port if port is not None else (443 if scheme == "https" else 80)
    if not (1 <= effective_port <= 65535):
        return "", "Ouroboros server address has an invalid port."
    if scheme == "http" and not is_loopback_host(hostname):
        return "", "Non-local http:// server addresses are refused. Use https:// or a local loopback tunnel."
    if (parsed.path or "") not in {"", "/"}:
        return "", "Use the server's root address (without a page path)."
    if parsed.query or parsed.fragment:
        return "", "Use the server's root address without query parameters or #fragments."
    return format_origin(scheme, hostname, effective_port), ""


def engine_web_target(
    row: Optional[Mapping[str, Any]],
    trust_map: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Optional[Dict[str, str]]:
    """Stable target identity ``{ssh_host, engine_home, store, principal}`` for one engine row."""
    from ouroboros.remote_engines import DEFAULT_ENGINE_HOME, _STORE_MAX

    if not isinstance(row, Mapping):
        return None
    ssh_host = str(row.get("ssh_host") or "").strip()
    if not ssh_host:
        return None
    engine_home = str(row.get("engine_home") or DEFAULT_ENGINE_HOME).strip() or DEFAULT_ENGINE_HOME
    store = ""
    principal = ""
    if row.get("trusted") is True:
        if trust_map is not None:
            name = str(row.get("name") or "").strip()
            pair = trust_map.get(name) if name and isinstance(trust_map, Mapping) else None
            if isinstance(pair, Mapping):
                raw_store = pair.get("store")
                raw_principal = pair.get("principal")
                if _valid_trust_part(raw_store, _STORE_MAX) and _valid_trust_part(raw_principal, _STORE_MAX):
                    store, principal = raw_store, raw_principal
        else:
            raw_store = row.get("trusted_store")
            raw_principal = row.get("trusted_principal")
            if _valid_trust_part(raw_store, _STORE_MAX) and _valid_trust_part(raw_principal, _STORE_MAX):
                store, principal = raw_store, raw_principal
    return {"ssh_host": ssh_host, "engine_home": engine_home, "store": store, "principal": principal}


def _raw_web_origins(raw: Any) -> Tuple[Dict[str, Any], str]:
    if raw is None or raw == "":
        return {}, ""
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}, ""
        try:
            parsed = json.loads(text)
        except ValueError:
            return {}, f"{ENGINE_WEB_ORIGINS_KEY} must be a JSON object."
    else:
        parsed = raw
    if not isinstance(parsed, dict):
        return {}, f"{ENGINE_WEB_ORIGINS_KEY} must be a JSON object."
    return dict(parsed), ""


def parse_engine_web_origin_entry(raw: Any) -> Tuple[Optional[Dict[str, Any]], str]:
    """Validate and canonicalize one stored entry ``{origin, target: {ssh_host, engine_home, store, principal}}``."""
    from ouroboros.remote_engines import _STORE_MAX

    if not isinstance(raw, Mapping):
        return None, "must be an object with origin and target."
    unknown = sorted(set(raw) - _ENTRY_KEYS)
    if unknown:
        return None, f"has unknown field(s): {', '.join(unknown)}."
    origin, origin_error = normalize_web_origin(raw.get("origin"))
    if origin_error:
        return None, origin_error
    target_raw = raw.get("target")
    if not isinstance(target_raw, Mapping):
        return None, "must bind to the engine's target {ssh_host, engine_home, store, principal}."
    if set(target_raw) != _TARGET_KEYS:
        return None, "target must carry exact keys ssh_host, engine_home, store and principal."
    ssh_host = target_raw.get("ssh_host")
    engine_home = target_raw.get("engine_home")
    store = target_raw.get("store")
    principal = target_raw.get("principal")
    if not _valid_target_part(ssh_host):
        return None, "target.ssh_host must be a non-empty string."
    if not _valid_target_part(engine_home):
        return None, "target.engine_home must be a non-empty string."
    if not isinstance(store, str) or not isinstance(principal, str):
        return None, "target.store and target.principal must be strings."
    if store == "" and principal == "":
        target = {"ssh_host": ssh_host, "engine_home": engine_home, "store": "", "principal": ""}
    elif _valid_trust_part(store, _STORE_MAX) and _valid_trust_part(principal, _STORE_MAX):
        target = {"ssh_host": ssh_host, "engine_home": engine_home, "store": store, "principal": principal}
    else:
        return None, "target.store and target.principal must both be empty or a valid proven trust pair."
    return {"origin": origin, "target": target}, ""


def _read_setting(settings: Optional[Mapping[str, Any]], key: str) -> Any:
    if settings is None:
        from ouroboros.settings_integrity import runtime_setting

        return runtime_setting(key, None)
    return settings.get(key)


def _binding_digest(name: str, target: Mapping[str, str], origin: str) -> str:
    payload = json.dumps([name, dict(target), origin], sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _binding_for_row(
    row: Mapping[str, Any],
    origins_map: Mapping[str, Any],
    trust_map: Optional[Mapping[str, Mapping[str, str]]] = None,
) -> Tuple[str, str]:
    name = str(row.get("name") or "").strip()
    if not name or name not in origins_map:
        return "", ""
    target = engine_web_target(row, trust_map)
    if target is None:
        return "", ""
    entry, entry_error = parse_engine_web_origin_entry(origins_map[name])
    if entry_error or entry is None or entry["target"] != target:
        return "", ""
    return entry["origin"], _binding_digest(name, target, entry["origin"])


def web_bindings_for_rows(
    rows: Iterable[Mapping[str, Any]],
    settings: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Tuple[str, str]]:
    """Linear O(N) projection ``{name: (canonical_origin, ui_binding)}`` over already-enriched engine rows."""
    row_list = [row for row in rows if isinstance(row, Mapping)]
    if not row_list:
        return {}
    origins_map, error = _raw_web_origins(_read_setting(settings, ENGINE_WEB_ORIGINS_KEY))
    if error or not origins_map:
        return {}
    bindings: Dict[str, Tuple[str, str]] = {}
    for row in row_list:
        origin, binding = _binding_for_row(row, origins_map)
        if origin:
            bindings[str(row["name"]).strip()] = (origin, binding)
    return bindings


def web_binding_for_row(
    row: Optional[Mapping[str, Any]],
    settings: Optional[Mapping[str, Any]] = None,
) -> Tuple[str, str]:
    """Return ``(canonical_origin, opaque_binding_digest)`` for ``row``, or ``("", "")`` when unlinked/mismatched."""
    from ouroboros.remote_engines import TRUST_KEY, normalize_engine_trust

    if not isinstance(row, Mapping):
        return "", ""
    name = str(row.get("name") or "").strip()
    if not name:
        return "", ""
    origins_map, error = _raw_web_origins(_read_setting(settings, ENGINE_WEB_ORIGINS_KEY))
    if error or name not in origins_map:
        return "", ""
    trust_map: Optional[Mapping[str, Mapping[str, str]]] = None
    if row.get("trusted") is True and not (row.get("trusted_store") and row.get("trusted_principal")):
        trust_map, _ = normalize_engine_trust(_read_setting(settings, TRUST_KEY))
    return _binding_for_row(row, origins_map, trust_map)


def web_origin_for_row(row: Optional[Mapping[str, Any]], settings: Optional[Mapping[str, Any]] = None) -> str:
    """Return the validated canonical web UI origin for ``row``, or ``""`` when unlinked/mismatched/unreadable."""
    return web_binding_for_row(row, settings)[0]


def _rows_by_name(raw_connections: Any) -> Dict[str, Dict[str, Any]]:
    from ouroboros.remote_engines import normalize_engine_connections

    return {str(row["name"]): row for row in normalize_engine_connections(raw_connections)[0]}


def prune_saved_web_origins(body: Mapping[str, Any], stored: Mapping[str, Any]) -> Tuple[Optional[str], str, str]:
    """Validate explicit ``OUROBOROS_ENGINE_WEB_ORIGINS`` writes and prune links on removal/retarget/rebind.

    Returns ``(canonical_json_or_None, error_message, error_code)``.
    When ``error_message`` is non-empty, nothing should be saved. When ``canonical_json_or_None``
    is a string, the caller writes it to ``body[ENGINE_WEB_ORIGINS_KEY]``.
    """
    from ouroboros.remote_engines import ENGINE_CONNECTIONS_KEY, TRUST_KEY, normalize_engine_trust

    explicit = ENGINE_WEB_ORIGINS_KEY in body
    if not explicit and ENGINE_CONNECTIONS_KEY not in body and TRUST_KEY not in body:
        return None, "", ""

    merged = {**stored, **body}
    old_rows = _rows_by_name(stored.get(ENGINE_CONNECTIONS_KEY))
    new_rows = _rows_by_name(merged.get(ENGINE_CONNECTIONS_KEY))
    old_trust, _ = normalize_engine_trust(stored.get(TRUST_KEY))
    new_trust, _ = normalize_engine_trust(merged.get(TRUST_KEY))
    stored_map, stored_error = _raw_web_origins(stored.get(ENGINE_WEB_ORIGINS_KEY))

    def _rebound(name: str) -> bool:
        if name not in new_rows or name not in old_rows:
            return True
        return engine_web_target(old_rows[name], old_trust) != engine_web_target(new_rows[name], new_trust)

    if not explicit:
        if stored_error:
            changed_topology = any(_rebound(name) for name in set(old_rows) | set(new_rows))
            return ("{}" if changed_topology else None), "", ""
        kept = {name: value for name, value in stored_map.items() if not _rebound(name)}
        if kept != stored_map:
            return json.dumps(kept, sort_keys=True, separators=(",", ":")), "", ""
        return None, "", ""

    incoming, parse_error = _raw_web_origins(body.get(ENGINE_WEB_ORIGINS_KEY))
    if parse_error:
        return None, parse_error, "engine_web_origins_invalid"

    normalized: Dict[str, Any] = {}
    for name in sorted(incoming):
        if not isinstance(name, str) or name not in new_rows:
            return None, f"Cannot save a server web address for unknown engine {name!r}.", "engine_web_origins_invalid"
        raw_entry = incoming[name]
        untouched = (not stored_error) and (name in stored_map) and (raw_entry == stored_map[name]) and (not _rebound(name))
        if untouched:
            normalized[name] = raw_entry
            continue
        entry, entry_error = parse_engine_web_origin_entry(raw_entry)
        if entry_error or entry is None:
            return None, f"{name}: {entry_error}", "engine_web_origins_invalid"
        expected = engine_web_target(new_rows[name], new_trust)
        if expected is None or entry["target"] != expected:
            return (
                None,
                f"The server web address for {name} does not match its current engine identity. Reload and try again.",
                "engine_web_origins_target_mismatch",
            )
        normalized[name] = entry

    return json.dumps(normalized, sort_keys=True, separators=(",", ":")), "", ""


__all__ = [
    "ENGINE_WEB_ORIGINS_KEY",
    "engine_web_target",
    "normalize_web_origin",
    "parse_engine_web_origin_entry",
    "prune_saved_web_origins",
    "web_binding_for_row",
    "web_bindings_for_rows",
    "web_origin_for_row",
]

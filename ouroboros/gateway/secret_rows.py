"""Masking and save-time rehydration of secrets nested in list settings.

``GET /api/settings`` answers a row's secret with the Settings placeholder; a save
that sends the placeholder back keeps the ONE saved row with the same identity's
value. An identity claimed by several saved or incoming rows refuses before
anything is written: an equal placeholder never moves a credential between rows.
``MCP_SERVERS`` (identity = the loader's server id) and ``OUROBOROS_CONNECTIONS``
(identity = kind and name) share that rule; each owns which fields are secret.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Callable, Dict

from ouroboros.provider_models import CONNECTIONS_KEY, PROVIDER_KINDS, clean_key, ollama_keep_alive
from ouroboros import hopscotch, qwencloud
from ouroboros.compatible_profiles import key_move_profile, profile_of
from ouroboros.secret_masking import (
    MCP_RESPONSE_ONLY_FIELDS, PASSWORD_SECRET_SETTING_KEYS, legacy_prefix_echo,
    looks_masked_mcp_secret, looks_masked_settings_secret,
    mask_mcp_url, mask_prefixed_secret, mask_settings_secret, rehydrate_mcp_url,
)
from ouroboros.settings_launch_inputs import (
    ENGINE_CONNECTIONS_KEY, LAUNCH_LIST_KEYS, bound_choice_fields, choice_bindings, launch_binding_key, launch_mcp_rows, launch_row_id,
    list_layer_key, row_binding, row_choice_fields,
)


def rehydrate_rows(incoming: Any, current: Any, *, identity: Callable[[dict], Any],
                   prepare: Callable[[dict, list], dict], masked: Callable[[dict], bool],
                   restore: Callable[[dict, dict, Any], dict], ambiguous: Callable[[Any], Exception],
                   posted_out: list | None = None) -> list:
    """Restore each incoming row's placeholders from the one saved row of its identity."""
    if not isinstance(incoming, list):
        return []
    saved: Dict[Any, list] = {}
    for row in current if isinstance(current, list) else []:
        if isinstance(row, dict) and identity(row):
            saved.setdefault(identity(row), []).append(row)
    claims = [identity(row) for row in incoming if isinstance(row, dict)]
    out = []
    for row in incoming:
        if not isinstance(row, dict):
            continue
        key = identity(row)
        matches = saved.get(key, []) if key else []
        clone = prepare(row, matches)
        if masked(clone) and (len(matches) > 1 or claims.count(key) > 1):
            raise ambiguous(key)
        if posted_out is not None:
            # Authorship and launch checks must see the same markers, before restoration supplies real secrets.
            posted_out.append(dict(clone))
        out.append(restore(clone, matches[0] if len(matches) == 1 else {}, key))
    return out


# --- MCP_SERVERS ------------------------------------------------------------------

# The flags read by mcp_client.normalize_server_config. A JSON float 1.0 is off
# under setting_flag, but a browser reposts it as integer 1 (on), even in a
# neighbouring row. Put only that ambiguous value in its canonical off form.
_MCP_SETTINGS_FLAGS = ("enabled", "schemas_at_start", "task_session", "browser_policy")


def mask_mcp_servers(servers: Any) -> list:
    from ouroboros.mcp_headers import mask_headers
    if not isinstance(servers, list):
        return []
    from ouroboros.mcp_client import allowed_tool_names, canonical_server_id

    out = []
    for entry in servers:
        if not isinstance(entry, dict):
            continue
        clone = dict(entry)
        for key in _MCP_SETTINGS_FLAGS:
            value = clone.get(key)
            if isinstance(value, float) and value == 1.0:
                clone[key] = False
        if clone.get("id"):
            clone["id"] = canonical_server_id(clone.get("id"))
        if "allowed_tools" in clone:
            clone["allowed_tools"] = allowed_tool_names(clone["allowed_tools"])
        if "url" in clone:
            clone["url"] = mask_mcp_url(clone["url"])
        if "headers" in clone:
            clone["headers"] = mask_headers(clone["headers"])
        token = str(clone.get("auth_token") or "")
        if token:
            clone["auth_token"] = mask_prefixed_secret(token, visible_chars=8)
            clone["auth_configured"] = True
        else:
            clone["auth_token"] = ""
            clone["auth_configured"] = False
        out.append(clone)
    return out


class MCPSecretIdentityAmbiguous(ValueError):
    """A masked MCP secret whose server identity is claimed more than once."""

    code = "MCP_ID_AMBIGUOUS_SECRET"

    def __init__(self, server_id: str) -> None:
        super().__init__(
            f"{self.code}: several MCP servers resolve to server id {server_id!r}, so its saved "
            "credential cannot be matched to one of them. Give each server a distinct Server ID "
            "(or re-enter its token/URL) and save again; nothing was saved."
        )


def rehydrate_mcp_servers(incoming: Any, current: Any, *, posted_out: list | None = None) -> list:
    """Restore masked MCP tokens/URLs/header values from the ONE saved server with the same
    identity (the loader's ``id``, ``slug`` or ``name``); several claimants raise
    ``MCPSecretIdentityAmbiguous``."""
    from ouroboros.mcp_client import canonical_server_id, raw_server_id
    from ouroboros.mcp_headers import MCPHeaderPlaceholderUnmatched, restore_headers

    def prepare(entry: dict, matches: list) -> dict:
        clone = {key: value for key, value in entry.items() if key not in MCP_RESPONSE_ONLY_FIELDS}
        if clone.get("id"):
            clone["id"] = canonical_server_id(clone.get("id"))
        token = clone.get("auth_token")
        # Status counted four trimmed characters. Check a legacy Settings echo's
        # recipient even when the echo also looks like a status mask.
        if any(legacy_prefix_echo(token, old.get("auth_token")) for old in matches):
            if len(matches) == 1:
                saved = _compared_row("MCP_SERVERS", matches[0])
                url = rehydrate_mcp_url(clone.get("url"), matches[0].get("url"))
                edited = _compared_row("MCP_SERVERS", {**clone, "url": url})
                if any(saved[k] != edited[k] for k in ("url", "transport", "auth_header")):
                    raise MCPHeaderPlaceholderUnmatched("Enter the token again for the changed MCP server.")
            clone["auth_token"] = "***"
        return clone

    def restore(clone: dict, existing: dict, server_id: Any) -> dict:
        if "url" in clone:
            clone["url"] = rehydrate_mcp_url(clone["url"], existing.get("url"))
        if looks_masked_mcp_secret(str(clone.get("auth_token") or "")):
            _refuse_token_under_a_moved_auth_header(clone, existing, server_id)
            clone["auth_token"] = str(existing.get("auth_token") or "")
        if "headers" in clone:
            clone["headers"] = restore_headers(clone["headers"], existing, server_id=server_id)
        return clone

    return rehydrate_rows(incoming, current, identity=raw_server_id, prepare=prepare, masked=_masked_mcp,
                          restore=restore, ambiguous=MCPSecretIdentityAmbiguous, posted_out=posted_out)


def _masked_mcp(row: dict) -> bool:
    from ouroboros.mcp_headers import holds_placeholder

    return holds_placeholder(row.get("headers")) or looks_masked_mcp_secret(row.get("auth_token")) or (
        "url" in row and rehydrate_mcp_url(row["url"], "") != str(row["url"] or ""))


def _auth_header_name(row: dict) -> str:
    """The header name the loader sends the legacy token under (``mcp_client._validate_auth_header``)."""
    return str(row.get("auth_header") or "Authorization").strip() or "Authorization"


def _refuse_token_under_a_moved_auth_header(clone: dict, existing: dict, server_id: Any) -> None:
    """A kept (masked) token returns only to the header name it was saved for. ``restore_headers``
    refuses the same move for ordinary headers; the legacy pair must not smuggle its credential to
    a renamed or dropped ``auth_header``, so the token has to be entered again."""
    if not str(existing.get("auth_token") or "").strip():
        return  # nothing saved behind the mask: no secret can move
    saved_header, incoming_header = _auth_header_name(existing), _auth_header_name(clone)
    if saved_header.casefold() != incoming_header.casefold():
        from ouroboros.mcp_headers import MCPHeaderPlaceholderUnmatched

        raise MCPHeaderPlaceholderUnmatched(
            f"MCP_HEADER_REENTER: the saved auth token of server {server_id!r} stays under "
            f"{saved_header!r}, but this save sends it under {incoming_header!r} (the Auth header "
            "was renamed or dropped). Enter the token again (or restore the original Auth header "
            "name). Nothing was saved.")


# --- OUROBOROS_CONNECTIONS -----------------------------------------------------------

def _connection_identity(row: dict) -> tuple:
    kind, name = str(row.get("kind") or "").strip(), str(row.get("name") or "").strip()
    return (kind, name) if kind and name else ()


def _secret_fields(row: dict) -> tuple:
    """``(row_field, flat_key)`` of a row's secrets, each field once; the flat key picks the placeholder class.
    A row of an unknown kind masks every field any kind treats as secret."""
    spec = PROVIDER_KINDS.get(str(row.get("kind") or "").strip())
    if spec is not None:
        return tuple((field, flat) for field, flat, secret in spec.fields if secret)
    return tuple({field: flat for spec in PROVIDER_KINDS.values() for field, flat, secret in spec.fields if secret}.items())


def mask_connections(rows: Any) -> list:
    """``OUROBOROS_CONNECTIONS`` as ``GET /api/settings`` answers it: each secret as the placeholder of
    the same secret's flat setting (a GigaChat password stays a no-prefix placeholder)."""
    out = []
    for row in rows if isinstance(rows, list) else []:
        if isinstance(row, dict):
            clone = dict(row)
            for field, flat in _secret_fields(row):
                if value := str(row.get(field) or ""):
                    unset = profile_of(row) == hopscotch.PROFILE and not value.strip()  # its form's reading of blanks
                    clone[field] = "" if unset else mask_settings_secret(flat, value)
            out.append(clone)
    return out


def public_rows(key: str, rows: Any) -> list | None:
    """Registration sees only public identity/status fields, not the owner Settings editor's row shape."""
    if not isinstance(rows, list):
        return None
    if key == "MCP_SERVERS":
        return [
            {**{field: row[field] for field in ("id", "name", "transport") if isinstance(row.get(field), str)},
             **({"enabled": row["enabled"]} if isinstance(row.get("enabled"), bool) else {}),
             "auth_configured": bool(str(row.get("auth_token") or "").strip())}
            for row in rows if isinstance(row, dict)
        ]
    if key == CONNECTIONS_KEY:
        return [{"kind": row["kind"], "name": row["name"]} for row in rows if isinstance(row, dict)
                and isinstance(row.get("kind"), str) and row["kind"] in PROVIDER_KINDS
                and isinstance(row.get("name"), str)]
    return None


def typed_connection_secret_fields(rows: Any) -> set:
    """``(field, value)`` of each typed secret a row list carries, exactly as stored; a placeholder is not one."""
    return {(field, row[field]) for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict)
            for field, flat in _secret_fields(row)
            if isinstance(row.get(field), str) and row[field].strip() and not looks_masked_settings_secret(flat, row[field])}


def typed_connection_secrets(rows: Any) -> set:
    """The secrets a posted row list carries as typed text, a placeholder not among them: what this request's
    author may send anywhere, while a kept secret goes only where it was saved for (Provider Test's rule)."""
    return {str(row[field]).strip() for row in (rows if isinstance(rows, list) else []) if isinstance(row, dict)
            for field, flat in _secret_fields(row)
            if str(row.get(field) or "").strip() and not looks_masked_settings_secret(flat, row[field])}


class ConnectionSecretIdentityAmbiguous(ValueError):
    """A masked connection secret whose (kind, name) is claimed more than once."""

    code = "CONNECTION_ID_AMBIGUOUS_SECRET"

    def __init__(self, identity: Any) -> None:
        label = "@".join(identity) if identity else "a connection without a kind or name"
        super().__init__(
            f"{self.code}: several connections claim {label}, so its saved key cannot be matched "
            "to one of them. Give each connection its own name (or re-enter its key) and save again; "
            "nothing was saved.")


class QwenCloudKeyMoved(ConnectionSecretIdentityAmbiguous):
    """A kept (masked) key on a row whose QwenCloud profile or endpoint changed."""

    code = "QWENCLOUD_KEY_ADDRESS_CHANGED"

    def __init__(self, identity: Any) -> None:  # noqa: D107 - the parent's message is about another case
        ValueError.__init__(self, f"{self.code}: a QwenCloud key works only in the region it was created in, and "
                            f"{'@'.join(identity) if identity else 'this key'}'s Base URL or QwenCloud choice changed. "
                            "Enter the key again and save; nothing was saved.")


class ProfileKeyMoved(ConnectionSecretIdentityAmbiguous):
    """A kept key whose profile or bound endpoint changed."""

    code = "PROFILE_KEY_ADDRESS_CHANGED"

    def __init__(self, identity: Any) -> None:
        ValueError.__init__(self, f"{self.code}: {'@'.join(identity)} changed its Base URL or profile. "
                            "Enter the key again and save; nothing was saved.")


def rehydrate_connections(incoming: Any, current: Any, *, posted_out: list | None = None) -> list:
    """Restore each row's masked secrets from the ONE saved row with the same kind and name.

    A placeholder with no saved row behind it (a new or renamed row) is no secret: it saves empty.
    A kept secret returns exactly as saved; a provider key typed now is saved clean (``clean_key``)."""
    def prepare(row: dict, matches: list) -> dict:
        clone = dict(row)
        for field, flat in _secret_fields(row):
            if flat not in PASSWORD_SECRET_SETTING_KEYS and any(
                    legacy_prefix_echo(row.get(field), old.get(field)) for old in matches):
                clone[field] = "***"
        return clone

    def restore(row: dict, existing: dict, identity: Any) -> dict:
        for field, flat in _secret_fields(row):
            if field in row and looks_masked_settings_secret(flat, row[field]):
                if existing and (profile := key_move_profile(existing, row)):
                    error = QwenCloudKeyMoved if profile == qwencloud.PROFILE else ProfileKeyMoved
                    raise error(identity)
                row[field] = str(existing.get(field) or "")
            elif field in row:
                row[field] = clean_key(field, row[field])
        return row

    return rehydrate_rows(incoming, current, identity=_connection_identity, prepare=prepare, masked=_masked_connection,
                          restore=restore, ambiguous=ConnectionSecretIdentityAmbiguous, posted_out=posted_out)


def _masked_connection(row: dict) -> bool:
    return any(looks_masked_settings_secret(flat, row.get(field)) for field, flat in _secret_fields(row) if field in row)


class LaunchRowsChanged(ValueError):
    """An edit cannot use those launch values; nothing was saved."""


def _launch_choices(key: str, prior: dict, previous: dict, changes: dict) -> dict:
    """Persist choices at a binding without storing its address or transferring its earlier grants."""
    if "continue_unconfirmed" in changes:
        changes["continue_unconfirmed"] = bool(changes["continue_unconfirmed"])
    if bound_choice_fields(key, changes):
        witness = launch_binding_key()
        if not witness:
            raise LaunchRowsChanged("Restart Ouroboros to verify this launch connection before saving this choice. Nothing was saved.")
        binding = row_binding(key, prior, witness)
        options, tools = choice_bindings(previous)
        keep_ceiling = key == "MCP_SERVERS" and bool(previous.get("allowed_tools")) and "allowed_tools" not in changes
        if binding != options:
            retired = bound_choice_fields(key, previous)
            if keep_ceiling:
                retired.discard("allowed_tools")
            previous = {name: value for name, value in previous.items() if name not in retired}
        # Saving a different option must neither drop the ceiling nor make it an exact grant on this binding.
        changes["binding"] = [binding, tools] if keep_ceiling and binding != tools else binding
    merged = {**previous, **changes}
    if not bound_choice_fields(key, merged):
        merged.pop("binding", None)
    return merged


class InvalidSettingsList(ValueError):
    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


def read_list_edits(body: dict, effective: dict, masked: set | None = None) -> dict[str, list]:
    """Validate the posted lists and keep their placeholders for the authorship check."""
    from ouroboros.mcp_headers import validate_changed_headers
    from ouroboros.provider_connections import normalize_connections

    incoming = {}
    for key in LAUNCH_LIST_KEYS:
        if key not in body:
            continue
        posted = body[key]
        if key == ENGINE_CONNECTIONS_KEY:
            from ouroboros.remote_engines import normalize_engine_connections

            rows, error = normalize_engine_connections(posted)
            if error:
                raise InvalidSettingsList(error, "engine_connections_invalid")
            incoming[key] = body[key] = rows
            continue
        if key == CONNECTIONS_KEY:
            posted, error = normalize_connections(posted)
            if error:
                raise InvalidSettingsList(error, "connections_invalid")
            restore = rehydrate_connections
        else:
            if not isinstance(posted, list) or not all(isinstance(item, dict) for item in posted):
                raise InvalidSettingsList("MCP_SERVERS must be a list of server objects.", "MCP_CONFIG_ERROR")
            restore = rehydrate_mcp_servers
        incoming[key] = []
        body[key] = restore(posted, effective.get(key), posted_out=incoming[key])
        if key == CONNECTIONS_KEY and masked is not None:
            # Only a legacy echo is rewritten to a standard marker before restoration. Other rows may still land.
            for index, (sent, prepared, kept) in enumerate(zip(posted, incoming[key], body[key])):
                for field, _ in _secret_fields(sent):
                    if sent.get(field) != prepared.get(field) and sent[field] != kept.get(field):
                        masked.add(f"{key}[{index}].{field}")
        if key == "MCP_SERVERS":
            try:
                validate_changed_headers(body[key], effective.get(key))
            except ValueError as exc:
                raise InvalidSettingsList(str(exc), "MCP_CONFIG_ERROR") from exc
    return incoming


def _compared_row(key: str, row: dict) -> dict:
    """Ignore the editor's spellings which do not change a launch row's actual fields."""
    if key == ENGINE_CONNECTIONS_KEY:
        return row
    if key == CONNECTIONS_KEY:
        from ouroboros.compatible_profiles import canonical_row
        from ouroboros.llm_ollama_guard import CONSENT_FIELD, consent_token

        compared = {**canonical_row(row), "enabled": row.get("enabled", True),
                    "kind": str(row.get("kind") or "").strip(), "name": str(row.get("name") or "").strip(),
                    CONSENT_FIELD: consent_token(row.get(CONSENT_FIELD)) or None}
        if compared["kind"] == "openai-compatible":
            # Outer padding affects neither the key nor the address the editor/runtime use.
            for field in ("api_key", "base_url"):
                if isinstance(value := compared.get(field), str):
                    compared[field] = value.strip()
            compared["ollama_keep_alive"] = ollama_keep_alive(row.get("ollama_keep_alive"))
        if compared["kind"] == "gigachat":
            if str(row.get("credentials") or "").strip() and str(row.get("password")).isspace():
                compared["password"] = ""  # the editor shows an unused blank password as empty
            # GigaChat's route reads these known spellings alike; the editor posts a string for a JSON bool.
            value = row.get("verify_ssl_certs")
            word = str(value).strip().lower() if isinstance(value, (bool, str)) else ""
            if word in ("0", "false", "no", "off"):
                compared["verify_ssl_certs"] = False
            elif word in ("1", "true", "yes", "on"):
                compared["verify_ssl_certs"] = True
        return compared
    from ouroboros.mcp_client import allowed_tool_names, setting_flag

    compared = {k: v for k, v in row.items() if k not in {*MCP_RESPONSE_ONLY_FIELDS, "id"}}
    for field in ("name", "url", "command", "auth_header", "auth_token", "transport"):
        value = row.get(field)
        compared[field] = value.strip() if isinstance(value, str) else "" if value is None else value
    compared["auth_header"] = compared["auth_header"] or "Authorization"
    compared["transport"] = str(compared["transport"] or "streamable_http").lower()
    for field, empty in (("args", []), ("headers", {})):
        if row.get(field) is None:
            compared[field] = empty
    compared["allowed_tools"] = allowed_tool_names(row.get("allowed_tools"))
    compared.update({field: setting_flag(row.get(field)) for field in _MCP_SETTINGS_FLAGS})
    return compared


def _literal_in_post(key: str, row: dict) -> bool:
    if key == CONNECTIONS_KEY:
        return bool(typed_connection_secret_fields([row]))
    from ouroboros.mcp_headers import HEADER_VALUE_PLACEHOLDER

    headers, token, url = row.get("headers"), row.get("auth_token"), row.get("url")
    return bool((token and not looks_masked_mcp_secret(token)) or (
        url and mask_mcp_url(url) != url and rehydrate_mcp_url(url, "") == url) or (isinstance(headers, dict)
        and any(value and value != HEADER_VALUE_PLACEHOLDER for value in headers.values())))


def authored_list(key: str, document: dict, previous: list, rows: list, *, posted: list | None = None,
                  guarded: bool = True) -> dict:
    """The list and its disk-only layer (None removes the layer). ``posted=None`` is the bound Skill Connect plan.

    Arrays written with a read token are the desired visible list. A placeholder in them is never
    permission to copy a launch secret. Unconditional, literal full-array writes keep their old meaning.
    A legacy nonempty document never starts inheriting its previously hidden launch list after Save.
    """
    marker = list_layer_key(key)
    local = document.get(key, [])
    layer = document.get(marker)
    if key == ENGINE_CONNECTIONS_KEY and not guarded:
        return {key: rows, marker: None if rows else False}
    if (marker not in document and local) or (marker in document and not isinstance(layer, dict)):
        return {key: rows, marker: None if rows else False}
    if not previous and not isinstance(layer, dict):
        return {key: rows, marker: None}
    identity = lambda row: launch_row_id(key, row)
    masked_ids, literal_ids = set(), set()
    if key != ENGINE_CONNECTIONS_KEY:
        masked = _masked_connection if key == CONNECTIONS_KEY else _masked_mcp
        masked_ids = {identity(row) for row in posted or () if masked(row)}
        literal_ids = {identity(row) for row in posted or () if _literal_in_post(key, row)}
    if not guarded:
        if masked_ids or not rows:
            raise LaunchRowsChanged("Reload Settings before editing launch connections, or enter the values for a full replacement.")
        return {key: rows, marker: None}
    old_ids, new_ids = [identity(row) for row in previous], [identity(row) for row in rows]
    if any(not name or count > 1 for ids in (old_ids, new_ids) for name, count in Counter(ids).items()):
        raise LaunchRowsChanged("Give the launch connections distinct IDs before editing this list. Nothing was saved.")
    saved_ids = {identity(row) for row in local}
    older = dict(zip(old_ids, previous))
    choices = dict((layer or {}).get("choices") or {})
    choices.update(dict.fromkeys(older.keys() - saved_ids - set(new_ids)))
    operator_rows = None
    disk = []
    for name, row in zip(new_ids, rows):
        prior = older.get(name)
        if prior is not None and name not in saved_ids and name not in literal_ids:
            shown, wanted = _compared_row(key, prior), _compared_row(key, row)
            edit = {field for field in shown.keys() | wanted.keys() if shown.get(field) != wanted.get(field)}
            mcp = key == "MCP_SERVERS"
            # The launch row (not a draft's added id) owns an MCP server's identity.
            allowed = row_choice_fields(key, prior if mcp else row)
            choice_values = wanted if mcp else row
            if (mcp and "task_session" in edit and "task_session" not in allowed
                    and edit <= allowed | {"task_session"}):
                raise LaunchRowsChanged("The skill or browser policy sets this server's lifetime, or the transport does not support it.")
            if edit <= allowed & choice_values.keys():
                if edit:
                    changes = {field: choice_values[field] for field in edit}
                    binding_row = prior
                    if mcp and bound_choice_fields(key, changes):
                        if operator_rows is None:
                            operator_rows = launch_mcp_rows()
                        if name not in operator_rows:
                            raise LaunchRowsChanged("The launch server changed. Reload Settings before saving its choices.")
                        binding_row = operator_rows[name]
                    choices[name] = _launch_choices(key, binding_row, choices.get(name) or {}, changes)
                continue
        if name not in saved_ids and ((name in masked_ids) or (posted is None and prior is not None)):
            raise LaunchRowsChanged("This edit changes a launch connection. Keep its address and transport, or re-enter its credentials to save it here.")
        if name in choices or (prior is not None and name not in saved_ids):
            choices[name] = None  # explicit local replacement retires the inherited row under this ID
        disk.append(prior if prior is not None and name in saved_ids and name not in literal_ids
                    and _compared_row(key, row) == _compared_row(key, prior) else row)
    # Inherited rows keep the operator's order until an edit actually interleaves or reorders them.
    inherited = set(new_ids) - {identity(row) for row in disk}
    ordinary = [*(name for name in old_ids if name in inherited), *(identity(row) for row in disk)]
    ordering = {"order": new_ids} if new_ids != ordinary or (layer or {}).get("order") else {}
    return {key: disk, marker: {"choices": choices, **ordering} if disk or choices or ordering else None}


def require_effective_mcp_enables(wanted: list, effective: list) -> None:
    """An enabled row must survive the saved list's binding and retained tool ceiling."""
    from ouroboros.mcp_client import raw_server_id, setting_flag

    enabled = {raw_server_id(row) for row in effective if setting_flag(row.get("enabled"))}
    if any(setting_flag(row.get("enabled")) and raw_server_id(row) not in enabled for row in wanted):
        raise LaunchRowsChanged("This launch server cannot turn on with its saved tool choice. Reload Settings, "
                                "choose Allowed tools for this server, then turn it on. Nothing was saved.")


def persist_list_edits(incoming: dict, current: dict, before: dict, document: dict, *, body: dict,
                       unset: tuple) -> tuple[dict, set]:
    """Build disk fields and use their actual projection for validation, receipts and hot reload."""
    from ouroboros.gateway.owner_settings import check_setting_tokens, settings_in_place_of

    condition = body.get("if_unchanged")
    conditions = {k: condition[k] for k in incoming if k in condition} if isinstance(condition, dict) else {}
    check_setting_tokens(document, conditions, effective=before)
    written, dropped = {}, {list_layer_key(key) for key in unset if key in LAUNCH_LIST_KEYS}
    for key, posted in incoming.items():
        written.update(authored_list(key, document, before[key], current[key], posted=posted, guarded=key in conditions))
    dropped.update(key for key, value in written.items() if value is None)
    written = {key: value for key, value in written.items() if key not in dropped}
    if incoming:
        after = settings_in_place_of({key: value for key, value in {**document, **written}.items() if key not in dropped})
        if "MCP_SERVERS" in incoming:
            require_effective_mcp_enables(current["MCP_SERVERS"], after["MCP_SERVERS"])
        current.update({key: after[key] for key in incoming})
    return written, dropped

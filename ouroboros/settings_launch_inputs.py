"""Keep operator inputs distinct from the process's effective Settings mirrors.

Numeric inputs and the role tier map use the existing projection record's
shadow field, in their normalized spelling only: a number as projected, a map as
its canonical JSON (never its raw text). Other ordinary inputs, including JSON
text options, stay private until a trusted launcher or worker starts.
Neither route proposals nor the current task's effective settings are launch
inputs.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from collections import Counter
from functools import cache
from pathlib import Path
from typing import Mapping, Sequence

from ouroboros.settings_defaults import (
    SETTINGS_DEFAULTS, _DISK_AUTHORED_SETTINGS, explicit_blank_choices, settings_env_keys, store_explicit_blanks,
)


PROJECTED_PROPOSALS_ENV = "OUROBOROS_PROJECTED_PROPOSALS"
PROJECTED_SETTINGS_ENV = "OUROBOROS_PROJECTED_SETTINGS"
_SHADOWED_CAP_INPUTS = "_shadowed_cap_inputs"
ENGINE_CONNECTIONS_KEY = "OUROBOROS_ENGINE_CONNECTIONS"
BOUND_LAUNCH_LIST_KEYS = ("OUROBOROS_CONNECTIONS", "MCP_SERVERS")
LAUNCH_LIST_KEYS = (*BOUND_LAUNCH_LIST_KEYS, ENGINE_CONNECTIONS_KEY)
_MCP_BOUND_OPTIONS = {"allowed_tools", "schemas_at_start", "task_session"}


def launch_binding_key_path(settings_path: Path) -> Path:
    return settings_path.parent / "secrets" / f"{settings_path.name}.launch-bindings.key"


def ensure_launch_binding_key(settings_path: Path) -> None:
    """At boot under the settings file lock, never as part of reading or previewing a choice."""
    from ouroboros.utils import write_owner_only_bytes

    path = launch_binding_key_path(settings_path)
    if not path.exists():
        write_owner_only_bytes(path, secrets.token_bytes(32))


def launch_binding_key() -> bytes:
    """The same private comparison key in workers that read the same Settings file."""
    from ouroboros.config import SETTINGS_PATH

    try:
        with launch_binding_key_path(SETTINGS_PATH).open("rb") as stream:
            key = stream.read(33)
    except OSError:
        return b""
    return key if len(key) == 32 else b""


def launch_binding_tag(key: bytes, scope: str, facts: object) -> str:
    """A private equality tag: endpoint paths and argv must not become public password verifiers."""
    data = json.dumps([scope, facts], sort_keys=True, separators=(",", ":")).encode("ascii")
    return hmac.digest(key, data, "sha256").hex()


def row_binding(key: str, row: dict, witness: bytes) -> str:
    """Bind to the launch row, before applying any choice to its call lifetime."""
    if key == "MCP_SERVERS":
        transport = str(row.get("transport") or "streamable_http").strip().lower()
        target = ([row.get(k) for k in ("skill", "command", "args", "cwd", "env", "env_from_settings",
                                      "task_session", "browser_policy")] if transport == "stdio"
                  else [str(row.get("url") or "").strip()])
        fields = [transport, target]
    else:
        from ouroboros.compatible_profiles import canonical_row
        from ouroboros.provider_models import PROVIDER_KINDS

        canonical = canonical_row(row)
        spec = PROVIDER_KINDS.get(str(row.get("kind") or "").strip())
        fields = [canonical.get(k, "") for k in ("profile", "provider_routing")]
        if spec:
            fields += [canonical.get(k, "") for k, _, secret in spec.fields if not secret and k != "continue_unconfirmed"]
    return launch_binding_tag(witness, key, [launch_row_id(key, row), fields])


def list_layer_key(key: str) -> str:
    return f"_{key.lower()}_launch_rows"


def without_unset(document: dict, unset: Sequence[str]) -> dict:
    """Remove choices and their metadata together, including the retained source of an unset tier map."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY, MODEL_ROLE_OPTION_KEYS, PROCESSING_PREFERENCE_KEY

    gone = {*unset, *(list_layer_key(key) for key in unset if key in LAUNCH_LIST_KEYS),
            *(role_map_layer_key(key) for key in unset if key in MODEL_ROLE_OPTION_KEYS)}
    if MODEL_PROCESSING_PREFERENCES_KEY in gone:
        gone.add(PROCESSING_PREFERENCE_KEY)
    kept = {key: value for key, value in document.items() if key not in gone}
    store_explicit_blanks(kept, explicit_blank_choices(kept))
    return kept


def role_map_layer_key(key: str) -> str:
    return f"_{key.lower()}_launch_entries"


def has_role_map_layer(document: Mapping, key: str) -> bool:
    return key in document and document.get(role_map_layer_key(key)) is True


def merge_role_map(key: str, base, edits: dict) -> str:
    from ouroboros.model_slots import normalize_model_role_options

    return normalize_model_role_options(key, normalize_model_role_options(key, base)[0] | edits)[1]


def write_role_map_edits(written: dict, saved: Mapping, edits: Mapping[str, dict]) -> None:
    """Update saved entries only. An existing whole map still owns every role, even when empty."""
    for key, entries in edits.items():
        layered = key not in saved or has_role_map_layer(saved, key)  # saved may be written itself
        written[key] = merge_role_map(key, saved.get(key), entries)
        if layered:
            written[role_map_layer_key(key)] = True


def persist_role_map_selection(written: dict, saved: Mapping, keys, role: str) -> None:
    """The one role a locked edit chose from its candidate maps. An internal binding reset may remove an entry."""
    from ouroboros.model_slots import MODEL_CONTEXT_WINDOWS_KEY, normalize_model_role_options

    for key in keys:
        entries = normalize_model_role_options(key, written[key])[0]
        if role not in entries and key in saved and not has_role_map_layer(saved, key):
            own = normalize_model_role_options(key, saved[key])[0]
            own.pop(role, None)  # absent in a whole map is already Auto
            written[key] = normalize_model_role_options(key, own)[1]
        else:
            write_role_map_edits(written, saved, {key: {role: entries.get(role, 0 if key == MODEL_CONTEXT_WINDOWS_KEY else "")}})


def launch_row_id(key: str, row: dict) -> str:
    if key == "MCP_SERVERS":
        from ouroboros.mcp_client import raw_server_id

        return raw_server_id(row)
    if key == ENGINE_CONNECTIONS_KEY:
        return str(row.get("name") or "")
    kind, name = (str(row.get(field) or "").strip() for field in ("kind", "name"))
    return f"{kind}@{name}" if kind and name else ""


def launch_mcp_rows() -> dict:
    """The operator's rows, not the effective rows after projecting their saved choices."""
    from ouroboros.config import _coerce_setting_value
    from ouroboros.settings_integrity import read_environ

    key, environ = "MCP_SERVERS", read_environ()
    raw = environ.get(key)
    rows = _coerce_setting_value(key, raw if raw != projected_proposals(environ).get(key) else None)
    counts = Counter(launch_row_id(key, row) for row in rows)
    return {identity: row for row in rows if (identity := launch_row_id(key, row)) and counts[identity] == 1}


def launch_task_session_editable(row: dict) -> bool:
    from ouroboros.mcp_client import setting_flag

    return (str(row.get("transport") or "").strip().lower() == "stdio"
            and not row.get("skill") and not setting_flag(row.get("browser_policy")))


def row_choice_fields(key: str, row: dict) -> set[str]:
    """Only fields the editor can save separately from a row's launch configuration."""
    if key == ENGINE_CONNECTIONS_KEY:
        return set()  # edited computers save a row; their trust always uses its separate proof
    fields = {"enabled"}
    if key == "MCP_SERVERS":
        fields.update(_MCP_BOUND_OPTIONS)
        if not launch_task_session_editable(row):
            fields.discard("task_session")
        # Name is also the identity of old rows without an explicit id or slug.
        if row.get("id") or row.get("slug"):
            fields.add("name")
    else:
        fields.add("label")
        if row.get("kind") == "openai-compatible" and "continue_unconfirmed" in row:
            from ouroboros.llm_ollama_guard import consented

            if row["continue_unconfirmed"] == "" or consented(row.get("base_url"), row["continue_unconfirmed"]):
                fields.add("continue_unconfirmed")  # the same endpoint proof every route reader requires
    return fields


def bound_choice_fields(key: str, choices: dict) -> set[str]:
    """Choices whose authority belongs to this binding, including an empty MCP allowlist."""
    bound = {field for field in ("enabled", "continue_unconfirmed") if choices.get(field) is True}
    return bound | (_MCP_BOUND_OPTIONS & choices.keys() if key == "MCP_SERVERS" else set())


def choice_bindings(patch: dict) -> tuple:
    """One tag when shared, otherwise [row options, nonempty MCP allowlist]."""
    binding = patch.get("binding")
    if isinstance(binding, list) and len(binding) == 2:
        return binding[0], binding[1]
    return binding, binding


def layered_list(key: str, saved: list, launch: list, layer: object) -> list:
    """One projection for the loader: local rows stay whole; launch rows carry only separate owner choices.

    A closed list (including an explicitly emptied legacy list) has no launch members. Removing an
    inherited identity suppresses it without retaining its configuration. Newly supplied identities follow
    the operator on an open list. A retained override does not create a row when its source disappears.
    """
    if not isinstance(layer, dict) or not isinstance(patches := layer.get("choices"), dict):
        return saved
    local = {launch_row_id(key, row) for row in saved}
    counts = Counter(launch_row_id(key, row) for row in launch)
    witness = launch_binding_key() if key in BOUND_LAUNCH_LIST_KEYS and any(
        isinstance(p, dict) and p.get("binding") for p in patches.values()) else b""
    inherited = []
    for row in launch:
        identity = launch_row_id(key, row)
        if identity in local or (patch := patches.get(identity, {})) is None:
            continue
        inherited.append(_apply_row_choices(key, row, patch, witness if counts[identity] == 1 else b""))
    order = layer.get("order", [])
    if not isinstance(order, list):
        return [*inherited, *saved]
    ranks = {identity: i for i, identity in enumerate(order) if isinstance(identity, str)}
    return sorted([*inherited, *saved], key=lambda row: ranks.get(launch_row_id(key, row), len(order)))


def _apply_row_choices(key: str, row: dict, patch: object, witness: bytes) -> dict:
    if key == ENGINE_CONNECTIONS_KEY or not isinstance(patch, dict) or not patch:
        return row
    binding = row_binding(key, row, witness) if witness and patch.get("binding") else ""
    options, tool_choice = choice_bindings(patch)
    matched = bool(binding and options == binding)
    allowed = {"name"} if key == "MCP_SERVERS" and (row.get("id") or row.get("slug")) else (
        {"label"} if key != "MCP_SERVERS" else set())
    result = {**row, **{name: patch[name] for name in allowed & patch.keys()}}
    enabled = patch.get("enabled")
    if enabled is False or (matched and enabled is True):
        result["enabled"] = enabled
    if key == "MCP_SERVERS":
        if isinstance(tools := patch.get("allowed_tools"), list) and all(isinstance(tool, str) and tool.strip() for tool in tools):
            if binding and tool_choice == binding:
                result["allowed_tools"] = tools
            elif tools:
                from ouroboros.mcp_client import allowed_tool_names

                launch_tools = set(allowed_tool_names(row.get("allowed_tools")))
                narrowed = [tool for tool in tools if not launch_tools or tool in launch_tools]
                result["allowed_tools"] = narrowed or tools
                if not narrowed:  # [] would mean every tool. Keep the choice visible on the disabled row.
                    result["enabled"] = False
        if matched and isinstance(pin := patch.get("schemas_at_start"), bool):
            result["schemas_at_start"] = pin
        if matched and isinstance(lifetime := patch.get("task_session"), bool) and launch_task_session_editable(row):
            result["task_session"] = lifetime
    if key == "OUROBOROS_CONNECTIONS" and row.get("kind") == "openai-compatible":
        consent = patch.get("continue_unconfirmed")
        if consent is False or consent == "":  # withdrawal survives a changed or duplicated binding
            result["continue_unconfirmed"] = ""
        elif consent is True and matched:
            from ouroboros.llm_ollama_guard import consent_token

            result["continue_unconfirmed"] = consent_token(row.get("base_url"))
    return result


# One immutable-by-replacement image of the inputs under *this* process's
# mirrors. Readers of other environments need their own explicit image.
_process_shadows: dict[str, str] = {}


def _projection_record(environ: Mapping) -> dict | None:
    try:
        record = json.loads(environ[PROJECTED_SETTINGS_ENV])
    except (KeyError, TypeError, ValueError, RecursionError):
        return None
    return record if isinstance(record, dict) else None


def projected_proposals(environ: Mapping) -> dict:
    """The last exported proposal text, not the operator's inputs."""
    try:
        echo = json.loads(environ.get(PROJECTED_PROPOSALS_ENV) or "{}")
    except ValueError:
        return {}
    return echo if isinstance(echo, dict) else {}


def _value_digest(value: str) -> str:
    # Digests distinguish mirrors without copying their values into the record.
    return hashlib.sha256(str(value).encode("utf-8", "surrogatepass")).hexdigest()[:16]


def env_digest(value: str | None) -> str | None:
    return None if value is None else _value_digest(value)


def projected_text(key: str, value, *, named: bool = False) -> str | None:
    from ouroboros import config

    try:
        typed = config._coerce_setting_value(key, value, fallback=config._NO_VALUE if named else None)
    except ValueError:  # a role map that does not read: no value, no projection
        return None
    return None if typed is config._NO_VALUE else config.setting_env_text(key, typed)


@cache
def numeric_keys() -> frozenset[str]:
    from ouroboros.settings_scales import OPTIONAL_VALUE_KEYS

    return frozenset(OPTIONAL_VALUE_KEYS) | {key for key, value in SETTINGS_DEFAULTS.items() if type(value) in (int, float)}


@cache
def text_keys() -> frozenset[str]:
    """Inputs retained in private process memory, not in the exported projection record."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY
    from ouroboros.secret_masking import MASKED_SECRET_SETTING_KEYS

    # A computer choice is retained privately like other settings; engine trust and consent stay separate.
    excluded = {
        MODEL_PROCESSING_PREFERENCES_KEY,
        "OUROBOROS_ENGINE_TRUST", "OUROBOROS_ENGINE_SCOPES",
        "OUROBOROS_SKILL_SOURCES", "OUROBOROS_STARTER_SKILLS",
        "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED", "OUROBOROS_RUNTIME_MODE",
    }
    return frozenset(key for key in settings_env_keys() if isinstance(SETTINGS_DEFAULTS[key], (str, bool))) - (
        MASKED_SECRET_SETTING_KEYS | excluded | set(_DISK_AUTHORED_SETTINGS) | numeric_keys()
    )


@cache
def recorded_keys() -> frozenset[str]:
    """Inputs whose original rides the projection record: numbers, and the tier map a retained tier completes."""
    from ouroboros.model_slots import MODEL_PROCESSING_PREFERENCES_KEY

    return numeric_keys() | {MODEL_PROCESSING_PREFERENCES_KEY}


@cache
def launch_keys() -> frozenset[str]:
    return recorded_keys() | text_keys()


def launch_seeded_flags(document: Mapping | None) -> list[str]:
    """The on/off settings (``config.FLAG_SETTING_KEYS``) an operator's own launch variable decides because the stored
    ``document`` (None: there is none) leaves them unset, a JSON ``null`` too, as the loader reads them: Settings says
    where they come from. An unreadable document proves no key unset, so its caller does not ask."""
    from ouroboros.config import FLAG_SETTING_KEYS
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK

    with SETTINGS_ENV_LOCK:
        seeded = operator_inputs(os.environ, keys=frozenset(FLAG_SETTING_KEYS))
    return sorted(key for key in seeded if (document or {}).get(key) is None)


def _launch_input(key: str, original: str) -> str | None:
    # A numeric blank is a blank in any spelling; other text must name a numeric setting value (including the
    # optional-bound vocabulary). A map is kept only as a map, canonical: a blank or unreadable one was never a choice.
    if not original.strip():
        return "" if key in numeric_keys() else None
    return projected_text(key, original, named=True)


def operator_inputs(environ: Mapping, *, record: Mapping | None = None, raw: Mapping | None = None,
                    shadows: Mapping | None = None, keys: frozenset | None = None) -> dict[str, str]:
    """The independent inputs. A matching digest (including absence) names a mirror.

    An unmarked legacy variable equal to the saved value, in either spelling,
    is not proof of an independent input; a known empty record is different.
    Never borrow this process's private copy to resolve a foreign environment.
    """
    record = _projection_record(environ) if record is None else record
    numbers = (record or {}).get(_SHADOWED_CAP_INPUTS, {})
    private = (_process_shadows if environ is os.environ else {}) if shadows is None else shadows
    echo = projected_proposals(environ)
    result = {}
    for key in launch_keys() if keys is None else launch_keys() & keys:
        value = environ.get(key)
        if record and key in record and record[key] == env_digest(value):
            value = private.get(key)
            if value is None and key in recorded_keys() and isinstance(numbers, dict) and isinstance(numbers.get(key), str):
                value = _launch_input(key, numbers[key])
        elif value is not None and (value == echo.get(key) or (
                record is None and isinstance(raw, Mapping) and (saved := raw.get(key)) not in (None, "")
                and value in (str(saved), projected_text(key, saved)))):
            value = None
        if value is not None:
            result[key] = value
    return result


def record_launch_shadow(record: dict, key: str, original: str | None) -> None:
    if original is not None and (value := _launch_input(key, original)) is not None:
        record.setdefault(_SHADOWED_CAP_INPUTS, {})[key] = value


def note_launch_input(record: dict, key: str, value: str | None, original: str | None, *, saved: bool = False) -> None:
    """Describe a recorded key's variable ``value`` in ``record`` against ``original``, its launch input. One a
    projection only respelled (5 as 5.0) stays the operator's unless the document saves the key (``saved``), so an older
    body handed this environment reads it as one; a value that shadows it, or our fallback for a text naming none, is
    our mirror, kept with the launch input. A blank map names no map, so our ``{}`` beside it is a mirror too."""
    record.pop(key, None)
    if isinstance(shadows := record.pop(_SHADOWED_CAP_INPUTS, None), dict) and (
            shadows := {name: text for name, text in shadows.items() if name != key}):
        record[_SHADOWED_CAP_INPUTS] = shadows
    if value is None and original is None or not saved and None not in (value, original) and (
            value == original or (key in numeric_keys() or original.strip())
            and value == projected_text(key, original, named=True)):
        return
    record[key] = env_digest(value)
    record_launch_shadow(record, key, original)


def process_shadows() -> Mapping[str, str]:
    """Read this process's current image beside its environment, under the projection lock."""
    return _process_shadows


def set_process_shadows(shadows: dict[str, str]) -> None:
    global _process_shadows
    _process_shadows = shadows


def expose_inputs(environ: dict, record: dict, inputs: Mapping[str, str | None]) -> None:
    """Restore inputs to their own variables and retire only their mirror evidence."""
    if not inputs:
        return
    echo = projected_proposals(environ)
    for key, value in inputs.items():
        record.pop(key, None)
        echo.pop(key, None)
        if value is None:
            environ.pop(key, None)
        else:
            environ[key] = value
    if isinstance(numbers := record.get(_SHADOWED_CAP_INPUTS), dict):
        numbers = {key: value for key, value in numbers.items() if key not in inputs}
        record.pop(_SHADOWED_CAP_INPUTS)
        if numbers:
            record[_SHADOWED_CAP_INPUTS] = numbers
    environ[PROJECTED_SETTINGS_ENV] = json.dumps(record, sort_keys=True)
    environ[PROJECTED_PROPOSALS_ENV] = json.dumps(echo, sort_keys=True)


def settings_control_path(target: Path, settings_path: Path, *, policy_path: str = "") -> Path | None:
    """Identify the document or its comparison key; Files also supplies its deployment policy path."""
    settings_path = Path(settings_path).expanduser()
    for raw in (settings_path, launch_binding_key_path(settings_path), policy_path):
        if not raw:
            continue
        path = Path(raw).expanduser()
        try:
            if target.name.lower() == path.name.lower() and target.parent.resolve() == path.parent.resolve():
                return path  # even when the file or a case spelling does not yet exist
            if target.samefile(path):
                return path  # inode identity, including aliases with another name
        except (OSError, RuntimeError):
            continue
    return None

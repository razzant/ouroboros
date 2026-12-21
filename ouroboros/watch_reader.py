"""Bind a host-authorized schedule to one structured read, not to a tool gateway.

Schedule admission owns the owner's permission. These bindings contain only
host-derived fingerprints, never a handler, data, or a credential. Providers'
declarations describe the approved read; they aren't a sandbox or evidence that
a server cannot do more. Polls don't run a model or discover a new capability.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from stat import S_ISDIR
import threading
from typing import Callable

from ouroboros import config
from ouroboros.tool_access import canonical_data_root
from ouroboros.tool_access_types import WatchDispatchRefused
from ouroboros.tool_capabilities import load_unique_tool_json
from ouroboros.tools.tool_context import ToolContext

_VERSION = 1
_ARGUMENT_BYTES = 64 * 1024
_RESULT_BYTES = 256 * 1024  # No artifact capture, pagination or partial-result recovery in a poll.
_PRODUCER_COVERAGE = object()
_CATALOG_LOCK = threading.Lock()
_CATALOG = None  # one stat cache for every poll; a replaced catalog file is read again


class _Refusal(WatchDispatchRefused):
    """One safe, static scheduler reason; provider text and arguments never ride it."""

    code = "read_refused"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code is not None:
            self.code = code


class _AccessLost(_Refusal):
    """The pinned permission no longer matches. Notify without waiting for a missed window."""

    code = "access_lost"


class _ExtensionNotLive(_AccessLost):
    """The publication or its payload could not be observed. A host landing may be in progress."""


@dataclass(frozen=True)
class _Read:
    identity: str
    schema: object
    call: Callable[[Callable[[], bool] | None], object]
    configuration: str = ""
    implicit_sign_ins: dict[str, str] | None = None
    extension_skill: str = ""


def _check_allowed(still_allowed: Callable[[], bool] | None) -> None:
    if still_allowed is not None and still_allowed() is not True:
        raise _Refusal("Watch was withdrawn before dispatch.", code="read_cancelled")


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("ascii")


def _digest(value: object) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _json_tree(value: object) -> bool:
    if type(value) is dict:
        return all(type(key) is str and _json_tree(child) for key, child in value.items())
    if type(value) is list:
        return all(_json_tree(child) for child in value)
    return type(value) in (str, bool, int, float, type(None))


def _arguments(value: dict) -> tuple[dict, str]:
    if type(value) is not dict or not _json_tree(value):
        raise _Refusal("Watch arguments must be a JSON object.")
    data = _json_bytes(value)
    if len(data) > _ARGUMENT_BYTES:
        raise _Refusal("Watch arguments are too large.")
    return json.loads(data), hashlib.sha256(data).hexdigest()


def _text_value(text: object) -> object:
    if not isinstance(text, str):
        raise _Refusal("Watch returned no JSON text.", code="not_json")
    try:
        oversized = len(text) > _RESULT_BYTES or len(text.encode("utf-8")) > _RESULT_BYTES
        if oversized:
            raise _Refusal("Watch answer is too large for a complete read.", code="incomplete_answer")
        return load_unique_tool_json(text)
    except _Refusal:
        raise
    except (ValueError, RecursionError):
        raise _Refusal("Watch returned no single JSON value.", code="not_json") from None


def _complete_value(value: object, *, coverage: object = _PRODUCER_COVERAGE) -> object:
    try:
        size = len(_json_bytes(value)) if _json_tree(value) else None
    except (ValueError, RecursionError):
        size = None
    if size is None:
        raise _Refusal("Watch returned no bounded JSON value.", code="not_json")
    if size > _RESULT_BYTES:
        raise _Refusal("Watch answer is too large for a complete read.", code="incomplete_answer")
    if coverage is _PRODUCER_COVERAGE:
        coverage = value
    if isinstance(coverage, dict) and (
        coverage.get("complete") is False or coverage.get("partial") is True or coverage.get("truncated") is True
        or coverage.get("has_more") is True or any(coverage.get(key) for key in ("omitted", "next_cursor", "nextCursor"))
    ):
        raise _Refusal("Watch returned an incomplete reading.", code="incomplete_answer")
    return value


def _validate_schema(schema: object, arguments: dict) -> None:
    from jsonschema import Draft202012Validator, validators
    from referencing import Registry

    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise _Refusal("Watch requires a published object input schema.")
    # Empty reference registry permits self-contained refs, never a network or file fetch.
    kind = validators.validator_for(schema, default=Draft202012Validator if "$schema" not in schema else None)
    if kind is None:
        raise _Refusal("Watch input schema uses an unsupported dialect.")
    try:
        kind.check_schema(schema)
        kind(schema, registry=Registry()).validate(arguments)
    except Exception:
        raise _Refusal("Watch arguments could not be validated against the published schema.") from None


def _admit_resource(ctx: ToolContext, tool: str, args: dict, *, descriptor=None, mcp=False) -> None:
    from ouroboros.tools.registry_guards import _capability_resource_guard_result

    if _capability_resource_guard_result(ctx, tool, args, descriptor, mcp) is not None:
        raise _AccessLost("This work may not use the watch reader.")


def _directory_identity(path: str) -> tuple[int, int]:
    try:
        stat = Path(path).lstat()
    except FileNotFoundError:
        raise _ExtensionNotLive("Watch extension folder disappeared.") from None
    if not S_ISDIR(stat.st_mode):
        raise _AccessLost("Watch extension folder was replaced.")
    return stat.st_dev, stat.st_ino


def _sign_in_pins(root: Path, loaded):
    from ouroboros import service_sign_in, service_sign_in_declaration
    from ouroboros.skill_token import implicit_account_from_rows, sign_in_account_pins

    pins, implicit = {}, {}
    with service_sign_in.at_data_dir(root):
        for service in service_sign_in_declaration.declared(loaded).values():
            rows = service_sign_in.accounts(loaded.name, service)
            pins[service.id] = sign_in_account_pins(rows)
            implicit[service.id] = implicit_account_from_rows(rows)
    return pins, implicit


def _granted_read_settings(loaded, grants: dict):
    """Pin exactly what the skill's PluginAPI reads: its readable keys and their values in the effective document
    (``skill_settings`` — the task's own variables inside a task, the operator's outside one). An isolated child
    reads that same document through the operator settings its dispatch forwards (``_operator_settings_for_child``
    in the filtered private payload), which stand in only where the document leaves a key unset, so a document
    save during a long call still reaches its next read."""
    from ouroboros.extension_plugin_api import readable_settings_keys
    from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS
    from ouroboros.settings_integrity import skill_settings
    from ouroboros.skill_token import WatchSettings

    granted = [str(key).strip().upper() for key in grants.get("granted_keys") or []]
    if set(granted) & MODEL_PROVIDER_CREDENTIAL_KEYS:
        raise _AccessLost("Watch extension holds model-provider credentials.")
    manifest = loaded.manifest
    declared = list(manifest.env_from_settings or [])
    keys, document = (), {}
    if declared and "read_settings" in {str(item).strip() for item in manifest.permissions or []}:
        document = skill_settings(strict=True)
        keys = tuple(readable_settings_keys(declared, document, env_allow=declared, granted_upper=granted))
    return sorted(grants.get("granted_permissions") or []), WatchSettings(keys, WatchSettings.fingerprint(keys, document))


def _extension_retry_reason(root: Path, tool: str, binding: dict) -> str:
    """Explain a publication gap without dispatching a second read. Hashed tool names need the bound skill name."""
    from ouroboros.contracts.skill_manifest import canonical_skill_name
    from ouroboros.extension_liveness import runtime_state_for_skill_name
    from ouroboros.extension_loader import get_tool
    from ouroboros.extension_registry_state import live_publication
    from ouroboros.extension_surface_names import extension_name_prefix
    from ouroboros.skill_install_record import activation_blocks_setup
    from ouroboros.skill_lifecycle_actions import owner_switch

    skill = binding.get("extension_skill")
    if not isinstance(skill, str) or skill != canonical_skill_name(skill) or not tool.startswith(extension_name_prefix(skill)):
        return ""
    if activation_blocks_setup(root, skill):
        # The landing can temporarily have no folder or no projected review. Off still wins in that gap.
        return "Watch extension replacement is still being settled." if owner_switch(root, skill) != "off" else ""
    state = runtime_state_for_skill_name(skill, root)
    # After a finish or a rollback the journal may be gone before our registry follows the installed state.
    # If the current publication is already live but no longer offers the tool, that is a real surface loss.
    if state.get("desired_live") and (not state.get("live_loaded") or not live_publication(skill) or get_tool(tool)):
        return "Watch extension reading is unavailable."
    return ""


def _extension(ctx: ToolContext, root: Path, tool: str, args: dict, *, binding: dict | None) -> _Read:
    from ouroboros.extension_loader import get_tool
    from ouroboros.extension_liveness import runtime_state_for_skill_name
    from ouroboros.extension_registry_state import live_publication
    from ouroboros.owner_pause import tool_handoff
    from ouroboros.skill_loader import find_skill, grant_status_for_skill
    from ouroboros.tool_effects import bound_declaration, effect_of
    from ouroboros.tools.extension_dispatch import _dispatch_extension_tool_result

    # Passive lookup only. Reloading a skill to learn its capabilities can itself execute its code.
    ext = get_tool(tool)
    declaration = bound_declaration(ext)
    if not ext:
        raise _ExtensionNotLive("Watch extension tool is not published.")
    if not declaration or not callable(ext.get("handler")):
        raise _AccessLost("Watch extension tool is not published.")
    skill = ext["skill"]
    publication = live_publication(skill)
    if (not publication or not publication["content_hash"] or not publication["skill_dir"]
            or ext.get("extension_generation") != publication["generation"]
            or ext.get("content_hash") != publication["content_hash"]):
        raise _ExtensionNotLive("Watch extension identity could not be established.")
    # A descriptor's saved lookup path is not a still-connected skill source.
    loaded = find_skill(root, skill)
    if loaded is None or loaded.content_hash != publication["content_hash"]:
        raise _ExtensionNotLive("Watch extension is disabled or not ready.")
    state = runtime_state_for_skill_name(skill, root, selected_skill=loaded)
    if not state.get("desired_live") or not state.get("live_loaded") or state.get("load_error"):
        raise _ExtensionNotLive("Watch extension is disabled or not ready.")
    effect = effect_of(tool, ext_tool=ext, args=args)
    if not effect.declared or effect.effect != "read":
        raise _AccessLost("Watch requires a reviewed extension read declaration for these arguments.")
    if ext.get("wants_ctx") is not False:
        raise _AccessLost("Watch extension readers cannot require a foreground tool context.")
    _admit_resource(ctx, tool, args, descriptor=ext)
    schema = ext.get("schema")
    permissions, settings = _granted_read_settings(loaded, state["grant_status"])
    skill_dir = publication["skill_dir"]
    directory = _directory_identity(skill_dir)
    accounts, eligible = _sign_in_pins(root, loaded)
    # Availability can change independently of consent. Keep the original implicit choices in
    # the binding, but offer only those still selected by the ordinary eligibility rule.
    implicit_pins = (binding.get("implicit_sign_ins") if eligible and binding is not None else
                     {service: _digest(account) for service, account in eligible.items()})
    if type(implicit_pins) is not dict or implicit_pins.keys() != eligible.keys():
        raise _AccessLost("Watch sign-in selection must be bound again.", code="binding_changed")
    implicit_accounts = {service: account for service, account in eligible.items()
                         if account and _digest(account) == implicit_pins[service]}
    identity = _digest([skill, publication["content_hash"], skill_dir, directory, publication["installation"],
                        schema, permissions, settings.digest, accounts, implicit_pins])

    def call(still_allowed: Callable[[], bool] | None) -> object:
        from ouroboros.skill_token import WatchSettingsChanged, WatchSignIn, watch_sign_in

        # A publication change never switches this invocation to another handler. The normal dispatcher
        # checks live permissions again and uses its ordinary child runner when required. Its Safety read
        # fast path sees this same bound declaration (including any argument-dependent sends).
        def check() -> None:
            current_publication = live_publication(skill)
            if not current_publication:
                raise _ExtensionNotLive("Watch extension is no longer published.")
            if current_publication != publication or _directory_identity(skill_dir) != directory:
                raise _AccessLost("Watch extension publication changed before the read.", code="binding_changed")
            current_grants = grant_status_for_skill(root, loaded)
            if current_grants.get("blocked"):
                raise _AccessLost("Watch extension no longer has its required grants.")
            current_permissions, current_settings = _granted_read_settings(loaded, current_grants)
            if (current_permissions, current_settings.digest) != (permissions, settings.digest):
                raise _AccessLost("Watch extension settings or permissions changed before the read.", code="binding_changed")
            _check_allowed(still_allowed)

        check()
        scope = WatchSignIn(root, skill, publication["content_hash"], accounts, check,
                            implicit_accounts=implicit_accounts, settings=settings)
        try:
            with watch_sign_in(scope), tool_handoff(ctx, tool) as handoff:
                result = _dispatch_extension_tool_result(ctx, tool, ext, args, handoff=handoff)
            if settings.changed.is_set():
                raise WatchSettingsChanged("Watch extension settings changed during the read.")
        except WatchSettingsChanged as exc:
            raise _AccessLost(str(exc), code="binding_changed") from None
        if result.status != "ok" or result.code != "OK":
            if scope.lost:  # the Host Service answered this read's sign-in with a loss or a changed selection
                raise _AccessLost("Watch sign-in no longer admits this read.", code=scope.lost[0])
            if result.code == "EXTENSION_UNAVAILABLE":
                check()  # preserve a proven change or grant loss; otherwise classify the gap as for a lookup miss
                raise _ExtensionNotLive("Watch extension reading is unavailable.")
            if result.status in ("timeout", "unavailable"):
                raise _Refusal("Watch extension reading is unavailable.", code="reader_unavailable")
            raise _Refusal("Watch extension did not return a successful reading.")
        return _complete_value(_text_value(result.producer_text if result.producer_text is not None else result.text))

    return _Read(identity, schema, call, implicit_sign_ins=implicit_pins or None, extension_skill=skill)


def _mcp_config(server_id: str):
    from ouroboros import mcp_client, mcp_oauth
    from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS

    settings = config.load_settings(strict=True)
    source = settings.get("MCP_SERVERS")
    if not settings.get("MCP_ENABLED") or not isinstance(source, list):
        raise _AccessLost("Watch MCP server is disabled or unavailable.")
    candidates = [row for row in source if mcp_client.raw_server_id(row) == server_id]
    configs = mcp_client.parse_servers(candidates, settings=settings)
    if len(configs) != 1 or not configs[0].enabled:
        raise _AccessLost("Watch MCP server is disabled or unavailable.")
    cfg = configs[0]
    if cfg.skill or cfg.task_session or cfg.browser_policy or mcp_oauth.status(cfg):
        raise _AccessLost("Watch MCP requires a standalone server without deferred credentials.")
    if {key.upper() for key in (*cfg.env, *cfg.env_from_settings.values())} & MODEL_PROVIDER_CREDENTIAL_KEYS:
        raise _AccessLost("Watch MCP server holds model-provider credentials.")
    return cfg, max(1, min(60, int(settings.get("MCP_TOOL_TIMEOUT_SEC") or 60)))


def _mcp_identity(cfg) -> str:
    from ouroboros.mcp_catalog import identity

    cwd = str(Path(cfg.cwd or ".").resolve()) if cfg.transport == "stdio" else ""
    return _digest([identity(cfg), cwd])


def _allow_mcp_tool(cfg, name: str) -> None:
    # Do not inherit Cyber's one-off allowlist bypass.
    if cfg.allowed_tools and name not in cfg.allowed_tools:
        raise _AccessLost("Watch MCP tool is no longer allowed by its server configuration.")


def _output_schema_is_local(schema: object) -> bool:
    """Leave self-contained fragments usable; don't let SDK validation resolve an external resource."""
    nodes, has_ref, has_base = [schema], False, False
    while nodes:
        node = nodes.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("$ref", "$dynamicRef", "$recursiveRef"):
                    if not isinstance(value, str) or value and not value.startswith("#"):
                        return False
                    has_ref = True
                if key in ("$id", "id") and isinstance(value, str) and value and not value.startswith("#"):
                    has_base = True
            nodes.extend(node.values())
        elif isinstance(node, list):
            nodes.extend(node)
    return not (has_ref and has_base)


async def _prove_live_tool(session, name: str, schema: object, cfg, check: Callable[[], None]) -> None:
    from ouroboros.mcp_catalog import sanitize_items
    from ouroboros.mcp_schema import SchemaLiteralSecret, _redact_error_text, filter_schema_literals

    def redact(text: str) -> str:
        return _redact_error_text(text, cfg)

    # list_tools caches the SDK's output contract for this session, so call_tool doesn't list again.
    cursor = None
    seen = False
    for _page in range(50):  # The ordinary MCP catalog's page bound.
        check()
        page = await (session.list_tools(cursor=cursor) if cursor else session.list_tools())
        for row in page.tools:
            if row.name != name:
                continue
            # Apply both publication stages to the live input schema; the redactor need not be idempotent.
            filtered, _ = filter_schema_literals([{"name": name, "input_schema": row.inputSchema}], redact)
            try:
                projected, _ = sanitize_items(filtered, redact)
            except SchemaLiteralSecret:
                raise _AccessLost("Watch MCP live declaration includes a private schema literal.",
                                  code="binding_changed") from None
            if not projected:
                raise _AccessLost("Watch MCP live declaration includes a private schema literal.", code="binding_changed")
            if seen:
                raise _AccessLost("Watch MCP live declaration is ambiguous.")
            if (getattr(row.annotations, "readOnlyHint", None) is not True
                    or _json_bytes(projected[0]["input_schema"]) != _json_bytes(schema)):
                raise _AccessLost("Watch MCP live declaration differs from the approved read.", code="binding_changed")
            seen = True
            if not _output_schema_is_local(row.outputSchema):
                raise _AccessLost("Watch MCP output schema must not resolve external references.")
        cursor = page.nextCursor
        if not cursor:
            if not seen:
                raise _AccessLost("Watch MCP no longer lists the approved tool.", code="binding_changed")
            return
    raise _Refusal("Watch MCP live tool catalog is incomplete.", code="incomplete_answer")


def _mcp(ctx: ToolContext, root: Path, tool: str, args: dict, *, binding: dict | None) -> _Read:
    from ouroboros import mcp_catalog, mcp_client

    _admit_resource(ctx, tool, args, mcp=True)
    parsed = mcp_client.parse_tool_name(tool)
    if not parsed or root != Path(config.DATA_DIR).resolve():
        raise _AccessLost("Watch MCP reader is not on its installation.")
    cfg, timeout = _mcp_config(parsed["server_slug"])
    config_digest = _mcp_identity(cfg)
    if binding is not None and binding.get("configuration") != config_digest:
        raise _AccessLost("Watch MCP configuration has changed since it was approved.", code="binding_changed")
    global _CATALOG
    with _CATALOG_LOCK:
        _CATALOG = _CATALOG or mcp_catalog.CatalogReader()
        envelope = _CATALOG.load(cfg)
    attempt = envelope["latest_attempt"] if envelope else {}
    if not envelope or envelope.get("complete") is not True or (
        binding is None and (attempt.get("ok") is not True or attempt.get("partial"))
    ):
        raise _Refusal("Watch MCP requires a complete tool catalog.", code="reader_unavailable")
    rows = [row for row in envelope["items"] if isinstance(row, dict)
            and mcp_client.make_tool_name(cfg.id, row.get("name") or "") == tool]
    if not rows:
        raise _AccessLost("Watch MCP no longer lists the approved tool.", code="binding_changed")
    if len(rows) != 1 or not isinstance(rows[0].get("name"), str):
        raise _AccessLost("Watch MCP tool identity is not unique in the catalog.")
    row = rows[0]
    raw_name = row["name"].strip()
    _allow_mcp_tool(cfg, raw_name)
    hints = row.get("annotations")
    if not isinstance(hints, dict) or hints.get("readOnlyHint") is not True:
        raise _AccessLost("Watch MCP tool must declare itself read-only.",
                          code="binding_changed" if binding is not None else "access_lost")
    schema = row.get("input_schema")

    def call(still_allowed: Callable[[], bool] | None) -> object:
        submitted = False
        local_refusal = None

        def check(*, check_config=False):
            nonlocal local_refusal
            try:
                if check_config:  # a blocking settings read; withdrawal is asked after it, just before the handoff
                    live, _timeout = _mcp_config(cfg.id)
                    if _mcp_identity(live) != config_digest:
                        raise _AccessLost("Watch MCP configuration changed before the read.", code="binding_changed")
                    _allow_mcp_tool(live, raw_name)
                _check_allowed(still_allowed)
            except _Refusal as exc:
                local_refusal = exc  # transport task groups may wrap a local, proven-unsent decision
                raise

        async def before_call(session):
            await _prove_live_tool(session, raw_name, schema, cfg, check)

            async def send(name, arguments):
                nonlocal submitted
                check(check_config=True)
                submitted = True
                return await session.call_tool(name, arguments)

            return send

        try:
            result = mcp_client._run_async(lambda: mcp_client._call_tool_async(
                cfg, raw_name, args, timeout_sec=timeout, keep_raw=True, before_call=before_call,
                before_transport=lambda: check(check_config=True)))
        except Exception as exc:
            if local_refusal is not None:
                raise local_refusal from None
            if submitted:
                mcp_catalog.note_failed_call(cfg, exc, method=raw_name)
            raise
        # An isError response is an answer; a local proof refusal never updates this record.
        mcp_catalog.note_call(cfg, ok=True, method=raw_name)
        return _mcp_value(result, cfg)

    return _Read(_digest([config_digest, raw_name, schema]), schema, call, configuration=config_digest)


def _mcp_value(result, cfg) -> object:
    from ouroboros.mcp_result_images import _masked

    if result.meta.get("backend_settled") is False:
        raise _Refusal("Watch MCP session did not settle.", code="reader_unavailable")
    if result.status != "ok" or result.code != "OK":
        raise _Refusal("Watch MCP did not return a successful reading.")
    raw = getattr(result, "returned", None)
    parts = getattr(raw, "content", None) or []
    if raw is None or any(getattr(part, "type", None) != "text" for part in parts):
        raise _Refusal("Watch MCP requires structured or JSON text data without attachments.", code="not_json")
    value = getattr(raw, "structuredContent", None)
    if value is None:
        if len(parts) != 1:
            raise _Refusal("Watch MCP returned no single JSON value.", code="not_json")
        value = _text_value(parts[0].text)
    # The result envelope carries coverage; structuredContent and JSON text are application data.
    value = _complete_value(value, coverage=getattr(raw, "meta", None))
    if _masked(value, cfg) != value:
        raise _Refusal("Watch MCP response contains a configured secret.")
    return value


def _select(ctx: ToolContext, root: Path, tool: str, args: dict, *, binding: dict | None = None) -> _Read:
    if isinstance(tool, str) and tool.startswith("ext_"):
        return _extension(ctx, root, tool, args, binding=binding)
    if isinstance(tool, str) and tool.startswith("mcp_"):
        return _mcp(ctx, root, tool, args, binding=binding)
    raise _Refusal("Watch supports published extension and MCP readers only.")


def _binding(root: Path, tool: str, args_digest: str, selected: _Read) -> dict:
    binding = {"version": _VERSION, "tool": tool, "arguments": args_digest,
               "source": selected.identity, "installation": _digest(str(root))}
    if selected.configuration:
        binding["configuration"] = selected.configuration
    if selected.implicit_sign_ins:
        binding["implicit_sign_ins"] = selected.implicit_sign_ins
    if selected.extension_skill:
        binding["extension_skill"] = selected.extension_skill
    return binding


def bind_watch(ctx: ToolContext, tool: str, arguments: dict) -> dict:
    """Prepare a JSON-safe binding from admitted capabilities. Performs no source read."""
    try:
        root = canonical_data_root(ctx)
        args, args_digest = _arguments(arguments)
        selected = _select(ctx, root, tool, args)
        _validate_schema(selected.schema, args)
        return _binding(root, tool, args_digest, selected)
    except _Refusal:
        raise
    except Exception:
        raise _Refusal("Watch reader could not be bound to its current configuration.", code="reader_unavailable") from None


def read_watch(drive_root: Path, binding: dict, tool: str, arguments: dict, *,
               still_allowed: Callable[[], bool] | None = None) -> object:
    """Rebind the exact call against live authority, then return a complete JSON value or a safe ValueError."""
    try:
        root = Path(drive_root).resolve()
        args, args_digest = _arguments(arguments)
        if (type(binding) is not dict or _json_bytes([binding.get("version"), binding.get("tool"),
                binding.get("arguments"), binding.get("installation")]) !=
                _json_bytes([_VERSION, tool, args_digest, _digest(str(root))])):
            raise _AccessLost("Watch call differs from the one that was approved.", code="binding_changed")
        ctx = ToolContext(repo_dir=config.REPO_DIR, drive_root=root)
        try:
            selected = _select(ctx, root, tool, args, binding=binding)
            if binding != _binding(root, tool, args_digest, selected):
                raise _AccessLost("Watch reader has changed since it was approved.", code="binding_changed")
            return selected.call(still_allowed)
        except _ExtensionNotLive:
            if reason := _extension_retry_reason(root, tool, binding):
                _check_allowed(still_allowed)
                raise _Refusal(reason, code="reader_unavailable") from None
            raise
    except _Refusal:
        raise
    except Exception:
        raise _Refusal("Watch reading is unavailable.", code="reader_unavailable") from None

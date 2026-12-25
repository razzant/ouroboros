"""The PluginAPI object handed to one extension's ``register(api)``.

One instance is bound to one skill, its manifest permission set, its state dir
and its owner grants, and it is the only way an extension reaches the host: it
registers surfaces, subscribes to host events, spawns manifest-declared
companions, pushes WebSocket messages and reads the settings it was allowed to
see. Registration closes when ``register()`` returns and runtime access closes
at unload, so a late call is refused rather than served. A running tool call's
Stop (``get_stop_state``) is read from the host's own binding of that call,
never from this shared object.
"""

from __future__ import annotations

import functools
import hashlib
import inspect
import json
import logging
import os
import pathlib
import secrets
import sys
import threading
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, Iterable, Mapping, Optional, Sequence

from ouroboros.contracts.plugin_api import (
    ExecutionMode,
    ExtensionRegistrationError,
    FORBIDDEN_SKILL_SETTINGS,
    HostCallError,
    LEGACY_PLUGIN_API_GENERATION,
    MemoryReadError,
    RuntimeInfo,
    VALID_EXTENSION_PERMISSIONS,
    available_capabilities,
    capability_available,
    normalize_extension_route_methods,
)
from ouroboros.event_bus import VALID_TOPICS as VALID_EVENT_TOPICS, get_global_event_bus
from ouroboros.deployment_extensions import discloses_failure
from ouroboros.extension_companion import (CompanionDescriptor, CompanionLaunchDeferred, companion_launch_scope,
                                           companion_spawn_env, get_global_supervisor, is_server_process)
from ouroboros.extension_isolated_deps import (
    async_isolated_site_dirs_scope,
    isolated_site_dirs_scope,
)
from ouroboros.extension_registry_state import (
    DISPATCH_SURFACE_KINDS,
    SURFACE_KINDS,
    _PluginAPIConfig,
    _ExtensionRegistrations,
    _StagedCompanionSpawn,
    _StagedEventSubscription,
    _StagedRegistrations,
    _StagedSupervisedTask,
    _extensions,
    _lifecycle_lock_for,
    _load_failures,
    _lock,
    _model_routers,
    _search_adapters,
    _record_companion_name,
    _routes,
    _realtime_providers,
    _conversation_features,
    _settings_sections,
    _tools,
    _ui_tabs,
    _unloading,
    _ws_handlers,
)
from ouroboros.extension_surface_names import (
    _assert_namespace_path,
    _assert_tool_name,
    _widget_geometry_from_render,
    _widget_span_from_render,
    extension_name_prefix,
    extension_surface_name,
)
from ouroboros.extension_ui_validation import (
    SEARCH_ADAPTER,
    declares_search,
    read_module_sources,
    _assert_ws_message_type,
    validate_runtime_ui_render as _validate_runtime_ui_render,
    validate_settings_schema as _validate_settings_schema,
)
from ouroboros.gateway.host_service import AUTH_TOKEN_FILENAME
from ouroboros.loopback_http import open_url
from ouroboros.node_runtime import (
    skill_node_argv,
)
from ouroboros.provider_models import MODEL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.settings_integrity import SettingsDocumentUnknown, skill_settings
from ouroboros.skill_loader import (
    compute_content_hash,
    requested_core_setting_keys,
)
from ouroboros.skill_token import SkillToken, WatchSettings, watch_host_token, watch_settings_scope
from ouroboros.utils import atomic_write_json, json_update_lock, read_json_dict, utc_now_iso

log = logging.getLogger(__name__)


class ExtensionStaleRecoveryError(ExtensionRegistrationError):
    """Typed refusal of a generation-bound recovery publication (ABI-9).

    Raised when ``require_live_generation`` names a publication that is no
    longer live (the bundle vanished or was reloaded). The refusal has no
    effects on authorization, registries, bundles, or the companion env: no
    bundle is created, nothing is staged, ``auth_token.json`` is neither
    created nor rotated, no companion env is materialized, and nothing may be
    disposed by the caller. Infrastructure reads on the way to the fence (the
    ``load_settings`` read, a state-dir mkdir via the
    liveness/grant projection) may occur — the same settings/grant read idiom
    used everywhere in the runtime (fix-round-7 scope)."""


def current_execution_mode() -> ExecutionMode:
    """Execution context of the running PluginAPI, derived from the child env flag."""
    if os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1":
        return ExecutionMode.OUT_OF_PROCESS
    return ExecutionMode.IN_PROCESS


def _installation_of(drive_root: pathlib.Path, name: str, skill_dir: str) -> str:
    """``skill_grant_follow.installation_token`` of the folder a publication loads, "" when it is not proven."""
    try:
        from ouroboros.skill_grant_follow import installation_token

        return installation_token(drive_root, name, pathlib.Path(skill_dir))
    except Exception:  # noqa: BLE001 — an unproven installation binds no consent
        return ""


def _reject_extension_child_side_effect(capability: str) -> None:
    """Enforce the contract capability matrix for the current execution mode.

    Every side-effect registration method calls this; the matrix in
    ``contracts.plugin_api`` is the single source of truth for what an
    out-of-process (isolated-dep) child may use, and the refusal reads the
    available set from there rather than restating it.
    """
    mode = current_execution_mode()
    if not capability_available(capability, mode):
        available = ", ".join(sorted(available_capabilities(mode)))
        raise ExtensionRegistrationError(
            f"{capability} is not available to out-of-process (isolated-dep) extensions "
            f"in the per-call child; declare a companion_process for long-running work "
            f"and host-event subscription. Available capabilities here: {available}."
        )


class SkillTokenHashUnavailableError(ExtensionRegistrationError):
    """Fail-closed mint refusal (fix-round-7): the content hash could not be
    computed and no previously issued token exists to reuse."""


def mint_skill_token(state_dir: pathlib.Path, skill_name: str, skill_dir: Optional[pathlib.Path], *,
                     verified_hash: str = "") -> str:
    """Read or rotate the per-skill Host Service token, bound to the content hash.

    Shared by the in-process PluginAPI (``get_skill_token``), the out-of-process
    child env builder, and the post-fence companion-env materialization inside
    ``_publish_registrations``. This WRITES ``auth_token.json`` when the token
    is missing or hash-stale: a generation-fenced path calls it only post-fence.
    A transient hash failure never rotates: reuse or fail closed (fix-round-7).
    A mint or rotation reads the file again under its writer lock, so two first
    uses at once (a skill's notice and its reply watcher) share one token: the
    later takes the token the earlier wrote instead of replacing it, which the
    Host Service would then refuse to the earlier caller.
    """
    if scoped := watch_host_token(pathlib.Path(state_dir), skill_name):
        return scoped
    token_path = pathlib.Path(state_dir) / AUTH_TOKEN_FILENAME
    payload = read_json_dict(token_path) or {}
    token = str(payload.get("token") or "")
    content_hash = verified_hash
    if skill_dir is not None and not content_hash:
        try:
            content_hash = compute_content_hash(pathlib.Path(skill_dir))
        except Exception as exc:
            # Fix-round-7: "could not read/compute" is DISTINCT from "read fine
            # and mismatched" (legit rotation) and from a missing/corrupt token
            # file (legit mint); rotating here would de-authorize a running
            # companion whose spawn-env token is still valid.
            if token:
                log.warning("skill %s content hash unavailable; reusing the existing token unrotated", skill_name, exc_info=True)
                return token
            raise SkillTokenHashUnavailableError(
                f"skill {skill_name!r}: content hash could not be computed and "
                f"no previously issued token exists; refusing to mint"
            ) from exc
    if token and str(payload.get("content_hash") or "") == content_hash:
        return token
    with json_update_lock(token_path):
        payload = read_json_dict(token_path) or {}
        token = str(payload.get("token") or "")
        if token and str(payload.get("content_hash") or "") == content_hash:
            return token  # another first use wrote it meanwhile
        token = secrets.token_urlsafe(32)
        atomic_write_json(
            token_path,
            {
                "token": token,
                "issued_at": utc_now_iso(),
                "skill": skill_name,
                "content_hash": content_hash,
            },
        )
        try:
            token_path.chmod(0o600)
        except OSError:
            log.debug("Failed to chmod skill token file %s", token_path, exc_info=True)
    return token


_ws_broadcaster: Optional[Callable[[dict], None]] = None
_child_ws_relay_failures: Dict[str, int] = {}


def take_child_ws_relay_failures() -> Dict[str, int]:
    """Drain this per-call child's fixed-category aggregate, including its threads."""
    with _lock:
        failures = dict(_child_ws_relay_failures)
        _child_ws_relay_failures.clear()
        return failures


def _record_ws_relay_failure(reason: str) -> None:
    # The per-call child owns this aggregate; no message/URL/exception text is kept.
    with _lock:
        _child_ws_relay_failures[reason] = _child_ws_relay_failures.get(reason, 0) + 1


def set_ws_broadcaster(broadcaster: Callable[[dict], None] | None) -> None:
    """Install the host WebSocket broadcaster used by PluginAPI.send_ws_message."""
    global _ws_broadcaster
    with _lock:
        _ws_broadcaster = broadcaster


# --- the running tool call's Stop (PluginAPI 2.6 ``get_stop_state``) ---
# The host binds a call, the extension never names one: in process the registry invocation (``owner_pause.
# _TOOL_OPERATION``: context, tool name and outcome, seen by the call's thread, its async task and contexts copied
# from them), out of process the per-call child's single binding (tool mode only). The first refusal latches on that
# call's own record, never on this API object, which the calls of several tasks share.
STEP_STOP = "step_stop"  # the latch on a call's record, and the field of the host <-> child transport
_STOP_WORDS = {
    "cancelled": "Stop is in force for this task",
    "task_cancelled": "this task has already ended as cancelled",
    "operation_already_returned": "this tool call has already returned",
    "stop_unreadable": "this task's Stop could not be read",
    "no_task": "this call was made for no task, which no Stop governs",
    "unbound": "no tool call of this skill runs in this context",
}
_REFUSALS = frozenset({"cancelled", "task_cancelled", "operation_already_returned", "stop_unreadable"})
_child_tool_call: Optional[Dict[str, Any]] = None


def _stop_answer(status: str, reason: str = "") -> Dict[str, str]:
    return {"status": status, "reason": reason, "note": _STOP_WORDS.get(reason, "")}


def _read_call_stop(source: Any) -> str:
    """One strict read of the Stop over ``source``'s task: a refusal reason, ``no_task``, or ``""`` (continue).

    Read as ``browser_session._idle_admission`` reads it: ``cancel_intents.immediate_stop_pending`` with the tree root
    (the task's own immediate Stop, or an immediate cascade above it) within one acquisition budget, then, strictly
    AFTER that projection, the task row, so an intent settled between the two reads still shows as the ``cancelled``
    status it left. The tree root is never empty here: without it that predicate reads only its fail-soft pending
    cancel, never the strict projection. Unreadable authority refuses; a row-less call outside a task's lifecycle has
    no task to stop."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.cancel_intents import immediate_stop_pending
    from ouroboros.owner_pause import _member_coordinates
    from ouroboros.store import acquisition_budget
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result

    root, tree, task_id = _member_coordinates(source)
    managed = getattr(source, "task_lifecycle_bound", False) is True
    if not task_id or not root or not tree:
        return "stop_unreadable" if managed else "no_task"
    gap: Optional[BaseException] = None
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            try:
                if immediate_stop_pending(root, task_id, tree_root_id=tree):
                    return "cancelled"
            except Exception as exc:  # unknown, never "no Stop"; the row below still tells a call with no task
                gap = exc
            row = load_task_result(root, task_id, strict=True)
    except Exception:
        log.warning("Stop of an extension call is unreadable for task %s", task_id, exc_info=True)
        return "stop_unreadable"
    if row is None:
        return "stop_unreadable" if managed else "no_task"
    if str(row.get("status") or "") == STATUS_CANCELLED:
        return "task_cancelled"
    if gap is not None:
        log.warning("Stop of an extension call is unreadable for task %s", task_id, exc_info=gap)
        return "stop_unreadable"
    return ""


def _stop_binding_closed(record: Dict[str, Any]) -> bool:
    return bool(record.get("closed") or record.get("stop_binding_closed"))


def _call_stop(record: Dict[str, Any], source: Any) -> Dict[str, str]:
    """One bound call's answer: its latch, else one read; the first refusal latches on the call's own record. The read
    holds no lock, so the record decides again after it, whatever it found: a call that returned meanwhile refuses
    (no later typing reads the record), and a refusal another thread of the call latched meanwhile is answered."""
    with record["phase_lock"]:
        if _stop_binding_closed(record):
            return _stop_answer("stop", "operation_already_returned")
        latch = record.get(STEP_STOP)
        if latch:
            latch["refusals"] += 1
            return _stop_answer("stop", latch["reason"])
    reason = _read_call_stop(source)
    with record["phase_lock"]:
        if _stop_binding_closed(record):
            return _stop_answer("stop", "operation_already_returned")
        if reason in _REFUSALS:
            latch = record.setdefault(STEP_STOP, {"reason": reason, "note": _STOP_WORDS[reason], "refusals": 0})
        elif not (latch := record.get(STEP_STOP)):
            return _stop_answer("continue", reason)
        latch["refusals"] += 1
        return _stop_answer("stop", latch["reason"])


def call_stop_state(skill: str) -> Dict[str, str]:
    """``PluginAPI.get_stop_state`` of ``skill``: the call of this skill bound in this context (a model router's
    dispatch in either execution mode, ``extension_routing.router_stop_state``), else ``unbound``."""
    from ouroboros.extension_routing import router_stop_state
    from ouroboros.owner_pause import _TOOL_OPERATION

    routed = router_stop_state(skill)
    if routed is not None:
        return routed
    active = _TOOL_OPERATION.get()
    if active is not None:
        source, name, record = active
        if str(name or "").startswith(extension_name_prefix(skill)):
            return _call_stop(record, source)
        return _stop_answer("unbound", "unbound")
    with _lock:
        child = _child_tool_call
    if child is not None and child["skill"] == skill:
        return _call_stop(child, child["source"])
    return _stop_answer("unbound", "unbound")


def bind_child_tool_call(skill: str, source: Any) -> Dict[str, Any]:
    """Bind the one tool call this per-call child serves (tool mode only); every thread of the child reads it. A
    second binding is refused, never shared, so no later call, route or handler of the process inherits the first."""
    global _child_tool_call
    record = {"skill": skill, "source": source, "phase_lock": threading.Lock(), "closed": False}
    with _lock:
        if _child_tool_call is not None:
            raise RuntimeError("this extension child already serves a tool call")
        _child_tool_call = record
    return record


def release_child_tool_call(record: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Close and remove the child's binding (its ``finally``, before unload): the latch a refused further action
    left, for the transport field ``step_stop``, or None."""
    global _child_tool_call
    if record is None:
        return None
    with record["phase_lock"]:
        record["closed"] = True
        latch = dict(record.get(STEP_STOP) or {})
    with _lock:
        if _child_tool_call is record:
            _child_tool_call = None
    return latch or None


def adopt_child_stop(source: Any, latch: Any) -> None:
    """The host side of ``step_stop``: a refusal the per-call child reported joins the host invocation ``source``
    runs, in the host's own words, before its result is typed. Anything else is ignored; this never raises."""
    from ouroboros.owner_pause import _TOOL_OPERATION

    active = _TOOL_OPERATION.get()
    reason = str(latch.get("reason") or "") if isinstance(latch, dict) else ""
    if active is None or active[0] is not source or reason not in _REFUSALS or "phase_lock" not in active[2]:
        return
    count = latch.get("refusals")
    with active[2]["phase_lock"]:
        if _stop_binding_closed(active[2]):
            return
        active[2].setdefault(STEP_STOP, {"reason": reason, "note": _STOP_WORDS[reason],
                                         "refusals": count if isinstance(count, int) and count > 0 else 1})


def close_stop_binding(source: Any, handoff: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Close the extension's Stop reader and snapshot its refusal for the host result."""
    from ouroboros.owner_pause import _TOOL_OPERATION

    record = handoff
    if record is None:
        active = _TOOL_OPERATION.get()
        record = active[2] if active is not None and active[0] is source else None
    if not isinstance(record, dict) or "phase_lock" not in record:
        return None
    with record["phase_lock"]:
        # A timeout can end the host's wait while the runner still owns settlement.
        record["stop_binding_closed"] = True
        latch = record.get(STEP_STOP)
        return dict(latch) if latch else None


async def await_stop_bound_call(awaitable, source, handoff=None):
    """Close this call's Stop reader in the handler task, before the event loop runs its next callback."""
    try:
        return await awaitable
    finally:
        close_stop_binding(source, handoff)


class PluginAPIImpl:
    """PluginAPI bound to one skill, permission set, and state dir."""

    def __init__(self, config: _PluginAPIConfig) -> None:
        # ABI-1 (7.0): the legacy keyword construction path is gone; every
        # caller builds an explicit _PluginAPIConfig.
        self._skill = config.skill_name
        self._permissions = frozenset(str(p).strip() for p in (config.permissions or []))
        self._env_allow = frozenset(str(k).strip() for k in (config.env_allowlist or []))
        self._env_allow_upper = frozenset(k.upper() for k in self._env_allow)
        self._state_dir = pathlib.Path(config.state_dir)
        self._loaded_skill = config.loaded_skill
        self._drive_root = pathlib.Path(config.drive_root) if config.drive_root is not None else self._state_dir
        self._claim_bot_on_read = getattr(config, "claim_bot_on_read", True)
        self._subscribe_events = frozenset(str(t).strip() for t in (config.subscribe_events or []) if str(t).strip())
        self._companion_specs = {
            str(item.get("name") or "").strip(): dict(item)
            for item in (config.companion_processes or [])
            if isinstance(item, dict) and str(item.get("name") or "").strip()
        }
        # Keep runtime_info cheap and tied to the loaded payload.
        self._skill_dir = pathlib.Path(config.skill_dir) if config.skill_dir is not None else None
        self._runtime_skill_dir = pathlib.Path(config.runtime_skill_dir) if config.runtime_skill_dir is not None else self._skill_dir
        self._dependency_site_dirs_enabled = bool(config.dependency_site_dirs_enabled)
        self._settings_reader = config.settings_reader
        self._registration_closed = False
        self._runtime_closing = False
        self._runtime_closed = False
        self._plugin_api_generation = (
            str(config.plugin_api_generation or "") or LEGACY_PLUGIN_API_GENERATION
        )
        # ABI-9 staging area: register() accumulates surfaces and side-effect
        # requests here; the loader publishes them as one atomic snapshot.
        self._staged = _StagedRegistrations()
        # The generation digest this instance's own publication minted
        # ("" until _publish_registrations swaps the snapshot in).
        self._published_generation = ""
        self._api_lock = threading.RLock()
        # Core settings require a grant for the loaded bytes. Reconcile narrows this set or reloads on growth.
        self._granted_upper = frozenset(
            str(k).strip().upper() for k in (config.granted_keys or []) if str(k).strip()
        )

    # --- internal helpers ---

    def _require(self, perm: str) -> None:
        with _lock:
            self._require_open_locked()
        if perm not in VALID_EXTENSION_PERMISSIONS:
            raise ExtensionRegistrationError(
                f"unknown extension permission {perm!r}"
            )
        if perm not in self._permissions:
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} cannot {perm!r} "
                f"— manifest permissions={sorted(self._permissions)}"
            )

    def _require_open_locked(self) -> None:
        if (self._registration_closed or self._runtime_closing or self._runtime_closed
                or self._skill in _unloading):
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} cannot register after unload has started"
            )

    def _model_credential_available(self) -> bool:
        """Whether this live in-process extension can read a funded model key."""
        if "read_settings" not in self._permissions:
            return False
        candidates = self._env_allow_upper & self._granted_upper & MODEL_PROVIDER_CREDENTIAL_KEYS
        if not candidates:
            return False
        settings = self._current_settings()
        return any(str(settings.get(key) or "").strip() for key in candidates)

    def _current_settings(self) -> Dict[str, Any]:
        """The settings document as it reads now (``settings_integrity.skill_settings``): a key saved,
        rotated, cleared or deleted mid-task reaches the next ``register()`` or handler read; grants,
        the allowlist and ``read_settings`` still filter every value read here."""
        return skill_settings(self._settings_reader)

    def _disclose_model_capable_dispatch(self, surface_kind: str, surface: str) -> str:
        """Mark one opaque in-process extension callback before it can spend."""
        if not self._model_credential_available():
            return ""
        from ouroboros.usage_accounting import record_unmetered_external_dispatch

        system_task = f"extension:{self._skill}"
        return record_unmetered_external_dispatch(
            f"extension:{surface_kind}:{uuid.uuid4().hex}",
            drive_root=self._drive_root,
            provider="external-extension",
            task_id=system_task,
            root_task_id=system_task,
            category="external_skill",
            source=f"extension_{surface_kind}:{self._skill}:{surface}",
            non_task_operation=True,  # a host extension callback: no task lineage to read
        )

    def _wrap_runtime_handler(
        self,
        handler: Callable[..., Any],
        *,
        opaque_surface: tuple[str, str] | None = None,
    ) -> Callable[..., Any]:
        if self._skill_dir is None and opaque_surface is None:
            return handler

        if inspect.iscoroutinefunction(handler):
            @functools.wraps(handler)
            async def _async_wrapped(*args: Any, **kwargs: Any) -> Any:
                if opaque_surface is not None:
                    self._disclose_model_capable_dispatch(*opaque_surface)
                if self._skill_dir is None:
                    return await handler(*args, **kwargs)
                async with async_isolated_site_dirs_scope(
                    self._skill_dir,
                    enabled=self._dependency_site_dirs_enabled,
                ):
                    return await handler(*args, **kwargs)

            _async_wrapped._ouroboros_runtime_wrapper = True
            return _async_wrapped

        @functools.wraps(handler)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            if opaque_surface is not None:
                self._disclose_model_capable_dispatch(*opaque_surface)
            if self._skill_dir is None:
                return handler(*args, **kwargs)
            with isolated_site_dirs_scope(self._skill_dir, enabled=self._dependency_site_dirs_enabled):
                return handler(*args, **kwargs)

        _wrapped._ouroboros_runtime_wrapper = True
        return _wrapped

    def _stage_surface_locked(
        self,
        live_registry: Dict[str, Any],
        staged_registry: Dict[str, Any],
        key: str,
        value: Dict[str, Any],
        label: str,
    ) -> None:
        """Stage one validated surface; publication swaps the whole snapshot."""
        self._require_open_locked()
        if key in live_registry or key in staged_registry:
            raise ExtensionRegistrationError(f"{label} {key!r} already registered")
        staged_registry[key] = value

    # --- registration ---

    def register_realtime_provider(self, name: str, *, route: Any, session: Callable[..., Any], catalog: Any) -> None:
        from ouroboros.contracts.realtime import ProviderCatalog, RealtimeRoute

        _reject_extension_child_side_effect("register_realtime_provider")
        self._require("realtime_provider")
        short = _assert_tool_name(name)
        if not isinstance(route, RealtimeRoute):
            raise ExtensionRegistrationError("realtime provider route must be a contracts.realtime.RealtimeRoute")
        if not callable(session):
            raise ExtensionRegistrationError("session must construct a live provider session")
        if not isinstance(catalog, ProviderCatalog):
            raise ExtensionRegistrationError("realtime provider catalog must be a contracts.realtime.ProviderCatalog")
        key = f"{self._skill}:{short}"
        with _lock:
            self._stage_surface_locked(_realtime_providers, self._staged.realtime_providers, key, {
                "skill": self._skill, "route": route, "session": session, "catalog": catalog,
                "_credential_api": self,
            }, "realtime provider")

    def register_live_conversation(self, name: str, handler: Callable[..., Any], *,
                                   configure: Callable[[], Any], call_tools: Sequence[Any] = (),
                                   initial_tools: Sequence[str] = ()) -> None:
        """An in-process conversation feature; ordinary admission grants its host port."""
        from ouroboros.contracts.live_conversation import CallTool

        _reject_extension_child_side_effect("register_live_conversation")
        self._require("live_conversation")
        short = _assert_tool_name(name)
        if not inspect.iscoroutinefunction(handler) or not callable(configure):
            raise ExtensionRegistrationError("conversation requires an async handler and configuration reader")
        tools = tuple(call_tools)
        if isinstance(initial_tools, str):
            raise ExtensionRegistrationError("initial_tools must be a sequence of ordinary tool names")
        initial = tuple(dict.fromkeys(_assert_tool_name(name) for name in initial_tools))
        for tool in tools:
            if not isinstance(tool, CallTool) or not inspect.iscoroutinefunction(tool.handler):
                raise ExtensionRegistrationError("call tools must be contracts.live_conversation.CallTool with async handlers")
            _assert_tool_name(tool.name)
        if len({tool.name for tool in tools}) != len(tools):
            raise ExtensionRegistrationError("call tool names must be unique")
        with _lock:
            # Unwrapped: a session lasts minutes, and the one-at-a-time rule of the skill's short handlers would hold
            # its own settings route, the switch that ends the call and a second call until it ended.
            self._stage_surface_locked(_conversation_features, self._staged.conversation_features,
                f"{self._skill}:{short}", {"skill": self._skill, "handler": handler, "configure": configure,
                "call_tools": tools, "initial_tools": initial}, "conversation feature")

    def register_model_router(self, name: str, handler: Callable[[Dict[str, Any]], Any], *, title: str,
                              description: str = "", timeout_sec: int = 30) -> None:
        """A model router (2.8, ``model_router``), in either execution mode; ``extension_routing`` dispatches it."""
        from ouroboros.extension_routing import router_descriptor

        self._require("model_router")
        self._require_api_generation("register_model_router", "2.8")
        spec = router_descriptor(self._skill, name, title=title, description=description, timeout_sec=timeout_sec)
        if not callable(handler) or inspect.iscoroutinefunction(handler):
            raise ExtensionRegistrationError("a model router's handler is a synchronous callable")
        with _lock:
            self._stage_surface_locked(_model_routers, self._staged.model_routers, spec["id"], {
                **spec, "handler": self._wrap_runtime_handler(handler),
                **({"_model_credential_probe": self._model_credential_available}
                   if current_execution_mode() is ExecutionMode.IN_PROCESS else {}),
            }, "model router")

    def register_tool(
        self,
        name: str,
        handler: Callable[..., str],
        *,
        description: str,
        schema: Dict[str, Any],
        timeout_sec: int = 60,
    ) -> None:
        self._require("tool")
        short = _assert_tool_name(name)
        full = extension_surface_name(self._skill, short)
        # Decide the ctx calling-convention on the RAW handler at register time:
        # the runtime wrapper is (*args, **kwargs), so inspecting it later always
        # reports VAR_POSITIONAL and forces a ctx-first call (TypeError for
        # keyword-only / zero-arg handlers). Dispatch reads this stored flag.
        from ouroboros.extension_process_runner import _handler_wants_ctx
        wants_ctx = _handler_wants_ctx(handler)
        adapter = short == SEARCH_ADAPTER and declares_search(getattr(self._loaded_skill, "manifest", None))
        with _lock:
            self._stage_surface_locked(*((_search_adapters, self._staged.search_adapters) if adapter else
                                         (_tools, self._staged.tools)), full, {
                "name": full,
                "handler": self._wrap_runtime_handler(handler),
                "wants_ctx": wants_ctx,
                "description": str(description or ""),
                "schema": dict(schema or {}),
                "timeout_sec": max(1, int(timeout_sec)),
                "skill": self._skill,
                **({"_model_credential_probe": self._model_credential_available}
                   if current_execution_mode() is ExecutionMode.IN_PROCESS else {}),
            }, "tool")

    def register_route(
        self,
        path: str,
        handler: Callable[..., Any],
        *,
        methods: Sequence[str] = ("GET",),
    ) -> None:
        self._require("route")
        rel = _assert_namespace_path(path)
        norm_methods = normalize_extension_route_methods(methods, subject="route")
        mount = f"/api/extensions/{self._skill}/{rel}"
        with _lock:
            self._stage_surface_locked(_routes, self._staged.routes, mount, {
                "path": mount,
                "handler": self._wrap_runtime_handler(handler),
                "methods": norm_methods,
                "skill": self._skill,
                **({"_model_credential_probe": self._model_credential_available}
                   if current_execution_mode() is ExecutionMode.IN_PROCESS else {}),
            }, "route")

    def register_ws_handler(
        self,
        message_type: str,
        handler: Callable[..., Any],
    ) -> None:
        self._require("ws_handler")
        short = _assert_ws_message_type(message_type)
        full = extension_surface_name(self._skill, short)
        with _lock:
            self._stage_surface_locked(_ws_handlers, self._staged.ws_handlers, full, {
                "type": full,
                "handler": self._wrap_runtime_handler(handler),
                "skill": self._skill,
                **({"_model_credential_probe": self._model_credential_available}
                   if current_execution_mode() is ExecutionMode.IN_PROCESS else {}),
            }, "ws handler")

    def register_ui_tab(
        self,
        tab_id: str,
        title: str,
        *,
        icon: str = "extension",
        render: Dict[str, Any] | None = None,
    ) -> None:
        self._require("widget")
        clean_tab = _assert_tool_name(tab_id)  # same syntax rules
        key = f"{self._skill}:{clean_tab}"
        validated_render = _validate_runtime_ui_render({} if render is None else render)
        span = _widget_span_from_render(validated_render)
        from ouroboros.extension_widget_assets import capture_widget_sources

        esm = validated_render.get("entry_type") == "module"
        widget_sources = capture_widget_sources(self._loaded_skill, validated_render) if esm else {}
        # A module widget's reviewed JavaScript (its entry plus every sibling
        # .js/.mjs) is captured here (disk read, outside the lock) so the module
        # endpoint serves the loaded bundle's bytes, not the disk.
        module_sources = (
            read_module_sources(self._skill_dir, str(validated_render.get("entry") or ""))
            if str(validated_render.get("kind") or "") == "module" and not esm else None
        )
        with _lock:
            self._stage_surface_locked(_ui_tabs, self._staged.ui_tabs, key, {
                "skill": self._skill,
                "tab_id": clean_tab,
                "title": str(title or clean_tab),
                "icon": str(icon or "extension"),
                "ws_prefix": extension_name_prefix(self._skill),
                "render": validated_render,
                "span": span,
                "grid_span": span,
                **_widget_geometry_from_render(validated_render),
            }, "ui tab")
            if module_sources is not None:
                # Staged, never written onto the live bundle here: the swap in
                # ``_publish_registrations`` is the only place sources become
                # servable (ABI-9 atomicity).
                self._staged.module_sources.update(module_sources)
            self._staged.widget_sources.update(widget_sources)

    def register_settings_section(
        self,
        section_id: str,
        title: str,
        *,
        schema: Dict[str, Any],
    ) -> None:
        """Validate and register a declarative Settings UI section."""
        # Settings sections share the widget permission and host-rendered schema.
        self._require("widget")
        clean_id = _assert_tool_name(section_id)
        key = f"{self._skill}:{clean_id}"
        # Settings stay declarative-only and narrower than widgets while using
        # the same recursive component validator as every other UI surface.
        validated = _validate_settings_schema(schema)
        with _lock:
            self._stage_surface_locked(_settings_sections, self._staged.settings_sections, key, {
                "skill": self._skill,
                "section_id": clean_id,
                "title": str(title or clean_id),
                "render": validated,
            }, "settings section")

    def register_supervised_task(
        self,
        name: str,
        factory: Callable[[], Any],
        *,
        restart_policy: str = "on_failure",
        max_restarts: int = 5,
        backoff_seconds: float = 2.0,
    ) -> None:
        """Declare a server-owned supervised task; workers only record it.

        ABI-9: the asyncio runner is NOT created here. The request is staged
        and the runner starts only at publication, after the whole
        registration validated — a refused registration can therefore never
        leak a running task outside a bundle's cancellation reach.
        """
        _reject_extension_child_side_effect("register_supervised_task")
        self._require("supervised_task")
        clean_name = _assert_tool_name(name)
        with _lock:
            self._require_open_locked()
            marker = f"task:{clean_name}"
            if marker not in self._staged.companion_names:
                self._staged.companion_names.append(marker)
            self._staged.supervised_tasks.append(_StagedSupervisedTask(
                name=clean_name,
                factory=factory,
                restart_policy=str(restart_policy or "on_failure"),
                max_restarts=int(max_restarts),
                backoff_seconds=float(backoff_seconds),
            ))

    def _start_supervised_task(self, spec: _StagedSupervisedTask) -> Optional[Any]:
        """Start one published supervised runner; returns the future or None."""
        if not is_server_process():
            return None
        loop = getattr(get_global_event_bus(), "_loop", None)
        if loop is None or not loop.is_running():
            return None
        import asyncio

        async def _runner() -> None:
            restarts = 0
            while True:
                try:
                    self._disclose_model_capable_dispatch("supervised_task", spec.name)
                    result = spec.factory()
                    if inspect.isawaitable(result):
                        await result
                    return
                except asyncio.CancelledError:
                    raise
                except Exception:
                    restarts += 1
                    if spec.restart_policy != "on_failure" or restarts > spec.max_restarts:
                        log.warning("supervised task %s/%s stopped after failure", self._skill, spec.name, exc_info=discloses_failure(self._skill))
                        return
                    await asyncio.sleep(max(0.1, float(spec.backoff_seconds)))

        return asyncio.run_coroutine_threadsafe(_runner(), loop)

    def register_companion_process(self, name: str) -> None:
        _reject_extension_child_side_effect("register_companion_process")
        self._require("companion_process")
        clean_name = _assert_tool_name(name)
        spec = self._companion_specs.get(clean_name)
        if spec is None:
            raise ExtensionRegistrationError(
                f"companion {clean_name!r} is not declared in manifest.companion_processes"
            )
        if current_execution_mode() is ExecutionMode.OUT_OF_PROCESS:
            # Catalog child: only record the manifest-declared name. The host spawns
            # and supervises the real companion after the catalog returns (it owns the
            # supervisor), reusing the in-process descriptor build below.
            with _lock:
                self._require_open_locked()
                self._stage_companion_name_locked(clean_name)
            return
        cmd = [str(part) for part in (spec.get("command") or []) if str(part)]
        expected_runtime = str(spec.get("runtime") or "").strip()
        if not cmd:
            raise ExtensionRegistrationError("companion command must be declared in manifest")
        if expected_runtime in {"python", "python3"} and cmd[0] in {"python", "python3"}:
            cmd = [sys.executable, *cmd[1:]]
        if not is_server_process():
            with _lock:
                self._require_open_locked()
                self._stage_companion_name_locked(f"worker-skip:{clean_name}")
            return
        # T14 node symmetry with the python rewrite above, here where the server spawns it; the precedence and its
        # PATH-override carve-out live in node_runtime. Under a pin not prepared yet the companion waits: this start
        # asks for it, and the prepared Node re-queues this extension (``server_boot.requeue_waiting_extensions``).
        from ouroboros.node_runtime import NodeRuntimeUnavailable, NpmLauncherRefused, pinned_node_wait

        try:
            cmd = skill_node_argv(spec, expected_runtime, cmd)
        except NodeRuntimeUnavailable as exc:
            if pinned_node_wait()[1] and not isinstance(exc, NpmLauncherRefused):
                from ouroboros.server_boot import request_pinned_node

                request_pinned_node()
            raise ExtensionRegistrationError(f"companion {clean_name!r}: {exc}") from exc
        supervisor = get_global_supervisor()
        if supervisor is None:
            raise ExtensionRegistrationError("companion supervisor is not initialized")
        # Fix-round-6: the descriptor build is purely computational — the env
        # stays EMPTY here; settings-derived values, the manifest env overlay,
        # the bridge URL and the auth token materialize only in the post-fence
        # attach of ``_publish_registrations``.
        workdir = self._runtime_skill_dir or self._skill_dir or self._state_dir
        descriptor = CompanionDescriptor(
            skill_name=self._skill,
            name=clean_name,
            command=cmd,
            cwd=workdir,
            env={},
            ports=[int(port) for port in (spec.get("ports") or []) if str(port).isdigit()],
            restart_policy=str(spec.get("restart_policy") or "on_failure"),
            max_restarts=max(0, int(spec.get("max_restarts") or 5)),
        )
        # ABI-9: the spawn is deferred to publication; a refused/aborted
        # registration must never leave a running companion process behind.
        with _lock:
            self._require_open_locked()
            self._stage_companion_name_locked(clean_name)
            self._staged.companion_spawns.append(
                _StagedCompanionSpawn(name=clean_name, descriptor=descriptor, spec=dict(spec))
            )


    def _stage_companion_name_locked(self, name: str) -> None:
        if name not in self._staged.companion_names:
            self._staged.companion_names.append(name)

    def subscribe_event(self, topic: str, handler: Callable[[Dict[str, Any]], Any]) -> str:
        _reject_extension_child_side_effect("subscribe_event")
        self._require("subscribe_event")
        topic = str(topic or "").strip()
        if topic not in self._subscribe_events:
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} cannot subscribe to undeclared topic {topic!r}"
            )
        if topic not in VALID_EVENT_TOPICS:
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} declared unsupported event topic {topic!r}"
            )
        # ABI-9: the bus subscription is STAGED, not created — topic validation
        # and the returned sub_id belong to the call, the bus attach belongs to
        # publication. An event published before the snapshot swap therefore
        # never invokes the handler (pre-publication invisibility), and a
        # refused registration leaves nothing on the bus to clean up.
        sub_id = uuid.uuid4().hex
        wrapped = self._wrap_runtime_handler(handler, opaque_surface=("event", topic))
        wrapped.__dict__.pop("save_for_restart", None)  # ``functools.wraps`` copied it: only the guarded one is offered
        if callable(save := getattr(handler, "save_for_restart", None)) and "supervised_task" in self._permissions:
            wrapped.save_for_restart = self._restart_saver(save, topic)
        with _lock:
            self._require_open_locked()
            self._staged.event_subscriptions.append(
                _StagedEventSubscription(sub_id=sub_id, topic=topic, handler=wrapped)
            )
        return sub_id

    def _restart_saver(self, save: Callable[[Dict[str, Any]], Any], topic: str) -> Callable[[Dict[str, Any]], Any]:
        """A subscription's ``save_for_restart`` (``event_bus.saving_for_restart``) as this API runs a supervised task:
        dispatch disclosed, no per-skill execution lease, so a handler of the skill waiting on its network never holds
        it; nothing once unload has started. Offered only with the ``supervised_task`` permission."""
        async def save_for_restart(event: Dict[str, Any]) -> Any:
            with _lock:
                if self._runtime_closing or self._runtime_closed or self._skill in _unloading:
                    return None
            self._disclose_model_capable_dispatch("event", topic)
            result = save(event)
            return await result if inspect.isawaitable(result) else result
        return save_for_restart

    def send_ws_message(self, message_type: str, data: Dict[str, Any]) -> None:
        _reject_extension_child_side_effect("send_ws_message")
        if "ws_handler" not in self._permissions:
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} cannot 'ws_handler' "
                f"— manifest permissions={sorted(self._permissions)}"
            )
        short = _assert_ws_message_type(message_type)
        with _lock:
            if self._runtime_closing or self._runtime_closed or self._skill in _unloading:
                return
        if current_execution_mode() is ExecutionMode.OUT_OF_PROCESS:
            # Out-of-process: relay through the Host Service loopback bridge (identity
            # re-derived from the token, host-side re-namespacing). The relay touches
            # no shared host state, so it runs OUTSIDE _api_lock — a slow/unreachable
            # host must not block the lock on the loopback HTTP call.
            self._send_ws_message_via_host(short, dict(data or {}))
            return
        full = extension_surface_name(self._skill, short)
        payload = {"type": full, "data": dict(data or {}), "skill": self._skill}
        with self._api_lock:
            broadcaster = _ws_broadcaster
            if broadcaster is None:
                log.debug("extension %s dropped WS message %s: no broadcaster", self._skill, full)
                return
            try:
                broadcaster(payload)
            except Exception:
                log.warning("extension %s WS broadcast failed for %s", self._skill, full, exc_info=discloses_failure(self._skill))

    def _send_ws_message_via_host(self, short: str, data: Dict[str, Any]) -> None:
        """Best-effort WS push from an out-of-process child/companion via Host Service."""
        base_url = (os.environ.get("HOST_SERVICE_URL") or "").strip()
        token = (os.environ.get("HOST_SERVICE_TOKEN") or "").strip()
        if not base_url or not token:
            _record_ws_relay_failure("missing_transport")
            return
        body = json.dumps({"message_type": short, "data": data}).encode("utf-8")
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/ui/ws-message",
            data=body,
            method="POST",
            headers={"Content-Type": "application/json", "x-skill-token": token},
        )
        try:
            with open_url(request, timeout=2):
                return
        except urllib.error.HTTPError as exc:
            reason = "rate_limited" if exc.code == 429 else (
                "http_client_error" if 400 <= exc.code < 500 else
                "http_server_error" if 500 <= exc.code < 600 else "http_error")
            _record_ws_relay_failure(reason)
            try:
                exc.close()
            except OSError:
                pass
        except Exception:
            _record_ws_relay_failure("transport_error")

    def on_unload(self, callback: Callable[[], Any]) -> None:
        _reject_extension_child_side_effect("on_unload")
        if not callable(callback):
            raise ExtensionRegistrationError("on_unload callback must be callable")
        with _lock:
            if self._registration_closed or self._runtime_closing or self._runtime_closed or self._skill in _unloading:
                raise ExtensionRegistrationError(
                    f"skill {self._skill!r} cannot register unload callbacks after unload has started"
                )
            # Wrap so an out-of-process isolated-dep extension's cleanup runs with its
            # isolated deps on sys.path at child teardown (true OOP on_unload parity);
            # in-process no-dep extensions get the callback unchanged.
            self._staged.unload_callbacks.append(
                self._wrap_runtime_handler(callback, opaque_surface=("unload", "on_unload"))
            )

    def _close_registration(self) -> None:
        with _lock:
            self._registration_closed = True

    # --- ABI-9 atomic publication (stage -> validate -> swap) ---

    def _abort_registration(self) -> None:
        """Discard the staged snapshot.

        Nothing needs undoing: ABI-9 staging is purely computational, so an
        abandoned snapshot has no live side effect anywhere — that is the
        whole point of deferring the attach to publication.
        """
        self._close_registration()
        self._staged = _StagedRegistrations()

    def _staged_surface_conflicts_locked(self) -> list[str]:
        return [
            key
            for kind, live, _label in SURFACE_KINDS
            for key in getattr(self._staged, kind)
            if key in live
        ]

    def _publish_registrations(
        self,
        *,
        content_hash: Optional[str] = None,
        skill_dir: Optional[str] = None,
        import_root: Optional[str] = None,
        module: Any = None,
        require_live_generation: Optional[str] = None,
        repo_path: str | None = None, runtime_identity: str = "",
    ) -> list[str]:
        """Atomically publish the staged registration snapshot (ABI-9).

        validate -> SWAP -> attach under ONE registry-lock hold. The definitive
        unload/conflict validation runs FIRST, so a refused publication has
        produced no externally visible effect at all — no supervised runner, no
        companion process, no bus subscription. The validated snapshot then
        swaps into the process-wide registries as the authoritative bundle,
        stamped with a fresh generation digest, and only AFTER the swap do the
        deferred side effects attach — event-bus subscriptions, supervised
        runners, companion spawns — still inside the same critical section. A
        handler is therefore visible to the bus only for an already-published
        extension: a concurrent ``EventBus.publish()`` (which takes only the
        bus's own lock) landing between the validation and the attach cannot
        invoke a handler of a not-yet-published extension.

        A bundle may publish MORE than once (the OOP companion recovery path):
        a later publication mints a fresh digest and RE-STAMPS every
        already-published descriptor the bundle owns, so per-surface provenance
        never diverges from the bundle digest. Such a recovery publication is
        GENERATION-BOUND: it passes ``require_live_generation`` and is admitted
        only while the bundle it observed is STILL the live publication — a
        vanished bundle or a different generation raises a typed
        ``ExtensionStaleRecoveryError`` before any mutation (the whole companion
        env included — state dir, auth token and settings-derived values
        materialize only at the post-swap start, never during descriptor build), and
        recovery never creates a bundle, so a completed unload/reload cannot be
        resurrected.

        Every attachable effect is recorded on the published bundle at the swap
        (futures as they are created), so a failure while attaching leaves
        nothing orphaned: it is disclosed and raised into the caller's STANDARD
        dispose+unload path (``unload_extension`` reaps the bundle's surfaces,
        subscriptions, futures and companions). No concurrent unload or
        conflicting publication can interleave anywhere inside (both mutate only
        under this lock).
        """
        # The installation a fresh load comes from, read before the swap and bound to its generation: a consent bound
        # to one installation posts only to a publication loaded from it (``live_publication``).
        installation = _installation_of(self._drive_root, self._skill, skill_dir) if skill_dir is not None else None
        with _lock:
            try:
                self._require_open_locked()
                if require_live_generation is not None:
                    live_bundle = _extensions.get(self._skill)
                    live_generation = str(getattr(live_bundle, "generation_digest", "") or "")
                    if live_bundle is None or live_generation != str(require_live_generation):
                        raise ExtensionStaleRecoveryError(
                            f"skill {self._skill!r} recovery publication refused: "
                            f"observed generation {str(require_live_generation)!r} is not "
                            f"the live publication (live={live_generation!r}); "
                            "nothing was published"
                        )
                conflicts = self._staged_surface_conflicts_locked()
                if conflicts:
                    raise ExtensionRegistrationError(
                        f"surfaces {sorted(conflicts)!r} were registered concurrently; "
                        "publication refused"
                    )
            except Exception:
                self._staged = _StagedRegistrations()
                raise
            staged = self._staged
            bundle = _extensions.get(self._skill)
            if bundle is None:
                bundle = _ExtensionRegistrations()
                _extensions[self._skill] = bundle
            if content_hash is not None:
                bundle.content_hash = content_hash
            if skill_dir is not None:
                bundle.skill_dir = skill_dir
                bundle.installation = installation or ""
            if import_root is not None or content_hash is not None:
                bundle.import_root = import_root
                bundle.runtime_identity = runtime_identity or (pathlib.Path(import_root).name if import_root else "")
            bundle.plugin_api_generation = self._plugin_api_generation
            if self._loaded_skill is not None:
                bundle.loaded_skill = self._loaded_skill
                declaration = self._loaded_skill.manifest.context_snapshot
                bundle.context_snapshot = ({"path": declaration["path"], "state_dir": str(self._state_dir)}
                                           if declaration else None)
            digest = uuid.uuid4().hex
            bundle.generation_digest = digest
            self._published_generation = digest
            for kind, live, _label in SURFACE_KINDS:
                staged_map, bundle_keys = getattr(staged, kind), getattr(bundle, kind)
                stamp = kind in DISPATCH_SURFACE_KINDS
                if stamp:
                    # Staged-protocol restamp (ABI-9): a bundle may publish
                    # MORE than once (the server-side companion recovery path
                    # re-publishes onto live surfaces). Each publication mints
                    # ONE digest, so every ALREADY-published descriptor this
                    # bundle owns is re-stamped in the same lock hold — the
                    # per-surface provenance stamp and
                    # ``bundle.generation_digest`` can never diverge.
                    for key in bundle_keys:
                        published = live.get(key)
                        if isinstance(published, dict):
                            published["extension_generation"] = digest
                            published["content_hash"] = str(bundle.content_hash or "")
                            published["plugin_api_generation"] = self._plugin_api_generation
                for key, value in staged_map.items():
                    if stamp:
                        value["extension_generation"] = digest
                        value["content_hash"] = str(bundle.content_hash or "")
                        value["plugin_api_generation"] = self._plugin_api_generation
                    live[key] = value
                    bundle_keys.append(key)
            bundle.module_sources.update(staged.module_sources)
            bundle.widget_sources.update(staged.widget_sources)
            if staged.contributions is not None:
                bundle.contributions = staged.contributions
                bundle.contribution_problems = staged.contribution_problems
                bundle.host_sources = staged.host_sources
            bundle.unload_callbacks.extend(staged.unload_callbacks)
            # Recorded on the bundle BEFORE the attach below so a mid-attach
            # failure's unload reaps every effect (unsubscribing a
            # never-attached sub_id / stopping a never-spawned companion is a
            # no-op) — nothing can end up outside the bundle's reach.
            bundle.event_subscriptions.extend(sub.sub_id for sub in staged.event_subscriptions)
            for name in staged.companion_names:
                _record_companion_name(bundle, name)
            if self not in bundle.api_instances:
                bundle.api_instances.append(self)
            _load_failures.pop(self._skill, None)
            self._registration_closed = True
            self._staged = _StagedRegistrations()
            # ATTACH (post-swap, same lock hold): deferred side effects start
            # only against the already-published bundle — except the companion
            # PROCESSES, which start after the lock is released (below).
            companion_spawns = list(staged.companion_spawns)
            try:
                bus = get_global_event_bus()
                for sub in staged.event_subscriptions:
                    bus.subscribe(self._skill, sub.topic, sub.handler, sub_id=sub.sub_id)
                for spec in staged.supervised_tasks:
                    future = self._start_supervised_task(spec)
                    if future is not None:
                        bundle.supervised_futures.append(future)
                companion_supervisor = get_global_supervisor() if companion_spawns else None
                if companion_spawns and companion_supervisor is None:
                    raise ExtensionRegistrationError("companion supervisor is not initialized")
            except Exception:
                # Disclosure: the snapshot IS published; the raise routes the
                # caller into the standard dispose+unload path, which reaps
                # everything the bundle recorded above.
                log.warning(
                    "extension %s post-swap side effect failed; the published "
                    "bundle is disposed through the standard unload path",
                    self._skill, exc_info=discloses_failure(self._skill),
                )
                raise
        # Companion PROCESSES start OUTSIDE the registry lock (the pre-split
        # loader's shape): a spawn forks a child and probes its ports — seconds
        # under load — while every extension call serializes on ``_lock``, so
        # a spawn under it stalled the whole surface (the Telegram wedge). The
        # names are already on the bundle, so a start failure routes to the
        # same dispose+unload path as a mid-attach failure.
        started = []
        for spawn in companion_spawns:
            try:
                spawn.descriptor.skill_dir = bundle.skill_dir
                build_env = functools.partial(self._companion_env, spawn.spec)
                if self._loaded_skill is None:
                    spawn.descriptor.env = build_env(self._granted_upper)
                else:
                    spawn.descriptor.launch_scope = companion_launch_scope(self, bundle, build_env, repo_path)
                if not companion_supervisor.start(spawn.descriptor):  # workers did not stage a spawn
                    raise ExtensionRegistrationError(f"companion {spawn.descriptor.name!r} start was declined")
                started.append(spawn.name)
            except CompanionLaunchDeferred:
                continue  # queued for re-observation; this is not a failed attach
            except Exception:
                log.warning("extension %s companion %s failed to start; disposed through "
                            "the standard unload path", self._skill, spawn.descriptor.name, exc_info=discloses_failure(self._skill))
                raise
        return started

    def _close_runtime_access(self) -> None:
        with _lock:
            self._registration_closed = True
            self._runtime_closing = True
        with self._api_lock, _lock:
            self._runtime_closed = True

    # --- runtime access ---

    def log(self, level: str, message: str, **fields: Any) -> None:
        levels = {"debug": 10, "info": 20, "warning": 30, "error": 40}
        level_no = levels.get(str(level or "info").lower(), logging.INFO)
        log.log(level_no, "[ext %s] %s %s", self._skill, message, fields or "")

    def _readable_settings_keys(self, keys: Sequence[str], settings: Dict[str, Any]) -> list[str]:
        return readable_settings_keys(keys, settings, env_allow=self._env_allow, granted_upper=self._granted_upper)

    def _runtime_unloading(self) -> bool:
        with _lock:
            return self._runtime_closing or self._runtime_closed or self._skill in _unloading

    def get_settings(self, keys: Sequence[str]) -> Dict[str, Any]:
        return self._get_settings(keys)

    def _get_settings(self, keys: Sequence[str], *, validate=None) -> Dict[str, Any]:
        from ouroboros.realtime_credentials import session_settings

        with self._api_lock:
            if self._runtime_unloading():
                return {}
            if "read_settings" not in self._permissions:
                # Missing permission fails closed without leaking key presence.
                return {}
            scope = watch_settings_scope(self._state_dir, self._skill)
            document = self._current_settings() if scope is None else skill_settings(self._settings_reader, strict=True)
            if self._runtime_unloading():
                return {}
            if validate is not None:
                validate(document)
            settings = session_settings(self, document)
            if scope is not None:
                scope.require(settings)
            from ouroboros.telegram_owner_bot import hand_settings  # one bot, one local reader (its docstring)
            return hand_settings(self._skill, {key: settings[key] for key in self._readable_settings_keys(keys, document)
                                               if key in settings}, self._drive_root, claim=self._claim_bot_on_read)

    def _require_api_generation(self, method: str, minimum: str = "2.4") -> None:
        """2.4+ methods need a 2.x negotiation: every declared 2.x minimum negotiates the host's current 2.x, so
        in practice a field-less legacy (1.3) payload is the one refused them."""
        try:
            major, minor = (int(part) for part in self._plugin_api_generation.split(".", 1))
        except ValueError:
            major, minor = 0, 0
        if (major, minor) < tuple(int(part) for part in minimum.split(".")):
            raise ExtensionRegistrationError(
                f"{method} needs plugin_api \"{minimum}\"; skill {self._skill!r} negotiated "
                f"{self._plugin_api_generation}")

    def get_settings_state(self, keys: Sequence[str]) -> Dict[str, Any]:
        from ouroboros.realtime_credentials import session_settings

        self._require_api_generation("get_settings_state")
        closed: Dict[str, Any] = {"status": "access_closed", "values": {}, "missing": []}
        if not keys or not self._readable_settings_keys(keys, {}):
            # Nothing any document would let it read (an empty one only lacks custom secrets): only the access
            # answers, from the flag unload sets before it waits on anything, without the settings read or this
            # API's lock (a reader may hold it), so a per-request check is cheap.
            if self._runtime_unloading() or "read_settings" not in self._permissions:
                return closed
            return {"status": "ok", "values": {}, "missing": []}
        with self._api_lock:
            if self._runtime_unloading() or "read_settings" not in self._permissions:
                return closed
            try:
                document = skill_settings(self._settings_reader, strict=True)
            except SettingsDocumentUnknown:
                return closed if self._runtime_unloading() else {"status": "unknown", "values": {}, "missing": []}
            if self._runtime_unloading():
                return closed
            readable, settings = self._readable_settings_keys(keys, document), session_settings(self, document)
            if (scope := watch_settings_scope(self._state_dir, self._skill)) is not None:
                scope.require(settings)
            from ouroboros.telegram_owner_bot import hand_settings
            values = hand_settings(self._skill, {key: settings[key] for key in readable
                                                 if settings.get(key) is not None and str(settings.get(key)).strip() != ""},
                                   self._drive_root, claim=self._claim_bot_on_read)
            return {"status": "ok", "values": values, "missing": [key for key in readable if key not in values]}

    def get_stop_state(self) -> Dict[str, Any]:
        """The Stop of the tool call running in this context (contract: ``PluginAPI.get_stop_state``)."""
        self._require_api_generation("get_stop_state", "2.6")
        return call_stop_state(self._skill)

    def ask_model(self, messages: Sequence[Mapping[str, str]], *, max_tokens: Optional[int] = None,
                  timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """The model the owner bound to this call (contract: ``PluginAPI.ask_model``)."""
        return self._host_call("ask_model", {"messages": messages, "max_tokens": max_tokens,
                                             "timeout_sec": timeout_sec})

    def read_source(self, ref: str, *, start: int = 0, limit: Optional[int] = None) -> Dict[str, Any]:
        """One source of this call's work (contract: ``PluginAPI.read_source``)."""
        return self._host_call("read_source", {"ref": ref, "start": start, "limit": limit})

    def _host_call(self, op: str, args: Dict[str, Any]) -> Dict[str, Any]:
        from ouroboros.extension_routing import host_call

        try:
            self._require_api_generation(op, "2.8")
        except ExtensionRegistrationError as exc:
            raise HostCallError("not_permitted", str(exc)) from None
        return host_call(self._skill, self._permissions, op, args, closing=self._runtime_unloading())

    def _published_and_open(self) -> bool:
        """This API is still the open runtime of the live publication: unload and reload both end it."""
        with _lock:
            if self._runtime_closing or self._runtime_closed or self._skill in _unloading:
                return False
            bundle = _extensions.get(self._skill)
            return bundle is not None and self in bundle.api_instances

    def _refresh_admission(self) -> tuple[str, frozenset[str]]:
        """Why a refresh may not start this skill's companion now ("" when it may), and the grants it carries.

        Read under the skill's lifecycle lock, which saving On/Off, unload and reload also hold. Every reason
        the runtime state gives besides ``disabled`` and ``missing_grants`` reads ``not_desired``."""
        if not self._published_and_open():
            return "access_closed", frozenset()
        from ouroboros.extension_liveness import runtime_state_for_skill_name
        from ouroboros.skill_install_record import activation_blocks_setup

        if activation_blocks_setup(self._drive_root, self._skill):
            return "not_desired", frozenset()
        state = runtime_state_for_skill_name(self._skill, self._drive_root)
        if not state.get("desired_live"):
            reason = str(state.get("reason") or "")
            return (reason if reason in {"disabled", "missing_grants"} else "not_desired"), frozenset()
        if not state.get("loaded_matches_current"):
            return "not_desired", frozenset()
        granted = {str(key).strip().upper() for key in (state.get("grant_status") or {}).get("granted_keys") or []}
        return "", frozenset(self._granted_upper & granted)  # a revoked grant is gone at once; nothing is widened

    def _companion_env(self, spec, granted, *, spawn=True):
        settings = skill_settings(self._settings_reader, strict=True)
        # Settings comparison is read-only. Token minting belongs to the held launch of an admitted publication.
        digest = self._loaded_skill.content_hash if self._loaded_skill is not None else ""
        token = mint_skill_token(self._state_dir, self._skill, self._skill_dir, verified_hash=digest) if spawn else ""
        return companion_spawn_env(
            spec, token, env_allow=self._env_allow, granted_upper=granted,
            skill=self._skill, skill_dir=self._skill_dir, state_dir=self._state_dir, settings=settings,
            drive_root=self._drive_root)

    def refresh_companion_process(self, name: str, expected: Optional[Mapping[str, Any]] = None, *,
                                  only_if_differs: bool = False) -> str:
        _reject_extension_child_side_effect("refresh_companion_process")
        self._require_api_generation("refresh_companion_process")
        if "companion_process" not in self._permissions:
            raise ExtensionRegistrationError(
                f"skill {self._skill!r} cannot 'companion_process' — manifest permissions={sorted(self._permissions)}")
        clean_name = _assert_tool_name(name)
        spec = self._companion_specs.get(clean_name)
        if spec is None:
            raise ExtensionRegistrationError(
                f"companion {clean_name!r} is not declared in manifest.companion_processes")
        compare_keys = sorted({key for raw in self._env_allow for key in (raw, raw.upper())})
        if expected is not None and not isinstance(expected, Mapping):
            raise ExtensionRegistrationError("refresh_companion_process expected= maps settings keys to values")
        wanted = None if expected is None else {str(key): value for key, value in expected.items()}
        if wanted is not None and (stray := sorted(set(wanted) - set(compare_keys))):
            raise ExtensionRegistrationError(  # names only: a value never enters an error
                f"refresh_companion_process expected= names {stray}, not env_from_settings of {self._skill!r}")
        if only_if_differs and (wanted is None or any(raw not in wanted and raw.upper() not in wanted
                                                      for raw in self._env_allow)):
            raise ExtensionRegistrationError(
                "refresh_companion_process only_if_differs= needs expected= naming every env_from_settings key")
        import asyncio

        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise ExtensionRegistrationError("refresh_companion_process blocks; call it off the event loop")
        if not is_server_process():
            return "not_server"
        supervisor = get_global_supervisor()
        if supervisor is None:
            return "no_supervisor"
        if not self._published_and_open():
            return "access_closed"
        if blocker := supervisor.refresh_blocker(self._skill, clean_name, wanted if only_if_differs else None):
            return blocker  # nothing to apply settings to yet, a retained process, or one carrying the caller's read
        # The skill's lifecycle lock, where Off and unload persist, holds the admission before the stop and the
        # final one with the spawn; the stop holds no lock, so an owner's Off never waits for it.
        lifecycle, admitted = _lifecycle_lock_for(self._skill), {"refusal": "", "granted": frozenset()}

        def admit() -> bool:
            admitted["refusal"], admitted["granted"] = self._refresh_admission()
            return not admitted["refusal"]

        with lifecycle:
            if not admit():
                return admitted["refusal"]

        def build_env() -> Dict[str, str]:
            return self._companion_env(spec, admitted["granted"], spawn=self._loaded_skill is None)

        try:
            outcome = supervisor.refresh(self._skill, clean_name, build_env, compare_keys=compare_keys,
                                         still_valid=admit, admission=lifecycle, expected=wanted)
        except SettingsDocumentUnknown:
            return "settings_unknown"
        return admitted["refusal"] if outcome == "refused" else outcome

    def get_state_dir(self) -> str:
        return str(self._state_dir)

    def skill_job_dir(self, job_id: str) -> pathlib.Path:
        raw = str(job_id or "").strip()
        safe = "".join(
            ch if ch.isalnum() or ch in "-_." else "_"
            for ch in raw
        ).strip("._")
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
        prefix = (safe or "_job")[:55].rstrip("._-") or "_job"
        safe = f"{prefix}-{digest}"
        root = self._state_dir / "jobs" / safe
        for child in ("assets", "output", "tmp"):
            (root / child).mkdir(parents=True, exist_ok=True)
        return root

    def get_skill_token(self) -> SkillToken:
        return SkillToken(mint_skill_token(self._state_dir, self._skill, self._skill_dir),
                          skill=self._skill, state_dir=self._state_dir)

    def read_memory(self, operation: str, parameters: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """``memory_reader.read_memory`` over this host's data root (``drive_root``), never a payload-named path;
        refused once unload began, like every runtime read here, and inside a model router's call, which reads its
        work only through ``read_source`` under the owner's grant (``extension_routing.router_call_bound``)."""
        from ouroboros.extension_routing import router_call_bound

        with _lock:
            if self._runtime_closing or self._runtime_closed or self._skill in _unloading:
                raise MemoryReadError("unavailable", f"skill {self._skill!r} is unloading")
        if router_call_bound():
            raise MemoryReadError("unavailable", "a model router reads its work through read_source, not read_memory")
        from ouroboros.memory_reader import read_memory  # the memory owners load only when a skill reads

        return read_memory(self._drive_root, operation, parameters)

    def get_runtime_info(self) -> RuntimeInfo:
        """Return the PluginAPI runtime-info snapshot without manifest I/O."""
        try:
            from ouroboros.config import DATA_DIR, get_runtime_mode
            runtime_mode, data_dir = get_runtime_mode(), str(DATA_DIR)
        except Exception:
            runtime_mode, data_dir = "advanced", ""
        try:
            from ouroboros import get_version
            app_version = str(get_version())
        except Exception:
            app_version = ""
        try:
            from ouroboros.config import AGENT_SERVER_PORT, resolve_port_file
            try:
                # The live port file of the hosting root wins over the configured default:
                # a server that started on a fallback port must still be reachable here.
                live_port = int(resolve_port_file(hosting_data_dir=self._drive_root).read_text(encoding="utf-8").strip())
            except Exception:
                live_port = 0
            server_port = live_port if live_port > 0 else int(AGENT_SERVER_PORT)
        except Exception:
            server_port = 0
        mode = current_execution_mode()
        return {
            "runtime_mode": runtime_mode,
            "app_version": app_version,
            "data_dir": data_dir,
            "skill_dir": str(self._skill_dir or ""),
            "state_dir": str(self._state_dir),
            "server_port": server_port,
            # Capability negotiation: an extension can branch on its execution mode
            # instead of calling an unavailable capability and aborting register().
            "execution_mode": mode.value,
            "capabilities": sorted(available_capabilities(mode)),
            # ABI-1: the generation NEGOTIATED for this extension (LEGACY for
            # grandfathered field-less payloads), not the host's own version.
            "plugin_api_version": self._plugin_api_generation,
        }


class StalePublicationError(RuntimeError):
    """A write bound to a publication that is no longer its skill's live one: nothing was written."""


def readable_settings_keys(keys: Sequence[str], settings: Dict[str, Any], *, env_allow: Iterable[str],
                           granted_upper: Iterable[str]) -> list[str]:
    """The settings keys a request may see in ``settings``, the document its values come from: allowlisted,
    and a core key, or a custom secret that document holds, only with its owner grant. One rule for a skill's
    ``get_settings``/``get_settings_state`` and the settings a watch pins (``watch_reader``)."""
    env_allow = frozenset(env_allow)
    env_allow_upper, granted_upper = frozenset(k.upper() for k in env_allow), frozenset(granted_upper)
    protected_upper = {k.upper() for k in FORBIDDEN_SKILL_SETTINGS}
    protected_upper.update(requested_core_setting_keys(list(env_allow), settings))
    readable: list[str] = []
    for raw_key in keys or ():
        key = str(raw_key).strip()
        canonical = key.upper()
        if not key:
            continue
        if canonical in protected_upper and canonical not in granted_upper:
            # Do not reveal forbidden/core key presence without a grant.
            continue
        if key not in env_allow and canonical not in env_allow_upper:
            continue
        settings_key = canonical if canonical in protected_upper else key
        if settings_key not in readable:
            readable.append(settings_key)
    return readable


def readable_settings_pin(manifest: Any, grants: Dict[str, Any], document: Dict[str, Any] | None = None) -> WatchSettings:
    """Pin exactly what the skill's PluginAPI reads: its readable keys and their values in the effective document
    (``skill_settings`` unless the caller holds the ``document`` it judges). An isolated child reads that same document
    through the operator settings its dispatch forwards (``_operator_settings_for_child`` in the filtered private
    payload), which stand in only where the document leaves a key unset, so a document save during a long call still
    reaches its next read."""
    declared, keys = list(manifest.env_from_settings or []), ()
    if declared and "read_settings" in {str(item).strip() for item in manifest.permissions or []}:
        document = skill_settings(strict=True) if document is None else document
        keys = tuple(readable_settings_keys(declared, document, env_allow=declared, granted_upper=[
            str(key).strip().upper() for key in grants.get("granted_keys") or []]))
    return WatchSettings(keys, WatchSettings.fingerprint(keys, document or {}))


def commit_while_published(api: Any, commit: Callable[[], Any]) -> Any:
    """Run ``commit`` only while ``api``'s own publication is still its skill's live one, inside the registry lock that
    every publication, reinstall and unload mutates under (``_lock``): no successor can be published between the check
    and the write. A handler captured from a retired publication so never writes the state its successor reads by the
    same skill name (``get_state_dir``); ``StalePublicationError`` is raised and ``commit`` is not called.

    ``commit`` is one short local write (a rename): never an await, network I/O or another lock wait. Lock order is
    the caller's own file lock first, then this one; nothing holding ``_lock`` waits for a skill's lock (unload
    callbacks run after it is released). An API this process did not publish in-process (a child process, a test
    double) has no publication here to compare and commits as before."""
    if not isinstance(api, PluginAPIImpl) or current_execution_mode() is not ExecutionMode.IN_PROCESS:
        return commit()
    with _lock:
        bundle = _extensions.get(api._skill)
        if (api._runtime_closing or api._runtime_closed or api._skill in _unloading or bundle is None
                or not api._published_generation or str(bundle.generation_digest or "") != api._published_generation):
            raise StalePublicationError(f"skill {api._skill!r}: publication is no longer live; nothing was written")
        return commit()

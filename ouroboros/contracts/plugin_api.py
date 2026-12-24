"""Frozen PluginAPI contract for extension skills.

``plugin.py`` exposes ``register(api: PluginAPI)`` and may use only this ABI.
Signature or permission tightening requires a schema/version bump; additive
optional methods are allowed when documented here and pinned by contract tests.
Registrations are declarative and are torn down when a skill unloads.
"""

from __future__ import annotations

import enum
import hashlib
import inspect
import json
import pathlib
import re
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, TypedDict, runtime_checkable

from ouroboros.contracts.live_conversation import CallTool, LiveConfig, SessionFactory
from ouroboros.contracts.realtime import ProviderCatalog, RealtimeRoute
from ouroboros.contracts.skill_manifest import VALID_SKILL_PERMISSIONS
from ouroboros.skill_token import SkillToken

# 2.0 (ABI 7.0): manifest-negotiated generations. A payload declares the
# ``plugin_api`` manifest field (major strict, minor = minimum); a payload
# WITHOUT the field binds against the LEGACY generation by construction and
# keeps loading on its existing hash-bound review PASS (grandfather), but is
# refused a NEW PASS at issuance (``extension_new_pass_admission_error``).
# 2.0 absorbs 1.4's presence capability (reviewed transport skills may submit
# authenticated non-owner presence events through the Host Service ceiling).
# 2.1: target memory reader and branch realtime registration (independent additions).
# 2.2: conversation frames declare their initial ordinary tool schemas.
# 2.3: additive union of memory reading and realtime/conversation registration.
# 2.4: settings state (value/missing/unknown) and a settings refresh of a declared companion; every declared
#      2.x minimum negotiates them, a field-less legacy payload is refused them.
# 2.5: no method changes; a connector's tool declarations may name exact target groups (``touches``,
#      tool_effects.py). A payload using them declares at least 2.5, so an older host refuses it before import.
# 2.6: the running tool call's Stop (``get_stop_state``), read-only in both execution modes; a field-less legacy
#      payload is refused it. A payload relying on it declares 2.6, so an older host refuses it before import.
# 2.7: no method changes; a place-bound finish is a record wherever its connector declares a message door (owner 21.11,
#      1A). A connector that stops following work for finals declares 2.7, so an older host refuses it before import.
# 2.8: model routing and host model/source calls: ``register_model_router``
#      (``model_router``) and, inside a bound tool or router call, ``ask_model`` (``ask_model``) and ``read_source``
#      (``read_sources``) through the host, which keeps the keys, the payment, Stop and the recipient check.
# 2.9: no method changes; the host reads a top-level ``web_search_provider`` block (a built-in web_search Source) and
#      keeps the tool of that name out of every tool list. A payload that must still load on an older host declares an
#      older minimum and registers that tool only when ``get_runtime_info`` reports 2.9 or later.
PLUGIN_API_VERSION = "2.9"
# The generation an extension WITHOUT the manifest field binds against —
# "absent ≡ 1.3 by construction" (owner-ratified §6.1-Δ; deliberately NOT 1.4).
LEGACY_PLUGIN_API_GENERATION = "1.3"


# Core settings keys require grants for the exact payload digest; editing files does not issue a new grant.
FORBIDDEN_SKILL_SETTINGS: frozenset[str] = frozenset({
    "OPENROUTER_API_KEY", "OPENAI_API_KEY", "OPENAI_COMPATIBLE_API_KEY",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY", "GIGACHAT_CREDENTIALS", "GIGACHAT_PASSWORD",
    "ANTHROPIC_API_KEY", "MINIMAX_API_KEY", "DEEPSEEK_API_KEY", "ZAI_API_KEY", "AIMLAPI_API_KEY",
    "GITHUB_TOKEN",
    "OUROBOROS_NETWORK_PASSWORD", "OUROBOROS_CONNECTIONS",
})


# Single carrier (ABI-1): ``skill_manifest.VALID_SKILL_PERMISSIONS`` is the
# one permission vocabulary; the extension contract re-derives it so the two
# can never drift again (the historical iframe_raw desync).
VALID_EXTENSION_PERMISSIONS: frozenset[str] = VALID_SKILL_PERMISSIONS

VALID_EXTENSION_ROUTE_METHODS: frozenset[str] = frozenset({"GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"})


class ExecutionMode(enum.Enum):
    """Where an extension's ``register()`` and handlers execute.

    ``OUT_OF_PROCESS`` is the short-lived, per-call child used for isolated-dep /
    native-marker extensions (``OUROBOROS_EXTENSION_PROCESS_CHILD == "1"``). Such a
    child cannot host a persistent in-process subscription, asyncio task or
    realtime provider. A manifest-declared ``companion_process``
    (host-spawned and supervised) is the supported alternative for long-running
    work and host-event subscription.
    """

    IN_PROCESS = "in_process"
    OUT_OF_PROCESS = "out_of_process"


# PluginAPI side-effect/registration methods governed by the execution-mode matrix.
# Kept in lockstep with the guarded/cataloged surface in extension_loader; the union
# of this set and ALWAYS_AVAILABLE_CAPABILITIES must cover the whole PluginAPI
# surface (pinned by tests/test_oop_extension_parity.py) so a new method cannot be
# added without classifying its out-of-process availability.
MATRIX_CAPABILITIES: frozenset[str] = frozenset({
    "register_tool", "register_route", "register_ws_handler", "register_ui_tab",
    "register_settings_section", "send_ws_message", "register_companion_process",
    "register_supervised_task", "subscribe_event", "on_unload", "register_realtime_provider", "register_live_conversation",
    "refresh_companion_process", "register_model_router",
})

# Runtime-access/introspection methods always available in every execution mode
# (the complement of MATRIX_CAPABILITIES over the PluginAPI surface).
ALWAYS_AVAILABLE_CAPABILITIES: frozenset[str] = frozenset({
    "log", "get_settings", "get_state_dir", "skill_job_dir",
    "get_skill_token", "get_runtime_info", "read_memory", "get_settings_state", "get_stop_state",
    "ask_model", "read_source",
})

# Capabilities a short-lived OUT_OF_PROCESS child cannot use directly: a persistent
# host-event subscription, in-process supervised task and realtime provider have
# no lifetime in a per-call child. Long-running general work and host events can
# use a companion_process; realtime providers and the live conversation feature are in-process only.
OUT_OF_PROCESS_UNAVAILABLE_CAPABILITIES: frozenset[str] = frozenset({
    "subscribe_event",
    "register_supervised_task",
    "register_realtime_provider", "register_live_conversation",
    "refresh_companion_process",
})


def capability_available(capability: str, mode: ExecutionMode) -> bool:
    """Return whether a PluginAPI capability may be used in ``mode``."""
    if mode is ExecutionMode.OUT_OF_PROCESS:
        return capability not in OUT_OF_PROCESS_UNAVAILABLE_CAPABILITIES
    return True


def available_capabilities(mode: ExecutionMode) -> frozenset[str]:
    """Return the matrix capabilities available in ``mode`` (for negotiation)."""
    return frozenset(c for c in MATRIX_CAPABILITIES if capability_available(c, mode))


class RuntimeInfo(TypedDict):
    """Frozen read-only runtime snapshot returned by ``get_runtime_info``.

    Additive only within a PluginAPI generation; the key set is part of the
    versioned surface fingerprint below, so a silent shape change without a
    version bump fails closed.
    """

    runtime_mode: str
    app_version: str
    data_dir: str
    skill_dir: str
    state_dir: str
    server_port: int
    execution_mode: str
    capabilities: List[str]
    # Negotiated generation served to THIS extension (LEGACY for grandfathered
    # field-less payloads), not merely the host's own PLUGIN_API_VERSION.
    plugin_api_version: str


# --- ABI-1: manifest negotiation, surface fingerprints, admission ---

_PLUGIN_API_VERSION_RE = re.compile(r"^([0-9]{1,4})\.([0-9]{1,4})$")


@dataclass(frozen=True)
class PluginAPINegotiation:
    """Typed outcome of negotiating one manifest against this host."""

    ok: bool
    generation: str
    declared: bool
    capabilities: tuple[str, ...] = ()
    error: str = ""


def manifest_plugin_api_field(manifest: Any) -> Optional[Dict[str, Any]]:
    """Return the normalized manifest ``plugin_api`` mapping, or None (absent)."""
    raw = getattr(manifest, "plugin_api", None)
    return raw if isinstance(raw, dict) else None


def api_generation(manifest: Any) -> str:
    """The PluginAPI generation a payload binds against: the declared manifest
    field, or — absent ≡ by construction — ``LEGACY_PLUGIN_API_GENERATION``."""
    field = manifest_plugin_api_field(manifest)
    if field is None:
        return LEGACY_PLUGIN_API_GENERATION
    return str(field.get("version") or "").strip() or LEGACY_PLUGIN_API_GENERATION


def plugin_api_surface_fingerprint() -> str:
    """Canonical digest of the live versioned PluginAPI surface.

    The digest covers what an extension author can actually collide with: each
    public method's NAME **and full signature text**, and each ``RuntimeInfo``
    key **and its annotation**. Names and keys alone were not the surface this
    module's header promises — reordering a parameter, dropping a default,
    tightening ``Sequence[str]`` to ``list[str]`` or turning ``server_port``
    from ``int`` into ``str`` all break a reviewed ``register()`` while leaving
    the recorded digest byte-identical, which is the one thing the
    fail-closed-both-directions contract below is supposed to make impossible.

    ``from __future__ import annotations`` is active here, so both halves are
    the SOURCE text of the annotation (``ForwardRef.__forward_arg__`` for the
    TypedDict, the stringified annotations inside ``str(signature)``): stable
    across interpreter versions, and exactly what a reviewer reads.
    """
    methods = sorted(
        m for m in dir(PluginAPI)
        if not m.startswith("_") and callable(getattr(PluginAPI, m, None))
    )
    payload = json.dumps({
        "version": PLUGIN_API_VERSION,
        "methods": {m: str(inspect.signature(getattr(PluginAPI, m))) for m in methods},
        "matrix": sorted(MATRIX_CAPABILITIES),
        "always": sorted(ALWAYS_AVAILABLE_CAPABILITIES),
        "out_of_process_unavailable": sorted(OUT_OF_PROCESS_UNAVAILABLE_CAPABILITIES),
        "runtime_info": {
            key: getattr(annotation, "__forward_arg__", None) or str(annotation)
            for key, annotation in RuntimeInfo.__annotations__.items()
        },
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# Fingerprint of the contract surface, keyed BY VERSION — fail-closed in both
# directions: a declared version missing from this table is refused, and a
# live surface that no longer matches its own version's fingerprint (a shape
# change without a version bump) refuses negotiation until the version is
# bumped and the new fingerprint recorded here.
PLUGIN_API_SURFACE_FINGERPRINTS: Dict[str, str] = {
    "2.9": "a28c6cab0249fb9b96b0c924ab1be0affcf6af94b7e85b87d8db6552236b273e",
    "2.8": "84fb3f85982f4a166880bafd485ae6ecb29d2072374b0e58939376746bf2bcde",
    "2.7": "6c8caf340396e1e1f091a54a401c846c19635cc45156c8d20a91712f667996cc",
    "2.6": "0f47e50817ed993991d5cf163af8bbc4de737d454fdb8f09eb962ed6bf2cf8fa",
    "2.5": "b1539cbdb03a6b4d05111f645c94f9de32c3113b36be68d21fd6cc8d809a5a52",
    "2.4": "c472950639f4467a21f4407d9416871e8f744f27392f1a8d5f711ade39579d7c",
    "2.3": "bd1062f96b99607b4651ba319e74f9620a5bae08ad1aa0d5dcb106d8ad542d12",
    "2.2": "46ee2d134ca3c3957adef9366b326b97a84abaae757e8e9d18030a7838329506",
    "2.0": "03fabdf4334e6b2bde217b4cb83a80faaebc773ddce870546dd2108b75de17ca",
    "2.1": "7e288212fd5bcaaa5de961bde9180ca8669e45c00bbfa8d59ffbccccf9442cdb",
}


def negotiate_plugin_api(
    manifest: Any,
    *,
    mode: ExecutionMode = ExecutionMode.IN_PROCESS,
) -> PluginAPINegotiation:
    """Negotiate one manifest against this host's PluginAPI (full contract).

    Absent field -> the LEGACY generation loads (the grandfather's teeth live
    at NEW-PASS issuance, not here). A declared field is held to the full
    contract: exact ``major.minor`` shape, major strictly equal, declared
    minor as the required MINIMUM, the version present in the fingerprint
    table, and every requested capability inside the closed set and available
    in the actual execution mode. Refusals are typed and educational.
    """
    live = plugin_api_surface_fingerprint()
    recorded = PLUGIN_API_SURFACE_FINGERPRINTS.get(PLUGIN_API_VERSION)
    if recorded != live:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"host PluginAPI surface drifted from its recorded {PLUGIN_API_VERSION} "
                "fingerprint (a surface change without a version bump); refusing to "
                "negotiate until the version is bumped and the fingerprint re-recorded"
            ),
        )
    field = manifest_plugin_api_field(manifest)
    if field is None:
        return PluginAPINegotiation(ok=True, generation=LEGACY_PLUGIN_API_GENERATION, declared=False)
    declared_version = str(field.get("version") or "").strip()
    match = _PLUGIN_API_VERSION_RE.match(declared_version)
    if match is None:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api version {declared_version!r} is not 'major.minor' "
                f"(declare e.g. plugin_api: \"{PLUGIN_API_VERSION}\")"
            ),
        )
    host_major, host_minor = (int(part) for part in PLUGIN_API_VERSION.split("."))
    major, minor = int(match.group(1)), int(match.group(2))
    if major != host_major:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api major {major} does not match this host's PluginAPI "
                f"{PLUGIN_API_VERSION} (major is strict). Pre-2.0 payloads must OMIT "
                "the field (they load grandfathered on an existing review PASS); new "
                f"payloads declare plugin_api: \"{PLUGIN_API_VERSION}\""
            ),
        )
    if minor > host_minor:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api {declared_version} requires minimum minor {minor}, but "
                f"this host serves PluginAPI {PLUGIN_API_VERSION}; upgrade Ouroboros "
                "or lower the declared minimum"
            ),
        )
    if declared_version not in PLUGIN_API_SURFACE_FINGERPRINTS:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api {declared_version} has no recorded surface fingerprint "
                f"on this host (known: {sorted(PLUGIN_API_SURFACE_FINGERPRINTS)}); "
                "refusing an unverifiable generation"
            ),
        )
    closed_set = MATRIX_CAPABILITIES | ALWAYS_AVAILABLE_CAPABILITIES
    requested = tuple(
        str(item).strip() for item in (field.get("capabilities") or []) if str(item).strip()
    )
    unknown = sorted(set(requested) - closed_set)
    if unknown:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api requests unknown capabilities {unknown}; the closed "
                f"capability set is {sorted(closed_set)}"
            ),
        )
    unavailable = sorted(
        cap for cap in requested
        if cap in MATRIX_CAPABILITIES and not capability_available(cap, mode)
    )
    if unavailable:
        return PluginAPINegotiation(
            ok=False, generation="", declared=True,
            error=(
                f"plugin_api requires capabilities {unavailable} that are not "
                f"available {mode.value}; declare a manifest companion_process for "
                "long-running work and host-event subscription"
            ),
        )
    return PluginAPINegotiation(
        ok=True, generation=PLUGIN_API_VERSION, declared=True, capabilities=requested,
    )


def extension_new_pass_admission_error(manifest: Any) -> str:
    """Admission predicate for ISSUING a NEW executable review PASS (ABI-1).

    Common to every PASS-minting path (LLM review, owner attestation, native
    seed trust) and deliberately OUTSIDE the deterministic preflight: a
    ``type: extension`` payload without the ``plugin_api`` manifest field is
    refused a NEW PASS (its existing hash-bound PASS keeps loading —
    grandfather), and a declared field must negotiate cleanly. Returns the
    typed refusal, or "" when admissible.
    """
    if manifest is None or not str(getattr(manifest, "type", "") or "") == "extension":
        return ""
    if manifest_plugin_api_field(manifest) is None:
        return (
            "extension manifest declares no plugin_api field; new review PASSes "
            f"require plugin_api: \"{PLUGIN_API_VERSION}\" (an already-reviewed "
            "payload keeps loading on its existing hash-bound PASS)"
        )
    negotiation = negotiate_plugin_api(manifest)
    if not negotiation.ok:
        return negotiation.error
    return ""


@runtime_checkable
class PluginAPI(Protocol):
    """Runtime-checkable ABI exposed to each extension's ``register(api)``."""

    # registration

    def register_realtime_provider(
        self,
        name: str,
        *,
        route: RealtimeRoute,
        session: SessionFactory,
        catalog: ProviderCatalog,
    ) -> None:
        """Register an in-process realtime voice provider as ``<skill>:<name>``.

        Requires ``realtime_provider``. ``session(selected, options, *, observe)``
        returns a duplex LiveSession (contracts/live_conversation.py) over the
        host-selected input; it speaks the provider's wire and reports each
        response's usage in host axes (``USAGE_AXES``). ``route`` declares the
        accounting provider, endpoint and model prefix; ``catalog`` the models,
        voices, honoured call settings, credential setting names and each model's
        route facts. Selection, fitting, tools, history, spending and Stop remain
        host-owned.
        """
        ...

    def register_live_conversation(self, name: str, handler: Callable[..., Awaitable[Any]],
                                   *, configure: Callable[[], LiveConfig],
                                   call_tools: Sequence[CallTool] = (), initial_tools: Sequence[str] = ()) -> None:
        """Register the Live Conversation feature. Requires live_conversation, in-process.

        ``configure()`` returns the owner's LiveConfig for the next call;
        ``handler(host)`` runs an admitted call over its LiveHost port.
        ``call_tools`` exist only inside this feature's calls. ``initial_tools``
        names ordinary permitted schemas the feature's frame needs from its first send.
        Residency grants no additional authority. No serializable
        request grants the port.
        """
        ...

    def register_model_router(self, name: str, handler: Callable[[Dict[str, Any]], Optional[Dict[str, Any]]], *,
                              title: str, description: str = "", timeout_sec: int = 30) -> None:
        """Register a model router as ``<skill>:<name>`` (2.8). Requires ``model_router``; both execution modes.

        ``handler(request)`` is synchronous. It answers the host's ``ouroboros.model_route/1`` request
        (``contracts/model_routing.py``: the work, its conversation, decisions, the offered ``options`` and the
        ``default``, as far as the owner's routing policy lets the router read) with ``{"option": <offered id>,
        "reason": <short text>}``, or ``None`` to abstain. It runs only while the owner's routing policy names this
        router, inside that work's admission and Stop, for at most ``timeout_sec`` (1-300 s) and never past the
        work's own deadline. Inside it ``ask_model`` asks the policy's evaluator model, ``read_source`` reads
        further pages of the request's refs and ``read_memory`` is ``unavailable``. ``None`` lets the host take the
        request's ``default``. An option that is not offered and available, an exception or a late answer is refused,
        and which model runs then is the host's decision. ``title`` and ``description`` name the router in Settings.
        """
        ...

    def register_tool(
        self,
        name: str,
        handler: Callable[..., str] | Callable[..., Awaitable[str]],
        *,
        description: str,
        schema: Dict[str, Any],
        timeout_sec: int = 60,
    ) -> None:
        """Register a namespaced tool.

        ``name`` is alphanumeric/underscore and <=24 chars. Handlers may be sync
        or async; async handlers run on a helper-thread event loop with timeout.
        A JSON result may carry ``observed_effect: true`` only after the producer
        observed an executed external effect. Proposals, reads and unconfirmed
        requests omit it. The host retains the exact receipt for result review;
        this fact proves neither goal success nor permission for another action.
        """
        ...

    def register_route(
        self,
        path: str,
        handler: Callable[..., Any],
        *,
        methods: Sequence[str] = ("GET",),
    ) -> None:
        """Register ``/api/extensions/<skill>/<path>`` for allowed methods.

        The host owns GET/HEAD for the exact paths ``manifest`` and
        ``settings_section`` and for everything under ``module/`` in that
        namespace, so a skill route registered there is shadowed for GET/HEAD
        (POST and the other methods still reach the skill); use another path.
        """
        ...

    def register_ws_handler(
        self,
        message_type: str,
        handler: Callable[..., Awaitable[Any]] | Callable[..., Any],
    ) -> None:
        """Register a namespaced WS handler; message_type follows tool-name limits."""
        ...

    def register_ui_tab(
        self,
        tab_id: str,
        title: str,
        *,
        icon: str = "extension",
        render: Dict[str, Any] | None = None,
    ) -> None:
        """Register a Widgets-page UI declaration.

        ``render`` is host-owned declarative UI, iframe, or a reviewed sandboxed
        module served only for a live tab and bridged to this skill's route prefix.
        Same-origin SPA modules are outside this contract.

        A module may declare ``render.appearance`` as ``host``, ``independent`` or
        ``fixed`` for author/reviewer intent. The declaration does not style the
        frame or gate legacy payloads: a module that wants the resolved host
        palette opts into ``OuroborosWidget.onTheme(callback)``. Declarative
        widgets already inherit host appearance; route iframes have no bridge.

        ``render.start`` declares the card's launch policy: ``"auto"`` starts when
        the Widgets page is shown and stops when the owner leaves; ``"manual"``
        shows a Start button and leaving the page is an ordered Stop; ``"retain"``
        starts on the first Widgets visit and keeps running while the owner is on
        other pages until Stop, skill disable/unload/delete, app reload, or closing
        Ouroboros — it never outlives the window; a same-SHA server reconnect keeps
        a retained frame whose skill is live again with the same revision, while a
        changed revision is re-mounted at once when Widgets is visible and at the
        next Widgets entry while it is hidden. Defaults:
        ``module``/``iframe`` → ``"manual"``; ``declarative`` → ``"auto"`` and
        accepts nothing else. The validator
        (``ouroboros/extension_ui_validation.py::WIDGET_START_MODES``) is the SSOT
        and fills the default into the stored declaration; the owner's per-card
        override (``ui_preferences.widget_start_mode``) always wins.
        """
        ...

    def send_ws_message(self, message_type: str, data: Dict[str, Any]) -> None:
        """Best-effort broadcast of a namespaced extension WS event."""
        ...

    def register_settings_section(
        self,
        section_id: str,
        title: str,
        *,
        schema: Dict[str, Any],
    ) -> None:
        """Register a host-rendered Settings panel (no extension JS); requires the ``widget`` permission."""
        ...

    def register_supervised_task(
        self,
        name: str,
        factory: Callable[[], Awaitable[None]],
        *,
        restart_policy: str = "on_failure",
        max_restarts: int = 5,
        backoff_seconds: float = 2.0,
    ) -> None:
        """Register an enabled-state-bound in-process asyncio task."""
        ...

    def register_companion_process(
        self,
        name: str,
    ) -> None:
        """Register a companion subprocess declared in the reviewed manifest."""
        ...

    def refresh_companion_process(self, name: str, expected: Optional[Mapping[str, Any]] = None, *,
                                  only_if_differs: bool = False) -> str:
        """Apply saved settings to one companion this skill registered (2.4, server process, off the event loop).

        Blocking for the old process's stop (up to about 6 s) and one spawn. Only the companion's
        ``env_from_settings`` values decide: ``unchanged`` changes nothing, nor does ``not_running`` (a crash left
        none running: restarting is the crash monitor's); otherwise the old process's death is observed, the
        environment is built from the settings as they read then, and the companion starts again
        (``restarted``/``started``). One a refresh stopped and could not replace is started by the next, even
        when Settings read as before. ``expected`` binds those four to the caller's own read: the
        ``env_from_settings`` values it read, named as ``get_settings_state`` names them (empty means missing;
        another key raises ``ExtensionRegistrationError``). When the environment kept or started carries others,
        Settings changed after that read: ``settings_changed`` (the newer values are the ones applied; read again).
        With ``only_if_differs`` (``expected`` naming every ``env_from_settings`` key), a companion that already
        carries those values answers ``unchanged`` or ``not_running`` from memory, with no Settings read or token
        mint, so a skill can confirm at each of its reads that a companion started elsewhere (recovery) still
        carries them. ``retained``/``stop_unconfirmed`` never start a second copy; ``settings_unknown``
        (unreadable settings) starts nothing, keeping a process this refresh has not stopped yet. Disable, a
        revoked grant, unload/reload and Panic win, also when saved during the stop: ``disabled``,
        ``missing_grants``, ``not_desired`` (any other reason the skill may not run), ``access_closed``,
        ``panic``. ``not_server``/``no_supervisor``: no supervisor here, nothing to apply. Worth asking again
        later: ``not_started`` (not spawned yet), ``retained``, ``stop_unconfirmed``, ``settings_unknown``,
        ``settings_changed``. A spawn the system refuses raises ``OSError``. Restart budgets are not reset.
        """
        ...

    def subscribe_event(
        self,
        topic: str,
        handler: Callable[[Dict[str, Any]], Awaitable[None] | None],
    ) -> str:
        """Subscribe to a manifest-declared event; unload removes subscriptions."""
        ...

    def get_skill_token(self) -> SkillToken:
        """Return the opaque Host Service API token for this skill."""
        ...

    def on_unload(self, callback: Callable[[], Any]) -> None:
        """Register fast, idempotent best-effort cleanup on skill unload."""
        ...

    # runtime access

    def log(self, level: str, message: str, **fields: Any) -> None:
        """Structured log. ``level`` one of ``debug``/``info``/``warning``/``error``."""
        ...

    def get_settings(self, keys: Sequence[str]) -> Dict[str, Any]:
        """Return allowlisted settings; core keys require owner grants."""
        ...

    def get_settings_state(self, keys: Sequence[str]) -> Dict[str, Any]:
        """Strict form of ``get_settings`` (2.4): ``{"status", "values", "missing"}``.

        ``status`` is ``ok`` (``values`` holds the non-empty readable keys, ``missing`` the empty or absent
        ones; a value the host withholds, as ``get_settings`` and the environment do, is absent: a Telegram bot
        token another local reader holds), ``unknown`` (the saved settings document exists but cannot be read;
        neither list says anything) or ``access_closed`` (unloading, or no ``read_settings``). Keys the skill may
        not read appear in neither list. With nothing readable asked (``[]``) no settings are read and only the access
        answers (``ok`` or ``access_closed``): cheap enough to check before each outbound request.
        """
        ...

    def get_stop_state(self) -> Dict[str, Any]:
        """Whether the tool call (2.6) or model router call (2.8) running in this context may start a further
        action: a host read with no argument, permission or grant. The host names the call and its task; the
        extension never does.

        Ask as the last step before each new independent action of a call, after its preparation (the first one
        included: the next request of a message sent in parts, the next key chord). The answer is exactly
        ``{"status", "reason", "note"}``, all strings, and only ``status == "continue"`` lets the action start
        (``reason`` ``no_task``: a call made for no task, which no Stop governs). ``stop`` names why:
        ``cancelled`` (an immediate Stop of this task, or an immediate cascade over a task above it),
        ``task_cancelled`` (the task already ended cancelled; no cause is claimed), ``operation_already_returned``
        (this call has returned and a context copied from it asked later) or ``stop_unreadable`` (Stop could not
        be read; unknown is never "no Stop"). ``unbound`` (``reason`` ``unbound``): no call of this skill is bound
        where it asks; it permits nothing either. In process the binding is the call's context (its thread, its async
        task and contexts copied from them), so a thread started without it, a route, a WebSocket handler or a
        companion is unbound; out of process a tool or router call's child binds that one call for all its threads
        until it returns. Graceful Stop (Wrap up), Pause, deadlines and the call's own end are not read.
        The first ``stop`` holds for the rest of the call. The host preserves any independent error or timeout,
        annotating it with the refusal; only a non-error completion is typed as a refusal. A returned report
        stays the extension's data. On anything but ``continue`` start nothing more, return what ran with its
        receipts, never resume the rest. Stop after this read does not reach an action that is already starting.
        """
        ...

    def get_state_dir(self) -> str:
        """Return the canonical private state dir for reviewed extension state."""
        ...

    def skill_job_dir(self, job_id: str) -> pathlib.Path:
        """Return a sanitized per-job state directory with assets/output/tmp."""
        ...

    def get_runtime_info(self) -> Dict[str, Any]:
        """Return a read-only runtime snapshot; additive within schema v1."""
        ...

    def read_memory(self, operation: str, parameters: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """Read this installation's whole memory (2.1) with host authority, never a calling task's view; contract
        ``ouroboros.memory/1`` (``ouroboros/memory_reader.py``).

        ``catalog`` pages one ``area`` (``rooms``, ``records``, ``story``, ``marks``, ``shelves``, ``shelf``,
        ``documents``, ``history``, ``relations``) by an opaque ``cursor``; ``document`` reads one ``address``
        (``record``, ``note``, ``file``, ``entry``) by code-point ``start``/``length`` bound to a ``revision``;
        ``changes`` returns chronicle records after a ``position``. The host names the data root; no memory
        source is written, activated or created, though the chronicle's derived index may catch up. Inside a model
        router's call it is ``unavailable``: a router reads its work only through ``read_source``. Synchronous
        I/O: call it off the event loop (a sync handler or ``asyncio.to_thread``). A refusal raises ``MemoryReadError``.
        """
        ...

    def ask_model(self, messages: Sequence[Mapping[str, str]], *, max_tokens: Optional[int] = None,
                  timeout_sec: Optional[float] = None) -> Dict[str, Any]:
        """Ask the model the owner bound to this extension (2.8), without tools.

        ``messages`` is a list of ``{"role": "system" | "user" | "assistant", "content": str}``. Requires
        ``ask_model`` and a bound call: a router's call, or a tool call of this skill made for a task; a route, a
        WebSocket handler, a companion or a thread started without the call's context is ``unbound``. The owner's
        routing policy names the model (its evaluator inside a router, the skill's tool model otherwise); the host
        checks the recipient, pays from the calling task's budget and keeps the call's Stop and deadline, and the
        provider key never reaches the extension. Returns ``{"text", "model", "truncated", "usage"}``: ``truncated``
        is true when the model stopped at its output limit, ``usage`` holds ``input_tokens``, ``output_tokens`` and
        ``cost_usd`` (``None`` when unknown). Synchronous: call it off the event loop. A refusal raises
        ``HostCallError``; ``context_overflow`` means the request did not fit the bound model's context window.
        """
        ...

    def read_source(self, ref: str, *, start: int = 0, limit: Optional[int] = None) -> Dict[str, Any]:
        """Read one source of the calling work by ``ref`` (2.8).

        A ref comes from the router request or an earlier page (``refs``; ``"work"`` is the work itself). Requires
        ``read_sources`` and a bound call: a router reads what its request offered, a tool what the owner's routing
        policy lets this skill read (``reads``). Returns ``{"ref", "kind", "author", "ts", "text", "complete", "next",
        "refs"}`` and the kind's further fields: ``text`` from code point ``start``, at most ``limit`` code points,
        and ``next`` the start of the rest (``None`` once ``complete``); a conversation page's ``text`` is its rows as
        JSON and its ``previous`` the ref of the page before it. It reads no path, no memory address and no other
        work's source;
        ``read_memory`` stays the separate whole-memory read. Synchronous: call it off the event loop. A refusal
        raises ``HostCallError``.
        """
        ...


class ExtensionRegistrationError(Exception):
    """Raised when a registration violates namespace, permission, or schema."""


class MemoryReadError(Exception):
    """A refused ``read_memory`` call: ``code`` is ``invalid_parameter``, ``not_found``, ``revision_mismatch``,
    ``position_mismatch`` or ``unavailable``; a mismatch names the source's ``current_revision``."""

    def __init__(self, code: str, message: str, *, current_revision: Optional[str] = None) -> None:
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.current_revision = code, message, current_revision


HOST_CALL_CODES: frozenset[str] = frozenset({
    "not_permitted", "unbound", "not_found", "too_large", "stopped", "budget", "deadline",
    "model_unavailable", "recipient_unconfirmed", "context_overflow", "failed", "invalid",
})


class HostCallError(Exception):
    """A refused host call (2.8): ``ask_model``, ``read_source`` or a model router's dispatch. ``code`` is one of
    ``HOST_CALL_CODES`` (``invalid``: malformed arguments or answer; an unknown code reads ``failed``)."""

    def __init__(self, code: str, message: str = "") -> None:
        code = code if code in HOST_CALL_CODES else "failed"
        super().__init__(f"{code}: {message}" if message else code)
        self.code, self.message = code, message


def normalize_extension_route_methods(methods: Any, *, subject: str) -> tuple[str, ...]:
    """One route declaration's HTTP methods, normalized against the vocabulary.

    Used by the in-process ``register_route`` AND by the host-side re-check of
    a child catalog's route descriptors, so the vocabulary cannot admit
    out-of-process what it refuses in-process. A bare string is a single
    method; case and surrounding space are normalized, order is preserved and
    duplicates collapse. ``subject`` names the route in the refusal.
    """
    declared = (methods,) if isinstance(methods, str) else (methods or ())
    normalized = tuple(dict.fromkeys(
        str(method).strip().upper() for method in declared if str(method).strip()
    ))
    if not normalized:
        raise ExtensionRegistrationError(f"{subject} methods must be non-empty")
    unsupported = [m for m in normalized if m not in VALID_EXTENSION_ROUTE_METHODS]
    if unsupported:
        raise ExtensionRegistrationError(
            f"{subject} methods {unsupported!r} are unsupported; "
            f"expected subset of {sorted(VALID_EXTENSION_ROUTE_METHODS)}"
        )
    return normalized


__all__ = [
    "PluginAPI", "ExtensionRegistrationError", "MemoryReadError", "HostCallError", "HOST_CALL_CODES",
    "FORBIDDEN_SKILL_SETTINGS",
    "PLUGIN_API_VERSION", "LEGACY_PLUGIN_API_GENERATION",
    "PLUGIN_API_SURFACE_FINGERPRINTS", "PluginAPINegotiation", "RuntimeInfo",
    "VALID_EXTENSION_PERMISSIONS", "VALID_EXTENSION_ROUTE_METHODS",
    "normalize_extension_route_methods",
    "ExecutionMode", "MATRIX_CAPABILITIES", "ALWAYS_AVAILABLE_CAPABILITIES",
    "OUT_OF_PROCESS_UNAVAILABLE_CAPABILITIES",
    "api_generation", "capability_available", "available_capabilities",
    "extension_new_pass_admission_error", "manifest_plugin_api_field",
    "negotiate_plugin_api", "plugin_api_surface_fingerprint",
]

"""Process-wide registries of the surfaces live extensions own.

One loaded extension owns one ``_ExtensionRegistrations`` bundle; the per-surface
maps beside it are keyed by the canonical surface name so unload stays
proportional to a single extension. Everything here is mutated in place under
``_lock``, so every reader — the loader, the PluginAPI, the liveness projection —
shares the same objects.
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import logging
import os
import pathlib
import threading
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, field
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence

from ouroboros.skill_token import pinned_tool_settings

log = logging.getLogger(__name__)


@dataclass
class _ExtensionRegistrations:
    """Attached surfaces owned by one loaded extension."""

    tools: List[str] = field(default_factory=list)
    routes: List[str] = field(default_factory=list)
    ws_handlers: List[str] = field(default_factory=list)
    ui_tabs: List[str] = field(default_factory=list)
    settings_sections: List[str] = field(default_factory=list)
    realtime_providers: List[str] = field(default_factory=list)
    conversation_features: List[str] = field(default_factory=list)
    model_routers: List[str] = field(default_factory=list)
    search_adapters: List[str] = field(default_factory=list)
    unload_callbacks: List[Callable[[], Any]] = field(default_factory=list)
    event_subscriptions: List[str] = field(default_factory=list)
    companion_names: List[str] = field(default_factory=list)
    supervised_futures: List[Any] = field(default_factory=list)
    api_instances: List[Any] = field(default_factory=list)
    # ``POSIX relative path -> text`` of every reviewed ``.js``/``.mjs`` file under
    # the skill directory, read once at load when a ``kind: "module"`` widget
    # registered; the module endpoint serves these bytes, never the mutable
    # skill directory. Not part of snapshot().
    module_sources: Dict[str, str] = field(default_factory=dict)
    widget_sources: Dict[str, bytes] = field(default_factory=dict)
    contributions: List[Dict[str, Any]] = field(default_factory=list)
    contribution_problems: List[str] = field(default_factory=list)
    host_sources: Dict[str, bytes] = field(default_factory=dict)
    content_hash: Optional[str] = None
    skill_dir: Optional[str] = None
    installation: str = ""  # the installation token of the folder this publication loaded from
    import_root: Optional[str] = None
    runtime_identity: str = ""
    catalog_identity: Optional[str] = None
    # ABI-9: minted at each atomic publication; stamped into the dispatch
    # surfaces (tools/routes/ws) so physical-call provenance can name the
    # exact published generation it dispatched against.
    generation_digest: str = ""
    # ABI-1: the PluginAPI generation this bundle was negotiated under
    # (manifest ``plugin_api`` field, or the legacy generation for
    # grandfathered field-less payloads).
    plugin_api_generation: str = ""
    # Loaded manifest/hash identity; prompt reads use existing readiness owners
    # over small current control files, never rehash the publisher's payload.
    loaded_skill: Any = None
    context_snapshot: Optional[Dict[str, str]] = None
    # Only scoped call work blocks automatic replacement; background tasks and
    # ordinary responses do not.
    active_call_work: int = 0

    @property
    def published_granted_keys(self) -> frozenset[str]:
        """Use the original load's API, not a later companion recovery."""
        return self.api_instances[0]._granted_upper if self.api_instances else frozenset()


@dataclass
class _StagedSupervisedTask:
    """A supervised-task request captured during the registration window.

    The asyncio runner is deliberately NOT created here: it starts only at
    publication, after the whole registration validated (ABI-9) — a refused
    registration therefore can never leak a running task outside a bundle.
    """

    name: str
    factory: Callable[[], Any]
    restart_policy: str = "on_failure"
    max_restarts: int = 5
    backoff_seconds: float = 2.0


@dataclass
class _StagedCompanionSpawn:
    """A validated companion descriptor whose spawn is deferred to publication.

    ``spec`` carries the manifest companion entry so the post-fence attach can
    materialize the settings-derived env (fix-round-6): the descriptor's env is
    EMPTY until ``_publish_registrations`` fills it after the generation fence.
    """

    name: str
    descriptor: Any
    spec: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _StagedEventSubscription:
    """A validated event subscription whose bus attach is deferred to publication.

    ABI-9: ``subscribe_event`` validates the topic and mints the sub_id during
    the registration window but the bus subscription is created only at
    publication — an event published before the snapshot swap can never invoke
    a staged handler (pre-publication invisibility, not eventual cleanup)."""

    sub_id: str
    topic: str
    handler: Callable[[Dict[str, Any]], Any]


@dataclass
class _StagedRegistrations:
    """Private staging area for one PluginAPI registration window (ABI-9).

    ``register()`` accumulates every surface and side-effect request here;
    nothing reaches the process-wide registries until the loader publishes the
    whole snapshot atomically (validate -> swap -> attach). Every deferred
    side effect — supervised runners, companion spawns, event-bus
    subscriptions — attaches only at publication, after the definitive
    unload/conflict validation AND after the snapshot swap (so a handler is
    visible to the bus only for an already-published extension); an aborted
    registration leaves zero residue — staging is purely computational, so
    there is nothing to dispose — and a post-swap attach failure is disposed
    through the standard unload path.
    """

    tools: Dict[str, Any] = field(default_factory=dict)
    routes: Dict[str, Any] = field(default_factory=dict)
    ws_handlers: Dict[str, Any] = field(default_factory=dict)
    ui_tabs: Dict[str, Any] = field(default_factory=dict)
    settings_sections: Dict[str, Any] = field(default_factory=dict)
    realtime_providers: Dict[str, Any] = field(default_factory=dict)
    conversation_features: Dict[str, Any] = field(default_factory=dict)
    model_routers: Dict[str, Any] = field(default_factory=dict)
    search_adapters: Dict[str, Any] = field(default_factory=dict)
    unload_callbacks: List[Callable[[], Any]] = field(default_factory=list)
    event_subscriptions: List["_StagedEventSubscription"] = field(default_factory=list)
    companion_names: List[str] = field(default_factory=list)
    supervised_tasks: List[_StagedSupervisedTask] = field(default_factory=list)
    companion_spawns: List[_StagedCompanionSpawn] = field(default_factory=list)
    # Module-widget JavaScript captured during the window (a disk read taken
    # OUTSIDE the lock, like every other staged value: purely computational).
    # It reaches ``_ExtensionRegistrations.module_sources`` only at the swap, so
    # a refused publication never leaves a half-populated bundle serving bytes.
    module_sources: Dict[str, str] = field(default_factory=dict)
    widget_sources: Dict[str, bytes] = field(default_factory=dict)
    # None preserves the live contribution capture on companion-only recovery.
    contributions: Optional[List[Dict[str, Any]]] = None
    contribution_problems: List[str] = field(default_factory=list)
    host_sources: Dict[str, bytes] = field(default_factory=dict)


@dataclass
class _ExtensionLoadFailure:
    content_hash: str
    skill_dir: str
    error: str


@dataclass
class _PluginAPIConfig:
    skill_name: str
    permissions: Sequence[str]
    env_allowlist: Sequence[str]
    state_dir: pathlib.Path
    settings_reader: Callable[[], Dict[str, Any]]
    drive_root: pathlib.Path | None = None
    granted_keys: Sequence[str] | None = None
    subscribe_events: Sequence[str] | None = None
    companion_processes: Sequence[Dict[str, Any]] | None = None
    skill_dir: pathlib.Path | None = None
    runtime_skill_dir: pathlib.Path | None = None
    dependency_site_dirs_enabled: bool = False
    # ABI-1: negotiated PluginAPI generation served to this extension
    # ("" -> the loader's negotiation default for grandfathered payloads).
    plugin_api_generation: str = ""
    loaded_skill: Any = None
    # A passive catalog/discovery read shows the token but never claims the bot for the connector's reader; only a
    # read that feeds a running child (which will poll) claims. The owner's own bot is never claimed either way.
    claim_bot_on_read: bool = True


# Lock-guarded registries; per-surface maps keep unload proportional to one extension.
_lock = threading.RLock()
_extensions: Dict[str, _ExtensionRegistrations] = {}
_extension_modules: Dict[str, ModuleType] = {}
_load_failures: Dict[str, _ExtensionLoadFailure] = {}
_unloading: set[str] = set()
_lifecycle_locks: Dict[str, threading.RLock] = {}
_tools: Dict[str, Any] = {}            # {"ext_<len>_<token>_<name>": ToolEntry-like}
_routes: Dict[str, Any] = {}           # {"/api/extensions/<skill>/<path>": handler_spec}
_ws_handlers: Dict[str, Any] = {}      # {"ext_<len>_<token>_<message_type>": handler}
_ui_tabs: Dict[str, Any] = {}          # {"<skill>:<tab_id>": tab_spec}
# Declarative settings sections keyed like UI tabs.
_settings_sections: Dict[str, Any] = {}
_realtime_providers: Dict[str, Any] = {}
_conversation_features: Dict[str, Any] = {}
_model_routers: Dict[str, Any] = {}    # {"<skill>:<name>": router_spec} (PluginAPI 2.8)
_search_adapters: Dict[str, Any] = {}  # {tool name: the ``web_search_provider`` block's adapter}, in no tool list

# The surface kinds, each naming the field that carries it on a staged
# snapshot AND on a published bundle, its live registry, and the word used in
# refusals. Every walk over "all surfaces" — conflict detection, the atomic
# swap, the child-catalog staging — reads this, so a new kind cannot be
# added to some walks and forgotten by others.
SURFACE_KINDS: Sequence[tuple[str, Dict[str, Any], str]] = (
    ("tools", _tools, "tool"),
    ("routes", _routes, "route"),
    ("ws_handlers", _ws_handlers, "ws handler"),
    ("ui_tabs", _ui_tabs, "ui tab"),
    ("settings_sections", _settings_sections, "settings section"),
    ("realtime_providers", _realtime_providers, "realtime provider"),
    ("conversation_features", _conversation_features, "conversation feature"),
    ("model_routers", _model_routers, "model router"),
    ("search_adapters", _search_adapters, "tool"),
)

# Dispatch surfaces: a physical call arrives on these, so each descriptor is
# stamped with the publication that owns it. UI kinds are read as a snapshot
# and carry no per-surface provenance.
DISPATCH_SURFACE_KINDS = frozenset({"tools", "routes", "ws_handlers", "realtime_providers", "conversation_features",
                                    "model_routers", "search_adapters"})


def record_load_failure(name: str, skill: Any, error: str) -> None:
    """The one record of a failed load of ``name``: its words, bound to the bytes and folder that failed, so liveness
    tells it only while they are current (the words come from ``deployment_extensions.failure_words``)."""
    try:
        skill_dir = str(skill.skill_dir.resolve())
    except OSError:
        skill_dir = str(skill.skill_dir)
    with _lock:
        _load_failures[name] = _ExtensionLoadFailure(content_hash=skill.content_hash, skill_dir=skill_dir, error=error)


def _lifecycle_lock_for(skill_name: str) -> threading.RLock:
    with _lock:
        lock = _lifecycle_locks.get(skill_name)
        if lock is None:
            lock = threading.RLock()
            _lifecycle_locks[skill_name] = lock
        return lock


def extension_generation_digest(skill_name: str) -> str:
    """Return the generation digest of the skill's live publication, or ``""``.

    Dispatch-side provenance reads this (or the per-surface stamp) to name the
    exact published registration generation a physical call ran against.
    """
    with _lock:
        bundle = _extensions.get(str(skill_name or ""))
        return str(bundle.generation_digest or "") if bundle is not None else ""


# A host-internal request names the publication it was checked against; the dispatcher calls a route only of that
# publication (``publication_matches``) and answers any other 409, as a route not serving yet.
EXPECTED_GENERATION_HEADER = "X-Ouroboros-Extension-Generation"


def live_publication(skill_name: str) -> Optional[Dict[str, str]]:
    """The skill's live publication in ONE read: its generation, the content hash, the folder it loaded from and that
    folder's installation token (``skill_grant_follow.installation_token`` at load); None while none is live (or it is
    unloading). The runtime identity also binds the physical folder of repository skills that have no install record."""
    name = str(skill_name or "")
    with _lock:
        bundle = _extensions.get(name)
        if bundle is None or name in _unloading or not bundle.generation_digest:
            return None
        return {"generation": str(bundle.generation_digest), "content_hash": str(bundle.content_hash or ""),
                "skill_dir": str(bundle.skill_dir or ""), "installation": str(bundle.installation or ""),
                "runtime_identity": bundle.runtime_identity}


def publication_matches(spec: Dict[str, Any], expected: Optional[str]) -> bool:
    """Whether a route ``spec`` may serve a request naming ``expected`` (``EXPECTED_GENERATION_HEADER``): always
    when the request names none, else only the route its publication stamped with exactly that generation."""
    return expected is None or (bool(expected) and str(spec.get("extension_generation") or "") == expected)


def live_extension_fingerprint() -> str:
    """Digest of WHAT this process has live, comparable across processes.

    ``generation_digest`` names this process's publication only. Across processes,
    compare the payload identity, the installation it was loaded from (the same
    release installed again is the same bytes in the same folder) and the granted
    names attached to the load. The empty registry has a digest, unlike an absent marker.
    """
    with _lock:
        rows = [
            (name, str(bundle.content_hash or ""), str(bundle.skill_dir or ""), sorted(bundle.published_granted_keys),
             str(bundle.installation or ""))
            for name, bundle in sorted(_extensions.items())
        ]
    payload = json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def live_widget_projection(skill_name: Optional[str] = None) -> Optional[List[Dict[str, Any]]]:
    """Live UI tabs joined with their owner's revision, under ONE lock.

    Each row is ``{"tab": <snapshot-shaped tab>, "revision": <owner content_hash>}``.
    A single ``_lock`` acquisition, so a reload racing the read can never pair a
    tab with another generation's revision. With ``skill_name`` the rows are that
    skill's only and ``None`` means it has no live bundle; an empty list is a live
    bundle declaring no tabs. Loader-side truth for GET /api/widgets, which must
    not re-discover skills; module sources are read through
    ``live_module_sources``. No skill directory here.
    """
    with _lock:
        if skill_name is not None and skill_name not in _extensions:
            return None
        rows: List[Dict[str, Any]] = []
        for key, value in sorted(_ui_tabs.items()):
            owner = str(value.get("skill") or "")
            if skill_name is not None and owner != skill_name:
                continue
            bundle = _extensions.get(owner)
            rows.append({
                "tab": dict(copy.deepcopy(value), key=key),
                "revision": str(bundle.content_hash or "") if bundle is not None else "",
                "generation": str(bundle.generation_digest or "") if bundle is not None else "",
            })
        return rows


def live_module_sources(skill_name: str) -> Optional[Dict[str, str]]:
    """The reviewed ``.js``/``.mjs`` texts a live bundle captured at load, keyed by
    POSIX path relative to the skill directory; ``None`` when the skill has no
    live bundle (the module endpoint's 409), empty until a module tab registered.
    One ``_lock`` read; the returned dict is a fresh key snapshot, not a byte copy.
    """
    with _lock:
        bundle = _extensions.get(skill_name)
        return None if bundle is None else dict(bundle.module_sources)


def live_widget_files(skill: str, tab_id: str, generation: str) -> Optional[Dict[str, bytes]]:
    """Exact tab declaration and bytes from one publication; never the mutable directory."""
    with _lock:
        bundle = _extensions.get(skill)
        tab = _ui_tabs.get(f"{skill}:{tab_id}")
        if (bundle is None or skill in _unloading or not generation
                or bundle.generation_digest != generation or tab is None):
            return None
        render = tab["render"]
        if render.get("entry_type") != "module":
            return None
        paths = [render["entry"], *render["assets"]]
        if any(path not in bundle.widget_sources for path in paths):
            return None
        return {path: bundle.widget_sources[path] for path in paths}


def live_widget_route_generation(skill: str, tab_id: str) -> Optional[str]:
    """Live publication of a classic module or route-iframe tab, whose mount may GET its own skill's routes."""
    with _lock:
        bundle = _extensions.get(skill)
        tab = _ui_tabs.get(f"{skill}:{tab_id}")
        if bundle is None or skill in _unloading or tab is None:
            return None
        render = tab["render"]
        if render.get("kind") != "iframe" and (render.get("kind") != "module" or render.get("entry_type") == "module"):
            return None
        return str(bundle.generation_digest or "") or None


def _public_contributions() -> List[Dict[str, Any]]:
    """Caller holds ``_lock``. The published rows a UI may read: a skill's search row, with the address it declares,
    stays with its internal readers (``extension_liveness.live_providers``)."""
    return copy.deepcopy([
        entry for name, bundle in sorted(_extensions.items()) if name not in _unloading
        for entry in bundle.contributions if entry.get("provides") != "web_search"
    ])


def live_contribution_projection() -> List[Dict[str, Any]]:
    """Entries and revisions from the same publication, detached under one lock."""
    with _lock:
        return _public_contributions()


def published_widget_titles() -> Dict[str, tuple[str, str, List[str]]]:
    """``{skill: (skill_dir, revision, titles)}``, read under one lock: the headers of the widget tabs each
    publication this process holds registered, with the resolved folder and revision it loaded them from (maybe
    older than the folder's bytes while a call holds it). A name unloading or holding no tab is absent; a caller
    binds the titles to a folder (and a release) itself, never to the name alone."""
    with _lock:
        out: Dict[str, tuple[str, str, List[str]]] = {}
        for name, bundle in _extensions.items():
            titles = [str((_ui_tabs.get(key) or {}).get("title") or "").strip() for key in bundle.ui_tabs]
            if name not in _unloading and bundle.skill_dir and any(titles):
                out[name] = (str(bundle.skill_dir), str(bundle.content_hash or ""), [t for t in titles if t])
        return out


def published_skill_contributions(skill_name: str, revision: str, skill_dir: pathlib.Path) -> Optional[List[Dict[str, Any]]]:
    """This installed release's visible entries. An empty publication is final; None means it is not visible."""
    directory = str(skill_dir.resolve())
    with _lock:
        bundle = _extensions.get(skill_name)
        if (bundle is None or skill_name in _unloading
                or bundle.content_hash != revision or bundle.skill_dir != directory):
            return None
        return copy.deepcopy(bundle.contributions)


def live_host_asset(skill_name: str, revision: str, path: str) -> Optional[bytes]:
    """A single lock authorizes the revision and reads its captured bytes."""
    with _lock:
        bundle = _extensions.get(skill_name)
        if bundle is None or skill_name in _unloading or bundle.content_hash != revision:
            return None
        return bundle.host_sources.get(path)


def live_contribution_problems() -> Dict[str, List[str]]:
    with _lock:
        return {name: list(bundle.contribution_problems) for name, bundle in _extensions.items()
                if bundle.contribution_problems}


def list_ws_handlers() -> Dict[str, Any]:
    with _lock:
        return {k: dict(v) for k, v in _ws_handlers.items()}


def list_routes() -> Dict[str, Any]:
    with _lock:
        return {k: dict(v) for k, v in _routes.items()}


def route_methods(spec: Dict[str, Any]) -> set[str]:
    """One HTTP method policy for the host descriptor and the child that registered it."""
    allowed = {m.upper() for m in spec.get("methods", ("GET",))}
    return allowed | {"HEAD"} if "GET" in allowed else allowed


def companion_process_names(bundle: Optional[_ExtensionRegistrations]) -> List[str]:
    """Names registered for server supervision, including registrations recorded by a worker."""
    if bundle is None:
        return []
    names = []
    for raw in bundle.companion_names:
        name = str(raw or "").strip()
        if name.startswith("task:"):
            continue
        name = name.removeprefix("worker-skip:").strip()
        if name and name not in names:
            names.append(name)
    return names


def list_companion_names() -> List[str]:
    """Return host-spawnable companion names across loaded extensions.

    Excludes the ``task:`` (supervised-task) and ``worker-skip:`` markers; used by
    the out-of-process catalog so the host can spawn the declared companions.
    """
    with _lock:
        names: List[str] = []
        for bundle in _extensions.values():
            for raw in bundle.companion_names:
                name = str(raw or "")
                if name and not name.startswith(("task:", "worker-skip:")):
                    names.append(name)
        return names


REVIEWED_DECLARATION = "reviewed_declaration"


def reviewed_declaration_locked(name: str, bundle: Optional[_ExtensionRegistrations]) -> Dict[str, Any]:
    """What ``bundle``'s reviewed manifest declares for tool surface ``name``, detached; the caller holds ``_lock``.

    ``tool`` is the manifest's unique ``tools:`` row for it (``{}`` when none or no bundle);
    ``provides_place`` says whether that publication contributes a place; ``plugin_api`` is the PluginAPI
    minimum the manifest declares (``1.3`` when it declares none), which a row's ``touches`` require;
    ``payload`` is what this host loaded for that publication, its inventory bucket, content hash and folder
    (a descriptor's own ``content_hash`` can be a child catalog's words)."""
    from ouroboros.contracts.plugin_api import api_generation
    from ouroboros.extension_surface_names import parse_extension_surface_name

    parsed = parse_extension_surface_name(name)
    manifest = getattr(getattr(bundle, "loaded_skill", None), "manifest", None)
    extra = getattr(manifest, "raw_extra", None)
    rows = extra.get("tools", []) if parsed and isinstance(extra, dict) else []
    matches = [row for row in rows if isinstance(row, dict) and row.get("name") == parsed[1]] if isinstance(rows, list) else []
    return {"tool": copy.deepcopy(matches[0]) if len(matches) == 1 else {},
            "provides_place": any(isinstance(entry, dict) and entry.get("provides") == "place"
                                  for entry in (bundle.contributions if bundle is not None else ())),
            "plugin_api": api_generation(manifest) if manifest is not None else "",
            "payload": {"location": str(getattr(getattr(bundle, "loaded_skill", None), "location", "") or ""),
                        "content_hash": str(getattr(bundle, "content_hash", "") or ""),
                        "skill_dir": str(getattr(bundle, "skill_dir", "") or "")}}


def _called_search_adapter(name: str) -> Optional[Dict[str, Any]]:
    """A skill's search adapter exists only for the call built-in web_search makes to that skill (``pinned_settings``)
    and in that call's child process; any other lookup answers as for an unknown tool."""
    raw = _search_adapters.get(name)
    child = os.environ.get("OUROBOROS_EXTENSION_PROCESS_CHILD") == "1"
    return raw if raw and (child or pinned_tool_settings(name) is not None) else None


def get_tool_with_generation(name: str) -> tuple[Optional[Dict[str, Any]], str]:
    """Detached tool descriptor plus the generation digest it dispatches
    against, read under ONE ``_lock`` hold (ABI-9).

    A legacy descriptor that predates the per-surface ``extension_generation``
    stamp gets the owner bundle's live digest from the SAME registry snapshot
    — a republish between two separate lock acquisitions could otherwise pair
    an old unstamped handler with the NEW generation's digest. The same hold
    captures that publication's ``REVIEWED_DECLARATION`` keyed by the digest:
    the call's effect, routing and place facts travel with its handler, so a
    later publication changes only later reads. Returns ``(None, "")`` for an
    unknown surface."""
    with _lock:
        adapter = _called_search_adapter(str(name or ""))
        raw = _tools.get(str(name or "")) or adapter
        if not raw:
            return None, ""
        tool = dict(raw)
        if raw is adapter:
            tool["internal_search_adapter"] = True
        bundle = _extensions.get(str(tool.get("skill") or ""))
        digest = str(tool.get("extension_generation") or "")
        if not digest:
            digest = str(bundle.generation_digest or "") if bundle is not None else ""
        tool.pop(REVIEWED_DECLARATION, None)  # another process's capture (a child catalog) is never this host's
        if bundle is not None and digest == bundle.generation_digest:
            if not tool.get("content_hash"):
                tool["content_hash"] = str(bundle.content_hash or "")
            tool[REVIEWED_DECLARATION] = {"extension_generation": digest, "installation": bundle.installation,
                                          **reviewed_declaration_locked(str(name), bundle)}
        return tool, digest


def get_tool_stamped(name: str) -> Optional[Dict[str, Any]]:
    """``get_tool`` body: the detached descriptor with a legacy (unstamped)
    entry pre-stamped from the SAME lock hold's digest — every consumer of the
    loader's ``get_tool`` reads dispatch provenance atomically."""
    tool, digest = get_tool_with_generation(name)
    if tool is not None and digest and not tool.get("extension_generation"):
        tool["extension_generation"] = digest
    return tool


def _record_companion_name(bundle: _ExtensionRegistrations, name: str) -> None:
    if name not in bundle.companion_names:
        bundle.companion_names.append(name)


_owned_replacements = threading.local()


@contextmanager
def _skill_payload_lease(drive_root, name: str, *, replacing: bool, reuse_owned_replacement: bool = False):
    """One fixed kernel lock inode per installed name (even when its payload moves). Never unlink it in use."""
    from ouroboros.contracts.skill_manifest import canonical_skill_name
    from ouroboros.platform_layer import file_lock_exclusive_nb, file_lock_shared, file_unlock

    folder = pathlib.Path(drive_root) / "state" / "live_skill_leases"
    path = folder / f"skill-{canonical_skill_name(name)}.lock"
    if replacing or reuse_owned_replacement:
        # The caller running a synchronous activation or rollback can use its own kernel lease. A different
        # thread (including restart monitors), another drive/name or a forked child borrows nothing.
        try:
            key = (os.getpid(), path.resolve())
        except OSError:
            yield "live_coordination_unavailable"
            return
        held = getattr(_owned_replacements, "keys", None)
        if held is None:
            held = _owned_replacements.keys = set()
        if reuse_owned_replacement and key in held:
            yield ""
            return
    try:
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    except OSError:
        log.debug("Cannot open skill lease for %s", name, exc_info=True)
        yield "live_coordination_unavailable"
        return
    try:
        try:
            if replacing:
                file_lock_exclusive_nb(fd)
            else:
                file_lock_shared(fd, blocking=False)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                yield "skill_in_use" if replacing else "skill_replacement_in_progress"
            else:
                log.debug("Cannot acquire skill lease for %s", name, exc_info=True)
                yield "live_coordination_unavailable"
            return
        if replacing:
            held.add(key)
        try:
            yield ""
        finally:
            if replacing:
                held.remove(key)
            file_unlock(fd)
    finally:
        os.close(fd)


def live_skill_replacement_guard(drive_root, name: str):
    """Try once; an empty result holds the exclusive lease through swap and any rollback."""
    return _skill_payload_lease(drive_root, name, replacing=True)


def skill_use_lease(drive_root, name: str, *, reuse_owned_replacement: bool = False):
    """Try a shared lease once; only a synchronous launch may borrow its thread's matching writer lease."""
    return _skill_payload_lease(drive_root, name, replacing=False, reuse_owned_replacement=reuse_owned_replacement)


@contextmanager
def live_call_work_lease(*specs: Dict[str, Any]):
    """Hold shared leases for the exact loaded feature/provider before entering the media loop."""
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.skill_grant_follow import installation_token

    changed = "{skill} changed before the call could start. Try again."
    publications = {}
    with _lock:
        for spec in specs:
            name, generation = spec["skill"], spec["extension_generation"]
            bundle = _extensions.get(name)
            if bundle is None or name in _unloading or bundle.generation_digest != generation:
                raise RealtimeSetupError.closed("skill_changed", changed, skill=name)
            if not bundle.api_instances:
                raise RealtimeSetupError.closed("live_coordination_unavailable", "Cannot identify {skill}'s installation.",
                                                skill=name)
            publications[name] = (bundle.api_instances[0]._drive_root, bundle.skill_dir, bundle.installation)
    with ExitStack() as leases:
        for name, (drive, directory, installation) in publications.items():
            if refusal := leases.enter_context(skill_use_lease(drive, name)):
                template = ("{skill} is being replaced. Try again when the replacement finishes."
                            if refusal == "skill_replacement_in_progress" else "Cannot coordinate live work for {skill}.")
                raise RealtimeSetupError.closed(refusal, template, skill=name)
            # A worker may already have landed the new folder before the server sees its reconcile request.
            if installation and installation_token(drive, name, directory) != installation:
                raise RealtimeSetupError.closed("skill_changed", changed, skill=name)
        yield


@contextmanager
def extension_work_scope(spec: Dict[str, Any], work: Any, *, call_work: bool = True):
    """Attach cancellable work to its publication; call work also excludes automatic replacement.

    An ordinary response passes ``call_work=False``: replacing its publication
    simply cancels it. Owner unload still cancels without joining teardown; a
    late relative import in that teardown can fail after the package has been removed.
    """
    from ouroboros.contracts.plugin_api import ExtensionRegistrationError

    name = str(spec.get("skill") or "")
    generation = str(spec.get("extension_generation") or "")
    # Loading and call admission share this short entry fence. The call itself
    # never holds the lifecycle lock, so an owner's disable remains immediate. An
    # ordinary response can enter on the server loop and never waits for a load.
    with (_lifecycle_lock_for(name) if call_work else nullcontext()), _lock:
        bundle = _extensions.get(name)
        if bundle is None or name in _unloading or bundle.generation_digest != generation:
            raise ExtensionRegistrationError("extension generation changed before response dispatch")
        bundle.supervised_futures.append(work)
        if call_work:
            bundle.active_call_work += 1
    try:
        yield
    finally:
        with _lock:
            # Captured identity: finishing old work never changes a replacement.
            bundle.supervised_futures[:] = [item for item in bundle.supervised_futures if item is not work]
            if call_work:
                bundle.active_call_work -= 1


def realtime_load_refusal(skill_name: str) -> str:
    """Typed automatic-replacement refusal; an idle publication remains replaceable."""
    with _lock:
        bundle = _extensions.get(skill_name)
        if (bundle and (bundle.realtime_providers or bundle.conversation_features)
                and bundle.active_call_work):
            return "live_call_active"
    return ""


def snapshot() -> Dict[str, Any]:
    """Return a read-only snapshot of live extension surfaces."""
    with _lock:
        return {
            "contributions": _public_contributions(),
            "extensions": sorted(_extensions.keys()),
            "tools": sorted(_tools.keys()),
            "routes": sorted(_routes.keys()),
            "ws_handlers": sorted(_ws_handlers.keys()),
            "realtime_providers": sorted(_realtime_providers.keys()),
            "conversation_features": sorted(_conversation_features.keys()),
            "model_routers": sorted(_model_routers.keys()),
            "ui_tabs": [
                dict(copy.deepcopy(value), key=key)
                for key, value in sorted(_ui_tabs.items())
            ],
            # Settings sections follow the same host-surfaced shape as UI tabs.
            "settings_sections": [
                dict(copy.deepcopy(value), key=key)
                for key, value in sorted(_settings_sections.items())
            ],
        }

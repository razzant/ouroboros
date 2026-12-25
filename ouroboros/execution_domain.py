"""A managed deployment's execution domain: where its employees' work runs, apart from the trusted service.

A deployment policy (``deployment_policy``) may name ``execution``; without it, or unmanaged, nothing here changes
behaviour: commands keep their local or task-scoped executor and every Claudexor operation the owned engine::

    "execution": {"executor": {"type": "docker_exec", "container_name": "<work container>", "network": "host",
                               "path_mappings": [{"host_path": "/srv/work", "backend_path": "/srv/work"}]},
                  "engine": {"descriptor": "<absolute path of the work engine's control descriptor>"},
                  "dedicated_containers": ["<work container>", "<work engine container>"],
                  "skill_state_root": "<persistent work folder for skills' own runtime state>",
                  "staging_root": "<work folder for private copies, staged inputs, scratch, skill copies>"}

The service host must be POSIX: a Windows one refuses the section first (``WINDOWS_HOST_REFUSAL``), since none of
its paths can be the one the work sees and which domain a path belongs to (``work_domain``) is read POSIX-wise.

``executor`` is the installation-pinned ``workspace_executor`` backend (``managed_executor_ref``): foreground
commands, scripts, checks and services run there whatever a task or its environment names, and so do the processes
the service attaches to its own streams, stdio MCP servers, skill scripts and dependency builds
(``attached_launch``). A path outside its mappings refuses before anything starts
(``workspace_executor_paths.ManagedPathRefused``), never on the service, and ``network: none`` is checked before each
start as the executor checks its own. Its mappings may not reach what enforces the policy (the data root, the
checkout, the policy file, the engine descriptor) or the service's import path. ``skill_state_root`` is where each
skill's own processes keep their runtime state (``skill_state_dir``), made in the domain as its user; the service's
records about the skill stay its own.

``engine`` names the Claudexor engine that owns native runs, through a descriptor the administrator writes on the
service (``{"host", "port", "tokenPath"}``, loopback only, outside the data root and the checkout); the token stays
in the gateway. Raw model operations keep the service's own engine. A new native run records ``engine_ref`` on its
pending invocation before the POST and on its STARTED row (with the store the handshake proved); every later
operation on it opens that recorded engine (``run_gateway``), a retry or continuation included, and a generation
whose policy names another engine refuses it (``execution_domain_changed``) instead of migrating it. A run
recorded without one belongs to the owned engine. A store answers only for its own runs (``same_engine``). Without
``engine`` a domain starts no native run. The work engine's ``runDir`` names a path inside the domain: the service
never reads it (``WorkEngineGateway``). Every path a native run's request names must be one the domain sees at the
same address (``request_paths_refusal``). Every effect on a work path — a file written or removed, Git over a work
repository, a private copy, its capture and apply, a native run's staged inputs — runs as the work domain through
this executor's custody (``work_domain``); ``staging_root`` is the administrator's work folder that holds what the
service prepares for the domain (``<staging_root>/copies``, ``scratch``, ``tmp``, and ``skills`` for an
installed script skill's verified payload copy, ``work_skill_payloads``).

``dedicated_containers`` belong to this domain alone: the administrator's name is what makes a container its own, as
the work reaches it by that name too. Panic stops whatever bears those names at that moment (``panic_request``), one
started late or recreated during the work included, and never waits; its settlement reads whether each stopped
(``panic_settle``). Nothing restarts them.

The same binding carries a named remote engine (``remote_engines``): a route that names one starts its native run
there, records ``{"kind": "remote", "connection", "store", ...}`` before the POST, and every later operation reopens
that connection (``bound_gateway``); the helpers below compare, group and reach owned, work and remote engines alike,
and an answer of one never speaks for a run another holds. A managed deployment's domain owns every native run, so a
remote route refuses there (``remote_engine_not_permitted``).
"""

from __future__ import annotations

import contextlib
import functools
import logging
import os
import pathlib
import posixpath
import subprocess
import tempfile
import threading
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from ouroboros.platform_layer import IS_WINDOWS
from ouroboros.workspace_executor_paths import ExecutorRef, map_host_path, normalize_executor_ref

if TYPE_CHECKING:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

log = logging.getLogger(__name__)

POLICY_FIELD = "execution"
# A container path is POSIX, so on a Windows service host no folder the service names is the one the work sees, and
# ``work_domain`` would read every file below a mapping as the service's own: the section could only fail open there.
WINDOWS_HOST_REFUSAL = ("execution needs a POSIX service host: on Windows a host path is never the path the work "
                        "container sees, so the service would act on work files itself; run the service on Linux (for "
                        "example in WSL2 or a Linux container), or remove execution and extensions.trusted, which needs "
                        "it")
WORK_ENGINE = "work"
PEER_ENGINE = "peer"  # my human's linked Ouroboros (gateways/peer.py): a letter, not a Claudexor run
REMOTE_ENGINE = "remote"  # a named computer's engine over SSH (``remote_engines``); read here without importing it
_DOCKER_TIMEOUT_SEC = 10.0  # one Docker CLI call: the transport's bound, never a judgment


@dataclass(frozen=True)
class ExecutionDomain:
    executor: ExecutorRef
    engine_descriptor: str = ""
    dedicated_containers: Tuple[str, ...] = ()
    skill_state_root: str = ""
    staging_root: str = ""
    # Each mapping as the administrator spelled it and as it resolved, with its container spelling: which domain a
    # path belongs to is read from its spelling against both (``work_domain.work_spelling``), never a later resolve.
    work_roots: Tuple[Tuple[str, str], ...] = ()

    @property
    def left_by_panic(self) -> str:
        """The container the work runs in, where the policy does not list it as this installation's alone: Panic does not
        ask it to stop, and the start (``say_what_panic_leaves``) and Panic's own record say so."""
        name = self.executor.container_name.lstrip("/")
        return "" if name in self.dedicated_containers else name


# --- the policy section --------------------------------------------------------------------------------

def _fields(value: Any, where: str, allowed: Tuple[str, ...]) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a JSON object")
    unknown = sorted(set(value) - set(allowed))
    if unknown:
        raise ValueError(f"{where} has the unsupported field {unknown[0]!r}")
    return value


def _service_roots() -> List[Tuple[str, str]]:
    from ouroboros.launch_roots import configured_roots

    roots = configured_roots()
    return [("data root", os.path.realpath(roots.data_dir)), ("checkout", os.path.realpath(roots.repo_dir))]


def _protected_roots(descriptor: str) -> List[Tuple[str, str]]:
    """What the work domain may never reach: what enforces the policy (the data root, the checkout, the policy file,
    the work engine's descriptor) and every folder the service's interpreter imports code from (never ``/``)."""
    import sys

    from ouroboros import deployment_policy

    policy = os.environ.get(deployment_policy.POLICY_ENV, "").strip()
    named = [("deployment policy", policy), ("work engine descriptor", descriptor)]
    imports = {os.path.realpath(path) for path in (sys.prefix, sys.base_prefix, sys.exec_prefix, *sys.path)
               if isinstance(path, str) and os.path.isabs(path)}
    return [*_service_roots(), *((name, os.path.realpath(path)) for name, path in named if path),
            *(("service's import path", root) for root in sorted(imports) if root != os.path.sep)]


def _overlaps(path: str, base: str) -> bool:
    common = os.path.commonpath([path, base])
    return common in (path, base)


def _outside_service(text: Any, where: str, roots: Optional[List[Tuple[str, str]]] = None) -> str:
    """An absolute path that neither lies in nor contains the data root or the checkout (or any of ``roots``)."""
    if not isinstance(text, str) or not text or not os.path.isabs(text) or text != text.strip():
        raise ValueError(f"{where} must be an absolute path")
    resolved = os.path.realpath(text)
    for name, base in _service_roots() if roots is None else roots:
        if _overlaps(resolved, base):
            raise ValueError(f"{where} overlaps the {name}, which the work domain must never reach; keep them apart")
    return text


def parse_execution(value: Any) -> ExecutionDomain:
    """The ``execution`` section, strictly; ``ValueError`` names the first problem (the policy wraps it). A Windows
    service host refuses any section before reading it (``WINDOWS_HOST_REFUSAL``)."""
    if IS_WINDOWS:
        raise ValueError(WINDOWS_HOST_REFUSAL)
    section = _fields(value, "execution", ("executor", "engine", "dedicated_containers", "skill_state_root",
                                           "staging_root"))
    raw = _fields(section.get("executor"), "execution.executor", ("type", "container_name", "network", "path_mappings"))
    if raw.get("type") != "docker_exec":
        raise ValueError("execution.executor.type must be 'docker_exec': a local executor runs on the service")
    name = raw.get("container_name")
    if not isinstance(name, str) or not name.strip() or name != name.strip() or any(ch.isspace() for ch in name):
        raise ValueError("execution.executor.container_name must name one container")
    descriptor = ""
    if "engine" in section:
        engine = _fields(section["engine"], "execution.engine", ("descriptor",))
        descriptor = _outside_service(engine.get("descriptor"), "execution.engine.descriptor")
    protected = _protected_roots(descriptor)
    mappings = raw.get("path_mappings")
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("execution.executor.path_mappings must list at least one mapping")
    for index, item in enumerate(mappings):
        item = _fields(item, f"execution.executor.path_mappings[{index}]", ("host_path", "backend_path"))
        _outside_service(item.get("host_path"), f"execution.executor.path_mappings[{index}].host_path", protected)
    try:
        executor = replace(normalize_executor_ref({**raw, "id": "deployment"}), managed=True)
    except ValueError as exc:
        raise ValueError(f"execution.executor: {exc}") from None
    state_root, staging_root = (_work_folder(section, field, executor, protected)
                                for field in ("skill_state_root", "staging_root"))
    containers = section.get("dedicated_containers", [])
    if (not isinstance(containers, list) or any(not isinstance(item, str) or item != item.strip() for item in containers)
            or not all(containers := [item.lstrip("/") for item in containers])  # Docker prints a name with its slash
            or len(set(containers)) < len(containers)):
        raise ValueError("execution.dedicated_containers must list distinct container names")
    if descriptor and not containers:
        raise ValueError("execution.dedicated_containers must name the work engine's container: Panic stops "
                         "native sessions only through it")
    from ouroboros.workspace_executor_paths import _normalize_backend_path

    # Prefer the executor's stable order for equal canonical roots; keep the configured spellings too.
    work_roots = tuple(dict.fromkeys(
        [(str(mapping.host_path), mapping.backend_path) for mapping in executor.mappings]
        + [(posixpath.normpath(item["host_path"]), _normalize_backend_path(item["backend_path"])) for item in mappings]
    ))
    return ExecutionDomain(executor, descriptor, tuple(containers), state_root, staging_root, work_roots)


def _work_folder(section: dict, field: str, executor: ExecutorRef, protected: List[Tuple[str, str]]) -> str:
    """An administrator's work folder (``skill_state_root``, ``staging_root``): normalized, apart from what enforces
    the policy, and seen by the work at the same address (inside an identical path mapping); "" when unnamed."""
    if field not in section:
        return ""
    folder = _outside_service(section[field], f"execution.{field}", protected)
    try:
        seen = map_host_path(executor, pathlib.Path(folder))
    except ValueError:
        seen = ""
    if posixpath.normpath(folder) != folder or seen != folder:
        raise ValueError(f"execution.{field} must be a normalized path the work sees at the same address "
                         "(inside an identical path mapping)")
    return folder


def current() -> Optional[ExecutionDomain]:
    """This process's execution domain (``None``: unmanaged, or a policy without ``execution``); an unusable
    policy raises, as every policy reader does."""
    from ouroboros import deployment_policy

    policy = deployment_policy.current()
    return policy.execution if policy is not None else None


def managed_executor_ref() -> Optional[ExecutorRef]:
    """The installation-pinned executor, which no task or environment selector replaces."""
    domain = current()
    return domain.executor if domain is not None else None


# --- engine identity -----------------------------------------------------------------------------------

def is_work_ref(ref: Any) -> bool:
    return isinstance(ref, dict) and ref.get("kind") == WORK_ENGINE


def is_peer_ref(ref: Any) -> bool:
    return isinstance(ref, dict) and ref.get("kind") == PEER_ENGINE


def is_remote_ref(ref: Any) -> bool:
    return isinstance(ref, dict) and ref.get("kind") == REMOTE_ENGINE and bool(ref.get("connection"))


def is_bound_ref(ref: Any) -> bool:
    """A record bound to an engine other than the owned one (a work engine, a named remote one or a linked peer)."""
    return is_work_ref(ref) or is_remote_ref(ref) or is_peer_ref(ref)


def recorded_ref(record: Any) -> dict:
    """The engine a custody row, invocation record or reference names; ``{}`` is the owned engine."""
    if isinstance(record, dict):
        ref = record if "kind" in record else record.get("engine_ref")
    else:
        ref = getattr(record, "engine_ref", None)
    return ref if isinstance(ref, dict) else {}


def same_engine(gateway: Any, record: Any) -> bool:
    """Whether ``gateway`` reaches the engine ``record`` is bound to, so its answer (404 included) speaks for it."""
    ref, held = recorded_ref(record), getattr(gateway, "engine_ref", None)
    if is_peer_ref(ref):
        return (is_peer_ref(held) and held.get("link_id") == ref.get("link_id")
                and held.get("place_id") == ref.get("place_id"))
    if not is_bound_ref(ref):
        return not is_bound_ref(held)
    return (engine_key(held) is not None and engine_key(held)[0] == engine_key(ref)[0]
            and (not ref.get("store") or held.get("store") == ref.get("store")))


def run_store_matches(gateway: Any, run: Any) -> bool:
    """Check a bound run's admitting store against this gateway's existing handshake; no read or fallback."""
    store = getattr(run, "daemon_store_id", "")
    return bool(store and store == getattr(gateway, "store_identity", "") and same_engine(gateway, run))


def run_store_refusal(gateway: Any, run: Any) -> Optional[ClaudexorUnavailable]:
    """A recovered start's named store (and a review panel's) governs reads, even without Resume state."""
    review = getattr(run, "review_owned", False)
    if (getattr(run, "daemon_store_id", "") and (review or getattr(run, "window_started_at", None) is not None)
            and not run_store_matches(gateway, run)):
        return _unavailable("review_run_store_mismatch" if review else "run_store_mismatch",
                            "This engine does not prove it serves the run's recorded store.")
    return None


def engine_key(record: Any) -> Optional[Tuple[str, str]]:
    """A bound engine's identity as ``record`` names it (a work engine's descriptor, or a remote engine's connection
    WITH its recorded SSH address, engine home and SSH principal (``remote_ssh``), and its store; a peer's place and
    link); ``None`` for the owned engine. A connection re-pointed at another address or home, or reaching another
    computer or login, is another engine even when it proves the same store."""
    ref = recorded_ref(record)
    if is_peer_ref(ref):
        return ("peer", f"{ref.get('place_id')}\0{ref.get('link_id')}")
    if is_work_ref(ref):
        return str(ref.get("descriptor") or ""), str(ref.get("store") or "")
    if is_remote_ref(ref):
        import json

        place = json.dumps([str(ref["connection"]), str(ref.get("ssh_host") or ""), str(ref.get("engine_home") or ""),
                            str(ref.get("principal") or "")])
        return f"remote:{place}", str(ref.get("store") or "")
    return None


def registration_engine(record: Any) -> tuple:
    """Engine route and store for a registry duty. An unbound owned-engine row has (None, '').

    A START that says its store is unproven (``store_identity_unproven``) keeps its route with an unknown store:
    the store its reference names is the handshake's, never proof of where its POST lands. An older record
    without that fact keeps the store it saved (``daemon_store_id``, else its reference's)."""
    key = engine_key(record)
    if isinstance(record, dict) and record.get("store_identity_unproven") is True:
        return (key[0] if key else None, "")
    store = record.get("daemon_store_id") if isinstance(record, dict) else getattr(record, "daemon_store_id", "")
    return (key[0] if key else None, str(store or (key[1] if key else "")))


def may_share_registration(left: Any, right: Any) -> bool:
    """A missing store can hold a removal. Only equal registration_engine keys discharge duties."""
    a, b = registration_engine(left), registration_engine(right)
    return a[0] == b[0] and (a[1] == b[1] or not a[1] or not b[1])


def engine_groups(*collections: Iterable[Any]) -> List[Tuple[dict, List[List[Any]]]]:
    """Split parallel collections (runs, pending invocations) by bound engine, the owned engine's group first;
    each group keeps one list per collection, in order. One group with an empty reference: nothing is bound."""
    groups: Dict[Any, Tuple[dict, List[List[Any]]]] = {None: ({}, [[] for _ in collections])}
    for index, items in enumerate(collections):
        for item in items or ():
            key = engine_key(item)
            if key not in groups:
                groups[key] = (dict(recorded_ref(item)), [[] for _ in collections])
            groups[key][1][index].append(item)
    owned = groups.pop(None)
    return [owned, *groups.values()]


# --- gateways ------------------------------------------------------------------------------------------

def _unavailable(code: str, message: str) -> ClaudexorUnavailable:
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    return ClaudexorUnavailable(code, message)


def bound_store_refusal(code: str, message: str, observed_ref: dict) -> ClaudexorUnavailable:
    """Store-only refusal at the observed route, not a failed SSH principal or a changed policy."""
    exc = _unavailable(code, message)
    key = engine_key(observed_ref)
    exc.store_refusal_route = key[0] if key else None
    return exc


def _paths_admitted(request: Dict[str, Any]) -> None:
    if refusal := request_paths_refusal(request):
        raise _unavailable("work_path_unmapped", refusal)


@functools.lru_cache(maxsize=1)
def _work_gateway_class():
    from ouroboros.gateways.claudexor import ClaudexorGateway

    class WorkEngineGateway(ClaudexorGateway):
        """The work engine's transport: its run detail's ``runDir`` is a path inside the domain, so it is moved to
        ``workRunDir`` and no reader on the service dereferences it; a start names only paths the domain sees."""

        engine_ref: Optional[dict] = None

        def get_run(self, run_id: str, *, timeout_sec: Optional[float] = None,
                    timeline_facts: bool = False) -> Dict[str, Any]:
            detail = super().get_run(run_id, timeout_sec=timeout_sec, timeline_facts=timeline_facts)
            summary = detail.get("summary") if isinstance(detail, dict) else None
            if isinstance(summary, dict) and "runDir" in summary:
                detail["summary"] = {**{k: v for k, v in summary.items() if k != "runDir"},
                                     "workRunDir": summary["runDir"]}
            return detail

        def start_run(self, request: Dict[str, Any], *, idempotency_key: str = "") -> Dict[str, Any]:
            from ouroboros.delegate_engine_claims import before_create

            _paths_admitted(request)
            before_create(idempotency_key, functools.partial(_paths_admitted, request))  # again at a claimed create
            return super().start_run(request, idempotency_key=idempotency_key)

    return WorkEngineGateway


def work_gateway(ref: dict, *, timeout_sec: Optional[float] = None) -> Any:
    """An authenticated gateway to the work engine ``ref`` names, as this generation's policy reaches it; a policy
    that names another engine or none refuses, and a different store refuses a reference that names its own."""
    from ouroboros.gateways.claudexor import _endpoint_from_descriptor

    domain = current()
    descriptor = str(ref.get("descriptor") or "")
    if domain is None or not domain.engine_descriptor:
        raise _unavailable("execution_domain_unavailable", "This work belongs to the deployment's work engine, which "
                           "this server generation's policy no longer names; it is kept, not moved to another engine.")
    if descriptor and descriptor != domain.engine_descriptor:
        raise _unavailable("execution_domain_changed", "This work belongs to a work engine this generation's policy "
                           "no longer names; it is kept, not moved to the engine the policy names now.")
    gateway = _work_gateway_class()(_endpoint_from_descriptor(pathlib.Path(domain.engine_descriptor)))
    try:
        gateway.handshake(**({"timeout_sec": timeout_sec} if timeout_sec is not None else {}))
        store = str(gateway.store_identity or "")
        observed = {"kind": WORK_ENGINE, "descriptor": domain.engine_descriptor, "store": store}
        if not store:
            raise bound_store_refusal("work_engine_identity_unproven", "The work engine did not prove its store "
                                      "identity, so its answers could not be told apart from another engine's; "
                                      "nothing was done.", observed)
        if ref.get("store") and ref["store"] != store:
            raise bound_store_refusal("work_engine_store_changed", "The work engine now serves another store than "
                                      "the one this work was recorded in; its answers speak only for that store, "
                                      "so nothing was done.", observed)
        gateway.engine_ref = observed
    except BaseException:
        gateway.close()
        raise
    return gateway


def native_gateway(engine: str = "", *, start_owned: bool = True, **owned_kwargs: Any) -> Any:
    """The engine a NEW native run and its route checks use: a route's named remote engine, else the domain's work
    engine, else the owned engine. A local inventory read can set ``start_owned=False`` to attach without starting
    the owned engine. A configured work engine is always attach-only and never falls back to the owned one."""
    domain = current()
    if engine:
        if domain is not None:
            raise _unavailable("remote_engine_not_permitted", "This deployment's execution domain owns every native "
                               f"run, so the remote engine {engine!r} a route names is not used; nothing was started.")
        from ouroboros import remote_engines

        return remote_engines.gateway(engine)
    if domain is None:
        from ouroboros import claudexor_daemon

        open_owned = claudexor_daemon.ensure_owned_gateway if start_owned else claudexor_daemon.read_owned_gateway
        return open_owned(**owned_kwargs)
    if not domain.engine_descriptor:
        raise _unavailable("work_engine_unconfigured", "This deployment's execution domain names no work engine, "
                           "and native sessions never run on the service; nothing was started.")
    return work_gateway({"kind": WORK_ENGINE, "descriptor": domain.engine_descriptor})


def bound_gateway(ref: Any, *, timeout_sec: Optional[float] = None, attach: bool | Callable[[], bool] = True) -> Any:
    """The one resolver of a recorded engine kind: ``work`` -> its work engine (``work_gateway``), ``remote`` -> the
    named computer's engine over SSH (``remote_engines.bound_gateway``), ``peer`` -> the linked Ouroboros's server
    (``gateways.peer.peer_gateway``), ``None`` for the owned engine, which each caller's own ``default()`` answers.
    ``run_gateway``, ``engine_factory`` and ``EngineClients`` resolve through it, so a bound record's wait, cancel,
    answer, supervision and collection reach its own engine, after a restart too, and never the owned Claudexor
    engine."""
    if is_peer_ref(ref):
        from ouroboros.gateways.peer import peer_gateway

        return peer_gateway(ref, timeout_sec=timeout_sec)
    if is_remote_ref(ref):
        from ouroboros import remote_engines

        return remote_engines.bound_gateway(ref, timeout_sec=timeout_sec, attach=attach)
    if is_work_ref(ref):
        return work_gateway(ref, timeout_sec=timeout_sec)
    return None


def run_gateway(record: Any, default: Callable[[], Any], *, timeout_sec: Optional[float] = None, attach: bool = True) -> Any:
    """The gateway of the engine ``record`` is bound to: ``default()`` for the owned engine (the caller's own
    discovery, unchanged), else the recorded work, remote or peer engine, its handshake bounded by ``timeout_sec``.
    Every path that gives a task its remote run again passes here: a stop Emergency Stop owes that run is carried
    out and proven first (``remote_stops.discharged``), or the run is refused."""
    ref = recorded_ref(record)
    if not is_bound_ref(ref):
        return default()
    gateway = bound_gateway(ref, timeout_sec=timeout_sec, attach=False) if not attach else bound_gateway(ref, timeout_sec=timeout_sec)
    if is_remote_ref(ref):
        from ouroboros.remote_stops import discharged

        return discharged(record, gateway)
    return gateway


def engine_factory(ref: dict, default: Callable[[], Any], *, attach: bool | Callable[[], bool] = True) -> Callable[[], Any]:
    if not is_bound_ref(ref):
        return default
    if is_remote_ref(ref) and callable(attach):
        return lambda: bound_gateway(ref, attach=attach)  # do not freeze admission before the SSH attach lock
    return lambda: (bound_gateway(ref) if (attach() if callable(attach) else attach)
                    else bound_gateway(ref, attach=False))


class _Unreachable:
    """A work engine this pass cannot reach now: each operation raises its typed cause, so every caller keeps its
    own transport-failure handling (wait for a later pass), and no store identity answers for anything."""

    store_identity = ""
    engine_version = ""
    engine_ref = None  # bound to nothing: never the engine any record names

    def __init__(self, cause: BaseException) -> None:
        self._cause = cause

    def close(self) -> None:
        """Nothing was opened."""

    def __getattr__(self, _name: str) -> Callable[..., Any]:
        def unreachable(*_args: Any, **_kwargs: Any) -> Any:
            raise _unavailable(str(getattr(self._cause, "code", "") or "work_engine_unreachable"), str(self._cause))
        return unreachable


class EngineClients:
    """The engines one pass reaches for many runs and engine-held objects (``delegate_collection``,
    ``review_thread_retention``): ``owned()`` for the owned engine, and one reused client per bound work engine,
    opened outside the caller's lock on first need, dropped after a transport fault, closed with its owner."""

    def __init__(self, owned: Optional[Callable[[], Any]] = None, *, attach: bool = True) -> None:
        self._owned, self._attach = owned, attach
        self._lock = threading.Lock()
        self._clients: Dict[Tuple[str, str], Any] = {}

    def held(self, record: Any) -> Any:
        with self._lock:
            return self._clients.get(engine_key(record))

    def get(self, record: Any) -> Any:
        """The client of the work, remote or peer engine ``record`` is bound to (``bound_gateway``'s refusals raise;
        an unbound record reaches ``work_gateway``, which refuses it)."""
        client = self.held(record)
        if client is not None:
            return client
        ref = recorded_ref(record)
        client = (bound_gateway(ref) if self._attach else bound_gateway(ref, attach=False)) or work_gateway(ref)
        with self._lock:
            kept = self._clients.setdefault(engine_key(record), client)
        if kept is not client:
            client.close()
        return kept

    def reach(self, record: Any) -> Any:
        """``record``'s own engine: ``owned()`` when unbound, else its work, remote or peer engine's client, or a
        stand-in raising the typed cause while that engine cannot be reached (what it holds waits for a later pass)."""
        if not is_bound_ref(recorded_ref(record)):
            return self._owned() if self._owned is not None else None
        try:
            return self.get(record)
        except Exception as exc:
            return _Unreachable(exc)

    def for_store(self, store_id: Any = "", *, engine_ref: Optional[dict] = None) -> Any:
        """The engine whose store answers for ``store_id``: the owned engine unless the domain's work engine serves
        that store (a mismatch then keeps the caller waiting, as the store check of each owner decides). An object
        recorded on a named remote engine (``engine_ref``) is reached through that connection and store alone."""
        if is_remote_ref(engine_ref):
            return self.reach(engine_ref)
        owned = self._owned() if self._owned is not None else None
        if not store_id or str(getattr(owned, "store_identity", "") or "") == store_id or current() is None:
            return owned  # a remote engine is reached only by its recorded connection, never found by a store
        work = self.reach({"kind": WORK_ENGINE})
        return work if str(getattr(work, "store_identity", "") or "") == store_id else owned

    def drop(self, client: Any = None) -> bool:
        """Close ``client`` (every work client when ``None``); whether this owner held what it closed."""
        with self._lock:
            gone = [held for held in self._clients.values() if client is None or held is client]
            self._clients = {key: held for key, held in self._clients.items() if held not in gone}
        for held in gone:
            held.close()
        return bool(gone)


def start_engine(drive: Any, retry_token: str = "", continuation_token: str = "", route: Any = None,
                 *, placement: Any = None) -> Tuple[dict, Any]:
    """``(custody facts, gateway)`` of one delegate start: a retry replays the engine its pending invocation recorded,
    a continuation its predecessor's, a fresh start ``native_gateway`` (the remote engine ``route`` names, if any).
    The facts ride the pending invocation before the POST and the STARTED row (``{}`` for the owned engine, so those
    rows stay as they were)."""
    if retry_token or continuation_token:
        try:
            if retry_token:
                from ouroboros.delegate_invocation import invocation_record

                record = ref = recorded_ref(invocation_record(drive, retry_token) or {})
            else:
                from ouroboros.delegate_custody_current import runs as current_runs

                record = current_runs(drive, "run_id=?", (continuation_token,)).get(continuation_token)
                ref = recorded_ref(record)
        except Exception as exc:  # the binding decides the engine: unread, nothing is sent anywhere
            raise _unavailable("engine_binding_unreadable", "The engine this start must reuse could not be read "
                               f"({type(exc).__name__}); nothing was started.") from exc
        if retry_token and is_remote_ref(ref):  # an owed start is found again by the sweep, never re-sent
            from ouroboros.remote_stops import refuse_owed_start

            refuse_owed_start(drive, retry_token)
        from ouroboros import claudexor_daemon

        gateway = run_gateway(record, claudexor_daemon.ensure_owned_gateway)  # a continued run's owed stop first
        # An addressed answer can use retained questions. Its thread still belongs to the recovered plan's store.
        if not retry_token and getattr(record, "mode", None) == "plan" and (refusal := run_store_refusal(gateway, record)):
            gateway.close()
            raise refusal
    else:
        engine = str(getattr(route, "engine", "") or "")
        gateway = native_gateway(engine=engine) if engine else native_gateway()
        if placement is not None:
            from ouroboros.delegate_start_claims import check_computer_gateway

            try:
                check_computer_gateway(gateway, placement)
            except BaseException:
                gateway.close()
                raise
        if getattr(route, "workspace", "") and is_remote_ref(getattr(gateway, "engine_ref", None)):
            gateway.engine_ref = {**gateway.engine_ref, "workspace": str(route.workspace)}  # ``remote_workspace``
    ref = getattr(gateway, "engine_ref", None)
    if is_remote_ref(ref):
        gateway.custody_root = drive  # where its POST handoff is recorded (``remote_engines``)
    return ({"engine_ref": dict(ref)} if is_bound_ref(ref) else {}), gateway


def seat_gateway(record: Any, root: str, engine: str = "", custody_root: Any = None) -> Tuple[dict, Any]:
    """``(custody facts, gateway)`` of one review seat: a recovered invocation's recorded engine, else the native
    engine (the remote one a seat's route names stages the root on its host, recording its start phases in
    ``custody_root``), whose domain must see the seat's root at the same address."""
    if record:
        from ouroboros import claudexor_daemon

        gateway = run_gateway(record, claudexor_daemon.ensure_owned_gateway)
    else:
        if not engine and (refusal := request_paths_refusal({"scope": {"root": root}})):
            raise _unavailable("work_path_unmapped", refusal)
        gateway = native_gateway(engine=engine) if engine else native_gateway()
    ref = getattr(gateway, "engine_ref", None)
    if is_remote_ref(ref) and custody_root is not None:
        gateway.custody_root = custody_root  # where its start phases are recorded (``remote_engines``)
    return ({"engine_ref": dict(ref)} if is_bound_ref(ref) else {}), gateway


# --- attached launches: stdio MCP servers, skill scripts, dependency builds -----------------------------

# The container keeps its own shell state, and every home, temp folder, login or bytecode cache the caller merely
# inherited from the service (the same value as the service's own); a value the caller chose itself rides along.
_CONTAINER_ENV = frozenset({"PWD", "OLDPWD", "SHELL"})
_INHERITED_ENV = frozenset({"HOME", "TMPDIR", "TMP", "TEMP", "USER", "LOGNAME", "USERNAME", "PYTHONPYCACHEPREFIX",
                            "USERPROFILE", "APPDATA", "LOCALAPPDATA", "SYSTEMROOT"})
# The service-side CLI's own lookup and configuration: never forwarded into the container.
_CLI_ENV = ("PATH", "HOME", "DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG", "DOCKER_CERT_PATH", "DOCKER_TLS_VERIFY")


@dataclass
class AttachedLaunch:
    """One process the pinned executor runs with its standard streams attached to the service's Docker CLI.

    ``argv``/``env`` are what the host starts (the CLI); ``pidfile`` is the launched group's leader in the
    container, then ``completed``. ``adopt`` writes the executor's foreground record before the start, so Stop and
    Panic settle the container side through the executor's own records (``workspace_executor``); ``settle``
    confirms the group ended (stopping it when it did not) and retires the record; ``abandon`` retires the record of
    a start that never happened. Ending the CLI alone never ends the process in the container."""

    argv: List[str]
    env: Dict[str, str]
    container: str
    pidfile: str
    backend_cwd: str = ""
    record: Optional[pathlib.Path] = None

    def require_cli(self) -> None:
        """The one positive pre-spawn proof a caller may abandon on: the service finds no Docker CLI on the launch's
        own search path, so nothing can start (``process_not_started``). Any failure after this point may follow a
        spawn, and is settled (``settle``), never abandoned."""
        import errno
        import shutil

        if shutil.which(self.argv[0], path=self.env.get("PATH", "")) is None:
            missing = FileNotFoundError(errno.ENOENT, "the service has no Docker CLI to start this work-domain "
                                        "process; nothing was started", self.argv[0])
            missing.process_not_started = True
            raise missing

    def adopt(self, drive_root: Any = None) -> None:
        from ouroboros import workspace_executor as executor

        self.record = executor._register_process(executor._custody_drive_root(drive_root or _data_root()), {
            "record_type": "foreground", "executor_type": "docker_exec", "executor_id": "deployment",
            "host_pid": 0, "container_name": self.container, "backend_pidfile": self.pidfile,
            "backend_cwd": self.backend_cwd, "cmd": executor._redacted_cmd(self.argv[-1:])})

    def settle(self) -> bool:
        from ouroboros import workspace_executor as executor

        done = executor._cleanup_docker_exec_timeout(self.container, self.pidfile)
        return bool(done and (self.record is None or executor._retire_docker_completion(self.record)))

    def abandon(self) -> None:
        from ouroboros import workspace_executor as executor

        executor._forget_process(self.record)


def _data_root() -> pathlib.Path:
    from ouroboros import config

    return pathlib.Path(config.DATA_DIR)


def attached_launch(cmd: List[str], cwd: Any = None, env: Optional[Dict[str, str]] = None) -> Optional[AttachedLaunch]:
    """``None`` unmanaged. Under a managed domain, ``cmd`` as its pinned executor runs it with the host's stdin,
    stdout and stderr; a working directory or a path-valued variable the domain does not see at the same address
    refuses before anything starts (``ManagedPathRefused``), and nothing runs on the service instead, as does a
    ``network: none`` container that has a network (``_network_none``). What the caller only inherited from the
    service and its scope markers stay on the service (``_work_env``); its own PATH entries precede the container's."""
    import shlex

    from ouroboros.workspace_executor import _docker_env_command, _docker_exec_wrapper
    from ouroboros.workspace_executor_paths import ManagedPathRefused

    domain = current()
    if domain is None:
        return None
    executor = domain.executor
    backend_cwd = map_host_path(executor, pathlib.Path(cwd)) if cwd else ""
    target = _work_env(env)
    unseen = sorted(key for key, value in target.items() if _unseen_paths(executor, value))
    if unseen:
        raise ManagedPathRefused(f"{', '.join(unseen)} name paths outside this deployment's execution domain; nothing "
                                 "was started, and nothing runs on the service instead")
    if executor.network == "none":  # the selected contract, checked before each start as the executor's own starts are
        _network_none(executor)
    prefix = f"OUROBOROS_PROCESS_ENV_{uuid.uuid4().hex}_"
    aliases = {key: f"{prefix}{index}" for index, key in enumerate(target)}
    pidfile = f"/tmp/ouroboros-exec-{uuid.uuid4().hex}.pid"  # the executor's foreground pidfile form
    command = _docker_env_command(shlex.join(str(part) for part in cmd), aliases)
    if "PATH" in aliases:  # the caller's own entries first, then the container's own search
        command = command.replace(f'PATH="${{{aliases["PATH"]}}}"', f'PATH="${{{aliases["PATH"]}}}:$PATH"', 1)
    wrapper = _docker_exec_wrapper(command, pidfile)
    argv = ["docker", "exec", "-i", *[part for alias in aliases.values() for part in ("--env", alias)],
            *(["--workdir", backend_cwd] if backend_cwd else []), executor.container_name, "sh", "-c", wrapper]
    cli_env = {key: os.environ[key] for key in _CLI_ENV if key in os.environ}
    cli_env.update({key: value for key, value in (env or {}).items() if key.startswith("OURO_")})  # host census
    cli_env.update({aliases[key]: value for key, value in target.items()})
    return AttachedLaunch(argv, cli_env, executor.container_name, pidfile, backend_cwd)


def _network_none(executor: ExecutorRef) -> None:
    """``network: none`` holds only while its container has no network: the executor's own check
    (``workspace_executor._assert_docker_network_none``); whatever it raises, nothing was started."""
    from ouroboros import workspace_executor

    try:
        workspace_executor._assert_docker_network_none(executor.container_name)
    except RuntimeError as refused:
        refused.process_not_started = True
        raise
    except Exception as exc:  # an unanswered check proves nothing: refused, as a different network would be
        refused = RuntimeError(f"the network of executor container {executor.container_name} could not be checked "
                               f"({type(exc).__name__}); nothing was started")
        refused.process_not_started = True
        raise refused from exc


def _work_env(env: Optional[Dict[str, str]]) -> Dict[str, str]:
    """The variables the launched process receives in the container (``attached_launch``)."""
    service_path = set(os.environ.get("PATH", "").split(os.pathsep))
    target = {}
    for key, value in (env or {}).items():
        value = str(value)
        if key.startswith("OURO_") or key in _CONTAINER_ENV or (key in _INHERITED_ENV and value == os.environ.get(key)):
            continue
        if key == "PATH":  # the service's own search is the service's: only the caller's additions cross
            value = os.pathsep.join(part for part in value.split(os.pathsep) if part and part not in service_path)
            if not value:
                continue
        target[key] = value
    return target


def _unseen_paths(executor: ExecutorRef, value: str) -> bool:
    """Whether a variable's value names an absolute path (or a path list) the domain does not map identically."""
    for part in value.split(os.pathsep):
        if part.startswith("/") and not part.startswith("//") and part != "/dev/null":  # no URL ``//host``, no device
            try:
                if map_host_path(executor, pathlib.Path(part)) != posixpath.normpath(part):
                    return True
            except ValueError:
                return True
    return False


# --- what a skill's own processes keep -----------------------------------------------------------------

def skill_state_dir(drive_root: Any, name: str) -> pathlib.Path:
    """The folder a skill's own processes keep their runtime state in: its ``OUROBOROS_SKILL_STATE_DIR``, Deno's write
    permission and Go's cache, packages and build output (``tools/skill_exec``), one path for all of them.

    Unmanaged, the skill's state folder under the data root, as before (``skill_loader.skill_state_dir``). Managed,
    ``execution.skill_state_root``/<canonical skill name>: a folder of the work domain's own, made there as its user.
    The service's records about the skill (review, grants, enablement) stay in the service's state folder; none of
    them is mounted or copied, and runtime bytes an earlier run kept there are not migrated. A domain naming no such
    root refuses before anything starts (``ManagedPathRefused``)."""
    from ouroboros.contracts.skill_manifest import canonical_skill_name
    from ouroboros.workspace_executor_paths import ManagedPathRefused

    domain = current()
    if domain is None:
        from ouroboros.skill_loader import skill_state_dir as service_state_dir

        return service_state_dir(drive_root, name)
    if not domain.skill_state_root:
        raise ManagedPathRefused("This deployment's execution domain names no skill_state_root, where a skill's own "
                                 "processes keep their state; nothing was started, and nothing runs on the service "
                                 "instead")
    path = pathlib.Path(domain.skill_state_root) / canonical_skill_name(name)
    _work_command(domain, "mkdir", "-p", "--", str(path))
    return path


@contextlib.contextmanager
def build_dir(parent: Any, prefix: str) -> Iterator[str]:
    """A private folder for one build's output inside ``parent`` (a ``skill_state_dir``), removed after: a temporary
    folder unmanaged; managed, made and removed in the work domain as its user, never on the service."""
    domain = current()
    if domain is None:
        with tempfile.TemporaryDirectory(prefix=prefix, dir=parent) as directory:
            yield directory
        return
    path = f"{parent}/{prefix}{uuid.uuid4().hex}"
    _work_command(domain, "mkdir", "--", path)
    try:
        yield path
    finally:
        try:
            _work_command(domain, "rm", "-rf", "--", path)
        except Exception:  # the build's own answer stands; the folder stays in the work domain's state
            log.warning("Build folder %s was not removed from the work domain", path, exc_info=True)


def _work_command(domain: ExecutionDomain, *argv: str) -> None:
    """One short command in the work container as its own user (a folder made or removed there). Its name resolves
    inside the work domain, so it is the work's code: ``network: none`` is checked first (``_network_none``), whose
    refusal alone proves nothing started. A command the CLI did not confirm may have run there: it raises saying so,
    never marked as not started."""
    if domain.executor.network == "none":
        _network_none(domain.executor)
    try:
        result = _docker("exec", domain.executor.container_name, *argv)
    except Exception as exc:
        result = subprocess.CompletedProcess(argv, -1, "", f"{type(exc).__name__}: {exc}")
    if result.returncode != 0:
        raise RuntimeError(f"The work domain did not confirm {argv[0]} for {argv[-1]} "
                           f"({(result.stderr or '').strip()[:300] or result.returncode}); it may have run there, "
                           "and nothing after it was started")


# --- what crosses into the domain ----------------------------------------------------------------------

def _request_paths(request: Dict[str, Any]) -> List[str]:
    scope = request.get("scope") if isinstance(request.get("scope"), dict) else {}
    execution = request.get("execution") if isinstance(request.get("execution"), dict) else {}
    roots = execution.get("auxiliaryWritableRoots") if isinstance(execution.get("auxiliaryWritableRoots"), list) else []
    return [str(path) for path in (scope.get("root"), execution.get("workspaceRoot"), *roots) if path]


def request_paths_refusal(request: Dict[str, Any]) -> str:
    """Why a native run's request names a path the domain does not see at the same address; "" when none.

    The work engine and its sessions read the request, the instructions and every host reference in the domain:
    a path is usable there only when the domain's mapping is identity for it."""
    domain = current()
    if domain is None:
        return ""
    unseen = []
    for path in _request_paths(request):
        try:  # the literal path is what the engine reads: its address there must be that same spelling
            if map_host_path(domain.executor, pathlib.Path(path)) != posixpath.normpath(path):
                unseen.append(path)
        except ValueError:
            unseen.append(path)
    if not unseen:
        return ""
    return (f"This deployment's work engine would not see {', '.join(sorted(set(unseen)))} at the same address: its "
            "execution domain maps only its work paths, so the run was not started. Choose a folder inside them.")


# --- Panic ---------------------------------------------------------------------------------------------

def _docker(*args: str, panic: bool = False) -> subprocess.CompletedProcess:
    """One Docker CLI call. ``panic``: Panic's own. It carries no scope marker of this installation: Panic ends every
    process that does, and would end its own request to Docker before Docker read it. Nor does a kill hold a pipe of
    this server, which closes with it and would end the call at its first word."""
    from ouroboros.platform_layer import bootstrap_process_path
    from ouroboros.process_census import shed_scopes

    bootstrap_process_path()
    stream = subprocess.DEVNULL if args[0] == "kill" else subprocess.PIPE
    return subprocess.run(["docker", *args], stdin=subprocess.DEVNULL, stdout=stream, stderr=stream, text=True,
                          timeout=_DOCKER_TIMEOUT_SEC, env=shed_scopes(os.environ, keep_prefixes=()) if panic else None)


def panic_scope() -> Tuple[Tuple[str, ...], str]:
    """By a usable policy: the containers Panic stops, and the work's own one that the policy leaves out ("" when none)."""
    try:
        domain = current()
    except Exception:
        return (), ""
    return (domain.dedicated_containers, domain.left_by_panic) if domain is not None else ((), "")


def say_what_panic_leaves() -> None:
    """Said at every start, before any Panic: the container the work runs in is not on the policy's list."""
    if left := panic_scope()[1]:
        log.warning("Panic will not stop the work container by its name %s: execution.dedicated_containers does not list "
                    "that name", left)


def _named(name: str) -> Tuple[str, bool]:
    """The id of the container the administrator wrote as ``name``, and whether it runs; ``("", False)`` when there is
    none. Docker also reads a word as the start of an id: one as long as the short id it prints is that container's,
    a shorter one can be a stranger's, so it proves nothing."""
    answer = _docker("container", "inspect", "-f", "{{.Id}} {{.State.Running}} {{.Name}}", name, panic=True)
    if answer.returncode != 0:
        if "no such container" in answer.stderr.lower():
            return "", False
        raise RuntimeError(answer.stderr.strip()[:200] or f"docker ended with {answer.returncode}")
    identity, running, bears = answer.stdout.split()
    if bears.lstrip("/") != name and not (len(name) >= 12 and identity.startswith(name)):
        raise RuntimeError(f"no container is named {name}: Docker reads it as the start of the id of {bears.lstrip('/')}")
    return identity, running != "false"


def panic_request(name: str) -> Dict[str, Any]:
    """Panic's request for one of its containers: ``docker kill`` of whatever bears the name the administrator wrote.
    Each has a call of its own, sent at once: the hard exit follows within a fraction of a second, and Docker answers a
    kill only when its container has ended. Only a name of up to eleven hexadecimal digits, which can be the start of a
    stranger's id, is looked up first. The caller never waits; what the container settled into is ``panic_settle``'s."""
    target = name if len(name) >= 12 or name.strip("0123456789abcdef") else _named(name)[0]
    if not target:
        return {"requested": False, "error": "no container bears this name"}
    return {"requested": True, "returncode": _docker("kill", target, panic=True).returncode}


def panic_settle(data_dir: Any, name: str) -> Dict[str, Any]:
    """Whether one named container stopped: only Docker's answer that nothing by that name runs says so. Anything else
    is written down as unconfirmed."""
    try:
        identity, running = _named(name)
        unsure = f"still running as {identity[:12]}" if running else ""
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        unsure = f"{type(exc).__name__}: {exc}"
    if unsure:
        from ouroboros.utils import append_jsonl, utc_now_iso

        append_jsonl(pathlib.Path(data_dir) / "logs" / "supervisor.jsonl", {
            "ts": utc_now_iso(), "type": "process_stop_unconfirmed", "purpose": "execution_domain", "container": name,
            "reason": unsure})
    return {"stopped": not unsure, **({"unconfirmed": unsure} if unsure else {})}

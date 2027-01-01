"""Immutable protocol metadata for each engine's currently selected descriptor generation.

Liveness/admission probes remain fresh. Only model-call preparation reuses a
successful normal handshake; the route catalog is immutable within a generation,
which ends for it when a handshake there names another engine.
Each descriptor path (the owned engine's, a managed deployment's work engine's)
keeps only its current generation, so one engine's handshake never evicts the
other's. No client, token or historical generation is retained here.
"""
from __future__ import annotations

import copy
import hashlib
import pathlib
import threading
from concurrent.futures import Future, TimeoutError
from typing import Any, Mapping

STORE_IDENTITY = {"X-Claudexor-Store-Identity": "1"}  # opt-in ``storeId``: handshake, run start, thread turn
ACCOUNT_CREDITS_DETAIL = {"X-Claudexor-Account-Credits": "1"}  # response fields only; never an approval
RUN_DETAIL_HEADERS = {**ACCOUNT_CREDITS_DETAIL, "X-Claudexor-Failure-Codes": "4"}  # opt-in v4 failure vocabulary (incl. claude_stdout provider_refused)
ATTACHMENT_INPUT_LIMITS = {"X-Claudexor-Attachment-Input-Limits": "1"}  # opt-in aggregate attachment bounds
_lock = threading.Lock()
_generations = {}  # descriptor path -> [generation key, handshake body, catalog future, last proven store]


# The catalog spelling of the live-message route (Express-style template, the
# same shape as ``/v2/runs/:id/control`` and the interaction-answer row).
RUN_MESSAGE_OPERATION = ("POST", "/v2/runs/:id/messages")


def run_message_supported(operations: list[dict]) -> bool:
    """Does this engine's own route catalog list ``POST /v2/runs/:id/messages``?

    Presence is negotiated structurally, like every other route here: an engine
    older than the live-message release answers a route 404, which the verb must
    never reach (a 404 is otherwise the daemon's "no such run").
    """
    method, path = RUN_MESSAGE_OPERATION
    return any(
        operation.get("method") == method and operation.get("path") == path
        for operation in operations if isinstance(operation, dict)
    )


def has_native_turn_effort(report: Mapping[str, Any]) -> bool:
    """Whether the validated resolution carries the native turn's own effort."""
    # 2026-12-15: native Codex app-server 0.177.1 loopback with a mode-declaring catalog and scripted response.
    # Claudexor records the owned turn's turn_context.effort, not a raw provider response. Recheck changed
    # source schemas; an unrecognized source leaves this observation missing instead of falsely confirmed.
    return report.get("observed") is not None and report.get("observedSource") == "codex.turn_context.effort"


def descriptor_stamp(path):
    try:
        stat = pathlib.Path(path).stat()
        return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size
    except OSError:
        return None


def endpoint_generation(endpoint):
    path = getattr(endpoint, "descriptor_path", "")
    stamp = getattr(endpoint, "descriptor_identity", None)
    if not path or not stamp or descriptor_stamp(path) != stamp:
        return None
    return path, stamp, hashlib.sha256(endpoint.token.encode()).hexdigest()


def _select(key):
    """This descriptor's current generation, replacing an older one of the same path (lock held)."""
    entry = _generations.get(key[0])
    if entry is None or entry[0] != key:
        entry = _generations[key[0]] = [key, None, None, ""]
    return entry


def _current(key):
    entry = _generations.get(key[0]) if key is not None else None
    return entry if entry is not None and entry[0] == key else None


def _engine_of(body):
    """``(version, sha)`` of the engine a kept handshake names, empty where it names none."""
    engine = (body or {}).get("engine")
    engine = engine if isinstance(engine, dict) else {}
    return str(engine.get("version") or ""), str(engine.get("sha") or "")


def _still_its_engine(entry, gateway):
    """Whether the newest handshake of a generation names no other engine than the one this gateway shook hands with
    (either may be unnamed: a local read shakes none). An engine replaced behind one address and token (a tunnel's)
    keeps both, and its operation catalog is its own."""
    newest = _engine_of(entry[1])
    own = str(getattr(gateway, "engine_version", "") or ""), str(getattr(gateway, "engine_build_sha", "") or "")
    return own == newest or ("", "") in (own, newest)


def remember_handshake(gateway, body):
    gateway._store_identity = body.get("storeId") if isinstance(body.get("storeId"), str) else ""
    key = endpoint_generation(gateway._endpoint)
    if key is not None:
        kept = copy.deepcopy(body) if body.get("servingMode") != "recovery_only" else None
        with _lock:
            entry = _select(key)
            if kept is None or _engine_of(entry[1]) != _engine_of(kept):
                entry[2] = None  # read from the engine that answered before this one
            entry[1] = kept
            if gateway._store_identity:
                entry[3] = gateway._store_identity  # recovery_only still proves which store answered


def current_store_identity(gateway) -> str:
    """A newer handshake can contradict this gateway even while its SSH forward stays open."""
    key = endpoint_generation(gateway._endpoint)
    if key is None:
        return ""
    with _lock:
        entry = _current(key)
        if entry is not None and entry[3] and entry[3] != gateway._store_identity:
            return ""
        return gateway._store_identity


def remembered_engine(gateway):
    """``(version, build sha)`` a remembered handshake proved for THIS gateway's descriptor
    generation (one daemon process, one engine build), or ``None``: no new request is made."""
    key = endpoint_generation(getattr(gateway, "_endpoint", None))
    with _lock:
        entry = _current(key)
        engine = (entry[1] or {}).get("engine") if entry is not None else None
    return (str(engine.get("version") or ""), str(engine.get("sha") or "")) if isinstance(engine, dict) else None


def current_engine():
    """The whole ``remembered_engine`` of the descriptor ``model_gateway`` selects, else ``None`` (no handshake of that
    generation remembered, or an identity without its build sha): the descriptor is read, no request is made."""
    from types import SimpleNamespace
    from ouroboros.claudexor_daemon import attach_home, attached_endpoint, owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, discover_daemon_at

    try:
        home = attach_home()
        engine = remembered_engine(SimpleNamespace(_endpoint=attached_endpoint(home) if home is not None
                                                   else discover_daemon_at(owned_config_dir())))
    except ClaudexorUnavailable:
        return None
    return engine if engine and all(engine) else None


def _whole_build(engine, ref=None):
    """An engine's version and build sha, a remote one's (``ref``) after where it runs and its store; ``None`` while any
    part is unproven."""
    at = ("remote", *(ref.get(key) for key in ("connection", "ssh_host", "engine_home", "store"))) if ref else ()
    build = tuple(str(part or "") for part in (*at, *engine))
    return build if all(build) else None


def serving_build(connection: str = ""):
    """The exact build of the engine a target's ``connection`` names: This Mac's (``current_engine``), or a remote
    engine's (connection, address, home and store as its tunnel proved them; version and build sha as the newest
    handshake through it did, since an engine replaced behind the same address leaves the tunnel's own facts as they
    were); ``None`` while unproven. What an engine declares (a source's processing list, its cache options) is kept
    under this key, so one engine's declaration never answers for another's. No request is made."""
    if not connection:
        return current_engine()
    from types import SimpleNamespace
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_engines import bound_endpoint, published

    facts = {**(published(connection) or {}), "connection": connection}
    try:
        newest = remembered_engine(SimpleNamespace(_endpoint=bound_endpoint(facts)))
    except ClaudexorUnavailable:
        newest = None
    return _whole_build(newest or (facts.get("engine_version"), facts.get("engine_build_sha")), facts)


def reached_build(gateway, *, now=False):
    """``serving_build`` of the engine an opened ``gateway`` reached, by this gateway's own handshake: the one its reads
    and its request were meant for, whatever a later handshake finds at the same address. ``now``: by that later one,
    where one is remembered. No request is made."""
    ref = getattr(gateway, "engine_ref", None)
    engine = (remembered_engine(gateway) if now else None) or (
        getattr(gateway, "engine_version", ""), getattr(gateway, "engine_build_sha", ""))
    return _whole_build(engine, ref if isinstance(ref, dict) and ref.get("kind") == "remote" else None)


def model_gateway(factory):
    """Use a proven generation, or let the existing owner ensure/probe it."""
    from ouroboros.claudexor_daemon import attach_home, attached_endpoint, get_owned_daemon, owned_config_dir
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable, discover_daemon_at

    try:
        home = attach_home()
        endpoint = attached_endpoint(home) if home is not None else discover_daemon_at(owned_config_dir())
    except ClaudexorUnavailable:
        return factory()
    key = endpoint_generation(endpoint)
    with _lock:
        entry = _current(key)
        body = copy.deepcopy(entry[1]) if entry is not None else None
    if body is None:
        return factory()
    gateway = ClaudexorGateway(endpoint)
    gateway._engine_version = str(body["engine"]["version"])
    gateway._engine_build_sha = str(body["engine"].get("sha") or "")
    gateway._store_identity = str(body.get("storeId") or "")
    daemon = get_owned_daemon()
    daemon._proven_engine_version = gateway.engine_version
    if home is None:
        daemon.reconcile_rotation(gateway)
    return gateway


def known_operations(gateway):
    """The catalog a read already fetched from THIS gateway's engine in its descriptor generation, else ``None`` (none
    read, one still in flight, or one that failed or was unreadable): no request is made and none is awaited."""
    key = endpoint_generation(getattr(gateway, "_endpoint", None))
    with _lock:
        entry = _current(key)
        pending = entry[2] if entry is not None and _still_its_engine(entry, gateway) else None
    if pending is None or not pending.done() or pending.exception() is not None:
        return None
    body = pending.result()
    return copy.deepcopy(body["operations"]) if catalog_readable(body) else None


def listed_operations(body) -> list:
    """The operation objects a ``GET /v2/operations`` answer lists. An answer without a list of operation objects
    (absent, not a list, or holding anything else) was not read: it raises the typed ``malformed_response`` every
    caller already meets for a body that is not JSON, so no reader takes it for an engine that lists nothing (an
    older engine's absence, which route memos would keep for the build) and the next read asks again."""
    listed = body.get("operations") if isinstance(body, dict) else None
    if isinstance(listed, list) and all(isinstance(row, dict) for row in listed):
        return listed
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    raise ClaudexorUnavailable("malformed_response", "Claudexor returned an operation catalog that is not a list of "
                               "operation objects for GET /v2/operations", status_code=200)


def _forget(key, pending):
    """Let the next read ask again: only this generation's own unsettled or unreadable read is dropped."""
    with _lock:
        current = _current(key)
        if current is not None and current[2] is pending:
            current[2] = None


def operations(gateway, fetch, *, timeout_sec=None):
    """Coalesce concurrent catalog reads; never hold the cache lock during I/O. Only a readable catalog
    (``catalog_readable``) is kept for the generation: a failed, empty or malformed answer is shared with the
    reads waiting on it, and the next read asks the same healthy descriptor again. A gateway whose engine was
    replaced there reads for itself: it neither takes the new engine's catalog nor leaves its own in its place."""
    key = endpoint_generation(gateway._endpoint)
    pending, owner = None, False
    with _lock:
        if key is not None and _still_its_engine(entry := _select(key), gateway):
            owner = entry[2] is None
            pending = entry[2] = entry[2] or Future()
    if pending is None:
        return fetch()
    if owner:
        try:
            body = fetch()
        except BaseException as exc:
            _forget(key, pending)
            pending.set_exception(exc)
        else:
            if not catalog_readable(body):  # an answer that says nothing is read again; its waiters still share it
                _forget(key, pending)
            pending.set_result(body)
    try:
        return copy.deepcopy(pending.result(timeout=timeout_sec))
    except TimeoutError as exc:
        from ouroboros.gateways.claudexor import ClaudexorUnavailable
        raise ClaudexorUnavailable("daemon_unreachable", "Catalog read is still unanswered",
                                  observation_timeout=True) from exc


# --- The operation catalog's declarations -------------------------------------------------------------
# What a served route catalog says the engine accepts, read from one operation's own descriptor.

HARNESS_MODELS_PATH = "/v2/harnesses/:id/models"


def _listed_parameters(operation: dict) -> list:
    """An operation's parameter objects; a ``parameters`` field that is not a list lists none."""
    parameters = operation.get("parameters")
    return [item for item in parameters if isinstance(item, dict)] if isinstance(parameters, list) else []


def operation_query_supported(operations: list[dict], *, method: str, path: str,
                              name: str, value: str) -> bool:
    """Negotiate an exact query value from the serving operation's descriptor. A malformed declaration declares
    nothing here; whether that is silence or an unread answer is ``model_families_declaration``'s distinction."""
    return any(
        operation.get("method") == method and operation.get("path") == path
        and any(parameter.get("name") == name and parameter.get("location") == "query"
                and isinstance(parameter.get("enum"), list) and value in parameter["enum"]
                for parameter in _listed_parameters(operation))
        for operation in operations if isinstance(operation, dict)
    )


def account_catalog_supported(operations: list[dict], path: str) -> bool:
    """Opt in only when this exact operation declares the accounts query view."""
    return operation_query_supported(operations, method="GET", path=path, name="view", value="accounts")


def input_classes_declared(operations: list[dict]) -> bool:
    """Whether the one ``GET /v2/model-sources`` descriptor declares ``includeInputClasses=true`` beside
    ``view=accounts``: the release that lists each source's inline input classes also checks a request's
    ``inputRequirements`` before dispatch (``llm_claudexor_inputs``). Values split across duplicate descriptors declare
    nothing. An older engine gets neither an inline original nor that field."""
    path = "/v2/model-sources"
    listed = [operation for operation in operations if isinstance(operation, dict)
              and operation.get("method") == "GET" and operation.get("path") == path]
    return len(listed) == 1 and all(operation_query_supported(listed, method="GET", path=path, name=name, value=value)
                                    for name, value in (("view", "accounts"), ("includeInputClasses", "true")))


def account_resource_capabilities(operations: list[dict]) -> dict[str, bool]:
    """Negotiate resource presentation and direct controls from the serving catalog."""
    def resource_view(method):
        return operation_query_supported(operations, method=method, path="/v2/quota",
                                         name="view", value="resources")

    ids = {row.get("id") for row in operations if isinstance(row, dict)}
    return {"read": resource_view("GET"), "refresh": resource_view("POST"),
            "reset": "post:account-resets" in ids,
            "inspect_reset": "get:account-resets.id" in ids}


def model_failure_evidence_supported(operations: list[dict]) -> bool:
    return operation_query_supported(operations, method="POST", path="/v2/model-operations",
                                     name="captureFailureEvidence", value="true")


def routes_listed(listed) -> bool:
    """A list of operation objects, at least one a route: a non-empty method and a path from the root (every engine
    lists its routes). Rows with empty strings route nothing, so such an answer is unread, never a kept absence."""
    return isinstance(listed, list) and all(isinstance(row, dict) for row in listed) and any(
        isinstance(row.get("method"), str) and row["method"].strip()
        and isinstance(row.get("path"), str) and row["path"].startswith("/") for row in listed)


def catalog_readable(body) -> bool:
    """Whether a ``GET /v2/operations`` answer can be kept as this generation's catalog: its routes are listed
    (``routes_listed``) and what it says about model families and context offers is readable (neither
    ``model_families_declaration`` nor ``model_contexts_declaration`` is ``unread``). Anything else was not
    read, so it is neither kept for the generation nor taken for an older engine's silence: the next read
    asks again."""
    listed = body.get("operations") if isinstance(body, dict) else None
    return (routes_listed(listed) and model_families_declaration(listed) != "unread"
            and model_contexts_declaration(listed) != "unread")


def model_families_declaration(operations) -> str:
    """``declared`` when the ONE harness-models ``GET`` operation lists both ``view=accounts`` and
    ``includeModelFamilies=true`` (families ride that view); ``undeclared`` for a listed catalog whose models
    operation lacks either (an older engine), or that has no such operation; ``unread`` when no routes were listed
    (``routes_listed``) or that operation is described twice, without a string method, with parameters that are
    present but not a list of parameter objects, or with an ``enum`` of either query parameter present but not a
    list of strings. Two rows never combine into one declaration."""
    return _models_query_declaration(operations, "includeModelFamilies")


def model_contexts_declaration(operations) -> str:
    """``model_families_declaration``'s reading of ``includeModelContexts=true``: the context offers
    (``context/<window>/<model>``) ride the same accounts view, declared apart from families."""
    return _models_query_declaration(operations, "includeModelContexts")


def _models_query_declaration(operations, name: str) -> str:
    if not routes_listed(operations):
        return "unread"
    described = [row for row in operations if row.get("path") == HARNESS_MODELS_PATH]
    if any(not isinstance(row.get("method"), str) for row in described):
        return "unread"
    rows = [row for row in described if row["method"] == "GET"]
    if not rows:
        return "undeclared"
    parameters = rows[0].get("parameters", [])
    if len(rows) > 1 or not isinstance(parameters, list) or not all(isinstance(item, dict) for item in parameters):
        return "unread"
    if any(item.get("name") in ("view", name) and item.get("location") == "query" and "enum" in item
           and not (isinstance(item["enum"], list) and all(isinstance(value, str) for value in item["enum"]))
           for item in parameters):
        return "unread"
    declares = lambda query, value: operation_query_supported(  # noqa: E731
        rows, method="GET", path=HARNESS_MODELS_PATH, name=query, value=value)
    return "declared" if declares("view", "accounts") and declares(name, "true") else "undeclared"

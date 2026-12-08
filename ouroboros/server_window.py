"""The window an OpenAI-compatible server states about itself, read from its own documented GETs.

Each reader names the server, the documented path and the field (``READERS``, ``MODELS_FIELDS``). The window read
here is the one serving buffer the input and the reply share, per request (llama.cpp's slot ``n_ctx`` is already
divided by ``--parallel``), so it is recorded with source ``server_metadata`` (``context_window._REPLY_INSIDE``).
A gateway catalog's ``context_length`` keeps its older meaning, ``provider_metadata``.

Every failure (refused connection, timeout, non-JSON, another model loaded, a missing or zero field) is ``0``,
"unknown": never a guessed window and never an error the owner sees. Training lengths (llama.cpp ``n_ctx_train``,
Ollama ``/api/show``, LM Studio ``max_context_length``) are what the model could take, not what is loaded, and
are not loaded windows. For client-configured Ollama, /api/show instead bounds the next requested load.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Optional, Tuple

SOURCE_LOCAL_HEALTH = "local_health"
SOURCE_SERVER_METADATA = "server_metadata"
SOURCE_PROVIDER_METADATA = "provider_metadata"
PHYSICAL_SOURCES = frozenset({SOURCE_SERVER_METADATA, SOURCE_LOCAL_HEALTH})

def physical_statement(row: Dict[str, Any]) -> bool:
    return row.get("source") == SOURCE_LOCAL_HEALTH or (row.get("source") == SOURCE_SERVER_METADATA
                                                       and row.get("provider") == "openai-compatible")



class MetadataWindow(int):
    """A window read from metadata that also names its source (``server_metadata`` or ``provider_metadata``);
    every older caller keeps reading it as the plain number it is."""

    source: str = SOURCE_PROVIDER_METADATA

    def __new__(cls, tokens: int, source: str = SOURCE_PROVIDER_METADATA, instance_id: str = ""):
        window = super().__new__(cls, tokens)
        window.source, window.instance_id = source, instance_id
        return window


READ_TIMEOUT_SEC = 2.0

#: Fields of a ``GET {base_url}/models`` item: (path inside the item, source). The first stated one wins.
MODELS_FIELDS: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("max_model_len",), SOURCE_SERVER_METADATA),          # vLLM, SGLang: the served max_model_len
    (("meta", "n_ctx"), SOURCE_SERVER_METADATA),           # llama.cpp: the slot window (server-context.cpp:5654)
    (("context_length",), SOURCE_PROVIDER_METADATA),       # gateway catalogs (the host's reading before this file)
    (("context_window",), SOURCE_PROVIDER_METADATA),
    (("max_context_length",), SOURCE_PROVIDER_METADATA),
    (("meta", "max_model_len"), SOURCE_PROVIDER_METADATA),
    (("meta", "context_length"), SOURCE_PROVIDER_METADATA),
    (("meta", "context_window"), SOURCE_PROVIDER_METADATA),
    (("meta", "max_context_length"), SOURCE_PROVIDER_METADATA),
)


def _positive(value: Any) -> int:
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0


def _dig(item: Any, path: Iterable[str]) -> Any:
    for key in path:
        item = item.get(key) if isinstance(item, dict) else None
    return item


def models_item_window(item: Dict[str, Any]) -> Tuple[int, str]:
    """``(window, source)`` one ``/models`` item states, else ``(0, "")``."""
    for path, source in MODELS_FIELDS:
        if window := _positive(_dig(item, path)):
            return window, source
    return 0, ""


def wanted_ids(model: str) -> set:
    """The saved route spelling (``openai-compatible::name``) and the bare id a server lists."""
    from ouroboros.provider_models import parse_model_route

    return {str(model), parse_model_route(model, use_local=False).model}


def _same_model(name: Any, wanted: set) -> bool:
    name = str(name or "")
    return bool(name) and (name in wanted or (name.endswith(":latest") and name[:-len(":latest")] in wanted)
                           or any(f"{w}:latest" == name for w in wanted))


def _llama_props(payload: Any, wanted: set) -> int:
    """llama.cpp ``GET /props``: ``default_generation_settings.n_ctx`` is the slot window; a server serving another
    alias (router mode, a reused port) states nothing about this model."""
    if not isinstance(payload, dict):
        return 0
    alias = payload.get("model_alias")
    if alias and not _same_model(alias, wanted):
        return 0
    return _positive(_dig(payload, ("default_generation_settings", "n_ctx")))


def props_tools(payload: Any, wanted: set) -> Tuple[Optional[bool], str]:
    """``(tools, identity)``: what llama.cpp's own ``GET /props`` states of this model's chat template and tools.
    ``tools``: ``False`` when ``chat_template_caps`` holds ``supports_tools`` and ``supports_tool_calls`` both a real
    ``false``, ``True`` for any other pair of real booleans, ``None`` (unknown) else; ``identity``: a digest of the
    alias, the served file and the build, so another file or build under one name is another statement; ``""`` for a
    document about another model (another or an empty alias: a router's root, a reused port).

    Structural marks, never a build number: the map carries ``supports_object_arguments`` (builds after the generic
    tool fallback, which put the catalogue in the prompt itself, was removed), and the document names no separate
    ``chat_template_tool_use`` (an older getter reported the default template while a request with tools could take
    that variant). Never a ``/v1/models`` listing: llama.cpp lists every model as ``["completion"]``."""
    import hashlib
    import json

    if not isinstance(payload, dict) or not _same_model(payload.get("model_alias"), wanted):
        return None, ""
    identity = hashlib.sha256(json.dumps([payload.get(key) for key in ("model_alias", "model_path", "build_info")],
                                         default=str).encode()).hexdigest()[:16]
    caps = payload.get("chat_template_caps") if isinstance(payload.get("chat_template_caps"), dict) else {}
    pair = caps.get("supports_tools"), caps.get("supports_tool_calls")
    if (not isinstance(caps.get("supports_object_arguments"), bool) or "chat_template_tool_use" in payload
            or not all(isinstance(value, bool) for value in pair)):
        return None, identity
    return any(pair), identity


def _lmstudio_v0(payload: Any, wanted: set) -> int:
    """LM Studio ``GET /api/v0/models``: ``loaded_context_length`` of the loaded instance of this model."""
    items = payload.get("data") if isinstance(payload, dict) else None
    for item in items if isinstance(items, list) else ():
        if isinstance(item, dict) and _same_model(item.get("id"), wanted) and item.get("state") == "loaded":
            return _positive(item.get("loaded_context_length"))
    return 0


def ollama_load(payload: Any, wanted: set) -> dict:
    """Ollama ``GET /api/ps``: ``context_length`` the scheduler allocated to the loaded model (0 before a load)."""
    items = payload.get("models") if isinstance(payload, dict) else None
    for item in items if isinstance(items, list) else ():
        if isinstance(item, dict) and (_same_model(item.get("name"), wanted) or _same_model(item.get("model"), wanted)):
            return item
    return {}


def _ollama_ps(payload: Any, wanted: set) -> int:
    return _positive(ollama_load(payload, wanted).get("context_length"))


#: Readers at the server root (``base_url`` without its ``/v1``), asked in order when ``/models`` stated no window.
READERS: Tuple[Tuple[str, str, Callable[[Any, set], int]], ...] = (
    ("llama.cpp", "/props", _llama_props),
    ("LM Studio", "/api/v0/models", _lmstudio_v0),
    ("Ollama", "/api/ps", _ollama_ps),
)


def _llama_cpp_document(payload: Any) -> bool:
    """llama.cpp ``GET /props``: its slot settings beside its slot count."""
    return (isinstance(payload, dict) and _positive(_dig(payload, ("default_generation_settings", "n_ctx"))) > 0
            and _positive(payload.get("total_slots")) > 0)


def _lmstudio_document(payload: Any) -> bool:
    """LM Studio ``GET /api/v0/models``: every listed model with its load state and maximum context."""
    items = payload.get("data") if isinstance(payload, dict) else None
    return isinstance(items, list) and bool(items) and all(
        isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"]
        and item.get("state") in ("loaded", "not-loaded") and _positive(item.get("max_context_length")) > 0
        for item in items)


#: A program named by its own documented metadata document at the server root: (program, path, its shape). An
#: error body, a missing path, a version number or a generic ``/v1/models`` listing names no program. The
#: documents these shapes were read from, with their sources: ``tests/fixtures/server_windows/README.md``.
PROGRAM_DOCUMENTS: Tuple[Tuple[str, str, Callable[[Any], bool]], ...] = (
    ("llama.cpp", "/props", _llama_cpp_document),
    ("LM Studio", "/api/v0/models", _lmstudio_document),
)


def server_root(base_url: str) -> str:
    root = str(base_url or "").strip().rstrip("/")
    return root[:-3] if root.endswith("/v1") else root


def one_loopback_name(endpoint: str) -> str:
    """One spelling for a server's loopback names (``localhost``, ``127.0.0.1``, ``::1``; scheme, port and path kept),
    where calls are compared by the server they reach (``project_naming``, ``model_concurrency``): request-wire
    evidence keeps each exact address."""
    from urllib.parse import urlsplit, urlunsplit

    try:
        parts = urlsplit(endpoint)
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:
        return endpoint
    if host != "localhost" and str(host_address(host) or "") not in ("127.0.0.1", "::1"):
        return endpoint
    return urlunsplit((parts.scheme, f"127.0.0.1:{port}" if port else "127.0.0.1", parts.path, parts.query, ""))


def stated_local_engine(target: Any) -> bool:
    """Whether a resolved route reaches a model engine of the person's own that stated itself one: the built-in model,
    or their llama.cpp, vLLM, LM Studio or Ollama on a private or tailnet address (``llm_openai_compatible.
    local_server_route``). Its calls share one computation, so a call the owner awaits goes first on it
    (``model_concurrency``) and a naming call does not wait behind a turn on it (``project_naming``). Read from the
    records alone, never fetched.

    Native Ollama by its own record of the model (``llm_ollama._model_record`` ``local_model``: its ``/api/show`` names
    a chat model with a file of its own, asked by no cloud tag), never by a window: an unloaded model's window is
    retired (``llm_ollama_policy.forget_load``) and a cloud model's is stated too. Another compatible server by its own
    window (capability evidence from ``server_metadata``: llama.cpp, vLLM; an owner's window acknowledgement keeps the
    statement beneath it) or by the program its last check before a send identified (``llm_ollama_guard.
    checked_program``: llama.cpp, LM Studio). A gateway on a private address forwarding to a cloud model, an unknown
    proxy and a server that has not stated itself yet are none; so is a record that cannot be read."""
    if not isinstance(target, dict):
        return False
    if str(target.get("provider") or "").strip().lower() == "local":
        return True
    from ouroboros.llm_openai_compatible import local_server_route

    if not local_server_route(target):
        return False
    try:
        from ouroboros import capability_evidence as ce
        from ouroboros.llm_ollama_guard import checked_program
        from ouroboros.llm_ollama_policy import native_target_key

        record = target.get("ollama_record")
        if not isinstance(record, dict):
            record = (ce._read(ce.canonical_evidence_root()).get("native_protocols") or {}).get(native_target_key(target))
        if isinstance(record, dict) and record.get("protocol") == "ollama":
            return record.get("local_model") is True
        if checked_program(target) in {name for name, _path, _shaped in PROGRAM_DOCUMENTS}:
            return True
        identity = target.get("capability_route") or target
        evidence = ce.probe(ce.canonical_evidence_root(), provider=target.get("provider", ""),
                            model=str(identity.get("model") or target.get("usage_model") or ""),
                            base_url=identity.get("base_url", ""), allow_fetch=False, target=target,
                            api_key=target.get("api_key", ""))
        return SOURCE_SERVER_METADATA in (evidence.source, (evidence.server_window or {}).get("source"))
    except Exception:
        return False


#: Names no public DNS serves (RFC 6762, RFC 8375, ICANN .internal) and the usual router/compose suffixes.
PRIVATE_SUFFIXES = (".local", ".localhost", ".lan", ".internal", ".home.arpa", ".localdomain")


def host_address(host: str):
    """A numeric host as the address a connection to it reaches, ``None`` for a name: parsed, never resolved.

    Every spelling the OS takes for one address is that address: the dotted quad, the ``10.1`` and ``192.168.1``
    shorthands, a decimal, hex or octal number, and an IPv4-mapped IPv6 address as its IPv4. One reading for whether
    a host is private (``private_host``) and for the address a hold names (``llm_ollama_guard.address_scope``):
    a spelling that one of them took for a name would send past the other."""
    import ipaddress
    import socket

    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        try:
            address = ipaddress.IPv4Address(socket.inet_aton(host))
        except (OSError, ValueError):
            return None
    return getattr(address, "ipv4_mapped", None) or address


def private_host(base_url: str) -> bool:
    """Loopback, private-network, single-label (``ollama``, a compose/LAN name) or private-suffix hosts: the servers the
    root readers are meant for. A public gateway is never asked for another product's paths. A numeric host is judged
    by its address in whatever spelling it was written (``host_address``), before any rule about names."""
    from urllib.parse import urlsplit

    try:
        host = (urlsplit(str(base_url or "").strip()).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    address = host_address(host)
    if address is not None:
        return address.is_loopback or address.is_private or address.is_link_local
    return host == "localhost" or host.endswith(PRIVATE_SUFFIXES) or bool(host and "." not in host and ":" not in host)


def read_root_window(base_url: str, model: str, headers: Optional[Dict[str, str]] = None, *,
                     get: Optional[Callable[..., Any]] = None) -> Tuple[int, str]:
    """``(window, "<server> <path>")`` from the first reader that states one for ``model``, else ``(0, "")``."""
    import httpx

    if get is None:
        from ouroboros.net_transport import verify_kwargs

        def get(url, **kwargs):
            return httpx.get(url, **kwargs, **verify_kwargs())

    root, wanted = server_root(base_url), wanted_ids(model)
    if not root:
        return 0, ""
    for server, path, reader in READERS:
        try:
            response = get(root + path, headers=dict(headers or {}), timeout=READ_TIMEOUT_SEC)
            if getattr(response, "status_code", 0) != 200:
                continue
            window = reader(response.json(), wanted)
        except (httpx.ConnectError, httpx.ConnectTimeout):
            return 0, ""  # the same server is unreachable at every root path
        except Exception:
            continue
        if window:
            return window, f"{server} {path}"
    return 0, ""


def local_health_window(model: str) -> int:
    """One live owned instance's window and process binding, never training metadata."""
    try:
        from ouroboros.local_model import get_manager
        evidence = get_manager().serving_context_evidence() or {}
        if evidence.get("confirmed") is True:
            return MetadataWindow(max(0, int(evidence.get("context_window") or 0)), SOURCE_LOCAL_HEALTH,
                                  str(evidence.get("process_id") or ""))
    except Exception:
        pass
    return 0



def read_metadata_window(model: str, base_url: str, api_key: str, *, provider: str, evidence_root,
                         headers: Optional[Dict[str, str]] = None) -> Tuple[int, str]:
    """CW6 (v6.34.0): an OpenAI-compatible server (vLLM, Ollama, LM Studio, TGI, ...)
    commonly publishes the per-model window in GET {base_url}/models (Go: its documented list URL). vLLM's
    ``max_model_len`` and llama.cpp's ``meta.n_ctx`` are the server's own buffer (``server_metadata``), a catalog's
    ``context_length`` / ``context_window`` stay ``provider_metadata``. When the listing answered without one, a
    server on this host or network is asked at its own documented paths (llama.cpp ``/props``, LM Studio
    ``/api/v0/models``, Ollama ``/api/ps``). Best-effort, fail-closed to ``(0, "")`` (network/auth/parse error,
    no base_url, or hot-path allow_fetch=False).

    The caller supplies the route key and evidence root; this reader never resolves another connection.
    """
    try:
        import httpx

        headers = dict(headers or {})
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        from ouroboros.net_transport import verify_kwargs
        from ouroboros.opencode_go import compatible_models_url, go_client_headers, go_model_limits, is_go_chat_route

        headers.update(go_client_headers(provider, base_url))
        resp = httpx.get(compatible_models_url(provider, base_url), headers=headers, timeout=5.0, **verify_kwargs())
        resp.raise_for_status()
        payload = resp.json()
        items = payload.get("data") if isinstance(payload, dict) else payload
        if provider == "openai-compatible":  # MiniMax /models carries no modality field
            from ouroboros.vision_routing import record_catalog_image_input
            # Scoped to the key this request sent ("" = none), never one resolved after the response.
            record_catalog_image_input(provider, base_url, items, source="the OpenAI-compatible gateway's /models",
                                       api_key=api_key)
        # The saved model is normally route-prefixed (e.g. ``openai-compatible::llama-3``)
        # while /models lists the BARE id — match either spelling.
        wanted = wanted_ids(model)
        matched = [item for item in (items or []) if isinstance(item, dict)
                   and str(item.get("id") or item.get("name") or "") in wanted]
        from ouroboros.response_limits import positive_limit, record_metadata_limit

        go_route = is_go_chat_route(provider, base_url)
        maximum = (max((go_model_limits(item)[1] for item in matched), default=0) if go_route else
                   max((positive_limit(item.get("max_output_tokens")) for item in matched), default=0))
        # A listing that was read is an observation even when it publishes no maximum.
        record_metadata_limit(evidence_root, provider=provider, model=model,
            base_url=base_url, maximum=maximum,
            source="OpenCode Go /models limit.output" if go_route else "/models max_output_tokens")
        if go_route:
            window = max((go_model_limits(item)[0] for item in matched), default=0)
            return (window, SOURCE_PROVIDER_METADATA) if window else (0, "")
        for item in matched:
            window, source = models_item_window(item)
            if window:
                return window, source
        if provider == "openai-compatible" and private_host(base_url):
            window, _where = read_root_window(base_url, model, headers)
            if window:
                return window, SOURCE_SERVER_METADATA
        return 0, ""
    except Exception:
        return 0, ""


def owned_local_server_ready(*, timeout: float) -> bool:
    """One bodyless observation of the model the owned lane would actually select."""
    import time

    import httpx

    from ouroboros.local_model import get_manager, local_dispatch_port
    from ouroboros.local_model_server import LOCAL_WIRE_API_KEY, LOCAL_WIRE_MODEL, MEASURE_CHAT_PATH
    from ouroboros.model_concurrency import built_in_route

    until = time.monotonic() + timeout
    port, manager = local_dispatch_port(), get_manager()
    binding = manager.serving_context_evidence(bind_endpoint=True)
    pid = binding.get("process_id")
    remaining = until - time.monotonic()
    if (binding.get("confirmed") is not True or binding.get("port") != port
            or type(pid) is not int or pid <= 0 or remaining <= 0):
        return False  # Do not contact an address this launch is not known to hold.
    endpoint = server_root(built_in_route(port)["base_url"]) + MEASURE_CHAT_PATH
    with httpx.Client(trust_env=False, timeout=remaining, follow_redirects=False) as client:
        response = client.get(endpoint, headers={"Authorization": f"Bearer {LOCAL_WIRE_API_KEY}"})
        if response.status_code != 200:
            return False
        try:
            payload = response.json()
        except ValueError:
            return False
    return (isinstance(payload, dict) and type(payload.get("process_id")) is int
            and payload["process_id"] == pid and payload.get("model") == LOCAL_WIRE_MODEL
            and payload.get("chat_readiness") == "ready"
            and local_dispatch_port() == port
            and binding == manager.serving_context_evidence(bind_endpoint=True)
            and time.monotonic() < until)


def compatible_local_server_ready(target: dict, client: Any, *, until: float) -> str:
    """Use documented program identity AND the selected model, not an opaque catalog or proxy response."""
    import time

    import httpx

    from ouroboros.llm_ollama import _url

    headers = dict(target.get("default_headers") or {})
    if key := target.get("api_key"):
        headers["Authorization"] = f"Bearer {key}"
    model = target["resolved_model"]

    def read(method, path):
        remaining = until - time.monotonic()
        if remaining <= 0:
            return None
        return client.request(method, _url(target, path), headers=headers, timeout=remaining)

    # The OpenAI-compatible client composes every request path from the configured base URL: its chat goes to
    # ``<base>/chat/completions``. A server whose OpenAI-compatible API lives under its own ``/v1`` prefix
    # (LM Studio) is this lane's target only when the configured base carries that prefix; without it the
    # client's chat would leave the server's OpenAI-compatible route, so the server's own native document
    # cannot establish readiness. The path is read from the configuration, never probed.
    base_path = httpx.URL(str(target["base_url"]).strip()).raw_path.partition(b"?")[0].rstrip(b"/")

    for program, path, shaped in PROGRAM_DOCUMENTS:
        response = read("GET", path)
        if response is None:
            return ""
        if response.status_code != 200:
            continue
        try:
            payload = response.json()
        except ValueError:
            continue
        if not shaped(payload):
            continue
        if program == "llama.cpp":
            # b12421: /props names the program and loaded alias but not generation mode.
            # /v1/models unconditionally adds completion; the default text modality
            # is explicitly not positive capability evidence (vendor server README).
            return ""
        # LM Studio's REST v0 type belongs to the loaded model, not the server.
        if not base_path.endswith(b"/v1"):
            # The client would send its chat where this server does not serve one.
            return ""
        if any(row["id"] == model and row["state"] == "loaded" and row.get("type") in ("llm", "vlm")
               for row in payload["data"]):
            return program
        return ""  # A recognized server is not reclassified through another program's probes.

    if not base_path.endswith(b"/v1"):
        return ""
    response = read("GET", "/v1/models")
    if response is None or response.status_code != 200:
        return ""
    try:
        catalog = response.json()
    except ValueError:
        return ""
    rows = catalog.get("data") if isinstance(catalog, dict) and catalog.get("object") == "list" else None
    if not isinstance(rows, list) or not any(
        isinstance(row, dict) and row.get("object") == "model" and row.get("owned_by") == "vllm"
        and row.get("id") == model and isinstance(row.get("root"), str) and row["root"].strip()
        and type(row.get("max_model_len")) is int and row["max_model_len"] > 0
        for row in rows
    ):
        return ""

    # vLLM v0.33.0 render-only also lists base models and returns 200 from /health.
    # Only the generate router accepts POST at the Chat Completions path.
    health = read("GET", "/health")
    if health is None or health.status_code != 200:
        return ""
    chat = read("HEAD", "/v1/chat/completions")
    if (chat is not None and chat.status_code == 405
            and "POST" in (method.strip() for method in chat.headers.get("Allow", "").split(","))
            and time.monotonic() < until):
        return "vLLM"
    return ""


def ollama_server_ready(target: dict, client: Any, *, unnamed_on_absence: bool = False) -> Optional[bool]:
    """Fresh native recovery evidence; no recognized version on an unclassified address can leave it unnamed.

    On a known address the hold or confirmed replacement retains its own verdict; a named Ollama that could
    not serve the selected model is always False and cannot be supplied by a different document."""
    from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
    from ouroboros.llm_ollama import OllamaProgramChanged, _current_version, _discoverable, _drive, _url

    if not (_discoverable(target) and target.get("resolved_model") and (target.get("api_key") or target.get("keyless"))):
        return False
    headers = dict(target.get("default_headers") or {})
    if target.get("api_key"):
        headers["Authorization"] = "Bearer " + target["api_key"]
    from ouroboros.llm_ollama_wire import OllamaRouteUnsettledError
    def read(method, path, body):
        if method == "POST":
            return client.post(_url(target, path), headers=headers, json=body)
        return client.get(_url(target, path), headers=headers)

    try:
        if not _drive(_current_version(target), read):
            return None if unnamed_on_absence else False
    except (OllamaProgramChanged, UnidentifiedRouteWithheld):
        return None
    except OllamaRouteUnsettledError:
        return False
    response = read("POST", "/api/show", {"model": target["resolved_model"]})
    return ollama_chat_model(response.json() if response.status_code == 200 else None)


def ollama_chat_model(shown: Any) -> bool:
    """Whether Ollama's own ``/api/show`` answer is about a chat model of this server: no cloud proxy
    (``remote_host``/``remote_model``), the architecture its own file states (``model_info``) and ``completion``."""
    if not isinstance(shown, dict) or shown.get("remote_model") or shown.get("remote_host"):
        return False
    architecture = _dig(shown, ("model_info", "general.architecture"))
    capabilities = shown.get("capabilities")
    return bool(isinstance(architecture, str) and architecture.strip()
                and isinstance(capabilities, list) and "completion" in capabilities)


def ollama_window_request(provider, model, base_url, *, api_key, headers, target, allow_fetch=True, force=False, probes=None):
    """Bound native target and selected load. A cache-only reader never discovers a server."""
    from ouroboros.llm_ollama import _discoverable, _known, _identity, is_ollama
    from ouroboros.llm_routing import configured_window
    from ouroboros.utils import transport_no_proxy

    if not _discoverable(target or dict(provider=provider, base_url=base_url)):
        return None
    if target is None:
        target = _ollama_window_target(provider, model, base_url, api_key=api_key, headers=headers)
    if not (target.get("api_key") or target.get("keyless")):
        return None
    identity = _identity(target)
    if target.get("bound_load_window") is not None:
        # Intent captured at task start, usable only if this route later proves native.
        target["requested_load_window"] = target["bound_load_window"]
    if allow_fetch:
        from ouroboros.llm_ollama_guard import UnidentifiedRouteWithheld
        try:
            known = is_ollama(target, no_proxy=transport_no_proxy(), before_send=force)
        except UnidentifiedRouteWithheld:
            known = False  # a window read asks no generation: what withholds a send leaves it to the server's listing
    else:
        known = _known(target, identity) or ("route_notice" not in target and identity in (probes or {}))
    if known:
        target["requested_load_window"] = configured_window(target)
        return target, target["requested_load_window"]
    target.pop("requested_load_window", None)
    return None


def read_ollama_window(target, requested):
    """Statement for the next load in explicit mode, or the actual model's loaded buffer in Auto."""
    import httpx
    from ouroboros.llm_ollama import OllamaProgramChanged, OllamaRouteUnsettledError, _client_options, _drive, _load_window, _metadata_reader
    from ouroboros.utils import transport_no_proxy

    try:
        with httpx.Client(**_client_options(target, transport_no_proxy(), READ_TIMEOUT_SEC)) as client:
            selected, loaded = _drive(_load_window(target, requested, sizing_only=True), _metadata_reader(client, target))
            return selected if requested else loaded
    except OllamaProgramChanged:
        raise
    except OllamaRouteUnsettledError as error:
        if not error.retryable:
            raise
        return None  # no observation; an answered but empty /ps is zero


def ollama_model_maximum(shown):
    """Read the maximum for the architecture named in a successful /show."""
    info = shown.get("model_info") if isinstance(shown, dict) else None
    if not isinstance(info, dict):
        return 0
    if "general.architecture" in info:
        return _positive(info.get(f"{info['general.architecture']}.context_length"))
    lengths = {_positive(value) for key, value in info.items() if key.endswith(".context_length")}
    return lengths.pop() if len(lengths) == 1 else 0


def _ollama_window_target(provider, model, base_url, *, api_key=None, headers=None):
    """Use this route's credentials and custom headers, never another connection's."""
    from ouroboros.llm_routing import resolve_target
    from ouroboros.provider_models import parse_model_route
    target = dict(provider=provider, requested_model=model, base_url=base_url,
                  resolved_model=parse_model_route(model, use_local=False).model)
    try:
        resolved = resolve_target(model)
        if resolved.get('provider') == provider and server_root(resolved.get('base_url')) == server_root(base_url):
            target = {**resolved, **target}
    except Exception:
        pass
    if api_key is not None:
        target['api_key'] = api_key
    if headers is not None:
        target['default_headers'] = headers
    return target


def bind_native_load(route, bound, settings, role) -> None:
    """The load a private compatible route's next send asks its runner for: a continuation's own scoped binding
    (``context_window.native_load_window_binding``) for this scope and role, else what the connection's roles
    configure now."""
    target = route.get("_resolved_target")
    if not target or route["provider"] != "openai-compatible" or not private_host(target.get("base_url")):
        return
    from ouroboros.llm_routing import configured_window
    load, cap = bound.get("load"), bound.get("cap")
    if (bound.get("scope") and bound["scope"] == route.get("window_observation_fp")
            and bound.get("role") == role and all(type(v) is int and v >= 0 for v in (load, cap))):
        target["bound_load_window"], route["bound_role_window"] = load, cap
    else:
        target["bound_load_window"] = configured_window(target, settings)

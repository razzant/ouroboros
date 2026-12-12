"""Exact Nano meter counters: a bound native vocabulary or the selected loopback server."""
from __future__ import annotations

import http.client
import json
import re
import socket
import ssl
from contextlib import ExitStack, closing, contextmanager
from functools import lru_cache
from pathlib import Path
from threading import Timer
from time import monotonic
from types import SimpleNamespace
from urllib.parse import urlsplit

from ouroboros.nano_budget_reference import MIXED, prompt_sha
from ouroboros.transport_custody import is_loopback_base_url


class CounterUnavailable(ValueError):
    pass


@lru_cache(maxsize=1)
def _load_vocabulary(path, revision):
    """One native metadata/vocabulary load per revision; no weights, GPU layers, or inference context."""
    import ctypes

    import llama_cpp
    from llama_cpp._internals import LlamaModel

    params = llama_cpp.llama_model_default_params()
    params.vocab_only, params.n_gpu_layers = True, 0
    # A NULL pointer defaults to all devices, even at zero GPU layers. An empty, NULL-terminated list selects none.
    # The metadata path needs no backend init; on Metal that separate call eagerly compiles kernels.
    devices = (ctypes.c_void_p * 1)()
    params.devices = ctypes.cast(devices, ctypes.c_void_p)
    # Do not redirect the application process's stdout/stderr using the wrapper's verbose=False.
    return LlamaModel(path_model=str(path), params=params, verbose=True)


def owned_vocabulary_counter(artifact, facts, public_probe):
    """Select a reader before the memory capture; ``None`` keeps the serving counter for the entire capture.

    The recipe came from the single loaded model's formatter. A path from settings or /props and a successful
    public sample do not establish file identity. Compare the serving loader's revision with our file and native
    runtime *before* opening it, then compare the same lexical and fully templated public request independently.
    Called off the event loop by the meter, whose capture slot already serializes vocabulary use.
    """
    from ouroboros.local_model_server import (
        _local_file_identity, calibration_key, formatter_with_request_arguments, input_fingerprint,
        measure_chat_input, served_formatter_call, template_arguments,
    )

    key, recipe = facts.get("calibration_identity"), facts.get("vocab_recipe")
    path = (artifact or {}).get("model_path")
    if not (isinstance(key, str) and key and isinstance(path, str) and isinstance(recipe, dict)
            and recipe.keys() == {"template", "bos_token", "eos_token"}
            and all(isinstance(v, str) for v in recipe.values())):
        return None
    provenance = facts["tokenizer_template_provenance"]
    chat_format = provenance.get("chat_format")
    try:
        from llama_cpp.llama_chat_format import Jinja2ChatFormatter
        from llama_cpp.server.types import CreateChatCompletionRequest

        path = Path(path)
        if not path.is_absolute():
            return None
        path = path.resolve(strict=True)
        stamp = _local_file_identity(path)
        if calibration_key(stamp, chat_format, recipe["template"], recipe["bos_token"], recipe["eos_token"]) != key:
            return None
        vocab = _load_vocabulary(path, stamp)
        formatter = Jinja2ChatFormatter(**recipe)
        render = type(formatter).__call__
        if not getattr(render, "_ouroboros_served_call", False):
            render = served_formatter_call(render)
        format_request = formatter_with_request_arguments(lambda **kw: render(formatter, **kw))
        model = SimpleNamespace(chat_format=chat_format, tokenize=vocab.tokenize, n_ctx=lambda: facts["context_window"])

        def measure(payload):
            decoded = CreateChatCompletionRequest.model_validate(payload).model_dump()
            result = measure_chat_input(model, {**decoded, "chat_template_kwargs": template_arguments(payload)},
                                        formatter=format_request)
            if (not result["input_is_exact"] or not result["input_tokens"]
                    or result["native_input_sha256"] != input_fingerprint(payload)):
                raise CounterUnavailable("counter_unavailable")
            return result

        sample = measure(public_probe)
        if (len(vocab.tokenize(MIXED.encode(), add_bos=False, special=False)) != facts["reference_text_tokens"]
                or sample["input_tokens"] != facts["input_tokens"]
                or sample["tokenizer_template_provenance"]["rendered_prompt_sha256"] != provenance["rendered_prompt_sha256"]
                or _local_file_identity(path) != stamp):
            return None
    except (ImportError, AttributeError, OSError, ValueError, RuntimeError):
        return None  # A native reader is optional. The already-probed serving counter can still answer.

    def count_all(payloads):
        try:
            counts = [measure(payload)["input_tokens"] for payload in payloads]
            current_stamp = _local_file_identity(path)
        except OSError as exc:
            raise CounterUnavailable("counter_unavailable") from exc
        if current_stamp is None:
            raise CounterUnavailable("counter_unavailable")
        if current_stamp != stamp:
            raise CounterUnavailable("route_changed")
        return counts

    return count_all


def _loopback_root(url):
    from ouroboros.server_window import server_root

    if is_loopback_base_url(url):
        try:
            parts = urlsplit(server_root(url))
            if (parts.scheme in {"http", "https"} and parts.hostname and parts.port != 0
                    and not (parts.username is not None or parts.password is not None or parts.query or parts.fragment)):
                return parts
        except ValueError:
            pass
    raise CounterUnavailable("non_loopback_counter")


def _connect(parts, until):
    """Select as the configured hostname resolves, without ever dialing a non-loopback candidate.

    Keep the hostname for HTTP authority, SNI and certificate verification. Never reconnect within a batch:
    another server can answer on the same port, even with identical /props.
    """
    from certifi import where
    from ouroboros.net_transport import requests_verify_kwargs

    https = parts.scheme == "https"
    port = parts.port or (443 if https else 80)
    context = ssl.create_default_context(cafile=requests_verify_kwargs().get("verify") or where()) if https else None
    connection = http.client.HTTPConnection(parts.hostname, port)
    connection.auto_open = False
    addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    if any(not is_loopback_base_url(f"http://[{addr[0]}]" if family == socket.AF_INET6 else f"http://{addr[0]}")
           for family, _, _, _, addr in addresses):
        # Do not pick a different listener from a mixed resolution for the same configured hostname.
        raise CounterUnavailable("non_loopback_counter")
    for family, kind, protocol, _, address in addresses:
        timeout = min(2.0, until - monotonic())
        if timeout <= 0:
            break
        sock = socket.socket(family, kind, protocol)
        sock.settimeout(timeout)
        try:
            sock.connect(address)
        except OSError:
            sock.close()
            continue
        try:
            connection.sock = context.wrap_socket(sock, server_hostname=parts.hostname) if context else sock
        except BaseException:
            sock.close()
            raise
        return connection, (family, address)
    raise CounterUnavailable("counter_unavailable")


@contextmanager
def _pinned_json_exchange(parts, headers):
    """A probe and its dependent reads share one socket and one deadline, not a reconnecting session."""
    from ouroboros.net_transport import ExtraCaBundleError
    headers.update(host=parts.netloc, accept="application/json", **{"content-type": "application/json"})
    end = monotonic() + 12
    try:
        connection, destination = _connect(parts, end)
    except CounterUnavailable:
        raise
    except (OSError, ValueError, ExtraCaBundleError):
        raise CounterUnavailable("counter_unavailable") from None

    with closing(connection):
        peer = connection.sock

        def expire():
            # Per-read socket timeouts alone allow a response to keep this exchange alive by trickling bytes.
            try:
                peer.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # Only this connection can be shut down; it may already be closed.

        def read(path, payload=None, *, slots=False):
            data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
            left = end - monotonic()
            if connection.sock is not peer or left <= 0:
                raise CounterUnavailable("counter_unavailable")
            try:
                peer.settimeout(min(2, left))
                connection.request("GET" if data is None else "POST", parts.path + path, body=data, headers=headers)
                with connection.getresponse() as response:
                    if slots and response.status == 503:
                        raise CounterUnavailable("count_busy")
                    if response.status == 200:
                        body = response.read()
                        if monotonic() < end:
                            if slots:
                                return None  # Only admission status is used, never a slot's contents.
                            if isinstance(row := json.loads(body), dict):
                                return row
            except CounterUnavailable:
                raise
            except (OSError, ValueError, http.client.HTTPException):
                pass
            raise CounterUnavailable("counter_unavailable")

        read.destination = destination
        timeout = Timer(max(0.0, end - monotonic()), expire)
        timeout.daemon = True
        timeout.start()
        try:
            yield read
        finally:
            timeout.cancel()


def built_in_binding_refusal(binding, current):
    """Losing the serving observation refuses the count without asserting a model change."""
    if current.get("confirmed") is not True:
        return "counter_unavailable"
    return "route_changed" if current != binding else None


@contextmanager
def built_in_counter(manager, binding):
    """Probe without holding a socket over capture; the counting batch must prove its own socket."""
    from ouroboros.local_model_server import (
        LOCAL_WIRE_API_KEY, MEASURE_LOADED_CHAT_PATH, input_fingerprint, read_calibration_observation,
    )
    from ouroboros.model_concurrency import built_in_route

    parts = _loopback_root(built_in_route(binding["port"])["base_url"])
    pid = binding["process_id"]

    def binding_refusal():
        return built_in_binding_refusal(binding, manager.serving_context_evidence(bind_endpoint=True))

    def check_binding():
        if reason := binding_refusal():
            raise CounterUnavailable(reason)

    @contextmanager
    def exchange():
        check_binding()
        with _pinned_json_exchange(parts, {"authorization": f"Bearer {LOCAL_WIRE_API_KEY}"}) as read:
            def count(payload):
                check_binding()
                facts = read(MEASURE_LOADED_CHAT_PATH, payload)
                reply_pid = facts.get("process_id")
                if type(reply_pid) is int and reply_pid > 0 and reply_pid != pid:
                    raise CounterUnavailable("route_changed")
                check_binding()
                if facts.get("loaded_only") is not True or type(reply_pid) is not int or reply_pid != pid:
                    raise CounterUnavailable("counter_unavailable")
                if facts.get("input_is_exact") is True:
                    digest = facts.get("native_input_sha256")
                    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                        raise CounterUnavailable("counter_unavailable")
                    if digest != input_fingerprint(payload):
                        raise CounterUnavailable("route_changed")
                return facts

            yield count

    def probe(payload):
        with exchange() as count:
            return count(payload)

    def revalidate_vocabulary(key):
        # The local reader sends no private payload. This bodyless recheck can outlive HTTP keep-alive.
        observed, different_process = read_calibration_observation(manager, str(pid))
        reason = binding_refusal()
        if different_process or (observed and observed != key) or reason == "route_changed":
            raise CounterUnavailable("route_changed")
        if not observed or reason:
            raise CounterUnavailable("counter_unavailable")

    yield SimpleNamespace(probe=probe, open_batch=exchange, revalidate_vocabulary=revalidate_vocabulary), binding


@contextmanager
def standalone_counter(settings, model):
    """Preflight admits capture; only a freshly proved connection can count private inputs."""
    from ouroboros.llm_routing import resolve_target
    from ouroboros.server_window import _llama_props, props_tools, wanted_ids

    target = resolve_target(model, settings=settings)
    if target.get("provider") != "openai-compatible":
        raise CounterUnavailable("server_template_unverified")
    parts = _loopback_root(target.get("base_url"))
    native = target["resolved_model"]
    headers = {key.lower(): value for key, value in target.get("default_headers", {}).items()}
    if target.get("api_key"):
        headers["authorization"] = "Bearer " + target["api_key"]
    # Keep exact authority; the meter itself owns HTTP framing and never follows a redirect or uses a proxy.
    if headers.get("host", parts.netloc).lower() != parts.netloc.lower():
        raise CounterUnavailable("non_loopback_counter")
    headers = {k: v for k, v in headers.items() if k not in {"content-length", "transfer-encoding", "connection"}}

    with ExitStack() as preflight:
        first = preflight.enter_context(_pinned_json_exchange(parts, headers))
        destination = first.destination
        props = first("/props")  # Native instance only; a router may load a model to answer other requests.
        wanted = wanted_ids(model)
        window = _llama_props(props, wanted)
        if not window:
            raise CounterUnavailable("unknown_window")
        supports, identity = props_tools(props, wanted)
        if (props.get("role") == "router" or supports is not True or not identity
                or not isinstance(props.get("chat_template"), str) or type(props.get("is_sleeping")) is not bool):
            raise CounterUnavailable("server_template_unverified")

        def check_source(current):
            if current.get("is_sleeping") is True:
                raise CounterUnavailable("selected_model_not_loaded")
            if current == props:
                return
            # Any mismatch refuses the count. Only two observations can establish a change.
            capacity = _llama_props(current, wanted)
            tools, _ = props_tools(current, wanted)
            fields = ("model_alias", "model_path", "build_info", "chat_template", "role")
            if (capacity and capacity != window or tools is False or any(
                    isinstance(current.get(k), str) and current[k] and props.get(k) and current[k] != props[k]
                    for k in fields)):
                raise CounterUnavailable("route_changed")
            raise CounterUnavailable("counter_unavailable")

        def available(read, current):
            check_source(current)
            read("/slots?fail_on_no_slot=1", slots=True)

        def remote_tokens(read, text, *, chat):
            # b12421's text completion uses both flags for the rendered prompt, not for the lexical control.
            values = read("/tokenize?autoload=false", {"model": native, "content": text, "parse_special": chat,
                                                       "add_special": chat}).get("tokens")
            if isinstance(values, list) and values and all(type(v) is int for v in values):
                return len(values)
            raise CounterUnavailable("counter_unavailable")

        def render(read, payload):
            prompt = read("/apply-template?autoload=false", payload).get("prompt")
            if not isinstance(prompt, str) or not prompt:
                raise CounterUnavailable("server_template_unverified")
            return prompt

        def facts(prompt, count):
            return dict(process_id=identity, context_window=window, input_is_exact=True, input_tokens=count,
                        tokenizer_template_provenance=dict(source="llama_cpp_apply_template", library_version=identity,
                                                          formatter="apply-template", rendered_prompt_sha256=prompt_sha(prompt)))

        def public_facts(read, payload, current):
            available(read, current)
            prompt = render(read, payload)
            lexical = remote_tokens(read, MIXED, chat=False)
            return {**facts(prompt, remote_tokens(read, prompt, chat=True)), "reference_text_tokens": lexical}

        def probe(payload):
            try:
                return public_facts(first, payload, props)
            finally:
                preflight.close()  # No idle socket or transport timer while local capture runs.

        def measure(public_payload, expected, payloads):
            with _pinned_json_exchange(parts, headers) as read:
                if read.destination != destination:
                    raise CounterUnavailable("route_changed")
                # /props is not a process identity. This socket earns authority with its own public probe.
                if public_facts(read, public_payload, read("/props")) != expected:
                    raise CounterUnavailable("route_changed")
                result = []
                for payload in payloads:
                    available(read, read("/props"))
                    prompt = render(read, payload)
                    result.append(facts(prompt, remote_tokens(read, prompt, chat=True)))
                check_source(read("/props"))
                return result

        yield SimpleNamespace(probe=probe, measure=measure), dict(port=None, process_id=identity, context_window=window,
                                                                    target=target)

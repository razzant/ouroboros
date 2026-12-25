"""Scope token-density observations to the serving tokenizer route, not a role or account."""
from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit


PREFIX = "tokenizer-v1:"


def _key(kind, *facts):
    digest = hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()
    return f"{PREFIX}{kind}:{digest}"


def owned_scope(evidence):
    """A verified launch can stand for its tokenizer until the serving process changes."""
    binding = evidence.get("density_binding") or {}
    if (evidence.get("confirmed") is True and binding.get("pid") == evidence.get("process_id")
            and binding.get("port") == evidence.get("port", binding.get("port")) and binding.get("fingerprint")):
        return _key("owned", binding)
    return ""


def remote_engine_scope(ref: dict | None) -> str:
    """Digest the existing engine binding, without retaining its trust material in a target."""
    from ouroboros.execution_domain import engine_key
    from ouroboros.remote_deadline import proven_ref

    return _key("remote-engine", engine_key(dict(ref))) if proven_ref(ref) else ""


def target_scope(target, *, model="") -> str:
    """Key the bound target and exact wire selector. No account, request contents or settings reads.

    This is a compatibility partition, not a claim to know hosted tokenizer bytes. Native Ollama
    additionally needs its own model selection, not just the name of a mutable local installation.
    """
    provider = target.get("provider")
    wire_model = model or target.get("resolved_model")
    if provider == "local":
        return target.get("density_scope") or ""
    if not isinstance(wire_model, str) or not wire_model or provider in (None, "", "unknown"):
        return ""  # an unknown or unselected recipient teaches nothing
    if provider == "claudexor":
        engine, source = target.get("_density_engine") or "", target.get("source")
        return _key("claudexor", engine, source, wire_model) if source and (engine or not target.get("connection")) else ""
    try:
        base_url = str(target.get("base_url") or "")
        endpoint = urlsplit(base_url)
        if not endpoint.hostname or endpoint.username is not None or "?" in base_url or "#" in base_url:
            return ""  # no unbound target, or URL whose selector might itself carry credentials
        port = endpoint.port or {"http": 80, "https": 443, "ws": 80, "wss": 443}.get(endpoint.scheme)
    except ValueError:
        return ""
    from ouroboros.capability_evidence import _canonical_headers
    from ouroboros.kimi_code import is_kimi_code

    headers = _canonical_headers(target.get("default_headers"))
    if is_kimi_code(target):  # this profile's User-Agent carries the app version, not a model selector
        headers = tuple(pair for pair in headers if pair[0] != "user-agent")
    route = (provider, endpoint.scheme, endpoint.hostname, port, endpoint.path.removesuffix("/"), wire_model,
             target.get("profile") or "", headers)
    native = target.get("ollama_density_record", target.get("ollama_record")) or {}
    if native.get("protocol") == "ollama":
        native = target.get("ollama_sizing_record", native)
        loaded = target.get("ollama_sizing_digest", native.get("digest"))
        if native.get("local_model") is not True or (loaded and loaded != native.get("digest")):
            return ""  # no local selection or the observed runner disagrees with the saved record
        selected = native.get("selected") or loaded  # an answered empty /ps cannot attest an older runner
        # Version also scopes a count when the runtime's text rendering changes with the same weights.
        return _key("ollama", route, native.get("version"), selected) if isinstance(selected, str) and selected else ""
    return _key("endpoint", route)


def route_scope(route, evidence):
    """Use the exact served lane from a fit's resolved route (including a realtime transport)."""
    if route.get("use_local") or route.get("provider") == "local":
        return getattr(evidence, "density_scope", "") or ""
    return route.get("density_scope") or target_scope(route.get("_resolved_target") or {})


def realtime_scope(route, native_model):
    return target_scope({"provider": route.accounting_provider, "base_url": route.endpoint,
                         "profile": "realtime"}, model=native_model)


def section_scope(price):
    """An exact section-price witness may survive where no scalar tokenizer key is known."""
    return _key("section", calibration) if (calibration := (price or {}).get("calibration")) else ""


def settled_scope(request, usage) -> str | None:
    """Only settlement may turn the physical target into a learned tokenizer key."""
    scope = getattr(request, "density_scope", None)
    if scope and (request.provider == "local" or scope.startswith(f"{PREFIX}ollama:")):
        return scope if usage.get("_density_route_confirmed") is True else ""
    if request.provider != "claudexor":
        return scope
    native = usage.get("claudexor") or {}
    if isinstance(native, dict) and native.get("served_other_model"):
        return ""
    return "" if scope and usage.get("_density_route_confirmed") is not True else scope

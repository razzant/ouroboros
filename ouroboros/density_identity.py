"""Scope token-density observations to the serving tokenizer route, not a role or account."""
from __future__ import annotations

import hashlib
import json
from urllib.parse import urlsplit


PREFIX = "tokenizer-v1:"
# Claude Code sends a conversation as JSON Lines through its CLI, which its model's class alone does not price: long Main
# requests came to 17 to 20% over that class's estimate by the provider's own count (live, 24 Dec 2026; rounded up). Scope:
# the engine's ``claude`` source, whatever its model. It sizes only a route without a count of its own: the first count of
# a reply replaces it. Stale, a first start is smaller than it could be, or is refused once and goes again smaller. Recheck
# when that CLI's input format changes.
CLAUDE_CODE_OVER_CLASS = 1.2


def cold_density(model) -> float:
    """Tokens per four characters of a request whose route has no comparable count: empirical tokenizer classes (audit
    D8) and what a transport adds to them, never a per-model window table."""
    from ouroboros.provider_models import parse_model_route
    from ouroboros.response_limits import claude_code_route

    native = parse_model_route(str(model).lower(), use_local=False).model
    return (4 / 2.7 if "claude" in native else 1.0) * (CLAUDE_CODE_OVER_CLASS if claude_code_route(model, False) else 1.0)


def sendable_estimate(raw: int, tokens, model) -> int:
    """The estimated size a start's density is looked up at: its uncut request's, but no more than what ``tokens`` (the
    usable window or the preparation limit; none known bounds nothing) hold of this route's, read at its cold density: a
    witness is kept in the estimator's units, and the window's own tokens would pass every start this route can send."""
    from ouroboros.response_limits import claude_code_route

    if not tokens:
        return max(1, raw)
    bound = max(1, int(tokens / cold_density(model))) if claude_code_route(model, False) else tokens
    return min(max(1, raw), bound)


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


def reply_model_confirmed(result: dict, source, model) -> bool:
    """Whether an engine reply's receipt names the route asked: the same source and model, or for Claude Code, which
    answers a selector under the model's full name, its engine's own explicit ``modelMismatch: null``. A reply without
    that field confirms no other name."""
    from ouroboros.claudexor_model_source import SOURCE_ID

    route = result.get("route") if isinstance(result.get("route"), dict) else {}
    return (route.get("source"), route.get("model")) == (source, model) or (
        source == SOURCE_ID == route.get("source") and bool(route.get("model"))
        and "modelMismatch" in result and result["modelMismatch"] is None)


def engine_reply_facts(result: dict, target: dict, engine_ref) -> dict:
    """What one usable engine reply may teach of its tokenizer: whether its receipt names the route its send asked for,
    and for Claude Code the input of its first provider response (None: not stated).

    Where that source answers an alias or a context selector (``opus``, ``claude-opus-5-6[1m]``) under the model's full
    name (``reply_model_confirmed``), what the reply teaches stays under the selector that was asked. Its usage is the
    total of a launch that can hold several provider requests, so only ``firstInputTokens`` counts the bytes sent, where
    the same result states it of the model that answered (either of the two names may keep its ``[1m]``); a reply without
    it teaches no density. Billing and ordinary statistics read that total as before."""
    from ouroboros.claudexor_model_recovery import stated_limits
    from ouroboros.claudexor_model_source import SOURCE_ID

    route, asked, engine = result["route"], (target.get("source"), target.get("resolved_model")), target.get("_density_engine")
    launch = target.get("source") == SOURCE_ID
    # A route receipt from a newly pointed engine still belongs to that send, not its old fit's key.
    same_engine = not target.get("connection") or (bool(engine) and engine == remote_engine_scope(engine_ref))
    confirmed = reply_model_confirmed(result, *asked)
    facts = {"_density_route_confirmed": same_engine and confirmed}
    if launch:
        limits = stated_limits(result) or {}
        answered = str(route.get("model") or "").removesuffix("[1m]")
        matches = answered and answered == str(limits.get("model") or "").removesuffix("[1m]")
        facts["_density_input_tokens"] = limits.get("firstInputTokens") if same_engine and confirmed and matches else None
    return facts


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

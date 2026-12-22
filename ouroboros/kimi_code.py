"""Kimi Code's documented membership API, selected by a named connection's explicit profile, and the one source of
the effort, temperature and reasoning rules both Kimi profiles follow (``kimi_payg`` names the Open Platform's IDs).

Kimi's Hermes guide (https://www.kimi.com/code/docs/en/third-party-tools/hermes.html,
read 2026-12-09) names the membership Chat endpoint. Its Community Guidelines require
honest client identity. Model rules come from the two plans' references below and in
``kimi_payg``. Both were checked offline; recheck empty reasoning echo and the tool
schema dialect on each plan's first live exchange.
"""
from __future__ import annotations

import json
from copy import deepcopy
from urllib.parse import unquote

from ouroboros import kimi_payg
from ouroboros.kimi_payg import K27_MODELS, is_kimi_payg_target, payg_k3

PROFILE = "kimi-code"
BASE_URL = "https://api.kimi.ai/coding/v1"
ECHO_OWNER_KEY = "_kimi_echo_owner"
# https://www.kimi.com/code/docs/en/kimi-code/models.html (2026-12-20, docs only); recheck when IDs retire. Its
# Highspeed alias is K2.7 Code, not adjustable K2.8. An unlisted ID keeps its profile's default: adjustable on the
# membership, generic compatible Chat on the Open Platform. The setup contract publishes this table (``effort_contract``).
EFFORT_MODELS = {
    PROFILE: {"adjustable": ("k3.1-pro", "k3.1-pro-highspeed", "k3", "k3-256k", "kimi-for-coding"),
              "fixed": ("kimi-for-coding-highspeed",), "default": "adjustable"},
    kimi_payg.PROFILE: {"adjustable": kimi_payg.K3_MODELS, "fixed": kimi_payg.K2_MODELS, "default": "generic"},
}
# The local scale on Kimi's low/high/max. Never 'none' (rejection or model substitution); an unknown explicit tier
# is max, not an omitted field with a model-dependent default.
EFFORT_TIERS = {"none": "low", "minimal": "low", "low": "low", "medium": "high", "high": "high",
                "xhigh": "max", "max": "max", "ultra": "max"}


def kimi_code_address(value: object) -> str:
    """Only the documented membership endpoint, with no host or path aliases."""
    return BASE_URL if isinstance(value, str) and value.strip() == BASE_URL else ""


def is_kimi_code(target: dict | None) -> bool:
    return bool(target and target.get("provider") == "openai-compatible" and target.get("profile") == PROFILE)


def is_kimi_profile(target: dict | None) -> bool:
    return is_kimi_code(target) or is_kimi_payg_target(target)


def uses_kimi_reasoning_echo(target: dict) -> bool:
    """Whether the wire requires the field; provenance applies to both profiles regardless."""
    return is_kimi_code(target) or payg_k3(target) or (
        is_kimi_payg_target(target) and target.get("resolved_model") in K27_MODELS)


def _effort_kind(target: dict | None) -> str:
    """``adjustable``, ``fixed`` or ``generic`` for a model on a Kimi profile; '' elsewhere."""
    if not is_kimi_profile(target):
        return ""
    rules, model = EFFORT_MODELS[target["profile"]], target.get("resolved_model")
    return next((kind for kind in ("adjustable", "fixed") if model in rules[kind]), rules["default"])


def known_adjustable_effort(target: dict) -> bool:
    """A listed adjustable ID only, never a profile default: the effort a learned wire repair must keep."""
    return is_kimi_profile(target) and target.get("resolved_model") in EFFORT_MODELS[target["profile"]]["adjustable"]


def adjustable_effort(target: dict) -> bool:
    return _effort_kind(target) == "adjustable"


def fixed_effort(target: dict) -> bool:
    return _effort_kind(target) == "fixed"


def effort_contract() -> dict:
    """``providerProfiles['openai-compatible'].kimiEffort`` of the setup contract: this module's table, as data."""
    return {"tiers": dict(EFFORT_TIERS), "profiles": {profile: {
        "adjustable": list(rules["adjustable"]), "fixed": list(rules["fixed"]), "default": rules["default"],
    } for profile, rules in EFFORT_MODELS.items()}}


def kimi_reasoning_effort(tier: str) -> str:
    return EFFORT_TIERS.get(tier, "max")


def fixed_temperature(target: dict) -> bool:
    # Code: k3.1-pro answered "only 1 is allowed" live (razzant/ouroboros#2588, 2026-11-04); its Highspeed sibling has
    # no such evidence. Open Platform: its documented K3 and K2 IDs (``kimi_payg``).
    if is_kimi_code(target):
        return target.get("resolved_model") == "k3.1-pro"
    return is_kimi_payg_target(target) and target.get("resolved_model") in (*kimi_payg.K3_MODELS, *kimi_payg.K2_MODELS)


def withholds_temperature(target: dict, temperature: object) -> bool:
    """Only the host's hint (``request_wire_recovery.resolve_temperature_hint``) yields to a fixed temperature: an
    explicit value, zero included, is sent and the provider's refusal of it stands."""
    return temperature is not None and target.get("temperature_hint") == temperature and fixed_temperature(target)


def metadata_cache_key(route_fp: str, target: dict | None, model: str) -> str:
    """Private key for learned plan limits. Public route ids and owner assertions keep their own scope."""
    if not is_kimi_profile(target):
        return route_fp
    from ouroboros.context_window import bound_target_scope

    return f"{target['profile']}:{bound_target_scope(target, model)}:{route_fp}"


_ECHO_KEY_ONLY = "key-only"  # a host witness of the resolved key without a recorded connection revision


def _echo_owner(target: dict) -> list[str] | None:
    from ouroboros.context_window import bound_target_scope
    from ouroboros.llm_routing import target_connection_identity

    # A document generation moves on every save, but does not name the key. Legacy document or empty markers stay
    # private on replay. A new key-only stamp needs the digest of the resolved credential and a coherent route read.
    if not target.get("api_key") or str(target.get("connection_document") or "").startswith("unproven:"):
        return None
    provider, connection, endpoint, _ = target_connection_identity(target)
    model = str(target.get("resolved_model") or "")
    if connection and endpoint and model and (scope := bound_target_scope(target, model)):
        # A request-local mapping can prove its own exact binding but never inherits a saved account's revision.
        account = "request-local" if target.get("_explicit_settings") else target.get("dispatch_account") or _ECHO_KEY_ONLY
        return [provider, connection, endpoint, str(account), model, scope]
    return None


def _same_echo_owner(source: object, owner: list[str]) -> bool:
    if not isinstance(source, list) or len(source) != len(owner) or source[:3] != owner[:3] or source[4:] != owner[4:]:
        return False
    # An unchanged exact key can gain its first revision. Never bridge two established revisions, or replay a
    # revision-bound reply to a target that no longer proves that revision. Do not rewrite the retained message.
    return source[3] == owner[3] or (source[3] == _ECHO_KEY_ONLY and owner[3].startswith("api:"))


def stamp_reasoning_echo(message: dict, target: dict) -> dict:
    """Stamp only the physical reply, never a replayed or provider-supplied identity."""
    message.pop(ECHO_OWNER_KEY, None)
    if is_kimi_profile(target) and isinstance(message.get("reasoning_content"), str):
        # Even an unproven reply needs a private marker so another provider cannot treat its reasoning as ordinary.
        message[ECHO_OWNER_KEY] = _echo_owner(target) or []
    return message


def project_reasoning_echo(messages: list[dict], target: dict) -> list[dict]:
    """One send-copy check, independent of which path rebuilt the history."""
    profiled = is_kimi_profile(target)
    needs_echo = uses_kimi_reasoning_echo(target)
    owner = _echo_owner(target) if profiled else None
    result = []
    for row in messages:
        assistant = row.get("role") == "assistant"
        if ECHO_OWNER_KEY in row or (profiled and ("reasoning_content" in row or (needs_echo and assistant))):
            row = dict(row)
            source = row.pop(ECHO_OWNER_KEY, None)
            if not (assistant and owner and _same_echo_owner(source, owner)
                    and isinstance(row.get("reasoning_content"), str)):
                if needs_echo and assistant:
                    row["reasoning_content"] = ""
                else:
                    row.pop("reasoning_content", None)
        result.append(row)
    return result


def auth_hint(status: int, target: dict | None = None) -> str:
    """The owner's next step after a refused key (a 401; on the membership a 403 too): each profile's own console,
    and the other plan's key named."""
    if is_kimi_payg_target(target):
        return "Invalid key. Check the API key in Kimi Open Platform. Kimi Code membership keys cannot be used here."
    return ("Invalid key. Check for an expired or revoked membership key in Kimi Code Console. "
            "Kimi Open Platform keys cannot be used here."
            if status == 401 else "Access denied. Check whether your Kimi Code plan includes the chosen model or feature.")


# https://www.kimi.com/code/docs/en/kimi-code/error-reference.html (read 2026-12-10; docs only).
# This endpoint documents message matching, not machine codes. Match the current error.message
# at its opening, not quoted or sibling diagnostics. Recheck on the first live exchange.
_USAGE_WINDOWS = ("you've reached your 5-hour usage limit", "you've reached your weekly (7-day) usage limit",
                  "you've reached your monthly usage limit for this billing cycle")
_CREDIT_LIMITS = ("your credit balance is insufficient", "your organization's extra usage balance has run out",
                  "you've reached the extra usage limit set for your account by your organization")
_MEMBERSHIP_LOOKUP = "we're unable to verify your membership benefits at this time"


def refusal(status: int | None, answer) -> tuple[str, str, str]:
    """Classify this profile's current response, never a quoted upstream history item."""
    if status == 401:
        return "auth_error", "", auth_hint(401)
    error = answer.objects[0] if answer.objects else None  # provider_answer unwraps the received error object
    text, speaker = (error.message, error.speaker) if error else ("", "")
    opening = text.casefold()
    if status == 403:
        if opening.startswith(_MEMBERSHIP_LOOKUP):
            return "provider_transient", speaker, text
        return "auth_error", speaker, text or auth_hint(403)
    if status == 429:
        if opening.startswith(_USAGE_WINDOWS):
            return "subscription_window_exhausted", speaker, text
        if opening.startswith(_CREDIT_LIMITS):
            return "quota_exhausted", speaker, text
    return "", "", ""


def returned_refusal(provider: str, profile: str | None, answer) -> tuple[str, str, str] | None:
    """Read a completed body's own 429 under its captured plan; the caller checks for contrary work."""
    if answer.status == 429 and answer.walk_complete and is_kimi_code({"provider": provider, "profile": profile}):
        verdict = refusal(answer.status, answer)
        return verdict if verdict[0] else None
    return None


def confirmed_window_refusal(error: Exception, capture, *, model: str, use_local: bool) -> bool:
    """A received membership 429 can end the request even with an unresolved bill."""
    from ouroboros.failure_classification import raised_refusal_conflicts
    from ouroboros.llm_stream import ProviderStreamError
    from ouroboros.route_health import ApiKeyBodyRefusal

    if not (model and not use_local and getattr(capture, "state", None) in {"settled", "unresolved"}
            and capture.attempt_id and capture.provider == "openai-compatible" and capture.model == model
            and capture.connection_profile == PROFILE
            and (getattr(error, "kimi_code_refusal", None) or (None,))[0] == "subscription_window_exhausted"):
        return False
    if isinstance(error, ApiKeyBodyRefusal):  # built from the uncontradicted wire body, not an HTTP 429 envelope
        return error.status_code == 429
    if isinstance(error, ProviderStreamError):  # the frame's code, with this attempt's receipt and prior work checked below
        return capture.provider_status_code == error.status_code == 429 and not raised_refusal_conflicts(error, 429)
    return (capture.provider_status_code == getattr(getattr(error, "response", None), "status_code", None) == 429
            and not (getattr(error, "stream_incomplete", False) or getattr(error, "receiver_abandoned", False))
            and not raised_refusal_conflicts(error, 429, provider=capture.provider))


def mark_attempt(exc: Exception, target: dict) -> None:
    if not is_kimi_code(target):
        return
    from ouroboros._usage_response import provider_answer

    status = getattr(exc, "status_code", None)
    if status in {401, 403, 429} and (fact := refusal(status, provider_answer(exc)))[0]:
        exc.kimi_code_refusal = fact  # type: ignore[attr-defined]


def tool_schemas(tools: list[dict]) -> list[dict]:
    """Project the four offline-observed MFJS refusals on a copy; anything else is sent as written (an unknown
    shape is the provider's to refuse) and runtime validation still uses the original."""
    result = deepcopy(tools)
    for tool in result:
        parameters = tool.get("function", {}).get("parameters")
        _schema(parameters, (), _pointer_targets(parameters))
    return result


_NAMED_SCHEMAS = ("properties", "patternProperties", "dependentSchemas", "$defs", "definitions", "dependencies")
_SCHEMAS = ("items", "additionalItems", "additionalProperties", "unevaluatedItems", "unevaluatedProperties",
            "contains", "propertyNames", "not", "if", "then", "else", "anyOf", "allOf", "oneOf", "prefixItems",
            "contentSchema")


def _schema_children(node: dict):
    """Each subschema with its JSON-pointer segments below ``node``."""
    for keyword in _NAMED_SCHEMAS:
        if isinstance(children := node.get(keyword), dict):
            for name, child in children.items():
                yield (keyword, name), child
    for keyword in _SCHEMAS:
        child = node.get(keyword)
        if isinstance(child, list):  # Includes tuple-form items in older drafts.
            for index, branch in enumerate(child):
                yield (keyword, str(index)), branch
        elif isinstance(child, dict):
            yield (keyword,), child


def _pointer_targets(node: object, at: tuple = (), embedded: bool = False) -> set[tuple] | None:
    """The document paths local ``$ref`` and ``$dynamicRef`` pointers reach; ``None`` if a pointer starts elsewhere
    (another document or an embedded resource), which this projection does not place. An anchor is not a path."""
    if not isinstance(node, dict):
        return set()
    resource = node.get("$id", node.get("id"))
    embedded = embedded or bool(at) and isinstance(resource, str) and not resource.startswith("#")
    targets = set()
    for keyword in ("$ref", "$dynamicRef"):  # A JSON-pointer fragment makes $dynamicRef resolve as $ref does.
        ref = node.get(keyword)
        uri, mark, fragment = ref.partition("#") if isinstance(ref, str) else ("", "", "")
        pointer = unquote(fragment)  # RFC 6901 section 6: decode the fragment, then split, then unescape once.
        if not mark or not pointer.startswith("/"):
            continue
        if uri or embedded:
            return None
        targets.add(tuple(part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:]))
    for segments, child in _schema_children(node):
        if (inner := _pointer_targets(child, at + segments, embedded)) is None:
            return None
        targets |= inner
    return targets


_TUPLE_KEYS = ("prefixItems", "items", "additionalItems", "minItems", "maxItems")


def _schema(node: object, at: tuple = (), pointed: set[tuple] | None = frozenset()) -> None:
    """Fold the observed shapes of ``node`` (at ``at``); a nullable array whose tuple keywords a local pointer
    reaches, or any in a schema whose pointers are not all placed (``pointed`` None), stays as written."""
    if not isinstance(node, dict):
        return
    types = node.get("type")
    if isinstance(types, list):
        if "default" in node:
            _describe(node, f"Default: {json.dumps(node.pop('default'), ensure_ascii=False)}.")
        moved = {at + (key,) for key in _TUPLE_KEYS}
        if "array" in types and "items" in node and pointed is not None and not any(
                target[:len(at) + 1] in moved for target in pointed):
            node.pop("type")
            # A tuple's keywords read each other in one schema object (2020-12 prefixItems with items, Draft 7's
            # items list with additionalItems): they move to the array branch together, never split across it.
            array_only = {key: node.pop(key) for key in _TUPLE_KEYS if key in node}
            branches = [{"type": kind, **(array_only if kind == "array" else {})} for kind in types]
            if "anyOf" in node:  # Preserve the independent union rather than overwriting it.
                node.setdefault("allOf", []).append({"anyOf": branches})
            else:
                node["anyOf"] = branches
    if "exclusiveMinimum" in node:
        exclusive = node["exclusiveMinimum"]
        floor = node.get("minimum") if exclusive is True else exclusive
        if exclusive is False or isinstance(floor, (int, float)) and not isinstance(floor, bool):
            node.pop("exclusiveMinimum")  # Draft 4's true modifies minimum; false changes nothing.
            if exclusive is not False:
                _describe(node, f"Value must be greater than {floor}.")
    if node.pop("uniqueItems", None) is True:
        _describe(node, "Items must be unique.")
    for segments, child in _schema_children(node):
        _schema(child, at + segments, pointed)


def _describe(node: dict, note: str) -> None:
    node["description"] = f"{node.get('description', '')} {note}".strip()

"""Shared low-level route shape for configured actors and reviewer rows.

The two settings keep different public wire vocabularies (``api_model`` versus
``api_chat`` and different credential-pin keys).  This module owns only the
common mechanical facts: route kind, target identity, optional account pin, the
engine a session runs on, and the ban on provider ``::`` syntax for agent-session targets.

A session route's ``engine`` names a remote engine connection (``remote_engines``): where the
session runs, orthogonal to its harness, model and account; "" is the owned engine and is not
written, so a local route's bytes stay as they were. ``workspace`` (with an engine only) names a
remote workspace that connection declares: the session then works in that folder on the host
instead of a staged copy (``remote_workspace``). An ``api_model`` route names its engine in its
target (``claudexor@<engine>::source=model``) and carries neither field.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

ROUTE_KIND_API_MODEL = "api_model"
ROUTE_KIND_AGENT_SESSION = "agent_session"


@dataclass(frozen=True)
class RouteSpec:
    kind: str  # api_model | agent_session
    target_id: str
    credential_profile_id: str = ""
    engine: str = ""  # a session's remote engine connection; "" = the owned engine
    workspace: str = ""  # a declared remote workspace on that engine's host; "" = a staged copy
    # Memory only: the engine a PR-era row saved its pin beside, whose account that pin is ("" = This Mac's).
    pin_engine: str = ""

    @property
    def is_session(self) -> bool:
        return self.kind == ROUTE_KIND_AGENT_SESSION

    @property
    def supports_account_pin(self) -> bool:
        """Managed model transports share the same account field as agent sessions."""
        from ouroboros.provider_models import provider_for_model

        return self.is_session or provider_for_model(self.target_id) == "claudexor"


def parse_route_spec(
    raw: Any,
    *,
    setting: str,
    where: str,
    kind_aliases: Mapping[str, str],
    pin_key: str,
    allow_empty_target: bool = False,
    reject_unknown: bool = False,
    strict_strings: bool = False,
    reject_api_pin: bool = False,
) -> RouteSpec:
    """Parse one route while letting each owning setting retain its wire ABI."""
    if not isinstance(raw, dict):
        raise ValueError(f"{setting}: {where} route must be an object {{kind, target_id}}")
    if reject_unknown:
        unknown = sorted(set(raw) - {"kind", "target_id", pin_key, "engine", "workspace"})
        if unknown:
            raise ValueError(f"{setting}: {where} route has unknown keys: {unknown}")

    raw_kind = raw.get("kind")
    if strict_strings and not isinstance(raw_kind, str):
        raise ValueError(f"{setting}: {where} route.kind must be a string")
    kind_text = str(raw_kind or "").strip().lower()
    kind = kind_aliases.get(kind_text, "")
    if not kind:
        valid = ", ".join(kind_aliases)
        raise ValueError(f"{setting}: {where} names an unknown route kind {kind_text!r}; valid: {valid}")

    raw_target = raw.get("target_id")
    if strict_strings and not isinstance(raw_target, str):
        raise ValueError(f"{setting}: {where} route.target_id must be a string")
    target = str(raw_target or "").strip()
    if not target and not allow_empty_target:
        raise ValueError(f"{setting}: {where} route.target_id is empty")
    if kind == ROUTE_KIND_AGENT_SESSION and "::" in target:
        raise ValueError(
            f"{setting}: {where} session target {target!r} uses '::' — a delegated row is spelled harness[=model]"
        )
    if kind == ROUTE_KIND_API_MODEL:
        from ouroboros.provider_models import provider_for_model, parse_claudexor_model

        if provider_for_model(target) == "claudexor":
            parse_claudexor_model(target)  # Validate Auto too, before serialization or execution.

    raw_pin = raw.get(pin_key)
    if strict_strings and raw_pin is not None and not isinstance(raw_pin, str):
        raise ValueError(f"{setting}: {where} route.{pin_key} must be a string")
    pin = str(raw_pin or "").strip()
    engine = _engine(raw.get("engine"), kind, setting=setting, where=where)
    route = RouteSpec(kind=kind, target_id=target, credential_profile_id=pin, engine=engine,
                      workspace=_workspace(raw.get("workspace"), engine, setting=setting, where=where))
    if reject_api_pin and pin and not route.supports_account_pin:
        raise ValueError(f"{setting}: {where} route.{pin_key} is meaningful only for agent_session or a managed model source")
    return route


def _engine(raw: Any, kind: str, *, setting: str, where: str) -> str:
    """A session route's remote engine name (the connection-name grammar), "" when absent."""
    if raw is None or raw == "":
        return ""
    from ouroboros.remote_engines import _RESERVED_NAMES, CONNECTION_NAME

    if kind != ROUTE_KIND_AGENT_SESSION:
        raise ValueError(f"{setting}: {where} route.engine is meaningful only for agent_session; an API route "
                         "names its engine in its target (claudexor@<engine>::source=model)")
    if not isinstance(raw, str) or not CONNECTION_NAME.fullmatch(raw) or raw in _RESERVED_NAMES:
        raise ValueError(f"{setting}: {where} route.engine must name an engine connection")
    return raw


def _workspace(raw: Any, engine: str, *, setting: str, where: str) -> str:
    """A session route's declared remote workspace: an absolute folder on its engine's host, "" when absent."""
    if raw is None or raw == "":
        return ""
    from ouroboros.remote_engines import remote_path_error

    if not engine:
        raise ValueError(f"{setting}: {where} route.workspace needs route.engine: it is a folder on that engine's host")
    if (error := remote_path_error(raw, home_ok=False)):
        raise ValueError(f"{setting}: {where} route.workspace {error}")
    return raw


def session_location(route: Mapping[str, Any]) -> dict[str, str]:
    """``{engine, workspace}`` of a stored session route object, "" for the owned engine and a staged copy."""
    return {"engine": str(route.get("engine") or ""), "workspace": str(route.get("workspace") or "")}


def route_spec_dict(route: RouteSpec, *, api_kind: str, pin_key: str, placement: bool = True) -> dict[str, str]:
    """Serialize through the owning setting's public kind/pin spellings. ``placement=False`` (the saved roster) never
    writes ``engine``/``workspace``/``pin_engine``: where a session runs is saved beside the roster
    (``remote_placement``)."""
    payload = {
        "kind": "agent_session" if route.is_session else api_kind,
        "target_id": route.target_id,
    }
    if route.supports_account_pin:
        payload[pin_key] = route.credential_profile_id
    if route.engine and placement:
        payload["engine"] = route.engine
    if route.workspace and placement:
        payload["workspace"] = route.workspace
    if route.pin_engine and placement and payload.get(pin_key):
        payload["pin_engine"] = route.pin_engine
    return payload


# Harnesses whose model slugs END with the reasoning tier (``grok-4.7-xhigh-fast``): the
# level is the model's identity, in a session target and in a Claudexor-managed API model alike.
_SLUG_EFFORT_HARNESSES = frozenset({"cursor", "agy"})

# Claudexor's family selector (``family/<key>``): a model chosen apart from its effort. The engine
# alone resolves it to a listed native id of the running account, from the run's effort; the host
# never reads a level from it, never derives a native id from it and never strips the prefix.
MODEL_FAMILY_SELECTOR_PREFIX = "family/"
# ECMAScript WhiteSpace and LineTerminator (``trim``, ``/\\s/``), the engine's reading of a selector. Python's
# ``str.isspace`` differs (adds U+001C-U+001F and U+0085, lacks U+FEFF), so it would let a selector pass unseen.
_ENGINE_WHITESPACE = ("\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009"
                      "\u200a\u2028\u2029\u202f\u205f\u3000\ufeff")


def is_model_family_selector(model: Any) -> bool:
    """Whether the engine reads ``model`` as its selector grammar (a malformed key included): the namespace
    after leading whitespace, as the engine trims it there. A native id is never trimmed or rewritten."""
    return isinstance(model, str) and model.lstrip(_ENGINE_WHITESPACE).startswith(MODEL_FAMILY_SELECTOR_PREFIX)


def model_family_selector_error(model: Any) -> str:
    """Why a selector cannot be saved ('' when it is well formed or not a selector at all), as a clause that
    follows its row's name. Any engine whitespace refuses it, at its edges too: the browser refuses such a saved
    target as a whole (``/\\s/``), so accepting it here would leave a roster the page cannot reopen."""
    if not is_model_family_selector(model):
        return ""
    key = model[len(MODEL_FAMILY_SELECTOR_PREFIX):] if model.startswith(MODEL_FAMILY_SELECTOR_PREFIX) else ""
    if key and not any(ch in _ENGINE_WHITESPACE for ch in key):
        return ""
    return f"names model {model!r}, which is not a family selector (family/<key> without whitespace)"


# A context offer (``context/<window>/<model>``): Cursor's ``modelContexts`` selector, expanded by the engine to one
# composed vendor id, its level staying in the model name; ``subagent_route_health.family_admission`` admits it. It is
# engine vocabulary only on Cursor: on every other harness the same string is an ordinary manual id (engine INV-104),
# so it is read from the harness a request NAMES, never from one a run fell back to.
MODEL_CONTEXT_SELECTOR_PREFIX = "context/"
_CONTEXT_SELECTOR_HARNESSES = frozenset({"cursor"})


def is_model_context_selector(harness: Any, model: Any) -> bool:
    """Whether the engine reads ``model``, requested on ``harness``, as a context offer (a malformed one included)."""
    return (str(harness or "").strip().lower() in _CONTEXT_SELECTOR_HARNESSES and isinstance(model, str)
            and model.lstrip(_ENGINE_WHITESPACE).startswith(MODEL_CONTEXT_SELECTOR_PREFIX))


# The engine selector's window token (``model-context.ts``), not a token count.
_CONTEXT_VALUE = re.compile(r"[a-z0-9][a-z0-9._-]*")


def model_context_selector_error(harness: Any, model: Any) -> str:
    """Validate the selector's form as in ``modelContextSelectorError``. Keep inner slashes in the model id;
    the engine alone expands the vendor request. Other harnesses keep their ordinary manual ids."""
    if not is_model_context_selector(harness, model):
        return ""
    from ouroboros.settings_scales import EFFORT_SCALE

    rest = model[len(MODEL_CONTEXT_SELECTOR_PREFIX):]
    window, slash, model_id = rest.partition("/")
    key, _, level = model_id.rpartition("-")
    if (slash and _CONTEXT_VALUE.fullmatch(window) and key and level in EFFORT_SCALE
            and not any(token in EFFORT_SCALE for token in key.split("-"))
            and not any(ch in _ENGINE_WHITESPACE or ch in "[]=," for ch in model)):
        return ""
    return f"names model {model!r}, which is not a context selector (context/<window>/<model>-<level>)"


def is_engine_model_selector(harness: Any, model: Any) -> bool:
    """A family, or on its harness a context offer: a selector the engine resolves, never a model that ran."""
    return is_model_family_selector(model) or is_model_context_selector(harness, model)


def harness_model_named_effort(harness: str, model: str) -> str:
    """THE detector: the tier a ``harness``'s model slug encodes (a trailing ``-fast``
    stripped), '' for every other harness or slug. A raw Claudexor API model keeps this reading
    whatever its spelling (``api_model_named_effort``): family selectors are an agent-session
    contract, excluded only on that side (``session_model_named_effort``)."""
    if str(harness or "").strip().lower() not in _SLUG_EFFORT_HARNESSES:
        return ""
    from ouroboros.settings_scales import EFFORT_SCALE

    text = str(model or "").strip()
    compound_model = text[:-5] if text.lower().endswith("-fast") else text
    encoded = compound_model.rsplit("-", 1)[-1].lower()
    return encoded if encoded in EFFORT_SCALE else ""


def session_model_named_effort(harness: str, model: str) -> str:
    """The tier an agent-session model names: a family selector names none (the engine picks its member from the
    run's effort, whatever words its key holds); any other model reads the shared detector."""
    return "" if is_model_family_selector(str(model or "")) else harness_model_named_effort(harness, model)


def compound_session_effort(route: RouteSpec) -> str:
    """Effort already encoded in a Cursor/Agy compound session slug, if any."""
    if not route.is_session:
        return ""
    harness, separator, model = route.target_id.partition("=")
    return session_model_named_effort(harness, model) if separator else ""


def api_model_named_effort(model: str) -> str:
    """Effort encoded in a Claudexor-managed API model name (``claudexor::cursor=<slug>``), if any."""
    from ouroboros.provider_models import parse_claudexor_model, provider_for_model

    if provider_for_model(model) != "claudexor":
        return ""
    try:
        source, native = parse_claudexor_model(model)
    except ValueError:
        return ""
    return harness_model_named_effort(source, native)


def model_named_effort(route: RouteSpec) -> str:
    """The level a route's model name carries — session target or API model — '' when none.
    It wins over every pin, request and range (``settings_scales.choose_effort``); a stored
    API row's contradicting pin is set aside at execution and disclosed, never a parse error."""
    return compound_session_effort(route) if route.is_session else api_model_named_effort(route.target_id)


def validate_compound_session_effort(
    route: RouteSpec,
    effort: str,
    *,
    setting: str,
    where: str,
) -> None:
    """Reject two contradictory effort authorities on Cursor/Agy session routes (the shared
    parser runs on stored rows too, so this rule stays exactly as wide as it was)."""
    if not effort:
        return
    encoded = compound_session_effort(route)
    if encoded and encoded != effort:
        raise ValueError(
            f"{setting}: {where} effort {effort!r} conflicts with compound route effort {encoded!r}"
        )


__all__ = [
    "api_model_named_effort",
    "compound_session_effort",
    "harness_model_named_effort",
    "is_engine_model_selector",
    "is_model_context_selector",
    "is_model_family_selector",
    "MODEL_CONTEXT_SELECTOR_PREFIX",
    "MODEL_FAMILY_SELECTOR_PREFIX",
    "model_context_selector_error",
    "model_family_selector_error",
    "model_named_effort",
    "ROUTE_KIND_AGENT_SESSION",
    "ROUTE_KIND_API_MODEL",
    "RouteSpec",
    "parse_route_spec",
    "route_spec_dict",
    "session_location",
    "session_model_named_effort",
    "validate_compound_session_effort",
]

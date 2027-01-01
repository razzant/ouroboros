"""Inline originals on the Claudexor model transport (ARCHITECTURE §6.3).

An original sent inline in a model request (an ``input_audio`` block or a PDF ``file`` block of a user or tool message,
in the one canonical form ``tools/vision_media.media_part`` builds) is uploaded only on positive declarations of the
engine the send reaches: its operation catalog negotiates ``includeInputClasses=true`` beside ``view=accounts`` on
``GET /v2/model-sources`` (and ``includeAdmission`` on the exact-model read); the request's source declares a class
for the block (its MIME type, roles, inline transport, decoded bytes per block, blocks per request including history);
and a provider-read catalog of the exact model on the selected account lists it once with that modality. Which MIME
types go is that declaration, never a model's name; an inline video has no class and goes nowhere. The sealed request
asks the engine for the same proof on the account it really dispatches to (``inputRequirements``: the modalities, and
for a pin the account fingerprint the call's selection witnessed). A class the source carries through its own agent
(``base64_stream``: Claude Code's PDF) is that source's word for every model of it: its catalog names a login and no
fingerprint and states no modality, so nothing more is asked and the recipient is that profile. Unknown is not denial,
yet no original is uploaded on unknown: the refusal is typed and comes before any byte, and nothing re-reads another
principal into a pin. Text and images keep their transport. A send's preparation proves its parts first
(``prove_inline_parts``), so that one the engine does not take becomes a note there instead of costing the question;
one in a repair's rebuilt copy goes only to whom that call was first proven for.
"""
from __future__ import annotations

import base64
import contextlib
import contextvars
import hashlib
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, NamedTuple

from ouroboros.gateways.claudexor import ClaudexorUnavailable, _READ_TIMEOUT_SEC
from ouroboros.gateways.claudexor_metadata import input_classes_declared, operation_query_supported
from ouroboros.llm_capability_policy import turn_engine_identity

# A call's own scratch on its target, as its continuation issuer is: the binding its selection witnessed, and the
# recipient (``{"model", "key", "account"}``, ``vision_media_recipient.media_route_key``) witnessed at preparation.
INPUT_BINDING_KEY, RECIPIENT_TARGET_KEY = "_model_input_binding", "_media_recipient"
PROTECTED_PICTURES_KEY = "_media_protected_pictures"  # frames or pages of the owner's file go to a server engine
_MODALITY_KIND = {"audio": "file", "file": "file"}  # the class kind that carries each modality (never ``image``)
_PDF, _STREAM = "application/pdf", "base64_stream"
_B64_BODY = re.compile(r"[A-Za-z0-9+/]*")
_B64_TAIL = re.compile(r"[A-Za-z0-9+/]{4}|[A-Za-z0-9+/][AQgw]==|[A-Za-z0-9+/]{2}[AEIMQUYcgkosw048]=")


class ModelInputRefused(ClaudexorUnavailable):
    """Nothing was uploaded: an inline original's route is not proven. ``reason`` names the missing proof:
    ``engine_undeclared``, ``source_undeclared``, ``role_unsupported``, ``encoding_invalid``, ``limit_exceeded``,
    ``model_unproven``, ``account_unwitnessed``, ``account_changed``, ``engine_changed`` or ``request_mismatch``."""

    def __init__(self, reason: str, detail: str):
        super().__init__("unsupported_parameter", f"VLM_NO_MEDIA_ROUTE: nothing was sent: {detail}")
        self.reason, self.detail = reason, detail

    def __reduce__(self):
        return type(self), (self.reason, self.detail)


class InputRoute(NamedTuple):
    """The stable key of an inline original's route, read from local settings alone (no engine is asked): the
    engine's connection ("" this computer's), the source, the model and the pinned profile ("" Auto)."""

    connection: str
    source: str
    model: str
    account: str


class InputClass(NamedTuple):
    kind: str
    mime_types: tuple
    max_bytes: int
    max_count: int
    transport: str
    roles: tuple


class InlineInput(NamedTuple):
    index: int  # the message carrying it
    role: str
    modality: str
    mime: str
    size: int  # decoded bytes


@dataclass(frozen=True)
class ModelInputBinding:
    """What one engine proved for one route: its source's declared classes and, on the account it selected, the
    exact model with these modalities. When it was observed is evidence, not identity."""

    route: InputRoute
    modalities: tuple
    engine: tuple  # (remote engine identity, store identity) of the engine that answered
    classes: tuple
    profile: str
    fingerprint: str  # the account the catalog read names (asked of the engine for a pin only); "": the profile alone
    observed_at: str = field(compare=False)

    def requirements(self) -> dict:
        """The ``inputRequirements`` a request of this route asks, ``{}`` for none: the modalities a provider catalog
        proves (a ``base64_stream`` class is its source's own word), and for a pin the account witnessed."""
        asked = [each for each in self.modalities if not _source_states(self.classes, each)]
        return {"modalities": asked, **({"accountFingerprint": self.fingerprint} if self.route.account else {})
                } if asked else {}


def input_route(model: str, *, model_role: str = "", model_account_override: str | None = None) -> InputRoute:
    """The route key of a send of ``model`` for ``model_role``, its pin read as that send reads it
    (``llm_substitution.send_account``). Local settings only: an ingress or reply path may key on it; the proof is
    ``prove_inline_parts``'s, at send preparation."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
    from ouroboros.provider_models import claudexor_engine, claudexor_route, parse_claudexor_model

    source, native = parse_claudexor_model(model)
    connection = claudexor_engine(model, use_local=False)
    pin = model_account_override if model_account_override is not None else model_role_option(
        MODEL_ACCOUNTS_KEY, model_role, model=claudexor_route(connection, source, native), use_local=False)
    return InputRoute(connection, source, native, str(pin or "").strip())


def request_route(payload: dict, target: dict) -> InputRoute:
    """The route key a built request names (``llm_claudexor._request``) on its target's engine."""
    account = payload.get("account") or {}
    pin = str(account.get("profileId") or "") if account.get("mode") == "pin" else ""
    return InputRoute(str(target.get("connection") or ""), str(payload["source"]), str(payload["model"]), pin)


def _admitted_repair_pin(target: dict, role: str, binding: ModelInputBinding, orig: Any) -> Any:
    from ouroboros.compatible_profiles import _SettingsBindingPin, is_acting_round_call, settings_pin
    from ouroboros.model_wait import current_model_wait

    if current_model_wait() is None or (orig is not None and not isinstance(orig, _SettingsBindingPin)):
        return binding.route.account
    if getattr(orig, "admitted_repair", False) and str(orig) == binding.route.account:
        return orig
    acting = is_acting_round_call(role) if getattr(orig, "acting_pin", None) is None else bool(orig.acting_pin)
    return settings_pin(
        binding.route.account, (str(target.get("usage_model") or ""), False, binding.route.account),
        verified_retry=False, restore_none=(orig is None or bool(getattr(orig, "restore_none", False))),
        ignored_slot=getattr(orig, "ignored_slot", ()), follow_settings=getattr(orig, "follow_settings", True),
        acting_pin=acting, admitted_repair=True)


def _check_admitted_repair(target: dict, role: str, binding: ModelInputBinding | None, orig: Any) -> None:
    """Enforce exclusions and destination (model/engine) moves on a Standard repair while allowing same-destination account edits."""
    from ouroboros.compatible_profiles import (
        _SettingsBindingPin, _exclusion_role, _ignored_switch_stands, _override_matches,
        _reconcile_staged_unsettled, _same_route_dest, carried_ignored_slot, is_acting_round_call,
        merge_exclusions, pin_is_excluded, slot_is_excluded,
    )
    from ouroboros.llm_route_options import (
        _checks_followed_route, _helper_call_follows_settings, check_fallback_slot, followed_route_moved,
    )
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, _slot_role_binding, live_route_scope

    waiter = current_model_wait()
    if waiter is None or (orig is not None and not isinstance(orig, _SettingsBindingPin)):
        return
    ctx, model = getattr(waiter, "tool_context", None), str(target.get("usage_model") or "")
    route = (model, False)
    pin = binding.route.account if isinstance(binding, ModelInputBinding) else str(orig or "")
    acting = is_acting_round_call(role) if getattr(orig, "acting_pin", None) is None else bool(orig.acting_pin)
    ignored = getattr(orig, "ignored_slot", ())
    target_role = _exclusion_role(ignored, role)
    overridden = _override_matches(waiter, role, route, orig)
    with live_route_scope():
        all_ig = ignored
        if ctx is not None and not overridden:
            _reconcile_staged_unsettled(ctx, waiter=waiter)
            all_ig = merge_exclusions(ignored, carried_ignored_slot(ctx, role, acting=acting, reconcile=False))
            if target_role != role:
                all_ig = merge_exclusions(all_ig, carried_ignored_slot(ctx, target_role, acting=acting, reconcile=False))
            if pin_is_excluded(role, route, pin, all_ig) or (target_role != role and pin_is_excluded(target_role, route, pin, all_ig)):
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        check_fallback_slot(ctx, role, target_role, model, False, overrides=getattr(waiter, "overrides", None),
                            ignored=all_ig, pin=orig, exact_binding=None, round_wake=acting)
        if _checks_followed_route(waiter, role, round_wake=acting) and followed_route_moved(ctx, ignored_slot=all_ig, reconcile=False):
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if getattr(orig, "follow_settings", True) and _helper_call_follows_settings(waiter, role, round_wake=acting):
            cur = _slot_role_binding(role)
            if cur and not _same_route_dest(cur, route) and not (_ignored_switch_stands(role, all_ig) or slot_is_excluded(role, cur, all_ig)):
                err = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
                err.helper_rebind = cur
                raise err


def repair_admitted_account(target: dict, parameters: dict) -> dict:
    """Keep the first send's admitted inline-input account on a Standard tier repair while preserving Settings provenance."""
    binding = target.get(INPUT_BINDING_KEY)
    if not isinstance(binding, ModelInputBinding):
        return parameters
    role, orig = str(parameters.get("model_role") or ""), parameters.get("model_account_override")
    _check_admitted_repair(target, role, binding, orig)
    return {**parameters, "model_account_override": _admitted_repair_pin(target, role, binding, orig)}


def request_account(target: dict, messages: list, parameters: dict, *, work=None) -> dict:
    """Use the policy that admitted these originals, and keep it in the call's ``parameters``: a repair then prepares
    and seals its next request for that pin or Auto, even when the originals did not survive into it. Ordinary sends
    keep the role's live account selection.

    Auto retains its soft preference, read from the ``work`` that asks; only a dispatch, not an estimate, consumes an
    avoided account. Settings-derived pin provenance stays intact so dispatch reconciliation enforces newly resolved
    exclusions and forces re-preparation when the effective account differs from the witnessed input route.
    """
    from ouroboros.llm_substitution import send_account
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE

    binding, orig = target.get(INPUT_BINDING_KEY), parameters.get("model_account_override")
    if isinstance(binding, ModelInputBinding):
        role = str(parameters.get("model_role") or "")
        waiter = current_model_wait()
        if orig is None and waiter is None:
            parameters["model_account_override"] = binding.route.account
            return send_account(target, messages, parameters, work=work, consume=not parameters.get("prospective"))[0]
        if parameters.get("_processing_submission") == "standard":
            _check_admitted_repair(target, role, binding, orig)
            parameters["model_account_override"] = _admitted_repair_pin(target, role, binding, orig)
            return send_account(target, messages, {**parameters, "model_account_override": binding.route.account},
                                work=work, consume=not parameters.get("prospective"))[0]
        account = send_account(target, messages, parameters, work=work, consume=not parameters.get("prospective"))[0]
        resolved = str(account.get("profileId") or "") if account.get("mode") == "pin" else ""
        if resolved != binding.route.account:
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        return account
    return send_account(target, messages, parameters, work=work, consume=not parameters.get("prospective"))[0]


_CHILD_ACCOUNT_ADMIT: contextvars.ContextVar = contextvars.ContextVar("child_account_admit", default=None)


@contextlib.contextmanager
def child_account_admit_scope(admit: Callable[[dict, dict, str], None] | None):
    tok = _CHILD_ACCOUNT_ADMIT.set(admit)
    try: yield
    finally: _CHILD_ACCOUNT_ADMIT.reset(tok)


def revalidate_input_account(target: dict, payload: dict, role: str, override: Any) -> None:
    """Revalidate Settings-derived dispatch authority immediately before upload so late exclusions/edits force re-preparation."""
    if (child_admit := _CHILD_ACCOUNT_ADMIT.get()) is not None:
        child_admit(target, payload, role); return
    from ouroboros.compatible_profiles import _HELPER_CALL_KEYS, _SettingsBindingPin
    from ouroboros.llm_route_options import send_account_pin
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE
    if current_model_wait() is None or (override is not None and not isinstance(override, _SettingsBindingPin)): return
    binding, tok = target.get(INPUT_BINDING_KEY), _HELPER_CALL_KEYS.set(None)
    if getattr(override, "admitted_repair", False):
        try: _check_admitted_repair(target, role, binding, override)
        finally: _HELPER_CALL_KEYS.reset(tok)
        asked = payload.get("account") or {}
        asked_pin = str(asked.get("profileId") or "") if asked.get("mode") == "pin" else ""
        expected_pin = binding.route.account if isinstance(binding, ModelInputBinding) else str(override)
        if asked_pin != expected_pin:
            raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        return
    try: pin = send_account_pin(role, target.get("usage_model"), override)
    except Exception as error:
        if getattr(error, "_following_moved", False): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role) from None
        raise
    finally: _HELPER_CALL_KEYS.reset(tok)
    asked = payload.get("account") or {}
    asked_pin = str(asked.get("profileId") or "") if asked.get("mode") == "pin" else ""
    if (isinstance(binding, ModelInputBinding) and pin != binding.route.account) or pin != asked_pin:
        err = ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        from ouroboros.compatible_profiles import same_route_binding
        from ouroboros.llm_route_options import _helper_call_follows_settings
        from ouroboros.route_choice import _slot_role_binding
        if getattr(override, "follow_settings", True) and _helper_call_follows_settings(current_model_wait(), role):
            cur = _slot_role_binding(role)
            if cur and same_route_binding(cur, (str(target.get("usage_model") or ""), False, str(pin or ""))):
                err.helper_rebind = cur
        raise err


def bind_rebuilt(invocation, prepared: dict) -> tuple:
    """``(messages, target)`` of a repair's rebuilt call. A caller that prepared its messages anew (Main's projection,
    ``vision_query``) returned them unbound: they are bound as the first copy was (``vision_media.bind_for_target``), to
    the same model, role and account policy, on a target that keeps of that copy only whom it was proven for
    (``INPUT_BINDING_KEY``), so an original goes again to that recipient alone, whoever answers to the saved names now.
    The sealed copy itself (a helper without a callback) is bound already. Binding rebuilt originals may read the engine."""
    from ouroboros.tools.vision_media import DEPARTED_TARGET_KEY, REQUIRED_TARGET_KEY, bind_for_target, unbound_target

    target, messages = invocation.target, prepared["messages"]
    if messages == invocation.payload["messages"]:
        return messages, target
    first = target.get(RECIPIENT_TARGET_KEY) or {}
    plain = unbound_target(target, REQUIRED_TARGET_KEY, DEPARTED_TARGET_KEY, PROTECTED_PICTURES_KEY,
                           RECIPIENT_TARGET_KEY)
    return bind_for_target(messages, first.get("model") or target["usage_model"], plain, role=invocation.role,
                           account=first.get("account", prepared.get("model_account_override")))


def _canonical_size(data) -> int | None:
    """Decoded bytes of canonical padded standard base64 (what the engine's round trip accepts), else None. The text
    is matched, never decoded: a request may carry many large originals."""
    if (not isinstance(data, str) or not data or len(data) % 4 or not _B64_BODY.fullmatch(data, 0, len(data) - 4)
            or not _B64_TAIL.fullmatch(data, len(data) - 4)):
        return None
    return len(data) // 4 * 3 - (2 if data.endswith("==") else 1 if data.endswith("=") else 0)


def _modality(mime: str) -> str:
    return "audio" if mime.startswith("audio/") else "file" if mime == _PDF else ""


def _inline_block(block) -> tuple:
    """``(modality, mime, base64)`` of a canonical inline original, ``()`` for a block that carries none (text, an
    image); ``ModelInputRefused`` for a malformed one or an inline video, which no class carries."""
    from ouroboros.media_wire import part_media

    kind = block.get("type") if isinstance(block, dict) else None
    inner = block.get(kind) if kind in ("input_audio", "file", "video_url") else None
    if kind == "video_url":
        if isinstance(inner, dict) and str(inner.get("url") or "").startswith("data:"):
            raise ModelInputRefused("source_undeclared", "a Claudexor source takes no inline video")
        return ()
    if kind not in ("input_audio", "file"):
        return ()
    fields = {"format", "data"} if kind == "input_audio" else {"filename", "file_data"}
    canonical = (set(block) == {"type", kind} and isinstance(inner, dict) and set(inner) == fields
                 and all(isinstance(inner[name], str) for name in fields))
    mime = part_media(block)[1] if canonical else ""
    if not _modality(mime) or (kind == "file") != (mime == _PDF):
        raise ModelInputRefused("encoding_invalid", "an inline original is not one canonical audio or PDF block")
    head, _, data = inner["file_data"].partition(";base64,") if kind == "file" else ("", "", inner["data"])
    if kind == "file" and head != "data:" + _PDF:
        raise ModelInputRefused("encoding_invalid", "an inline PDF is not one base64 data URL")
    return _modality(mime), mime, data


def requested_modalities(messages: list) -> tuple:
    """The modalities a request's inline originals name, read without judging them (``require_model_inputs`` does)."""
    found = set()
    for message in messages if isinstance(messages, list) else ():
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else ():
            try:
                found.update(_inline_block(block)[:1])
            except ModelInputRefused:  # still asked: the strict check at upload refuses it typed
                found.add({"input_audio": "audio", "file": "file"}.get(block.get("type"), ""))
    return tuple(sorted(found - {""}))


def inline_inputs(messages: list) -> tuple:
    """Every inline original ``messages`` carry, in order, with its decoded size; a malformed one is refused here.
    Only user and tool messages may carry one; text and image parts are none."""
    found = []
    for index, message in enumerate(messages):
        content = message.get("content") if isinstance(message, dict) else None
        for block in content if isinstance(content, list) else ():
            item = _inline_input(index, str(message.get("role") or ""), block)
            if item is not None:
                found.append(item)
    return tuple(found)


def _inline_input(index: int, role: str, block) -> "InlineInput | None":
    held = _inline_block(block)
    if not held:
        return None
    if role not in ("user", "tool"):
        raise ModelInputRefused("role_unsupported", f"a {role or 'role-less'} message cannot carry an original")
    if (size := _canonical_size(held[2])) is None:
        raise ModelInputRefused("encoding_invalid", f"the {held[1]} original in message {index} is not canonical "
                                "standard base64")
    return InlineInput(index, role, held[0], held[1], size)


def refused_input(problem: Any, messages: Any) -> dict:
    """What an engine's typed refusal names by its place in ``messages``, the request as it was sent: an inline original
    by its SHA-256 (``refused_input``) or a picture by its key on the image path (``refused_image``); ``{}`` when it
    names no place or neither stands there."""
    from ouroboros.vision_routing import payload_image_digests

    context = (problem.get("context") if isinstance(problem, dict) else None) or {}
    try:
        block = messages[context["messageIndex"]]["content"][context["partIndex"]]
        if picture := payload_image_digests({"messages": [{"role": "user", "content": [block]}]}):
            return {"refused_image": next(iter(picture))}
        return {"refused_input": hashlib.sha256(base64.b64decode(_inline_block(block)[2])).hexdigest()}
    except (KeyError, IndexError, TypeError, ValueError, ModelInputRefused):
        return {}


def input_refusal_facts(error: Any) -> dict:
    """What a send refused before dispatch says of its inline media: the reason (this host's own check before
    upload, or the engine's) and the one it names (``refused_input``)."""
    said = ((error.problem or {}).get("context") or {}).get("modelInput")
    return {**({"model_input": str(said)} if said else {}), **(getattr(error, "refused_input", None) or {})}


def with_input_requirements(payload: dict, target: dict) -> dict:
    """``payload`` asking the engine to prove its inline originals on the account it dispatches to, before the request
    is sealed (no I/O): the modalities, and for a pin the fingerprint the call's witnessed binding
    (``INPUT_BINDING_KEY`` on its target) holds for this exact route. A request without one is returned unchanged, and
    so is one whose source states its classes itself (``_source_states``)."""
    if not (requested := requested_modalities(payload["messages"])):
        return payload
    route, binding = request_route(payload, target), target.get(INPUT_BINDING_KEY)
    held = binding if isinstance(binding, ModelInputBinding) and binding.route == route else None
    modalities = [each for each in requested if held is None or not _source_states(held.classes, each)]
    if not modalities:
        return payload
    witnessed = held.fingerprint if held is not None else ""
    return {**payload, "inputRequirements": {
        "modalities": modalities, **({"accountFingerprint": witnessed} if route.account and witnessed else {})}}


def _declared_classes(value) -> tuple | None:
    """A source's ``inputClasses`` (``()``: it declares none), or None: a malformed declaration declares nothing."""
    if not isinstance(value, list):
        return None
    classes = []
    for row in value:
        mimes, roles = (row.get("mime_types"), row.get("roles")) if isinstance(row, dict) else (None, None)
        if not (isinstance(mimes, list) and mimes and all(isinstance(mime, str) and mime for mime in mimes)
                and isinstance(roles, list) and roles and all(role in ("user", "tool") for role in roles)
                and all(type(row.get(key)) is int and row[key] > 0 for key in ("max_bytes", "max_count"))
                and isinstance(row.get("transport"), str) and isinstance(row.get("kind"), str)):
            return None
        classes.append(InputClass(row["kind"], tuple(mimes), row["max_bytes"], row["max_count"], row["transport"],
                                  tuple(roles)))
    return tuple(classes)


def _proven_account(catalog: dict, route: InputRoute, modalities) -> str:
    """The selected account's fingerprint when ``catalog`` names that account and proves ``modalities`` for exactly
    this model as the engine itself checks a request (verbatim, provider-read, listed once), else
    ``ModelInputRefused``. Auto needs a named account too; only a pin asks the engine for it. With no ``modalities``
    to prove (the source stated its own) the named profile is enough, and its fingerprint may be ""."""
    profile, fingerprint = catalog.get("credentialProfileId"), catalog.get("accountFingerprint")
    if not modalities:
        if catalog.get("source") != route.source or not isinstance(profile, str) or not profile or route.account not in (
                "", profile):
            raise _unwitnessed(route)
        return fingerprint if isinstance(fingerprint, str) else ""
    admission = catalog.get("admission") if isinstance(catalog.get("admission"), dict) else {}
    models = catalog.get("models") if isinstance(catalog.get("models"), list) else []
    entries = [row for row in models if isinstance(row, dict) and row.get("id") == route.model]
    declared = entries[0].get("inputModalities") if len(entries) == 1 else None
    if (catalog.get("source") != route.source or not isinstance(profile, str) or not profile
            or route.account not in ("", profile) or not isinstance(catalog.get("observedAt"), str)
            or not catalog["observedAt"] or catalog.get("provenance") != "provider_http"
            or admission.get("requestedModel") != route.model or not isinstance(declared, list)
            or not all(modality in declared for modality in modalities)):
        raise ModelInputRefused("model_unproven", f"the selected account's provider catalog does not prove "
                                f"{', '.join(modalities)} input for {route.model}")
    if not (isinstance(fingerprint, str) and fingerprint):
        raise _unwitnessed(route)
    return fingerprint


def _unwitnessed(route: InputRoute) -> ModelInputRefused:
    return ModelInputRefused("account_unwitnessed", "the account behind " + (
        f"profile {route.account}" if route.account else "the Auto selection") + " is unknown")


def _same_recipient(held: ModelInputBinding, engine: tuple, fingerprint) -> None:
    """Refuse unless ``engine`` and, for a pin, the account of ``fingerprint`` are whom ``held`` was proven for: the
    saved names of a connection and a profile outlive both. Auto leaves the account to the engine."""
    route = held.route
    if held.engine != engine:
        raise ModelInputRefused("engine_changed", f"connection {route.connection or 'of this computer'} now "
                                "reaches another engine or store than the one proven when the send was prepared")
    if route.account and held.fingerprint and not fingerprint:
        raise _unwitnessed(route)
    if route.account and held.fingerprint != (fingerprint or ""):
        raise ModelInputRefused("account_changed", f"profile {route.account} now answers for another account "
                                "than the one proven when the send was prepared")


def observe_route(gateway, operations: list, route: InputRoute, timeout_sec: float, control=None) -> tuple:
    """The two reads of the engine ``gateway`` reaches, whose ``operations`` were read: the route source's declared
    classes (None: none or malformed) and the exact model's catalog on the selected account, with the engine's
    identity. ``engine_undeclared`` before any read; a transport failure stays the gateway's own. ``control`` hears
    Stop before each read, and a read lasts one read bound at most, less when the call has less left."""
    started = time.monotonic()

    def budget() -> float:
        if control is not None:
            control()
        left = timeout_sec - (time.monotonic() - started)
        if left <= 0:
            raise ClaudexorUnavailable("daemon_not_answering", "Deadline elapsed before the inline input was proven")
        return min(left, _READ_TIMEOUT_SEC)  # a send waits for its engine in turns (``_ModelInvocation.open``)

    if not input_classes_declared(operations) or not operation_query_supported(
            operations, method="GET", path="/v2/model-sources/:id/models", name="includeAdmission", value="true"):
        raise ModelInputRefused("engine_undeclared", "this Claudexor engine does not declare inline model inputs")
    rows = gateway.list_model_sources(view="accounts", include_input_classes=True, timeout_sec=budget()).get("sources")
    rows = [row for row in rows if isinstance(row, dict) and row.get("id") == route.source] if isinstance(
        rows, list) else []
    classes = _declared_classes(rows[0].get("inputClasses")) if len(rows) == 1 else None
    catalog = gateway.list_source_models(route.source, route.account or None, requested_model=route.model,
                                         include_admission=True, timeout_sec=budget())
    return classes, catalog, (turn_engine_identity(gateway), str(getattr(gateway, "store_identity", "") or ""))


def _prove(route: InputRoute, modalities, observed: tuple) -> ModelInputBinding:
    classes, catalog, engine = observed
    if not classes or not all(any(_modality(mime) == modality for item in classes if _carries(item, modality)
                                  for mime in item.mime_types) for modality in modalities):
        raise ModelInputRefused("source_undeclared", f"source {route.source} declares no inline "
                                f"{', '.join(modalities)} input")
    fingerprint = _proven_account(catalog, route, [each for each in modalities if not _source_states(classes, each)])
    return ModelInputBinding(route, tuple(modalities), engine, classes, catalog["credentialProfileId"], fingerprint,
                             str(catalog.get("observedAt") or ""))


def qualify_model_input(gateway, operations: list, route: InputRoute, modalities=("audio",), *,
                        timeout_sec: float, control=None) -> ModelInputBinding:
    """Prove ``modalities`` for ``route`` on the engine ``gateway`` reaches, whose ``operations`` were read: the
    source's declared classes, then the exact model on the selected account (two reads). ``ModelInputRefused``
    for a missing proof; a transport failure stays the gateway's own."""
    return _prove(route, modalities, observe_route(gateway, operations, route, timeout_sec, control))


def choose_inline_reference(route: InputRoute, observed: tuple):
    """Check metadata for one prospective part; count it only after the host can actually carry its bytes."""
    proofs, counts = {}, {}

    def check(role: str, kind: str, mime: str, size: int, *, reserve: bool = False) -> tuple:
        if kind != _modality(mime) or not kind:
            return "source_undeclared", f"the source declares no inline {mime} input"
        if kind not in proofs:
            try:
                _prove(route, (kind,), observed)
                proofs[kind] = ("", "")
            except ModelInputRefused as refusal:
                proofs[kind] = (refusal.reason, refusal.detail)
        return proofs[kind] if proofs[kind][0] else _held(
            InlineInput(0, role, kind, mime, size), observed[0], counts, reserve=reserve)

    return check


def prove_inline_parts(route: InputRoute, parts: list, *, proofs: list | tuple = (),
                       held: ModelInputBinding | None = None, typed: bool = False, accounts: list | tuple = (),
                       observe: Callable[[InputRoute], tuple] | None = None) -> tuple:
    """A send preparation's proof for its inline originals ``parts`` (``(message role, canonical block)`` each, the
    whole request's, in the order a class's places go to them): ``(binding, reasons)``, the binding of the modalities
    that go (None: none goes) and per part "" when it goes, else why not. A part goes when its modality is proven for
    the exact model on the selected account and the first inline class its source declares for its MIME type takes
    its role, size and a place in the request's count. All rests on one observation of the engine (``observe_route``): the
    projection's, when each part was projected on that same one for this route (``proofs``), else one read now. A price
    estimate (``read`` off) reads nothing: parts without the projection's stay as they are. ``held``, the binding a
    repair's call was first proven by, must name whom that observation reached (``_same_recipient``), even with no part
    left; ``accounts`` names per part the account a pin's earlier answer read it on ("" none), which must be the
    observed one. Put the binding on the send's target (``INPUT_BINDING_KEY``), so a pin names the account it witnessed.
    ``typed`` returns each (code, detail) instead of detail alone. Another recipient, an older engine and a transport
    failure raise: nothing goes on them, and the caller keeps the rest of the send."""
    planned = proofs[0] if proofs else None
    if planned and planned[0] == route and all(proof is planned for proof in proofs):
        observed = planned[1]
    elif observe is not None:
        observed = observe(route)
    else:
        return None, [("", "") if typed else ""] * len(parts)
    if held is not None:
        _same_recipient(held, observed[2], observed[1].get("accountFingerprint"))
    found = []
    for role, block in parts:
        try:
            found.append(_inline_input(0, role, block) or ModelInputRefused("encoding_invalid", "no inline original"))
        except ModelInputRefused as refusal:
            found.append(refusal)
    check = choose_inline_reference(route, observed)
    reasons, kept = [], set()
    for at, item in enumerate(found):
        if isinstance(item, ModelInputRefused):
            reason, detail = item.reason, item.detail
        elif route.account and any(accounts[at:at + 1]) and accounts[at] != observed[1].get("accountFingerprint"):
            reason, detail = "account_changed", f"profile {route.account} now answers for another account than the one that read it"
        else:
            reason, detail = check(item.role, item.modality, item.mime, item.size, reserve=True)
            if not reason:
                kept.add(item.modality)
        reasons.append((reason, detail) if typed else detail)
    return (_prove(route, tuple(sorted(kept)), observed) if kept else None), reasons


def _carries(item: InputClass, modality: str) -> bool:
    return item.kind == _MODALITY_KIND.get(modality) and item.transport in ("base64_inline", _STREAM)


def _source_states(classes: tuple, modality: str) -> bool:
    """Whether the source carries ``modality`` through its own agent: its declaration is the whole proof."""
    found = [item.transport for item in classes or () if _carries(item, modality)
             and any(_modality(mime) == modality for mime in item.mime_types)]
    return bool(found) and set(found) == {_STREAM}


def _held(item: InlineInput, classes: tuple, counts: dict, *, reserve: bool = True) -> tuple:
    """``(reason, detail)`` naming why the first inline class of ``item``'s kind and MIME does not hold it (role,
    decoded bytes, blocks per request, history included); ``("", "")`` when it does, and only then it takes one of
    that class's places in ``counts``: a block that does not go spends none."""
    held = next((each for each in classes or () if _carries(each, item.modality) and item.mime in each.mime_types), None)
    if held is None:
        return "source_undeclared", f"the source declares no inline {item.mime} input"
    if item.role not in held.roles:
        return "role_unsupported", f"the source takes no {item.mime} in a {item.role} message"
    if item.size > held.max_bytes:
        return "limit_exceeded", f"{item.mime} block of {item.size} bytes exceeds the source's {held.max_bytes} bytes"
    if counts.get(held, 0) >= held.max_count:
        return "limit_exceeded", f"the source takes at most {held.max_count} {item.mime} blocks in one request"
    if reserve:
        counts[held] = counts.get(held, 0) + 1
    return "", ""


def _fit(inputs: tuple, classes: tuple) -> None:
    """Each inline original within the first inline class of its kind and MIME (``_held``), else refused."""
    counts: dict = {}
    for item in inputs:
        reason, detail = _held(item, classes, counts)
        if reason:
            raise ModelInputRefused(reason, detail)


def require_model_inputs(invocation, operations: list, remaining: float) -> dict:
    """Before upload, on the engine ``invocation`` reached (``_ModelInvocation.open``): each inline original of its
    sealed request fits a class its source declares, the exact model proves the modalities on the selected account,
    and the request asks the engine for exactly that, a pin naming the account its selection witnessed. A binding the
    projection put on the target (``INPUT_BINDING_KEY``) must name this route, modalities, engine and store, for Auto
    too: a supplied binding for anything else refuses before any read. A request without an inline original reads
    nothing and returns ``{}`` (text and images send as before); else the evidence its request manifest keeps. A
    server engine's media consent is read right before the upload (``admit_inline_originals``). A mismatch is refused
    (``ModelInputRefused``), never rewritten; an engine that has not answered yet is the caller's to wait for."""
    payload, target = invocation.payload, invocation.target
    inputs, asked = inline_inputs(payload.get("messages") or ()), payload.get("inputRequirements")
    if not inputs:
        if asked is None:
            return {}
        raise ModelInputRefused("request_mismatch", "the request asks for inputs it does not carry")
    route, modalities = request_route(payload, target), tuple(sorted({item.modality for item in inputs}))
    binding = target.get(INPUT_BINDING_KEY)  # absent: no projection witnessed this send (Auto may still go)
    if INPUT_BINDING_KEY in target and not (isinstance(binding, ModelInputBinding) and binding.route == route
                                            and tuple(sorted(binding.modalities)) == modalities):
        raise ModelInputRefused("request_mismatch", "the binding its projection supplied is for another route")
    if route.account and binding is None:
        raise ModelInputRefused("account_unwitnessed", f"profile {route.account} was not proven for this input "
                                "when the send was prepared")
    fresh = qualify_model_input(invocation.gateway, operations, route, modalities, timeout_sec=remaining,
                                control=invocation.check_control)
    _fit(inputs, fresh.classes)
    invocation.input_binding = fresh  # what this upload proved: its accepted reply names the recipient on it
    if binding is not None:
        _same_recipient(binding, fresh.engine, fresh.fingerprint)
    if asked != (fresh.requirements() or None):
        raise ModelInputRefused("request_mismatch", "the sealed request does not ask the engine for this proof")
    return {"model_input_evidence": {"modalities": list(modalities), **fresh.requirements(), "blocks": len(inputs),
                                     "profile": fresh.profile, "observedAt": fresh.observed_at}}


def admit_inline_originals(invocation) -> None:
    """Right before the upload's first byte (``_ModelInvocation.prepare``), its engine attested and bound: a request
    carrying a proven inline original or its derived pictures to a server engine needs that engine's media consent
    for the recipient this gateway reached, read now (``remote_recipients.admit_send``), so one withdrawn while the
    engine was being read sends nothing (``ClaudexorUnavailable``, ``remote_media_unconfirmed``)."""
    if invocation.target.get("connection") and (invocation.input_evidence or invocation.target.get(PROTECTED_PICTURES_KEY)):
        from ouroboros.density_identity import remote_engine_scope
        from ouroboros.model_wait import current_model_wait
        from ouroboros.remote_recipients import MEDIA_REFUSAL, admit_send

        if (held := invocation.target.get("_density_engine")) and held != remote_engine_scope(
                getattr(invocation.gateway, "engine_ref", None)):
            raise ClaudexorUnavailable(MEDIA_REFUSAL, "The engine reached now differs from the original's recipient; nothing was sent.")
        admit_send(invocation.gateway, invocation.target, invocation.role, waiter=current_model_wait(), media=True)


def accepted_recipient(invocation, result: dict) -> dict:
    """``{RECIPIENT_TARGET_KEY: {"model", "key"}}`` (the recipient its preparation keyed, ``vision_media.bind_for_target``)
    for the usable reply ``result`` of any send, with or without an original, when the reply names who answered: the
    source and model its request asked (``density_identity.reply_model_confirmed``) and a profile (a pin: its own), from
    the engine the target names (a server engine: its proven identity). A send whose upload proved originals
    (``require_model_inputs``) answers from the engine, store and route that proved them. ``{}`` when a fact is missing
    or differs. Host-only, never on a wire: a Main round's ``llm_observability`` moves it into that call's own metadata,
    ``vision_query`` into its receipt; what each original needs stays its binding's."""
    from ouroboros.density_identity import reply_model_confirmed

    held, binding = invocation.target.get(RECIPIENT_TARGET_KEY), getattr(invocation, "input_binding", None)
    if not (isinstance(held, dict) and held.get("key")):
        return {}
    route = result.get("route") if isinstance(result.get("route"), dict) else {}
    asked, named = request_route(invocation.payload, invocation.target), (
        route.get("source"), route.get("model"), route.get("credentialProfileId"))
    engine = (turn_engine_identity(invocation.gateway), str(getattr(invocation.gateway, "store_identity", "") or ""))
    if not (held.get("account") == asked.account and all(isinstance(fact, str) and fact for fact in named)
            and reply_model_confirmed(result, *asked[1:3]) and asked.account in ("", named[2])
            and bool(asked.connection) == bool(engine[0])
            and (binding is None or (binding.route == asked and binding.engine == engine and invocation.input_evidence))):
        return {}
    return {RECIPIENT_TARGET_KEY: {"model": str(held.get("model") or ""), "key": str(held["key"])}}


def forced_plan_account_matches(plan: Any, owner: Any, ctx: Any) -> bool:
    """Whether ``plan``'s bound subscription account matches the forced call's effective account."""
    if bool(getattr(ctx, "active_use_local", False)) or not hasattr(plan, "account_pin"): return True
    from ouroboros.provider_models import provider_for_model
    model = str(getattr(ctx, "active_model", "") or "")
    if str(getattr(plan, "provider", "") or "") != "claudexor" and provider_for_model(model, use_local=False) != "claudexor": return True
    if getattr(plan, "account_pin_unverified", False) or getattr(plan, "account_pin_provisional", False): return False
    from ouroboros.model_slots import kept_route_binding; from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope; from ouroboros.task_pacing import forced_fit_binding
    overrides = (waiter.overrides if (waiter := getattr(owner, "model_wait_context", None) or current_model_wait()) is not None else None)
    with live_route_scope():
        try: role, account = forced_fit_binding(owner, ctx, plan)
        except ModelWaitInterrupted as err:
            if err.control_reason == ROUTE_MOVED_WAKE: return False
            raise
        binding = kept_route_binding(model, False, role, overrides={**(overrides or {}), role: {"model_account_override": str(account)}} if account is not None else overrides)
    return str(getattr(plan, "account_pin", "") or "") == (binding[2] if binding else "")


def _try_rebind_forced(rebind_route_fn: Any, ctx: Any, wake: str) -> bool:
    from ouroboros.model_wait import ModelWaitInterrupted
    try: rebind_route_fn(ctx); return True
    except ModelWaitInterrupted as err:
        if err.control_reason == wake: return False
        raise


def rebind_forced_on_wake(ctx: Any, tools_ctx: Any, error: Any, *, rebind_route_fn: Any) -> bool:
    import contextlib
    from ouroboros import owner_model, route_choice
    from ouroboros.compatible_profiles import (
        _reconcile_lock, carried_ignored_slot, carry_followed_move_exclusion, followed_billing_role,
        merge_exclusions, route_choice_excluded, slot_is_excluded,
    )
    from ouroboros.loop_routes import working_messages_on_model_switch
    from ouroboros.model_slots import acting_model_role, kept_route_binding
    prev_model, prev_local = str(getattr(ctx, "active_model", "") or ""), bool(getattr(ctx, "active_use_local", False))
    plan_before = getattr(tools_ctx, "context_fit_plan", None) if tools_ctx is not None else None
    prev_pin = str(getattr(plan_before, "account_pin", "") or "") if plan_before is not None else ""
    prev_unverified = bool(getattr(plan_before, "account_pin_unverified", False) or getattr(plan_before, "account_pin_provisional", False)) if plan_before is not None else False
    prev_role = acting_model_role(tools_ctx, model_role=getattr(ctx, "model_role", ""))
    followed = route_choice.follows(getattr(tools_ctx, "route_choice", None)) if tools_ctx is not None else ""
    target, new_role, saved_ignored = None, None, ()
    owner_choice = False
    with (_reconcile_lock(tools_ctx) if tools_ctx is not None else contextlib.nullcontext()), route_choice.live_route_scope():
        if tools_ctx is not None and error.control_reason != "owner_model":
            saved_ignored = merge_exclusions(carried_ignored_slot(tools_ctx, prev_role), carried_ignored_slot(tools_ctx, followed, reconcile=False))
        if (helper := getattr(error, "helper_rebind", None)) and (str(helper[0] or ""), bool(helper[1])) != (prev_model, prev_local):
            cand = (str(helper[0] or ""), bool(helper[1]))
            if tools_ctx is None or carry_followed_move_exclusion(tools_ctx, prev_role or followed, cand, extra_ignored=saved_ignored, reconcile=False): target = cand
        elif error.control_reason == "owner_model" and tools_ctx is not None:
            owner_choice = owner_model.restore_current(tools_ctx)
            if getattr(tools_ctx, "active_model_override", None):
                target = (str(tools_ctx.active_model_override), bool(getattr(tools_ctx, "active_use_local_override", False)))
                tools_ctx.active_model_override = tools_ctx.active_use_local_override = None
                if getattr(tools_ctx, "active_role_override", None): new_role, tools_ctx.active_role_override = tools_ctx.active_role_override, None
        elif tools_ctx is not None:
            current = route_choice.round_route(tools_ctx, getattr(ctx, "llm", None), (prev_model, prev_local), reconcile=False)
            if current is None and followed and not route_choice_excluded(tools_ctx, followed, reconcile=False):
                live_target = route_choice.following_route(followed, getattr(ctx, "llm", None))
                if (str(live_target[0] or ""), bool(live_target[1])) != (prev_model, prev_local) and carry_followed_move_exclusion(tools_ctx, followed, (str(live_target[0] or ""), bool(live_target[1])), extra_ignored=saved_ignored, reconcile=False):
                    tools_ctx._route_binding = current = live_target
            if current is not None and (str(current[0] or ""), bool(current[1])) != (prev_model, prev_local):
                target, new_role = (str(current[0] or ""), bool(current[1])), followed_billing_role(tools_ctx, followed)
    if target is not None:
        ctx.active_model, ctx.active_use_local = target
        if tools_ctx is not None: tools_ctx.active_model, tools_ctx.active_use_local, tools_ctx._forced_physical_context = *target, None
        if new_role and new_role != prev_role:
            ctx.model_role = new_role
            if tools_ctx is not None and getattr(tools_ctx, "_restored_context_model_role", ""): tools_ctx._restored_context_model_role = new_role
        if target[0] != prev_model:
            ctx.messages[:] = working_messages_on_model_switch(ctx.messages, prev_model, target[0], source_target=(getattr(ctx, "drive_root", None), getattr(ctx, "task_id", "")))
        if not _try_rebind_forced(rebind_route_fn, ctx, route_choice.ROUTE_MOVED_WAKE):
            return False
        if owner_choice:
            owner_model.primary_bound(tools_ctx, *target, ctx.accumulated_usage)
        return True
    if tools_ctx is not None and plan_before is not None:
        tools_ctx._forced_physical_context = None
        if not _try_rebind_forced(rebind_route_fn, ctx, route_choice.ROUTE_MOVED_WAKE): return False
        plan_after = getattr(tools_ctx, "context_fit_plan", None)
        after_pin = str(getattr(plan_after, "account_pin", "") or "") if plan_after is not None else ""
        after_unverified = bool(getattr(plan_after, "account_pin_unverified", False) or getattr(plan_after, "account_pin_provisional", False)) if plan_after is not None else False
        if after_unverified: return False
        if after_pin != prev_pin or prev_unverified:
            if isinstance(ap := getattr(tools_ctx, "_adopted_fallback_pin", None), tuple) and len(ap) == 3 and str(ap[2]) != after_pin: tools_ctx._adopted_fallback_pin = None
            return True
    cause = getattr(error, "previous_error", None) or getattr(error, "cause", None)
    refused_route = getattr(error, "model_role_route", None) or getattr(cause, "model_role_route", None) or {}
    if (cause is not None or refused_route) and tools_ctx is not None:
        role_now = prev_role or followed or "main"; lookup_now = followed or role_now
        refused_pin = str(refused_route.get("credential_profile_id") or "")
        with route_choice.live_route_scope():
            live_now = kept_route_binding(prev_model, prev_local, lookup_now)
            excluded_now = bool(saved_ignored and live_now and (slot_is_excluded(lookup_now, live_now, saved_ignored) or slot_is_excluded(role_now, live_now, saved_ignored)))
        if live_now and live_now[2] != refused_pin and not excluded_now:
            tools_ctx._forced_physical_context = None; return True
    return False


def check_active_forced_retry_after(role: str, model: str, use_local: bool, pin: Any, *, account: Any = None) -> None:
    from ouroboros.compatible_profiles import _forced_acting_role, active_forced_context, settings_pin
    if (forced_ctx := active_forced_context()) is None or (role and (forced_role := _forced_acting_role(forced_ctx)) and role != forced_role): return
    pin_str, carry_src = str(pin or ""), (account if getattr(account, "ignored_slot", ()) else pin)
    check_pin = (settings_pin(pin_str, (str(model or ""), bool(use_local), pin_str), restore_none=bool(getattr(carry_src, "restore_none", False)), ignored_slot=getattr(carry_src, "ignored_slot", ())) if getattr(carry_src, "ignored_slot", ()) else pin_str)
    forced_acting_account(forced_ctx, model, bool(use_local), role, check_pin)


def reconcile_ultrafast_processing(target: dict, parameters: dict, account: dict, work: Any) -> Any:
    """Check the request's pin or Auto before pricing it. A preferred Auto profile is still Auto."""
    processing = parameters.get("_processing_submission", target.get("processing_preference"))
    if processing != "ultrafast":
        return processing
    from ouroboros.compatible_profiles import same_route_binding
    from ouroboros.model_slots import ProfileUltrafast, task_processing_preference
    role = str(parameters.get("model_role") or "")
    metadata = {} if role.startswith("reviewer:") or role == "safety" else getattr(work, "task_metadata", None)
    chosen = ProfileUltrafast.destination(processing, metadata)
    actual = (target.get("usage_model"), False, account.get("profileId") if account.get("mode") == "pin" else "")
    if not chosen or same_route_binding(chosen, actual):
        return "ultrafast"
    alternative = "" if role.startswith("reviewer:") else task_processing_preference({"metadata": metadata}, model_role=role, route=actual)
    target["processing_preference"] = "" if alternative == "ultrafast" else alternative
    return target["processing_preference"]


def forced_acting_account(ctx: Any, model: str, use_local: bool, role: str, account: str | None) -> str | None:
    from ouroboros.compatible_profiles import _fitted_plan_pin, carry_held_exclusion, live_slot_unusable, settings_pin, standing_carried_pin
    from ouroboros.model_wait import ModelWaitInterrupted, current_model_wait; from ouroboros.route_choice import ROUTE_MOVED_WAKE, live_route_scope
    owner_ctx, usage, round_idx = getattr(getattr(ctx, "tools", None), "_ctx", None), getattr(ctx, "accumulated_usage", None), getattr(ctx, "round_idx", None)
    if getattr(owner_ctx, "_late_report_ref", ""): return account
    waiter, route = (getattr(owner_ctx, "model_wait_context", None) or current_model_wait()), (str(model or ""), bool(use_local))
    overrides = waiter.overrides if waiter is not None else None
    if owner_ctx is not None and role not in (overrides or {}) and account is not None and getattr(account, "settings_binding", None) is not None:
        if (fit0 := _fitted_plan_pin(owner_ctx, role, route)) is not None and str(account) != fit0:
            owner_ctx._account_fit_drifted = True; raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
    if not isinstance(usage, dict) or round_idx is None: return account
    from ouroboros.failure_classification import RecoveryRoutes, _continuation_binding, retry_after_remaining; from ouroboros.transport_custody import round_call_tail
    if not any(map(retry_after_remaining, round_call_tail(usage, round_idx))): return account
    from ouroboros.model_slots import kept_route_binding
    recovery = RecoveryRoutes(usage, round_idx)
    with live_route_scope():
        if account is None and role not in (overrides or {}) and (carried := standing_carried_pin(owner_ctx, role, route)) is not None: account = carried
        binding = kept_route_binding(*route, role, overrides={**(overrides or {}), role: {"model_account_override": account}} if account is not None else overrides)
        if account is None and role not in (overrides or {}) and binding and live_slot_unusable(owner_ctx, role, binding, reconcile=False): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if binding and recovery.holds(binding)[0]: carry_held_exclusion(owner_ctx, role, binding, account); raise ModelWaitInterrupted("forced_retry_after_held", role=role)
        if not binding and account is None and _continuation_binding(*route, "") is not None and recovery.has_route_hold(route): raise ModelWaitInterrupted("forced_retry_after_held", role=role)
        if role not in (overrides or {}) and binding and (account is None or getattr(account, "settings_binding", None) is not None):
            if (fit_f := _fitted_plan_pin(owner_ctx, role, route)) is not None and str(binding[2]) != fit_f:
                if owner_ctx is not None: owner_ctx._account_fit_drifted = True
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
        if account is None and binding and _continuation_binding(*route, binding[2]) is not None: return settings_pin(binding[2], (*route, binding[2]))
    return account


def round_rebind_account_kwargs(ctx: Any, plan: Any, model: str, use_local: bool, previous: tuple,
                                role: Any, switched: Any, pin: Any, waiter: Any) -> dict | None:
    if ctx is not None: ctx._account_fit_drifted = False
    route = (str(model or ""), bool(use_local))
    if role or switched:
        if pin is None and ctx is not None and isinstance(hd := (getattr(ctx, "_handover_dest", None) or {}).get(r_hd := (role or switched)), tuple) and len(hd) == 3 and hd[2] is not None:
            from ouroboros.compatible_profiles import _pin_retry_after_held, _same_route_dest, carried_ignored_slot, pin_is_excluded
            if _same_route_dest(hd[1], route) and not pin_is_excluded(r_hd, route, hd[2], carried_ignored_slot(ctx, r_hd, reconcile=False)) and not _pin_retry_after_held(ctx, route, hd[2]): pin = hd[2]
        return {"model_role": role, "model_route": {}, "credential_profile_id": pin} if role else {"model_role": switched, "credential_profile_id": pin}
    if (model, use_local) != previous or ctx is None or plan is None or use_local: return None
    from ouroboros.compatible_profiles import (_effective_followed_role, _has_unsettled_wait, _plan_pin_bound, _plan_pin_matches, _same_route_dest, adopted_fallback_pin,
                                               is_adopted_fallback, live_slot_unusable, standing_carried_pin)
    from ouroboros.provider_models import provider_for_model
    if (not hasattr(plan, "account_pin") or plan.account_pin is None or not _plan_pin_bound(plan)
            or (getattr(plan, "model", "") and not _same_route_dest((plan.model, False), route))
            or (str(getattr(plan, "provider", "") or "") != "claudexor" and (getattr(plan, "provider", "") or provider_for_model(route[0], use_local=False) != "claudexor"))):
        return None
    from ouroboros.llm_route_options import slot_foreign_account; from ouroboros.model_slots import acting_model_role, kept_route_binding; from ouroboros.route_choice import live_route_scope
    plan_prov = bool(getattr(plan, "account_pin_provisional", False) or getattr(plan, "account_pin_unverified", False))
    act_role = str(getattr(plan, "model_role", "") or "") or acting_model_role(ctx) or "main"
    ov = (getattr(waiter, "overrides", None) or {}).get(act_role) or {}
    if ov and _same_route_dest((ov.get("model"), bool(ov.get("use_local"))), route) and "model_account_override" in ov:
        ov_pin = ov.get("model_account_override")
        if ov_pin is not None and (not _plan_pin_matches(plan, str(ov_pin)) or plan_prov):
            ctx._adopted_fallback_pin = None; return {"model_role": act_role, "model_route": {}, "credential_profile_id": ov_pin}
        return None
    with live_route_scope():
        if (carried := standing_carried_pin(ctx, act_role, route)) is not None:
            if not _plan_pin_matches(plan, str(carried)) or (plan_prov and not getattr(carried, "unsettled_provisional", False)):
                if isinstance(ap := getattr(ctx, "_adopted_fallback_pin", None), tuple) and len(ap) == 3 and ap[0] == act_role and str(ap[2]) != str(carried): ctx._adopted_fallback_pin = None
                return {"model_role": act_role, "model_route": {}, "credential_profile_id": carried}
            return None
        if is_adopted_fallback(ctx, act_role, route[0], False):
            if slot_foreign_account(act_role, route[0], False, any_dest=True):
                if (a_pin := adopted_fallback_pin(ctx, act_role, route)) is not None and (not _plan_pin_matches(plan, a_pin) or (plan_prov and not _has_unsettled_wait(ctx, act_role))):
                    return {"model_role": act_role, "model_route": {}, "credential_profile_id": a_pin}
                return None
            if (live := kept_route_binding(route[0], False, act_role)) and not live_slot_unusable(ctx, act_role, live, reconcile=False) and (not _plan_pin_matches(plan, str(live[2])) or (plan_prov and not _has_unsettled_wait(ctx, act_role))):
                ctx._adopted_fallback_pin = None; return {"model_role": act_role, "model_route": {}, "credential_profile_id": live[2]}
        else:
            from ouroboros.compatible_profiles import task_binding_or_fallback
            lookup = _effective_followed_role(ctx, act_role, act_role, acting=True)
            bound_acct, ok = task_binding_or_fallback(
                {"model_role": act_role, "task_metadata": getattr(ctx, "task_metadata", {}) or {}},
                context_fit_plan=None, overrides=getattr(waiter, "overrides", None), send_route=route, fallback=None)
            if not ok:
                return None
            if bound_acct is not None:
                if not _plan_pin_matches(plan, str(bound_acct)) or (plan_prov and not _has_unsettled_wait(ctx, act_role)):
                    return {"model_role": act_role, "model_route": {}, "credential_profile_id": str(bound_acct)}
            elif (live := kept_route_binding(route[0], False, lookup)) and not live_slot_unusable(ctx, act_role, live, reconcile=False) and (not _plan_pin_matches(plan, str(live[2])) or (plan_prov and not _has_unsettled_wait(ctx, act_role))):
                return {"model_role": act_role, "model_route": {}, "credential_profile_id": live[2]}
    return None


def forced_acting_account_fn(ctx: Any):
    import functools
    return functools.partial(forced_acting_account, ctx)


from ouroboros.llm_helper_window import (  # noqa: E402
    isolate_preview_exclusions as isolate_preview_exclusions,
    mark_consumed_unsettled_waits as mark_consumed_unsettled_waits,
    restore_carried_excluded_pins as restore_carried_excluded_pins,
    restore_route_exclusions as restore_route_exclusions,
    restore_waiter_exclusions as restore_waiter_exclusions,
    serialize_carried_excluded_pins as serialize_carried_excluded_pins,
    serialize_waiter_exclusions as serialize_waiter_exclusions,
)


def adopted_verified_pin_ok(ctx: Any, role: str, watched_role: str, model: str, use_local: bool, current_pin: str, ignored: tuple = ()) -> bool:
    from ouroboros.compatible_profiles import _fitted_plan_pin, _pin_retry_after_held, carried_ignored_slot, is_adopted_fallback, merge_exclusions, pin_is_excluded, same_route_binding
    from ouroboros.llm_route_options import slot_foreign_account; from ouroboros.model_slots import kept_route_binding
    route = (str(model or ""), bool(use_local))
    if ctx is None or not watched_role.startswith("fallback:") or not is_adopted_fallback(ctx, role, *route) or _fitted_plan_pin(ctx, role, route) != str(current_pin or ""): return False
    if not slot_foreign_account(watched_role, *route, any_dest=True) and not same_route_binding(kept_route_binding(*route, watched_role), (*route, str(current_pin or ""))): return False
    return not pin_is_excluded(role, route, current_pin, merge_exclusions(ignored, carried_ignored_slot(ctx, role, acting=True, reconcile=False))) and not _pin_retry_after_held(ctx, route, current_pin)


def resolve_adopted_foreign_pin(waiter: Any, ctx: Any, role: str, model: str, use_local: bool, ignored: tuple = (), *, plan_pin: str | None = None) -> str | None:
    from ouroboros.compatible_profiles import _fitted_plan_pin, _has_unsettled_wait, _pin_retry_after_held, _reconcile_lock, adopted_fallback_pin, carried_excluded_pin, carried_ignored_slot, merge_exclusions, pin_is_excluded, unsettled_provisional_pin
    from ouroboros.llm_attempt import ConnectionUnavailable; from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.provider_models import provider_for_model; from ouroboros.route_choice import ROUTE_MOVED_WAKE
    route, lock_target = (str(model or ""), bool(use_local)), (waiter if waiter is not None else ctx)
    with (_reconcile_lock(lock_target) if lock_target is not None else contextlib.nullcontext()):
        all_ig, fit_a = merge_exclusions(ignored, carried_ignored_slot(ctx, role, reconcile=False)), (plan_pin if plan_pin is not None else _fitted_plan_pin(ctx, role, route))
        if role in (getattr(ctx, "_unsettled_busy_entries", None) or {}):
            prov = unsettled_provisional_pin(ctx, role, route, reconcile=False)
            if prov is None or pin_is_excluded(role, route, prov, all_ig) or _pin_retry_after_held(ctx, route, str(prov)): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if fit_a is not None and str(prov) != fit_a:
                if ctx is not None: ctx._account_fit_drifted = True
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            return str(prov)
        carried, a_pin = carried_excluded_pin(ctx, role, route, reconcile=False), adopted_fallback_pin(ctx, role, route)
        cand = (str(carried) if (carried is not None and not pin_is_excluded(role, route, carried, all_ig)) else a_pin if (a_pin is not None and not pin_is_excluded(role, route, a_pin, all_ig)) else None)
        if cand is not None:
            if fit_a is not None and cand != fit_a:
                if ctx is not None: ctx._account_fit_drifted = True
                raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            if _pin_retry_after_held(ctx, route, cand): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            return cand
        if provider_for_model(route[0], use_local=route[1]) == "claudexor":
            if _has_unsettled_wait(ctx, role): raise ModelWaitInterrupted(ROUTE_MOVED_WAKE, role=role)
            raise ConnectionUnavailable(route[0][:120], "account_pinned_on_another_engine")
    return None
def pending_settlement_or_recovery(waiter: Any, ctx: Any, role: str, lookup: str, route: tuple[str, bool], active_ignored: tuple, llm: Any = None, *, overridden: bool = False) -> bool:
    from ouroboros.compatible_profiles import _has_unsettled_wait, _reconcile_lock, carried_ignored_slot, merge_exclusions, pin_is_excluded, standing_carried_pin
    from ouroboros.llm_route_options import followed_route_moved
    lock_target = waiter if waiter is not None else ctx
    with (_reconcile_lock(lock_target) if lock_target is not None else contextlib.nullcontext()):
        ig_now = merge_exclusions(active_ignored, () if overridden else carried_ignored_slot(ctx, role, reconcile=False))
        rec = None if overridden else standing_carried_pin(ctx, role, route, reconcile=False)
        busy_m = getattr(ctx, "_unsettled_busy_entries", None) or {}
        has_rec = rec is not None and not pin_is_excluded(role, route, rec, ig_now)
        pending = (role in busy_m or lookup in busy_m or _has_unsettled_wait(ctx, role) or (lookup != role and _has_unsettled_wait(ctx, lookup)) or has_rec)
    return pending or followed_route_moved(ctx, llm, ignored_slot=ig_now, reconcile=False)

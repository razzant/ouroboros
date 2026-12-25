"""Physical-attempt candidates and send-time prompt-cache policy.

One provider send is a *candidate*: the exact payload object that goes on the
wire. This module owns the facts every lane must state about that object —
the send copy, its canonical digest, the accounting request built from it, the
durable candidate manifest written before dispatch — plus the finalizer that
decides what cache markers the assembled payload actually ships with, since the
finalizer is the only point that sees tools, system and messages together.
Structured provider-overflow predicates live here too: they read the same
candidate-attached facts rather than provider prose.
"""


from __future__ import annotations

import copy
import hashlib
import inspect
import json
import math
import re
import threading
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.anthropic_native_custody import is_replayed_native_content
from ouroboros._usage_response import (
    _plain, processing_refusal_reason, provider_answer, provider_failure_payload, refusal_conflicts, typed_values,
)
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, ROW_ONLY_HOST_KEYS, size_refusal
from ouroboros.hopscotch import is_hopscotch_target, zai_dialect
from ouroboros.llm_helper_window import _helper_attempt_context, helper_context_for, priced_for, recipient_scope
from ouroboros.loopback_http import is_loopback_base_url
from ouroboros.opencode_go import is_go_chat_route
from ouroboros.transport_custody import (  # noqa: F401 -- shared with the catalog and native send builders
    apply_processing_preference, attempt_pricing_fields, processing_transport_modes, provider_reported_cost_only,
    submitted_processing_mode,
)
from ouroboros.request_wire_contract import physical_candidate_bytes as _canonical_candidate_bytes
from ouroboros.request_wire_google import google_chat_endpoint
from ouroboros.request_wire_recovery import prepare_wire_payload_for_send
from ouroboros.transport_custody import (  # noqa: F401 -- consumers import these two scopes through this module
    ProcessingNotStarted, ProviderNotDispatched, YieldedToOwnerTurn, attempt_end_known, is_processing_refusal,
    physical_attempt_tracker, single_physical_send, single_physical_send_active, track_physical_attempts)
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY
from ouroboros.transcript_prefix import sent_tools
from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY, REVIEW_CONTEXT_INDEX_KEY
from ouroboros.usage_accounting import (
    AttemptRequest,
    PhysicalAttemptCapture,
    PhysicalAttemptPreconditionFailed,
    PhysicalAttemptPreparationFailed,
    UsageAccountingError,
    adopt_physical_attempt_capture,
    current_physical_attempt_context,
    current_physical_attempt_predicate,
    current_usage_scope,
    execute_physical_attempt,
    execute_physical_attempt_async,
    last_physical_attempt_capture,
)


# Provider-valid Anthropic ephemeral-cache tiers.
_VALID_CACHE_TTLS = frozenset({"5m", "1h"})


# Only explicit wire tiers have a knowable horizon; bare "default" does not.
_CACHE_TTL_SECONDS = {"5m": 300, "1h": 3600}


PROVIDER_POLICY_REFUSAL = "provider_policy_refusal"


class PhysicalDispatchInterrupted(PhysicalAttemptPreconditionFailed):
    """The existing caller control/deadline refused or interrupted a physical send."""

    code = "model_operation_interrupted"

    def __init__(self, reason: str):
        super().__init__(f"Physical dispatch interrupted: {reason}")
        self.control_reason = reason


class _PhysicalSendNotStarted(PhysicalDispatchInterrupted, ProviderNotDispatched):
    """Positive no-dispatch evidence for this send alone, not the recovery ladder."""


def physical_attempt_headroom() -> Optional[int]:
    """Sends still claimable in this actor context; None when unbounded.

    An advisory read beside the window above: the claim itself is what enforces
    the bound, this only lets a caller decline to spend a send it knows belongs
    to its own later repair.
    """
    from ouroboros.usage_accounting import _PHYSICAL_LIMIT

    state = _PHYSICAL_LIMIT.get()
    return None if state is None else max(0, state.maximum - state.used)


def grant_host_repair_send() -> None:
    """One more claimable send in this actor's bound, once per bound: repairing the form the host itself chose (a local
    server's ``none`` with its template switch, ``request_wire_recovery``; a strict template's turn order,
    ``local_role_order``) is the host's send, never one of the caller's, so a one-send rail (verdict extraction, a
    conversion's name) still reaches the server's supported form. The grant is the bound's own, kept on its shared
    state under its lock: the coroutines that share one bound widen it once between them, not once each."""
    from ouroboros.usage_accounting import _PHYSICAL_LIMIT

    state = _PHYSICAL_LIMIT.get()
    if state is None:
        return
    with state.lock:
        if not getattr(state, "host_repair_granted", False):
            state.host_repair_granted, state.maximum = True, state.maximum + 1


def require_physical_dispatch_window() -> Optional[float]:
    """The model family's launch handoff: the reservation row already exists.

    Before executor handoff, Pause refuses this attempt as NOT STARTED. After
    confirmed handoff only this exact attempt may proceed through later SDK
    checks. Stop and execution deadlines remain effective; packet timing is opaque.
    """
    from ouroboros.model_wait import current_model_wait, dispatch_control_reason, dispatch_deadline_remaining_sec
    from ouroboros.owner_pause import model_handed_off

    reason = dispatch_control_reason(current_model_wait(), handed_off=model_handed_off())
    if reason:
        raise _PhysicalSendNotStarted(reason)
    remaining = dispatch_deadline_remaining_sec()
    if remaining is not None and remaining <= 0:
        raise _PhysicalSendNotStarted("deadline")
    return remaining


def refused_by_own_window(error: BaseException, *, own_window_spent: bool) -> bool:
    """Whether a caller's own spent window explains this unsent refusal, so the caller reports its own result.

    Asked at the caller's seam, after its bound's scope closed: nothing of the call was dispatched, its window
    (its deadline less its reserve) is spent, and nothing beyond the windows callers imposed refuses a send:
    no Stop, Pause, finalize request, task deadline or ceiling. A tool window is clamped to that same deadline.
    Anything else, a dispatched or unknown attempt above all, keeps its own rail."""
    from ouroboros.model_wait import ModelWaitInterrupted, owner_control_reason
    from ouroboros.transport_custody import outcome_unknown_on_chain

    capture = getattr(error, "physical_attempt_capture", None)
    if (not own_window_spent or not isinstance(error, (PhysicalDispatchInterrupted, ModelWaitInterrupted))
            or getattr(error, "control_reason", "") not in {"deadline", "execution_deadline"}
            or outcome_unknown_on_chain(error) or getattr(capture, "state", "released") != "released"):
        return False
    try:
        return owner_control_reason() is None
    except Exception:  # an unreadable control is no evidence that none is set
        return False


def preserve_prior_dispatch(error: BaseException, prior: Any) -> None:
    """Raise with paid custody instead of a ladder-wide no-dispatch assertion."""
    if (isinstance(error, PhysicalDispatchInterrupted)
            and getattr(prior, "state", None) in {"dispatched", "unresolved"}):
        failure = PhysicalDispatchInterrupted(error.control_reason)
        failure.deadline_attempt_capture = getattr(error, "physical_attempt_capture", None)
        failure.physical_attempt_capture = prior
        adopt_physical_attempt_capture(prior)
        raise failure from error


def strongest_dispatch_capture(prior: Any, current: Any) -> Any:
    """A later closed attempt cannot erase an earlier unresolved recovery send."""
    return prior if getattr(prior, "state", None) in {"dispatched", "unresolved"} else current or prior


class ProviderPolicyRefusal(RuntimeError):
    """Typed refusal: a policy layer would not let this call reach a provider.

    Not a provider failure — nothing upstream answered — so no rung of the
    recovery ladder can repair it: dropping a parameter, rerouting the endpoint
    or stripping replayed reasoning all re-attempt a call that was refused, and
    the caller ends up seeing whatever the re-attempt produced instead of the
    refusal. It carries the machine-readable ``code`` so the ladder can classify
    it structurally, exactly as the subscription-window refusal is classified in
    ``loop_llm_call.classify_llm_exception`` — never by matching prose.

    A transport that cannot import this class states the same fact by setting
    ``code`` to :data:`PROVIDER_POLICY_REFUSAL` on its own exception type; a
    family of refusals (connection not permitted, egress denied, tenant blocked)
    either subclasses this or carries the same code.
    """

    code = PROVIDER_POLICY_REFUSAL


class ConnectionUnavailable(ProviderPolicyRefusal):
    """The route names an API connection that cannot serve it: ``missing`` (no such row,
    or one without its endpoint; one without its key: ``credential_refusal.CredentialMissing``),
    ``disabled``, ``kind_mismatch`` (the name belongs to another kind), ``invalid`` (a malformed
    spelling), ``invalid_api_surface`` (an OpenAI API choice outside its closed set) or
    ``not_a_<profile>_endpoint`` (a profiled key saved at another address, ``compatible_profiles``). Raised
    while the target is resolved, so nothing is dispatched ($0); never re-sent on another
    connection's key (``provider_connections.connection_values``)."""

    def __init__(self, connection: str, reason: str) -> None:
        self.code = "connection_unavailable"
        self.connection, self.reason = connection, reason
        super().__init__(f"connection_unavailable: {connection or 'this route'} is {reason.replace('_', ' ')}; "
                         "it is not sent on another connection's key")


def recipient_refused(exc: BaseException, *roles: str) -> bool:
    """A typed recipient refusal of this pinned send, on the error or its explicit transport cause."""
    from ouroboros.remote_recipients import SEND_REFUSAL
    from ouroboros.transport_custody import transport_exception_cause

    seen: set[int] = set()
    while isinstance(exc, BaseException) and id(exc) not in seen:
        seen.add(id(exc))
        if not roles or getattr(exc, "model_role", roles[0]) in roles:
            if ((isinstance(exc, ConnectionUnavailable) and exc.reason == "changed")
                    or getattr(exc, "code", "") in ("recipient_unconfirmed", SEND_REFUSAL)):
                return True
        exc = transport_exception_cause(exc)
    return False


ROUTING_WITHHELD = "model_routing_withheld"  # the routing rules' consent is lost: this round asks no other model
ROUTING_REFUSED = "model_routing_refused"  # the routing rules refuse this route alone


class RoutingRefusal(ProviderPolicyRefusal, ProviderNotDispatched):
    """A send the routing rules of its work do not admit (``route_rules.lead_send``), or whose saved provider
    preferences could not be read (``sent_openrouter_routing``), refused before any provider is
    asked ($0). ``code``: ``ROUTING_WITHHELD`` when a recipient they need is unconfirmed, they are unreadable, or the
    consent the lead they chose stood on is gone (the host's veto: no other model is asked), else ``ROUTING_REFUSED``
    (this route alone); ``presend_guidance`` is what my human reads. A server engine states the same codes on its own
    not-dispatched error (``llm_claudexor``)."""

    def __init__(self, code: str, words: str) -> None:
        super().__init__(f"{code}: {words}")
        self.code, self.presend_guidance = code, words


def sent_openrouter_routing(target: Dict[str, Any], messages: Optional[list], **composition: Any) -> Dict[str, Any]:
    """``llm_route_options.openrouter_chat_routing`` for a request about to leave. Where nobody could read what is saved for
    its route it does not leave: my human may have said where it must never go. Refused unsent and on this route alone, so a
    fallback through another provider still answers."""
    from ouroboros.llm_route_options import openrouter_chat_routing
    from ouroboros.serving_preferences import UNREADABLE

    routing = openrouter_chat_routing(target, messages, **composition)
    composed = target.get("_routing_provenance") or {}
    if composed.get("_drop_code") == UNREADABLE:
        model = str(target.get("usage_model") or target.get("resolved_model") or "").strip() or "This model"
        raise RoutingRefusal(ROUTING_REFUSED, f"{model} was not asked. {composed['_drop_message']}")
    return routing


def _is_provider_policy_refusal(exc: BaseException) -> bool:
    """Structural test: a typed refusal, by class or by the declared ``code``."""
    return isinstance(exc, ProviderPolicyRefusal) or (
        str(getattr(exc, "code", "") or "") == PROVIDER_POLICY_REFUSAL
    )


def is_size_refusal(failure: Any, *, any_status: bool = False) -> bool:
    """Whether a failure is a size refusal by the one shared recognition (``context_budget.size_refusal`` over
    ``provider_answer``): an exception, read from the facts attached to it and never a stale ContextVar, or an
    HTTP 200 body's error object, whose status is its integer ``error.code``. ``any_status``: the local lane reads
    its own server's answer, whose 5xx with these words is no outage to wait out."""
    answer = provider_answer(failure)
    if not isinstance(failure, BaseException):
        return size_refusal(answer, answer.status) is not None
    status = None if any_status else next((value for value in (
        getattr(failure, "status_code", None), getattr(getattr(failure, "response", None), "status_code", None))
        if type(value) is int and value), None)
    return size_refusal(answer, status, typed_values(failure, answer), str(failure)) is not None


def body_error_facts(error: Dict[str, Any], transient: bool, *, body: Optional[dict] = None,
                     target: Optional[dict] = None) -> Dict[str, Any]:
    """An HTTP 200 body's error for the loop: a refusal under the status its integer ``error.code`` names.

    Size is recognised on the whole object and before the transient heuristic (``transient``), so a size refusal
    that says "try again" is no outage; ``message`` stays the bounded log projection of the quoted sentence and
    ``answer`` the record the loop stamps (``loop_transport.owner_provider_answer``). A refusal its own code and
    wording explain (#3858) is no untyped client refusal either: the cited-number step takes no number it cites.
    A full received body can carry both an access error and work. Its access class keeps an explicit primary hold,
    but is not a pre-work refusal that can grant a wait or show a broken connection."""
    from ouroboros.context_budget import SIZE_REFUSAL_STATUSES
    from ouroboros.size_refusal import cited_size_refusal
    from ouroboros.qwencloud import is_qwencloud_target
    from ouroboros.route_health import API_KEY_AUTH, api_key_refusal_reason, provider_content_refusal
    from ouroboros.transport_custody import returned_refusal_conflicts

    answer = provider_answer(body if body is not None else {"error": error})
    if provider_content_refusal(answer, answer.status):
        return {"code": answer.status, "kind": "content_filter"}
    unproven_access = (api_key_refusal_reason(answer.status, answer.own_codes(), provider=str((target or {}).get("provider") or ""),
                                             qwencloud=is_qwencloud_target(target), answer=answer)
                       if answer.walk_complete and returned_refusal_conflicts(last_physical_attempt_capture(), body, answer.status) else "")
    size = size_refusal(answer, answer.status)
    transient = transient and not size
    cited_param = cited_size_refusal(answer)
    facts = answer.facts(size[2:] if size else ("", ""), basis=size[0] if size else "",
                         untyped=not size and not transient and not cited_param
                                 and answer.status in SIZE_REFUSAL_STATUSES)
    from ouroboros.size_refusal import answer_fact
    numbers = answer_fact(answer, answer.status)  # an excluded quotation keeps a numberless fact, as ``stamp``
    if numbers is not None:
        facts["size"] = numbers.to_json()
    from ouroboros.size_refusal import request_parameter_refusal
    from ouroboros.request_wire_recovery import output_limit_evidence

    code, field = request_parameter_refusal(error) if not size and not transient else ("", "")
    if cited_param and not size and not transient and not code:
        code = "invalid_parameter"
    sentence = facts.get("sentence", "")
    return {"code": error.get("code"), "type": error.get("type"), "message": sentence[:300],
            **({"unproven_access_kind": "auth_error" if unproven_access == API_KEY_AUTH else "quota_exhausted"}
               if unproven_access else {}),
            **({"request_parameter_code": code} if code else {}),
            **({"refused_output_limit": output_limit_evidence(field, last_physical_attempt_capture())} if field else {}),
            # A cut sentence says so: the owner's quote must not read this prefix as whole.
            **({"message_truncated": True} if len(sentence) > 300 else {}),
            "kind": ("rate_limit" if transient and str(error.get("code")) == "429"
                     else "provider_transient" if transient else "provider_error"), "answer": facts}


def _is_http_status(exc: BaseException, code: int) -> bool:
    """Read a status attribute or SDK status token, never an arbitrary number."""
    sc = getattr(exc, "status_code", None)
    if sc is not None:
        try:
            return int(sc) == int(code)
        except (TypeError, ValueError):
            pass
    text = str(exc).strip().lower()
    return bool(re.search(rf"(?:^|error code:?\s*|status(?:[ _]code)?:?\s*|http[\s:]*){int(code)}\b", text))


def _sent_output_refusal(sent: Any, error: BaseException) -> Tuple[str, int]:
    """Match the refusal to its actual output field and cap, independent of whether a repair can fit."""
    from ouroboros.size_refusal import _OUTPUT_FIELDS, output_refusal_bound

    capture = getattr(error, "physical_attempt_capture", None)
    if (not isinstance(sent, dict) or getattr(capture, "provider_status_code", None) not in (400, 422)
            or capture.candidate_raw_sha256 != hashlib.sha256(_canonical_candidate_bytes(sent)).hexdigest()):
        return "", 0
    cap = capture.max_completion_tokens
    field = next((name for name in _OUTPUT_FIELDS if sent.get(name) == cap), "")
    return field, output_refusal_bound(error, field, cap, capture.provider_status_code) if field else 0


def plan_reply_reserve_retry(target: Dict[str, Any], sent: Any, error: BaseException) -> Optional[Dict[str, Any]]:
    """One physical repair of a raised Main reply before changing routes. Keep its exact input and wire dialect.

    Only a bound HTTP rejection of the output upper limit qualifies. Money can remain unresolved when the provider
    has answered; an unknown outcome, helper call or one-send custody grant buys no second send.
    """
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.request_wire_recovery import rebind_registered_source
    from ouroboros.transport_custody import http_response_on_chain

    context = current_physical_attempt_context()
    capture = getattr(error, "physical_attempt_capture", None)
    if (context is None or not isinstance(sent, dict) or not capture or single_physical_send_active()
            or physical_attempt_headroom() == 0 or capture.max_completion_tokens <= MAIN_REPLY_CEILING_TOKENS
            or capture.provider_status_code not in (400, 422) or not http_response_on_chain(error) or not attempt_end_known(capture, error)
            or capture.state not in ("settled", "unresolved") or _is_provider_policy_refusal(error)
            or getattr(error, "http_generation_conflict", False)
            or capture.attempt_id != getattr(last_physical_attempt_capture(), "attempt_id", None)):
        return None
    physical = capture.physical_context
    if (physical is None or not getattr(physical, "recipient", "") or physical.recipient != recipient_scope(target)
            or physical.round_id != context.round_id):
        return None
    field, upper = _sent_output_refusal(sent, error)
    if upper < MAIN_REPLY_RESERVE_TOKENS:
        return None
    # No durable compatibility action: a lower cap's success is no new fact about later replies on this route.
    def lower(payload):
        return {**payload, field: min(MAIN_REPLY_CEILING_TOKENS, upper)}

    return rebind_registered_source(sent, lower, keep_projection=True) or lower(sent)


def reply_reserve_send(target, send, last_candidate, *, enabled=True):
    """Insert one length-only retry beneath a sync recovery ladder's other actions.

    Each driver owns its mutable candidate dict. It carries the reduced copy up the ladder,
    including on failure; the prepared physical dict from the previous attempt stays intact.
    """
    def dispatch(candidate):
        nonlocal enabled
        try:
            return send(candidate)
        except UsageAccountingError:
            raise
        except Exception as error:
            reduced = plan_reply_reserve_retry(target, last_candidate(), error) if enabled else None
            if reduced is None:
                raise
        enabled = False
        candidate.clear()
        candidate.update(reduced)
        return send(candidate)

    return dispatch


def cache_ttl_seconds(applied_ttl: Any) -> Optional[int]:
    """Return seconds only for an explicit TTL carried by the candidate."""
    return _CACHE_TTL_SECONDS.get(str(applied_ttl or "").strip().lower())


def supports_message_cache_control(model: str) -> bool:
    """Families whose message cache markers OpenRouter accepts or translates.

    Dated external fact (OpenRouter prompt-caching guide, read 2026-10-03): a text
    block's ``cache_control`` becomes ``prompt_cache_breakpoint`` on supporting
    OpenAI models (GPT-5.6+), and its TTL is dropped toward OpenAI. Keeping the hint
    is not a claim that every ``openai/`` model caches it; older ones ignore it.
    ``openai/`` rests on that guide alone, no live probe: re-probe before widening.
    If stale: a false positive invalidates a request; a false negative loses the prompt cache.
    """
    m = str(model or "").strip().lstrip("~")
    return m.startswith(("anthropic/", "google/gemini-", "openai/"))


def openai_family_model(model: str) -> bool:
    """Whether a model id names OpenAI's public-API family (``openai/…`` on OpenRouter,
    ``openai::…`` direct; the ``~`` processing prefix and a ``:online`` suffix keep it).

    Dated external fact (probes 2026-09-25; OpenAI prompt-caching guide read 2026-10-03):
    without an explicit breakpoint this family looks a cache up only at message ends, and
    in the leading system/developer group only at the END of its last message. That is
    why its send copy keeps mutable context out of the leading system group
    (``llm_messages.split_leading_system_prefix``) and shares one sticky session per model
    and governance prefix (``_openrouter_session_identity``). OpenRouter ``openai/gpt-oss-*``
    ids are served by third parties and merely inherit the projection: disclosed, not gated.
    Before widening, re-probe ``cached_tokens`` across two conversations, never a substring such
    as ``gpt``. If stale: a false positive moves a prefix-caching family's cache boundary; a false
    negative pays cold prefixes.
    """
    from ouroboros.provider_models import normalize_model_identity

    raw = str(model or "").strip().lstrip("~")
    identity = normalize_model_identity(raw) or raw
    return identity.strip().lower().startswith("openai/")


def openai_family_route(target: Dict[str, Any]) -> bool:
    """The send-copy predicate: direct ``openai``, or an OpenRouter ``openai/…`` id — never
    a generic OpenAI-compatible server that happens to serve an ``openai/…`` name."""
    provider = str(target.get("provider") or "").strip().lower()
    if provider == "openai":
        return True
    if provider != "openrouter":
        return False
    return openai_family_model(str(target.get("usage_model") or target.get("resolved_model") or ""))


def gemini_family_route(target: Dict[str, Any]) -> bool:
    """The send-copy predicate for Google's Gemini on OpenRouter, whose implicit cache serves another request reliably
    only up to the end of a completed turn (a user row and the answer after it). Its copy therefore ends the stable
    system text with one the host writes (``llm_messages.close_declared_system_prefix``).

    Dated external fact (paid probes 2026-12-23, ``google/gemini-4-hydrogen``, flex and standard): a later work's first
    request read 0 of 35 times from the cache with the changing context inside the system message, 1 of 154 with it in
    a user row after that message (one session or many, marked or not; 2 of 8 at 440K tokens), 59 of 59 behind a closing
    turn; at 440K tokens on flex 291K came from the cache and the request cost 0.122 USD instead of 0.330. Gemini 3.8,
    3.6, 3.1 and 2.5 cost the same either way while they cache by our marks, and 3.8 and 3.6 read the closed start
    without marks. Gemini 4 Neon, Carbon and Helium were refused on the probe's account and rest on Google's pages,
    which describe one implicit cache for them all.
    Entries end by idle time (flex: a 17K start within two minutes; one of 440K was read again after three). Google's
    pages (read 2026-12-23) bill Gemini 4 cache writes at 1.25 of the input rate from 2027-01-12, reads at 0.05 as now.
    Before narrowing or widening, re-probe two works' first requests a minute apart. If stale: a false positive adds the
    two host rows and moves the changing context's rest to a notice for nothing; a false negative risks a cold first
    request in every work.
    """
    return (str(target.get("provider") or "").strip().lower() == "openrouter"
            and str(target.get("resolved_model") or "").strip().lstrip("~").lower().startswith("google/gemini-"))


def _route_normalizes_cache_breakpoints(target: Dict[str, Any]) -> bool:
    """Whether the send-time finalizer may normalize cache breakpoints: direct Anthropic,
    OpenRouter ``anthropic/`` and the generic compatible lane, which sends this family's
    markers and drops a refused one by request-wire recovery on that exact route
    (none to the Z.ai models of a Hopscotch key, ``ouroboros.hopscotch``)."""
    if str(target.get("provider") or "") in {"anthropic", "openai-compatible"}:
        return not zai_dialect(target)
    model = str(target.get("resolved_model") or "").strip().lstrip("~")
    return bool(
        target.get("supports_openrouter_extensions")
        and supports_message_cache_control(model)
        and model.startswith("anthropic/")
    )


def _with_gone_tool_marks(payload: Dict[str, Any], breakpoints: List[Dict[str, Any]], gone: Any) -> List[Dict[str, Any]]:
    """``breakpoints`` with the marks a local server's tool results no longer carry (#4691; ``[n, mark]``, after ``n``
    message marks) back in their own slots, as holders of their own that change no byte: the schema's mark, the cap
    and the hour then read the sequence the results' list form gave."""
    if not gone:
        return breakpoints
    front = len(_PayloadCachePolicyMixin._payload_cache_breakpoints({key: payload.get(key) for key in ("tools", "system")}))
    merged = list(breakpoints)
    for count, (rendered, mark) in enumerate(gone):
        merged.insert(min(len(merged), front + int(rendered) + count), {"cache_control": dict(mark)})
    return merged


def _applied_payload_cache_ttl(payload: Dict[str, Any]) -> Optional[str]:
    """Strongest cache TTL carried by THIS exact candidate payload.

    Same reporting rule as the send-time finalizer's return value
    (``_normalize_payload_cache_ttl``: 1h > 5m > bare markers = "default";
    None when the payload carries no markers). Read per candidate rather than
    plumbed from the finalizer because the retry ladder can strip markers
    (``_retry_without_prompt_cache_parameter``) after the finalizer ran — the
    reservation must price the payload actually being sent, not the original.
    """
    breakpoints = _PayloadCachePolicyMixin._payload_cache_breakpoints(payload)
    ttls = {
        str((holder.get("cache_control") or {}).get("ttl") or "").strip().lower()
        for holder in breakpoints
    }
    if "1h" in ttls:
        return "1h"
    if "5m" in ttls:
        return "5m"
    return "default" if breakpoints else None


# What the sealed manifest keeps of how a send placed its system blocks, from the sender's ``target["wire_layout"]``: the
# local projection's insertion fact, each block's range in a system message sent as one string, and the sent blocks that
# hold each one where the send cut or moved some. Every reader of the sent copy locates a block by these alone, save
# one cut that records nothing: an item-end send's two items of resident memory (``llm_messages._item_blocks``) are
# found by place, a block's head in its own item and its rest in the next, bound by the block's digest.
_SEALED_LAYOUT = {"notice": "local_notice", "system_spans": "system_spans", "system_parts": "system_parts"}
# A serving choice this send's routing set aside, and why (``openrouter_routing.compose_openrouter_routing_for_dispatch``).
_ROUTE_DROP = ("_dropped_layer", "_drop_code", "_drop_message", "_dropped_keys")


def _sent_start(payload: Dict[str, Any], parts: Any) -> Dict[str, Any]:
    """How a send cached by explicit breakpoints laid out its beginning, for whoever reads its bill.

    ``marks``: where each breakpoint stands, in wire order. ``system``: for each sent system block a digest of the
    request up to its end, the tool list first. Two requests of one model repeat each other exactly as far as these
    agree, whichever works sent them, and the first unequal one is where the later departs. ``parts``: the sent blocks
    holding each canonical one, where the transport cut or moved some (``wire_layout["system_parts"]``).
    ``{}`` for a send without breakpoints."""
    try:
        marks = [place for place, _holder in _PayloadCachePolicyMixin._payload_cache_places(payload)]
        if not marks:
            return {}
        system, rows = payload.get("system"), payload.get("messages") or []
        if system is None and rows and rows[0].get("role") == "system":
            system = rows[0].get("content")
        seen, ends = hashlib.sha256(sent_tools(payload.get("tools"))), []
        for block in system if isinstance(system, list) else ():
            text = str(block.get("text") or "")
            seen.update(f"\n{len(text)}\n{text}".encode("utf-8", "surrogatepass"))
            ends.append(seen.hexdigest()[:12])
        return {"marks": marks, "system": ends, **({"parts": copy.deepcopy(parts)} if parts else {})}
    except Exception:  # a record of the send, never a condition of it
        return {}


def attach_processing_receipt(target: Dict[str, Any], usage: Dict[str, Any], *, attempt_ids: list[str] | None = None,
                              stated: Tuple[str, ...] = ()) -> None:
    """Project the matching terminal attempt; never reconstruct a pre-fallback mode. ``stated``: the tiers its
    stream's frames said, read by the receipt alone (``processing_receipt``), never written into ``usage``."""
    from ouroboros._usage_response import processing_receipt

    provider = str(target.get("provider") or "")
    model = str(target.get("usage_model") or target.get("resolved_model") or "")
    capture = last_physical_attempt_capture()
    matched = capture is not None and capture.provider == provider and capture.model == model
    usage.pop("effort", None)  # Host evidence cannot be supplied by a provider usage echo.
    usage.pop("effort_resolution", None)
    if matched and capture.effort is not None:
        usage["effort"] = copy.deepcopy(capture.effort)
    if provider in {"openai", "openrouter", "anthropic"}:
        usage.pop("processing", None)  # An API usage extension is not a native session receipt.
        received_id = attempt_ids[-1] if attempt_ids else target.get("received_attempt_id")
        matched = matched and capture.attempt_id == received_id
    usage.pop("provider_reported_cost_only", None)
    reported_only = capture.provider_reported_cost_only if matched else provider_reported_cost_only(target)
    if reported_only or (matched and target.get("received_unpriced_add_on")):
        usage["provider_reported_cost_only"] = True
    requested = (capture.processing_preference if matched
                 else str(target.get("processing_preference") or ""))
    submitted = capture.submitted_processing_mode if matched else ""
    receipt = processing_receipt(provider, usage, requested=requested, submitted_native=submitted, stated=stated)
    if receipt is not None:
        usage["processing"] = receipt


def processing_contract_headers(target: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, str]:
    """The native Messages speed beta belongs to the same exact request profile."""
    headers = dict(target.get("contract_headers") or {})
    if target.get("provider") == "anthropic" and payload.get("speed") == "standard":
        betas = [value.strip() for value in headers.get("anthropic-beta", "").split(",")
                 if value.strip() not in ("", "fast-mode-2026-02-01")]
        if betas:
            headers["anthropic-beta"] = ",".join(betas)
        else:
            headers.pop("anthropic-beta", None)
    if target.get("provider") == "anthropic" and payload.get("speed") == "fast":
        betas = [value.strip() for value in headers.get("anthropic-beta", "").split(",") if value.strip()]
        if "fast-mode-2026-02-01" not in betas:
            betas.append("fast-mode-2026-02-01")
        headers["anthropic-beta"] = ",".join(betas)
    return headers


def processing_refusal(target: Dict[str, Any], payload: Dict[str, Any],
                       error: BaseException) -> BaseException:
    """Only an uncontradicted native refusal proves generation never started."""
    if isinstance(error, (ProcessingNotStarted, ProviderNotDispatched)):
        return error
    mode = submitted_processing_mode(target, payload)
    if mode not in {"priority", "fast", "flex", "ultrafast"}:
        return error
    response = getattr(error, "response", None)
    status = getattr(error, "status_code", None) or getattr(response, "status_code", None)
    body = provider_failure_payload(error)
    reason = processing_refusal_reason(target.get("provider"), mode, status, body)
    if not reason and response is not None and getattr(error, "body", None) is not None:
        reason = processing_refusal_reason(target.get("provider"), mode, status, _plain(response))
    if not reason and status == 200 and getattr(error, "stream_prior_usage", None) is not None:
        # A Chat SSE body may carry the same typed error and separate status as JSON.
        # Read it for billing; an SSE terminal is not proof of pre-generation rejection.
        native_error = body.get("error") if isinstance(body, dict) else None
        body_status = native_error.get("status_code") if isinstance(native_error, dict) else None
        if type(body_status) is int:
            reason = processing_refusal_reason(target.get("provider"), mode, body_status, body)
            if reason:
                error.status_code = body_status
    if reason:
        if refusal_conflicts(error):
            error.processing_refusal_conflict = True
            return error
        normalized = ProcessingNotStarted(error, reason=reason)
        normalized.body = copy.deepcopy(getattr(error, "body", None) or body)
        return normalized
    return error


def reasoning_strip_retry_allowed(exc: BaseException, sent: Any) -> bool:
    """A 400 may omit replay unless an existing refusal/overflow path owns it."""
    if getattr(exc, "stream_incomplete", False) or is_processing_refusal(exc):
        return False
    if is_size_refusal(exc) or _is_provider_policy_refusal(exc):  # the loop's size recovery owns it
        return False
    if not _is_http_status(exc, 400):
        return False
    from ouroboros.failure_classification import raised_refusal_conflicts

    # An exact output refusal cannot authorize dropping replay, even when no lower-cap send is owed.
    return not raised_refusal_conflicts(exc, 400) and not _sent_output_refusal(sent, exc)[1]


def effort_request_facts(target: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Original preference and actual host-send fields, never provider execution.

    Kept with every physical attempt, including refused/failed sends. Native
    mappings are facts of the payload; an absent knob means vendor default.
    """
    fields = {key: copy.deepcopy(payload[key]) for key in
              ("reasoning_effort", "reasoning", "thinking") if key in payload}
    output = payload.get("output_config")
    if isinstance(output, dict) and "effort" in output:
        fields["output_config.effort"] = copy.deepcopy(output["effort"])
    extra = payload.get("extra_body")
    extra = extra if isinstance(extra, dict) else {}
    for key in ("reasoning", "thinking", "chat_template_kwargs"):  # the last: a local template's switch (none's off)
        if key in extra:
            fields[f"extra_body.{key}"] = copy.deepcopy(extra[key])
    options = payload.get("options")
    options = options if isinstance(options, dict) else {}
    if "reasoningEffort" in options:
        fields["options.reasoningEffort"] = options["reasoningEffort"]
    return {"requested": target.get("requested_reasoning_effort"),
            "sent": fields, "sent_state": "explicit" if fields else "omitted",
            "sent_source": "host_candidate", "reported": None, "report_source": None}


def _exact_local_measurement(target: Dict[str, Any], payload: Dict[str, Any]) -> Dict[str, Any]:
    """Reuse the serving instance's count only for the input it actually measured.

    The local manager validates the serving identity while measuring, and the lane
    checks it again before the dispatch predicate. Neither check tokenizes again.
    """
    measured = target.get("local_input_measurement") or {}
    if target.get("provider") == "local" and measured.get("supported") and measured.get("input_is_exact") is True:
        from ouroboros.local_model_server import input_fingerprint

        if measured.get("native_input_sha256") == input_fingerprint(payload):
            return measured
    return {}


def refused_candidate_facts(request: AttemptRequest, **measurement: Any) -> Dict[str, Any]:
    """The same immutable comparison facts for local counts and Main predictions. An exact count keeps the instance
    that made it (``counting_instance``: ``llm_local``'s ``local-instance:<pid>``, set only where that pid is the one
    its window was confirmed on), a dispatch witness the physical context's record leaves out (``retry_smaller``).
    Such a count of a text request of a Main view on the built-in lane also keeps that request's estimate
    (``counted_input_estimate_tokens``), the pair the current recovery pass measures at
    (``context_anchor.refused_request_density``)."""
    from ouroboros.vision_routing import candidate_images

    instance = getattr(request.physical_context, "dispatch_account", "") if "input_tokens" in measurement else ""
    counted_estimate = (
        request.prompt_tokens_bounded_estimate
        if (instance.startswith("local-instance:")
            and request.provider == "local"
            and getattr(request.physical_context, "view_kind", "") in ("owner_turn", "focus", "child", "nanny")
            and candidate_images(request) == frozenset())
        else 0
    )
    return {
        **{key: getattr(request, key) for key in (
            "model", "provider", "max_completion_tokens", "candidate_measurement_kind", "candidate_raw_sha256",
            "candidate_raw_size_bytes", "candidate_context_sha256", "candidate_context_size_bytes")},
        "physical_context": asdict(request.physical_context) if request.physical_context else None,
        **({"counting_instance": instance} if instance else {}),
        **({"counted_input_estimate_tokens": counted_estimate} if counted_estimate else {}),
        **measurement,
    }


def main_context_response_reserve(request: AttemptRequest) -> int:
    """Reply/working reserve Main charges to a sealed candidate's physical window."""
    from ouroboros.context_budget import context_mode_limits

    physical = request.physical_context
    reserve = physical.response_reserve_tokens or context_mode_limits(
        physical.rendered_mode, "", request.max_completion_tokens,
        working_reserve_tokens=request.working_reserve_tokens)[1]
    reserve = max(reserve, request.working_reserve_tokens or 0)
    # API JSON carries a wire maximum. Claudexor also seals JSON, but its
    # max_completion_tokens is a logical reserve, not an engine payload field.
    if (request.provider != "claudexor" and request.candidate_measurement_kind == "canonical_json_v1") or (
            getattr(physical, "required_book_tokens", 0) and physical.rendered_mode == "nano"):
        reserve = max(reserve, int(request.max_completion_tokens or 0))
    return reserve


def main_context_fit_refusal(request: AttemptRequest, *, start_room: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Final-candidate W/R/P for Main admission; exact local input outranks density. ``start_room``: the work's room a
    start keeps (a Max I asked back, ``loop_routes.max_unfit``), beside the whole reply reserve instead of the line a
    running request goes out at."""
    from ouroboros.context_fit import reclaim_low_water_margin

    physical = request.physical_context
    if physical is None:
        return None
    window = request.context_window_tokens_exact or physical.capacity_total_tokens
    if window is None:
        return None  # unknown capacity leaves the first full request admissible
    reserve = main_context_response_reserve(request)
    exact = request.prompt_tokens_exact is not None
    size = request.prompt_tokens_exact if exact else math.ceil(
        request.prompt_tokens_bounded_estimate * (physical.measurement_density or 1.0))
    if not exact and physical.view_kind == "helper":
        size = max(size, request.prompt_tokens_bounded_estimate)  # same raw floor as the reply policy
    record = getattr(physical, "window_record", None) if not request.context_window_tokens_exact else None
    room = record.input_room(reserve, under_way=start_room is None) if record is not None else None
    free = (window - reserve if room is None else room) - size - int(start_room or 0)
    if free >= 0:
        return None  # only physical W gates; the owner target never vetoes a send
    boundary = getattr(physical, "window_boundary_tokens", None) or window
    return refused_candidate_facts(
        request, capacity_total_tokens=window if room is None else room + reserve,
        response_reserve_tokens=reserve, free_tokens=free,
        cause="exact_local_count" if exact else "known_window_prediction",
        **({"input_tokens": size, "context_window_tokens": window} if exact else {
            "estimated_input_tokens": size, "predicted_free_tokens": free,
            "predicted_slack_tokens": reclaim_low_water_margin(None, boundary)}),
    )


# A candidate's context: what the model reads (Chat/Messages ``system``/``messages``, Responses
# ``instructions``/``input``) and its tool schemas; the full raw digest covers every other key too.
CANDIDATE_CONTEXT_KEYS = ("system", "messages", "tools", "functions", "instructions", "input")


def _provider_receipt_binding(target: Dict[str, Any]) -> dict | None:
    """Private attempt identity. OpenRouter owns its existing generation-price binding."""
    from ouroboros.openai_responses import responses_route
    from ouroboros.openrouter_cost import binding_for_target

    provider = target.get("provider")
    if provider == "openrouter":
        return binding_for_target(target)
    key = target.get("api_key")
    if not isinstance(key, str) or not key or not processing_transport_modes(target):
        return None
    surface = "messages" if provider == "anthropic" else ("responses" if responses_route(target) else "chat.completions")
    return {"endpoint": target["base_url"].rstrip("/"), "api_surface": surface,
            "credential_sha256": hashlib.sha256(key.encode("utf-8")).hexdigest()}


def _attempt_request(
    target: Dict[str, Any],
    payload: Dict[str, Any],
    *,
    source: Optional[str] = None,
    image_context: Optional[Dict[str, Any]] = None,
    prompt_tokens_bounded: Optional[int] = None,
) -> AttemptRequest:
    """Build secret-free facts for one final inspectable candidate. A supplied bounded estimate counts its whole input."""
    prompt_payload = {
        key: value
        for key, value in payload.items()
        if key not in {
            "model", "max_tokens", "max_completion_tokens", "max_output_tokens", "temperature",
            "top_p", "top_k", "timeout", "stream",
        }
    }
    try:
        prompt_chars = len(json.dumps(prompt_payload, ensure_ascii=False, default=str))
    except Exception:
        prompt_chars = len(str(prompt_payload or ""))
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.context_window import signed_first_contact
    from ouroboros.physical_attempt_context import with_dispatch_account, with_sent_start
    from ouroboros.tools.vision_media import DEPARTED_TARGET_KEY
    from ouroboros.transcript_prefix import with_media_departure

    bounded_tokens = (bounded_prompt_tokens_for_payload(image_context or prompt_payload, prompt_chars)
                      if prompt_tokens_bounded is None else prompt_tokens_bounded)
    request_source = source
    if request_source is None:
        bound_scope = current_usage_scope()
        request_source = (
            str(bound_scope.source)
            if bound_scope is not None and bound_scope.source
            else "llm.chat"
        )
    raw = _canonical_candidate_bytes(payload)
    context = _canonical_candidate_bytes({
        key: payload[key] for key in CANDIDATE_CONTEXT_KEYS if key in payload
    })
    from ouroboros.send_clock import alternating_form, alternating_layout, joined_tail_layout, record_candidate, split_clock_note
    from ouroboros.vision_routing import note_candidate_images, payload_image_digests

    # The same bytes carry the Main clock line; its clock-free twin identifies
    # the candidate across two samples (the forced-final admission predicate),
    # exactly, beside the other turn order a local server may be sent (``local_role_order``).
    clock_note, clock_free = split_clock_note(payload, alternating=alternating_layout(target),
                                              joined=joined_tail_layout(target))
    alternate = alternating_form(clock_free, target) if image_context is None else clock_free
    raw_sha256, layout = hashlib.sha256(raw).hexdigest(), target.get("wire_layout") or {}
    record_candidate(raw_sha256, clock_note)
    if "pieces" in (layout.get("notice") or {}):  # a size refusal of it retries the one notice first
        from ouroboros.local_request_pages import note_paged

        note_paged(raw_sha256)
    if image_context is None:
        note_candidate_images(raw_sha256, payload)
    from ouroboros.provider_connections import PROVIDER_KINDS
    from ouroboros.density_identity import target_scope
    from ouroboros.route_health import connection_revision_key

    measured = _exact_local_measurement(target, payload)
    reply_cap = int(payload.get("max_completion_tokens") or payload.get("max_tokens") or payload.get("max_output_tokens") or 0)
    provider = str(target.get("provider") or "unknown")
    usage_model = str(target.get("usage_model") or target.get("resolved_model") or payload.get("model") or "")
    raw_conn = str(target.get("connection") or "").strip()
    attempt_conn = raw_conn or ("default" if provider in PROVIDER_KINDS else "")
    skip_health_rev = (
        target.get("settings_test")
        or str(request_source or "") == "provider_test"
        or (target.get("_explicit_settings") and not target.get("dispatch_account"))
    )
    conn_rev = ("" if skip_health_rev else connection_revision_key(
        usage_model, dispatch_account=str(target.get("dispatch_account") or ""),
        connection_document=str(target.get("connection_document") or ""), use_local=(provider == "local")))
    priced, catalog, reseal = target.pop("_openrouter_priced_candidate", (None, None, False))
    return AttemptRequest(
        model=usage_model,
        provider=provider,
        connection=attempt_conn,
        connection_revision=conn_rev,
        connection_profile=str(target.get("profile") or ""),
        prompt_tokens_estimate=max(0, prompt_chars // 4),
        max_completion_tokens=reply_cap,
        source=str(request_source or ""),
        prompt_count_basis="" if target.get("settings_test") else "prompt",
        sealed_layout={**{name: copy.deepcopy(layout[key]) for key, name in _SEALED_LAYOUT.items() if layout.get(key)},
                       **({"joined_turns": joined} if (joined := _joined_turns(target, payload, clock_free)) else {}),
                       **({"route_drop": drop} if (drop := {key[1:]: value for key, value in (
                           target.get("_routing_provenance") or {}).items() if key in _ROUTE_DROP}) else {})},
        prompt_cache_ttl=_applied_payload_cache_ttl(payload) or "",
        candidate_raw_sha256=raw_sha256,
        candidate_image_digests=tuple(sorted(payload_image_digests(image_context))) if image_context is not None else None,
        candidate_raw_size_bytes=len(raw),
        candidate_context_sha256=hashlib.sha256(context).hexdigest(),
        candidate_context_size_bytes=len(context),
        candidate_measurement_kind="canonical_json_v1",
        physical_context=with_media_departure(with_sent_start(with_dispatch_account(  # the account it names and the binding of the target it resolved
            signed_first_contact(current_physical_attempt_context(), target, payload, reply_cap)
            or helper_context_for(target, image_context or payload), str(target.get("dispatch_account") or ""),
            recipient_scope(target)),
            _sent_start(payload, layout.get("system_parts"))), target.get(DEPARTED_TARGET_KEY)),  # noted at dispatch
        route_is_loopback=is_loopback_base_url(target.get("base_url")),
        density_scope=target_scope(target, model=payload.get("model") or ""),
        prompt_tokens_bounded_estimate=bounded_tokens,
        prompt_tokens_exact=measured.get("input_tokens"),
        context_window_tokens_exact=measured.get("context_window"),
        processing_preference=str(target.get("processing_preference") or ""),
        submitted_processing_mode=submitted_processing_mode(target, payload),
        openrouter_catalog=catalog if priced is payload else None,
        reseal_ordinary_chat=reseal and priced is payload,
        **attempt_pricing_fields(target, payload),
        processing_basis=copy.deepcopy(target.get("processing_basis")),
        effort=effort_request_facts(target, payload),
        provider_receipt_binding=_provider_receipt_binding(target),
        opencode_go=is_go_chat_route(target.get("provider"), target.get("base_url")),
        candidate_clock_free_sha256=(
            hashlib.sha256(_canonical_candidate_bytes(clock_free)).hexdigest() if clock_note is not None else None),
        alternate_clock_free_sha256=(
            hashlib.sha256(_canonical_candidate_bytes(alternate)).hexdigest() if alternate is not clock_free else None),
    )


def _joined_turns(target: Dict[str, Any], payload: Dict[str, Any], clock_free: Any) -> Optional[list]:
    """The rows of this copy no transcript row stands in whole, where a strict template's copy joined turns or put a
    bridge (``wire_layout``'s ``alternating_turns``) and where its clock line joined or follows the last turn, or the
    host's closing turn before its notice (``closed_stable_prefix``): the sealed manifest locates no row there
    (``context_assembly_trace.verified_contributions``)."""
    layout = target.get("wire_layout") or {}
    if layout.get("closed_stable_prefix"):
        return list(range(1, layout["notice"]["message"]))
    fact = layout.get("alternating_turns")
    rows, free = payload.get("messages"), (clock_free or {}).get("messages") if isinstance(clock_free, dict) else None
    if not isinstance(fact, dict) or not isinstance(rows, list):
        return None
    stamped = [] if not isinstance(free, list) else [
        index for index in range(len(rows)) if index >= len(free) or rows[index] != free[index]]
    return sorted({*fact.get("joined", ()), *fact.get("bridges", ()), *stamped})


def _physical_candidate(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Remove host context metadata from the send copy, preserving native payloads."""
    candidate = copy.deepcopy(payload)
    for message in candidate.get("messages") or []:
        if isinstance(message, dict):
            message.pop(HOST_CONTEXT_KIND_KEY, None)
            message.pop(HOST_TEXT_SHA_KEY, None)
            for key in ROW_ONLY_HOST_KEYS:
                message.pop(key, None)
            message.pop(TOOL_RESULT_RECORD_KEY, None)
            message.pop(REVIEW_HISTORY_MESSAGE_KEY, None)
            message.pop(REVIEW_CONTEXT_INDEX_KEY, None)

    def _strip(value: Any) -> None:
        if isinstance(value, dict):
            value.pop("_context_capsule", None)
            for key, child in value.items():
                # Continuation payloads belong to the provider, including nested keys.
                if key not in {"reasoning_details", "reasoning_content", "tool_calls"}:
                    _strip(child)
        elif isinstance(value, list):
            for child in value:
                _strip(child)

    for key in ("system", "messages"):
        _strip(candidate.get(key))
    return candidate


def _finalized_physical_candidate(
    target: Dict[str, Any], payload: Dict[str, Any], api_surface: str, *, fresh_clock: bool = False,
    openrouter_catalog=None, reseal_ordinary_chat: bool = False,
) -> Dict[str, Any]:
    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, NATIVE_REPLY_PROVIDERS
    from ouroboros.request_wire_recovery import refresh_wire_clock
    from ouroboros.send_clock import alternating_layout, joined_tail_layout

    # Bind the caller's exact logical input before removing host/socket metadata
    # or sampling a fresh clock; recovery must not guess those transformations.
    physical = _physical_candidate({key: value for key, value in payload.items() if key != "timeout"})
    if fresh_clock:
        physical = refresh_wire_clock(physical, api_surface=api_surface, alternating=alternating_layout(target),
                                      joined=joined_tail_layout(target))
    counts, fit_catalog = None, openrouter_catalog
    if (parameters := target.pop("_raised_openrouter_parameters", None)) is not None:
        from functools import cache
        from ouroboros.llm_helper_window import wire_input_counts
        from ouroboros.openrouter_attribution import seal_openrouter_session_id
        from ouroboros.openrouter_serving_fit import request_parameters
        from ouroboros.pricing import _read_endpoint_catalog

        context = current_physical_attempt_context()
        if fit_catalog is None:
            fit_catalog = _read_endpoint_catalog(str(target.get("usage_model") or physical["model"]), allow_live_fetch=False)

        def compare(route_target, body, counted, fields):
            return sent_openrouter_routing(route_target, body["messages"], tools=body.get("tools"),
                reply_tokens=body["max_tokens"], parameters=fields, input_counts=counted, catalog=fit_catalog,
                processing_mode=submitted_processing_mode(route_target, body))

        def counts_for(body, previous, counted):
            if any(body.get(key) != previous.get(key) for key in CANDIDATE_CONTEXT_KEYS):
                return cache(lambda: wire_input_counts(body, context))
            return counted

        def pin(body, routing):
            extra = body["extra_body"] = dict(body.get("extra_body") or {})
            if routing:
                extra["provider"] = routing
            else:
                extra.pop("provider", None)
            seal_openrouter_session_id(target, body)

        counts = cache(lambda: wire_input_counts(physical, context))
        routing = compare(target, physical, counts, parameters)  # selects the profile under which learned edits apply
        pin(payload, routing)
        pin(physical, routing)
    field = next((key for key in ("max_completion_tokens", "max_tokens", "max_output_tokens")
                  if type(physical.get(key)) is int), "")
    reply_budget = None
    raised = (bool(field) and physical[field] > MAIN_REPLY_CEILING_TOKENS and current_physical_attempt_context() is not None
              and target.get("provider") not in NATIVE_REPLY_PROVIDERS)
    if raised:
        def projected_budget(prepared, project):
            projected, source, candidate = prepared
            counted = counts
            if counts is not None:
                counted = counts_for(projected, physical, counts)
                fields = request_parameters(projected)
                if counted is not counts or fields != parameters:
                    route_target = dict(target)
                    pool = compare(route_target, projected, counted, fields)
                    if pool != routing:
                        # Cache hints are optional on the prepared input. Restore other fields, then apply
                        # only this pool's own compatibility evidence before checking the proposed switch.
                        rebound = {**source, **{key: projected[key] for key in ("messages", "tools") if key in projected}}
                        pin(rebound, pool)
                        alternate, alternate_source, alternate_candidate = project(rebound)
                        alternate_counts = counts_for(alternate, projected, counted)
                        if compare(route_target, alternate, alternate_counts, request_parameters(alternate)) == pool:
                            projected, source, candidate = alternate, alternate_source, alternate_candidate
                            counted = alternate_counts
                            pin(payload, pool)  # retries see the actual routing, not the provisional filter
                        else:
                            route_target = None  # no chasing a third profile or stamping an unsent pool
                    if route_target is not None:
                        target.clear()
                        target.update(route_target)
            sized = bound_reply_allowance(target, projected, projected_input=True, input_counts=counted,
                                          openrouter_catalog=fit_catalog)
            return sized, source, candidate

        reply_budget = (field, projected_budget)
    else:
        physical = bound_reply_allowance(target, physical)
    final = priced_for(prepare_wire_payload_for_send(  # the context priced here serves its request too
        {**target, "contract_headers": processing_contract_headers(target, physical)},
        physical, api_surface=api_surface, logical_payload=payload, reply_budget=reply_budget,
    ), None, source=physical)
    reseal = reseal_ordinary_chat and raised and target.get("provider") == "openrouter" and openrouter_catalog is None
    if openrouter_catalog is not None or reseal:
        target["_openrouter_priced_candidate"] = final, openrouter_catalog, reseal
    return final


def _wire_surface(target: Dict[str, Any]) -> str:
    """The wire profile's API name: Messages, a connection's Responses, else Chat Completions."""
    from ouroboros.openai_responses import responses_route
    from ouroboros.provider_models import OPENAI_API_SURFACES

    if target.get("provider") == "anthropic":
        return "messages"
    return OPENAI_API_SURFACES["responses"] if responses_route(target) else OPENAI_API_SURFACES["chat_completions"]


def _finalized_chat_candidate(target, payload, api_surface, *, openrouter_catalog=None):
    from ouroboros.openrouter_serving_fit import dispatch_tariff_reader

    read = dispatch_tariff_reader(target, payload) if openrouter_catalog is None else None
    return _finalized_physical_candidate(target, payload, api_surface, fresh_clock=True,
                                        openrouter_catalog=read() if read else openrouter_catalog, reseal_ordinary_chat=True)


async def _finalized_chat_candidate_async(target, payload, api_surface, *, openrouter_catalog=None):
    from ouroboros._usage_wait import presend_off_loop
    from ouroboros.openrouter_serving_fit import dispatch_tariff_reader

    read = dispatch_tariff_reader(target, payload) if openrouter_catalog is None else None
    catalog = await presend_off_loop(read) if read else openrouter_catalog
    return _finalized_physical_candidate(target, payload, api_surface, fresh_clock=True,
                                        openrouter_catalog=catalog, reseal_ordinary_chat=True)


def reseal_ordinary_chat_before_reservation(target):
    """Reprepare once on the same stack, solely on the ledger's typed pre-reservation catalog handoff."""
    from ouroboros.pricing import OrdinaryCatalogReseal

    def wrap(send):
        def reprepare(payload, parameters, handoff):
            if parameters is not None:
                target["_raised_openrouter_parameters"] = parameters
            return send(payload, openrouter_catalog=handoff.rows)

        if inspect.iscoroutinefunction(send):
            async def run_async(payload):
                parameters = target.get("_raised_openrouter_parameters")
                try:
                    return await send(payload)
                except OrdinaryCatalogReseal as handoff:
                    return await reprepare(payload, parameters, handoff)
            return run_async

        def run(payload):
            parameters = target.get("_raised_openrouter_parameters")
            try:
                return send(payload)
            except OrdinaryCatalogReseal as handoff:
                return reprepare(payload, parameters, handoff)
        return run
    return wrap


def bound_reply_allowance(target: Dict[str, Any], payload: Dict[str, Any], *, projected_input: bool = False,
                          prompt_tokens_bounded: Optional[int] = None, serving_window: Optional[int] = None,
                          input_counts=None, openrouter_catalog=None) -> Dict[str, Any]:
    """Apply the exact-route output maximum, then the window-room policy of the rendered mode.

    ``context_budget.reply_allowance_tokens`` on THIS candidate: its own bounded count
    (rows and tools, Chat or Responses) times the density Main measured with, against the bound
    capacity (the local lane: its confirmed serving window); the local server's exact
    count replaces the estimate and needs no slack. Low and Max send a request up to
    ``MAIN_REPLY_RESERVE_TOKENS`` as asked (their fit kept that room); a Main request above it
    stays there only on this send's own proof (``llm_helper_window.main_wire_ceiling``) and
    then follows the window down to the reserve; a Max I asked back also keeps its work's room
    (``context_budget.max_return_reply``, the start room ``loop_routes.max_unfit`` checks). A
    payload without a numeric field (the web-search Responses body) is left alone too;
    the field is never created. An exact Nano shortfall is the typed local overflow before
    any send, carrying this candidate's facts; an estimate never refuses. A paged copy
    (``local_request_pages``) is sized as its one notice (``send_clock.one_notice_form``), so its
    frames take nothing from the reply: an estimate's slack holds them, and on an exact count, which
    leaves none, the copy goes only while the whole ceiling fits beside it (else the same typed
    overflow, on which its sender takes the one notice).

    A supplied bounded estimate describes the whole projected input, not its one-notice form.
    The native sender's serving window can narrow reply room without widening the bound view.
    """
    from functools import cache

    from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS, LocalContextTooLargeError
    from ouroboros.llm_helper_window import window_reply_candidate, wire_input_counts, wire_reply_ceiling
    from ouroboros.response_limits import response_limit_for_target
    from ouroboros.send_clock import one_notice_form
    from ouroboros.transport_custody import sealed_provider_routing

    context = current_physical_attempt_context()
    helper = context is None
    field = next((key for key in ("max_completion_tokens", "max_tokens", "max_output_tokens")
                  if isinstance(payload.get(key), int) and not isinstance(payload.get(key), bool)), None)
    if field is None:
        return payload
    requested = payload[field]
    if context is not None and requested > MAIN_REPLY_CEILING_TOKENS and "route_notice" in target:
        from ouroboros.llm_ollama_policy import reply_context_for_current_server
        serving_window = target.get("replacement_serving_window") or serving_window
        context = reply_context_for_current_server(context, target, serving_window=serving_window)
    limit = response_limit_for_target(target)
    counts = (input_counts or cache(lambda: wire_input_counts(payload, context, raw=prompt_tokens_bounded))
              if context is not None else None)
    offer = {"input_counts": counts} if counts is not None else {}
    if serving_window:
        offer["serving_window"] = serving_window
    if context is not None and target.get("provider") == "openrouter" and limit.source == "owner_ack":
        from ouroboros.openrouter_serving_fit import request_parameters

        offer.update(processing_mode=submitted_processing_mode(target, payload), parameters=request_parameters(payload),
                     catalog=openrouter_catalog)
    if repeat_cap := getattr(context, "repeat_reply_cap", 0):
        requested = min(requested, repeat_cap)  # route composition already used the full logical ask
    ceiling = wire_reply_ceiling(requested, limit, target, sealed_provider_routing(payload) or {}, context, **offer)
    payload = {**payload, field: ceiling}
    context = context or _helper_attempt_context(target, payload)
    measured = _exact_local_measurement(target, payload)
    window = context.capacity_total_tokens if context is not None else None
    if target.get("provider") == "local":
        window = target.get("context_window_tokens") if target.get("context_window_confirmed") else window
    if (measured and "pieces" in ((target.get("wire_layout") or {}).get("notice") or {})
            and int(measured.get("context_window") or window or 0) - int(measured["input_tokens"]) < payload[field]):
        raise LocalContextTooLargeError("a paged copy's frames would take room the reply has: its one notice goes")
    if context is None or (context.rendered_mode != "nano" and payload[field] <= MAIN_REPLY_RESERVE_TOKENS):
        return priced_for(payload, context) if helper else payload  # only a context built here is bound
    nano = context.rendered_mode == "nano"
    reply_form = payload if measured else one_notice_form(payload, target)
    reply_counts = (counts if reply_form is payload and counts is not None else
                    lambda: wire_input_counts(reply_form, context)) if projected_input else None
    sized, shortfall, input_tokens, window = window_reply_candidate(
        reply_form, field, context, window, measured, helper=helper, nano=nano,
        input_counts=reply_counts, serving_window=serving_window)
    candidate = {**payload, field: sized[field]}
    if shortfall:
        request = _attempt_request(target, priced_for(candidate, context) if helper else candidate)
        error = LocalContextTooLargeError(
            f"the model's window of {int(window)} tokens leaves {int(window) - input_tokens} for the reply "
            f"after {input_tokens} exact input tokens, "
            f"below the floor of {min(payload[field], 8_192)}")
        error.refused_candidate = refused_candidate_facts(
            request, input_tokens=input_tokens, context_window_tokens=int(window))
        raise error
    return priced_for(candidate, context) if helper else candidate


def pages_fit(target: Dict[str, Any], payload: Dict[str, Any], *, whole: bool = False) -> bool:
    """Whether ``payload``, a local server's paged copy (``local_request_pages``), passes the check Main's admission makes
    of a candidate (``main_context_fit_refusal``): the window, less the reply's reserve at its floor and the clock line
    still to come, holds its input by the same count (an exact one where the candidate has it), with no estimate slack.
    Above the floor the reply is sized as the one notice's (``bound_reply_allowance``), the frames held by the
    estimate's slack, so they never turn a send the one notice's copy would make into a refusal; the fit priced the one
    notice, so no frame is ever paid by memory. ``whole``: the built-in model's copy, whose exact count leaves no slack,
    is checked with the whole reply ceiling the send would carry (its route's own reply limit applied) instead of the
    floor, by its calibrated estimate before it is counted, so a copy the frames would cost reply room is not counted
    twice. A Max I asked back takes no pages at all (``local_request_pages.pages_allowed``). Without a Main view, a
    known window or a reply field the paged copy stays."""
    from types import SimpleNamespace

    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS, NANO_MIN_HEADROOM_TOKENS
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.llm_helper_window import wire_reply_ceiling
    from ouroboros.response_limits import response_limit_for_target
    from ouroboros.send_clock import pending_line_tokens

    context = current_physical_attempt_context() or _helper_attempt_context(target, payload)
    field = next((key for key in ("max_completion_tokens", "max_tokens") if type(payload.get(key)) is int), None)
    window = context.capacity_total_tokens if context is not None else None
    if target.get("provider") == "local" and target.get("context_window_confirmed"):
        window = target.get("context_window_tokens") or window
    if context is None or field is None or not window:
        return True
    measured = _exact_local_measurement(target, payload)
    size = int(measured["input_tokens"]) if measured else math.ceil(
        bounded_prompt_tokens_for_payload(payload, 0) * float(context.measurement_density or 1.0))
    floor = wire_reply_ceiling(payload[field], response_limit_for_target(target), target, {}, context) if whole else min(
        NANO_MIN_HEADROOM_TOKENS if context.rendered_mode == "nano" else MAIN_REPLY_RESERVE_TOKENS, payload[field])
    reserve = main_context_response_reserve(SimpleNamespace(  # the admission's own reserve, at the reply's floor
        physical_context=context, max_completion_tokens=floor, working_reserve_tokens=0,
        provider=str(target.get("provider") or ""), candidate_measurement_kind="canonical_json_v1"))
    record = getattr(context, "window_record", None) if not measured else None
    room = record.input_room(reserve, under_way=True) if record is not None else None
    return (window - reserve if room is None else room) - size - pending_line_tokens() >= 0


def released_local_max_refusal(error: BaseException, prior_id: str | None, observed_ids: set[str]) -> bool:
    """The final Max predicate refused locally, and no other physical attempt in this call is unaccounted for."""
    if not (type(error) is PhysicalAttemptPreconditionFailed and getattr(error, "local_max_predicate_refused", False)
            and (attempt_id := error.attempt_id) and attempt_id != prior_id and observed_ids == {attempt_id}):
        return False
    capture = getattr(error, "physical_attempt_capture", None)  # never borrow the last capture
    return (isinstance(capture, PhysicalAttemptCapture) and capture.attempt_id == attempt_id
            and capture.state == "released" and not getattr(error, "route_caution_used", None)
            and set(getattr(error, "ledger_attempt_ids", ()) or ()).issubset(observed_ids))


def _candidate_before_dispatch(candidate: Dict[str, Any], request: AttemptRequest, *, prepare=None, exposure=None):
    """Close over the final candidate; adapter exposure facts describe it only in the seal."""
    predicate = current_physical_attempt_predicate()

    def _persist(reservation):
        raw = _canonical_candidate_bytes(candidate)
        context = _canonical_candidate_bytes({
            key: candidate[key] for key in CANDIDATE_CONTEXT_KEYS if key in candidate
        })
        identity = (
            hashlib.sha256(raw).hexdigest(), len(raw),
            hashlib.sha256(context).hexdigest(), len(context),
        )
        expected = (
            request.candidate_raw_sha256, request.candidate_raw_size_bytes,
            request.candidate_context_sha256, request.candidate_context_size_bytes,
        )
        if identity != expected:
            raise PhysicalAttemptPreparationFailed(
                "physical candidate changed before dispatch", attempt_id=reservation.attempt_id,
            )
        from ouroboros.context_timing import host_step
        from ouroboros.observability import persist_physical_candidate

        scope = current_usage_scope()
        task_id = str(scope.task_id if scope is not None else request.task_id)
        persisted = persist_physical_candidate(
            reservation.drive_root,
            task_id=task_id,
            attempt_id=reservation.attempt_id,
            candidate=candidate,
            candidate_facts={
                "candidate_raw_sha256": request.candidate_raw_sha256,
                "candidate_raw_size_bytes": request.candidate_raw_size_bytes,
                "candidate_context_sha256": request.candidate_context_sha256,
                "candidate_context_size_bytes": request.candidate_context_size_bytes,
                "candidate_measurement_kind": request.candidate_measurement_kind,
                "exposure_facts": exposure(candidate) if exposure is not None else None,
                "physical_context": asdict(request.physical_context) if request.physical_context is not None else None,
                "file_witness": getattr(request.physical_context, "base_prompt_source", None),  # the seal's check only
                "bible_witness": getattr(request.physical_context, "bible_source", None),
                "assembly_witnesses": getattr(request.physical_context, "assembly_witnesses", ()),
                "contribution_input": getattr(request.physical_context, "contribution_input", None),
                **(request.sealed_layout or {}),
            },
        )
        host_step("physical_candidate")
        # One frozen send copy and one durable pre-send record. Disk read-back
        # comparison is the explicit historical audit's work, not dispatch IO.
        if predicate is not None:
            try:
                accepted = predicate(request)
            except BaseException as exc:
                # Persistence already succeeded. Preserve the only durable link
                # even when the host predicate itself raises before returning.
                try:
                    exc.candidate_manifest_ref = persisted["manifest_ref"]
                except Exception:
                    pass
                raise
            if accepted is False:
                failure = PhysicalAttemptPreconditionFailed(
                    "physical candidate precondition rejected dispatch",
                    attempt_id=reservation.attempt_id,
                )
                failure.local_max_predicate_refused = getattr(request.physical_context, "rendered_mode", None) == "max"
                failure.candidate_manifest_ref = persisted["manifest_ref"]
                raise failure
        from ouroboros.physical_attempt_context import check_wire_admission

        try:
            check_wire_admission(request, candidate, reservation)
        except PhysicalAttemptPreconditionFailed as exc:
            exc.candidate_manifest_ref = persisted["manifest_ref"]
            raise
        if prepare is not None:
            prepare(reservation, canonical_bytes=raw, sha256=request.candidate_raw_sha256,
                    size_bytes=request.candidate_raw_size_bytes)
        tracker = physical_attempt_tracker()  # after admission; durable before mark_dispatched/send
        if tracker is not None:
            try:
                tracker(reservation)
            except BaseException as exc:
                exc.candidate_manifest_ref = persisted["manifest_ref"]
                raise
        return persisted["manifest_ref"]

    return _persist


def _execute_candidate(request: AttemptRequest, send: Any, before_dispatch: Any, *, extractor=None) -> Any:
    """Keep existing two-argument injected executors usable. A send that gave a local engine to a turn the owner
    awaits (``YieldedToOwnerTurn``, settled with no answer) goes again: the same prepared request as a new physical
    attempt behind that turn in the model's queue, past the same controls and its admission after a wait, spending no
    retry, backoff, cooldown or fallback. Never a strict send (``single_physical_send``), a yield the ledger did not
    settle (``attempt_end_known``: it stays open) or one whose worker's caller left (``caller_left``). A local one
    notice its server got holds its turn's form on that route (``local_request_pages.reached_form``)."""
    from ouroboros._usage_wait import caller_left, retry_presend
    from ouroboros.local_request_pages import reached_form
    sent, prepared = _deadline_checked_send(send, before_dispatch)
    while True:
        adopt_physical_attempt_capture(None)
        retry_presend(require_physical_dispatch_window, check=False)
        with reached_form(request):
            try:
                if "before_dispatch" not in inspect.signature(execute_physical_attempt).parameters:
                    return execute_physical_attempt(request, sent)
                return execute_physical_attempt(request, sent, before_dispatch=prepared,
                                                **({"extractor": extractor} if extractor is not None else {}))
            except YieldedToOwnerTurn as yielded:
                capture = vars(yielded).get("physical_attempt_capture")  # its own settlement, as the ledger recorded it
                if single_physical_send_active() or not attempt_end_known(capture, yielded) or caller_left():
                    raise


async def _execute_candidate_async(request: AttemptRequest, send: Any, before_dispatch: Any) -> Any:
    """``_execute_candidate`` for an async sender, the same repeat of a yielded send and the same form note."""
    from ouroboros._usage_wait import presend_off_loop, retry_presend
    from ouroboros.local_request_pages import reached_form
    sent, prepared = _deadline_checked_send(send, before_dispatch)
    while True:
        adopt_physical_attempt_capture(None)
        await presend_off_loop(retry_presend, require_physical_dispatch_window, check=False)
        with reached_form(request):
            try:
                if "before_dispatch" not in inspect.signature(execute_physical_attempt_async).parameters:
                    return await execute_physical_attempt_async(request, sent)
                return await execute_physical_attempt_async(request, sent, before_dispatch=prepared)
            except YieldedToOwnerTurn as yielded:
                capture = vars(yielded).get("physical_attempt_capture")  # its own settlement, as the ledger recorded it
                if single_physical_send_active() or not attempt_end_known(capture, yielded):
                    raise


def _deadline_checked_send(send: Any, before_dispatch: Any):
    def prepare(reservation):
        manifest = before_dispatch(reservation) if before_dispatch is not None else None
        try:
            from ouroboros._usage_wait import retry_presend
            retry_presend(require_physical_dispatch_window, check=False)
        except PhysicalDispatchInterrupted as exc:
            exc.candidate_manifest_ref = manifest
            raise
        return manifest

    def dispatch():
        require_physical_dispatch_window()
        return send()

    return dispatch, prepare


class _PayloadCachePolicyMixin:
    """Send-time cache policy on the fully assembled payload."""

    # Anthropic accepts at most four declared cache breakpoints per request.
    _MAX_CACHE_BREAKPOINTS = 4

    @staticmethod
    def _payload_cache_places(payload: Dict[str, Any]) -> List[Tuple[str, Dict[str, Any]]]:
        """Each block carrying a ``cache_control`` marker with the element it closes, in the real wire prefix
        order ``tools -> system -> messages`` — NOT the order arguments happen to arrive in. The element is named
        by its place: ``tools.<i>``, ``system.<block>`` (a leading system message's blocks too), ``messages.<i>`` for a
        mark on a message itself, ``messages.<i>.<block>`` on one of its blocks and ``messages.<i>.<block>.<k>``
        inside a result block (parallel results answer in one turn).

        Descends one level INTO a block's own ``content`` list: a direct-Anthropic
        ``tool_result`` block nests its blocks (``_anthropic_messages`` builds it from a
        ``role="tool"`` message whose content is a list), so the sealed transcript anchor
        (``context_fit.seal_task_transcript``) sits at ``messages[i].content[j].content[k]``.
        Missing it undercounts the cap and leaves that anchor out of TTL ordering exactly
        on the lane whose provider enforces both. ``tool_result`` is the only nested-content
        shape, and the descent is route-independent because no other payload nests."""
        found: List[Tuple[str, Dict[str, Any]]] = []
        for key in ("tools", "system", "messages"):
            part = payload.get(key)
            for at, item in enumerate(part if isinstance(part, list) else [part]):
                if not isinstance(item, dict):
                    continue
                place, content = f"{key}.{at}", item.get("content")
                leading = key == "messages" and at == 0 and item.get("role") == "system"
                if isinstance(item.get("cache_control"), dict):
                    found.append((place, item))
                if not isinstance(content, list) or is_replayed_native_content(content):
                    continue
                for index, block in enumerate(content):
                    if not isinstance(block, dict):
                        continue
                    nested, named = block.get("content"), f"system.{index}" if leading else f"{place}.{index}"
                    found.extend((name, holder) for name, holder in ((named, block), *(
                        (f"{named}.{k}", item) for k, item in enumerate(nested if isinstance(nested, list) else ())))
                        if isinstance(holder, dict) and isinstance(holder.get("cache_control"), dict))
        return found

    @staticmethod
    def _payload_cache_breakpoints(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
        """The marked blocks alone, in the same order (``_payload_cache_places``)."""
        return [holder for _place, holder in _PayloadCachePolicyMixin._payload_cache_places(payload)]

    def _normalize_payload_cache_ttl(
        self,
        target: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> Optional[str]:
        """Finalize cache policy on the FULLY ASSEMBLED payload; report its strongest TTL.

        The one point where tools, system and messages coexist, hence the single home for
        send-time cache policy (v6.77.0 — replaces two per-builder "mark the last tool"
        copies and restores the TTL ordering guard lost in 176567b BY CONSTRUCTION): a
        ``1h`` breakpoint promotes the earlier EXISTING breakpoints to ``1h`` (a longer TTL
        must precede a shorter one — 5m tools before 1h system is a hard 400) and never
        creates a marker on an earlier segment; a bare marker is the provider default and
        ranks as 5m; the ONLY marker it ever adds is on the last tool schema, and only when
        the tools segment carries none and fewer than four markers are already declared (a
        system message the person's own server is sent as one string declares the marks its
        blocks carried, ``wire_layout["system_cache_marks"]``, and under the cap below they keep
        their slots between the tool schemas and the messages, the first that asked for an hour,
        ``system_cache_first_1h``, promoting the kept marks as it would from its slot; the marks of the tool
        results that server is sent as strings, ``tool_cache_marks``, stand in their own slots with their own
        hours, ``_with_gone_tool_marks``). Google's own Chat endpoint never gets it: Google refuses it (#5269,
        ``request_wire_google``).
        A tool-free payload therefore stays uncached HERE, and system/messages never gain a
        marker they did not declare; a tool-free lane is cached only by DECLARING its stable
        prefix at the caller, as the review surfaces and the safety supervisor do via
        ``review_helpers.cached_prompt_blocks``; above the four-breakpoint cap the four EARLIEST
        (governance-prefix) markers are kept, the tail MARKERS — never content — are dropped
        and the reduction is disclosed in usage (rationale and the builder-side loud layer:
        ``docs/ARCHITECTURE.md``). Only this freshly assembled payload is normalized —
        never caller-owned messages/tools, the canonical transcript, or a route that cannot
        carry these markers (``_route_normalizes_cache_breakpoints``). "1h" wins over
        "default" so pricing bills the extended-tier write multiplier.

        The owner's global TTL (``config.resolve_prompt_cache_ttl``, owner decision
        2026-08-08 Q2=A) has its single API WIRE authority here — the one place that decides
        what every marker on this family actually ships as. It is not the only READER:
        ``review_helpers.cached_prompt_blocks(ttl=None)`` projects the same setting into
        the block it owns so a non-normalizing route still carries the owner's tier, and
        ``effort_evidence.session_prompt_cache_ttl_request`` negotiates ``promptCacheTtl``
        for native Claudexor sessions; on this family the finalizer would stamp that block
        to the same value anyway, so the readers cannot diverge on the wire
        (``config.resolve_prompt_cache_ttl`` names all). When the setting names an explicit tier
        ('5m'/'1h') it is stamped onto EVERY existing breakpoint of this family —
        including caller-declared review/safety prefixes, which is what makes it an
        HONEST override rather than a floor — before the promotion rule runs, so
        ordering stays legal by construction (the 176567b every-call-400 class).
        'default' keeps the pre-setting behavior byte-for-byte: bare markers stay bare
        and a caller-declared ttl stands. It never CREATES a marker (the d32f703d
        empty-block 400 class), and other wire formats are untouched (the v5.30.0
        Gemini ttl-field class); a compatible server that refuses the ``ttl`` this
        family carries is answered by request-wire recovery (``cache_control.ttl``).
        """
        breakpoints = self._payload_cache_breakpoints(payload)
        note: Optional[Dict[str, Any]] = None
        if _route_normalizes_cache_breakpoints(target):
            tools = payload.get("tools") if isinstance(payload.get("tools"), list) else []
            google = target.get("provider") == "openai-compatible" and google_chat_endpoint(target.get("base_url"))
            joined = int((target.get("wire_layout") or {}).get("system_cache_marks") or 0)  # gone with the list
            gone = (target.get("wire_layout") or {}).get("tool_cache_marks") or []  # local tool rows' marks (#4691)
            breakpoints = _with_gone_tool_marks(payload, breakpoints, gone)
            if not google and len(breakpoints) + joined < self._MAX_CACHE_BREAKPOINTS and not any(
                isinstance(t, dict) and isinstance(t.get("cache_control"), dict) for t in tools
            ):
                for tool in reversed(tools):
                    # Schema entries only — skips an appended openrouter:web_search tool.
                    if isinstance(tool, dict) and (
                        isinstance(tool.get("function"), dict)
                        or tool.get("input_schema") is not None
                    ):
                        tool["cache_control"] = {"type": "ephemeral"}
                        breakpoints = _with_gone_tool_marks(payload, self._payload_cache_breakpoints(payload), gone)
                        break
            declared = len(breakpoints)
            tool_marks = len(self._payload_cache_breakpoints({"tools": tools}))  # first; the joined marks next
            kept_joined = min(joined, max(0, self._MAX_CACHE_BREAKPOINTS - tool_marks))
            cap = self._MAX_CACHE_BREAKPOINTS - kept_joined
            if declared > cap:
                for holder in breakpoints[cap:]:
                    holder.pop("cache_control", None)
                breakpoints = breakpoints[:cap]
                note = {"declared": declared, "kept": len(breakpoints),
                        "dropped": declared - len(breakpoints)}
            from ouroboros.config import resolve_prompt_cache_ttl

            global_ttl = resolve_prompt_cache_ttl()
            if global_ttl in _VALID_CACHE_TTLS:
                for holder in breakpoints:
                    holder["cache_control"]["ttl"] = global_ttl
            hour = (target.get("wire_layout") or {}).get("system_cache_first_1h")  # a kept joined mark's own tier
            if any(str(b["cache_control"].get("ttl") or "") == "1h" for b in breakpoints) or (
                    global_ttl not in _VALID_CACHE_TTLS and type(hour) is int and 0 <= hour < kept_joined):
                for holder in breakpoints:
                    holder["cache_control"]["ttl"] = "1h"
            from ouroboros.qwencloud import qwencloud_drops_cache_ttl

            if is_hopscotch_target(target):
                for holder in breakpoints:  # its platform keys refuse an hour (``ouroboros.hopscotch``)
                    if holder["cache_control"].get("ttl") == "1h":
                        holder["cache_control"]["ttl"] = "5m"
            if qwencloud_drops_cache_ttl(target):
                for holder in breakpoints:  # QwenCloud lists ``ttl`` for a few models; the rest get its bare 5-minute marker
                    holder["cache_control"].pop("ttl", None)
        if not hasattr(self, "_cache_breakpoint_tls"):
            self._cache_breakpoint_tls = threading.local()
        self._cache_breakpoint_tls.pending = note
        # Report the strongest APPLIED TTL — the value that flows into usage metadata
        # (llm_usage/llm_round events) and prices the write tier. Readers consume this
        # recorded fact; nothing re-derives an "effective TTL" from the route. Read from
        # the marks the wire carries, never a gone tool result's stand-in (``_with_gone_tool_marks``).
        return _applied_payload_cache_ttl(payload)

    def _stage_reasoning_pin_disclosure(self, candidate: Dict[str, Any]) -> None:
        """Stage the pin fact on send SUCCESS so it describes the TERMINAL sent
        candidate (the recovery ladder can strip and unpin). Only a wire
        ``allow_fallbacks=false`` over a genuinely sealed transcript reports; an
        owner ``repro`` pin on a portable transcript is never laundered in."""
        from ouroboros.reasoning_artifacts import (
            _REASONING_PIN_CVAR,
            sealed_reasoning_pin_fact,
        )

        extra_body = candidate.get("extra_body")
        provider = extra_body.get("provider") if isinstance(extra_body, dict) else None
        pinned = isinstance(provider, dict) and provider.get("allow_fallbacks") is False
        _REASONING_PIN_CVAR.set(sealed_reasoning_pin_fact(
            candidate.get("messages") or [], candidate.get("model"),
        ) if pinned else None)

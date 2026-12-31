"""This conversation's own window facts: its size anchor, its accepted floor and its refused sizes.

Main measures every candidate on the conversation it belongs to. The last request a model
accepted in this task gives the provider-reported input U, the estimator count B of the bytes
it was sent and the estimate P of the transcript they were prepared from (a captioned image
differs); the next candidate is ``U + (P' - P) * U / B``. Before this task has an
anchor, ``context_fit`` uses fresh exact-route/model/view evidence only at comparable raw input size;
otherwise it stays cold (a 97k helper must not calibrate a 900k task), except that a cold local route's instance
first counts a fresh ordinary owner-Nano start's own request (``context_measurement.cold_start_witness``), a fact of that
start alone that its plan carries to its own send of the request it measured; only a send's count is filed as density (below). The largest
input a route accepted here is a lower bound for planning, never evidence of reply room. A size refusal clears predicted free room; only room below an accepted input
remains a lower bound. All live in the task's usage, so a working checkpoint keeps
them; a new execution has no task anchor. Data and arithmetic only; the loop records them.
A refused request's own density sizes only its recovery; dated measurements retain it, but it is not learned.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS, REFUSED_RETRY_ROOM_TOKENS
from ouroboros.context_fit import reclaim_low_water_margin

#: This conversation's own size anchors (model key -> its last accepted request) and accepted-input floors in
#: the task's usage (both survive a working checkpoint; a new execution starts without them). Each model keeps
#: its own anchor: a fallback's acceptance never erases the primary's, so a return to it stays measured.
INPUT_ANCHOR_KEY = "_context_input_anchor"
ACCEPTED_INPUTS_KEY = "_context_accepted_inputs"
REFUSED_INPUTS_KEY = "_context_refused_inputs"  # model key -> the smallest estimate it refused in this task
REFUSED_MODELS_KEY = "_context_refused_models"  # {"round", "models"}: who refused that round a request without a number
ANCHOR_ESTIMATOR_VERSION = 2  # v2: canonical P projects wire reasoning once (matches B)


@dataclass(frozen=True)
class InputAnchor:
    """The last request this model accepted in this conversation.

    ``input_tokens`` (U) is the provider-reported input of that request, ``estimate_tokens`` (B) the fit
    estimator's count of the bytes it was sent (prepared images, clock line and wire form included),
    ``transcript_tokens`` (P) the round's estimate of the transcript they were prepared from (None: B).
    ``U / B`` prices any final candidate; the next transcript measures ``U + (P' - P) * U / B``, a rebind's
    view too (``view_terms``): nothing is borrowed from another conversation, whose composition and size
    differ. ``rewritten`` says the transcript was rewritten since (a fold, a recovery pass): the same
    arithmetic, less sure.
    """

    input_tokens: int
    estimate_tokens: int
    round: int
    rewritten: bool = False
    transcript_tokens: Optional[int] = None

    @property
    def density(self) -> float:
        return self.input_tokens / self.estimate_tokens

    def measure(self, transcript_tokens: int) -> int:
        """``U + (P' - P) * U / B`` rounded up, exactly: U carried with the transcript's growth since."""
        since = (self.transcript_tokens or self.estimate_tokens) - int(transcript_tokens)
        return max(0, self.input_tokens - since * self.input_tokens // self.estimate_tokens)

    def view_terms(self, transcript_tokens: int) -> Tuple[float, int]:
        """Physical density and prepared-input estimate for a rebind's existing measurement seam.

        Preparation contributes the signed offset B - P; each removed transcript token still saves U / B.
        This gives the same affine estimate as ``measure`` for kept and narrowed views, without inventing a
        different tokenizer density when preparation removes an image or shortens its caption.
        """
        prepared = int(transcript_tokens) + self.estimate_tokens - (self.transcript_tokens or self.estimate_tokens)
        return self.density, max(0, prepared)

    def measure_prepared(self, prepared_tokens: int) -> int:
        """Price a prepared estimate without reversing an already rounded physical count."""
        return self.measure(prepared_tokens + (self.transcript_tokens or self.estimate_tokens) - self.estimate_tokens)


def _anchor_model_key(plan: Any) -> str:
    from ouroboros.provider_models import normalize_model_identity
    from ouroboros.context_window import observation_scope

    key = (f"{str(getattr(plan, 'provider', '') or '').strip().lower()}|"
            f"{normalize_model_identity(str(getattr(plan, 'model', '') or '').strip())}|"
            f"{observation_scope(plan)}")
    tokenizer = getattr(plan, "density_scope", "")
    return f"{key}|{tokenizer}" if tokenizer else key


def _counts_only(plan: Any) -> bool:
    """An engine route whose source names no account (Claude Code): its confirmed replies count this conversation's bytes
    on their own tokenizer and witness no window, so neither an accepted floor nor an account's row comes of them."""
    from ouroboros.response_limits import claude_code_route

    return (not getattr(plan, "window_witness_bound", True) and getattr(plan, "provider", "") == "claudexor"
            and bool(getattr(plan, "density_scope", "")) and claude_code_route(getattr(plan, "model", ""), False))


def record_input_anchor(usage: Dict[str, Any], plan: Any, *, round_idx: int, rewrite_epoch: int = 0,
                        estimate_tokens: Optional[int], candidate: Any = None, start_price: Any = None) -> Any:
    """Make the Main request just accepted this conversation's size anchor and raise its accepted floor.

    U is the adapter-normalized input of the settled response (``_last_round_cache_usage``), B
    (``estimate_tokens``) the fit estimator's count of the bytes that response's own ledger receipt names:
    the candidate the admission measured, so a caption or withheld image counts once. P is the round's
    estimate of the transcript (``_context_raw_input_tokens``). A response another model served, an input
    total whose cache semantics are unknown, a gateway total that counts the cache read twice, a count an
    order of magnitude away from the raw estimate of the same bytes, or a missing count or B
    leaves the previous anchor and floor as they were: unknown stays unknown. Of a Claude Code launch U is its first
    response's own count (``density_input_tokens``), never the launch's total, and it moves no floor (``_counts_only``).
    Return the same plan unless an answered native receipt changes its tokenizer scope. The view and
    load policy stay; the next fit reads only that scope's anchor and never an old private count.
    """
    from ouroboros.capability_evidence import _CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS, gateway_double_counted_cache

    if plan is None or usage.get("_model_substitutions"):
        return plan
    from ouroboros.context_window import observation_scope, observed_plan, record_observation, record_start_answer
    record_start_answer(usage, candidate, round_idx)  # raw candidate evidence needs no provider usage
    next_plan, observed = plan, getattr(candidate, "density_scope", None)
    plan = observed_plan(plan, usage, candidate)
    if plan is None or not getattr(plan, "window_witness_bound", True):
        if not _counts_only(next_plan) or observed != next_plan.density_scope:
            return next_plan
        plan = next_plan
    if getattr(plan, "provider", "") == "local" and observed is not None:
        # A new launch or a lost binding retires the old count even if the reply names no tokens.
        if not observed or observed != getattr(plan, "density_scope", ""):
            plan = next_plan = replace(plan, density_scope=observed, cold_sample=None, start_index_forms=None)
        if not observed:
            return next_plan
    last = usage.get("_last_round_cache_usage") or {}
    planned, tokenizer = getattr(plan, "density_scope", ""), observed or ""
    scope, statement = observation_scope(plan), last.get("ollama_load_statement")
    pair = statement if isinstance(statement, (list, tuple)) and len(statement) == 2 else ()
    if statement is not None and not (pair and scope and pair[0] == scope):
        return next_plan  # neither tokenizer nor window belongs to this route
    native_receipt = bool(pair and getattr(candidate, "state", "") in {"settled", "dispatched"})
    if native_receipt and tokenizer != planned:
        plan = next_plan = replace(plan, density_scope=tokenizer, cold_sample=None)
        planned = tokenizer
    real = last.get("density_input_tokens") if _counts_only(plan) else last.get("density_input_tokens", last.get("prompt_tokens"))
    estimate = estimate_tokens
    transcript = usage.get("_context_raw_input_tokens")
    if not isinstance(real, int) or not isinstance(estimate, int) or real <= 0 or estimate <= 0:
        return next_plan
    if not estimate / 10 <= real <= estimate * 10:
        return next_plan  # an order of magnitude off the same bytes is no input total of this request (a delta, a stub)
    provider = str(last.get("provider") or getattr(plan, "provider", "") or "").strip().lower()
    cache_bearing = bool(last.get("cached_tokens") or last.get("cache_write_tokens"))
    if cache_bearing and provider not in _CACHE_INCLUSIVE_PROMPT_TOKEN_PROVIDERS:
        return next_plan
    capacity = last.get("capacity_input_tokens")
    if capacity is not None and (type(capacity) is not int or capacity < 0):
        return next_plan
    if capacity is None and gateway_double_counted_cache(real, int(last.get("cached_tokens") or 0)):
        return next_plan  # twice the real input would double every estimate and lift the floor above the window for good
    key = _anchor_model_key(plan)
    compatible = tokenizer == planned if planned else not native_receipt
    if compatible:  # a native reply with no selection keeps its counts but cannot anchor an unbound tag
        anchors = usage.get(INPUT_ANCHOR_KEY)
        anchors = dict(anchors) if isinstance(anchors, dict) and "model" not in anchors else {}
        anchors[key] = {"input_tokens": real, "estimate_tokens": estimate, "round": int(round_idx),
                        "rewrite_epoch": int(rewrite_epoch), "estimator_version": ANCHOR_ESTIMATOR_VERSION,
                        **({"transcript_tokens": transcript} if isinstance(transcript, int) and transcript > 0 else {})}
        usage[INPUT_ANCHOR_KEY] = anchors
    accepted = real if capacity is None else min(real, capacity)
    # A native send carries the load statement it was dispatched under (``llm_ollama_policy.load_statement``): its
    # acceptance is capacity only for that load. This task's floor is kept under that statement's order and read
    # under the order current at a fit (``main_input_anchor``), and ``record_observation``'s conditional write drops
    # the durable row once a newer statement was published, as ``record_refusal`` binds a refusal to its dispatch.
    # A statement without a number (the read lost to a newer one, the store was busy) binds neither.
    # The answer, its paid usage and any density witness stay recorded either way.
    # No statement at all is an ordinary provider's: floor and row are written as before.
    order = pair[1] if pair and type(pair[1]) is int else None
    witness = getattr(plan, "window_witness_bound", True) and (statement is None or order is not None)
    if witness:
        floors, slot = usage.setdefault(ACCEPTED_INPUTS_KEY, {}), key if statement is None else f"{key}|{order}"
        floors[slot] = max(int(floors.get(slot) or 0), accepted)
    if getattr(plan, "route_fp", ""):
        from ouroboros.capability_evidence import canonical_evidence_root, record_token_density, MAIN_DENSITY_BASIS
        from ouroboros.density_identity import section_scope
        from ouroboros.provider_models import normalize_model_identity
        root = canonical_evidence_root()
        # Only this accepted wire may teach the next local start. A rounded usage count is not its exact price.
        carried = start_price if provider == "local" and getattr(candidate, "prompt_tokens_exact", None) == real else None
        if witness:
            record_observation(root, scope, accepted=accepted, kind="input",
                               reserve=int(usage.get("_context_response_reserve_tokens", plan.output_reserve_tokens) or 0),
                               transmitted=int(getattr(candidate, "max_completion_tokens", 0)  # what was sent, else planned
                                               or usage.get("_context_reply_allowance_tokens") or 0),
                               read_sequence=order)
        record_token_density(root, normalize_model_identity(plan.model), prompt_chars=estimate * 4,
                             prompt_tokens=real, route_fp=plan.route_fp if tokenizer == planned or (carried and not tokenizer) else "", basis=MAIN_DENSITY_BASIS,
                             view_kind=getattr(plan, "view_kind", ""),
                             tokenizer=tokenizer or section_scope(carried),
                             **({"local_start": carried} if carried else {}))
    return next_plan


def main_input_anchor(usage: Optional[Mapping[str, Any]], plan: Any, *,
                      rewrite_epoch: Optional[int] = None) -> Tuple[Optional[InputAnchor], Optional[int]]:
    """``(anchor, accepted floor)`` of ``plan``'s model in this conversation, or ``(None, None)``.

    A different model or provider (a fallback, an owner switch) has no anchor here; an account or server
    rotation has its own route fingerprint and inherits neither anchor nor floor. ``rewrite_epoch`` is the slot's current count of
    sanctioned rewrites (``transcript_prefix.rewrite_epoch``); None treats the view as rewritten. On a native load
    the floor is the largest input accepted under the runner's current statement (``context_window.load_order``): an
    answer of an earlier load, or one that names none, still anchors the estimate and floors nothing.
    """
    if not isinstance(usage, Mapping) or plan is None or not (
            getattr(plan, "window_witness_bound", True) or _counts_only(plan)):
        return None, None
    if getattr(plan, "provider", "") == "local" and getattr(plan, "density_scope", None) == "":
        return None, None  # do not revive a legacy unscoped anchor on a same-port restart
    from ouroboros.context_window import load_order

    key, order = _anchor_model_key(plan), load_order(plan)
    floor = (usage.get(ACCEPTED_INPUTS_KEY) or {}).get(key if order is None else f"{key}|{order}")
    anchors = usage.get(INPUT_ANCHOR_KEY)
    row = anchors.get(key) if isinstance(anchors, Mapping) else None
    anchor = None
    if isinstance(row, Mapping):
        stale_p = ("transcript_tokens" in row
                   and int(row.get("estimator_version") or 1) != ANCHOR_ESTIMATOR_VERSION)
        anchor = InputAnchor(
            input_tokens=int(row["input_tokens"]), estimate_tokens=int(row["estimate_tokens"]),
            round=int(row.get("round") or 0),
            rewritten=stale_p or rewrite_epoch is None or int(row.get("rewrite_epoch") or 0) != rewrite_epoch,
            transcript_tokens=int(row["estimate_tokens"] if stale_p else (row.get("transcript_tokens") or row["estimate_tokens"])),
        )
    return anchor, (int(floor) if floor and not _counts_only(plan) else None)


def sent_reply_tokens(candidate: Any) -> int:
    """The numeric reply field ``candidate`` carried to its provider: none from Claudexor, whose engine takes no output
    field (its logical reserve rides only the receipt, ``llm_claudexor._accounted_request``)."""
    return 0 if getattr(candidate, "provider", "") == "claudexor" else int(getattr(candidate, "max_completion_tokens", 0) or 0)


def reserve_retry_smaller(failed: Any, request: Any) -> bool:
    """Whether ``request`` resends a refused reply raised past the Main reserve at most at it (#4392) as a strictly
    smaller whole request although its view also carries the host's report of that refusal: the view grew by fewer
    bytes than the reply fell in tokens, and a token spans at least one byte."""
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS

    sent, asked = sent_reply_tokens(failed), sent_reply_tokens(request)
    grown = int(request.candidate_context_size_bytes or 0) - int(failed.candidate_context_size_bytes or 0)
    return 0 < asked <= MAIN_REPLY_RESERVE_TOKENS < sent and grown < sent - asked


def retry_smaller(failed: Any, request: Any, *, exact: bool = False, one_notice: bool = False) -> bool:
    """Whether ``request`` is strictly smaller than the refused ``failed`` candidate it retries: in bytes, or, with
    ``exact`` (a start whose work went to its exact source, #4528 r14), in the tokens one serving instance counted for
    both on one route against one window. A route and a window do not prove one instance (Astra r14: a server
    restarted on the same port with another model keeps both), so tokens decide only where both counts name the same
    verified instance (``llm_local``'s ``local-instance:<pid>``); bytes decide everywhere else. A pointer to a dense
    input beside memory written in more bytes per token can be the larger in bytes and the smaller in tokens (Astra
    r13: Chinese note summaries, the whole index refused at 232 014 > 223 559 bytes for 63 510 < 72 028 tokens); the
    send's own admission still binds the retry. In size recovery's own comparison (``one_notice``) a refused paged
    copy's one notice is its smaller copy too (``local_request_pages.one_notice_of``): the same view without its
    frames, whatever its bytes; an exhausted reply's goes by bytes."""
    from ouroboros.local_request_pages import one_notice_of

    was, now = _exact_count(failed), _exact_count(request)
    if exact and None not in (*was, *now) and was[1:] == now[1:]:
        return now[0] < was[0]
    return int(request.candidate_context_size_bytes) < int(failed.candidate_context_size_bytes) or (
        one_notice and one_notice_of(failed, request))


def _exact_count(candidate: Any) -> Tuple[Optional[int], Optional[int], Optional[str], Optional[str]]:
    """``(input tokens, window, route, instance)`` the serving instance counted for ``candidate``: a pre-dispatch
    refusal's facts (``llm_attempt.refused_candidate_facts``, its ``counting_instance``) or a sealed request's own (its
    physical context's dispatch witness); None where nothing was counted or no instance was verified."""
    physical = getattr(candidate, "physical_context", None)
    route = getattr(physical, "route_fp", None)
    instance = getattr(candidate, "counting_instance", None) or getattr(physical, "dispatch_account", None) or None
    if getattr(candidate, "input_tokens", None) is not None:
        return candidate.input_tokens, getattr(candidate, "context_window_tokens", None), route, instance
    return (getattr(candidate, "prompt_tokens_exact", None), getattr(candidate, "context_window_tokens_exact", None),
            route, instance)


def record_refused_input(usage: Dict[str, Any], plan: Any, estimate_tokens: int, *, measured: bool = False,
                         candidate: Any = None, round_id: str = "") -> None:
    """Remember the smallest input estimate ``plan``'s model refused by size in this task.

    A measured, numberless text Chat refusal informs only a future start's composition (at its own raw size).
    Otherwise ``measured`` permits the existing window observation, exact local counts included.
    Confirmation of a declared total, numeric provider limits and task-local recovery are independent. A request whose
    numeric reply was raised past the Main reserve leaves no refused input here: that reply may alone have been refused.
    Nor does one whose input Claude Code counted: it counts only an input it took, and lost the reply it had begun."""
    from ouroboros.size_refusal import for_usage

    if plan is None or int(estimate_tokens or 0) <= 0 or (
            unsaid_limit(plan) and (fact := for_usage(usage)).requested and not fact.window):
        return
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.context_window import observed_plan, planned_chat, record_refusal, record_start_refusal

    record_start_refusal(usage, candidate, round_id)
    if planned_chat(candidate) and observed_plan(plan, usage, candidate) is None:
        return  # the failed round can still retry; the old route did not refuse this request
    exact = getattr(candidate, "context_window_tokens", None) and getattr(candidate, "input_tokens", None)
    record_refusal(usage, plan, refused_input=int(estimate_tokens) if measured else 0,
                   basis="exact_local_count" if exact else "anchored_estimate", candidate=candidate, round_id=round_id)
    if sent_reply_tokens(candidate) > MAIN_REPLY_RESERVE_TOKENS:
        return
    refused = usage.setdefault(REFUSED_INPUTS_KEY, {})
    key = _anchor_model_key(plan)
    refused[key] = min(int(refused.get(key) or estimate_tokens), int(estimate_tokens))


def refused_input(usage: Optional[Mapping[str, Any]], plan: Any) -> Optional[int]:
    """The smallest estimate ``plan``'s model refused here, or None."""
    if not isinstance(usage, Mapping) or plan is None:
        return None
    value = (usage.get(REFUSED_INPUTS_KEY) or {}).get(_anchor_model_key(plan))
    return int(value) if value else None


def refused_request_density(usage: Optional[Mapping[str, Any]], refused: Any, measurement: Any) -> Optional[float]:
    """Tokens per estimator token of the request just refused by size, or None.

    The provider's own stated input of that request (``_last_llm_provider_message``, stamped for this very
    failure) over the fit estimator's count of the bytes the same attempt sent (its capture's
    ``prompt_tokens_bounded_estimate``: the pair the dispatch-usage witness reads for an accepted request); or,
    for the built-in lane's refusal before dispatch, its confirmed ``local-instance:`` count of a text request of a
    Main view over that request's estimate (``llm_attempt.refused_candidate_facts``), refused in this round.
    A bare total, a refusal stating no count, any other pre-dispatch candidate, a capture without that count, or a
    route the round's ``measurement`` no longer measures (a rebind) measures nothing. Recovery receipts label it
    as refused input; it lives in the round's ``refused_density`` for the current recovery pass
    (``loop_model_call``), is never written to disk, and becomes neither an accepted anchor nor learned density.
    """
    from ouroboros.size_refusal import for_usage
    fact = for_usage(usage)
    stated = fact.requested if fact.units == "tokens" else 0
    estimate = int(getattr(refused, "prompt_tokens_bounded_estimate", 0) or 0)
    physical = getattr(refused, "physical_context", None)
    counted_estimate = int(getattr(refused, "counted_input_estimate_tokens", 0) or 0)
    if (counted_estimate > 0 and getattr(refused, "refused_before_dispatch", False)
            and getattr(physical, "round_id", "")
            and physical.round_id == getattr(measurement, "round_id", None)):
        stated = int(getattr(refused, "input_tokens", 0) or 0)
        estimate = counted_estimate
    if stated <= 0 or estimate <= 0:
        return None
    sent = getattr(getattr(refused, "physical_context", None), "route_fp", None)
    return stated / estimate if sent and sent == getattr(measurement, "route_fp", None) else None


def _refused_candidate(facts: Dict[str, Any]) -> Any:
    """A pre-dispatch size refusal/prediction as this round's own comparison candidate."""
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    physical = facts.get("physical_context")
    return SimpleNamespace(**{**facts, "physical_context": PhysicalAttemptContext(**physical) if physical else None,
                              "refused_before_dispatch": True})


def _failed_capture_is_comparable(capture: Any) -> bool:
    return bool(
        capture is not None
        and (getattr(capture, "state", None) in {"dispatched", "settled", "unresolved"}
             or getattr(capture, "refused_before_dispatch", False))
        and capture.candidate_measurement_kind == "canonical_json_v1"
        and capture.candidate_raw_sha256
        and capture.candidate_context_size_bytes is not None
        and capture.physical_context is not None
    )


def _strict_context_shrink_predicate(failed: Any, *, same_round: bool = True, moved: bool = False,
                                     exact: bool = False) -> Callable[[Any], bool]:
    """Admit only a strictly smaller candidate of the same provider/model, or a refused raised reply resent at the reserve.
    ``moved``: a start whose work went to its exact source; no failed reply ceiling, and its exact tokens where counted.
    ``exact``: its exact tokens where counted, the failed reply ceiling kept (a refreshed whole input, Astra r28).

    Size recovery also binds the round. Output recovery may carry its exact
    comparison with an unsent prepared view in the saved task across rounds.

    The account vetoes no retry: a same-model Auto rotation seen on the refusal cannot veto it
    semantically, and a local instance only picks tokens or bytes (``retry_smaller``). Its fresh
    capacity still binds the retry physically: the dispatcher rebinds the plan to the observed
    route, and the retry is measured and sent under that route's own ``physical_context``.
    """
    def predicate(request: Any) -> bool:
        return bool(
            request.candidate_measurement_kind == "canonical_json_v1"
            and request.provider == failed.provider
            and request.model == failed.model
            and (moved or request.max_completion_tokens <= failed.max_completion_tokens)  # the failed allowance
            and (not same_round or None not in (request.physical_context, failed.physical_context)
                 and request.physical_context.round_id == failed.physical_context.round_id)
            and request.candidate_raw_sha256 != failed.candidate_raw_sha256
            and request.candidate_context_size_bytes is not None
            and (retry_smaller(failed, request, exact=moved or exact, one_notice=same_round)
                 or same_round and reserve_retry_smaller(failed, request))  # may carry the host's report of the refusal
        )

    return predicate


def reservation_refusal(usage: Optional[Mapping[str, Any]], refused: Any, measurement: Any) -> bool:
    """A provider called the request ``measurement`` sized too large (``request_too_large``), and that request went out
    inside the reply reservation of a stated total nothing has proved (``probes_reply_reservation``).

    Only the favourable reading admitted it, so the refusal is that total's own, whatever its words (owner, 30 Sep
    2026: the host sends once and records the provider's answer). ``refused`` is the attempt the provider refused: an
    attempt of another route (a wait moved the call there) measures nothing here, so its true output cap stays one."""
    sent = getattr(getattr(refused, "physical_context", None), "route_fp", None)
    return bool(str((usage or {}).get("_last_llm_error_kind") or "") == "request_too_large" and measurement is not None
                and measurement.probes_reply_reservation and sent and sent == getattr(measurement, "route_fp", None))


def cited_limit_refusal(usage: Dict[str, Any], refused: Any, measurement: Any, plan: Any) -> bool:
    """A client refusal no typed code explained (``untyped``) cites a number equal to a token limit declared for
    this route (``context_budget.cited_declared_limit``): recognition by number, stamped on the answer.

    The declarations are the window record's own (including its separate serving-window statement),
    then the endpoint catalogue's for this model id (``pricing.declared_token_limits``). The matched one says what
    the number limits: an input cap, or a total that holds the reply. It may size this round's pass and teaches
    nothing (``context_window.UNTAUGHT_BASES``)."""
    from ouroboros.context_budget import cited_declared_limit

    answer = usage.get("_last_llm_provider_answer") or {}
    sent = getattr(getattr(refused, "physical_context", None), "route_fp", None)
    if not answer.get("untyped") or measurement is None or not sent or sent != getattr(measurement, "route_fp", None):
        return False
    from ouroboros.pricing import declared_token_limits

    record = getattr(plan, "window_record", None)
    cited = cited_declared_limit(  # every layer of the same attempt, earlier upstream attempts included
        answer.get("said") or (), int(getattr(refused, "max_completion_tokens", 0) or measurement.reply_allowance_tokens or 0),
        {limit.tokens: (limit.kind, f"the window record ({limit.source})")
         for limit in ((*record.declared, record.contradicted_by) if record else ()) if limit},
        lambda: declared_token_limits(str(getattr(plan, "provider", "") or ""), str(getattr(plan, "model", "") or "")))
    if cited is None:
        return False
    number, (kind, source), speaker, sentence = cited
    usage["_last_llm_provider_message"] = sentence
    usage["_last_llm_provider_answer"] = {**answer, "speaker": speaker, "sentence": sentence, "untyped": False,
                                          "basis": "number_equals_declared", "limit": number, "limit_kind": kind,
                                          "declaration": source}
    return True


def own_size_refusal(ctx: Any, failed: Any, measurement: Any, sized: bool = False) -> bool:
    """Name the ``failed`` attempt a size refusal where its own words, on the request ``measurement`` sized, say so: the
    stated total's own refusal in a size's words, which stays one through the round's retries (``sized``), or a cited limit."""
    usage = ctx.accumulated_usage
    own = reservation_refusal(usage, failed, measurement) or sized and usage.get("_last_llm_error_kind") == "request_too_large"
    if own or cited_limit_refusal(usage, failed, measurement, ctx.context_fit_plan):
        usage["_last_llm_error_kind"] = "context_overflow"
    return sized or own


def measured_units(refused_density: Optional[float], measurement: Any,
                   *tokens: Optional[int]) -> Tuple[Optional[int], ...]:
    """``tokens`` the refused request's own density counts, in the units ``measurement`` counts; None stays unknown."""
    scale = measurement.measurement_density / refused_density if refused_density else 1.0
    return tuple(None if value is None else math.ceil(value * scale) if refused_density else int(value)
                 for value in tokens)


def admission_price(plan: Any, raw_input: int, *, anchor: Optional[InputAnchor] = None,
                    refused_density: Optional[float] = None, reasoning_effort: str = "") -> Tuple[Any, float, str, Any]:
    """``(price, density, basis, anchor used)`` at which ``context_measurement.measure_main_fit`` admits a request of
    ``raw_input`` estimated tokens: an estimator window raw; a refusal's own density while its passes size it; else this
    conversation's anchor (it carries its accepted U, so a send's image preparation stays counted, never priced twice);
    else the route's witness or start count at that size (``start_density``: another size can read another band)."""
    from ouroboros.capability_evidence import canonical_evidence_root
    from ouroboros.context_measurement import start_density

    estimator = plan.window_basis == "estimator"
    used = anchor if not estimator and not refused_density else None
    density, basis = ((1.0, "cold_estimate") if estimator else
                      (float(refused_density), "refused_input") if refused_density else
                      (float(used.density), "fresh_route_usage") if used is not None else
                      start_density(canonical_evidence_root(), plan.route_fp, plan.model,  # its own count
                                    plan.view_kind, raw_input, getattr(plan, "cold_sample", None), reasoning_effort,
                                    tokenizer=getattr(plan, "density_scope", "")))
    return (used.measure if used is not None else lambda raw: math.ceil(raw * density)), density, basis, used


#: The acting route's round needing size recovery (``context_renewal`` reads it).
CONTEXT_REFUSAL_ROUND_KEY = "_context_refusal_round"


def lapse_round_refusal(ctx: Any, cost: Any) -> Tuple[Any, Any, str]:
    """A round's own call that failed without a size refusal of its own, a redial of the same round included: an
    earlier call's no longer lets the round renew or point (``context_renewal.renew_after_refusal``,
    ``context_input_selection.project_start_input``). A configured route's trial (``fallback_source``) keeps the
    round's own refusal its walk follows. The round call's failure, as ``loop_model_call._call_round_model_once``
    returns it."""
    if getattr(ctx, "fallback_source", None) is None:
        ctx.accumulated_usage.pop(CONTEXT_REFUSAL_ROUND_KEY, None)
    return None, cost, ctx.active_context_mode


def _route_fit_key(key: str) -> bool:
    """Route-fit state a failed candidate's walk must not leave behind. The conversation's per-model
    facts (anchors, accepted floors, refused sizes, the round's refusals) and the latest size refusal are evidence, not
    route state.
    Renewal authority belongs to the restored route, not an unadopted candidate."""
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY

    return key.startswith("_context_") and key not in {
        INPUT_ANCHOR_KEY, ACCEPTED_INPUTS_KEY, REFUSED_INPUTS_KEY, REFUSED_MODELS_KEY, SIZE_REFUSAL_KEY}


def _snapshot_context_fit_usage(usage: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in usage.items() if _route_fit_key(key)}


def _restore_context_fit_usage(
    usage: Dict[str, Any],
    snapshot: Dict[str, Any],
) -> None:
    for key in tuple(usage):
        if _route_fit_key(key):
            usage.pop(key, None)
    usage.update(snapshot)


def unsaid_limit(plan: Any, record: Any = None) -> int:
    """The largest input Claude Code takes, where its size refusal names no number: the window it stated of this login
    (``record``), else its documented maximum or the smaller one my human set or confirmed; 0 for every other route. It
    counts the input alone: one that nearly fills the stated window is still answered."""
    from ouroboros.capability_evidence import SOURCE_OWNER_ACK, SOURCE_USER_SETTING
    from ouroboros.response_limits import preparation_limit
    from ouroboros.server_window import SOURCE_PROVIDER_METADATA

    limit = preparation_limit(str(getattr(plan, "model", "") or ""), getattr(plan, "provider", "") == "local")
    declared = getattr(record, "declared", ())
    stated = [row.tokens for row in declared if row.source == SOURCE_PROVIDER_METADATA]
    owners = [row.tokens for row in declared if row.source in {SOURCE_OWNER_ACK, SOURCE_USER_SETTING}]
    return min(stated or (limit, *owners)) if limit else 0


def _refused_models(ctx: Any) -> dict:
    """The round's shared list of the models (each named with its engine) that refused it a request without a number. It lies
    in the usage, so a second entry into the round, in a fresh view or in Nano, and a tried route read the same one."""
    usage = ctx.accumulated_usage
    this = f"{usage.get('execution_id') or ''}:{getattr(ctx, 'round_idx', None)}"
    kept = usage.get(REFUSED_MODELS_KEY) or {}
    return kept if kept.get("round") == this else {"round": this, "models": []}


def refused_limit(ctx: Any, record: Any = None) -> int:
    """``unsaid_limit`` once this model refused a request of this round, until the round ends; else 0. Of the model, not of
    its route: a retry is bound anew, often to another login or after new engine facts."""
    plan = getattr(ctx, "context_fit_plan", None)
    return unsaid_limit(plan, record) if plan is not None and getattr(plan, "model", None) in _refused_models(ctx)["models"] else 0


def _refusal_window(ctx: Any, fit: Any, refused: Any = None, *,
                    own: bool = False) -> Tuple[Optional[int], int, int, int, int]:
    """``(stated limit or None, the refused input, the return-after-fold slack, the reply it reserved, sent)``.

    A provider's stated limit (OpenAI, OpenRouter, Anthropic and Gemini wordings) with its own count of the
    refused request when it states one, or a local serving instance's exact window and input (``refused``:
    its pre-send ``context_window_tokens`` and ``input_tokens``), measure it; otherwise the estimate of the
    refused attempt's own bytes (``sent``: its capture's count, 0 without one), else the round's estimate,
    stands. The return-after-fold eighth (L33 2=A) uses the stated window, else the admitted frame, then the
    reading or acceptance. ``_refusal_target`` uses the physical boundary once a numberless excess is measured.
    ``own`` reads only the refusal's number. A native load or a reply reservation may still size the passes.
    Claude Code names none: its ``unsaid_limit`` stands in, against the input it counted beside the reply it began, or
    against an estimate on any witnessed density, with one ordinary round's room beside either, since an estimate may be
    a few percent low. For that reason an estimate up to that room below the limit was refused at the limit. One further
    below measures nothing here: the window may be a smaller one that nobody stated. Nor does a count that far below,
    unless that login stated its window beside it.
    """
    from ouroboros.context_window import load_order, observation_scope
    from ouroboros.size_refusal import for_usage, refusal_measure

    measurement = fit.measurement
    plan = ctx.context_fit_plan
    load = ((observation_scope(plan), load_order(plan))
            if not own and getattr(getattr(plan, "window_record", None), "load", None) is not None else None)
    allowance = sent_reply_tokens(refused) or measurement.reply_allowance_tokens
    stated, reply, provider_size = refusal_measure(ctx.accumulated_usage, allowance, response_only=own, load_statement=load)
    sent = int(getattr(refused, "prompt_tokens_bounded_estimate", 0) or 0)  # the refused attempt's own bytes, in this
    sent = math.ceil(sent * measurement.measurement_density) if sent else 0  # measurement's units, never a rebound view
    if not (own or stated) and (limit := unsaid_limit(plan, getattr(measurement, "window_record", None))):
        fact = for_usage(ctx.accumulated_usage)
        limit = fact.launch_window or limit  # the login that lost the reply may hold less than anything stated before
        size = fact.requested or sent or measurement.estimated_input_tokens
        if fact.launch_window and fact.requested or size >= limit - REFUSED_RETRY_ROOM_TOKENS and (
                fact.requested or measurement.measurement_basis != "cold_estimate"):
            size = fact.requested or max(size, limit)
            return limit, size, reclaim_low_water_margin(None, limit), fact.reply + REFUSED_RETRY_ROOM_TOKENS, sent
    # A limit alone answers whether the provider named one. Sizing the excess also needs its input count
    # or an anchored estimate of the refused request.
    if not own and not provider_size and measurement.anchor_input_tokens is None:
        stated = None
    size = provider_size or sent or measurement.estimated_input_tokens
    exact_window, exact_input = (int(getattr(refused, key, 0) or 0) for key in ("context_window_tokens", "input_tokens"))
    if exact_window and exact_input:  # the instance's own counts, beside the reply its exact request reserved (above)
        stated, size = exact_window, exact_input
    if not stated and measurement.probes_reply_reservation and not own:  # numberless, inside the reply reservation:
        stated = int(measurement.window["tokens"])  # the stated total's own refusal is measured against that total
    window = stated or measurement.capacity_total_tokens or max(
        measurement.window_reading_tokens or 0, measurement.accepted_input_tokens or 0) or None
    return stated, size, reclaim_low_water_margin(None, window) if window else 0, reply, sent


def reply_ran_out(ctx: Any, refused: Any) -> bool:
    """Whether Claude Code took the ``refused`` request and the reply it began was cut off where the window ended
    (``claudexor_model_source.reply_end``). The same reply is cut off again unless the retry leaves it room."""
    from ouroboros.claudexor_model_source import REPLY_CUT, BegunReply, reply_end
    from ouroboros.size_refusal import for_usage

    fact = for_usage(ctx.accumulated_usage) if getattr(refused, "predicted_free_tokens", None) is None else None
    return fact is not None and reply_end(BegunReply(fact.requested, fact.reply, fact.launch_window)) == REPLY_CUT


def _refusal_target(ctx: Any, fit: Any, refused: Any = None, *, rebound: bool = False) -> Tuple[Optional[int], int]:
    """``(tokens the next candidate sheds, the slack in them)`` measured on this refusal; None: nothing measures it.

    A stated limit L (``_refusal_window``) gives ``input + reply - L`` with the provider's own count of the
    refused request, or an anchored estimate (a cold one beside a limit measures nothing). Without one, the
    anchored estimate E over the largest input this model accepted here, A, gives ``E - A``; E at or below A
    contradicts the reading, and a cold E compares with nothing: unknown. Both add the return-after-fold
    slack. A refused input is recorded, so the facts state no optimistic room for this model again.
    Once Claude Code refused without a number, its ``unsaid_limit`` holds for the rest of the round (``refused_limit``).
    """
    from ouroboros.size_refusal import for_usage

    measurement = fit.measurement
    ctx.refused_density = refused_request_density(ctx.accumulated_usage, refused, measurement)  # passes measure at it
    predicted_free = getattr(refused, "predicted_free_tokens", None)
    if predicted_free is not None:  # a prediction never becomes a provider-refused size in the task's history
        if limit := refused_limit(ctx, getattr(measurement, "window_record", None)):  # as its refusal of this size would be
            slack = reclaim_low_water_margin(None, limit)
            over = refused.estimated_input_tokens + REFUSED_RETRY_ROOM_TOKENS - limit
            return max(0, -predicted_free, max(0, over) + slack), slack  # and never back above the frame that forecast it
        slack = refused.predicted_slack_tokens
        return max(0, -predicted_free) + slack, slack
    stated, size, slack, reply, sent = _refusal_window(ctx, fit, refused)
    if unsaid_limit(ctx.context_fit_plan) and _refusal_window(ctx, fit, refused, own=True)[0] is None:
        told, model = _refused_models(ctx), ctx.context_fit_plan.model
        ctx.accumulated_usage[REFUSED_MODELS_KEY] = {**told, "models": sorted({*told["models"], model})}
    record_refused_input(ctx.accumulated_usage, ctx.context_fit_plan, size,  # the provider's count when stated
                         measured=measurement.anchor_input_tokens is not None, candidate=refused,
                         round_id=getattr(measurement, "round_id", ""))
    counted = unsaid_limit(ctx.context_fit_plan) and for_usage(ctx.accumulated_usage).requested  # with the reply it began
    shed = max(0, sent - measurement.estimated_input_tokens) if rebound or counted else 0  # a change since already dropped it
    if shed and counted:
        shed = shed * size // sent  # in the provider's own count, as the rest of that target
    if stated:  # memory pays no raised reply, which was only allowed to be that long; a counted one was written
        over = size + (reply if counted else min(reply, MAIN_REPLY_RESERVE_TOKENS)) - stated
        return max(0, over - shed) + slack, slack if over > 0 or not counted else 0  # counts that fit explain nothing: the slack is all it asks
    accepted = measurement.accepted_input_tokens
    if measurement.anchor_input_tokens is None or not accepted or size <= accepted:
        return None, slack
    slack = reclaim_low_water_margin(None, getattr(measurement, "window_boundary_tokens", None)) or slack
    return max(0, size - accepted - shed) + slack, slack

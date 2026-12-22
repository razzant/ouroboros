"""Task-bound facts about the primary route while another route acts.

A host-driven switch renders its facts once, from what the host recorded: both bindings,
the triggering attempt's own failure, the answering call's own money and the primary's last
accepted call with the binding it answered on. Observations are changed, dated,
non-generating metadata at natural round boundaries; cadence bounds that work independently
of retry cooldown. A return is explicit unless the owner opted into a dated overload return; only an accepted real response
records a route transition.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

from ouroboros.context_budget import PLANNED_REPLY_CAP_PREFIX
from ouroboros.model_slots import local_lane_label

log = logging.getLogger(__name__)

OBSERVATION_INTERVAL_SEC = 120.0
OBSERVATION_TIMEOUT_SEC = 3.0
#: The primary's own last accepted call and its ``request_binding`` (when its receipt proves one).
PRIMARY_CALL_KEY = "_primary_accepted_call"
#: This round's provider content refusals (``note_content_refusal``) with what their calls' rows lack: the upstream,
#: the money as reported and the provider's own words. Read with the round's ``llm_call_refs`` rows, keyed to that
#: round: by the next own request, which tells or drops it (``refusal_facts``), or by the round's end
#: (``round_failure_words``); another round's are dropped. In this process's memory only: no checkpoint keeps it.
ROUND_REFUSALS_KEY = "_round_refusals"
#: A spare's closing: the means open to it, no advice (``route_facts_text``; ``with_refusal_facts`` read by a spare).
_SPARE_STAY = "stay on this route"
_SPARE_RETURN = ('return with switch_model(primary="return") '
                 '(the next real request tests the primary; a refusal there moves on to configured routes again)')
_SPARE_WAIT = 'return and wait for it with switch_model(primary="wait")'
_SPARE_NO_TIMER = ("No timer returns this task; a primary-route observation, when shown, "
                   "is non-generating metadata and never proves that the primary generates.")
_SPARE_CLOSING = (f'Facts, not an instruction: {_SPARE_STAY}, {_SPARE_RETURN}, or {_SPARE_WAIT}. '
                  f"{_SPARE_NO_TIMER}")


def _payment_basis(name: str, local: bool) -> str:
    """What a binding itself says about payment (``tell_fallback_trial``): never an earlier answer's money, which
    belongs to its own binding (``route_facts_text``), nor a price for a call yet to come."""
    from ouroboros.provider_models import ZAI_PLAN_ENDPOINTS, capability_base_url, provider_for_model

    if local:
        return "the built-in local route has no provider charge"
    provider = provider_for_model(name, use_local=False)
    if provider == "claudexor":
        return "a Claudexor model route; its account selection does not establish billing"
    if provider == "openai-compatible":
        return "an OpenAI-compatible API connection; its address and credential do not establish billing"
    if provider == "zai":
        description = {ZAI_PLAN_ENDPOINTS["coding"]: "Z.ai Coding Plan", ZAI_PLAN_ENDPOINTS["payg"]: "Z.ai pay-as-you-go"}
        from ouroboros.credential_refusal import CredentialMissing

        try:
            plan = description.get(capability_base_url(name, use_local=False))
        except CredentialMissing:  # the notice must not preempt the named connection's own admission verdict
            plan = None
        if plan:
            return f"configured {plan} endpoint; this does not establish the individual call's charge"
        return "a Z.ai API connection; its configured payment plan could not be read"
    return "API billing by the configured connection; this does not establish the individual call's charge"


def failure_facts(usage: dict) -> dict:
    """The last attempt's own record, independent of the recovery wait's mutable error kind.

    Producers retain their row by reference; each new attempt clears it before admission.
    A refusal without a row keeps only its own code and words, never an older timestamp.
    """
    if failure := usage.get("_last_llm_failure"):
        return dict(failure)
    kind, error = str(usage.get("_last_llm_error_kind") or ""), usage.get("_last_llm_error")
    return {key: value for key, value in (("failure_code", kind), ("error", error)) if value}


# What a failed call leaves as the turn's reason (``loop_llm_call._record_llm_call_error``, ``note_withheld_route``).
TURN_REASON_KEYS = ("_last_llm_failure", "_last_llm_error", "_last_llm_resource_refusal", "_last_llm_error_kind",
                    "_last_llm_retry_same_request", "_last_llm_attempt_custody", "_last_llm_reset_at",
                    "_last_llm_retry_after_sec", "_last_llm_other_clean_accounts",
                    "_last_llm_status_code", "_last_llm_provider_code", "_last_llm_route_withheld",
                    "_last_llm_provider_message", "_last_llm_provider_message_cut", "_last_llm_provider_answer",
                    "_last_llm_provider_fields", "_last_llm_provider_call_id")


def turn_reason(usage: dict) -> dict:
    """The reason the turn would end on now: the last asked route's own failure, its reset and withheld words."""
    return {key: usage[key] for key in TURN_REASON_KEYS if key in usage}


def settle_unsent_walk(usage: dict, kept: dict, skip: Any) -> None:
    """A fallback walk that ended on an alternative it could not send (no key, a withheld route: ``skip`` with its
    words) ends the turn on ``kept``, the reason of the last route it asked, whatever that route's attempt state or a
    deferred resource refusal; the alternative stays only the one not sent (``context_view_facts.request_window_fact``)."""
    if isinstance(skip, dict) and "words" in skip:
        for key in TURN_REASON_KEYS:
            usage.pop(key, None)
        usage.update(kept)

def accepted_call(usage: dict, round_idx) -> dict:
    """This round's accepted call: its recorded usage facts, plus its call id when its meta is that same call."""
    call, meta = usage.get("_last_round_cache_usage") or {}, usage.get("_last_llm_call_meta") or {}
    if round_idx is None or not call or call.get("round") != round_idx:
        return {}
    same = meta.get("round") == round_idx and meta.get("llm_call_id") and not meta.get("failure_code")
    return {**call, **({"llm_call_id": meta["llm_call_id"]} if same else {})}


def call_cost_words(call: dict) -> str:
    """One accepted call's own cost as its producer stated it; empty when it stated none.
    A positive amount below the printed precision says so: a charge never reads as a proven zero."""
    cost = call.get("cost")
    if not isinstance(cost, (int, float)) or isinstance(cost, bool):
        return ""
    if cost == 0 and call.get("cost_final") is not True:
        return ""  # an estimated zero (no counters to price) is no proven zero: unknown
    amount = "<$0.0001" if 0 < cost < 0.00005 else f"${float(cost):.4f}"
    return f"cost {amount} {'reported' if call.get('cost_final') is True else 'estimated'}"


def _call_money(call: dict) -> str:
    """One accepted call's own cost and billing as its producer stated them; unknown never reads as zero."""
    billing = call.get("billing")
    if call.get("provider") == "local":
        return "local route, no provider charge"
    return (call_cost_words(call) or "cost unknown") + (
        f", engine billing {billing}" if isinstance(billing, str) and billing else ", billing basis not reported")


def call_account(call: dict) -> str | None:
    """The account a call's own request carried (``""`` is Auto), or None when its record names none.

    Neither the account an engine reports serving it nor a later Settings or wait choice stands in."""
    requested = call.get("requested_profile") if isinstance(call, dict) else None
    return requested.strip() if isinstance(requested, str) else None


def call_route(call: dict, model: str, use_local: bool) -> tuple[str, bool]:
    """The model and locality a call's own record names, else the adopted route's own ``model``/``use_local``; a wait
    choice read after that call returned never relabels it."""
    recorded = call.get("use_local") if isinstance(call, dict) else None
    return str((call or {}).get("model") or model), recorded if isinstance(recorded, bool) else bool(use_local)


def own_call_record(usage: dict, answered: bool, meta_before, failure_before) -> dict:
    """The record one call itself left, given the records it found: its response meta when it answered, else its own
    failure row; ``{}`` when it left none (output recovery's gate sends nothing), so an earlier call's never names it."""
    row, before = ((usage.get("_last_llm_call_meta"), meta_before) if answered
                   else (usage.get("_last_llm_failure"), failure_before))
    return row if isinstance(row, dict) and row is not before else {}


def _prepared_binding(tool_ctx, model: str, use_local: bool, role: str, waiter) -> tuple[str, bool, str | None]:
    """For facts and comparisons, never send authority. None means a pin on another engine, not Auto."""
    from ouroboros.model_slots import kept_route_binding, task_model_binding
    from ouroboros.provider_models import provider_for_model

    overrides = waiter.overrides if waiter else None
    if not (prepared := kept_route_binding(model, use_local, role, overrides=overrides)):
        return model, use_local, None
    name, local, account = prepared
    if provider_for_model(name, use_local=local) == "claudexor":
        _, bound = task_model_binding({"model_role": role, "task_metadata": getattr(tool_ctx, "task_metadata", {})},
                                     overrides=overrides)
        if bound is not None:
            account = bound.strip()
    return name, local, account


def _route_words(binding, *, pin_note: bool = False) -> str:
    from ouroboros.provider_models import parse_model_route, provider_for_model
    from ouroboros.route_health import connection_display_for_route

    name, local, account = binding
    note = ""
    if not local:
        provider = provider_for_model(name, use_local=False)
        if provider == "claudexor" and account is not None:
            note = f" (account: {account or 'Auto'}{'; pinned account: siblings were not tried' if pin_note and account else ''})"
        elif parse_model_route(name, use_local=False).connection:
            conn_disp = connection_display_for_route(name, use_local=False)
            if conn_disp:
                note = f" ({conn_disp})"
    return f"{local_lane_label(name, local)}{note}"


def fallback_route_words(tool_ctx, model: str, use_local: bool, role: str, waiter, *, pin_note: bool = False,
                         own_call: dict | None = None) -> str:
    """Before a send describe its configured binding; afterwards name only what the call itself carried."""
    binding = (_prepared_binding(tool_ctx, model, use_local, role, waiter) if own_call is None
               else (*call_route(own_call, model, use_local), call_account(own_call)))
    return _route_words(binding, pin_note=pin_note)


def fallback_adoption_text(tool_ctx, model: str, use_local: bool, role: str, waiter, usage: dict, *,
                           answered: bool, own_call: dict, fresh: bool = True) -> str:
    """The walk's one row on the route it adopted, at the adoption itself: the chosen active route or the return
    to the primary, named by ``own_call``, the record the adopted call itself left (``fallback_route_words``), and
    whether that route answered (``fresh``: ``fallback_reason_text``). Ordinary progress with no incident: no browser
    toast; Telegram sends it only as mirrored progress, which Silent mode mutes."""
    from ouroboros.loop_transport import fallback_reason_text

    primary, route = getattr(tool_ctx, "primary_route", None), fallback_route_words(tool_ctx, model, use_local, role,
                                                                                     waiter, own_call=own_call)
    adopted = (f"back on the primary route {route}" if isinstance(primary, dict) and primary.get("role") == role
               else f"{route} is now the active route")
    return (f"⚡ Fallback: {adopted}; it answered." if answered
            else f"⚡ Fallback: {adopted}, with no usable answer{fallback_reason_text(usage, model, named=False, fresh=fresh)}")


def recorded_stream_403(failure: dict) -> bool:
    """Privacy of a recorded frame does not depend on the terminal verdict or its attempt end."""
    from ouroboros.llm_stream import STREAM_403_WORDS

    kind = failure.get("stream_403_display_kind")
    return (isinstance(kind, str) and kind in STREAM_403_WORDS) or (
        failure.get("status_code") == 403 and failure.get("reported_stream_timeout") is True)


def recorded_denial(usage: dict, failure: dict, model: str, round_idx) -> dict:
    """An unsent skip carries only its refusal's code and words; the explanation of the refusal it answers names
    that refusal's own dated row from the round's records."""
    from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DENIED

    if failure.get("failure_code") != CODEX_CONTENT_POLICY_DENIED or failure.get("ts"):
        return failure
    named = failure.get("refusal_id")  # the skipped send names its refusal's own row, whatever spelling it was sent under
    return next((row for row in reversed(usage.get("llm_call_refs") or ()) if isinstance(row, dict)
                 and row.get("failure_code") == CODEX_CONTENT_POLICY_DENIED and row.get("round") == round_idx
                 and (row.get("llm_call_id") == named if named else row.get("model") == model)), failure)


def route_facts_text(tool_ctx, *, model: str, use_local: bool, role: str, failed_model: str,
                     failure: dict, waiter, usage: dict | None = None, round_idx: int | None = None,
                     answered: bool = True, own_call: dict | None = None) -> str:
    """Facts after a host-driven switch away from the primary; the acting model decides what follows.

    Each route is named by the binding its send applies, a wait-card choice included; given ``own_call``, the record
    the acting route's own call left, that record names the route (``call_route``, else the adopted ``model``/``use_local``)
    and its account is the one that request carried (``call_account``). The
    answering call's own usage counts only when this round recorded it, its tokens as reported;
    a route adopted without a usable answer (``answered=False``, its reply allowance spent) has no such call.
    The primary's evidence is its last accepted call on its current binding, an earlier binding
    named as one, or its absence. Tariffs come from the cache only, for the named binding at the
    answering input's reported size. Rendered once: a later price or ledger correction never
    rewrites what was sent.
    """
    from ouroboros.event_usage import REPORTED_TOKENS_KEY, event_token_counts
    from ouroboros.llm_stream import STREAM_403_TIMEOUT_WORDS, STREAM_403_WORDS
    from ouroboros.loop_messages import cached_tariff_text
    from ouroboros.loop_transport import stream_403_display_kind
    from ouroboros.model_slots import route_binding
    from ouroboros.provider_models import provider_for_model

    primary = getattr(tool_ctx, "primary_route", None)
    if not isinstance(primary, dict) or not primary.get("model"):
        return ""
    overrides = waiter.overrides if waiter else None
    target = _prepared_binding(tool_ctx, primary["model"], bool(primary["use_local"]), primary["role"], waiter)

    def label(binding, route_role: str) -> str:
        from ouroboros.provider_models import parse_model_route
        from ouroboros.route_health import connection_display_for_route

        name, local, account = binding
        if local:
            return f"{local_lane_label(name, local)} (role {route_role})"
        provider = provider_for_model(name, use_local=False)  # the configured transport, never a payment basis
        account_text = f"; account {account or 'Auto'}" if provider == "claudexor" and account is not None else ""
        conn_text = ""
        if not account_text and parse_model_route(name, use_local=False).connection:
            conn_disp = connection_display_for_route(name, use_local=False)
            if conn_disp:
                conn_text = f"; connection {conn_disp}"
        return f"{name} (role {route_role}{account_text}{conn_text}) via {provider}"

    failure = recorded_denial(usage or {}, failure, failed_model, round_idx)
    usage = usage or {}
    call = accepted_call(usage, round_idx) if answered else {}
    reported = event_token_counts(call) if isinstance(call.get(REPORTED_TOKENS_KEY), dict) else {}

    def tariff(name: str, local: bool, provider: str = "") -> str:
        provider = provider or provider_for_model(name, use_local=local)
        return "" if provider == "local" else "; " + cached_tariff_text(name, provider, reported.get("prompt_tokens"))

    if not answered:
        answer = "That route has no accepted call this round."
    elif not call:
        answer = "That answering call's own usage was not recorded."
    else:
        counts = ", ".join(f"{name} {'unknown' if reported.get(key) is None else format(reported[key], ',')}" for name, key
                           in (("input", "prompt_tokens"), ("cache read", "cached_tokens"), ("cache write", "cache_write_tokens")))
        answer = (f"That answering call{' ' + call['llm_call_id'] if call.get('llm_call_id') else ''}: "
                  f"{_call_money(call)}; tokens {counts}"
                  f"{tariff(str(call.get('model') or model), use_local, str(call.get('provider') or ''))}.")
    prior, current = usage.get(PRIMARY_CALL_KEY) or {}, tariff(target[0], target[1]) + "."
    where = f"(round {prior.get('round')}{', ' + prior['llm_call_id'] if prior.get('llm_call_id') else ''})"
    answered_on = prior.get("request_binding")
    if not prior:
        before = "No accepted primary call is retained in this task's route-facts record" + current
    elif isinstance(answered_on, list) and answered_on == list(target):
        before = f"The primary's own last accepted call in this task {where}: {_call_money(prior)}" + current
    else:  # another binding's call, or one recorded without its binding, is no evidence about this one
        before = ("The one retained primary call does not establish an accepted call on its current binding" + current
                  + (f" Its last accepted call was on the earlier binding {label(answered_on, primary['role'])} {where}"
                     if isinstance(answered_on, list) else f" Its last accepted call {where} has no recorded binding")
                  + f": {_call_money(prior)}.")
    code, reset = str(failure.get("failure_code") or "an error"), str(failure.get("reset_at") or "")
    meaning = {"provider_outcome_unknown": " That attempt's outcome and cost stay unknown.",
               "transport_unavailable": " The complete request did not reach the provider; generation did not start."}.get(code, "")
    if recorded_stream_403(failure):
        frame = stream_403_display_kind(failure)
        code, detail = frame or "stream_403", "HTTP 403"  # not the frame's free-form error.type
        words = STREAM_403_TIMEOUT_WORDS if failure.get("reported_stream_timeout") else STREAM_403_WORDS[frame or "unattributed_403"]
        error = " " + words
    else:
        detail = ", ".join(template.format(failure[key]) for key, template in (
            ("status_code", "HTTP {}"), ("provider_code", "code {}"), ("resource_refusal", "resource refusal {}"))
            if failure.get(key))
        error = (f" Recorded error text: {json.dumps(str(failure['error']), ensure_ascii=False)}."
                 if failure.get("error") else "")
    acting = (route_binding(model, use_local, role, overrides=overrides) if own_call is None
              else (*call_route(own_call, model, use_local), call_account(own_call)))
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.failure_classification import format_wait_duration, reopen_iso_from_retry_after
    reopen = str(failure.get("retry_after_until_iso") or "")
    retry_sec = failure.get("retry_after_sec")
    if not reopen and isinstance(retry_sec, (int, float)) and retry_sec > 0:
        ts_dt = parse_deadline_ts(failure.get("ts"))
        if ts_dt is not None:
            reopen = reopen_iso_from_retry_after(retry_sec, now_ts=ts_dt.timestamp())
    other_clean = failure.get("other_clean_accounts_available")
    sibling_note = ("; no clean sibling account reported" if other_clean is False
                    else "; clean sibling account reported" if other_clean is True else "")
    reopen_note = (f" (vendor Retry-After until {reopen}{sibling_note})" if reopen
                   else f" (vendor Retry-After ~{format_wait_duration(float(retry_sec))}{sibling_note})"
                   if isinstance(retry_sec, (int, float)) and retry_sec > 0
                   else f" ({sibling_note.lstrip('; ')})" if sibling_note else "")
    from ouroboros.lead_fact import chooser_words, primary_basis

    chooser = chooser_words(primary_basis(tool_ctx), (getattr(tool_ctx, "task_metadata", None) or {}).get("lead"))
    return (f"[ROUTE FACTS] This task's primary route is {label(target, primary['role'])}"
            f"{'; ' + chooser if chooser else ''}; "
            f"{label(acting, role)} "
            f"{'answered this round' if answered else 'is now acting without a usable answer this round'} after "
            f"{failure.get('model') or failed_model} failed with {code}{f' ({detail})' if detail else ''} at {failure.get('ts') or 'an unrecorded time'}"
            f"{f' (its engine dated a reset at {reset})' if reset else ''}{reopen_note}.{meaning}{error} {answer} {before} {_SPARE_CLOSING}")


#: How the host recognised a size refusal, in the continuing request's facts (``failed_attempt_facts``).
_BASIS_WORDS = {"typed": "a typed size code", "frozen": "its wording", "status_413": "HTTP 413 alone"}


def failed_attempt_facts(usage: dict, model: str, use_local: bool, *, fresh: bool = True) -> str:
    """What the host knows of the attempt that just failed on ``model``, for the request that continues the round;
    read while ``usage`` still holds that attempt's own stamp and measurement (a candidate's fit replaces them).

    Who refused and when, the status, each party's own sentence and typed codes (an engine's typed fields stay
    fields: no sentence is invented), the refused request's size as the host measured it with the window on
    record, and what the host did. Never a cause the host did not establish, a unit the provider did not state,
    advice, or the printed exception. "" unless the last failure row is this route's own (``fresh``:
    ``loop_transport.fallback_reason_text``)."""
    from ouroboros.loop_transport import (_DIAGNOSTIC_POINTER, _OWNER_QUOTE_LIMIT, _failure_words, provider_stamp,
                                          reported_failure_cause, reported_failure_words, stream_403_display_kind)

    failure = usage.get("_last_llm_failure") or {}
    if not fresh or failure.get("model") != model or failure.get("use_local") not in (None, use_local):
        return ""
    # The round's own verdict: the seam may have recognised size after the row was written (``cited_limit_refusal``).
    kind = str(failure.get("failure_code") or "")
    if usage.get("_last_llm_error_kind") == "context_overflow" and usage.get("_last_llm_failure") is failure:
        kind = "context_overflow"  # the host can recognize size after the row was stamped
    cause = reported_failure_cause(failure)
    if frame := stream_403_display_kind(failure):
        return "[ATTEMPT FACTS] " + reported_failure_words(frame)
    stamp = provider_stamp(usage, failure)
    fields, answer = stamp.get("_last_llm_provider_fields") or {}, stamp.get("_last_llm_provider_answer") or {}
    words, codes = {}, {}
    for who, text, history in answer.get("said") or ():  # the current path, and the quoted sentence wherever it stood
        if not history or text == answer.get("sentence"):
            words.setdefault(who, {})[text[:_OWNER_QUOTE_LIMIT] + ('" [cut here] "' if len(text) > _OWNER_QUOTE_LIMIT else "")] = None
    for who, code in answer.get("codes") or ():
        codes.setdefault(who, []).append(code)
    said = [f'{who or "the provider"} said "{" / ".join(texts)}"' + (f' (code {", ".join(codes[who])})' if who in codes else "")
            for who, texts in words.items()]
    if cause:
        said.append(reported_failure_words(cause))
    said += [f'its {label} was "{fields[key]}"' for key, label in (("code", "typed error code"), ("parameter", "parameter"))
             if isinstance(fields.get(key), str) and fields[key].strip()]
    estimate, raw, window = (usage.get(f"_context_{name}") for name in ("prompt_estimate", "raw_input_tokens", "window"))
    density = ("at the density of this conversation's own last accepted request"
               if usage.get("_context_anchor_input_tokens") is not None else "density not measured on this conversation")
    sizes = []
    if estimate:
        sizes.append(f"input estimated {int(estimate):,} tokens from about {int(raw or 0) * 4:,} characters ({density})")
    if reply := failure.get("physical_reply_allowance"):
        sizes.append(f"sent reply allowance {reply:,}")
    elif estimate and (planned := usage.get("_context_reply_allowance_tokens")):
        sizes.append(f"{PLANNED_REPLY_CAP_PREFIX}{int(planned):,}")
    if sizes and isinstance(window, dict) and window.get("text"):
        sizes.append(window["text"])
    size = f" That request: {'; '.join(sizes)}." if sizes else ""
    if kind == "context_overflow":
        basis = (f"a cited {answer['limit']:,} equal to the {answer.get('limit_kind')} limit of {answer.get('declaration')}"
                 if answer.get("limit") else _BASIS_WORDS.get(str(answer.get("basis") or ""), "its own measurement"))
        did = f"The host read it as a size refusal by {basis}; that route gave no answer."
    else:
        did = f"The host filed it as {_failure_words(kind)}, established no size cause and changed nothing in the request for it."
    return (f"[ATTEMPT FACTS] The attempt before this request, on {local_lane_label(model, use_local)}, ended without "
            f"a usable answer at {failure.get('ts') or 'an unrecorded time'}{' with HTTP ' + str(failure['status_code']) if failure.get('status_code') else ''}"
            f"{': ' + '; '.join(said) if said else '; it carried no sentence the host can quote'}.{size} {did}"
            + (f" {_DIAGNOSTIC_POINTER}" if "[cut here]" in "".join(said) else ""))


#: A time-bound selection record for the alternate's first request. Once admitted it stays byte-identical in history.
FALLBACK_TRIAL_KIND = "fallback_trial"
_TRIAL_TOOL_FACTS = "\nThat request's fitted schema offered "


def project_fallback_trial(rows: list, schemas: list, trial: dict) -> dict | None:
    """Only project this candidate's not-yet-admitted row, never search for an earlier selection by kind."""
    from ouroboros.context_budget import bound_host_row, host_row_intact

    row = next((candidate for candidate in reversed(rows) if candidate is trial or candidate == trial), None)
    if not host_row_intact(row):
        return None
    fn = next((s["function"] for s in schemas or () if (s.get("function") or {}).get("name") == "switch_model"), {})
    options = fn.get("parameters", {}).get("properties", {}).get("primary", {}).get("enum", ())
    requests = [f'switch_model(primary="{option}")' for option in ("return", "wait") if option in options]
    base = row["content"].split(_TRIAL_TOOL_FACTS, 1)[0]
    text = base + (_TRIAL_TOOL_FACTS + " or ".join(requests) +
                   " as optional requests for that round; the tool would report whether it accepted the request."
                   if requests else "")
    if row["content"] != text:
        row.update(bound_host_row(FALLBACK_TRIAL_KIND, text))
    return row


def _round_content_stop(usage: dict, round_idx: int) -> bool:
    """Whether a call of this exact round met a provider content stop, either recorded form (a filtered reply, a
    content-policy 403 frame)."""
    from ouroboros.loop_transport import stream_403_display_kind

    if any(row.get("round") == round_idx for row in usage.get(ROUND_REFUSALS_KEY, ())):
        return True
    this_round = f"{usage.get('execution_id')}:round:{round_idx}"
    return any(row.get("round_id") == this_round and (row.get("failure_code") in {"content_filter", "codex_content_policy_denied"}
                                                       or stream_403_display_kind(row) in {"content_filter", "unattributed_403"})
               for row in _round_rows(usage, round_idx))


def tell_fallback_trial(messages: list, *, tool_ctx, model: str, use_local: bool, role: str, waiter,
                        is_primary: bool | None, usage: dict, round_idx: int) -> dict | None:
    """Append the candidate's selection record; its measured request projects the fitted tools before admission."""
    primary = getattr(tool_ctx, "primary_route", None)
    if (is_primary is not False or not isinstance(primary, dict) or not primary.get("model")
            or _round_content_stop(usage, round_idx)):
        return
    from ouroboros.context_budget import bound_host_row
    from ouroboros.lead_fact import chooser_words, primary_basis
    from ouroboros.utils import utc_now_iso

    binding = _prepared_binding(tool_ctx, model, use_local, role, waiter)
    lead = _prepared_binding(tool_ctx, primary["model"], bool(primary["use_local"]), primary["role"], waiter)
    if binding == lead:  # an owner's wait-card choice can point back to the primary
        return
    chooser = chooser_words(primary_basis(tool_ctx), (getattr(tool_ctx, "task_metadata", None) or {}).get("lead"))
    prior = usage.get(PRIMARY_CALL_KEY) or {}
    billing = prior.get("billing") if prior.get("request_binding") == list(lead) else None
    past = (f" The engine reported {billing.replace('_', ' ')} billing for the last accepted call on this primary binding."
            if billing in ("subscription_entitlement", "metered") else "")
    messages.append(row := bound_host_row(FALLBACK_TRIAL_KIND,
        f"[SYSTEM NOTICE]\n[Fallback route] At {utc_now_iso()} the host selected {_route_words(binding)} "
        f"as the fallback (role {role}) while preparing this request in round {round_idx}. "
        f"The task's primary then was {_route_words(lead)} (role {primary['role']}{'; ' + chooser if chooser else ''}). "
        f"The primary's payment: {_payment_basis(*lead[:2])}.{past} The selected route's payment: {_payment_basis(*binding[:2])}. "
        "Selection alone schedules no return. A dated overload return, if enabled, needs an accepted fallback answer. "
        "This is a record of that request, not a later route decision or instruction."))
    return row


def tell_failed_attempt(messages: list, facts: str, asked: str) -> dict | None:
    """Put the previous attempt's ``facts`` into the request that continues on ``asked``, before its fit and send;
    the row, which a failed candidate takes back out of a transcript it shared, or None without facts."""
    if not facts:
        return None
    messages.append({"role": "user", "content": f"{facts} The host now asks {asked} with this view as it stands. "
                                                "Facts, not an instruction."})
    return messages[-1]


def refusal_words(usage: dict, msg: dict) -> dict:
    """A content refusal's own words as its reply carried them: the OpenAI-compatible message's ``refusal``, else the
    native ``stop_details`` explanation, and the native category; what the reply did not carry is left out."""
    from ouroboros.utils import sanitize_tool_result_for_log

    details = usage.get("stop_details") if isinstance(usage.get("stop_details"), dict) else {}
    words = {"provider_message": next((text for text in ((msg or {}).get("refusal"), details.get("explanation"))
                                       if isinstance(text, str) and text.strip()), ""),
             "refusal_category": details.get("category")}
    return {key: " ".join(sanitize_tool_result_for_log(value).split())[:2000] for key, value in words.items()
            if isinstance(value, str) and value.strip()}


def note_content_refusal(total: dict, usage: dict, msg: dict) -> dict:
    """Keep this call's provider content refusal in its round's record (``ROUND_REFUSALS_KEY``) with its binding, upstream,
    time, money as reported (unknown stays unknown) and own words (``refusal_words``), which it returns."""
    from ouroboros.event_usage import event_token_counts

    meta, words = total.get("_last_llm_call_meta") or {}, refusal_words(usage, msg)
    # An estimate from input tokens nobody reported (a refusal before any usage chunk) prices nothing: unknown.
    priced = usage.get("cost_final") is True or event_token_counts(usage)["prompt_tokens"] is not None
    kept = [entry for entry in total.get(ROUND_REFUSALS_KEY) or () if entry.get("round") == meta.get("round")]
    total[ROUND_REFUSALS_KEY] = kept + [{
        **{key: meta.get(key) for key in ("round", "llm_call_id", "ts", "model", "use_local", "requested_profile", "provider")},
        "response_provider": usage.get("response_provider"), "cost": usage.get("cost") if priced else None,
        "cost_final": usage.get("cost_final"), "billing": (usage.get("cost_evidence") or {}).get("billing"), **words}]
    return words


def _round_rows(usage: dict, round_idx) -> list:
    """Round ``round_idx``'s calls in ``llm_call_refs`` order, each refusal with its facts where they are kept (a restore
    drops the record and keeps the rows)."""
    kept = {entry.get("llm_call_id"): entry for entry in usage.get(ROUND_REFUSALS_KEY) or () if entry.get("round") == round_idx}
    return [{**row, **kept.get(row.get("llm_call_id"), {})} for row in usage.get("llm_call_refs") or ()
            if isinstance(row, dict) and row.get("round") == round_idx]


def _ask_route(row: dict) -> str:
    return fallback_route_words(None, "", False, "", None, own_call=row)  # the binding the call's own record names


def _times(count: int) -> str:
    return "once" if count == 1 else f"{count} times"


def _failed_money(rows: list) -> str:
    """One route's failed asks' money in ``_call_money``'s words: none on a local route; else its kept refusals' stated
    amounts summed (reported only when each one was), how many of them stated none ("cost unknown"), and how many asks'
    rows keep no cost at all ("cost not kept in this record"); unknown never reads as zero."""
    if rows[0].get("use_local") is True:  # the row that names the route "(local)"
        return _call_money({"provider": "local"})
    stated = [row for row in rows if "cost" in row]  # a kept refusal's money, unknown included; a call's row keeps none
    if not stated:
        return "cost not kept in this record"
    known, billing = [row for row in stated if call_cost_words(row)], {row.get("billing") for row in stated}
    money = _call_money({"provider": stated[0].get("provider"), "cost": sum(row["cost"] for row in known) if known else None,
                         "cost_final": all(row.get("cost_final") is True for row in known),
                         "billing": billing.pop() if len(billing) == 1 else None})
    return (money + (f"; {len(stated) - len(known)} cost unknown" if 0 < len(known) < len(stated) else "")
            + (f"; {len(rows) - len(stated)} with cost not kept in this record" if len(stated) < len(rows) else ""))


def refusal_facts(usage: dict, before_round: int) -> str:
    """The record of a round before ``before_round`` (its own round's stays), dropped here and told once if that round
    was answered: each route asked from its first provider content refusal on, its asks and how they ended counted,
    its refusals' first and last time and upstream, its failed asks' money (``_failed_money``), and one refusal's own
    words quoted as the provider's. Equal endings collapse, so the row stays short however long the round waited."""
    from collections import Counter
    from ouroboros.loop_transport import _failure_words, _provider_quote

    held = next(iter(usage.get(ROUND_REFUSALS_KEY) or ()), {}).get("round")
    if held is None or held >= before_round:
        return ""  # none kept, or the round still asking
    rows = _round_rows(usage, held)
    usage.pop(ROUND_REFUSALS_KEY, None)  # told now, or dropped: an earlier round's record never outlives this request
    first = next((index for index, row in enumerate(rows) if row.get("failure_code") == "content_filter"), None)
    if first is None or all(row.get("failure_code") for row in rows[first:]):
        return ""  # that round ended without an answer: nothing is told
    routes: dict = {}
    for row in rows[first:]:
        routes.setdefault(_ask_route(row), []).append(row)
    told = []
    for route, asks in routes.items():
        times = [row.get("ts") or "an unrecorded time" for row in asks if row.get("failure_code") == "content_filter"]
        upstream = ", ".join(dict.fromkeys(json.dumps(row["response_provider"]) for row in asks if row.get("response_provider")))
        when = f"at {times[0]}" if len(times) == 1 else f"first at {times[0]}, last at {times[-1]}" if times else ""
        failed = [row for row in asks if row.get("failure_code")]
        told.append(f"{route}, {len(asks)} ask{'s' * (len(asks) > 1)}: " + ", ".join(
            f"{_failure_words(code) if code else 'answered'} {_times(count)}"
            + (f" ({when}; upstream {upstream or 'not named'})" if code == "content_filter" else "")
            for code, count in Counter(row.get("failure_code") or "" for row in asks).items())
            + (f"; its failed asks: {_failed_money(failed)}" if failed else ""))
    said = next((row for row in rows[first:] if row.get("provider_message")), rows[first])
    return ("This round's asks from its first provider content refusal on: " + ". ".join(told) + "."
            + (_provider_quote({"_last_llm_provider_message": said.get("provider_message")})
               or " The refusal carried no sentence on this connection.")
            + f" Its category: {said.get('refusal_category') or 'not given on this connection'}.")


def with_refusal_facts(ctx, pending: str) -> str:
    """At the acting route's own request, the pending route row joined with the facts of an answered earlier round that
    met a provider content refusal (``refusal_facts``), each kept whole; the facts close for their reader by binding
    (``primary_and_acting``): the primary is never told to return to itself, a spare reads its means once."""
    usage = ctx.accumulated_usage
    scheduled = (getattr(ctx.tools._ctx, "route_choice", None) or {}).get("overload_return")
    if scheduled and pending.endswith(_SPARE_CLOSING):
        pending = pending.removesuffix(_SPARE_CLOSING) + _return_notice(scheduled)
    if not (usage.get(ROUND_REFUSALS_KEY) and (facts := refusal_facts(usage, ctx.round_idx))):
        return pending  # the common request: no answered earlier round's refusal is kept
    from ouroboros.model_wait import current_model_wait

    bindings = primary_and_acting(ctx, current_model_wait())
    spare = bool(bindings) and bindings[0] != bindings[1] and _SPARE_CLOSING not in pending and not scheduled
    return "\n\n".join(filter(None, (pending, f"[ROUTE FACTS] {facts} "
                                              f"{_SPARE_CLOSING if spare else 'Facts, not an instruction.'}")))


def round_failure_words(usage: dict, round_idx) -> str:
    """Every failure of round ``round_idx`` when its calls met a provider content refusal (its rows say so, kept record
    or not), each kind in the host's words with the routes that met it and how often; "" for any other round (the
    forced final's prompt, the terminal)."""
    from ouroboros.loop_transport import _failure_words, _unsent_call, stream_403_display_kind

    this_round = f"{usage.get('execution_id')}:round:{round_idx}"  # a 403 frame's kind: this execution's rows only
    kinds: dict = {}
    for row in _round_rows(usage, round_idx):
        row_round = row.get("round_id")
        if _unsent_call(row) or (row_round and row_round != this_round):
            continue
        frame = stream_403_display_kind(row) if row_round == this_round else ""
        if code := ("stream_content_policy_stop" if frame == "content_filter" else frame) or (
                "server_timeout" if row.get("reported_stream_timeout") else row.get("failure_code")):
            routes, route = kinds.setdefault(code, {}), _ask_route(row)
            routes[route] = routes.get(route, 0) + 1
    return "" if not ({"content_filter", "stream_content_policy_stop", "codex_content_policy_denied"} & kinds.keys()) else " This round's failed asks: " + "; ".join(
        f"{_failure_words(code)} on " + ", ".join(f"{route} {_times(count)}" for route, count in routes.items())
        for code, routes in kinds.items()) + "."


def round_display_failure(usage: dict, round_idx) -> dict:
    """The exact round's failure for both terminal text and cause. A final host credit veto owns the display,
    subject to unresolved custody; ordinary skips and summary answers leave the last potentially sent failure.
    If every recorded attempt stayed local, keep the acting route's pre-send fact instead."""
    from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD
    from ouroboros.loop_transport import _unsent_call, deciding_failure

    this_round = f"{usage.get('execution_id')}:round:{round_idx}"
    if usage.get("_last_llm_error_kind") == HOST_DISPATCH_WITHHELD:
        from ouroboros.loop_routes import round_unknown_attempt

        veto = usage.get("_last_llm_failure") or {}
        if (veto.get("failure_code") == HOST_DISPATCH_WITHHELD
                and (round_idx is None or veto.get("round_id") == this_round)):
            return round_unknown_attempt(usage, veto.get("round") if round_idx is None else round_idx) or veto
    deciding = deciding_failure(usage)
    if round_idx is None or not usage.get("llm_call_refs"):
        return deciding if round_idx is None or deciding.get("round_id") == this_round else {}
    rows = [row for row in _round_rows(usage, round_idx) if row.get("round_id") == this_round]
    if sent := next((row for row in reversed(rows) if row.get("failure_code") and not _unsent_call(row)), None):
        return sent
    if not rows or not all(row.get("failure_code") and _unsent_call(row) for row in rows):
        return {}
    for bound in (usage.get("_acting_route_failure") or {}, deciding):
        if bound.get("round_id") == this_round and (call_id := bound.get("llm_call_id")):
            if own := next((row for row in rows if row.get("llm_call_id") == call_id), None):
                return own
    return rows[0]  # absent a surviving route selection, the round's entry failure is not a skipped alternative


#: Received refusals a terminal names by their own kind (their words and codes: ``task_finalization``).
_REFUSAL_CAUSES = frozenset({"bad_request", "request_too_large", "quota_exhausted", "auth_error"})


def terminal_display_cause(usage: dict, round_idx) -> str:
    """Presentation cause of the selected failure, not a send decision or an inferred outage."""
    from ouroboros.loop_transport import (_unsent_call, display_outcome_unknown, received_terminal_failure,
                                          reported_failure_cause, server_refusal_cause, stream_403_display_kind)

    failure = round_display_failure(usage, round_idx)
    frame = stream_403_display_kind(failure)
    if frame == "unattributed_403" or display_outcome_unknown(usage, failure):
        return frame if frame == "unattributed_403" else "provider_outcome_unknown"
    if _unsent_call(failure):
        return "request_not_sent"
    if frame:
        return frame
    cause = reported_failure_cause(failure)
    if server := server_refusal_cause(failure):
        # Keep the received server seam (including its Details) even when there is a finer diagnostic.
        return ({"diagnostic:server_overloaded": "server_is_overloaded",
                 "diagnostic:server_is_overloaded": "server_is_overloaded",
                 "diagnostic:overloaded_error": "server_is_overloaded",
                 "diagnostic:service_unavailable_error": "server_is_overloaded",
                 "diagnostic:request_timeout": "server_timeout"}
                .get(cause, server) if server == "server_error" else server)
    code = str(failure.get("failure_code") or "")
    return cause or (code if code in {"content_filter", "codex_content_policy_denied"} or (code in _REFUSAL_CAUSES and received_terminal_failure(failure)) else "")


def unasked_refusal_row(usage: dict, model: str, use_local: bool) -> str:
    """The feed's row for the acting route's content refusal when no configured route is asked after it (none
    configured, an exact route, a declared wait): the refusal and its words, no attempt claimed."""
    from ouroboros.loop_transport import fallback_reason_text

    kept = (usage.get(ROUND_REFUSALS_KEY) or [{}])[-1]
    if (usage.get("_last_llm_error_kind") != "content_filter" or kept.get("told") or not kept.get("llm_call_id")
            or kept["llm_call_id"] != (usage.get("_last_llm_failure") or {}).get("llm_call_id")):
        return ""
    kept["told"] = True
    return f"⚠️ No usable reply{fallback_reason_text(usage, *call_route(kept, model, use_local))}"


def _settled(facts: dict) -> dict:
    """What a change means: a quota row's newer observation date alone is no new fact."""
    quota = facts.get("quota") if isinstance(facts, dict) else None
    if not isinstance(quota, dict):
        return facts
    return {**facts, "quota": {**quota, **{key: [{k: v for k, v in row.items() if k != "observed_at"}
                                                for row in quota.get(key) or []] for key in ("snapshots", "absences")}}}


def primary_and_acting(ctx, waiter):
    """The primary's binding and the acting route's, each under the owner's wait-card choices (``route_binding``); None
    without a primary or on an exact model route, where no other route acts for it."""
    from ouroboros.model_slots import kept_route_binding, task_model_binding

    owner = ctx.tools._ctx
    primary, overrides = getattr(owner, "primary_route", None), waiter.overrides if waiter else None
    if getattr(owner, "exact_model_route", False) or not isinstance(primary, dict) or not primary.get("model"):
        return None
    role, _ = task_model_binding({"task_metadata": getattr(owner, "task_metadata", {})},
                                context_fit_plan=ctx.context_fit_plan, overrides=overrides)
    home = kept_route_binding(primary["model"], bool(primary["use_local"]), primary["role"], overrides=overrides)
    acting = kept_route_binding(ctx.active_model, ctx.active_use_local, role, overrides=overrides)
    return (home, acting) if home and acting else None


def observe_primary_route(ctx) -> str:
    from ouroboros.deadline_utils import dispatch_window_remaining_sec
    from ouroboros.llm_probe import upstream_transport_reachable
    from ouroboros.loop_transport import task_deadline_epoch, transport_repeat_stop_requested
    from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec
    from ouroboros.utils import sanitize_tool_result_for_log, utc_now_iso

    owner = ctx.tools._ctx
    primary, waiter = getattr(owner, "primary_route", None), current_model_wait()
    bindings = primary_and_acting(ctx, waiter) if ctx.defer_resource_wait is None else None
    if not bindings or bindings[0] == bindings[1]:
        return ""
    target = bindings[0]
    previous = getattr(owner, "_primary_route_observation", None) or {}
    now = time.monotonic()
    if previous.get("binding") == target and now - previous["checked_monotonic"] < OBSERVATION_INTERVAL_SEC:
        return ""

    def stopped():
        return transport_repeat_stop_requested(owner) or bool(waiter and waiter.control_reason())

    bounds = [dispatch_window_remaining_sec(deadline_ts=task_deadline_epoch(ctx.tools), reserve_sec=0),
              dispatch_deadline_remaining_sec(), waiter.execution_window_remaining() if waiter else None]
    timeout = min([OBSERVATION_TIMEOUT_SEC] + [value for value in bounds if value is not None])
    if timeout <= 0 or stopped():
        return ""
    quota = None
    if target[1]:
        from ouroboros.local_model import get_manager
        try:
            local = get_manager().serving_context_evidence() or {}
        except Exception:
            local = {}
        observed = {"kind": "local_serving_metadata", "source": local.get("source")} if local.get("confirmed") else {}
    else:
        from ouroboros.provider_models import claudexor_engine_kwargs, parse_claudexor_model, provider_for_model
        if provider_for_model(target[0], use_local=False) == "claudexor":
            from ouroboros.claudexor_observations import quota_observation
            # Quota first: a read inside the engine, so the catalog's upstream discovery
            # cannot starve it; both share this one budget, and either may fail alone.
            try:
                source, native = parse_claudexor_model(target[0])
            except ValueError:  # no engine binding to read; the catalog check reports it unconfirmed
                source = native = ""
            quota = quota_observation(source, native, target[2], timeout_sec=timeout,
                                      **claudexor_engine_kwargs(target[0])) if source else None
            if stopped():
                return ""
        remaining = timeout - (time.monotonic() - now)
        observed = upstream_transport_reachable(
            ctx.llm, target[0], timeout=remaining, model_role=primary["role"], account_override=target[2],
            observed_after=time.time(), expected_route=None) if remaining > 0 else {}
    if stopped():
        return ""
    facts = {key: observed[key] for key in ("kind", "status_code", "source", "provenance",
             "credential_profile_id", "account_fingerprint") if key in observed}
    facts.setdefault("kind", "local_not_observed" if target[1] else "unconfirmed")
    if quota is not None:
        facts["quota"] = quota
    stamp = observed.get("observed_at") or utc_now_iso()
    owner._primary_route_observation = {"binding": target, "checked_monotonic": now,
                                        "observed_at": stamp, "facts": facts}
    if previous.get("binding") == target and _settled(previous.get("facts")) == _settled(facts):
        return ""
    row = {"primary_binding": target, "observed_at": stamp, "facts": facts, "generation_tested": False}
    if isinstance(getattr(owner, "_execution_trace", None), dict):
        owner._execution_trace.setdefault("primary_route_observations", []).append(row)
    return sanitize_tool_result_for_log(
        f"[PRIMARY ROUTE OBSERVATION] {json.dumps(row)}. Earlier observations are historical. "
        "Metadata does not establish generation recovery."
        + (" Quota facts are the engine's quota-only reading: unknown is not exhaustion and available is not admission."
           if quota is not None else "")
        + (" " + _return_notice(pending) if (pending := (getattr(owner, "route_choice", None) or {}).get("overload_return"))
           else ' Stay on the acting route or choose switch_model(primary="return") / primary="wait".')
        + " Return reprojects context and may change cache reuse.")


def _return_notice(pending):
    from datetime import datetime, timezone

    when = datetime.fromtimestamp(pending["until"], timezone.utc).isoformat()
    if pending.get("awaiting_answer"):
        return "The replacement fallback has not answered yet. No overload return before it gives a usable reply."
    return (f"Owner policy: try the same primary once on the next ordinary round at or after {when}, "
            "unless the route changes. No background generation. An explicit model switch supersedes this.")


def _overload_enabled(owner) -> bool:
    from ouroboros.config import runtime_setting
    from ouroboros.route_choice import box_checked

    return (not getattr(owner, "exact_model_route", False)
            and box_checked(runtime_setting("OUROBOROS_RETURN_AFTER_OVERLOAD", ""), typed=True))


def _home(owner, waiter):
    primary = owner.primary_route
    return list(_prepared_binding(owner, primary["model"], primary["use_local"], primary["role"], waiter))


def primary_overload(owner, failure):
    """Origin shared by first-spare admission and adoption. Only adoption needs a date."""
    from ouroboros.loop_transport import ended_provider_failure
    from ouroboros.model_wait import current_model_wait
    from ouroboros.route_choice import opening_choice

    primary = getattr(owner, "primary_route", None)
    if (failure.get("failure_cause") != "overload" or not primary or not _overload_enabled(owner)
            or getattr(owner, "route_choice", None) != opening_choice(owner) or getattr(owner, "_lead_return_from", None)
            or failure.get("overload_role") != primary["role"] or not failure.get("llm_call_id")
            or failure.get("failure_code") != "provider_transient" or not ended_provider_failure(failure)
            or failure.get("failure_generation") not in ("not_started", "unknown") or failure.get("model_output_received")):
        return None
    binding = _request_binding(failure)
    return binding if binding == _home(owner, current_model_wait()) else None


def carry_overload_return(owner, choice, failure, role, answer):
    """Only on adoption. A second spare inherits the same deadline, never one of its own trial failures."""
    from ouroboros.model_wait import current_model_wait

    previous = getattr(owner, "route_choice", None) or {}
    pending = previous.get("overload_return")
    if pending:
        if not _overload_enabled(owner) or not getattr(owner, "primary_route", None):
            return
        home = _home(owner, current_model_wait())
    else:
        if not failure.get("retry_after_until_ts") or not (home := primary_overload(owner, failure)):
            return
        pending = {"primary": home, "role": owner.primary_route["role"], "until": failure["retry_after_until_ts"],
                   "refusal": failure["llm_call_id"]}
    spare = _request_binding(answer)
    if not spare or spare == home or not answer.get("llm_call_id"):
        return
    if pending["primary"] == home and pending["role"] == owner.primary_route["role"]:
        choice["overload_return"] = {**pending, "spare": spare, "spare_role": role}
        if answer.get("awaiting_answer"):
            choice["overload_return"]["awaiting_answer"] = True
        else:
            choice["overload_return"].pop("awaiting_answer", None)


def request_due_return(limit, transport_wait) -> bool:
    """One ordinary round after owner controls, never a timer, continuation resend or recovery call."""
    owner, usage = limit.tools._ctx, limit.accumulated_usage
    choice = getattr(owner, "route_choice", None) or {}
    if not (pending := choice.get("overload_return")):
        return False
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY, TIMEOUT_REPEAT_KEY, round_sent_before
    from ouroboros.loop_output_exhaustion import RECORD_KEYS
    from ouroboros.model_wait import current_model_wait
    from ouroboros.owner_model import primary_action
    from ouroboros.transport_custody import LEGACY_RESUME_SEND_KEY

    waiter = current_model_wait()
    role = getattr(owner.context_fit_plan, "model_role", None) or getattr(owner, "_lead_role", None)
    if (choice.get("source") != "fallback" or not _overload_enabled(owner) or not getattr(owner, "primary_route", None)
            or pending["role"] != owner.primary_route["role"] or pending["primary"] != _home(owner, waiter)
            or pending["spare_role"] != role
            or pending["spare"] != list(_prepared_binding(owner, limit.active_model, limit.active_use_local, role, waiter))):
        choice.pop("overload_return")
        return False
    if (pending.get("spare_round") == limit.round_idx or pending.get("awaiting_answer") or time.time() < pending["until"]
            or transport_wait is not None or round_sent_before(usage, limit.round_idx)
            or not usage.keys().isdisjoint((TIMEOUT_REPEAT_KEY, RESTORED_UNKNOWN_ROUND_KEY, LEGACY_RESUME_SEND_KEY,
                                           "_pending_transport_outcome", *RECORD_KEYS))
            or getattr(owner, "_late_report_ref", None)):
        return False
    primary_action(owner, "return")  # replaces the choice before a send; a failed trial cannot arm another one
    owner.route_choice["overload_trial"] = pending
    owner._pending_handover_reason = "overload_return"
    prior = (getattr(owner, "_route_facts_pending", "") or "").removesuffix(_SPARE_CLOSING).rstrip()
    owner._route_facts_pending = (prior + "\n[ROUTE FACTS] The primary's overload delay elapsed. This ordinary request tries "
                                  "the primary again under the owner's return policy. This is not proof of recovery.").lstrip()
    return True


def save_return_point(limit, *, ordinary=False, model_call=None):
    """Require the same write before spare and trial sends. Never park inside a reservation."""
    import logging

    from ouroboros import working_checkpoint
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted, owner_control_reason
    from ouroboros.owner_model import apply_current, pending_choice

    ctx = limit.tools._ctx
    for retry in (False, True):
        try:
            if not working_checkpoint.save_round(limit, "ready", force=True, model_call=model_call):
                raise OSError("No working checkpoint root for the pending overload return")
        except OSError:
            if reason := owner_control_reason():
                # The physical sender must record release before the loop acts on a control.
                if limit.accumulated_usage.get("_return_claim") or getattr(model_call, "physical_send_claim", None):
                    raise PhysicalDispatchInterrupted(reason) from None
                raise ModelWaitInterrupted(reason) from None
            if retry:
                raise
            logging.getLogger(__name__).warning("Retrying the overload return checkpoint", exc_info=True)
        else:
            break
    if ordinary:
        working_checkpoint.flush_content_acks(ctx)
        if retry and pending_choice(ctx):
            apply_current(ctx)
            raise ModelWaitInterrupted("owner_model")


def claim_return(call, reservation):
    """The primary trial owns one reservation. Save before dispatch even if the request itself did not change."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import current_model_wait
    from ouroboros.owner_model import pending_choice
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
    from ouroboros.working_checkpoint import save_model_call

    usage, task_id, model = call.accumulated_usage, call.task_id, call.active_model
    role = call.tools._ctx.route_choice["overload_trial"]["role"]
    waiter = current_model_wait()
    if return_interrupted(usage, usage):
        raise PhysicalAttemptPreconditionFailed("primary return already claimed", attempt_id=reservation.attempt_id)
    usage["_return_claim"] = {"attempt_id": reservation.attempt_id, "ledger_root": str(reservation.drive_root),
                              "task_id": task_id, "model": model}
    save_model_call(require_scope=True)
    # Arbitrate after the checkpoint write, including any retry.
    if pending_choice(call.tools._ctx):
        raise PhysicalDispatchInterrupted("owner_model")
    if overload_account(call, role, waiter) is None:
        raise PhysicalDispatchInterrupted("route_moved")


def note_unconfirmed_claim(usage, attempt_id, model):
    """The checkpoint alone proves neither dispatch nor release. Keep stronger evidence if recorded."""
    pending = usage.get("_pending_transport_outcome")
    if not isinstance(pending, dict) or pending.get("physical_attempt_id") != attempt_id:
        usage["_pending_transport_outcome"] = {"physical_attempt_id": attempt_id, "model": model,
                                               "outcome": "unknown", "dispatch_unconfirmed": True}


def return_interrupted(saved, usage):
    """An interrupted execution cannot grant itself the same trial, even when continued under a new task ID."""
    claim = saved.get("_return_claim")
    if not claim:
        return False
    from ouroboros.transport_custody import reservation_released

    if reservation_released(claim, claim["task_id"]):
        usage.pop("_return_claim", None)
        return False
    usage["_return_claim"] = claim
    usage["_last_llm_error_kind"] = "provider_outcome_unknown"
    note_unconfirmed_claim(usage, claim["attempt_id"], claim["model"])
    return True


def overload_account(call, role, waiter):
    """Recheck after fit, then carry the request's account choice by value (empty Auto, never a later pin)."""
    from ouroboros.route_choice import ROUTE_MOVED_WAKE, following_moved, live_route_scope

    owner = call.tools._ctx
    trial = (owner.route_choice or {}).get("overload_trial")
    if trial and trial.get("spent"):
        # A spare's write-ahead step owns the checked binding, including an explicit empty Auto.
        return call.physical_send_claim.target[2]
    with live_route_scope():
        if (trial and trial["role"] == role and not following_moved(owner) and _overload_enabled(owner)
                and trial["primary"][:2] == [call.active_model, call.active_use_local] and trial["primary"] == _home(owner, waiter)):
            if not getattr(owner, "_primary_return_requested", None):  # restored before a proved-unsent dispatch
                record_primary_return_request(owner, call.active_model, call.active_use_local, role)
            return trial["primary"][2]
    call.accumulated_usage["_last_llm_error_kind"] = ROUTE_MOVED_WAKE
    record_round_route_result(call, role, accepted=False, withheld=True)
    return None


def record_primary_return_request(owner, model: str, use_local: bool, role: str) -> None:
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.utils import utc_now_iso

    waiter = current_model_wait()
    row = {"status": "requested", "at": utc_now_iso()}
    if trial := (getattr(owner, "route_choice", None) or {}).get("overload_trial"):
        row.update(reason="overload_return", refusal=trial["refusal"], retry_after_until_ts=trial["until"],
                   requested_binding=tuple(trial["primary"]))
    else:
        row["requested_binding"] = route_binding(model, use_local, role, overrides=waiter.overrides if waiter else None)
    from ouroboros.lead_fact import requested_return

    requested_return(owner)
    owner._primary_return_requested = row
    if isinstance(getattr(owner, "_execution_trace", None), dict):
        owner._execution_trace.setdefault("primary_return_requests", []).append(row)


def _request_binding(receipt: dict) -> list | None:
    """Use the accepted request's model, locality and pin (or Auto), not its serving account."""
    from ouroboros.provider_models import provider_for_model

    name, local = receipt.get("model"), receipt.get("use_local")
    if not isinstance(name, str) or not name or not isinstance(local, bool):
        return None
    account = call_account(receipt) if provider_for_model(name, use_local=local) == "claudexor" else ""
    return [name, local, account] if account is not None else None


def record_round_route_result(ctx, role: str, *, accepted: bool, own_call: dict | None = None, withheld=False) -> None:
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.utils import utc_now_iso

    owner = ctx.tools._ctx
    waiter = current_model_wait()
    observed = dict(ctx.accumulated_usage.get("_model_route") or {})
    request = getattr(owner, "_primary_return_requested", None)
    owner._primary_return_requested = None
    target = request["requested_binding"] if request and request.get("reason") == "overload_return" else None
    trial = (getattr(owner, "route_choice", None) or {}).get("overload_trial") or {}
    if target or trial.get("spent"):  # the return walk also sends its checked binding by value
        binding = tuple(_request_binding(own_call or {}) or ()) if accepted else target
    else:
        binding = route_binding(ctx.active_model, ctx.active_use_local, role, overrides=waiter.overrides if waiter else None)
    if accepted:
        ctx.accumulated_usage.pop("_return_claim", None)
        if target:
            owner.route_choice.pop("overload_trial", None)
    if request:
        # Only the requested route's own accepted reply is a return; a reply that a
        # fallback or wait reroute produced in that round answered on another route.
        status = ("no_accepted_response" if not accepted else "accepted_response"
                  if tuple(binding) == tuple(request["requested_binding"]) else "answered_by_other_route")
        outcome = {**request, "at": utc_now_iso(), "status": status}
        if not withheld and not (target and not accepted and not ctx.accumulated_usage.get("_return_claim")):
            outcome.update(actual_binding=binding, model_route=observed)
        ctx.accumulated_usage.setdefault("primary_return_results", []).append(outcome)
        if isinstance(getattr(owner, "_execution_trace", None), dict):
            owner._execution_trace.setdefault("primary_return_results", []).append(outcome)
    if not accepted:
        return
    from ouroboros.lead_fact import accepted_return

    accepted_return(owner, ctx.active_model, ctx.active_use_local, role, binding, requested=target)
    primary, call = getattr(owner, "primary_route", None), accepted_call(ctx.accumulated_usage, getattr(ctx, "round_idx", None))
    if isinstance(primary, dict) and primary.get("model") and call:
        if (role == primary["role"] and own_call and (call_id := call.get("llm_call_id"))
                and call_id == own_call.get("llm_call_id")):
            ctx.accumulated_usage[PRIMARY_CALL_KEY] = {**call, "request_binding": _request_binding(own_call)}
        if not trial.get("spent") and tuple(binding) == (target or tuple(_home(owner, waiter))):
            owner._primary_view = None  # the primary answered on its own view: nothing is held for a return any more
    previous = getattr(owner, "_accepted_route_binding", None)
    previous_observed = getattr(owner, "_accepted_model_route", None)
    owner._accepted_route_binding = binding
    owner._accepted_model_route = observed
    if previous == binding and previous_observed == observed:
        return
    row = {"from_binding": previous, "to_binding": binding, "status": "accepted_response", "at": utc_now_iso(),
           "model_route": observed}
    ctx.accumulated_usage.setdefault("accepted_routes", []).append(row)
    if isinstance(getattr(owner, "_execution_trace", None), dict):
        owner._execution_trace.setdefault("accepted_routes", []).append(row)


def held_primary_view(owner, plan, start_mode, *, model: str, use_local: bool, role: str):
    """The plan and start mode a route switch rebinds from.

    The first departure from the task's primary holds the view it showed there, keyed to the primary's model and
    locality: rebinds before adoption (a walk candidate, its observed account, a wait card's choice) still read the
    primary as acting and never replace it. A return to the primary resumes the held view, so the narrowing another
    route's window wrote into every book leaves with that route, while the primary's own lowering (its start fit, a
    real overflow before it left) and my forms selected meanwhile (``hold_selection``) stay, and the window of the
    account now serving it may narrow the view again. Accounts are not part of this identity: one model shows one
    view, and an account is not reliably known while a walk or a wait card is still switching. So a fallback on the
    primary's model with another account keeps the view it is shown, as before. The primary and the target are the
    models their roles resolve to under the owner's wait-card choices, while the acting pair is the route that showed
    the view (a card writes its choice before this rebind). A switch on the same route (account rotation, a wait's
    reprepare) or to a primary whose model changed meanwhile never raises the mode. The hold is in memory only;
    after a restart a return keeps the acting view.
    """
    primary = getattr(owner, "primary_route", None)
    if not isinstance(primary, dict) or not primary.get("model"):
        return plan, start_mode
    from ouroboros.model_slots import kept_route_binding
    from ouroboros.model_wait import current_model_wait

    overrides = getattr(current_model_wait(), "overrides", None)
    home = kept_route_binding(str(primary["model"]), bool(primary["use_local"]), primary["role"], overrides=overrides)[:2]
    acting = (str(getattr(owner, "active_model", "") or ""), bool(getattr(owner, "active_use_local", False)))
    target = kept_route_binding(str(model or ""), bool(use_local), role, overrides=overrides)[:2]
    held = getattr(owner, "_primary_view", None)
    if held is not None and (held[0] != home or held[1].core_sha256 != plan.core_sha256):
        held = owner._primary_view = None  # another primary or core: that view is no longer the primary's own
    if held is None and acting == home != target:
        owner._primary_view = (home, plan)
    elif held is not None and target == home != acting:
        return held[1], held[1].initial_mode
    return plan, start_mode


def hold_selection(owner, addresses, *, owner_note: bool) -> None:
    """Forms I select stay mine (``_view_forms``): each applied selection's addresses in the order I gave and applied
    them, an address chosen again moving to its latest place, so the list never outgrows the forms there are; the rows
    of my human my note took in with them (``memory_floor.capsule_rows``: beside a range, the open rows it groups)
    stand before them as rows I named. Replayed in that order on another level or capture
    (``memory_floor.level_with``: a Max I ask back, ``loop_routes._max_frame``; a cold restore, ``restored_selection``)
    it does what my choices did, a later one still undoing or unfolding an earlier one (a page's link, its lead, its
    link again; a list, then a note's label or ``:whole``); the window's other cuts never enter it. While another route
    acts they stand on the held primary view too; a form the held view cannot take without folding other owner words
    releases the hold, so a return keeps the acting view with my choice instead of losing it."""
    if not addresses:
        return
    from ouroboros.memory_floor import capsule_rows, kept_level, select_view
    from ouroboros.section_floor import own_view

    taken_in = capsule_rows(getattr(owner, "context_fit_plan", None), addresses,
                            getattr(owner, "active_context_mode", "") or "max") if owner_note else {}
    selected = [*(f"F7:{ident}" for ident in taken_in), *addresses]
    history = [*(getattr(owner, "_view_forms", None) or ()), *selected]
    owner._view_forms = list(reversed(dict.fromkeys(reversed(history))))
    held = getattr(owner, "_primary_view", None)
    if held is None:
        return
    plan, mode = own_view(held[1]), held[1].initial_mode  # the capture select_view draws from, a kept start aside
    try:
        if any(form.startswith("F7a:") for form in addresses):
            snapshot = plan.core.memory_view
            if waiting_ranges(snapshot, kept_level(snapshot, plan.projection(mode).memory_facts), owner._view_forms):
                owner._primary_view = None
                return
        owner._primary_view = (held[0], select_view(plan, mode, selected, owner_note=owner_note))
    except ValueError:
        owner._primary_view = None


WAITS = " (it waits: my human's newer words there keep their own addresses)"  # a range a replay holds back


def _unnamed_words(snapshot, shown, forms) -> bool:
    """``shown`` (a level's addressed ids by step) keeps uncovered words of my human at their own addresses that no row
    I chose names: the window shortened them, and no note of mine covers them."""
    named = {form[3:] for form in forms if form.startswith("F7:")}
    unnamed = set(shown.get("F7", ())) - named
    return bool(unnamed) and any(row["address"] in unnamed and not (row.get("carried") or row.get("immune"))
                                 for row in (snapshot.room or {}).get("lane1") or ())


def waiting_ranges(snapshot, level, forms) -> list:
    """My ranges of rows (``F7a``) that wait on ``level`` (``replay_forms``): it holds none, beside such words."""
    shown = dict(level.addressed)
    return [] if shown.get("F7a") or not _unnamed_words(snapshot, shown, forms) else [
        form for form in forms if form.startswith("F7a:")]


def replay_forms(snapshot, level, forms, absent: list):
    """``(level, waiting)``: the forms I chose replayed in my order on ``level`` of a capture (``memory_floor.level_with``
    with my note's authority; ``absent`` collects what this capture lacks) and the ranges that wait. A range of rows
    (``F7a``) never takes in uncovered words of my human that no row I chose names (``_unnamed_words``): they keep
    their own addresses and the range stays in my list. Where ``level`` already held the range (it stood there with
    them, or it is the window's own cut), nothing waits; a walk never adds such words to a range (``fit_memory_view``)."""
    from ouroboros.memory_floor import level_with

    chosen = level_with(snapshot, level, forms, owner_note=True, refused=absent)
    shown = dict(chosen.addressed)
    if not shown.get("F7a") or dict(level.addressed).get("F7a") or not _unnamed_words(snapshot, shown, forms):
        return chosen, []
    ranges = [form for form in forms if form.startswith("F7a:")]
    return level_with(snapshot, level, [form for form in forms if form not in ranges], owner_note=True, refused=[]), ranges


class FormReplay:
    """``choose_level`` of a fit (``context_fit._view_projections``): the forms I chose replayed on each level it prices,
    reusing only the last result; numeric prices already have their own memo. ``absent`` names what this capture lacks. A capture that
    cannot read my memory now (``journal_unreadable``, an import still filling it) takes none and proves none gone."""

    def __init__(self, forms) -> None:
        self.forms, self.absent, self.last, self.snapshot = tuple(forms), [], None, None

    def __call__(self, snapshot, level):
        if snapshot is not self.snapshot:
            self.snapshot, self.last = snapshot, None
            self.absent.clear()
        if not snapshot.active:
            return level
        if self.last is None or level != self.last[0]:
            absent: list = []
            self.last = level, replay_forms(snapshot, level, self.forms, absent)[0]
            self.absent[:] = list(dict.fromkeys(absent))
        return self.last[1]

    def waiting(self, facts) -> list:
        """The ranges that wait on the level a projection's ``facts`` name (``memory_floor.kept_level``)."""
        from ouroboros.memory_floor import kept_level

        snapshot = self.snapshot
        return [] if snapshot is None or not snapshot.active else waiting_ranges(snapshot, kept_level(snapshot, facts), self.forms)


def form_replay(owner, plan=None):
    """A ``FormReplay`` of the forms I chose (``_view_forms``) for work my human runs in Max (``plan``'s, else the work's
    own plan): there a Max I ask back and a restore keep them. None where I chose none, or my human chose Low or Nano:
    their view is theirs, my earlier choices replayed nowhere."""
    forms = tuple(getattr(owner, "_view_forms", None) or ())
    plan = getattr(owner, "context_fit_plan", None) if plan is None else plan
    return FormReplay(forms) if forms and getattr(plan, "preferred_mode", "") == "max" else None


def restored_selection(owner, plan, messages: list):
    """``plan``, a cold restore's new capture before its route fits it (``owner_wait.rebind_restored_route``), with the
    forms I chose replayed in my order on each of its views (``replay_forms``): that fit then counts and keeps them,
    and its view shows them, as the work I left did, whether or not a Max I asked back still waits; its walk prices
    every cut with them again (``FormReplay``, ``loop_model_call._rebind_context_fit_plan``). An address this capture
    lacks leaves my list; it and a range that waits are named once in a host row of ``messages``. Unchanged where
    there is no such replay (``form_replay``: none chosen, or my human's own Low or Nano), the capture holds no memory,
    cannot read it now (``journal_unreadable``, an import still filling it: that proves no form gone, so my list stays
    whole) or a replay fails (logged)."""
    from ouroboros.memory_floor import MODES, kept_level, select_view

    forms, memory = list(getattr(owner, "_view_forms", None) or ()), getattr(getattr(plan, "core", None), "memory_view", None)
    absent, waiting, chosen = [], [], plan
    try:
        snapshot = memory if form_replay(owner, plan) is not None else None
        for mode in MODES if snapshot is not None and snapshot.active else ():
            if getattr(plan, f"{mode}_projection", None) is not None:
                waits = replay_forms(snapshot, kept_level(snapshot, chosen.projection(mode).memory_facts), forms, absent)[1]
                waiting += waits
                chosen = select_view(chosen, mode, [form for form in forms if form not in waits], owner_note=True, refused=[])
    except Exception:  # an optional replay never costs the restore its work: the capture stays as it was
        log.warning("The forms I chose could not be replayed on this capture", exc_info=True)
        return plan
    absent, waiting = list(dict.fromkeys(absent)), list(dict.fromkeys(waiting))
    if absent:
        owner._view_forms = [form for form in forms if form not in absent]
    if absent or waiting:
        from ouroboros.loop_messages import _append_or_merge_user_message

        _append_or_merge_user_message(messages, "[Context view] The memory forms I chose stand on this capture of my "
                                      "memory too, except these, which this capture does not take: "
                                      f"{', '.join([*absent, *(form + WAITS for form in waiting)])}.")
    return chosen


def _record_authoring_handover(
    tool_ctx: Any,
    *,
    from_model: str,
    to_model: str,
    reason: str,
    tool_calls_at_handover: int,
) -> None:
    """Open the successor’s handover after the predecessor used tools. Trace and usage share its row."""
    source = str(from_model or "").strip()
    target = str(to_model or "").strip()
    if not source or not target or source == target or tool_calls_at_handover < 1:
        return
    row = {
        "from_model": source,
        "to_model": target,
        "reason": str(reason or "host_route_change"),
        "tool_calls_at_handover": int(tool_calls_at_handover),
        "reply_observed": True,
        "recovery_prompted": False,
        "status": "pending",
    }
    tool_ctx._authoring_handover = row
    usage = getattr(tool_ctx, "_accumulated_usage", None)
    if isinstance(usage, dict):
        handovers = usage.setdefault("authoring_handovers", [])
        if isinstance(handovers, list):
            handovers.append(row)
    trace = getattr(tool_ctx, "_execution_trace", None)
    if isinstance(trace, dict):
        trace.setdefault("route_handovers", []).append(row)


def observe_authoring_response(tool_ctx: Any, model: str, *, forced: bool = False) -> None:
    """Only a reply transfers authorship. Failed attempts leave the host's reason for the next reply."""
    reason = getattr(tool_ctx, "_pending_handover_reason", None)
    tool_ctx._pending_handover_reason = None
    handover = getattr(tool_ctx, "_authoring_handover", None) or {}
    trace = getattr(tool_ctx, "_execution_trace", None) or {}
    usage = getattr(tool_ctx, "_accumulated_usage", None) or {}
    source = (getattr(tool_ctx, "_completion_observation", None) or {}).get("model")
    if not handover and model and reason != "mind_switch":
        # Restore reunites this execution's two copies, but an old route pair proves no reply. Only its target's
        # actual reply attaches the row, and not after an author the pair does not name or a switch the mind made.
        routes, rows = trace.get("route_handovers"), usage.get("authoring_handovers")
        if (isinstance(routes, list) and routes and isinstance(rows, list) and rows
                and (row := routes[-1]) is rows[-1] and isinstance(row, dict) and row.get("to_model") == model
                and source in (None, row.get("from_model")) and row.get("reply_observed") is not True
                and (row.get("status") == "pending" or (row.get("status") == "incomplete"
                    and trace.get("authoring_handover_incomplete") is row))):
            row["reply_observed"] = True
            tool_ctx._authoring_handover = row
            return
    if not (reason or handover or forced):
        return
    if not source:  # A retry under a new ID retains the predecessor's accepted routes in the trace.
        routes = usage.get("accepted_routes") or trace.get("accepted_routes") or []
        previous = routes[-1].get("to_binding") if routes else None
        source = previous[0] if previous else None
    if reason == "mind_switch":
        if handover and model != handover.get("to_model"):
            tool_ctx._authoring_handover = None  # its previous author made no selection
        return
    _record_authoring_handover(tool_ctx, from_model=source, to_model=model, reason=reason or "route_change",
                               tool_calls_at_handover=len(trace.get("tool_calls") or []))

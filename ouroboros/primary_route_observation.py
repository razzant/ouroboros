"""Task-bound facts about the primary route while another route acts.

A host-driven switch renders its facts once, from what the host recorded: both bindings,
the triggering attempt's own failure, the answering call's own money and the primary's last
accepted call with the binding it answered on. Observations are changed, dated,
non-generating metadata at natural round boundaries; cadence bounds that work independently
of retry cooldown. The mind chooses whether to return; only an accepted real response
records a route transition.
"""
from __future__ import annotations

import json
import time
from typing import Any

OBSERVATION_INTERVAL_SEC = 120.0
OBSERVATION_TIMEOUT_SEC = 3.0
#: The primary's own last accepted call (``_last_round_cache_usage`` shape) and the ``binding`` it answered on.
PRIMARY_CALL_KEY = "_primary_accepted_call"
#: This round's provider content refusals (``note_content_refusal``) with what their calls' rows lack: the upstream,
#: the money as reported and the provider's own words. Read with the round's ``llm_call_refs`` rows, keyed to that
#: round: by the next own request, which tells or drops it (``refusal_facts``), or by the round's end
#: (``round_failure_words``); another round's are dropped. In this process's memory only: no checkpoint keeps it.
ROUND_REFUSALS_KEY = "_round_refusals"
#: A spare's closing: the means open to it, no advice (``route_facts_text``; ``with_refusal_facts`` read by a spare).
_SPARE_CLOSING = ('Facts, not an instruction: stay on this route, return with switch_model(primary="return") '
                  '(the next real request tests the primary; a refusal there moves on to configured routes again), '
                  'or return and wait for it with switch_model(primary="wait"). '
                  "No timer returns this task; a primary-route observation, when shown, "
                  "is non-generating metadata and never proves that the primary generates.")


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
                    "_last_llm_status_code", "_last_llm_provider_code", "_last_llm_route_withheld")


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


def fallback_route_words(tool_ctx, model: str, use_local: bool, role: str, waiter, *, pin_note: bool = False,
                         own_call: dict | None = None) -> str:
    """A configured route in the owner's words. Before its send (``own_call`` None) it is named by what the dispatch
    will use: a task-local wait override replaces the configured choice for this role, or selects Auto, so the same
    binding speaks here as at the send. After a send, ``own_call`` is the record that call left: it names the route
    (``call_route``) and its account is the one its request carried (``call_account``); a record naming none, or no
    call of its own (``{}``), names no account."""
    from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option, route_binding, task_model_binding
    from ouroboros.provider_models import provider_for_model

    overrides = waiter.overrides if waiter else None
    if own_call is None:
        name, local, _account = route_binding(model, use_local, role, overrides=overrides)
        _role, bound = task_model_binding({"model_role": role, "task_metadata": getattr(tool_ctx, "task_metadata", {})},
                                          overrides=overrides)
        account = bound.strip() if bound is not None else str(model_role_option(MODEL_ACCOUNTS_KEY, role, model=name) or "")
    else:
        (name, local), account = call_route(own_call, model, use_local), call_account(own_call)
    note = ""
    if provider_for_model(name) == "claudexor" and account is not None:
        note = f" (account: {account or 'Auto'}{'; pinned account: siblings were not tried' if pin_note and account else ''})"
    return f"{name}{' (local)' if local else ''}{note}"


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
    from ouroboros.loop_messages import cached_tariff_text
    from ouroboros.model_slots import route_binding
    from ouroboros.provider_models import provider_for_model

    primary = getattr(tool_ctx, "primary_route", None)
    if not isinstance(primary, dict) or not primary.get("model"):
        return ""
    overrides = waiter.overrides if waiter else None
    target = route_binding(primary["model"], bool(primary["use_local"]), primary["role"], overrides=overrides)

    def label(binding, route_role: str) -> str:
        name, local, account = binding
        if local:
            return f"{name} (local) (role {route_role})"
        provider = provider_for_model(name)  # the configured transport, never a payment basis
        account_text = f"; account {account or 'Auto'}" if provider == "claudexor" and account is not None else ""
        return f"{name} (role {route_role}{account_text}) via {provider}"

    usage = usage or {}
    call = accepted_call(usage, round_idx) if answered else {}
    reported = event_token_counts(call) if isinstance(call.get(REPORTED_TOKENS_KEY), dict) else {}

    def tariff(name: str, local: bool, provider: str = "") -> str:
        provider = provider or ("local" if local else provider_for_model(name))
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
    answered_on = prior.get("binding")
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
    detail = ", ".join(template.format(failure[key]) for key, template in (  # the recorded code may be a type name
        ("status_code", "HTTP {}"), ("provider_code", "code {}"), ("resource_refusal", "resource refusal {}"))
        if failure.get(key))
    meaning = {"provider_outcome_unknown": " That attempt's outcome and cost stay unknown.",
               "transport_unavailable": " The complete request did not reach the provider; generation did not start."}.get(code, "")
    error = (f" Recorded error text: {json.dumps(str(failure['error']), ensure_ascii=False)}."
             if failure.get("error") else "")
    acting = (route_binding(model, use_local, role, overrides=overrides) if own_call is None
              else (*call_route(own_call, model, use_local), call_account(own_call)))
    from ouroboros.lead_fact import chooser_words, primary_basis

    chooser = chooser_words(primary_basis(tool_ctx), (getattr(tool_ctx, "task_metadata", None) or {}).get("lead"))
    return (f"[ROUTE FACTS] This task's primary route is {label(target, primary['role'])}"
            f"{'; ' + chooser if chooser else ''}; "
            f"{label(acting, role)} "
            f"{'answered this round' if answered else 'is now acting without a usable answer this round'} after "
            f"{failure.get('model') or failed_model} failed with {code}{f' ({detail})' if detail else ''} at {failure.get('ts') or 'an unrecorded time'}"
            f"{f' (its engine dated a reset at {reset})' if reset else ''}.{meaning}{error} {answer} {before} {_SPARE_CLOSING}")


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
    from ouroboros.loop_transport import _DIAGNOSTIC_POINTER, _OWNER_QUOTE_LIMIT, _failure_words

    failure, answer = usage.get("_last_llm_failure") or {}, usage.get("_last_llm_provider_answer") or {}
    if not fresh or failure.get("model") != model:
        return ""
    # The round's own verdict: the seam may have recognised size after the row was written (``cited_limit_refusal``).
    kind = str(usage.get("_last_llm_error_kind") or failure.get("failure_code") or "")
    fields = usage.get("_last_llm_provider_fields") or {}
    words, codes = {}, {}
    for who, text, history in answer.get("said") or ():  # the current path, and the quoted sentence wherever it stood
        if not history or text == answer.get("sentence"):
            words.setdefault(who, {})[text[:_OWNER_QUOTE_LIMIT] + ('" [cut here] "' if len(text) > _OWNER_QUOTE_LIMIT else "")] = None
    for who, code in answer.get("codes") or ():
        codes.setdefault(who, []).append(code)
    said = [f'{who or "the provider"} said "{" / ".join(texts)}"' + (f' (code {", ".join(codes[who])})' if who in codes else "")
            for who, texts in words.items()]
    said += [f'its {label} was "{fields[key]}"' for key, label in (("code", "typed error code"), ("parameter", "parameter"))
             if isinstance(fields.get(key), str) and fields[key].strip()]
    estimate, raw, window = (usage.get(f"_context_{name}") for name in ("prompt_estimate", "raw_input_tokens", "window"))
    density = ("at the density of this conversation's own last accepted request"
               if usage.get("_context_anchor_input_tokens") is not None else "density not measured on this conversation")
    size = (f" That request: input estimated {int(estimate):,} tokens from about {int(raw or 0) * 4:,} characters "
            f"({density}), reply allowance {int(usage.get('_context_reply_allowance_tokens') or 0):,}"
            f"{'; ' + window['text'] if isinstance(window, dict) and window.get('text') else ''}." if estimate else "")
    if kind == "context_overflow":
        basis = (f"a cited {answer['limit']:,} equal to the {answer.get('limit_kind')} limit of {answer.get('declaration')}"
                 if answer.get("limit") else _BASIS_WORDS.get(str(answer.get("basis") or ""), "its own measurement"))
        did = f"The host read it as a size refusal by {basis}; that route gave no answer."
    else:
        did = f"The host filed it as {_failure_words(kind)}, established no size cause and changed nothing in the request for it."
    return (f"[ATTEMPT FACTS] The attempt before this request, on {model}{' (local)' if use_local else ''}, ended without "
            f"a usable answer at {failure.get('ts') or 'an unrecorded time'}{' with HTTP ' + str(failure['status_code']) if failure.get('status_code') else ''}"
            f"{': ' + '; '.join(said) if said else '; it carried no sentence the host can quote'}.{size} {did}"
            + (f" {_DIAGNOSTIC_POINTER}" if "[cut here]" in "".join(said) else ""))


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
    if not (usage.get(ROUND_REFUSALS_KEY) and (facts := refusal_facts(usage, ctx.round_idx))):
        return pending  # the common request: no answered earlier round's refusal is kept
    from ouroboros.model_wait import current_model_wait

    bindings = primary_and_acting(ctx, current_model_wait())
    spare = bool(bindings) and bindings[0] != bindings[1] and _SPARE_CLOSING not in pending
    return "\n\n".join(filter(None, (pending, f"[ROUTE FACTS] {facts} "
                                              f"{_SPARE_CLOSING if spare else 'Facts, not an instruction.'}")))


def round_failure_words(usage: dict, round_idx) -> str:
    """Every failure of round ``round_idx`` when its calls met a provider content refusal (its rows say so, kept record
    or not), each kind in the host's words with the routes that met it and how often; "" for any other round (the
    forced final's prompt, the terminal)."""
    from ouroboros.loop_transport import _failure_words

    kinds: dict = {}
    for row in _round_rows(usage, round_idx):
        if code := row.get("failure_code"):
            routes, route = kinds.setdefault(code, {}), _ask_route(row)
            routes[route] = routes.get(route, 0) + 1
    return "" if "content_filter" not in kinds else " This round's failed asks: " + "; ".join(
        f"{_failure_words(code)} on " + ", ".join(f"{route} {_times(count)}" for route, count in routes.items())
        for code, routes in kinds.items()) + "."


def unasked_refusal_row(usage: dict, model: str, use_local: bool) -> str:
    """The feed's row for the acting route's content refusal when no configured route is asked after it (none
    configured, every one cooling, an exact route, a declared wait): the refusal and its words, no attempt claimed."""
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
    from ouroboros.model_slots import route_binding, task_model_binding

    owner = ctx.tools._ctx
    primary, overrides = getattr(owner, "primary_route", None), waiter.overrides if waiter else None
    if getattr(owner, "exact_model_route", False) or not isinstance(primary, dict) or not primary.get("model"):
        return None
    role, _ = task_model_binding({"task_metadata": getattr(owner, "task_metadata", {})},
                                context_fit_plan=ctx.context_fit_plan, overrides=overrides)
    return (route_binding(primary["model"], bool(primary["use_local"]), primary["role"], overrides=overrides),
            route_binding(ctx.active_model, ctx.active_use_local, role, overrides=overrides))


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
        if provider_for_model(target[0]) == "claudexor":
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
        + ' Stay on the acting route or choose switch_model(primary="return") / primary="wait". '
        "Return reprojects context and may change cache reuse.")


def record_primary_return_request(owner, model: str, use_local: bool, role: str) -> None:
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.utils import utc_now_iso

    waiter = current_model_wait()
    row = {"requested_binding": route_binding(model, use_local, role, overrides=waiter.overrides if waiter else None),
           "status": "requested", "at": utc_now_iso()}
    from ouroboros.lead_fact import requested_return

    requested_return(owner)
    owner._primary_return_requested = row
    if isinstance(getattr(owner, "_execution_trace", None), dict):
        owner._execution_trace.setdefault("primary_return_requests", []).append(row)


def record_round_route_result(ctx, role: str, *, accepted: bool) -> None:
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait
    from ouroboros.utils import utc_now_iso

    owner = ctx.tools._ctx
    waiter = current_model_wait()
    binding = route_binding(ctx.active_model, ctx.active_use_local, role, overrides=waiter.overrides if waiter else None)
    observed = dict(ctx.accumulated_usage.get("_model_route") or {})
    request = getattr(owner, "_primary_return_requested", None)
    owner._primary_return_requested = None
    if request:
        # Only the requested route's own accepted reply is a return; a reply that a
        # fallback or wait reroute produced in that round answered on another route.
        status = ("no_accepted_response" if not accepted else "accepted_response"
                  if tuple(binding) == tuple(request["requested_binding"]) else "answered_by_other_route")
        outcome = {**request, "actual_binding": binding, "model_route": observed, "at": utc_now_iso(), "status": status}
        ctx.accumulated_usage.setdefault("primary_return_results", []).append(outcome)
        if isinstance(getattr(owner, "_execution_trace", None), dict):
            owner._execution_trace.setdefault("primary_return_results", []).append(outcome)
    if not accepted:
        return
    from ouroboros.lead_fact import accepted_return

    accepted_return(owner, ctx.active_model, ctx.active_use_local, role, binding)
    primary, call = getattr(owner, "primary_route", None), accepted_call(ctx.accumulated_usage, getattr(ctx, "round_idx", None))
    if (isinstance(primary, dict) and primary.get("model") and call
            and tuple(binding) == route_binding(primary["model"], bool(primary["use_local"]), primary["role"],
                                                overrides=waiter.overrides if waiter else None)):
        ctx.accumulated_usage[PRIMARY_CALL_KEY] = {**call, "binding": list(binding)}  # its own facts and binding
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
    from ouroboros.model_slots import route_binding
    from ouroboros.model_wait import current_model_wait

    overrides = getattr(current_model_wait(), "overrides", None)
    home = route_binding(str(primary["model"]), bool(primary["use_local"]), primary["role"], overrides=overrides)[:2]
    acting = (str(getattr(owner, "active_model", "") or ""), bool(getattr(owner, "active_use_local", False)))
    target = route_binding(str(model or ""), bool(use_local), role, overrides=overrides)[:2]
    held = getattr(owner, "_primary_view", None)
    if held is not None and (held[0] != home or held[1].core_sha256 != plan.core_sha256):
        held = owner._primary_view = None  # another primary or core: that view is no longer the primary's own
    if held is None and acting == home != target:
        owner._primary_view = (home, plan)
    elif held is not None and target == home != acting:
        return held[1], held[1].initial_mode
    return plan, start_mode


def hold_selection(owner, addresses, *, owner_note: bool) -> None:
    """Forms I select while another route acts stay mine on the held primary view too; a form the held view
    cannot take releases the hold, so a return keeps the acting view with my choice instead of losing it."""
    held = getattr(owner, "_primary_view", None)
    if held is None or not addresses:
        return
    from ouroboros.memory_floor import select_view

    try:
        owner._primary_view = (held[0], select_view(held[1], held[1].initial_mode, addresses, owner_note=owner_note))
    except ValueError:
        owner._primary_view = None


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

"""A round that met a typed Codex denial and holds an attempt whose outcome stays unknown goes no further: no send and
no quota card, whatever custody record is pending and whatever Settings does meanwhile; the run ends on that attempt.
A refusal kept by value still survives a Settings edit in a round without a denial. Over the scripted engine of
``test_denial_route_edits``; the recovery probe confirms the primary's first redial and returns no evidence afterwards."""
import json
import os

import pytest

from ouroboros import loop_model_call, loop_routes, loop_transport, route_choice
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from tests._native_model_testing import (A, B, C, MODEL, SIBLING, THIRD, _BAD, _DENIED, _FILTERED, _LOST, _QUOTA, _says,  # noqa: F401 -- the shared scripted engine
                                         live_wait as live_wait, main_call as main_call, setup as setup)  # noqa: F401 -- fixtures
from tests._native_model_testing import UNKNOWN, _edit_settings, _scripted_round

FOURTH_ROUTE, FOURTH = "claudexor::codex=fourth-model", "fourth-model"  # the configured route and the name its sends carry
LOST = "provider_outcome_unknown"


def _nothing_found(monkeypatch, probes):
    """The recovery probe confirms the primary's first redial and returns no evidence afterwards; each call is recorded.
    ``on_wait`` re-applies it: the scripted round installs a reachable stub over an earlier patch."""
    def probe(*_a, **_k):
        probes.append(1)
        return {"kind": "upstream_http", "status_code": 200} if len(probes) <= 1 else {}
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)


def _facts(run, polls, probes):
    return {"sent": run.sent, "cards": run.cards, "polls": len(polls), "probes": len(probes), "waits": run.waits,
            "reason": run.usage.get("reason_code"), "source": run.source, "text": run.text, "notes": run.notes}


def _first_poll_edits(monkeypatch, edit):
    """The Settings edit lands at the first poll of the quota card (after its route watch, before the card's own read)."""
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            edit()
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    return polls


def _unknown(usage, model, account):
    return [row for row in usage["llm_call_refs"] if row.get("failure_code") == LOST
            and row.get("requested_profile") == account and str(row.get("model")) == model]


def _two_lost_replies(main_call, monkeypatch, *, edit_at_card):
    """The primary and the first spare each lose their reply; the second declines; the third reports quota. ``edit_at_card``:
    the third leaves Settings at the first poll of its own card; else right after the second spare's denial, before the
    round's re-entry."""
    def deny_then_edit():  # the second spare's refusal lands the edit, before the round's re-entry
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{THIRD}")
        return _DENIED

    probes, polls = [], []
    if edit_at_card:
        polls = _first_poll_edits(monkeypatch, lambda: monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{THIRD}"))
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD, FOURTH_ROUTE],
                         {A: [_LOST, _LOST, _says("primary")], B: [_LOST, _LOST, _says("spare")],
                          C: [deny_then_edit] if edit_at_card is False else [_DENIED], FOURTH: [_QUOTA]},
                         accounts=("account-b", "account-c", "account-d"), on_wait=lambda _place: _nothing_found(monkeypatch, probes))
    if not (run.models.count(A) == 2 and run.models.count(B) == 1 and C in run.models and probes):
        raise RuntimeError(f"scenario not reached: {_facts(run, polls, probes)}")
    return run, polls, probes


@pytest.mark.parametrize("edit_at_card", [True, False], ids=["at-the-card", "before-the-re-entry"])
def test_no_card_opens_and_nothing_is_sent_again_while_the_last_spare_leaves_settings(main_call, monkeypatch, edit_at_card):
    """The third spare leaves Settings, at what would be its own card's first poll or right after the denial. The round's
    unknown attempts end it at the denial: no card opens (so an edit waiting for that card never lands), the round is not
    woken, and neither the primary, nor the first spare, nor the replacement is asked."""
    run, polls, probes = _two_lost_replies(main_call, monkeypatch, edit_at_card=edit_at_card)
    facts = _facts(run, polls, probes)
    assert (FOURTH_ROUTE in os.environ["OUROBOROS_MODEL_FALLBACKS"]) is (edit_at_card is not False), facts  # the edit lands only after the denial
    assert run.sent.count((A, "account-a")) == 2 and run.sent.count((B, "account-b")) == 1, facts
    assert run.text not in ("primary", "spare") and run.source == UNKNOWN, facts
    assert run.cards == 0 and polls == [] and run.models == [A, A, B, C], facts


def test_the_unknown_attempt_is_read_from_the_round_own_rows_whatever_record_is_pending(main_call, monkeypatch):
    """The same round, read afterwards: the pending custody record names one attempt; the round's unknown attempts are
    all still outstanding in its rows, whichever record is pending, and none belongs to another round."""
    run, polls, probes = _two_lost_replies(main_call, monkeypatch, edit_at_card=None)
    usage, owner = run.usage, main_call[2]
    mine, theirs = _unknown(usage, MODEL, "account-a"), _unknown(usage, SIBLING, "account-b")
    pending = usage.get("_pending_transport_outcome") or {}
    pending_names = pending.get("model")
    if not (len(mine) == 2 and len(theirs) == 1):
        raise RuntimeError(f"records not as read: primary {len(mine)}, spare {len(theirs)}, pending names {pending_names}")
    facts = {"pending_names": pending_names, "pending_id": pending.get("physical_attempt_id"), **_facts(run, polls, probes)}
    usage.pop("_pending_transport_outcome", None)  # as a cold park or a later continuation may drop it
    kept = loop_routes.unknown_after_denial(usage, 1)
    assert kept.get("physical_attempt_id") == theirs[-1]["physical_attempt_id"], facts  # the round's latest, the spare's own
    assert loop_routes.round_unknown_attempt(usage, 2) == {} and loop_routes.unknown_after_denial(usage, 2) == {}, facts
    assert loop_routes.walk_fenced(owner, usage), facts  # no walk and no card re-enter this round


def test_a_refusal_after_a_lost_reply_settles_nothing_so_the_walk_stops_at_the_next_denial(main_call, monkeypatch):
    """The primary loses a reply and its continuation refuses the request; the first spare declines. A refusal is no
    answer: the primary's lost reply stays outstanding, and the walk stops at the denial."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_LOST, _BAD, _says("never")], B: [_DENIED], C: [_says("third")]}, accounts=("account-b", "account-c"))
    assert [model for model, _account in run.sent] == [A, A, B] and run.text != "third", (run.sent, run.notes)
    assert run.source == UNKNOWN and loop_routes.round_unknown_attempt(run.usage, 1).get("model") == MODEL, run.sent


def test_a_kept_quota_refusal_survives_its_slot_being_replaced_by_another_engines_model(main_call, monkeypatch):
    """No typed denial: the primary refuses, the first spare reports quota. Right after that spare's real trial call
    Settings replaces its slot by another engine's model on another account. The kept refusal is still kept by value and
    the next spare is asked and answers, as on the base release (the release keeps the refusal without resolving it)."""
    trials, real = [], loop_model_call.output_recovery.trial_call

    def trial(call, *args, **kwargs):
        answered = real(call, *args, **kwargs)
        trials.append(str(getattr(call, "active_model", "")))
        if trials[-1] == SIBLING:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"claudexor@build::codex=other,{THIRD}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-e", "account-c"]}))
        return answered

    monkeypatch.setattr(loop_model_call.output_recovery, "trial_call", trial)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_BAD, _says("never")], B: [_QUOTA, _says("spare")], C: [_says("third")]}, accounts=("account-b", "account-c"))
    if trials[:2] != [SIBLING, THIRD]:
        raise RuntimeError(f"scenario not reached: trials={trials}, sent={run.sent}, notes={run.notes}")
    assert run.text == "third" and (C, "account-c") in run.sent and (B, "account-e") not in run.sent, (trials, run.sent, run.notes)


@pytest.mark.parametrize("first_probe", ["reachable", "empty"])
def test_a_spare_added_after_a_denial_beside_a_lost_reply_is_never_asked(main_call, monkeypatch, first_probe):
    """The primary loses its reply; the first spare declines. Settings replaces the second spare right after that denial,
    before the round's re-entry: no card opens, the added spare is never asked and the run ends on the round's unknown
    attempt. A first probe that reports the route reachable redials the primary once (its later probes find nothing);
    one that finds nothing from its first answer sends the primary once: [A, B], no card and no request to C or D."""
    def deny_then_edit():  # the first spare's denial replaces the second spare in Settings, before the round's re-entry
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{FOURTH_ROUTE}")
        return _DENIED

    probes, polls = [], []
    empty = ({"on_wait": lambda _place: _nothing_found(monkeypatch, probes)} if first_probe != "empty"
             else {"probe": lambda *_a, **_k: {}})  # the probe finds nothing from its first answer
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_LOST, _LOST, _says("primary")], B: [deny_then_edit], C: [_QUOTA], FOURTH: [_says("fourth")]},
                         accounts=("account-b", "account-c"), **empty)
    sent = [(model, account) for model, account in run.sent]
    redials = 1 if first_probe == "empty" else 2
    if not (sent.count((A, "account-a")) == redials and (B, "account-b") in sent and (probes or first_probe == "empty")):
        raise RuntimeError(f"scenario not reached: {_facts(run, polls, probes)}")
    assert FOURTH_ROUTE in os.environ["OUROBOROS_MODEL_FALLBACKS"], _facts(run, polls, probes)  # the edit landed with the denial
    assert run.text != "fourth" and FOURTH not in run.models and run.cards == 0, _facts(run, polls, probes)
    uploaded = {payload["model"] for payload, _key in run.uploads}  # every physical upload, not only the sends that started
    assert uploaded <= {A, B}, (uploaded, _facts(run, polls, probes))
    assert [model for model, _account in sent] == [A] * redials + [B] and run.source == UNKNOWN, _facts(run, polls, probes)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="open: a passive edit between a quota card's own check and its send pairs the old model with the new account")
def test_a_kept_quota_refusal_is_retried_on_its_own_account_after_an_edit_inside_its_card(main_call, monkeypatch):
    """No typed denial: the primary refuses, the first spare reports quota and the second refuses; the first spare's kept
    refusal opens its card. Settings replaces that spare right after the card's own check returned: the retry should still
    go to the refusal's own model and account. The base release has the same race."""
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            _edit_settings(monkeypatch)
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_BAD, _says("never")], B: [_QUOTA, _says("spare")], C: [_FILTERED]}, accounts=("account-b", "account-c"))
    if not (run.cards == 1 and B in [model for model, _account in run.sent]):
        raise RuntimeError(f"card not reached: cards={run.cards}, sent={run.sent}, notes={run.notes}")
    uploads = [(payload["model"], payload["account"].get("profileId")) for payload, _key in run.uploads]
    assert (B, "account-e") not in uploads and (B, "account-b") in uploads, (uploads, run.notes)

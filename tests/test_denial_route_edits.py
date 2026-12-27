"""A round that met a typed Codex denial and whose Settings changed while it waited or yielded: a kept quota refusal
never pairs its old model with a new account, and a passive route edit makes no send the round could not make before
it. The real round loop runs over the scripted engine of ``test_native_fallback_binding_acceptance``."""
import json
import os
from types import SimpleNamespace

import pytest

from ouroboros import claudexor_credit_dispatch, claudexor_credits, route_choice
from ouroboros.failure_classification import RecoveryRoutes, held_acting_refusal
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.model_wait import ModelWaitInterrupted
from ouroboros.owner_mailbox import PROVENANCE_AGENT_NOTE, write_owner_message, write_task_message
from tests._native_model_testing import live_wait as live_wait, MODEL, result, setup as setup  # noqa: F401 -- the shared scripted engine and its fixtures
from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _DENIED, _FILTERED, _LOST, _QUOTA, _says, _scripted_round, REPLACED, UNKNOWN, _edit_settings, main_call as main_call  # noqa: F401 -- the shared scripted engine and its fixtures

FOURTH = "claudexor::codex=fourth-model"
D = "fourth-model"

def _replaced_spare(main_call, monkeypatch, *, during_card, **options):
    """The primary declines, the first spare reports quota and the second refuses; the first spare's refusal is kept for
    the walk's end, where its card opens. ``during_card`` lands the Settings edit after that card took its baseline (between
    its route watch and its catalog check), else inside the spare's refusal, before the card."""
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if during_card and len(polls) == 1:
            _edit_settings(monkeypatch)
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)

    def quota_then_edit():
        if not during_card:
            _edit_settings(monkeypatch)
        return _QUOTA

    return _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_DENIED, _says("never")], B: [quota_then_edit, _says("spare")], C: [_FILTERED]},
                          accounts=("account-b", "account-c"), **options)


@pytest.mark.parametrize("during_card", [False, True], ids=["before-the-card", "while-the-card-is-open"])
def test_a_kept_quota_refusal_never_pairs_its_old_model_with_a_new_account(main_call, monkeypatch, during_card):
    """The primary declines, the first spare reports quota and the second refuses; Settings then replaces the first spare.
    Its kept refusal is no route: its card opens for no replaced route and no send pairs the old model with the
    replacement's account."""
    ctx, gateway, owner, events, _decide, _observations = main_call
    run = _replaced_spare(main_call, monkeypatch, during_card=during_card)
    uploads = [(payload["model"], payload["account"].get("profileId")) for payload, _key in gateway.uploads]
    assert (B, "account-e") not in uploads, uploads
    assert B not in [model for model, _account in run.sent] and run.text != "spare", (uploads, run.sent, run.notes)


def test_an_unchanged_kept_quota_refusal_still_opens_its_card_and_is_retried_on_its_own_account(main_call, monkeypatch):
    """Control: with Settings unchanged the first spare's kept refusal opens its card and its own account is asked again."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_DENIED, _says("never")], B: [_QUOTA, _says("spare")], C: [_FILTERED]}, accounts=("account-b", "account-c"))
    assert run.cards == 1 and run.text == "spare" and (B, "account-b") in run.sent, (run.cards, run.sent)


def test_an_owners_switch_to_the_replaced_spare_still_sends_it(main_call, monkeypatch):
    """Control: after the same edit the owner's own Switch, on the card that follows it, asks the replaced model."""
    run = _replaced_spare(main_call, monkeypatch, during_card=True, switch_to=SIBLING)
    assert run.switched and run.text == "spare" and run.models[-1] == B, (run.switched, run.models, run.sent, run.notes)


def _second_spare_removed_at_the_denial(monkeypatch):
    """The first spare's denial removes the second spare from Settings, before the round's re-entry."""
    def deny_then_edit():
        monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", SIBLING)
        return _DENIED

    return deny_then_edit


@pytest.mark.parametrize("first_probe", ["reachable", "empty"])
def test_a_passive_route_edit_after_a_denial_does_not_redial_the_binding_whose_attempt_stays_unknown(main_call, monkeypatch, first_probe):
    """The primary loses its reply, the first spare declines and the second reports quota. Settings removes the second
    spare right after that denial: no card opens, the round asks neither that spare nor the primary again, and the run
    ends on the primary's unknown attempt, its record kept. A first probe that finds the route reachable redials the
    primary once before the walk; one that finds nothing sends the primary once: [A, B] and no request to C or D."""
    probe = (lambda *_a, **_k: {}) if first_probe == "empty" else None
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_LOST, _LOST, _says("primary")], B: [_second_spare_removed_at_the_denial(monkeypatch)], C: [_QUOTA, _says("third")]},
                         accounts=("account-b", "account-c", "account-d"), probe=probe)
    sent = [(model, account) for model, account in run.sent]
    assert sent.count((A, "account-a")) == (1 if first_probe == "empty" else 2) and run.text != "primary", (sent, run.waits, run.notes)
    assert C not in [model for model, _account in sent] and "account-d" not in [account for _model, account in sent], sent
    assert run.source == UNKNOWN, (run.source, run.usage.get("reason_code"), run.notes)
    lost = [row for row in run.usage["llm_call_refs"] if row.get("failure_code") == "provider_outcome_unknown"]
    assert run.usage.get("_pending_transport_outcome", {}).get("physical_attempt_id") == lost[-1]["physical_attempt_id"]
    assert os.environ["OUROBOROS_MODEL_FALLBACKS"] == SIBLING and run.cards == 0, (run.cards, run.notes)  # the edit ran; no card opened
    if first_probe == "empty":
        assert sent == [(A, "account-a"), (B, "account-b")], sent


def test_no_card_opens_after_the_edit_so_a_pending_switch_asks_no_model_whose_attempt_stays_unknown(main_call, monkeypatch):
    """The same round and edit: the primary's lost replies ended the round at the denial, so no card opens for the
    owner's pending Switch and the primary is not asked again. A later round, or the owner's own choice of a model on the
    Model sheet, is a new request."""
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                         {A: [_LOST, _LOST, _says("primary")], B: [_second_spare_removed_at_the_denial(monkeypatch)], C: [_QUOTA, _says("third")]},
                         accounts=("account-b", "account-c", "account-d"), switch_to=MODEL)
    assert run.switched == [] and run.text != "primary" and A not in run.models[2:], (run.switched, run.models, run.sent, run.notes)
    assert run.cards == 0 and run.source == UNKNOWN, (run.cards, run.source)
    assert os.environ["OUROBOROS_MODEL_FALLBACKS"] == SIBLING  # the edit ran


def _network_waits(main_call):
    log = main_call[0].drive_logs / "events.jsonl"
    return [(row.get("phase"), row.get("detail")) for row in map(json.loads, log.read_text().splitlines()) if "network_wait" in row.get("type", "")]


def test_a_wait_a_retired_wait_is_not_ended_a_second_time(tmp_path):
    """A wait the walk's reconcile retired (another error kind ended it) is closed again by the round's own later denial:
    one entered event, one ``ended`` row."""
    import time

    from ouroboros import loop, loop_transport

    logs = tmp_path / "logs"
    logs.mkdir()
    episode = loop_transport.TransportWaitEpisode(wait_cause="provider_outcome_unknown", started_monotonic=time.monotonic())
    loop_transport.emit_network_wait_event(logs, task_id="task-one", phase="entered", elapsed_sec=0.0, redials=0, model=MODEL)
    retired = loop_transport.reconcile_transport_wait(episode, SimpleNamespace(_accumulated_usage={}), msg_present=False,
        error_kind="bad_request", drive_logs=logs, task_id="task-one", model=MODEL, emit_progress=lambda *_a, **_k: None)
    assert retired is None  # the walk went on after its own bad request; the caller never received this retirement
    usage = {"execution_id": "e", "llm_call_refs": [{"model": SIBLING, "failure_code": "codex_content_policy_denied",
                                                     "round_id": "e:round:1"}]}
    ctx = SimpleNamespace(accumulated_usage=usage, drive_logs=logs, task_id="task-one", active_model=MODEL, round_idx=1)
    assert loop._transport_wait_after_yield(episode, SimpleNamespace(), ctx) is None  # the later quota card yielded
    rows = [(row["phase"], row.get("detail")) for row in map(json.loads, (logs / "events.jsonl").read_text().splitlines())]
    assert rows.count(("entered", None)) == 1 and [detail for phase, detail in rows if phase == "ended"] == [
        "error_kind_changed:bad_request"], rows


@pytest.mark.parametrize("refusal", [_DENIED, _FILTERED], ids=["codex-denial", "content-filter"])
def test_passive_edit_during_quota_card_after_400_primary_and_content_refusal_never_resends_primary(
    main_call, monkeypatch, refusal,
):
    """Primary returns HTTP 400, spare 1 reports quota, spare 2 returns a content refusal (_DENIED or _FILTERED).
    Settings passively replaces spare 1 during its quota card: the wake forgets the replaced slot without pairing old
    model B with account-e and NEVER resends primary A (which already returned HTTP 400 in this round)."""
    ctx, gateway, _owner, _events, _decide, _observations = main_call
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            _edit_settings(monkeypatch)
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("never-primary")], B: [_QUOTA, _says("never-spare")], C: [refusal]},
                          accounts=("account-b", "account-c"))
    uploads = [(payload["model"], payload["account"].get("profileId")) for payload, _key in gateway.uploads]
    assert run.cards == 1 and len(polls) >= 1
    assert run.models == [A, C], (run.models, run.sent, uploads)
    assert (B, "account-e") not in uploads and (C, "account-e") not in uploads and (C, "account-d") not in uploads
    assert run.text not in ("never-primary", "never-spare")


@pytest.mark.parametrize("refusal", [_DENIED, _FILTERED], ids=["codex-denial", "content-filter"])
def test_passive_edit_replacing_quota_spare_with_fresh_fourth_model_completes_without_resending_primary(
    main_call, monkeypatch, refusal,
):
    """Settings replaces the quota-exhausted spare B with a brand-new fourth model D while B's card is open:
    primary A (400) is never resent, declined C is skipped, and fresh D answers cleanly."""
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{FOURTH},{THIRD}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-e", "account-c"]}))
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("never-a")], B: [_QUOTA, _says("never-b")], C: [refusal], D: [_says("fourth")]},
                          accounts=("account-b", "account-c"))
    assert run.cards == 1 and run.models == [A, C, D] and run.text == "fourth", (run.cards, run.models, run.text)


@pytest.mark.parametrize("mail_kind", ["agent-note", "owner-input"])
def test_passive_move_hold_survives_context_only_agent_note_but_clears_on_owner_input(main_call, monkeypatch, mail_kind):
    """Between the passive route_moved wake (replacing B with D) and the next round-top drain:
    - context-only mail (an agent note) grows the transcript without owner authority, so A (400) stays held -> [A, C, D];
    - actual owner follow-up mail advances owner_input_revision, releasing A -> [A, C, A]."""
    from ouroboros import loop

    ctx, _gateway, _owner, _events, _decide, _observations = main_call
    polls, edited, injected = [], [], []
    real_watch, real_drain = route_choice.wait_watch_change, loop._drain_incoming_messages

    def watching(waiter, *args, **kwargs):
        passive = real_watch(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            edited.append(1)
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{FOURTH},{THIRD}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-e", "account-c"]}))
        return passive

    def draining(*args, **kwargs):
        if edited and not injected:
            injected.append(mail_kind)
            if mail_kind == "agent-note":
                assert write_task_message(ctx.drive_root, "Context-only agent note", "task-one",
                                          source_task_id="peer-1", provenance=PROVENANCE_AGENT_NOTE, msg_id="note-1")
            else:
                assert write_owner_message(ctx.drive_root, "Owner follow-up words", "task-one", msg_id="owner-1")
        return real_drain(*args, **kwargs)

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    monkeypatch.setattr(loop, "_drain_incoming_messages", draining)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("primary-after-owner")], B: [_QUOTA, _says("never-b")],
                           C: [_FILTERED], D: [_says("fourth")]},
                          accounts=("account-b", "account-c"))
    assert injected == [mail_kind] and run.cards == 1, (injected, run.cards)
    if mail_kind == "agent-note":
        assert any("Context-only agent note" in str(m.get("content", "")) for m in ctx.messages), ctx.messages
        assert run.models == [A, C, D] and run.text == "fourth", (run.models, run.text)
    else:
        assert any("Owner follow-up words" in str(m.get("content", "")) for m in ctx.messages), ctx.messages
        assert run.models == [A, C, A] and run.text == "primary-after-owner", (run.models, run.text)


@pytest.mark.parametrize("wake", [True, False], ids=["place-wake", "place-background"])
def test_passive_move_hold_clears_on_waking_place_event_but_survives_background_place_event(main_call, monkeypatch, wake):
    """A -> 400, B -> quota, C -> content refusal; Settings removes B leaving only C.
    - A waking external-chat place_event (wake=True) clears passive_route_moved so A receives the new words -> [A, C, A].
    - A background place_event (wake=False) keeps passive_route_moved active so A stays held -> [A, C]."""
    from ouroboros import loop

    ctx, _gateway, _owner, _events, _decide, _observations = main_call
    polls, edited, injected = [], [], []
    real_watch, real_drain = route_choice.wait_watch_change, loop._drain_incoming_messages

    def watching(waiter, *args, **kwargs):
        passive = real_watch(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            edited.append(1)
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", THIRD)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-c"]}))
        return passive

    def draining(*args, **kwargs):
        if edited and not injected:
            injected.append(wake)
            text = "Waking external chat request" if wake else "Background external chat context"
            arrival = {"wake": wake, **({"owner_words": text} if wake else {})}
            assert write_task_message(ctx.drive_root, text, "task-one", source_task_id="place-bridge",
                                      provenance="place_event", place_arrival=arrival, msg_id=f"place-{wake}")
        return real_drain(*args, **kwargs)

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    monkeypatch.setattr(loop, "_drain_incoming_messages", draining)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("primary-after-place")], B: [_QUOTA, _says("never-b")], C: [_FILTERED]},
                          accounts=("account-b", "account-c"))
    assert injected == [wake] and run.cards == 1, (injected, run.cards)
    if wake:
        assert any("Waking external chat request" in str(m.get("content", "")) for m in ctx.messages), ctx.messages
        assert run.models == [A, C, A] and run.text == "primary-after-place", (run.models, run.text)
    else:
        assert any("Background external chat context" in str(m.get("content", "")) for m in ctx.messages), ctx.messages
        assert run.models == [A, C] and run.text != "primary-after-place", (run.models, run.text)
        assert run.usage.get("execution_status") == "infra_failed" and run.usage.get("reason_code") == "provider_unavailable"


@pytest.mark.parametrize("refusal", [_DENIED, _FILTERED], ids=["codex-denial", "content-filter"])
def test_stale_deferred_quota_from_later_spare_never_leaks_to_primary_account_after_passive_move(
    main_call, monkeypatch, refusal,
):
    """A -> 400, B -> quota, C -> content refusal, D -> quota. On B's card, Settings removes both B and D, leaving
    only C. Skipping A on re-entry must clear D's stale deferred refusal so no card opens for removed D and no send
    or credit approval ever goes out for D under account-a."""
    _ctx, gateway, _owner, _events, _decide, _observations = main_call
    client = "ouroboros-" + "a" * 32
    gateway.operation_catalog = [{"method": m, "path": "/v2/account-credits"} for m in ("GET", "PATCH")]
    monkeypatch.setattr(claudexor_credits, "credit_client", lambda: client)
    monkeypatch.setattr(claudexor_credits, "read_credits", lambda _gw, **_kw: {"client": client, "accounts": [{
        "harnessId": "codex", "profileId": "account-a", "mode": "native_credits", "payerId": "payer-a",
        "payerLabel": "Fixture A", "enabled": True, "revision": "rev-a", "eligible": True, "reason": None}]})
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda _ctx=None: True)

    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", THIRD)
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-c"]}))
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD, FOURTH],
                          {A: [_BAD, _says("never-a")], B: [_QUOTA, _says("never-b")], C: [refusal],
                           D: [_QUOTA, _says("never-d")]},
                          accounts=("account-b", "account-c", "account-d"))
    uploads = [(payload["model"], payload["account"].get("profileId")) for payload, _key in gateway.uploads]
    by_key = {key: payload for payload, key in gateway.uploads}
    paid_models = [by_key[key]["model"] for key, opts in zip(gateway.creates, gateway.capture_requests)
                   if opts.get("credit_approval")]
    assert run.cards == 1 and len(polls) >= 1, (run.cards, polls)
    assert run.models == [A, C], (run.models, run.sent, uploads)
    assert (D, "account-a") not in uploads and uploads.count((D, "account-d")) == 1, uploads
    assert paid_models == [A], paid_models
    assert run.usage.get("execution_status") == "infra_failed" and run.usage.get("reason_code") == "provider_unavailable"


def test_passive_edit_with_non_primary_acting_route_never_resends_acting_or_refused_primary(main_call, monkeypatch):
    """Round 1: A -> 400, B answers with a tool call so B becomes the acting route. Round 2: acting B -> 400,
    primary A -> 400, C -> quota, D -> content refusal. Removing C during C's card must not resend B OR A."""
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{FOURTH}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-d"]}))
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD, FOURTH],
                          {A: [_BAD, _BAD, _says("never-a")],
                           B: [lambda: (result(), "response_received"), _BAD, _says("never-b")],
                           C: [_QUOTA, _says("never-c")],
                           D: [_FILTERED]},
                          accounts=("account-b", "account-c", "account-d"))
    assert run.cards == 1 and len(polls) >= 1
    assert run.models == [A, B, B, A, D], (run.models, run.sent)
    assert run.text not in ("never-a", "never-b", "never-c")


def test_passive_move_hold_excludes_auth_and_resource_refusals_so_api_key_cards_stay_reachable(monkeypatch):
    """In a denial round, passive_move holds settled non-access refusals (400 bad_request) on both acting and
    fallback routes, but NEVER skips auth_error / 401 / resource_refusal rows so direct API Retry cards remain
    reachable, and never skips settled refusals when passive_move=False (cold Resume)."""
    api_model = "openai/gpt-5"
    monkeypatch.setattr("ouroboros.failure_classification.live_retry_binding", lambda b: (*b[:3], "rev-1"))
    monkeypatch.setattr("ouroboros.loop_transport._acting_binding", lambda _ctx, model: (model, False, ""))

    def _usage(primary_row):
        return {"execution_id": "e", "llm_call_refs": [
            primary_row,
            {"round_id": "e:round:1", "model": SIBLING, "use_local": False, "failure_code": "content_filter",
             "attempt_custody_state": "settled", "attempt_end_known": True, "ts": "2026-12-26T10:00:02+00:00"},
        ]}

    base = {"round_id": "e:round:1", "model": api_model, "use_local": False, "connection_revision": "rev-1",
            "attempt_custody_state": "settled", "attempt_end_known": True, "ts": "2026-12-26T10:00:01+00:00"}
    auth_row = {**base, "failure_code": "auth_error", "status_code": 401, "resource_refusal": "api_key_auth"}
    raw_401 = {**base, "failure_code": "provider_error", "status_code": 401, "resource_refusal": ""}
    billing_row = {**base, "failure_code": "bad_request", "status_code": 400, "resource_refusal": "api_key_billing"}
    bad_row = {**base, "failure_code": "bad_request", "status_code": 400, "resource_refusal": ""}
    ctx = SimpleNamespace()
    binding = (api_model, False, "")

    for access_row in (auth_row, raw_401, billing_row):
        u = _usage(access_row)
        assert held_acting_refusal(None, ctx, u, api_model, 1, passive_move=True) == {}
        assert RecoveryRoutes(u, 1, passive_move=True).holds(binding) == (0.0, {})

    u_bad = _usage(bad_row)
    assert held_acting_refusal(None, ctx, u_bad, api_model, 1, passive_move=True) == bad_row
    assert RecoveryRoutes(u_bad, 1, passive_move=True).holds(binding) == (0.0, bad_row)
    assert held_acting_refusal(None, ctx, u_bad, api_model, 1, passive_move=False) == {}
    assert RecoveryRoutes(u_bad, 1, passive_move=False).holds(binding) == (0.0, {})


def test_passive_route_moved_survives_owner_launch_authority_contention_without_resending_primary(main_call, monkeypatch):
    """After a passive route_moved wake replaces B with fresh D, a transient owner_launch_authority_unavailable
    contention yield on D must preserve passive_route_moved so primary A (400) is still not resent."""
    _ctx, gateway, _owner, _events, _decide, _observations = main_call
    polls, real = [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        polls.append(1)
        if len(polls) == 1:
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{FOURTH},{THIRD}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-e", "account-c"]}))
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    contended = []

    def fourth_step():
        if not contended:
            contended.append(1)
            raise ModelWaitInterrupted("owner_launch_authority_unavailable", role="fallback:0")
        return _says("fourth")

    run = _scripted_round(main_call, monkeypatch, [SIBLING, THIRD],
                          {A: [_BAD, _says("never-a")], B: [_QUOTA, _says("never-b")], C: [_FILTERED],
                           D: [fourth_step]},
                          accounts=("account-b", "account-c"))
    assert len(contended) == 1 and run.cards == 1
    assert run.models == [A, C, D] and run.text == "fourth", (run.models, run.sent, run.text)


@pytest.mark.parametrize("pick_refused", [False, True], ids=["pick-unrelated-F", "pick-refused-B"])
def test_passive_route_moved_survives_owner_model_yield_while_releasing_only_the_chosen_model(
    main_call, monkeypatch, pick_refused,
):
    """A -> 400, B -> 400, C -> quota, D -> content refusal. Settings replaces C with E (quota), opening E's card.
    - Picking unrelated F on E's card yields owner_model; when F also fails 400, unchanged B must stay held (not resent)
      so the walk moves on to E -> [A, B, D, F, E].
    - Picking B itself releases B via chosen_since -> [A, B, D, B]."""
    from ouroboros import owner_model

    _ctx, _gateway, _owner, events, _decide, _observations = main_call
    fifth, sixth, E, F = "claudexor::codex=fifth-model", "claudexor::codex=sixth-model", "fifth-model", "sixth-model"
    replaced, picked, real = [], [], route_choice.wait_watch_change

    def watching(waiter, *args, **kwargs):
        passive = real(waiter, *args, **kwargs)
        cards = {ev["wait_id"] for ev in list(events.queue) if ev.get("type") == "task_model_wait"}
        if len(cards) == 1 and not replaced:
            replaced.append(1)
            monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", f"{SIBLING},{fifth},{FOURTH}")
            monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-e", "account-d"]}))
        elif len(cards) == 2 and not picked:
            target = SIBLING if pick_refused else sixth
            picked.append(owner_model.request("task-one", {"action": "set", "request_id": f"pick-{pick_refused}",
                                                           "model": target, "use_local": False}))
        return passive

    monkeypatch.setattr(route_choice, "wait_watch_change", watching)
    run = _scripted_round(
        main_call, monkeypatch, [SIBLING, THIRD, FOURTH],
        {A: [_BAD, _says("never-a")],
         B: [_BAD, _says("picked-b" if pick_refused else "never-b")],
         C: [_QUOTA, _says("never-c")],
         D: [_FILTERED],
         E: [_QUOTA, _says("e-answered")],
         F: [_BAD, _says("never-f")]},
        accounts=("account-b", "account-c", "account-d"),
    )
    assert len(replaced) == 1 and len(picked) == 1 and run.cards == 2, (replaced, picked, run.cards)
    if pick_refused:
        assert run.models == [A, B, D, B] and run.text == "picked-b", (run.models, run.text)
    else:
        assert run.models == [A, B, D, F, E] and run.text == "e-answered", (run.models, run.text)

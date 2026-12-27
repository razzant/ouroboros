"""A round that met a typed Codex denial and whose Settings changed while it waited or yielded: a kept quota refusal
never pairs its old model with a new account, and a passive route edit makes no send the round could not make before
it. The real round loop runs over the scripted engine of ``test_native_fallback_binding_acceptance``."""
import json
import os
from types import SimpleNamespace

import pytest

from ouroboros import route_choice
from tests._native_model_testing import live_wait as live_wait, MODEL, setup as setup  # noqa: F401 -- the shared scripted engine and its fixtures
from tests._native_model_testing import A, B, C, SIBLING, THIRD, _BAD, _DENIED, _FILTERED, _LOST, _QUOTA, _says, _scripted_round, REPLACED, UNKNOWN, _edit_settings, main_call as main_call  # noqa: F401 -- the shared scripted engine and its fixtures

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

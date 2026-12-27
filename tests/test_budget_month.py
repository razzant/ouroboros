"""The monthly limit where a person and the mind meet it: its save, every reader of the money, every sentence about it.

The scenes stand on one ledger, on purpose: $99 spent in October, $2 this December, a total budget of $100 and a month
of $20. A reader that forgot the month finds $101 of $100 or $101 of $20 there and refuses, or says $1 left. The clock
stands on 22 December, 00:20 in Moscow, when a server in UTC is still in the day before.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import json
import re
import time
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

from ouroboros import settings_setup_contract as contract, usage_accounting as ua, usage_days, usage_store
from ouroboros.settings_setup_contract import (
    BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_FACTS, MONTHLY_BUDGET_KEY, MONTHLY_BUDGET_RAISED_AT_KEY, MONTHLY_BUDGET_SINCE_KEY,
)
from ouroboros.usage_ledger import UsageLockUnavailable
from tests._settings_http import isolated_settings as isolated_settings
from tests._settings_http import settings_app

MOSCOW = "Europe/Moscow"
NOW = dt.datetime.fromisoformat("2026-12-22T00:20:00+03:00").timestamp()
JANUARY = dt.datetime.fromisoformat("2027-01-01T00:00:00+03:00").timestamp()


def at(monkeypatch, instant):
    for module in (contract, usage_days):
        monkeypatch.setattr(module, "time", SimpleNamespace(time=lambda: instant))


def write_call(root, attempt_id, day, usd, **fields):
    """One settled paid call of ``day``, written as the ledger writes it, whatever the real clock says."""
    row = {"kind": "attempt", "attempt_id": attempt_id, "task_id": "t", "root_task_id": "r", "model": "openai/gpt-5.2",
           "provider": "openai", "category": "task", "source": "test", "reservation_upper_bound_usd": "1",
           "pricing_known": True, "ts": f"{day}T10:00:00+00:00", **fields}
    with usage_store.hold(root) as txn:
        for step in ({"state": "reserved"}, {"state": "dispatched"}, {"state": "settled", "cost_usd": usd, "cost_final": True}):
            txn.write({**row, **step}, txn.attempt(attempt_id))


def save_limits(root, *, month=None, total=100, zone=MOSCOW):
    document = {"TOTAL_BUDGET": total, "OUROBOROS_PER_TASK_COST_USD": 0}
    if month is not None:
        document |= {MONTHLY_BUDGET_KEY: month, BUDGET_TIMEZONE_KEY: zone}
    (root / "settings.json").write_text(json.dumps(document), encoding="utf-8")


@pytest.fixture
def install(tmp_path, monkeypatch):
    """The ledger of the module's first lines under its settings file; nothing about money is stubbed."""
    from supervisor import state

    root = tmp_path / "data"
    for name in ("state", "logs"):
        (root / name).mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("TOTAL_BUDGET", "7")  # what a launch once gave: the file answers first
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", root / "settings.json")
    for name, path in (("DRIVE_ROOT", "."), ("STATE_PATH", "state/state.json"),
                       ("STATE_LAST_GOOD_PATH", "state/state.last_good.json"), ("STATE_LOCK_PATH", "locks/state.lock")):
        monkeypatch.setattr(state, name, root / path)
    state.init_state()
    at(monkeypatch, NOW)
    save_limits(root)
    usage_store.migrate_from_journal(root)
    write_call(root, "october", "2026-10-03", "99")
    write_call(root, "december", "2026-12-08", "2")
    yield root
    usage_store.forget(root)


# ---- the save -------------------------------------------------------------------------------------------------------

@pytest.fixture
def saves(isolated_settings, monkeypatch):
    """The ordinary save over a ledger whose days are cut in Moscow; ``counted`` lists the zones a save counted in."""
    from ouroboros.gateway import owner_settings

    root = isolated_settings.parent
    (root / "state").mkdir()
    usage_store.migrate_from_journal(root)
    with usage_store.hold(root) as txn:
        txn.set_meta(usage_days.DAYS_META, {"zone": MOSCOW, "since": "2026-11", "counted": "2026-12-01T00:00:00+00:00"})
    counted = []

    def recount(_root, zone):
        assert not owner_settings._settings_document_lock.locked(), "a count may outlast a writer's hold of the settings"
        counted.append(zone)

    monkeypatch.setattr(usage_days, "recount", recount)
    client = TestClient(settings_app(monkeypatch, isolated_settings))

    def save(status=200, **body):
        response = client.post("/api/settings", json=body)
        assert response.status_code == status, response.text
        return response.json()

    def saved():
        return json.loads(isolated_settings.read_text(encoding="utf-8")) if isolated_settings.exists() else {}

    yield SimpleNamespace(root=root, save=save, saved=saved, counted=counted, path=isolated_settings)
    usage_store.forget(root)


def _instant(text):
    return dt.datetime.fromisoformat(text).timestamp()


def test_the_first_sum_is_saved_with_the_zone_of_its_page_and_its_date(saves):
    began = time.time()
    answer = saves.save(**{MONTHLY_BUDGET_KEY: 40000, BUDGET_TIMEZONE_KEY: "Asia/Tokyo"})
    saved = saves.saved()
    assert (saved[MONTHLY_BUDGET_KEY], saved[BUDGET_TIMEZONE_KEY]) == (40000, "Asia/Tokyo")
    assert began - 1 <= _instant(saved[MONTHLY_BUDGET_SINCE_KEY]) <= time.time() + 1
    assert MONTHLY_BUDGET_RAISED_AT_KEY not in saved and saves.counted == ["Asia/Tokyo"]
    assert contract.monthly_budget() == (40000.0, "Asia/Tokyo", saved[MONTHLY_BUDGET_SINCE_KEY], "")
    # The receipt names the person's one change, and Undo of it takes the key out again.
    assert set(answer["changes"]) == {MONTHLY_BUDGET_KEY} and answer["immediate_changed"] is True
    change = answer["changes"][MONTHLY_BUDGET_KEY]
    assert (change["old"], change["new"], change["old_absent"]) == ("unlimited", 40000, True)


@pytest.mark.parametrize("named", [{}, {BUDGET_TIMEZONE_KEY: ""}, {BUDGET_TIMEZONE_KEY: "Mars/Olympus"}, {BUDGET_TIMEZONE_KEY: 3}])
def test_a_save_that_names_no_usable_zone_takes_the_one_the_days_are_counted_in(saves, named):
    saves.save(**{MONTHLY_BUDGET_KEY: "250.5", **named})
    assert (saves.saved()[MONTHLY_BUDGET_KEY], saves.saved()[BUDGET_TIMEZONE_KEY]) == (250.5, MOSCOW)


def test_a_raise_is_dated_and_moves_no_midnight_and_an_undo_that_brings_the_sum_back_is_a_raise(saves):
    saves.save(**{MONTHLY_BUDGET_KEY: 100, BUDGET_TIMEZONE_KEY: MOSCOW})
    first = saves.saved()
    saves.save(**{MONTHLY_BUDGET_KEY: 300, BUDGET_TIMEZONE_KEY: "Asia/Tokyo"})
    raised = saves.saved()
    assert {key: raised[key] for key in (BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_SINCE_KEY)} == {
        key: first[key] for key in (BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_SINCE_KEY)}
    assert _instant(raised[MONTHLY_BUDGET_RAISED_AT_KEY]) >= _instant(first[MONTHLY_BUDGET_SINCE_KEY])
    slip = saves.save(**{MONTHLY_BUDGET_KEY: 3})["changes"][MONTHLY_BUDGET_KEY]
    assert saves.saved()[MONTHLY_BUDGET_RAISED_AT_KEY] == raised[MONTHLY_BUDGET_RAISED_AT_KEY], "lowered, not raised"
    saves.save(**{MONTHLY_BUDGET_KEY: slip["old"], "if_unchanged": {MONTHLY_BUDGET_KEY: slip["token"]}})
    assert saves.saved()[MONTHLY_BUDGET_KEY] == 300
    assert _instant(saves.saved()[MONTHLY_BUDGET_RAISED_AT_KEY]) > _instant(raised[MONTHLY_BUDGET_RAISED_AT_KEY])
    assert saves.counted == [MOSCOW], "only the first sum counts anything"


@pytest.mark.parametrize("remove", [{MONTHLY_BUDGET_KEY: "unlimited"}, {"unset": [MONTHLY_BUDGET_KEY]}], ids=["removed", "undone"])
def test_what_goes_with_a_sum_leaves_with_it(saves, remove):
    saves.save(TOTAL_BUDGET=75)
    saves.save(**{MONTHLY_BUDGET_KEY: 100, BUDGET_TIMEZONE_KEY: MOSCOW})
    saves.save(**{MONTHLY_BUDGET_KEY: 200})
    assert contract.resolve_total_budget_usd() == 200 and set(MONTHLY_BUDGET_FACTS) <= saves.saved().keys()
    change = saves.save(**remove)["changes"]
    assert set(change) == {MONTHLY_BUDGET_KEY} and change[MONTHLY_BUDGET_KEY]["new"] == "unlimited"
    assert not set(MONTHLY_BUDGET_FACTS) & saves.saved().keys()
    assert contract.monthly_budget() is None and contract.resolve_total_budget_usd() == 75


@pytest.mark.parametrize("value", ["", None, 0, -5, "0", "40k", "nan", "inf ity", True, [], {}])
def test_only_a_sum_above_zero_is_a_month_and_an_emptied_field_removes_none(saves, value):
    saves.save(**{MONTHLY_BUDGET_KEY: 100, BUDGET_TIMEZONE_KEY: MOSCOW})
    before = saves.path.read_bytes()
    answer = saves.save(400, **{MONTHLY_BUDGET_KEY: value})
    assert answer["saved"] is False and "above zero" in answer["error"] and "remove the monthly limit" in answer["error"]
    assert saves.path.read_bytes() == before and saves.counted == [MOSCOW]


def test_the_hosts_own_facts_cannot_be_posted_or_unset_and_an_unrelated_save_authors_no_month(saves):
    posted = {BUDGET_TIMEZONE_KEY: "Asia/Tokyo", MONTHLY_BUDGET_SINCE_KEY: "2020-01-01", MONTHLY_BUDGET_RAISED_AT_KEY: "2020-01-01"}
    saves.save(TOTAL_BUDGET=25, **posted)
    assert not {MONTHLY_BUDGET_KEY, *MONTHLY_BUDGET_FACTS} & saves.saved().keys() and saves.counted == []
    saves.save(**{MONTHLY_BUDGET_KEY: 100, BUDGET_TIMEZONE_KEY: MOSCOW})
    month = {key: saves.saved()[key] for key in (MONTHLY_BUDGET_KEY, BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_SINCE_KEY)}
    saves.save(TOTAL_BUDGET=30, **posted)
    assert {key: saves.saved()[key] for key in month} == month and MONTHLY_BUDGET_RAISED_AT_KEY not in saves.saved()
    saves.save(400, unset=[MONTHLY_BUDGET_SINCE_KEY])


def test_a_ledger_that_cannot_be_read_refuses_the_first_sum_and_never_a_raise(saves, monkeypatch):
    real = usage_store.read

    def busy(*_args, **_kwargs):
        raise UsageLockUnavailable("busy", reason="contention")

    monkeypatch.setattr(usage_store, "read", busy)
    answer = saves.save(503, **{MONTHLY_BUDGET_KEY: 100})
    assert answer["saved"] is False and "was not saved" in answer["error"] and saves.saved() == {}
    monkeypatch.setattr(usage_store, "read", real)
    saves.save(**{MONTHLY_BUDGET_KEY: 100})
    monkeypatch.setattr(usage_store, "read", busy)
    saves.save(**{MONTHLY_BUDGET_KEY: 300})
    assert contract.resolve_total_budget_usd() == 300


def test_a_sum_saved_outside_the_app_is_said_in_main_by_its_row_name():
    from ouroboros.gateway.owner_settings import settings_change_text

    said = settings_change_text({MONTHLY_BUDGET_KEY: {"old": "unlimited", "new": 40000.0}}, {"actor": "ouroboros"})
    assert said == "Limit for each month, in USD: unlimited → 40000. Changed by Ouroboros."


def test_the_loader_reads_one_sum_or_no_month_and_no_environment_carries_either(isolated_settings, monkeypatch):
    from ouroboros import config
    from ouroboros.settings_scales import setting_effect

    for stored, read in ((40000, 40000.0), ("1500", 1500.0), ("unlimited", "unlimited"), ("40k", "unlimited"),
                         (0, "unlimited"), ("", "unlimited"), (None, "unlimited")):
        isolated_settings.write_text(json.dumps({MONTHLY_BUDGET_KEY: stored}), encoding="utf-8")
        assert config.load_settings()[MONTHLY_BUDGET_KEY] == read, stored
        assert (contract.monthly_budget() is None) is (read == "unlimited"), "the gates read the same value the same way"
    monkeypatch.setenv(MONTHLY_BUDGET_KEY, "5")
    isolated_settings.write_text("{}", encoding="utf-8")
    assert config.load_settings()[MONTHLY_BUDGET_KEY] == "unlimited"
    environ = {}
    config.apply_settings_to_env({**config.load_settings(), MONTHLY_BUDGET_KEY: 9.0}, environ=environ)
    assert MONTHLY_BUDGET_KEY not in environ and setting_effect(MONTHLY_BUDGET_KEY) == "now"


# ---- the state every surface is painted from ------------------------------------------------------------------------

def _state(root):
    from ouroboros.gateway import state, state_publication

    limit = contract.resolve_total_budget_usd()
    available, _breakdown, accounting, _evolution = state._state_costs(root, limit)
    return state_publication._accounting_block(accounting, available, limit or 0.0)


def test_the_state_says_the_months_facts_with_and_without_a_limit_and_beside_an_unreadable_ledger(install, monkeypatch):
    assert _state(install)["month"] == usage_days.month_facts(install)
    said = _state(install)["month"]
    assert (said["key"], said["limit_usd"], said["left_usd"]) == ("2026-12", None, None)
    save_limits(install, month=20)
    assert (_state(install)["month"]["limit_usd"], _state(install)["month"]["zone"]) == (20.0, MOSCOW)

    def broken(*_args, **_kwargs):
        raise UsageLockUnavailable("busy", reason="contention")

    monkeypatch.setattr(usage_store, "read", broken)
    said = _state(install)
    assert said["available"] is False and said["month"]["spent_usd"] is None and said["month"]["limit_usd"] == 20.0


def test_one_state_is_one_reading_of_the_ledger(install, monkeypatch):
    """The header reads the accounting and Costs its month out of one body: a call that lands beside it is in both or in none."""
    read, landed = usage_store.read, []

    @contextlib.contextmanager
    def then_a_call_lands(root, **kwargs):
        with read(root, **kwargs) as txn:
            yield txn
        landed.append(1)
        write_call(root, f"beside-{len(landed)}", "2026-12-21", None)

    def body():
        said = _state(install)
        month = said["month"]
        assert (said["settled_usd"], said["remaining_known_usd"], said["unknown_unmetered"]) == (
            month["spent_usd"], month["left_usd"], month["unpriced"])
        return month["spent_usd"], month["left_usd"], month["unpriced"]

    save_limits(install, month=20)
    with monkeypatch.context() as busy:
        busy.setattr(usage_store, "read", then_a_call_lands)
        assert body() == (2.0, 18.0, 0) and len(landed) == 1
    with usage_store.hold(install) as txn:  # days nobody has counted yet: the month is answered from the calls
        txn.set_meta(usage_days.DAYS_META, None)
    assert body() == (2.0, 18.0, 1)


def test_a_count_midnight_and_a_new_month_each_make_a_new_state_without_a_write_of_a_call(install, monkeypatch):
    from ouroboros.gateway import state_publication as publication

    def live():
        return next(part for part in publication.probe(str(install), checkout=("", ""), spend={}, authors={"roots": [], "complete": True},
                                                       direct=([], True), model_catalog=()) if part[0] == "live")[-1]

    def counted(when):
        with usage_store.hold(install) as txn:
            txn.set_meta(usage_days.DAYS_META, {"zone": MOSCOW, "since": "2026-11", "counted": when})

    clock = SimpleNamespace(time=lambda: NOW)
    monkeypatch.setattr(publication, "time", SimpleNamespace(time=lambda: clock.time(), time_ns=time.time_ns))
    counted(None)
    first = publication._usage_revision(str(install))
    with usage_days._at_work():
        assert publication._usage_revision(str(install)) != first, "the page says that a count runs"
    assert publication._usage_revision(str(install)) == first, "and no longer says it of one that failed"
    counted("2026-12-22T00:20:01+03:00")
    landed = publication._usage_revision(str(install))
    assert landed != first and landed[:2] == first[:2], "the count wrote no call"
    clock.time = lambda: NOW + 86_400
    assert publication._usage_revision(str(install)) != landed, "yesterday is complete now"
    save_limits(install, month=20)
    december = live()
    assert december == live() == (20.0, "2026-12")
    at(monkeypatch, JANUARY)
    assert live() == (20.0, "2027-01"), "the same sum, another month"


def test_an_answer_about_decembers_money_is_not_reused_in_january(install, monkeypatch):
    """$20 in December and $20 in January are one number: a passed projection and a Resume's reading say which."""
    from supervisor import budget_resume, state

    save_limits(install, month=20)
    stale = {"limit_usd": 20.0, "period": "2026-12", "remaining_known_usd": 0.0}
    asked = []
    monkeypatch.setattr(ua, "usage_projection", lambda *_a, **_k: asked.append(1) or {"remaining_known_usd": 20.0})
    assert state.budget_remaining({}, projection=stale) == 0.0 and not asked
    observation = (contract.limit_identity(), False, None)
    assert budget_resume._panic_money_refusal(observation, check_tree=False) is None
    at(monkeypatch, JANUARY)
    assert state.budget_remaining({}, projection=stale) == 20.0 and asked
    assert budget_resume._panic_money_refusal(observation, check_tree=False)["error"] == "monetary_authority_unavailable"
    save_limits(install, total=20)  # the same number again, now of all time
    assert state.budget_remaining({}, projection={**stale, "period": "2027-01"}) == 20.0 and len(asked) == 2
    assert state.budget_remaining({}, projection={"limit_usd": 20.0, "remaining_known_usd": 3.0}) == 3.0


def test_a_month_that_turns_while_a_decision_is_pinned_pins_it_again(install, monkeypatch):
    from ouroboros import usage_admission

    save_limits(install, month=20)
    instants, pins, hold = [NOW, JANUARY], [], usage_store.hold
    monkeypatch.setattr(contract, "time", SimpleNamespace(time=lambda: instants.pop(0) if len(instants) > 1 else instants[0]))
    monkeypatch.setattr(usage_store, "hold", lambda *args, **kwargs: pins.append(1) or hold(*args, **kwargs))
    usage_admission._deciding_read(install, lambda _txn, reached: reached)
    assert len(pins) == 2, "December's limit was asked for and January's snapshot was read"


def test_the_full_breakdown_keeps_all_time_beside_its_own_total(install, monkeypatch):
    from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint

    def costs():
        return json.loads(asyncio.run(make_cost_breakdown_endpoint(install)(None)).body)

    before = costs()
    assert (before["total_cost"], before["accounting"]["limit_usd"]) == (101.0, 100.0)
    save_limits(install, month=20)
    assert costs() == before
    monkeypatch.setenv("OUROBOROS_REVIEW_RUN_CAP_USD", "102")  # an isolated run has one limit for all its money
    assert (costs()["accounting"]["limit_usd"], costs()["accounting"]["remaining_known_usd"]) == (102.0, 1.0)


# ---- the words ------------------------------------------------------------------------------------------------------

def test_every_sentence_names_the_limit_that_can_be_raised(install):
    """Without a monthly sum each is today's text to the letter; with one nobody is sent to the total."""
    from ouroboros import budget_pause, consciousness_hold, host_notice, pause_notices, task_pacing, work_stop
    from ouroboros.tools.review_helpers import review_wave_binding_fence

    ceiling = task_pacing.CostCeiling(state=task_pacing.COST_CEILING_DISABLED)
    wave = {"binding_axes": ["global"], "global_limit_usd": 20.0, "global_known_usd": 20.0}

    def said():
        return {
            "turn": host_notice.budget_spent()["record"], "task": host_notice.budget_spent(1)["record"],
            "wake": host_notice.budget_spent(2)["record"], "notice": host_notice.budget_spent()["notice"],
            "resume": work_stop.resume_outcome({"ok": False, "error": "budget_still_exhausted"})["message"],
            "tariff": work_stop.resume_outcome({"ok": False, "error": "tariff_reading"})["message"],
            "held": consciousness_hold.held_sentence({"cause": "total_budget"}),
            "stopped": pause_notices.notice_text({"reason": "budget"}),
            "wrapup": task_pacing.wrapup_last_fit_text(1.0, ceiling, 0.5),
            "beside": task_pacing.wrapup_last_fit_text(1.0, task_pacing.CostCeiling(state="active", root_cap_usd=2.0), 9.0),
            "review": review_wave_binding_fence(wave),
            "resumed": budget_pause._ceiling_words({"additional_usd": 5.0, "available_now_usd": 1.0}),
        }

    assert said() == {
        "turn": "The total budget is spent, so this turn did not start. Raise Total budget in Dashboard → Costs.",
        "task": "The total budget is spent, so this task stopped before its next paid call. Raise Total budget in Dashboard → Costs.",
        "wake": "Background consciousness wake-up stopped when the total budget was spent; unseen observations were kept for "
                "the next wake. Raise Total budget in Dashboard → Costs.",
        "notice": {"code": "budget_exhausted", "step": "raise_total_budget", "details": "setting: TOTAL_BUDGET"},
        "resume": "Resume refused: the total budget has nothing left; raise it, then press Resume.",
        "tariff": "Resume refused: the total budget has nothing left and the price of its next call is being read; press "
                  "Resume again in a moment.",
        "held": ("Its own wake-up stopped when the total budget was spent.",
                 "Raising Total budget alone resumes nothing. Stop now ends it and frees the clock for its next check."),
        "stopped": "The task paused because of its budget limit. Its work is retained. Use Resume on the task when available.",
        "wrapup": "The shared Total budget is nearly used up: $0.50 left across all tasks. This task's tree spent $1.00. One "
                  "wrap-up call still fits and another work call of this size would not, so the task is finishing now with its "
                  "best current answer. Raise Total budget in Dashboard → Costs.",
        "beside": "This task's tree spent $1.00 of its own $2.00 cap; the shared Total budget still has $9.00. One wrap-up "
                  "call still fits and another work call of this size would not, so the task is finishing now with its best "
                  "current answer.",
        "review": ("global budget TOTAL_BUDGET $20.000000, known spend $20.000000 across every task", "raise TOTAL_BUDGET"),
        "resumed": "; the owner granted $5.00 of additional known room for this wake (the total budget leaves $1.00 of it now)",
    }
    save_limits(install, month=20)
    month = said()
    assert month["turn"] == "The monthly limit is reached, so this turn did not start. Raise the limit for each month in Dashboard → Costs."
    assert month["notice"] == {"code": "budget_exhausted", "step": "raise_monthly_limit",
                               "details": "setting: OUROBOROS_MONTHLY_BUDGET_USD"}
    assert month["resume"] == "Resume refused: the monthly limit is reached; raise it in Costs first."
    # The total may have stopped it before the month was set, so the past stop names neither.
    assert month["held"] == ("Its own wake-up stopped when the spending limit was reached.", "Raising the monthly limit alone "
                             "resumes nothing. Stop now ends it and frees the clock for its next check.")
    # A wake the limit stopped after it was set goes on by itself; without a month the same fact changes nothing.
    assert consciousness_hold.held_sentence({"cause": "total_budget", "returns_on": "2026-12-31T21:00:00+00:00"}) == (
        "Its own wake-up stopped when the monthly limit was reached.", "It goes on by itself when the month starts over or you "
        "raise that limit above what is spent. Stop now ends it and frees the clock for its next check.")
    # The chat keeps this row while the card moves on, and a task's own cap leaves the same one: it sends to the card.
    assert month["stopped"] == "The task paused at a spending limit. Its work is saved, and its card says how it goes on."
    assert month["review"] == ("global budget OUROBOROS_MONTHLY_BUDGET_USD $20.000000, known spend $20.000000 across every task",
                               "raise OUROBOROS_MONTHLY_BUDGET_USD")
    assert "total budget" not in json.dumps(month).lower() and "TOTAL_BUDGET" not in json.dumps(month)
    assert month["wrapup"].startswith("The shared monthly limit is nearly used up") and "the shared monthly limit still has $9.00" in month["beside"]


def test_the_commit_gate_names_the_setting_that_can_be_raised(install, monkeypatch):
    from ouroboros.tools import review_admission, review_helpers

    monkeypatch.setattr(review_helpers, "review_wave_budget_gate", lambda *_a, **_k: {
        "binding_axes": ["global"], "global_limit_usd": 20.0, "global_known_usd": 20.0, "remaining_usd": 0.0, "limit_usd": None})
    seat = {"surface": "commit", "slot_id": "s1", "model": "m", "prompt_chars": 1, "max_completion_tokens": 1}
    for month, key in ((None, "TOTAL_BUDGET"), (20, "OUROBOROS_MONTHLY_BUDGET_USD")):
        save_limits(install, month=month)
        refused = review_admission.admit_commit_gate_wave(SimpleNamespace(), [seat])
        assert f"Known spend has reached the global budget {key} $20.000000" in refused and f"raise {key}, then" in refused


def test_the_note_under_the_limits_explains_the_one_in_force(install):
    def notes():
        return {field["note"] for field in contract.build_setup_contract("web")["budgetFields"]}

    assert notes() == {contract._BUDGET_NOTE}
    save_limits(install, month=20)
    (note,) = notes()
    assert "The limit for each month covers all work: once the known spend of the month reaches it, new paid calls are" in note
    assert "Total Budget" not in note
    assert note.endswith(contract._BUDGET_NOTE[-300:] + " A task the monthly limit stopped goes on by itself when the month "
                         "starts over or you raise that limit above what is spent.")


def test_new_sentences_are_known_words_and_the_old_ones_keep_their_place():
    """A saved notice is recognised by its exact English, a writer picks a sentence by its place."""
    from ouroboros import host_notice, pause_notices

    known = host_notice.legacy_fixed_sources()
    assert [host_notice.fixed_source("budget_exhausted", place)[:20] for place in (0, 1, 2)] == [
        "The total budget is ", "The total budget is ", "Background conscious"]
    assert {host_notice.fixed_source("budget_exhausted", place) for place in range(6)} <= known
    assert {f"Resume refused: {text}" for text in pause_notices.MONTH_REFUSAL_WORDS.values()} <= known
    assert "raise_monthly_limit" in host_notice.step_catalog()


# ---- the mind's own facts -------------------------------------------------------------------------------------------

def _budget_block(root):
    from ouroboros.context_runtime_facts import _runtime_budget_info

    return _runtime_budget_info(SimpleNamespace(drive_root=root), {"id": "t"}, SimpleNamespace(
        task_metadata={}, task_contract=None, _cost_ceiling=None, budget_drive_root=str(root), task_id="t", root_task_id="t"))


def test_the_mind_reads_whose_money_its_budget_is_and_when_it_starts_over_at_the_old_length(install):
    old = _budget_block(install)
    assert "month" not in old and old["spent_basis"] == "known_settled_incl_estimates"
    assert "new paid calls at the shared Total budget" in old["in_task_cost_ceiling"]["rule"]
    # The same amounts in both, so that only the words are measured: what a mind is sent first must not grow.
    save_limits(install, month=100)
    new = _budget_block(install)
    amounts = ("total_usd", "spent_usd", "remaining_usd")
    assert new["month"] == "2026-12 until 2027-01-01 +03:00" and "spent_basis" not in new
    assert "new paid calls at the shared monthly limit" in new["in_task_cost_ceiling"]["rule"]
    assert "known spend (confirmed and estimated" in new["in_task_cost_ceiling"]["rule"], "what the dropped basis said"
    measured = {key: value for key, value in new.items() if key not in amounts} | {key: old[key] for key in amounts}
    assert len(json.dumps(measured, indent=2)) <= len(json.dumps(old, indent=2))


# ---- /status --------------------------------------------------------------------------------------------------------

def _status():
    from supervisor import state

    text = state.status_text({}, [], {}).splitlines()
    return text[next(i for i, line in enumerate(text) if line.startswith("budget_")):]


def test_status_says_when_the_month_starts_over_and_what_is_all_time(install):
    plain = _status()
    assert plain[0] == "budget_total: $100" and "all time:" not in plain
    save_limits(install, month=20)
    said = _status()
    assert said[0].startswith("budget_month: $20.00 for 2026-12, starts over 2027-01-01 (Europe/Moscow)")
    after = said[said.index("all time:") + 1:]
    assert after == plain[plain.index(next(line for line in plain if line.startswith("spent_calls"))):]
    save_limits(install, month=2.49)
    said = _status()
    assert said[0].startswith("budget_month: $2.49 ") and "budget_remaining: $0.49" in said, "the cents are what is left of it"


# ---- the gates ------------------------------------------------------------------------------------------------------

def paid(root, **fields):
    return ua.AttemptRequest(**{"model": "openai/gpt-5.2", "provider": "openai", "drive_root": root, "task_id": "w",
                                "root_task_id": "w", "source": "test", "reservation_usd": 0.5, **fields})


def free(root):
    return paid(root, model="local-model", provider="local", reservation_usd=0.0)


def _state_body(root, monkeypatch):
    """The whole ``/api/state``, which every page, Telegram and a terminal read."""
    from ouroboros.gateway.state import api_state
    from supervisor import queue, workers

    for name, value in (("WORKERS", {}), ("PENDING", []), ("RUNNING", {})):
        monkeypatch.setattr(workers, name, value)
        if hasattr(queue, name):
            monkeypatch.setattr(queue, name, value)
    app = SimpleNamespace(state=SimpleNamespace(drive_root=root, app_start=0.0))
    request = Request({"type": "http", "method": "GET", "path": "/api/state", "headers": [], "query_string": b"",
                       "scheme": "http", "server": ("test", 80), "client": ("test", 1), "app": app})
    response = asyncio.run(api_state(request))
    assert response.status_code == 200, response.body
    return json.loads(response.body)


def _telegram(body, monkeypatch):
    """What the bot's status answers about money, from the state it asks this core for."""
    from tests.test_telegram_model_budget import _load_plugin

    plugin = _load_plugin()

    async def state(_api):
        return body

    monkeypatch.setattr(plugin, "_load_runtime_state", state)
    monkeypatch.setattr(plugin, "_collect_health", lambda *_: "")
    words = asyncio.run(plugin._compile_status_text(SimpleNamespace(), "en"))
    return {name.lower(): float(amount) for name, amount in re.findall(r"(Spent|Limit|Remaining): `\$([\d.]+)`", words)}


def _task(root):
    """A running work's own scope and context, as its loop and a session it delegates carry them."""
    from ouroboros.task_pacing import COST_CEILING_DISABLED, CostCeiling
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=root, drive_root=root)
    ctx.task_id, ctx.task_metadata, ctx._cost_ceiling = "w", {}, CostCeiling(state=COST_CEILING_DISABLED)
    return ua.usage_scope(ua.UsageScope(drive_root=root, task_id="w", root_task_id="w")), ctx


def _readers(root, monkeypatch):
    """What every reader of the shared money says is left, all of them asked at one moment."""
    from ouroboros import agent_startup_checks, consciousness_allowance, loop_budget, task_pacing
    from ouroboros.usage_admission import review_wave_admission
    from supervisor import state

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")
    monkeypatch.setattr(state, "check_openrouter_ground_truth", lambda *_: None)
    assert state.update_budget_from_usage({}) is True
    kept = json.loads(state.STATE_PATH.read_text(encoding="utf-8"))["usage_accounting"]
    status = next(line for line in _status() if line.startswith("budget_remaining"))
    body, wave = _state_body(root, monkeypatch), review_wave_admission(
        root, root_task_id="w", task_id="w", models=["openai/gpt-5.2"], prompt_chars=100, max_completion_tokens=10)
    wake = consciousness_allowance.allowance_resume_decision(root, {"id": "w"}, {}, now=NOW)
    scope, _ctx = _task(root)
    with scope:
        wallet, wrapup = task_pacing.shared_wallet_observation(), loop_budget._wrapup_global_remaining()
    return {
        "the supervisor's doors": state.budget_remaining({}, strict=True),
        "a loop thread's first look": state.budget_remaining({}, allow_stale=True),
        "the header": max(0.0, body["budget_limit"] - body["spent_usd"]),
        "the state's accounting": body["accounting"]["remaining_known_usd"],
        "Costs": body["accounting"]["month"]["left_usd"],
        "Evolution": body["evolution_state"]["budget_remaining_usd"],
        "Telegram": _telegram(body, monkeypatch)["remaining"],
        "/status": float(status.partition("$")[2]),
        "the saved state": kept["remaining_known_usd"],
        "the mind's facts": _budget_block(root)["remaining_usd"],
        "its pacing": wallet["remaining_usd"], "its wrap-up": wrapup,
        "the check at a start": agent_startup_checks.check_budget(SimpleNamespace(budget_drive_root=root))[0]["remaining_usd"],
        "a review": wave["global_remaining_usd"],
        "consciousness": wake.get("available_now_usd", wake.get("error")),
    }


def _doors(root):
    """Which doors let the next call through, ``(a paid one, a free one)``: None where the door has no free one."""
    from ouroboros.live_usage import check_live_budget
    from ouroboros.usage_admission import (
        global_limit_reached, global_limit_refuses, optional_paid_dispatch_allowed, review_wave_admission,
    )
    from supervisor import budget_resume, state

    def lets(call, *args, **kwargs):
        try:
            return call(*args, **kwargs) is not False
        except ua.BudgetExceeded as refused:
            assert refused.limit_scope in ("", "global")
            return False

    def reviewed(model, local):
        return review_wave_admission(root, root_task_id="w", task_id="w", models=[model], use_local=local, prompt_chars=100,
                                     max_completion_tokens=10)["fits"]

    def resumed(local):
        task = {"id": "w", "metadata": {"delegation_role": "subagent", "use_local_model": local,
                                        "model": "local-model" if local else "openai/gpt-5.2"}}
        return budget_resume._global_money_refusal(None, state.budget_remaining, [task], root, read="cache") is None

    routes = (("openai/gpt-5.2", False, "", False), ("local-model", True, "", False))
    scope, ctx = _task(root)
    with scope:
        credits = optional_paid_dispatch_allowed(ctx)
    return {
        "the limit": (not global_limit_reached(root), None),
        "a reservation": (lets(ua.reserve_attempt, paid(root)), lets(ua.reserve_attempt, free(root))),
        "a start and the next round": tuple(not global_limit_refuses(route, root=root) for route in routes),
        "a review": (reviewed("openai/gpt-5.2", False), reviewed("local-model", True)),
        "Resume": (resumed(False), resumed(True)),
        "a voice call": (lets(check_live_budget, engine="openai", model="gpt-live", task_id="w", drive_root=root), None),
        "a delegated session's paid credits": (credits, None),
    }


def _all_say(readers, amount):
    """Every reader names ``amount``; consciousness names its refusal instead of $0."""
    expected = dict.fromkeys(readers, float(amount)) | ({} if amount else {"consciousness": "budget_still_exhausted"})
    assert readers == expected


def _all_let(doors, paid_calls):
    assert doors == {name: (paid_calls, None if free_one is None else True) for name, (_, free_one) in doors.items()}


def test_every_reader_says_the_months_eighteen_dollars_and_every_door_agrees(install, monkeypatch):
    """No month, room in it, its last dollar and the first of the next one, each asked of everybody at one moment."""
    from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint

    def total():
        return json.loads(asyncio.run(make_cost_breakdown_endpoint(install)(None)).body)["total_cost"]

    plain = _readers(install, monkeypatch)
    assert plain.pop("Costs") is None, "without a monthly sum the month has nothing left to say"
    _all_say(plain, 0)
    _all_let(_doors(install), False)
    save_limits(install, month=20)
    _all_say(_readers(install, monkeypatch), 18)
    _all_let(_doors(install), True)
    write_call(install, "rest", "2026-12-21", "18")
    with usage_store.read(install) as txn:
        marker = txn.marker()
    _all_say(_readers(install, monkeypatch), 0)
    at(monkeypatch, JANUARY - 1)
    _all_say(_readers(install, monkeypatch), 0)
    at(monkeypatch, JANUARY)
    _all_say(_readers(install, monkeypatch), 20)
    with usage_store.read(install) as txn:
        assert txn.marker() == marker, "nothing ran and nothing was written: the month has turned"
    assert total() == 119.0, "all of it, whatever the month says"
    at(monkeypatch, NOW)
    _all_let(_doors(install), False)
    at(monkeypatch, JANUARY)
    _all_let(_doors(install), True)


def test_the_refusal_of_a_reservation_names_the_months_limit(install):
    save_limits(install, month=2)
    with pytest.raises(ua.BudgetExceeded, match=r"\$2\.0+.*limit=\$2\.0+"):
        ua.reserve_attempt(paid(install))


def test_a_page_in_tokyo_sets_the_first_sum_on_a_server_in_utc(isolated_settings, monkeypatch):
    """The whole way with nothing stubbed: an older version's ledger, the start's count by the computer's midnights, the
    save that cuts the days by the page's, and the gate that admits by them."""
    root = isolated_settings.parent
    (root / "state").mkdir()
    monkeypatch.setenv("TZ", "UTC")
    at(monkeypatch, NOW)
    usage_store.migrate_from_journal(root)
    write_call(root, "october", "2026-10-03", "99")
    write_call(root, "november", "2026-11-30", "5", ts="2026-11-30T14:59:59+00:00")
    write_call(root, "december", "2026-11-30", "2", ts="2026-11-30T15:00:00+00:00")  # the first midnight of December in Tokyo
    with usage_store.hold(root) as txn:  # as the older version leaves it
        txn.set_meta(usage_days.DAYS_META, None)
        txn.conn.execute("DELETE FROM summaries WHERE scope=?", (usage_days.DAY_SCOPE,))
    try:
        usage_days.start_count(root).join(20)
        said = usage_days.month_facts(root)
        assert (said["zone"], said["spent_usd"], said["limit_usd"]) == ("UTC", 0.0, None)
        client = TestClient(settings_app(monkeypatch, isolated_settings))
        assert client.post("/api/settings", json={MONTHLY_BUDGET_KEY: 2.5, BUDGET_TIMEZONE_KEY: "Asia/Tokyo"}).status_code == 200
        said = usage_days.month_facts(root)
        assert (said["zone"], said["starts_at"]) == ("Asia/Tokyo", "2026-11-30T15:00:00+00:00")
        assert (said["spent_usd"], said["left_usd"], said["counting"]) == (2.0, 0.5, False)
        assert ua.usage_projection(root)["remaining_known_usd"] == 0.5
        ua.reserve_attempt(paid(root))
        write_call(root, "rest", "2026-12-21", "0.5")
        with pytest.raises(ua.BudgetExceeded):
            ua.reserve_attempt(paid(root))
    finally:
        usage_store.forget(root)


def test_a_call_reserved_before_the_last_dollar_is_not_sent_after_it(install):
    save_limits(install, month=20)
    held, unpaid = ua.reserve_attempt(paid(install)), ua.reserve_attempt(free(install))
    write_call(install, "rest", "2026-12-21", "18")
    with pytest.raises(ua.BudgetExceeded, match="before dispatch"):
        ua.mark_dispatched(held)
    ua.mark_dispatched(unpaid)


def test_without_a_month_or_under_a_runs_own_cap_all_time_counts_as_before(install, monkeypatch):
    save_limits(install, total=150)
    plain = _readers(install, monkeypatch)
    assert plain.pop("Costs") is None
    _all_say(plain, 49)
    save_limits(install, total=150, month=20)
    _all_say(_readers(install, monkeypatch), 18)
    save_limits(install, total=150)
    again = _readers(install, monkeypatch)
    assert again.pop("Costs") is None and again == plain, "a removed month leaves the total as it was"
    save_limits(install, month=20)
    monkeypatch.setenv("OUROBOROS_REVIEW_RUN_CAP_USD", "3")
    assert contract.limit_identity() == (3.0, "")
    with usage_store.read(install) as txn:
        assert txn.summary()["settled_usd"] == 101.0

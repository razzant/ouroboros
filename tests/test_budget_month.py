"""The monthly limit where a person and the mind meet it: its save."""

from __future__ import annotations

import datetime as dt
import json
import time
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros import settings_setup_contract as contract, usage_days, usage_store
from ouroboros.settings_setup_contract import (
    BUDGET_TIMEZONE_KEY, MONTHLY_BUDGET_FACTS, MONTHLY_BUDGET_KEY, MONTHLY_BUDGET_RAISED_AT_KEY, MONTHLY_BUDGET_SINCE_KEY,
)
from ouroboros.usage_ledger import UsageLockUnavailable
from tests._settings_http import isolated_settings as isolated_settings
from tests._settings_http import settings_app

MOSCOW = "Europe/Moscow"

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

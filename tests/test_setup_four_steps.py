"""What Start saves from the four steps: for a newcomer what the seven steps saved, and a sum for each month; over a
saved document only what was changed.

``NEWCOMERS`` are the drafts the seven-step page sent when every step was left as it stood, recorded from that page; the
agents are the preview's own answer, as the page sends them. The four-step page sends the same draft and the month."""
from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros.preflight_node import resolve_node
from ouroboros.remote_placement import AGENT_REVISIONS
from ouroboros.settings_setup_contract import (
    BUDGET_TIMEZONE_KEY, CONSCIOUSNESS_DAILY_KEY, MONTHLY_BUDGET_FACTS, MONTHLY_BUDGET_KEY, MONTHLY_BUDGET_RAISED_AT_KEY,
    MONTHLY_BUDGET_SINCE_KEY, ONBOARDING_ATTEMPT_KEY, ONBOARDING_COMPLETED_KEY,
)
from ouroboros.setup_bootstrap import spending_limit
from tests.test_onboarding_complete_endpoint import (
    LIVE_SNAPSHOT, SUBAGENTS_SETTING, _routed, onboarding as onboarding,  # the real atomic settings fixture
)

MAIN, LIGHT, VISION, MIND, SPARE, SAFETY = ROLES = (
    "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS",
    "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_SAFETY")
PLAN = "claudexor::codex=gpt-5.6-sol"
CATALOG = [{"value": PLAN, "provider_id": "codex", "source": "codex", "is_default": True, "available": True}]
START, PREVIEW = "/api/onboarding/complete", "/api/onboarding/subagents/preview"
PAGE = {"client_surface": {"timezone": "Asia/Tokyo"}, "consciousness": True}
NO_LOCAL = {"LOCAL_MODEL_SOURCE": "", "LOCAL_MODEL_FILENAME": "", "LOCAL_MODEL_CHAT_FORMAT": "",
            "LOCAL_MODEL_CONTEXT_LENGTH": 80000, "LOCAL_MODEL_N_GPU_LAYERS": -1, "LOCAL_ROUTING_MODE": "cloud"}
KEY = "sk-or-v1-fixture-key-000001"
ROUTER = ("google/gemini-4-hydrogen", "openai/gpt-6-luna", "", "", "openai/gpt-6.1-terra", "")
# (the plans signed in, the access typed, the six roles as the page proposed them)
NEWCOMERS = {
    "plan": (("codex",), {}, (PLAN, PLAN, "", PLAN, "", "")),
    "plan-and-helper": (("codex", "claude"), {}, (PLAN, PLAN, "", PLAN, "", "")),
    "openrouter-key": ((), {"OPENROUTER_API_KEY": KEY}, ROUTER),
    "openai-key": ((), {"OPENAI_API_KEY": "sk-fixture-openai-key-0001", "OPENAI_API_SURFACE": "responses"},  # a new key's API
                   ("openai::gpt-6.1-terra", "openai::gpt-6-luna", "", "", "openai::gpt-6.1-sol", "")),
    "provider-with-a-region": ((), {"MINIMAX_API_KEY": "fixture-minimax-key-0001", "MINIMAX_REGION": "cn_zh"},
                               ("minimax::MiniMax-M3", "minimax::MiniMax-M3.1-Flash", "", "", "minimax::MiniMax-M3.1-Flash", "")),
    "own-server": ((), {"OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "my-server", "label": "My server",
                                                   "base_url": "http://127.0.0.1:9/v1"}]},
                   ("openai-compatible@my-server::own-model", "", "", "", "", "")),  # the one Main the person types
    "local-model": ((), {"LOCAL_MODEL_SOURCE": "unsloth/Qwen3.5-9B-GGUF", "LOCAL_MODEL_FILENAME": "Qwen3.5-9B-Q4_K_M.gguf",
                         "LOCAL_ROUTING_MODE": "all"}, ("google/gemini-4-hydrogen", "", "", "", "", "")),
    "key-and-helper": (("claude",), {"OPENROUTER_API_KEY": KEY}, ROUTER),
}


def _start(install, body, *, status=200):
    answer = install.client.post(START, json=body)
    assert answer.status_code == status, answer.text
    return answer.json()


def _newcomer(install, case):
    """The draft of one newcomer with the agents its preview proposes."""
    families, access, roles = NEWCOMERS[case]
    install.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "profiles": _routed(*families),
                                         "model_catalog": CATALOG if "codex" in families else [],
                                         "harnesses": [row for row in LIVE_SNAPSHOT["harnesses"] if row["id"] in families]}
    body = {**PAGE, **NO_LOCAL, "OUROBOROS_CONNECTIONS": [], **access, **dict(zip(ROLES, roles)),
            "propose_models": [role for role in ROLES if role != MAIN or case != "own-server"],
            "OUROBOROS_MODEL_ACCOUNTS": {}, "OUROBOROS_MODEL_CONTEXT_WINDOWS": {},
            "subscriptionsConnected": bool(families), "skipSubscriptionPresets": False}
    preview = install.client.post(PREVIEW, json=body)
    assert preview.status_code == 200, preview.text
    return {**body, SUBAGENTS_SETTING: preview.json()["available_subagents"]}


def _saved(install, *without):
    volatile = {ONBOARDING_COMPLETED_KEY, ONBOARDING_ATTEMPT_KEY, *without}
    return {key: value for key, value in install.saved().items() if key not in volatile}


@pytest.mark.parametrize("case", NEWCOMERS)
def test_a_newcomer_saves_what_the_seven_steps_saved_and_a_month(onboarding, case):
    draft = _newcomer(onboarding, case)
    _start(onboarding, draft)
    seven = _saved(onboarding)
    onboarding.settings_path.unlink()
    _start(onboarding, {**draft, MONTHLY_BUDGET_KEY: 200.0})
    four = _saved(onboarding)
    assert (four.pop(MONTHLY_BUDGET_KEY), four.pop(BUDGET_TIMEZONE_KEY)) == (200.0, "Asia/Tokyo")
    assert four.pop(MONTHLY_BUDGET_SINCE_KEY)
    # Each Start mints its own opaque revision for every agent it saves: the agents are the same, the values never are.
    revised = [document.pop(AGENT_REVISIONS) for document in (seven, four)]
    assert four == seven
    agents = {row["subagent_id"] for row in json.loads(four[SUBAGENTS_SETTING])["items"]}
    assert agents and [set(revisions) for revisions in revised] == [agents, agents]
    minted = [value for revisions in revised for value in revisions.values()]
    assert all(re.fullmatch("[0-9a-f]{32}", value) for value in minted) and len(set(minted)) == len(minted)
    # What the steps that left used to say still stands, and the way that thinks is the one chosen.
    assert (four["OUROBOROS_RUNTIME_MODE"], four["TOTAL_BUDGET"], four["OUROBOROS_PER_TASK_COST_USD"]) == ("advanced", 200.0, 50.0)
    assert four["OUROBOROS_ONBOARDING_CONSCIOUSNESS"] == "on" and four[MAIN] == draft[MAIN]
    assert four["USE_LOCAL_MAIN"] is (case == "local-model")


USED = {"OPENROUTER_API_KEY": KEY, MAIN: "openai/gpt-5.6-sol"}
LOCAL = {MAIN: "own-label", "LOCAL_MODEL_SOURCE": "/models/fixture.gguf", "LOCAL_MODEL_CONTEXT_LENGTH": 32768,
         "USE_LOCAL_MAIN": True, "USE_LOCAL_LIGHT": True}
MONTH = {MONTHLY_BUDGET_KEY: 40.0, BUDGET_TIMEZONE_KEY: "Europe/Belgrade", MONTHLY_BUDGET_SINCE_KEY: "2026-12-01T00:00:00+00:00"}
ROSTER = json.dumps({"enabled": True, "items": [
    {"subagent_id": "reader", "recommended_use": "Reads.", "enabled": True, "review_eligible": True,
     "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}}]})
INSTALLS = {
    "no-limits": {**USED, "TOTAL_BUDGET": 0, "OUROBOROS_PER_TASK_COST_USD": 0, CONSCIOUSNESS_DAILY_KEY: 0,
                  "OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_SKILLS_REPO_PATH": "/fixture/skills"},
    "nothing-but-a-key": {"OPENROUTER_API_KEY": KEY},
    "local-main": LOCAL,
    "a-month": {**USED, **MONTH},
    "own-agents": {**USED, SUBAGENTS_SETTING: ROSTER},
    "agents-off": {**USED, SUBAGENTS_SETTING: json.dumps({"enabled": False, "items": []})},
    "older-review-lanes": {**USED, "OUROBOROS_REVIEWER_SLOTS": "[]"},
    "blank-roles": {**USED, **dict.fromkeys(ROLES[1:], "")},
    "plan-main": {MAIN: PLAN, LIGHT: PLAN, SPARE: ""},
    # Settings writes each field by itself: a file and a format can stand where the model was cleared.
    "local-model-cleared": {**USED, "LOCAL_MODEL_SOURCE": "", "LOCAL_MODEL_FILENAME": "own.gguf", "LOCAL_MODEL_CHAT_FORMAT": "chatml"},
}


def _keep(install, document):
    """The document as this install's own migration leaves it: the state a second setup finds."""
    from ouroboros.config import load_settings

    install.settings_path.write_text(json.dumps(document), encoding="utf-8")
    load_settings(migrate=True)
    return install.saved()


def _facts(document):
    return {key: value for key, value in document.items() if not key.startswith("OUROBOROS_ONBOARDING_")}


def _page_request(install):
    """What the page itself posts when setup is opened over this document and nothing on it is touched."""
    from ouroboros.gateway.onboarding_host import _live_setup

    drive_root = install.settings_path.parent
    _settings, bootstrap = _live_setup(SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=drive_root))))
    node = resolve_node()
    assert node, "the page's own request needs Node"
    run = subprocess.run([node, "web/tests/helpers/setup_request.js"], input=json.dumps(bootstrap), text=True, encoding="utf-8",
                         cwd=pathlib.Path(__file__).resolve().parents[1], capture_output=True, timeout=120, check=True)
    answer = json.loads(run.stdout.splitlines()[-1])
    assert answer["body"], answer
    return answer["body"]


@pytest.mark.parametrize("launched", [False, True], ids=["", "launch-variables"])
@pytest.mark.parametrize("case", INSTALLS)
def test_a_second_setup_without_an_edit_leaves_the_document_as_it_is(onboarding, monkeypatch, case, launched):
    """Nothing named is nothing chosen: a zero stays a zero, an absent key absent, the local model where it runs, the
    agents theirs or automatic, and what the launch sets goes on coming from the launch."""
    if launched:
        for key, value in {"TOTAL_BUDGET": "77", "OUROBOROS_MODEL_VISION": "openai/operator-vision",
                           CONSCIOUSNESS_DAILY_KEY: "19"}.items():
            monkeypatch.setenv(key, value)
    before = _keep(onboarding, INSTALLS[case])
    # A signed-in plan is seen, not chosen: the page says so on every run.
    body = {**PAGE, "subscriptionsConnected": case == "plan-main", "skipSubscriptionPresets": False}
    assert onboarding.client.post(PREVIEW, json=body).status_code == 200
    assert onboarding.saved() == before
    _start(onboarding, body)
    assert _facts(onboarding.saved()) == _facts(before)
    assert onboarding.saved()[ONBOARDING_COMPLETED_KEY]


@pytest.mark.parametrize("case", ["no-limits", "a-month", "local-main", "local-model-cleared"])
def test_the_page_opened_again_and_left_untouched_changes_nothing(onboarding, case):
    before = _keep(onboarding, INSTALLS[case])
    _start(onboarding, _page_request(onboarding))
    assert _facts(onboarding.saved()) == _facts(before)
    assert onboarding.saved()[ONBOARDING_COMPLETED_KEY]


@pytest.mark.parametrize("case,edit", [
    ("no-limits", {"TOTAL_BUDGET": 60.0}), ("no-limits", {CONSCIOUSNESS_DAILY_KEY: 2.5}),
    ("no-limits", {"OUROBOROS_RUNTIME_MODE": "pro"}), ("nothing-but-a-key", {CONSCIOUSNESS_DAILY_KEY: 0.0}),
    ("a-month", {MONTHLY_BUDGET_KEY: 25.0}), ("local-main", {"TOTAL_BUDGET": 60.0}),
])
def test_a_second_setup_changes_the_one_thing_that_was_changed(onboarding, case, edit):
    before = _keep(onboarding, INSTALLS[case])
    _start(onboarding, {**PAGE, **edit})
    assert _facts(onboarding.saved()) == _facts({**before, **edit})


def test_a_raise_in_setup_is_dated_like_one_in_costs_and_moves_no_midnight(onboarding):
    before = _keep(onboarding, INSTALLS["a-month"])
    _start(onboarding, {**PAGE, MONTHLY_BUDGET_KEY: 90})
    after = _facts(onboarding.saved())
    assert after.pop(MONTHLY_BUDGET_RAISED_AT_KEY)
    assert after == _facts({**before, MONTHLY_BUDGET_KEY: 90.0})  # its zone and first date with it, not the page's


def test_a_second_setup_that_moves_main_moves_what_follows_from_it_and_nothing_else(onboarding):
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": CATALOG}
    before = _keep(onboarding, {**LOCAL, "TOTAL_BUDGET": 0, VISION: "openai/own-vision", SUBAGENTS_SETTING: ROSTER})
    _start(onboarding, {**PAGE, MAIN: PLAN, "LOCAL_ROUTING_MODE": "cloud", "subscriptionsConnected": True})
    after = _facts(onboarding.saved())
    # The roles leave the local model; its file stays for the next time.
    assert after == _facts({**before, MAIN: PLAN, "USE_LOCAL_MAIN": False, "USE_LOCAL_LIGHT": False})


@pytest.mark.parametrize("left,sessions", [({"skipSubscriptionPresetsFor": ["claude"]}, {"codex"}), ({"skipSubscriptionPresets": True}, set())],
                         ids=["without-one-program", "without-helpers"])
@pytest.mark.parametrize("used", [False, True], ids=["newcomer", "in-use-no-saved-list"])
def test_the_list_made_without_a_program_is_the_one_start_saves(onboarding, used, left, sessions):
    """The page asks for the list under the words Start then declares and names it as the host's own proposal. An install
    in use that never saved a list gets the one without what was left out in this run, no dead end."""
    harnesses = [{**row, "models": []} if row["id"] == "claude" else row for row in LIVE_SNAPSHOT["harnesses"]]
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "profiles": _routed("codex", "claude"), "harnesses": harnesses, "model_catalog": CATALOG}
    before = _keep(onboarding, {**USED, ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00+00:00"}) if used else {}
    roles = {MAIN: PLAN} if used else dict(zip(ROLES, NEWCOMERS["plan"][2]))
    body = {**PAGE, **({} if used else NO_LOCAL), **roles, "LOCAL_ROUTING_MODE": "cloud", "propose_models": list(ROLES[1:]),
            "subscriptionsConnected": True, "skipSubscriptionPresets": False}
    refused = onboarding.client.post(PREVIEW, json=body)
    assert refused.status_code == 503 and [row["harness"] for row in refused.json()["programs"]] == ["claude"], refused.text
    assert refused.json()["can_exclude"] is refused.json()["can_skip"] is True

    shown = onboarding.client.post(PREVIEW, json={**body, **left})
    assert shown.status_code == 200 and shown.json()["source"] == "onboarding_default", shown.text
    shown = shown.json()["available_subagents"]
    _start(onboarding, {**body, **left, SUBAGENTS_SETTING: shown, "generatedSubagents": True})
    saved = json.loads(onboarding.saved()[SUBAGENTS_SETTING])
    assert [row["subagent_id"] for row in saved["items"]] == [row["subagent_id"] for row in shown["items"]]
    assert {row["route"]["target_id"].partition("=")[0] for row in saved["items"] if row["route"]["kind"] == "agent_session"} == sessions
    assert [row for row in saved["items"] if row.get("review_eligible") is True], "somebody checks the work"
    assert not before.get(SUBAGENTS_SETTING)


@pytest.mark.parametrize("own", ["saved", "operator"])
@pytest.mark.parametrize("engine", ["lists-nothing", "down"])
def test_a_list_the_install_keeps_is_no_question_whatever_its_programs_answer(onboarding, monkeypatch, own, engine):
    """The preview shows the saved list, or the operator's, as it stands. The engine only proposes models for the roles
    nobody chose, none while it is down; Start asks nothing either and saves that list or leaves it alone."""
    silent = [{**row, "models": [], "models_error": "down"} if row["id"] == "claude" else row for row in LIVE_SNAPSHOT["harnesses"]]
    onboarding.calls["snapshot_payload"] = RuntimeError("down") if engine == "down" else {
        **LIVE_SNAPSHOT, "profiles": _routed("codex", "claude"), "harnesses": silent, "model_catalog": CATALOG}
    body = {**PAGE, **NO_LOCAL, "subscriptionsConnected": True, "skipSubscriptionPresets": False}
    if own == "saved":
        before = _keep(onboarding, {**USED, SUBAGENTS_SETTING: ROSTER, ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00+00:00"})
        body[MAIN] = PLAN
    else:
        monkeypatch.setenv(SUBAGENTS_SETTING, ROSTER)
        body.update(dict.fromkeys(ROLES, ""), propose_models=list(ROLES))
    shown = onboarding.client.post(PREVIEW, json=body)
    assert shown.status_code == 200, shown.text
    shown = shown.json()
    assert (shown["source"], [row["subagent_id"] for row in shown["available_subagents"]["items"]]) == ("configured", ["reader"])
    assert shown["model_settings"].get(MAIN) == (PLAN if (own, engine) == ("operator", "lists-nothing") else None)
    _start(onboarding, body if own == "saved" else {**body, MAIN: PLAN, SUBAGENTS_SETTING: shown["available_subagents"]})
    saved = onboarding.saved()
    assert saved[MAIN] == PLAN
    if own == "saved":
        assert saved[SUBAGENTS_SETTING] == before[SUBAGENTS_SETTING]


@pytest.mark.parametrize("omission", [{}, {"skipSubscriptionPresets": True}, {"skipSubscriptionPresetsFor": ["codex"]}],
                         ids=["with-helpers", "without-any", "without-its-helper"])
@pytest.mark.parametrize("used", [False, True], ids=["newcomer", "in-use"])
def test_a_plan_nobody_is_signed_in_to_any_more_is_never_saved_as_main(onboarding, used, omission):
    """No way on mends that, so none is worth a press: the refusal is about Main, whatever setup goes on without. The
    read has to say so: an account that is there, or an engine that does not answer, refuses nothing."""
    before = _keep(onboarding, {**USED, ONBOARDING_COMPLETED_KEY: "2026-12-01T00:00:00+00:00"}) if used else {}
    body = {**PAGE, **NO_LOCAL, **dict(zip(ROLES, NEWCOMERS["plan"][2])), "subscriptionsConnected": True, "skipSubscriptionPresets": False, **omission}
    gone = {**LIVE_SNAPSHOT, "profiles": _routed("claude"), "model_catalog": []}
    signed_off = _routed("codex", "claude")
    signed_off["profiles"][0]["status"]["verification"] = "failed"
    for payload in (gone, {**LIVE_SNAPSHOT, "profiles": signed_off, "model_catalog": CATALOG}):
        onboarding.calls["snapshot_payload"] = payload
        for url in (PREVIEW, START):
            refusal = onboarding.client.post(url, json=body)
            assert (refusal.status_code, refusal.json()["code"], refusal.json()["saved"]) == (503, "main_without_access", False), refusal.text
    assert (onboarding.saved() or {}) == before
    onboarding.calls["snapshot_payload"] = RuntimeError("down") if omission.get("skipSubscriptionPresets") else {
        **LIVE_SNAPSHOT, "profiles": _routed("codex", "claude"), "model_catalog": CATALOG}
    shown = onboarding.client.post(PREVIEW, json=body)
    assert shown.status_code == 200, shown.text
    _start(onboarding, {**body, SUBAGENTS_SETTING: shown.json()["available_subagents"], "generatedSubagents": True})
    assert onboarding.saved()[MAIN] == PLAN


@pytest.mark.parametrize("main,pinned", [
    ("claudexor::codex=gpt-5.6-terra", True), ("claudexor::claude=claude-opus-5-5", False), ("openai/gpt-5.6-luna", False)])
def test_a_main_moved_without_its_maps_leaves_the_account_and_the_size_of_the_old_one(onboarding, main, pinned):
    """A key has no account and another plan not this one; a size of context was chosen for one model."""
    accounts, windows = "OUROBOROS_MODEL_ACCOUNTS", "OUROBOROS_MODEL_CONTEXT_WINDOWS"
    before = _keep(onboarding, {"OPENROUTER_API_KEY": KEY, MAIN: PLAN, LIGHT: PLAN, SPARE: "",
                                accounts: json.dumps({"main": "codex-work", "light": "codex-work"}),
                                windows: json.dumps({"main": 100000, "light": 90000})})
    _start(onboarding, {**PAGE, MAIN: main, "LOCAL_ROUTING_MODE": "cloud"})
    after = _facts(onboarding.saved())
    kept = {"main": "codex-work", "light": "codex-work"} if pinned else {"light": "codex-work"}
    assert (json.loads(after.pop(accounts)), json.loads(after.pop(windows))) == (kept, {"light": 90000})
    assert after == _facts({key: value for key, value in {**before, MAIN: main}.items() if key not in (accounts, windows)})


@pytest.mark.parametrize("named", ["Mars/Olympus", None])
def test_a_page_without_a_usable_zone_saves_the_first_month_in_the_hosts(onboarding, named):
    from ouroboros.client_surface import normalize_timezone_name

    _start(onboarding, {**_newcomer(onboarding, "openrouter-key"), "client_surface": {"timezone": named},
                        MONTHLY_BUDGET_KEY: 200})
    saved = onboarding.saved()[BUDGET_TIMEZONE_KEY]
    assert saved and normalize_timezone_name(saved) == saved


def test_a_start_that_cannot_count_the_month_saves_nothing(onboarding, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageAccountingError

    def busy(*_args, **_kwargs):
        raise UsageAccountingError("the store is held")

    draft = _newcomer(onboarding, "openrouter-key")
    monkeypatch.setattr(usage_store, "read", busy)
    answer = _start(onboarding, {**draft, MONTHLY_BUDGET_KEY: 200}, status=503)
    assert (answer["code"], answer["saved"]) == ("month_unavailable", False) and onboarding.saved() == {}


@pytest.mark.parametrize("path", [PREVIEW, START])
@pytest.mark.parametrize("key,value", [
    *((CONSCIOUSNESS_DAILY_KEY, value) for value in (True, -1, "", "ten", None, "nan", "inf")),
    *((MONTHLY_BUDGET_KEY, value) for value in (0, -5, "", True, None, "nan")),
])
def test_a_sum_that_is_no_sum_is_refused_before_anything_is_saved(onboarding, path, key, value):
    answer = onboarding.client.post(path, json={**_newcomer(onboarding, "openrouter-key"), key: value})
    assert answer.status_code == 400 and "sum in dollars" in answer.json()["error"], answer.text
    assert onboarding.saved() == {}


def test_the_limits_step_is_told_the_one_limit_that_rules(monkeypatch):
    monkeypatch.delenv("TOTAL_BUDGET", raising=False)
    fresh = spending_limit({"TOTAL_BUDGET": 200.0}, {}, fresh_install=True)
    assert (fresh["settingKey"], fresh["period"], fresh["value"], fresh["sendUntouched"]) == (MONTHLY_BUDGET_KEY, "month", 200.0, True)

    def told(document, **settings):
        row = spending_limit({"TOTAL_BUDGET": 200.0, **document, **settings}, document)
        assert row["sendUntouched"] is False
        return row["settingKey"], row["period"], row["value"], row["zone"]

    assert told({"TOTAL_BUDGET": 60}) == ("TOTAL_BUDGET", "total", 60.0, "")
    assert told({"TOTAL_BUDGET": 0}) == ("TOTAL_BUDGET", "total", None, "")  # no limit is no default either
    assert told({}) == ("TOTAL_BUDGET", "total", 200.0, "")
    assert told({**MONTH, "TOTAL_BUDGET": 60}) == (MONTHLY_BUDGET_KEY, "month", 40.0, "Europe/Belgrade")
    assert told({MONTHLY_BUDGET_KEY: "unlimited", "TOTAL_BUDGET": 60}) == ("TOTAL_BUDGET", "total", 60.0, "")
    # A launch that limits the money keeps its limit: a month nobody asked for would take its place.
    monkeypatch.setenv("TOTAL_BUDGET", "50")
    launched = spending_limit({"TOTAL_BUDGET": 50.0}, {}, fresh_install=True)
    assert (launched["settingKey"], launched["value"], launched["sendUntouched"]) == ("TOTAL_BUDGET", 50.0, False)
    assert math.isfinite(launched["default"]) and set(MONTHLY_BUDGET_FACTS).isdisjoint(launched)

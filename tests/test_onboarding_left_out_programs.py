"""Setup while a connected program gives it nothing to run: which programs the answer names, going on without them
(``skipSubscriptionPresetsFor``) or without any agent defaults, and that the list shown is the one saved and the one
whose reviewers run."""

import json

import pytest

from ouroboros.configured_subagents import SUBAGENTS_SETTING, configured_subagents_dict, normalize_configured_subagents
from ouroboros.gateway.schema import contract_typed_dict, validate_ingress
from ouroboros.settings_defaults import OPENROUTER_REVIEW_DEFAULTS
from ouroboros.subscription_install_presets import PRESET_MARKER_KEY
from tests._client_contract import BY_TOKEN, DOCUMENT, assert_bound
from tests._onboarding_shared import (
    WIZARD_PAYLOAD, _profile, _routed,
    onboarding as onboarding,  # explicit fixture re-export, not another settings writer
)

PREVIEW, COMPLETE = "/api/onboarding/subagents/preview", "/api/onboarding/complete"
LEFT_OUT = "skipSubscriptionPresetsFor"
GENERATED = "generatedSubagents"
CONNECTED = {**WIZARD_PAYLOAD, "subscriptionsConnected": True}
ROUTER_PANEL = list(OPENROUTER_REVIEW_DEFAULTS["triad"])
CODEX = ["gpt-6.1-sol"]
MANAGED = "claudexor::codex=gpt-6.1-sol"
M3 = "minimax::MiniMax-M3"
MINIMAX = {"MINIMAX_API_KEY": "fixture-key", "OUROBOROS_MODEL": M3, "OUROBOROS_MODEL_LIGHT": M3}


def _engine(**programs):
    """The engine's answer: every named program signed in, with the models it lists or the error its list gave."""
    return {"daemon": {"state": "running"}, "profiles": _routed(*programs), "harnesses": [
        {"id": name, "status": "ok", "enabled": True,
         **({"models": [], "models_error": listed} if isinstance(listed, str)
            else {"models": [{"id": model} for model in listed]})} for name, listed in programs.items()]}


def _post(onboarding, url, draft, status=200):
    response = onboarding.client.post(url, json=draft)
    assert response.status_code == status, response.text
    assert_bound(f"POST {url}", response)
    return response.json()


def _refused(onboarding, url, draft, *, can_skip=True):
    """The 503 that names what setup cannot make, in the shape the contract publishes for both posts."""
    body = _post(onboarding, url, draft, 503)
    assert "OnboardingPresetFailureResponse" in BY_TOKEN[f"POST {url}"]["responses"]["503"]["schemas"]
    assert validate_ingress(body, contract_typed_dict("OnboardingPresetFailureResponse")) == []
    assert (body["can_skip"], body["saved"]) == (can_skip, False)
    return body


def _reviewers(catalog):
    return [row["route"]["target_id"] for row in catalog["items"] if row.get("review_eligible") and row.get("enabled") is not False]


def _programs(catalog):
    return {row["route"]["target_id"].partition("=")[0] for row in catalog["items"] if row["route"]["kind"] == "agent_session"}


def _started_as_shown(onboarding, draft, shown):
    """Start with the list the preview showed: the saved list is that one, and a fresh load reviews with its reviewers."""
    import ouroboros.config as config
    from ouroboros.reviewer_slot_config import review_pool_rows

    done = _post(onboarding, COMPLETE, {**draft, SUBAGENTS_SETTING: shown})
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == shown
    pool = review_pool_rows(config.load_settings())
    assert [row.target_id for row in pool] == _reviewers(shown)
    return done, pool


@pytest.mark.parametrize("programs, named, code", [
    ({"cursor": []}, [("cursor", "empty")], "models_unavailable"),
    ({"cursor": "harness_unavailable"}, [("cursor", "unreadable")], "models_unavailable"),
    ({"cursor": ["auto"]}, [("cursor", "incompatible")], "model_not_in_discovery"),
    ({"agy": "catalog_timeout", "cursor": [], "claude": ["claude-of-another-year"]},
     [("claude", "incompatible"), ("cursor", "empty"), ("agy", "unreadable")], "models_unavailable"),
], ids=["empty", "unreadable", "incompatible", "several"])
def test_both_posts_name_each_program_that_gives_nothing_and_work_without_them(onboarding, programs, named, code):
    """Codex lists its model, the others give nothing: Preview and Start name each of them once with its own words and
    save nothing, and ``can_exclude`` keeps its word: the same draft without them is whole for Codex."""
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, **programs)
    for url in (PREVIEW, COMPLETE):
        body = _refused(onboarding, url, CONNECTED)
        assert [(row["harness"], row["reason"]) for row in body["programs"]] == named
        assert (body["code"], body["can_exclude"]) == (code, True)
        assert all(row["harness"] in row["detail"] and row["detail"] in body["detail"] for row in body["programs"])
    assert not onboarding.settings_path.exists() and onboarding.calls["supervisor"] == 0

    draft = {**CONNECTED, LEFT_OUT: [name for name, _reason in named]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _programs(shown) == {"codex"} and _reviewers(shown) == ["codex=gpt-6.1-sol"]
    assert not onboarding.settings_path.exists()
    done, _pool = _started_as_shown(onboarding, draft, shown)
    assert done["preset"]["harnesses"] == ["codex"]


@pytest.mark.parametrize("account, listed, reason", [
    ("cursor-default", [], "unreadable"), ("other", [], "empty"),
    ("cursor-default", ["grok-4.7-high", "grok-4.7-medium"], None),
])
def test_failed_account_catalog_matters_only_without_a_usable_subscription(onboarding, account, listed, reason):
    snapshot = _engine(cursor=listed)
    row, = snapshot["harnesses"]
    if listed:
        snapshot["profiles"]["profiles"].append(_profile("cursor", "second"))
        for model in row["models"]:
            model["credential_profile_id"] = "second"
    row["model_catalog"] = {"accounts": [{"credentialProfileId": account, "catalog": None,
                                         "problem": {"code": "model_catalog_unavailable"}}], "partial": True}
    onboarding.calls["snapshot_payload"] = snapshot
    if reason:
        failure, = _refused(onboarding, PREVIEW, CONNECTED)["programs"]
        assert failure["reason"] == reason
    else:
        assert _programs(_post(onboarding, PREVIEW, CONNECTED)["available_subagents"]) == {"cursor"}


@pytest.mark.parametrize("edited", [False, True], ids=["generated", "edited"])
def test_exclusion_needs_a_previewable_roster_not_just_a_surviving_agent(onboarding, edited):
    """A task-only agent has no review seat. Its session inventory cannot supply Main."""
    onboarding.calls["snapshot_payload"] = _engine(agy=["gemini-helium-high"], cursor=[])
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": ""}
    if edited:
        draft[SUBAGENTS_SETTING] = {"enabled": True, "items": [_row("helper", "agy=gemini-helium-high", review=False),
                                                               CURSOR_REVIEW]}
    offers = [_refused(onboarding, url, draft)["can_exclude"] for url in (PREVIEW, COMPLETE)]
    omitted = {**draft, LEFT_OUT: ["cursor"]}
    assert "Choose a Main model" in _post(onboarding, PREVIEW, omitted, 400)["error"]
    assert offers == [False, False]
    assert not onboarding.settings_path.exists()

    # A deliberate Main can review, even without a source catalog or a program of its plan, as long as somebody is signed in there.
    draft["OUROBOROS_MODEL"] = MANAGED
    assert _refused(onboarding, PREVIEW, draft)["code"] == "main_without_access"
    onboarding.calls["snapshot_payload"]["profiles"] = _routed("agy", "cursor", "codex")
    assert _refused(onboarding, PREVIEW, draft)["can_exclude"]
    shown = _post(onboarding, PREVIEW, {**draft, LEFT_OUT: ["cursor"]})["available_subagents"]
    assert _programs(shown) == ({"agy", "cursor"} if edited else {"agy"})
    assert _reviewers(shown) == [MANAGED]


def test_codex_session_can_preview_without_a_raw_source_but_cannot_supply_main(onboarding):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": ""}
    assert _refused(onboarding, PREVIEW, draft)["can_exclude"]
    draft[LEFT_OUT] = ["cursor"]
    shown = _post(onboarding, PREVIEW, draft)
    assert _reviewers(shown["available_subagents"]) == ["codex=gpt-6.1-sol"]
    assert not shown["model_settings"].get("OUROBOROS_MODEL")
    assert _post(onboarding, COMPLETE, draft, 400)["code"] == "model_source_unavailable"
    assert not onboarding.settings_path.exists()


@pytest.mark.parametrize("models, remainder", [(WIZARD_PAYLOAD, True), ({"OUROBOROS_MODEL": ""}, False)],
                         ids=["a-key-runs-main", "nothing-else"])
def test_setup_can_leave_its_only_program_out_exactly_when_something_else_runs_main(onboarding, models, remainder):
    onboarding.calls["snapshot_payload"] = _engine(cursor=[])
    draft = {**models, "subscriptionsConnected": True}
    for url in (PREVIEW, COMPLETE):
        body = _refused(onboarding, url, draft)
        assert [row["harness"] for row in body["programs"]] == ["cursor"] and body["can_exclude"] is remainder
    # No other program is expected then, so the client declares none and the engine is not asked.
    reads = onboarding.calls["snapshot"]
    alone = {**models, "subscriptionsConnected": False, LEFT_OUT: ["cursor"]}
    if remainder:
        shown = _post(onboarding, PREVIEW, alone)["available_subagents"]
        assert _programs(shown) == set() and _reviewers(shown) == ROUTER_PANEL
        _started_as_shown(onboarding, alone, shown)
    else:
        assert onboarding.client.post(PREVIEW, json=alone).status_code >= 400
        assert not onboarding.settings_path.exists()
    assert onboarding.calls["snapshot"] == reads


@pytest.mark.parametrize("answer, code", [
    ({"daemon": {"state": "unreachable"}}, "daemon_unavailable"),
    ({"reads": {"accounts": "failed", "catalog": "ok"}}, "daemon_unavailable"),
    ({"reads": {"accounts": "ok", "catalog": "failed"}}, "daemon_unavailable"),
    ({"reads": {"accounts": "ok", "catalog": "not_read"}}, "daemon_unavailable"),
    ({"facets": {"accounts": {"stale": True}}}, "daemon_unavailable"),
    ({"facets": {"catalog": {"error": "unknown"}}}, "daemon_unavailable"),
    ({"account_revision": -1}, "daemon_unavailable"),
    ({"profiles": _routed()}, "no_verified_account"),
], ids=["engine", "accounts-failed", "programs-failed", "programs-overtaken", "stale", "error",
        "joined-before-account-edit", "nobody-signed-in"])
def test_a_fault_of_the_engine_or_its_accounts_names_no_program(onboarding, answer, code):
    """An engine that did not answer says nothing of one program: the wizard gets no name and nothing to leave out, and
    a program already left out is not brought up again."""
    onboarding.calls["snapshot_payload"] = {**_engine(codex=CODEX, cursor=[]), **answer}
    for url in (PREVIEW, COMPLETE):
        for left_out in ([], ["cursor"]):
            body = _refused(onboarding, url, {**CONNECTED, LEFT_OUT: left_out})
            assert body["code"] == code and not {"programs", "can_exclude"} & set(body)
            assert not left_out or "cursor" not in body["detail"]
    assert not onboarding.settings_path.exists()


def test_start_checks_the_included_programs_again(onboarding):
    """Leaving Cursor out vouches nothing for Codex: its list gone by Start refuses the save and names Codex alone."""
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**CONNECTED, LEFT_OUT: ["cursor"]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    onboarding.calls["snapshot_payload"] = _engine(codex=[], cursor=[])
    late = _refused(onboarding, COMPLETE, {**draft, SUBAGENTS_SETTING: shown})
    assert [(row["harness"], row["reason"]) for row in late["programs"]] == [("codex", "empty")]
    assert not onboarding.settings_path.exists()

    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])  # Try again: the list is back
    _started_as_shown(onboarding, draft, shown)


def test_an_omitted_program_cannot_vouch_for_a_subscription_that_signed_out(onboarding):
    draft = {**CONNECTED, LEFT_OUT: ["cursor"]}
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    onboarding.calls["snapshot_payload"] = _engine(cursor=[])
    for url in (PREVIEW, COMPLETE):
        failure = _refused(onboarding, url, {**draft, SUBAGENTS_SETTING: shown})
        assert failure["code"] == "no_verified_account"
        assert "cursor" not in failure["detail"] and "programs" not in failure
    assert onboarding.calls["snapshot"] == 3 and not onboarding.settings_path.exists()


@pytest.mark.parametrize("reopened", [False, True], ids=["fresh", "language-saved"])
def test_start_checks_a_generated_helper_even_when_the_reviewer_survived(onboarding, reopened):
    if reopened:  # A settings file closes preset generation at Start, but Preview still offers a list.
        from ouroboros.config import load_settings

        onboarding.settings_path.write_text('{"OUROBOROS_UI_LANGUAGE":"en"}', encoding="utf-8")
        load_settings(migrate=True)  # complete the startup migrations before comparing the file
    before = onboarding.saved()
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, agy=["gemini-helium-high"])
    shown = _post(onboarding, PREVIEW, CONNECTED)["available_subagents"]
    assert _programs(shown) == {"codex", "agy"}
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX)
    failure = _refused(onboarding, COMPLETE, {**CONNECTED, SUBAGENTS_SETTING: shown, GENERATED: True})
    assert failure["code"] == "no_verified_account" and "agy" in failure["detail"]
    assert onboarding.calls["snapshot"] == 2 and onboarding.saved() == before
    # Older clients' lists and an owner's deliberate choice keep their own target.
    _started_as_shown(onboarding, CONNECTED, shown)


def test_a_new_preference_cannot_replace_a_still_available_generated_target(onboarding):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**CONNECTED, LEFT_OUT: ["cursor"]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    onboarding.calls["snapshot_payload"] = _engine(codex=[*CODEX, "gpt-6.2-sol"], cursor=[])
    done, _ = _started_as_shown(onboarding, {**draft, GENERATED: True}, shown)
    assert done["preset"]["receipt"]["discovery_counts"] == {"codex": 2}
    assert onboarding.calls["snapshot"] == 2


@pytest.mark.parametrize("choice, remaining", [
    ({LEFT_OUT: ["cursor"]}, {"codex"}), ({"skipSubscriptionPresets": True}, set()),
], ids=["without-cursor", "full-skip"])
def test_start_refuses_a_generated_list_from_before_the_omission(onboarding, choice, remaining):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=["grok-4.7-high", "grok-4.7-medium"])
    stale = _post(onboarding, PREVIEW, CONNECTED)["available_subagents"]
    assert _programs(stale) == {"codex", "cursor"}
    draft = {**CONNECTED, **choice}
    refusal = _post(onboarding, COMPLETE, {**draft, SUBAGENTS_SETTING: stale, GENERATED: True}, 400)
    assert refusal["saved"] is False and "Preview" in refusal["error"] and SUBAGENTS_SETTING in refusal["error"]
    assert not onboarding.settings_path.exists() and onboarding.calls["snapshot"] == 1

    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _programs(shown) == remaining
    _started_as_shown(onboarding, {**draft, GENERATED: True}, shown)
    assert onboarding.calls["snapshot"] == (3 if remaining else 1)


@pytest.mark.parametrize("choice", [
    {"skipSubscriptionPresets": True}, {LEFT_OUT: ["cursor"]}, {LEFT_OUT: ["cursor"], "subscriptionsConnected": True},
], ids=["skip", "without-last", "with-codex"])
def test_recovery_refuses_a_stale_generated_api_panel_before_saving(onboarding, choice):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    stale = _post(onboarding, PREVIEW, MINIMAX)["available_subagents"]
    assert _reviewers(stale) == [M3] * 3
    draft = {**MINIMAX, **choice}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == (["codex=gpt-6.1-sol"] if choice.get("subscriptionsConnected") else [M3])
    refusal = _post(onboarding, COMPLETE, {**draft, GENERATED: True, SUBAGENTS_SETTING: stale}, 400)
    assert not refusal["saved"] and "Preview" in refusal["error"]
    assert not onboarding.settings_path.exists() and not onboarding.calls["supervisor"]
    _started_as_shown(onboarding, {**draft, GENERATED: True}, shown)
    assert onboarding.calls["snapshot"] == (2 if choice.get("subscriptionsConnected") else 0)


def test_same_codex_session_does_not_validate_helpers_from_an_old_api_draft(onboarding):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    stale = _post(onboarding, PREVIEW, {**CONNECTED, LEFT_OUT: ["cursor"]})["available_subagents"]
    draft = {**MINIMAX, "subscriptionsConnected": True, LEFT_OUT: ["cursor"]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(stale) == _reviewers(shown) and stale != shown
    refused = _post(onboarding, COMPLETE, {**draft, GENERATED: True, SUBAGENTS_SETTING: stale}, 400)
    assert "Preview" in refused["error"] and not onboarding.settings_path.exists()
    _started_as_shown(onboarding, {**draft, GENERATED: True}, shown)
    assert onboarding.calls["snapshot"] == 4


@pytest.mark.parametrize("value", [1, "true", None])
def test_start_requires_a_boolean_for_the_generated_list_declaration(onboarding, value):
    refusal = _post(onboarding, COMPLETE, {**CONNECTED, GENERATED: value}, 400)
    assert refusal["saved"] is False and GENERATED in refusal["error"]
    assert onboarding.calls["snapshot"] == 0 and not onboarding.settings_path.exists()


@pytest.mark.parametrize("value", [None, "cursor", {"cursor": True}, ["cursor", "cursor"], ["opencode"], [1]])
def test_a_left_out_list_setup_cannot_read_is_refused_before_any_engine_read(onboarding, value):
    for url in (PREVIEW, COMPLETE):
        body = _post(onboarding, url, {**CONNECTED, LEFT_OUT: value}, 400)
        assert body["saved"] is False and LEFT_OUT in body["error"]
    assert onboarding.calls["snapshot"] == 0 and not onboarding.settings_path.exists()


def test_a_left_out_program_comes_back_in_no_proposed_model(onboarding):
    """Its accounts still serve models: a source is told by the program whose sign-in it uses, whatever its own id, and
    one the engine names no program for is offered no more than the program's own."""
    def row(source, model, **facts):
        return {"value": f"claudexor::{source}={model}", "id": model, "source_id": source, "is_default": True, **facts}

    onboarding.calls["snapshot_payload"] = {
        **_engine(codex=CODEX, cursor=[]),
        "model_sources": [{"id": "cursor-desk", "credentialHarness": "cursor"}, {"id": "codex", "credentialHarness": "codex"}],
        "model_catalog": [row("unnamed-desk", "composer", input_modalities=["text", "image"]),
                          row("cursor-desk", "composer", input_modalities=["text", "image"]),
                          row("codex", "gpt-6.1-sol", input_modalities=["text"])]}
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": ""}
    for url in (PREVIEW, COMPLETE):
        assert _refused(onboarding, url, draft)["can_exclude"]
    draft[LEFT_OUT] = ["cursor"]
    models = _post(onboarding, PREVIEW, draft)["model_settings"]
    assert models["OUROBOROS_MODEL"] == MANAGED and "desk" not in json.dumps(models)
    _post(onboarding, COMPLETE, draft)
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL"] == MANAGED
    assert not [key for key in models if "desk" in str(saved.get(key))]


@pytest.mark.parametrize("facet", ["accounts", "catalog"])
def test_a_status_read_that_another_overtook_is_asked_once_more(monkeypatch, facet):
    """A sign-in settling, or a newer read landing, voids the running one: setup asks again instead of calling the
    accounts gone. A stopped engine is not asked twice."""
    from ouroboros.gateway import claudexor_accounts, models
    from ouroboros.gateway.onboarding import _read_harness_snapshot

    answered = {"accounts": "ok", "catalog": "ok"}
    replies, asked = [{**answered, facet: "not_read"}, answered], []

    def status(include_models, state="running", **kwargs):
        asked.append(include_models)
        return {"daemon": {"state": state}, "reads": replies[min(len(asked), len(replies)) - 1]}

    monkeypatch.setattr(models, "_subscription_model_catalog", lambda: {"items": ["row"], "model_sources": ["source"]})
    monkeypatch.setattr(claudexor_accounts, "_status_payload", status)
    snapshot = _read_harness_snapshot()
    assert snapshot["reads"] == answered and asked == [True, True]
    assert (snapshot["model_catalog"], snapshot["model_sources"]) == (["row"], ["source"])

    asked.clear()
    monkeypatch.setattr(claudexor_accounts, "_status_payload", lambda include, **kwargs: status(include, "stopped"))
    assert _read_harness_snapshot()["daemon"]["state"] == "stopped" and asked == [True]


@pytest.mark.parametrize("draft, reviewers", [
    ({"OPENROUTER_API_KEY": "fixture-key", "OUROBOROS_MODEL": "google/gemini-4-hydrogen"}, ROUTER_PANEL),
    ({"MINIMAX_API_KEY": "fixture-key", "OUROBOROS_MODEL": "minimax::MiniMax-M3"}, ["minimax::MiniMax-M3"]),
    ({"ANTHROPIC_API_KEY": "fixture-key", "OUROBOROS_MODEL": "anthropic::claude-opus-5-5"}, ["anthropic::claude-opus-5-5"]),
    ({"OPENROUTER_API_KEY": "fixture-key", "OUROBOROS_MODEL": MANAGED,
      "OUROBOROS_MODEL_ACCOUNTS": {"main": "work"}}, [MANAGED]),
    ({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf", "LOCAL_ROUTING_MODE": "all", "OUROBOROS_MODEL": "qwen-local"},
     ["qwen-local (local)"]),
], ids=["openrouter-main", "minimax-main", "direct-main", "managed-main-beside-a-key", "local-main"])
def test_skip_shows_saves_and_runs_the_reviewers_the_chosen_main_has_access_for(onboarding, draft, reviewers):
    """An untouched list goes back to the factory's: three different reviewers on an OpenRouter Main, one on any other
    Main, in its whole binding, and none on a key that Main does not use."""
    onboarding.calls["snapshot_payload"] = RuntimeError("the program lists are not read")
    draft = {"TOTAL_BUDGET": 25.0, "subscriptionsConnected": True, "skipSubscriptionPresets": True, **draft}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == reviewers and _programs(shown) == set()
    _done, pool = _started_as_shown(onboarding, draft, shown)
    assert [row.profile_id for row in pool] == ["work" if "OUROBOROS_MODEL_ACCOUNTS" in draft else ""] * len(reviewers)
    # Only a Main on a plan asks the engine, whether somebody is still signed in to it; one that does not answer says nothing.
    assert onboarding.calls["snapshot"] == (2 if draft["OUROBOROS_MODEL"] == MANAGED else 0)


def test_selective_recovery_after_language_save_requires_the_displayed_roster(onboarding):
    from ouroboros.gateway.owner_settings import _owner_update_settings

    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**MINIMAX, "subscriptionsConnected": True, LEFT_OUT: ["cursor"]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == ["codex=gpt-6.1-sol"]
    language = "OUROBOROS_UI_LANGUAGE"
    _owner_update_settings(lambda live: {**live, language: "ru"}, authored_keys=(language,))
    before = onboarding.saved()
    refusal = _post(onboarding, COMPLETE, draft, 400)
    assert not refusal["saved"] and SUBAGENTS_SETTING in refusal["error"]
    assert onboarding.saved() == before and onboarding.calls["snapshot"] == 1
    _started_as_shown(onboarding, {**draft, GENERATED: True}, shown)
    assert onboarding.calls["snapshot"] == 2 and onboarding.saved()[language] == "ru"
    assert not onboarding.saved().get(PRESET_MARKER_KEY)


@pytest.mark.parametrize("save_language", [False, True], ids=["fresh", "language-saved-after-preview"])
def test_skip_without_a_posted_roster_keeps_one_minimax_reviewer_after_reload(onboarding, save_language):
    from ouroboros.config import load_settings
    from ouroboros.configured_subagents import resolve_configured_subagents
    from ouroboros.gateway.owner_settings import _owner_update_settings
    from ouroboros.reviewer_slot_config import review_pool_slots

    draft = {**MINIMAX, "subscriptionsConnected": True, "skipSubscriptionPresets": True}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == [M3] and not onboarding.settings_path.exists()
    if save_language:
        language = "OUROBOROS_UI_LANGUAGE"
        _owner_update_settings(lambda live: {**live, language: "ru"}, authored_keys=(language,))
        assert onboarding.saved()[language] == "ru" and SUBAGENTS_SETTING not in onboarding.saved()
    done = _post(onboarding, COMPLETE, draft)
    assert done["preset"]["reason"] == "skipped_by_owner"
    assert onboarding.calls["snapshot"] == 0 and not onboarding.saved().get(PRESET_MARKER_KEY)
    loaded = load_settings()
    if save_language:
        assert loaded[language] == "ru"
    assert [slot.model for slot in review_pool_slots(loaded)] == [M3]
    assert configured_subagents_dict(resolve_configured_subagents(loaded).config) == shown
    assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == shown


def test_skip_cannot_treat_a_network_main_whose_name_ends_in_local_as_a_local_reviewer(onboarding):
    draft = {"skipSubscriptionPresets": True, "OUROBOROS_MODEL": MANAGED + " (local)"}
    for url in (PREVIEW, COMPLETE):
        refusal = _post(onboarding, url, draft, 400)
        assert "agent row cannot use this Main route" in refusal["error"] and refusal["saved"] is False
    assert not onboarding.settings_path.exists()


def test_skip_without_a_posted_roster_requires_access_to_main_even_with_a_key_for_light(onboarding):
    draft = {**CONNECTED, "skipSubscriptionPresets": True, "OUROBOROS_MODEL": "anthropic::unreachable",
             "OUROBOROS_MODEL_LIGHT": "openai/gpt-5.6-sol"}
    for url in (PREVIEW, COMPLETE):
        refusal = _refused(onboarding, url, draft, can_skip=False)
        assert refusal["code"] == "main_without_access" and "Main" in refusal["error"]
    assert not onboarding.settings_path.exists() and onboarding.calls["snapshot"] == 0


def test_skip_uses_only_the_named_openrouter_connection_main_selected(onboarding):
    draft = {**CONNECTED, "skipSubscriptionPresets": True, "OUROBOROS_MODEL": "openrouter@work::google/gemini-4-hydrogen",
             "OUROBOROS_CONNECTIONS": [{"kind": "openrouter", "name": "work", "api_key": "second-key"}]}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == [f"openrouter@work::{model}" for model in ROUTER_PANEL]
    _started_as_shown(onboarding, draft, shown)


def _row(ident, target, *, review=True, **facts):
    kind = "agent_session" if target.partition("=")[0] in {"codex", "cursor", "agy"} else "api_model"
    return {"subagent_id": ident, "recommended_use": f"What {ident} is for.", "route": {"kind": kind, "target_id": target},
            **({"review_eligible": True} if review else {}), **facts}


CODEX_REVIEW, CURSOR_REVIEW = _row("codex-review", "codex=gpt-6.1-sol", effort="medium"), _row("cursor-review", "cursor=grok-4.7-high")
KEY_REVIEW, LOCAL_REVIEW = _row("key-review", "deepseek/deepseek-v4-pro", effort="low"), _row("local-review", "qwen-local (local)")
OFF_REVIEW = _row("off-review", "cursor=grok-4.6-high", enabled=False)
HELPER = _row("helper", "openai/gpt-5.6-sol", review=False)


@pytest.mark.parametrize("left_out", [None, ["cursor"]], ids=["skip", "without-cursor"])
@pytest.mark.parametrize("rows, skipped, without_cursor", [
    ([HELPER, CODEX_REVIEW, CURSOR_REVIEW, KEY_REVIEW, LOCAL_REVIEW], ["key-review", "local-review"],
     ["codex-review", "key-review", "local-review"]),
    ([CODEX_REVIEW, CURSOR_REVIEW], "factory", ["codex-review"]),
    ([CURSOR_REVIEW, HELPER], "factory", "factory"),
    ([OFF_REVIEW, CURSOR_REVIEW, {**KEY_REVIEW, "enabled": False}], "factory", "factory"),
], ids=["keyed-and-local-stay", "codex-stays", "only-cursor", "the-rest-is-off"])
def test_an_edited_list_keeps_its_agents_and_loses_only_the_reviews_of_what_is_left_out(
        onboarding, left_out, rows, skipped, without_cursor):
    """The owner's rows all stay. Those of the programs setup goes without stop reviewing, and only a list this leaves
    without a reviewer gains the factory's: visible in the preview, saved as shown."""
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**CONNECTED, "LOCAL_MODEL_SOURCE": "/models/fixture.gguf", "LOCAL_ROUTING_MODE": "fallback",
             **({"skipSubscriptionPresets": True} if left_out is None else {LEFT_OUT: left_out})}
    shown = _post(onboarding, PREVIEW, {**draft, SUBAGENTS_SETTING: {"enabled": True, "items": rows}})["available_subagents"]
    expected = skipped if left_out is None else without_cursor
    gained = shown["items"][len(rows):]
    assert [row["route"]["target_id"] for row in gained] == (ROUTER_PANEL if expected == "factory" else [])
    kept = configured_subagents_dict(normalize_configured_subagents({"enabled": True, "items": [
        {key: value for key, value in row.items() if key != "review_eligible"}
        if row.get("enabled", True) and row["route"]["target_id"].partition("=")[0] in (left_out or ("codex", "cursor")) else row for row in rows]})[0])
    assert shown["items"][:len(rows)] == kept["items"]
    if expected != "factory":
        assert [row["subagent_id"] for row in shown["items"] if row.get("review_eligible") and row.get("enabled", True)] == expected
    _started_as_shown(onboarding, draft, shown)


def test_skip_a_keyless_reviewer_cannot_hide_the_need_for_a_replacement(onboarding):
    missing = _row("gone", "anthropic@away::claude")
    draft = {**CONNECTED, "skipSubscriptionPresets": True, "OUROBOROS_MODEL": MANAGED,
             SUBAGENTS_SETTING: {"enabled": True, "items": [CURSOR_REVIEW, missing]}}
    shown = _post(onboarding, PREVIEW, draft)["available_subagents"]
    assert _reviewers(shown) == [MANAGED]
    assert shown["items"][1]["route"] == missing["route"] and not shown["items"][1].get("review_eligible")
    _started_as_shown(onboarding, draft, shown)


@pytest.mark.parametrize("count", [49, 50])
def test_recovery_needs_room_for_the_whole_panel(onboarding, count):
    helpers = [_row(f"helper-{i}", f"example/model-{i}", review=False) for i in range(count - 1)]
    catalog = {"enabled": True, "items": [CURSOR_REVIEW, *helpers]}
    draft = {**CONNECTED, SUBAGENTS_SETTING: catalog}
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    assert _refused(onboarding, PREVIEW, draft)["can_exclude"] is False
    for choice in ({LEFT_OUT: ["cursor"]}, {"skipSubscriptionPresets": True}):
        refused = _post(onboarding, PREVIEW, {**draft, **choice}, 400)
        assert refused["saved"] is False and "50" in refused["error"] and "Reviewer" in refused["error"]
    assert not onboarding.settings_path.exists()


def test_a_missing_subscription_source_read_blocks_only_a_main_that_needs_it(onboarding):
    onboarding.calls["snapshot_payload"] = {**_engine(codex=CODEX), "model_errors": [{"error": "unavailable"}]}
    for url in (PREVIEW, COMPLETE):
        failed = _refused(onboarding, url, {"subscriptionsConnected": True, "OUROBOROS_MODEL": ""})
        assert failed["code"] == "daemon_unavailable" and "programs" not in failed
    shown = _post(onboarding, PREVIEW, CONNECTED)["available_subagents"]
    assert _reviewers(shown) == ["codex=gpt-6.1-sol"]
    _started_as_shown(onboarding, CONNECTED, shown)


def test_individually_edited_copies_need_an_owner_choice_before_becoming_identical_helpers(onboarding):
    draft = {**CONNECTED, "skipSubscriptionPresets": True}
    twin = {**CODEX_REVIEW, "subagent_id": "codex-again", "recommended_use": "Second seat"}
    twice = {"enabled": True, "items": [CODEX_REVIEW, twin, HELPER]}
    refused = _post(onboarding, PREVIEW, {**draft, SUBAGENTS_SETTING: twice}, 400)
    assert "same engine" in refused["error"] and refused["saved"] is False
    assert not onboarding.settings_path.exists()


@pytest.mark.parametrize("left_out", [None, ["cursor"]], ids=["skip", "without-cursor"])
@pytest.mark.parametrize("catalog", [
    {"enabled": True, "items": []}, {"enabled": False, "items": []}, {"enabled": True, "items": [HELPER]},
    {"enabled": True, "items": [OFF_REVIEW, HELPER]},
], ids=["emptied", "off", "unmarked", "switched-off"])
def test_a_list_the_owner_left_without_reviewers_stays_so_whatever_is_left_out(onboarding, left_out, catalog):
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**CONNECTED, "allow_empty_review_pool": True,
             **({"skipSubscriptionPresets": True} if left_out is None else {LEFT_OUT: left_out})}
    shown = _post(onboarding, PREVIEW, {**draft, SUBAGENTS_SETTING: catalog})["available_subagents"]
    assert shown == configured_subagents_dict(normalize_configured_subagents(catalog)[0])
    _done, pool = _started_as_shown(onboarding, draft, shown)
    assert pool == []  # Main reviews alone, as the wizard said


@pytest.mark.parametrize("left_out", [None, ["cursor"]], ids=["skip", "without-cursor"])
@pytest.mark.parametrize("where", ["saved", "operator"])
def test_the_installs_own_list_keeps_its_reviewers_whatever_is_left_out(onboarding, monkeypatch, left_out, where):
    """Setup opened again: the saved list, or an operator's, is shown and saved as it is."""
    catalog = {"enabled": True, "items": [CODEX_REVIEW, CURSOR_REVIEW]}
    if where == "saved":
        onboarding.settings_path.write_text(json.dumps({**WIZARD_PAYLOAD, SUBAGENTS_SETTING: json.dumps(catalog)}), encoding="utf-8")
    else:
        monkeypatch.setenv(SUBAGENTS_SETTING, json.dumps(catalog))
    onboarding.calls["snapshot_payload"] = _engine(codex=CODEX, cursor=[])
    draft = {**CONNECTED, **({"skipSubscriptionPresets": True} if left_out is None else {LEFT_OUT: left_out})}
    canonical = configured_subagents_dict(normalize_configured_subagents(catalog)[0])
    first = _post(onboarding, PREVIEW, draft)["available_subagents"]
    again = _post(onboarding, PREVIEW, {**draft, SUBAGENTS_SETTING: first})["available_subagents"]
    assert first == again == canonical
    if where == "operator" and left_out:
        _post(onboarding, COMPLETE, draft)  # a client omitted the roster too
        assert json.loads(onboarding.saved()[SUBAGENTS_SETTING]) == canonical
    else:
        _started_as_shown(onboarding, draft, first)


@pytest.mark.parametrize("where", ["saved", "operator"])
@pytest.mark.parametrize("rows", [[], [OFF_REVIEW]], ids=["empty", "disabled"])
def test_skip_without_a_posted_roster_leaves_an_existing_list_at_its_source(onboarding, monkeypatch, where, rows):
    from ouroboros.config import load_settings

    catalog = json.dumps({"enabled": False, "items": rows})
    if where == "saved":
        onboarding.settings_path.write_text(json.dumps({SUBAGENTS_SETTING: catalog}), encoding="utf-8")
    else:
        monkeypatch.setenv(SUBAGENTS_SETTING, catalog)
    _post(onboarding, COMPLETE, {**CONNECTED, "skipSubscriptionPresets": True})
    saved = onboarding.saved()
    assert (SUBAGENTS_SETTING in saved) == (where == "saved")
    assert json.loads(load_settings()[SUBAGENTS_SETTING]) == json.loads(catalog)
    assert not saved.get(PRESET_MARKER_KEY) and onboarding.calls["snapshot"] == 0


def test_the_published_contract_carries_the_left_out_field_and_the_named_failures():
    for url in (PREVIEW, COMPLETE):
        entry = BY_TOKEN[f"POST {url}"]
        assert entry["request"]["schemas"] == ["OnboardingCompleteRequest"]
        assert {"SettingsWriteRefusal", "OnboardingPresetFailureResponse"} <= set(entry["responses"]["503"]["schemas"])
    schemas = DOCUMENT["schemas"]
    assert schemas["OnboardingCompleteRequest"]["properties"][LEFT_OUT] == {"type": "array", "items": {"type": "string"}}
    assert schemas["OnboardingCompleteRequest"]["properties"][GENERATED] == {"type": "boolean"}
    assert GENERATED not in schemas["OnboardingCompleteRequest"].get("required", [])
    refusal = schemas["OnboardingPresetFailureResponse"]
    assert not {"programs", "can_exclude"} & set(refusal["required"])
    program = refusal["properties"]["programs"]["items"]
    assert program["properties"]["reason"]["enum"] == ["empty", "unreadable", "incompatible"]
    assert program["required"] == ["detail", "harness", "reason"]
    assert refusal["properties"]["can_exclude"] == {"type": "boolean"}

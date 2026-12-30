"""Model-source onboarding uses the same atomic transaction fixtures as API setup."""

import json

import pytest

from ouroboros.settings_setup_contract import ONBOARDING_COMPLETED_KEY
from tests._onboarding_shared import (
    LIVE_SNAPSHOT, WIZARD_PAYLOAD, _pool, _profile,
    onboarding as onboarding,  # explicit fixture re-export, not another settings writer
)

FACTORY_ROWS = [
    {"subagent_id": f"review-{n}", "recommended_use": "Factory reviewer.", "effort": effort,
     "route": {"kind": "api_model", "target_id": model}, "review_eligible": True, "minted_from": "factory_default"}
    for n, model, effort in ((1, "google/gemini-3.8-flash", "high"), (2, "openai/gpt-5.6-luna", "medium"),
                             (3, "deepseek/deepseek-v4-pro", "low"))
]
OWNER_DRAFT = {"enabled": True, "items": [{
    "subagent_id": "helper", "recommended_use": "Owner helper.",
    "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-sol"},
}]}


@pytest.fixture
def pool_seams(monkeypatch):
    """The factory reviewer rows as a controlled double (fixed rows that are NOT the
    provider sequence, so the gateway is seen to carry the factory's output rather than
    its own), and package A's real empty-pool judge behind a call log."""
    from ouroboros import reviewer_slot_config, subscription_install_presets

    seen = {"factory": [], "judged": []}
    real_judge = reviewer_slot_config.review_pool_save_error

    def factory(doc):
        seen["factory"].append(dict(doc))
        return [json.loads(json.dumps(row)) for row in FACTORY_ROWS]

    def judge(raw, *, allow_empty):
        seen["judged"].append(raw)
        return real_judge(raw, allow_empty=allow_empty)

    monkeypatch.setattr(subscription_install_presets, "factory_review_rows", factory)
    monkeypatch.setattr(reviewer_slot_config, "review_pool_save_error", judge)
    return seen


def _ids(catalog):
    return [row["subagent_id"] for row in catalog["items"]]


def test_an_owner_draft_the_pool_rule_refuses_writes_nothing_until_confirmed(onboarding, pool_seams):
    """When package A's rule refuses the pool of the visible draft, the WHOLE onboarding
    write is refused; ``allow_empty_review_pool`` is the owner's confirmation and rides
    on the request only, never into the document."""
    from ouroboros.reviewer_slot_config import review_pool_save_error

    verdict = review_pool_save_error(json.dumps(OWNER_DRAFT), allow_empty=False)
    assert verdict, "an unmarked draft is the rule's refusal case"
    refused = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "OUROBOROS_SUBAGENTS": OWNER_DRAFT})
    assert refused.status_code == 400, refused.text
    assert refused.json()["code"] == "empty_review_pool" and refused.json()["saved"] is False
    assert refused.json()["error"] == verdict
    assert not onboarding.settings_path.exists()
    assert _ids(json.loads(pool_seams["judged"][-1])) == ["helper"]

    judged = len(pool_seams["judged"])
    confirmed = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "OUROBOROS_SUBAGENTS": OWNER_DRAFT, "allow_empty_review_pool": True})
    assert confirmed.status_code == 200, confirmed.text
    saved = onboarding.saved()
    assert _ids(json.loads(saved["OUROBOROS_SUBAGENTS"])) == ["helper"]
    assert not {key for key in saved if key.lower() == "allow_empty_review_pool"}
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    assert len(pool_seams["judged"]) == judged, "a confirmed write is not judged"


def test_a_generated_preview_proposes_the_factory_reviewers_and_an_owner_draft_is_never_topped_up(
        onboarding, pool_seams):
    response = onboarding.client.post("/api/onboarding/subagents/preview", json=WIZARD_PAYLOAD)
    assert response.status_code == 200, response.text
    proposed = response.json()
    assert "reviewer_slots" not in proposed
    assert [(row["subagent_id"], row["route"]["target_id"]) for row in proposed["available_subagents"]["items"][-3:]] == [
        (row["subagent_id"], row["route"]["target_id"]) for row in FACTORY_ROWS]
    (doc,) = pool_seams["factory"]
    assert doc["OPENROUTER_API_KEY"] and "OUROBOROS_SUBAGENTS" in doc, "the factory reads THIS document"
    assert not onboarding.settings_path.exists()

    owner = onboarding.client.post("/api/onboarding/subagents/preview",
                                   json={**WIZARD_PAYLOAD, "OUROBOROS_SUBAGENTS": OWNER_DRAFT})
    assert owner.status_code == 200, owner.text
    assert _ids(owner.json()["available_subagents"]) == ["helper"]
    assert len(pool_seams["factory"]) == 1


def test_a_generated_completion_saves_the_factory_reviewers_the_preview_proposed(onboarding, pool_seams):
    """A fresh install finishing without posting a catalog (an API or desktop caller) saves the
    reviewers the preview proposed, so it never lands with an empty pool; the receipt describes
    the saved bytes, so the catalog still reads as the onboarding default."""
    from ouroboros.configured_subagents import SUBAGENTS_RECEIPT_KEY, resolve_configured_subagents

    response = onboarding.client.post("/api/onboarding/complete", json=WIZARD_PAYLOAD)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    catalog = json.loads(saved["OUROBOROS_SUBAGENTS"])
    assert _ids(catalog)[-3:] == [row["subagent_id"] for row in FACTORY_ROWS]
    assert pool_seams["judged"] == [saved["OUROBOROS_SUBAGENTS"]], "the pool rule judged the saved bytes"
    receipt = json.loads(saved[SUBAGENTS_RECEIPT_KEY])
    assert receipt["available_subagents"] == catalog
    assert receipt["review_pool"] == [row["subagent_id"] for row in catalog["items"] if row.get("review_eligible") is True]
    assert resolve_configured_subagents(saved).source == "onboarding_default"


def test_finishing_with_the_previewed_catalog_saves_exactly_its_reviewers(onboarding):
    """The wizard posts back the catalog the preview showed, marks included. The completion must
    save those reviewers once: re-marking an already-marked draft would mint a twin of every
    subscription reviewer, so each model would silently review every change twice."""
    preview = onboarding.client.post(
        "/api/onboarding/subagents/preview", json={**WIZARD_PAYLOAD, "subscriptionsConnected": True})
    assert preview.status_code == 200, preview.text
    shown = preview.json()["available_subagents"]
    assert any(row.get("review_eligible") is True for row in shown["items"])
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "subscriptionsConnected": True, "OUROBOROS_SUBAGENTS": shown})
    assert response.status_code == 200, response.text
    assert json.loads(onboarding.saved()["OUROBOROS_SUBAGENTS"]) == shown


def test_a_confirmed_empty_pool_gains_no_subscription_reviewers(onboarding):
    """'Save without reviewers' is the owner's answer: neither the preview nor the completion
    appends the connected subscriptions' reviewers to the confirmed draft."""
    body = {**WIZARD_PAYLOAD, "subscriptionsConnected": True, "OUROBOROS_SUBAGENTS": OWNER_DRAFT,
            "allow_empty_review_pool": True}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=body)
    assert preview.status_code == 200, preview.text
    assert _ids(preview.json()["available_subagents"]) == ["helper"]
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    assert _ids(json.loads(onboarding.saved()["OUROBOROS_SUBAGENTS"])) == ["helper"]


def test_factory_reviewers_top_up_only_a_catalog_nobody_marked(pool_seams):
    from ouroboros.configured_subagents import MAX_CONFIGURED_SUBAGENTS
    from ouroboros.gateway.onboarding import with_factory_review_rows

    topped = with_factory_review_rows(OWNER_DRAFT, {"OUROBOROS_MODEL": "openai/gpt-5.6-sol"})
    assert _ids(topped) == ["helper", "review-1", "review-2", "review-3"]
    assert json.loads(pool_seams["factory"][-1]["OUROBOROS_SUBAGENTS"]) == OWNER_DRAFT
    marked = {**OWNER_DRAFT, "items": [{**OWNER_DRAFT["items"][0], "review_eligible": True}]}
    assert with_factory_review_rows(marked, {}) == marked and len(pool_seams["factory"]) == 1
    full = {**OWNER_DRAFT, "items": [{**OWNER_DRAFT["items"][0], "subagent_id": f"row-{n}"}
                                     for n in range(MAX_CONFIGURED_SUBAGENTS - 1)]}
    assert len(with_factory_review_rows(full, {})["items"]) == MAX_CONFIGURED_SUBAGENTS


def test_recovery_keeps_the_original_session_as_a_helper_and_the_api_rows_choices():
    from ouroboros.gateway.onboarding import recovery_reviewers

    main = "claudexor::codex=main"
    settings = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "account"}),
                "OUROBOROS_MODEL_PROCESSING_PREFERENCES": json.dumps({"main": "standard"})}
    helper = {"subagent_id": "helper", "recommended_use": "Helps.", "route": {"kind": "agent_session", "target_id": "codex"}}
    moved = recovery_reviewers({"enabled": False, "items": [
        {"subagent_id": "own-session", "recommended_use": "Reads.", "review_eligible": True, "access": "full",
         "route": {"kind": "agent_session", "target_id": "cursor=gpt-5.6-sol-xhigh"}},
        helper,
        {"subagent_id": "own-api", "recommended_use": "Checks.", "review_eligible": True, "enabled": False,
         "effort": "low", "minted_from": "review_lane", "delivery": "packet",
         "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}},
    ]}, settings)

    on_main = {"kind": "api_model", "target_id": main, "credential_profile_id": "account"}
    assert moved["enabled"] is False and moved["items"][1] == helper
    assert moved["items"][3]["route"] == on_main and moved["items"][3]["processing_preference"] == "standard"
    assert moved["items"][0] == {"subagent_id": "own-session", "recommended_use": "Reads.", "access": "full",
                                 "route": {"kind": "agent_session", "target_id": "cursor=gpt-5.6-sol-xhigh"}}
    assert moved["items"][2] == {"subagent_id": "own-api", "recommended_use": "Checks.", "enabled": False,
                                 "review_eligible": True, "minted_from": "review_lane", "delivery": "packet",
                                 "route": {"kind": "api_model", "target_id": "openai/gpt-5.6-luna"}, "effort": "low"}


@pytest.mark.parametrize("settings, message", [
    ({"OUROBOROS_MODEL": ""}, "Choose a Main model"),
    ({"OUROBOROS_MODEL": "openai/gpt-5.6-sol", "OPENROUTER_API_KEY": "fixture-no-network",
      "OUROBOROS_MODEL_ACCOUNTS": json.dumps({"main": "pin"})}, "managed model source"),
    ({"OUROBOROS_MODEL": "claudexor::codex=gpt-main (local)"}, "agent row cannot use this Main route"),
    ({"OUROBOROS_MODEL": "claudexor@lab::codex=model", "OUROBOROS_ENGINE_CONNECTIONS": [
        {"name": "lab", "ssh_host": "lab.invalid"}]}, "agent row cannot use this Main route"),
])
def test_main_review_recovery_refuses_a_main_it_cannot_honour(settings, message):
    from ouroboros.gateway.onboarding import with_factory_review_rows

    with pytest.raises(ValueError, match=message):
        with_factory_review_rows({"enabled": True, "items": []}, settings, recovery=True)


@pytest.mark.parametrize("safety_pin", [None, "", "claudexor::codex=owner-checker"],
                         ids=["untouched-safety", "blank-safety", "pinned-safety"])
def test_codex_only_preview_and_finish_share_models_agents_and_atomic_settings(onboarding, pool_seams, safety_pin):
    """One managed account supplies real model defaults and agent review, without API keys."""
    model = "claudexor::codex=provider-default"
    onboarding.calls["snapshot_payload"] = {
        **LIVE_SNAPSHOT,
        "harnesses": [LIVE_SNAPSHOT["harnesses"][1]],
        "profiles": {"profiles": [_profile("codex", "shared")], "harnessAccounts": [],
                     "accountPools": [_pool("codex", {"kind": "profile", "profileId": "shared"})]},
        "model_catalog": [{"value": model, "is_default": True, "input_modalities": ["text", "image"],
                           "credential_profile_id": "shared", "max_context_window": 872000}],
    }
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": "", "TOTAL_BUDGET": 25.0}
    if safety_pin is not None:
        draft["OUROBOROS_MODEL_SAFETY"] = safety_pin
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    proposed = preview.json()
    assert proposed["model_settings"]["OUROBOROS_MODEL"] == model
    catalog = proposed["available_subagents"]
    assert any(row.get("review_eligible") is True for row in catalog["items"]), "the preview proposes reviewers"
    assert not onboarding.settings_path.exists()
    completed = onboarding.client.post("/api/onboarding/complete", json={
        **draft, **proposed["model_settings"], "OUROBOROS_SUBAGENTS": catalog,
        **({"OUROBOROS_MODEL_SAFETY": safety_pin} if safety_pin is not None else {}),
        "OUROBOROS_MODEL_ACCOUNTS": {"main": "shared", "light": ""},
        "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"main": 1000000},
    })
    assert completed.status_code == 200, completed.text
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL"] == saved["OUROBOROS_MODEL_LIGHT"] == model
    assert not saved.get("OPENAI_API_KEY") and not saved.get("OPENROUTER_API_KEY")
    assert json.loads(saved["OUROBOROS_MODEL_ACCOUNTS"])["main"] == "shared"
    assert json.loads(saved["OUROBOROS_MODEL_CONTEXT_WINDOWS"])["main"] == 1000000
    assert saved[ONBOARDING_COMPLETED_KEY]
    assert onboarding.calls["supervisor"] == 1
    assert json.loads(saved["OUROBOROS_SUBAGENTS"])["items"] == catalog["items"]
    assert not saved.get("OUROBOROS_REVIEWER_SLOTS")
    assert saved.get("OUROBOROS_MODEL_SAFETY", "") == (safety_pin or "")
    assert saved["OUROBOROS_SAFETY_MODE"] == "light"
    assert saved["OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"] == "full"

    # A later owner change to Light must reach an untouched/blank Safety slot,
    # including its account, window and processing. A pinned checker ends inheritance.
    from ouroboros import config
    from ouroboros.gateway.owner_settings import _owner_update_settings, fields_on_saved_document
    from ouroboros.model_slots import get_safety_model, model_role_option
    from ouroboros.settings_integrity import TaskSettingsSnapshot, task_settings_scope

    options = {"OUROBOROS_MODEL_ACCOUNTS": {"light": "shared"},
               "OUROBOROS_MODEL_CONTEXT_WINDOWS": {"light": 64000},
               "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"light": "economy"}}
    _owner_update_settings(fields_on_saved_document({
        "OUROBOROS_MODEL_LIGHT": "claudexor::codex=next-light", **options}), allow_safety_lowering=True)
    loaded = config.load_settings()
    projected = {}
    config.apply_settings_to_env(loaded, environ=projected)
    with task_settings_scope(TaskSettingsSnapshot(settings=loaded, environ=projected)):
        assert get_safety_model() == (safety_pin or "claudexor::codex=next-light")
        assert tuple(model_role_option(key, "safety") for key in options) == (
            ("", 0, "") if safety_pin else ("shared", 64000, "economy"))


@pytest.mark.parametrize("modalities, vision", [
    (["text", "image"], "claudexor::codex=default"), (["text"], ""), (["text", 42], ""), (["image", ""], "")])
def test_codex_only_finish_computes_omitted_quick_path_models(onboarding, modalities, vision):
    onboarding.calls["snapshot_payload"] = {
        **LIVE_SNAPSHOT,
        "model_catalog": [{"value": "claudexor::codex=default", "is_default": True,
                           "input_modalities": modalities}],
    }
    response = onboarding.client.post("/api/onboarding/complete", json={"subscriptionsConnected": True})
    assert response.status_code == 200, response.text
    assert onboarding.saved()["OUROBOROS_MODEL"] == "claudexor::codex=default"
    # Vision is saved only from a stated image row; otherwise it stays blank (Auto).
    assert onboarding.saved()["OUROBOROS_MODEL_VISION"] == vision
    assert onboarding.saved().get("OUROBOROS_MODEL_SAFETY", "") == ""


def test_finish_preserves_visible_empty_inheritance_and_shipped_value(onboarding):
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    onboarding.calls["snapshot_payload"] = {
        **LIVE_SNAPSHOT,
        "model_catalog": [{"value": "claudexor::codex=default", "is_default": True}],
    }
    light = SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"]
    response = onboarding.client.post("/api/onboarding/complete", json={
        "subscriptionsConnected": True, "OUROBOROS_MODEL": "",
        "OUROBOROS_MODEL_LIGHT": light, "OUROBOROS_MODEL_VISION": "",
        "OUROBOROS_MODEL_FALLBACKS": "",
    })
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL_LIGHT"] == light
    assert saved["OUROBOROS_MODEL_VISION"] == ""
    assert saved["OUROBOROS_MODEL_FALLBACKS"] == ""


@pytest.mark.parametrize("case", ["shipped-main", "blank-main", "local-main"])
def test_a_preview_fills_only_the_models_the_draft_names_and_compiles_the_rest_as_kept(onboarding, case):
    """The wizard names the slots still its own (``propose_models``): a Main the owner keeps without access, the shipped
    one with no key or one they cleared, is compiled as kept beside the Light it leaves to its proposal, and ``[]`` takes
    the draft exactly as sent. A client that names nothing is offered Main too, as before. With every model on the local
    runtime the kept Main is complete: Start saves it with the roster the preview showed; without access Start refuses."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    main_key, light_key, shipped = "OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", SETTINGS_DEFAULTS["OUROBOROS_MODEL"]
    sol, luna = (row["value"] for row in LUNA_CATALOG)
    local = case == "local-main"
    lane = " (local)" if local else ""
    kept = {f"{shipped}{lane}"} if local else set()  # a kept Main without access runs no agent
    onboarding.calls["snapshot_payload"] = {
        **LIVE_SNAPSHOT, "harnesses": [LIVE_SNAPSHOT["harnesses"][1]], "model_catalog": LUNA_CATALOG,
        "profiles": {"profiles": [_profile("codex", "shared")], "harnessAccounts": [],
                     "accountPools": [_pool("codex", {"kind": "profile", "profileId": "shared"})]},
    }
    draft = {"subscriptionsConnected": True, main_key: "" if case == "blank-main" else shipped, light_key: "",
             **({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf", "LOCAL_ROUTING_MODE": "all"} if local else {})}

    def preview(**named):
        response = onboarding.client.post("/api/onboarding/subagents/preview", json={**draft, **named})
        assert response.status_code == 200, response.text
        answer = response.json()
        roster = answer["available_subagents"]
        return answer["model_settings"], roster, {row["route"]["target_id"] for row in roster["items"]
                                                  if row["route"]["kind"] == "api_model"}

    proposed, _roster, models = preview()
    assert (proposed[main_key], proposed[light_key]) == (sol, luna) and models == {f"{sol}{lane}", f"{luna}{lane}"}
    exact, exact_roster, models = preview(propose_models=[])
    assert exact == {} and models == kept
    proposed, roster, models = preview(propose_models=[light_key])
    assert proposed == {light_key: luna} and models == {f"{luna}{lane}", *kept}
    reads = onboarding.calls["snapshot"]
    for invalid in (None, light_key, [light_key, None]):
        refused = onboarding.client.post("/api/onboarding/subagents/preview", json={**draft, "propose_models": invalid})
        assert refused.status_code == 400, refused.text
        assert refused.json()["code"] == "invalid_onboarding_settings" and refused.json()["saved"] is False
    assert onboarding.calls["snapshot"] == reads
    assert not onboarding.settings_path.exists()
    if case == "blank-main":
        # Exact Preview can leave Main blank; legacy Complete still fills Main and Light on a fresh subscription install.
        legacy = onboarding.client.post("/api/onboarding/complete", json={**draft, "OUROBOROS_SUBAGENTS": exact_roster})
        assert legacy.status_code == 200, legacy.text
        saved = onboarding.saved()
        assert (saved[main_key], saved[light_key]) == (sol, luna)
        return
    start = onboarding.client.post("/api/onboarding/complete",
                                   json={**draft, light_key: luna, "OUROBOROS_SUBAGENTS": roster})
    if not local:
        assert start.status_code == 400 and start.json()["code"] == "model_source_unavailable", start.text
        assert not onboarding.settings_path.exists()
        return
    assert start.status_code == 200, start.text
    saved = onboarding.saved()
    assert (saved[main_key], saved[light_key], saved["USE_LOCAL_MAIN"]) == (shipped, luna, True)
    assert json.loads(saved["OUROBOROS_SUBAGENTS"]) == roster


def test_a_first_accepted_main_is_the_one_its_reviewers_and_limits_are_made_for(onboarding, monkeypatch):
    """Only an agent without review seats is connected: the factory reviewers the preview adds and the limits it counts
    are those of the Main its proposal makes, as Start saves it, never of the blank one the request carried."""
    from ouroboros import pricing

    sol = LUNA_CATALOG[0]["value"]
    counted = []
    monkeypatch.setattr(pricing, "spend_coverage",
                        lambda settings, _shown: counted.append(settings["OUROBOROS_MODEL"]) or ([], []))
    onboarding.calls["snapshot_payload"] = {
        "daemon": {"state": "running"}, "model_catalog": LUNA_CATALOG,
        "harnesses": [{"id": "agy", "status": "ok", "enabled": True, "models": [{"id": "gemini-4-hydrogen-high"}]}],
        "profiles": {"profiles": [_profile("agy", "shared")], "harnessAccounts": [],
                     "accountPools": [_pool("agy", {"kind": "profile", "profileId": "shared"})]},
    }
    response = onboarding.client.post("/api/onboarding/subagents/preview", json={
        "subscriptionsConnected": True, "OUROBOROS_MODEL": "", "propose_models": ["OUROBOROS_MODEL"]})
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["model_settings"] == {"OUROBOROS_MODEL": sol} and counted == [sol]
    assert [row["route"]["target_id"] for row in answer["available_subagents"]["items"]
            if row.get("review_eligible") is True] == [sol]


@pytest.mark.parametrize("main_tier, proposed", [
    ("standard", "standard"), ("economy", "economy"), ("fast", ""), ("ultrafast", ""),
])
def test_explicit_preset_recovery_previews_main_reviews_then_saves_visible_draft(onboarding, main_tier, proposed):
    """A broken CLI inventory does not replace a working Main with keyless API defaults:
    every reviewer row the preview proposes runs on Main, and the visible draft is saved
    as shown, not recomputed."""
    from ouroboros.subscription_install_presets import PRESET_MARKER_KEY

    model = "claudexor::codex=chosen-model"
    onboarding.calls["snapshot_payload"] = RuntimeError("model inventory unavailable")
    draft = {
        "subscriptionsConnected": True, "skipSubscriptionPresets": True,
        "OUROBOROS_MODEL": model, "OUROBOROS_MODEL_LIGHT": "",
        "OUROBOROS_MODEL_FALLBACKS": "", "TOTAL_BUDGET": 25,
        "OUROBOROS_MODEL_ACCOUNTS": {"main": "chosen-account"},
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": main_tier},
    }
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    assert onboarding.calls["snapshot"] == 1, "asked once, about Main's own account: no answer is no word against it"
    assert not onboarding.settings_path.exists()
    visible = preview.json()["available_subagents"]
    reviewers = [row for row in visible["items"] if row.get("review_eligible")]
    assert len(reviewers) == 1 and reviewers[0]["effort"] == "high"
    assert reviewers[0]["route"] == {"kind": "api_model", "target_id": model, "credential_profile_id": "chosen-account"}
    assert reviewers[0].get("processing_preference", "") == proposed

    # A later owner edit to the displayed proposal is saved as shown, not recomputed.
    reviewers[0]["recommended_use"] = "Owner refinement."
    completed = onboarding.client.post("/api/onboarding/complete", json={**draft, "OUROBOROS_SUBAGENTS": visible})
    if main_tier == "ultrafast":
        # A preview cannot confirm an expensive Main binding. Nothing is persisted on refusal.
        assert completed.status_code == 400, completed.text
        assert completed.json()["saved"] is False and completed.json()["code"] == "invalid_onboarding_settings"
        assert "Confirm Ultrafast" in completed.text
        assert not onboarding.settings_path.exists() and onboarding.calls["supervisor"] == 0
        draft["OUROBOROS_MODEL_PROCESSING_PREFERENCES"] = {"main": "standard"}
        completed = onboarding.client.post("/api/onboarding/complete", json={**draft, "OUROBOROS_SUBAGENTS": visible})
    assert completed.status_code == 200, completed.text
    assert onboarding.calls["snapshot"] == (3 if main_tier == "ultrafast" else 2), "and once by each Start"
    saved = onboarding.saved()
    assert json.loads(saved["OUROBOROS_MODEL_PROCESSING_PREFERENCES"])["main"] == (
        "standard" if main_tier == "ultrafast" else main_tier)
    assert json.loads(saved["OUROBOROS_SUBAGENTS"])["items"] == visible["items"]
    assert not saved.get(PRESET_MARKER_KEY)
    assert saved[ONBOARDING_COMPLETED_KEY]
    assert onboarding.calls["supervisor"] == 1


def test_generated_recovery_rejects_stale_fast_and_records_the_fresh_catalog(onboarding):
    from hashlib import sha256

    from ouroboros.configured_subagents import SUBAGENTS_RECEIPT_KEY, SUBAGENTS_SETTING, resolve_configured_subagents

    draft = {"OPENAI_API_KEY": "fixture-key", "OUROBOROS_MODEL": "openai::gpt-api",
             "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"main": "fast"},
             "skipSubscriptionPresets": True, "subscriptionsConnected": True}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    shown = preview.json()["available_subagents"]
    assert [row["subagent_id"] for row in shown["items"]] == ["primary-builder", "review-1"]
    stale = {**shown, "items": [dict(row, processing_preference="fast") for row in shown["items"]]}
    start = {**draft, "generatedSubagents": True,
             "assignments_if_unchanged": preview.json()["assignments_if_unchanged"]}
    url = "/api/onboarding/complete"
    refused = onboarding.client.post(url, json={**start, SUBAGENTS_SETTING: stale})
    assert refused.status_code == 400 and refused.json()["saved"] is False
    assert not onboarding.settings_path.exists()
    accepted = onboarding.client.post(url, json={**start, SUBAGENTS_SETTING: shown})
    assert accepted.status_code == 200, accepted.text
    saved = onboarding.saved()
    receipt = json.loads(saved[SUBAGENTS_RECEIPT_KEY])
    assert receipt["available_subagents"] == json.loads(saved[SUBAGENTS_SETTING]) == shown
    assert receipt["available_subagents_fingerprint"] == sha256(saved[SUBAGENTS_SETTING].encode()).hexdigest()
    assert resolve_configured_subagents(saved).source == "onboarding_default"


@pytest.mark.parametrize("model", ["", "openai/no-key-model"])
def test_main_review_recovery_does_not_invent_main_access(onboarding, model):
    response = onboarding.client.post("/api/onboarding/subagents/preview", json={
        "subscriptionsConnected": True, "skipSubscriptionPresets": True,
        "OUROBOROS_MODEL": model,
    })
    assert response.status_code == 400, response.text
    assert not onboarding.settings_path.exists()
    assert onboarding.calls["snapshot"] == 0


@pytest.mark.parametrize("subscriptions,local", [(False, False), (True, False), (False, True)])
def test_named_only_api_connections_survive_atomic_completion(onboarding, subscriptions, local):
    rows = [{"kind": "openai-compatible", "name": name, "label": name.title(),
             "base_url": f"http://127.0.0.1:{port}/v1", **({"api_key": "b"} if name == "beta" else {})}
            for name, port in (("alpha", 41001), ("beta", 41002))]
    main, light = (f"openai-compatible@{name}::same-model" for name in ("alpha", "beta"))
    payload = {**WIZARD_PAYLOAD, "OPENROUTER_API_KEY": "", "OUROBOROS_CONNECTIONS": rows,
               "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": light, "OUROBOROS_MODEL_FALLBACKS": "",
               "subscriptionsConnected": subscriptions}
    if local:
        payload.update(LOCAL_MODEL_SOURCE="/tmp/fixture.gguf", LOCAL_ROUTING_MODE="fallback")
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=payload)
    assert preview.status_code == 200, preview.text
    assert not onboarding.settings_path.exists()
    response = onboarding.client.post("/api/onboarding/complete", json=payload)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved["OUROBOROS_CONNECTIONS"] == rows
    assert (saved["OUROBOROS_MODEL"], saved["OUROBOROS_MODEL_LIGHT"], saved["OUROBOROS_MODEL_FALLBACKS"]) == (main, light, "")
    assert saved[ONBOARDING_COMPLETED_KEY]
    assert onboarding.calls["snapshot"] == (2 if subscriptions else 0)


LUNA_CATALOG = [
    {"value": "claudexor::codex=gpt-6.1-sol", "id": "gpt-6.1-sol", "source_id": "codex", "is_default": True,
     "input_modalities": ["text"]},
    {"value": "claudexor::codex=gpt-6-luna", "id": "gpt-6-luna", "source_id": "codex", "input_modalities": ["text"]},
]


@pytest.mark.parametrize("main, light", [
    # Main left to its proposal: an empty Light takes its proposal too, the one the preview showed.
    ("", "claudexor::codex=gpt-6-luna"),
    # The owner chose Main: a blank Light beside it stays the owner's "Uses Main".
    ("claudexor::codex=gpt-6.1-sol", ""),
], ids=["proposed-main", "authored-main"])
def test_an_empty_light_takes_its_proposal_only_beside_an_empty_main(onboarding, main, light):
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": ""}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    assert preview.json()["model_settings"].get("OUROBOROS_MODEL_LIGHT", "") == light
    response = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert response.status_code == 200, response.text
    assert onboarding.saved()["OUROBOROS_MODEL_LIGHT"] == light


@pytest.mark.parametrize("roles", [{}, {
    "OUROBOROS_MODEL_LIGHT": "openai/author-light",
    "OUROBOROS_MODEL_SAFETY": "openai/author-checker",
    "OUROBOROS_MODEL_FALLBACKS": "openai/author-fallback",
}])
def test_new_mixed_onboarding_keeps_api_roles_only_when_named(onboarding, roles):
    from ouroboros.provider_models import fallback_candidate_targets, model_has_credentials_in_settings
    from ouroboros.route_choice import following_route

    main = "claudexor::codex=gpt-5.6-sol"
    onboarding.calls["snapshot_payload"] = LIVE_SNAPSHOT
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "OUROBOROS_MODEL": main, "subscriptionsConnected": True, **roles,
    })
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    light = roles.get("OUROBOROS_MODEL_LIGHT", main)
    assert saved["OPENROUTER_API_KEY"] == WIZARD_PAYLOAD["OPENROUTER_API_KEY"]
    assert following_route("light", read=saved.get) == (light, False)
    assert following_route("safety", read=saved.get) == (roles.get("OUROBOROS_MODEL_SAFETY", light), False)
    candidates = [target.model_id for target in fallback_candidate_targets(active_model=main)]
    assert candidates == ([roles["OUROBOROS_MODEL_FALLBACKS"]] if roles else [])
    assert all(model_has_credentials_in_settings(model, saved) for model in candidates)


def test_wizard_repeat_on_an_existing_partial_document_keeps_roles_off_the_paid_key(onboarding, monkeypatch):
    """A wizard re-run against an EXISTING partial settings.json (no completion markers)
    proposes the same subscription defaults as a first run: omitted
    roles never take a stored key, and a local fallback lane alone runs local."""
    from ouroboros.model_slots import parse_fallback_chain
    from ouroboros.route_choice import following_route

    main = "claudexor::codex=fixture-main"
    monkeypatch.setenv("OUROBOROS_MODEL_SAFETY", "openai::fixture-env-only")
    onboarding.settings_path.write_text(json.dumps({
        "OUROBOROS_MODEL": main, "OPENAI_API_KEY": "fixture-only",
        "OUROBOROS_RUNTIME_MODE": "advanced"}), encoding="utf-8")
    onboarding.calls["snapshot_payload"] = LIVE_SNAPSHOT
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "OUROBOROS_MODEL": main, "OPENAI_API_KEY": "fixture-only",
        "LOCAL_MODEL_SOURCE": "fixture-model.gguf", "LOCAL_ROUTING_MODE": "fallback",
        "subscriptionsConnected": True,
    })
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved["OPENAI_API_KEY"] == "fixture-only" and saved["OPENROUTER_API_KEY"] == WIZARD_PAYLOAD["OPENROUTER_API_KEY"]
    assert "OUROBOROS_MODEL_SAFETY" not in saved
    assert following_route("light", read=saved.get) == (main, False)
    assert following_route("safety", read=saved.get) == (main, False)
    monkeypatch.setattr("ouroboros.model_slots.runtime_setting", saved.get)
    assert parse_fallback_chain() == [f"{main} (local)"]


@pytest.mark.parametrize("saved_blank", [False, True])
@pytest.mark.parametrize("posted", [False, True])
def test_repeat_preserves_omitted_service_roles_but_applies_explicit_choices(onboarding, monkeypatch, saved_blank, posted):
    slots = ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_FALLBACKS")
    main = "claudexor::codex=fixture-main"
    roles = {key: "" if saved_blank else f"openai::saved-{index}" for index, key in enumerate(slots)}
    choices = {key: f"openai::posted-{index}" if saved_blank else "" for index, key in enumerate(slots)} if posted else {}
    for index, key in enumerate(slots):
        monkeypatch.setenv(key, f"openai::operator-{index}")
    onboarding.settings_path.write_text(json.dumps({"OUROBOROS_MODEL": main, **roles}), encoding="utf-8")
    response = onboarding.client.post("/api/onboarding/complete", json={**WIZARD_PAYLOAD, "OUROBOROS_MODEL": main, **choices})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert {key: saved[key] for key in slots} == {**roles, **choices}


@pytest.mark.parametrize("stored", [{"OUROBOROS_MODEL_SAFETY": ""}, {}], ids=["saved-blank", "never-saved"])
def test_a_full_wizard_repeat_keeps_the_safety_model_as_saved(onboarding, stored):
    """The ordinary wizard posts every role, an empty Safety included: a saved blank stays saved, an absent one absent
    (the write prologue drops an unauthored disk-authored blank)."""
    main = "claudexor::codex=fixture-main"
    onboarding.settings_path.write_text(json.dumps({"OUROBOROS_MODEL": main, **stored}), encoding="utf-8")
    response = onboarding.client.post("/api/onboarding/complete", json={
        **WIZARD_PAYLOAD, "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_SAFETY": "",
        "OUROBOROS_MODEL_FALLBACKS": ""})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert ("OUROBOROS_MODEL_SAFETY" in saved) is bool(stored) and saved.get("OUROBOROS_MODEL_SAFETY", "") == ""


@pytest.mark.parametrize("case", ["operator-light", "local-fallback"])
def test_the_preview_shows_the_models_start_saves_for_the_same_body(onboarding, monkeypatch, case):
    """One computation for the preview's model settings and Start: a Light an operator's variable authors is never
    proposed over, even one equal to a shipped default, and a local fallback lane shows as Start saves it."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_SAFETY"):
        monkeypatch.delenv(key, raising=False)
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    draft = {"subscriptionsConnected": True, "OUROBOROS_MODEL": ""}
    operator_light = SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"]
    if case == "operator-light":
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", operator_light)
    else:
        draft.update(LOCAL_MODEL_SOURCE="/tmp/fixture.gguf", LOCAL_ROUTING_MODE="fallback")
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=draft)
    assert preview.status_code == 200, preview.text
    shown = preview.json()["model_settings"]
    response = onboarding.client.post("/api/onboarding/complete", json=draft)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert {key: saved.get(key, "") for key in shown} == shown
    if case == "operator-light":
        assert "OUROBOROS_MODEL_LIGHT" not in shown and saved["OUROBOROS_MODEL_LIGHT"] == operator_light
    else:
        assert shown["OUROBOROS_MODEL_FALLBACKS"] == "claudexor::codex=gpt-6.1-sol (local)"


def test_a_full_form_echo_beside_a_chosen_main_keeps_saved_blanks_and_offers_none(onboarding):
    """A saved blank Light/Safety/Fallbacks beside a Main the owner chose is the owner's "Uses Main" / "no chain":
    Start keeps it, and the preview offers no proposal over it (a posted blank is not an open slot there)."""
    main = "claudexor::codex=fixture-main"
    slots = ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_MODEL_FALLBACKS")
    blanks = {key: "" for key in slots}
    onboarding.settings_path.write_text(json.dumps({"OUROBOROS_MODEL": main, **blanks}), encoding="utf-8")
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    body = {**WIZARD_PAYLOAD, "OUROBOROS_MODEL": main, **blanks}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=body)
    assert preview.status_code == 200, preview.text
    assert not (set(preview.json()["model_settings"]) & set(slots))
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    assert {key: onboarding.saved()[key] for key in slots} == blanks


def test_first_catalog_builds_the_scout_and_price_note_from_the_roles_start_keeps(onboarding, monkeypatch):
    """An operator's Light can equal the shipped spelling: choosing Main from the catalog must still keep it."""
    from ouroboros import config, openrouter_attribution
    from ouroboros.pricing import spend_coverage

    main_key, light_key = 'OUROBOROS_MODEL', 'OUROBOROS_MODEL_LIGHT'
    light = config.SETTINGS_DEFAULTS[light_key]
    monkeypatch.setenv(light_key, light)
    monkeypatch.setenv('OUROBOROS_PROJECTED_PROPOSALS', '{}')
    # A private provider address makes price coverage distinguish the paid Light from Main's subscription.
    # The fixture serves both requests in-process; there is no model call.
    monkeypatch.setattr(openrouter_attribution, 'OPENROUTER_BASE_URL', 'https://gateway.invalid/v1')
    onboarding.calls['snapshot_payload'] = {**LIVE_SNAPSHOT, 'model_catalog': LUNA_CATALOG}
    body = {**WIZARD_PAYLOAD, 'subscriptionsConnected': True, main_key: ''}
    preview = onboarding.client.post('/api/onboarding/subagents/preview', json=body)
    assert preview.status_code == 200, preview.text
    assert not onboarding.settings_path.exists()
    start = onboarding.client.post('/api/onboarding/complete', json=body)
    assert start.status_code == 200, start.text
    shown, saved = preview.json(), onboarding.saved()
    assert saved[main_key] == LUNA_CATALOG[0]['value'] and saved[light_key] == light
    assert light_key not in shown['model_settings']
    roster = json.loads(saved['OUROBOROS_SUBAGENTS'])
    assert shown['available_subagents'] == roster
    scout = next(row['route']['target_id'] for row in roster['items'] if row['subagent_id'] == 'fast-scout')
    assert (scout, (shown['known_spend_gaps'], shown['partly_counted_spend'])) == (
        light, spend_coverage(config.load_settings(), roster))


def test_agy_only_first_catalog_shows_what_start_keeps(onboarding, monkeypatch):
    """One AGY account, no API key, Main still unchosen: the preview's catalog and price
    note are the ones Start saves, never a paid factory panel minted from an empty Main."""
    main = "claudexor::claude=claude-fixture"
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    onboarding.calls["snapshot_payload"] = {
        **LIVE_SNAPSHOT,
        "harnesses": [LIVE_SNAPSHOT["harnesses"][0]],
        "profiles": {"profiles": [_profile("claude", "agy-raw")], "harnessAccounts": [],
                     "accountPools": [_pool("claude", {"kind": "profile", "profileId": "agy-raw"})]},
        "model_catalog": [{"value": main, "id": "claude-fixture", "source_id": "claude",
                           "is_default": True, "input_modalities": ["text"]}],
    }
    body = {**{key: value for key, value in WIZARD_PAYLOAD.items() if key != "OPENROUTER_API_KEY"},
            "subscriptionsConnected": True, "OUROBOROS_MODEL": ""}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=body)
    assert preview.status_code == 200, preview.text
    shown = preview.json()
    assert shown["model_settings"]["OUROBOROS_MODEL"] == main
    assert not [row for row in shown["available_subagents"]["items"]
                if row["route"]["target_id"].startswith("openai/")], shown["available_subagents"]
    start = onboarding.client.post("/api/onboarding/complete", json=body)
    assert start.status_code == 200, start.text
    saved = onboarding.saved()
    roster = json.loads(saved["OUROBOROS_SUBAGENTS"])
    assert shown["available_subagents"] == roster
    assert saved["OUROBOROS_MODEL"] == main and not saved.get("OPENROUTER_API_KEY")


@pytest.mark.parametrize("fallback_chosen", [False, True], ids=["fallback-ours", "fallback-chosen-blank"])
@pytest.mark.parametrize("main", ["claudexor::codex=gpt-5.6-sol", "claudexor@default::codex=gpt-5.6-sol"],
                         ids=["owned", "owned-default-spelling"])
def test_a_wizard_body_with_a_typed_subscription_main_gets_no_paid_service_role(onboarding, main, fallback_chosen):
    """The wizard's own shape: every slot it shows, the ones still its proposal's named in ``propose_models``. A Main the
    owner typed on a subscription turns the proposed paid Light and Fallback into "uses Main" and "no chain" in the
    preview; a Light the owner chose is never offered over. Start saves Main and leaves a role still the wizard's own
    unsaved, so it keeps following the access: a local Fallback box ticked later moves the chain and clearing it moves
    it back, while a blank Fallbacks the owner chose stays "no chain"."""
    from ouroboros import config as cfg
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    onboarding.calls["snapshot_payload"] = LIVE_SNAPSHOT
    paid = {"OUROBOROS_MODEL_LIGHT": SETTINGS_DEFAULTS["OUROBOROS_MODEL_LIGHT"],
            "OUROBOROS_MODEL_FALLBACKS": SETTINGS_DEFAULTS["OUROBOROS_MODEL_FALLBACKS"] or "openai/spare"}
    body = {**WIZARD_PAYLOAD, "subscriptionsConnected": True, "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_SAFETY": "",
            "OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL_CONSCIOUSNESS": "", **paid}
    ours = ["OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS"]
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json={**body, "propose_models": ours})
    assert preview.status_code == 200, preview.text
    assert preview.json()["model_settings"] == {"OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    chosen = onboarding.client.post("/api/onboarding/subagents/preview",
                                    json={**body, "propose_models": ["OUROBOROS_MODEL_FALLBACKS"]})
    assert chosen.json()["model_settings"] == {"OUROBOROS_MODEL_FALLBACKS": ""}  # the owner's Light is left alone
    held = {**body, **preview.json()["model_settings"]}
    response = onboarding.client.post("/api/onboarding/complete",
                                      json={**held, "propose_models": ours[:1] if fallback_chosen else ours})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL"] == main and "OUROBOROS_MODEL_LIGHT" not in saved
    assert saved.get("OUROBOROS_MODEL_FALLBACKS") == ("" if fallback_chosen else None)
    for local in (True, False):
        onboarding.settings_path.write_text(json.dumps({**saved, "USE_LOCAL_FALLBACK": local}), encoding="utf-8")
        read = cfg.load_settings()
        assert read["OUROBOROS_MODEL_LIGHT"] == ""
        assert read["OUROBOROS_MODEL_FALLBACKS"] == (f"{main} (local)" if local and not fallback_chosen else "")


@pytest.mark.parametrize("source", ["operator", "saved"])
@pytest.mark.parametrize("main", ["", "claudexor::codex=fixture-main"], ids=["main-asked", "main-chosen"])
def test_an_empty_light_beside_an_empty_main_asks_and_keeps_an_authored_light(onboarding, monkeypatch, source, main):
    """Light='' beside Main='' (a subscription still pending) asks for a proposal: a Light the install authors, by an
    operator's variable or saved, stays. Beside a chosen Main the same empty Light is the owner's "uses Main"."""
    for key in ("OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS", "OUROBOROS_MODEL_SAFETY"):
        monkeypatch.delenv(key, raising=False)
    authored = "openai::authored-light"
    if source == "operator":
        monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", authored)
    else:
        onboarding.settings_path.write_text(json.dumps({"OUROBOROS_MODEL_LIGHT": authored}), encoding="utf-8")
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    body = {**WIZARD_PAYLOAD, "subscriptionsConnected": True, "OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": ""}
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    assert saved.get("OUROBOROS_MODEL_LIGHT", "") == (authored if not main else "")
    if main:
        assert saved["OUROBOROS_MODEL"] == main


SIX_ROLES = {"OUROBOROS_MODEL": "claudexor::codex=own-main", "OUROBOROS_MODEL_LIGHT": "openai::own-light",
             "OUROBOROS_MODEL_VISION": "openai::own-eye", "OUROBOROS_MODEL_CONSCIOUSNESS": "openai::own-mind",
             "OUROBOROS_MODEL_FALLBACKS": "openai::own-spare", "OUROBOROS_MODEL_SAFETY": "openai::own-checker"}
PARTIAL = {"OPENROUTER_API_KEY": WIZARD_PAYLOAD["OPENROUTER_API_KEY"], "subscriptionsConnected": True}


@pytest.mark.parametrize("asked", [False, True], ids=["roles-left-out", "main-and-its-roles-empty"])
@pytest.mark.parametrize("source", ["saved", "operator", "echo"])
def test_a_partial_start_keeps_every_role_the_install_authors(onboarding, monkeypatch, source, asked):
    """A role the body leaves out, and an empty one beside an empty Main, keeps the value saved or set by an operator's
    variable, Main, Vision and Consciousness included. Our own echo of a proposal is neither."""
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    roles = dict(SIX_ROLES)
    if source == "saved":
        onboarding.settings_path.write_text(json.dumps(roles), encoding="utf-8")
    else:
        del roles["OUROBOROS_MODEL_SAFETY"]  # disk-authored: no variable names it
        for key, value in roles.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setenv("OUROBOROS_PROJECTED_PROPOSALS", json.dumps(roles if source == "echo" else {}))
    empty = {key: "" for key in list(SIX_ROLES)[:4]} if asked else {}
    response = onboarding.client.post("/api/onboarding/complete", json={**PARTIAL, **empty})
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    if source == "echo":
        assert saved["OUROBOROS_MODEL"] == LUNA_CATALOG[0]["value"] and not set(roles.values()) & set(map(str, saved.values()))
    else:
        assert {key: saved[key] for key in roles} == roles


def test_an_empty_role_beside_a_chosen_main_and_an_unconfirmed_empty_main_stay_the_owners(onboarding):
    """Beside a Main the body names, an empty role is the owner's "uses Main". With no subscription to propose a Main, one
    left out stays as saved, while one the form emptied still asks for a choice and writes nothing."""
    onboarding.settings_path.write_text(json.dumps(SIX_ROLES), encoding="utf-8")
    key_only = {"OPENROUTER_API_KEY": PARTIAL["OPENROUTER_API_KEY"]}
    refused = onboarding.client.post("/api/onboarding/complete", json={**key_only, "OUROBOROS_MODEL": ""})
    assert refused.status_code == 400 and "Confirm the Main model" in refused.text
    assert {key: onboarding.saved()[key] for key in SIX_ROLES} == SIX_ROLES
    assert onboarding.client.post("/api/onboarding/complete", json=key_only).status_code == 200
    assert {key: onboarding.saved()[key] for key in SIX_ROLES} == SIX_ROLES
    cleared = {"OUROBOROS_MODEL": "claudexor::codex=next-main", "OUROBOROS_MODEL_VISION": "", "OUROBOROS_MODEL_CONSCIOUSNESS": ""}
    assert onboarding.client.post("/api/onboarding/complete", json={**key_only, **cleared}).status_code == 200
    assert {key: onboarding.saved()[key] for key in SIX_ROLES} == {**SIX_ROLES, **cleared}


@pytest.mark.parametrize("choice", ["cleared", "left-out", "all-local"])
def test_a_role_saved_for_this_computers_model_never_becomes_its_network_id(onboarding, choice):
    """A role is its model on its lane: a body that drops the local model leaves Light and Fallbacks unchosen, so they
    follow the subscription Main and no key pays for the id the local lane never sent. One that does not name the local
    model drops nothing."""
    from ouroboros.route_choice import following_route

    local = {"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"}
    onboarding.settings_path.write_text(json.dumps({
        **SIX_ROLES, **local, "USE_LOCAL_LIGHT": True, "USE_LOCAL_FALLBACK": True}), encoding="utf-8")
    body = {**PARTIAL, **{"cleared": {"LOCAL_MODEL_SOURCE": "", "LOCAL_ROUTING_MODE": "cloud"}, "left-out": {},
                          "all-local": {**local, "LOCAL_ROUTING_MODE": "all"}}[choice]}
    routed = choice != "cleared"
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    light, main = SIX_ROLES["OUROBOROS_MODEL_LIGHT"], SIX_ROLES["OUROBOROS_MODEL"]
    assert following_route("light", read=saved.get) == ((light, True) if routed else (main, False))
    assert saved["OUROBOROS_MODEL_FALLBACKS"] == (SIX_ROLES["OUROBOROS_MODEL_FALLBACKS"] if routed else "")
    assert saved["OUROBOROS_MODEL_VISION"] == SIX_ROLES["OUROBOROS_MODEL_VISION"]


FALLBACKS, ONLY = "OUROBOROS_MODEL_FALLBACKS", "_local_fallback_only"  # the chain; the local runtime chosen alone
LOCAL_ONLY = {"OUROBOROS_MODEL": "claudexor::codex=fixture-primary", FALLBACKS: "", "USE_LOCAL_FALLBACK": True, ONLY: True,
              "LOCAL_MODEL_SOURCE": "/fixture/test.gguf"}  # as a Fallback Save in Settings › Models leaves it
LOCAL_LABEL = LOCAL_ONLY["OUROBOROS_MODEL"] + " (local)"


def _repeat_setup(onboarding, document, mode, **edits):
    """The wizard re-entered over ``document``: its form as the bootstrap builds it, then Preview and Start with every
    field as shown (``mode`` empty: the local routing too) and a new budget beside it, unless ``edits`` changes one
    (``None`` leaves it out, as a partial body does). Fallbacks is named in ``propose_models`` as the wizard names it: still its proposal, or the local-only choice
    (``localFallbackOnly``) while no edit of its route was made, which an edit of it in ``edits`` stands for.
    ``(form, preview, start, saved)``."""
    from ouroboros.gateway.onboarding import _setup_read
    from ouroboros.setup_bootstrap import build_initial_setup_state

    onboarding.settings_path.write_text(json.dumps(document), encoding="utf-8")
    read, stored = _setup_read()
    form = build_initial_setup_state(read, "web", stored)
    named = FALLBACKS not in edits and ("fallbackModel" in form["automaticModels"] or form["localFallbackOnly"])
    body = {**WIZARD_PAYLOAD, "TOTAL_BUDGET": 50, "OUROBOROS_MODEL": document["OUROBOROS_MODEL"],
            "LOCAL_MODEL_SOURCE": document["LOCAL_MODEL_SOURCE"], "LOCAL_ROUTING_MODE": mode or form["localRoutingMode"],
            FALLBACKS: form["fallbackModel"], "skipSubscriptionPresets": True,
            "propose_models": [FALLBACKS] if named else [], **edits}
    body = {key: value for key, value in body.items() if value is not None}
    written = onboarding.settings_path.read_bytes()
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=body)
    assert onboarding.settings_path.read_bytes() == written  # the preview judged the same body and wrote nothing
    start = onboarding.client.post("/api/onboarding/complete", json=body)
    return form, preview, start, onboarding.saved()


@pytest.mark.parametrize("edit", ["budget-only", "main", "left-out"])
@pytest.mark.parametrize("mode", ["fallback", "cloud"], ids=["box-kept", "box-cleared"])
def test_a_repeat_start_keeps_the_local_only_fallback_as_settings_does(onboarding, monkeypatch, mode, edit):
    """The wizard shows the local runtime chosen alone as the label it reads, no saved chain: the bootstrap says so
    (``localFallbackOnly``) and the wizard names Fallbacks untouched while no edit of that role's route was made,
    whatever else changed, Main and the box included; a partial body that leaves it out is the same. Neither writes a
    chain: the saved blank stays, the choice beside it while the box does and a cleared box ends it, as a Settings save
    leaves both, and the label follows Main. Re-entered after that Start, the wizard reads the same."""
    from ouroboros import config as cfg

    monkeypatch.delenv(FALLBACKS, raising=False)
    main = "claudexor::codex=fixture-next" if edit == "main" else LOCAL_ONLY["OUROBOROS_MODEL"]
    edits = {"main": {"OUROBOROS_MODEL": main}, "left-out": {FALLBACKS: None}}.get(edit, {})
    form, preview, start, saved = _repeat_setup(onboarding, LOCAL_ONLY, mode, **edits)
    assert (form["localRoutingMode"], form["fallbackModel"], form["localFallbackOnly"]) == ("fallback", LOCAL_LABEL, True)
    assert "fallbackModel" not in form["automaticModels"]
    assert preview.status_code == 200, preview.text
    assert FALLBACKS not in preview.json()["model_settings"]  # the install's choice: nothing is offered over it
    assert start.status_code == 200, start.text
    local = mode == "fallback"
    assert (saved[FALLBACKS], bool(saved.get(ONLY)), bool(saved.get("USE_LOCAL_FALLBACK"))) == ("", local, local)
    assert (saved["TOTAL_BUDGET"], saved["OUROBOROS_MODEL"]) == (50, main)
    label = f"{main} (local)" if local else ""
    assert cfg.load_settings()[FALLBACKS] == label
    form, preview, start, again = _repeat_setup(onboarding, saved, mode)
    assert (form["localRoutingMode"], form["fallbackModel"], form["localFallbackOnly"]) == (mode, label, local)
    assert start.status_code == 200, start.text
    assert (again[FALLBACKS], bool(again.get(ONLY))) == ("", local)


@pytest.mark.parametrize("on", [("LIGHT",), ("MAIN",), ("LIGHT", "FALLBACK")], ids="+".join)
def test_a_repeat_start_keeps_the_local_roles_mixed_in_settings(onboarding, on):
    """Setup offers three ways to run on the local model, Settings › Models any mixture of roles. Over such a mixture the
    wizard shows it as it is, and a Start that changes only the budget leaves each role where it ran; it read as
    "Cloud only", which moved the role to the network and its bill. A routing the person presses still replaces it."""
    from ouroboros.setup_bootstrap import build_setup_bootstrap

    flags = {f"USE_LOCAL_{role}": role in on for role in ("MAIN", "LIGHT", "CONSCIOUSNESS", "FALLBACK")}
    document = {"OPENROUTER_API_KEY": WIZARD_PAYLOAD["OPENROUTER_API_KEY"], "OUROBOROS_MODEL": "openai/gpt-5.6-luna",
                "OUROBOROS_MODEL_LIGHT": "google/gemini-3.8-flash", FALLBACKS: "openai/gpt-5.6-terra",
                "LOCAL_MODEL_SOURCE": "/fixture/test.gguf", **flags}
    form, preview, start, saved = _repeat_setup(onboarding, document, "")
    assert (preview.status_code, start.status_code) == (200, 200), start.text
    assert saved["TOTAL_BUDGET"] == 50 and {key: bool(saved.get(key)) for key in flags} == flags
    offered = build_setup_bootstrap(document)["contract"]["localRoutingModes"]
    assert [list(row["flags"]) for row in offered if row["value"] == form["localRoutingMode"]] == [list(flags.values())]
    *_, cleared = _repeat_setup(onboarding, document, "cloud")
    assert not any(cleared.get(key) for key in flags)


@pytest.mark.parametrize("case", ["typed", "retyped-label", "retyped-label-cloud", "removed", "saved-text", "saved-blank",
                                  "old-blank-and-box", "never-authored"])
def test_a_repeat_start_saves_any_other_fallback_as_it_stands(onboarding, monkeypatch, case):
    """Only the local-only choice no edit touched is that choice, whatever text an edit leaves. A chain typed over it,
    the very label included and after the box is cleared, ends it and is saved as typed; a removed one is saved as no
    chain. A saved network id spelled like the label and a blank saved without the choice (box ticked or not) post back
    as themselves and gain none; a never-authored chain stays unsaved and follows the box."""
    from ouroboros import config as cfg

    monkeypatch.delenv(FALLBACKS, raising=False)
    plain = {key: value for key, value in LOCAL_ONLY.items() if key != ONLY}
    document, mode, edits, kept = {
        "typed": (LOCAL_ONLY, "cloud", {FALLBACKS: "openai/typed-spare"}, "openai/typed-spare"),
        "retyped-label": (LOCAL_ONLY, "fallback", {FALLBACKS: LOCAL_LABEL}, LOCAL_LABEL),
        "retyped-label-cloud": (LOCAL_ONLY, "cloud", {FALLBACKS: LOCAL_LABEL}, LOCAL_LABEL),
        "removed": (LOCAL_ONLY, "fallback", {FALLBACKS: ""}, ""),
        "saved-text": ({**plain, FALLBACKS: LOCAL_LABEL, "USE_LOCAL_FALLBACK": False}, "cloud", {}, LOCAL_LABEL),
        "saved-blank": ({**plain, "USE_LOCAL_FALLBACK": False}, "cloud", {}, ""),
        "old-blank-and-box": (plain, "fallback", {}, ""),
        "never-authored": ({key: value for key, value in plain.items() if key != FALLBACKS}, "fallback", {}, None),
    }[case]
    form, _preview, start, saved = _repeat_setup(onboarding, document, mode, **edits)
    assert form["localFallbackOnly"] is (document is LOCAL_ONLY)
    assert start.status_code == 200, start.text
    assert saved.get(FALLBACKS) == kept and ONLY not in saved
    assert cfg.load_settings()[FALLBACKS] == (LOCAL_LABEL if kept is None else kept)
    assert ("fallbackModel" in form["automaticModels"]) == (kept is None)


@pytest.mark.parametrize("mode", ["fallback", "cloud"], ids=["box-kept", "box-cleared"])
def test_an_operator_fallback_the_saved_blank_kept_off_stays_off_after_a_repeat_start(onboarding, monkeypatch, mode):
    """An operator's Fallbacks variable stays masked by the saved blank of the local-only choice: Start keeps that
    blank, so the variable is off whether the box stays (the label is read) or is cleared (no chain)."""
    from ouroboros import config as cfg

    monkeypatch.setenv(FALLBACKS, "openai::operator-spare")
    form, _preview, start, saved = _repeat_setup(onboarding, LOCAL_ONLY, mode)
    assert (form["fallbackModel"], form["localFallbackOnly"]) == (LOCAL_LABEL, True)
    assert start.status_code == 200, start.text
    assert (saved[FALLBACKS], bool(saved.get(ONLY))) == ("", mode == "fallback")
    assert cfg.load_settings()[FALLBACKS] == (LOCAL_LABEL if mode == "fallback" else "")


@pytest.mark.parametrize("case", ["ordinary", "ordinary-cloud", "kept", "kept-cloud", "retyped-cloud"])
def test_a_main_on_another_computer_judges_only_the_fallback_a_body_sends(onboarding, monkeypatch, case):
    """Main on a named engine, where no role but Main may name another computer. Its ordinary path is as before: with
    no choice saved, ``localFallbackOnly`` is false and Fallbacks, still the wizard's proposal, is judged as sent and
    left unsaved. The local-only choice kept untouched is judged as the blank it reads, so clearing the box saves that
    blank instead of refusing a label nobody typed; that label typed over it with the box cleared is an id on another
    computer, refused before anything is saved."""
    from ouroboros import config as cfg
    from ouroboros.configured_subagents import SUBAGENTS_SETTING
    from tests._onboarding_shared import _row
    from tests._remote_recipient_fixtures import THERE, _grant, _settings

    monkeypatch.delenv(FALLBACKS, raising=False)
    # A returning install already chose its server and its reviewers. The factory cannot mint a reviewer on remote Main.
    roster = {"enabled": True, "items": [_row("home-reviewer", True)]}
    held = {**LOCAL_ONLY, **_settings(THERE, grants=[_grant(role) for role in ("main", "light", "safety", "consciousness")]),
            SUBAGENTS_SETTING: json.dumps(roster)}
    plain = {key: value for key, value in held.items() if key not in (FALLBACKS, ONLY)}
    label = held["OUROBOROS_MODEL"] + " (local)"
    document, mode, edits = {
        "ordinary": (plain, "fallback", {}),
        # The wizard's own Fallback follows the cleared box to no chain (followSubscriptionDefaults), still its proposal.
        "ordinary-cloud": (plain, "cloud", {FALLBACKS: "", "propose_models": [FALLBACKS]}),
        "kept": (held, "fallback", {}),
        "kept-cloud": (held, "cloud", {}),
        "retyped-cloud": (held, "cloud", {FALLBACKS: label}),
    }[case]
    form, preview, start, saved = _repeat_setup(onboarding, document, mode, **edits)
    assert form["localFallbackOnly"] is (document is held)
    assert ("fallbackModel" in form["automaticModels"]) is (document is plain)
    if case == "retyped-cloud":
        for answer in (preview, start):
            assert answer.status_code == 400 and f"{FALLBACKS}: a model on another computer" in answer.text, answer.text
        assert {key: saved.get(key) for key in held} == held and saved.get("TOTAL_BUDGET") != 50
        return
    assert preview.status_code == 200, preview.text
    assert start.status_code == 200, start.text
    local = mode == "fallback"
    assert (saved.get(FALLBACKS), bool(saved.get(ONLY))) == (None if document is plain else "", local and document is held)
    assert cfg.load_settings()[FALLBACKS] == (label if local else "")


@pytest.mark.parametrize("main", ["claudexor::codex=fixture-main", ""], ids=["main-chosen", "main-asked"])
@pytest.mark.parametrize("sent", [{}, {
    "OUROBOROS_MODEL_LIGHT": "openai/author-light", "OUROBOROS_MODEL_FALLBACKS": "openai/author-spare"}], ids=["left-out", "sent"])
def test_a_preview_that_names_no_slots_keeps_the_service_models_it_is_sent_as_start_does(onboarding, main, sent):
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": LUNA_CATALOG}
    body = {**PARTIAL, "OUROBOROS_MODEL": main, **sent}
    preview = onboarding.client.post("/api/onboarding/subagents/preview", json=body)
    assert preview.status_code == 200, preview.text
    shown = preview.json()["model_settings"]
    start = onboarding.client.post("/api/onboarding/complete", json=body)
    assert start.status_code == 200, start.text
    saved = onboarding.saved()
    assert {key: saved.get(key, "") for key in shown} == shown  # one computation for the same body
    assert not set(sent) & set(shown) and {key: saved[key] for key in sent} == sent
    if not sent:  # the control: what the body leaves out takes the subscription's defaults, never the key
        assert (saved["OUROBOROS_MODEL_LIGHT"], saved["OUROBOROS_MODEL_FALLBACKS"]) == ("" if main else LUNA_CATALOG[1]["value"], "")


def test_a_subscription_only_setup_starts_on_a_labelled_network_main(onboarding):
    """A supported native id ending in `` (local)``, local routing off and no key: Preview and Start agree."""
    main = "claudexor::codex=gpt-5.6-sol (local)"
    onboarding.calls["snapshot_payload"] = LIVE_SNAPSHOT
    body = {**WIZARD_PAYLOAD, "OPENROUTER_API_KEY": "", "subscriptionsConnected": True, "OUROBOROS_MODEL": main}
    assert onboarding.client.post("/api/onboarding/subagents/preview", json=body).status_code == 200
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    assert onboarding.saved()["OUROBOROS_MODEL"] == main


@pytest.mark.parametrize("operator_vision", [False, True])
def test_a_fresh_zero_key_full_wizard_body_takes_the_first_run_vision_and_consciousness(onboarding, monkeypatch,
                                                                                         operator_vision):
    """Every slot posted empty, no key, Main still unchosen: the first-run catalog fills Main and the empty Light, Vision and
    Consciousness beside it (Vision only from a row that states image input), Fallbacks stay empty; an operator's Vision stays."""
    for key in ("OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_MODEL_LIGHT"):
        monkeypatch.delenv(key, raising=False)
    if operator_vision:
        monkeypatch.setenv("OUROBOROS_MODEL_VISION", "openai::operator-eye")
    catalog = [*LUNA_CATALOG, {"value": "claudexor::codex=gpt-6-eye", "id": "gpt-6-eye", "source_id": "codex",
                               "input_modalities": ["text", "image"]}]
    onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": catalog}
    empties = {key: "" for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_SAFETY",
                                   "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_CONSCIOUSNESS", "OUROBOROS_MODEL_FALLBACKS")}
    body = {**WIZARD_PAYLOAD, "OPENROUTER_API_KEY": "", "subscriptionsConnected": True, **empties}
    response = onboarding.client.post("/api/onboarding/complete", json=body)
    assert response.status_code == 200, response.text
    saved = onboarding.saved()
    sol, luna = (row["value"] for row in LUNA_CATALOG)
    assert (saved["OUROBOROS_MODEL"], saved["OUROBOROS_MODEL_LIGHT"], saved["OUROBOROS_MODEL_CONSCIOUSNESS"]) == (sol, luna, sol)
    vision = "openai::operator-eye" if operator_vision else "claudexor::codex=gpt-6-eye"
    assert saved["OUROBOROS_MODEL_VISION"] == vision and saved.get("OUROBOROS_MODEL_FALLBACKS", "") == ""

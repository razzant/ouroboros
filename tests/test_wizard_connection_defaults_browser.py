"""The setup wizard proposes, previews and saves models on a key the install has (#2969).

The page runs on the real bootstrap (``GET /api/onboarding/bootstrap``, the derivation the served page embeds),
the real preview and the real ``/api/onboarding/complete`` over a temp settings file. Keys are an operator's
environment (``OUROBOROS_CONNECTIONS``, ``OPENAI_API_KEY``; the wizard adds named keys for compatible servers only)
or a stored document; they are fixtures and nothing is sent anywhere. Main, Light and Fallbacks take the built-in
key when it serves, else the only named one; with several named keys and no built-in one the owner picks Main's,
and only the lanes the wizard proposed follow it. A saved blank lane stays blank whatever the environment says.

A first start with only a Kimi Code membership: Add Kimi in setup, its Membership plan, its key once, k3.1-pro as Main, Start.
``/api/onboarding/subagents/preview``, ``/api/onboarding/complete`` (its atomic settings write) and
``POST /api/providers/test`` are the real handlers. A key this setup has not saved offers no Test, only the line that
says where it is tested. The draft's model-list read is the fixture's empty answer: the real one would ask Kimi with
the typed key. That key is synthetic and nothing leaves this process: any model lookup or request a Test made would be
recorded instead of made, the page may reach only 127.0.0.1, and a name resolution for any other host is refused and
recorded.

The optional AI/ML API cases close the module: its first run and its Settings editor answer from the controlled
fixture, and its stored named-only install runs on the real three above.
"""
from __future__ import annotations

import json
import os
import re
import socket
from pathlib import Path

import pytest
from tests._wizard_walk import past_quick_steps, step_order, walk

from ouroboros.kimi_code import BASE_URL as KIMI_URL
from ouroboros.kimi_payg import BASE_URL as KIMI_PAYG_URL
from ouroboros.provider_models import AIMLAPI_DIRECT_DEFAULTS, CONNECTIONS_KEY, DIRECT_PROVIDER_DEFAULTS
from ouroboros.test_evidence import diagnostic_directory
from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings, settings_page
from tests.test_connection_aware_defaults import HOME, WORK

pytestmark = [pytest.mark.ui_browser]
subscription_ui = setup_browser.subscription_ui
onboarding = setup_browser.onboarding
capture = setup_browser.capture
QUESTION = "Main is not set yet. Choose the key it uses: OpenAI · work or OpenAI · home."
SLOTS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
CORP = {"kind": "gigachat", "name": "corp", "credentials": "fixture-gigachat-credentials"}


def _open(ui, onboarding, monkeypatch, document=None, *, subscriptions=False, **environ):
    """The wizard on the real bootstrap of an install whose environment holds ``environ`` (fresh unless a
    ``document`` is stored); every preview answer is kept in ``ui["previews"]`` as ``(status, body)``. API keys only,
    unless ``subscriptions``: then the fixture's Codex account is connected and the engine snapshot serves it."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config as cfg
    from ouroboros.gateway import onboarding_host

    for key in (*SLOTS, CONNECTIONS_KEY, "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_SAFETY", "OUROBOROS_SUBAGENTS",
                "GIGACHAT_CREDENTIALS", "GIGACHAT_USER", "GIGACHAT_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    for key, value in environ.items():
        monkeypatch.setenv(key, value)
    if document is not None:
        onboarding.settings_path.write_text(json.dumps(document), encoding="utf-8")
    app = Starlette(routes=[Route("/api/onboarding/bootstrap", onboarding_host.api_onboarding_bootstrap)])
    app.state.drive_root = cfg.DATA_DIR
    with TestClient(app) as client:
        bootstrap = client.get("/api/onboarding/bootstrap").json()["bootstrap"]
    assert bootstrap["freshInstall"] is (document is None)
    ui["bootstrap"].clear()
    ui["bootstrap"].update(bootstrap)
    if subscriptions:
        from tests.test_onboarding_complete_endpoint import LIVE_SNAPSHOT
        onboarding.calls["snapshot_payload"] = {**LIVE_SNAPSHOT, "model_catalog": ui["fixture"]["catalog"]["items"]}
    else:
        ui["fixture"]["status"]["profiles"]["profiles"] = []  # API keys only: no subscription is connected
    ui["backend"].update(client=onboarding.client, preview_client=onboarding.client)
    ui["previews"] = previews = []
    page = ui["page"]
    page.on("response", lambda response: previews.append((response.status, response.json()))
            if response.url.endswith("/api/onboarding/subagents/preview") else None)
    page.goto(ui["url"] + "/onboarding")
    return page


def _models(page):
    page.click("#next-btn")
    page.wait_for_selector('[data-model-role="main"]')
    return page.locator('[data-model-role-group="main"]')


def _row(page, slot):
    return page.locator(f'[data-model-role-group="{slot}"]')


def _finish(ui, page):
    walk(page, "models", "summary")
    page.wait_for_selector(".summary-card")
    page.click("#next-btn")
    page.wait_for_url(ui["url"] + "/")
    return [body for path, body in ui["posts"] if path == "/api/onboarding/complete"][-1]


def _on(key, value):
    return bool(value) and all(entry.strip().startswith(f"{key}::") for entry in value.split(",") if entry.strip())


def _reviewers(ui, *, every=True):
    """The reviewers the last preview showed; ``every``: each preview of the draft was answered."""
    answers = ui["previews"] if every else ui["previews"][-1:]
    assert answers and all(status == 200 for status, _body in answers), ui["previews"]
    return [row["route"]["target_id"] for row in ui["previews"][-1][1]["available_subagents"]["items"]
            if row.get("review_eligible")]


def _runs_on(key, reviewers):
    """What the install runs after completion: its slots and reviewers on ``key``, whose credential resolves."""
    from ouroboros import config as cfg
    from ouroboros.llm_routing import resolve_target

    loaded = cfg.load_settings()
    marked = [row["route"]["target_id"] for row in json.loads(loaded["OUROBOROS_SUBAGENTS"])["items"]
              if row.get("review_eligible")]
    assert marked == reviewers and all(_on(key, target) for target in marked), (marked, reviewers)
    assert all({"api_key", "credentials"} & {k for k, v in resolve_target(target, loaded).items() if v} for target in marked)
    return loaded


@pytest.mark.parametrize(("environ", "document", "key"), [
    ({CONNECTIONS_KEY: json.dumps([WORK])}, None, "openai@work"),  # the reviewed case: one named key, no built-in
    ({"OPENAI_API_KEY": "fixture-built-in-key"}, None, "openai"),
    ({CONNECTIONS_KEY: json.dumps([WORK]), "OPENAI_API_KEY": "fixture-built-in-key"}, None, "openai"),  # built-in first
    ({}, {CONNECTIONS_KEY: [WORK]}, "openai@work"),  # control: the same key stored, not in the environment
    ({CONNECTIONS_KEY: json.dumps([CORP])}, None, "gigachat@corp"),  # a direct provider of its own defaults
    ({"GIGACHAT_CREDENTIALS": "fixture-gigachat-authorization"}, None, "gigachat"),
    ({"GIGACHAT_CREDENTIALS": "fixture-gigachat-authorization", CONNECTIONS_KEY: json.dumps([CORP])}, None, "gigachat"),
], ids=["env-named", "env-built-in", "env-built-in-first", "stored-named", "env-named-gigachat", "env-built-in-gigachat",
        "env-built-in-gigachat-first"])
def test_the_wizard_proposes_previews_and_saves_on_the_key_the_install_has(subscription_ui, onboarding, monkeypatch,
                                                                          environ, document, key):
    from playwright.sync_api import expect

    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, document, **environ)
    main = _models(page)
    expect(main.locator("select[data-model-role-source]")).to_have_value(f"api:{key}")
    for slot in ("main", "light", "fallback"):
        assert "no key" not in _row(page, slot).locator("[data-model-role-status]").first.inner_text()
    expect(page.locator("#next-btn")).to_be_enabled()
    capture(page, f"wizard-connection-defaults-{key.replace('@', '-')}-{'stored' if document else 'environment'}")
    body = _finish(ui, page)
    reviewers = _reviewers(ui)
    assert reviewers, ui["previews"][-1]
    assert all(_on(key, body[slot]) for slot in SLOTS), {slot: body[slot] for slot in SLOTS}
    kind = key.split("@")[0]
    assert onboarding.saved()["OUROBOROS_MODEL"] == DIRECT_PROVIDER_DEFAULTS[kind]["main"].replace(f"{kind}::", f"{key}::")
    loaded = _runs_on(key, reviewers)
    assert all(_on(key, loaded[slot]) for slot in SLOTS), {slot: loaded.get(slot) for slot in SLOTS}


def test_a_saved_blank_light_stays_blank_over_the_environment(subscription_ui, onboarding, monkeypatch):
    ui = subscription_ui
    stored = {"OPENAI_API_KEY": "fixture-stored-key-0001", "OUROBOROS_MODEL_LIGHT": ""}  # Light follows Main
    page = _open(ui, onboarding, monkeypatch, stored, OUROBOROS_MODEL_LIGHT="openai::env-light-model")
    _models(page)
    assert _row(page, "light").locator("[data-model-role-model]").input_value() == ""
    body = _finish(ui, page)
    assert body["OUROBOROS_MODEL_LIGHT"] == "" and _reviewers(ui)
    assert onboarding.saved()["OUROBOROS_MODEL_LIGHT"] == ""
    from ouroboros import config as cfg

    assert cfg.load_settings()["OUROBOROS_MODEL_LIGHT"] == ""


@pytest.mark.parametrize("stored", [False, True], ids=["environment", "stored"])
def test_several_named_keys_wait_for_the_owner_and_only_our_proposals_follow(subscription_ui, onboarding, monkeypatch,
                                                                            stored):
    """Neither the document nor a variable sets a model: every slot is the wizard's, also on an existing install."""
    from playwright.sync_api import expect

    ui = subscription_ui
    keys = {CONNECTIONS_KEY: [WORK, HOME]}
    page = (_open(ui, onboarding, monkeypatch, keys) if stored
            else _open(ui, onboarding, monkeypatch, **{CONNECTIONS_KEY: json.dumps(keys[CONNECTIONS_KEY])}))
    main = _models(page)
    status = main.locator("[data-model-role-status]")
    expect(status).to_have_text(QUESTION)
    expect(status).to_have_attribute("data-tone", "warn")
    expect(page.locator("#next-btn")).to_be_disabled()  # nothing is guessed: Main has no key yet
    for width in (1360, 390):
        page.set_viewport_size({"width": width, "height": 900})
        for scheme in ("light", "dark"):
            page.emulate_media(color_scheme=scheme)
            main.scroll_into_view_if_needed()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            capture(page, f"wizard-main-connection-choice-{'stored' if stored else 'env'}-{scheme}-{width}")
    page.set_viewport_size({"width": 1360, "height": 900})
    page.emulate_media(color_scheme="light")
    light = _row(page, "light").locator("[data-model-role-model]").input_value()

    # The owner's own Fallback stays theirs; Light, still the wizard's proposal, follows Main's key.
    fallback = _row(page, "fallback")
    fallback.locator("select[data-model-role-source]").first.select_option("api:openai@work")
    fallback.locator("[data-model-role-model]").first.fill("owner-fallback")
    main.locator("select[data-model-role-source]").select_option("api:openai@home")
    main.locator("[data-model-role-model]").fill("gpt-5.6-terra")
    main.locator("h4").click()
    expect(status).not_to_have_text(QUESTION)
    expect(page.locator("#next-btn")).to_be_enabled()
    expected = {"OUROBOROS_MODEL": "openai@home::gpt-5.6-terra", "OUROBOROS_MODEL_LIGHT": f"openai@home::{light}",
                "OUROBOROS_MODEL_FALLBACKS": "openai@work::owner-fallback"}
    body = _finish(ui, page)
    assert {slot: body[slot] for slot in SLOTS} == expected
    # Start saves the owner's Main and Fallback and leaves Light, still the wizard's proposal, unsaved, so it keeps
    # following Main's key (``gateway/onboarding._left_to_access``); the install runs all three as shown.
    assert {slot: onboarding.saved().get(slot) for slot in SLOTS} == {**expected, "OUROBOROS_MODEL_LIGHT": None}
    # Before the choice the preview has no key to mint reviewers on (503 no_available_subagents); after it, it does.
    loaded = _runs_on("openai@home", _reviewers(ui, every=False))
    assert {slot: loaded[slot] for slot in SLOTS} == expected


@pytest.mark.parametrize("case", ["environment-choice", "saved-all-blank"])
def test_an_operators_and_a_saved_choice_stay_while_the_wizards_own_slots_follow(subscription_ui, onboarding,
                                                                                monkeypatch, case):
    """A model an operator's variable sets and lanes the document saves blank are choices: Finish saves them as they
    are, while the slots neither sets still take the wizard's proposals, left unsaved so they keep following the key."""
    from ouroboros import config as cfg

    ui = subscription_ui
    unsaved = set()  # the wizard's own proposals Start leaves out of the document (``_left_to_access``)
    if case == "environment-choice":
        page = _open(ui, onboarding, monkeypatch, OPENAI_API_KEY="fixture-built-in-key",
                     OUROBOROS_MODEL_LIGHT="openai::owner-env-light")
        main = _models(page)
        expected = {"OUROBOROS_MODEL": DIRECT_PROVIDER_DEFAULTS["openai"]["main"],
                    "OUROBOROS_MODEL_LIGHT": "openai::owner-env-light",
                    "OUROBOROS_MODEL_FALLBACKS": DIRECT_PROVIDER_DEFAULTS["openai"]["fallback"]}
        unsaved = {"OUROBOROS_MODEL_FALLBACKS"}
    else:
        blanks = {key: "" for key in (*SLOTS, "OUROBOROS_MODEL_VISION", "OUROBOROS_MODEL_SAFETY",
                                      "OUROBOROS_MODEL_CONSCIOUSNESS")}
        page = _open(ui, onboarding, monkeypatch, {"OPENAI_API_KEY": "fixture-stored-key-0001", **blanks})
        main = _models(page)
        assert main.locator("[data-model-role-model]").input_value() == ""  # Main is asked for, nothing is put there
        main.locator("select[data-model-role-source]").select_option("api:openai")
        main.locator("[data-model-role-model]").fill("gpt-5.6-terra")
        main.locator("h4").click()
        expected = {"OUROBOROS_MODEL": "openai::gpt-5.6-terra", "OUROBOROS_MODEL_LIGHT": "",
                    "OUROBOROS_MODEL_FALLBACKS": ""}
    capture(page, f"wizard-kept-{case}")
    body = _finish(ui, page)
    assert {slot: body[slot] for slot in SLOTS} == expected
    assert {slot: onboarding.saved().get(slot) for slot in SLOTS} == {
        slot: None if slot in unsaved else value for slot, value in expected.items()}
    assert {slot: cfg.load_settings()[slot] for slot in SLOTS} == expected  # what the install runs
    if case == "saved-all-blank":
        assert onboarding.saved()["OUROBOROS_MODEL_VISION"] == ""


REVIEWER = {"subagent_id": "owner-reader", "recommended_use": "Owner's own reader.", "effort": "low",
            "review_eligible": True, "delivery": "packet", "route": {"kind": "api_model", "target_id": "openai::gpt-5.6-luna"}}
HELPER = {"subagent_id": "owner-helper", "recommended_use": "Owner's helper, turned off.", "enabled": False,
          "route": {"kind": "api_model", "target_id": "openai::gpt-5.6-sol"}}


@pytest.mark.parametrize("saved", [
    {"enabled": True, "items": [REVIEWER, HELPER]},  # a custom roster, row by row
    {"enabled": True, "items": []},  # explicitly empty
    {"enabled": False, "items": [REVIEWER]},  # Off
    None,  # never configured: the wizard's to generate
], ids=["custom", "empty", "off", "automatic"])
def test_a_reopened_wizard_keeps_the_saved_catalog_and_generates_only_an_automatic_one(subscription_ui, onboarding,
                                                                                      monkeypatch, saved):
    """Previews and Finish leave a catalog the install has exactly as saved; only an absent one is generated."""
    from ouroboros.configured_subagents import configured_subagents_dict as shown
    from ouroboros.configured_subagents import normalize_configured_subagents as parse
    from ouroboros.configured_subagents import serialize_configured_subagents as serialize

    def canonical(value):
        return shown(parse(value)[0])

    ui = subscription_ui
    stored = serialize(parse(saved)[0]) if saved else None
    document = {"OPENAI_API_KEY": "fixture-stored-key-0001", **({"OUROBOROS_SUBAGENTS": stored} if stored else {})}
    page = _open(ui, onboarding, monkeypatch, document)
    _models(page)
    capture(page, f"wizard-reopened-catalog-{'automatic' if saved is None else 'saved'}")
    body = _finish(ui, page)
    after = canonical(onboarding.saved()["OUROBOROS_SUBAGENTS"])
    if saved is not None:
        assert canonical(body["OUROBOROS_SUBAGENTS"]) == canonical(saved) == after
        assert onboarding.saved()["OUROBOROS_SUBAGENTS"] == stored  # byte for byte
    else:
        assert [row["route"]["target_id"] for row in after["items"] if row.get("review_eligible")] == _reviewers(ui)
        assert _reviewers(ui) and all(_on("openai", target) for target in _reviewers(ui))


def _quick_finish(ui, page, label):
    """Accounts → the Summary through the connected subscription's quick start, then Finish: ``(posted body, the
    error the wizard shows)``; the body is ``None`` when nothing was posted, the error ``""`` once it finished."""
    page.wait_for_selector("#quick-start-btn:not([hidden])")
    page.wait_for_function("() => !document.querySelector('#onboarding-access-retry')?.disabled")
    page.click("#quick-start-btn")
    past_quick_steps(page)  # Review & start passes Consciousness and Skills where offered, then Summary
    page.wait_for_selector(".summary-card")
    return _quick_finish_from_summary(ui, page, label)


def _quick_finish_from_summary(ui, page, label):
    capture(page, label)
    page.click("#next-btn")
    page.wait_for_function("(home) => location.href === home || document.querySelector('.wizard-error')?.textContent",
                           arg=ui["url"] + "/")
    error = "" if page.url == ui["url"] + "/" else page.locator(".wizard-error").inner_text()
    if error:
        capture(page, f"{label}-refused")
    posted = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    return (posted[-1] if posted else None), error


@pytest.mark.parametrize("saved", [
    {"enabled": True, "items": []},  # explicitly empty
    {"enabled": False, "items": []},  # Off
    {"enabled": True, "items": [HELPER]},  # rows, none marked Reviewer
], ids=["empty", "off", "unmarked"])
def test_a_connected_subscription_keeps_the_saved_catalog_through_preview_and_finish(subscription_ui, onboarding,
                                                                                    monkeypatch, saved):
    """Reopening setup with Codex connected: the subscription preset proposes reviewers, and a catalog the install
    saved is still shown and saved as it is. A fresh install's generated one gains them (the next test)."""
    from ouroboros.configured_subagents import configured_subagents_dict as shown
    from ouroboros.configured_subagents import normalize_configured_subagents as parse

    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, {"OPENAI_API_KEY": "fixture-openai-key-00001",
                                               "OUROBOROS_MODEL": "openai::gpt-5.6-terra",
                                               "OUROBOROS_SUBAGENTS": json.dumps(saved)}, subscriptions=True)
    label = f"wizard-subscription-saved-catalog-{'on' if saved['enabled'] else 'off'}-{len(saved['items'])}"
    body, error = _quick_finish(ui, page, label)
    if saved["items"]:
        # Rows and no reviewer: the wizard asks the owner to confirm the empty pool, and posts nothing until then.
        assert body is None and error.startswith("No row is marked Reviewer."), error
        assert onboarding.saved()["OUROBOROS_SUBAGENTS"] == json.dumps(saved)
        walk(page, "summary", "models")
        page.click('details[data-collapse="subagents"] > summary')
        page.check("[data-review-pool-allow-empty]")
        walk(page, "models", "summary")
        page.wait_for_selector(".summary-card")
        body, error = _quick_finish_from_summary(ui, page, f"{label}-confirmed")
    assert not error and body is not None, error
    previews = [answer["available_subagents"] for status, answer in ui["previews"] if status == 200]
    assert previews and all(catalog == shown(parse(saved)[0]) for catalog in previews), previews
    assert shown(parse(body["OUROBOROS_SUBAGENTS"])[0]) == shown(parse(saved)[0])
    assert shown(parse(onboarding.saved()["OUROBOROS_SUBAGENTS"])[0]) == shown(parse(saved)[0])


SAVED_MODELS = {"OUROBOROS_MODEL": "google/gemini-4-hydrogen", "OUROBOROS_MODEL_LIGHT": "",
                "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_MODEL_VISION": ""}


@pytest.mark.parametrize("document", [{**SAVED_MODELS, "OPENROUTER_API_KEY": "sk-or-v1-fixture-000001"}, SAVED_MODELS,
                                      None], ids=["saved-with-key", "saved-without-key", "fresh"])
def test_a_connected_subscription_proposes_only_the_model_slots_the_wizard_owns(subscription_ui, onboarding,
                                                                               monkeypatch, document):
    """The preview proposes the subscription's model only for the slots the wizard still owns — Main and Light on a
    fresh install, which takes the proposal; a saved slot, the shipped Main and a blank included, is never asked for
    and stays as saved. Without a key that serves the saved Main the wizard says so and writes nothing, rather than
    moving Main onto the subscription."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    assert SAVED_MODELS["OUROBOROS_MODEL"] == SETTINGS_DEFAULTS["OUROBOROS_MODEL"]  # the shipped Main, saved
    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, document, subscriptions=True)
    body, error = _quick_finish(ui, page, f"wizard-subscription-models-{'fresh' if document is None else 'saved'}"
                                          f"{'-key' if document and 'OPENROUTER_API_KEY' in document else ''}")
    proposed = [answer["model_settings"] for status, answer in ui["previews"] if status == 200]
    keyed = bool(document) and "OPENROUTER_API_KEY" in document  # Main has access: the wizard finishes on the saved slots
    # The request names the slots still its own (`propose_models`): a Main the document sets — the shipped default
    # included — is never asked for, so the subscription's Main comes back only where the wizard owns Main.
    owns_main = "OUROBOROS_MODEL" not in (document or {})
    assert owns_main is any(settings.get("OUROBOROS_MODEL") == "claudexor::codex=gpt-test" for settings in proposed)
    saved = onboarding.saved()
    if document is not None and not keyed:  # the saved Main has no key here: the wizard says so, writes nothing
        assert body is None and error.startswith("Main uses OpenRouter"), error
        # The assignments (Light among them) sit in the summary's own disclosure: open it as the owner does.
        assignments = page.locator(".summary-card [data-summary-assignments]")
        if assignments.get_attribute("open") is None:
            assignments.locator(":scope > summary").click()
        summary = page.locator(".summary-card").inner_text()
        assert "OpenRouter · google/gemini-4-hydrogen" in summary
        assert "Uses Main · OpenRouter · google/gemini-4-hydrogen" in summary  # Light: the saved blank
        assert saved == document
        return
    assert body is not None and not error, error
    if document is None:
        assert body["OUROBOROS_MODEL"] == saved["OUROBOROS_MODEL"] == "claudexor::codex=gpt-test"
        assert any(row.get("review_eligible") for row in json.loads(saved["OUROBOROS_SUBAGENTS"])["items"])
        return
    assert {key: body[key] for key in SAVED_MODELS} == SAVED_MODELS  # posted as saved, blanks included
    assert {key: saved[key] for key in SAVED_MODELS} == SAVED_MODELS


@pytest.mark.parametrize("main", ["openai::owner-saved-model", "openai::gpt-5.6-terra"])
def test_saved_main_with_a_missing_key_is_not_described_as_unset(subscription_ui, onboarding, monkeypatch, main):
    """A saved Main with an unavailable key stays chosen; two other keys are no automatic choice request."""
    document = {"OUROBOROS_MODEL": main, CONNECTIONS_KEY: [WORK, HOME]}
    page = _open(subscription_ui, onboarding, monkeypatch, document)
    row = _models(page)
    capture(page, "wizard-saved-main-missing-key-" + main.split("::")[1])
    assert row.locator('[data-model-role-model]').input_value() == main.split("::")[1]
    assert "Main is not set yet" not in row.inner_text()
    assert "This source has no key in Accounts." in row.inner_text()
    assert onboarding.saved() == document


# --- Kimi Code membership: the first start on its key alone ---

KIMI_KEY = "fixture-membership-key"
KIMI_SOURCE = re.compile(r"openai-compatible@kimi-code-[a-z0-9]{6}")  # a new key: its label's words and a suffix of its own
KIMI_TERMS = "https://www.kimi.com/code/docs/en/kimi-code/community-guidelines.html"
QUOTA_ONLY = "On a subscription alone its wakes use the subscription's quota between your messages."
KIMI_TEST_HINT = "Choose its model on the Models step. Test it after Start, in Settings → Accounts and keys."
DESKTOP, NARROW = {"width": 1189, "height": 789}, {"width": 390, "height": 844}


_LAYOUT = """() => ({viewport: [innerWidth, innerHeight], body: [document.body.clientWidth, document.body.scrollWidth],
    overflow: [...document.querySelectorAll('input, select, button, .connection-row, .settings-provider-card')]
        .filter(el => el.getBoundingClientRect().width && el.getBoundingClientRect().right > innerWidth + 1)
        .map(el => ({tag: el.tagName, text: el.textContent.trim().slice(0, 40), right: el.getBoundingClientRect().right})),
    // A card head's title keeps its own room: its text inside its box, no Add button over it.
    heads: [...document.querySelectorAll('.settings-provider-head')].filter(head => head.getBoundingClientRect().width)
        .flatMap(head => { const toggle = head.querySelector('.settings-provider-toggle'), t = toggle.getBoundingClientRect();
            return [...(toggle.scrollWidth > toggle.clientWidth + 1 ? ['title overflows'] : []),
                ...[...head.querySelectorAll(':scope > .btn')].map(b => [b.textContent.trim(), b.getBoundingClientRect()])
                    .filter(([, b]) => b.left < t.right && b.right > t.left && b.top < t.bottom && b.bottom > t.top)
                    .map(([text]) => `${text} over the title`)]; })})"""


def _frames(page, name, report, *, narrow_view=None, themes=("light", "dark")):
    """Screenshots of what is in view in each theme (and a narrow light one with ``narrow_view`` in view), with
    where anything spills past the viewport or over a card head's title kept beside them."""
    def shot(label, theme):
        page.evaluate("theme => document.documentElement.dataset.theme = theme", theme)
        setup_browser.capture(page, label)
        report["frames"][label] = page.evaluate(_LAYOUT)

    for theme in themes:
        shot(f"{name}-{theme}", theme)
    if narrow_view is not None:
        page.set_viewport_size(NARROW)
        narrow_view.scroll_into_view_if_needed()
        shot(f"{name}-narrow-light", "light")
        page.set_viewport_size(DESKTOP)
    page.evaluate("document.documentElement.dataset.theme = 'light'")


def _guarded(ui, onboarding, monkeypatch, **environ):
    """The fresh wizard with the real Provider Test handler and no way out of this process; returns its records."""
    from starlette.routing import Route

    from ouroboros.gateway import models
    from ouroboros.llm import LLMClient

    seen = {"looked_up": [], "external": [], "sends": [], "tested": []}
    resolve = socket.getaddrinfo

    def local_only(host, *args, **kwargs):
        if str(host) not in {"127.0.0.1", "localhost", "::1"}:
            seen["looked_up"].append(str(host))
            raise OSError(f"fixture: {host} is not reachable from this test")
        return resolve(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", local_only)
    monkeypatch.setattr(models, "_discover_provider_test_model", lambda *a, **k: seen["sends"].append(("list", a)) or "")
    monkeypatch.setattr(LLMClient, "probe_provider_readiness",
                        lambda self, *a, **k: seen["sends"].append(("model", a)) or {"ok": False, "error": "sent"})
    onboarding.client.app.router.routes.append(Route("/api/providers/test", models.api_provider_test, methods=["POST"]))

    def provider_test(route):
        request = route.request
        headers = {k: v for k, v in request.headers.items() if k.lower() == "content-type" or k.lower().startswith("x-ouroboros-")}
        response = onboarding.client.post("/api/providers/test", content=request.post_data_buffer, headers=headers)
        seen["tested"].append({"sent": request.post_data_json, "status": response.status_code, "answer": response.json()})
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    page = ui["page"]
    page.set_viewport_size(DESKTOP)
    page.route("**/api/providers/test", provider_test)
    page.route(re.compile(r"^(?!https?://127\.0\.0\.1[:/]).+"),
               lambda route: seen["external"].append(route.request.url) or route.abort())
    page = _open(ui, onboarding, monkeypatch, **environ)  # fresh: no settings.json; a provider only from ``environ``
    assert not onboarding.settings_path.exists()
    return page, seen


def _open_compatible_card(page):
    page.locator("[data-collapse='api-access'] > summary").click()
    toggle = page.locator('[data-provider-card="compatible"] [data-provider-toggle]')
    if toggle.get_attribute("aria-expanded") != "true":
        toggle.click()


def test_kimi_code_only_first_start_reaches_main_without_another_provider(subscription_ui, onboarding, monkeypatch):
    from playwright.sync_api import expect

    ui = subscription_ui
    report = {"frames": {}}
    page, seen = _guarded(ui, onboarding, monkeypatch)

    # Accounts: an empty first start has no way yet, so Continue waits; the compatible card adds the membership key.
    expect(page.locator("#next-btn")).to_be_disabled()
    report["empty_accounts"] = {"reason": page.locator(".wizard-error [role=status]").inner_text(),
                                "badge": page.locator('[data-collapse="api-access"] > summary .selection-badge').all_inner_texts()}
    _open_compatible_card(page)
    expect(page.locator("[data-connection-row][data-uid]")).to_have_count(0)  # no row to start from
    add = page.locator('[data-connection-add="openai-compatible"][data-connection-preset="kimi-code"]')
    expect(add).to_have_text("Add Kimi")  # one Kimi entry; the new row chooses its plan
    add.click()
    row = page.locator('[data-connection-row][data-profile="kimi-code"]')
    expect(row).to_have_count(1)
    base, key = row.locator('[data-connection-field="base_url"]'), row.locator('[data-connection-field="api_key"]')
    expect(key).to_be_focused()
    expect(row.locator("[data-kimi-plan]").get_by_role("button", name="Membership")).to_have_attribute("aria-pressed", "true")
    # Pay as you go turns the same new row into an Open Platform key of its own address and key type, and back.
    key.fill("typed-for-membership")
    row.locator("[data-kimi-plan]").get_by_role("button", name="Pay as you go").click()
    metered = page.locator('[data-connection-row][data-profile="kimi-payg"]')
    expect(metered).to_have_count(1)
    expect(row).to_have_count(0)
    expect(metered.locator("[data-connection-label]")).to_have_value("Kimi Open Platform")
    expect(metered.locator('[data-connection-field="base_url"]')).to_have_value(KIMI_PAYG_URL)
    expect(metered.locator('[data-connection-field="api_key"]')).to_have_value("")
    expect(metered.locator('[data-connection-field="api_key"]')).to_have_attribute("placeholder", "sk-...")
    expect(metered.get_by_role("button", name="Pay as you go")).to_be_focused()
    expect(page.locator(".wizard-error [role=status]")).to_have_text("Enter your Kimi Open Platform API key.")
    metered.scroll_into_view_if_needed()
    _frames(page, "accounts-kimi-pay-as-you-go", report)
    metered.get_by_role("button", name="Membership").click()
    expect(row).to_have_count(1)
    expect(metered).to_have_count(0)
    expect(row.locator("[data-connection-label]")).to_have_value("Kimi Code")
    expect(base).to_have_value(KIMI_URL)
    expect(base).not_to_be_editable()
    expect(key).to_have_value("")  # the key typed for one plan never goes to the other
    expect(key).to_have_attribute("placeholder", "sk-kimi-...")
    expect(row.get_by_role("link", name="Kimi Code Console")).to_be_visible()
    # One neutral fact on the card: Kimi's own terms, linked, with no instruction about what to turn off.
    profile_note = row.locator("[data-connection-profile-note]")
    expect(profile_note.get_by_role("link", name="official terms")).to_have_attribute("href", KIMI_TERMS)
    expect(profile_note).to_contain_text("personal interactive use only and exclude non-interactive automation")
    # A Test would need a model saved for a role on this key: the row says where it is tested instead of offering it.
    test_button, hint = row.locator("[data-connection-test]"), row.locator("[data-connection-test-hint]")
    expect(test_button).to_be_hidden()
    expect(hint).to_have_text(KIMI_TEST_HINT)
    # Without its key nothing goes anywhere: Continue waits and says why.
    expect(page.locator("#next-btn")).to_be_disabled()
    expect(page.locator(".wizard-error [role=status]")).to_have_text("Enter your Kimi Code membership key.")
    row.scroll_into_view_if_needed()
    _frames(page, "accounts-keyless", report)

    key.fill(KIMI_KEY)
    expect(page.locator("#next-btn")).to_be_enabled()
    expect(test_button).to_be_hidden()
    row.scroll_into_view_if_needed()
    _frames(page, "accounts", report, narrow_view=hint)

    # Models: the owner chooses Main on the membership key and types its model; no background warning stands beside it.
    page.click("#next-btn")
    main = page.locator('[data-model-role="main"]')
    source, model = main.locator("[data-model-role-source]"), main.locator("[data-model-role-model]")
    expect(main).to_be_visible()
    report["main_before_choice"] = {"source": source.input_value(), "model": model.input_value()}
    report["main_sources"] = main.locator("[data-model-role-source] option").evaluate_all(
        "nodes => nodes.map(n => ({value: n.value, label: n.textContent.trim()}))")
    sources = [option["value"].removeprefix("api:") for option in report["main_sources"]]
    [kimi_source] = [value for value in sources if KIMI_SOURCE.fullmatch(value)]  # no route left on an older key reaches it
    expect(page.locator("#compatible-model-source")).to_have_count(0)  # the address loader does not offer this key
    # Negative control, where the step offers OpenRouter without its key: a model on it is refused by name.
    if "api:openrouter" in [option["value"] for option in report["main_sources"]]:
        source.select_option("api:openrouter")
        model.fill("k3.1-pro")
        model.press("Escape")
        expect(page.locator("#next-btn")).to_be_disabled()
        report["typed_on_unkeyed_openrouter"] = page.locator(".wizard-error [role=status]").inner_text()
        assert "OpenRouter" in report["typed_on_unkeyed_openrouter"]
    source.select_option("api:" + kimi_source)
    model.fill("k3.1-pro")
    model.press("Escape")
    expect(page.locator("#next-btn")).to_be_enabled()
    expect(page.locator("body")).not_to_contain_text("personal interactive")
    expect(page.locator('[data-model-role-group="fallback"] [data-model-role]')).to_have_count(0)
    light = page.locator('[data-model-role="light"]')
    report["light_shown"] = ({"source": light.locator("[data-model-role-source]").input_value(),
                              "model": light.locator("[data-model-role-model]").input_value()} if light.count() else None)
    main.scroll_into_view_if_needed()
    _frames(page, "models-main", report, narrow_view=main)

    # Back and forth keeps the key, its fixed address, its profile and Main.
    page.click("#back-btn")
    expect(row).to_have_count(1)
    expect(row.locator('[data-connection-field="api_key"]')).to_have_value(KIMI_KEY)
    expect(row.locator('[data-connection-field="base_url"]')).not_to_be_editable()
    expect(row.locator("[data-connection-profile-note]")).to_be_visible()
    expect(hint).to_be_visible()
    expect(test_button).to_be_hidden()  # still not saved: the row is redrawn, its hint stays
    # And its plan stays open (a press would make another new key), and Show reads the typed key in place: none is saved.
    expect(row.locator("[data-kimi-plan]").get_by_role("button", name="Pay as you go")).to_be_enabled()
    row.locator(".secret-toggle").click()
    expect(row.locator(".settings-secret-value")).to_have_text(KIMI_KEY)
    row.locator(".secret-toggle").click()
    page.click("#next-btn")
    expect(source).to_have_value("api:" + kimi_source)  # the same name: Back and Continue keep the key
    expect(model).to_have_value("k3.1-pro")

    order = step_order(page)
    report["steps"] = order
    for index, step in enumerate(order[order.index("models") + 1:], start=order.index("models") + 2):
        page.click("#next-btn")
        expect(page.locator('.wizard-step[aria-current="step"]')).to_contain_text(str(index))
        if step == "consciousness":  # On stays the first-run default; a membership key alone is said as quota, like a subscription
            expect(page.locator('[data-consciousness-choice="on"]')).to_have_attribute("aria-pressed", "true")
            limits = page.locator("[data-consciousness-step]")
            expect(limits).to_contain_text(QUOTA_ONLY)
            expect(limits).not_to_contain_text("Subscription quota is separate")
            expect(page.locator("body")).not_to_contain_text("personal interactive")
            _frames(page, "consciousness-on", report, narrow_view=limits)
        if step == "budget":  # the membership key alone: no API limits asked, and how it waits is said
            api_budget = page.locator('[data-collapse="api-budget"]')
            expect(api_budget.locator("summary .selection-badge")).to_have_text("Optional with a membership key")
            assert api_budget.get_attribute("open") is None
            expect(page.locator(".panel-card", has_text="Kimi Code membership")).to_contain_text("you try again after the reset")
            expect(page.locator("#next-btn")).to_be_enabled()
        if step != "summary":
            setup_browser.capture(page, f"step-{step}-light")
    card = page.locator(".summary-card")
    expect(card).to_contain_text("Kimi Code · membership key · k3.1-pro")
    expect(card).not_to_contain_text("OpenRouter")
    expect(card).to_contain_text("Waits for you to try again after the reset")
    expect(card).not_to_contain_text("Total API budget")
    report["summary_choices"] = page.locator('[data-summary-part="choices"]').inner_text()
    report["summary_assignments"] = page.locator('[data-summary-part="assignments"]').text_content()
    _frames(page, "summary", report, narrow_view=card)

    with page.expect_response("**/api/onboarding/complete") as completion:
        page.click("#next-btn")
    assert completion.value.status == 200, completion.value.text()
    page.wait_for_url(ui["url"] + "/")
    sent = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"][-1]
    saved = onboarding.saved()
    fields = ("kind", "name", "label", "base_url", "api_key", "profile")
    for document in (sent, saved):
        rows = document["OUROBOROS_CONNECTIONS"]
        rows = json.loads(rows) if isinstance(rows, str) else rows
        assert [{field: entry.get(field) for field in fields} for entry in rows] == [{
            "kind": "openai-compatible", "name": kimi_source.partition("@")[2], "label": "Kimi Code", "base_url": KIMI_URL,
            "api_key": KIMI_KEY, "profile": "kimi-code"}]
        assert document["OUROBOROS_MODEL"] == kimi_source + "::k3.1-pro"
        assert document.get("OUROBOROS_MODEL_FALLBACKS", "") == ""
        assert not [k for k, v in document.items() if k.endswith(("_API_KEY", "_CREDENTIALS")) and str(v or "").strip()]
    routes = {k: saved[k] for k in saved if k.startswith(("OUROBOROS_MODEL", "USE_LOCAL"))}
    assert "openrouter" not in json.dumps(routes).lower()
    roster = saved.get("OUROBOROS_SUBAGENTS") or {}
    roster = json.loads(roster) if isinstance(roster, str) else roster
    report.update(saved_routes=routes, saved_reviewers=[item.get("route") for item in roster.get("items", [])],
                  saved_budget={k: saved.get(k) for k in ("TOTAL_BUDGET", "OUROBOROS_PER_TASK_COST_USD")},
                  saved_background={k: saved.get(k) for k in saved if "CONSCIOUSNESS" in k or k.startswith("OUROBOROS_PRESENCE")},
                  preview_answers=[[status, body.get("code", ""), str(body.get("error") or body.get("detail") or "")[:160]]
                                   for status, body in ui.get("previews", [])],
                  catalog_reads=[url for url in ui["reads"] if "/api/onboarding/model-catalog" in url],
                  compatible_model_reads=[path for path, _ in ui["posts"] if path == "/api/openai-compatible/models"],
                  provider_tests=seen["tested"], sends=seen["sends"], external=seen["external"], looked_up=seen["looked_up"])
    evidence = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if evidence:
        (Path(evidence) / "kimi-first-start.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    assert seen["sends"] == [] and seen["external"] == [] and seen["looked_up"] == []
    assert report["compatible_model_reads"] == []
    assert all(not facts["overflow"] and not facts["heads"] and facts["body"][1] <= facts["viewport"][0] + 1
               for facts in report["frames"].values()), report["frames"]


def test_an_ordinary_server_beside_a_kimi_code_key_keeps_the_address_loader(subscription_ui, onboarding, monkeypatch):
    """The plain Add key row stays an ordinary server: no profile, its own address, listed by the address loader;
    a key that bills by use beside the membership key keeps the allowance wording of paid access."""
    from playwright.sync_api import expect

    ui = subscription_ui
    page, seen = _guarded(ui, onboarding, monkeypatch)
    _open_compatible_card(page)
    page.locator('[data-connection-add="openai-compatible"]:not([data-connection-preset])').click()
    plain = page.locator("[data-connection-row][data-uid]").last
    expect(plain).not_to_have_attribute("data-profile", "kimi-code")
    expect(plain.locator("[data-connection-profile-note]")).to_have_count(0)
    expect(plain.locator("[data-connection-test-hint]")).to_have_count(0)
    expect(plain.locator("[data-connection-test]")).to_be_visible()
    plain.locator("[data-connection-label]").fill("Research server")
    plain.locator('[data-connection-field="base_url"]').fill("http://127.0.0.1:9/v1")
    expect(plain.locator('[data-connection-field="base_url"]')).to_be_editable()
    plain.locator('[data-connection-field="api_key"]').fill("b")
    page.locator('[data-connection-preset="kimi-code"]').click()
    page.locator('[data-connection-row][data-profile="kimi-code"] [data-connection-field="api_key"]').fill(KIMI_KEY)
    page.click("#next-btn")
    main = page.locator('[data-model-role="main"]')
    expect(main).to_be_visible()
    compatible = [value.removeprefix("api:") for value in main.locator("[data-model-role-source] option").evaluate_all(
        "nodes => nodes.map(n => n.value)") if value.startswith("api:openai-compatible@")]
    [kimi_source] = [value for value in compatible if KIMI_SOURCE.fullmatch(value)]
    assert len(compatible) == 2
    ordinary = [value for value in compatible if value != kimi_source]
    loader = page.locator("#compatible-model-source option").evaluate_all("nodes => nodes.map(n => n.value)")
    assert loader == ordinary
    main.locator("[data-model-role-source]").select_option("api:" + ordinary[0])
    main.locator("[data-model-role-model]").fill("same-model")
    main.locator("[data-model-role-source]").select_option("api:" + kimi_source)
    main.locator("[data-model-role-model]").fill("k3.1-pro")

    # Consciousness beside a key that bills by use: the paid wording, on the ordinary server's model and on Main's key.
    order = step_order(page)
    mind = page.locator('[data-model-role="consciousness"]')

    def walk(start, stop, button):
        for index in range(start, stop, 1 if button == "#next-btn" else -1):
            page.click(button)
            expect(page.locator('.wizard-step[aria-current="step"]')).to_contain_text(str(index + 1))

    models, step = order.index("models"), order.index("consciousness")
    mind.locator("[data-model-role-source]").select_option("api:" + ordinary[0])
    mind.locator("[data-model-role-model]").fill("same-model")
    mind.locator("[data-model-role-model]").press("Escape")
    walk(models + 1, step + 1, "#next-btn")
    expect(page.locator("[data-consciousness-choice]")).to_have_count(2)
    expect(page.locator("[data-consciousness-step]")).to_contain_text("Subscription quota is separate")
    expect(page.locator("[data-consciousness-step]")).not_to_contain_text(QUOTA_ONLY)
    setup_browser.capture(page, "consciousness-ordinary-model-light")
    walk(step - 1, models - 1, "#back-btn")
    mind.locator("[data-model-role-model]").fill("")  # an emptied model gives the role back to Main (model_roles.js)
    mind.locator("[data-model-role-model]").press("Escape")
    expect(mind.locator("[data-model-role-source]")).to_have_value("inherit")
    walk(models + 1, step + 1, "#next-btn")
    expect(page.locator("[data-consciousness-step]")).to_contain_text("Subscription quota is separate")
    assert seen["sends"] == [] and seen["external"] == [] and seen["looked_up"] == []


def test_a_launch_held_kimi_code_key_has_no_clear_and_a_replacement_is_dropped_by_keep_saved_key(subscription_ui,
                                                                                               onboarding, monkeypatch):
    """The launch's membership key cannot be removed and its row cannot go on without it: the field offers neither
    Remove nor Clear. A replacement typed over the mask, or erased, is dropped only by pressing Keep saved key, which
    shows exactly then; nothing is put back by leaving the field, and nothing is sent."""
    from playwright.sync_api import expect

    held = {"kind": "openai-compatible", "name": "kimi-code", "label": "Kimi Code", "profile": "kimi-code",
            "base_url": KIMI_URL, "api_key": KIMI_KEY}
    ui = subscription_ui
    page, seen = _guarded(ui, onboarding, monkeypatch, **{CONNECTIONS_KEY: json.dumps([held])})
    row = page.locator('[data-connection-row][data-profile="kimi-code"]')
    if not row.is_visible():
        _open_compatible_card(page)
    key, keep = row.locator('[data-connection-field="api_key"]'), row.locator("[data-connection-keep-saved]")
    note, reason, nxt = row.locator("[data-connection-launch]"), page.locator(".wizard-error [role=status]"), page.locator("#next-btn")
    status = row.locator("[data-connection-test-status]")
    expect(note).to_be_visible()
    expect(row.locator("[data-connection-remove]")).to_be_hidden()
    expect(row.locator(".secret-clear")).to_be_hidden()
    expect(row.locator(".secret-toggle")).to_be_visible()
    expect(keep).to_be_hidden()  # the stored key shows untouched: nothing to drop
    mask = key.input_value()
    assert mask and mask != KIMI_KEY
    expect(nxt).to_be_enabled()

    def field_box():  # the input's width, then its field row's width and height
        return key.evaluate("el => [el, ...Array(2).fill(el.closest('.secret-input-row'))].map((node, i) => "
                            "Math.round(node.getBoundingClientRect()[i < 2 ? 'width' : 'height']))")

    at_rest = field_box()
    assert at_rest[0] == at_rest[1] > 200, at_rest  # at a desktop width the key has a line of its own

    # Erased: no way on, and leaving the field changes nothing. Test sends nothing for an empty key.
    key.fill("")
    expect(nxt).to_be_disabled()
    expect(reason).to_have_text("Enter your Kimi Code membership key.")
    expect(keep).to_be_visible()
    assert field_box() == at_rest  # the button that came narrows nothing and moves nothing below it
    key.press("Tab")
    expect(key).to_have_value("")
    row.locator("[data-connection-test]").click()
    expect(status).to_contain_text("Not tested")
    report = {"frames": {}}
    row.scroll_into_view_if_needed()
    _frames(page, "wizard-kimi-launch-held-erased", report, narrow_view=note)
    row.locator(".secret-toggle").click()
    expect(key).to_have_value("")
    assert seen["sends"] == [] and seen["looked_up"] == []

    # One explicit press drops the edit: the stored mask shows, setup can go on, no request was made.
    keep.click()
    expect(key).to_have_value(mask)
    expect(keep).to_be_hidden()
    expect(nxt).to_be_enabled()
    assert seen["sends"] == [] and seen["looked_up"] == []

    # A replacement that was typed on purpose stays through leaving the field and another step; Keep saved key drops it.
    key.fill("fixture-replacement-key")
    key.press("Tab")
    expect(key).to_have_value("fixture-replacement-key")
    expect(keep).to_be_visible()
    expect(nxt).to_be_enabled()
    assert field_box() == at_rest
    row.locator(".secret-toggle").click()  # Show reads the typed replacement, over the whole width of the field
    shown = row.locator(".settings-secret-value")
    expect(shown).to_have_text("fixture-replacement-key")
    assert round(shown.bounding_box()["width"]) == at_rest[0]
    _frames(page, "wizard-kimi-launch-held-replacement-shown", report, narrow_view=note)
    row.locator(".secret-toggle").click()
    nxt.click()
    expect(page.locator('[data-model-role="main"]')).to_be_visible()
    page.click("#back-btn")
    expect(key).to_have_value("fixture-replacement-key")  # the draft's replacement, not a saved secret
    expect(keep).to_be_visible()
    keep.click()
    expect(key).to_have_value(mask)
    expect(keep).to_be_hidden()
    expect(row.locator(".secret-clear")).to_be_hidden()
    nxt.click()
    expect(page.locator('[data-model-role="main"]')).to_be_visible()
    page.click("#back-btn")
    expect(key).to_have_value(mask)
    expect(keep).to_be_hidden()
    others = page.evaluate("() => [...document.querySelectorAll('.secret-input-row')]"
                           ".filter(row => !row.closest('[data-profile=kimi-code]') && row.getBoundingClientRect().width)"
                           ".map(row => getComputedStyle(row).display)")
    assert others and set(others) == {"grid"}, others  # every other key field keeps its one-line layout
    key.fill("")
    note.evaluate("el => el.scrollIntoView({block: 'center'})")
    _frames(page, "wizard-kimi-launch-held-erased-final", report, narrow_view=note)
    assert all(not facts["overflow"] and facts["body"][1] <= facts["viewport"][0] + 1
               for facts in report["frames"].values()), report["frames"]
    assert seen["sends"] == [] and seen["external"] == [] and seen["looked_up"] == []


def _routing_notice_once(page):
    """Summary's AI/ML API routing note: visible, outside any disclosure, and the only one on the screen."""
    from playwright.sync_api import expect

    notice = page.locator("[data-routing-notice]")
    expect(notice).to_be_visible()
    expect(notice).to_contain_text("does not request zero data retention")
    assert notice.evaluate("el => !el.closest('details')")
    expect(page.get_by_text("does not request zero data retention").filter(visible=True)).to_have_count(1)
    expect(notice).to_be_in_viewport(ratio=1)
    return notice


def test_first_run_with_only_aimlapi(subscription_ui, tmp_path):
    """A first install with only an AI/ML API key can reach Start and save the route it saw."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui["page"]
    ui["fixture"]["status"]["profiles"]["profiles"] = []
    frames = diagnostic_directory(tmp_path / "frames", "aimlapi-only-setup", publish=True)
    key = "aimlapi-test-key-not-real"
    main = AIMLAPI_DIRECT_DEFAULTS["main"]
    light = AIMLAPI_DIRECT_DEFAULTS["light"]
    page.route("**/api/providers/test", lambda route: route.fulfill(json={"ok": True}))
    page.goto(ui["url"] + "/onboarding")
    for section in ("api-access", "more-providers"):
        page.locator(f'[data-collapse="{section}"] > summary').click()
    field = page.get_by_label("AI/ML API Key", exact=True)
    expect(field).to_be_visible()
    expect(page.locator("#aimlapi-key-help")).to_contain_text("does not request zero data retention")
    # The badges, the section's own and the outer Accounts one, follow the provider's answer about the typed key, and
    # its clearing at once.
    outer = page.locator('[data-collapse="api-access"] > summary .selection-badge')
    inner = page.locator('[data-collapse="more-providers"] > summary .selection-badge')
    expect(outer).to_have_text("Optional")
    expect(inner).to_have_text("Optional")
    field.fill(key)
    expect(inner).to_have_text("Optional")
    expect(outer).to_have_text("Optional")
    field.blur()
    expect(inner).to_have_text("Configured")
    expect(outer).to_have_text("Configured")
    field.fill("")
    expect(inner).to_have_text("Optional")
    expect(outer).to_have_text("Optional")
    field.fill(key)
    expect(inner).to_have_text("Configured")
    expect(outer).to_have_text("Configured")
    next_button = page.locator("#next-btn")
    expect(next_button).to_be_enabled()
    page.locator("#aimlapi-key-help").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.screenshot(path=str(frames / "01-accounts.png"), animations="disabled")
    next_button.click()

    for slot, route in (("main", main), ("light", light)):
        role = page.locator(f'[data-model-role="{slot}"]')
        expect(role.locator("[data-model-role-source]")).to_have_value("api:aimlapi")
        expect(role.locator("[data-model-role-model]")).to_have_value(route.partition("::")[2])
        # Its calls count by the price each reply states (``pricing.price_source``), never `Price unknown`.
        expect(role.locator("[data-model-role-status]")).to_contain_text("Counted when AI/ML API reports a price")
    expect(next_button).to_be_enabled()
    page.screenshot(path=str(frames / "02-models.png"), animations="disabled")
    walk(page, "models", "summary")
    summary = page.locator(".summary-card")
    key_row = summary.locator(".summary-kv").filter(has=page.locator('strong:text-is("AI/ML API")'))
    expect(key_row).to_contain_text("configured")
    expect(summary).to_contain_text(main.partition("::")[2])
    _routing_notice_once(page)
    page.screenshot(path=str(frames / "03-summary.png"), animations="disabled")
    next_button.click()
    page.wait_for_url(ui["url"] + "/")

    writes = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    assert len(writes) == 1
    assert (writes[0]["AIMLAPI_API_KEY"], writes[0]["OUROBOROS_MODEL"], writes[0]["OUROBOROS_MODEL_LIGHT"]) == (
        key, main, light)


def test_named_only_key_and_conditional_cost_on_both_screens(subscription_ui, onboarding, tmp_path, monkeypatch):
    """A stored install holding only a named AI/ML API key, through the real bootstrap, preview and save: the roles and
    the reviewer stay on that connection, and both groups the reply prices are named on both screens."""
    from playwright.sync_api import expect

    from ouroboros import config as cfg
    from ouroboros.pricing import spend_coverage
    from ouroboros.reviewer_slot_config import review_pool_rows

    for setting in cfg.SETTINGS_DEFAULTS:  # no operator key or choice joins the read
        monkeypatch.delenv(setting, raising=False)
    ui = subscription_ui
    row = {"kind": "aimlapi", "name": "team", "api_key": "fixture-key-not-real", "enabled": True}
    named = {slot: AIMLAPI_DIRECT_DEFAULTS[slot].replace("aimlapi::", "aimlapi@team::")
             for slot in ("main", "light", "fallback")}
    keys = dict(zip(named, SLOTS))
    frames = diagnostic_directory(tmp_path / "frames", "aimlapi-named", publish=True)
    page = _open(ui, onboarding, monkeypatch, {CONNECTIONS_KEY: [row], "OUROBOROS_WEBSEARCH_BACKEND": "ddgs"})
    # The bootstrap the real page derives from that document: the key is masked, every role is still a proposal.
    masked, = ui["bootstrap"]["initialState"]["connections"]
    assert masked["api_key"] != row["api_key"]
    _models(page)
    for slot, route in named.items():
        role = _row(page, slot)
        expect(role.locator("[data-model-role-source]")).to_have_value("api:aimlapi@team")
        expect(role.locator("[data-model-role-model]")).to_have_value(route.partition("::")[2])
    walk(page, "models", "budget")
    details = page.locator('[data-collapse="api-budget"]')
    if not details.evaluate("el => el.open"):
        details.locator("summary").click()
    expected = "Partly counted: all model roles, Agents (when AI/ML API reports a price)."
    expect(page.locator("#budget-gaps")).to_have_text(expected, timeout=30_000)
    priced = [{"name": name, "condition": "reported"} for name in ("all model roles", "Agents")]
    assert _reviewers(ui, every=False) == [named["main"]]  # the last preview was answered, its one reviewer on Main
    preview = ui["previews"][-1][1]
    assert (preview["known_spend_gaps"], preview["partly_counted_spend"]) == ([], priced)
    shown, = [item for item in preview["available_subagents"]["items"] if item.get("review_eligible")]
    page.locator("#budget-gaps").evaluate("el => el.scrollIntoView({block: 'center'})")
    page.screenshot(path=str(frames / "05-limits.png"), animations="disabled")
    walk(page, "budget", "summary")
    # The key's field and its note stay folded and empty in More options: Summary says the contract's note before Start.
    note, = [field["note"] for field in ui["bootstrap"]["contract"]["providerFields"]
             if field["settingKey"] == "AIMLAPI_API_KEY"]
    expect(_routing_notice_once(page)).to_have_text(note)
    page.screenshot(path=str(frames / "05b-summary.png"), animations="disabled")
    page.locator("#next-btn").click()
    page.wait_for_url(ui["url"] + "/")

    # Sent: the named routes, each still declared the wizard's own, beside the masked row.
    write, = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    assert {slot: write[key] for slot, key in keys.items()} == named
    assert set(SLOTS) <= set(write["propose_models"])
    assert write["OUROBOROS_CONNECTIONS"] == [masked]
    # Stored: the key and the switch as they were, Main and the roster; untouched Light and Fallbacks may follow access.
    saved = onboarding.saved()
    assert saved["OUROBOROS_CONNECTIONS"] == [row]
    assert saved["OUROBOROS_MODEL"] == named["main"]
    roster = json.loads(saved["OUROBOROS_SUBAGENTS"])
    reviewer, = [item for item in roster["items"] if item.get("review_eligible")]
    assert roster["enabled"] and reviewer.get("enabled", True)
    assert (reviewer["subagent_id"], reviewer["route"]) == (shown["subagent_id"], shown["route"])
    # What the next read binds: the roles, the reviewer's credential and the reviewer a review wave would seat.
    effective = _runs_on("aimlapi@team", [named["main"]])
    assert {slot: effective[key] for slot, key in keys.items()} == named
    assert [(seat.slot_id, seat.target_id) for seat in review_pool_rows(effective)] == [
        (reviewer["subagent_id"], named["main"])]
    # Costs reads those settings and that roster through the reader Settings' meta uses (gateway/settings.py).
    gaps, partial = spend_coverage(effective, roster, live=True)
    ui["settings"]["_meta"].update(known_spend_gaps=gaps, partly_counted_spend=partial)
    page.locator('[data-nav-page="dashboard"]:visible').first.click()
    page.locator('[data-dashboard-tab="costs"]').click()
    note = page.locator("#costs-gaps")
    expect(note).to_have_text(expected)
    note.evaluate("el => el.scrollIntoView({block: 'center'})")
    expect(note).to_be_visible()
    page.screenshot(path=str(frames / "06-costs.png"), animations="disabled")


def test_settings_explains_routing_before_a_key_is_saved(subscription_ui, tmp_path):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui["page"]
    page.goto(ui["url"])
    open_settings(page, "accounts").locator('[data-open-path="accounts/key/new"]').click()
    editor = settings_page(page, "accounts/key/new")
    editor.get_by_label("Provider", exact=True).select_option("aimlapi")
    note = editor.locator(".settings-card-note").filter(has_text="automatic routing")
    expect(note).to_be_visible()
    expect(note).to_contain_text("not its zero-retention route")
    expect(editor.locator('[data-connection-field="api_key"]')).to_have_attribute("type", "password")
    assert not ui["posts"]
    frames = diagnostic_directory(tmp_path / "frames", "aimlapi-settings", publish=True)
    page.screenshot(path=str(frames / "04-settings.png"), animations="disabled")

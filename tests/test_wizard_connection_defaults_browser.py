"""What setup proposes, previews and saves on the access an install has or is given (#2969), through the real page.

The page runs on the real bootstrap (``GET /api/onboarding/bootstrap``, the derivation the served page embeds), the real
preview and the real ``/api/onboarding/complete`` over a temp settings file. A newcomer's document is what the seven steps
saved when every step was left as it stood (``test_setup_four_steps.NEWCOMERS``, recorded from that page) and a sum for
each month. An install that has a key, saved or from its launch, opens on it; where setup ran before, only what this run
changed is sent. Every key here is a fixture and nothing is sent anywhere.
"""
from __future__ import annotations

import copy
import json
import re
import socket

import pytest
from tests._wizard_walk import press_step, skip_to_review

from ouroboros.kimi_code import BASE_URL as KIMI_URL
from ouroboros.provider_models import AIMLAPI_DIRECT_DEFAULTS, CONNECTIONS_KEY, DIRECT_PROVIDER_DEFAULTS
from ouroboros.test_evidence import diagnostic_directory
from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings, settings_page
from tests.test_connection_aware_defaults import HOME, WORK
from tests.test_setup_four_steps import NEWCOMERS, NO_LOCAL, ROLES

pytestmark = [pytest.mark.ui_browser]
subscription_ui = setup_browser.subscription_ui
onboarding = setup_browser.onboarding
capture = setup_browser.capture
SLOTS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")
CORP = {"kind": "gigachat", "name": "corp", "credentials": "fixture-gigachat-credentials"}
MONTH = "OUROBOROS_MONTHLY_BUDGET_USD"
IN, HELLO = "You\u2019re in.", "Hi, I\u2019m Ouroboros."


def _open(ui, onboarding, monkeypatch, document=None, *, subscriptions=False, ran=True, **environ):
    """The wizard on the real bootstrap of an install whose environment holds ``environ`` (fresh unless a
    ``document`` is stored; ``ran``: that install has run before); every preview answer is kept in ``ui["previews"]`` as ``(status, body)``. API keys only,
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
    if document is not None and ran:
        bootstrap["consciousnessOffer"].update(offered=False, enabled=True)  # an install that has run has a state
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


def _titled(page, words):
    from playwright.sync_api import expect

    expect(page.locator(".step-title:visible")).to_have_text(words)


def _start(ui, page):
    """To Review and Start, one press each: what was posted."""
    press_step(page, "summary")
    page.click("#next-btn")
    page.wait_for_url(ui["url"] + "/")
    [body] = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    return body


def _changed(before, onboarding):
    after = onboarding.saved()
    # The facts of the completion, and what the load of a document of this age writes by itself.
    return {key for key in {*before, *after} if before.get(key) != after.get(key)
            and not key.startswith("OUROBOROS_ONBOARDING_") and key != "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE"}


def _pick(page, provider):
    page.click('[data-turn="key"]')
    if page.locator("[data-provider]").inner_text().strip() != provider:
        page.click("[data-provider]")
        page.get_by_role("menuitemradio", name=provider, exact=True).click()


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


SIGN_IN = {  # what the person does on the first step; the plans sign in by one press each
    "openrouter-key": ("OpenRouter", {"openrouter-key": "OPENROUTER_API_KEY"}),
    "key-and-helper": ("OpenRouter", {"openrouter-key": "OPENROUTER_API_KEY"}),
    "openai-key": ("OpenAI", {"openai-key": "OPENAI_API_KEY"}),
    "provider-with-a-region": ("MiniMax", {"minimax-key": "MINIMAX_API_KEY", "minimax-region": "MINIMAX_REGION"}),
}


@pytest.mark.parametrize("case", NEWCOMERS)
def test_a_newcomer_sends_what_the_seven_steps_sent_and_a_month(subscription_ui, onboarding, monkeypatch, case):
    import tests.test_onboarding_complete_endpoint as home

    ui, (families, access, roles) = subscription_ui, NEWCOMERS[case]
    page = ui["page"]
    page.route("**/api/providers/test", lambda route: route.fulfill(json={"ok": True}))
    page.route("**/api/openai-compatible/models", lambda route: route.fulfill(json={"models": []}))
    local = {"status": "offline", "runtime_status": "ok"}

    def host_runs(route):
        if route.request.url.endswith("/start"):
            local.update(status="ready", model_path="/models/" + route.request.post_data_json["filename"])
        route.fulfill(json=local)

    page.route("**/api/local-model/**", host_runs)
    model = roles[0] if case.startswith("plan") else ""
    catalog = ui["fixture"]["catalog"]
    if model:
        catalog["items"] = [{**item, "value": model, "credential_profile_id": "codex-default"} if item.get("is_default") else item for item in catalog["items"]
                            if "codex" in json.dumps(item)]
    else:
        catalog.update(items=[], model_sources=[])
    ui["fixture"]["status"]["profiles"].update(profiles=[
        {"profile": {"profile_id": f"{family}-default", "harness_id": family, "enabled": True, "credential_kind": "config_dir_login"},
         "status": {"verification": "passed", "verification_source": "vendor", "availability": "available"},
         "identity": {"label": f"{family} account"}} for family in families],
        accountPools=[{"harness_id": family, "next_up": {"kind": "profile", "profileId": f"{family}-default"}} for family in families])
    snapshot = {**copy.deepcopy(home.LIVE_SNAPSHOT), "profiles": home._routed(*families),
                "harnesses": [row for row in home.LIVE_SNAPSHOT["harnesses"] if row["id"] in families]}
    monkeypatch.setattr(home, "LIVE_SNAPSHOT", snapshot)
    page = _open(ui, onboarding, monkeypatch, subscriptions=bool(families))
    _titled(page, HELLO)
    if model:
        page.click('[data-sign-in="codex"]')
    elif case == "own-server":
        page.click('[data-turn="local"]')
        page.click('[data-turn="server"]')
        page.fill('[data-form="url"]', access[CONNECTIONS_KEY][0]["base_url"])
        page.fill('[data-form="serverModel"]', "own-model")
        page.click('[data-use="server"]')
    elif case == "local-model":
        page.click('[data-turn="local"]')
        page.click('[data-get="qwen35-9b"]')
    else:
        provider, fields = SIGN_IN[case]
        _pick(page, provider)
        for field, key in fields.items():
            page.fill(f"#{field}", access[key])
        page.click('[data-use="key"]')
    _titled(page, IN)
    body = _start(ui, page)
    sent = {**NO_LOCAL, "OUROBOROS_CONNECTIONS": [], **access, **dict(zip(ROLES, roles))}
    if case == "own-server":  # a row of its own, named by the host instead of by hand
        [row] = body[CONNECTIONS_KEY]
        assert (row["kind"], row["base_url"], row["label"]) == ("openai-compatible", "http://127.0.0.1:9/v1", "127.0.0.1:9")
        sent.update({CONNECTIONS_KEY: [row], "OUROBOROS_MODEL": f"openai-compatible@{row['name']}::own-model"})
    assert {key: body.get(key) for key in sent} == sent
    assert (body[MONTH], body["consciousness"], body["subscriptionsConnected"]) == (200, True, bool(families))
    typed = {key for key in body if key.endswith(("_API_KEY", "_CREDENTIALS")) and body[key]}
    assert typed == {key for key in access if key.endswith("_API_KEY")}
    saved = onboarding.saved()
    assert saved["OUROBOROS_RUNTIME_MODE"] == "advanced" and saved[MONTH] == 200 and saved["OUROBOROS_BUDGET_TIMEZONE"]
    assert saved["OUROBOROS_MODEL"] == body["OUROBOROS_MODEL"] and saved["USE_LOCAL_MAIN"] is (case == "local-model")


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
def test_setup_opens_on_the_key_the_install_has_and_saves_it(subscription_ui, onboarding, monkeypatch, environ, document, key):
    from ouroboros import config as cfg

    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, document, **environ)
    _titled(page, IN)
    capture(page, f"wizard-connection-defaults-{key.replace('@', '-')}-{'stored' if document else 'environment'}")
    body = _start(ui, page)
    if document:  # nothing was changed here, so nothing is written; what runs follows the key as before
        assert not set(SLOTS) & set(body) and not _changed(document, onboarding)
        loaded = cfg.load_settings()
    else:
        kind = key.split("@")[0]
        assert onboarding.saved()["OUROBOROS_MODEL"] == DIRECT_PROVIDER_DEFAULTS[kind]["main"].replace(f"{kind}::", f"{key}::")
        assert all(_on(key, body[slot]) for slot in SLOTS), {slot: body[slot] for slot in SLOTS}
        loaded = _runs_on(key, _reviewers(ui))
    assert all(_on(key, loaded[slot]) for slot in SLOTS), {slot: loaded.get(slot) for slot in SLOTS}


def test_several_named_keys_choose_nothing_by_themselves(subscription_ui, onboarding, monkeypatch):
    """No model is named and no key is the only one: nobody is guessed, and another way in is open."""
    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, {CONNECTIONS_KEY: [WORK, HOME]})
    _titled(page, HELLO)
    assert page.locator(".wizard-step:not([disabled])").count() == 1


def test_an_operators_light_stays_beside_the_proposals(subscription_ui, onboarding, monkeypatch):
    from ouroboros import config as cfg

    ui = subscription_ui
    page = _open(ui, onboarding, monkeypatch, OPENAI_API_KEY="fixture-built-in-key", OUROBOROS_MODEL_LIGHT="openai::owner-env-light")
    _titled(page, IN)
    body = _start(ui, page)
    expected = {"OUROBOROS_MODEL": DIRECT_PROVIDER_DEFAULTS["openai"]["main"], "OUROBOROS_MODEL_LIGHT": "openai::owner-env-light",
                "OUROBOROS_MODEL_FALLBACKS": DIRECT_PROVIDER_DEFAULTS["openai"]["fallback"]}
    assert {slot: body[slot] for slot in SLOTS} == expected
    # Start leaves the wizard's own Fallbacks unsaved, so they keep following the key (``_left_to_access``).
    assert {slot: onboarding.saved().get(slot) for slot in SLOTS} == {**expected, "OUROBOROS_MODEL_FALLBACKS": None}
    assert {slot: cfg.load_settings()[slot] for slot in SLOTS} == expected


def test_lanes_saved_blank_stay_blank_when_main_is_chosen_here(subscription_ui, onboarding, monkeypatch):
    ui = subscription_ui
    blanks = {key: "" for key in ROLES}
    page = _open(ui, onboarding, monkeypatch, {"OPENAI_API_KEY": "fixture-stored-key-0001", **blanks})
    _titled(page, HELLO)  # Main is asked for, nothing is put there
    _pick(page, "OpenAI")
    assert page.locator("#openai-key").input_value() == "***set***"  # the saved key serves as it stands
    page.click('[data-use="key"]')
    _titled(page, IN)
    _start(ui, page)
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL"] == DIRECT_PROVIDER_DEFAULTS["openai"]["main"] and saved["OPENAI_API_KEY"] == "fixture-stored-key-0001"
    assert {key: saved[key] for key in ROLES[1:]} == {key: "" for key in ROLES[1:]}


REVIEWER = {"subagent_id": "owner-reader", "recommended_use": "Owner's own reader.", "effort": "low",
            "review_eligible": True, "delivery": "packet", "route": {"kind": "api_model", "target_id": "openai::gpt-5.6-luna"}}
HELPER = {"subagent_id": "owner-helper", "recommended_use": "Owner's helper, turned off.", "enabled": False,
          "route": {"kind": "api_model", "target_id": "openai::gpt-5.6-sol"}}


@pytest.mark.parametrize("subscriptions", [False, True], ids=["key-alone", "with-a-plan"])
@pytest.mark.parametrize("saved", [
    {"enabled": True, "items": [REVIEWER, HELPER]},  # a custom roster, row by row
    {"enabled": True, "items": []},  # explicitly empty
    {"enabled": False, "items": [REVIEWER]},  # Off
    {"enabled": True, "items": [HELPER]},  # rows, none marked Reviewer
    None,  # never configured: the runtime goes on proposing it
], ids=["custom", "empty", "off", "unmarked", "automatic"])
def test_a_second_run_without_an_edit_writes_nothing(subscription_ui, onboarding, monkeypatch, saved, subscriptions):
    """Whatever the saved list of helpers says, and whether a plan is signed in for them or not."""
    ui = subscription_ui
    document = {"OPENAI_API_KEY": "fixture-stored-key-0001", "OUROBOROS_MODEL": "openai::gpt-5.6-terra", "TOTAL_BUDGET": 0,
                **({"OUROBOROS_SUBAGENTS": json.dumps(saved)} if saved else {})}
    page = _open(ui, onboarding, monkeypatch, document, subscriptions=subscriptions)
    _titled(page, IN)
    _start(ui, page)
    assert not _changed(document, onboarding)


def test_a_settings_file_before_the_first_setup_gets_the_helpers_setup_shows(subscription_ui, onboarding, monkeypatch):
    """A language or a window chosen first writes a file. The list saved here is the preview's, so the first start makes
    none up by itself and has nothing to tell about it."""
    ui = subscription_ui
    document = {"OPENAI_API_KEY": "fixture-stored-key-0001"}
    page = _open(ui, onboarding, monkeypatch, document, ran=False)
    _titled(page, IN)
    _start(ui, page)
    assert _changed(document, onboarding) == {"OUROBOROS_SUBAGENTS", "OUROBOROS_SUBAGENT_PRESET_RECEIPT"}  # the list goes with its receipt
    assert _reviewers(ui) == [row["route"]["target_id"] for row in json.loads(onboarding.saved()["OUROBOROS_SUBAGENTS"])["items"]
                              if row.get("review_eligible")]


def test_one_sum_changed_changes_one_sum(subscription_ui, onboarding, monkeypatch):
    ui = subscription_ui
    document = {"OPENAI_API_KEY": "fixture-stored-key-0001", "TOTAL_BUDGET": 120.0}
    page = _open(ui, onboarding, monkeypatch, document)
    _titled(page, IN)
    press_step(page, "budget")
    page.fill('[data-limits-sum="all"]', "90")
    _start(ui, page)
    assert _changed(document, onboarding) == {"TOTAL_BUDGET"} and onboarding.saved()["TOTAL_BUDGET"] == 90


@pytest.mark.parametrize("main", ["openai::owner-saved-model", "google/gemini-4-hydrogen"])
def test_a_saved_main_that_lost_its_key_is_named_and_a_plan_takes_its_place(subscription_ui, onboarding, monkeypatch, main):
    """Nobody moves Main by himself: the page says who cannot think and stops there. The press on ChatGPT moves it, Review
    says who thought before, and the other roles stay as saved."""
    from playwright.sync_api import expect

    ui = subscription_ui
    document = {"OUROBOROS_MODEL": main, "OUROBOROS_MODEL_LIGHT": "", "OUROBOROS_MODEL_FALLBACKS": ""}
    page = _open(ui, onboarding, monkeypatch, document, subscriptions=True)
    _titled(page, "I can\u2019t think right now.")
    before = "OpenAI" if main.startswith("openai::") else "OpenRouter"
    expect(page.locator(".step-copy")).to_have_text(f"{before} is not connected here.")
    page.click("#next-btn")
    expect(page.locator(".wizard-error")).to_contain_text(before)
    assert onboarding.saved() == document
    page.click('[data-turn="home"]')
    page.click('[data-sign-in="codex"]')
    _titled(page, IN)
    skip_to_review(page)
    expect(page.locator(".review-row").first).to_contain_text(f"before: {before}")
    page.click("#next-btn")
    page.wait_for_url(ui["url"] + "/")
    saved = onboarding.saved()
    assert saved["OUROBOROS_MODEL"] == "claudexor::codex=gpt-test"
    assert (saved["OUROBOROS_MODEL_LIGHT"], saved["OUROBOROS_MODEL_FALLBACKS"]) == ("", "")


# --- Kimi Code membership: the first start on its key alone ---

KIMI_KEY = "fixture-membership-key"
KIMI_SOURCE = re.compile(r"openai-compatible@kimi-code-[a-z0-9]{6}")  # a new key: its label's words and a suffix of its own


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
    page.route("**/api/providers/test", provider_test)
    page.route(re.compile(r"^(?!https?://127\.0\.0\.1[:/]).+"),
               lambda route: seen["external"].append(route.request.url) or route.abort())
    page = _open(ui, onboarding, monkeypatch, **environ)  # fresh: no settings.json; a provider only from ``environ``
    assert not onboarding.settings_path.exists()
    return page, seen


def test_kimi_code_only_first_start_reaches_main_without_another_provider(subscription_ui, onboarding, monkeypatch):
    """The real Provider Test behind the button. The key typed for one plan never goes to the other, its address is fixed,
    and it alone finishes setup: its quota is what holds Consciousness, and nothing of another provider is saved."""
    from playwright.sync_api import expect

    ui = subscription_ui
    page, seen = _guarded(ui, onboarding, monkeypatch)
    _pick(page, "Kimi")
    plans = page.locator("[data-kimi-plan]")
    expect(plans.get_by_role("button", name="Membership")).to_have_attribute("aria-pressed", "true")
    key, use = page.locator('[data-form="kimiKey"]'), page.locator('[data-use="server"]')
    expect(use).to_be_disabled()
    key.fill("typed-for-membership")
    plans.get_by_role("button", name="Pay as you go").click()
    expect(key).to_have_value("")
    plans.get_by_role("button", name="Membership").click()
    key.fill(KIMI_KEY)
    page.fill('[data-form="kimiModel"]', "k3.1-pro")
    capture(page, "kimi-key")
    use.click()
    expect(use).to_have_text("Use it anyway")  # the scripted provider answers no test
    use.click()
    _titled(page, "Your key is saved.")
    press_step(page, "budget")
    expect(page.locator('[data-limits-row="life"]')).to_contain_text("When it ends, I wait until you tell me to go on.")
    body = _start(ui, page)
    saved = onboarding.saved()
    source = body["OUROBOROS_MODEL"].removesuffix("::k3.1-pro")
    assert KIMI_SOURCE.fullmatch(source), body["OUROBOROS_MODEL"]
    for document in (body, saved):
        rows = document[CONNECTIONS_KEY]
        [row] = json.loads(rows) if isinstance(rows, str) else rows
        assert {field: row.get(field) for field in ("kind", "name", "label", "base_url", "api_key", "profile")} == {
            "kind": "openai-compatible", "name": source.partition("@")[2], "label": "Kimi Code", "base_url": KIMI_URL,
            "api_key": KIMI_KEY, "profile": "kimi-code"}
        assert document["OUROBOROS_MODEL"] == f"{source}::k3.1-pro" and not document.get("OUROBOROS_MODEL_FALLBACKS")
        assert not [name for name, value in document.items() if name.endswith(("_API_KEY", "_CREDENTIALS")) and str(value or "").strip()]
    assert "openrouter" not in json.dumps({name: saved[name] for name in saved if name.startswith("OUROBOROS_MODEL")}).lower()
    assert seen["external"] == [] and seen["looked_up"] == []


def test_first_run_with_only_aimlapi_says_once_who_routes_it(subscription_ui, tmp_path):
    """A first install with only an AI/ML API key reaches Start, reads who chooses the provider, and saves the route."""
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui["page"]
    ui["fixture"]["status"]["profiles"]["profiles"] = []
    page.route("**/api/providers/test", lambda route: route.fulfill(json={"ok": True}))
    page.goto(ui["url"] + "/onboarding")
    _pick(page, "AI/ML API")
    page.fill("#aimlapi-key", "aimlapi-test-key-not-real")
    expect(page.locator(".sheet-body")).to_contain_text("does not request zero data retention")
    page.click('[data-use="key"]')
    _titled(page, IN)
    skip_to_review(page)
    notice = page.locator("[data-routing-notice]")
    expect(notice).to_contain_text("does not request zero data retention")
    expect(notice).to_be_in_viewport(ratio=1)
    page.screenshot(path=str(diagnostic_directory(tmp_path / "frames", "aimlapi-only-setup", publish=True) / "review.png"), animations="disabled")
    page.click("#next-btn")
    page.wait_for_url(ui["url"] + "/")
    [body] = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    assert (body["AIMLAPI_API_KEY"], body["OUROBOROS_MODEL"], body["OUROBOROS_MODEL_LIGHT"]) == (
        "aimlapi-test-key-not-real", AIMLAPI_DIRECT_DEFAULTS["main"], AIMLAPI_DIRECT_DEFAULTS["light"])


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

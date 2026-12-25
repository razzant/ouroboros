"""Settings › Agents Context round trip on the real page, with a synthetic Cursor account catalog."""
from __future__ import annotations

from urllib.parse import parse_qs, urlparse

import pytest

from tests._subscription_browser_shared import (
    capture_window_themes,
    open_agent,
    open_agents,
    role_ui as role_ui,
    roster_writes,
    saved_catalog,
    subscription_ui as subscription_ui,
)
from tests.settings_browser_helpers import press_editor_save, settings_page

pytestmark = [pytest.mark.ui_browser]

NEON = "gemini-4-neon"
PIN = "personal"


def _serve_cursor_contexts(ui, *, work_retry=False, owned_gap=False, work_only=False, old_engine=False, rare_level=False):
    levels = ("high", "xhigh")
    models = [{"id": f"{NEON}-{level}", "label": f"Gemini 4 Neon ({level})"} for level in levels]
    family = {"selector": f"family/{NEON}", "label": "Gemini 4 Neon", "effortLevels": list(levels),
              "members": [{"id": model["id"], "effort": level} for model, level in zip(models, levels)]}
    offers = [
        {"selector": f"context/{window}/{NEON}-{level}", "modelId": f"{NEON}-{level}",
         "nativeId": f"{NEON}[context={window},reasoning_effort={level}]",
         "context": window, "label": window.upper(), "effort": level}
        for window in ("300k", "1m") for level in levels if not (rare_level and window == "1m" and level == "xhigh")
    ]

    def session(**offers_field):
        return {"id": "cursor", "display_name": "Cursor", "enabled": True, "status": "ok", "model_families": "declared",
                "models": [{**model, "credential_profile_id": PIN} for model in models],
                "model_catalog": {"harnessId": "cursor", "partial": False, "accounts": [
                    {"credentialProfileId": PIN, "availability": "available", "problem": None,
                     "catalog": {"models": models, "modelFamilies": [family], **offers_field}}]}}

    status = ui["fixture"]["status"]
    status["harnesses"] = [session()]
    status["profiles"]["profiles"] = [{"profile": {"profile_id": PIN, "harness_id": "cursor", "enabled": True, "display_name": "Personal"},
        "status": {"verification": "passed", "availability": "available"}, "identity": {"label": "Personal"}}]
    status["quota"] = []
    if work_only:  # The service knows neither the Cursor program nor its accounts.
        status["harnesses"] = []
        status["profiles"]["profiles"] = []

    context_reads = []

    def context_url(url):
        parsed = urlparse(url)
        query = parse_qs(parsed.query)
        return (parsed.path == "/api/model-catalog" and query.get("harness_id") == ["cursor"]
                and query.get("contexts") == ["1"]
                and query.get("credential_profile_id") == (None if work_retry or work_only else [PIN]))

    def context_answer(route):
        context_reads.append(route.request.url)
        if owned_gap or (work_retry and len(context_reads) == 1):
            return route.fulfill(status=503, json={"error": "Fixture catalog unavailable."})
        undeclared = old_engine and len(context_reads) <= (2 if work_retry else 1)
        row = {**(session() if undeclared else session(modelContexts=offers)),
               "model_contexts": "undeclared" if undeclared else "declared"}
        if work_only or work_retry:
            row["context_account_scope"] = "work"
        if work_retry:
            if len(context_reads) == 2:  # HTTP 200, account discovery answered but its inventory did not.
                account = row["model_catalog"]["accounts"][0]
                account.update(availability="unknown", catalog=None,
                               problem={"code": "model_catalog_unavailable", "message": "Fixture catalog could not be read."})
                row["model_catalog"]["partial"] = True
                row["models"] = []
                return route.fulfill(json={"partial": True, "items": [], "model_sources": [], "errors": [], "session_catalog": row})
        return route.fulfill(json={"read_state": "ok", "items": [], "model_sources": [], "errors": [], "session_catalog": row})

    # Only the explicit read for the edited account offers windows. Passive/list reads use the existing fixture.
    ui["page"].route(context_url, context_answer)
    return context_reads


def test_cursor_reviewer_saves_and_reopens_a_context_window(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    _serve_cursor_contexts(ui)
    legacy = {"subagent_id": "review-neon", "recommended_use": "Review a change.", "access": "readonly",
              "review_eligible": True, "minted_from": "review_lane",
              "route": {"kind": "agent_session", "target_id": f"cursor={NEON}-xhigh", "credential_profile_id": PIN}}
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [legacy]}
    page = ui["page"]
    page.set_viewport_size({"width": 390, "height": 844})
    row = open_agent(ui, legacy["subagent_id"])
    window = row.get_by_test_id("agent-model-context")
    effort = row.get_by_test_id("agent-model-effort")
    model = row.locator('[data-subagent-field="model"]')
    expect(model).to_have_value(f"{NEON}-xhigh")
    expect(window).to_have_value("")
    window.select_option("1m")
    expect(effort).to_have_value("xhigh")  # A window change may not reset the existing level.
    effort.select_option("high")
    expect(window).to_have_value("1m")  # A level change may not choose the also-offered 300K or Default.
    expect(model).to_have_value(f"{NEON}-high")
    effort.select_option("xhigh")
    warning = row.locator("[data-subagent-context-note]")
    expect(warning).to_contain_text("can cost more")
    expect(warning).to_be_visible()
    assert not roster_writes(ui)
    assert row.evaluate("row => { const e = row.closest('[data-settings-page]'); "
                        "return e.clientWidth > 0 && e.scrollWidth <= e.clientWidth + 1; }"), "editor scrolls sideways"

    assert press_editor_save(page).startswith("Saved")
    exact = {**legacy, "route": {**legacy["route"], "target_id": f"cursor=context/1m/{NEON}-xhigh"}}
    assert saved_catalog(ui) == {"enabled": True, "items": [exact]}

    ui["errors"].watch(page)  # A real reload discards any cached editor draft; use the fixture's WebKit navigation scope.
    page.reload()
    row = open_agent(ui, legacy["subagent_id"], fresh=False)
    window = row.get_by_test_id("agent-model-context")
    expect(window.locator('option[value="300k"]')).to_have_text("300K")  # The fresh catalog has answered.
    expect(window).to_have_value("1m")
    expect(row.get_by_test_id("agent-model-effort")).to_have_value("xhigh")
    expect(row.locator('[data-subagent-field="review_eligible"]')).to_be_checked()

    model = row.locator('[data-subagent-field="model"]')
    expect(model).to_have_value(f"{NEON}-xhigh")
    model.fill("neon")
    page.locator(f'[role="listbox"]:visible [data-model-value="{NEON}-xhigh"]').click(timeout=5000)
    expect(model).to_have_value(f"{NEON}-xhigh")
    expect(window).to_have_value("1m")
    expect(row.get_by_test_id("agent-model-effort")).to_have_value("xhigh")
    # Force a real Save even when the reselected route is unchanged.
    description = "Review the staged change."
    row.locator('[data-subagent-field="recommended_use"]').fill(description)
    assert press_editor_save(page).startswith("Saved")
    edited = {**exact, "recommended_use": description}
    assert saved_catalog(ui) == {"enabled": True, "items": [edited]}

    ui["errors"].watch(page)
    page.reload()
    row = open_agent(ui, legacy["subagent_id"], fresh=False)
    window = row.get_by_test_id("agent-model-context")
    expect(window.locator('option[value="300k"]')).to_have_text("300K")
    expect(window).to_have_value("1m")
    expect(row.get_by_test_id("agent-model-effort")).to_have_value("xhigh")
    expect(row.locator('[data-subagent-field="review_eligible"]')).to_be_checked()

    window.select_option("")
    expect(window).to_have_value("")
    assert press_editor_save(page).startswith("Saved")
    assert roster_writes(ui) == [
        {"enabled": True, "items": [exact]}, {"enabled": True, "items": [edited]},
        {"enabled": True, "items": [{**legacy, "recommended_use": description}]},
    ]


def test_cursor_model_clears_a_pasted_incomplete_context_selector(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    _serve_cursor_contexts(ui)
    saved = {"subagent_id": "paste-reviewer", "recommended_use": "Review a change.", "review_eligible": True,
             "route": {"kind": "agent_session", "target_id": f"cursor=context/1m/{NEON}-xhigh", "credential_profile_id": PIN}}
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [saved]}
    row = open_agent(ui, saved["subagent_id"])
    model = row.locator('[data-subagent-field="model"]')
    expect(model).to_have_value(f"{NEON}-xhigh")
    model.fill("context/1m")
    model.fill("")
    expect(model).to_have_value("")
    assert press_editor_save(ui["page"]).startswith("Saved")
    assert saved_catalog(ui)["items"][0]["route"] == {**saved["route"], "target_id": "cursor"}


def test_cursor_retry_before_a_model_is_chosen(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    ui["settings"]["_meta"]["setup_contract"]["nativeSessionAccountScope"] = "work"
    reads = _serve_cursor_contexts(ui, work_retry=True, old_engine=True)
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "agent",
        "recommended_use": "Read the code.", "route": {"kind": "api_model", "target_id": "openai::gpt-test"}}]}
    row = open_agent(ui, "agent")
    row.locator('[data-subagent-field="route"]').select_option("session:cursor")
    model = row.locator('[data-subagent-field="model"]')
    again = row.get_by_role("button", name="Read context windows again")
    facet = row.locator("[data-subagent-context-facet]")
    note = facet.locator("[data-subagent-context-note]")
    for count, state in ((1, "unread"), (2, "undeclared")):
        expect(model).to_have_value("")
        expect(facet).to_have_attribute("data-state", state)
        expect(note).to_contain_text("Cursor’s model list could not be read now.")
        if state == "undeclared":
            expect(note).to_contain_text("update the work engine to Claudexor 6.8.0")
        expect(again).to_be_visible()
        expect(again).to_be_enabled()
        expect(row.locator("[data-subagent-context-facet] > label")).to_have_text("Context", use_inner_text=True)
        expect(row.get_by_test_id("agent-model-context")).to_be_hidden()
        assert len(reads) == count
        again.click()
    expect(row.locator("[data-subagent-context-facet]")).to_be_hidden()  # the read landed; choose a model first
    expect(model).to_have_value("")
    model.press("ArrowDown")
    ui["page"].locator(f'[role="listbox"]:visible [data-model-value="{NEON}-xhigh"]').click()
    expect(row.get_by_test_id("agent-model-context").locator('option[value="1m"]')).to_have_text("1M")
    assert len(reads) == 3 and not roster_writes(ui)


def test_managed_cursor_can_first_be_selected_without_service_cursor(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    ui["settings"]["_meta"]["setup_contract"]["nativeSessionAccountScope"] = "work"
    reads = _serve_cursor_contexts(ui, work_only=True)
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "existing",
        "recommended_use": "Read the code.", "route": {"kind": "api_model", "target_id": "openai::gpt-test"}}]}
    page = open_agents(ui)
    page.set_viewport_size({"width": 1260, "height": 900})
    settings_page(page, "agents").locator("[data-subagent-add]").click()
    row = settings_page(page, "agents/new").locator("[data-subagent-row]")
    source = row.locator('[data-subagent-field="route"]')
    expect(source.locator('option[value="session:cursor"]')).to_have_text("Cursor (agent) · not checked")
    assert not reads
    source.select_option("session:cursor")
    account = row.locator('[data-subagent-field="account"]')
    expect(account.locator("option")).to_have_text(["Automatic rotation", "personal (pinned)"])
    expect(row.locator("[data-subagent-status]")).to_have_text("Agent session · live availability not checked")
    row.locator('[data-subagent-field="review_eligible"]').check()
    model = row.locator('[data-subagent-field="model"]')
    model.press("ArrowDown")
    page.locator(f'[role="listbox"]:visible [data-model-value="{NEON}-xhigh"]').click()
    window = row.get_by_test_id("agent-model-context")
    expect(window.locator('option[value="1m"]')).to_have_text("1M")
    window.select_option("1m")
    expect(row.get_by_test_id("agent-model-effort")).to_have_value("xhigh")
    capture_window_themes(page, "managed-new-cursor-1m", row.locator("[data-subagent-context-note]"))
    assert len(reads) == 1 and not roster_writes(ui)
    assert not any(parse_qs(urlparse(url).query).get("harness_id") == ["cursor"]
                   for url in ui["reads"] if urlparse(url).path == "/api/model-catalog"), "no ordinary service Cursor inventory reads"


def test_cursor_old_engine_explains_why_context_is_not_selectable(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    ui["settings"]["_meta"]["setup_contract"]["nativeSessionAccountScope"] = "owned"
    reads = _serve_cursor_contexts(ui, old_engine=True)
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "old-cursor",
        "recommended_use": "Read the code.", "route": {"kind": "agent_session", "target_id": f"cursor={NEON}-xhigh",
                                                       "credential_profile_id": PIN}}]}
    page = ui["page"]
    page.set_viewport_size({"width": 390, "height": 844})
    row = open_agent(ui, "old-cursor")
    facet = row.locator("[data-subagent-context-facet]")
    expect(facet).to_have_attribute("data-state", "undeclared")
    expect(facet.locator("label")).to_have_text("Context", use_inner_text=True)
    expect(facet.get_by_test_id("agent-model-context")).to_be_hidden()
    note = facet.locator("[data-subagent-context-note]")
    expect(note).to_contain_text("Claudexor 6.8.0")
    expect(note).to_contain_text("For the built-in engine, use an Ouroboros update that includes it.")
    again = facet.get_by_role("button", name="Read context windows again")
    expect(again).to_be_visible()
    expect(again).to_be_enabled()
    capture_window_themes(page, "cursor-old-engine", note)
    assert len(reads) == 1
    again.click()
    expect(facet.get_by_test_id("agent-model-context").locator('option[value="1m"]')).to_have_text("1M")
    assert len(reads) == 2
    assert not roster_writes(ui)


def test_cursor_window_with_one_level_requires_an_explicit_effort_change(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    _serve_cursor_contexts(ui, rare_level=True)
    legacy = {"subagent_id": "rare-cursor", "recommended_use": "Review a change.", "review_eligible": True,
              "route": {"kind": "agent_session", "target_id": f"cursor={NEON}-xhigh", "credential_profile_id": PIN}}
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [legacy]}
    page = ui["page"]
    page.set_viewport_size({"width": 390, "height": 844})
    row = open_agent(ui, legacy["subagent_id"])
    window = row.get_by_test_id("agent-model-context")
    effort = row.get_by_test_id("agent-model-effort")
    model = row.locator('[data-subagent-field="model"]')
    window.select_option("1m")
    expect(window).to_have_value("1m")
    expect(effort).to_have_value("")
    expect(model).to_have_value(f"{NEON}-xhigh")
    note = row.locator("[data-subagent-context-note]")
    expect(note).to_have_text("1M is unavailable at X-High. Choose another reasoning effort or Default.")
    capture_window_themes(page, "cursor-one-level", note)
    assert not roster_writes(ui)
    effort.select_option("high")
    expect(window).to_have_value("1m")
    expect(model).to_have_value(f"{NEON}-high")
    assert press_editor_save(page).startswith("Saved")
    assert saved_catalog(ui)["items"][0]["route"] == {**legacy["route"], "target_id": f"cursor=context/1m/{NEON}-high"}


def test_cursor_owned_editor_keeps_ordinary_choices_when_windows_fail(role_ui):
    from playwright.sync_api import expect

    ui = role_ui
    ui["settings"]["_meta"]["setup_contract"]["nativeSessionAccountScope"] = "owned"
    reads = _serve_cursor_contexts(ui, owned_gap=True)
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "owned-cursor",
        "recommended_use": "Read the code.", "route": {"kind": "agent_session", "target_id": f"cursor={NEON}-high",
                                                       "credential_profile_id": PIN}}]}
    row = open_agent(ui, "owned-cursor")
    model = row.locator('[data-subagent-field="model"]')
    account = row.locator('[data-subagent-field="account"]')
    expect(account).to_have_value(PIN)
    expect(account.locator(f'option[value="{PIN}"]')).to_contain_text("Personal")
    note = row.locator("[data-subagent-context-note]")
    expect(note).to_have_text("Cursor’s context windows could not be read now.")
    model.fill("")
    expect(model).to_have_value("")
    expect(row.locator("[data-subagent-context-facet]")).to_be_hidden()
    model.press("ArrowDown")
    ui["page"].locator(f'[role="listbox"]:visible [data-model-value="{NEON}-xhigh"]').click()
    expect(model).to_have_value(f"{NEON}-xhigh")
    expect(note).to_have_text("Cursor’s context windows could not be read now.")
    again = row.get_by_role("button", name="Read context windows again")
    expect(again).to_be_visible()
    expect(again).to_be_enabled()
    assert len(reads) == 1 and not roster_writes(ui)


def test_setup_cursor_work_roster_keeps_manual_choices_without_service_catalog(subscription_ui):
    from playwright.sync_api import expect

    ui, pin = subscription_ui, "work-only"
    ui["bootstrap"]["contract"]["nativeSessionAccountScope"] = "work"
    ui["fixture"]["preview"]["available_subagents"]["items"] = [{"subagent_id": "managed-reviewer",
        "recommended_use": "Review a change.", "review_eligible": True,
        "route": {"kind": "agent_session", "target_id": f"cursor={NEON}-xhigh", "credential_profile_id": pin}}]
    status = ui["fixture"]["status"]  # keep the fixture's connected Codex for Main
    cursor, = (item for item in status["harnesses"] if item["id"] == "cursor")
    cursor.update(enabled=False, status="error", models=[{"id": "service-only-model", "credential_profile_id": pin}])
    status["profiles"]["profiles"].append({"profile": {"profile_id": pin, "display_name": "Service same-ID account",
        "harness_id": "cursor", "enabled": True}, "status": {"verification": "passed"}})
    page = ui["page"]
    page.goto(ui["url"] + "/onboarding")
    page.locator("#next-btn").click()
    page.locator('[data-collapse="subagents"] > summary').click()
    reviewer = page.locator("[data-subagent-row]").first
    source = reviewer.locator('[data-subagent-field="route"]')
    expect(source).to_have_value("session:cursor")
    expect(source.locator('option[value="session:cursor"]')).to_be_enabled()
    expect(reviewer.locator("[data-subagent-status]")).to_have_text("Not checked")
    account = reviewer.locator('[data-subagent-field="account"]')
    expect(account).to_have_value(pin)
    expect(account.locator("option")).to_have_text(["Automatic rotation", f"{pin} (not checked)"])
    model = reviewer.locator('[data-subagent-field="model"]')
    expect(model).to_have_value(f"{NEON}-xhigh")
    model.fill("")  # no filter: a service-only option would be visible here
    model.press("ArrowDown")
    chooser = page.locator('[role="listbox"]:visible')
    expect(chooser).to_be_visible()
    expect(chooser.locator('[data-model-value]')).to_have_text(["Engine default model"])
    model.press("Escape")
    model.fill("manual-work-model")
    expect(model).to_have_value("manual-work-model")
    expect(reviewer.locator("[data-subagent-context-facet]")).to_have_count(0)
    assert not any(parse_qs(urlparse(url).query).get("harness_id") == ["cursor"]
                   for url in ui["reads"] if urlparse(url).path == "/api/model-catalog")


def test_managed_cursor_editor_uses_the_work_catalog_for_all_choices(role_ui):
    from playwright.sync_api import expect

    ui, same, service, work = role_ui, "same-id", "service-only", "work-only"
    ui["settings"]["_meta"]["setup_contract"]["nativeSessionAccountScope"] = "work"
    model_id = f"{NEON}-xhigh"
    legacy = {"subagent_id": "managed-cursor", "recommended_use": "Review a managed change.",
              "review_eligible": True, "access": "readonly", "route": {"kind": "agent_session",
              "target_id": f"cursor={model_id}", "credential_profile_id": same}}
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [legacy]}
    status = ui["fixture"]["status"]
    status["profiles"]["profiles"] = [
        {"profile": {"profile_id": pin, "display_name": label, "harness_id": "cursor", "enabled": True},
         "status": {"verification": "passed", "availability": "available"}}
        for pin, label in [(same, "Service same-ID account"), (service, "Service-only account")]
    ]
    status["harnesses"] = [{"id": "cursor", "display_name": "Cursor", "enabled": True, "status": "ok", "models": [
        {"id": model_id, "label": "Service same-ID model", "credential_profile_id": same},
        {"id": f"{model_id}-service", "label": "Service-only model", "credential_profile_id": service},
    ]}]
    status["quota"] = []

    def work_account(pin):
        models = [{"id": model_id, "label": f"Work model on {pin}"}]
        contexts = [{"selector": f"context/{size}/{model_id}", "modelId": model_id,
                     "nativeId": f"{NEON}[context={size},reasoning_effort=xhigh]", "context": size,
                     "label": size.upper(), "effort": "xhigh"}
                    for size in (("300k",) if pin == same else ("300k", "1m"))]
        return {"credentialProfileId": pin, "availability": "available", "problem": None,
                "catalog": {"models": models, "modelContexts": contexts}}

    reads, first_gap, fail_pin = [], True, True

    def params(url):
        return parse_qs(urlparse(url).query)

    def context_read(route):
        pin = params(route.request.url).get("credential_profile_id", [""])[0]
        reads.append(pin)
        if first_gap:  # No parseable catalog, hence no work/owned marker at all.
            return route.fulfill(json={})
        session = {"id": "cursor", "context_account_scope": "work", "model_contexts": "declared", "models": []}
        errors = []
        if pin not in ("", same, work) or (pin == work and fail_pin):
            session["models_error"] = "model_account_unavailable"
            errors.append({"code": "model_account_unavailable", "error": "Work account could not be read."})
        else:
            accounts = [work_account(key) for key in ([pin] if pin else [same, work])]
            session["model_catalog"] = {"harnessId": "cursor", "partial": False, "accounts": accounts}
            session["models"] = [{**item, "credential_profile_id": account["credentialProfileId"]}
                                 for account in accounts for item in account["catalog"]["models"]]
        return route.fulfill(json={"items": [], "model_sources": [], "errors": errors, "session_catalog": session})

    page = ui["page"]
    page.route(lambda url: urlparse(url).path == "/api/model-catalog" and params(url).get("harness_id") == ["cursor"]
               and params(url).get("contexts") == ["1"], context_read)
    row = open_agent(ui, legacy["subagent_id"])
    account = row.locator('[data-subagent-field="account"]')
    window = row.get_by_test_id("agent-model-context")
    model = row.locator('[data-subagent-field="model"]')
    note = row.locator("[data-subagent-context-note]")
    again = row.get_by_role("button", name="Read context windows again")
    expect(note).to_contain_text("could not be read now")
    expect(note).to_contain_text("choose Automatic rotation")
    expect(account).to_have_value(same)
    expect(account.locator("option")).to_have_count(2)  # Auto and the saved pin, not the service roster.
    expect(account.locator(f'option[value="{same}"]')).not_to_contain_text("Service same-ID account")
    expect(model).to_have_value(model_id)
    assert set(reads) == {same}

    first_gap = False
    again.click()
    expect(note).to_contain_text("choose Automatic rotation")
    expect(account.locator("option")).to_have_text(["Automatic rotation", "same-id (pinned)"])
    expect(window.locator('option[value="300k"]')).to_have_text("300K")
    assert set(reads) == {same}  # A pinned opening or retry never enumerates all accounts in the background.
    model.press("ArrowDown")
    options = page.locator('[role="listbox"]:visible [role="option"]')
    expect(options).to_have_text(["Work model on same-id"])
    model.press("Escape")

    account.select_option("")
    expect(account.locator("option")).to_have_text(["Automatic rotation", "same-id (pinned)", "work-only (pinned)"])
    expect(window.locator("option")).to_have_text(["Default", "300K"])  # Intersection, despite the nonmatching service roster.
    account.select_option(work)
    expect(note).to_contain_text("could not be read now")
    expect(account).to_have_value(work)
    expect(account.locator(f'option[value="{service}"]')).to_have_count(0)
    expect(window.locator('option[value="1m"]')).to_have_count(0)

    fail_pin = False
    again.click()
    expect(window.locator('option[value="1m"]')).to_have_text("1M")
    model.press("ArrowDown")
    expect(options).to_have_text(["Work model on work-only"])
    model.press("Escape")
    window.select_option("1m")
    assert not roster_writes(ui)  # The discovery through Auto did not save or discard the original pin.
    assert press_editor_save(page).startswith("Saved")
    saved = {**legacy, "route": {**legacy["route"], "target_id": f"cursor=context/1m/{model_id}",
                                 "credential_profile_id": work}}
    assert roster_writes(ui) == [{"enabled": True, "items": [saved]}]

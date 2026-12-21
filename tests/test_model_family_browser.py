"""Settings › Agents in a real page: an Antigravity row picks Claudexor's ``family/<key>`` model and keeps the
effort control it already has (owner decision 2026-12-03). The account catalog is the synthetic engine answer in
``web/tests/fixtures/model_families_catalog.json``; nothing reaches an engine, an account or a provider."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from tests import test_subscription_role_routes_browser as roles

pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui
CATALOG = json.loads((Path(__file__).resolve().parents[1] / "web/tests/fixtures/model_families_catalog.json")
                     .read_text(encoding="utf-8"))
LEGACY = "agy=gemini-4-neon-high"
FAMILY = "family/gemini-4-neon"
# A family's Not checked names what ends it (web/modules/subagent_status_primitives.js REREAD).
SOME_UNREAD = f"{FAMILY}: some accounts' lists are not read yet · reopen this page to read again"


def _catalog_text(form, expected):
    """A visible editor can still be waiting for this row's own model catalog."""
    from playwright.sync_api import expect

    expect(form).to_contain_text(expected, use_inner_text=True)
    text = form.inner_text()
    assert expected in text, text
    return text


def _serve(ui, *, families=True, declaration=None):
    """An agy program whose two accounts list their models (and, on a newer engine, their families)."""
    _serve_program(ui, "agy", "Antigravity", families=families, declaration=declaration)


def _roster(ui, target, **extra):
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{
        "subagent_id": "neon", "recommended_use": "Review a change.", "access": "full", **extra,
        "route": {"kind": "agent_session", "target_id": target, "credential_profile_id": "personal"}}]}


def _choose(page, field, value, query, frame="model-family-2a-popup"):
    field.fill(query)
    option = page.locator(f'[id="{field.get_attribute("aria-controls")}"] [data-model-value="{value}"]')
    option.wait_for(state="visible")
    label = option.inner_text()
    roles.capture(page, frame)
    option.click()
    return label


def _open_menu(page, field, query, shown, frame):
    """Type ``query`` into the Model chooser and return its open list once ``shown`` is listed, captured open."""
    field.fill(query)
    menu = page.locator(f'[id="{field.get_attribute("aria-controls")}"]')
    menu.locator(f'[data-model-value="{shown}"]').wait_for(state="visible")
    roles.capture(page, frame)
    return menu


def test_a_family_is_chosen_with_the_effort_control_saved_and_reopened(role_ui):
    ui = role_ui
    _serve(ui)
    _roster(ui, LEGACY)
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    field, facet = row.locator('[data-subagent-field="model"]'), row.locator("[data-subagent-effort-facet]")
    assert field.input_value() == "gemini-4-neon-high", "an old exact pin reopens as it was saved"
    assert "High · in the model name" in facet.inner_text()
    roles.capture(page, "model-family-1-legacy-pin")

    label = _choose(page, field, FAMILY, "neon")
    assert "Gemini 4 Neon" in label and "low · high" in label
    assert field.input_value() == FAMILY
    effort = facet.locator('[data-subagent-field="effort"]')
    effort.wait_for(state="visible")
    assert effort.input_value() == "", "a family offers the same effort control, at Auto"
    roles.capture(page, "model-family-2-chosen-auto")

    effort.select_option("low")
    assert roles.press_editor_save(page).startswith("Saved")
    [saved] = roles.saved_catalog(ui)["items"]
    assert saved["route"]["target_id"] == f"agy={FAMILY}" and saved["effort"] == "low"
    assert saved["route"]["credential_profile_id"] == "personal"

    row = roles.open_agent(ui, "neon")
    assert row.locator('[data-subagent-field="model"]').input_value() == FAMILY
    assert row.locator('[data-subagent-effort-facet] [data-subagent-field="effort"]').input_value() == "low"
    _catalog_text(row, "Listed levels: low, high")
    roles.capture(page, "model-family-3-reopened-pinned-low")
    page.set_viewport_size({"width": 390, "height": 844})
    row.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll on a phone"
    roles.capture(page, "model-family-3b-reopened-narrow")


def test_an_older_engine_keeps_a_saved_family_and_says_why_it_cannot_list_it(role_ui):
    ui = role_ui
    _serve(ui, families=False)
    _roster(ui, f"agy={FAMILY}")
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    field = row.locator('[data-subagent-field="model"]')
    assert field.input_value() == FAMILY, "never reverted or replaced by another model"
    # The popup never lists a saved value it cannot offer (as for any unlisted model); the row says why instead.
    _catalog_text(row, f"agy · {FAMILY}: model families need a newer Claudexor")
    assert row.locator("[data-model-custom]").is_visible()
    roles.capture(page, "model-family-4-older-engine")
    assert roles.press_editor_save(page).startswith("Saved")
    assert roles.saved_catalog(ui)["items"][0]["route"]["target_id"] == f"agy={FAMILY}", "saved as it was"


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_an_unread_catalog_says_a_saved_family_is_not_checked(role_ui, theme):
    """The engine's operations were not read, yet its native Auto catalog loaded: the saved family is kept and reads
    Not checked, never "absent on every account" or "needs a newer Claudexor"; an ordinary native row beside it
    reads as before."""
    ui = role_ui
    _serve(ui, families=False, declaration="unread")
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [
        {"subagent_id": "neon", "recommended_use": "Review a change.", "access": "full",
         "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}", "credential_profile_id": "personal"}},
        {"subagent_id": "plain", "recommended_use": "Work.", "access": "readonly",
         "route": {"kind": "agent_session", "target_id": LEGACY, "credential_profile_id": "personal"}}]}
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    assert row.locator('[data-subagent-field="model"]').input_value() == FAMILY
    text = _catalog_text(row, f"{FAMILY}: model list not read · reopen this page to read again")
    assert "newer Claudexor" not in text and "not listed" not in text
    roles.capture(page, f"model-family-5-{theme}-unread-not-checked")
    page.set_viewport_size({"width": 390, "height": 844})
    row.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
    roles.capture(page, f"model-family-5b-{theme}-unread-narrow")
    page.set_viewport_size({"width": 1280, "height": 900})
    plain = roles.open_agent(ui, "plain")
    assert plain.locator('[data-subagent-field="model"]').input_value() == "gemini-4-neon-high"
    roles.capture(page, f"model-family-5c-{theme}-ordinary-row-beside")


def _catalog(harness, *, singleton=False):
    """The agy fixture, or the same shape for Cursor: a Grok family whose members differ only by level (ids are
    illustrative; the real members, windows and speed are the engine's to resolve); ``singleton``: one level listed."""
    catalog = copy.deepcopy(CATALOG)
    if harness == "agy":
        return catalog
    catalog["harnessId"] = harness
    for account in catalog["accounts"]:
        inner = account["catalog"]
        inner["harnessId"] = harness
        inner["models"] = [{"id": "grok-4.7-low", "label": "Grok 4.7 (Low)"},
                           {"id": "grok-4.7-high", "label": "Grok 4.7 (High)"}]
        inner["modelFamilies"] = [] if account["credentialProfileId"] == "work" else [{
            "selector": "family/grok-4.7", "label": "Grok 4.7", "effortLevels": ["low", "high"],
            "members": [{"effort": "low", "id": "grok-4.7-low"}, {"effort": "high", "id": "grok-4.7-high"}]}]
        if singleton:  # an engine that lists one level of the family on this account
            for family in inner["modelFamilies"]:
                family.update(effortLevels=["high"], members=[{"effort": "high", "id": "grok-4.7-high"}])
    return catalog


def _serve_program(ui, harness, display, *, singleton=False, families=True, declaration=None):
    """``declaration`` is the row's ``model_families`` (``claudexor_metadata.model_families_declaration``); by default
    what an engine that does or does not list families declares."""
    catalog = _catalog(harness, singleton=singleton)
    if not families:  # an older engine: account catalogs without the field
        for account in catalog["accounts"]:
            account["catalog"].pop("modelFamilies")
    status = ui["fixture"]["status"]
    status["harnesses"] = [{
        "id": harness, "display_name": display, "enabled": True, "status": "ok",
        "models": [{**model, "credential_profile_id": account["credentialProfileId"]}
                   for account in catalog["accounts"] for model in account["catalog"]["models"]],
        "model_catalog": catalog, "model_families": declaration or ("declared" if families else "undeclared"),
    }]
    status["profiles"]["profiles"] = [{
        "profile": {"profile_id": pin, "harness_id": harness, "enabled": True},
        "status": {"verification": "passed", "availability": "available"}, "identity": {"label": pin.title()},
    } for pin in ("personal", "work")]
    status["quota"] = []


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_family_and_its_effort_read_in_both_themes_and_on_a_phone(role_ui, theme):
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    _roster(ui, "agy=gemini-4-neon-high")
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    field, facet = row.locator('[data-subagent-field="model"]'), row.locator("[data-subagent-effort-facet]")
    assert "High · in the model name" in facet.inner_text()
    _choose(page, field, "family/gemini-4-neon", "neon", f"model-family-r2-{theme}-popup")
    effort = facet.locator('[data-subagent-field="effort"]')
    effort.wait_for(state="visible")
    assert effort.input_value() == "", "a family offers the same effort control, at Auto"
    roles.capture(page, f"model-family-r2-{theme}-chosen-auto")
    page.set_viewport_size({"width": 390, "height": 844})
    facet.scroll_into_view_if_needed()
    assert effort.is_visible() and effort.input_value() == ""
    assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll on a phone"
    roles.capture(page, f"model-family-r2-{theme}-narrow-effort")


def test_a_cursor_grok_family_row_saves_and_takes_the_reviewer_mark(role_ui):
    ui = role_ui
    _serve_program(ui, "cursor", "Cursor")
    _roster(ui, "cursor=grok-4.7-high")
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    field, facet = row.locator('[data-subagent-field="model"]'), row.locator("[data-subagent-effort-facet]")
    assert field.input_value() == "grok-4.7-high", "an old exact Cursor pin reopens as it was saved"
    assert "High · in the model name" in facet.inner_text()
    label = _choose(page, field, "family/grok-4.7", "grok", "model-family-r2-cursor-popup")
    assert "Grok 4.7" in label and "low · high" in label
    effort = facet.locator('[data-subagent-field="effort"]')
    effort.wait_for(state="visible")
    assert effort.input_value() == ""
    roles.capture(page, "model-family-r2-cursor-chosen-auto")
    assert roles.press_editor_save(page).startswith("Saved")
    [saved] = roles.saved_catalog(ui)["items"]
    assert saved["route"]["target_id"] == "cursor=family/grok-4.7" and not saved.get("effort"), "Auto inherits"

    row = roles.open_agent(ui, "neon")
    mark = row.locator('[data-subagent-field="review_eligible"]')
    assert not mark.is_checked()
    row.locator('.agent-use:has([data-subagent-field="review_eligible"]) .ui-switch').click()
    page.wait_for_function("""() => { const input = document.querySelector('#page-settings [data-subagent-field="review_eligible"]');
        return input && input.checked && input.getAttribute('aria-busy') !== 'true'; }""")
    [marked] = roles.saved_catalog(ui)["items"]
    assert marked["review_eligible"] is True
    assert marked["route"]["target_id"] == "cursor=family/grok-4.7" and not marked.get("effort"), (
        "the Reviewer mark keeps the family and the inherited effort")
    roles.capture(page, "model-family-r2-cursor-reviewer-on")


def test_a_single_listed_level_is_said_as_listed_and_the_effort_stays_choosable(role_ui):
    ui = role_ui
    _serve_program(ui, "cursor", "Cursor", singleton=True)
    _roster(ui, "cursor=family/grok-4.7", effort="low")
    row = roles.open_agent(ui, "neon")
    page = ui["page"]
    assert row.locator('[data-subagent-field="model"]').input_value() == "family/grok-4.7"
    assert row.locator('[data-subagent-effort-facet] [data-subagent-field="effort"]').input_value() == "low"
    _catalog_text(row, "Listed level: high only")  # A listed level makes no promise about a run.
    roles.capture(page, "model-family-r3-cursor-singleton")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_mixed_account_answers_keep_an_offer_and_never_claim_absence_everywhere(role_ui, theme):
    """``personal`` reads its live catalog and lists Carbon only; ``work`` answers a manifest catalog without the
    families field (``partial`` stays false). Auto cannot say Neon is absent everywhere (Not checked); Carbon stays
    offered with the rest unknown; a pin to the fully read ``personal`` truthfully says Neon is not listed there."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    catalog = ui["fixture"]["status"]["harnesses"][0]["model_catalog"]
    personal, work = catalog["accounts"]
    personal["catalog"]["modelFamilies"] = [{"selector": "family/gemini-4-carbon", "label": "Gemini 4 Carbon",
        "effortLevels": ["low", "high"], "members": [{"effort": "low", "id": "gemini-4-carbon-low"},
                                                     {"effort": "high", "id": "gemini-4-carbon-high"}]}]
    work["catalog"].pop("modelFamilies")
    work["catalog"].update(source="manifest", provenance="manifest")
    row = lambda agent, target, **route: {"subagent_id": agent, "recommended_use": "Review a change.",  # noqa: E731
        "access": "full", "route": {"kind": "agent_session", "target_id": target, **route}}
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [
        row("neon", f"agy={FAMILY}"), row("carbon", "agy=family/gemini-4-carbon"),
        row("pinned", f"agy={FAMILY}", credential_profile_id="personal")]}
    page = ui["page"]
    for agent, expected, absent, frame in (
        ("neon", SOME_UNREAD, "not listed by any account", "auto-not-checked"),
        ("carbon", "Listed levels: low, high · other accounts not checked", "not on every account", "offer-kept"),
        ("pinned", f"{FAMILY} is not listed by pinned account personal now", "not checked", "pinned-absent"),
    ):
        form = roles.open_agent(ui, agent)
        page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
        page.set_viewport_size({"width": 1280, "height": 900})
        text = _catalog_text(form, expected)
        assert absent not in text, text
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        roles.capture(page, f"model-family-6-{theme}-{frame}")
        page.set_viewport_size({"width": 390, "height": 844})
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-6b-{theme}-{frame}-narrow")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_mixed_answers_off_the_usable_accounts_never_say_no_account(role_ui, theme):
    """Neon is listed only by ``personal``, which the owner disabled; the usable ``work`` answers a manifest catalog
    without the families field. Auto says Neon is not checked there, never that no usable account carries it, and
    takes no listed levels from the disabled account."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    status = ui["fixture"]["status"]
    work = status["harnesses"][0]["model_catalog"]["accounts"][1]
    work["catalog"].pop("modelFamilies")
    work["catalog"].update(source="manifest", provenance="manifest")
    status["profiles"]["profiles"][0]["profile"]["enabled"] = False
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "neon",
        "recommended_use": "Review a change.", "access": "full",
        "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}"}}]}
    page = ui["page"]
    form = roles.open_agent(ui, "neon")
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    for width, height, suffix in ((1280, 900, ""), (390, 844, "-narrow")):
        page.set_viewport_size({"width": width, "height": height})
        text = _catalog_text(form, SOME_UNREAD)
        assert "no usable account" not in text and "Listed level" not in text, text
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-7-{theme}-disabled-carrier-auto{suffix}")
    # The open Model menu judges by the same usable accounts: no Neon offer with the disabled account's levels; the
    # saved family and its native variants stay enterable.
    menu = _open_menu(page, form.locator('[data-subagent-field="model"]'), "neon", "gemini-4-neon-high",
                      f"model-family-7c-{theme}-disabled-carrier-menu")
    assert not menu.locator(f'[data-model-value="{FAMILY}"]').count(), menu.inner_text()
    assert "low · high" not in menu.inner_text(), menu.inner_text()


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_usable_carrier_offers_its_own_levels_in_the_open_menu(role_ui, theme):
    """The positive neighbour: ``personal`` (disabled) lists Neon at Low and High, the usable ``work`` lists it at High
    only. Auto's menu offers Neon with work's level, and the effort caption says the same."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    status = ui["fixture"]["status"]
    work = status["harnesses"][0]["model_catalog"]["accounts"][1]["catalog"]
    work["models"].append({"id": "gemini-4-neon-high", "label": "Gemini 4 Neon (High)"})
    work["modelFamilies"] = [{"selector": FAMILY, "label": "Gemini 4 Neon", "effortLevels": ["high"],
                              "members": [{"effort": "high", "id": "gemini-4-neon-high"}]}]
    status["profiles"]["profiles"][0]["profile"]["enabled"] = False
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "neon",
        "recommended_use": "Review a change.", "access": "full",
        "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}"}}]}
    page = ui["page"]
    form = roles.open_agent(ui, "neon")
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    _catalog_text(form, "Listed level: high only")
    menu = _open_menu(page, form.locator('[data-subagent-field="model"]'), "neon", FAMILY,
                      f"model-family-7d-{theme}-usable-carrier-menu")
    offer = menu.locator(f'[data-model-value="{FAMILY}"]').inner_text()
    assert "Gemini 4 Neon" in offer and "high" in offer and "low" not in offer, offer


def test_a_read_accounts_list_with_none_usable_offers_no_family_in_the_open_menu(role_ui):
    """The Accounts list is read and Auto has no usable account: every account off, then a literally empty list.
    The menu offers no Neon family row (nor any account's levels); the saved family and native variants stay."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    status = ui["fixture"]["status"]
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "neon",
        "recommended_use": "Review a change.", "access": "full",
        "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}"}}]}
    page = ui["page"]
    for situation in ("all-off", "empty"):
        if situation == "all-off":
            for row in status["profiles"]["profiles"]:
                row["profile"]["enabled"] = False
        else:
            status["profiles"]["profiles"] = []
        form = roles.open_agent(ui, "neon")
        field = form.locator('[data-subagent-field="model"]')
        assert field.input_value() == FAMILY, field.input_value()
        assert "Listed level" not in form.inner_text(), form.inner_text()
        menu = _open_menu(page, field, "neon", "gemini-4-neon-high", f"model-family-7e-{situation}-menu")
        assert not menu.locator(f'[data-model-value="{FAMILY}"]').count(), menu.inner_text()
        assert "low · high" not in menu.inner_text(), menu.inner_text()
        field.fill(FAMILY)  # the typed query is a draft the next reopen would keep; leave the saved value
        page.keyboard.press("Escape")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_mixed_a_usable_account_missing_from_the_held_catalog_is_not_checked(role_ui, theme):
    """Both accounts are usable in the roster, but the model catalog the form holds was read before ``work`` joined
    it and ``personal`` lists no family. Auto says Neon is not checked, never that no account lists it."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    catalog = ui["fixture"]["status"]["harnesses"][0]["model_catalog"]
    catalog["accounts"] = catalog["accounts"][:1]
    catalog["accounts"][0]["catalog"]["modelFamilies"] = []
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "neon",
        "recommended_use": "Review a change.", "access": "full",
        "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}"}}]}
    page = ui["page"]
    form = roles.open_agent(ui, "neon")
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    for width, height, suffix in ((1280, 900, ""), (390, 844, "-narrow")):
        page.set_viewport_size({"width": width, "height": height})
        text = _catalog_text(form, SOME_UNREAD)
        assert "not listed by any account" not in text and "Unavailable" not in text, text
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-8-{theme}-unread-usable-account{suffix}")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_auto_absence_names_the_usable_accounts_it_judged(role_ui, theme):
    """``personal`` is usable and lists Carbon only; ``work`` is disabled and answers a manifest catalog without the
    families field. Neon is absent for Auto (Unavailable, model_family_selectors.test.js), and the explanation names
    the usable accounts it judged: nothing
    is known about ``work``'s families, so it never says no account at all lists Neon."""
    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    status = ui["fixture"]["status"]
    personal, work = status["harnesses"][0]["model_catalog"]["accounts"]
    personal["catalog"]["modelFamilies"] = [{"selector": "family/gemini-4-carbon", "label": "Gemini 4 Carbon",
        "effortLevels": ["high"], "members": [{"effort": "high", "id": "gemini-4-carbon-high"}]}]
    work["catalog"].pop("modelFamilies")
    work["catalog"].update(source="manifest", provenance="manifest")
    status["profiles"]["profiles"][1]["profile"]["enabled"] = False
    ui["settings"]["OUROBOROS_SUBAGENTS"] = {"enabled": True, "items": [{"subagent_id": "neon",
        "recommended_use": "Review a change.", "access": "full",
        "route": {"kind": "agent_session", "target_id": f"agy={FAMILY}"}}]}
    page = ui["page"]
    form = roles.open_agent(ui, "neon")
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    for width, height, suffix in ((1280, 900, ""), (390, 844, "-narrow")):
        page.set_viewport_size({"width": width, "height": height})
        text = _catalog_text(form, f"{FAMILY} is not listed by any usable account now")
        assert "by any account" not in text and "not checked" not in text, text
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-9-{theme}-usable-scope{suffix}")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_row_starting_on_another_computer_shows_none_of_this_macs_family_levels(role_ui, theme):
    """W4: ``studio`` is saved onto Studio and ``neon`` is drafted onto it in the open form. The levels This Mac's
    accounts list say nothing about Studio's, so neither row shows them; ``neon`` shows them before the draft."""
    from playwright.sync_api import expect

    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    row = lambda agent, target: {"subagent_id": agent, "recommended_use": "Review a change.",  # noqa: E731
        "access": "full", "route": {"kind": "agent_session", "target_id": target}}
    ui["settings"].update(OUROBOROS_SUBAGENTS={"enabled": True, "items": [
        row("studio", f"agy={FAMILY}"), row("neon", f"agy={FAMILY}")]},
        OUROBOROS_ENGINE_CONNECTIONS=[{"name": "studio", "label": "Studio", "enabled": True}],
        OUROBOROS_SUBAGENT_COMPUTERS={"studio": "studio"})
    page = ui["page"]
    for agent, draft in (("studio", False), ("neon", True)):
        form = roles.open_agent(ui, agent)
        page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
        page.set_viewport_size({"width": 1280, "height": 900})
        if draft:
            expect(form).to_contain_text("Listed level")  # This Mac's own row reads its accounts' levels
            form.locator('[data-subagent-field="computer"]').select_option("studio")
        expect(form).not_to_contain_text("Listed level")
        frame = "drafted" if draft else "saved"
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        roles.capture(page, f"model-family-10-{theme}-studio-{frame}")
        page.set_viewport_size({"width": 390, "height": 844})
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-10b-{theme}-studio-{frame}-narrow")


@pytest.mark.parametrize(("theme", "declaration", "expected"), [
    ("light", "declared", f"{FAMILY}: model list not read · reopen this page to read again"),
    ("dark", "declared", f"{FAMILY}: model list not read · reopen this page to read again"),
    ("light", "undeclared", f"{FAMILY}: model families need a newer Claudexor"),
])
def test_a_failed_pinned_read_keeps_what_the_engine_declared(role_ui, theme, declaration, expected):
    """W4: the pinned account's model read fails. An engine that declares families leaves the family Not checked with
    the step that reads it again; an older one still says it needs a newer Claudexor, never "not checked"."""
    from playwright.sync_api import expect

    ui = role_ui
    _serve_program(ui, "agy", "Antigravity", declaration=declaration)
    _roster(ui, f"agy={FAMILY}")
    failed = {"read_state": "failed", "items": [], "model_sources": [], "errors": [
        {"harness_id": "agy", "code": "profile_catalog_unsupported",
         "error": "This engine cannot list models for a pinned agent account."}],
        "session_catalog": {"id": "agy", "models": [], "models_error": "profile_catalog_unsupported",
                            "model_families": declaration}}
    page = ui["page"]
    page.route(lambda url: "/api/model-catalog?" in url and "harness_id=agy" in url,
               lambda route: route.fulfill(content_type="application/json", body=json.dumps(failed)))
    form = roles.open_agent(ui, "neon")
    page.evaluate("theme => { document.documentElement.dataset.theme = theme; }", theme)
    for width, height, suffix in ((1280, 900, ""), (390, 844, "-narrow")):
        page.set_viewport_size({"width": width, "height": height})
        expect(form).to_contain_text(expected)
        form.locator('[data-subagent-field="model"]').scroll_into_view_if_needed()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), "no sideways scroll"
        roles.capture(page, f"model-family-11-{theme}-failed-read-{declaration}{suffix}")


def test_a_reread_that_fails_after_a_family_read_stops_offering_the_old_family(role_ui):
    """The same open editor reads the agy session catalog twice (a settled maintenance asks again): first a family
    read, then an older engine's failed pinned read. The saved family and the native models stay; the earlier read's
    family no longer counts as listed."""
    from playwright.sync_api import expect

    ui = role_ui
    _serve_program(ui, "agy", "Antigravity")
    _roster(ui, f"agy={FAMILY}")
    session = copy.deepcopy(ui["fixture"]["status"]["harnesses"][0])
    answers = {
        "ok": {"read_state": "ok", "items": [], "model_sources": [], "errors": [], "session_catalog": session},
        "failed": {"read_state": "failed", "items": [], "model_sources": [], "errors": [
            {"harness_id": "agy", "code": "profile_catalog_unsupported",
             "error": "This engine cannot list models for a pinned agent account."}],
            "session_catalog": {"id": "agy", "models": [], "models_error": "profile_catalog_unsupported",
                                "model_families": "undeclared"}},
    }
    engine = {"answer": "ok"}  # The page may read on opening more than once; the older engine answers only later.
    page = ui["page"]
    page.route(lambda url: "/api/model-catalog?" in url and "harness_id=agy" in url,
               lambda route: route.fulfill(content_type="application/json", body=json.dumps(answers[engine["answer"]])))
    form = roles.open_agent(ui, "neon")
    field = form.locator('[data-subagent-field="model"]')
    expect(form).to_contain_text("Listed levels: low, high")
    assert "need a newer Claudexor" not in form.inner_text()
    roles.capture(page, "model-family-12-family-read")
    engine["answer"] = "failed"
    page.evaluate("document.dispatchEvent(new CustomEvent('harness-maintenance:settled', {detail: {harness: 'agy'}}))")
    try:
        expect(form).to_contain_text(f"{FAMILY}: model families need a newer Claudexor")
        assert "Listed levels: low, high" not in form.inner_text(), "the earlier read's levels are not offered as current"
        assert field.input_value() == FAMILY, "the saved family stays as saved"
        # An ordinary row's Auto takes the effort of the work that asks it.
        assert form.locator('[data-subagent-field="effort"] option[value=""]').inner_text() == "Auto (work’s effort)"
    finally:
        roles.capture(page, "model-family-12-older-engine-reread")

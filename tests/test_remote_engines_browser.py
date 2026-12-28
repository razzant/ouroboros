"""Settings › Claudexor engines, a Main on a server engine and an agent's Engine, in a real browser.

The SPA is this checkout's own, on the row-level Settings (each page with its own Save). ``GET``/``POST
/api/settings`` and ``POST /api/owner/safety-model`` reach the real handlers over a temporary data folder
(``test_main_connection_choice_browser.real_settings``), and every ``/api/engine-connections`` request reaches the real
handlers (``ouroboros.gateway.engine_connections``) over the real attach path (``remote_engines``). Only OpenSSH and
the engine are stood in (``tests._remote_engine_stand``): a stand-in ``ssh`` on a real process boundary and a
bearer-checked loopback engine. No real host, account or token. Frames are taken at the owner's Mac window (1240 x 689)
and a phone's (390 x 844), light and dark, when ``OUROBOROS_UI_EVIDENCE_DIR`` names a folder.
"""
from __future__ import annotations

import json
import re
from urllib.parse import urlparse

import pytest

from tests import test_main_connection_choice_browser as main_choice
from tests import test_subscription_role_routes_browser as roles
from tests._remote_engine_stand import PRINCIPAL, STORE, TOKEN
from tests.settings_browser_helpers import go_back, open_settings, press_editor_save, settings_page

pytest_plugins = ("tests._remote_engine_stand",)
pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui
real_settings = main_choice.real_settings
REMOTE_MAIN = "claudexor@vps::codex=gpt-6-remote"
KEY = "OUROBOROS_ENGINE_CONNECTIONS"
OWNER = {"width": 1240, "height": 689}   # the owner's Mac window
PHONE = {"width": 390, "height": 844}
ROSTER = {"profiles": [
    {"profile": {"harness_id": "codex", "profile_id": "remote-main", "display_name": "Remote main", "enabled": True},
     "status": {"verification": "passed", "availability": "available"}},
    {"profile": {"harness_id": "codex", "profile_id": "remote-spare", "enabled": False},
     "status": {"verification": "not_run", "availability": "unknown"}}], "accountPools": []}


@pytest.fixture
def engines_ui(real_settings, host, monkeypatch):
    """``real_settings`` whose ``/api/engine-connections`` requests reach the real handlers; every answer is kept.
    The rows live in the saved document each test seeds (a route key is read live from it), never in this process's
    environment, where the stand puts them for its own tests: a Settings read would show them over the document."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros import remote_engines
    from ouroboros.gateway.engine_connections import engine_connection_routes

    monkeypatch.delenv(remote_engines.ENGINE_CONNECTIONS_KEY, raising=False)
    answers = []
    with TestClient(Starlette(routes=engine_connection_routes())) as client:
        def forward(route):
            request = route.request
            url = urlparse(request.url)
            body = request.post_data_buffer  # a POST's own body (a test session names its agent and the trust)
            headers = {key: value for key, value in request.headers.items()
                       if key in ("content-type", "x-ouroboros-surface", "x-ouroboros-actor")}
            response = client.request(request.method, url.path + (f"?{url.query}" if url.query else ""),
                                      content=body or None, headers=headers)
            answers.append((request.method, url.path, response.status_code, response.text))
            route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

        page = real_settings["page"]
        page.set_viewport_size(OWNER)
        page.route("**/api/engine-connections**", forward)
        # No engine serves the vendor-CLI maintenance panel here; its empty inventory keeps it out of the frames.
        page.route("**/api/claudexor/maintenance/harnesses**", lambda route: route.fulfill(json={"harnesses": []}))
        try:
            yield {**real_settings, "host": host, "answers": answers}
        finally:
            remote_engines.retire("build-box")  # the stand retires its own names; this one the owner added here
        page_text = page.content()
        assert TOKEN not in page_text, "the page never shows the engine's token"
        assert not [answer for answer in answers if TOKEN in answer[3]], "no answer ever carries the token"
        assert not [exchange for exchange in real_settings["exchanges"] if TOKEN in json.dumps(exchange)]


def _frames(page, subject, name):
    """The owner's width and a phone's, light and dark: nothing wider than the window."""
    for size in (OWNER, PHONE):
        page.set_viewport_size(size)
        for scheme in ("light", "dark"):
            page.emulate_media(color_scheme=scheme)
            subject.scroll_into_view_if_needed()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (name, size)
            roles.capture(page, f"{name}-{scheme}-{size['width']}")
    page.emulate_media(color_scheme="light")
    page.set_viewport_size(OWNER)


def _card(page):
    """The engines' card on Settings › Claudexor engines, as the shell shows it."""
    return settings_page(page, "engines").locator(f'section[data-setting-row="{KEY}"]')


def _rows(ui):
    return main_choice._disk(ui).get(KEY)


def test_a_computer_is_checked_trusted_connected_and_switched_on_its_own_page(engines_ui, monkeypatch):
    """The card lists MacBook Pro and contacts no host; a saved computer not yet trusted says so; its page's Check reads
    the saved computer, whether its engine keeps a deadline and the accounts there, and only then offers the recipient
    it proved to trust (the saved row's control is "Trust engine"); the owner's trust follows the Check, a test session
    follows the trust, Connect waits for both, and one settings write binds the trust to that row and store; an edit
    sets Check aside until it is saved; Accepts new sessions acts at once and Disconnect closes this Mac's tunnel only."""
    from playwright.sync_api import expect

    from ouroboros import remote_engines

    ui, host = engines_ui, engines_ui["host"]
    host.state["profiles"] = ROSTER
    host.state["run_state"] = "succeeded"
    monkeypatch.delenv(remote_engines.TRUST_KEY, raising=False)
    main_choice._seed(ui, {KEY: [{**host.rows[0], "trusted": False}]})
    page = main_choice._open(ui, tab="engines")
    card = _card(page)
    expect(card.locator("[data-computer-local]")).to_contain_text("This computer")
    expect(card.locator("[data-computer-local]")).to_contain_text("Built-in")
    head = card.locator('[data-engine-name="vps"]')
    expect(head).to_contain_text("Needs your trust")
    expect(card.locator("[data-engine-more] summary")).to_have_text("More: what runs where")
    assert not host.ssh_calls(), "drawing the card contacts no host"
    _frames(page, card, "computers-untrusted")

    head.locator("[data-entry-open]").click()
    engine = settings_page(page, "engines/vps")
    expect(engine.locator("[data-engine-lead]")).to_contain_text("saved but needs your trust")
    # Check first, then the addressee it saw: a saved engine offers nothing to trust before a Check answered for the
    # SAVED row, so the consent card — and with it the checkbox and Connect — does not exist yet.
    consent = engine.locator("[data-computer-consent]")
    expect(consent).to_be_hidden()
    assert engine.locator("[data-computer-trust]").count() == 0, "there is no recipient to trust before Check"
    assert engine.locator("[data-computer-connect]").count() == 0, "a trust alone is no Check, and none is offered"
    engine.locator("[data-engine-check]").click()
    status = engine.locator("[data-engine-status]")
    expect(status).to_have_text("Ready")
    expect(status).to_have_attribute("data-tone", "ok")
    expect(engine.locator('[data-computer-step="engine"]')).to_contain_text("Can keep a deadline")
    expect(engine.locator("[data-computer-accounts]")).to_contain_text("Codex")
    # The recipient Check proved — the SSH login and host it read and that engine's own store — and the saved row's
    # control, "Trust engine" (Add computer's is "Add engine").
    expect(consent).to_be_visible()
    recipient = engine.locator("[data-computer-recipient]")
    expect(recipient).to_contain_text("Build box (ouroboros@vds)")
    expect(recipient).to_contain_text(f"engine store …{STORE[-6:]}")
    expect(recipient).to_contain_text("Your trust is bound to this engine")
    connect = engine.locator("[data-computer-connect]")
    expect(connect).to_have_text("Trust engine")
    # A test session then, and the trust before it: one tiny session there through the ordinary start, whose own control
    # waits for the owner's trust; Connect waits for both.
    run = engine.locator("[data-computer-test-run]")
    expect(run).to_have_text("Run a test session · Codex")
    expect(consent).to_contain_text("Uses that account's quota. Trust engine opens once it has answered.")
    assert run.is_disabled(), "the test session itself waits for the owner's trust"
    expect(connect).to_be_disabled()
    engine.locator("[data-computer-trust]").check()
    expect(connect).to_be_disabled()  # the trust is not the session: Connect still waits for the test
    run.click()
    expect(engine.locator("[data-computer-test-result]")).to_have_text(re.compile(r"^Answered “READY” in \d+ s\. Its copy there was removed\.$"), timeout=60_000)
    expect(connect).to_be_enabled()
    _frames(page, engine, "computer-checked")
    connect.click()
    # A saved row's own sentence (the list's "Added …" belongs to Add computer): trust is written bound to this row and
    # the store Check proved, in one settings write, and the page reads the saved computer again rather than leaving.
    expect(engine.locator("[data-editor-result]")).to_have_text(re.compile(r"^Trust saved · applies from the next model call"))
    open_settings(page, "engines")
    card = _card(page)
    # Ready only once it would take a session: checked, keeping a deadline, trusted and accepting.
    expect(card.locator('[data-engine-name="vps"]')).to_contain_text("Ready", timeout=20_000)
    _frames(page, card, "computers-ready")
    assert _rows(ui)[0]["trusted"] is True and "enabled" not in _rows(ui)[0]
    trust = main_choice._disk(ui)[remote_engines.TRUST_KEY]
    assert remote_engines.normalize_engine_trust(trust) == ({"vps": {"store": STORE, "principal": PRINCIPAL}}, "")

    # The address an engine's page had under Accounts and keys still opens it, in its own place.
    assert page.evaluate("() => window.__ouroSettings.open('accounts/engine/vps')") is not False
    engine = settings_page(page, "engines/vps")
    engine.wait_for(state="visible")
    expect(engine.locator("[data-computer-consent]")).to_be_hidden()
    engine.locator("[data-engine-check]").click()
    expect(engine.locator("[data-engine-status]")).to_have_text("Ready")
    # Check speaks for the SAVED computer: an edit sets it aside, and Save brings it back.
    engine.locator('[data-engine-field="remote_root"]').fill(f"{host.remote_root}-next")
    expect(engine.locator("[data-engine-check]")).to_be_disabled()
    expect(engine.locator("[data-engine-meta]")).to_have_text("· Saved computer: ready · Save, then Check reads the new fields")
    engine.locator("[data-editor-save]").click()
    expect(engine.locator("[data-engine-check]")).to_be_enabled()
    assert _rows(ui)[0]["remote_root"] == f"{host.remote_root}-next"
    assert _rows(ui)[0]["workspaces"] == host.rows[0]["workspaces"], "what the page does not show is kept"
    engine.locator("[data-engine-disconnect]").click()
    expect(engine.locator("[data-editor-result]")).to_have_text(
        "Local tunnel closed. Disconnect sends no stop request to the remote engine or its sessions. "
        "Check the work card for the last known session status.")
    assert not remote_engines.published("vps"), "Disconnect stops this installation's forward"
    # The switch's own track takes the press, as every Settings switch does (``settings_controls`` switch markup).
    engine.locator("label.ui-switch:has([data-engine-accepts]) .ui-switch-track").click()
    expect(engine.locator("[data-engine-accepts]")).not_to_be_checked()
    expect(engine.locator("[data-editor-result]")).to_have_text("Takes no new sessions · applies from the next model call")
    assert _rows(ui)[0]["enabled"] is False
    _frames(page, engine, "computer-off")
    open_settings(page, "engines")
    expect(_card(page).locator('[data-engine-name="vps"]')).to_contain_text("Off: takes no new sessions")


def test_an_engine_that_cannot_keep_a_deadline_is_refused_with_its_update_command(engines_ui):
    """An engine without run-deadline/1 is reachable but refused: the step says so and names `claudexor update`, and
    the owner's trust never connects it."""
    from playwright.sync_api import expect

    ui, host = engines_ui, engines_ui["host"]
    host.state["no_deadline"] = True
    main_choice._seed(ui, {KEY: [{**host.rows[0], "trusted": False}]})
    page = main_choice._open(ui, tab="engines/vps")
    engine = settings_page(page, "engines/vps")
    engine.locator("[data-engine-check]").click()
    step = engine.locator('[data-computer-step="engine"]')
    expect(step).to_contain_text("Cannot keep a deadline")
    expect(step).to_contain_text("Run `claudexor update` on Build box, then Check again.")
    engine.locator("[data-computer-trust]").check()
    expect(engine.locator("[data-computer-connect]")).to_be_disabled()
    _frames(page, engine, "computer-old-engine")


def test_silent_period_is_saved_and_reread_only_for_a_trusted_engine(engines_ui, monkeypatch):
    """The owner picks the next sessions' window on this engine's page; the persisted choice survives a reload."""
    from playwright.sync_api import expect

    from ouroboros.remote_engines import TRUST_KEY
    from ouroboros.remote_session_policy import period_choices

    ui, host = engines_ui, engines_ui["host"]
    period_key = "OUROBOROS_ENGINE_SILENT_PERIODS"
    monkeypatch.delenv(TRUST_KEY, raising=False)  # trust must come from this test's saved Settings, not the stand's env
    monkeypatch.delenv(period_key, raising=False)
    row = host.rows[0]
    untrusted = {KEY: [{**row, "trusted": False}]}
    main_choice._seed(ui, untrusted)
    page = main_choice._open(ui, tab="engines/vps")
    engine = settings_page(page, "engines/vps")
    expect(engine.locator("[data-engine-lead]")).to_contain_text("needs your trust")
    expect(engine.locator("[data-silent-period]:enabled")).to_have_count(0)
    assert "vps" not in main_choice._read(ui)["_meta"]["engine_silent_periods"]
    assert main_choice._disk(ui) == untrusted

    trusted = {KEY: [row], TRUST_KEY: json.dumps({"vps": {"store": STORE, "principal": PRINCIPAL}})}
    main_choice._seed(ui, trusted)
    page = main_choice._open(ui, tab="engines/vps")
    choices = engine.locator('[data-silent-period][role="radio"]')
    selected = engine.locator('[data-silent-period][role="radio"][aria-checked="true"]')
    expect(choices).to_have_count(4)
    offered = choices.evaluate_all("buttons => buttons.map(button => Number(button.dataset.silentPeriod))")
    assert tuple(offered) == period_choices() == (900, 3600, 7200, 14400)
    expect(selected).to_have_attribute("data-silent-period", "900")
    endpoint = "/api/engine-connections/vps/silent-period"
    for seconds in (7200, 14400):
        tokens = main_choice._read(ui)["_meta"]["tokens"]
        choice = engine.locator(f'[data-silent-period="{seconds}"]')
        with page.expect_response(lambda r: urlparse(r.url).path == endpoint and r.request.method == "POST") as saved:
            if seconds == 7200:
                choice.focus()
                choice.press("Space")
            else:
                choice.click()
        assert saved.value.status == 200
        assert saved.value.request.headers["x-ouroboros-surface"] == "app"
        assert saved.value.request.headers["x-ouroboros-actor"] == "owner"
        assert saved.value.json()["period_sec"] == seconds
        expect(selected).to_have_attribute("data-silent-period", str(seconds))
        if seconds == 7200:
            expect(choice).to_be_focused()
        assert saved.value.request.post_data_json == {
            "period_sec": seconds, "if_unchanged": {key: tokens[key] for key in (KEY, TRUST_KEY, period_key)},
        }
        disk = main_choice._disk(ui)
        assert json.loads(disk[period_key]) == {"vps": {"period_sec": seconds, "subject": {
            "ssh_host": row["ssh_host"], "engine_home": row["engine_home"], "store": STORE, "principal": PRINCIPAL,
        }}}
        assert disk[KEY] == [row]
        assert json.loads(disk[TRUST_KEY]) == json.loads(trusted[TRUST_KEY])
        main_choice._open(ui, tab="engines/vps")
        expect(selected).to_have_attribute("data-silent-period", str(seconds))
        assert main_choice._read(ui)["_meta"]["engine_silent_periods"] == {"vps": seconds}
    assert [(method, path) for method, path, *_ in ui["answers"] if path == endpoint] == [("POST", endpoint)] * 2
    assert not host.ssh_calls(), "changing the saved window must not connect to the engine"
    _frames(page, selected, "computer-silent-period")


def test_silent_period_conflict_keeps_the_old_connection_draft_until_discard(engines_ui, monkeypatch):
    """The draft cannot act on a replacement; only template prose reaches translations, and Discard retitles the page."""
    from playwright.sync_api import expect

    from ouroboros.remote_engines import TRUST_KEY
    from ouroboros.remote_session_policy import SILENT_PERIODS_KEY

    ui, host = engines_ui, engines_ui["host"]
    for key in (TRUST_KEY, SILENT_PERIODS_KEY):
        monkeypatch.delenv(key, raising=False)
    row = {**host.rows[0], "ssh_host": "old-fixture-login@old-fixture-host.invalid",
           "engine_home": "/fixture/old-engine-home", "label": "Original fixture engine"}
    replacement = {**row, "ssh_host": "new-fixture-login@new-fixture-host.invalid",
                   "engine_home": "/fixture/new-engine-home", "label": "Replacement fixture engine"}
    normal_source = ("{destination}. {label} is an engine on a server over SSH. Its logins live there; "
                     "{local} sends it work and reads the results.")
    detached_source = "The saved connection or its trust changed ({destination})."
    # Include a dictionary entry that would rename either engine if the shell treated its name as UI copy.
    entries = {item["label"]: {"text": "Подменённое имя", "provenance": "owner"} for item in (row, replacement)}
    language = {"language": "ru", "english": False, "revision": 1, "entries": entries}
    misses = []

    def missing(route):
        misses.extend(route.request.post_data_json["items"])
        route.fulfill(json={"ok": True})

    def flush_misses():
        page.evaluate("""async () => {
            const {flushMisses} = await import('/static/modules/i18n.js');
            await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
            await flushMisses();
        }""")

    ui["page"].route("**/api/ui/i18n", lambda route: route.fulfill(json=language))
    ui["page"].route("**/api/ui/i18n/missing", missing)
    main_choice._seed(ui, {KEY: [row], TRUST_KEY: json.dumps({"vps": {"store": STORE, "principal": PRINCIPAL}})})
    page = main_choice._open(ui, tab="engines/vps")
    engine = settings_page(page, "engines/vps")
    title = page.locator("#page-settings [data-settings-lead-name]")
    lead = engine.locator("[data-engine-lead-text]")
    old_destination = f'{row["ssh_host"]} · {row["engine_home"]}'
    new_destination = f'{replacement["ssh_host"]} · {replacement["engine_home"]}'
    expect(page.locator("html")).to_have_attribute("lang", "ru")
    expect(title).to_be_visible()
    expect(title).to_have_text(row["label"])
    expect(engine).to_have_accessible_name(row["label"])
    expect(lead).to_contain_text(old_destination)
    flush_misses()
    assert any(item["key"] == normal_source and item["context"]["source"] == normal_source for item in misses)
    label = engine.locator('[data-engine-field="label"]')
    address = engine.locator('[data-engine-field="ssh_host"]')
    save = engine.locator("[data-editor-save]")
    discard = engine.get_by_role("button", name="Discard changes", exact=True)
    first = engine.locator('[data-silent-period="3600"]')
    next_choice = engine.locator('[data-silent-period="7200"]')
    selected = engine.locator('[data-silent-period][aria-checked="true"]')
    label.fill("Unsaved old name")
    expect(first).to_be_enabled()
    expect(save).to_be_enabled()
    expect(selected).to_have_attribute("data-silent-period", "900")

    # Model a second tab's completed save and approval, without refreshing the mounted page.
    trust = {"vps": {"store": f"{STORE}-replacement", "principal": PRINCIPAL}}
    replaced = {KEY: [replacement], TRUST_KEY: json.dumps(trust)}
    main_choice._seed(ui, replaced)
    endpoint = "/api/engine-connections/vps/silent-period"

    def period_post(response):
        return urlparse(response.url).path == endpoint and response.request.method == "POST"

    with page.expect_response(period_post) as refused:
        first.click()
    assert refused.value.status == 409
    assert refused.value.json()["code"] == "settings_changed_elsewhere"
    assert refused.value.json()["saved"] is False
    expect(discard).to_be_enabled()
    expect(lead).to_have_text(f"The saved connection or its trust changed ({new_destination}).")
    expect(title).to_have_text(row["label"])
    expect(engine).to_have_accessible_name(row["label"])
    flush_misses()
    assert any(item["key"] == detached_source and item["context"]["source"] == detached_source for item in misses)
    # A dictionary update while the draft is still mounted must render its prose without changing the destination.
    entries[detached_source] = {"text": "Сохранённое подключение изменилось ({destination}).", "provenance": "owner"}
    entries[normal_source] = {"text": "Серверный движок {label}. {destination}. Задания и результаты: {local}.",
                              "provenance": "owner"}
    language["revision"] = 2
    page.evaluate("async () => { const {refreshDictionary} = await import('/static/modules/i18n.js'); await refreshDictionary(); }")
    expect(lead).to_have_text(f"Сохранённое подключение изменилось ({new_destination}).")
    expect(engine.locator("[data-editor-result]")).to_contain_text("Your unsaved edits are still here")
    expect(label).to_have_value("Unsaved old name")
    expect(address).to_have_value(row["ssh_host"])
    expect(save).to_be_disabled()
    expect(engine.locator("[data-computer-use]")).to_be_hidden()
    expect(engine.locator("[data-silent-period]:enabled")).to_have_count(0)
    assert main_choice._disk(ui) == replaced
    _frames(page, discard, "computer-replaced-stale-draft")

    with page.expect_response(lambda r: urlparse(r.url).path == "/api/settings" and r.request.method == "GET") as reread:
        discard.click()
    assert reread.value.status == 200
    expect(label).to_have_value(replacement["label"])
    expect(address).to_have_value(replacement["ssh_host"])
    expect(title).to_have_text(replacement["label"])
    expect(engine).to_have_accessible_name(replacement["label"])
    expect(lead).to_contain_text(f'Серверный движок {replacement["label"]}. {new_destination}.')
    expect(discard).to_be_hidden()
    expect(selected).to_have_attribute("data-silent-period", "900")
    expect(next_choice).to_be_enabled()
    _frames(page, title, "computer-after-discard")  # the retitled page as Discard left it, before the next press
    with page.expect_response(period_post) as saved:
        next_choice.click()
    assert saved.value.status == 200
    expect(selected).to_have_attribute("data-silent-period", "7200")
    disk = main_choice._disk(ui)
    assert disk[KEY] == [replacement]
    assert json.loads(disk[TRUST_KEY]) == trust
    assert json.loads(disk[SILENT_PERIODS_KEY]) == {"vps": {"period_sec": 7200, "subject": {
        "ssh_host": replacement["ssh_host"], "engine_home": replacement["engine_home"], **trust["vps"],
    }}}
    assert [(path, status) for method, path, status, _ in ui["answers"] if method == "POST"] == [
        (endpoint, 409), (endpoint, 200),
    ]
    # No Settings write: the page's no-save media previews (ouroboros/remote_recipients.py) save nothing.
    assert not [exchange for exchange in ui["exchanges"] if exchange[0] == "POST"
                and not exchange[2].get("recipient_confirmation", {}).get("preview")]
    assert not host.ssh_calls()
    flush_misses()
    payload = json.dumps(misses, ensure_ascii=False)
    for item in (row, replacement):
        for identifier in (*item["ssh_host"].split("@"), item["engine_home"], item["label"]):
            assert identifier not in payload, identifier


def _items(document):
    """Each Agents row as the document on disk stores the roster (a JSON text or an object), by its id."""
    roster = document["OUROBOROS_SUBAGENTS"]
    roster = json.loads(roster) if isinstance(roster, str) else roster
    return {item["subagent_id"]: item for item in roster["items"]}


def test_main_pins_that_engines_own_account_and_an_agent_names_only_its_computer(engines_ui):
    """Models › Main: the remote source, its model from that engine and an account from that engine's roster, saved
    through Main's own Save, which writes Main and its pin and nothing else; Light offers no computer. Agents: a row's
    Computer is written beside the roster, never into it. A closed tunnel keeps Main's choice, said as not checked."""
    from playwright.sync_api import expect

    from ouroboros import remote_engines

    ui, host = engines_ui, engines_ui["host"]
    host.state["profiles"] = ROSTER
    roster = {"enabled": True, "items": [{"subagent_id": "helper", "recommended_use": "remote helper", "access": "full",
                                          "review_eligible": True, "route": {"kind": "agent_session", "target_id": "codex"}}]}
    # The owner already consented to what Main and the roles that follow it send to vps with its Codex source, for its
    # address, home and store, so choosing a model there again sends nothing new (the first consent itself:
    # tests/test_remote_recipients.py). Light, unchosen, follows Main onto that engine and Safety follows Light, so the
    # Save still asks where Safety checks actions (``_move_safety_checks``).
    confirmed = [{"engine": "vps", "ssh_host": host.rows[0]["ssh_host"], "engine_home": host.rows[0]["engine_home"],
                  "store": STORE, "principal": PRINCIPAL, "source": "codex", "scope": scope}
                 for scope in ("main", "light", "safety", "vision", "consciousness")]
    main_choice._seed(ui, {KEY: host.rows, "OUROBOROS_SUBAGENTS": json.dumps(roster),
                           "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.5", "OUROBOROS_ENGINE_SCOPES": json.dumps(confirmed)})
    assert remote_engines.check("vps")["ok"]
    page = main_choice._open(ui, tab="models/role/main")
    main = main_choice._row(page, "main")
    source = main.locator("select[data-model-role-source]")
    option = source.locator('optgroup[label="Remote engines"] option[value="remote:vps:codex"]')
    expect(option).to_have_text("On Build box · Codex (model)")
    source.select_option("remote:vps:codex")
    model = main.locator("[data-model-role-model]")
    model.click()
    suggestion = page.locator(f'#{model.get_attribute("aria-controls")} [data-model-value="gpt-6-remote"]')
    expect(suggestion).to_be_visible()
    suggestion.click()
    account = main.locator("select[data-model-role-account]")
    assert account.locator("option").evaluate_all("nodes => nodes.map(n => n.value)") == ["", "remote-main", "remote-spare"], \
        "that engine's accounts, never this computer's"
    account.select_option("remote-main")
    expect(main.locator("[data-model-role-status]")).to_contain_text("If Build box is unreachable, Main tries: gpt-5.5.")
    _frames(page, main, "remote-main-chosen")
    before, sent = main_choice._disk(ui), len(ui["exchanges"])
    press_editor_save(page, answer=_move_safety_checks)
    posts = [exchange for exchange in ui["exchanges"][sent:] if exchange[0] == "POST"]
    # The first write is refused with the question and saves nothing; the one carrying the owner's answer saves.
    assert [(status, answer.get("code")) for _m, _p, _b, status, answer in posts] == [
        (409, "remote_recipient_unconfirmed"), (200, None)], posts
    disk = main_choice._disk(ui)
    assert main_choice._lanes(ui) == {"OUROBOROS_MODEL": REMOTE_MAIN, "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.5"}, \
        "Main alone: no other role was authored (the seeded fallback stays as it was)"
    pins = disk.get("OUROBOROS_MODEL_ACCOUNTS") or {}
    assert (json.loads(pins) if isinstance(pins, str) else pins) == {"main": "remote-main"}
    assert disk[KEY] == before[KEY] == host.rows, "a computer's row is never rewritten by a role's Save"

    page = main_choice._open(ui, tab="models/role/light")
    light = main_choice._row(page, "light")
    assert not light.locator('select[data-model-role-source] option[value^="remote:"]').count(), "Main alone may answer there"

    form = roles.open_agent(ui, "helper")
    computer = form.locator('[data-subagent-field="computer"]')
    assert computer.locator("option").evaluate_all("nodes => nodes.map(n => n.value)") == ["", "local", "vps"]
    expect(form.locator("[data-subagent-computer-note]")).to_have_text(
        "Who decides where it runs: a request in chat first, then the agent, then Settings.")
    # One subscription agent: source, model, account and engine are four separate fields.
    for field in ("route", "model", "account", "computer"):
        assert form.locator(f'[data-subagent-field="{field}"]').count() == 1, field
    computer.select_option("vps")
    _frames(page, form, "agent-computer-chosen")
    press_editor_save(page)
    # One owner settings transaction writes the roster row and the agent's own Engine together (agent_computer_field.js:
    # the roster "and, when edited, OUROBOROS_SUBAGENT_COMPUTERS in one owner settings transaction"), so the Save's own
    # wait covers it: there is no second write, and nothing to poll for.
    def agents_on_disk():
        raw = main_choice._disk(ui).get("OUROBOROS_SUBAGENT_COMPUTERS") or {}
        return json.loads(raw) if isinstance(raw, str) else raw

    disk = main_choice._disk(ui)
    assert agents_on_disk() == {"helper": "vps"}, "the Engine beside the roster, from the same Save"
    route = _items(disk)["helper"]["route"]
    assert "engine" not in route and "workspace" not in route and not str(route["target_id"]).startswith("claudexor@"), route

    remote_engines.retire("vps")  # the tunnel closes: Main's saved choice stays, said as not checked
    page = main_choice._open(ui, tab="models/role/main")
    main = main_choice._row(page, "main")
    expect(main.locator("select[data-model-role-source] option:checked")).to_have_text(
        "On Build box · Codex (model) · not checked")
    _frames(page, main, "remote-main-not-connected")


def _move_safety_checks(page):
    """Main's Save on an engine where Safety's checker would follow it: nothing new goes there, yet where Safety checks
    actions is the owner's answer. The checker it has now has no key here, so only Move is open, and not preselected."""
    from playwright.sync_api import expect

    dialog = page.locator(".confirm-dialog-backdrop")
    expect(dialog).to_contain_text("What goes to a server engine")
    checker = dialog.locator("fieldset.recipient-checker")
    expect(checker).to_contain_text("Where Safety checks actions")
    expect(checker).to_contain_text("It has no key or local runtime here, so it could not answer.")
    expect(checker.locator('[data-checker="keep"]')).to_be_disabled()
    move = checker.locator('[data-checker="send"]')
    expect(move).to_be_enabled()
    expect(move).not_to_be_checked()
    move.check()
    dialog.locator("[data-confirm-ok]").click()


def test_owed_stops_a_removal_and_an_unread_status_are_said_on_the_list_and_the_page(engines_ui):
    """A stop Emergency Stop still owes on an engine is its head's chip and its page's line; Remove asks first and says
    those stops stay undelivered; the removed connection's owed stop stays on the list with how it can be delivered;
    a status read that fails is said, never painted as not checked."""
    from playwright.sync_api import expect

    from ouroboros import config, delegate_custody as custody, remote_stops

    ui, host = engines_ui, engines_ui["host"]
    main_choice._seed(ui, {KEY: host.rows})
    data = config.DATA_DIR
    owed_ref = {"kind": "remote", "connection": "vps", "ssh_host": host.rows[0]["ssh_host"],
                "engine_home": host.rows[0]["engine_home"], "store": host.state["store"], "principal": PRINCIPAL}
    run = custody.RunCustody(run_id="run-owed", task_id="t-owed", invocation_id="inv-owed", route_id="codex", model="m",
                             access="full", mode="ask", ledger_root=str(data), engine_ref=owed_ref,
                             daemon_store_id=host.state["store"])
    assert custody.record_started(data, run)
    remote_stops.record_owed_stops(data)
    page = main_choice._open(ui, tab="engines")
    head = _card(page).locator('[data-engine-name="vps"]')
    expect(head).to_contain_text("1 stop owed")
    _frames(page, _card(page), "remote-engines-owed")
    head.locator("[data-entry-open]").click()
    engine = settings_page(page, "engines/vps")
    expect(engine.locator("[data-engine-owed]")).to_have_text(
        "Emergency Stop: 1 run is not yet confirmed stopped on this computer; the stop is delivered when it answers this "
        "computer, and the work may continue there until then")
    expect(engine.locator("[data-engine-status]")).to_have_attribute("data-tone", "warn")
    _frames(page, engine, "remote-engine-owed")

    engine.locator("[data-editor-remove]").click()
    dialog = page.locator(".confirm-dialog-backdrop")
    expect(dialog).to_contain_text("Remove Build box?")
    expect(dialog).to_contain_text("Sessions already running there continue")
    expect(dialog).to_contain_text("removing it leaves those stops undelivered until it is saved again")
    _frames(page, dialog, "remote-engine-remove-asks")
    dialog.locator("[data-confirm-ok]").click()
    card = _card(page)
    expect(card.locator("[data-engine-result]")).to_have_text(  # the server's own sentence of what the removal did
        "Removed Build box. Remote engine Build box: this computer's tunnel to it is closed; work already running there "
        "continues on that host.", timeout=20_000)  # the removal closes the tunnel first: slower on a loaded Mac
    assert _rows(ui) == []
    expect(card.locator("[data-engine-owed]")).to_have_text(
        "Emergency Stop: 1 run is not yet confirmed stopped on vps, which is no longer saved; the stop is delivered "
        "only after a computer named vps with the same SSH destination and engine home is saved again, and the work "
        "may continue there until then.")
    _frames(page, card, "remote-engines-removed-owed")

    main_choice._seed(ui, {KEY: host.rows})
    page.route("**/api/engine-connections", lambda route: route.fulfill(status=500, json={"error": "store busy"}))
    page = main_choice._open(ui, tab="engines")
    expect(_card(page).locator('[data-engine-name="vps"]')).to_contain_text("Status unknown")
    open_settings(page, "engines/vps")
    engine = settings_page(page, "engines/vps")
    expect(engine.locator("[data-engine-status]")).to_have_text("Status unknown")
    expect(engine.locator("[data-engine-owed]")).to_contain_text("could not be read")
    _frames(page, engine, "remote-engine-status-unread")
    page.set_viewport_size(PHONE)  # a phone shows the engine's page alone; its Back leads to the list of engines
    assert go_back(page) == "engines"
    page.set_viewport_size(OWNER)
    page.unroute("**/api/engine-connections")


def test_an_engine_that_asks_for_a_sign_in_is_said_unavailable_and_never_added(engines_ui):
    """A saved engine whose SSH login needs a prompt (the stand's ``deny@`` destination): Check says Needs sign-in and
    offers no recipient, so the saved row's Trust engine control is not there at all, and the list's head carries the
    same word; nothing reads as Ready."""
    from playwright.sync_api import expect

    ui, host = engines_ui, engines_ui["host"]
    main_choice._seed(ui, {KEY: [{**host.rows[0], "ssh_host": "deny@vds", "trusted": False}]})
    page = main_choice._open(ui, tab="engines/vps")
    engine = settings_page(page, "engines/vps")
    engine.locator("[data-engine-check]").click()
    status = engine.locator("[data-engine-status]")
    expect(status).to_have_text("Needs sign-in", timeout=20_000)
    expect(status).to_have_attribute("data-tone", "warn")
    # A Check that could not answer proves no recipient: the consent card stays closed, so neither the trust nor the
    # saved row's control exists at all — not merely disabled.
    expect(engine.locator("[data-computer-consent]")).to_be_hidden()
    assert engine.locator("[data-computer-trust]").count() == 0, "no trust is offered for an engine that does not answer"
    assert engine.locator("[data-computer-connect]").count() == 0, "Add engine stays closed"
    _frames(page, engine, "computer-needs-sign-in")
    open_settings(page, "engines")
    head = _card(page).locator('[data-engine-name="vps"]')
    expect(head).to_contain_text("Needs sign-in", timeout=20_000)
    expect(head).not_to_contain_text("Ready")
    _frames(page, _card(page), "computers-needs-sign-in")


def test_a_direct_openrouter_agent_offers_no_engine(engines_ui):
    """Models paid by key (OpenRouter) use no engine (computers.js ``computersLead``): an agent whose source is a direct
    OpenRouter model has no Engine field, even with a server engine as Settings' default, while a subscription agent
    beside it keeps its own."""
    from playwright.sync_api import expect

    ui, host = engines_ui, engines_ui["host"]
    roster = {"enabled": True, "items": [
        {"subagent_id": "helper", "recommended_use": "remote helper", "access": "full",
         "route": {"kind": "agent_session", "target_id": "codex"}},
        {"subagent_id": "direct", "recommended_use": "direct OpenRouter model",
         "route": {"kind": "api_model", "target_id": "z-ai/glm-5.3"}}]}
    main_choice._seed(ui, {KEY: host.rows, "OUROBOROS_SUBAGENTS": json.dumps(roster),
                           "OUROBOROS_SUBAGENT_COMPUTERS": json.dumps({"helper": "vps"}),
                           "OUROBOROS_NEW_SESSIONS_COMPUTER": "vps"})
    expect(roles.open_agent(ui, "helper").locator('[data-subagent-field="computer"]')).to_have_count(1)
    form = roles.open_agent(ui, "direct")
    expect(form.locator('[data-subagent-field="route"]')).to_have_count(1)
    expect(form.locator('[data-subagent-field="computer"]')).to_have_count(0)
    _frames(ui["page"], form, "agent-openrouter-no-engine")

"""Two named keys of one provider and no built-in key: Settings asks which key Main uses (#2969).

The page talks to the real handlers over a temp data dir (fixture keys, no network): ``GET`` and
``POST /api/settings`` and ``POST /api/owner/safety-model``, which Save writes first when Main
changes. The owner picks a key in Main's existing source select, the question goes away, Save
writes Main on that key through the checker handler, and Light and Fallbacks the owner never set keep
following it. Saved or edited lanes, a blank and an unrelated Save stay exactly as the owner left them.
"""
from __future__ import annotations

import json
import os
from urllib.parse import urlparse

import pytest

from ouroboros.provider_models import CONNECTIONS_KEY
from tests import test_subscription_role_routes_browser as roles
from tests.settings_browser_helpers import open_settings, press_editor_save, commit_row
from tests.test_connection_aware_defaults import HOME, WORK

pytestmark = [pytest.mark.ui_browser]
subscription_ui = roles.subscription_ui
role_ui = roles.role_ui
QUESTION = "Main is not set yet. Choose the key it uses: OpenAI · work or OpenAI · home."
CHOSEN = "openai@work::gpt-5.6-terra"
SLOTS = ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")


@pytest.fixture
def real_settings(role_ui, tmp_path, monkeypatch):
    """``role_ui`` whose Settings reads and both Save writes reach the real gateway handlers.

    Every exchange is kept as ``(method, path, request body, status, response body)``."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    import server as srv
    from ouroboros import config as cfg
    from ouroboros.gateway import safety_settings, settings as gw

    environ = dict(os.environ)  # the handlers project what they save into this process's environment
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(cfg, "DATA_DIR", data_dir)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data_dir / "settings.json")
    monkeypatch.setattr(gw, "_apply_settings_save_side_effects", lambda *a, **kw: None)
    monkeypatch.setattr(gw, "_start_supervisor_if_needed_for_request", lambda *a, **kw: False)
    for key in (*cfg.SETTINGS_DEFAULTS, CONNECTIONS_KEY, "OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    app = Starlette(routes=[
        Route("/api/settings", srv.api_settings_get, methods=["GET"]),
        Route("/api/settings", gw.api_settings_post, methods=["POST"]),
        Route("/api/owner/safety-model", safety_settings.api_owner_safety_model, methods=["POST"]),
    ])
    app.state.drive_root, app.state.repo_dir = data_dir, tmp_path
    exchanges = []

    def forward(route):
        request = route.request
        path = urlparse(request.url).path
        headers = {key: value for key, value in request.headers.items()
                   if key.lower() == "content-type" or key.lower().startswith("x-ouroboros-")}
        if request.method == "POST":
            response = client.post(path, content=request.post_data_buffer, headers=headers)
        else:
            response = client.get(path, headers=headers)
        exchanges.append((request.method, path, request.post_data_json if request.method == "POST" else None,
                          response.status_code, response.json()))
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    cfg.reset_runtime_mode_baseline_for_tests()
    try:
        cfg.initialize_runtime_mode_baseline("advanced")
        with TestClient(app) as client:
            role_ui["page"].route("**/api/settings", forward)
            role_ui["page"].route("**/api/owner/safety-model", forward)
            yield {**role_ui, "data_dir": data_dir, "exchanges": exchanges, "client": client}
    finally:
        cfg.reset_runtime_mode_baseline_for_tests()
        os.environ.clear()
        os.environ.update(environ)


def _seed(ui, document):
    (ui["data_dir"] / "settings.json").write_text(json.dumps(document), encoding="utf-8")


def _disk(ui):
    return json.loads((ui["data_dir"] / "settings.json").read_text(encoding="utf-8"))


def _lanes(ui):
    """The model lanes the document on disk authors (the generic Save writes a whole document)."""
    return {key: value for key, value in _disk(ui).items() if key in SLOTS}


def _read(ui):
    return ui["client"].get("/api/settings").json()


def _open(ui, tab="models/role/main"):
    """Settings read afresh from the document on disk (a hash change alone would keep the loaded draft)."""
    page = ui["page"]
    if page.url.startswith(ui["url"]):
        ui["errors"].watch(page)  # the reload may cut off the earlier page's own reads
        page.reload()
    else:
        page.goto(ui["url"] + "/#settings")
    open_settings(page, tab)
    return page


def _row(page, slot):
    open_settings(page, 'models/role/' + slot)
    return page.locator(f'[data-model-role="{slot}"]')


def _choose_main(page, source="api:openai@work", model="gpt-5.6-terra"):
    main = _row(page, "main")
    main.locator("select[data-model-role-source]").select_option(source)  # a new source clears the model field
    main.locator("[data-model-role-model]").fill(model)
    main.locator("[data-model-role-model]").press("Escape")
    return main


def _save(ui):
    """Press Save and wait for its writes and its re-read; returns this Save's POSTs."""
    page, before = ui["page"], len(ui["exchanges"])
    press_editor_save(page)
    return [exchange for exchange in ui["exchanges"][before:] if exchange[0] == "POST"]


def _follows(value, key="openai@work"):
    return bool(value) and all(entry.strip().startswith(f"{key}::") for entry in value.split(",") if entry.strip())


def test_the_owner_chooses_mains_key_in_the_existing_source_select(real_settings):
    from playwright.sync_api import expect

    ui = real_settings
    _seed(ui, {CONNECTIONS_KEY: [WORK, HOME]})
    page = _open(ui)
    main = _row(page, "main")
    status = main.locator("[data-model-role-status]")
    source = main.locator("select[data-model-role-source]")
    expect(status).to_have_text(QUESTION)
    expect(status).to_have_attribute("data-tone", "warn")
    assert source.locator('option[value="api:openai@work"]').count() == 1
    assert source.locator('option[value="api:openai@home"]').count() == 1
    for width in (1360, 390):  # the question fits a phone's width as well
        page.set_viewport_size({"width": width, "height": 900})
        for scheme in ("light", "dark"):
            page.emulate_media(color_scheme=scheme)
            main.scroll_into_view_if_needed()
            assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth")
            roles.capture(page, f"main-connection-choice-asked-{scheme}-{width}")
    page.set_viewport_size({"width": 1360, "height": 900})
    # Light, Safety and the rest say nothing of it: the question is Main's alone.
    assert main.inner_text().count("Choose the key") == 1
    for slot in ('light', 'safety', 'vision', 'consciousness'):
        assert 'Choose the key' not in _row(page, slot).inner_text()
    main = _row(page, 'main')

    _choose_main(page)
    expect(status).not_to_have_text(QUESTION)
    assert status.get_attribute("data-tone") is None
    for scheme in ("light", "dark"):
        page.emulate_media(color_scheme=scheme)
        roles.capture(page, f"main-connection-choice-chosen-{scheme}")
    page.emulate_media(color_scheme="light")
    posts = _save(ui)
    assert [(path, status) for _m, path, _b, status, _r in posts] == [
        ("/api/owner/safety-model", 200)], posts
    assert _lanes(ui) == {"OUROBOROS_MODEL": CHOSEN}

    after = _read(ui)
    assert after["_meta"]["main_connection_choice"] == []
    rows = json.loads(after["OUROBOROS_SUBAGENTS"])["items"]
    assert rows and all(row["route"]["target_id"].startswith("openai@work::") for row in rows)
    assert _follows(after["OUROBOROS_MODEL_LIGHT"]) and _follows(after["OUROBOROS_MODEL_FALLBACKS"])
    page.reload()
    open_settings(page, 'models/role/main')
    expect(_row(page, "main").locator("[data-model-role-status]")).not_to_have_text(QUESTION)
    light = _row(page, "light")
    expect(light.locator("select[data-model-role-source]")).to_have_value("api:openai@work")
    expect(light.locator("[data-model-role-status]")).not_to_have_text("This source has no key in Accounts.")
    roles.capture(page, "main-connection-choice-saved-light")


SAFETY = "openai@home::gpt-5.6-luna"


@pytest.mark.parametrize("safety", ["inherited", "independent"])
def test_choosing_mains_key_leaves_unset_lanes_following_it_through_its_own_write(real_settings, safety):
    """Saving Main must not author the suggested Light and Fallbacks as independent choices."""
    from ouroboros.config import safety_configuration

    ui = real_settings
    document = {CONNECTIONS_KEY: [WORK, HOME], **({"OUROBOROS_MODEL_SAFETY": SAFETY} if safety == "independent" else {})}
    _seed(ui, document)
    page = _open(ui)
    _choose_main(page)
    posts = _save(ui)
    assert [status for *_rest, status, _r in posts] == [200], posts
    assert "not saved" not in page.locator("[data-editor-result]").inner_text()
    assert _lanes(ui) == {"OUROBOROS_MODEL": CHOSEN}, _disk(ui)
    disk = _disk(ui)
    assert disk.get("OUROBOROS_MODEL_SAFETY", "") == document.get("OUROBOROS_MODEL_SAFETY", "")
    after = _read(ui)
    assert _follows(after["OUROBOROS_MODEL_LIGHT"]) and _follows(after["OUROBOROS_MODEL_FALLBACKS"])
    checker = safety_configuration(disk)[0]
    assert checker == (SAFETY if safety == "independent" else after["OUROBOROS_MODEL_LIGHT"]), checker


def test_saved_and_edited_lanes_stay_exactly_as_the_owner_left_them(real_settings):
    ui = real_settings
    saved = {CONNECTIONS_KEY: [WORK, HOME], "OUROBOROS_MODEL_LIGHT": "openai@home::owner-light",
             "OUROBOROS_MODEL_FALLBACKS": ""}  # a saved Light on the other key and a saved blank chain
    _seed(ui, saved)
    page = _open(ui)
    _choose_main(page)
    assert [status for *_rest, status, _r in _save(ui)] == [200]
    assert _lanes(ui) == {"OUROBOROS_MODEL_LIGHT": "openai@home::owner-light", "OUROBOROS_MODEL_FALLBACKS": "",
                          "OUROBOROS_MODEL": CHOSEN}, _lanes(ui)

    # Each edited role saves independently; a role left alone still follows Main's key.
    _seed(ui, {CONNECTIONS_KEY: [WORK, HOME]})
    page = _open(ui)
    _choose_main(page)
    assert [status for *_rest, status, _r in _save(ui)] == [200]
    light = _row(page, "light")
    light.locator("select[data-model-role-source]").select_option("api:openai@home")
    light.locator("[data-model-role-model]").fill("owner-light")
    light.locator("[data-model-role-model]").press("Escape")
    assert [status for *_rest, status, _r in _save(ui)] == [200]
    assert _lanes(ui) == {"OUROBOROS_MODEL": CHOSEN, "OUROBOROS_MODEL_LIGHT": "openai@home::owner-light"}, _lanes(ui)
    assert _follows(_read(ui)["OUROBOROS_MODEL_FALLBACKS"])


def test_consciousness_uses_main_after_saving_and_leaving_for_chat(real_settings):
    from playwright.sync_api import expect

    from ouroboros.model_slots import MODEL_ROLE_OPTION_KEYS, MODEL_ROLE_SETTINGS, model_role_local_key
    from ouroboros.route_choice import following_route, live_route_scope
    from tests.settings_section_helpers import show_page
    from tests.settings_browser_helpers import HOLD_ROLE_SAVE

    ui = real_settings
    key = "OUROBOROS_MODEL_CONSCIOUSNESS"
    old = "openai@work::gpt-wake-old"
    tab = "models/role/consciousness"
    _seed(ui, {CONNECTIONS_KEY: [WORK, HOME], "OUROBOROS_MODEL": CHOSEN, key: old,
               "OUROBOROS_MODEL_LIGHT": "openai@home::owner-light", "OUROBOROS_MODEL_SAFETY": SAFETY})
    page = _open(ui, tab)
    editor = page.locator('[data-model-role="consciousness"]')
    source = editor.locator("select[data-model-role-source]")
    expect(editor.locator("[data-model-role-model]")).to_have_value("gpt-wake-old")
    with live_route_scope():
        assert following_route("consciousness") == (old, False)

    before = _disk(ui)
    start = len(ui["exchanges"])
    source.select_option(label="Uses Main")
    expect(source).to_have_value("inherit")
    save = editor.locator("[data-editor-save]")
    # Hold the first Save request, including a comparison GET on older clients.
    save.evaluate(HOLD_ROLE_SAVE, False)
    save.click()
    page.wait_for_function("() => Boolean(window.roleSaveGate.first)")
    show_page(page, "chat")
    expect(editor).to_be_hidden()
    assert _disk(ui) == before
    assert not any(m == "POST" for m, *_ in ui["exchanges"][start:])

    with page.expect_response(
        lambda r: r.request.method == "POST" and r.url == f"{ui['url']}/api/settings"
    ) as reply:
        page.evaluate("() => window.roleSaveGate.releaseFirst()")
    assert reply.value.status == 200 and reply.value.json()["status"] == "saved"
    expect(page.locator("#page-chat.active")).to_be_visible()

    disk = _disk(ui)
    assert disk.get(key, "") == ""  # Do not replace the override with a fixed copy of Main.
    role_keys = {*MODEL_ROLE_SETTINGS.values(), *MODEL_ROLE_OPTION_KEYS,
                 *(model_role_local_key(role) for role in MODEL_ROLE_SETTINGS)} - {key}
    assert {k: disk[k] for k in role_keys if k in disk} == {k: before[k] for k in role_keys if k in before}
    with live_route_scope():  # A new route read, not the browser's just-saved draft.
        assert following_route("consciousness") == (CHOSEN, False)
    _open(ui, tab)
    expect(source).to_have_value("inherit")
    posts = [(path, status) for m, path, _, status, _ in ui["exchanges"][start:] if m == "POST"]
    assert posts == [("/api/settings", 200)]


@pytest.mark.parametrize("connections", [[WORK], [WORK, HOME]], ids=["sole-named", "two-named"])
def test_an_unrelated_save_authors_no_model_lane(real_settings, connections):
    ui = real_settings
    _seed(ui, {CONNECTIONS_KEY: connections})
    shown = {key: _read(ui)[key] for key in SLOTS}
    page = _open(ui, "computer/advanced")
    open_settings(page, 'computer/advanced', 'OUROBOROS_TOOL_TIMEOUT_SEC')
    before = len(ui['exchanges'])
    assert commit_row(page, 'OUROBOROS_TOOL_TIMEOUT_SEC', 601).startswith('Saved')
    posts = [exchange for exchange in ui['exchanges'][before:] if exchange[0] == 'POST']
    assert [(path, status) for _m, path, _b, status, _r in posts] == [("/api/settings", 200)], posts
    assert _lanes(ui) == {} and _disk(ui)["OUROBOROS_TOOL_TIMEOUT_SEC"] == 601, _disk(ui)
    after = _read(ui)
    assert {key: after[key] for key in SLOTS} == shown
    assert after["_meta"]["main_connection_choice"] == ([] if len(connections) == 1 else ["openai@work", "openai@home"])


# A configured local model and a subscription Main with an empty chain: one tick of "Use the local model for this role"
# on the only, new fallback and Save write the box and that choice, and the chain, absent or a saved blank, stays as it
# was read. The local lane is named while the box is ticked (an absent chain's proposal; beside a saved blank, the
# choice); cleared, the box leaves that chain, never the label read as a network id. A chain someone wrote, a name ending
# in the label included, stays as written through both. An empty row the person did not tick, a second fallback behind a
# saved one and a saved one whose model the person erased stay choices still to make.
LOCAL_READY = {"OUROBOROS_MODEL": "claudexor::codex=gpt-test", "LOCAL_MODEL_SOURCE": "/fixture/test.gguf",
               "USE_LOCAL_FALLBACK": False}
FALLBACKS = "OUROBOROS_MODEL_FALLBACKS"
ONLY = "_local_fallback_only"  # the choice of the local runtime alone, kept beside a saved blank chain


def _fallback_page(ui, number, add=True):
    from tests.settings_browser_helpers import settings_page
    page = _open(ui, "models")
    if add:
        settings_page(page, "models").get_by_role("button", name="Add fallback", exact=True).click()
    else:
        open_settings(page, f"models/role/fallback/{number}")
    return page, settings_page(page, f"models/role/fallback/{number}")


def _sent(ui):
    """Press Save: its one write, the generic settings save, and the body it sent."""
    posts = _save(ui)
    assert [(path, status) for _m, path, _b, status, _r in posts] == [("/api/settings", 200)], posts
    return posts[0][2]


@pytest.mark.parametrize("chain", ["absent", "saved-blank"])
def test_one_tick_gives_the_only_fallback_the_local_lane_and_clearing_it_leaves_none(real_settings, chain):
    from playwright.sync_api import expect
    ui = real_settings
    found = {FALLBACKS: ""} if chain == "saved-blank" else {}
    _seed(ui, {**LOCAL_READY, **found})
    page, row = _fallback_page(ui, 1)
    expect(row.locator("[data-model-role-model]")).to_have_value("")
    row.locator("[data-model-local]").check()
    sent = _sent(ui)
    # The box and the choice; the chain is not written and stands on its read token.
    assert sent["USE_LOCAL_FALLBACK"] is True and sent[ONLY] is True and FALLBACKS not in sent and "unset" not in sent, sent
    assert FALLBACKS in sent["if_unchanged"], sent
    disk = _disk(ui)
    kept = lambda values: {key: values[key] for key in (FALLBACKS, ONLY) if key in values}  # noqa: E731
    assert (kept(disk), disk["USE_LOCAL_FALLBACK"]) == ({**found, **({ONLY: True} if found else {})}, True), disk
    assert disk["OUROBOROS_MODEL"] == LOCAL_READY["OUROBOROS_MODEL"], disk
    read = _read(ui)
    assert (read[FALLBACKS], read["USE_LOCAL_FALLBACK"]) == ("claudexor::codex=gpt-test (local)", True), read
    page = _open(ui, "models/role/fallback/1")
    row = page.locator('[data-settings-page="models/role/fallback/1"]')
    expect(row.locator("[data-model-local]")).to_be_checked()
    expect(row.locator("[data-model-role-status]")).to_contain_text("Uses the local runtime.")

    # Cleared, the box leaves the chain it found: the label it showed was never saved, so no network id is left behind.
    row.locator("[data-model-local]").uncheck()
    sent = _sent(ui)
    assert sent["USE_LOCAL_FALLBACK"] is False and FALLBACKS not in sent and "unset" not in sent, sent
    disk, read = _disk(ui), _read(ui)
    assert (kept(disk), disk["USE_LOCAL_FALLBACK"]) == (found, False), disk
    assert (read[FALLBACKS], read["USE_LOCAL_FALLBACK"]) == ("", False), read


@pytest.mark.parametrize("removed", ["now", "earlier"])
def test_the_only_local_fallback_removed_is_added_again_from_an_empty_row(real_settings, removed):
    """Remove of the only, local fallback clears its box with it; a removal saved before this left the box on. Add opens
    the same empty row after either, its box unticked, and one tick gives the local model back."""
    from playwright.sync_api import expect
    from tests.settings_browser_helpers import settings_page
    ui = real_settings
    _seed(ui, {**LOCAL_READY, "USE_LOCAL_FALLBACK": True, **({FALLBACKS: ""} if removed == "earlier" else {})})
    if removed == "now":
        models = settings_page(_open(ui, "models"), "models")
        models.locator("[data-fallback-remove]").click()
        ui["page"].locator("[data-confirm-ok]").click()
        expect(models.locator("[data-entry-result]")).to_contain_text("Removed")
        assert (_disk(ui).get(FALLBACKS), _disk(ui)["USE_LOCAL_FALLBACK"]) == ("", False), _disk(ui)
    _page, row = _fallback_page(ui, 1)
    expect(row.locator("[data-model-role-model]")).to_have_value("")
    expect(row.locator("[data-model-local]")).not_to_be_checked()
    row.locator("[data-model-local]").check()
    sent = _sent(ui)
    assert sent[ONLY] is True and FALLBACKS not in sent and "unset" not in sent, sent
    disk, read = _disk(ui), _read(ui)
    assert (disk[FALLBACKS], disk[ONLY], disk["USE_LOCAL_FALLBACK"]) == ("", True, True), disk
    assert read[FALLBACKS] == "claudexor::codex=gpt-test (local)", read


@pytest.mark.parametrize("chain", ["claudexor::codex=gpt-other", "claudexor::codex=gpt-test (local)"],
                         ids=["another-model", "a-name-ending-in-the-label"])
def test_the_box_leaves_a_written_chain_as_written(real_settings, chain):
    """A saved fallback's box changes the lane alone: the chain stays exactly as written, never unset or read anew."""
    ui = real_settings
    _seed(ui, {**LOCAL_READY, FALLBACKS: chain})
    for checked in (True, False):
        page = _open(ui, "models/role/fallback/1")
        page.locator('[data-settings-page="models/role/fallback/1"] [data-model-local]').set_checked(checked)
        sent = _sent(ui)
        assert sent["USE_LOCAL_FALLBACK"] is checked and FALLBACKS not in sent and "unset" not in sent, sent
        assert _lanes(ui) == {"OUROBOROS_MODEL": LOCAL_READY["OUROBOROS_MODEL"], FALLBACKS: chain}, _disk(ui)
        assert _disk(ui)["USE_LOCAL_FALLBACK"] is checked, _disk(ui)
        assert _read(ui)[FALLBACKS] == chain


@pytest.mark.parametrize("authorship", ["absent", "saved-blank-with-local-only", "literal"])
def test_one_save_cannot_put_a_window_on_the_fallback_that_clearing_local_removes(real_settings, authorship):
    from playwright.sync_api import expect

    ui = real_settings
    label, lane, window = "claudexor::codex=gpt-test (local)", "USE_LOCAL_FALLBACK", "OUROBOROS_MODEL_CONTEXT_WINDOWS"
    seed = {**LOCAL_READY, lane: True}
    if authorship == "literal":
        seed[FALLBACKS] = label
    elif authorship == "saved-blank-with-local-only":
        seed.update({FALLBACKS: "", ONLY: True})
    _seed(ui, seed)
    assert _read(ui)[FALLBACKS] == label
    page, row = _fallback_page(ui, 1, add=False)
    row.locator("[data-model-local]").uncheck()
    row.locator(".model-role-details summary").click()
    field, save = row.locator("[data-model-role-context]"), row.locator("[data-editor-save]")
    field.fill("48000")
    if authorship == "literal":
        sent = _sent(ui)
        assert (sent[lane], sent[window], FALLBACKS in sent) == (False, {"fallback": [48000]}, False)
        assert _disk(ui)[FALLBACKS] == label
        assert json.loads(_read(ui)[window])["fallback"] == [48000]
        return

    before = (ui["data_dir"] / "settings.json").read_bytes()
    for _attempt in range(2):
        exchanges = len(ui["exchanges"])
        with page.expect_response(lambda res: res.request.method == "POST" and res.url.endswith("/api/settings")):
            save.click()
        expect(row.locator("[data-editor-result]")).to_contain_text("Choose a fallback model before saving its options")
        expect(save).to_be_enabled()
        posts = [entry for entry in ui["exchanges"][exchanges:] if entry[0] == "POST"]
        assert len(posts) == 1
        _, _, sent, status, reply = posts[0]
        assert (status, reply["saved"], sent[lane], sent[window]) == (400, False, False, {"fallback": [48000]})
        assert FALLBACKS not in sent
        assert (ui["data_dir"] / "settings.json").read_bytes() == before
        expect(row.locator("[data-model-local]")).not_to_be_checked()
        expect(field).to_have_value("48000")


@pytest.mark.parametrize("case", ["unticked", "behind-a-saved-fallback", "saved-fallback-erased"])
def test_an_unfinished_fallback_is_still_refused(real_settings, case):
    from playwright.sync_api import expect
    ui = real_settings
    seeded = {**LOCAL_READY, **({"OUROBOROS_MODEL_FALLBACKS": "claudexor::codex=gpt-other"} if case != "unticked" else {})}
    _seed(ui, seeded)
    page, row = _fallback_page(ui, 2 if case == "behind-a-saved-fallback" else 1, add=case == "unticked")
    if case == "saved-fallback-erased":
        row.locator("[data-model-role-model]").fill("")  # the only, saved fallback: its model erased, no new row
    if case != "unticked":
        row.locator("[data-model-local]").check()
    before = len(ui["exchanges"])
    row.locator("[data-editor-save]").click()
    expect(row.locator("[data-editor-result]")).to_contain_text("choose a model or remove this fallback")
    assert [exchange for exchange in ui["exchanges"][before:] if exchange[0] == "POST"] == []
    assert _disk(ui) == seeded

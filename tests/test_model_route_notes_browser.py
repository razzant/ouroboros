"""Settings › Models says, under a model, what its server showed of its chat template (web/modules/model_roles.js,
chat_model_routes.js ``routeNoteInto``; the preview's ``route_notes``, ouroboros/local_role_order.py).

A role's page on the person's own server is opened at the owner's two widths (282 and 581 px), dark and light: the
line about a rebuilt request, or about a conversation without tools, stands dated on a line of its own under the
model's facts, with the one step that removes it on that kind of server, and nothing scrolls sideways. A route
without such facts draws nothing. The settings server is test_settings_tools_models_browser's fake; nothing is
written."""
from __future__ import annotations

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings
from tests.test_settings_tools_models_browser import FITS, _page, _settled

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

SIZES = [(282, 640), (581, 740)]
OWN_SERVER = {"OUROBOROS_MODEL": "openai-compatible::fixture-model", "OPENAI_COMPATIBLE_BASE_URL": "http://127.0.0.1:8080/v1",
              "OPENAI_COMPATIBLE_API_KEY": "***set***"}
SEEN = "2026-12-03T10:00:00+00:00"
NOTES = {
    "rebuilt request": ([{"fact": "turns", "path": "server", "seen": SEEN}],
                        "The chat template here refuses the ordinary request from Ouroboros, so Ouroboros rebuilds each "
                        "request in a form it accepts (seen 3 Dec). Serving the model's official chat template, or a newer "
                        "build of this model where one exists, removes the rebuild."),
    "no tools": ([{"fact": "tools", "path": "server", "seen": SEEN, "source": "refusal"}],
                 "A tool call and its result were refused in every form Ouroboros can send (seen 3 Dec). Usually the chat "
                 "template has no tool support, so here the model can only converse. For tools, use a model or build "
                 "whose chat template supports them."),
    "stated without tools": ([{"fact": "tools", "path": "server", "seen": SEEN, "source": "server"}],
                             "The server reports that this chat template does not include tool definitions (seen 3 Dec). "
                             "Expect conversation only with this setup. For tools, use a model or build whose chat "
                             "template supports them."),
    "Ollama without tools": ([{"fact": "tools", "path": "ollama", "seen": SEEN, "source": "ollama"}],
                             "Ollama reports that this model supports chat without tools (seen 3 Dec). For tools on this "
                             "route, choose an Ollama model or tag that lists tool support."),
}


def _preview(notes):
    """The preview of Main's route as the server answers it, with ``notes`` its route facts."""
    def answer(query):
        return {"route": {"provider": "openai-compatible", "model": query["model"][0], "base_url": OWN_SERVER[
                    "OPENAI_COMPATIBLE_BASE_URL"], "use_local": False, "options": None},
                "response_limit": {"max_output_tokens": 0, "status": "unknown", "source": "none", "observed_at": "",
                                   "stale": False, "route_fp": "fixture"},
                "window": {"tokens": 81_920, "kind": "total", "reserve": 8_192, "source": "provider_metadata",
                           "observed_at": SEEN, "contradiction": None, "retired_ack": {}, "usable": 73_728,
                           "admitted": 73_728},
                "window_route": {}, "window_ack": False, "route_notes": notes if query.get("role") == ["main"] else []}
    return answer


@pytest.mark.parametrize("width,height", SIZES)
@pytest.mark.parametrize("theme", ["dark", "light"])
@pytest.mark.parametrize("case", sorted(NOTES))
def test_a_line_under_the_model_says_what_its_server_showed_of_its_chat_template(subscription_ui, width, height,
                                                                                theme, case):
    from playwright.sync_api import expect

    notes, words = NOTES[case]
    subscription_ui["backend"]["response_preview"] = _preview(notes)
    page, server = _page(subscription_ui, width, height, theme, **OWN_SERVER)
    open_settings(page, "models/role/main")
    editor = _settled(page, "models/role/main")
    line = editor.locator("[data-model-route-note]")
    expect(line).to_have_text(words)
    expect(line).to_be_visible()
    # A line of its own: as wide as the row's notes, below the model's own facts.
    assert line.evaluate("el => el.getBoundingClientRect().width >= el.parentElement.getBoundingClientRect().width - 1")
    assert line.evaluate("""el => [...el.parentElement.children].filter((other) => other !== el && other.getClientRects()
        .length && other.matches('[data-model-role-status]')).every((other) => other.getBoundingClientRect().bottom
        <= el.getBoundingClientRect().top + 1)""")
    line.scroll_into_view_if_needed()
    assert editor.evaluate(FITS) == {"page": 0, "doc": 0, "out": []}, (case, width, theme)
    setup_browser.capture(page, f"route-note-{case.replace(' ', '-')}-{width}x{height}-{theme}")
    assert not server.posts
    page.close()


def test_a_route_without_such_facts_draws_no_line(subscription_ui):
    from playwright.sync_api import expect

    subscription_ui["backend"]["response_preview"] = _preview([])
    page, server = _page(subscription_ui, 581, 740, "dark", **OWN_SERVER)
    open_settings(page, "models/role/main")
    editor = _settled(page, "models/role/main")
    expect(editor.locator(".model-role-context [data-model-context-note]")).to_contain_text("82k tokens")
    expect(editor.locator("[data-model-route-note]")).to_be_hidden()
    assert editor.locator("[data-model-route-note]").text_content() == ""
    assert not server.posts
    page.close()

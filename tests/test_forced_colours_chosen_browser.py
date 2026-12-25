"""What marks the chosen place, page, tab, filter, segment or option when forced colours drop every fill (docs/DESIGN.md
"A selected state is not exempt from contrast" and the column, owner 27.11.2026): its words are underlined, and only
its words: never the time, line of words, count, badge or note beside them, and nothing that is not chosen. An
icon-only rail glyph, which shows no words, takes the system highlight as its edge.

Read by paint, so a rule's spelling, grouping or order neither fools nor trips it: each part is shot, then shot again
with every underline switched off, and a part whose pixels change is underlined. The sidebar and Settings are the real
SPA; the tabs, segments, model suggestions and a composer strip come from the product's own renderers on its page.
Both engines, under Playwright's emulation of the forced-colors media feature (a real High Contrast palette is not
run). Uses the static-server/API fixture; never starts the runtime or reads live data.
"""
from __future__ import annotations

import io
import re

import pytest
from PIL import Image

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import open_settings
from tests.test_design_system_gate_browser import PROJECTS, rest, settle
from tests.test_shell_interactions_browser import open_project
from tests.test_status_marks_nav_browser import open_app, snapshot

subscription_ui = setup_browser.subscription_ui
pytestmark = [pytest.mark.ui_browser]

# The box of a part on screen: an element, or a piece of its words (a count written in the same line as a name).
# The underline lies under the words' baseline, in their descent; three pixels under the box keep it whole.
BOX = """([selector, words]) => {
    const node = document.querySelector(selector);
    if (!node) return null;
    node.scrollIntoView({block: 'nearest', inline: 'nearest'});
    let box = words === null ? node.getBoundingClientRect() : null;
    const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
    for (let text = words === null ? null : walker.nextNode(); text && !box; text = walker.nextNode()) {
        const at = text.data.indexOf(words);
        if (at < 0) continue;
        const range = document.createRange();
        range.setStart(text, at);
        range.setEnd(text, at + words.length);
        box = range.getBoundingClientRect();
    }
    return box && box.width && box.height ? {x: box.x, y: box.y, width: box.width, height: box.height + 3} : null;
}"""
NO_UNDERLINE = "*, *::before, *::after { text-decoration-line: none !important; }"


def _pixels(page, box):
    return Image.open(io.BytesIO(page.screenshot(clip=box))).convert("RGB").tobytes()


def underlined(page, parts):
    """{name: whether its words are underlined} for each (name, selector, words or None)."""
    found = {}
    for name, selector, words in parts:
        box = page.evaluate(BOX, [selector, words])
        assert box, f"{name}: nothing of {selector} {words or ''} is on screen"
        drawn = _pixels(page, box)
        style = page.add_style_tag(content=NO_UNDERLINE)
        found[name] = _pixels(page, box) != drawn
        style.evaluate("node => node.remove()")
    return found


def expect(page, parts, chosen):
    """Assert that exactly the parts named in ``chosen`` are underlined."""
    found = underlined(page, parts)
    wrong = {name: "underlined" if drawn else "plain" for name, drawn in found.items() if drawn != (name in chosen)}
    assert not wrong, wrong


EDGE = """(selector) => {
    const probe = document.createElement('i');
    probe.style.color = 'Highlight';
    document.body.append(probe);
    const highlight = getComputedStyle(probe).color;
    probe.remove();
    return getComputedStyle(document.querySelector(selector)).borderTopColor === highlight;
}"""


@pytest.fixture(params=["chromium", "webkit"])
def forced_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    ui = request.getfixturevalue("subscription_ui")
    ui["engine"] = request.param
    return ui


def forced(page):
    page.emulate_media(forced_colors="active", reduced_motion="reduce")
    settle(page)


def test_the_chosen_place_underlines_its_name_and_nothing_beside_it(forced_ui):
    """Main's card, a Project row, the rail and Settings in the real SPA: the place in front underlines its name alone
    (Main's name and Main Chat; a Project's name, never its time or its line of words); a section's chosen row beside
    its page underlines its title, never its answer; a chosen filter on Agents underlines its words, never its count; a
    chosen choice on Permissions underlines its label, never the badge beside it or its note; the rail's chosen glyph
    is edged in the highlight and the others are not."""
    first = PROJECTS[0]["id"]
    page, _sync = open_app(forced_ui, 1230, 838, snapshot(work=[first]))
    try:
        forced(page)
        row = f'#nav-projects-list [data-project-id="{first}"]'
        place = [("Main's name", ".nav-ouro .nav-ouro-name", None), ("Main Chat", ".nav-ouro .nav-row-label", None),
                 ("a Project's name", f"{row} .nav-row-label", None), ("its time", f"{row} .nav-project-time", None),
                 ("its line", f"{row} .nav-project-says", None)]
        assert page.locator(".nav-ouro").evaluate("node => node.classList.contains('active')")
        expect(page, place, {"Main's name", "Main Chat"})
        open_project(page)
        page.wait_for_function("(row) => document.querySelector(row)?.classList.contains('active')", arg=row)
        expect(page, place, {"a Project's name"})

        settings, files = '.nav-rail [data-nav-page="settings"]', '.nav-rail [data-nav-page="files"]'
        assert not page.evaluate(EDGE, settings)
        open_settings(page, "agents")
        rest(page)
        assert page.evaluate(EDGE, settings) and not page.evaluate(EDGE, files)
        chosen = '#page-settings .section-row[aria-current="page"]'
        other = '#page-settings .section-row:not([aria-current="page"])'
        assert page.locator(f"{chosen} .section-row-answer").inner_text().strip(), "the chosen row says its answer"
        # The chip's words and its count, read as a person reads them, whatever elements hold them.
        chip = '#page-settings [data-agents-filter][aria-pressed="true"]'
        words, count = re.fullmatch(r"\s*(.*?)\s+(\d+)\s*", page.locator(chip).inner_text()).groups()
        expect(page, [("the chosen row's title", f"{chosen} .section-row-title", None),
                      ("its answer", f"{chosen} .section-row-answer", None),
                      ("another row's title", f"{other} .section-row-title", None),
                      ("the chosen filter's words", chip, words),
                      ("its count", chip, count),
                      ("another filter", '#page-settings [data-agents-filter][aria-pressed="false"]', None)],
               {"the chosen row's title", "the chosen filter's words"})

        open_settings(page, "permissions", "OUROBOROS_RUNTIME_MODE")
        rest(page)
        access = '#page-settings [data-setting-row="OUROBOROS_RUNTIME_MODE"]'
        chosen = f'{access} .settings-choice[aria-checked="true"]'
        other = f'{access} .settings-choice[aria-checked="false"]'
        label = page.locator(f"{chosen} .settings-choice-name").inner_text().strip()
        # While a restart waits the chosen option says so beside its label (settings_controls.js paints the words).
        page.locator(f"{chosen} [data-setting-mark]").evaluate("node => { node.textContent = 'After restart'; }")
        expect(page, [("the chosen label", f"{chosen} .settings-choice-name", label),
                      ("its badge", f"{chosen} .settings-choice-mark", None),
                      ("its note", f"{chosen} .settings-choice-note", None),
                      ("another label", f"{other} .settings-choice-name", None)],
               {"the chosen label"})
    finally:
        setup_browser.capture(page, f"forced-chosen-place-{forced_ui['engine']}")
        page.close()


CONTROLS = """async () => {
    const host = document.createElement('div');
    host.id = 'forced-controls';
    // Over the room, under the popover layer (ui.css --z-popover), where the model list opens outside this host.
    host.style.cssText = 'position:fixed;inset:0;z-index:calc(var(--z-popover) - 1);overflow:auto;padding:16px;'
        + 'background:var(--bg-primary)';
    document.body.append(host);
    const header = await import('/static/modules/page_header.js');
    host.insertAdjacentHTML('beforeend', header.renderTabStrip({dataAttr: 'data-probe-tab', active: 'overview',
        items: [{value: 'overview', label: 'Overview', pillId: 'probe-pill'}, {value: 'history', label: 'History'}]}));
    const pill = host.querySelector('#probe-pill');
    pill.textContent = '3';
    pill.hidden = false;
    host.insertAdjacentHTML('beforeend', header.renderSegmentedField({target: 'probe', chosen: 'low',
        options: [{value: 'low', label: 'Low'}, {value: 'high', label: 'High'}]}));
    // Setup's three appearance choices, as theme.js writes them into its control.
    host.insertAdjacentHTML('beforeend', '<div class="theme-choice-group" role="radiogroup">'
        + '<button type="button" class="theme-choice" role="radio" aria-checked="true">Light</button>'
        + '<button type="button" class="theme-choice" role="radio" aria-checked="false">Dark</button></div>');
    // The composer's Subagents strip, open, Auto chosen (the Context strip is the same .chat-seg).
    const subagents = await import('/static/modules/composer_subagents.js');
    const choice = subagents.createSubagentsChoice({});
    const capsule = document.createElement('div');
    capsule.className = 'chat-capsule chat-subagents-mode';
    capsule.append(choice.strip);
    host.append(capsule);
    choice.paint(subagents.subagentsView('auto'));
    // Model suggestions, one with its price and one without; last, so the open list covers nothing measured.
    const picker = await import('/static/modules/model_chooser.js');
    host.insertAdjacentHTML('beforeend', picker.modelChooserHtml('aria-label="Model"', '', 'probe-models',
        [{value: 'Model A', meta: '$1 / $2'}, 'Model B']));
    picker.bindModelChooser(host.querySelector('[data-model-chooser]'));
    host.style.paddingBottom = '200px';
    return true;
}"""


def test_a_chosen_tab_segment_or_choice_underlines_its_words_alone(forced_ui):
    """The product's own tab strip, segment strip, setup's appearance choices, the composer's mode strip and model
    suggestions on its page: the chosen one's words are underlined (among suggestions, the one the keyboard is on, which
    Enter takes), never the count pill beside a tab's words or the price beside a model's name, and the others are
    not."""
    page = forced_ui["new_page"](viewport={"width": 900, "height": 700})
    try:
        page.goto(forced_ui["url"] + "/")
        page.wait_for_selector("#chat-input", state="attached")
        forced(page)
        page.evaluate(CONTROLS)
        settle(page)
        # Scoped to this overlay: the app's own composer behind it holds strips and segments of the same classes.
        on = "#forced-controls"
        expect(page, [("the chosen tab", f'{on} [data-probe-tab="overview"]', "Overview"),
                      ("its count", f"{on} #probe-pill", None),
                      ("another tab", f'{on} [data-probe-tab="history"]', "History"),
                      ("the chosen segment", f'{on} [data-effort-value="low"]', None),
                      ("another segment", f'{on} [data-effort-value="high"]', None),
                      ("the chosen appearance", f'{on} .theme-choice[aria-checked="true"]', None),
                      ("another appearance", f'{on} .theme-choice[aria-checked="false"]', None),
                      ("the chosen mode", f'{on} .chat-seg[aria-checked="true"] .chat-seg-text', None),
                      ("another mode", f'{on} .chat-seg[aria-checked="false"] .chat-seg-text', None)],
               {"the chosen tab", "the chosen segment", "the chosen appearance", "the chosen mode"})
        # The keyboard walks the suggestions; the option it is on is the one Enter takes.
        page.locator(f"{on} [data-model-chooser]").focus()
        page.keyboard.press("ArrowDown")
        page.wait_for_selector('#probe-models [aria-selected="true"]')
        priced, plain = '#probe-models [data-model-value="Model A"]', '#probe-models [data-model-value="Model B"]'
        suggestions = [("a priced model's name", f"{priced} .ui-model-option-name", None),
                       ("its price", f"{priced} .ui-model-option-meta", None), ("a plain model", plain, None)]
        expect(page, suggestions, {"a priced model's name"})
        page.keyboard.press("ArrowDown")
        page.wait_for_selector(f'{plain}[aria-selected="true"]')
        expect(page, suggestions, {"a plain model"})
    finally:
        setup_browser.capture(page, f"forced-chosen-controls-{forced_ui['engine']}")
        page.close()


READER = """async () => {
    const {createDocumentReader} = await import('/static/modules/document_reader.js');
    window.forcedReader = createDocumentReader({actions: {open() {}, download() {}}});
    return window.forcedReader.open({kind: 'markdown', reader: {base64: btoa('# Notes\\n\\nA short document.')},
        filename: 'notes.md', meta: 'MD', canOpen: true});
}"""


def test_the_readers_chosen_view_underlines_its_word_alone(forced_ui):
    """The document reader's view (#4373 item 7, owner 27.11.2026) is the shared strip, so when forced colours drop its
    fill the chosen view's word is underlined and the other's is not, whichever is chosen."""
    page = forced_ui["new_page"](viewport={"width": 900, "height": 700})
    try:
        page.goto(forced_ui["url"] + "/")
        page.wait_for_selector("#chat-input", state="attached")
        forced(page)
        assert page.evaluate(READER)
        page.wait_for_selector("dialog.document-reader .document-reader-views:not([hidden])")
        rest(page)
        views = [("Formatted", 'dialog.document-reader [data-reader-view="formatted"]', "Formatted"),
                 ("Source", 'dialog.document-reader [data-reader-view="source"]', "Source")]
        expect(page, views, {"Formatted"})
        page.locator('dialog.document-reader [data-reader-view="source"]').click()
        page.wait_for_selector('dialog.document-reader .document-reader-source')
        rest(page)  # the words' ink eases to its new tone (--motion-tone); read the strip once it has
        expect(page, views, {"Source"})
    finally:
        setup_browser.capture(page, f"forced-chosen-reader-{forced_ui['engine']}")
        page.close()


# The field that takes a dragged file: whether its edge is the system highlight at rest, while a file is held over the
# window (a files drag dispatched at the sidebar, as a desktop's drag reaches it) and once the file has left it.
LIT_FIELD = """() => {
    const probe = document.createElement('i');
    probe.style.color = 'Highlight';
    document.body.append(probe);
    const highlight = getComputedStyle(probe).color;
    probe.remove();
    const field = document.querySelector('#page-chat .chat-field'), at = document.querySelector('#primary-sidebar');
    const edged = () => { const style = getComputedStyle(field);
        return style.outlineStyle !== 'none' && parseFloat(style.outlineWidth) > 0 && style.outlineColor === highlight; };
    const transfer = new DataTransfer();
    transfer.items.add(new File(['dropped'], 'dropped.txt', {type: 'text/plain'}));
    const fire = (type) => at.dispatchEvent(new DragEvent(type, {bubbles: true, cancelable: true, dataTransfer: transfer}));
    const rest = edged();
    fire('dragenter');
    fire('dragover');
    const held = {lit: Boolean(field.closest('.drag-active')), edged: edged()};
    fire('dragleave');
    return {rest, held, after: {lit: Boolean(field.closest('.drag-active')), edged: edged()}};
}"""


def test_the_field_that_takes_a_dragged_file_is_edged_in_the_highlight(forced_ui):
    """The field that receives a dragged file is lit by a fill (docs/DESIGN.md "Composer owner controls"), which
    forced colours drop: while the file is held over the window the field is edged in the system highlight instead,
    and at rest and once the file has left it keeps its ordinary edge."""
    page, _sync = open_app(forced_ui, 1230, 838, snapshot())
    try:
        forced(page)
        seen = page.evaluate(LIT_FIELD)
        assert seen == {"rest": False, "held": {"lit": True, "edged": True}, "after": {"lit": False, "edged": False}}, seen
    finally:
        setup_browser.capture(page, f"forced-lit-field-{forced_ui['engine']}")
        page.close()

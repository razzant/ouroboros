"""Settings in a browser test (docs/DESIGN.md "Settings"): open a path, read a home row's answer, commit a row and
wait for its result line, open an entry's editor and press its Save.

Settings has no URL: a path is opened through the shell's opener (the loopback debug hook ``window.__ouroSettings``,
the same function app.js's ``openSettings`` calls), so a test reaches a page the way any caller does. The hooks are
the shell's (settings.js: ``[data-settings-home]``, ``[data-settings-page]``, ``[data-shell-back]``), the home's
(settings_home.js: ``[data-settings-open]``, ``[data-settings-answer]``, the card ``[data-settings-card]`` with its
rows ``[data-needs]``, the search field ``#settings-search`` and a result ``[data-settings-result]``) and the row
helper's (settings_controls.js:
``[data-setting-row]``, ``[data-setting-control]``, ``[data-setting-result]``; an editor's ``[data-entry-id]``,
``[data-editor-save]``, ``[data-editor-result]``). The pages that moved to Extensions (MCP servers, a skill's form, the
skill sources) keep their old addresses: the opener shows them in ``#page-skills``, and the helpers read whichever
section is shown."""
from __future__ import annotations

from urllib.parse import urlparse

SETTINGS = "#page-settings"
HOME = f"{SETTINGS} [data-settings-home]"
EXTENSIONS = "#page-skills"

# An install in a left-to-right and in a right-to-left language: the fields the page reads of the gateway's answer
# (gateway/ui_i18n.py memory_payload), a profile and no words of its own, so labels stay English and only the
# direction differs.
LANGUAGES = {direction: {"language": tag, "chosen": True, "english": False, "revision": 1, "entries": {},
                         "profile": {"label": label, "instruction": "", "direction": direction, "lexicon_chars": 0}}
             for direction, tag, label in (("ltr", "es", "Español"), ("rtl", "ar", "العربية"))}


def install_language(page, language):
    """Before the page opens: every GET /api/ui/i18n answers `language`, the boot's and the one after each socket open
    (app.js refreshDictionary), so no later read takes the direction back. A page route answers before the fixture's
    catch-all."""
    page.route(lambda url: urlparse(url).path == "/api/ui/i18n", lambda route: route.fulfill(json=language))
    page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))


def wait_language(page, language):
    """`language` is applied (i18n.js applyPayload): <html lang> is its tag, `dir` its profile's."""
    page.wait_for_function("([lang, dir]) => document.documentElement.lang === lang && document.documentElement.dir === dir",
                           arg=[language["language"], "rtl" if language["profile"]["direction"] == "rtl" else ""])


def in_extensions(path: str) -> bool:
    """A page of Extensions (settings_pages.js ``extensionsPageOf``): its old Settings address opens it there."""
    head = str(path or "").split("/")[0]
    return head in {"tools", "skill"} or path == "skill-sources"


def settings_page(page, path: str = ""):
    """The locator of the level showing `path` ('' is the home); a page of Extensions is drawn in that place."""
    if not path:
        return page.locator(HOME)
    return page.locator(f'{EXTENSIONS if in_extensions(path) else SETTINGS} [data-settings-page="{path}"]')


def open_settings(page, path: str = "", row: str = "", *, timeout: float = 10_000):
    """Show Settings at `path`, revealing `row` when given, and wait until that level is visible."""
    page.wait_for_function("() => Boolean(window.__ouroSettings)", timeout=timeout)
    opened = page.evaluate("([path, row]) => window.__ouroSettings.open(path, { row, map: true })", [path, row])
    assert opened is not False, f"Settings refused to open {path!r}"
    level = settings_page(page, path)
    level.wait_for(state="visible", timeout=timeout)
    if row:
        level.locator(f'[data-setting-row="{row}"]').wait_for(state="visible", timeout=timeout)
    return level


# Settings has no tab strip: what it shows is its home, every page a module registered, the pages it shows beside the
# Dashboard (live_pages.js), and, where a page lists entries, the editor of one. `skill` is the list of skill forms; a
# skill's own page needs a skill, so the caller names one that registered a form. A path no page registers is no view:
# it lands on the home.
SETTINGS_PATHS = """async (skill) => {
    const { settingsPagePrefixes } = await import('/static/modules/settings_pages.js');
    const { LIVE_PAGES } = await import('/static/modules/live_pages.js');
    return [...settingsPagePrefixes().flatMap((path) => (path === 'skill' && skill ? ['skill', `skill/${skill}`] : [path])), ...LIVE_PAGES];
}"""
SETTLED = "() => new Promise((done) => requestAnimationFrame(() => requestAnimationFrame(done)))"


def walk_settings(page, measure, *, skill: str = "", settle=None):
    """Show every Settings view in turn and call ``measure(name)`` at each: the home, every page, and one editor of
    a page that lists entries. Ends at the home, where it started, and returns the paths it walked."""
    settle = settle or (lambda: page.evaluate(SETTLED))
    open_settings(page, "")
    overview = page.locator(f"{HOME} [data-settings-overview-row]:visible")
    if overview.count():
        overview.click()
    # With two panes the card moves out of the home into the overview page.
    page.locator(f"{SETTINGS} [data-settings-card]").wait_for(state="visible")
    settle()
    measure("home")
    paths = page.evaluate(SETTINGS_PATHS, skill)
    for path in paths:
        level = open_settings(page, path)
        if path.startswith("skill/"):
            level.locator("[data-extension-settings-form]").wait_for(state="visible")
        settle()
        measure(path)
        head = level.locator("[data-entry-id]").first
        if head.count():
            open_entry(page, head.get_attribute("data-entry-id"))
            settle()
            measure(top_path(page))
    open_settings(page, "")
    settle()
    return paths


# The section shown now: Settings, or Extensions where a page of Extensions was asked of Settings (settings.js).
_SHOWN_LEVELS = ("[...document.querySelectorAll('#page-settings.active [data-settings-page], #page-skills.active "
                 "[data-settings-page]')]")


def top_path(page) -> str:
    """The path the shown section shows now ('' is the home): the visible level, else the home."""
    return page.evaluate(f"""() => {{
        const levels = {_SHOWN_LEVELS}.filter((e) => !e.hidden);
        return levels.length ? levels.at(-1).dataset.settingsPage : '';
    }}""")


def go_back(page):
    """Press the section header's Back and return the path shown after it."""
    before = top_path(page)
    place = page.locator("#page-settings.active, #page-skills.active").get_attribute("id")
    page.locator("#page-settings.active > .app-page-header [data-shell-back], "
                 "#page-skills.active > .app-page-header [data-shell-back]").click()
    page.wait_for_function("""([place, before]) => {
        const root = document.getElementById(place);
        return !root.classList.contains('active') || ![...root.querySelectorAll('[data-settings-page]')]
            .some(e => !e.hidden && e.dataset.settingsPage === before);
    }""", arg=[place, before])
    return top_path(page)


def home_answer(page, target: str) -> str:
    """The answer the home shows under the row that opens `target` ('' while it shows none)."""
    row = page.locator(f'{HOME} [data-settings-open="{target}"]')
    row.wait_for(state="attached")
    return row.locator("[data-settings-answer]").inner_text().strip()


def needs(page) -> list[str]:
    """What Ouroboros's card lists now, as ``kind:id`` of each row it shows or keeps behind "Show all"."""
    return page.locator(f"{SETTINGS} [data-settings-card] [data-needs]").evaluate_all(
        "rows => rows.map((row) => `${row.dataset.needs}:${row.dataset.needId}`)")


def search_settings(page, words: str) -> list[str]:
    """Type `words` into the home's search and return the ids of the results it shows, in order."""
    page.locator("#settings-search").fill(words)
    page.wait_for_function("words => (document.querySelector('#page-settings [data-settings-ask]') !== null) === Boolean(words.trim())",
                           arg=words)
    return page.locator(f"{HOME} [data-settings-result]").evaluate_all("rows => rows.map((row) => row.dataset.settingsResult)")


def setting_row(page, row_id: str):
    """The row `row_id` on the level Settings shows now."""
    return settings_page(page, top_path(page)).locator(f'[data-setting-row="{row_id}"]')


# Watches one row from before the owner's move: a write in flight marks its control busy, and a result line is rewritten
# only when its words change, so "the line differs from the one before" cannot tell a second save that says the same
# words from no save at all. Either sign counts: the row was busy, or its result line was touched (an edit clears it).
_WATCH_ROW = """id => {
    const row = (node) => (node.nodeType === 1 ? node : node.parentElement)?.closest?.('[data-setting-row]');
    const line = (node) => (node.nodeType === 1 ? node : node.parentElement)?.closest?.('[data-setting-result]');
    const seen = { moved: false };
    const observer = new MutationObserver((records) => {
        if (records.some((record) => row(record.target)?.dataset.settingRow === id
            && (record.type === 'attributes' ? record.target.getAttribute('aria-busy') === 'true' : Boolean(line(record.target))))) seen.moved = true;
    });
    observer.observe(document.querySelector('#page-settings.active, #page-skills.active') || document.querySelector('#page-settings'),
        { subtree: true, childList: true, characterData: true, attributes: true, attributeFilter: ['aria-busy'] });
    window.__ouroRowWatch?.observer.disconnect();
    window.__ouroRowWatch = { seen, observer };
}"""


def commit_row(page, row_id: str, value=None, *, timeout: float = 10_000) -> str:
    """Commit `value` to a row the way the owner does and return its result line once the write settled.

    A switch is set to ``bool(value)`` (toggled when `value` is None) by a press on its track, as a hand does it (its
    input lies under the track); a select picks `value`; a strip presses its option; a typed field is filled and left,
    which is its commit (settings_controls.js commits on ``change``). The write has settled when the row was seen busy
    (or its line was rewritten) and is busy no more: two saves that say the same words each settle."""
    row = setting_row(page, row_id)
    row.wait_for(state="visible", timeout=timeout)
    result = row.locator("[data-setting-result]")
    kind = row.get_attribute("data-kind") or ""
    control = row.locator("[data-setting-control]").first
    page.evaluate(_WATCH_ROW, row_id)
    if kind == "switch":
        if value is None or control.is_checked() != bool(value):
            control.locator("xpath=..").click()
    elif row.locator(f'[data-setting-value="{value}"]').count():
        row.locator(f'[data-setting-value="{value}"]').click()
    elif kind == "select":
        control.select_option(str(value))
    else:
        control.fill(str(value))
        control.evaluate("element => element.blur()")
    page.wait_for_function("""id => {
        const rows = [...document.querySelectorAll(`#page-settings [data-setting-row="${CSS.escape(id)}"], #page-skills [data-setting-row="${CSS.escape(id)}"]`)];
        const row = rows.find((node) => node.getClientRects().length);
        const line = row?.querySelector('[data-setting-result]');
        if (!(line && window.__ouroRowWatch?.seen.moved && !row.querySelector('[aria-busy="true"]') && line.textContent.trim())) return false;
        window.__ouroRowWatch.observer.disconnect();
        return true;
    }""", arg=row_id, timeout=timeout)
    return result.inner_text().strip()


def open_entry(page, entry_id: str, *, timeout: float = 10_000):
    """Press an entity list's head and return the editor level it opened."""
    before = top_path(page)
    settings_page(page, before).locator(f'[data-entry-id="{entry_id}"]').first.locator(
        '[data-entry-open], [data-subagent-field="open"]').click()
    page.wait_for_function(f"before => {{ const levels = {_SHOWN_LEVELS}.filter((e) => !e.hidden); return levels.length && "
                           "levels.at(-1).dataset.settingsPage !== before; }", arg=before, timeout=timeout)
    return settings_page(page, top_path(page))


def press_editor_save(page, *, timeout: float = 10_000, answer=None) -> str:
    """Press the open editor's Save and return its result line once the write settled; ``answer(page)`` first answers
    the question that Save asks before it writes (a confirm dialog), as the owner would."""
    editor = settings_page(page, top_path(page))
    result = editor.locator("[data-editor-result]").first
    before = result.inner_text() if result.count() else ""
    editor.locator("[data-editor-save]").first.click()
    if answer is not None:
        answer(page)
    page.wait_for_function("""before => {
        const levels = [...document.querySelectorAll('#page-settings.active [data-settings-page], #page-skills.active [data-settings-page]')]
            .filter((e) => !e.hidden);
        const editor = levels.at(-1);
        const line = editor?.querySelector('[data-editor-result]');
        const save = editor?.querySelector('[data-editor-save]');
        return Boolean(line && line.textContent.trim() && line.textContent !== before
            && save?.getAttribute('aria-busy') !== 'true');
    }""", arg=before, timeout=timeout)
    return result.inner_text().strip()


# Arm on the actual Save gesture of a model-role editor. On a085 the first request is the save's own GET; Back (or a
# departure to the chat) synchronously starts a competing GET. Let the first JSON reach the client and its continuations
# run before letting any of the later reads answer. On a direct-POST implementation the same gate holds the POST while
# the editor is left. `onlyPost` holds only the Save's POST and passes every read through.
HOLD_ROLE_SAVE = """(button, onlyPost) => {
    const fetch = window.fetch.bind(window);
    const gate = window.roleSaveGate = { first: null };
    const first = new Promise(resolve => { gate.releaseFirst = resolve; });
    const later = new Promise(resolve => { gate.releaseReads = resolve; });
    let armed = false;
    button.addEventListener('click', () => { armed = true; }, { capture: true, once: true });
    window.fetch = async (input, init) => {
        const method = (init?.method || input.method || 'GET').toUpperCase();
        const url = new URL(input.url || input, location.href);
        if (!armed || url.origin !== location.origin || url.search ||
            !(url.pathname === '/api/settings' || (method === 'POST' && url.pathname === '/api/owner/safety-model')) ||
            (onlyPost && method !== 'POST')) return fetch(input, init);
        if (gate.first) {
            if (method === 'GET' && gate.first === 'GET') await later;
            return fetch(input, init);
        }
        gate.first = method;
        await first;
        const response = await fetch(input, init);
        if (method === 'GET') {
            const json = response.json.bind(response);
            response.json = async () => {
                const data = await json();
                // A task boundary, not a sleep: the client's JSON and settings
                // promise continuations run before this MessageChannel callback.
                const channel = new MessageChannel();
                channel.port1.onmessage = () => {
                    channel.port1.close(); channel.port2.close();
                    gate.releaseReads();
                };
                channel.port2.postMessage(null);
                return data;
            };
        }
        return response;
    };
}"""

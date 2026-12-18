"""A reader sees a context-mode change and its byline in the interface language, even after reopening (#5639)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tests.test_emoji_free_browser import _CLIPBOARD
from tests.test_ui_smoke_playwright import direct_server_with_data  # noqa: F401 - pytest fixture import
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _emit_ws_frame
from tests.ui_console_errors import PageErrors

pytestmark = pytest.mark.ui_browser

_KIND = "context_mode_changed"
_ENDPOINT = "/api/owner/context-mode"
_ENGLISH = "New work in this room uses the updated context mode ({old} → {new}, changed by the owner)."
_RUSSIAN = "Для новых задач в этой комнате выбран режим {old} → {new}. Режим изменил владелец."
# Distinct owner-pinned labels make lookup of the two mode slots observable.
_MODES = {"max": "Полный", "low": "Сокращённый", "nano": "Компактный"}
_LEGACY = _ENGLISH.format(old="Nano", new="Max")
_NOTICE = f'.chat-bubble.system[data-system-type="{_KIND}"]'


def _seed_main(data_dir):
    from ouroboros import dialogue_store

    settings_path = data_dir / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings.update(OUROBOROS_CONTEXT_MODE="max", OUROBOROS_UI_LANGUAGE="en")
    settings_path.write_text(json.dumps(settings), encoding="utf-8")
    # New System notices come from the real endpoint. This older row predates notice
    # metadata, and the authored sentinels exactly match words in the pin dictionary.
    for second, role, direction, text in (
        (1, "system", "system", _LEGACY),
        (2, "user", "in", "Low"),
        (3, "assistant", "out", "Max"),
    ):
        dialogue_store.append(data_dir, "chat", {
            "chat_id": 1, "ts": f"2026-01-01T00:00:0{second}+00:00", "type": "message",
            "direction": direction, "role": role, "text": text,
            **({"system_type": _KIND} if role == "system" else {}),
        }, feed=True)


@pytest.fixture
def notice_page(engine):
    pw = pytest.importorskip("playwright.sync_api")
    with pw.sync_playwright() as playwright:
        try:
            browser = getattr(playwright, engine).launch()
        except pw.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip(f"{engine} is not installed: {exc}")
            raise
        try:
            page = browser.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
            errors = PageErrors(page, engine)
            frames = []

            # Observe the server's frames, without substituting an authored context-mode frame.
            def heard(payload):
                frame = json.loads(payload)
                if frame.get("type") == "chat" and frame.get("system_type") == _KIND:
                    frames.append(frame)

            page.on("websocket", lambda socket: socket.on("framereceived", heard))
            page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
            page.add_init_script(f"({_CLIPBOARD})()")
            yield page, frames, errors
        finally:
            browser.close()


def _choose(page, capsule, mode, *, project_id=None):
    with page.expect_response(lambda resp: resp.url.endswith(_ENDPOINT), timeout=30_000) as posted:
        capsule.locator(f'.chat-seg[data-mode="{mode}"]').click()
    response = posted.value
    assert response.ok, response.text()
    expected = {"mode": mode, **({"project_id": project_id} if project_id else {})}
    assert response.request.post_data_json == expected
    assert response.json()["context_mode"] == mode
    page.keyboard.press("Escape")


def _read_change(page, url, chat_id, frame):
    response = page.request.get(f"{url}/api/chat/history?chat_id={chat_id}")
    assert response.ok, response.text()
    [row] = [row for row in response.json()["messages"] if row.get("system_type") == _KIND
             and row.get("text") == frame["content"]]
    assert row["role"] == frame["role"] == "system"
    assert row["ts"] and row["ts"] == frame["ts"], (row, frame)
    assert row["notice"]["template"] == frame["notice"]["template"] == _ENGLISH
    assert row["notice"]["values"] == frame["notice"]["values"]
    assert row["notice"]["terms"] == frame["notice"]["terms"] == {
        k: {"text": v, "scope": ".chat-context-strip"} for k, v in row["notice"]["values"].items()
    }


def _load_main(page, url, *, reload=False):
    with page.expect_response(lambda resp: "/api/chat/history" in resp.url, timeout=30_000):
        if reload:
            page.reload(wait_until="domcontentloaded")
        else:
            page.goto(url, wait_until="domcontentloaded")
    page.locator("#chat-input").wait_for(state="visible")
    page.wait_for_function("() => window.__testSockets.some(s => s.readyState === WebSocket.OPEN)")
    # The initial fetch starts outside the serialized language switches. Finish it before mocking updates.
    page.evaluate("async () => { await (await import('/static/modules/i18n.js')).pendingBootRead(); }")


def _load_dictionary(page, event, revision, language="ru"):
    # A boot or reconnect read can still publish an earlier revision first.
    page.evaluate('''target => {
        window.__noticeRevision = null;
        function applied(e) {
            if (e.detail.revision !== target) return;
            window.removeEventListener('ouro:language-changed', applied);
            window.__noticeRevision = e.detail.revision;
        }
        window.addEventListener('ouro:language-changed', applied);
    }''', revision)
    with page.expect_response(lambda resp: resp.url.endswith("/api/ui/i18n")):
        _emit_ws_frame(page, {"type": event, "language": language, "revision": revision})
    page.wait_for_function('revision => window.__noticeRevision === revision', arg=revision)


def _shot(page, engine, name):
    if target := os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        path = Path(target) / f"context-notice-{engine}-{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(path), animations="disabled")


def _assert_unchanged_words(main, expect):
    for role, text in (("user", "Low"), ("assistant", "Max")):
        authored = main.locator(f".chat-bubble.{role} .message").filter(has_text=text)
        expect(authored).to_be_visible()
        expect(authored).to_have_text(text)
    expect(main.locator(_NOTICE).filter(has_text=_LEGACY).locator(".message")).to_have_text(_LEGACY)


@pytest.mark.parametrize("direct_server_with_data", [_seed_main], indirect=True, ids=["seeded-main"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_context_notice_repaints_after_dictionary_arrives_and_reopens(direct_server_with_data, notice_page, engine):  # noqa: F811 - pytest fixture
    from playwright.sync_api import expect

    page, frames, errors = notice_page
    url = direct_server_with_data["url"]
    main_english = _ENGLISH.format(old="Max", new="Low")
    main_local = _RUSSIAN.format(old=_MODES["max"], new=_MODES["low"])
    # Keep the server English/keyless. Hold back the phrase at the browser's real dictionary API
    # seam, then feed the update through its normal socket decoder. Mode and history APIs are real.
    dictionary = {"language": "en", "chosen": True, "english": True, "revision": 0, "entries": {}}
    labels = {"Context": "Контекст", "System": "Система", "code:chat.find.retry": "Повторить",
              "code:chat.find.translations_changed": "Переводы обновились. Повторите поиск."}
    # A label for the context selector outranks a different general translation of the same word.
    labels.update({"Max": _MODES["max"], "Low": "Низкое", "Nano": "Нано",
                   "Low\x1f.chat-context-strip": _MODES["low"], "Nano\x1f.chat-context-strip": _MODES["nano"]})
    pinned = {key: {"text": word, "provenance": "owner"} for key, word in labels.items()}
    page.route("**/api/ui/i18n", lambda route: route.fulfill(json=dictionary))
    page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))

    response = page.request.post(
        f"{url}/api/projects", data={"id": "context-notice-probe", "name": "Context notice probe"},
    )
    assert response.ok, response.text()
    project = response.json()["project"]
    project_panel = page.locator(f'#panel-pchat-{project["id"]}')
    project_capsule = project_panel.locator(".chat-context-mode")
    main = page.locator("#page-chat")
    main_capsule = main.locator(".chat-context-mode")
    notice = main.locator(_NOTICE).filter(has_not_text=_LEGACY)

    def open_project(saved_mode):
        page.locator(f'.nav-project-row[data-project-id="{project["id"]}"]').click()
        expect(project_capsule).to_be_visible()
        expect(project_capsule).to_have_attribute("data-context-mode", saved_mode, timeout=15_000)

    _load_main(page, url)
    _assert_unchanged_words(main, expect)
    expect(main_capsule).to_have_attribute("data-context-mode", "max")
    main_capsule.locator(".chat-capsule-head").click()
    expect(main_capsule.locator('.chat-seg[data-mode="low"]')).to_have_text("Low")
    _choose(page, main_capsule, "low")
    expect(notice).to_be_visible()
    expect(notice.locator(".message")).to_have_text(main_english)
    [main_frame] = frames
    assert main_frame["chat_id"] == 1 and main_frame["content"] == main_english

    # The mounted dictionary can know a mode label while the phrase translation is still missing.
    dictionary.update(language="ru", english=False, revision=1, entries=pinned)
    _load_dictionary(page, "ui_language_changed", 1)
    main_capsule.locator(".chat-capsule-head").click()
    expect(main_capsule.locator('.chat-seg[data-mode="low"]')).to_have_text(_MODES["low"])
    _shot(page, engine, "main-selector")
    page.keyboard.press("Escape")
    expect(notice.locator(".message")).to_have_text(main_english)
    node = notice.element_handle()
    timestamp = notice.get_attribute("data-ts")
    _shot(page, engine, "main-before-dictionary")

    dictionary.update(revision=2, entries={**pinned, _ENGLISH: {"text": _RUSSIAN, "provenance": "imported"}})
    _load_dictionary(page, "ui_i18n_updated", 2)
    try:
        expect(notice.locator(".message")).to_have_text(main_local, timeout=15_000)
    except AssertionError:
        if notice.locator(".message").inner_text() == main_english:
            _shot(page, engine, "main-still-english")
            pytest.fail("Notice stayed English after the translated dictionary was applied")
        raise
    expect(notice.locator(".sender")).to_have_text("Система")
    assert notice.evaluate("(current, previous) => current === previous", node)
    assert timestamp and notice.get_attribute("data-ts") == timestamp
    _read_change(page, url, 1, main_frame)
    _assert_unchanged_words(main, expect)
    _shot(page, engine, "main-after-dictionary")
    # The scope of Low is the context selector, including the hint outside its strip.
    main_capsule.locator(".chat-capsule-head").click()
    page.mouse.move(0, 0)
    chosen = main_capsule.locator('.chat-context-strip [aria-checked="true"] .chat-seg-text')
    hint = main_capsule.locator('.ui-hint:not([hidden]) .ui-hint-word:not(.ui-hint-fact-word)')
    expect(chosen).to_have_text(_MODES['low'])
    expect(hint).to_have_text(_MODES['low'])
    _shot(page, engine, 'translated-selector')
    page.keyboard.press('Escape')
    # Simulate generation replacing this phrase without a second save or any history reload.
    final = dictionary["entries"]
    dictionary.update(revision=3, entries=pinned)
    _load_dictionary(page, "ui_i18n_updated", 3)
    expect(notice.locator(".message")).to_have_text(main_english)
    # An exact zero in Find is no longer true once the displayed words change.
    page.locator('#chat-input').focus()
    page.keyboard.press('ControlOrMeta+f')
    query = main.locator('.chat-find-input')
    query.fill('изменил владелец')
    count = main.locator('.chat-find-count')
    expect(count).to_have_text('0 found')
    dictionary.update(revision=4, entries=final)
    _load_dictionary(page, "ui_i18n_updated", 4)
    expect(notice.locator(".message")).to_have_text(main_local)
    expect(query).to_have_value('изменил владелец')
    expect(query).to_be_focused()
    expect(count).to_have_text('')
    expect(main.locator('.chat-find-note-text')).to_have_text('Переводы обновились. Повторите поиск.')
    retry = main.locator('[data-find-more]')
    expect(retry).to_have_text('Повторить')
    _shot(page, engine, 'find-retry')
    retry.click()
    expect(count).to_have_text('1 found')
    expect(main.locator('.chat-find-results')).to_contain_text('изменил владелец')
    page.keyboard.press('Escape')
    expect(query).to_be_hidden()
    assert notice.evaluate("(current, previous) => current === previous", node) and len(frames) == 1
    notice.locator(".chat-message-copy").click()
    assert page.evaluate("window.__copied") == [main_local]

    _load_main(page, url, reload=True)
    expect(notice).to_have_count(1)
    expect(notice.locator(".message")).to_have_text(main_local, timeout=15_000)
    assert notice.get_attribute("data-ts") == timestamp
    _assert_unchanged_words(main, expect)
    addressed = page.request.get(f'{url}/api/projects?chat_id={project["chat_id"]}')
    assert addressed.ok, addressed.text()
    old = addressed.json()["projects"][0]["cognition"]["context_mode"]
    assert old in ("low", "max"), old
    open_project(old)
    project_capsule.locator(".chat-capsule-head").click()
    expect(project_capsule.locator('.chat-seg[data-mode="nano"]')).to_have_text(_MODES["nano"])
    _choose(page, project_capsule, "nano", project_id=project["id"])
    project_notice = project_panel.locator(_NOTICE)
    project_local = _RUSSIAN.format(old=_MODES[old], new=_MODES["nano"])
    expect(project_notice).to_be_visible()
    expect(project_notice.locator(".message")).to_have_text(project_local, timeout=15_000)
    assert len(frames) == 2, frames
    project_frame = frames[-1]
    assert project_frame["chat_id"] == project["chat_id"]
    assert project_frame["content"] == _ENGLISH.format(old=old.title(), new="Nano")
    _read_change(page, url, project["chat_id"], project_frame)

    # Two equal transitions separated by a switch back must remain distinct, also after replay.
    for mode in (old, "nano"):
        project_capsule.locator(".chat-capsule-head").click()
        _choose(page, project_capsule, mode, project_id=project["id"])
    expected = [project_local, _RUSSIAN.format(old=_MODES["nano"], new=_MODES[old]), project_local]
    expect(project_notice.locator(".message")).to_have_text(expected)
    assert len(frames) == 4 and len({frame["ts"] for frame in frames[1:]}) == 3

    _load_main(page, url, reload=True)
    expect(main.locator(_NOTICE)).to_have_count(2)  # legacy and Main, never the Project's transition
    expect(main_capsule).to_have_attribute("data-context-mode", "low")
    open_project("nano")
    expect(project_notice.locator(".message")).to_have_text(expected, timeout=15_000)
    _shot(page, engine, "project-reopened")
    page.emulate_media(color_scheme="light")
    page.set_viewport_size({"width": 390, "height": 844})
    expect(page.locator("html")).to_have_attribute("data-theme", "light")
    expect(project_notice.last).to_be_visible()
    expect(project_notice.locator(".message")).to_have_text(expected)
    assert project_notice.evaluate_all("rows => rows.every(row => row.scrollWidth <= row.clientWidth + 1)")
    _shot(page, engine, "project-phone")
    dictionary.update(language="en", english=True, revision=5, entries={})
    _load_dictionary(page, "ui_language_changed", 5, "en")
    expect(project_notice.locator(".message")).to_have_text([frame["content"] for frame in frames[1:]])
    expect(project_notice.last.locator(".sender")).to_have_text("System")
    project_notice.last.locator(".chat-message-copy").click()
    assert page.evaluate("window.__copied") == [project_frame["content"]]
    assert not errors.unexpected(), errors


def _seed_review(data_dir):
    from ouroboros.skill_review_runner import _append_review_chat_summary

    # The review producer writes the exact lookup reference; ordinary speech does not carry it.
    _append_review_chat_summary(data_dir, "archive-reader", {"chat_id": 1, "job_id": "proof"},
                                status="failed", ts="2026-01-01T00:01:00+00:00")


@pytest.mark.parametrize("direct_server_with_data", [_seed_review], indirect=True, ids=["saved-review"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_open_details_and_contact_source_survive_dictionary_update(direct_server_with_data, notice_page, engine):  # noqa: F811
    from playwright.sync_api import expect

    page, _, errors = notice_page
    page.emulate_media(color_scheme="light")
    page.set_viewport_size({"width": 390, "height": 844})
    reads = []

    def unavailable(route):
        reads.append(route.request.url)
        route.fulfill(status=503, json={"error": "Temporarily unavailable"})

    page.route("**/api/skills/archive-reader/review-history/proof", unavailable)
    _load_main(page, direct_server_with_data["url"])
    history = page.request.get(direct_server_with_data["url"] + "/api/chat/history?chat_id=1")
    assert history.ok and any(row.get("system_type") == "skill_review" and row.get("job_id") == "proof"
                              and row.get("skill") == "archive-reader" for row in history.json()["messages"])
    saved = page.locator('#chat-messages [data-skill-review-job="proof"]')
    saved.locator('[data-skill-review-toggle]').click()
    retry = saved.locator('[data-skill-review-retry]')
    expect(retry).to_have_text('Retry')
    _emit_ws_frame(page, {"type": "chat", "role": "assistant", "chat_id": 1, "content": "Release notes",
                          "presence_contact": {"label": "Release notes", "task_id": "source-task",
                                               "source_event_id": "event", "binding_id": "place",
                                               "url": "https://example.org/notes"}})
    link = page.locator('#chat-messages .sender a[data-contact-source="source-task"]')
    expect(link).to_have_text("Release notes")
    original_link = link.element_handle()
    _emit_ws_frame(page, {"type": "chat", "role": "system", "chat_id": 1, "system_type": "initialization_notice",
                          "content": "Loading the index.", "notice": {"code": "index_loading",
                          "template": "Loading the index.", "values": {}, "details": "index: Low"}})
    details = page.locator('#chat-messages .chat-bubble.system details').filter(has_text="index: Low")
    details.locator('summary').click()
    _emit_ws_frame(page, {"type": "chat", "role": "system", "chat_id": 1, "system_type": "skill_review",
                          "content": "Sample review\n\nRelease notes"})
    review = page.locator('#chat-messages [data-skill-review-disclosure]:not([data-skill-review-job])')
    expect(review.locator('.skill-review-toggle-label')).to_have_text('Show review')
    retry.focus()
    original_retry = retry.element_handle()
    words = {"code:chat.sender.ouroboros": "Уроборос", "code:chat.notice.details": "Подробности",
             "Review details unavailable ({error}).": "Отзыв недоступен ({error}).", "Retry": "Повторить",
             "Hide review": "Скрыть отзыв", "Cost unavailable": "Стоимость неизвестна",
             "Loading the index.": "Загружается индекс.", "Release notes": "Примечания",
             "Show review": "Открыть <отзыв & данные", "System": "Система", "Low": "Низкое"}
    page.route("**/api/ui/i18n/missing", lambda route: route.fulfill(json={"ok": True}))
    revision = 42
    page.route("**/api/ui/i18n", lambda route: route.fulfill(json={"language": "ru", "english": False,
               "revision": revision, "entries": {k: {"text": v, "provenance": "owner"} for k, v in words.items()}}))
    _load_dictionary(page, "ui_language_changed", 42)
    expect(retry).to_have_text('Повторить')
    expect(retry).to_be_focused()
    assert retry.evaluate('(node, old) => node === old', original_retry) and len(reads) == 1
    expect(saved).to_contain_text('Отзыв недоступен (HTTP 503: Temporarily unavailable).')
    expect(saved).to_contain_text('Стоимость неизвестна')
    expect(details.locator('summary')).to_have_text('Подробности')
    expect(details.locator('pre')).to_be_visible()
    expect(details.locator('pre')).to_have_text('index: Low')
    expect(page.locator('#chat-messages .message').filter(has_text='Загружается индекс.')).to_be_visible()
    expect(link).to_have_text('Release notes')
    expect(link).to_have_attribute('href', 'https://example.org/notes')
    assert link.evaluate('(node, old) => old === node', original_link)
    expect(link.locator('..')).to_contain_text('Уроборос')
    expect(review.locator('.skill-review-toggle-label')).to_have_text(words['Show review'])
    expect(review.locator('.skill-review-toggle-label *')).to_have_count(0)
    _shot(page, engine, 'details-phone')
    # A change in prefix length must not move a selection off the literal identifier.
    _emit_ws_frame(page, {"type": "chat", "role": "system", "chat_id": 1, "system_type": "initialization_notice",
                          "content": "Loading index-42.", "notice": {"code": "index_progress",
                          "template": "Loading {id}.", "values": {"id": "index-42"}}})
    body = page.locator('#chat-messages .message').filter(has_text='index-42')
    expect(body).to_have_text('Loading index-42.')
    body.evaluate('''body => {
        const text = body.firstChild, start = text.data.indexOf('index-42');
        document.getSelection().setBaseAndExtent(text, start, text, start + 8);
    }''')
    assert page.evaluate('String(document.getSelection())') == 'index-42'
    words['Loading {id}.'] = 'Идёт загрузка {id}.'
    revision = 43
    _load_dictionary(page, 'ui_i18n_updated', revision)
    expect(body).to_have_text('Идёт загрузка index-42.')
    assert page.evaluate('String(document.getSelection())') == 'index-42'
    assert not errors.unexpected(), errors


@pytest.mark.parametrize('engine', ['chromium', 'webkit'])
def test_clear_logs_never_offers_a_rendered_time_for_translation(direct_server_with_data, notice_page, engine):  # noqa: F811
    from playwright.sync_api import expect
    from tests.test_design_system_gate_browser import open_nav

    page, _, errors = notice_page
    page.emulate_media(color_scheme='light')
    sent = []

    def missing(route):
        sent.extend(item['key'] for item in route.request.post_data_json['items'])
        route.fulfill(json={'ok': True})

    phrase = 'Cleared at {time}. New events appear here.'
    words = 'Очищено в {time}. Новые события появятся здесь.'
    page.route('**/api/ui/i18n/missing', missing)
    page.route('**/api/logs/*', lambda route: route.fulfill(json={'entries': []}))
    _load_main(page, direct_server_with_data['url'])
    page.route('**/api/ui/i18n', lambda route: route.fulfill(json={'language': 'ru', 'english': False,
               'revision': 39, 'entries': {phrase: {'text': words, 'provenance': 'owner'}}}))
    _load_dictionary(page, 'ui_language_changed', 39)
    open_nav(page, 'dashboard')
    tab = page.locator('[data-dashboard-tab="logs"]')
    if tab.is_visible():
        tab.click()
    empty = page.locator('#page-logs [data-log-empty]')
    page.locator('#btn-clear-logs').click()
    expect(empty).to_be_visible()
    expect(empty).to_contain_text('Очищено в ')
    rendered = empty.inner_text()
    assert '{time}' not in rendered and any(c.isdigit() for c in rendered)
    # Wait for the observer and its animation frame, then drain the same module's outstanding offers.
    await_paint = '''async () => {
        const i18n = await import('/static/modules/i18n.js');
        await new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)));
        await i18n.flushMisses();
        return i18n.pendingMisses();
    }'''
    pending = page.evaluate(await_paint)
    assert all('Очищено в ' not in key and 'Cleared at ' not in key for key in sent + pending)
    _shot(page, engine, 'cleared-logs')
    assert not errors.unexpected(), errors

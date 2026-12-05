"""Temporary two-engine witness for the native translation worker, not a product file."""
from __future__ import annotations

import json
import time

import pytest

from ouroboros import i18n_memory as memory, ui_translation
from ouroboros.gateway import ui_i18n
from ouroboros.test_evidence import diagnostic_directory
from tests import test_room_work_browser as rw
from tests.test_ui_i18n_api import _client

subscription_ui = rw.subscription_ui
pytestmark = pytest.mark.ui_browser

LANG = "ru"
KEY = "code:task.chip.working"
ENGLISH, RUSSIAN = "Working", "В работе"
TASK_ID = "synthetic-index-notes"


@pytest.fixture(params=["chromium", "webkit"])
def tg_witness_ui(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return {**request.getfixturevalue("subscription_ui"), "engine": request.param}


class DictionaryTransport(rw.Transport):
    def __init__(self, page, drive, key=KEY, *, activities=None):
        self.drive = drive
        self.key = key
        self.dictionary_reads = []
        self.key_requests = []
        if activities is None:
            activities = [rw.activity(TASK_ID, suggested_name="Index example notes")]
        super().__init__(page, activities=activities)
        page.route("**/api/ui/i18n", self._dictionary)
        page.route("**/api/ui/i18n/missing", self._capture)

    def _dictionary(self, route):
        payload = ui_i18n.memory_payload(self.drive, LANG)
        self.dictionary_reads.append(payload["revision"])
        route.fulfill(json=payload)

    def _capture(self, route):
        body = route.request.post_data_json or {}
        for item in body.get("items", []):
            if item.get("key") == self.key:
                self.key_requests.append({"language": body["language"], "items": [item]})
        # Let the browser finish the POST without serving the request yet. It intentionally
        # ignores this response body. The captured item goes to the real gateway after quiet write.
        route.fulfill(json={"accepted": 0, "dropped": 0, "pending": 0})


def request_from_panel(drive):
    ui_translation.request_words(drive, LANG, {KEY: {"source": ENGLISH, "role": "telegram", "params": []}})


def wait_until(predicate, label):
    until = time.monotonic() + 6
    while not predicate():
        assert time.monotonic() < until, label
        time.sleep(0.01)


def test_browser_learns_a_quiet_telegram_translation_on_its_own_miss(tg_witness_ui, tmp_path, monkeypatch):
    from playwright.sync_api import expect

    page = tg_witness_ui["page"]
    browser = page.context.browser
    assert browser is not None and browser.browser_type.name == tg_witness_ui["engine"]
    engine = browser.browser_type.name
    narrow = engine == "chromium"
    viewport = {"width": 390, "height": 844} if narrow else {"width": 1050, "height": 679}
    drive = tmp_path / "dictionary"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", LANG)
    memory.update_memory(drive, LANG, lambda _doc: None, create=True)
    initial_revision = ui_i18n.memory_payload(drive, LANG)["revision"]
    frames, calls = [], []

    def translate(_root, messages, **_kwargs):
        batch = json.loads(messages[-1]["content"].split("\n", 1)[1])
        calls.append([item["text"] for item in batch])
        assert calls == [[ENGLISH]], calls
        return json.dumps({"translations": [{"id": batch[0]["id"], "text": RUSSIAN}]}), "stop"

    worker = ui_translation._Worker()
    monkeypatch.setattr(ui_translation, "_WORKER", worker)
    monkeypatch.setattr(ui_translation, "_call_light", translate)
    monkeypatch.setattr(ui_translation, "_light_route", lambda: ("fake/light", False, True))
    monkeypatch.setattr(ui_translation, "_broadcast", lambda frame: frames.append(frame) or True)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [ui_translation.on_language_event])
    try:
        transport = DictionaryTransport(page, drive)
        rw.open_app(tg_witness_ui, transport, viewport=viewport, theme="dark" if narrow else "light")
        page.wait_for_function("() => document.documentElement.lang === 'ru'")
        rw.trigger(page).click()
        word = page.locator(f'#page-chat .rw-surface:not(.cx-shade):not([hidden]) .rw-row[data-id="{TASK_ID}"] .rw-word')
        expect(word).to_be_visible()
        expect(word).to_have_text(ENGLISH)
        page.evaluate("async () => (await import('/static/modules/i18n.js')).flushMisses()")
        assert len(transport.key_requests) == 1, transport.key_requests
        assert memory.pending_count(drive, LANG) == 0 and calls == frames == []
        reads = list(transport.dictionary_reads)
        assert reads and set(reads) == {initial_revision}

        evidence = diagnostic_directory(tmp_path / "frames", f"quiet-telegram-{engine}", publish=True)
        page.screenshot(path=str(evidence / f"room-work-{engine}-before.png"))
        request_from_panel(drive)
        wait_until(lambda: KEY in ui_i18n.memory_payload(drive, LANG)["entries"] and worker.status["state"] == "idle",
                   "the scoped request never finished writing the dictionary")
        quiet_revision = ui_i18n.memory_payload(drive, LANG)["revision"]
        assert quiet_revision > initial_revision and calls == [[ENGLISH]] and frames == []
        rw.settle_frames(page)
        expect(word).to_have_text(ENGLISH)
        assert transport.dictionary_reads == reads

        with _client(drive) as client:
            response = client.post("/api/ui/i18n/missing", json=transport.key_requests[0])
        assert response.status_code == 200 and response.json()["accepted"] == 1, response.text
        wait_until(lambda: bool(frames) and worker.status["state"] == "idle", "ordinary drain sent no dictionary frame")
        assert len(frames) == 1 and frames[0]["type"] == "ui_i18n_updated", frames
        assert (frames[0]["language"], frames[0]["revision"]) == (LANG, quiet_revision)
        transport.send(frames[0])  # An actual event from the production worker, not a synthetic repaint command.
        expect(word).to_have_text(RUSSIAN)
        rw.settle_frames(page)
        page.evaluate("async () => (await import('/static/modules/i18n.js')).flushMisses()")
        assert transport.dictionary_reads == reads + [quiet_revision], transport.dictionary_reads
        assert len(transport.key_requests) == len(calls) == len(frames) == 1
        assert memory.pending_count(drive, LANG) == 0 and not transport.posts

        page.screenshot(path=str(evidence / f"room-work-{engine}-after.png"))
        (evidence / "observed.json").write_text(json.dumps({
            "engine": engine, "browser_version": browser.version, "viewport": viewport,
            "key": KEY, "before": ENGLISH, "after": RUSSIAN, "revisions_read": transport.dictionary_reads,
            "calls": len(calls), "frames": frames, "key_posts": len(transport.key_requests),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        ui_translation.stop_background()


def test_work_panel_uses_only_the_right_english_for_a_shared_template(tg_witness_ui, tmp_path, monkeypatch):
    """The browser opens after a quiet write, under the same key but with other English."""
    _show_work_with_its_own_english(tg_witness_ui, tmp_path, monkeypatch, legacy=False)


def test_work_panel_does_not_take_an_unnamed_legacy_translation_for_its_english(tg_witness_ui, tmp_path, monkeypatch):
    """An upgraded core has the hash, but no textual source, of another translation."""
    _show_work_with_its_own_english(tg_witness_ui, tmp_path, monkeypatch, legacy=True)


def _show_work_with_its_own_english(tg_witness_ui, tmp_path, monkeypatch, *, legacy):
    page = tg_witness_ui["page"]
    browser = page.context.browser
    assert browser is not None and browser.browser_type.name == tg_witness_ui["engine"]
    engine = browser.browser_type.name
    viewport = {"width": 390, "height": 844} if engine == "chromium" else {"width": 1050, "height": 679}
    drive = tmp_path / "dictionary"
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", LANG)
    memory.update_memory(drive, LANG, lambda _doc: None, create=True)
    key = 'behind “{name}”'
    sender, waiting = 'synthetic-prepare-index', 'synthetic-read-index'
    name = 'Prepare the index'
    before = key.replace('{name}', f'\u2068{name}\u2069')
    phone_source = 'after “{name}” finishes'
    phone_text = 'после завершения «{name}»'
    browser_text = 'в очереди за «{name}»'
    after = browser_text.replace('{name}', f'\u2068{name}\u2069')
    frames, calls = [], []

    def translate(_root, messages, **_kwargs):
        batch = json.loads(messages[-1]["content"].split("\n", 1)[1])
        sources = [item["text"] for item in batch]
        calls.append(sources)
        by_source = {phone_source: phone_text, key: browser_text}
        assert len(sources) == 1 and sources[0] in by_source, sources
        return json.dumps({"translations": [{"id": batch[0]["id"], "text": by_source[sources[0]]}]}), "stop"

    worker = ui_translation._Worker()
    monkeypatch.setattr(ui_translation, "_WORKER", worker)
    monkeypatch.setattr(ui_translation, "_call_light", translate)
    monkeypatch.setattr(ui_translation, "_light_route", lambda: ("fake/light", False, True))
    monkeypatch.setattr(ui_translation, "_broadcast", lambda frame: frames.append(frame) or True)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [ui_translation.on_language_event])
    try:
        if legacy:
            def seed(doc):
                doc["entries"][key] = {"text": phone_text, "provenance": "generated",
                                       "source_hash": memory.source_hash(phone_source)}
                return doc
            memory.update_memory(drive, LANG, seed)
            saved = memory.memory_path(drive, LANG).read_bytes()
            quiet = ui_i18n.memory_payload(drive, LANG)
            assert key not in quiet["entries"] and not calls and not frames
        else:
            ui_translation.request_words(drive, LANG, {key: {"source": phone_source, "role": "telegram", "params": ["name"]}})
            wait_until(lambda: key in ui_i18n.memory_payload(drive, LANG)["entries"] and worker.status["state"] == "idle",
                       "the synthetic quiet template was not written")
            quiet = ui_i18n.memory_payload(drive, LANG)
            assert quiet["entries"][key]["source"] == phone_source and calls == [[phone_source]] and not frames
        expected_sources = ([] if legacy else [[phone_source]]) + [[key]]

        transport = DictionaryTransport(page, drive, key, activities=[
            rw.activity(sender, suggested_name=name), rw.activity(waiting, "queued", suggested_name="Read the index")])
        transport.raw[sender] = {"running": True, "suggested_name": name}
        transport.raw[waiting] = {"lane_wait": {"lane": "folder", "task_id": sender, "project_id": "other",
                                                "folder": "/synthetic/index"}}
        rw.open_app(tg_witness_ui, transport, viewport=viewport, theme="dark" if engine == 'chromium' else 'light')
        page.wait_for_function("() => document.documentElement.lang === 'ru'")
        rw.trigger(page).click()
        facts = rw.wait_facts(page, "main", lambda f: rw.row(f, waiting) and rw.row(f, waiting)["secondary"],
                              "the queued work's reason")
        assert rw.row(facts, waiting)["secondary"] == before, facts
        page.evaluate("async () => (await import('/static/modules/i18n.js')).flushMisses()")
        assert len(transport.key_requests) == 1 and quiet["revision"] in transport.dictionary_reads
        captured = transport.key_requests[0]
        assert captured["items"][0]["context"]["source"] == key and name not in json.dumps(captured)
        if legacy:
            assert memory.memory_path(drive, LANG).read_bytes() == saved, "dictionary reads do not migrate bytes"
        witness = "legacy" if legacy else "quiet"
        evidence = diagnostic_directory(tmp_path / "frames", f"template-source-{witness}-{engine}", publish=True)
        page.screenshot(path=str(evidence / f"room-work-{engine}-source-before.png"))

        with _client(drive) as client:
            result = client.post("/api/ui/i18n/missing", json=captured)
            assert result.status_code == 200 and result.json()["accepted"] == 1, result.text
            wait_until(lambda: bool(frames) and worker.status["state"] == "idle", "ordinary template draw sent no frame")
            translated = ui_i18n.memory_payload(drive, LANG)
            assert calls == expected_sources, calls
            entry = translated["entries"][key]
            assert entry.get("source", key) == key and entry["source_hash"] == memory.source_hash(key)
            assert translated["revision"] > quiet["revision"]
            assert len(frames) == 1 and frames[0]["type"] == "ui_i18n_updated"
            assert (frames[0]["language"], frames[0]["revision"]) == (LANG, translated["revision"]), frames
            transport.send(frames[0])
        facts = rw.wait_facts(page, "main", lambda f: (rw.row(f, waiting) or {}).get("secondary") == after,
                              "browser's own template with the unmodified name")
        assert rw.row(facts, waiting)["secondary"] == after
        rw.settle_frames(page)
        page.evaluate("async () => (await import('/static/modules/i18n.js')).flushMisses()")
        assert len(transport.key_requests) == len(frames) == 1 and calls == expected_sources
        assert transport.dictionary_reads[-1] == translated["revision"]
        assert memory.pending_count(drive, LANG) == 0 and not transport.posts
        page.screenshot(path=str(evidence / f"room-work-{engine}-source-after.png"))
        (evidence / "observed.json").write_text(json.dumps({
            "engine": engine, "browser_version": browser.version, "viewport": viewport,
            "witness": witness, "key": key, "before": before, "after": after, "sources": calls, "frames": frames,
            "revisions_read": transport.dictionary_reads, "key_posts": len(transport.key_requests),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        ui_translation.stop_background()

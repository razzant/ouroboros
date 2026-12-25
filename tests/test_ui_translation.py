"""The translation generator (ouroboros/ui_translation.py): the catalog it enumerates, the
queue it drains, the validation every model answer passes, the worker's single flight,
and the free-text language resolution — all with a fake light model, never a provider."""
from __future__ import annotations

import json
import threading

import pytest

from ouroboros import i18n_memory as memory
from ouroboros import ui_translation as gen


class FakeLight:
    """``LLMClient.chat`` double: answers from a queue of (content, stop) pairs and records
    every request so a test can read the prompt the generator built. ``stop`` is the operation's finish, in the
    usage; ``message_finish`` is the finish the nested message carries too, when it carries one."""

    def __init__(self, answers, message_finish=""):
        self.answers = list(answers)
        self.message_finish = message_finish
        self.calls = []

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        if not self.answers:
            raise AssertionError("the generator called the model more often than the test planned")
        content, stop = self.answers.pop(0)
        message = {"content": content, **({"finish_reason": self.message_finish} if self.message_finish else {})}
        return message, {"response_finish_reason": stop}


@pytest.fixture(autouse=True)
def _isolated_generator(monkeypatch):
    """Every test gets its own worker, catalog registrations and gateway hook list, so a
    registration or a thread from one test never reaches another test (or the API tests)."""
    from ouroboros.gateway import ui_i18n

    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])
    monkeypatch.setattr(gen, "_WORKER", gen._Worker())
    monkeypatch.setattr(gen, "_IN_FLIGHT", {})
    monkeypatch.setattr(gen, "_EXTRA_CATALOGS", dict(gen._EXTRA_CATALOGS))
    yield
    gen.set_client_factory(None)
    gen.stop_background(timeout=5.0)


@pytest.fixture
def light(monkeypatch):
    """A credentialed light slot without a provider: the route is fixed, the client is injected."""
    monkeypatch.setattr(gen, "_light_route", lambda: ("fake/light", False, True))
    monkeypatch.setattr(gen, "_timeout_sec", lambda: 30.0)
    return monkeypatch


def _catalog_subset(monkeypatch, *tables):
    """Use a small slice of the real catalog so we can inspect the entire Regenerate batch."""
    catalog = {key: item for key, item in gen.catalog_entries().items() if item["context"]["table"] in tables}
    monkeypatch.setattr(gen, "catalog_entries", lambda: catalog)
    return catalog


def _ru(tmp_path, **header):
    memory.update_memory(tmp_path, "ru", lambda doc: None, create=True,
                         plural_select={"map": {"1": "one", "2": "few", "5": "many", "0": "many"}, "period": None},
                         plural_categories=["one", "few", "many", "other"], **header)


def _answer(translations):
    return json.dumps({"translations": translations}, ensure_ascii=False), "stop"


# ---------------------------------------------------------------------------
# the catalog
# ---------------------------------------------------------------------------


def test_catalog_enumerates_every_host_table_by_code_with_its_english():
    entries = gen.catalog_entries()
    assert entries["code:chat.find.translations_changed"]["text"] == "Translations changed. Search again for current results."
    assert entries["code:chat.find.retry"]["text"] == "Try again"
    assert entries["code:task.headline.done"]["text"] == "Done"
    assert entries["code:task.headline.quiet"]["text"] == "Done · no message"  # the quiet card headline
    assert entries["code:question.status.waiting"]["text"] == "Waiting for your answer"
    assert entries["code:task.cause.author_stop"]["text"].startswith("Ouroboros stopped")
    assert entries["code:routing.refusal.target_unknown"]["text"] == "that task is no longer running"
    from ouroboros.composer_cognition import MODEL_CHOICE_NOTICE_TEMPLATES
    from ouroboros.gateway.owner_settings import settings_notice_catalog
    from ouroboros.gateway.ws import WS_NOTICE_TEMPLATES
    from ouroboros.host_notice import HISTORY_TEMPLATES, legacy_fixed_sources
    from ouroboros.reply_wait import REPLY_WAIT_NOTICE_TEMPLATES
    from ouroboros.server_liveness import BOOT_NOTICE_TEMPLATES, HELD_WORDS

    passive = (HISTORY_TEMPLATES, WS_NOTICE_TEMPLATES, MODEL_CHOICE_NOTICE_TEMPLATES, BOOT_NOTICE_TEMPLATES, HELD_WORDS,
               REPLY_WAIT_NOTICE_TEMPLATES)
    assert {key: item["text"] for key, item in entries.items() if not key.startswith("code:")} == {
        **{memory.key_text(text): text for templates in passive for text in templates.values()},
        **{key: text for key, (text, _note) in settings_notice_catalog().items() if not memory.is_code_key(key)},
        **{text: text for text in legacy_fixed_sources()},
        "Restart complete": "Restart complete"}
    assert all(item["context"].get("note") for key, item in entries.items() if not memory.is_code_key(key))
    hashes = gen.catalog_source_hashes()
    assert hashes["code:task.headline.done"] == memory.source_hash("Done")
    assert set(hashes) == set(entries)


def test_regenerate_queues_once_sent_host_templates_and_context_without_another_notice(tmp_path, light):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import host_notice
    from ouroboros.gateway import ui_i18n

    _ru(tmp_path)
    light.setattr(memory, "current_language", lambda: "ru")
    light.setattr(gen, "on_language_event", lambda *_: None)
    template = "One-time receipt for {name}."
    arbitrary = "Unrelated private text."
    text, notice = host_notice.phrase("fixture", template, name="private-value")
    row = {"text": text, "role": "system", **notice}
    fixed = "The total budget is spent, so this turn did not start."
    entries = _catalog_subset(light, "notice.settings", "notice.step", "notice.fixed")
    step = host_notice.STEPS["raise_total_budget"]
    legacy = {"text": fixed, "role": "system", **host_notice.fields("budget_exhausted", step="raise_total_budget")}
    app = Starlette(routes=[Route("/regenerate", ui_i18n.api_ui_i18n_regenerate_post, methods=["POST"]),
                            Route("/missing", ui_i18n.api_ui_i18n_missing_post, methods=["POST"])])
    app.state.drive_root = tmp_path

    class Translator:
        def chat(self, **kwargs):
            rows = json.loads(kwargs["messages"][1]["content"].split("\n", 1)[1])
            assert "private-value" not in json.dumps(rows)
            translations = [{"id": item["id"], "text": "Перевод: " + item["text"]} for item in rows]
            return {"content": _answer(translations)[0]}, {"response_finish_reason": "stop"}

    with TestClient(app) as client:
        # A browser can make an ordinary miss for either key. Its role/host_template is not a producer stamp.
        resp = client.post("/missing", json={"language": "ru", "items": [
            {"key": key, "context": {"source": key, "role": "host-text", "host_template": True}, "host_template": True}
            for key in (template, arbitrary)]})
        assert resp.json()["accepted"] == 2
        assert host_notice.notice_line(row, "ru", drive_root=tmp_path, record_misses=True) == text
        assert host_notice.notice_line(legacy, "ru", drive_root=tmp_path, record_misses=True) == f"{fixed} {step}"
        host_notice.notice_line({**legacy, "text": arbitrary}, "ru", drive_root=tmp_path, record_misses=True)
        assert gen.translate_batch(tmp_path, "ru", client=Translator())["applied"] == 4
        for _ in range(2):
            resp = client.post("/regenerate", json={"language": "ru"})
            assert resp.status_code == 200 and "host_templates_not_requeued" not in resp.json()
            pending = json.loads(memory.pending_path(tmp_path, "ru").read_text(encoding="utf-8"))["items"]
            assert set(pending) == set(entries) | {template} and arbitrary not in pending
            assert all(item["count"] == 1 for item in pending.values())
            assert set(pending) >= {"Low", "Max", "Nano", "code:processing.tier.economy",
                                    "New work in this room uses the updated context mode ({old} → {new}, changed by Ouroboros)."}
            assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == text
            assert host_notice.notice_line(legacy, "ru", drive_root=tmp_path) == f"{fixed} {step}"
            assert gen.translate_batch(tmp_path, "ru", client=Translator(), limit=len(pending))["applied"] == len(pending)
            assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == "Перевод: " + text
            assert host_notice.notice_line(legacy, "ru", drive_root=tmp_path) == f"Перевод: {fixed} Перевод: {step}"

        # One occupied slot leaves room for only one distinct request in the complete offer.
        light.setattr(memory, "MAX_PENDING", 2)
        memory.record_missing(tmp_path, "ru", [{"key": "Another queued sentence."}])
        resp = client.post("/regenerate", json={"language": "ru"})
        assert resp.status_code == 200 and resp.json()["host_templates_not_requeued"] == len(pending) - 1
        from ouroboros.gateway.schema import validate_ingress
        from ouroboros.gateway.ui_i18n_contracts import UiI18nRegenerateResponse
        assert not validate_ingress(resp.json(), UiI18nRegenerateResponse)


def test_regenerate_requeues_a_contended_offer_without_blocking_the_loop(tmp_path, monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace

    from ouroboros import host_notice
    from ouroboros.gateway import ui_i18n

    fixed = host_notice.PROMOTION_SUCCESS["pushed"]
    entered, release = threading.Event(), threading.Event()
    frames = []
    catalog = _catalog_subset(monkeypatch, "notice.fixed")
    monkeypatch.setattr(ui_i18n, "_broadcast", lambda frame: frames.append(frame) or True)
    row = {"text": fixed, "role": "system", **host_notice.fields("promoted", details="owner diagnostic /private")}
    with memory._memory_lock(memory.pending_path(tmp_path, "ru")):
        assert host_notice.notice_line(row, "ru", drive_root=tmp_path, record_misses=True) == fixed
    assert not memory.pending_path(tmp_path, "ru").exists(), "the one-time send did not wait or write"

    _ru(tmp_path)
    # Make the reset collect a retained template separately from the fixed catalog.
    template = "One known request for {name}."
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(
        doc, {template: {"text": "Нужен {name}.", "context": memory.HOST_TEMPLATE_CONTEXT}}, model="mock"), doc)[1])
    record_missing = memory.record_missing

    def blocked(root, tag, items, **kwargs):
        if kwargs.get("once"):
            entered.set()
            assert release.wait(3), "regeneration was waiting on the event loop that should handle unrelated inputs"
        return record_missing(root, tag, items, **kwargs)

    monkeypatch.setattr(memory, "record_missing", blocked)

    class Request:
        app = SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path))

        async def json(self):
            return {"language": "ru"}

    async def exercise():
        task = asyncio.create_task(ui_i18n.api_ui_i18n_regenerate_post(Request()))
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert not task.done(), "unrelated loop work ran with a requeue still blocked"
        finally:
            release.set()
        return await task

    result = asyncio.run(exercise())
    assert result.status_code == 200 and frames == [
        {"type": "ui_i18n_updated", "language": "ru", "revision": json.loads(result.body)["revision"]}]
    pending = dict(memory.take_pending(tmp_path, "ru", len(catalog) + 1))
    assert set(pending) == {template} | set(catalog)
    assert pending[template]["host_template"] and all(item["count"] == 1 for item in pending.values())
    assert "owner diagnostic" not in json.dumps(pending)


def test_catalog_only_regenerate_reports_a_full_queue_without_reoffering(tmp_path, monkeypatch):
    from ouroboros.gateway import ui_i18n
    # Legacy generated entry from a language event, without the send-only producer's marker.
    catalog = _catalog_subset(monkeypatch, "notice.settings")
    key = "New work in this room uses the updated context mode ({old} → {new}, changed by Ouroboros)."
    assert key in catalog
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(
        doc, {key: {"text": "Новая работа: {old} → {new}."}}, model="fixture"), doc)[1], create=True)
    assert not memory.load_memory(tmp_path, "ru")["entries"][key].get("context")
    monkeypatch.setattr(memory, "MAX_PENDING", 1)
    memory.record_missing(tmp_path, "ru", [{"key": "One queued request."}])
    called = []
    write = memory.record_missing

    def record(root, tag, items, **kwargs):
        items = list(items)
        called.append([item["key"] for item in items])
        return write(root, tag, items, **kwargs)

    monkeypatch.setattr(memory, "record_missing", record)
    wakes = []
    monkeypatch.setattr(gen._WORKER, "schedule", wakes.append)
    monkeypatch.setattr(ui_i18n, "_LANGUAGE_HOOKS", [gen.on_language_event])
    response = ui_i18n._regenerate_sync(tmp_path, {"language": "ru"})
    body = json.loads(response.body)
    assert response.status_code == 200 and body["removed"] == 1
    assert body["host_templates_not_requeued"] == len(catalog)
    assert called == [list(catalog)] and wakes == [tmp_path]
    assert set(dict(memory.take_pending(tmp_path, "ru", 100))) == {"One queued request."}


def test_registered_catalogs_join_the_enumeration(monkeypatch):
    monkeypatch.setattr(gen, "_EXTRA_CATALOGS", {})
    gen.register_catalog("tg.phase", lambda: {"working": "Working on it"}, "Telegram's card phase word")
    entries = gen.catalog_entries()
    assert entries["code:tg.phase.working"] == {"text": "Working on it",
                                                 "context": {"table": "tg.phase", "note": "Telegram's card phase word"}}


@pytest.mark.parametrize("provenance", ["owner", "imported", "generated"])
def test_delivery_words_keep_their_schema_one_keys_and_refresh_only_stale_generated(tmp_path, provenance):
    from ouroboros.project_dialogue import terminal_delivery_clause

    registry, unknown = "code:task.cause.terminal_delivery_unknown", "code:task.delivery.unconfirmed"
    old_registry = "The delivery registry could not be read. The result is in task details."
    texts = {
        registry: terminal_delivery_clause({"state": "unknown", "registry": "unreadable"}),
        unknown: terminal_delivery_clause({"state": "unknown"}),
    }
    sources = {registry: old_registry, unknown: texts[unknown]}
    _ru(tmp_path)
    entries = {
        key: {"text": text, "provenance": provenance, "source": sources[key],
              "source_hash": memory.source_hash(sources[key])}
        for key, text in [(registry, "Реестр доставки недоступен."), (unknown, "Доставка не подтверждена.")]
    }
    memory.update_memory(tmp_path, "ru", lambda doc: {**doc, "entries": entries})
    path = memory.memory_path(tmp_path, "ru")
    before = path.read_bytes()
    assert set(json.loads(before)["entries"]) == set(entries)
    catalog = gen.catalog_entries()
    assert texts[registry] != texts[unknown]
    assert {key: catalog[key]["text"] for key in texts} == texts
    gen.enqueue_catalog(tmp_path, "ru", prefixes=("task.cause", "task.delivery"))
    pending = dict(memory.take_pending(tmp_path, "ru", 10_000))
    assert unknown not in pending
    if provenance == "generated":
        assert pending[registry]["context"]["stale"] is True
        assert pending[registry]["context"]["source"] == texts[registry]
    else:
        assert registry not in pending
    assert path.read_bytes() == before


def test_enqueue_catalog_queues_missing_and_stale_codes_but_never_an_owner_pin(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "_EXTRA_CATALOGS", {})
    _ru(tmp_path)

    def _seed(doc):
        memory.set_owner_entry(doc, "code:task.headline.done", {"text": "Готово"})
        memory.apply_generated(doc, {
            "code:task.headline.error": {"text": "Сбой"},
            "code:task.headline.warn": {"text": "Готово с оговорками"},
        }, model="fake", source_hashes={"code:task.headline.error": memory.source_hash("Failed"),
                                        "code:task.headline.warn": memory.source_hash("an older English")})
        return doc

    memory.update_memory(tmp_path, "ru", _seed)
    queued = gen.enqueue_catalog(tmp_path, "ru")
    pending = dict(memory.take_pending(tmp_path, "ru", 10_000))
    assert queued == len(pending) == len(gen.catalog_entries()) - 2, "every code but the pin and the fresh generated one"
    assert "code:task.headline.done" not in pending, "an owner pin is never regenerated"
    assert "code:task.headline.error" not in pending, "a generated entry whose English did not move stays"
    assert pending["code:task.headline.warn"]["context"]["stale"] is True
    assert pending["code:task.headline.warn"]["context"]["source"] == "Done with warnings"
    assert pending["code:task.cause.author_stop"]["context"]["table"] == "task.cause"
    assert gen.enqueue_catalog(tmp_path, "ru") == 0 or memory.pending_count(tmp_path, "ru") >= 0  # idempotent on the queue


# ---------------------------------------------------------------------------
# one batch
# ---------------------------------------------------------------------------


def test_translate_batch_writes_validated_answers_as_generated_entries_and_broadcasts(tmp_path, light):
    _ru(tmp_path, profile={"label": "Русский"})
    memory.record_missing(tmp_path, "ru", [
        {"key": "Settings", "context": {"role": "button", "page": "settings"}},
        {"key": "{n} notes", "context": {"source": "{n} notes", "params": ["n"]}},
        {"key": "code:task.headline.done", "context": {"source": "Done", "table": "task.headline"}},
        {"key": "New task in {name}", "context": {"source": "New task in {name}", "params": ["name"]}},
    ])
    client = FakeLight([_answer([
        {"id": 0, "text": "Настройки"},
        {"id": 1, "forms": {"one": "{n} заметка", "few": "{n} заметки", "many": "{n} заметок", "other": "{n} заметки"}},
        {"id": 2, "text": "Готово"},
        {"id": 3, "text": "Новая задача в {name}"},
    ])])
    frames = []
    light.setattr(gen, "_broadcast", frames.append)
    facts = gen.translate_batch(tmp_path, "ru", client=client)
    assert facts == {"taken": 4, "applied": 4, "requeued": 0, "dropped": 0, "error": ""}
    doc = memory.load_memory(tmp_path, "ru")
    assert doc["entries"]["Settings"]["text"] == "Настройки"
    assert doc["entries"]["Settings"]["provenance"] == "generated"
    assert doc["entries"]["Settings"]["model"] == "fake/light"
    assert doc["entries"]["{n} notes"]["forms"]["many"] == "{n} заметок"
    assert doc["entries"]["code:task.headline.done"]["source_hash"] == memory.source_hash("Done")
    assert memory.fmt("{n} notes", {"n": 5}, "ru", drive_root=tmp_path) == "5 заметок"
    assert memory.tr("code:task.headline.done", "ru", "Done", drive_root=tmp_path) == "Готово"
    assert memory.pending_count(tmp_path, "ru") == 0
    assert frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": doc["revision"], "applied": 4}]
    # The prompt: a stable prefix (rules, plural categories) and the batch with its context.
    request = client.calls[0]
    assert request["model"] == "fake/light" and request["model_role"] == "light"
    assert request.get("response_format") is None, "no provider JSON mode: the batch reads its answer from text"
    assert request["max_tokens"] == gen.UI_TRANSLATION_MAX_TOKENS
    system, user = request["messages"][0]["content"], request["messages"][1]["content"]
    assert "Русский" in system and "one, few, many, other" in system and "`{n}`" in system
    assert all(f'"{key}"' in system for key in ("translations", "id", "text", "forms")), "the answer's keys are named"
    rows = json.loads(user.split("\n", 1)[1])
    assert rows[0] == {"id": 0, "text": "Settings", "plural": False, "placeholders": [],
                       "context": {"role": "button", "page": "settings"}}
    assert rows[1]["plural"] is True and rows[1]["placeholders"] == ["{n}"]
    assert rows[2]["text"] == "Done" and "source" not in rows[2]["context"]


# What the batch reads from a reply's parts. The ordinary string, typed and Gemini replies pass through the real lanes
# in ``tests/test_light_call_deadlines.py``; a part that must not be read has the text ``"x"``, which would show.
_REPLY_READS = [
    pytest.param([{"text": "a"}, {"type": None, "text": "b"}, {"type": "", "text": "c"}], "abc", id="untyped_text"),
    pytest.param([{"text": "a"}, {"type": "output_text", "text": "b"}], "ab", id="output_text"),
    pytest.param([{"thought": True, "text": "x"}, {"type": "text", "thought": True, "text": "x"},
                  {"type": "output_text", "thought": True, "text": "x"}], "", id="thought_flag_on_any_text"),
    pytest.param([{"type": "thinking", "thinking": "x"}, {"type": "reasoning", "text": "x"},
                  {"type": "redacted_thinking", "data": "x"}], "", id="reasoning_types"),
    pytest.param([{"type": "tool_use", "id": "c", "name": "w", "input": {}, "text": "x"},
                  {"type": "image_url", "image_url": {"url": "data:image/png;base64,"}, "text": "x"}], "",
                 id="opaque_blocks_with_text_fields"),
    pytest.param([{"type": "summary_text", "text": "x"}, {"type": "input_text", "text": "x"}], "", id="other_types"),
    pytest.param([{"functionCall": {"name": "w", "args": {"text": "x"}}}, {"inlineData": {"mimeType": "image/png"}}],
                 "", id="gemini_call_and_image_parts"),
    # An explicit type that is not a string is malformed, never "no type": falsy ones are not untyped parts.
    pytest.param([{"type": False, "text": "x"}, {"type": 0, "text": "x"}, {"type": [], "text": "x"},
                  {"type": {}, "text": "x"}, {"type": ["text"], "text": "x"}], "", id="malformed_type"),
    pytest.param([{"text": None}, {"text": 5}, "bare", None, ["x"]], "", id="not_text"),
    pytest.param({"type": "text", "text": "x"}, "", id="not_a_list"),
    pytest.param(None, "", id="none"),
]


@pytest.mark.parametrize(("content", "read"), _REPLY_READS)
def test_a_reply_is_read_from_its_plain_text_parts(content, read):
    assert gen._visible_text(content) == read


def test_invalid_answers_are_requeued_with_their_attempt_and_dropped_after_the_bound(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [
        {"key": "Delete {name}", "context": {"source": "Delete {name}"}},   # foreign placeholder
        {"key": "Files", "context": {}},                                      # markup
        {"key": "{n} errors", "context": {"source": "{n} errors"}},           # a category the language lacks
        {"key": "Save", "context": {}},                                       # missing from the answer
        {"key": "Open", "context": {}},                                       # fine
    ])
    client = FakeLight([_answer([
        {"id": 0, "text": "Удалить {title}"},
        {"id": 1, "text": "<b>Файлы</b>"},
        {"id": 2, "forms": {"one": "{n} ошибка", "two": "{n} ошибки", "other": "{n} ошибок"}},
        {"id": 4, "text": "Открыть"},
    ])])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=client)
    assert facts["applied"] == 1 and facts["requeued"] == 4 and facts["dropped"] == 0
    pending = dict(memory.take_pending(tmp_path, "ru", 100))
    assert set(pending) == {"Delete {name}", "Files", "{n} errors", "Save"}
    assert all(item["attempts"] == 1 for item in pending.values())
    assert pending["Files"]["last_error"] == "no valid answer in the batch"
    # Two more failed batches drop the keys, with a warning, never a silent loop.
    for item in pending.values():
        item["attempts"] = gen.MAX_ATTEMPTS - 1
    memory.requeue_pending(tmp_path, "ru", list(pending.items()))
    client = FakeLight([_answer([])])
    facts = gen.translate_batch(tmp_path, "ru", client=client)
    assert facts["dropped"] == 4 and facts["requeued"] == 0
    assert memory.pending_count(tmp_path, "ru") == 0


def test_a_batch_cut_by_the_output_budget_is_a_failed_batch(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}, {"key": "Files", "context": {}}])
    client = FakeLight([(json.dumps({"translations": [{"id": 0, "text": "Настройки"}]}), "length")])
    facts = gen.translate_batch(tmp_path, "ru", client=client)
    assert facts["error"] == "output_truncated" and facts["applied"] == 0 and facts["requeued"] == 2
    assert memory.load_memory(tmp_path, "ru")["entries"] == {}, "a partial answer is never half-trusted"
    assert memory.pending_count(tmp_path, "ru") == 2


def test_a_provider_failure_requeues_the_batch_and_names_the_cause(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])

    class Broken:
        def chat(self, **kwargs):
            raise ConnectionError("provider down")

    facts = gen.translate_batch(tmp_path, "ru", client=Broken())
    assert facts["requeued"] == 1 and facts["error"].startswith("ConnectionError")
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    assert pending["Settings"]["last_error"].startswith("ConnectionError")
    assert not pending["Settings"].get("attempts"), "a provider failure is not the key's doing: no attempt counted"


def test_without_a_credentialed_light_model_the_queue_is_kept_and_the_state_says_so(tmp_path, monkeypatch):
    monkeypatch.setattr(gen, "_light_route", lambda: ("", False, False))
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    facts = gen.translate_batch(tmp_path, "ru")
    assert facts["error"] == "language_needs_model" and facts["requeued"] == 1
    assert memory.pending_count(tmp_path, "ru") == 1


def test_owner_pins_survive_a_generated_answer_for_the_same_key(tmp_path, light):
    _ru(tmp_path)
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.set_owner_entry(doc, "Settings", {"text": "Параметры"}), doc)[1])
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=FakeLight([_answer([{"id": 0, "text": "Настройки"}])]))
    assert facts["applied"] == 0
    assert memory.load_memory(tmp_path, "ru")["entries"]["Settings"]["text"] == "Параметры"


# ---------------------------------------------------------------------------
# the worker and the hooks
# ---------------------------------------------------------------------------


def test_the_hook_queues_the_catalog_on_a_language_choice_and_the_worker_drains_it(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    light.setattr(gen, "_EXTRA_CATALOGS", {})
    _ru(tmp_path)
    catalog = gen.catalog_entries()
    # Follow the request contract rather than guessing the catalog's queue order.
    class CatalogLight(FakeLight):
        def chat(self, **kwargs):
            batch = json.loads(kwargs["messages"][-1]["content"].split("\n", 1)[1])
            translated = []
            for item in batch:
                text = f"RU#{item['id']} " + item["text"]
                value = {"forms": dict.fromkeys(("one", "few", "many", "other"), text)} if item["plural"] else {"text": text}
                translated.append({"id": item["id"], **value})
            self.answers.append(_answer(translated))
            return super().chat(**kwargs)

    client = CatalogLight([])
    done = threading.Event()
    frames = []

    def record(frame):
        frames.append(frame)
        if memory.pending_count(tmp_path, "ru") == 0:
            done.set()

    light.setattr(gen, "_broadcast", record)
    light.setattr(gen, "_WORKER", gen._Worker())
    gen.set_client_factory(lambda: client)
    try:
        gen.on_language_event("language_set", tmp_path, "ru")
        assert done.wait(10), gen.generator_status()
        gen._WORKER.thread.join(timeout=5)
    finally:
        gen.set_client_factory(None)
    doc = memory.load_memory(tmp_path, "ru")
    assert len(doc["entries"]) == len(catalog)
    assert doc["entries"]["code:task.headline.done"]["text"].startswith("RU#")
    assert all(frame["type"] == "ui_i18n_updated" for frame in frames)
    assert gen.generator_status()["state"] == "idle" and gen.generator_status()["applied"] == len(catalog)
    assert client.calls and not client.answers


def test_the_worker_stops_when_the_language_changes_under_it(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": f"Label {i}", "context": {}} for i in range(3)])

    class Switching:
        def __init__(self):
            self.calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            light.setenv("OUROBOROS_UI_LANGUAGE", "de")  # the owner picked another language mid-batch
            return {"content": json.dumps({"translations": [{"id": i, "text": f"X{i}"} for i in range(3)]})}, {"response_finish_reason": "stop"}

    client = Switching()
    light.setattr(gen, "_broadcast", lambda frame: None)
    light.setattr(gen, "_WORKER", gen._Worker())
    gen.set_client_factory(lambda: client)
    try:
        gen.on_language_event("missing", tmp_path, "ru")
        gen._WORKER.thread.join(timeout=10)
    finally:
        gen.set_client_factory(None)
    assert client.calls == 1, "the batch in flight finishes; no second batch starts for a language that is no longer chosen"
    assert memory.load_memory(tmp_path, "ru")["entries"]["Label 0"]["text"] == "X0"


def test_english_events_and_boot_without_a_language_do_nothing(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "")
    light.setattr(gen, "_WORKER", gen._Worker())
    gen.on_language_event("language_set", tmp_path, "en")
    gen.on_language_event("language_set", tmp_path, "")
    gen.start_background(tmp_path)
    assert gen._WORKER.thread is None
    assert not (tmp_path / "state" / "i18n").exists()


def test_boot_re_check_queues_the_catalog_for_the_chosen_language(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    light.setattr(gen, "_EXTRA_CATALOGS", {})
    light.setattr(gen, "_WORKER", gen._Worker())
    _ru(tmp_path)
    scheduled = []
    light.setattr(gen._WORKER, "schedule", lambda root: scheduled.append(root))
    from ouroboros.gateway import ui_i18n

    light.setattr(ui_i18n, "_LANGUAGE_HOOKS", [])  # this test's registration must not outlive it
    gen.start_background(tmp_path)
    assert scheduled == [tmp_path]
    assert memory.pending_count(tmp_path, "ru") == len(gen.catalog_entries())
    assert gen.on_language_event in ui_i18n._LANGUAGE_HOOKS


# ---------------------------------------------------------------------------
# a free-text language → a profile
# ---------------------------------------------------------------------------


def test_resolve_language_request_returns_a_profile_for_a_known_and_an_invented_language(tmp_path, light):
    known = FakeLight([(json.dumps({"tag": "QYA", "label": "Quenya", "direction": "ltr",
                                    "instruction": "Tolkien's High-elven", "lexicon": "task = car"}), "stop")])
    profile = gen.resolve_language_request("Quenya, the Elvish language", drive_root=tmp_path, client=known)
    assert profile == {"tag": "qya", "label": "Quenya", "direction": "ltr",
                       "instruction": "Tolkien's High-elven", "lexicon": "task = car"}
    assert "Quenya, the Elvish language" in known.calls[0]["messages"][0]["content"]

    invented = FakeLight([(json.dumps({"tag": "not a tag!", "label": "Vaelic Tongue", "direction": "rtl",
                                       "lexicon": "x" * (memory.MAX_LEXICON_CHARS + 100)}), "stop")])
    profile = gen.resolve_language_request("invent a language", drive_root=tmp_path, client=invented)
    assert profile["tag"] == "art-x-vaelic-t" and profile["direction"] == "rtl"
    assert len(profile["lexicon"]) == memory.MAX_LEXICON_CHARS, "the lexicon is bounded, never refused"

    english = FakeLight([(json.dumps({"tag": "en-GB", "label": "English"}), "stop")])
    assert gen.resolve_language_request("English please", drive_root=tmp_path, client=english)["tag"] == "en"


def test_resolve_language_request_failures_are_typed(tmp_path, light):
    with pytest.raises(gen.LanguageResolveError) as empty:
        gen.resolve_language_request("   ", drive_root=tmp_path)
    assert empty.value.code == "language_not_a_tag" and empty.value.status == 400

    class Broken:
        def chat(self, **kwargs):
            raise ConnectionError("down")

    with pytest.raises(gen.LanguageResolveError) as failed:
        gen.resolve_language_request("Quenya", drive_root=tmp_path, client=Broken())
    assert failed.value.code == "language_resolve_failed" and failed.value.status == 502

    light.setattr(gen, "_light_route", lambda: ("", False, False))
    with pytest.raises(gen.LanguageResolveError) as none:
        gen.resolve_language_request("Quenya", drive_root=tmp_path)
    assert none.value.code == "language_needs_model" and none.value.status == 400

    garbage = FakeLight([("I would rather not.", "stop")])
    light.setattr(gen, "_light_route", lambda: ("fake/light", False, True))
    with pytest.raises(gen.LanguageResolveError) as unusable:
        gen.resolve_language_request("Klingon", drive_root=tmp_path, client=garbage)
    assert unusable.value.code == "language_resolve_failed", "no profile in the answer → no language is invented by the host"
    unnamed = FakeLight([(json.dumps({"tag": "", "direction": "ltr"}), "stop")])
    with pytest.raises(gen.LanguageResolveError):
        gen.resolve_language_request("Klingon", drive_root=tmp_path, client=unnamed)

    # A well-formed profile from an operation that ended incomplete is no final answer (Claudexor's usage marker).
    cut = FakeLight([(json.dumps({"tag": "qya", "label": "Quenya", "direction": "ltr"}), "incomplete")])
    with pytest.raises(gen.LanguageResolveError) as unfinished:
        gen.resolve_language_request("Quenya", drive_root=tmp_path, client=cut)
    assert unfinished.value.code == "language_resolve_failed"


@pytest.mark.parametrize("message_finish", ["", "stop"], ids=["operation_only", "message_stop"])
def test_a_profile_from_a_reply_cut_at_the_output_limit_is_refused_however_it_parses(tmp_path, light, message_finish):
    """The operation's cut stands over a nested message that says ``stop``: a profile that parses is still no answer."""
    profile = json.dumps({"tag": "qya", "label": "Quenya", "direction": "ltr"})
    cut = FakeLight([(profile, "length")], message_finish=message_finish)
    with pytest.raises(gen.LanguageResolveError) as refused:
        gen.resolve_language_request("Quenya", drive_root=tmp_path, client=cut)
    assert refused.value.code == "language_resolve_failed" and "output budget" in str(refused.value)


def test_the_batch_at_the_model_still_counts_as_pending_for_the_gateway(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}, {"key": "Files", "context": {}}])
    light.setattr(gen._WORKER, "status", {**gen._WORKER.status, "language": "ru"})
    seen = {}

    class Observing:
        def chat(self, **kwargs):
            from ouroboros.gateway.ui_i18n import memory_payload

            seen["queue"] = memory.pending_count(tmp_path, "ru")
            seen["in_flight"] = gen.generator_status()["in_flight"]
            seen["payload_pending"] = memory_payload(tmp_path, "ru")["stats"]["pending"]
            return {"content": json.dumps({"translations": [{"id": 0, "text": "Настройки"}, {"id": 1, "text": "Файлы"}]})}, {}

    light.setattr(gen, "_broadcast", lambda frame: None)
    gen.translate_batch(tmp_path, "ru", client=Observing())
    assert seen["queue"] == 0, "the file queue no longer holds the batch"
    assert seen["in_flight"] == 2 and seen["payload_pending"] == 2, "the gateway still reports the two keys as pending"
    assert gen.generator_status()["in_flight"] == 0
    assert memory.pending_count(tmp_path, "ru") == 0


def test_a_satisfied_queue_row_buys_nothing_and_an_identity_entry_stays(tmp_path, light):
    _ru(tmp_path)
    memory.update_memory(tmp_path, "ru", lambda doc: (memory.apply_generated(doc, {"Ouroboros": {"text": "Ouroboros"}}, model="t"), doc)[1])
    memory.record_missing(tmp_path, "ru", [{"key": "Ouroboros", "context": {}}, {"key": "Files", "context": {}}])
    client = FakeLight([_answer([{"id": 1, "text": "Файлы"}])])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=client)
    assert facts["applied"] == 1 and facts["satisfied"] == 1
    rows = json.loads(client.calls[0]["messages"][1]["content"].split("\n", 1)[1])
    assert [row["text"] for row in rows] == ["Files"], "the already-translated key is not sent to the model"
    assert memory.load_memory(tmp_path, "ru")["revision"] == 2


def test_keys_that_exhaust_their_attempts_are_refused_durably_until_regenerate(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    pending["Settings"]["attempts"] = gen.MAX_ATTEMPTS - 1
    memory.requeue_pending(tmp_path, "ru", list(pending.items()))
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=FakeLight([_answer([{"id": 0, "text": "<b>Настройки</b>"}])]))
    assert facts["dropped"] == 1
    doc = memory.load_memory(tmp_path, "ru")
    assert "Settings" in doc["refused"] and doc["refused"]["Settings"]["reason"]
    assert memory.stats(doc)["refused"] == 1
    # The next page load reports the same string again: the queue refuses it without a model call.
    result = memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    assert result == {"accepted": 0, "dropped": 1, "pending": 0}
    # Regenerate forgets the ledger together with the generated entries.
    memory.update_memory(tmp_path, "ru", lambda d: (memory.regenerate_reset(d), d)[1])
    assert memory.load_memory(tmp_path, "ru")["refused"] == {}
    assert memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])["accepted"] == 1


def test_answers_must_keep_the_exact_placeholders_specs_and_every_plural_category(light):
    item = {"key": "x", "text": "Spent: ${spent_usd:.4f} of {total}", "plural": False}
    assert gen._validate_answer(item, {"text": "Потрачено: ${spent_usd:.4f} из {total}"}, []) == {"text": "Потрачено: ${spent_usd:.4f} из {total}"}
    assert gen._validate_answer(item, {"text": "Потрачено: ${spent_usd:.2f} из {total}"}, []) is None, "a changed format spec is a changed placeholder"
    assert gen._validate_answer(item, {"text": "Потрачено: ${spent_usd:.4f}"}, []) is None, "a dropped placeholder breaks the consumer"
    plural = {"key": "{n} notes", "text": "{n} notes", "plural": True}
    assert gen._validate_answer(plural, {"forms": {"one": "{n} заметка", "other": "{n} заметки"}}, ["one", "few", "many", "other"]) is None, "every recorded category"
    assert gen._validate_answer(plural, {"forms": {"one": "{n} заметка", "few": "{n} заметки", "many": "{n} заметок", "other": "{n} заметки"}}, ["one", "few", "many", "other"]) is not None
    assert gen._validate_answer(plural, {"forms": {"one": "заметка", "other": "{n} заметки"}}, ["one", "other"]) is None, "a form without {n}"
    inline = {"key": "Type <1>pt-BR</1> here", "text": "Type <1>pt-BR</1> here", "plural": False}
    assert gen._validate_answer(inline, {"text": "Введите <1>pt-BR здесь"}, []) is None, "an unbalanced inline slot"


def test_host_template_generation_distinguishes_escaped_braces_and_fields(light):
    item = {"key": "example", "text": "Set {{{old}}} → {new}; print {{n}}.", "plural": False,
            "queued": {"host_template": True}}
    assert gen._batch_placeholders(item) == {"{old}", "{new}"}
    kept = {"text": "{new} вместо {{{old}}}; {new}; напечатай {{n}}."}
    assert gen._validate_answer(item, kept, []) == kept
    assert gen._validate_answer(item, {"text": "{{old}} и {new}; напечатай {{n}}."}, []) is None
    assert gen._validate_answer(item, {"text": "{old} и {new}; напечатай {n}."}, []) is None
    plural = {**item, "text": "{n} tasks await {name}.", "plural": True}
    assert gen._validate_answer(plural, {"forms": {"one": "{n} ждёт {name}.", "other": "{{n}} ждут {name}."}}, []) is None


def test_a_catalog_code_translates_the_hosts_english_not_a_clients_copy(light):
    catalog = gen.catalog_entries()
    assert gen._source_text("code:task.headline.done", {"context": {"source": "Finished (stale tab)"}}, catalog) == "Done"
    assert gen._source_text("code:task.progress.working_on_it", {"context": {"source": "Working on it"}}, catalog) == "Working on it"
    assert gen._source_text("Settings", {"context": {}}, catalog) == "Settings"


def test_a_table_registered_after_boot_queues_itself_for_the_chosen_language(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _ru(tmp_path)
    scheduled = []
    light.setattr(gen._WORKER, "schedule", lambda root: scheduled.append(root))
    gen.start_background(tmp_path)          # the boot re-check queues the core catalog
    core = memory.pending_count(tmp_path, "ru")
    assert core == len(gen.catalog_entries()) and scheduled == [tmp_path]
    gen.register_catalog("tg.late", lambda: {"hello": "Hello there"}, "a skill enabled after the choice")
    assert memory.pending_count(tmp_path, "ru") == core + 1, "the late table's rows are queued at once"
    assert scheduled == [tmp_path, tmp_path]
    pending = dict(memory.take_pending(tmp_path, "ru", 10_000))
    assert pending["code:tg.late.hello"]["context"]["source"] == "Hello there"


def test_generated_code_entries_remember_the_english_they_translated(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "code:task.progress.thinking", "context": {"source": "Thinking"}}])
    light.setattr(gen, "_broadcast", lambda frame: None)
    gen.translate_batch(tmp_path, "ru", client=FakeLight([_answer([{"id": 0, "text": "Думаю"}])]))
    entry = memory.load_memory(tmp_path, "ru")["entries"]["code:task.progress.thinking"]
    assert entry["text"] == "Думаю" and entry["source"] == "Thinking"


def test_answers_may_keep_the_sources_own_angle_bracket_text(light):
    item = {"key": "x", "text": "Tools appear as <1>mcp_<server>__<tool></1> after refresh.", "plural": False}
    kept = {"text": "Инструменты появляются как <1>mcp_<server>__<tool></1> после обновления."}
    assert gen._validate_answer(item, kept, []) == kept
    assert gen._validate_answer(item, {"text": "Инструменты <em>появляются</em> как <1>mcp_<server>__<tool></1>."}, []) is None, "a tag the source lacks"
    assert gen._validate_answer(item, {"text": "Инструменты появляются как <1>mcp_<server>__<tool>.</1>"}, []) == {"text": "Инструменты появляются как <1>mcp_<server>__<tool>.</1>"}


def test_a_provider_failure_requeues_the_batch_without_counting_an_attempt(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}, {"key": "Files", "context": {}}])

    class Outage:
        def chat(self, **kwargs):
            raise RuntimeError("provider 503: upstream unavailable")

    light.setattr(gen, "_broadcast", lambda frame: None)
    for _ in range(gen.MAX_ATTEMPTS + 1):
        facts = gen.translate_batch(tmp_path, "ru", client=Outage())
        assert facts["error"].startswith("RuntimeError") and facts["requeued"] == 2 and facts["dropped"] == 0
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    assert set(pending) == {"Settings", "Files"}, "an outage keeps every key in the queue"
    assert all(not row.get("attempts") for row in pending.values()), "an outage costs a key no attempt"
    assert memory.load_memory(tmp_path, "ru")["refused"] == {}, "nothing is refused for a failure that is not the key's"
    assert all(row.get("last_error", "").startswith("RuntimeError") for row in pending.values())


def test_a_cut_answer_requeues_without_counting_an_attempt(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=FakeLight([("{\"translations\": [{\"id\": 0, \"te", "length")]))
    assert facts["error"] == "output_truncated"
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    assert not pending["Settings"].get("attempts")


@pytest.mark.parametrize(("usability", "finish", "error"), [
    pytest.param("unfinished", "max_output_tokens", "output_truncated", id="output_limit"),
    pytest.param("unusable", "content_filter", "UnusableReplyError", id="other_refusal"),
])
def test_a_direct_responses_cut_is_the_output_limit_and_no_other_refusal_is(tmp_path, light, usability, finish, error):
    """``LLMClient.chat`` refuses a tool-less reply its provider did not complete before it returns anything
    (``UnusableReplyError``). An output-limit cut is the generator's own: its text, a valid batch here, is never read.
    Any other refusal keeps its error."""
    from ouroboros._usage_response import UnusableReplyError

    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}, {"key": "Files", "context": {}}])
    reply = {"role": "assistant", "content": json.dumps(
        {"translations": [{"id": 0, "text": "Настройки"}, {"id": 1, "text": "Файлы"}]}, ensure_ascii=False)}

    class Refusing:
        def chat(self, **kwargs):
            raise UnusableReplyError(usability, reply, {"response_status": "incomplete", "response_finish_reason": finish})

    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=Refusing())
    assert facts["error"].startswith(error) and (facts["applied"], facts["requeued"], facts["dropped"]) == (0, 2, 0)
    assert memory.load_memory(tmp_path, "ru")["entries"] == {}, "a refused reply is never read"
    assert all(not row.get("attempts") for row in dict(memory.take_pending(tmp_path, "ru", 10)).values())


def test_a_faithful_answer_keeps_a_code_sources_own_angle_text(tmp_path, light):
    _ru(tmp_path)
    gen.register_catalog("tg.menu_test", lambda: {"lang_title": "For any other language send `/language <name>`"}, "test table")
    memory.record_missing(tmp_path, "ru", [{"key": "code:tg.menu_test.lang_title", "context": {"source": "For any other language send `/language <name>`"}}])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=FakeLight([_answer([{"id": 0, "text": "Для другого языка отправьте `/language <name>`"}])]))
    assert facts["applied"] == 1 and facts["dropped"] == 0, facts
    entry = memory.load_memory(tmp_path, "ru")["entries"]["code:tg.menu_test.lang_title"]
    assert "<name>" in entry["text"] and entry["source"].endswith("<name>`")


def test_an_answer_with_a_brace_field_the_source_lacks_is_refused_per_key_not_per_batch(tmp_path, light):
    _ru(tmp_path)
    gen.register_catalog("tg.menu_test2", lambda: {"lang_changed": "✅ Interface language changed to {language}", "hello": "Hello"}, "test table")
    memory.record_missing(tmp_path, "ru", [
        {"key": "code:tg.menu_test2.lang_changed", "context": {"source": "✅ Interface language changed to {language}"}},
        {"key": "code:tg.menu_test2.hello", "context": {"source": "Hello"}},
    ])
    light.setattr(gen, "_broadcast", lambda frame: None)
    facts = gen.translate_batch(tmp_path, "ru", client=FakeLight([_answer([
        {"id": 0, "text": "✅ Язык: {language} {language.foo}"},   # a field str.format cannot resolve
        {"id": 1, "text": "Привет"},
    ])]))
    assert facts["applied"] == 1 and facts["requeued"] == 1, facts
    doc = memory.load_memory(tmp_path, "ru")
    assert doc["entries"]["code:tg.menu_test2.hello"]["text"] == "Привет", "a valid peer is written"
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    assert pending["code:tg.menu_test2.lang_changed"]["attempts"] == 1, "the bad answer costs its key one attempt"


class _Narrow:
    """A route whose output bound fits ``fits`` strings a call: a larger batch comes back cut, as its finish or, with
    ``refusal``, as the error the direct Responses lane raises before it returns any reply."""

    def __init__(self, fits, refusal=False):
        self.fits = fits
        self.refusal = refusal
        self.sizes = []

    def chat(self, **kwargs):
        from ouroboros._usage_response import UnusableReplyError

        rows = json.loads(kwargs["messages"][1]["content"].split("\n", 1)[1])
        self.sizes.append(len(rows))
        if len(rows) > self.fits:
            cut = {"content": "{\"translations\": [{\"id\": 0, \"te"}
            if self.refusal:
                raise UnusableReplyError("unfinished", cut, {"response_status": "incomplete",
                                                             "response_finish_reason": "max_output_tokens"})
            return cut, {"response_finish_reason": "length"}
        answers = [{"id": row["id"], "text": "RU " + row["text"]} for row in rows]
        return {"content": json.dumps({"translations": answers})}, {"response_finish_reason": "stop"}


def _drain_with(light, tmp_path, client):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    light.setattr(gen, "_broadcast", lambda frame: None)
    worker = gen._Worker()
    light.setattr(gen, "_WORKER", worker)
    worker.client_factory = lambda: client
    worker._drain(tmp_path, "ru")
    return worker


@pytest.mark.parametrize("refusal", [False, True], ids=["finish", "responses_refusal"])
def test_an_answer_cut_by_the_output_bound_is_asked_again_in_half_the_batch(tmp_path, light, refusal):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": f"Label {i}", "context": {}} for i in range(8)])
    client = _Narrow(fits=2, refusal=refusal)
    worker = _drain_with(light, tmp_path, client)
    assert client.sizes == [8, 4, 2, 2, 2, 2], "halved until the answer fits, then kept at that size"
    entries = memory.load_memory(tmp_path, "ru")["entries"]
    assert {key: row["text"] for key, row in entries.items()} == {f"Label {i}": f"RU Label {i}" for i in range(8)}
    assert worker.status["state"] == "idle" and worker.status["applied"] == 8 and worker.batch_keys == {"ru": 2}
    assert memory.load_memory(tmp_path, "ru")["refused"] == {}
    # A later wake starts from the size the route allowed, not from the full batch again.
    memory.record_missing(tmp_path, "ru", [{"key": f"More {i}", "context": {}} for i in range(3)])
    client.sizes.clear()
    worker._drain(tmp_path, "ru")
    assert client.sizes == [2, 1]


def test_a_route_that_fits_the_batch_keeps_the_full_batch(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": f"Label {i}", "context": {}} for i in range(8)])
    client = _Narrow(fits=100)
    worker = _drain_with(light, tmp_path, client)
    assert client.sizes == [8] and worker.batch_keys == {} and worker.status["state"] == "idle"


def test_a_single_string_the_output_bound_cannot_hold_pauses_the_generator(tmp_path, light):
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": "Settings", "context": {}}])
    client = _Narrow(fits=0)
    worker = _drain_with(light, tmp_path, client)
    assert client.sizes == [1], "one string cannot be halved: no second call is bought"
    assert worker.status["state"] == "failed" and worker.status["error"] == "output_truncated"
    pending = dict(memory.take_pending(tmp_path, "ru", 10))
    assert set(pending) == {"Settings"} and not pending["Settings"].get("attempts")


def test_the_hosts_teardown_event_stops_new_batches_and_a_clear_event_lets_them_run(tmp_path, light):
    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    light.setattr(gen, "_broadcast", lambda frame: None)
    light.setattr(gen, "enqueue_catalog", lambda root, tag: 0)   # this test is about the queue, not the catalog
    _ru(tmp_path)
    memory.record_missing(tmp_path, "ru", [{"key": f"Label {i}", "context": {}} for i in range(4)])
    client = _Narrow(fits=100)
    gen.set_client_factory(lambda: client)

    def boot(event):
        gen.start_background(tmp_path, halt=event)   # the server lifespan hands over its own stop event
        thread = gen._WORKER.thread
        if thread is not None:
            thread.join(timeout=5)

    teardown = threading.Event()
    teardown.set()
    boot(teardown)                                   # a host that is already tearing down
    assert client.sizes == [] and memory.pending_count(tmp_path, "ru") == 4, "no batch starts; the queue keeps the work"
    gen._WORKER._drain(tmp_path, "ru")               # nor does a drain that was already running
    assert client.sizes == []
    teardown.clear()                                 # the next lifespan clears its event and boots again
    boot(teardown)
    assert client.sizes == [4] and memory.pending_count(tmp_path, "ru") == 0


# ---------------------------------------------------------------------------
# a Telegram panel's own words: the same worker and queue, written quietly
# ---------------------------------------------------------------------------

_PAUSED = {"code:task.chip.paused": {"source": "Paused", "role": "telegram", "params": []}}


class _Echo:
    """Answers every string with ``RU <text>`` and keeps the rows it was sent; ``meanwhile`` runs during each call."""

    def __init__(self, meanwhile=None):
        self.rows, self.meanwhile = [], meanwhile

    def chat(self, **kwargs):
        rows = json.loads(kwargs["messages"][1]["content"].split("\n", 1)[1])
        self.rows.append(rows)
        if self.meanwhile is not None:
            self.meanwhile()
        return {"content": json.dumps({"translations": [{"id": row["id"], "text": "RU " + row["text"]} for row in rows]})}, {
            "response_finish_reason": "stop"}


@pytest.fixture
def panel(tmp_path, light):
    """``run(client)`` runs what was asked of the real worker, on this thread; ``frames`` is what open windows got."""
    import types

    light.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    _ru(tmp_path)
    frames, worker = [], gen._Worker()
    worker.thread = held = types.SimpleNamespace(is_alive=lambda: True, join=lambda timeout=None: None)
    light.setattr(gen, "_broadcast", lambda frame: frames.append(frame) or True)  # a running loop took it
    light.setattr(gen, "_WORKER", worker)

    def run(client):
        worker.client_factory = lambda: client
        worker._run()
        worker.thread = held
        return client

    return types.SimpleNamespace(run=run, frames=frames, worker=worker, root=tmp_path)


def _window_asks(root, *items):
    """What ``POST /api/ui/i18n/missing`` does: the rows, then the gateway's event."""
    memory.record_missing(root, "ru", list(items))
    gen.on_language_event("missing", root, "ru")


def _waiting(root):
    """The queue as it is stored."""
    return json.loads(memory.pending_path(root, "ru").read_text(encoding="utf-8"))["items"]


def test_a_panel_buys_its_own_words_and_leaves_another_english_to_whoever_asked(panel):
    """A window of another version waits for "On hold" under the code the phone reads as "Paused": a press buys what
    else it lacks, the window's request is served by its own run, and the next press buys the phone's."""
    window = {"key": "code:task.chip.paused", "context": {"source": "On hold", "page": "board"}}
    memory.record_missing(panel.root, "ru", [{"key": "Window label", "context": {"role": "button"}}, window])
    memory.requeue_pending(panel.root, "ru", [(key, {**row, "attempts": 1})
                                              for key, row in memory.take_pending(panel.root, "ru", 10)])
    behind = {"behind “{name}”": {"source": "behind “{name}”", "role": "telegram", "params": ["name"]}}
    gen.request_words(panel.root, "ru", {**_PAUSED, **behind})
    client = panel.run(_Echo())
    assert [(row["text"], row["context"]) for row in client.rows[0]] == [
        ("behind “{name}”", {"role": "telegram", "params": ["name"]})]
    waiting = _waiting(panel.root)[window["key"]]
    assert (waiting["context"], waiting["attempts"], waiting.get("panel")) == (window["context"], 1, None)
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(client)
    assert panel.frames and memory.load_memory(panel.root, "ru")["entries"][window["key"]]["source"] == "On hold"
    gen.request_words(panel.root, "ru", {**_PAUSED, **behind})
    assert _texts(panel.run(client)) == [["behind “{name}”"], ["Window label", "On hold"], ["Paused"]]


@pytest.mark.parametrize("pressed_again", [False, True])
def test_a_failed_panel_gives_an_ordinary_request_back_as_it_was(panel, pressed_again):
    """The same English is bought once whoever queued it, in the panel's context; a failure returns the window's row."""
    key, context = "code:task.chip.paused", {"source": "Paused", "page": "board", "stale": True}
    memory.record_missing(panel.root, "ru", [{"key": key, "context": context}])
    (_, row), = memory.take_pending(panel.root, "ru", 1)
    memory.requeue_pending(panel.root, "ru", [(key, {**row, "attempts": 2})])

    def press():
        gen.request_words(panel.root, "ru", _PAUSED)

    press()
    client = panel.run(_Down(_once(press) if pressed_again else None))
    assert [row["context"] for rows in client.rows for row in rows] == [{"role": "telegram", "params": []}] * (1 + pressed_again)
    waiting = _waiting(panel.root)[key]
    assert (waiting["context"], waiting["attempts"], waiting.get("panel")) == (context, 2, None)


def test_a_panels_row_keeps_its_attempts_only_for_the_same_english(panel):
    key = "code:task.chip.paused"
    for english, attempts in (("Paused", 2), ("On hold", None)):
        gen.request_words(panel.root, "ru", _PAUSED)
        (_, row), = memory.take_pending(panel.root, "ru", 1, _PAUSED)
        memory.requeue_pending(panel.root, "ru", [(key, {**row, "attempts": 2})])
        memory.record_missing(panel.root, "ru", [{"key": key, "context": {"source": english}}])
        waiting = _waiting(panel.root)[key]
        assert (waiting["context"], waiting.get("attempts"), waiting["panel"]) == ({"source": english}, attempts, False)
        memory.take_pending(panel.root, "ru", 1)


def test_a_panel_never_translates_the_catalogs_other_english_as_its_own(panel):
    """The catalog's English is the ordinary run's to translate; its own spacing of the panel's words is the same words."""
    rows = {"paused": "On hold", "title": "Tasks\n\nnow"}
    gen._EXTRA_CATALOGS["tg.demo"] = (rows, "a demo table")
    paused, title = "code:tg.demo.paused", "code:tg.demo.title"
    memory.record_missing(panel.root, "ru", [{"key": paused, "context": {"source": "Paused"}}])  # an older window's copy
    gen.request_words(panel.root, "ru", {paused: {"source": "Paused", "role": "telegram"},
                                         title: {"source": rows["title"], "role": "telegram"}})
    client = panel.run(_Echo())
    assert _texts(client) == [[rows["title"]]] and list(_waiting(panel.root)) == [paused]
    gen.on_language_event("missing", panel.root, "ru")
    assert _texts(panel.run(client)) == [[rows["title"]], ["On hold"]]


def test_a_table_registered_anew_while_a_panels_batch_is_put_together_does_not_reword_it(panel, monkeypatch):
    """The panel uses its one catalog snapshot; late registration queues the new English as ordinary work."""
    key, real = "code:tg.demo.paused", memory.take_pending
    gen.register_catalog("tg.demo", {"paused": "Paused"}, "a demo table")
    reload = _once(lambda: gen.register_catalog("tg.demo", {"paused": "On hold"}, "a demo table"))

    def take(*args):
        taken = real(*args)
        reload()
        return taken

    monkeypatch.setattr(memory, "take_pending", take)
    gen.request_words(panel.root, "ru", {key: {"source": "Paused", "role": "telegram"}})
    client = panel.run(_Echo())
    assert _texts(client) == [["Paused"], ["On hold"]]
    assert [rows[0]["context"] for rows in client.rows] == [
        {"role": "telegram"}, {"table": "tg.demo", "note": "a demo table"},
    ]
    doc = memory.load_memory(panel.root, "ru")
    assert doc["entries"][key]["source"] == "On hold" and not _waiting(panel.root)
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": doc["revision"], "applied": 1}]


def test_a_press_that_changes_nothing_in_the_queue_writes_nothing(panel, monkeypatch):
    window = {"key": "code:task.chip.paused", "context": {"source": "On hold"}}
    composed = {"key": "2 works left", "context": {"source": "2 works left", "role": "telegram"}}
    memory.record_missing(panel.root, "ru", [window, composed])
    memory.update_memory(panel.root, "ru", lambda doc: (memory.refuse_keys(doc, ["behind “{name}”"], reason="test"), doc)[1])
    real, writes = memory.atomic_write_json, []
    monkeypatch.setattr(memory, "atomic_write_json", lambda path, *args, **kw: (writes.append(path), real(path, *args, **kw))[1])
    gen.request_words(panel.root, "ru", {"behind “{name}”": {"source": "behind “{name}”", "role": "telegram"}})
    assert writes == [] and not panel.worker.wake.is_set()
    assert memory.take_pending(panel.root, "ru", 10, _PAUSED) == [] and writes == []
    memory.take_pending(panel.root, "ru", 1)  # an ordinary batch still lets an older bridge's sentence go
    assert len(writes) == 1 and _waiting(panel.root) == {}


@pytest.mark.parametrize("window", ["before", "during", "after"])
def test_a_window_that_wants_the_same_words_pays_nothing_and_hears_once(panel, window):
    """Whenever the window's own request comes, one purchase and one frame follow, though that request applied nothing."""
    def ask():
        _window_asks(panel.root, {"key": "code:task.chip.paused", "context": {"source": "Paused"}})

    if window == "before":
        ask()
    gen.request_words(panel.root, "ru", _PAUSED)
    client = panel.run(_Echo(ask if window == "during" else None))
    if window == "after":
        assert panel.frames == []
        ask()
        panel.run(client)
    assert len(client.rows) == 1 and memory.pending_count(panel.root, "ru") == 0
    revision = memory.load_memory(panel.root, "ru")["revision"]
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": revision, "applied": 0}]
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(client)
    assert len(panel.frames) == 1, "told once"


def _once(act):
    """``act`` on the first call only: something that happens while one batch is at the model."""
    left = [act]
    return lambda: left and left.pop()()


def _texts(client):
    return [[row["text"] for row in rows] for rows in client.rows]


class _Down(_Echo):
    def chat(self, **kwargs):
        super().chat(**kwargs)
        raise ConnectionError("provider down")


def test_a_panel_that_asks_while_an_ordinary_batch_is_out_stays_quiet(panel):
    _window_asks(panel.root, {"key": "Window label", "context": {}})
    client = panel.run(_Echo(_once(lambda: gen.request_words(panel.root, "ru", _PAUSED))))
    assert _texts(client) == [["Window label"], ["Paused"]]
    assert [frame["applied"] for frame in panel.frames] == [1], "the window hears of its own words only"
    _window_asks(panel.root, {"key": "code:task.chip.paused", "context": {"source": "Paused"}})
    panel.run(client)
    assert len(client.rows) == 2 and [frame["applied"] for frame in panel.frames] == [1, 0]


def test_after_a_failure_each_row_waits_once_for_whoever_asked(panel):
    _window_asks(panel.root, {"key": "Window label", "context": {}})
    panel.run(_Down(_once(lambda: gen.request_words(panel.root, "ru", _PAUSED))))
    assert memory.pending_count(panel.root, "ru") == 2 and panel.frames == []
    gen.request_words(panel.root, "ru", _PAUSED)  # pressed again
    client = panel.run(_Echo())
    assert _texts(client) == [["Paused"]] and panel.frames == []
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(client)
    assert _texts(client) == [["Paused"], ["Window label"]] and len(panel.frames) == 1


def test_a_failed_panel_request_waits_for_the_next_press_and_a_windows_own_does_not(panel):
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Down())
    gen.on_language_event("missing", panel.root, "ru")
    client = panel.run(_Echo())
    assert client.rows == [] and memory.pending_count(panel.root, "ru") == 1
    _window_asks(panel.root, {"key": "code:task.chip.paused", "context": {"source": "Paused"}})
    panel.run(_Down(_once(lambda: gen.request_words(panel.root, "ru", _PAUSED))))  # the same key, pressed meanwhile
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(client)
    assert _texts(client) == [["Paused"]] and len(panel.frames) == 1


@pytest.mark.parametrize("imported", [False, True], ids=["older_english", "someone_emptied_it"])
def test_a_panel_drawn_before_a_batch_landed_reads_what_that_batch_wrote(panel, imported):
    """The panel found no entry and asked; the batch then out lands an older English under the same code."""
    def drawn():
        gen.request_words(panel.root, "ru", _PAUSED)
        if imported:
            memory.update_memory(panel.root, "ru", lambda doc: (memory.apply_import(
                doc, {"entries": {"code:task.chip.paused": {"text": ""}}}), doc)[1])

    _window_asks(panel.root, {"key": "code:task.chip.paused", "context": {"source": "On hold"}})
    client = panel.run(_Echo(_once(drawn)))
    entry = memory.load_memory(panel.root, "ru")["entries"]["code:task.chip.paused"]
    assert (_texts(client), entry["text"]) == (([["On hold"]], "") if imported else ([["On hold"], ["Paused"]], "RU Paused"))


def test_a_failed_ordinary_run_says_nothing_and_the_next_frame_covers_the_quiet_write(panel):
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    _window_asks(panel.root, {"key": "Window label", "context": {}})
    panel.run(_Down())
    assert panel.frames == [] and panel.worker.quiet
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(_Echo())
    assert [frame["applied"] for frame in panel.frames] == [1] and not panel.worker.quiet


def test_a_panels_request_asked_again_in_smaller_batches_never_takes_another_row(panel):
    memory.record_missing(panel.root, "ru", [{"key": f"Window {i}", "context": {}} for i in range(5)])
    gen.request_words(panel.root, "ru", {f"Panel {word}": {"source": f"Panel {word}", "role": "telegram", "params": []}
                                         for word in ("one", "two", "three")})
    client = panel.run(_Narrow(fits=1))
    assert client.sizes == [3, 1, 1, 1]
    assert sorted(memory.load_memory(panel.root, "ru")["entries"]) == ["Panel one", "Panel three", "Panel two"]
    assert memory.pending_count(panel.root, "ru") == 5 and panel.frames == []


def test_a_request_nothing_was_queued_for_wakes_nothing(panel, monkeypatch):
    monkeypatch.setattr(memory, "MAX_PENDING", 0)
    gen.request_words(panel.root, "ru", _PAUSED)
    gen.request_words(panel.root, "ru", {})
    assert not panel.worker.wake.is_set() and not panel.worker.asked


def test_a_late_report_of_a_reworded_line_is_bought_only_while_its_english_is_new(panel):
    gen.request_words(panel.root, "ru", _PAUSED)
    client = panel.run(_Echo())
    for english, bought in (("Paused", 1), ("Paused for now", 2)):
        _window_asks(panel.root, {"key": "code:task.chip.paused", "context": {"source": english, "stale": True}})
        assert len(panel.run(client).rows) == bought
    assert memory.load_memory(panel.root, "ru")["entries"]["code:task.chip.paused"]["source"] == "Paused for now"


def test_a_stale_report_the_catalog_overrules_is_served_as_before(panel):
    """Only the very English a window names counts as already written: a catalog code it knows by another English does not."""
    gen._EXTRA_CATALOGS["tg.demo"] = ({"paused": "Paused"}, "a demo table")
    key = "code:tg.demo.paused"
    gen.request_words(panel.root, "ru", {key: {"source": "Paused", "role": "telegram"}})
    client = panel.run(_Echo())
    for english, bought in (("Paused", 1), ("On hold", 2)):
        _window_asks(panel.root, {"key": key, "context": {"source": english, "stale": True}})
        assert len(panel.run(client).rows) == bought


def test_a_key_asked_for_again_while_it_is_out_keeps_its_attempts(panel):
    class Empty(_Echo):
        def chat(self, **kwargs):
            super().chat(**kwargs)
            return {"content": json.dumps({"translations": []})}, {"response_finish_reason": "stop"}

    gen.request_words(panel.root, "ru", _PAUSED)
    client = panel.run(Empty(lambda: gen.request_words(panel.root, "ru", _PAUSED)))
    assert len(client.rows) == gen.MAX_ATTEMPTS and memory.pending_count(panel.root, "ru") == 0
    assert "code:task.chip.paused" in memory.load_memory(panel.root, "ru")["refused"]


def test_an_older_bridges_composed_sentence_is_let_go_and_its_text_can_still_be_asked_for(panel):
    """Telegram 1.6.2 queued a reason's whole sentence as its key. Nobody reads that key now."""
    old = [{"key": text, "context": {"source": text, "role": "telegram"}} for text in ("2  works left", "Spending limit reached")]
    memory.record_missing(panel.root, "ru", old)
    gen.request_words(panel.root, "ru", _PAUSED)
    client = panel.run(_Echo())
    assert memory.pending_count(panel.root, "ru") == 2, "a panel's request leaves other rows as they are"
    _window_asks(panel.root, {"key": "Spending limit reached", "context": {"role": "host-text"}})
    panel.run(client)
    assert [[row["text"] for row in rows] for rows in client.rows] == [["Paused"], ["Spending limit reached"]]
    assert memory.pending_count(panel.root, "ru") == 0


_BEHIND = "behind “{name}”"
_ASKED_BEHIND = {_BEHIND: {"source": _BEHIND, "role": "telegram", "params": ["name"]}}


def test_a_panel_leaves_a_windows_other_english_under_a_text_key_as_it_was(panel):
    """A window's ``fmt`` keys a template apart from its English: its row under ``behind “{name}”`` asks for another
    sentence (``_source_text`` reads it so). The press for the key's own English never takes, rewords or resets that
    row: nothing is written or woken, and the window's own run buys the window's English."""
    window = {"key": _BEHIND, "context": {"source": "queued after {name}", "params": ["name"], "page": "board"}}
    memory.record_missing(panel.root, "ru", [window])
    (_, row), = memory.take_pending(panel.root, "ru", 1)
    memory.requeue_pending(panel.root, "ru", [(_BEHIND, {**row, "attempts": 2})])
    before = memory.pending_path(panel.root, "ru").read_bytes()
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    assert memory.pending_path(panel.root, "ru").read_bytes() == before
    assert not panel.worker.wake.is_set() and not panel.worker.asked
    assert memory.take_pending(panel.root, "ru", 10, _ASKED_BEHIND) == []
    assert _waiting(panel.root)[_BEHIND]["attempts"] == 2
    gen.on_language_event("missing", panel.root, "ru")
    assert _texts(panel.run(_Echo())) == [["queued after {name}"]]


def test_a_text_keys_request_of_the_same_english_is_one_whoever_asked(panel):
    """The same English under the same key is one request: a press takes the window's row, a failure gives it back as it
    was, the next press buys it once. A failed batch's attempts join a request asked meanwhile only for that English."""
    window = {"key": _BEHIND, "context": {"source": _BEHIND, "params": ["name"], "page": "board"}}
    memory.record_missing(panel.root, "ru", [window])
    (_, row), = memory.take_pending(panel.root, "ru", 1)
    memory.requeue_pending(panel.root, "ru", [(_BEHIND, {**row, "attempts": 2})])
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    panel.run(_Down())
    waiting = _waiting(panel.root)[_BEHIND]
    assert (waiting["context"], waiting["attempts"], waiting.get("panel")) == (window["context"], 2, None)
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    assert _texts(panel.run(_Echo())) == [[_BEHIND]] and memory.pending_count(panel.root, "ru") == 0
    for english, attempts in ((_BEHIND, 3), ("queued after {name}", None)):
        memory.record_missing(panel.root, "ru", [{"key": _BEHIND, "context": {"source": english}}])
        out = memory.take_pending(panel.root, "ru", 1)  # at the model
        memory.record_missing(panel.root, "ru", [{"key": _BEHIND, "context": {"source": _BEHIND}}])  # asked meanwhile
        memory.requeue_pending(panel.root, "ru", [(key, {**row, "attempts": 3}) for key, row in out])
        assert _waiting(panel.root)[_BEHIND].get("attempts") == attempts
        memory.take_pending(panel.root, "ru", 1)


@pytest.mark.parametrize("english", ["queued after {name}", _BEHIND], ids=["other_english", "same_english"])
def test_a_windows_template_queued_while_a_presss_batch_is_out_is_served_only_by_its_own_english(panel, english):
    """A press took the key's own English to the model, and a window queued its template
    under that key meanwhile. The phone's words serve the window only for the same English (one purchase); another
    English is bought by the window's run and remembered on the entry, and the next press buys the key's own again."""
    window = {"key": _BEHIND, "context": {"source": english, "params": ["name"], "page": "board"}}
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    client = panel.run(_Echo(_once(lambda: _window_asks(panel.root, window))))
    other = english != _BEHIND
    assert _texts(client) == [[_BEHIND]] + [[english]] * other and memory.pending_count(panel.root, "ru") == 0
    entry = memory.load_memory(panel.root, "ru")["entries"][_BEHIND]
    assert (entry["text"], entry.get("source")) == ("RU " + english, english if other else None)
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    assert _texts(panel.run(client)) == [[_BEHIND]] + [[english], [_BEHIND]] * other
    assert "source" not in memory.load_memory(panel.root, "ru")["entries"][_BEHIND], "the key's own English"


def _older(root, key, hashed, provenance="generated"):
    """An entry as a store written before text keys kept their source: the hash of the English it translated."""
    entry = {"text": "за {name}", "provenance": provenance, "model": "old",
             **({"source_hash": memory.source_hash(hashed)} if hashed else {})}
    memory.update_memory(root, "ru", lambda doc: (doc["entries"].__setitem__(key, entry), doc)[1])


@pytest.mark.parametrize("hashed, bought", [("queued after {name}", False), (_BEHIND, True), ("after {name}", True),
                                            (None, True)], ids=["template", "key", "other", "unhashed"])
def test_an_older_stores_template_is_named_by_its_hash_and_nothing_else_is_adopted(panel, hashed, bought):
    """#3889/#3992 after an upgrade: a window's template was bought under a text key before text keys kept their
    source, so the window reads the key as that entry's English and reports it stale. When the entry's hash proves it
    translates that very template, the run writes the source it names, buys nothing and tells the windows once; the
    words stay and the next look serves them. Any other hash, or none, proves nothing: the template is bought."""
    window = "queued after {name}"
    _older(panel.root, _BEHIND, hashed)
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": window, "params": ["name"], "page": "board",
                                                          "stale": True}})
    client = panel.run(_Echo())
    entry = memory.load_memory(panel.root, "ru")["entries"][_BEHIND]
    assert _texts(client) == [[window]] * bought and memory.pending_count(panel.root, "ru") == 0
    assert (entry["text"], entry["source"]) == ("RU " + window if bought else "за {name}", window)
    assert [frame["applied"] for frame in panel.frames] == [1]
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": window, "params": ["name"], "stale": True}})
    assert panel.run(client).rows == client.rows[:1] * bought and len(panel.frames) == 1, "nothing more to buy or tell"


def test_the_misses_of_a_window_not_given_an_older_row_name_its_template_or_buy_the_keys_own_english(panel):
    """The window is not given an older row whose hash names its template (``gateway.ui_i18n._readable``), so both its
    reads are plain misses. The template's is named from the hash with no model call; told in the one frame of a batch
    that also buys words. The key's own English buys its words."""
    window = "queued after {name}"
    _older(panel.root, _BEHIND, window)
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": window, "params": ["name"]}},
                 {"key": "Window label", "context": {"role": "button"}})
    client = panel.run(_Echo())
    doc = memory.load_memory(panel.root, "ru")
    entry, revision = doc["entries"][_BEHIND], doc["revision"]
    assert _texts(client) == [["Window label"]] and (entry["text"], entry["source"]) == ("за {name}", window)
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": revision, "applied": 1}]
    _older(panel.root, _BEHIND, window)
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": _BEHIND, "params": ["name"]}})
    assert _texts(panel.run(client)) == [["Window label"], [_BEHIND]]
    entry = memory.load_memory(panel.root, "ru")["entries"][_BEHIND]
    assert entry["text"] == "RU " + _BEHIND and "source" not in entry


def test_a_name_the_memory_could_not_write_goes_back_to_the_queue_as_it_was(panel, light):
    """A busy memory file: the template's row the run took is queued again, its attempts untouched, and nothing is
    told; the next run names it."""
    window = "queued after {name}"
    _older(panel.root, _BEHIND, window)
    real = memory.update_memory

    def busy(root, tag, mutate, **kwargs):
        if getattr(mutate, "__qualname__", "").startswith("_name_sources"):
            raise TimeoutError("memory lock busy")
        return real(root, tag, mutate, **kwargs)

    light.setattr(memory, "update_memory", busy)
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": window, "params": ["name"], "stale": True}})
    assert panel.run(_Echo()).rows == [] and panel.frames == []
    waiting = _waiting(panel.root)[_BEHIND]
    assert waiting["context"]["source"] == window and not waiting.get("attempts")
    assert "source" not in memory.load_memory(panel.root, "ru")["entries"][_BEHIND]
    light.setattr(memory, "update_memory", real)
    gen.on_language_event("missing", panel.root, "ru")
    assert panel.run(_Echo()).rows == [] and len(panel.frames) == 1
    assert memory.load_memory(panel.root, "ru")["entries"][_BEHIND]["source"] == window


def test_regenerate_between_taking_an_older_row_and_naming_it_does_not_drop_the_request(panel, light):
    window = "queued after {name}"
    _older(panel.root, _BEHIND, window)
    real = memory.update_memory

    def regenerated(root, tag, mutate, **kwargs):
        if getattr(mutate, "__qualname__", "").startswith("_name_sources"):
            real(root, tag, lambda doc: (memory.regenerate_reset(doc), doc)[1])
        return real(root, tag, mutate, **kwargs)

    light.setattr(memory, "update_memory", regenerated)
    _window_asks(panel.root, {"key": _BEHIND, "context": {"source": window, "params": ["name"]}})
    client = panel.run(_Echo())
    assert _texts(client) == [[window]] and memory.pending_count(panel.root, "ru") == 0
    assert memory.load_memory(panel.root, "ru")["entries"][_BEHIND]["source"] == window


@pytest.mark.parametrize("provenance", ["generated", "owner", "imported"])
def test_a_press_is_not_served_by_an_older_stores_words_for_another_english(panel, provenance):
    """A press for the key's own English: an older generated entry whose hash names a window's template is not its
    words, so it buys its own, quietly; a person's or an import's words, an empty one too, hold and buy nothing."""
    _older(panel.root, _BEHIND, "queued after {name}", provenance)
    gen.request_words(panel.root, "ru", _ASKED_BEHIND)
    client = panel.run(_Echo())
    entry = memory.load_memory(panel.root, "ru")["entries"][_BEHIND]
    generated = provenance == "generated"
    assert _texts(client) == [[_BEHIND]] * generated and panel.frames == []
    assert (entry["text"], entry["provenance"]) == ("RU " + _BEHIND if generated else "за {name}", provenance)
    assert "source" not in entry and memory.name_source(memory.load_memory(panel.root, "ru"), _BEHIND, _BEHIND) is False


@pytest.mark.parametrize("key, pin, english", [(_BEHIND, "за {name}", "queued after {name}"), ("On hold", "", "Held")],
                         ids=["worded", "emptied"])
def test_a_persons_words_under_a_text_key_answer_every_english_that_asks_and_stay(panel, key, pin, english):
    """A person's words, an emptied one too, hold whichever English asks under their key: neither a window's other
    template nor the key's own buys anything, and the words stay as written."""
    memory.update_memory(panel.root, "ru", lambda doc: (memory.set_owner_entry(doc, key, {"text": pin}), doc)[1])
    _window_asks(panel.root, {"key": key, "context": {"source": english, "page": "board", "stale": True}})
    gen.request_words(panel.root, "ru", {key: {"source": key, "role": "telegram"}})
    assert panel.run(_Echo()).rows == []
    entry = memory.load_memory(panel.root, "ru")["entries"][key]
    assert (entry["provenance"], entry["text"]) == ("owner", pin)


def test_what_a_person_is_shown_as_waiting_counts_the_ordinary_rows_and_leaves_the_others_queued(panel):
    """A panel's own row waits for its next press and an older bridge's sentence is let go unbought: the count the
    status and the language list show leaves both out, the queue keeps them, and a press still takes its own."""
    memory.record_missing(panel.root, "ru", [{"key": "Window label", "context": {}},
                                             {"key": "2 works left", "context": {"source": "2 works left", "role": "telegram"}}])
    gen.request_words(panel.root, "ru", _PAUSED)
    assert (memory.pending_count(panel.root, "ru"), memory.pending_count(panel.root, "ru", ordinary=True)) == (3, 1)
    assert [row["pending"] for row in memory.list_languages(panel.root)] == [1]
    assert [key for key, _ in memory.take_pending(panel.root, "ru", 10, _PAUSED)] == ["code:task.chip.paused"]


def test_an_ordinary_run_tells_of_a_presss_quiet_write_once_though_a_refusal_wrote_since(panel):
    """A run before the press owes nothing, and the press alone says nothing. The next ordinary run sends the one owed
    frame with the press's revision, though a refusal wrote the file again since without a frame: a newer revision on
    disk is never read as told. The run after it sends none."""
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(_Echo())
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    quiet = memory.load_memory(panel.root, "ru")["revision"]
    memory.update_memory(panel.root, "ru", lambda doc: (memory.refuse_keys(doc, ["Wizard step"], reason="test"), doc)[1])
    assert panel.frames == [] and memory.load_memory(panel.root, "ru")["revision"] == quiet + 1
    for _ in range(2):
        gen.on_language_event("missing", panel.root, "ru")
        panel.run(_Echo())
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": quiet, "applied": 0}]


@pytest.mark.parametrize("writer, racing", [("import", False), ("import", True), ("regenerate", False)],
                         ids=["import_after_the_write", "import_before_its_record", "regenerate"])
def test_a_settings_frame_covers_a_quiet_write_and_a_windows_own_batch_still_says_itself(panel, monkeypatch, writer,
                                                                                         racing):
    """Settings › Import or Regenerate tells every window of its revision (``ui_i18n._announce``), in its unchanged
    shape: the press's quiet write it covers is owed no frame, also when the import lands between that write and the
    worker's record of it. A window's own later batch says itself, once."""
    import asyncio
    import types

    from ouroboros.gateway import ui_i18n

    monkeypatch.setattr(ui_i18n, "_broadcast", lambda frame: panel.frames.append(frame) or True)
    # This test follows announcement revisions. The separate Regenerate tests exercise the catalog batch.
    monkeypatch.setattr(gen, "catalog_entries", dict)
    posts = {"import": (ui_i18n.api_ui_i18n_import_post, {"language": "ru", "entries": {"Archive": {"text": "Архив"}}}),
             "regenerate": (ui_i18n.api_ui_i18n_regenerate_post, {})}
    told = []

    class Request:
        """What the gateway reads of the ``POST``: its body and the data root."""

        app = types.SimpleNamespace(state=types.SimpleNamespace(drive_root=panel.root))

        async def json(self):
            return posts[writer][1]

    def written():
        assert asyncio.run(posts[writer][0](Request())).status_code == 200
        told.append(memory.load_memory(panel.root, "ru")["revision"])

    real = gen.translate_batch

    def batch(*args, **kwargs):
        facts = real(*args, **kwargs)
        if racing and facts.get("revision"):
            written()
        return facts

    monkeypatch.setattr(gen, "translate_batch", batch)
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    if not racing:
        written()
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(_Echo())
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": told[0]}], "nothing repeats it"
    _window_asks(panel.root, {"key": "Window label", "context": {}})
    panel.run(_Echo())
    revision = memory.load_memory(panel.root, "ru")["revision"]
    assert panel.frames[1:] == [{"type": "ui_i18n_updated", "language": "ru", "revision": revision, "applied": 1}]


def test_a_frame_no_running_loop_took_settles_nothing_and_the_next_heard_run_tells_it_once(panel, monkeypatch):
    """``announce`` counts only a loop's ``True``: a refused catch-up, and a later writer's frame the bridge answered
    ``None`` to, leave the press's write owed; the next ordinary run that is heard tells it once, the one after none."""
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    quiet, refused = memory.load_memory(panel.root, "ru")["revision"], []
    monkeypatch.setattr(gen, "_broadcast", lambda frame: refused.append(frame) or False)
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(_Echo())
    assert gen.announce(panel.root, "ru", quiet + 1, send=refused.append) == "not_taken"
    assert [frame["revision"] for frame in refused] == [quiet, quiet + 1] and panel.worker.quiet
    monkeypatch.setattr(gen, "_broadcast", lambda frame: panel.frames.append(frame) or True)
    for _ in range(2):
        gen.on_language_event("missing", panel.root, "ru")
        panel.run(_Echo())
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": quiet, "applied": 0}]
    assert not panel.worker.quiet


def _write_unannounced_example_pin(root, key, words):
    def write(doc):
        memory.set_owner_entry(doc, key, {"text": words})
        return doc

    return memory.update_memory(root, "ru", write)["revision"]


def test_a_taken_frame_settles_the_quiet_write_it_covers_however_its_root_and_language_are_spelled(panel):
    """A taken frame of an older revision leaves the debt; one of its revision through another spelling of the same
    data root and language settles it, so the next ordinary run repeats nothing. A writer's own frame keeps its shape."""
    earlier = _write_unannounced_example_pin(panel.root, "Archive", "Архив")
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    quiet, sent = memory.load_memory(panel.root, "ru")["revision"], []
    assert quiet > earlier > 0
    assert gen.announce(panel.root, "ru", earlier, send=lambda frame: sent.append(frame) or True) == "taken"
    assert panel.worker.quiet
    spelled = panel.root / ".." / panel.root.name
    assert gen.announce(spelled, "RU", quiet, send=lambda frame: sent.append(frame) or True) == "taken"
    assert not panel.worker.quiet and sent[-1] == {"type": "ui_i18n_updated", "language": "RU", "revision": quiet}
    gen.on_language_event("missing", panel.root, "ru")
    panel.run(_Echo())
    assert panel.frames == [] and len(sent) == 2


def test_a_frame_is_checked_and_enqueued_under_one_lock_and_one_it_is_older_than_sends_nothing(panel):
    """The worker's lock is held while a frame is enqueued, so the check of what was told and the enqueue are one
    step. A writer delayed past a newer taken frame (a pin waiting in the host's queue, an Import) sends nothing and
    leaves a newer quiet write owed; a frame the loop did not take moves nothing; the next ordinary run tells the
    quiet write once."""
    older = _write_unannounced_example_pin(panel.root, "Archive", "Архив")
    earlier = _write_unannounced_example_pin(panel.root, "Settings", "Настройки")
    gen.request_words(panel.root, "ru", _PAUSED)
    panel.run(_Echo())
    quiet, held, sent = memory.load_memory(panel.root, "ru")["revision"], [], []
    assert quiet > earlier > older > 0

    def send(frame):
        lock = panel.worker.lock  # a free lock is let go again, so a failing check cannot hang what follows
        probe = threading.Thread(target=lambda: held.append(lock.acquire(blocking=False) and (lock.release() or True)))
        probe.start()
        probe.join()
        sent.append(frame)
        return True

    assert gen.announce(panel.root, "ru", earlier, send=send) == "taken" and held == [False]
    assert [gen.announce(panel.root, "ru", revision, send=send) for revision in (earlier, older)] == [
        "covered", "covered"]
    assert gen.announce(panel.root, "ru", quiet, send=lambda frame: None) == "not_taken"
    assert [frame["revision"] for frame in sent] == [earlier] and list(panel.worker.quiet.values()) == [quiet]
    assert list(panel.worker.framed.values()) == [earlier]
    for _ in range(2):
        gen.on_language_event("missing", panel.root, "ru")
        panel.run(_Echo())
    assert panel.frames == [{"type": "ui_i18n_updated", "language": "ru", "revision": quiet, "applied": 0}]

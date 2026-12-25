"""WS transient refusals and bus-mediated host notices preserve their English source and literal values."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros import composer_cognition, host_notice, i18n_memory, server_liveness, ui_translation
from ouroboros.context_view_facts import _low_start_notice, low_start_line
from ouroboros.gateway import ui_holds, ws
from tests.test_memory_low_start import _plan, _room


@pytest.mark.parametrize("kind,reason", [
    ("ws_initializing", "⚠️ System is still initializing. Please wait a moment and try again."),
    ("ws_store_busy", "⚠️ Your message was not saved: the dialogue store is busy. Please send it again."),
    ("ws_quote_unavailable", "The quoted message is unavailable. Retry or clear the quote."),
    ("ws_quote_not_authored", "This message has no text you can quote. Clear the quote or select another passage."),
    ("peer_letter_reply_invalid", "Choose a whole letter part in this chat to reply to it."),
    ("peer_letter_reply_command", "Commands cannot reply to a letter part. Clear the quote to send the command."),
    ("peer_letter_reply_unavailable", "The letter part is unavailable in this chat. Retry or clear the reply."),
    ("ws_send_conflict", "This send already belongs to a different message. Send these words as a new message."),
    ("ws_room_word_lapsed", "⚠️ Your message was not saved: Ouroboros could not confirm this room just now. This tab keeps it."),
    ("ws_profile_mismatch", "⚠️ This page was opened under a different data profile; the message was not saved. "
     "Reload the page to continue."),
])
def test_a_fixed_socket_refusal_keeps_english_and_sends_only_the_stored_notice(kind, reason):
    frame = json.loads(ws._initialization_notice("cm-1", 5, kind=kind))
    assert frame["content"] == reason
    assert frame["role"] == "system" and frame["system_type"] == "initialization_notice"
    assert frame["client_message_id"] == "cm-1" and frame["chat_id"] == 5
    assert frame["notice"] == {"code": kind, "template": reason.removeprefix("⚠️ "), "values": {}}


@pytest.mark.parametrize("case,key", [("changed", "ws_model_choice_changed"),
                                      ("unconfirmed", "ws_model_choice_unconfirmed"), ("other", "")])
def test_model_choice_refusal_uses_its_actual_producer_and_keeps_reason_code(case, key, monkeypatch):
    source = composer_cognition.MODEL_CHOICE_NOTICE_TEMPLATES
    sent = []

    class Socket:
        async def send_text(self, text):
            sent.append(json.loads(text))

    def saved(*_a, **_kw):
        if case == "unconfirmed":
            raise OSError("a private path")
        return {"choice_token": "new"}

    def accept():
        if case == "other":
            raise composer_cognition.ModelChoiceChanged("Custom refusal")
        composer_cognition.new_work_choice(None, 5, "work", None, "old")

    monkeypatch.setattr(composer_cognition, "_room_saved_choice", saved)
    asyncio.run(ws._accept_chat_after(Socket(), None, accept, "cm-1", 5))
    assert len(sent) == 1
    frame = sent[0]
    assert (frame["client_message_id"], frame["chat_id"], frame["reason_code"]) == ("cm-1", 5, "model_choice_changed")
    if key:
        assert frame["notice"] == {"code": key, "template": source[key], "values": {}}
        assert frame["content"] == source[key]
    else:
        assert frame["content"] == "Custom refusal" and "notice" not in frame


def test_the_default_socket_refusal_and_an_untyped_reason():
    frame = json.loads(ws._initialization_notice())
    assert frame["notice"]["code"] == "ws_initializing"
    assert frame["content"] == "⚠️ System is still initializing. Please wait a moment and try again."
    reason = "⚠️ Startup failed before the chat could accept messages. (boom)"
    frame = json.loads(ws._initialization_notice(reason=reason))
    assert frame["content"] == reason and "notice" not in frame


def test_passive_refusal_templates_are_enqueued_as_the_text_keys_the_reader_uses(tmp_path, monkeypatch):
    offered = {}
    monkeypatch.setattr(i18n_memory, "cached_memory", lambda *_a: {})

    def record(root, tag, items):
        assert root == tmp_path and tag == "ru"
        offered.update((item["key"], item["context"]["source"]) for item in items)
        return {"accepted": len(items)}

    monkeypatch.setattr(i18n_memory, "record_missing", record)
    expected = (*ws.WS_NOTICE_TEMPLATES.values(), *composer_cognition.MODEL_CHOICE_NOTICE_TEMPLATES.values(),
                *server_liveness.BOOT_NOTICE_TEMPLATES.values(), *server_liveness.HELD_WORDS.values())
    assert ui_translation.enqueue_catalog(tmp_path, "ru", prefixes=("notice.ws", "notice.boot")) == len(expected)
    assert offered == {i18n_memory.key_text(text): text for text in expected}


def test_ready_boot_refusal_keeps_the_english_and_has_its_own_template(monkeypatch):
    monkeypatch.setattr(server_liveness, "boot_document", lambda *_a, **_kw: {"phase": "ready"})
    text, said = server_liveness.boot_notice()
    assert text == "⚠️ The chat is not accepting messages right now; this message was not saved. Send it again in a moment."
    assert said["notice"] == {"code": "boot_ready", "template": text.removeprefix("⚠️ "), "values": {}}


def _memory(monkeypatch, keys):
    monkeypatch.setattr(i18n_memory, "cached_memory", lambda *_a: {"entries": {
        i18n_memory.key_text(source): {"text": translated, "provenance": "owner"} for source, translated in keys.items()
    }})


@pytest.mark.parametrize("many", [False, True])
def test_hold_notice_translates_item_descriptions_and_grammar_but_not_names(many, monkeypatch, tmp_path):
    _memory(monkeypatch, {
        "a browser": "Браузер",
        "In {surface}, the page stopped while the {tab} widget of {skill} was starting.":
            "{surface}: страница остановилась, пока запускался виджет {tab} навыка {skill}.",
        "In {surface}, the page stopped while the {tab} widget of {skill},":
            "{surface}: страница остановилась при запуске виджета {tab} навыка {skill},",
        "the page code of {skill} were starting.": "а также кода страницы навыка {skill}.",
    })
    keys = ["widget:Кот:🧮"] + (["module:Голос:code"] if many else [])
    items = [(ui_holds._item(tmp_path, key)[0], key + "@r1") for key in keys]
    text, meta = ui_holds._hold_notice("a browser", items)
    english = "In a browser, the page stopped while the 🧮 widget of Кот"
    assert text == english + (", the page code of Голос were starting." if many else " was starting.")
    row = {"role": "system", "system_type": "ui_hold", "text": text, **meta}
    assert host_notice.notice_line(row, "ru", drive_root=tmp_path) == (
        "Браузер: страница остановилась при запуске виджета 🧮 навыка Кот, а также кода страницы навыка Голос."
        if many else "Браузер: страница остановилась, пока запускался виджет 🧮 навыка Кот.")


def _low(plan, mode, task):
    return _low_start_notice(plan.projection(mode).memory_facts, mode, task, plan.model)


def test_the_low_start_line_and_notice_agree_for_every_cause():
    cases = [
        (_plan(_room()), "low"), (_plan(_room()), "nano"), (_plan(_room("route"), model="opus"), "low"),
        (_plan(_room("route")), "low"), (_plan(_room(zero_need=1_150_000), model="opa"), "low"),
        (_plan({"cause": "crowded", "window": 1_000_000, "book_required": True, "room_id": "1",
                "floor_need": 830_000, "zero_need": 900_000}), "low"),
    ]
    for plan, mode in cases:
        line, meta = _low(plan, mode, "rootA")
        assert line and line == low_start_line(plan, mode, "rootA")
        notice = meta["notice"]
        assert notice["template"].format_map(notice["values"]) == line
        assert notice["code"] == "low_start"
        labels = {"ran": mode.title(), "wanted": "Max", **({"low": "Low"} if mode == "nano" else {})}
        assert notice["terms"] == {slot: {"text": label, "scope": ".chat-context-strip"} for slot, label in labels.items()}
        assert set(notice["values"]) <= {"task_id", "model", *labels}


def test_a_low_start_translates_cause_and_book_words_with_literal_route(monkeypatch, tmp_path):
    room = _room("route") | {"book_required": True}
    text, meta = _low(_plan(room, model="原形 {route}"), "nano", "id071")
    template = ("Task {task_id} runs in {ran} for now (this task's directly required handbook stays whole), "
                "not in your {wanted}: on {model} the window cannot hold my core, the body map and the rest of this "
                "start beside the work's room even with no memory; folding my memory cannot change that; "
                "{low} did not fit either. Your setting stays {wanted}.")
    assert meta["notice"]["template"] == template
    assert text == template.format(task_id="id071", model="原形 {route}", ran="Nano", wanted="Max", low="Low")
    suffix = i18n_memory.SCOPE_SEPARATOR
    _memory(monkeypatch, {template: "{task_id}: на {model} временно {ran}. {low} не подошёл. Настройка {wanted}.",
                          "Nano": "Другое имя", "Max": "Чужое имя", "Low": "Не тот режим",
                          "Nano" + suffix + '.chat-context-strip': "Нано",
                          "Max" + suffix + '[data-mode="max"]': "Полный",
                          "Low" + suffix + '[data-mode="low"]': "Сжатый"})
    assert host_notice.notice_line({"role": "system", "text": text, **meta}, "ru", drive_root=tmp_path) == (
        "id071: на 原形 {route} временно Нано. Сжатый не подошёл. Настройка Полный.")


def test_a_refused_first_send_and_a_start_that_owes_no_line(monkeypatch, tmp_path):
    plan = _plan(None)
    plan.projection = lambda _mode: SimpleNamespace(memory_facts={"role": "integrator", "first_contact_preference": "maps"})
    line, meta = _low(plan, "low", "rootR")
    notice = meta["notice"]
    assert notice["code"] == "low_start_refusal" and notice["template"].format_map(notice["values"]) == line
    assert notice["values"] == {"task_id": "rootR", "ran": "Low", "wanted": "Max"}
    assert line.startswith("Task rootR runs in Low for now, not in your Max: a larger request was refused")
    assert line.endswith("Your setting stays Max.")
    suffix = i18n_memory.SCOPE_SEPARATOR
    _memory(monkeypatch, {notice["template"]: "{task_id}: {ran} вместо {wanted}. Выбор: {wanted}.",
                          "Low" + suffix + '[data-mode="low"]': "Сжатый",
                          "Max" + suffix + '[data-mode="max"]': "Полный"})
    assert host_notice.notice_line({"role": "system", "text": line, **meta}, "ru", drive_root=tmp_path) == (
        "rootR: Сжатый вместо Полный. Выбор: Полный.")
    assert _low(_plan(_room("held")), "max", "t") == ("", {})
    assert _low(_plan(None, role="child"), "low", "t") == ("", {})


def test_a_skill_repair_receipt_stays_literal():
    words = "Починка навыка: произвольный текст клиента «как есть»"
    row = {"role": "system", "system_type": "skill_repair", "content": words, "text": words}
    assert host_notice.view(row) == {}
    assert host_notice.line_parts(row, "ru") == (words, "")

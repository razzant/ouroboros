"""Run ordinary native Telegram callbacks through the real poll cursor and local preview handler."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from functools import partial
from importlib.util import module_from_spec, spec_from_file_location
from types import SimpleNamespace as NS
from urllib.parse import urlencode

import httpx
import pytest
from starlette.requests import Request

from ouroboros import consciousness_view, places
from ouroboros.dialogue_store import append
from ouroboros.gateway.state import api_consciousness
from supervisor import panic_choice
from tests import test_telegram_quiz_answers as quiz


@pytest.fixture
def panel(tmp_path, monkeypatch):
    plugin = quiz._load_plugin()
    quiz._settings(tmp_path, TELEGRAM_COMMAND_MODE="full_access")
    # A normal saved installation where no desktop offer stands. No Panic state
    # or lifecycle is exercised; its wire shape has a separate projection test.
    monkeypatch.setattr(panic_choice, "preview_start", lambda root: {} if root == tmp_path else pytest.fail("wrong drive"))
    control = NS(enabled=False, apply=True, unavailable=set(), calls=[], reads=[], updates=[], mode="full_access",
                 lang="en")
    runtime = {"server_port": 8765, "data_dir": tmp_path}
    api = quiz.Api(tmp_path)
    client = quiz.Client("fixture-only")
    client.check_binding = lambda: None
    panels = plugin.telegram_mind.PanelSession()
    api.get_runtime_info = lambda: runtime
    cursor = plugin.PollCursor(tmp_path / "cursor.json", "https://api.telegram.org", "fixture")
    binding = NS(current=lambda _generation: True)

    def describe(_enabled=None):
        stored = [{"place_id": p.place_id, "state": p.state, "label": p.label}
                  for p in places.load_places(tmp_path)] if "unread" not in control.unavailable else None
        return consciousness_view.describe_consciousness_state({"places_brief": stored}, control.enabled)

    app = NS(state=NS(drive_root=tmp_path, describe_consciousness=describe, describe_bg_consciousness_state=describe))

    async def read_preview(params):
        return await api_consciousness(Request({"type": "http", "app": app,
                                                "query_string": urlencode(params).encode()}))

    class InMemoryGateway:
        def __init__(self, *, timeout, follow_redirects, trust_env):
            assert timeout > 0 and not follow_redirects and not trust_env

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, url, *, params=None):
            if url == "http://127.0.0.1:8765/api/state":
                assert not params
                control.reads.append("status")
                if "status" in control.unavailable:
                    return httpx.Response(503)
                return httpx.Response(200, json={"bg_consciousness_state": describe()})
            assert url == "http://127.0.0.1:8765/api/consciousness"
            key = (params or {}).get("switch", "readback")
            control.reads.append(key)
            if key in control.unavailable:
                return httpx.Response(503)
            response = await read_preview(params or {})
            return httpx.Response(response.status_code, content=response.body)

    async def post(_api, path, body):
        assert path == "/chat/inject"
        control.calls.append(body)
        if control.apply:
            control.enabled = body["text"] == "/bg start"
        return 202, {"ok": True, "status": "accepted"}

    state_module = __import__(plugin._load_runtime_state.__module__, fromlist=["httpx"])
    monkeypatch.setattr(state_module, "httpx", NS(AsyncClient=InMemoryGateway))
    monkeypatch.setattr(plugin, "_host_post", post)
    monkeypatch.setattr(plugin.telegram_mind, "_READBACK_DELAY_SEC", 0)

    def add_place(label="Lab <notes>"):
        place = places.connect_place(tmp_path, connector="fixture", provider="telegram", label=label,
                                     account_id="123", conversation_id="456")
        # The actual preview's 7-day read comes from the dialogue store.
        append(tmp_path, "chat", {
            "ts": datetime.now(timezone.utc).isoformat(), "direction": "in", "type": "place_arrival", "chat_id": 9,
            "text": "hello", "source": "presence:telegram", "sender_label": "Lecturer", "sender_session_id": "r1",
            "client_message_id": "fixture-arrival", "place_id": place.place_id,
            "transport": {"provider": "telegram", "actor": {"platform_actor_id": "r1", "is_bot": False}},
        })

    def mark_places_unreadable():
        def unreadable(*_, **__):
            raise OSError("synthetic place-store read failure")
        monkeypatch.setattr(places, "place_records", unreadable)
        control.unavailable.add("unread")

    def press(data, *, sender=42, message_id=77, replay=False):
        if replay:
            return control.updates[-1]
        seq = len(control.updates) + 60
        update = {"update_id": seq, "callback_query": {"id": f"cb{seq}", "data": data, "from": {"id": sender},
                  "message": {"message_id": message_id, "chat": {"id": 42, "type": "private"}}}}
        control.updates.append(update)
        return update

    async def batch(*updates):
        return await plugin.handle_poll_batch(
            api, client, updates, cursor, binding, 0, "42", 6, control.mode, control.lang,
            authorize=plugin._authorized_owner, is_panic=plugin._panic_update, panic_is_current=plugin._panic_is_current,
            on_message=partial(plugin._handle_owner_message, panels=panels),
            on_callback=partial(plugin._handle_poll_callback, panels=panels),
        )

    async def delivered():
        await asyncio.gather(*panels._jobs)

    def tap(data, **kwargs):
        async def tap_and_view():
            assert await batch(press(data, **kwargs)) == (False, control.lang)
            await delivered()
        asyncio.run(tap_and_view())

    control.tap, control.add_place, control.unreadable = tap, add_place, mark_places_unreadable
    control.batch, control.press, control.delivered, control.close = batch, press, delivered, panels.close
    control.read_preview = read_preview
    control.client, control.plugin, control.cursor, control.tmp_path = client, plugin, cursor, tmp_path
    return control


def screen(panel):
    chat, message, text, keyboard = panel.client.edits[-1]
    assert (chat, message) == (42, 77)
    return text, [button for row in keyboard for button in row]


@pytest.mark.parametrize("to", ["on", "off"])
def test_open_offer_keep_reopen_confirm_and_read_back(panel, to):
    panel.add_place()
    panel.enabled = to == "off"
    action_word = "Turn off" if panel.enabled else "Turn on"
    panel.tap("nav:mind")
    text, buttons = screen(panel)
    assert "When Ouroboros acts" in text
    assert buttons[0]["text"] == f"{action_word} consciousness"
    press = buttons[0]["callback_data"]
    panel.tap(press)
    text, buttons = screen(panel)
    assert not panel.calls and f"{action_word} consciousness?" in text and "Lab <notes>" in text
    assert "Lab <notes>: 1" in text
    assert ("keep working" if to == "off" else "sees what is unread") in text
    turn, keep = [button["callback_data"] for button in buttons]
    assert [button["text"] for button in buttons] == [action_word, "Keep on" if to == "off" else "Keep off"]
    panel.tap(keep)
    assert not panel.calls and screen(panel)[1][0]["callback_data"] == press
    panel.tap(press)
    renewed_turn, renewed_keep = [button["callback_data"] for button in screen(panel)[1]]
    assert renewed_turn != turn and renewed_keep != keep
    panel.tap(renewed_turn)
    (command,) = panel.calls
    assert command["text"] == ("/bg start" if to == "on" else "/bg stop")
    assert command["ui_control"] == {"name": "telegram_mind_panel"} and command["user_id"] == 42
    text, buttons = screen(panel)
    assert buttons[0]["text"] == ("Turn off consciousness" if to == "on" else "Turn on consciousness")
    assert "not confirmed" not in text and panel.cursor.offset == 65
    panel.tap(renewed_turn, replay=True)
    assert len(panel.calls) == 1
    assert len(panel.client.toasts) == len(panel.updates) == len({cb_id for cb_id, _ in panel.client.toasts})


@pytest.mark.parametrize("to", ["on", "off"])
def test_known_empty_goes_directly_with_one_callback_ack(panel, to):
    panel.enabled = to == "off"
    panel.tap("nav:mind")
    _, buttons = screen(panel)
    panel.tap(buttons[0]["callback_data"])
    assert panel.reads == ["status", to, "readback"]
    assert len(panel.calls) == 1 and len(panel.client.toasts) == len(panel.client.edits) == 2
    assert not panel.client.panels and "consciousness?" not in screen(panel)[0]


def test_cancelled_mind_controls_remain_terminal_in_the_saved_cursor(panel):
    offer = panel.press("cmd_act:bg_start")
    navigation = panel.press("nav:status")
    ordinary_message = {"update_id": 62, "message": {"chat": {"id": 42}, "message_id": 91}}
    pending = [offer, navigation, ordinary_message]
    cursor = panel.cursor
    cursor.settle_cancelled_callbacks(pending, [], partial(panel.plugin.telegram_mind.is_switch_press, owner="42"))
    cursor.save(cursor.offset, [])

    restored = panel.plugin.PollCursor(cursor.path, cursor.base, cursor.bot)
    assert restored.offset == cursor.offset == 0
    assert restored.is_replay(offer)
    assert not restored.is_replay(navigation) and not restored.is_replay(ordinary_message)
    assert not restored.is_replay(panel.press("cmd_act:bg_start"))  # a fresh request has a different identity


def test_transport_ack_completes_while_panel_writes_are_ordered(panel, monkeypatch):
    mind = panel.plugin.telegram_mind

    async def exercise():
        paint_waiting, release, acknowledged = (asyncio.Event() for _ in range(3))
        painted, acks = [], []
        session = mind.PanelSession()

        async def prior_paint():
            paint_waiting.set()
            await release.wait()
            painted.append("prior")

        async def new_paint():
            painted.append("new")

        async def acknowledge(callback_id, *, text):
            acks.append((callback_id, text))
            acknowledged.set()

        monkeypatch.setattr(panel.client, "answer_callback_query", acknowledge)
        api = quiz.Api(panel.tmp_path)
        try:
            session.submit(api, panel.client, paint=prior_paint)
            await asyncio.wait_for(paint_waiting.wait(), timeout=5)
            session.submit(api, panel.client, callback_id="fixture", toast="Reading…", paint=new_paint)
            await asyncio.wait_for(acknowledged.wait(), timeout=5)
            assert acks == [("fixture", "Reading…")] and not painted
            release.set()
            await asyncio.gather(*session._jobs)
            assert painted == ["prior", "new"] and not panel.calls
        finally:
            await session.close()

    asyncio.run(exercise())


@pytest.mark.parametrize("failed_read", ["preview", "places"])
def test_unreadable_preview_offers_choice_and_never_turns_on_first_tap(panel, failed_read):
    if failed_read == "preview":
        panel.unavailable.add("off")
    else:
        panel.unreadable()
    panel.enabled = True
    panel.tap("cmd_act:bg_stop")
    text, buttons = screen(panel)
    assert not panel.calls and "could not be read" in text and len(panel.client.toasts) == 1
    assert "Dashboard › Consciousness in the Ouroboros app" in text
    assert panel.reads == ["off"]  # no longer read or poll job in the serial callback
    assert [button["text"] for button in buttons] == ["Turn off", "Keep on"]
    panel.tap(buttons[0]["callback_data"])
    assert [row["text"] for row in panel.calls] == ["/bg stop"]
    assert screen(panel)[1][0]["callback_data"] == "cmd_act:bg_start"


def test_status_unread_and_acceptance_without_apply_do_not_claim_a_change(panel):
    panel.unavailable.add("status")
    panel.tap("nav:mind")
    text, buttons = screen(panel)
    assert "current position could not be read" in text and [b["callback_data"] for b in buttons] == ["nav:menu"]
    panel.apply = False
    panel.unavailable.clear()
    panel.tap("cmd_act:bg_start")
    text, buttons = screen(panel)
    assert len(panel.calls) == 1 and "new position is not confirmed yet" in text
    assert buttons[0]["callback_data"] == "cmd_act:bg_start"
    panel.unavailable.add("readback")
    panel.apply = True
    panel.tap("cmd_act:bg_start")
    text, buttons = screen(panel)
    assert len(panel.calls) == 2 and "new position is not confirmed yet" in text
    assert panel.reads == ["status", "on", "readback", "on", "readback"]
    assert [b["callback_data"] for b in buttons] == ["nav:menu"]


def test_confirmed_callback_is_not_replayed_when_the_bot_changes_before_its_edit(panel, monkeypatch):
    edit = panel.client.edit_message_text_with_inline_keyboard

    async def stale_client(*args, **kwargs):
        raise panel.plugin.TelegramBindingChanged(0)

    panel.add_place()
    panel.tap("cmd_act:bg_start")
    turn = screen(panel)[1][0]["callback_data"]
    monkeypatch.setattr(panel.client, "edit_message_text_with_inline_keyboard", stale_client)
    panel.tap(turn)
    assert len(panel.calls) == 1 and panel.cursor.offset == 62
    monkeypatch.setattr(panel.client, "edit_message_text_with_inline_keyboard", edit)
    panel.tap(turn, replay=True)
    assert len(panel.calls) == 1 and len(panel.client.edits) == 1


@pytest.mark.parametrize("choice", ["keep", "turn"])
def test_a_new_panel_takes_the_proposal_and_settles_it_once(panel, monkeypatch, choice):
    panel.add_place()
    monkeypatch.setattr(type(panel.client), "edit_result", False)
    send = panel.client.send_message_with_inline_keyboard

    async def fresh_panel(*args, **kwargs):
        await send(*args, **kwargs)
        return 554 + len(panel.client.panels)

    monkeypatch.setattr(panel.client, "send_message_with_inline_keyboard", fresh_panel)
    panel.tap("cmd_act:bg_start")
    assert len(panel.client.edits) == len(panel.client.panels) == 1
    turn, keep = [button["callback_data"] for button in panel.client.panels[-1][2][0]]
    panel.tap(keep if choice == "keep" else turn, message_id=555)
    assert len(panel.client.edits) == len(panel.client.panels) == 2
    assert panel.client.edits[-1][1] == 555
    assert [row["text"] for row in panel.calls] == ([] if choice == "keep" else ["/bg start"])
    panel.tap(turn, message_id=555)  # A second tap on the old visible preview is a new update, not a replay.
    assert len(panel.calls) == (choice == "turn") and len(panel.client.panels) == 2
    assert "no longer current" in panel.client.toasts[-1][1]


def test_panel_wait_does_not_hold_an_already_received_panic(panel, monkeypatch):
    # Exercise the ordinary poll with an inert local Panic observer. No real ingress, bot or stop.
    panel.add_place()
    edit = panel.client.edit_message_text_with_inline_keyboard
    latch = []

    async def exercise():
        waiting, ready = asyncio.Event(), asyncio.Event()

        async def post(_api, path, body):
            assert path == "/chat/inject"
            latch.append(body["text"])
            return 202, {"ok": True, "status": "accepted"}

        async def slow_edit(*args, **kwargs):
            waiting.set()
            await ready.wait()
            await edit(*args, **kwargs)
            return False  # one ordinary fallback to a fresh panel

        monkeypatch.setattr(panel.client, "edit_message_text_with_inline_keyboard", slow_edit)
        monkeypatch.setattr(panel.plugin, "_host_post", post)
        monkeypatch.setattr(panel.plugin, "_POLL_GENERATION_STARTED", 100)
        panic = {"update_id": 61, "message": {"message_id": 78, "date": 100, "text": "/panic",
                 "chat": {"id": 42, "type": "private"}, "from": {"id": 42}}}
        try:
            assert await panel.batch(panel.press("cmd_act:bg_start")) == (False, "en")
            await asyncio.wait_for(waiting.wait(), timeout=5)  # The first batch's panel edit has begun.
            assert await asyncio.wait_for(panel.batch(panic), timeout=5) == (False, "en")
            assert latch == ["/panic"] and panel.cursor.offset == 62 and not panel.client.panels
            ready.set()
            await panel.delivered()
            assert len(panel.client.edits) == len(panel.client.panels) == 1
        finally:
            await panel.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(("sender", "date", "expected"), [(42, 100, ["/panic"]), (42, 99, []), (900, 100, ["/bg start"])])
def test_owner_stop_supersedes_an_earlier_mind_press_without_replaying_an_old_panic(panel, monkeypatch,
                                                                                  sender, date, expected):
    """A retained owner Panic still retires older controls in the unconfirmed batch. All commands end at the recorder."""
    monkeypatch.setattr(panel.plugin, "_POLL_GENERATION_STARTED", 100)
    reads = []

    async def read(_api, _path, *, params=None):
        if params:
            reads.append(params["switch"])
            return {"to": "on", "lines": ["fixture"], "places": []}
        return {"enabled": True}

    monkeypatch.setattr(panel.plugin.telegram_mind, "_load_runtime_state", read)
    press = panel.press("cmd_act:bg_start")
    stop = {"update_id": 61, "message": {"message_id": 78, "date": date, "text": "/panic",
            "chat": {"id": sender, "type": "private"}, "from": {"id": sender}}}

    async def exercise():
        try:
            assert await panel.batch(press, stop) == (False, "en")
            await panel.delivered()
            assert reads == (["on"] if sender != 42 else [])
            assert [row["text"] for row in panel.calls] == expected
            assert panel.cursor.offset == 62
            if sender == 42:
                assert not panel.client.edits
                assert await panel.batch(press, stop) == (False, "en")
                assert not reads and [row["text"] for row in panel.calls] == expected
        finally:
            await panel.close()

    asyncio.run(exercise())


def test_later_switch_requests_keep_their_order_while_a_panel_is_waiting(panel, monkeypatch):
    edit = panel.client.edit_message_text_with_inline_keyboard

    async def exercise():
        waiting, ready = asyncio.Event(), asyncio.Event()

        async def slow_edit(*args, **kwargs):
            waiting.set()
            await ready.wait()
            return await edit(*args, **kwargs)

        monkeypatch.setattr(panel.client, "edit_message_text_with_inline_keyboard", slow_edit)
        try:
            assert await panel.batch(panel.press("cmd_act:bg_start")) == (False, "en")
            await asyncio.wait_for(waiting.wait(), timeout=5)
            assert await asyncio.wait_for(panel.batch(panel.press("cmd_act:bg_stop")), timeout=5) == (False, "en")
            assert [row["text"] for row in panel.calls] == ["/bg start", "/bg stop"]
            assert panel.cursor.offset == 62 and not panel.client.edits
            ready.set()
            await panel.delivered()
            assert len(panel.client.edits) == 2 and screen(panel)[1][0]["callback_data"] == "cmd_act:bg_start"
        finally:
            await panel.close()

    asyncio.run(exercise())


@pytest.mark.parametrize(("mode", "sender"), [("strict", 42), ("safe_commands", 42), ("full_access", 11)])
def test_stale_turn_buttons_keep_the_existing_owner_and_mode_gates(panel, mode, sender):
    panel.mode = mode
    panel.tap("cmd_act:bg_confirm_on", sender=sender)
    assert not panel.calls and not panel.reads and not panel.client.edits


@pytest.mark.parametrize("why", ["panic", "held"])
def test_read_only_projection_of_desktop_panic_facts_offers_no_telegram_handover(panel, why):
    preview = consciousness_view.switch_preview("on", [], after_panic={"why": why, "choice": True, "held": 2})
    text, keyboard = panel.plugin.telegram_mind._offer("on", preview, "en", "fixture")
    assert "stay stopped" in text and "hands over no choice" in text
    assert "Confirmed in the desktop app" not in text
    assert [button["callback_data"] for row in keyboard for button in row] == (
        ["nav:mind"] if why == "held" else ["cmd_act:bg_confirm_on:fixture", "cmd_act:bg_keep:fixture"])


def test_fixed_switch_words_translate_host_facts_relay_exact_and_never_queue_as_keys(panel, monkeypatch):
    """Opt-in native localization uses host templates and never translates names or state diagnostics."""
    from ouroboros import i18n_memory as memory, ui_translation

    root = panel.tmp_path
    panel.plugin.telegram_i18n.configure(root)
    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    monkeypatch.setattr(panel.plugin.telegram_i18n, "_wake_generator", lambda *_: None)
    sources = {key: item["text"] for key, item in ui_translation.catalog_entries().items()}
    assert "code:consciousness.preview.on" in sources and "code:consciousness.preview.answer" in sources
    try:
        memory.update_memory(root, "ru", lambda doc: (memory.apply_generated(doc, {
            "code:tg.menu.mind_gloss": {"text": "Когда действует Ouroboros"},
            "code:consciousness.preview.on": {"text": "Ouroboros будет просыпаться между твоими сообщениями."},
            "code:consciousness.preview.answer": {"forms": {
                "one": "Может ответить в {n} месте: {names}.",
                "other": "Может ответить в {n} местах: {names}.",
            }},
            "code:consciousness.preview.keep": {"text": "Твои чаты, задачи и расписания продолжат работать."},
            "code:tg.menu.mind_people_week": {"text": "Кто писал за последние 7 дней:"},
            "code:tg.menu.mind_people_count": {"text": "{place}: писали {n}"},
            "Also on its own": {"text": "Также по собственной инициативе"},
        }, model="test", sources=sources), doc)[1], create=True, profile={"label": "Русский"},
                             plural_select={"map": {"1": "one"}}, plural_categories=["one", "other"])
        panel.lang = "ru"

        panel.enabled = True
        panel.tap("nav:mind")
        text, _ = screen(panel)
        assert "Когда действует Ouroboros" in text and "Также по собственной инициативе" in text
        assert "When Ouroboros acts" not in text and "Also on its own" not in text
        assert "Sleeping until" in text  # the host's state line relays exact, parameters included

        panel.enabled = False
        panel.add_place()
        panel.tap("nav:mind")
        panel.tap("cmd_act:bg_start")
        text, _ = screen(panel)
        assert "Ouroboros будет просыпаться между твоими сообщениями." in text
        assert "Может ответить в 1 месте: Lab <notes>." in text
        assert "Кто писал за последние 7 дней:" in text and "Lab <notes>: писали 1" in text

        # The web's ordinary request has the same shape and English even on this install.
        ordinary = httpx.Response(200, content=asyncio.run(panel.read_preview({"switch": "on"})).body).json()
        assert set(ordinary) == {"to", "lines", "places"}
        assert "It may answer in 1 place: Lab <notes>." in ordinary["lines"]

        panel.enabled = True
        panel.tap("cmd_act:bg_stop")
        assert "Твои чаты, задачи и расписания продолжат работать." in screen(panel)[0]
        assert not panel.calls

        pending = dict(memory.take_pending(root, "ru", 200))
        for relayed in ("Ouroboros will also wake between your messages.",
                        "It may answer in 1 place: Lab <notes>.", "Lab <notes>",
                        "Может ответить в 1 месте: Lab <notes>.",
                        "Sleeping until ?", "code:tg.menu.mind_gloss"):
            assert relayed not in pending, relayed
        assert "Only when you write to it" in pending  # an unseeded fixed host word queues once
    finally:
        panel.plugin.telegram_i18n.configure(None)


def _ru_memory(panel, monkeypatch, entries, *, plural_select=None, plural_categories=None):
    """Use real translation memory in the callback fixture's disposable install."""
    from ouroboros import i18n_memory as memory, ui_translation

    root = panel.tmp_path
    monkeypatch.setattr(panel.plugin.telegram_i18n, "_DRIVE_ROOT", root)
    monkeypatch.setattr(memory, "current_language", lambda: "ru")
    monkeypatch.setattr(panel.plugin.telegram_i18n, "_wake_generator", lambda *_: None)
    sources = {key: item["text"] for key, item in ui_translation.catalog_entries().items()}
    memory.update_memory(root, "ru", lambda doc: (memory.apply_generated(doc, entries, model="test", sources=sources), doc)[1],
                         create=True, profile={"label": "Русский"}, plural_select=plural_select or {"map": {"1": "one"}},
                         plural_categories=plural_categories or ["one", "other"])
    panel.lang = "ru"
    return root


def test_fixed_state_lines_translate_and_composed_ones_relay(panel, monkeypatch):
    from ouroboros import i18n_memory as memory

    source = consciousness_view.NOTHING_WAKES
    translated = "Между твоими сообщениями его ничто не будит."
    root = _ru_memory(panel, monkeypatch, {source: {"text": translated}})
    panel.tap("nav:mind")
    text, _ = screen(panel)
    assert translated in text and source not in text
    panel.add_place()
    panel.tap("nav:mind")
    assert "1 place is heard, not answered." in screen(panel)[0]

    mind = panel.plugin.telegram_mind
    fixed = consciousness_view.STARTING
    unknown = "Wake-up task-7 is running."
    for line in (fixed, unknown):
        assert line in mind.menu(panel.mode, "ru", {"enabled": True, "detail": line})[0]

    text, keyboard = mind.menu(panel.mode, "en", {"enabled": None, "saved_enabled": True,
                                                   "position": consciousness_view.SAVED_ON, "detail": fixed},
                               requested=True)
    assert consciousness_view.SAVED_ON in text and fixed in text
    assert "confirmed" in text.lower()
    assert all(button["callback_data"] != "cmd_act:bg_stop" for row in keyboard for button in row)
    pending = dict(memory.take_pending(root, "ru", 200))
    assert fixed in pending
    for line in (source, unknown, "1 place is heard, not answered.", "Lab <notes>"):
        assert line not in pending, line


def test_people_counts_take_the_local_plural_form_for_1_2_and_5(panel, monkeypatch):
    forms = {"one": "{place}: {n} человек писал", "few": "{place}: {n} человека писали",
             "many": "{place}: {n} человек писали", "other": "{place}: {n} человека писали"}
    _ru_memory(panel, monkeypatch, {"code:tg.menu.mind_people_count": {"forms": forms}},
               plural_select={"map": {"1": "one", "2": "few", "5": "many"}},
               plural_categories=["one", "few", "many", "other"])
    mind = panel.plugin.telegram_mind
    places = [{"label": "Lab", "people": 1}, {"label": "Club", "people": 2}, {"label": "Desk", "people": 5}]
    assert mind._recent_people_rows(places, mind._LOCALIZED_TEXTS["ru"])[1:] == [
        "Lab: 1 человек писал", "Club: 2 человека писали", "Desk: 5 человек писали"]
    assert mind._recent_people_rows(places, mind._LOCALIZED_TEXTS["en"])[1:] == ["Lab: 1", "Club: 2", "Desk: 5"]


@pytest.mark.parametrize(("to", "consequence"), [("on", "sees what is unread"), ("off", "keep working")])
def test_long_preview_edits_one_text_message_and_keep_replaces_its_buttons(panel, monkeypatch, to, consequence):
    name = "Lab <notes> " + "🧪" * 2600
    panel.add_place(name)
    panel.enabled = to == "off"

    async def unexpected_call(method, **request):
        pytest.fail(f"Unexpected Telegram method: {method}")

    edit = panel.client.edit_message_text_with_inline_keyboard

    async def edit_literal(*args, parse_mode="HTML"):
        assert parse_mode == ""
        return await edit(*args, parse_mode=parse_mode)

    monkeypatch.setattr(panel.client, "call", unexpected_call)
    monkeypatch.setattr(panel.client, "edit_message_text_with_inline_keyboard", edit_literal)
    panel.tap("cmd_act:bg_start" if to == "on" else "cmd_act:bg_stop")
    assert len(panel.client.edits) == 1
    text, buttons = screen(panel)
    assert len(text.encode("utf-16-le")) // 2 <= 4096 < len(name.encode("utf-16-le")) // 2
    short_name = "Lab <notes> " + "🧪" * 57 + "…"
    assert text.startswith(f"Turn {to} consciousness?\n")
    preview = asyncio.run(panel.read_preview({"switch": to, "localized": "1"}))
    for line in httpx.Response(200, content=preview.body).json()["lines"]:
        assert line.replace(name, short_name) in text
    assert text.count(short_name) == 2 and text.index(short_name) < text.index(consequence) < text.rindex(short_name)
    assert text.endswith(f"{short_name}: 1")
    turn, keep = [button["callback_data"] for button in buttons]
    assert turn.startswith(f"cmd_act:bg_confirm_{to}:") and keep == f"cmd_act:bg_keep:{turn.rsplit(':', 1)[1]}"
    panel.tap(buttons[1]["callback_data"])
    assert len(panel.client.edits) == 2  # screen() checks that both edits address the same message
    assert all(not button["callback_data"].startswith("cmd_act:bg_confirm") for button in screen(panel)[1])
    assert not panel.calls and not panel.client.panels and not panel.client.sent


def test_long_localized_place_name_keeps_the_host_template_and_consequences(panel, monkeypatch):
    _ru_memory(panel, monkeypatch, {
        "code:consciousness.preview.answer": {"forms": {
            "one": "Место «{names}» (всего {n}): может ответить.",
            "other": "Места «{names}» (всего {n}): может ответить.",
        }},
    })
    panel.add_place("Lab " + "🧪" * 2600)
    panel.tap("cmd_act:bg_start")
    text, buttons = screen(panel)
    short_name = "Lab " + "🧪" * 61 + "…"
    assert f"Место «{short_name}» (всего 1): может ответить." in text
    assert "sees what is unread" in text
    turn, keep = [button["callback_data"] for button in buttons]
    assert turn.startswith("cmd_act:bg_confirm_on:") and keep == f"cmd_act:bg_keep:{turn.rsplit(':', 1)[1]}"
    assert not panel.calls


def test_overlong_opaque_host_warning_points_to_dashboard_without_confirmation(panel, monkeypatch):
    async def read(_api, _path, *, params):
        assert params["switch"] == "on"
        return {"to": "on", "lines": ["Unfamiliar host warning: " + "🧪" * 2500], "places": None}

    monkeypatch.setattr(panel.plugin.telegram_mind, "_load_runtime_state", read)
    panel.tap("cmd_act:bg_start")
    text, buttons = screen(panel)
    assert "Dashboard › Consciousness" in text
    assert [button["callback_data"] for button in buttons] == ["nav:menu"]
    assert not panel.calls and not panel.client.panels and not panel.client.sent


def test_mind_heading_has_its_own_translation_key(panel, monkeypatch):
    from ouroboros import ui_translation

    sources = {key: item["text"] for key, item in ui_translation.catalog_entries().items()}
    assert sources["code:tg.menu.mind_title"] == (
        "🧠 **Background Consciousness**\n\nCurrent state: {state_str}\n\n"
        "Background thinking processes information between your chat queries."
    )
    assert sources["code:tg.menu.mind_panel_title"] == "🧠 Consciousness"
    _ru_memory(panel, monkeypatch, {
        "code:tg.menu.mind_title": {"text": "🧠 **Фоновое сознание**\n\nСостояние: {state_str}\n\nСтарое меню."},
        "code:tg.menu.mind_panel_title": {"text": "🧠 Сознание"},
    })
    t = panel.plugin.telegram_mind._LOCALIZED_TEXTS["ru"]
    assert "Состояние: off" in t.format("mind_title", state_str="off")
    panel.tap("nav:mind")
    assert screen(panel)[0].splitlines()[0] == "🧠 Сознание"
    assert not panel.client.panels and not panel.client.sent


def test_mind_imports_and_relays_host_words_on_core_without_optional_renderers(panel, monkeypatch):
    from ouroboros import i18n_memory as memory

    position, detail = consciousness_view.ON_WITHOUT_PLACES, consciousness_view.NOTHING_WAKES
    translated_position = "Также по собственной инициативе"
    root = _ru_memory(panel, monkeypatch, {position: {"text": translated_position}, detail: {"text": "Не подставляется."}})
    current = panel.plugin.telegram_mind
    unknown_position = consciousness_view.UNKNOWN_OFF_WORDS
    for symbol in ("FIXED_DETAILS", "after_panic_lines", "_localized_switch_word", "LINKED_OFF_WORDS", "UNKNOWN_OFF_WORDS"):
        monkeypatch.delattr(consciousness_view, symbol)
    spec = spec_from_file_location(f"{current.__package__}._legacy_mind", current.__file__)
    assert spec is not None and spec.loader is not None
    legacy = module_from_spec(spec)
    spec.loader.exec_module(legacy)

    text, buttons = legacy.menu(panel.mode, "ru", {"enabled": True, "position": position, "detail": detail})
    assert translated_position in text and detail in text
    assert "Не подставляется." not in text and detail not in dict(memory.take_pending(root, "ru", 200))
    assert [b["callback_data"] for row in buttons for b in row] == ["cmd_act:bg_stop", "nav:menu"]
    assert unknown_position in legacy.menu(panel.mode, "ru", {"enabled": False, "position": unknown_position})[0]
    assert unknown_position not in dict(memory.take_pending(root, "ru", 200))

    old_line = "1 place will be heard, not answered: Lab <notes>."
    text, buttons = legacy._offer("off", {"to": "off", "lines": [old_line],
                                          "places": [{"label": "Lab <notes>"}]}, "ru", "fixture")
    assert text.splitlines()[1:] == [old_line]
    assert [b["callback_data"] for row in buttons for b in row] == ["cmd_act:bg_confirm_off:fixture", "cmd_act:bg_keep:fixture"]


@pytest.mark.parametrize("fresh", [False, True], ids=["edit", "fresh-panel"])
def test_an_early_tap_can_be_retried_on_the_confirmed_panel(panel, monkeypatch, fresh):
    panel.add_place()
    monkeypatch.setattr(type(panel.client), "edit_result", not fresh)
    method = "send_message_with_inline_keyboard" if fresh else "edit_message_text_with_inline_keyboard"
    deliver = getattr(panel.client, method)
    shown, receipt = asyncio.Event(), asyncio.Event()
    controls = []

    async def slow_reply(*args, **kwargs):
        message = await deliver(*args, **kwargs)
        controls[:] = [button["callback_data"] for button in args[-1][0]]
        shown.set()
        await receipt.wait()
        return message

    async def exercise():
        try:
            monkeypatch.setattr(panel.client, method, slow_reply)
            await panel.batch(panel.press("cmd_act:bg_start"))
            await asyncio.wait_for(shown.wait(), timeout=3)
            confirm = controls[0]
            visible_id = 555 if fresh else 77
            await panel.batch(panel.press(confirm, message_id=visible_id))
            assert not panel.calls
            receipt.set()
            await panel.delivered()
            assert not panel.calls and any("still opening" in note for _, note in panel.client.toasts)
            await panel.batch(panel.press(confirm, message_id=visible_id))
            await panel.delivered()
            assert [call["text"] for call in panel.calls] == ["/bg start"]
        finally:
            receipt.set()
            await panel.close()

    asyncio.run(exercise())

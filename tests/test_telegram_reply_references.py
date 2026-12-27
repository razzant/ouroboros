"""Telegram references are transport facts; the host owns their meaning and routing."""
from __future__ import annotations

import asyncio
import json
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from tests.test_telegram_format_parity import _load_skill
from tests.test_telegram_routing_notices import phone  # noqa: F401 -- the owner's chat behind the real bus

# The shared native-skill loader replaces its package entries in sys.modules.


class Api:
    def __init__(self, state_dir):
        self.state_dir = Path(state_dir)
        self.logs = []

    def get_state_dir(self):
        return str(self.state_dir)

    def get_runtime_info(self):
        return {"data_dir": str(self.state_dir / "data")}

    def get_settings(self, _keys):
        return {"TELEGRAM_BOT_TOKEN": "test-token"}

    def log(self, level, message):
        self.logs.append((level, message))


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    plugin, telegram_api = _load_skill()
    api = Api(tmp_path)
    (tmp_path / "settings.json").write_text(json.dumps({"TELEGRAM_CHAT_ID": "42"}), encoding="utf-8")
    calls, replies = [], []

    class Wire:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def post(self, url, *, data, files):
            calls.append((url.rsplit("/", 1)[-1], dict(data or {})))
            if replies:
                value = replies.pop(0)
                if isinstance(value, Exception):
                    raise value
                return httpx.Response(value[0], json=value[1])
            mid = (data or {}).get("message_id") or (100 + len(calls))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": int(mid)}})

    monkeypatch.setattr(telegram_api.httpx, "AsyncClient", Wire)
    return SimpleNamespace(plugin=plugin, transport=telegram_api, api=api, calls=calls, replies=replies)


def _state(plugin):
    import sys
    return sys.modules[plugin.__package__ + ".lib.telegram_state"]


def test_every_chunk_id_is_retained_across_reload_and_nonlast_resolves(bridge):
    b = bridge
    state = _state(b.plugin)
    record = {"row_address": "row:1@2026-10-16T12:00:00Z#123456789abc", "task_id": "work-1", "kind": "message"}
    client = b.transport.TelegramClient("test-token", on_message=lambda chat, mid: state._remember_message(b.api, "", chat, mid, record))
    last = asyncio.run(client.send_message(42, "word " * 2000, parse_mode=""))
    assert len(b.calls) >= 3 and last == 100 + len(b.calls)
    plugin, _transport = _load_skill()  # no in-memory map survives a plugin restart
    restored = _state(plugin)
    for mid in range(101, last + 1):
        assert restored._reply_reference(Api(b.api.state_dir), "", 42, mid) == record["row_address"]
    assert restored._reply_reference(b.api, "", 43, 101) == ""
    assert restored._reply_reference(b.api, "", 42, 9999) == ""


def test_confirmed_chunk_survives_later_unknown_send(bridge):
    b = bridge
    seen = []
    b.replies.extend([(200, {"ok": True, "result": {"message_id": 51}}), httpx.ReadTimeout("offline")])
    client = b.transport.TelegramClient("test-token", on_message=lambda chat, mid: seen.append((chat, mid)))
    with pytest.raises(b.transport.TelegramTransportError):
        asyncio.run(client.send_message(42, "x" * 5000, parse_mode=""))
    assert seen == [(42, 51)] and len(b.calls) == 2


def test_fallback_media_keyboard_and_edit_share_confirmed_message_observer(bridge):
    b = bridge
    seen = []
    client = b.transport.TelegramClient("test-token", on_message=lambda chat, mid: seen.append((chat, mid)), reply_to_message_id=17)
    b.replies.extend([(400, {"ok": False}), (200, {"ok": True, "result": {"message_id": 61}})])

    async def run():
        await client.send_message(42, "**Hello**")
        await client.send_photo(42, "eA==")
        await client.send_document(42, b"file")
        await client.send_audio(42, b"file", "a.mp3")
        await client.send_message_with_inline_keyboard(42, "Choose", [[{"text": "A", "callback_data": "a"}]])
        await client.call("sendVideo", data={"chat_id": "42"})
        assert await client.edit_message_text(42, 61, "Updated")
        b.replies.append((400, {"ok": False, "description": "Bad Request: message is not modified"}))
        assert await client.edit_message_text(42, 61, "Updated")

    asyncio.run(run())
    assert [mid for _, mid in seen] == [61, 103, 104, 105, 106, 107, 61, 61]
    for method, data in b.calls:
        assert (data.get("reply_to_message_id") == 17) is method.startswith("send")
    assert b.calls[1][1]["text"] == "Hello"


def test_message_reference_retention_is_bounded_and_work_cards_use_task_address(bridge, monkeypatch):
    state, api = _state(bridge.plugin), bridge.api
    monkeypatch.setattr(state, "_MAX_MESSAGE_REFS", 3)
    for mid in range(1, 6):
        state._remember_message(api, "", 42, mid, {"row_address": f"row-{mid}", "kind": "work_card", "task_id": f"task-{mid}"})
    state._remember_message(api, "", 42, 3, {"row_address": "updated-row", "kind": "message"})
    assert list(state._message_refs(api, "")) == ["42:4", "42:5", "42:3"]
    assert state._reply_reference(api, "", 42, 1) == ""
    assert state._reply_reference(api, "", 42, 4) == "task:task-4"
    assert state._reply_reference(api, "", 42, 3) == "updated-row"


def _owner(mid=50, text="Explain this", *, reply=0, chat=42):
    return {"message_id": mid, "chat": {"id": chat, "type": "private"}, "from": {"id": chat},
            "text": text, **({"reply_to_message": {"message_id": reply}} if reply else {})}


def _host_posts(b, monkeypatch):
    posts = []

    async def post(_api, path, payload):
        posts.append((path, payload))
        return 202, {"ok": True, "status": "queued"}

    monkeypatch.setattr(b.plugin, "_host_post", post)
    return posts


def _receive(b, message, *, update_id=70):
    asyncio.run(b.plugin._handle_owner_message(b.api, b.plugin._telegram_client(b.api),
                {"message": message}, update_id, "full_access", "en"))


@pytest.mark.parametrize("kind,address,expected", [
    ("message", "row:1@time#123456789abc", "row:1@time#123456789abc"),
    ("work_card", "row:1@time#123456789abc", "task:work-1"),
    ("message", "", "task:work-1"),
])
def test_reply_to_mirrored_work_goes_through_normal_ingress_as_reference(bridge, monkeypatch, kind, address, expected):
    from supervisor import message_bus

    b = bridge
    event = {"text": "Explanation " * 1000, "task_id": "work-1", "chat_id": 1,
             "kind": kind, "row_address": address}
    asyncio.run(b.plugin._make_outbound(b.api)(event))
    assert len(b.calls) > 1
    monkeypatch.setattr(message_bus, "accepted_chat_message",
                        lambda *_args: pytest.fail("an immutable mirror needs no bridge-side read of prior acceptance"))
    posts = _host_posts(b, monkeypatch)
    _receive(b, _owner(reply=101))  # the FIRST chunk, not the last one
    path, payload = posts[0]
    assert path == "/chat/inject" and payload["reply_to"] == expected
    assert payload["text"] == "Explain this" and payload["chat_id"] == 42
    assert "task_id" not in payload and "task_metadata" not in payload
    assert payload["client_message_id"] == "tg:42:50"
    _receive(b, _owner(reply=101), update_id=71)
    assert posts[1][1]["client_message_id"] == payload["client_message_id"]
    assert b.api.logs == []


def test_a_reply_to_a_bot_message_no_map_knows_is_an_ordinary_unquoted_turn_here(bridge, monkeypatch):
    """An evicted answer, /help or any bot text the maps never held: the Reply is this chat's ordinary turn,
    without a quote, a guessed room or a refusal (a command sent that way keeps its dispatch, as typed)."""
    b = bridge
    _state(b.plugin)._remember_message(b.api, "", 43, 101, {"row_address": "other-chat"})  # another chat's number
    posts = _host_posts(b, monkeypatch)
    _receive(b, _owner(reply=101))
    _receive(b, _owner(51, reply=999))
    _receive(b, _owner(52, "/status", reply=999))
    assert [(path, payload["text"], payload["chat_id"], "reply_to" in payload) for path, payload in posts] == [
        ("/chat/inject", "Explain this", 42, False), ("/chat/inject", "Explain this", 42, False),
        ("/chat/inject", "/status", 42, False)]
    assert [payload["client_message_id"] for _path, payload in posts] == ["tg:42:50", "tg:42:51", "tg:42:52"]
    assert all("owner_message_id" not in payload["transport"] for _path, payload in posts), "no exact turn"
    assert b.calls == [] and b.api.logs == [], "nothing is refused and no note is due: no old record holds them"


def _accept_owner(b, mid, *, text="Same owner words", chat=42):
    """Use the real canonical ingress writer; owner lookup must never use text."""
    from supervisor.message_bus import accept_local_message
    from ouroboros.chat_chain import format_address, row_address

    state = _state(b.plugin)
    state._owner_message_seen(b.api, "", chat, mid)
    fields = state._owner_ingress_fields(b.api, "", chat, _owner(mid, text, chat=chat), mid)
    receiver = SimpleNamespace(enqueue_local_message=lambda *args, **kwargs: None)
    row, _ = accept_local_message(receiver, b.api.state_dir / "data", text,
                                 chat_id=chat, user_id=chat, source="skill:telegram", **fields)
    return {"address": format_address(row_address(row)), "chat_id": chat, "role": "user",
            "author_label": "You", "kind": "message", "snippet": text, "ts": row["ts"], "task_id": ""}


@pytest.mark.parametrize("target", ["earlier", "other_chat", "unresolved"])
def test_native_reply_only_for_nonlatest_owner_from_same_telegram_chat(bridge, target):
    b = bridge
    earlier = _accept_owner(b, 10)
    latest = _accept_owner(b, 11)  # deliberately identical text; identity decides
    other = _accept_owner(b, 12, chat=43)
    reference = {"earlier": earlier, "latest": latest, "other_chat": other,
                 "unmapped": {**earlier, "address": "row:1@unknown#000000000000"},
                 "system": {**earlier, "role": "system"},
                 "unresolved": {**earlier, "unresolved": True}}[target]
    # Reload before the first answer: pending ingress associations also survive restart.
    b.plugin, _ = _load_skill()
    asyncio.run(b.plugin._make_outbound(b.api)({"chat_id": 1, "text": "Answer " * 1000,
                "row_address": "answer-row", "reply_to": reference}))
    assert len(b.calls) > 1
    for _, data in b.calls:
        assert data.get("reply_to_message_id") == (10 if target == "earlier" else None)
    assert b.api.logs == []
    if target == "earlier":
        assert _state(b.plugin)._message_ref(b.api, "", 42, 10)["row_address"] == earlier["address"]


def test_local_owner_command_breaks_native_reply_adjacency(bridge, monkeypatch):
    b = bridge
    ref = _accept_owner(b, 10)
    _receive(b, _owner(11, "/help"))
    b.calls.clear()
    asyncio.run(b.plugin._make_outbound(b.api)({"text": "Earlier answer", "reply_to": ref}))
    assert b.calls[0][1]["reply_to_message_id"] == 10


def test_latest_owner_identity_survives_reference_eviction(bridge, monkeypatch):
    b = bridge
    state = _state(b.plugin)
    monkeypatch.setattr(state, "_MAX_MESSAGE_REFS", 2)
    ref = _accept_owner(b, 10)
    _accept_owner(b, 11)
    # A late binding refreshes an old record; it must not make it the latest input.
    record = {**state._message_ref(b.api, "", 42, 10), "row_address": ref["address"]}
    state._remember_message(b.api, "", 42, 10, record)
    state._remember_message(b.api, "", 42, 100, {"row_address": "bot-row"})
    assert state._message_ref(b.api, "", 42, 11) == {}
    assert state._native_reply_id(b.api, "", 42, {"reply_to": ref}) == 10


@pytest.mark.parametrize("surface,extra", [
    ("photo", {"image_base64": "eA=="}),
    ("document", {"file_base64": "eA==", "filename": "note.mp3", "mime": "audio/mpeg"}),
    ("links", {"title": "Read this", "actions": [{"label": "Source", "url": "https://example.com"}]}),
])
def test_every_mirrored_media_surface_retains_reference_and_native_reply(bridge, surface, extra):
    b = bridge
    ref = _accept_owner(b, 10)
    _accept_owner(b, 11)
    event = {"chat_id": 1, "row_address": "host-media-row", "task_id": "work", "reply_to": ref, **extra}
    asyncio.run(getattr(b.plugin, "_make_" + surface)(b.api)(event))
    assert len(b.calls) == 1 and b.calls[0][1]["reply_to_message_id"] == 10
    assert _state(b.plugin)._reply_reference(b.api, "", 42, 101) == "host-media-row"
    assert b.api.logs == []


_PENDING_ROW = "pending:chat:1@2026-01-01T00:00:00Z#" + "a" * 64


@pytest.mark.parametrize(("surface", "extra", "methods"), [
    ("photo", {"image_base64": "eA==", "caption": "a " * 700, "message_origin": {"label": "Example work"}},
     ["sendMessage", "sendPhoto"]),
    ("video", {"video_base64": "eA=="}, ["sendVideo"]),
    ("document", {"file_base64": "eA==", "filename": "notes.txt"}, ["sendDocument"]),
    ("links", {"title": "Source", "actions": [{"label": "Example", "url": "https://example.com"}]},
     ["sendMessage"]),
])
def test_confirmed_media_parts_use_the_same_pending_original(bridge, monkeypatch, surface, extra, methods):
    from ouroboros import dialogue_retry
    from ouroboros.chat_chain import parse_address, row_address

    b = bridge
    row = {"chat_id": 1, "ts": "2026-01-01T00:00:00Z", "direction": "out", "text": "Original"}
    reads = []

    def resolved(root, key):
        reads.append((root, key))
        return SimpleNamespace(row=row)

    monkeypatch.setattr(dialogue_retry, "resolve_pending", resolved, raising=False)
    event = {"chat_id": 1, "pending_row": _PENDING_ROW, "task_id": "work-1", **extra}
    asyncio.run(getattr(b.plugin, "_make_" + surface)(b.api)(event))
    assert [method for method, _ in b.calls] == methods and reads == []
    b.plugin, _ = _load_skill()
    posts = _host_posts(b, monkeypatch)
    for mid in range(101, 101 + len(methods)):
        _receive(b, _owner(mid + 20, reply=mid))
    assert [parse_address(p["reply_to"]) for _, p in posts] == [row_address(row)] * len(methods)
    assert reads == [(b.api.state_dir / "data", _PENDING_ROW)] * len(methods)
    assert [method for method, _ in b.calls] == methods  # one copy per confirmed part, no resend


def test_pending_reference_survives_retry_without_recording_an_unknown_part(bridge, monkeypatch):
    from importlib import import_module
    from unittest.mock import AsyncMock

    b = bridge
    module = import_module(b.plugin.__package__ + ".lib.telegram_outbox")
    outbox = module.Outbox(b.api)
    monkeypatch.setattr(outbox, "_save", AsyncMock(return_value=True))
    handle = b.plugin._make_outbound(b.api)
    event = {"text": "x" * 5000, "markdown": False, "chat_id": 1, "pending_row": _PENDING_ROW, "task_id": "work-1"}
    b.replies.extend([(200, {"ok": True, "result": {"message_id": 51}}), httpx.ReadTimeout("lost answer")])

    async def run():
        record = {"parts": []}
        for _ in range(2):
            token = b.transport.OUTBOUND_JOURNAL.set(module._Operation(outbox, "outbound", event, record))
            try:
                await handle(event)
            finally:
                b.transport.OUTBOUND_JOURNAL.reset(token)
        assert [part["state"] for part in record["parts"]] == ["confirmed", "unknown"]

    asyncio.run(run())
    refs = _state(b.plugin)._message_refs(b.api, "")
    assert set(refs) == {"42:51"} and refs["42:51"]["pending_row"] == _PENDING_ROW
    assert [method for method, _ in b.calls] == ["sendMessage", "sendMessage"]


@pytest.mark.parametrize(("published", "found"), [(1, None), (1, "unreadable"), (1, 2), (0, 0), (-1, -1)])
def test_pending_original_unavailable_does_not_route_to_work(bridge, monkeypatch, published, found):
    from ouroboros import dialogue_retry, store

    b = bridge

    def resolved(_root, _key):
        if found == "unreadable":
            raise store.StoreLost("synthetic unreadable source")
        return None if found is None else SimpleNamespace(row={"chat_id": found, "text": "Other room"})

    monkeypatch.setattr(dialogue_retry, "resolve_pending", resolved, raising=False)
    asyncio.run(b.plugin._make_outbound(b.api)({"text": "Published copy", "chat_id": published,
                                                "pending_row": _PENDING_ROW, "task_id": "work-1"}))
    posts = _host_posts(b, monkeypatch)
    _receive(b, _owner(reply=101))
    [(path, payload)] = posts
    assert path == "/chat/inject" and payload["chat_id"] == 42 and "reply_to" not in payload
    assert "owner_message_id" not in payload["transport"] and len(b.calls) == 1


def _quiet(b, **settings):
    b.plugin.merge_settings(b.api.state_dir, {"TELEGRAM_SILENT_MODE": "on", **settings})
    return b.plugin._make_outbound(b.api)


def _note(text, task_id="episode-1", **fields):
    """A progress note as the agent publishes its narration (``ouroboros/agent.py``)."""
    return {"text": text, "task_id": task_id, "is_progress": True, "role": "assistant",
            "system_type": "model_narration", **fields}


def test_silent_mode_replaces_progress_only_within_its_episode_and_reply_origin(bridge):
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")

    async def run():
        await handle(_note("First", row_address="row-first"))
        await handle(_note("Update", row_address="row-update"))
        await handle(_note("Continue", "episode-2", row_address="row-continue"))
        await handle(_note("Other origin", "episode-2", row_address="row-origin",
                           reply_to={"address": "other-owner"}))

    asyncio.run(run())
    assert [method for method, _ in b.calls] == ["sendMessage", "editMessageText", "sendMessage", "sendMessage"]
    assert _state(b.plugin)._reply_reference(b.api, "", 42, 101) == "row-update"
    assert _state(b.plugin)._reply_reference(b.api, "", 42, 103) == "row-continue"
    assert _state(b.plugin)._reply_reference(b.api, "", 42, 104) == "row-origin"


@pytest.mark.parametrize("journal", [False, True])
def test_silent_mode_starts_new_message_when_native_reply_anchor_changes(bridge, journal):
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    ref = _accept_owner(b, 10)
    event = _root_activity(12, reply_to=ref) if journal else _note("First note", "same-episode", reply_to=ref)
    asyncio.run(handle(event))
    _state(b.plugin)._owner_message_seen(b.api, "", 42, 11)
    second = _root_activity(4, reply_to=ref) if journal else {**event, "text": "More about the earlier request"}
    asyncio.run(handle(second))
    if journal:
        asyncio.run(handle(_root_activity(2, reply_to=ref)))  # now stale in the new anchor's episode
    assert [method for method, _ in b.calls] == ["sendMessage", "sendMessage"]
    assert "reply_to_message_id" not in b.calls[0][1] and b.calls[1][1]["reply_to_message_id"] == 10


_REPLIES = ["Starting: the page template first, then the three longest notes.",
            "Found it: long tables break at the page edge; wrapping rows, not shrinking the font.",
            "Done: the PDF export works and long tables wrap."]


@pytest.mark.parametrize("silent", ["on", "off"])
def test_every_authored_message_and_the_final_answer_stay_their_own_messages(bridge, silent):
    b = bridge
    b.plugin.merge_settings(b.api.state_dir, {"TELEGRAM_SILENT_MODE": silent})
    handle = b.plugin._make_outbound(b.api)

    async def run():
        await handle({"text": _REPLIES[0], "task_id": "t1", "system_type": "proactive_message"})
        await handle({"text": _REPLIES[1], "task_id": "t1", "system_type": "proactive_message"})
        await handle({"text": _REPLIES[2], "task_id": "t1"})

    asyncio.run(run())
    assert [method for method, _ in b.calls] == ["sendMessage"] * 3
    assert [data["text"] for _, data in b.calls] == _REPLIES
    # Silent mode means no sound; it never means fewer messages.
    assert [data.get("disable_notification") for _, data in b.calls] == [True if silent == "on" else None] * 3
    assert _state(b.plugin)._get_silent_msg(b.api, "", 42) == 0


def test_progress_replaces_progress_but_never_a_reply_or_the_final_answer(bridge):
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    events = [{"text": _REPLIES[0], "task_id": "t1", "system_type": "proactive_message"},
              _note("Reading the page template.", "t1"), _note("Building a trial PDF.", "t1"),
              {"text": _REPLIES[1], "task_id": "t1", "system_type": "proactive_message"},
              _note("Checking table wrapping.", "t1"), {"text": _REPLIES[2], "task_id": "t1"}]

    async def run():
        for event in events:
            await handle(event)

    asyncio.run(run())
    assert [method for method, _ in b.calls] == [
        "sendMessage", "sendMessage", "editMessageText", "sendMessage", "sendMessage", "sendMessage"]
    edit = b.calls[2][1]
    assert edit["message_id"] == "102" and edit["text"] == "Building a trial PDF."
    visible = {}
    for index, (method, data) in enumerate(b.calls, 101):
        visible[int(data["message_id"]) if method == "editMessageText" else index] = data["text"]
    assert list(visible.values()) == [_REPLIES[0], "Building a trial PDF.", _REPLIES[1],
                                      "Checking table wrapping.", _REPLIES[2]]
    assert all(data.get("disable_notification") is True for method, data in b.calls if method == "sendMessage")
    assert _state(b.plugin)._get_silent_msg(b.api, "", 42) == 0, "the final answer ends the progress run"


def test_a_split_progress_note_is_never_replaced(bridge):
    """Editing the last part of a long note would erase that part: only a one-message note is replaceable."""
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    long_note = "Reading every chapter. " * 400
    asyncio.run(handle(_note(long_note, "t1")))
    parts = len(b.calls)
    assert parts > 1
    asyncio.run(handle(_note("Next step.", "t1")))
    assert [method for method, _ in b.calls] == ["sendMessage"] * (parts + 1)
    assert b.calls[-1][1]["text"] == "Next step."
    asyncio.run(handle(_note(long_note, "t1")))  # nor does a split note replace a short one
    assert "editMessageText" not in [method for method, _ in b.calls]


def test_a_message_tracked_before_this_version_is_never_replaced(bridge):
    """An older bridge tracked authored replies; with no progress fact on it that reply stays."""
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    _state(b.plugin)._remember_message(b.api, "", 42, 77, {
        "row_address": "old-reply", "chat_id": 1, "task_id": "t1", "kind": "message",
        "reply_to": "", "native_reply_id": 0})
    b.plugin._set_silent_msg(b.api, "", 42, 77)
    asyncio.run(handle(_note("Checking the result.", "t1")))
    assert [method for method, _ in b.calls] == ["sendMessage"]
    asyncio.run(handle({"text": "Same task, same origin: still its own message.", "task_id": "t1"}))
    assert [method for method, _ in b.calls] == ["sendMessage", "sendMessage"]


def test_questions_files_and_host_rows_keep_their_sound_in_silent_mode(bridge):
    b = bridge
    b.plugin.merge_settings(b.api.state_dir, {"TELEGRAM_SILENT_MODE": "on"})
    asyncio.run(b.plugin._make_outbound(b.api)({
        "text": "The task stopped: the working folder can't be used.", "role": "system",
        "system_type": "terminal_incident", "task_id": "t1"}))
    asyncio.run(b.plugin._make_quiz(b.api)({
        "chat_id": 1, "quiz_id": "q", "task_id": "t1", "question": "Which name?",
        "options": [{"label": "A"}, {"label": "B"}]}))
    asyncio.run(b.plugin._make_document(b.api)({"chat_id": 1, "file_base64": "eA==", "filename": "notes.pdf"}))
    assert [method for method, _ in b.calls] == ["sendMessage", "sendMessage", "sendDocument"]
    assert all("disable_notification" not in data for _, data in b.calls)


def _host_note(text, task_id="episode-1", **fields):
    """A technical progress note in the host's voice, as the agent publishes it (``ouroboros/agent.py``)."""
    return {**_note(text, task_id, **fields), "role": "system", "system_type": "host_progress"}


def _root_activity(seq, *, run="run-a", task_id="episode-1", fence=20, text=None, **fields):
    return _host_note(text if text is not None else f"{run} step {seq}", task_id, markdown=False,
                      delegated_activity={"v": 1, "task_id": task_id, "run_id": run,
                                          "after_seq": seq - 1, "through_seq": fence,
                                          "source": {"kind": "run_events", "read_through": seq},
                                          "parts": [{"kind": "message", "text": f"Step {seq}", "seq": seq}]},
                      **fields)


@pytest.mark.parametrize("evict_reply", [False, True])
def test_silent_root_progress_keeps_confirmed_positions_across_runs_and_reload(bridge, monkeypatch, evict_reply):
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    asyncio.run(handle(_root_activity(12)))
    asyncio.run(handle(_root_activity(1, run="run-b")))
    asyncio.run(handle(_note("An ordinary progress note.")))
    assert [(method, data["text"]) for method, data in b.calls] == [
        ("sendMessage", "run-a step 12"), ("editMessageText", "run-b step 1"),
        ("editMessageText", "An ordinary progress note.")]
    plugin, _ = _load_skill()
    state = _state(plugin)
    handle = plugin._make_outbound(b.api)
    if evict_reply:  # the separate Reply index must not force a stale fallback send
        monkeypatch.setattr(state, "_MAX_MESSAGE_REFS", 1)
        state._remember_message(b.api, "", 42, 42, {"task_id": "another-work"})
        assert state._message_ref(b.api, "", 42, 101) == {}

    prior = list(b.calls)
    asyncio.run(handle(_root_activity(4)))
    asyncio.run(handle(_root_activity(8, text="Recovered notes. " * 400)))
    assert b.calls == prior
    asyncio.run(handle(_root_activity(13)))
    asyncio.run(handle(_root_activity(2, run="run-b")))
    assert [(method, data["text"]) for method, data in b.calls[3:]] == [
        ("sendMessage" if evict_reply else "editMessageText", "run-a step 13"),
        ("editMessageText", "run-b step 2")]
    asyncio.run(handle({"text": "Finished", "task_id": "episode-1"}))
    assert state._get_silent_msg(b.api, "", 42) == 0
    asyncio.run(handle(_root_activity(1, task_id="episode-2")))
    assert [method for method, _ in b.calls[-2:]] == ["sendMessage", "sendMessage"]


@pytest.mark.parametrize("refuse_edit", [False, True])
def test_silent_outbox_unknown_keeps_only_previously_confirmed_position(bridge, monkeypatch, refuse_edit):
    from importlib import import_module
    from unittest.mock import AsyncMock

    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    module = import_module(b.plugin.__package__ + ".lib.telegram_outbox")
    outbox = module.Outbox(b.api)
    monkeypatch.setattr(outbox, "_save", AsyncMock(return_value=True))
    state_path = b.api.state_dir / "silent_state.json"

    async def run():
        await handle(_root_activity(10))
        before = state_path.read_bytes()
        event = _root_activity(12)
        assert not await outbox._decide(handle, _root_activity(4))
        assert await outbox._decide(handle, event)
        assert len(b.calls) == 1 and state_path.read_bytes() == before
        if refuse_edit:
            b.replies.append((400, {"ok": False, "description": "Bad Request: message to edit not found"}))
        b.replies.append(httpx.ReadTimeout("no receipt"))
        record = {"parts": []}
        for _ in range(2):  # the second entry replays the recorded parts without another wire request
            token = b.transport.OUTBOUND_JOURNAL.set(module._Operation(outbox, "chat.outbound", event, record))
            try:
                await handle(event)
            finally:
                b.transport.OUTBOUND_JOURNAL.reset(token)
        expected = [("editMessageText", "refused"), ("sendMessage", "unknown")] if refuse_edit else [
            ("editMessageText", "unknown")]
        assert [(part["method"], part["state"]) for part in record["parts"]] == expected
        assert len(b.calls) == 1 + len(expected) and state_path.read_bytes() == before
        await handle(_root_activity(4))  # neither the unknown edit nor its unknown fallback reset the episode
        assert len(b.calls) == 1 + len(expected)
        await handle(_root_activity(11))  # a true advance from 10, even though 12 might have arrived
        assert b.calls[-1][0] == "editMessageText" and b.calls[-1][1]["message_id"] == "101"
        assert b.calls[-1][1]["text"] == "run-a step 11"

    asyncio.run(run())


def test_confirmed_silent_edit_does_not_revive_an_episode_ended_during_delivery(bridge, monkeypatch):
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")
    state = _state(b.plugin)
    request = b.transport.TelegramClient.request

    async def end_episode(client, method, **kwargs):
        if method == "editMessageText":
            state._clear_silent_msg(b.api, 42)  # a new Telegram intake while the edit is in flight
        return await request(client, method, **kwargs)

    monkeypatch.setattr(b.transport.TelegramClient, "request", end_episode)
    asyncio.run(handle(_root_activity(12)))
    asyncio.run(handle(_root_activity(13)))
    assert [method for method, _ in b.calls] == ["sendMessage", "editMessageText"]
    assert state._get_silent_msg(b.api, "", 42) == 0


def test_silent_mode_mutes_and_replaces_the_hosts_technical_progress_but_not_its_problems(bridge):
    """Owner's choice, 27 Oct: A, every message muted. The host's typed technical notes are progress like the
    model's own: muted, and the next note of the episode replaces the last. A typed incident is a problem: it
    keeps its sound, is never replaced and leaves the progress run as it was."""
    b = bridge
    handle = _quiet(b, TELEGRAM_MIRROR_PROGRESS="on")

    async def run():
        await handle(_host_note("Checkpoint 3 at round 12"))
        await handle(_host_note("Running the tests"))
        await handle(_host_note("Fallback: trying other/model", task_incident="model_lane_attempt"))
        await handle(_host_note("Fallback: other/model is now the active route; it answered."))
        await handle(_note("Reading the failing test first."))

    asyncio.run(run())
    assert [(method, data.get("disable_notification")) for method, data in b.calls] == [
        ("sendMessage", True), ("editMessageText", None), ("sendMessage", None), ("editMessageText", None), ("editMessageText", None)]
    assert b.calls[1][1]["message_id"] == b.calls[3][1]["message_id"] == b.calls[4][1]["message_id"] == "101"  # the first note, form-encoded


@pytest.fixture
def progress_phone(phone, monkeypatch):  # noqa: F811
    from supervisor import events_chat_delivery, queue

    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    # Production's handler context and the bridge read the same canonical RUNNING map.
    monkeypatch.setattr(queue, "RUNNING", phone.ctx.RUNNING)
    phone.ctx.RUNNING["task-1"] = {"task": {"id": "task-1", "_attempt": 0}}
    return phone


def test_the_agents_host_progress_reaches_the_phone_muted_and_replaced(progress_phone):
    """The real chain: ``OuroborosAgent._emit_progress`` → the supervisor's send_message delivery → the bus →
    this bridge. In Silent mode the host's technical note rings no sound and the next one replaces it; the
    incident note the same producer types keeps its sound."""
    from supervisor import events_chat_delivery
    from tests.test_progress_narration_voice import _agent, _emit

    progress_phone.plugin.merge_settings(
        progress_phone.api.state_dir, {"TELEGRAM_SILENT_MODE": "on", "TELEGRAM_MIRROR_PROGRESS": "on"})
    agent, events = _agent()
    _emit(agent, "Checkpoint 3 at round 12")
    _emit(agent, "Running the tests")
    _emit(agent, "Fallback: trying other/model", incident={"task_incident": "model_lane_attempt", "toast_once": "lane"})
    _emit(agent, "Fallback: other/model is now the active route; it answered.")  # ordinary progress: Silent mutes it
    for _ in range(4):
        assert events_chat_delivery._handle_send_message(events.get_nowait(), progress_phone.ctx) is True
    assert [(method, data.get("disable_notification")) for method, data in progress_phone.calls] == [
        ("sendMessage", True), ("editMessageText", None), ("sendMessage", None), ("editMessageText", None)]


def test_with_silent_mode_off_mirrored_route_rows_keep_the_phones_own_sound(progress_phone):
    """The same real chain with Silent mode off and progress mirrored, the owner's other existing choice: every
    note, the walk's ordinary outcome row included, is its own message with the phone's own notification. The
    outcome row adds no incident or toast; it is not promised silence."""
    from supervisor import events_chat_delivery
    from tests.test_progress_narration_voice import _agent, _emit

    progress_phone.plugin.merge_settings(
        progress_phone.api.state_dir, {"TELEGRAM_SILENT_MODE": "off", "TELEGRAM_MIRROR_PROGRESS": "on"})
    agent, events = _agent()
    _emit(agent, "Running the tests")
    _emit(agent, "Fallback: trying other/model", incident={"task_incident": "model_lane_attempt", "toast_once": "lane"})
    _emit(agent, "Fallback: other/model is now the active route; it answered.")
    for _ in range(3):
        assert events_chat_delivery._handle_send_message(events.get_nowait(), progress_phone.ctx) is True
    assert [(method, data.get("disable_notification")) for method, data in progress_phone.calls] == [
        ("sendMessage", None)] * 3
    assert progress_phone.calls[-1][1]["text"].endswith("other/model is now the active route; it answered.")


def test_silent_mode_setting_explains_sound_not_replacement(tmp_path):
    from tests.test_telegram_format_parity import _load_skill as load

    plugin, _transport = load()
    sections = []
    api = SimpleNamespace(
        get_state_dir=lambda: str(tmp_path), get_runtime_info=lambda: {"data_dir": str(tmp_path / "data")},
        register_supervised_task=lambda *a, **k: None, subscribe_event=lambda *a, **k: None,
        register_route=lambda *a, **k: None, log=lambda *a, **k: None,
        register_settings_section=lambda name, **kwargs: sections.append(kwargs))
    plugin.register_miniapp = lambda _api: None
    plugin.register(api)
    fields = [field for component in sections[0]["schema"]["components"] if component.get("type") == "form"
              for field in component["fields"]]
    (silent,) = [field for field in fields if field["name"] == "TELEGRAM_SILENT_MODE"]
    assert silent["label"] == "Silent mode"
    assert [option["label"] for option in silent["options"]] == ["Off", "On (without sound)"]
    assert silent["help"] == (
        "On sends replies, the final answer and progress without sound; a progress update replaces "
        "the one just before it. Questions, files and problems keep their sound.")


def test_completion_notifier_maps_persisted_summary_and_keeps_episodes_separate(bridge, monkeypatch):
    import sys
    from ouroboros.chat_chain import format_address, row_address

    b = bridge
    notifier = sys.modules[b.plugin.__package__ + ".lib.telegram_notifier"]
    summary = {"type": "task_summary", "summary_kind": "terminal_root_projection", "chat_id": 1,
               "task_id": "episode-1", "ts": "2026-10-16T12:00:00Z", "outcome_phase": "done"}
    monkeypatch.setattr(notifier, "_summary_ids_in_tail", lambda _api: [("episode-1", summary)])
    state = {"notified_task_ids": []}
    asyncio.run(notifier._check_tasks_notify(b.api, {"TELEGRAM_NOTIFY_TASKS": "on"}, 42, state, "en"))
    summary2 = {**summary, "task_id": "episode-2"}
    monkeypatch.setattr(notifier, "_summary_ids_in_tail", lambda _api: [("episode-2", summary2)])
    asyncio.run(notifier._check_tasks_notify(b.api, {"TELEGRAM_NOTIFY_TASKS": "on"}, 42, state, "en"))
    assert [method for method, _ in b.calls] == ["sendMessage", "sendMessage"]
    mapping = _state(b.plugin)
    assert mapping._reply_reference(b.api, "", 42, 101) == "task:episode-1"
    assert mapping._message_ref(b.api, "", 42, 101)["row_address"] == format_address(row_address(summary))
    assert mapping._reply_reference(b.api, "", 42, 102) == "task:episode-2"


def test_relay_success_silent_failure_one_line_and_its_system_row_only_when_no_ack_carried_it(bridge):
    from ouroboros.project_dialogue import AGENT_RECEIPT_ID_PREFIX, routing_refusal_cause

    b = bridge
    handle = b.plugin._make_outbound(b.api)
    ack = {"annotation_type": "routing_ack", "action": "steer_task", "client_message_id": "tg:42:10",
           "target": "work-1", "target_label": "Parser", "status": "delivered", "cause": ""}
    asyncio.run(handle(ack))
    assert not b.calls
    cause = routing_refusal_cause("steer_task", "rejected", "cancel_pending")
    refused = {**ack, "status": "rejected", "cause": cause, "routing_notice_carrier": "routing_ack"}
    asyncio.run(handle(refused))
    assert len(b.calls) == 1 and b.calls[0][1]["text"] == f"Parser · {cause}"
    assert "\n" not in b.calls[0][1]["text"]
    # An ACK that answers no chat row (an act wearing no owner message) names its System row the carrier and adds
    # no line; a host act's row beside a carrier ACK is skipped only when it says so, and a row that carries the
    # notice itself (or any standalone one) still arrives.
    asyncio.run(handle({**refused, "client_message_id": AGENT_RECEIPT_ID_PREFIX + "1",
                        "routing_notice_carrier": "system"}))
    row = {"role": "system", "system_type": "steer_not_delivered", "text": f"Parser · {cause}"}
    asyncio.run(handle({**row, "system_type": "task_not_started", "routing_notice_carrier": "routing_ack"}))
    assert [data["text"] for _, data in b.calls] == [f"Parser · {cause}"]
    asyncio.run(handle({**row, "routing_notice_carrier": "system"}))
    asyncio.run(handle(row))
    assert len(b.calls) == 3 and all(method == "sendMessage" for method, _ in b.calls)


def test_relay_quotes_the_owners_words_and_files_above_the_note_verbatim(bridge):
    first = {"text": "Please deploy *now*", "attachments": [], "source": {"chat_id": 1, "label": "Main"}}
    second = {"text": "", "attachments": [{"name": "config.json"}], "source": {"chat_id": 7, "label": "Alpha"}}
    event = {"role": "assistant", "text": "Apply this constraint.", "chat_id": 7, "task_id": "receiver",
             "system_type": "relay_entry", "kind": "relay_entry",
             "relay": {"relay_id": "r", **first, "quotes": [first, second]}}
    asyncio.run(bridge.plugin._make_outbound(bridge.api)(event))
    [(method, data)] = bridge.calls
    assert method == "sendMessage"
    assert data["text"] == ("Your message in Main:\nPlease deploy *now*\n\n"
                            "Your message in Alpha:\nAttached: config.json\n\nApply this constraint.")
    assert not data.get("parse_mode"), "his words are sent verbatim, never re-read as markup"
    bridge.calls.clear()
    passed = [{**first, "input_source": "owner_forward", "forwarded_from": name} for name in ("Vera", "")]  # another's words
    asyncio.run(bridge.plugin._make_outbound(bridge.api)({**event, "relay": {"relay_id": "r3", **passed[0], "quotes": passed}}))
    [(_method, data)] = bridge.calls
    assert data["text"] == ("The message from Vera you forwarded in Main:\nPlease deploy *now*\n\n"
                            "The message you forwarded in Main:\nPlease deploy *now*\n\nApply this constraint.")
    bridge.calls.clear()
    asyncio.run(bridge.plugin._make_outbound(bridge.api)({**event, "relay": {"relay_id": "r2", "text": "", "quotes": []}}))
    assert not bridge.calls, "a note between works without his words stays in its room, off the phone"


_MAP_FAULTS = [("write_text", 28), ("write_text", 13), ("replace", 28), ("replace", 13)]  # ENOSPC, EACCES


def _fail_reference_map(monkeypatch, operation, code):
    original = getattr(Path, operation)

    def fail(path, *args, **kwargs):
        if path.name == "message_refs.tmp":
            raise OSError(code, "injected derived-map failure")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, operation, fail)


@pytest.mark.parametrize("operation,code", _MAP_FAULTS)
def test_owner_message_reaches_host_when_reference_map_cannot_be_saved(bridge, monkeypatch, operation, code):
    posts = _host_posts(bridge, monkeypatch)
    _fail_reference_map(monkeypatch, operation, code)
    _receive(bridge, _owner(text="Deliver my actual request"))
    [(path, payload)] = posts
    assert path == "/chat/inject" and payload["text"] == "Deliver my actual request"
    assert payload["client_message_id"] == "tg:42:50"
    assert bridge.api.logs and all(level == "warning" and "test-token" not in line
                                   and str(bridge.api.state_dir) not in line for level, line in bridge.api.logs)


@pytest.mark.parametrize("operation,code", _MAP_FAULTS)
def test_every_outbound_chunk_is_sent_when_reference_map_cannot_be_saved(bridge, monkeypatch, operation, code):
    text = "All words must reach the owner. " * 700
    expected = bridge.transport._chunk_raw_text(text)
    assert len(expected) > 2
    assert " ".join(expected) == text  # Each split replaces one space in this single line.
    _fail_reference_map(monkeypatch, operation, code)
    asyncio.run(bridge.plugin._make_outbound(bridge.api)({"text": text, "chat_id": 1, "task_id": "reply-work",
                "markdown": False, "row_address": "row:1@2026-10-17T08:00:00Z#123456789abc"}))
    assert [data["text"] for method, data in bridge.calls if method == "sendMessage"] == expected
    assert len(bridge.api.logs) == len(expected) and {level for level, _ in bridge.api.logs} == {"warning"}
    assert _state(bridge.plugin)._reply_reference(bridge.api, "", 42, 101) == ""


@pytest.mark.parametrize("notify,salvage", [("on", ""), ("off", "Preserved draft")])
def test_project_status_reply_names_work_not_the_unshown_main_answer(bridge, monkeypatch, notify, salvage):
    from ouroboros.chat_references import resolve_reply
    from ouroboros.task_results import write_task_result
    from ouroboros.chat_chain import format_address, row_address
    from supervisor import message_bus
    from tests.test_chat_attachments import _web_bridge

    b = bridge
    root = b.api.state_dir / "data"
    _web_bridge(root, monkeypatch)
    write_task_result(root, "finished-work", "completed", title="The finished work")
    row = message_bus.log_chat("system", 1, 0, "Project / Done", record_type="project_completion_summary",
                              message_meta={"task_id": "finished-work", "completion_answer": "AUTHOR ANSWER NOT SENT TO TELEGRAM"})
    address = format_address(row_address(row))
    b.plugin.merge_settings(b.api.state_dir, {"TELEGRAM_NOTIFY_TASKS": notify})
    event = {"role": "system", "system_type": "project_completion_summary", "kind": "project_completion_summary",
             "chat_id": 1, "task_id": "finished-work", "row_address": address, "text": "Project / Done",
             "completion_answer": row["completion_answer"],
             "completion_notice": {"neutral": True, "detail": "", "salvage": salvage}}
    asyncio.run(b.plugin._make_outbound(b.api)(event))
    assert len(b.calls) == 1 and "AUTHOR ANSWER" not in b.calls[0][1]["text"]
    posts = _host_posts(b, monkeypatch)
    _receive(b, _owner(reply=101))
    assert posts[0][0] == "/chat/inject" and posts[0][1]["reply_to"] == "task:finished-work"
    assert "task_id" not in posts[0][1]  # a reference, never a routing request
    assert resolve_reply(root, posts[0][1]["reply_to"])["kind"] == "work_card"
    assert resolve_reply(root, address)["snippet"] == row["completion_answer"]  # Main's separate visible answer


# --- the owner's own words and the bridge's own maps decide what a Reply names ------------------------------------

def test_a_reply_to_the_owners_own_words_is_never_refused_and_quotes_his_accepted_row(bridge, monkeypatch):
    b = bridge
    earlier = _accept_owner(b, 10)
    (b.api.state_dir / "message_refs.json").unlink()  # the map let it go; the accepted row stays
    posts = _host_posts(b, monkeypatch)
    _receive(b, {**_owner(60, "and on Windows too"), "reply_to_message": {"message_id": 10, "from": {"id": 42}}})
    _receive(b, _owner(11, "/help"), update_id=71)  # his own words the host never accepted
    _receive(b, {**_owner(61, "about that"), "reply_to_message": {"message_id": 11, "from": {"id": 42}}}, update_id=72)
    assert [payload.get("reply_to") for _path, payload in posts] == [earlier["address"], None]
    assert [method for method, _data in b.calls] == ["sendMessage"], "only /help's own text: nothing refused"


def test_a_reply_to_a_card_only_the_card_index_still_names_reaches_its_helper(bridge, monkeypatch):
    b = bridge
    _state(b.plugin)._set_subagent_msg(b.api, "", 42, "helper-1", 77)
    posts = _host_posts(b, monkeypatch)
    _receive(b, _owner(60, "about the helper", reply=77))
    [(_path, payload)] = posts
    assert payload["reply_to"] == "task:helper-1"
    facts = payload["transport"]
    assert (facts["reply_child_task_id"], facts["reply_card_message_id"], facts["owner_message_id"]) == ("helper-1", 77, 60)
    assert "bot_id" not in facts and b.calls == []  # a token naming no bot


def test_panic_reaches_the_host_before_this_bridge_reads_or_writes_anything_about_it(bridge, monkeypatch):
    """A Reply on it included: neither the message map nor the dialogue store stands before the stop."""
    b, posted = bridge, []
    monkeypatch.setattr("supervisor.message_bus.accepted_chat_message",
                        lambda *_args, **_kwargs: pytest.fail("Panic reads no accepted row"))
    monkeypatch.setattr(_state(b.plugin), "_reference_state", lambda *_args: pytest.fail("Panic waits for no message map"))

    async def post(_api, path, payload):
        posted.append((path, payload["text"], payload["client_message_id"]))
        return 202, {"ok": True}

    monkeypatch.setattr(b.plugin, "_host_post", post)
    panic = {"update_id": 5, "message": {"message_id": 11, "date": 2_000_000_000, "text": "/panic", "chat": {"id": 42},
             "from": {"id": 42}, "reply_to_message": {"message_id": 10, "from": {"id": 42}}}}
    assert asyncio.run(b.plugin._handle_owner_message(b.api, SimpleNamespace(bot_id=""), panic, 5, "full_access", "en")) is True
    assert posted == [("/chat/inject", "/panic", "tg:42:11")]


# --- the owner bot's exact Reply: its Project's own turn, its strict anchor, its refusals ---------------------------

class _OwnerBotApi(Api):
    """Bot 123 (a numeric token id, as every real token has) with its host data beside its skill state."""

    def __init__(self, state_dir, data_dir):
        super().__init__(state_dir)
        self.data_dir = Path(data_dir)

    def get_runtime_info(self):
        return {"data_dir": str(self.data_dir)}

    def get_settings(self, _keys):
        return {"TELEGRAM_BOT_TOKEN": "123:test"}


@pytest.fixture(params=["all", "telegram_only"])
def owner_bot(tmp_path, monkeypatch, request):
    """The owner's private chat 42 with bot 123 behind the real bus, ingress, owner router and room rule, in each
    mirror mode. ``calls`` holds every Bot API request as ``(method, form, message id)``; ``replies`` queues a refusal
    for the next one. A Project's converted root began from the owner's Telegram message; its helper is admitted."""
    from ouroboros import projects_registry as pr
    from ouroboros.event_bus import CHAT_OUTBOUND
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus, queue

    from tests.test_chat_references import seed_bundled_bridge

    plugin, transport = _load_skill()
    data, skill = tmp_path / "data", tmp_path / "skill"
    data.mkdir()
    skill.mkdir()
    seed_bundled_bridge(data)  # only the bundled bridge's Replies have their room decided
    (skill / "settings.json").write_text(json.dumps({"TELEGRAM_CHAT_ID": "42", "TELEGRAM_MIRROR_MODE": request.param}),
                                         encoding="utf-8")
    api = _OwnerBotApi(skill, data)
    calls, replies = [], []

    class Wire:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def post(self, url, *, data, files):
            form = dict(data or {})
            if replies:
                status, body = replies.pop(0)
                calls.append((url.rsplit("/", 1)[-1], form, 0))
                return httpx.Response(status, json=body)
            mid = int(form.get("message_id") or 0) or 100 + len(calls)  # an edit answers with its own message
            calls.append((url.rsplit("/", 1)[-1], form, mid))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": mid}})

    monkeypatch.setattr(transport.httpx, "AsyncClient", Wire)
    handle = plugin._make_outbound(api)
    bus = message_bus.LocalChatBridge({})
    bus._broadcast_fn = lambda _frame: None

    events = []

    def publish(topic, event):
        events.append((topic, dict(event)))
        if topic == CHAT_OUTBOUND:
            asyncio.run(handle(dict(event)))

    for name, value in (("DATA_DIR", data), ("get_bridge", lambda: bus), ("load_state", lambda: {"owner_id": 42}),
                        ("publish_event", publish)):
        monkeypatch.setattr(message_bus, name, value)
    for name, value in (("DRIVE_ROOT", str(data)), ("RUNNING", {}), ("PENDING", []),
                        ("ADMISSION_RESERVATIONS", {}), ("ACCEPTANCE_FENCES", {})):
        monkeypatch.setattr(queue, name, value)
    queued, accepted = [], []
    receiver = SimpleNamespace(enqueue_local_message=lambda text, **payload: queued.append({"text": text, **payload}))

    async def inject(_api, payload):  # /chat/inject's named acceptance; the chat is bound as the supervisor's update does
        bus.activate_update_transport({"chat_id": payload["chat_id"], "transport": payload["transport"]})
        metadata = {key: payload[key] for key in ("reply_to", "reply_excerpt") if payload.get(key)}
        row, _ = message_bus.accept_local_message(
            receiver, data, payload["text"], chat_id=payload["chat_id"], user_id=payload["user_id"],
            source="skill:telegram", sender_label=payload["sender_label"], transport=payload["transport"],
            client_message_id=payload["client_message_id"], **({"task_metadata": metadata} if metadata else {}))
        accepted.append(row)

    monkeypatch.setattr(plugin, "_inject", inject)

    def says(mid, text, *, reply=0, mode="full_access", **fields):
        """One owner message in chat 42, a Reply to bot message ``reply`` when given, with more of Telegram's ``fields``;
        its accepted row or None."""
        message = {"message_id": mid, "date": 2_000_000_000, "chat": {"id": 42, "type": "private"},
                   "from": {"id": 42, "first_name": "Owner"}, "text": text,
                   **({"reply_to_message": {"message_id": reply, "from": {"id": 123, "is_bot": True}}} if reply else {}), **fields}
        before = len(accepted)
        asyncio.run(plugin._handle_owner_message(api, plugin._telegram_client(api), {"message": message}, mid, mode, "en"))
        return accepted[-1] if len(accepted) > before else None

    project = pr.create_project(data, "export-room", name="Export room")
    opening = says(40, "Plan the export as a project")
    origin = build_owner_message_ref(chat_id=42, client_message_id=opening["client_message_id"], ts=opening["ts"],
                                     text=opening["text"])
    write_task_result(data, "project-root", "running", root_task_id="project-root", chat_id=1, origin_message_ref=origin)
    pr.bind_task_to_project(data, "project-root", project["id"], origin={"absent": "system"})
    write_task_result(data, "helper", "running", delegation_role="subagent", parent_task_id="project-root",
                      root_task_id="project-root", chat_id=1)
    return SimpleNamespace(plugin=plugin, api=api, bus=bus, data=data, calls=calls, replies=replies, says=says,
                           queued=queued, accepted=accepted, project=project, origin=origin, state=_state(plugin),
                           events=events, mode=request.param, receiver=receiver)


def _helper_card(chain, event, text, *, fail_edit=False):
    """The helper's lifecycle card as its producers frame it, from its own task record (``subagent_message_meta``:
    lineage included), through the real send seam; its message id, or 0 when nothing reached Telegram."""
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.task_results import load_task_result
    from supervisor.message_bus import send_with_budget

    if fail_edit:  # its bubble is gone at Telegram: the card posts a fresh one below
        chain.replies.append((400, {"ok": False, "error_code": 400, "description": "Bad Request: message to edit not found"}))
    before = len(chain.calls)
    meta = subagent_message_meta(load_task_result(chain.data, "helper"), task_id="helper", event=event)
    send_with_budget(chain.project["chat_id"], text, is_progress=True, task_id="helper", progress_meta=meta)
    return chain.calls[-1][2] if len(chain.calls) > before else 0


def _sent_card(chain) -> dict:
    """The last helper card event the bus published, as the bridge received it."""
    return [event for _topic, event in chain.events if event.get("subagent_event")][-1]


_ROOT_ADDRESS = {"kind": "telegram", "conversation_id": "42", "bot_id": "123", "host_address": "root"}


def _dispatch(chain, row, monkeypatch, *, during=None, also=()):
    """The accepted row through the owner router as server.py hands it over: the turns it started, its source."""
    from ouroboros import server_owner_routing as routing

    started = []

    def elsewhere(*_args, **_kwargs):
        pytest.fail("the owner bot's exact Reply is never a running work's input")

    monkeypatch.setattr(routing, "_route_project_chat_to_running_task", elsewhere)
    monkeypatch.setattr(routing, "_route_main_followup", elsewhere)
    monkeypatch.setattr(routing, "addressable_roots", lambda _ctx: SimpleNamespace(rows=lambda *_a: [], gap=None))
    monkeypatch.setattr(routing, "_decision_turn_metadata", lambda _ctx, _room, _cmid, meta, _roots, **_kw: meta)
    sources = []
    ctx = SimpleNamespace(DRIVE_ROOT=chain.data, handle_chat_direct=lambda *args, **kwargs: started.append((args, kwargs)))
    with during(ctx) if during is not None else nullcontext():
        for saved in (row, *also):
            [incoming] = [item for item in chain.queued if item["client_message_id"] == saved["client_message_id"]]
            source = incoming["accepted_source_ref"]
            sources.append(source)
            routing._route_owner_message(chain.bus, ctx, {
                "chat_id": 42, "text": saved["text"], "log_text": saved["text"], "image_caption": "", "image_data": None,
                "client_message_id": saved["client_message_id"], "task_constraint": None, "origin_message_ref": source,
                "accepted_source_row": incoming["accepted_source_row"],
                "task_metadata": {**(incoming.get("task_metadata") or {}), "_host_operation": True},
                "source": "skill:telegram", "received_at": saved["ts"]})
    return started, sources[0]


def _answer(chain, turn, source, text, room=None, metadata=None):
    """That turn's own answer through the real send seam: what reached Telegram. ``metadata``: what the router
    started the turn with (its own address among it), as its running task holds it."""
    from supervisor import queue
    from supervisor.message_bus import send_with_budget

    queue.RUNNING[turn] = {"task": {"id": turn, "origin_message_ref": source, "metadata": dict(metadata or {})}}
    before = len(chain.calls)
    send_with_budget(room or chain.project["chat_id"], text, task_id=turn, progress_meta={"origin_message_ref": source})
    return chain.calls[before:]


def test_a_reply_about_a_helper_runs_in_its_project_and_quotes_that_helpers_card(owner_bot, monkeypatch):
    """Both producers publish for real; the card was edited, then posted again below, then left the card index."""
    from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_SALVAGE
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.message_bus import send_with_budget
    from supervisor.terminal_delivery import project_terminal_result_event

    chain = owner_bot
    room = chain.project["chat_id"]
    old_card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    assert _sent_card(chain)["transport"] == _ROOT_ADDRESS, "its root's bot and chat, and no anchor, reach the bridge"
    method, form, _mid = chain.calls[-1]
    assert (method, form["chat_id"], "reply_to_message_id" in form) == ("sendMessage", "42", False)
    assert _helper_card(chain, "running", "🟡 reviewer — running") == old_card, "an edit keeps its bubble"
    card = _helper_card(chain, "progress", "🟡 reviewer — reading the tables", fail_edit=True)
    assert card not in (0, old_card)
    # The card index let it go; the larger reply map still holds it.
    chain.state._save_editable_state(chain.api, chain.state._SUBAGENT_STATE, {}, {})
    write_task_result(chain.data, "project-root", "completed", root_task_id="project-root", chat_id=1,
                      origin_message_ref=chain.origin)  # a helper's own notice reaches the phone once its root ended
    incident = project_terminal_result_event(chain.data, load_task_result(chain.data, "helper"), "helper",
                                             result_text="partial tables", terminal_origin=TERMINAL_ORIGIN_HOST_SALVAGE)
    assert (incident["chat_id"], incident["system_type"]) == (room, "terminal_incident")
    send_with_budget(incident["chat_id"], incident["text"], task_id="helper", role="system",
                     system_type=incident["system_type"], progress_meta=incident.get("progress_meta"))
    method, _form, notice = chain.calls[-1]
    assert method == "sendMessage" and notice not in (old_card, card)
    assert chain.events[-1][1]["transport"] == _ROOT_ADDRESS, "the helper's notice too, and nothing more"

    for mid, target, quoted in ((60, notice, card), (61, old_card, old_card)):
        row = chain.says(mid, f"Question {mid} about the helper", reply=target)
        assert row["reply_to"]["telegram_room_chat_id"] == room, "a confirmed Project target: its own turn there"
        assert row["transport"]["reply_child_task_id"] == "helper"
        [(args, kwargs)], source = _dispatch(chain, row, monkeypatch)
        assert args[0] == room and kwargs["task_metadata"]["project_id"] == chain.project["id"]
        assert kwargs["task_metadata"]["origin_message_ref"] == source
        [(sent, form, _mid)] = _answer(chain, f"turn-{mid}", source, f"Answer to {mid}",
                                       metadata=kwargs["task_metadata"])
        assert form["text"].endswith(f"Answer to {mid}")
        # On the helper's card he asked about (the notice's helper now, or the very card he replied to), strictly.
        assert (sent, form["reply_to_message_id"], form["allow_sending_without_reply"]) == ("sendMessage", quoted, False)


@pytest.mark.parametrize("writer", [None, "slot", "retry"])
def test_a_reply_to_a_retired_project_card_is_refused_once_and_a_reply_to_that_refusal_is_ordinary(owner_bot, monkeypatch, writer):
    from ouroboros import custody_owed, dialogue_retry, dialogue_store, projects_registry as pr, store
    from ouroboros.gateway.host_service import _accepted_inbound, _operation_state
    from ouroboros.server_owner_routing import _settle_refused
    from tests.test_progress_intake import _hold_progress_commit

    chain = owner_bot
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    pr.begin_project_deletion(chain.data, chain.project["id"])
    pr.complete_project_deletion(chain.data, chain.project["id"])
    row = chain.says(62, "Is it still running?", reply=card)
    assert row["reply_to"]["address"] == "task:helper" and row["reply_to"]["telegram_room_chat_id"] is None
    during, also = None, ()
    if writer:
        other = chain.says(63, "Do the tables still exist?", reply=card)
        assert other["reply_to"]["telegram_room_chat_id"] is None
        also = (other,)
        monkeypatch.setattr(dialogue_store, "probed_tier", lambda _root: store.TIER_NAME)
        dialogue_store.retier(chain.data)
        monkeypatch.setattr(dialogue_retry, "MAX_ROWS", 1)  # two refusals still fit the separate required-fact owner
        for key, value in {"_FACTS": {}, "_wake": None, "_wake_sent": False}.items():
            monkeypatch.setattr(custody_owed, key, value)

        @contextmanager
        def during(ctx):
            with _hold_progress_commit(ctx, monkeypatch, retry=writer == "retry") as assert_held:
                yield
                assert_held()
                # An identical record obligation coalesces; another accepted message keeps its own debt.
                assert custody_owed.pending() == 2
                _settle_refused(ctx, 42, row["client_message_id"], "reply_target_unavailable")
                with store.acquisition_budget(0):
                    assert custody_owed.drain() == 2, "the same known facts remain owed if the duty also meets the lock"
                assert_held()

    later = {"kind": "telegram", "conversation_id": "42", "bot_id": "999"}  # another bot's later message in this chat
    chain.bus.activate_update_transport({"chat_id": 42, "transport": later})
    started, _source = _dispatch(chain, row, monkeypatch, during=during, also=also)
    assert started == [], "never Main, never the retired room"
    ack, *other_acks = [event for _topic, event in chain.events if event.get("annotation_type") == "routing_ack"]
    assert ack["transport"] == {**_ROOT_ADDRESS, "host_address": "reply"}, "it answers in the bot and chat he wrote to"
    assert chain.bus.chat_transport(42) == later, "the chat's binding stays its own"
    (method, form, refusal), = [call for call in chain.calls if call[1].get("reply_to_message_id") == 62]
    assert (method, form["text"], form["reply_to_message_id"]) == (
        "sendMessage", "Not started: the message or card you replied to is unavailable", 62)
    # The named operation ends where it was accepted, refused as its one notice said, after any restart too.
    host = SimpleNamespace(data_dir=chain.data)
    if writer:
        assert len(other_acks) == 1 and custody_owed.pending() == 2
        assert "refused" not in dialogue_store.dispatch_facts(chain.data, 42, row["client_message_id"])
        assert custody_owed.drain() == 0 and custody_owed.drain() == 0
        assert dialogue_store.dispatch_facts(chain.data, 42, other["client_message_id"])["refused"] == form["text"]
    else:
        assert not other_acks
    state = _operation_state(host, _accepted_inbound(host, 42, row["client_message_id"]))
    assert (state["status"], state["text"]) == ("failed", "Not started: the message or card you replied to is unavailable")
    from ouroboros import process_custody

    with monkeypatch.context() as restarted:
        restarted.setattr(process_custody, "_SESSION_ID", "replacement-after-refusal")
        assert _operation_state(host, _accepted_inbound(host, 42, row["client_message_id"])) == state
    assert [call[1]["reply_to_message_id"] for call in chain.calls if call[1].get("text") == state["text"]] == (
        [62, 63] if writer else [62]), "one visible notice per operation, including after the record retry"
    before = len(chain.calls)
    again = chain.says(64 if writer else 63, "Then do it in Main", reply=refusal)
    assert again is not None and not again.get("reply_to"), "the refusal names no row: this chat's ordinary turn, unquoted"
    assert chain.calls[before:] == [], "nothing refused and nothing noted"


@contextmanager
def _held_writer_commit_released_by_close(root, monkeypatch):
    """The real name-tier lock stays held through the consumer assertions, the proven
    ``_hold_progress_commit`` seam from ``tests.test_progress_intake`` (only our step's own
    transaction is held); the supervisor's exit door joins that writer through close(), so the
    hold ends exactly at the seam AC4 saves after."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import dialogue_store, store

    commit_started, release = threading.Event(), threading.Event()
    insert, commit = dialogue_store.insert_row, store.commit
    progress_conn = None
    row = {"chat_id": 1, "direction": "out", "task_id": "web-reader",
           "text": "A progress step", "ts": "2026-01-01T00:00:00+00:00"}

    def observe_insert(conn, stream, seq, record, *args, **kwargs):
        nonlocal progress_conn
        insert(conn, stream, seq, record, *args, **kwargs)
        if stream == "progress" and record == row:
            progress_conn = conn

    def hold_commit(conn):
        nonlocal progress_conn
        if conn is progress_conn:
            progress_conn = None  # the cold cutover check also commits; hold only our step's transaction
            assert conn.in_transaction
            commit_started.set()
            assert release.wait(5), "the exit door closed the writer without joining its COMMIT"
        return commit(conn)

    with monkeypatch.context() as held, ThreadPoolExecutor(max_workers=1) as pool:
        held.setattr(dialogue_store, "insert_row", observe_insert)
        held.setattr(store, "commit", hold_commit)
        step = pool.submit(dialogue_store.append_progress, root, row)

        def assert_still_held():
            assert not step.done(), "the writer already left the gate; the refusal was not tested under contention"
            with pytest.raises(store.StoreBusy) as blocked, dialogue_store.transaction(
                    root, write=False, wait_sec=0, existing_only=True):
                pytest.fail("the genuine dialogue name lock should exclude this reader")
            assert (blocked.value.store_phase, blocked.value.lock_name, blocked.value.reason) == (
                "acquire", dialogue_store.LOCK_NAME, "contention")

        def writer_close(*, retain_unwritten):
            assert retain_unwritten is True  # ordinary restart, with grace remaining
            assert_still_held()
            release.set()
            step.result(timeout=5)  # the close join's effect: the held COMMIT finishes before the door saves
        try:
            if not commit_started.wait(5):
                if step.done():
                    step.result()  # surface an early writer failure instead of a bare event timeout
                pytest.fail("the writer never reached COMMIT for the progress row")
            assert_still_held()
            yield assert_still_held, writer_close
        finally:
            release.set()
        step.result(timeout=5)


def test_an_ordinary_restart_saves_a_held_refusal_after_the_writer_closes(owner_bot, monkeypatch):
    """AC4: the decided Telegram refusal is owed only while progress holds the dialogue store. An
    ordinary Restart during that hold used to lose the record with the process, so the next host
    answered lost instead of failed with the issued reason. The exit door now lands one bounded
    indexed update per record after the writer closes, and the notice never repeats."""
    import time

    from ouroboros import (custody_owed, dialogue_store, process_custody, projects_registry as pr, server_control,
                           store)
    from ouroboros.gateway.host_service import _accepted_inbound, _operation_state

    chain = owner_bot
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    pr.begin_project_deletion(chain.data, chain.project["id"])
    pr.complete_project_deletion(chain.data, chain.project["id"])
    row = chain.says(62, "Is it still running?", reply=card)
    assert row["reply_to"]["address"] == "task:helper" and row["reply_to"]["telegram_room_chat_id"] is None
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _root: store.TIER_NAME)
    dialogue_store.retier(chain.data)
    for key, clear in {"_FACTS": {}, "_wake": None, "_wake_sent": False}.items():
        monkeypatch.setattr(custody_owed, key, clear)

    @contextmanager
    def during(ctx):
        with _held_writer_commit_released_by_close(ctx.DRIVE_ROOT, monkeypatch) as (assert_held, writer_close):
            yield
            assert_held()
            assert custody_owed.pending() == 1, "the decided refusal is owed while the writer holds the store"
            server_control.finish_supervisor_progress(
                ctx.DRIVE_ROOT, SimpleNamespace(close=writer_close), deadline=time.monotonic() + 10)
            assert custody_owed.pending() == 0, "the exit door landed the owed refusal after the writer closed"
            refused = dialogue_store.dispatch_facts(chain.data, 42, row["client_message_id"])["refused"]
            assert refused == "Not started: the message or card you replied to is unavailable"

    started, _source = _dispatch(chain, row, monkeypatch, during=during)
    assert started == [], "never Main, never the retired room"
    notice = [(call[0], call[1]["text"]) for call in chain.calls if call[1].get("reply_to_message_id") == 62]
    assert notice == [("sendMessage", "Not started: the message or card you replied to is unavailable")]
    # The named operation ends where it was accepted, refused as its one notice said, after any restart too.
    host = SimpleNamespace(data_dir=chain.data)
    state = _operation_state(host, _accepted_inbound(host, 42, row["client_message_id"]))
    assert (state["status"], state["text"]) == ("failed", notice[0][1])
    with monkeypatch.context() as restarted:
        restarted.setattr(process_custody, "_SESSION_ID", "replacement-after-held-refusal")
        after = _operation_state(host, _accepted_inbound(host, 42, row["client_message_id"]))
    assert after == state, "the saved record answers failed with the issued reason after the restart, not lost"
    assert [call[1]["reply_to_message_id"] for call in chain.calls
            if call[1].get("text") == state["text"]] == [62], "one notice per operation, never repeated"


def test_the_exit_door_attempts_only_its_own_decided_refusals_once(tmp_path, monkeypatch):
    """AC4's one registry: the exit door gives each still-owed decided refusal one zero-wait
    attempt and only those. Another driver's owed fact is not this door's to write; a busy store
    keeps the record owed without a wait or a raise, and a record the door lands is never applied
    again by the ordinary drain that follows it."""
    from ouroboros import custody_owed, dialogue_store, server_owner_routing, store
    from ouroboros.server_owner_routing import _settle_refused

    refused, foreign, held = [], [], {"store": True}

    def refuse_dispatch(root, chat_id, client_message_id, cause):
        refused.append((chat_id, client_message_id, cause))
        if held["store"]:
            raise store.StoreBusy("the dialogue name lock is held")

    monkeypatch.setattr(dialogue_store, "refuse_dispatch", refuse_dispatch)
    for key, clear in {"_FACTS": {}, "_wake": None, "_wake_sent": False}.items():
        monkeypatch.setattr(custody_owed, key, clear)

    _settle_refused(SimpleNamespace(DRIVE_ROOT=tmp_path), 42, "m62", "reply_target_unavailable")
    custody_owed.owe(("engine_claim", tmp_path, "publish"), lambda: foreign.append("claim"),
                     label="engine_claim:publish")
    assert custody_owed.pending() == 2, "one decided refusal and another driver's fact, the same registry"

    assert server_owner_routing.drain_owed_refusals() == 2, "a held store keeps both owed: no wait, no raise"
    assert len(refused) == 2 and not foreign, "one more zero-wait attempt at the refusal; the foreign fact untouched"

    held["store"] = False
    assert server_owner_routing.drain_owed_refusals() == 1, "the freed store lands the record; the foreign fact stays"
    assert len(refused) == 3 and refused[-1][:2] == (42, "m62") and refused[-1][2] and not foreign

    custody_owed.drain()  # the ordinary drain: the foreign fact's own driver scope
    assert len(refused) == 3 and foreign == ["claim"], "the landed refusal is never applied twice"
    assert custody_owed.pending() == 0


def test_the_exit_door_asks_its_remaining_grace_before_each_records_one_attempt(tmp_path, monkeypatch):
    """AC4's remaining-time check is per record: the door's own grace is asked before each still-owed
    refusal's single attempt, so a grace that expires mid-pass starts no new store operation; the
    unattempted record stays owed to its ordinary drivers. No timer, no registry, no wait."""
    from ouroboros import custody_owed, dialogue_store, server_owner_routing, store
    from ouroboros.server_owner_routing import _settle_refused

    refused = []
    held = {"store": True}

    def refuse_dispatch(root, chat_id, client_message_id, cause):
        refused.append(client_message_id)
        if held["store"]:
            raise store.StoreBusy("the dialogue name lock is held")

    monkeypatch.setattr(dialogue_store, "refuse_dispatch", refuse_dispatch)
    for key, clear in {"_FACTS": {}, "_wake": None, "_wake_sent": False}.items():
        monkeypatch.setattr(custody_owed, key, clear)

    for message in ("m62", "m63"):
        _settle_refused(SimpleNamespace(DRIVE_ROOT=tmp_path), 42, message, "reply_target_unavailable")
    assert refused == ["m62", "m63"], "each decided refusal met the held store once at its decision"

    assert server_owner_routing.drain_owed_refusals(may_start=lambda: False) == 2, \
        "an expired grace starts no record's new operation: both stay owed, no attempt, no wait"
    assert refused == ["m62", "m63"], "no store operation was started after the grace had expired"

    held["store"] = False  # the writer has closed: an attempted record now lands
    once = {"left": True}

    def half_expired():
        left, once["left"] = once["left"], False  # the first record's attempt fits, the second's does not
        return left

    assert server_owner_routing.drain_owed_refusals(may_start=half_expired) == 1
    assert refused == ["m62", "m63", "m62"], "only the record whose attempt still had grace was attempted"
    assert server_owner_routing.drain_owed_refusals() == 0, "the ordinary door lands the last record"
    assert refused == ["m62", "m63", "m62", "m63"], "one attempt per record per pass, never two"


def test_a_held_writer_leaves_the_turn_a_receipts_unreadable_gap_not_an_empty_list(tmp_path, monkeypatch):
    """OC2: on a foreground turn the routing-receipts read under acquisition_budget(0) used to turn a
    held store into a silent acts=[], so a work-reply fallback for the same message read "no receipt
    exists" and could open a duplicate root. The contract now says the receipts were unreadable.

    The hold is a real competitor at the genuine name tier, a writer thread parked at its COMMIT;
    what that read actually reads is established first: its placement lookup on the held dialogue
    store, refused by the lock's own named acquisition. The marker is the turn contract's answer to
    this seam's read raising at the foreground (the seam's own function below); a non-foreground
    turn keeps the old silent degrade."""
    from ouroboros import dialogue_store, store
    from ouroboros.chat_annotations import append_chat_annotation
    from ouroboros.server_routing_context import _decision_turn_metadata
    from tests.test_routing_decision import _decision_ctx, _seed_origin

    _seed_origin(tmp_path, cmid="cm-held", chat_id=1)
    append_chat_annotation(tmp_path, "cm-held", source_chat_id=1, action="promote_chat_to_task",
                           target="root-a", target_label="Deck", status="dispatched", routing_token="tok-1")
    ctx = _decision_ctx(tmp_path)
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _root: store.TIER_NAME)  # the genuine name tier
    dialogue_store.retier(tmp_path)

    with _held_writer_commit_released_by_close(tmp_path, monkeypatch) as (assert_held, _writer_close):
        assert_held()  # a real competing writer holds the genuine dialogue name lock
        # what the receipts read actually reads: the placement lookup on the held dialogue store,
        # proven by its own named acquisition refusal under the foreground's zero-wait budget
        with pytest.raises(store.StoreBusy) as refused, store.acquisition_budget(0):
            dialogue_store.annotation_sources(tmp_path, {"cm-held"})
        assert (refused.value.store_phase, refused.value.lock_name, refused.value.reason) == (
            "acquire", dialogue_store.LOCK_NAME, "contention"), "the receipts read meets the held lock itself"
        contract = _decision_turn_metadata(ctx, 1, "cm-held", {}, foreground=True)["routing_contract"]
        assert contract["message_routing_acts_unavailable"] == "routing receipts unreadable at foreground intake"
        assert "message_routing_receipt" not in contract, "the held-out read disclosed no receipt as fact"

    free = _decision_turn_metadata(ctx, 1, "cm-held", {}, foreground=True)["routing_contract"]
    assert "message_routing_acts_unavailable" not in free
    assert free["message_routing_receipt"]["target"] == "root-a", "the freed store discloses the real act"

    # A non-foreground turn keeps the old silent degrade under the same held read: never a raise,
    # and the disclosure gap stays a foreground-intake fact, not an invented global one.
    from ouroboros import routing_wait

    def held_acts(_root, _pairs, **kwargs):
        raise store.StoreBusy("the routing receipts read met the held store")

    monkeypatch.setattr(routing_wait, "message_routing_acts", held_acts)
    assert _decision_turn_metadata(ctx, 1, "cm-held", {}, foreground=True)["routing_contract"][
        "message_routing_acts_unavailable"] == "routing receipts unreadable at foreground intake"
    quiet = _decision_turn_metadata(ctx, 1, "cm-held", {}, foreground=False)["routing_contract"]
    assert "message_routing_acts_unavailable" not in quiet, "the old non-foreground degrade works, no gap"
    assert "message_routing_receipt" not in quiet, "a held-out read is never read as 'no receipt exists'"


def test_one_held_store_keeps_the_two_refusals_receipts_apart(tmp_path, monkeypatch):
    """The boundary between the two refusals one held store produces: the foreground receipts read
    (OC2) discloses no act and owes nothing, while the decided dispatch refusal (AC4) alone is owed
    and lands its failed-with-reason record once the store is accessible. One real competitor, two
    refusals, two different receipts; neither borrows the other's."""
    from ouroboros import custody_owed, dialogue_store, server_owner_routing, store
    from ouroboros.chat_annotations import append_chat_annotation
    from ouroboros.project_dialogue import routing_refusal_cause
    from ouroboros.server_owner_routing import _settle_refused
    from ouroboros.server_routing_context import _decision_turn_metadata
    from tests.test_routing_decision import _decision_ctx, _seed_origin

    _seed_origin(tmp_path, cmid="cm-gap", chat_id=1)
    append_chat_annotation(tmp_path, "cm-gap", source_chat_id=1, action="promote_chat_to_task",
                           target="root-a", target_label="Deck", status="dispatched", routing_token="tok-1")
    ctx = _decision_ctx(tmp_path)
    monkeypatch.setattr(dialogue_store, "probed_tier", lambda _root: store.TIER_NAME)
    dialogue_store.retier(tmp_path)
    # the row sits where the owner router would refuse it: named, accepted, taken by its dispatcher
    assert dialogue_store.note_dispatched(tmp_path, 1, "cm-gap", process="boundary-door")
    for key, clear in {"_FACTS": {}, "_wake": None, "_wake_sent": False}.items():
        monkeypatch.setattr(custody_owed, key, clear)

    cause = routing_refusal_cause("project_route", "project_unavailable", "reply_target_unavailable")
    with _held_writer_commit_released_by_close(tmp_path, monkeypatch) as (assert_held, _writer_close):
        assert_held()
        gap = _decision_turn_metadata(ctx, 1, "cm-gap", {}, foreground=True)["routing_contract"]
        assert gap["message_routing_acts_unavailable"] == "routing receipts unreadable at foreground intake"
        assert "message_routing_receipt" not in gap, "the held-out receipts read never discloses an act as fact"
        assert custody_owed.pending() == 0, "the receipts read is not a refusal: it records and owes nothing"
        _settle_refused(SimpleNamespace(DRIVE_ROOT=tmp_path), 1, "cm-gap", "reply_target_unavailable")
        assert custody_owed.pending() == 1 and custody_owed.labels() == ["owner_routing_refusal:1:cm-gap"], \
            "under the same held lock the decided refusal alone is owed, by its exact key"
        still = _decision_turn_metadata(ctx, 1, "cm-gap", {}, foreground=True)["routing_contract"]
        assert "message_routing_receipt" not in still, "the decided refusal never turns the gap into a receipt"

    assert "refused" not in dialogue_store.dispatch_facts(tmp_path, 1, "cm-gap"), \
        "the gap recorded nothing: only the drain of the decided refusal can answer refused"
    assert server_owner_routing.drain_owed_refusals() == 0
    assert dialogue_store.dispatch_facts(tmp_path, 1, "cm-gap")["refused"] == cause, \
        "the decided refusal lands its failed-with-reason record once the store is accessible"
    free = _decision_turn_metadata(ctx, 1, "cm-gap", {}, foreground=True)["routing_contract"]
    assert "message_routing_acts_unavailable" not in free
    assert free["message_routing_receipt"]["target"] == "root-a", \
        "the freed store discloses the receipts' real act, not the refusal's reason"


def test_a_decided_routing_ack_only_anchors_to_its_own_accepted_telegram_message(bridge):
    state = _state(bridge.plugin)
    address = "row:42@2026-01-01T00:00:00+00:00#abcdef123456"
    reply = {"role": "user", "chat_id": 42, "address": address}
    transport = {"kind": "telegram", "conversation_id": "42", "bot_id": "123", "host_address": "reply"}
    ack = {
        "annotation_type": "routing_ack", "routing_notice_carrier": "routing_ack",
        "client_message_id": "tg:123:42:62", "source_row_address": address,
        "reply_to": reply, "transport": transport,
    }
    assert state._native_reply_id(bridge.api, "123", 42, ack) == 62  # no local association needed
    mismatches = {
        "foreign account in the client id": {"client_message_id": "tg:999:42:62"},
        "foreign conversation in the client id": {"client_message_id": "tg:123:41:62"},
        "unbound id": {"client_message_id": "tg:42:62"},
        "other bot's route": {"transport": {**transport, "bot_id": "999"}},
        "other chat's route": {"transport": {**transport, "conversation_id": "41"}},
        "another source row": {"source_row_address": "row:42@2026-01-01T00:00:00+00:00#111111111111"},
        "another source room": {"reply_to": {**reply, "chat_id": 41}},
        "another speaker": {"reply_to": {**reply, "role": "assistant"}},
        "unresolved source": {"reply_to": {**reply, "unresolved": True}},
        "ordinary reply": {"annotation_type": ""},
    }
    for mismatch, fields in mismatches.items():
        assert state._native_reply_id(bridge.api, "123", 42, {**ack, **fields}) == 0, mismatch


def test_a_reply_to_ordinary_words_stays_this_chats_turn_with_its_usual_quote(owner_bot):
    from ouroboros.chat_references import exact_reply_transport
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    write_task_result(chain.data, "main-turn", "running", chat_id=42, origin_message_ref=chain.origin)
    send_with_budget(42, "Here is the plan.", task_id="main-turn")
    row = chain.says(64, "and on Windows too", reply=chain.calls[-1][2])
    assert row["reply_to"]["task_id"] == "main-turn" and row["reply_to"]["telegram_room_chat_id"] == 0
    assert exact_reply_transport(row) == {}, "its turn keeps this chat's binding and the ordinary quote"
    write_task_result(chain.data, "next-turn", "running", chat_id=42, origin_message_ref=build_owner_message_ref(
        chat_id=42, client_message_id=row["client_message_id"], ts=row["ts"], text=row["text"]))
    send_with_budget(42, "On Windows too.", task_id="next-turn")
    method, form, _mid = chain.calls[-1]
    assert method == "sendMessage" and "reply_to_message_id" not in form  # his latest message: answered unquoted


# --- what his message says besides its words: a forward's origin, a passage, another chat's message, links (#6637) -----

_VERA = {"type": "user", "date": 1_790_000_000, "sender_user": {"id": 7700, "is_bot": False, "first_name": "Vera"}}
one_mirror = pytest.mark.parametrize("owner_bot", ["all"], indirect=True)


@one_mirror
def test_a_forward_reaches_the_host_word_for_word_with_its_origin_and_runs_no_command(owner_bot):
    chain, mid = owner_bot, 60
    before = len(chain.calls)
    for mode in ("full_access", "safe_commands", "strict"):
        for text in ("/menu", "/help", "/language Quenya", "/start 7f3a", "/status", "/restart", "Yes, publish it"):
            row = chain.says(mid := mid + 1, text, mode=mode, forward_origin=_VERA)
            assert (row["text"], row["transport"]["message"]) == (text, {"forward_origin": _VERA}), mode
    assert len(chain.calls) == before, "the bridge answered none of them itself"
    assert "message" not in chain.bus.chat_transport(42), "one message's facts never join the chat's reply route"
    for text in ("/menu", "/help", "/start 7f3a"):  # typed, they are the bridge's own
        assert chain.says(mid := mid + 1, text) is None and len(chain.calls) == (before := before + 1)
    typed = chain.says(mid := mid + 1, "/status", mode="safe_commands")
    assert typed["text"] == "/status" and "message" not in typed["transport"]
    assert chain.says(mid := mid + 1, "/status", mode="strict") is None and len(chain.calls) == before + 1
    assert chain.says(mid + 1, "/panic", mode="strict", forward_origin=_VERA)["text"] == "/panic", "whoever wrote it, it stops"


@one_mirror
def test_a_passage_he_selected_of_a_held_message_is_his_replys_excerpt_and_costs_no_message(owner_bot):
    from ouroboros import dialogue_store
    from ouroboros.chat_references import reply_target
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    send_with_budget(42, "Here is the plan. Print it **twice**.", task_id="main-turn")
    plan = chain.calls[-1][2]
    paragraphs = [["Print ", {"type": "italic", "text": "it"}], {"type": "bold", "text": ["tw", "ice"]}]
    for mid, quote, passage in ((61, {"text": "the plan", "position": 8, "is_manual": True}, "the plan"),
                                (62, {"text": "", "is_manual": True, "rich_texts": paragraphs}, "Print it\ntwice"),
                                (63, {"text": "the plan", "position": 8}, None)):  # Telegram added this one itself
        row = chain.says(mid, "Why?", reply=plan, quote=quote)
        assert row["reply_to"].get("excerpt") == (passage and {"text": passage, "start_utf16": None})
        assert row["reply_to"]["snippet"].startswith("Here is the plan") and "message" not in row["transport"]
    send_with_budget(42, "Restarted after the update.", role="system", system_type="restart_notice")
    row = chain.says(64, "Which update?", reply=chain.calls[-1][2], quote={"text": "the update", "is_manual": True})
    assert (row["text"], row["reply_to"]["role"], row["reply_to"]["excerpt"]["text"]) == ("Which update?", "system", "the update")
    step, target = _mirror_pending(chain, chain.project["chat_id"], stream="progress", text="Checking the harbor logs now.")
    dialogue_store.append(chain.data, "progress", step, idempotent=True)
    plain, picked = (chain.says(mid, "Why?", reply=target, **more)["reply_to"] for mid, more in (
        (65, {}), (66, {"quote": {"text": "harbor logs", "is_manual": True}})))
    assert picked == {**plain, "excerpt": {"text": "harbor logs", "start_utf16": None}}, "the same Reply, with the passage beside it"
    assert reply_target(chain.data, picked, with_source=True)["text"] == step["text"]


@one_mirror
def test_another_chats_message_and_links_behind_words_travel_in_telegrams_own_fields(owner_bot):
    from ouroboros.presence_message_facts import door_message_facts

    chain = owner_bot
    garden = {"id": -1007, "type": "supergroup", "title": "Garden club"}
    row = chain.says(61, "What do you think?", quote={"text": "Publish it?", "position": 0}, external_reply={
        "origin": _VERA, "chat": garden, "message_id": 5, "link_preview_options": {"is_disabled": True}})
    assert row["transport"]["message"] == {"external_reply": {"origin": _VERA, "chat": garden, "message_id": 5},
                                           "quote": {"text": "Publish it?"}} and not row.get("reply_to")
    link = {"type": "text_link", "offset": 10, "length": 4, "url": "https://example.org/plan"}
    early = {**link, "offset": 0, "url": "https://example.org/leaf"}  # begins in the blanks the stored text no longer has
    linked = chain.says(62, "  \U0001f33f see  plan  ", entities=[{"type": "bold", "offset": 5, "length": 3}, link, early])
    facts = door_message_facts(linked)
    assert linked["text"] == "\U0001f33f see  plan" and 'Link behind "plan": "https://example.org/plan"' in facts
    assert 'Link behind "\U0001f33f": "https://example.org/leaf"' in facts
    assert "message" not in chain.says(63, "plan", entities=[{"type": "bold", "offset": 0, "length": 4}])["transport"]


def _mirror_pending(chain, room, *, stream="chat", task="project-root", physical_chat=42, kind="", shown=(), child=False,
                    transport=None, **fields):
    from ouroboros import dialogue_retry

    row = {"ts": "2026-01-01T00:00:00Z", "chat_id": room, "task_id": task,
           "direction": "out", "text": "Delayed note", "role": "assistant", **fields}
    if kind:
        row["type"] = kind
    if stream == "progress":
        row.update(is_progress=True, type="send_message", content=row["text"])
        chain.plugin.merge_settings(chain.api.state_dir, {"TELEGRAM_MIRROR_PROGRESS": "on"})
    frame = {**row, "pending_row": dialogue_retry.pending_key(stream, row),
             "transport": {**_ROOT_ADDRESS, "conversation_id": str(physical_chat)} if transport is None else transport}
    if kind:
        frame["system_type"] = kind
    if shown:
        frame["also_rooms"] = list(shown)
    if child:
        frame["delegation_role"] = "subagent"
    assert frame["pending_row"]
    asyncio.run(chain.plugin._make_outbound(chain.api)(frame))
    method, _form, target = chain.calls[-1]
    assert method == "sendMessage" and target
    return row, target


def test_a_native_reply_to_a_mirrored_letter_status_keeps_the_ordinary_row_source(owner_bot, monkeypatch):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.chat_references import reply_target

    chain, status = owner_bot, "Letter to Sample Peer: done"
    room = chain.project["chat_id"]
    row, target = _mirror_pending(chain, room, stream="progress", role="system", text=status,
        peer_letter_card={"letter_id": "sample-letter", "to": "Sample Peer", "state": "done", "reply": "given",
                          "text": "Separate original words.", "answer": "Separate peer words."})
    saved = dialogue_store.append(chain.data, "progress", row, idempotent=True).row
    reply = chain.says(60, "What does that status mean?", reply=target)
    ref = reply["reply_to"]
    assert (ref["address"], ref["kind"], ref["telegram_room_chat_id"]) == (
        format_address(row_address(saved)), "system", room)
    assert ref["snippet"] == status and "letter_part" not in ref
    quoted = reply_target(chain.data, ref, with_source=True)
    assert quoted["text"] == status and quoted["source_available"] is True
    assert chain.says(60, "What does that status mean?", reply=target) == reply
    [(args, _kwargs)], _source = _dispatch(chain, reply, monkeypatch)
    assert args[0] == room


@pytest.mark.parametrize("stream", ["chat", "progress"])
def test_native_reply_joins_only_the_saved_original_and_keeps_earlier_acceptance(owner_bot, monkeypatch, stream):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address

    chain = owner_bot
    room = chain.project["chat_id"]
    row, target = _mirror_pending(chain, room, stream=stream)
    before = chain.says(60, "Before the original was saved", reply=target)
    assert before["reply_to"]["address"] == "task:project-root"
    assert before["reply_to"]["telegram_room_chat_id"] == room
    [(args, _kwargs)], _source = _dispatch(chain, before, monkeypatch)
    assert args[0] == room, "the fallback opens a fresh Project turn"
    dialogue_store.append(chain.data, stream, {**row, "text": "Another row at the very same time"}, idempotent=True)
    dialogue_store.append(chain.data, stream, row, idempotent=True)
    assert chain.says(60, "Before the original was saved", reply=target) == before
    assert len([msg for msg in chain.queued if msg["client_message_id"] == before["client_message_id"]]) == 1

    after = chain.says(61, "After it was saved", reply=target)
    ref = after["reply_to"]
    assert ref["address"] == format_address(row_address(row)) and ref["snippet"] == row["text"]
    assert ref["telegram_room_chat_id"] == room
    [(args, _kwargs)], _source = _dispatch(chain, after, monkeypatch)
    assert args[0] == room and len(chain.calls) == 1


@pytest.mark.parametrize("owner_bot", ["all"], indirect=True)
def test_pending_zero_room_progress_follows_only_a_proven_project(owner_bot, monkeypatch):
    from ouroboros import dialogue_store, projects_registry
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.task_results import write_task_result

    chain, task = owner_bot, "headless-export"
    room = chain.project["chat_id"]
    write_task_result(chain.data, task, "running", chat_id=0, root_task_id=task)
    row, target = _mirror_pending(chain, 0, stream="progress", task=task, transport={})
    hidden = chain.says(60, "Before placement", reply=target)
    assert hidden is not None and not hidden.get("reply_to")

    projects_registry.bind_task_to_project(chain.data, task, chain.project["id"], origin={"absent": "system"})
    earlier = chain.says(61, "Before the note was saved", reply=target)
    assert earlier["reply_to"]["address"] == f"task:{task}"
    assert earlier["reply_to"]["telegram_room_chat_id"] == room

    dialogue_store.append(chain.data, "progress", {**row, "text": "A different same-time note"}, idempotent=True)
    saved = dialogue_store.append(chain.data, "progress", row, idempotent=True).row
    assert chain.says(61, "Before the note was saved", reply=target) == earlier
    assert chain.says(60, "Before placement", reply=target) == hidden
    later = chain.says(62, "After the note was saved", reply=target)
    assert later["reply_to"]["address"] == format_address(row_address(saved))
    assert later["reply_to"]["snippet"] == "Delayed note"
    assert later["reply_to"]["telegram_room_chat_id"] == room
    assert later["transport"]["reply_project_chat_id"] == room
    turns, _source = _dispatch(chain, earlier, monkeypatch, also=(later,))
    assert [args[0] for args, _kwargs in turns] == [room, room]
    projects_registry.begin_project_deletion(chain.data, chain.project["id"])
    projects_registry.complete_project_deletion(chain.data, chain.project["id"])
    assert chain.says(63, "After retirement", reply=target) is None
    assert chain.calls[-1][1]["reply_to_message_id"] == 63


@pytest.mark.parametrize("owner_bot", ["all"], indirect=True)
@pytest.mark.parametrize("source", ["connector", "named-connector", "transport-only", "active", "retired", "unreadable"])
def test_pending_high_connector_conversation_requires_a_proven_nonproject_room(owner_bot, monkeypatch, source):
    """The real granted inject, command handler and mirror keep provenance even when the write waits."""
    import server
    from starlette.testclient import TestClient

    from ouroboros import dialogue_retry, project_admission, projects_registry
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.gateway.host_service import create_host_service_app
    from supervisor import message_bus, state
    from tests._dialogue import pin_retry_store
    from tests._host_service_shared import _seed_token

    chain = owner_bot
    room = chain.project["chat_id"] if source in ("active", "retired") else 1234
    if source == "transport-only":
        chain.bus.enqueue_local_message("/status", chat_id=room, user_id=7, source="skill:test-connector",
                                       transport={"kind": "messenger", "conversation_id": str(room)})
    else:
        _seed_token(chain.data, skill="test-connector", permissions=["inject_chat"])
        app = create_host_service_app(chain.data, bridge_getter=lambda: chain.bus)
        payload = {"text": "/status", "chat_id": room, "user_id": 7}  # no optional transport
        if source == "named-connector":
            payload["client_message_id"] = "test-command"
        with TestClient(app) as client:
            response = client.post("/chat/inject", headers={"X-Skill-Token": "token"}, json=payload)
        assert response.status_code == 202

    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_a, **_k: None)
    monkeypatch.setattr(state, "status_text", lambda *_a: "Status from another chat")
    monkeypatch.setattr(message_bus, "_BRIDGE", chain.bus)

    def hold_reply(*args, **kwargs):
        with pin_retry_store(chain.data, writer=True):
            message_bus.send_with_budget(*args, **kwargs)

    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 42, "owner_external_id": 7, "owner_external_chat_id": room},
                          send_with_budget=hold_reply, WORKERS={}, PENDING=[], RUNNING={})
    [update] = chain.bus.get_updates(0, timeout=0)
    try:
        server._handle_bridge_update_batch(chain.bus, [update], 0, ctx, [0])
        [event] = [item for _, item in chain.events if item.get("system_type") == "command_reply"]
        key = event["pending_row"]
        assert "row_address" not in event and dialogue_retry.resolve_pending(chain.data, key) is None
        assert event["transport"] == ({"kind": "messenger", "conversation_id": str(room)} if source == "transport-only" else {})
        [(method, form, target)] = chain.calls
        assert (method, form["chat_id"]) == ("sendMessage", "42")
        if source == "retired":
            projects_registry.begin_project_deletion(chain.data, chain.project["id"])
            projects_registry.complete_project_deletion(chain.data, chain.project["id"])

        with monkeypatch.context() as fault:
            if source == "unreadable":
                def unavailable(*_args, **_kwargs):
                    raise OSError("synthetic unreadable registry")

                fault.setattr(project_admission, "reserved_project_for_chat", unavailable)
            before = chain.says(60, "Read that command reply", reply=target)
    finally:
        dialogue_retry.drain()

    if source not in ("connector", "named-connector"):
        assert before is None
        assert chain.calls[-1][1]["reply_to_message_id"] == 60
        return

    assert before is not None and before["chat_id"] == 42 and not before.get("reply_to")
    assert "reply_project_chat_id" not in before["transport"]
    saved = dialogue_retry.resolve_pending(chain.data, key).row
    assert saved["source"] == "skill:test-connector" and saved["type"] == "command_reply"
    assert chain.says(60, "Read that command reply", reply=target) == before
    after = chain.says(61, "Read the saved reply", reply=target)
    assert after["chat_id"] == 42 and after["reply_to"]["telegram_room_chat_id"] == 0
    assert after["reply_to"]["address"] == format_address(row_address(saved))
    assert (after["reply_to"]["role"], after["reply_to"]["snippet"]) == ("system", "Status from another chat")
    assert "reply_project_chat_id" not in after["transport"] and len(chain.calls) == 1


@pytest.mark.parametrize("case", ["wrong_project", "missing_work"])
def test_pending_project_room_is_a_refusal_guard_not_a_routing_address(owner_bot, monkeypatch, case):
    from ouroboros import projects_registry as pr

    chain = owner_bot
    room = chain.project["chat_id"]
    if case == "wrong_project":
        from ouroboros.task_results import write_task_result

        other = pr.create_project(chain.data, "another-room")
        task = "other-work"
        write_task_result(chain.data, task, "running", root_task_id=task, chat_id=1)
        pr.bind_task_to_project(chain.data, task, other["id"], origin={"absent": "system"})
    else:
        task = "missing-work"
    _row, target = _mirror_pending(chain, room, task=task)
    result = chain.says(60, "Read the earlier note", reply=target)
    assert result["reply_to"]["address"] == f"task:{task}"
    assert result["reply_to"]["telegram_room_chat_id"] is None
    started, _source = _dispatch(chain, result, monkeypatch)
    assert not started, "neither Main nor a different live Project may receive the turn"
    method, form, _mid = chain.calls[-1]
    assert (method, form["reply_to_message_id"], form["text"]) == (
        "sendMessage", 60, "Not started: the message or card you replied to is unavailable")


@pytest.mark.parametrize("project_source", [True, False], ids=["project", "physical-telegram-chat"])
def test_pending_reply_with_colliding_chat_ids_uses_the_producers_actual_origin(owner_bot, project_source):
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus

    chain = owner_bot
    room = chain.project["chat_id"]
    chain.plugin.merge_settings(chain.api.state_dir, {"TELEGRAM_CHAT_ID": str(room)})
    transport = {"kind": "telegram", "bot_id": "123", "conversation_id": str(room)}
    opening, _ = message_bus.accept_local_message(
        chain.receiver, chain.data, "A message in the physical Telegram chat", chat_id=room, user_id=room,
        client_message_id=f"tg:123:{room}:51", transport=transport, source="skill:telegram")
    origin = build_owner_message_ref(chat_id=room, client_message_id=opening["client_message_id"],
                                     text=opening["text"], ts=opening["ts"])
    write_task_result(chain.data, "physical-turn", "running", chat_id=room, origin_message_ref=origin)
    _row, target = _mirror_pending(chain, room, task="project-root" if project_source else "physical-turn",
                                   physical_chat=room)
    _receive(chain, _owner(60, "Read the earlier note", chat=room, reply=target))
    reply = chain.accepted[-1].get("reply_to")
    if project_source:
        assert reply["address"] == "task:project-root" and reply["telegram_room_chat_id"] == room
    else:
        assert reply["address"] == "task:physical-turn" and reply["telegram_room_chat_id"] == 0
        # The physical chat number was no proof of a Project; a binding to that same number is.
        from ouroboros import projects_registry as pr

        pr.bind_task_to_project(chain.data, "physical-turn", chain.project["id"], origin={"absent": "system"})
        _receive(chain, _owner(60, "Read the earlier note", chat=room, reply=target))
        assert chain.accepted[-1]["reply_to"] == reply
        _receive(chain, _owner(61, "Read the current note", chat=room, reply=target))
        assert chain.accepted[-1]["reply_to"]["telegram_room_chat_id"] == room


@pytest.mark.parametrize("kind, written, situation", [
    ("main_notice", 1, "active"), ("relay_reply", 42, "active"),
    ("main_notice", 1, "moved"), ("main_notice", 42, "moved"),
    ("main_notice", 1, "retired"),
    ("main_notice", 1, "other-appearance"),
    ("task_not_started", 1, "non-work-receipt"),
])
def test_pending_project_speech_mirrored_to_main_or_telegram_uses_its_proven_work(owner_bot, monkeypatch,
                                                                              kind, written, situation):
    from ouroboros import projects_registry as pr
    from ouroboros.task_results import write_task_result

    chain = owner_bot
    room, task = chain.project["chat_id"], "project-root"
    shown = () if situation == "moved" else (room,)
    if situation == "other-appearance":
        shown = (pr.create_project(chain.data, "other-room")["chat_id"],)
    if situation == "moved":
        task = "moved-work"
        write_task_result(chain.data, task, "running", chat_id=written, origin_message_ref=chain.origin)
    _row, target = _mirror_pending(chain, written, kind=kind, shown=shown, task=task)
    assert chain.state._message_ref(chain.api, "123", 42, target).get("also_rooms", []) == list(shown)
    if situation == "moved":
        pr.bind_task_to_project(chain.data, task, chain.project["id"], origin={"absent": "system"})
    elif situation == "retired":
        pr.begin_project_deletion(chain.data, chain.project["id"])
        pr.complete_project_deletion(chain.data, chain.project["id"])
    row = chain.says(60, "About that note", reply=target)
    if situation in ("retired", "other-appearance"):
        assert row is None
        method, form, _mid = chain.calls[-1]
        assert (method, form["reply_to_message_id"], form["text"]) == (
            "sendMessage", 60, "Not started: the message or card you replied to is unavailable")
    elif situation == "non-work-receipt":
        assert row is not None and not row.get("reply_to")
    else:
        assert row["reply_to"]["address"] == f"task:{task}" and row["reply_to"]["telegram_room_chat_id"] == room
        [(args, _kwargs)], _source = _dispatch(chain, row, monkeypatch)
        assert args[0] == room


@pytest.mark.parametrize("card_index", ["present", "retained", "absent"])
def test_reply_to_a_held_helper_notice_uses_the_card_or_the_owner_message(owner_bot, monkeypatch, card_index):
    chain = owner_bot
    room = chain.project["chat_id"]
    if card_index == "present":
        quoted = _helper_card(chain, "scheduled", "Scheduled helper: check the tables")
    elif card_index == "retained":  # an old copy in the reply map; its helper attribution comes from the host
        quoted = 90
        chain.state._remember_message(chain.api, "123", 42, quoted, {"kind": "work_card", "task_id": "helper"})
    else:
        quoted = 60
    _row, target = _mirror_pending(chain, room, task="helper", kind="proactive_message", child=card_index != "retained")
    row = chain.says(60, "Which tables?", reply=target)
    assert row["reply_to"]["address"] == "task:helper" and row["reply_to"]["telegram_room_chat_id"] == room
    [(args, kwargs)], source = _dispatch(chain, row, monkeypatch)
    assert args[0] == room
    [(method, form, _mid)] = _answer(chain, "held-helper-reply", source, "The orders tables.",
                                    metadata=kwargs["task_metadata"])
    assert (method, form["reply_to_message_id"], form["allow_sending_without_reply"]) == ("sendMessage", quoted, False)


@pytest.mark.parametrize("case", ["retired", "missing_room", "no_producer", "registry_unreadable"])
def test_pending_project_reply_without_a_provable_target_refuses_before_inject(owner_bot, monkeypatch, case):
    from ouroboros import project_admission, projects_registry as pr

    chain = owner_bot
    room = chain.project["chat_id"] + int(case == "missing_room")
    _row, target = _mirror_pending(chain, room, task="" if case == "no_producer" else "project-root")
    if case == "retired":
        pr.begin_project_deletion(chain.data, chain.project["id"])
        pr.complete_project_deletion(chain.data, chain.project["id"])
    if case == "registry_unreadable":
        def unreadable(*_args, **_kwargs):
            raise OSError("synthetic unavailable registry")

        monkeypatch.setattr(project_admission, "reserved_project_for_chat", unreadable)
    assert chain.says(60, "Read the earlier note", reply=target) is None
    method, form, _mid = chain.calls[-1]
    assert len(chain.calls) == 2 and (method, form["reply_to_message_id"], form["text"]) == (
        "sendMessage", 60, "Not started: the message or card you replied to is unavailable")


async def _deliver_reply_batch(chain, cursor_path, *updates, on_group=None, mode="full_access"):
    plugin = chain.plugin
    client = plugin._telegram_client(chain.api)
    cursor = plugin.PollCursor(cursor_path, "https://api.telegram.org", client.bot_id)
    binding = plugin.binding_for(chain.api)
    deferred, _lang = await plugin.handle_poll_batch(
        chain.api, client, updates, cursor, binding, client.generation, "42", 20, mode, "en",
        authorize=plugin._authorized_owner, is_panic=plugin._panic_update, panic_is_current=plugin._panic_is_current,
        on_message=plugin._handle_owner_message, on_callback=plugin._handle_poll_callback, on_group=on_group,
    )
    return deferred, cursor


@pytest.mark.parametrize("fault", ["acceptance-busy", "route-busy", "route-migrating", "source-busy", "source-migrating"])
def test_deferred_reply_keeps_its_observed_silent_source_and_anchor(owner_bot, monkeypatch, fault):
    from threading import get_ident

    from ouroboros import dialogue_retry, dialogue_store, project_admission, store
    from ouroboros.chat_chain import format_address, row_address
    from supervisor import message_bus

    chain = owner_bot
    room = chain.project["chat_id"]
    anchor = _helper_card(chain, "scheduled", "Prepare the report")
    mirror = _quiet(chain)
    row, target = _mirror_pending(chain, room, stream="progress", task="helper", child=True)
    accepted_chat_message, calls = message_bus.accepted_chat_message, []
    loop_thread = get_ident()

    def accepted(*args):
        calls.append(get_ident())
        assert calls[-1] != loop_thread, "an archive lookup must not occupy the extension loop"
        if len(calls) == 1 and fault == "acceptance-busy":
            raise store.StoreBusy("synthetic acceptance lookup", reason="contention")
        return accepted_chat_message(*args)

    def transient(*_args):
        if fault.endswith("-busy"):
            raise store.StoreBusy("synthetic read", reason="contention")
        raise store.StoreMigrating("synthetic import")

    monkeypatch.setattr(message_bus, "accepted_chat_message", accepted)
    update = {"update_id": 60, "message": {**_owner(60, "Read the earlier note", reply=target), "date": 2_000_000_000}}
    path = chain.api.state_dir / "reply_test_cursor.json"  # restart with no prior Telegram cursor
    before, sent = len(chain.accepted), len(chain.calls)
    with monkeypatch.context() as fault_here:
        if fault.startswith("route-"):
            fault_here.setattr(project_admission, "reserved_project_for_chat", transient)
        elif fault.startswith("source-"):
            fault_here.setattr(dialogue_retry, "resolve_pending", transient)
        deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update))
    assert deferred and cursor.offset == 0
    saved = cursor.held_target(update)
    assert saved["pending_source"]["pending_row"] == dialogue_retry.pending_key("progress", row)
    assert saved["card_message_id"] == anchor
    assert len(chain.accepted) == before and len(chain.calls) == sent, "a busy read sends neither a turn nor a refusal"

    dialogue_store.append(chain.data, "progress", row, idempotent=True)
    edited = {**row, "text": "A later note", "content": "A later note"}
    dialogue_store.append(chain.data, "progress", edited, idempotent=True)
    replacement = format_address(row_address(edited))
    asyncio.run(mirror({**edited, "row_address": replacement, "transport": _ROOT_ADDRESS, "delegation_role": "subagent"}))
    assert chain.calls[-1][0] == "editMessageText" and chain.calls[-1][2] == target
    assert chain.state._message_ref(chain.api, "123", 42, target)["row_address"] == replacement
    new_anchor = _helper_card(chain, "running", "Writing the report", fail_edit=True)
    assert new_anchor and new_anchor != anchor

    sent = len(chain.calls)
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update))
    assert not deferred and cursor.offset == 61 and cursor.held_target(update) is None and len(calls) == 2
    assert len(chain.accepted) == before + 1
    result = chain.accepted[-1]
    assert result["reply_to"]["address"] == format_address(row_address(row))
    assert result["reply_to"]["snippet"] == row["text"]
    assert result["transport"]["reply_card_message_id"] == anchor
    assert len([msg for msg in chain.queued if msg["client_message_id"] == "tg:123:42:60"]) == 1
    assert len(chain.calls) == sent
    fresh = chain.says(61, "Read the later note", reply=target)
    assert fresh["reply_to"]["address"] == replacement and fresh["transport"]["reply_card_message_id"] == new_anchor


@pytest.mark.parametrize("saved_original", [False, True], ids=["task-reference", "row-reference"])
def test_first_replay_after_silent_edit_keeps_the_accepted_reply_without_a_cursor(owner_bot, monkeypatch, saved_original):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address

    chain = owner_bot
    anchor = _helper_card(chain, "scheduled", "Prepare the report")
    mirror = _quiet(chain)
    room = chain.project["chat_id"]
    row, target = _mirror_pending(chain, room, stream="progress", task="helper", child=True)
    if saved_original:
        dialogue_store.append(chain.data, "progress", row, idempotent=True)
    path = chain.api.state_dir / "reply_test_cursor.json"
    update = {"update_id": 60, "message": _owner(60, "Read the earlier note", reply=target)}
    inject, submissions = chain.plugin._inject, []

    class InterruptedBeforeCursor(BaseException):
        pass

    async def observe_post(api, payload):
        submissions.append(payload)
        await inject(api, payload)  # the host's write wins before the Telegram poller can record its cursor
        if len(submissions) == 1:
            raise InterruptedBeforeCursor()

    monkeypatch.setattr(chain.plugin, "_inject", observe_post)
    with pytest.raises(InterruptedBeforeCursor):
        asyncio.run(_deliver_reply_batch(chain, path, update))
    first = chain.accepted[-1]
    assert first["reply_to"]["address"] == (format_address(row_address(row)) if saved_original else "task:helper")
    assert first["reply_to"]["telegram_room_chat_id"] == room

    edited = {**row, "text": "A later note", "content": "A later note"}
    dialogue_store.append(chain.data, "progress", edited, idempotent=True)
    replacement = format_address(row_address(edited))
    asyncio.run(mirror({**edited, "row_address": replacement, "transport": _ROOT_ADDRESS, "delegation_role": "subagent"}))
    assert chain.calls[-1][0] == "editMessageText" and chain.calls[-1][2] == target
    assert chain.state._message_ref(chain.api, "123", 42, target)["row_address"] == replacement
    new_anchor = _helper_card(chain, "running", "Writing the report", fail_edit=True)
    assert new_anchor and new_anchor != anchor and not path.exists()

    sent = len(chain.calls)
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update))  # first replay sees B already saved
    assert not deferred and cursor.offset == 61 and len(chain.calls) == sent
    assert chain.accepted[-1] == first and len(submissions) == 2
    assert submissions[1]["reply_to"] == submissions[0]["reply_to"]
    assert [post["transport"]["reply_card_message_id"] for post in submissions] == [anchor, anchor]
    assert len([msg for msg in chain.queued if msg["client_message_id"] == "tg:123:42:60"]) == 1
    fresh = chain.says(61, "Read the later note", reply=target)
    assert fresh["reply_to"]["address"] == replacement and fresh["transport"]["reply_card_message_id"] == new_anchor


@pytest.mark.parametrize("new_bot", ["123", "456"], ids=["rotate-same-bot", "replace-bot"])
def test_token_rotation_after_resolving_the_only_update_keeps_its_reply_only_for_the_same_bot(
        owner_bot, monkeypatch, new_bot):
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address

    chain = owner_bot
    plugin = chain.plugin
    anchor = _helper_card(chain, "scheduled", "Prepare the report")
    mirror = _quiet(chain)
    row, target = _mirror_pending(chain, chain.project["chat_id"], stream="progress", task="helper", child=True)
    dialogue_store.append(chain.data, "progress", row, idempotent=True)
    original = format_address(row_address(row))
    path = chain.api.state_dir / "reply_test_cursor.json"
    update = {"update_id": 60, "message": _owner(60, "Read the earlier note", reply=target)}
    read_target, binding = plugin._reply_target, plugin.binding_for(chain.api)

    def read_and_rotate(*args, **kwargs):
        selected = read_target(*args, **kwargs)
        monkeypatch.setattr(chain.api, "get_settings", lambda _keys: {"TELEGRAM_BOT_TOKEN": f"{new_bot}:rotated-test"})
        assert binding.read_now(chain.api)
        return selected

    before, sent = len(chain.accepted), len(chain.calls)
    with monkeypatch.context() as fault:
        fault.setattr(plugin, "_reply_target", read_and_rotate)
        deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update))
    assert deferred and cursor.offset == 0 and path.exists()
    assert len(chain.accepted) == before and len(chain.calls) == sent
    held = cursor.held_target(update)
    assert held["address"].startswith(original) and held["card_message_id"] == anchor

    edited = {**row, "text": "A later note", "content": "A later note"}
    dialogue_store.append(chain.data, "progress", edited, idempotent=True)
    replacement = format_address(row_address(edited))
    if new_bot == "123":
        asyncio.run(mirror({**edited, "row_address": replacement, "transport": _ROOT_ADDRESS, "delegation_role": "subagent"}))
        assert chain.calls[-1][0] == "editMessageText" and chain.calls[-1][2] == target
    else:
        # A different bot can reuse the same Telegram message number, with its own source and no old anchor.
        chain.state._remember_message(chain.api, new_bot, 42, target, {"row_address": replacement, "progress": True})
    restored = plugin.PollCursor(path, cursor.base, new_bot)
    assert restored.held_target(update) == (held if new_bot == "123" else None)
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update))
    assert not deferred and cursor.offset == 61 and cursor.held_target(update) is None
    assert len(chain.accepted) == before + 1
    result = chain.accepted[-1]
    assert result["client_message_id"] == f"tg:{new_bot}:42:60"
    assert result["reply_to"]["address"] == (original if new_bot == "123" else replacement)
    assert result["transport"].get("reply_card_message_id") == (anchor if new_bot == "123" else None)


@pytest.mark.parametrize("known_work", [False, True])
def test_mirror_all_small_written_room_is_not_a_project_constraint(owner_bot, known_work):
    from ouroboros.dialogue_retry import pending_key
    from ouroboros.task_results import write_task_result

    chain = owner_bot
    chain.plugin.merge_settings(chain.api.state_dir, {"TELEGRAM_MIRROR_MODE": "all"})
    task = "local-small-room-work" if known_work else "unproved-work"
    if known_work:
        write_task_result(chain.data, task, "running", chat_id=23)
    row = {"ts": "2026-01-01T00:00:00Z", "chat_id": 23, "task_id": task, "direction": "system",
           "type": "command_reply", "text": "Status from another chat", "role": "system"}
    asyncio.run(chain.plugin._make_outbound(chain.api)({**row, "pending_row": pending_key("chat", row)}))
    [(method, form, target)] = chain.calls
    assert (method, form["chat_id"]) == ("sendMessage", "42")
    reply = chain.says(61, "Tell me more", reply=target)
    assert reply is not None and reply["chat_id"] == 42 and len(chain.calls) == 1
    assert "reply_project_chat_id" not in reply["transport"]
    if known_work:
        assert reply["reply_to"]["address"] == f"task:{task}" and reply["reply_to"]["telegram_room_chat_id"] == 0
    else:
        assert not reply.get("reply_to")


@pytest.mark.parametrize("text, mode, fault, permitted", [
    ("/status", "safe", "retired", True), ("/bg stop", "full_access", "retired", True),
    ("/bg stop", "full_access", "busy", True), ("/status", "strict", "retired", False),
    ("/status", "safe", "source-busy", True), ("/bg stop", "full_access", "source-migrating", True),
    ("/bg stop", "safe", "retired", False), ("/some_app_command", "full_access", "retired", False),
])
def test_global_control_replies_follow_command_mode_without_an_unproved_project(owner_bot, monkeypatch,
                                                                                 text, mode, fault, permitted):
    from ouroboros import dialogue_retry, project_admission, projects_registry as pr, store

    chain = owner_bot
    _row, target = _mirror_pending(chain, chain.project["chat_id"])
    if fault == "retired":
        pr.begin_project_deletion(chain.data, chain.project["id"])
        pr.complete_project_deletion(chain.data, chain.project["id"])
    elif fault.startswith("source-"):
        def source_wait(*_args):
            if fault == "source-busy":
                raise store.StoreBusy("synthetic source read", reason="contention")
            raise store.StoreMigrating("synthetic source import")

        monkeypatch.setattr(dialogue_retry, "resolve_pending", source_wait)
    else:
        reserve = project_admission.reserved_project_for_chat
        route_reads = []

        def busy(*args, **kwargs):
            route_reads.append(True)
            if len(route_reads) == 1:
                raise store.StoreBusy("synthetic routing read", reason="contention")
            return reserve(*args, **kwargs)

        monkeypatch.setattr(project_admission, "reserved_project_for_chat", busy)
    update = {"update_id": 60, "message": {**_owner(60, text, reply=target), "date": 2_000_000_000}}
    path = chain.api.state_dir / "reply_test_cursor.json"
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, update, mode=mode))
    assert not deferred and cursor.offset == 61 and cursor.held_target(update) is None
    if permitted:
        assert [row["text"] for row in chain.queued] == ["Plan the export as a project", text]
        assert len(chain.calls) == 1 and not chain.accepted[-1].get("reply_to")
        assert "reply_project_chat_id" not in chain.accepted[-1]["transport"]
        if fault == "busy":
            assert route_reads
    else:
        assert len(chain.queued) == 1 and len(chain.calls) == 2
        notice = {"strict": "slash_blocked_strict", "safe": "slash_blocked_mode",
                  "full_access": "reply_target_unavailable"}[mode]
        # The client sends Telegram HTML, so `/menu` in the notice arrives as <code>/menu</code>.
        assert chain.calls[-1][1]["text"] == chain.plugin.markdown_to_telegram_html(
            chain.plugin._LOCALIZED_TEXTS["en"][notice])


@pytest.mark.parametrize("hard_exit", [False, True], ids=["cursor-saved", "exit-before-cursor-save"])
def test_received_owner_panic_waits_for_nothing_and_what_stood_before_it_starts_nothing(owner_bot, monkeypatch, hard_exit):
    from supervisor import message_bus

    chain = owner_bot
    _row, target = _mirror_pending(chain, 1)
    post, sent, spooled, logged_before_panic = chain.plugin._inject, [], [], []
    path = chain.api.state_dir / "reply_test_cursor.json"
    when = 2_000_000_000
    monkeypatch.setattr(chain.plugin, "_POLL_GENERATION_STARTED", when)

    class ImmediateExit(BaseException):
        pass

    async def inject(api, payload):
        sent.append(payload["text"])
        if payload["text"] == "/panic":
            logged_before_panic.append(list(chain.api.logs))  # asserted outside the batch, which absorbs failures
            assert not path.exists(), "Panic runs before any cursor write"
            assert not spooled and len(chain.calls) == 1, "Panic waits for neither the group writer nor a Bot API reply"
            if hard_exit:
                raise ImmediateExit
        else:
            await post(api, payload)

    lookup = message_bus.accepted_chat_message

    def accepted(*args):
        assert sent[1:], "neither the stop nor what it overtook asks the store"
        return lookup(*args)

    monkeypatch.setattr(chain.plugin, "_inject", inject)
    monkeypatch.setattr(message_bus, "accepted_chat_message", accepted)
    starting_caption = _owner(62, "", reply=target)
    starting_caption.update(caption="  /BG@fixturebot 1  ", document={"file_id": "unused"})
    messages = [_owner(59, "/bg start", reply=target), _owner(60, "Read the earlier note", reply=target),
                _owner(61, "/bg on"), starting_caption, _owner(63, "/evolve on"), _owner(64, "/review advice"),
                _owner(65, "/restart"), _owner(66, "/panic", reply=target)]

    def update(msg, date):
        return {"update_id": msg["message_id"], "message": {**msg, "date": date}}

    async def on_group(row):
        spooled.append(row["update_id"])

    group = {**_owner(58, "A group message"), "chat": {"id": -1001500, "type": "supergroup"}}
    batch = [update(msg, when) for msg in (group, *messages)]
    chain.api.logs.clear()
    with pytest.raises(ImmediateExit if hard_exit else chain.plugin.HostStopping):
        asyncio.run(_deliver_reply_batch(chain, path, *batch, on_group=on_group))
    assert sent == ["/panic"] and logged_before_panic == [[]] and len(chain.calls) == 1
    if hard_exit:  # the process ended before the answer: no file says what became of the Panic
        path.unlink()
        monkeypatch.setattr(chain.plugin, "_POLL_GENERATION_STARTED", when + 1)
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, *batch, on_group=on_group))
    assert not deferred and sent == ["/panic"] and cursor.offset == 67 and spooled == [58]
    words = chain.plugin._LOCALIZED_TEXTS["en"]
    assert [(form.get("reply_to_message_id"), form["text"]) for _method, form, _mid in chain.calls[1:]] == [
        (66, words["before_panic"]), *([(None, words["panic_earlier"])] if hard_exit else [])]
    asyncio.run(_deliver_reply_batch(chain, path, update(_owner(67, "/bg start"), when + 1)))
    assert sent[-1] == "/bg start"  # a later explicit Start still enters the host normally


def test_other_senders_and_groups_cannot_retire_an_owner_control(owner_bot):
    chain = owner_bot
    when = 2_000_000_000
    messages = [_owner(59, "/bg on"),
                {**_owner(60, "/panic"), "chat": {"id": -1001500, "type": "supergroup"}},
                _owner(61, "/panic", chat=900), {**_owner(62, "/panic"), "from": {"id": "invalid"}}]
    batch = [{"update_id": msg["message_id"], "message": {**msg, "date": when}} for msg in messages]
    spooled = []

    async def on_group(row):
        spooled.append(row["update_id"])

    path = chain.api.state_dir / "reply_test_cursor.json"
    deferred, cursor = asyncio.run(_deliver_reply_batch(chain, path, *batch, on_group=on_group))
    assert not deferred and cursor.offset == 63 and spooled == [60]
    assert [row["text"] for row in chain.queued] == ["Plan the export as a project", "/bg on"]
    assert not chain.calls


# --- where a turn's deliveries go: the proven address of the owner message behind them --------------------------

def _began_with(chain, client_message_id, transport):
    """The Project root now began with this owner message, as the bundled bridge's /chat/inject accepted it."""
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.task_results import write_task_result
    from supervisor import message_bus

    row, _ = message_bus.accept_local_message(
        chain.receiver, chain.data, "Plan the import as a project", chat_id=42, user_id=42, source="skill:telegram",
        sender_label="Telegram (Owner)", transport=transport, client_message_id=client_message_id)
    origin = build_owner_message_ref(chat_id=42, client_message_id=client_message_id, ts=row["ts"], text=row["text"])
    write_task_result(chain.data, "project-root", "running", root_task_id="project-root", chat_id=1,
                      origin_message_ref=origin)


@pytest.mark.parametrize("opening, bot_fact", [
    ("tg:123:42:41", {"bot_id": "123"}),  # this bot took it
    ("tg:999:42:41", {"bot_id": "999"}),  # another bot took it: only that bot carries the pair
    ("tg:123:42:41", {}),                 # accepted before the bridge sent its bot: the bot-qualified id proves it
    ("tg:42:41", {}),                     # a botless id proves no bot, and none is guessed
])
def test_a_helpers_pair_goes_only_through_the_bot_and_chat_that_took_its_works_first_message(owner_bot, opening,
                                                                                           bot_fact):
    chain = owner_bot
    _began_with(chain, opening, {"kind": "telegram", "conversation_id": "42", "sender_label": "Telegram (Owner)",
                                 **bot_fact})
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    bot = opening.split(":")[1] if opening.count(":") == 3 else ""
    assert _sent_card(chain)["transport"] == ({**_ROOT_ADDRESS, "bot_id": bot} if bot else {})
    # The common mirror delivers it as before the address existed; Telegram-only carries it only where it was asked.
    assert bool(card) is (chain.mode == "all" or bot == "123")


@pytest.mark.parametrize("pressed, quoted", [
    ("old_card", 90),       # a card saved before this version and no longer in the card index: that very card
    ("notice", 90),         # a notice about its helper: the helper's card, however old its record
    ("old_notice", 90),     # a notice saved before it named its helper, its card gone from the index: that card
    ("lonely_notice", 66),  # no card of that helper is known any more: his own message, nothing guessed
    ("root_row", 66),       # the root's own row beside the root's completion card: no helper, the owner's message
])
def test_a_reply_to_an_old_card_or_its_notice_is_answered_on_what_the_maps_still_hold(owner_bot, monkeypatch,
                                                                                    pressed, quoted):
    chain = owner_bot
    room = chain.project["chat_id"]
    work = "project-root" if pressed == "root_row" else "helper"
    if pressed != "lonely_notice":  # the record shape the bridge saved for a card before 1.4.18
        chain.state._remember_message(chain.api, "123", 42, 90, {
            "row_address": "", "chat_id": room, "task_id": work, "kind": "work_card", "reply_to": "",
            "native_reply_id": 0})
    chain.state._remember_message(chain.api, "123", 42, 91, {
        "row_address": "", "chat_id": room, "task_id": work, "kind": "terminal_incident", "reply_to": "",
        "native_reply_id": 0, **({"child_task_id": work} if pressed in ("notice", "lonely_notice") else {})})
    row = chain.says(66, "What happened there?", reply=90 if pressed == "old_card" else 91)
    assert row["reply_to"]["address"] == f"task:{work}" and row["reply_to"]["telegram_room_chat_id"] == room
    [(args, kwargs)], source = _dispatch(chain, row, monkeypatch)
    assert args[0] == room
    [(sent, form, _mid)] = _answer(chain, f"turn-{pressed}", source, "It stopped on the tables.",
                                   metadata=kwargs["task_metadata"])
    assert (sent, form["reply_to_message_id"], form["allow_sending_without_reply"]) == ("sendMessage", quoted, False)


@pytest.mark.parametrize("turn", ["live", "saved"])
def test_an_exact_replys_turn_takes_its_own_address_first_and_leaves_the_rooms_binding(owner_bot, monkeypatch, turn):
    from ouroboros.event_bus import CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ
    from ouroboros.owner_quiz import record_asked
    from ouroboros.task_results import write_task_result
    from supervisor import queue
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    room = chain.project["chat_id"]
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    bound = {"kind": "slack", "conversation_id": "C1"}  # another connector's binding of the Project room
    chain.bus.activate_update_transport({"chat_id": room, "transport": bound})
    row = chain.says(67, "Which tables?", reply=card)
    [(args, kwargs)], source = _dispatch(chain, row, monkeypatch)
    assert args[0] == room
    task_id, begun = f"turn-{turn}", dict(kwargs["task_metadata"])  # the turn carries its address from its start
    if turn == "live":
        queue.RUNNING[task_id] = {"task": {"id": task_id, "origin_message_ref": source, "metadata": begun}}
    else:  # after a restart: its stored result keeps what it began with
        write_task_result(chain.data, task_id, "completed", chat_id=room, origin_message_ref=source, metadata=begun)
    before, published = len(chain.calls), len(chain.events)
    origin = {"progress_meta": {"origin_message_ref": source}} if turn == "live" else {}  # the live turn's own frame
    send_with_budget(room, "The orders tables.", task_id=task_id, **origin)
    chain.bus.send_photo(room, b"\x89PNG\r\n\x1a\n" + b"0" * 16, caption="the tables", task_id=task_id)
    if turn == "live":
        record_asked(chain.data, task_id, quiz_id="q1", question="Orders or users?", options=["Orders", "Users"],
                     assumption="orders meanwhile")
        assert chain.bus.send_quiz(room, "q1", "Orders or users?", [{"label": "Orders"}, {"label": "Users"}],
                                   assumption="orders meanwhile", task_id=task_id)[0]
    exact = {**_ROOT_ADDRESS, "host_address": "reply",
             "exact_reply": {"owner_message_id": 67, "card_message_id": card, "child_task_id": "helper"}}
    sent = {topic: event["transport"] for topic, event in chain.events[published:]
            if topic in (CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ)}
    assert sent == {CHAT_OUTBOUND: exact, CHAT_PHOTO: exact, **({CHAT_QUIZ: exact} if turn == "live" else {})}
    assert chain.bus.chat_transport(room) == bound, "the room keeps its own binding"
    method, form, _mid = chain.calls[before]
    assert (method, form["reply_to_message_id"], form["allow_sending_without_reply"]) == ("sendMessage", card, False)


@pytest.mark.parametrize("route", ["exact", "late", "explicit", "absent"])
def test_a_required_answer_preserves_its_reply_destination_through_an_unreadable_route(owner_bot, monkeypatch, route):
    from ouroboros import dialogue_store, store, task_results, task_store
    from ouroboros.event_bus import CHAT_OUTBOUND
    from ouroboros.owner_quiz import record_answered, record_asked
    from ouroboros.task_results import write_task_result
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    room, tid = chain.project["chat_id"], "saved-turn"
    slack = {"kind": "slack", "conversation_id": "C1"}
    chain.bus.activate_update_transport({"chat_id": room, "transport": slack})
    if route == "late":
        asker = "earlier-ask"
        record_asked(chain.data, asker, quiz_id="q", question="Which columns?", options=["A", "B"], assumption="A")
        record_answered(chain.data, asker, quiz_id="q", option_index=0, request_id="late-accepted",
                        answer_source="skill:telegram", answer_surface=_ROOT_ADDRESS)
        metadata = {"late_answer": {"task_id": asker, "quiz_id": "q"}}  # old turn without a snapshot
        exact = {**_ROOT_ADDRESS, "host_address": "reply"}
    elif route != "absent":
        card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check tables")
        [(_, kwargs)], _source = _dispatch(chain, chain.says(67, "Which tables?", reply=card), monkeypatch)
        metadata = kwargs["task_metadata"]
        exact = metadata["exact_reply_transport"]
    else:
        metadata = {}
    write_task_result(chain.data, tid, "completed", metadata=metadata, chat_id=room)
    outbound = {"delivery_id": "final:saved-turn:result", "_is_direct_chat": True}
    if route == "explicit":
        outbound["transport"] = slack
    read_document = task_store.read_document
    blocked_id = asker if route == "late" else tid
    blocked = route != "absent"

    def read_with_busy_route(root, task_id, **kwargs):
        if blocked and task_id == blocked_id:
            raise store.StoreBusy("the saved turn route is temporarily unreadable", reason="contention")
        return read_document(root, task_id, **kwargs)

    monkeypatch.setattr(task_store, "read_document", read_with_busy_route)
    monkeypatch.setattr(task_results, "read_document", read_with_busy_route)
    prior = len(chain.events), len(chain.calls), sum(1 for _ in dialogue_store.iter_rows(chain.data, "chat"))
    if route in ("exact", "late"):
        with pytest.raises(store.StoreBusy) as refusal:
            send_with_budget(room, "The orders tables.", task_id=tid, progress_meta=outbound, require_write=True)
        assert refusal.value.before_room_send is True
        assert (len(chain.events), len(chain.calls), sum(1 for _ in dialogue_store.iter_rows(chain.data, "chat"))) == prior
        blocked = False
    send_with_budget(room, "The orders tables.", task_id=tid, progress_meta=outbound, require_write=True)
    [sent] = [evt for topic, evt in chain.events[prior[0]:] if topic == CHAT_OUTBOUND]
    assert sent["transport"] == (exact if route in ("exact", "late") else slack)
    assert sum(1 for _ in dialogue_store.iter_rows(chain.data, "chat")) == prior[2] + 1
    assert chain.bus.chat_transport(room) == slack


@pytest.mark.parametrize("root_state", ["live", "saved"])
def test_d8_helper_uses_its_project_reply_roots_telegram_destination(owner_bot, monkeypatch, root_state):
    from ouroboros.event_bus import CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ
    from ouroboros.owner_quiz import record_asked
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    room = chain.project["chat_id"]
    slack = {"kind": "slack", "conversation_id": "C1"}
    chain.bus.activate_update_transport({"chat_id": room, "transport": slack})
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    [(_, kwargs)], source = _dispatch(chain, chain.says(67, "Which tables?", reply=card), monkeypatch)
    metadata = dict(kwargs["task_metadata"])
    if root_state == "live":
        queue.RUNNING["reply-parent"] = {"task": {"id": "reply-parent", "metadata": metadata, "chat_id": room}}
    else:
        write_task_result(chain.data, "reply-parent", "completed", chat_id=room,
                          origin_message_ref=source, metadata=metadata)
    write_task_result(chain.data, "reply-child", "running", chat_id=room, delegation_role="subagent",
                      root_task_id="reply-parent", parent_task_id="reply-parent")

    chain.plugin.merge_settings(Path(chain.api.get_state_dir()), {"TELEGRAM_MIRROR_PROGRESS": "on"})
    start, sent_before = len(chain.events), len(chain.calls)
    send_with_budget(room, "Reading the cells.", is_progress=True, task_id="reply-child")
    meta = subagent_message_meta(load_task_result(chain.data, "reply-child"), task_id="reply-child", event="scheduled")
    send_with_budget(room, "🗓️ Scheduled subagent reply-child (reader): read cells", is_progress=True,
                     task_id="reply-child", progress_meta=meta)
    chain.bus.send_photo(room, b"\x89PNG\r\n\x1a\n" + b"0" * 16, caption="the cells", task_id="reply-child")
    record_asked(chain.data, "reply-child", quiz_id="q-child", question="Which columns?", options=["A", "B"],
                 assumption="A meanwhile")
    assert chain.bus.send_quiz(room, "q-child", "Which columns?", [{"label": "A"}, {"label": "B"}],
                               assumption="A meanwhile", task_id="reply-child")[0]
    events = [(topic, event) for topic, event in chain.events[start:] if topic in (CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ)]
    assert [topic for topic, _event in events] == [CHAT_OUTBOUND, CHAT_OUTBOUND, CHAT_PHOTO, CHAT_QUIZ]
    bare = {**_ROOT_ADDRESS, "host_address": "reply"}
    for topic, event in events:
        destination = event["transport"]
        assert destination.get("telegram_root", destination) == bare
        if topic == CHAT_PHOTO:
            asyncio.run(chain.plugin._make_photo(chain.api)(event))
        elif topic == CHAT_QUIZ:
            asyncio.run(chain.plugin._make_quiz(chain.api)(event))
    sent = chain.calls[sent_before:]
    assert [method for method, _form, _mid in sent] == ["sendMessage", "sendMessage", "sendPhoto", "sendMessage"]
    assert all(form["chat_id"] == "42" and "reply_to_message_id" not in form for _method, form, _mid in sent)
    assert chain.bus.chat_transport(room) == slack


def test_long_quiz_keeps_answer_door_and_earlier_parts_carry_references(owner_bot, monkeypatch):
    """The question as the bus publishes it (``LocalChatBridge.send_quiz``): every part names its stored row, so a
    Reply to an earlier part quotes the question as an ordinary reference here (its card is the answer's door),
    and a Reply to the keyboard message is its answer."""
    from ouroboros.event_bus import CHAT_QUIZ
    from ouroboros.owner_quiz import record_asked

    chain = owner_bot
    room = chain.project["chat_id"]
    chain.bus.activate_update_transport({"chat_id": room, "transport": {"kind": "telegram", "conversation_id": "42"}})
    question = "Long question " * 900
    record_asked(chain.data, "project-root", quiz_id="q-long", question=question, options=["A", "B"],
                 assumption="A meanwhile")
    assert chain.bus.send_quiz(room, "q-long", question, [{"label": "A"}, {"label": "B"}], assumption="A meanwhile",
                               task_id="project-root")[0]
    [event] = [event for topic, event in chain.events if topic == CHAT_QUIZ]
    assert event["row_address"].startswith(f"row:{room}@"), "the publication names its stored row"
    before = len(chain.calls)
    asyncio.run(chain.plugin._make_quiz(chain.api)(event))
    sent = chain.calls[before:]
    assert len(sent) > 2
    quiz, heading = chain.plugin.telegram_quiz, chain.plugin.origin_label(event, "en") + "\n"
    explained = []
    for method, form, _mid in sent:  # every part: this chat, its heading once, within Telegram's UTF-16 limit
        assert method == "sendMessage" and form["chat_id"] == "42"
        assert form["text"].startswith(heading) and form["text"].count(heading) == 1
        assert chain.plugin._u16len(form["text"]) <= 4096
        if "reply_markup" not in form:
            explained.append(form["text"][len(heading):])
    expected = quiz.render_quiz_text(question, ["A", "B"], "", "A meanwhile")
    assert "".join("".join(part.split()) for part in explained) == "".join(expected.split()), "the whole text"
    assert sent[-1][1]["text"] == heading + "1. A\n2. B\n" + quiz.hint("en") and "reply_markup" in sent[-1][1]
    parts = [mid for _method, _form, mid in sent]
    assert quiz.quiz_for_message(chain.api, "123", 42, parts[-1])["text"] == heading + "1. A\n2. B"
    assert {chain.state._reply_reference(chain.api, "123", 42, mid) for mid in parts} == {event["row_address"]}
    row = chain.says(70, "Please explain", reply=parts[0])
    assert row["reply_to"]["address"] == event["row_address"] and row["reply_to"]["kind"] == "question"
    assert row["reply_to"]["telegram_room_chat_id"] == 0, "an earlier part is this chat's ordinary reference"
    posts = []

    async def post(_api, path, payload):
        posts.append((path, payload))
        return 200, {"ok": True}

    monkeypatch.setattr(chain.plugin, "_host_post", post)
    assert chain.says(71, "B", reply=parts[-1]) is None, "the keyboard message's Reply is its answer, no turn"
    assert [(path, payload["decision_id"], payload["comment"]) for path, payload in posts] == [
        ("/chat/decision", "quiz:project-root:q-long", "B")]


@pytest.mark.parametrize("explicit", [False, True], ids=["reply-address", "explicit-transport"])
def test_an_exact_replys_progress_goes_where_its_answer_does_without_its_anchor(owner_bot, monkeypatch, explicit):
    """Its room is another connector's: the turn's progress still reaches the phone through the bot and chat that took
    the Reply, as a progress note (no strict anchor, so Silent mode's replacement and the progress toggle hold)."""
    from ouroboros.event_bus import CHAT_OUTBOUND
    from supervisor import queue
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    room = chain.project["chat_id"]
    chain.plugin.merge_settings(Path(chain.api.get_state_dir()), {"TELEGRAM_MIRROR_PROGRESS": "on"})
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    row = chain.says(68, "How far is it?", reply=card)
    [(_args, kwargs)], source = _dispatch(chain, row, monkeypatch)
    queue.RUNNING["turn-progress"] = {"task": {"id": "turn-progress", "origin_message_ref": source,
                                               "metadata": dict(kwargs["task_metadata"])}}
    chain.bus.activate_update_transport({"chat_id": room, "transport": {"kind": "slack", "conversation_id": "C1"}})
    before, published = len(chain.calls), len(chain.events)
    bare = {**_ROOT_ADDRESS, "host_address": "reply"}
    other = {**bare, "bot_id": "999"}
    send_with_budget(room, "Reading the orders table.", is_progress=True, task_id="turn-progress",
                     progress_meta={"transport": other} if explicit else {})
    [event] = [event for topic, event in chain.events[published:] if topic == CHAT_OUTBOUND]
    assert event["transport"] == (other if explicit else bare), "explicit transport, else its bot and chat without the anchor"
    if explicit:
        assert chain.calls[before:] == []  # this bot was not addressed, even in all-mirror mode
        return
    [(method, form, _mid)] = chain.calls[before:]
    assert (method, form["chat_id"], "reply_to_message_id" in form) == ("sendMessage", "42", False)


def test_a_promoted_replys_retried_delegated_progress_keeps_its_bot_and_chat_after_stop(owner_bot, monkeypatch):
    import time

    from ouroboros import delegate_feed, server_liveness, store, store_bindings, task_results
    from ouroboros.event_bus import CHAT_OUTBOUND
    from supervisor import events_chat_delivery, message_bus, queue, workers
    from supervisor.event_observation import ObservedEventQueue

    chain, tid = owner_bot, "promoted-progress"
    room = chain.project["chat_id"]
    card = _helper_card(chain, "scheduled", "Scheduled subagent helper: compare tables")
    [(_, kwargs)], source = _dispatch(chain, chain.says(70, "Continue as work here", reply=card), monkeypatch)
    # Managed roots promoted from this owner turn keep its address under metadata (worker_promotion); no live inline
    # carrier, no subagent card route, and a different room binding must never stand in for the exact Reply's address.
    facts = {"chat_id": room, "root_task_id": tid, "origin_message_ref": source,
             "metadata": dict(kwargs["task_metadata"])}
    task_results.write_task_result(chain.data, tid, "running", **facts)
    queue.RUNNING[tid] = {"task": {"id": tid, **facts}}
    slack = {"kind": "slack", "conversation_id": "C1"}
    chain.bus.activate_update_transport({"chat_id": room, "transport": slack})
    chain.plugin.merge_settings(Path(chain.api.get_state_dir()), {"TELEGRAM_MIRROR_PROGRESS": "on"})
    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda *_a, **_kw: bus)
    monkeypatch.setattr(delegate_feed, "_bus", lambda: bus)
    monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
    ctx = SimpleNamespace(DRIVE_ROOT=chain.data, RUNNING=queue.RUNNING, send_with_budget=message_bus.send_with_budget,
                          append_jsonl=lambda *_a, **_kw: pytest.fail("delivery raised"))
    delegate_feed.publisher(tid, delegate_feed.live_tasks([tid])[tid])("Comparing.", delegated_activity={
        "v": 1, "task_id": tid, "run_id": "run-promoted", "after_seq": 0, "through_seq": 2, "gaps": [],
        "source": {"kind": "run_events", "read_through": 2}, "parts": [{"kind": "message", "text": "Comparing."}]})

    sent, seen = len(chain.calls), len(chain.events)
    read_bindings, waits = store_bindings._current, []

    def busy(*args, **kwargs):
        waits.append(store.bounded_wait(1))
        if len(waits) == 1:
            raise store.StoreBusy("database is locked", reason="contention")
        assert len(chain.events) == seen and len(chain.calls) == sent
        queue.RUNNING.pop(tid)
        task_results.write_task_result(chain.data, tid, "cancelled", result="Stopped.")
        return read_bindings(*args, **kwargs)

    monkeypatch.setattr(store_bindings, "_current", busy)
    real, reads = task_results.load_task_result, []

    def read(root, task_id, **kwargs):
        reads.append((task_id, kwargs.get("strict")))
        return real(root, task_id, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", read)
    server_liveness.drain_worker_events(bus, ctx, [time.monotonic(), {}, time.thread_time(), None],
                                        on_restart=lambda *_: pytest.fail("no restart here"))
    assert bus.qsize() == 0 and waits == [0, 0.25] and reads == [(tid, True)], "one saved turn supplies audience and destination"
    [(topic, event)] = chain.events[seen:]
    assert (topic, event["chat_id"], event["role"], event["transport"]) == (
        CHAT_OUTBOUND, room, "system", {**_ROOT_ADDRESS, "host_address": "reply"})
    assert event["delegated_activity"]["task_id"] == tid and chain.bus.chat_transport(room) == slack
    [(method, form, _mid)] = chain.calls[sent:]
    assert (method, form["chat_id"], "reply_to_message_id" in form) == ("sendMessage", "42", False)


def test_a_helpers_card_reaches_the_phone_beside_another_connectors_binding_of_its_room(owner_bot):
    chain = owner_bot
    room = chain.project["chat_id"]
    slack = {"kind": "slack", "conversation_id": "C1"}
    chain.bus.activate_update_transport({"chat_id": room, "transport": slack})
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    assert _sent_card(chain)["transport"] == {**slack, "telegram_root": _ROOT_ADDRESS}, "the binding keeps its card"
    assert card and chain.calls[-1][1]["chat_id"] == "42", "and the phone gets it where the work's first message was"
    assert chain.bus.chat_transport(room) == slack


def test_delegated_activity_keeps_the_room_binding_and_parallel_phone_address(owner_bot):
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.task_results import load_task_result
    from supervisor.message_bus import send_with_budget

    chain = owner_bot
    room = chain.project["chat_id"]
    slack = {"kind": "slack", "conversation_id": "C1"}
    chain.bus.activate_update_transport({"chat_id": room, "transport": slack})
    meta = subagent_message_meta(load_task_result(chain.data, "helper"), task_id="helper", event="progress")
    meta["delegated_activity"] = {
        "v": 1, "task_id": "helper", "run_id": "run-1", "after_seq": 0, "through_seq": 1, "gaps": [],
        "source": {"kind": "run_events", "read_through": 1}, "parts": [{"kind": "message", "text": "Comparing."}]}
    send_with_budget(room, "Comparing.", is_progress=True, task_id="helper", progress_meta=meta,
                     role="system", system_type="host_progress")
    assert _sent_card(chain)["transport"] == {**slack, "telegram_root": _ROOT_ADDRESS}
    assert chain.bus.chat_transport(room) == slack


def test_an_exact_replys_completion_notice_goes_where_it_was_asked_and_never_through_another_bot(owner_bot,
                                                                                               monkeypatch):
    import sys

    from ouroboros.task_results import write_task_result

    chain = owner_bot
    notifier = sys.modules[chain.plugin.__package__ + ".lib.telegram_notifier"]
    card = _helper_card(chain, "scheduled", "🗓️ Scheduled subagent helper (reviewer): check the tables")
    row = chain.says(69, "Finish it", reply=card)
    [(_args, kwargs)], source = _dispatch(chain, row, monkeypatch)
    write_task_result(chain.data, "turn-done", "completed", chat_id=chain.project["chat_id"], origin_message_ref=source,
                      metadata=dict(kwargs["task_metadata"]))
    from ouroboros import dialogue_store

    dialogue_store.append(chain.data, "chat", {  # the root's terminal summary row, as the tail reads it
        "ts": "2026-11-21T00:00:00+00:00", "type": "task_summary", "direction": "system", "task_id": "turn-done",
        "chat_id": chain.project["chat_id"], "text": "Done.", "summary_kind": notifier._ROOT_SUMMARY_KIND,
        "outcome_final": True})
    pushed = []

    async def push(_api, chat_id, _text, *, trust_env=False, event=None):
        pushed.append((chat_id, event))
        return "sent", None

    real = notifier._push_notification
    monkeypatch.setattr(notifier, "_push_notification", push)
    asyncio.run(notifier._check_tasks_notify(chain.api, {"TELEGRAM_CHAT_ID": "42", "TELEGRAM_NOTIFY_TASKS": "on"}, 42,
                                             {"notified_task_ids": []}, "en"))
    [(chat_id, event)] = pushed
    assert (chat_id, event["transport"]) == (42, {**_ROOT_ADDRESS, "host_address": "reply"})
    before = len(chain.calls)
    outcome, _exc = asyncio.run(real(chain.api, 42, "Done.", event={
        **event, "transport": {**event["transport"], "bot_id": "999"}}))
    assert (outcome, chain.calls[before:]) == ("skipped", []), "another bot never carries that turn's notice"


def test_typing_for_a_proven_address_shows_only_in_its_bot_and_chat(owner_bot):
    chain = owner_bot
    room = chain.project["chat_id"]
    exact = {**_ROOT_ADDRESS, "host_address": "reply", "exact_reply": {"owner_message_id": 60}}
    targets = chain.plugin._typing_cue(chain.api)._targets
    assert targets({"chats": [{"chat_id": room, "transport": exact}]}) == {42}
    assert targets({"chats": [{"chat_id": room, "transport": {**exact, "bot_id": "999"}}]}) == set()
    assert targets({"chats": [{"chat_id": room, "transport": {**exact, "conversation_id": "43"}}]}) == set()
    ordinary = {"kind": "telegram", "conversation_id": "42"}  # an ordinary turn's binding types as before
    assert targets({"chats": [{"chat_id": 42, "transport": ordinary}]}) == {42}
    cue = chain.plugin._typing_cue(chain.api)
    cue._rescope()  # as each read does: the token whose bot chose the chat
    asyncio.run(cue._send(42))  # its own client, of that token, sends the action
    method, form, _mid = chain.calls[-1]
    assert (method, form["chat_id"], form["action"]) == ("sendChatAction", "42", "typing")

"""The owner's private Panic goes ahead of everything received with it (#4091). What they sent before it starts nothing
later, and the phone says so; everything else is delivered.

``handle_poll_batch`` with the shipped ``PollCursor`` and Panic test, over two deliveries of one batch as Telegram
redelivers updates whose offset was not confirmed. The owner authorizer is a stand-in that only compares ids, as the
bridge's own does once its owner is bound. No network, no Host, no real Panic: the message handler only records.
A Panic sent while a batch is being handled is in tests/test_telegram_poll_binding.py, through the real poller.
"""
from __future__ import annotations

import asyncio
import sys

import pytest

from tests.test_telegram_proxy import _PACKAGE, _load

OWNER, STRANGER, GROUP, BOT = 42, 900, -1001500, "123456"


def _group(uid, mid):
    return {"update_id": uid, "message": {"message_id": mid, "date": 1, "text": "group words",
                                          "chat": {"id": GROUP, "type": "supergroup"}, "from": {"id": 77}}}


def _private(uid, mid, text, sender=OWNER):
    return {"update_id": uid, "message": {"message_id": mid, "date": 1, "text": text,
                                          "chat": {"id": sender, "type": "private"}, "from": {"id": sender}}}


class _Binding:
    def current(self, _generation):
        return True


class _Api:
    def log(self, *_args, **_kwargs):
        pass


class _Phone:
    """The owner's chat: which message each line of the bridge answers, and the line."""

    def __init__(self):
        self.said = []

    async def call(self, method, *, data):
        assert method == "sendMessage" and data["chat_id"] == str(OWNER)
        self.said.append((data["reply_to_message_id"], data["text"]))


class _Bridge:
    """What the poller hands its batches: the real cursor on disk, and what each handler saw."""

    def __init__(self, tmp_path):
        plugin, _api, _notifier = _load()
        self.poll = sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"]
        self.is_panic, self.words, self.phone = plugin._panic_update, plugin._LOCALIZED_TEXTS["en"], _Phone()
        self.path = tmp_path / "poll_offset.json"
        self.spooled, self.handled = [], []
        self.panic_answer = None  # what the message handler returns for a Panic: True once the host confirmed its stop

    def cursor(self):
        """The cursor as a (re)started poller reads it from its file."""
        return self.poll.PollCursor(self.path, self.poll.CLOUD_BASE, BOT)

    def deliver(self, updates, cursor=None, period=None):
        cursor = cursor or self.cursor()

        async def on_group(update):
            if cursor.group_period(update, period) is not None:
                self.spooled.append(update["update_id"])

        async def authorize(_api, _client, update, pinned, _lang):
            message = update.get("message") or {}
            chat, sender = (message.get("chat") or {}).get("id"), (message.get("from") or {}).get("id")
            return pinned if pinned and str(chat) == pinned and str(sender) == pinned else None

        async def on_message(_api, _client, update, update_id, _mode, _lang, reply_target=None):
            self.handled.append(update_id)
            if self.is_panic(update):
                if isinstance(self.panic_answer, Exception):
                    raise self.panic_answer
                return self.panic_answer

        async def on_callback(*_args, **_kwargs):
            return "en"

        self.stopping = self.deferred = False
        try:
            self.deferred, _lang = asyncio.run(self.poll.handle_poll_batch(
                _Api(), self.phone, updates, cursor, _Binding(), 1, str(OWNER), 20, "full_access", "en",
                authorize=authorize, is_panic=self.is_panic, on_message=on_message, on_callback=on_callback,
                on_group=on_group, group_period=period))
        except self.poll.HostStopping:
            self.stopping = True
        return cursor


def test_a_confirmed_panic_ends_its_batch_and_what_stood_before_it_starts_nothing_later(tmp_path):
    """Work a Panic stopped comes back only by choice: words the host had not even taken do too."""
    bridge = _Bridge(tmp_path)
    bridge.panic_answer = True
    press = {"update_id": 103, "callback_query": {"id": "1", "data": "qz:x", "from": {"id": OWNER},
                                                  "message": {"message_id": 5, "chat": {"id": OWNER, "type": "private"}}}}
    press["message"] = press["callback_query"]["message"] | {"from": {"id": OWNER}}  # what this file's authorizer reads
    batch = [_group(101, 1), _private(102, 8, "do this first"), press, _private(104, 9, "/panic")]
    first = bridge.deliver(batch)  # groups are off while these arrive
    assert bridge.handled == [104] and bridge.spooled == [] and bridge.stopping and bridge.phone.said == []
    assert first.offset == 0, "nothing is confirmed: Telegram gives all of it again"
    later = [_group(105, 2), _private(106, 10, "start again, please")]
    second = bridge.deliver([*batch, *later], period={"enabled": True})  # a restarted poller reads the file
    assert bridge.handled == [104, 106], "the Panic is not repeated, and only what came after it goes on"
    assert bridge.phone.said == [(9, bridge.words["before_panic"])], "said once, under that Panic"
    assert bridge.spooled == [105], "a group's words keep the consent they were received under"
    assert second.offset == 107


def test_a_panic_nobody_confirmed_still_went_first_and_the_batch_goes_on(tmp_path):
    bridge = _Bridge(tmp_path)
    many = [_private(300 + n, 20 + n, f"line {n}") for n in range(25)]  # more than one batch takes
    batch = [_group(201, 1), *many, _private(400, 90, "/panic"), _group(401, 2)]
    cursor = bridge.deliver(batch, period={"enabled": True})
    assert bridge.handled == [400] and cursor.offset < 400
    bridge.deliver([item for item in batch if item["update_id"] >= cursor.offset], cursor=cursor, period={"enabled": True})
    assert bridge.handled == [400], "its unknown outcome is never sent again"
    assert bridge.spooled == [201, 401] and cursor.offset == 402 and cursor.panic == {}
    assert bridge.phone.said == [(90, bridge.words["before_panic"])]


def test_a_line_about_held_words_that_telegram_cannot_take_now_keeps_them_unconfirmed(tmp_path):
    bridge = _Bridge(tmp_path)
    call, transport = bridge.phone.call, sys.modules[f"{_PACKAGE}.lib.telegram_api"].TelegramTransportError

    async def unreachable(*_args, **_kwargs):
        raise transport("fixture: no network")

    batch = [_private(211, 10, "do this first"), _private(212, 11, "/panic")]
    bridge.phone.call = unreachable
    cursor = bridge.deliver(batch)
    assert bridge.deferred and cursor.offset == 0
    bridge.phone.call = call
    assert bridge.deliver(batch, cursor=cursor).offset == 213 and bridge.handled == [212]
    assert bridge.phone.said == [(11, bridge.words["before_panic"])]


def test_a_panic_the_host_refused_before_taking_it_is_asked_again_first(tmp_path):
    bridge = _Bridge(tmp_path)
    bridge.panic_answer = bridge.poll.InjectNotAccepted("the chat is not open yet")
    batch = [_private(251, 12, "do this first"), _private(252, 13, "/panic")]
    first = bridge.deliver(batch)
    assert bridge.handled == [252] and bridge.deferred and first.offset == 0 and not first.is_replay(batch[1])
    bridge.deliver(batch, cursor=first)
    assert bridge.handled == [252, 252] and bridge.phone.said == [(13, bridge.words["panic_waits"])], "the phone hears it once"
    bridge.panic_answer = True
    bridge.deliver(batch, cursor=first)
    assert bridge.handled == [252, 252, 252] and bridge.stopping
    assert bridge.phone.said[1:] == [(13, bridge.words["panic_taken"])], "and that its wait is over"
    bridge.deliver(batch)
    assert bridge.handled == [252, 252, 252] and bridge.phone.said[2:] == [(13, bridge.words["before_panic"])]


def test_a_second_panic_and_one_from_a_first_contact_end_their_batch_too(tmp_path):
    """Neither is seen ahead of its turn as the owner's fresh stop, so its own turn hears the host's answer."""
    bridge = _Bridge(tmp_path)
    answers = iter([None, True])
    seen = []

    async def on_message(_api, _client, update, update_id, _mode, _lang, reply_target=None):
        seen.append(update_id)
        return next(answers) if bridge.is_panic(update) else None

    async def pairing(_api, _client, update, pinned, _lang):
        return pinned or str(update["message"]["from"]["id"])

    def deliver(pinned, batch):
        with pytest.raises(bridge.poll.HostStopping):
            asyncio.run(bridge.poll.handle_poll_batch(
                _Api(), bridge.phone, batch, bridge.cursor(), _Binding(), 1, pinned, 20, "full_access", "en",
                authorize=pairing, is_panic=bridge.is_panic, on_message=on_message, on_callback=None))

    deliver(str(OWNER), [_private(261, 14, "/panic"), _private(262, 15, "/panic"), _private(263, 16, "words after")])
    assert seen == [261, 262] and bridge.cursor().offset == 263
    answers = iter([True])
    deliver("", [_private(271, 17, "hello"), _private(272, 18, "/panic"), _private(273, 19, "words after")])
    assert seen[2:] == [271, 272] and bridge.cursor().offset == 273


def test_a_panic_from_someone_else_holds_nothing(tmp_path):
    bridge = _Bridge(tmp_path)
    cursor = bridge.deliver([_group(301, 1), _private(302, 12, "/panic", sender=STRANGER), _group(303, 2)],
                            period={"enabled": True})
    assert bridge.spooled == [301, 303] and bridge.handled == [] and cursor.offset == 304


def test_what_a_group_wrote_first_seen_beside_a_batch_keeps_that_consent_after_a_restart(tmp_path):
    bridge, message = _Bridge(tmp_path), _group(501, 1)
    cursor = bridge.cursor()
    cursor.owner = str(OWNER)

    async def receive():
        return [message], None  # groups are off as the look for a Panic meets it

    look, _ask = bridge.poll.panic_peek(_Api(), bridge.phone, cursor, "full_access", "en", receive=receive,
                                        on_message=None, authorize=None, is_panic=bridge.is_panic)
    assert asyncio.run(look()) is None
    assert bridge.cursor().group_period(message, {"enabled": True}) is None and bridge.cursor().offset == 0


def test_an_older_panic_and_one_without_an_owner_wait_their_turn(tmp_path):
    """Dated before this start it stops nothing, though the owner's words before it still start nothing; and nobody is
    paired by a lookahead: its own turn does that."""
    bridge = _Bridge(tmp_path)
    batch = [_private(401, 13, "words"), _private(402, 14, "/panic")]
    seen = []

    async def on_message(_api, _client, _update, update_id, _mode, _lang, reply_target=None):
        seen.append(update_id)

    async def pairing(_api, _client, update, pinned, _lang):
        return pinned or str(update["message"]["from"]["id"])

    for pinned, current in ((str(OWNER), lambda _update: False), ("", lambda _update: True)):
        asyncio.run(bridge.poll.handle_poll_batch(
            _Api(), bridge.phone, batch, bridge.poll.PollCursor(tmp_path / f"cursor-{pinned}", bridge.poll.CLOUD_BASE, BOT),
            _Binding(), 1, pinned, 20, "full_access", "en", authorize=pairing, is_panic=bridge.is_panic,
            on_message=on_message, on_callback=None, panic_is_current=current))
    assert seen == [402, 401, 402] and bridge.phone.said == [(14, bridge.words["before_panic"])]


def test_a_group_only_batch_yields_to_the_next_poll_and_keeps_its_original_period(tmp_path):
    bridge = _Bridge(tmp_path)
    period = {"enabled": True, "account_id": BOT, "at": "first"}
    seen = []

    async def deliver(cursor, batch):
        async def on_group(update):
            seen.append((update["update_id"], cursor.group_period(update, period)))

        await bridge.poll.handle_poll_batch(
            _Api(), object(), batch, cursor, _Binding(), 1, str(OWNER), 20, "full_access", "en",
            authorize=None, is_panic=bridge.is_panic, on_message=None, on_callback=None,
            on_group=on_group, group_period=period)

    batch = [_group(i, i) for i in range(11, 17)]
    asyncio.run(deliver(bridge.cursor(), batch))
    cursor = bridge.cursor()
    assert cursor.offset == 15 and [uid for uid, _ in seen] == [11, 12, 13, 14]
    assert [cursor.group_period(item, None) for item in batch[-2:]] == [period, period]
    asyncio.run(deliver(cursor, batch[-2:]))
    assert [uid for uid, _ in seen] == list(range(11, 17)) and cursor.offset == 17


def test_a_card_reply_past_a_frozen_group_keeps_its_found_addressee_when_the_host_refuses_it(tmp_path):
    bridge = _Bridge(tmp_path)
    found, reads, period = [], [], {"enabled": True}

    def deliver(batch, refuse):
        async def on_group(update):
            bridge.spooled.append(update["update_id"])

        async def authorize(_api, _client, update, pinned, _lang):
            message = update.get("message") or {}
            sender = (message.get("from") or {}).get("id")
            return pinned if str(sender) == pinned else None

        async def on_message(_api, _client, update, update_id, _mode, _lang, reply_target=None):
            if update_id == 503:  # the owner's reply to a card: its addressee is looked up once
                found.append(reply_target(lambda: reads.append(update_id) or {"card": f"read {len(reads)}"}))
                if refuse:
                    raise bridge.poll.InjectNotAccepted("not recorded")
            bridge.handled.append(update_id)

        async def on_callback(*_args, **_kwargs):
            return "en"

        asyncio.run(bridge.poll.handle_poll_batch(
            _Api(), object(), batch, bridge.cursor(), _Binding(), 1, str(OWNER), 20, "full_access", "en",
            authorize=authorize, is_panic=bridge.is_panic, on_message=on_message, on_callback=on_callback,
            on_group=on_group, group_period=period))

    batch = [*(_group(uid, uid) for uid in range(498, 503)), _private(503, 16, "about that card")]
    deliver(batch, refuse=True)  # past the group write limit the fifth waits; the reply after it is taken, then refused
    assert bridge.handled == [] and bridge.spooled == [498, 499, 500, 501]
    deliver(batch, refuse=False)  # delivered again: the same addressee, never looked up a second time
    assert found == [{"card": "read 1"}, {"card": "read 1"}] and reads == [503]
    assert bridge.handled == [503] and bridge.spooled == [498, 499, 500, 501, 502]

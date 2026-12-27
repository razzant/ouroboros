"""A table's requests: how the client reads their answers, and what the registered bridge and its journal send."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from skills.telegram.lib import telegram_api as api
from tests._telegram_bridge import _BOT, _LONG, _TOKEN, _Bridge, _exact, _Origin, _run

_BASE = "http://127.0.0.1:1"
_WIDE = "значение " * 7  # a cell the grid would cut
_TABLE = f"| Name | Value |\n| --- | :-: |\n| A | {_WIDE}|\n"
_RICH_ROW = f'<td align="left" valign="top">A</td><td align="center" valign="top">{_WIDE.strip()}</td>'
_ANSWER = f"{_LONG}\n\n{_TABLE}\n{_LONG}"
_DIRECT = f"{'| c ' * 21}|\n{'| - ' * 21}|\n{f'| {_WIDE}' * 21}|\n"  # too wide for a rich table: ordinary at once


class Wire:
    """Telegram behind the client's one HTTP exchange: each request takes the next of ``replies``, else is accepted. A
    ``(status, body)`` reply is answered exactly as written."""

    def __init__(self, monkeypatch, *replies):
        self.monkeypatch, self.replies, self.calls, self.message_id = monkeypatch, list(replies), [], 500

    def attach(self, bridge):
        async def post(client, method, _safe_method, data, _files, _timeout):
            self.calls.append((method, dict(data or {})))
            reply = self.replies.pop(0) if self.replies else None
            if reply in ("connect", "read"):
                raise client._failed(bridge.telegram_api.TelegramTransportError("No answer", unsent=reply == "connect"))
            if reply:
                return httpx.Response(reply[0], json=reply[1])
            self.message_id += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": self.message_id}})

        self.monkeypatch.setattr(bridge.telegram_api.TelegramClient, "_post", post)
        return bridge

    def methods(self):
        return [method for method, _ in self.calls]


def _rejection(status, **extra):
    """The Bot API's own refusal: its HTTP status and its body agree."""
    return status, {"ok": False, "error_code": status, **extra}


# --- the client: what an answer settles ---

_FORMS = ["sendRichMessage", "sendMessage", "sendMessage"]  # a table, its ordinary message, and that one's plain text
_RICH_PARTS, _DIRECT_PARTS = (("<table></table>", ["<b>x</b>"]),), (("<b>x</b>", None),)
# Every request such a table can make, the earlier ones refused: rich first, or ordinary at once.
_STAGES = pytest.mark.parametrize("parts,forms,stage", [
    *((_RICH_PARTS, _FORMS, stage) for stage in range(3)), *((_DIRECT_PARTS, _FORMS[1:], stage) for stage in range(2))],
    ids=["rich", "ordinary", "plain", "direct", "direct plain"])
_UNCLEAR = [
    (400, {}), (404, {}), (429, {}), (404, {"ok": True}), (400, {"ok": False, "error_code": 404}),
    (302, {"ok": False, "error_code": 400}), (404, {"ok": True, "result": {"message_id": 7}}), (502, {}), (200, {}),
    (200, {"ok": False}), (200, {"ok": 1, "result": {"message_id": 7}}), _rejection(500, error_code=400),
    (200, {"ok": False, "error_code": 502}), (200, {"ok": True}), (200, {"ok": True, "result": True}),
    *((200, {"ok": True, "result": {"message_id": value}}) for value in (True, 0, -7, "7", 7.0, None)),
    *((400, {"ok": False, "error_code": code}) for code in ("not an integer", "400", 400.0, True, [400], {}, 0, "", None)),
    *((status, {"ok": False, "error_code": 400, "result": result}) for status, result in (
        (400, {"message_id": 101}), (200, {"message_id": 101}), (400, True), (400, False), (400, {}))),
    (400, {"ok": False, "result": {"message_id": 101}}), (200, {"ok": False, "error_code": "400"}),
    *((200, {"ok": True, "error_code": code, "result": {"message_id": 101}}) for code in (400, 200, 0, "", None)),
    *((200, {"ok": True, "result": {"message_id": 101, "chat": chat}})  # the request's chat is 42
      for chat in ({"id": 43}, {"id": -42}, {"id": "42"}, {"id": 42.0}, {"id": True}, {}, None, 42)),
]


def _send(monkeypatch, *replies, parts=_RICH_PARTS):
    """One send by the client alone: the methods it asked for, the ids it told its observer, and what it returned or
    raised."""
    wire, seen = Wire(monkeypatch, *replies), []
    wire.attach(SimpleNamespace(telegram_api=api))
    client = api.TelegramClient(_TOKEN, on_message=lambda _chat, message_id: seen.append(message_id))
    try:
        ended = asyncio.run(client.send_rich_parts(42, list(parts)))
    except (api.TelegramRequestRejected, api.TelegramTransportError) as exc:
        ended = exc
    return wire.methods(), seen, ended


@_STAGES
def test_an_answer_that_settles_nothing_permits_no_other_form_and_names_no_message(monkeypatch, parts, forms, stage):
    for reply in _UNCLEAR:
        methods, seen, ended = _send(monkeypatch, *[_rejection(400)] * stage, reply, parts=parts)
        assert methods == forms[:stage + 1] and seen == [], reply
        assert ended.unsent is False, reply  # what the journal keeps as unknown and never sends again


@_STAGES
def test_denied_access_and_flood_control_say_nothing_about_the_form(monkeypatch, parts, forms, stage):
    for status, wait in ((401, 0), (403, 0), (429, 7)):
        reply = _rejection(status, **({"parameters": {"retry_after": wait}} if wait else {}))
        methods, seen, ended = _send(monkeypatch, *[_rejection(400)] * stage, reply, parts=parts)
        assert methods == forms[:stage + 1] and seen == []
        assert (ended.status_code, ended.retry_after, ended.unsent) == (status, wait, True)


def test_a_refusal_of_the_rich_form_sends_the_ordinary_one(monkeypatch):
    for reply in [*map(_rejection, (400, 404, 405, 413, 415, 422)), (200, {"ok": False, "error_code": 404}),
                  (400, {"ok": False}), _rejection(400, result=None)]:
        assert _send(monkeypatch, reply) == (_FORMS[:2], [501], 501), reply
    # The text around a table goes by the same send and is read the same: its bare 400 permits no plain text.
    around = (*_RICH_PARTS, ("<b>y</b>", None))
    methods, seen, ended = _send(monkeypatch, _rejection(404), None, (400, {}), parts=around)
    assert (methods, seen, ended.unsent) == (_FORMS, [501], False)


def test_a_message_naming_the_chat_asked_for_confirms_it(monkeypatch):
    reply = (200, {"ok": True, "result": {"message_id": 7, "chat": {"id": 42, "type": "private"}}})
    assert _send(monkeypatch, reply) == (_FORMS[:1], [7], 7)


def test_a_table_send_leaves_its_client_reading_other_messages_as_before(monkeypatch):
    wire = Wire(monkeypatch, (400, {}), (400, {}), None, None, (400, {}))
    wire.attach(SimpleNamespace(telegram_api=api))
    client = api.TelegramClient(_TOKEN)

    async def scenario():
        with pytest.raises(api.TelegramTransportError):
            await client.send_rich_parts(42, list(_DIRECT_PARTS))
        assert await client.send_message(42, "**y**") == 501  # after a raise, a bare 400 still takes plain text
        assert await client.send_rich_parts(42, list(_DIRECT_PARTS)) == 502
        assert await client.send_message(42, "**y**") == 503  # and after a return
    asyncio.run(scenario())
    assert [data.get("parse_mode") for _, data in wire.calls] == ["HTML", "HTML", None, "HTML", "HTML", None]


# --- the registered bridge and its journal ---

@pytest.mark.parametrize("replies,restart,repeated", [
    ((None,), False, []), ((_rejection(400, description="Bad Request: can't parse"),), False, []),
    ((_rejection(404), "connect"), True, ["instead"]), ((_rejection(404), _rejection(400), "connect"), True, ["plain"]),
    ((_rejection(429, parameters={"retry_after": 7}),), False, ["rich"]), (("connect",), True, ["rich"]),
    (("read",), False, []), (("read", "connect"), True, ["after"]), (((502, {}),), False, []),
], ids=["accepted", "refused", "refused, restart", "refused twice, restart", "429", "not left, restart", "lost",
        "lost, restart", "502"])
def test_each_part_of_an_answer_goes_once_and_in_order(tmp_path, monkeypatch, replies, restart, repeated):
    async def scenario():
        wire = Wire(monkeypatch, None, None, *replies)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE, TELEGRAM_SILENT_MODE="on"))
        await bridge.publish("chat.outbound", {"text": _ANSWER, "transport": _exact(77), "message_origin": {"label": "A & B"}})
        if restart:
            bridge = wire.attach(_Bridge(tmp_path / "state", _BASE, TELEGRAM_SILENT_MODE="on"))
        await bridge.drain()
        limit = 4096 - len("<i>A &amp; B</i>\n")
        first, second, (rich, [instead]), *rest = bridge.module("telegram_rich").rich_message_parts(_ANSWER, limit)
        forms = {"rich": rich, "instead": instead, "plain": api._telegram_html_to_plain(instead), "after": rest[0][0]}
        refusals = [reply for reply in replies if isinstance(reply, tuple) and reply[0] in (400, 404)]
        sent = ["rich", "instead", "plain"][:len(refusals) + 1]
        table = [forms[name] for name in sent for _ in range(1 + (name in repeated))]
        expected = [first[0], second[0], *table, *([rest[0][0]] if "after" in repeated else []), *(text for text, _ in rest)]
        said = []
        for method, data in wire.calls:
            assert data["disable_notification"] is True
            if method == "sendRichMessage":
                assert json.loads(data["reply_parameters"]) == {"message_id": 77, "allow_sending_without_reply": False}
                assert "reply_to_message_id" not in data and "parse_mode" not in data
                said.append(json.loads(data["rich_message"])["html"].removeprefix("<p><i>A &amp; B</i></p>"))
            else:
                plain = "parse_mode" not in data
                assert data["reply_to_message_id"] == 77 and plain == ("plain" in sent and data["text"].endswith(forms["plain"]))
                said.append(data["text"].removeprefix("A & B\n" if plain else "<i>A &amp; B</i>\n"))
        assert said == expected and wire.methods().count("sendRichMessage") == 1 + ("rich" in repeated)
        assert [record["state"] for record in bridge.records()] == (["unknown"] if replies[0] in ("read", (502, {})) else [])
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("stage,reply", [
    (0, (404, {})), (0, (200, {"ok": True, "error_code": 400, "result": {"message_id": 101}})), (1, (400, {})),
    (1, _rejection(500, error_code=400)), (2, (200, {"ok": True, "result": {"message_id": True}})),
    (0, (200, {"ok": True, "result": {"message_id": 101, "chat": {"id": 43}}}))],
    ids=["a bare 404", "a message with a code", "a bare 400 instead", "a 5xx with a 400 instead", "a true id in plain",
         "a message of another chat"])
def test_what_an_unclear_answer_followed_stays_unknown_and_the_rest_still_goes(tmp_path, monkeypatch, stage, reply):
    async def scenario():
        wire = Wire(monkeypatch, *[_rejection(400)] * stage, reply)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE))
        await bridge.publish("chat.outbound", {"text": f"{_TABLE}\n{_LONG}", "row_address": "row:answer"})
        after = wire.attach(_Bridge(tmp_path / "state", _BASE))  # nor does a restart send it again
        await after.drain()
        tail = len(api.message_chunks(_LONG))
        assert wire.methods() == [*_FORMS[:stage + 1], *["sendMessage"] * tail]
        [record] = after.records()
        assert (record["state"], record["held"]) == ("unknown", True)
        assert [part["state"] for part in record["parts"]] == ["refused"] * stage + ["unknown"] + ["confirmed"] * tail
        assert [part.get("message_id") for part in record["parts"][stage:]] == [None, *range(501, 501 + tail)]
        state = after.module("telegram_state")
        assert state._reply_reference(after.api, _BOT, 42, 101) == ""  # no Reply finds the row by an unconfirmed id
        await after.stop()
    _run(scenario)


@pytest.mark.parametrize("sent,unclear", [
    (["html"], False), (["html", "plain"], False), (["html", "html"], False), (["html", "html"], False),
    (["html"], True), (["html"], True), (["html", "plain"], True),
], ids=["accepted", "refused", "429", "not left", "a bare 400", "a true id", "a bare 404 in plain"])
def test_a_table_only_ordinary_messages_hold_is_read_as_strictly(tmp_path, monkeypatch, request, sent, unclear):
    replies = {
        "accepted": (), "refused": (_rejection(400),), "429": (_rejection(429, parameters={"retry_after": 7}),),
        "not left": ("connect",), "a bare 400": ((400, {}),),
        "a true id": ((200, {"ok": True, "result": {"message_id": True}}),),
        "a bare 404 in plain": (_rejection(400), (404, {})),
    }[request.node.callspec.id]

    async def scenario():
        wire = Wire(monkeypatch, *replies)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE))
        text = f"{_DIRECT}\n{_LONG}"
        parts = bridge.module("telegram_rich").rich_message_parts(text)
        assert len(parts) > 1 and all(ordinary is None for _, ordinary in parts)
        first, *rest = (html for html, _ in parts)
        await bridge.publish("chat.outbound", {"text": text, "row_address": "row:direct"})
        after = wire.attach(_Bridge(tmp_path / "state", _BASE))  # nor does a restart send an unclear part again
        await after.drain()
        forms = {"html": first, "plain": api._telegram_html_to_plain(first)}
        assert [data["text"] for _, data in wire.calls] == [*(forms[name] for name in sent), *rest]
        assert set(wire.methods()) == {"sendMessage"}
        states = ["refused"] * (len(sent) - 1) + ["unknown"] + ["confirmed"] * len(rest)
        assert [(record["state"], record["text_format"], [part["state"] for part in record["parts"]])
                for record in after.records()] == ([("unknown", 2, states)] if unclear else [])
        state = after.module("telegram_state")
        assert [state._reply_reference(after.api, _BOT, 42, number) for number in (1, 501)] == ["", "row:direct"]
        await after.stop()
    _run(scenario)


@pytest.mark.parametrize("table,method", [(_TABLE, "sendRichMessage"), (_DIRECT, "sendMessage")], ids=["rich", "direct"])
def test_a_refused_access_stops_and_a_vanished_card_takes_the_owners_message(tmp_path, monkeypatch, table, method):
    async def scenario():
        gone = _rejection(400, description="Bad Request: message to be replied not found")
        wire = Wire(monkeypatch, gone, None, _rejection(403))
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE))
        await bridge.publish("chat.outbound", {"text": table, "transport": _exact(77)})
        await bridge.publish("chat.outbound", {"text": f"{table}\n{_LONG}"})
        assert wire.methods() == [method] * 3
        assert [json.loads(data["reply_parameters"])["message_id"] if "reply_parameters" in data
                else data["reply_to_message_id"] for _, data in wire.calls[:2]] == [77, 10]
        assert [record["state"] for record in bridge.records()] == ["refused"]
    _run(scenario)


def test_over_http_the_accepted_form_is_the_one_a_reply_finds(tmp_path):
    async def scenario():
        async with _Origin(["ok", "404", "ok", "close"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            for row in ("row:rich", "row:refused", "row:lost"):
                await bridge.publish("chat.outbound", {"text": _TABLE, "row_address": row})
            assert origin.methods() == ["sendRichMessage", "sendRichMessage", "sendMessage", "sendRichMessage"]
            assert _RICH_ROW in json.loads(origin.sent("sendRichMessage")[0]["rich_message"])["html"]
            assert [record["state"] for record in bridge.records()] == ["unknown"]
            state = bridge.module("telegram_state")
            assert [state._reply_reference(bridge.api, _BOT, 42, sent) for sent in (501, 502)] == ["row:rich", "row:refused"]
            await bridge.stop()
    _run(scenario)


# --- what stays as it was: the literals below are what the release before native tables sent and recorded ---

_SIGNS = f"2 * 3 * 4 [a][x]\n\n{_TABLE}"
_EARLIER = ("2 <i> 3 </i> 4 [a][x]\n\n<pre>Name | Value\n-----+-------------------------\n"
            "A    | значение значение значе…</pre>\n")
_HTML = {"chat_id": "42", "text": _EARLIER, "parse_mode": "HTML"}
_PROGRESS = {"TELEGRAM_MIRROR_PROGRESS": "on"}


@pytest.mark.parametrize("event,settings,calls", [
    ({}, {}, None), ({"system_type": "main_notice"}, {}, None), ({"system_type": "relay_reply"}, {}, None),
    ({}, {"TELEGRAM_CHAT_ID": "-42"}, [("sendMessage", {**_HTML, "chat_id": "-42"})] * 2),
    ({"role": "system"}, {}, [("sendMessage", _HTML)] * 2),
    ({"is_progress": True}, _PROGRESS, [("sendMessage", _HTML)] * 2),
    ({"is_progress": True}, {**_PROGRESS, "TELEGRAM_SILENT_MODE": "on"}, [
        ("sendMessage", {**_HTML, "disable_notification": True}), ("editMessageText", {**_HTML, "message_id": "501"})]),
    ({"markdown": False}, {}, [("sendMessage", {"chat_id": "42", "text": _SIGNS})] * 2),
], ids=["answer", "main notice", "relayed reply", "group", "system row", "progress", "silent progress", "plain text"])
def test_only_ouroboros_own_words_in_the_private_chat_carry_a_native_table(tmp_path, monkeypatch, event, settings, calls):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE, **settings))
        for _ in range(2):
            await bridge.publish("chat.outbound", {"text": _SIGNS, **event})
        assert wire.calls == calls if calls else wire.methods() == ["sendRichMessage"] * 2
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("markdown", [True, False], ids=["markdown", "plain text"])
def test_an_answer_about_the_owner_s_file_keeps_its_native_table_above_the_file_s_line(tmp_path, monkeypatch, markdown):
    """The line on what the model received of the file is the phone's own: it changes no form of the answer above it."""
    access = [{"n": 1, "name": "sales.pdf", "kind": "pdf", "access": "original", "by": "gpt-6"}]

    async def scenario():
        wire = Wire(monkeypatch)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE))
        await bridge.publish("chat.outbound", {"text": _SIGNS, "attachment_access": access,
                                               **({} if markdown else {"markdown": False})})
        [(method, sent)] = wire.calls
        assert method == ("sendRichMessage" if markdown else "sendMessage")
        words = json.dumps(sent, ensure_ascii=False)
        assert ("<table" in words) is markdown and words.count("sales.pdf") == 1
        assert words.index("sales.pdf") > words.rindex("</table>" if markdown else "| A |")
        await bridge.stop()
    _run(scenario)


def test_an_answer_the_earlier_release_began_is_finished_in_its_own_form(tmp_path, monkeypatch):
    row = "row:1@2026-01-01T10:00:00+00:00#123456abcdef"
    text = (f"[[items\n- [x] done]]({row}) 2 * 3 * 4 [a][x]\n\n{_LONG}\n\n~~~\n{_TABLE}~~~\n[x]: https://example.org\n\n"
            f"{_TABLE}")

    async def scenario():
        wire, state = Wire(monkeypatch, None, "connect"), tmp_path / "state"
        before = wire.attach(_Bridge(state, _BASE))
        monkeypatch.setattr(before.plugin, "_native_tables", lambda *_: False)  # as that release: no choice, no mark
        await before.publish("chat.outbound", {"text": text})
        [record] = before.waiting()
        assert "text_format" not in record and [part["fingerprint"] for part in record["parts"]] == [
            "5db916c5c38a756a53587167fb701bb0d8ed5bf84c19f4b8593ba9dc3b9a71c0",
            "cc16facce301c61860b95df3f4485c68dbdc3b6590f53754cd3ad3b97ad9c767"]
        after = wire.attach(_Bridge(state, _BASE))
        await after.drain()
        assert set(wire.methods()) == {"sendMessage"} and wire.calls[1] == wire.calls[2] and after.records() == []
        assert wire.calls[0][1]["text"] == f"[[items\n☑ done]]({row}) 2 <i> 3 </i> 4 [a][x]\n\n"
        grid = _EARLIER.partition("\n\n")[2]
        assert len(wire.calls) == 6 and wire.calls[-1][1]["text"].endswith(f"~~~\n{grid}~~~\n[x]: https://example.org\n\n{grid}")
        await after.stop()
    _run(scenario)


# --- coming back ---

def test_a_rich_message_from_the_owner_gets_only_the_not_supported_notice(tmp_path, monkeypatch):
    """Telegram delivers a forwarded table without ``text``: even a command's words inside it start nothing."""
    def update(words):
        return {"update_id": 9, "message": {
            "message_id": 77, "date": 4_000_000_000, "chat": {"id": 42, "type": "private"}, "from": {"id": 42},
            "rich_message": {"blocks": [{"type": "paragraph", "text": words}, {"type": "table", "cells": [[{"text": "A"}]]}]}}}

    async def scenario():
        wire = Wire(monkeypatch)
        bridge = wire.attach(_Bridge(tmp_path / "state", _BASE))
        posted = []

        async def post(*args, **_kwargs):
            posted.append(args)

        monkeypatch.setattr(bridge.plugin, "_inject", post)
        monkeypatch.setattr(bridge.plugin, "_host_post", post)
        client = bridge.telegram_api.TelegramClient(_TOKEN)
        await bridge.plugin._handle_owner_message(bridge.api, client, update("/start"), 9, "full", "en")
        assert posted == [] and not bridge.plugin._panic_update(update("/panic"))  # a reading of the words alone
        notice = bridge.module("telegram_inbound")._texts("en")["unsupported"]
        assert [(method, data["text"]) for method, data in wire.calls] == [("sendMessage", notice)]
    _run(scenario)

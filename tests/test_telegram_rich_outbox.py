"""Private Markdown replies through the registered bridge, journal and Bot API encoder."""
from __future__ import annotations

import json

import httpx
import pytest

from tests.test_telegram_outbox import _BOT, _LONG, _Bridge, _exact, _run

_BASE = "http://127.0.0.1:1"
_TABLE = "| Name | Value |\n| --- | --- |\n| A | B |"


class Wire:
    def __init__(self, monkeypatch, *replies):
        self.monkeypatch = monkeypatch
        self.replies = list(replies)
        self.calls = []
        self.message_id = 500

    def attach(self, bridge):
        async def post(client, method, _safe_method, data, files, _timeout):
            self.calls.append((method, dict(data or {}), files))
            reply = self.replies.pop(0) if self.replies else None
            if reply == "connect":
                raise client._failed(bridge.telegram_api.TelegramTransportError("Offline", unsent=True))
            if reply == "read":
                raise client._failed(bridge.telegram_api.TelegramTransportError("Read timed out"))
            if isinstance(reply, tuple):
                return httpx.Response(reply[0], json=reply[1])
            self.message_id += 1
            return httpx.Response(200, json={"ok": True, "result": {"message_id": self.message_id}})

        self.monkeypatch.setattr(bridge.telegram_api.TelegramClient, "_post", post)

    def methods(self):
        return [method for method, _, _ in self.calls]


def _rejection(status, **extra):
    return status, {"ok": False, "error_code": status, **extra}


def test_rich_table_carries_the_exact_reply_and_uses_its_one_strict_anchor_fallback(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE, TELEGRAM_SILENT_MODE="on", TELEGRAM_MIRROR_PROGRESS="on")
        wire.attach(bridge)
        progress = {"is_progress": True, "task_id": "work"}
        source = "  \n" + _TABLE + "\n\n"
        await bridge.publish("chat.outbound", {**progress, "text": "Working"})
        # The next request is the exact Reply, whose card is gone.
        wire.replies.append(_rejection(400, description="Bad Request: message to be replied not found"))
        await bridge.publish("chat.outbound", {"text": source, "transport": _exact(77), "task_id": "work",
                                              "row_address": "row:answer", "message_origin": {"label": "A * B"}})
        await bridge.publish("chat.outbound", {**progress, "text": "Continuing"})
        await bridge.publish("chat.outbound", {**progress, "text": "Checking"})
        assert wire.methods() == ["sendMessage", "sendRichMessage", "sendRichMessage", "sendMessage", "editMessageText"]
        for (_, data, _), anchor in zip(wire.calls[1:3], (77, 10)):
            assert json.loads(data["reply_parameters"]) == {"message_id": anchor, "allow_sending_without_reply": False}
            assert json.loads(data["rich_message"]) == {"markdown": "*A \\* B*\n\n" + source}
            assert data["disable_notification"] is True
            assert "parse_mode" not in data and "reply_markup" not in data
        assert wire.calls[-1][1]["message_id"] == "503"
        ref = bridge.module("telegram_state")._message_ref(bridge.api, _BOT, 42, 502)
        assert (ref["row_address"], ref["native_reply_id"]) == ("row:answer", 10)
        assert bridge.records() == []
    _run(scenario)


def test_refused_rich_part_and_confirmed_fallback_are_replayed_without_resending(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch, _rejection(404), None, _rejection(429, parameters={"retry_after": 7}))
        state = tmp_path / "state"
        before = _Bridge(state, _BASE, TELEGRAM_SILENT_MODE="on")
        wire.attach(before)
        value = "слово  😀 " * 650 + "end"
        source = f"  \n| Name | Value |\n| --- | --- |\n| A | {value} |\n\n"
        await before.publish("chat.outbound", {"text": source, "transport": _exact(77), "row_address": "row:answer"})
        [waiting] = before.records()
        assert [p["state"] for p in waiting["parts"]] == ["refused", "confirmed", "retry_wait"]
        assert waiting["parts"][0]["rich_fallback_safe"] is True
        assert [p["replaces"] for p in waiting["parts"][1:]] == [0, 0]
        assert before.outbox.summary()["retry_in_sec"] == 7

        after = _Bridge(state, _BASE, TELEGRAM_SILENT_MODE="on")
        wire.attach(after)
        await after.drain()
        assert wire.methods().count("sendRichMessage") == 1
        parts = [data for method, data, _ in wire.calls if method == "sendMessage"]
        assert parts[1] == parts[2]  # only the flood-controlled attempt is retried
        confirmed = parts[:1] + parts[2:]
        assert "".join(data["text"] for data in confirmed) == f"  \nName: A\nValue: {value}\n\n"
        for mid, data in enumerate(confirmed, start=501):
            assert after.telegram_api._u16len(data["text"]) <= 4096
            assert data["disable_notification"] is True and data["allow_sending_without_reply"] is False
            assert data["reply_to_message_id"] == 77 and json.loads(data["link_preview_options"])["is_disabled"]
            ref = after.module("telegram_state")._message_ref(after.api, _BOT, 42, mid)
            assert ref["row_address"] == "row:answer" and ref["native_reply_id"] == 77
        assert after.records() == []
        await after.stop()
    _run(scenario)


@pytest.mark.parametrize("reply", ["read", _rejection(500, error_code=400), (404, {}), (200, {"ok": True, "result": {}}),
                                  (200, {"ok": True, "result": {"message_id": True}})])
def test_unknown_rich_outcome_is_held_without_compatibility_send(tmp_path, monkeypatch, reply):
    async def scenario():
        wire = Wire(monkeypatch, reply)
        state = tmp_path / "state"
        before = _Bridge(state, _BASE)
        wire.attach(before)
        await before.publish("chat.outbound", {"text": _TABLE})
        after = _Bridge(state, _BASE)
        wire.attach(after)
        await after.drain()
        [record] = after.records()
        assert (record["state"], record["parts"][0]["state"], record["held"]) == ("unknown", "unknown", True)
        assert wire.methods() == ["sendRichMessage"]
        await after.stop()
    _run(scenario)


def test_rich_reply_that_never_left_is_retried_after_reopen(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch, "connect")
        state = tmp_path / "state"
        before = _Bridge(state, _BASE)
        wire.attach(before)
        await before.publish("chat.outbound", {"text": _TABLE})
        assert [p["method"] for p in before.waiting()[0]["parts"]] == ["sendRichMessage"]
        await before.publish("chat.outbound", {"text": "Next reply"})
        assert wire.methods() == ["sendRichMessage"]
        after = _Bridge(state, _BASE)
        wire.attach(after)
        await after.drain()
        assert wire.methods() == ["sendRichMessage", "sendRichMessage", "sendMessage"]
        assert wire.calls[0] == wire.calls[1] and after.records() == []
        assert wire.calls[2][1]["text"] == "Next reply"
        await after.stop()
    _run(scenario)


def test_unknown_fallback_part_stops_the_reply_and_retains_earlier_references(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch, _rejection(404), None, (200, {"ok": True, "result": {"message_id": 0}}))
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        await bridge.publish("chat.outbound", {"text": "x" * 15000, "row_address": "row:answer"})
        [record] = bridge.records()
        assert record["state"] == "unknown"
        assert [p["state"] for p in record["parts"]] == ["refused", "confirmed", "unknown"]
        assert wire.methods() == ["sendRichMessage", "sendMessage", "sendMessage"]
        assert bridge.module("telegram_state")._reply_reference(bridge.api, _BOT, 42, 501) == "row:answer"
    _run(scenario)


@pytest.mark.parametrize("source,reject", [
    ("start" + " " * 9000 + "end", True),
    ("  " + "y" * 33000 + "\n\n", False),
    ("| " + "heading" * 146 + " |\n| --- |\n" + "| x |\n" * 500, False),
])
def test_unrepresentable_fallback_attaches_exact_markdown_privately(tmp_path, monkeypatch, source, reject):
    async def scenario():
        wire = Wire(monkeypatch, *([_rejection(404)] if reject else []))
        bridge = _Bridge(tmp_path / "state", _BASE, TELEGRAM_SILENT_MODE="on")
        wire.attach(bridge)
        await bridge.publish("chat.outbound", {"text": source, "transport": _exact(77), "row_address": "row:answer"})
        assert wire.methods() == (["sendRichMessage"] if reject else []) + ["sendDocument"]
        _, data, files = wire.calls[-1]
        assert files["document"] == ("reply.md", source.encode("utf-8"), "text/markdown")
        assert data["disable_notification"] is True and data["reply_to_message_id"] == 77
        assert data["allow_sending_without_reply"] is False and data["chat_id"] == "42"
        assert bridge.records() == []
        assert bridge.module("telegram_state")._reply_reference(bridge.api, _BOT, 42, 501) == "row:answer"
    _run(scenario)


@pytest.mark.parametrize("padding", ["start" + " " * 9000 + "end", "y" * 33000], ids=["wrapping", "oversized"])
def test_attachment_keeps_row_link_labels_without_app_destinations(tmp_path, monkeypatch, padding):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        row = "row:42@2026-12-22T00:00:00Z#0123456789ab"
        cell = f"and [Public][pub] and `literal [code]({row})`"
        example = f"~~~markdown\n[note]({row})\n~~~\n"
        table = f"| Name | Details |\n| --- | --- |\n| A | [Earlier [note]]({row}) {cell} |\n"
        ref = f'[prior]: <{row}> "Prior message"\n'
        public = "[pub]: https://example.org\n"
        source = (table + f"\nSee [this note][prior] and [prior].\n\n{ref}{public}\n{example}"
                  + f"\n[```]({row})\n\n[Public](https://example.org)\n\n{padding}\n")
        expected = (table.replace(f"[Earlier [note]]({row})", "Earlier [note]")
                    + f"\nSee this note and prior.\n\n\n{public}\n{example}"
                    + f"\n\\```\n\n[Public](https://example.org)\n\n{padding}\n")
        await bridge.publish("chat.outbound", {"text": source, "transport": _exact(77)})
        assert wire.methods() == ["sendDocument"]
        _, data, files = wire.calls[0]
        assert files["document"] == ("reply.md", expected.encode("utf-8"), "text/markdown")
        assert data["reply_to_message_id"] == 77
        assert bridge.records() == []
    _run(scenario)


@pytest.mark.parametrize("event,chat_id", [
    ({"role": "system"}, "42"), ({"is_progress": True}, "42"),
    ({"markdown": False}, "42"), ({}, "-42"),
])
def test_non_authored_or_non_private_table_keeps_ordinary_delivery(tmp_path, monkeypatch, event, chat_id):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE, TELEGRAM_CHAT_ID=chat_id, TELEGRAM_MIRROR_PROGRESS="on")
        wire.attach(bridge)
        await bridge.publish("chat.outbound", {"text": _TABLE, **event})
        assert wire.methods() == ["sendMessage"]
        assert wire.calls[0][1]["chat_id"] == chat_id
    _run(scenario)


@pytest.mark.parametrize("suffix,visible", [
    ("", "Value: B"),
    (" surplus |", "[3]: surplus"),
    ("\n\n<tg-button>Text</tg-button>", "&lt;tg-button&gt;Text&lt;/tg-button&gt;"),
    ("\n\n![photo][ref]\n\n[ref]: https://example.com/image.png", "![photo][ref]"),
    ("\n\nRead [the note](row:1@2026-01-01T10:00:00+00:00#123456abcdef)", "Read the note"),
])
def test_compatibility_retains_inline_format_and_ineligible_content(tmp_path, monkeypatch, suffix, visible):
    async def scenario():
        wire = Wire(monkeypatch, *([_rejection(404)] if not suffix else []))
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        source = "`literal` [source](https://example.com)\n\n" + _TABLE + suffix
        await bridge.publish("chat.outbound", {"text": source})
        assert wire.methods() == (["sendRichMessage"] if not suffix else []) + ["sendMessage"]
        data = wire.calls[-1][1]
        assert '<code>literal</code> <a href="https://example.com">source</a>' in data["text"]
        assert visible in data["text"] and "reply_markup" not in data
        assert "row:1@" not in data["text"]
        assert json.loads(data["link_preview_options"]) == {"is_disabled": True}
    _run(scenario)


def test_compatibility_of_header_only_table_keeps_row_link_label(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        source = "| [Note](row:1@2026-01-01T10:00:00+00:00#123456abcdef) |\n| --- |"
        await bridge.publish("chat.outbound", {"text": source})
        assert wire.methods() == ["sendMessage"]
        assert "Note" in wire.calls[0][1]["text"] and "row:1@" not in wire.calls[0][1]["text"]
    _run(scenario)


def test_rich_text_limit_counts_characters_not_utf8_bytes(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        source = "Форматирование " * 1300
        assert len(source) < 32768 < len(source.encode("utf-8"))
        await bridge.publish("chat.outbound", {"text": source})
        assert wire.methods() == ["sendRichMessage"]
        assert json.loads(wire.calls[0][1]["rich_message"])["markdown"] == source
    _run(scenario)


def test_origin_over_rich_limit_still_uses_ordinary_text_fallback(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        await bridge.publish("chat.outbound", {"text": "a" * 32768, "message_origin": {"label": "Main"}})
        assert len(wire.calls) > 1 and set(wire.methods()) == {"sendMessage"}
        prefix = "<i>Main</i>\n"
        assert all(data["text"].startswith(prefix) for _, data, _ in wire.calls)
        assert "".join(data["text"].removeprefix(prefix) for _, data, _ in wire.calls) == "a" * 32768
    _run(scenario)


@pytest.mark.parametrize("fence", ["~~~", "````"])
def test_table_syntax_in_a_short_code_fence_stays_on_the_ordinary_route(tmp_path, monkeypatch, fence):
    async def scenario():
        wire = Wire(monkeypatch)
        bridge = _Bridge(tmp_path / "state", _BASE)
        wire.attach(bridge)
        await bridge.publish("chat.outbound", {"text": f"{fence}text\n{_TABLE}\n{fence}"})
        assert wire.methods() == ["sendMessage"]
    _run(scenario)


def test_stable_pending_multipart_reply_keeps_its_recorded_format(tmp_path, monkeypatch):
    async def scenario():
        wire = Wire(monkeypatch, None, "connect")
        state = tmp_path / "state"
        before = _Bridge(state, _BASE)
        wire.attach(before)
        with monkeypatch.context() as legacy:
            legacy.setattr(before.module("telegram_outbox")._Operation, "uses_authored_markdown", False)
            await before.publish("chat.outbound", {"text": _LONG, "markdown": True})
        [waiting] = before.waiting()
        # A Stable 7.13.3 record lacks the new format field.
        path = state / "outbox" / f"{waiting['id']}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        del saved["authored_markdown"]
        path.write_text(json.dumps(saved), encoding="utf-8")

        after = _Bridge(state, _BASE)
        wire.attach(after)
        await after.drain()
        assert wire.methods() == ["sendMessage"] * 4
        assert wire.calls[1] == wire.calls[2]
        assert [data["text"] for _, data, _ in wire.calls[:1] + wire.calls[2:]] == (
            before.telegram_api.message_chunks(_LONG, "HTML")
        )
        assert after.records() == []
        await after.stop()
    _run(scenario)

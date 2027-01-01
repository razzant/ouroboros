"""The outbound journal (skills/telegram/lib/telegram_outbox.py) against a Bot API origin on loopback.

The shipped ``register()`` wiring, handlers, client, HTTPX and journal run; only the Bot API origin (an asyncio
server on 127.0.0.1 named by TELEGRAM_API_BASE) and the journal's clock are substituted. The origin refuses
connections (its listener closed), closes a connection after reading a request, answers 429 with retry_after,
a 5xx or a refusal, or hangs; one test kills a real child process during a request. Nothing leaves the
machine; no owner token or setting is read.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import pytest

from tests._telegram_bridge import (
    _BOT,
    _LONG,
    _Bridge,
    _closed_base,
    _exact,
    _not_delivered,
    _Origin,
    _run,
    _until,
)

_REPO = Path(__file__).resolve().parents[1]


def test_a_reply_that_never_left_waits_and_arrives_once_when_telegram_answers(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": "nothing mirrored", "is_progress": True, "transport": {}})
        assert bridge.files() == []  # a message the bridge does not send is never journaled
        await bridge.publish("chat.outbound", {"text": "The answer.", "transport": {}, "row_address": "row:a"})
        [record] = bridge.records()
        assert (record["state"], record["parts"][0]["state"], record["reason"]) == ("retry_wait", "retry_wait", "ConnectError")
        fields = bridge.plugin._connection_fields(bridge.api)
        assert fields["delivery_status"] == "1 waiting to be sent (can't reach Telegram); next try in 5 s"
        assert _not_delivered(bridge) == "No recent delivery issues."  # what waits is no issue, nor arrived yet
        assert "The answer" not in json.dumps({key: value for key, value in fields.items() if key != "bridge"})
        assert any("Telegram delivery waits (ConnectError)" in message for _level, message in bridge.api.logs)
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["The answer."]
        assert bridge.records() == [] and bridge.files() == []  # delivered: nothing is kept
        assert bridge.plugin._connection_fields(bridge.api)["delivery_status"] == "Nothing waits to be sent"
        assert ("info", "Telegram delivery resumed after ConnectError.") in bridge.api.logs
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("answer", ["close", "502"])
def test_an_answer_that_may_follow_delivery_is_unknown_and_never_sent_again(tmp_path, answer):
    async def scenario():
        async with _Origin([answer]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish("chat.outbound", {"text": "Maybe delivered.", "transport": {}})
            await bridge.publish("chat.outbound", {"text": "Next one.", "transport": {}})
            bridge.now += 7 * 24 * 3600
            bridge.start()
            await asyncio.sleep(0.2)  # the sender is free to act: nothing of the first is due
        assert [form["text"] for form in origin.sent()] == ["Maybe delivered.", "Next one."]
        [record] = bridge.records()
        assert (record["state"], record["parts"][0]["state"], record["held"]) == ("unknown", "unknown", True)
        # No row in the app holds these words: their only copy stays, never sent again; the record has no words.
        assert bridge.files() == [f"{record['id']}.event.json", f"{record['id']}.json"]
        assert "Maybe delivered" not in (bridge.state / "outbox" / f"{record['id']}.json").read_text(encoding="utf-8")
        assert bridge.plugin._connection_fields(bridge.api)["delivery_status"] == (
            "1 recent delivery issue (see Delivery issues)")  # never "did not arrive": it may have
        assert _not_delivered(bridge).endswith(" · Reply\nMay not have arrived (no clear answer from Telegram; not sent "
                                               "again). Only copy kept on this computer (Kept copies).")
        await bridge.stop()
    _run(scenario)


def test_flood_control_waits_exactly_its_retry_after(tmp_path):
    async def scenario():
        async with _Origin(["429:7"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish("chat.outbound", {"text": "Slow down.", "transport": {}})
            assert bridge.outbox.summary()["cause"] == "HTTP 429"
            assert bridge.outbox.summary()["retry_in_sec"] == 7
            bridge.now += 6
            assert bridge.outbox._next()[0] is None  # not before Telegram's own wait
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["Slow down.", "Slow down."]
        assert origin.next_id == 501 and bridge.records() == []
        await bridge.stop()
    _run(scenario)


def test_a_long_reply_resumes_at_its_first_unsent_part(tmp_path):
    async def scenario():
        async with _Origin(close_after=1) as first, _Origin() as second:
            bridge = _Bridge(tmp_path / "state", first.base)
            await bridge.publish("chat.outbound", {"text": _LONG, "transport": {}})
            [record] = bridge.records()
            assert [part["state"] for part in record["parts"]] == ["confirmed", "retry_wait"]
            bridge.serve(second.base)
            await bridge.drain()
        chunks = bridge.telegram_api.message_chunks(_LONG, "HTML")
        assert len(chunks) == 3
        assert [form["text"] for form in first.sent()] == chunks[:1]  # the delivered part is never resent
        assert [form["text"] for form in second.sent()] == chunks[1:]
        await bridge.stop()
    _run(scenario)


# What the bridge before 1.6.19 saved for a photo with 1500 characters of caption that never left (its own record, e210776aa).
_FORMER_PHOTO = {"n": 0, "method": "sendPhoto", "state": "retry_wait", "attempts": 1,
                 "fingerprint": "5af87c7265af65418f0d946aabb7aa0eb119e43021858a47e5d338bc9e92cf7e"}


@pytest.mark.parametrize("saved", ["nothing left", "refused, its other form waits", "the text left",
                                   "the owner's chat changed"])
def test_a_photo_the_former_bridge_saved_with_its_caption_still_arrives_whole(tmp_path, saved):
    """Telegram refuses a caption over 1024, so it goes as a message of its own first. A send saved in the former
    form starts over while nothing of it has left, also once Telegram refused it and its document form waits; one whose
    text already left goes on with its photo alone; one waiting for another chat than today's stays stopped, as any
    changed send does."""
    photo = {"image_base64": base64.b64encode(b"photo").decode(), "mime": "image/png", "transport": {}}
    caption = "short, but measured longer before" if saved == "the text left" else "x" * 1500

    async def always_text_first(client, chat_id, words):
        await client.send_message(chat_id, words)
        return ""

    async def scenario():
        async with _Origin(["ok", "429:1"]) as first, _Origin() as second:
            former = _Bridge(tmp_path / "state", first.base if saved == "the text left" else _closed_base())
            if saved == "the text left":
                former.telegram_api.TelegramClient.media_caption = always_text_first
            await former.publish("chat.photo", {**photo, "caption": caption})
            [record] = former.records()
            await former.stop()
            if saved != "the text left":
                path = tmp_path / "state" / "outbox" / f"{record['id']}.json"
                parts = [_FORMER_PHOTO] if saved != "refused, its other form waits" else [
                    {**_FORMER_PHOTO, "state": "refused"}, {**_FORMER_PHOTO, "n": 1, "method": "sendDocument"}]
                path.write_text(json.dumps({**record, "parts": parts}), encoding="utf-8")
            bridge = _Bridge(tmp_path / "state", second.base,
                             **({"TELEGRAM_CHAT_ID": "43"} if saved == "the owner's chat changed" else {}))
            await bridge.drain()
            await bridge.stop()
        if saved == "the owner's chat changed":
            [stopped] = bridge.records()
            assert stopped["reason"] == "changed" and not any(name.startswith("send") for name in second.methods())
            return
        assert bridge.records() == []
        sent = [name for name in (*first.methods(), *second.methods()) if name.startswith("send")]
        assert sent == ["sendMessage", *(["sendPhoto"] if saved == "the text left" else []), "sendPhoto"]
        assert [form["text"] for form in (*first.sent(), *second.sent())] == [caption], "the words arrive once"
        [picture] = [body for name, _path, _form, body in second.requests if name == "sendPhoto"]
        assert b"photo" in picture and caption.encode() not in picture
    _run(scenario)


def test_a_links_row_with_only_a_sign_in_place_reaches_the_phone_as_its_line(tmp_path):
    """A conversation's sign-in button alone (no address beside it) is admitted and sent as the line saying where to
    finish it (lib/telegram_places.py), through the real subscription and outbox."""
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.links", {"title": "Calendar needs Google", "transport": {},
                                            "actions": [{"label": "Sign in to Google", "place": "skill-sign-in/calendar/google"}]})
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.drain()
        [line] = origin.sent()
        assert line["text"].startswith("Sign in to Google: finish this on the computer running Ouroboros")
        assert "reply_markup" not in line and bridge.records() == []
        await bridge.stop()
    _run(scenario)


def test_media_links_and_a_quiz_card_wait_in_order_and_arrive_once(tmp_path):
    quiz = {"quiz_id": "q1", "task_id": "task-1", "question": "Which db?", "transport": {},
            "options": [{"label": "sqlite"}, {"label": "postgres"}]}

    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.photo", {"image_base64": base64.b64encode(b"PNG-BYTES").decode(),
                                            "caption": "chart", "transport": {}})
        await bridge.publish("chat.document", {"file_base64": base64.b64encode(b"DOC-BYTES").decode(),
                                               "filename": "notes.txt", "transport": {}})
        await bridge.publish("chat.links", {"title": "Links", "transport": {},
                                            "actions": [{"label": "Docs", "url": "https://example.org/docs"}]})
        await bridge.publish("chat.quiz", quiz)
        # The host's answer arrives while the card itself still waits: kept for the card (no outbox record of its
        # own), it is applied once the card exists.
        await bridge.publish("chat.quiz_state", {"quiz_id": "q1", "task_id": "task-1", "state": "answered",
                                                 "answered_index": 1})
        assert [record["state"] for record in bridge.records()] == ["retry_wait", "pending", "pending", "pending"]
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.drain()
        assert origin.methods() == ["sendPhoto", "sendDocument", "sendMessage", "sendMessage", "editMessageText"]
        assert b"PNG-BYTES" in origin.requests[0][3] and b"DOC-BYTES" in origin.requests[1][3]
        links, card = origin.sent()
        assert "https://example.org/docs" in links["reply_markup"] and "Which db?" in card["text"]
        quiz_module = bridge.module("telegram_quiz")
        remembered = quiz_module.quiz_for_token(bridge.api, _BOT, quiz_module.mint_token("task-1", "q1"))
        assert remembered["message_id"] == 504 and origin.sent("editMessageText")[0]["message_id"] == "504"
        assert bridge.records() == [] and bridge.files() == []
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("fact,tail", [
    ({"state": "answered", "answered_index": 1}, "\nAnswered: 2. postgres"),
    ({"state": "closed", "closed_reason": "Plan changed."}, "\nQuestion closed.\nPlan changed."),
], ids=["answered", "closed"])
@pytest.mark.parametrize("restart", [False, True], ids=["same-load", "new-load"])
def test_a_settled_edit_that_waits_is_retried_when_its_card_is_created_again(tmp_path, fact, tail, restart):
    """The host's fact reaches the bridge before its card exists (kept for the card), the card is sent and its
    settling edit meets flood control. The retry runs the card's handler again on its saved event, which
    creates the card again: that never takes back the remembered state, so the same edit goes out, once, even
    after a restart took what the first load kept in memory."""
    quiz = {"quiz_id": "q1", "task_id": "task-1", "question": "Which db?", "transport": {},
            "options": [{"label": "sqlite"}, {"label": "postgres"}]}

    async def scenario():
        async with _Origin(["ok", "429:3"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish("chat.quiz_state", {"quiz_id": "q1", "task_id": "task-1", **fact})
            assert origin.requests == [] and bridge.files() == []  # no card yet: no outbox record; kept for the card
            await bridge.publish("chat.quiz", quiz)
            [record] = bridge.records()
            assert [(part["method"], part["state"]) for part in record["parts"]] == [
                ("sendMessage", "confirmed"), ("editMessageText", "retry_wait")]
            if restart:  # new modules: what the first load kept in memory is gone
                bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.drain()
        assert origin.methods() == ["sendMessage", "editMessageText", "editMessageText"]  # the card itself once
        refused, retried = origin.sent("editMessageText")
        assert retried == refused and retried["text"].endswith(tail)
        assert json.loads(retried["reply_markup"]) == {"inline_keyboard": []}  # no buttons left to tap
        quiz_module = bridge.module("telegram_quiz")
        remembered = quiz_module.quiz_for_token(bridge.api, _BOT, quiz_module.mint_token("task-1", "q1"))
        assert remembered["state"] == fact["state"] and remembered.get("answered_index") == fact.get("answered_index")
        assert bridge.records() == [] and bridge.files() == []  # delivered whole
        await bridge.stop()
    _run(scenario)


def test_a_waiting_reply_keeps_its_native_reply_source_and_label(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        state = bridge.module("telegram_state")
        for owner_message in (10, 11):  # the owner's earlier and latest messages in this chat
            state._remember_message(bridge.api, _BOT, 42, owner_message, {
                "direction": "in", "chat_id": 1, "kind": "message", "row_address": f"row:owner-{owner_message}"})
        answer = {"text": "Earlier answer.", "transport": {}, "chat_id": 1, "row_address": "row:answer",
                  "task_id": "task-a", "reply_to": {"role": "user", "address": "row:owner-10", "chat_id": 1},
                  "message_origin": {"label": "Ремонт доставки"}}
        note = {"text": "A note.", "transport": {}, "chat_id": 1, "row_address": "row:note", "task_id": "task-b"}
        await bridge.publish("chat.outbound", answer)
        await bridge.publish("chat.outbound", note)
        first, second = bridge.records()
        saved = json.loads((bridge.state / "outbox" / f"{first['id']}.event.json").read_text(encoding="utf-8"))
        assert saved == answer  # the event as published, its label and reply facts included
        assert first["source"] == {"task_id": "task-a", "row_address": "row:answer", "reply_to": "row:owner-10"}
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.drain()
        sent_answer, sent_note = origin.sent()
        assert sent_answer["reply_to_message_id"] == "10" and "reply_to_message_id" not in sent_note
        ref = state._message_ref(bridge.api, _BOT, 42, 501)
        assert (ref["row_address"], ref["task_id"], ref["reply_to"], ref["native_reply_id"]) == (
            "row:answer", "task-a", "row:owner-10", 10)
        assert state._reply_reference(bridge.api, _BOT, 42, 502) == "row:note"
        await bridge.stop()
    _run(scenario)


def test_a_later_message_never_overtakes_one_that_waits(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": "first", "transport": {}})
        async with _Origin() as origin:
            bridge.serve(origin.base)  # Telegram is back, but the first message is not due yet
            await bridge.publish("chat.outbound", {"text": "second", "transport": {}})
            assert origin.requests == [] and [record["state"] for record in bridge.records()] == ["retry_wait", "pending"]
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["first", "second"]
        await bridge.stop()
    _run(scenario)


def test_an_ended_sender_never_holds_later_messages_behind_what_waits(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": "first", "transport": {}})
        bridge.start()
        await asyncio.sleep(0.1)  # the sender runs and sleeps until the first message is due
        await bridge.stop()  # its restarts spent: nothing runs what waits until the next load
        assert bridge.outbox._sender_down
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.publish("chat.outbound", {"text": "second", "transport": {}})
        assert [form["text"] for form in origin.sent()] == ["second"]
        assert [record["state"] for record in bridge.records()] == ["retry_wait"]  # kept for the next load
    _run(scenario)


def test_a_stop_that_lands_with_a_wake_ends_the_sender(tmp_path):
    """Unload or restart cancels the sender; a wake in the same turn of the loop never keeps it alive."""
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": "waits for its retry", "transport": {}})
        bridge.start()
        await _until(lambda: bridge.outbox.summary()["loaded"])
        await asyncio.sleep(0.05)  # it sleeps until the retry is due, or until woken
        bridge.outbox.wake()
        bridge.sender.cancel()
        await asyncio.wait_for(asyncio.gather(bridge.sender, return_exceptions=True), timeout=5)
        assert bridge.outbox._sender_down
    _run(scenario)


def test_a_new_load_delivers_what_waited_at_the_last_stop(tmp_path):
    async def scenario():
        before = _Bridge(tmp_path / "state", _closed_base())
        await before.publish("chat.outbound", {"text": "Survives the restart.", "transport": {}})
        async with _Origin() as origin:
            after = _Bridge(tmp_path / "state", origin.base)  # new modules, PluginAPI and journal on the same state
            await after.drain()
        assert [form["text"] for form in origin.sent()] == ["Survives the restart."]
        assert after.files() == []
        await after.stop()
    _run(scenario)


_CHILD = """
import asyncio, sys
sys.path.insert(0, sys.argv[1])
from tests.test_telegram_outbox import _Bridge, _LONG
from pathlib import Path

async def main():
    bridge = _Bridge(Path(sys.argv[2]), sys.argv[3])
    await bridge.publish("chat.outbound", {"text": _LONG, "transport": {}})

asyncio.run(main())
"""


_CHILD_BUSY = """
import asyncio, sys
sys.path.insert(0, sys.argv[1])
from tests.test_telegram_outbox import _Bridge, _until
from pathlib import Path

async def main():
    bridge = _Bridge(Path(sys.argv[2]), sys.argv[3])
    first = asyncio.ensure_future(bridge.publish("chat.outbound", {"text": "first, hangs", "transport": {}}))
    await _until(lambda: bridge.outbox._fifo().locked() and bridge.records())
    await bridge.publish("chat.outbound", {"text": "nothing mirrored", "is_progress": True, "transport": {}})
    await bridge.publish("chat.outbound", {"text": "second, waits", "transport": {}})
    print("ACCEPTED", flush=True)
    await first

asyncio.run(main())
"""


def test_an_event_waiting_behind_a_hung_request_is_saved_before_it_waits_and_survives_a_kill(tmp_path):
    """Process boundary: the second event is on disk before it waits for the first one's hung request, so a
    kill loses neither; the filtered event in between is never saved, so it can never become a send."""
    async def scenario():
        state = tmp_path / "state"
        async with _Origin(["hang"]) as origin:
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-c", _CHILD_BUSY, str(_REPO), str(state), origin.base, cwd=str(_REPO),
                stdout=asyncio.subprocess.PIPE, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            try:
                await asyncio.wait_for(origin.hanging.wait(), timeout=30)
                assert (await asyncio.wait_for(child.stdout.readline(), timeout=30)).strip() == b"ACCEPTED"
            finally:
                child.kill()
                await child.wait()
            saved = sorted((json.loads(path.read_text(encoding="utf-8")) for path in (state / "outbox").glob("*.json")
                            if not path.name.endswith(".event.json")), key=lambda record: record["seq"])
            assert [(record["state"], [part["state"] for part in record["parts"]]) for record in saved] == [
                ("sending", ["sending"]), ("pending", [])]
            bridge = _Bridge(state, origin.base)
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["first, hangs", "second, waits"]
        [first] = bridge.records()
        assert [(part["state"], part.get("reason")) for part in first["parts"]] == [("unknown", "interrupted")]
        await bridge.stop()
    _run(scenario)


def test_a_part_in_flight_when_the_process_is_killed_is_unknown_and_the_rest_arrive(tmp_path):
    """Process boundary: SIGKILL (TerminateProcess) during the second part's request leaves the saved
    ``sending`` record on disk; the next load never sends that part again and delivers the third."""
    async def scenario():
        state = tmp_path / "state"
        async with _Origin(["ok", "hang"]) as origin:
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-c", _CHILD, str(_REPO), str(state), origin.base, cwd=str(_REPO),
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
            try:
                await asyncio.wait_for(origin.hanging.wait(), timeout=30)
            finally:
                child.kill()
                await child.wait()
            [on_disk] = [json.loads(path.read_text(encoding="utf-8")) for path in (state / "outbox").glob("*.json")
                         if not path.name.endswith(".event.json")]
            assert [part["state"] for part in on_disk["parts"]] == ["confirmed", "sending"]
            bridge = _Bridge(state, origin.base)
            bridge.start()
            await _until(lambda: len(origin.sent()) == 3)
            await _until(lambda: not bridge.waiting())
        chunks = bridge.telegram_api.message_chunks(_LONG, "HTML")
        assert [form["text"] for form in origin.sent()] == chunks  # each part reached Telegram exactly once
        [record] = bridge.records()
        assert [(part["state"], part.get("reason")) for part in record["parts"]] == [
            ("confirmed", None), ("unknown", "interrupted"), ("confirmed", None)]
        assert record["state"] == "unknown"
        await bridge.stop()
    _run(scenario)


def _failing_journal(bridge, *, after: int = 0, cleanup: bool = True) -> None:
    """From the journal write after the first ``after`` on, the disk refuses; so does every removal unless ``cleanup``."""
    module = bridge.module("telegram_outbox")
    real_write, real_unlink, writes = module._write_private, module._unlink, []

    def write(path, content):
        writes.append(path.name)
        if len(writes) > after:
            raise PermissionError("read-only state")
        real_write(path, content)

    def unlink(path):
        if not cleanup:
            raise PermissionError("read-only state")
        real_unlink(path)

    module._write_private, module._unlink = write, unlink


def test_a_message_the_outbox_cannot_save_is_not_sent_and_the_status_says_so(tmp_path):
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            _failing_journal(bridge)
            await bridge.publish("chat.outbound", {"text": "Unsaved.", "transport": {}})
        assert origin.requests == [] and bridge.records() == []  # fails closed: nothing without a saved record
        assert bridge.plugin._connection_fields(bridge.api)["delivery_status"] == (
            "Degraded: the outbox can't save (PermissionError), so nothing new is sent. "
            "1 not sent because the outbox couldn't hold them. 1 recent delivery issue (see Delivery issues)")
        # The disk took no record of it either: it is named for this load only, and no copy is claimed.
        assert _not_delivered(bridge).endswith(" · Reply\nNot sent: the outbox couldn't save it. No copy was kept.")
        assert any("was not sent: the outbox could not hold it" in message for _level, message in bridge.api.logs)
    _run(scenario)


def test_a_saved_message_never_goes_out_while_its_sending_state_cannot_be_saved(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": "Saved once.", "transport": {}})
        assert [record["state"] for record in bridge.records()] == ["retry_wait"]
        async with _Origin() as origin:
            bridge.serve(origin.base)
            _failing_journal(bridge, cleanup=False)  # and nothing written before can be removed
            bridge.start()
            bridge.now += 5
            bridge.outbox.wake()
            await _until(lambda: bridge.outbox.summary()["fault"] == "PermissionError")
            await asyncio.sleep(0.2)
            assert origin.requests == []  # its retry could not save "sending" first: nothing left
            assert bridge.plugin._connection_fields(bridge.api)["delivery_status"].startswith(
                "Degraded: the outbox can't save (PermissionError)")
            await bridge.stop()
            after = _Bridge(tmp_path / "state", origin.base)  # a new load, with a disk that works again
            await after.drain()
        assert [form["text"] for form in origin.sent()] == ["Saved once."]
        await after.stop()
    _run(scenario)


def test_a_delivered_part_whose_outcome_cannot_be_saved_is_never_sent_again(tmp_path):
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            _failing_journal(bridge, after=3, cleanup=False)  # event, custody and sending; no outcome
            await bridge.publish("chat.outbound", {"text": "Delivered once.", "transport": {}})
            assert [form["text"] for form in origin.sent()] == ["Delivered once."]
            assert bridge.plugin._connection_fields(bridge.api)["delivery_status"].startswith("Degraded")
            after = _Bridge(tmp_path / "state", origin.base)
            await after.drain()
        assert [form["text"] for form in origin.sent()] == ["Delivered once."]
        [record] = after.records()
        assert [(part["state"], part.get("reason")) for part in record["parts"]] == [("unknown", "interrupted")]
        await after.stop()
    _run(scenario)


def test_an_edit_whose_answer_was_lost_is_never_followed_by_another_request(tmp_path):
    async def scenario():
        async with _Origin(["ok", "close"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base, TELEGRAM_SILENT_MODE="on", TELEGRAM_MIRROR_PROGRESS="on")
            progress = {"is_progress": True, "task_id": "t1", "transport": {}}
            await bridge.publish("chat.outbound", {"text": "step one", **progress})
            await bridge.publish("chat.outbound", {"text": "step two", **progress})  # replaces step one by an edit
        assert origin.methods() == ["sendMessage", "editMessageText"]  # no plain-text edit, no fresh message
        assert origin.sent("editMessageText")[0]["message_id"] == "501"
        [record] = bridge.records()
        assert [(part["method"], part["state"]) for part in record["parts"]] == [("editMessageText", "unknown")]
        assert _not_delivered(bridge).endswith(
            " · Progress note\nMay not have arrived (no clear answer from Telegram; not sent again).")
        assert not record.get("held") and f"{record['id']}.event.json" not in bridge.files()  # telemetry: not kept
    _run(scenario)


def test_refused_expired_and_changed_operations_are_never_sent(tmp_path):
    async def scenario():
        async with _Origin(["403"]) as origin:
            refused = _Bridge(tmp_path / "refused", origin.base)
            await refused.publish("chat.outbound", {"text": "Blocked.", "transport": {}})
            assert [(record["state"], record["parts"][0]["status"]) for record in refused.records()] == [("refused", 403)]
            assert ("error", "Telegram outbound error: Telegram API sendMessage returned HTTP 403.") in refused.api.logs

        expired = _Bridge(tmp_path / "expired", _closed_base())
        await expired.publish("chat.outbound", {"text": "Too late.", "transport": {}})
        expired.now += 24 * 3600 + 1
        async with _Origin() as late:
            expired.serve(late.base)
            await expired.drain()
        assert late.requests == [] and [record["reason"] for record in expired.records()] == ["expired"]

        async with _Origin(close_after=1) as first, _Origin() as second:
            changed = _Bridge(tmp_path / "changed", first.base)
            await changed.publish("chat.outbound", {"text": _LONG, "transport": {}})
            [record] = changed.records()
            saved = changed.state / "outbox" / f"{record['id']}.event.json"
            saved.write_text(json.dumps({"text": "other words " + _LONG, "transport": {}}), encoding="utf-8")
            changed.serve(second.base)
            await changed.drain()
        assert second.requests == []  # the saved part no longer matches: nothing else is sent
        assert [(record["state"], record["reason"]) for record in changed.records()] == [("failed", "changed")]
        for bridge in (refused, expired, changed):
            await bridge.stop()
    _run(scenario)


def test_what_no_bot_took_yet_goes_out_whole_through_the_token_in_force(tmp_path):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        await bridge.publish("chat.outbound", {"text": _LONG, "transport": {}})
        bridge.api.granted["TELEGRAM_BOT_TOKEN"] = "654321:OTHER-BOT-TOKEN"
        assert bridge.plugin.binding_for(bridge.api).read_now(bridge.api)
        async with _Origin(close_after=1) as first, _Origin() as second:
            bridge.serve(first.base)  # the new bot's first part arrives, then its connection fails again
            bridge.start()
            bridge.now += 5
            bridge.outbox.wake()
            await _until(lambda: len(first.sent()) == 1 and bridge.waiting() and not bridge.outbox._fifo().locked())
            bridge.serve(second.base)
            await bridge.drain()
        chunks = bridge.telegram_api.message_chunks(_LONG, "HTML")
        assert [form["text"] for form in first.sent() + second.sent()] == chunks
        assert {path.split("/")[1] for _method, path, _form, _body in first.requests + second.requests} == {
            "bot654321:OTHER-BOT-TOKEN"}
        assert bridge.records() == []  # delivered whole: the old bot never took a part of it
        await bridge.stop()
    _run(scenario)


def test_an_exact_replys_parts_keep_their_first_anchor_and_a_delivered_part_is_never_resent(tmp_path):
    async def scenario():
        async with _Origin(close_after=1) as first, _Origin() as second:
            bridge = _Bridge(tmp_path / "state", first.base)
            state = bridge.module("telegram_state")
            state._set_subagent_msg(bridge.api, _BOT, 42, "helper", 77)  # the helper's card as the answer leaves
            await bridge.publish("chat.outbound", {"text": _LONG, "transport": _exact(), "row_address": "row:answer"})
            [record] = bridge.records()
            assert [part["state"] for part in record["parts"]] == ["confirmed", "retry_wait"]
            assert (record["native_reply_id"], record["reply_fallback_id"]) == (77, 10)
            state._set_subagent_msg(bridge.api, _BOT, 42, "helper", 99)  # the card moved while the rest waited
            bridge.serve(second.base)
            await bridge.drain()
        sent = first.sent() + second.sent()
        assert len(first.sent()) == 1 and len(sent) == 3, "the delivered part is never resent"
        assert {(form["reply_to_message_id"], form["allow_sending_without_reply"]) for form in sent} == {("77", "false")}
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("script, expected", [
    (["missing"], [("77", "false"), ("10", "false")]),        # gone before anything arrived: his own message, once
    (["ok", "missing"], [("77", "false"), ("77", "false")]),  # after a delivered part no other anchor: refused
], ids=["before-any-part", "after-a-delivered-part"])
def test_a_missing_helper_card_gives_way_to_the_owners_message_only_before_any_part(tmp_path, script, expected):
    async def scenario():
        async with _Origin(script) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            text = "Short answer." if len(script) == 1 else _LONG
            await bridge.publish("chat.outbound", {"text": text, "transport": _exact(77), "row_address": "row:answer"})
            await bridge.drain()
        assert [(form["reply_to_message_id"], form["allow_sending_without_reply"]) for form in origin.sent()] == expected
        if len(script) == 1:
            assert bridge.records() == []  # confirmed through the one fallback
            assert bridge.module("telegram_state")._message_ref(bridge.api, _BOT, 42, 501)["native_reply_id"] == 10
        else:
            [record] = bridge.records()
            assert record["state"] == "refused" and [part["state"] for part in record["parts"]] == ["confirmed", "refused"]
        await bridge.stop()
    _run(scenario)


def test_an_exact_replys_turn_never_leaves_through_another_bot_or_chat(tmp_path):
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            other_bot, other_chat = {**_exact(), "bot_id": "654321"}, {**_exact(), "conversation_id": "43"}
            for transport in (other_bot, other_chat):
                await bridge.publish("chat.outbound", {"text": "Not through this one.", "transport": transport})
            await bridge.drain()
        assert origin.sent() == [], "the client of the token in force refuses both where it is built"
        assert [(record["state"], record["reason"], record["parts"]) for record in bridge.records()] == [
            ("failed", "telegram_destination_unavailable", [])] * 2, "the journal says not delivered, never accepted"
        assert sum("is not the current one" in message for _level, message in bridge.api.logs) == 2
        await bridge.stop()
    _run(scenario)


def test_a_message_whose_handler_ends_before_its_next_part_is_never_confirmed_whole(tmp_path):
    """A stop fell between the first part's answer and the next part's request; after it another bot is in force,
    so the exact Reply's turn ends before asking for anything: its delivered part keeps its receipt and the rest
    stays content, kept and shown, never counted delivered (only a handler that finished confirms the whole)."""
    async def scenario():
        async with _Origin(close_after=1) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish("chat.outbound", {"text": _LONG, "transport": _exact(), "row_address": "row:answer"})
            [record] = bridge.records()
            await bridge.stop()
        path = tmp_path / "state" / "outbox" / f"{record['id']}.json"
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["parts"][0]["state"] == "confirmed"
        saved.update(state="sending", parts=saved["parts"][:1])  # as written just before the next part's request
        path.write_text(json.dumps(saved), encoding="utf-8")
        async with _Origin() as later:
            again = _Bridge(tmp_path / "state", later.base, token="654321:OTHER-BOT-TOKEN")
            await again.drain()
        [ended] = again.records()
        assert (ended["state"], ended["reason"]) == ("failed", "telegram_destination_unavailable")
        assert [(part["state"], part["message_id"]) for part in ended["parts"]] == [("confirmed", 501)]
        assert ended["held"] is True and f"{record['id']}.event.json" in again.files(), "the rest stays content"
        assert later.sent() == [] and again.outbox.summary()["delivered"] == 0
        await again.stop()
    _run(scenario)


def test_a_replaced_bot_never_continues_what_the_old_one_started(tmp_path):
    async def scenario():
        async with _Origin(close_after=1) as first, _Origin() as second:
            bridge = _Bridge(tmp_path / "state", first.base)
            await bridge.publish("chat.outbound", {"text": _LONG, "transport": {}})
            bridge.api.granted["TELEGRAM_BOT_TOKEN"] = "654321:OTHER-BOT-TOKEN"
            assert bridge.plugin.binding_for(bridge.api).read_now(bridge.api)  # the new token is accepted
            bridge.serve(second.base)
            await bridge.drain()
        assert len(first.sent()) == 1 and second.requests == []
        [record] = bridge.records()
        assert (record["state"], record["reason"], record["bot"]) == ("failed", "token_changed", _BOT)
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("limit", ["count", "bytes"])
def test_concurrent_publications_reserve_capacity_before_writing(tmp_path, monkeypatch, limit):
    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base())
        module = bridge.module("telegram_outbox")
        if limit == "bytes":
            monkeypatch.setattr(module, "MAX_ACTIVE_BYTES", 256)
        event = {"text": "Queued.", "transport": {}}
        size = len(json.dumps(event, ensure_ascii=False).encode())
        expected = 500 if limit == "count" else 256 // size
        await bridge.publish("chat.outbound", event)  # a due head holds the queue
        await asyncio.gather(*(bridge.publish("chat.outbound", event) for _ in range(520)))
        assert len(bridge.waiting()) == expected
        assert sum(r["payload_bytes"] for r in bridge.waiting()) == expected * size
        assert bridge.outbox.summary()["not_sent"] == 521 - expected
        assert bridge.outbox._capacity == {} and bridge.outbox._reserved == set()
        after = _Bridge(tmp_path / "state", _closed_base())
        after.outbox._load()
        assert len(after.waiting()) == expected  # the bound is durable too
    _run(scenario)


@pytest.mark.parametrize("fail_write", [False, True], ids=["saved", "write-failed"])
def test_cancelled_admission_keeps_its_reservation_until_the_writer_finishes(tmp_path, monkeypatch, fail_write):
    import threading

    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            module = bridge.module("telegram_outbox")
            monkeypatch.setattr(module, "MAX_ACTIVE", 1)
            bridge.start()
            await _until(lambda: bridge.outbox.summary()["loaded"])
            entered, release = threading.Event(), threading.Event()
            original = bridge.outbox._write_payload

            def write(record, payload):
                entered.set()
                assert release.wait(10)
                original(record, payload)
                if fail_write:
                    raise OSError("synthetic write failure after payload")

            monkeypatch.setattr(bridge.outbox, "_write_payload", write)
            event = {"image_base64": base64.b64encode(b"image").decode(), "transport": {}}
            sending = asyncio.create_task(bridge.publish("chat.photo", event))
            await _until(entered.is_set)
            sending.cancel()
            try:
                await bridge.publish("chat.photo", event)
                assert len(bridge.outbox._capacity) == 1 and not sending.done()
                assert bridge.outbox.summary()["not_sent"] == 1
                assert origin.requests == []
            finally:
                release.set()
                result = await asyncio.gather(sending, return_exceptions=True)
            assert isinstance(result[0], asyncio.CancelledError)
            assert bridge.outbox._capacity == {}
            if not fail_write:
                await _until(lambda: bridge.outbox.summary()["delivered"] == 1)
            await bridge.stop()
            after = _Bridge(tmp_path / "state", origin.base)
            if fail_write:
                # No saved bytes remain; each refused photo (the failed write, the one refused while it was
                # reserved) is named by its metadata only, never sent.
                assert not [name for name in bridge.files() if name.endswith(".event.json")]
                assert [(r["state"], r["reason"], r.get("held")) for r in bridge.records()] == [
                    ("failed", "journal OSError", None), ("failed", "full", None)]
                await after.publish("chat.photo", event)  # the failed reservation has been released
            await after.drain()
            assert origin.methods() == ["sendPhoto"]
            await after.stop()
    _run(scenario)


@pytest.mark.parametrize("topic,event,methods", [
    ("chat.outbound", {"text": "**Hello**"}, ["sendMessage", "sendMessage"]),
    ("chat.links", {"title": _LONG, "actions": [{"label": "Docs", "url": "https://example.org"}]},
     ["sendMessage"] * 4),
    ("chat.document", {"file_base64": base64.b64encode(b"audio").decode(), "filename": "voice.mp3"},
     ["sendAudio", "sendDocument"]),
])
def test_successful_fallback_replaces_its_refusal_after_reload(tmp_path, topic, event, methods):
    async def scenario():
        async with _Origin(["400", "429:2"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish(topic, {**event, "transport": {}})
            [record] = bridge.records()
            assert record["parts"][1]["replaces"] == 0
            if topic == "chat.document":  # saved by 1.4.13, before fallback links existed
                path = bridge.outbox._record_path(record)
                legacy = json.loads(path.read_text())
                legacy["parts"][1].pop("replaces")
                path.write_text(json.dumps(legacy))
            after = _Bridge(tmp_path / "state", origin.base)
            await after.drain()
            assert origin.methods() == methods + methods[-1:]
            assert after.outbox.summary()["delivered"] == 1 and after.records() == []
            assert after.plugin._connection_fields(after.api)["delivery_status"] == "Nothing waits to be sent"
            await after.stop()
    _run(scenario)


@pytest.mark.parametrize("script,state", [(["400", "close"], "unknown"), (["400", "ok", "403"], "refused")])
def test_fallback_does_not_hide_an_unknown_replacement_or_another_lost_part(tmp_path, script, state):
    async def scenario():
        async with _Origin(script) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            await bridge.publish("chat.outbound", {"text": _LONG, "transport": {}})
            [record] = bridge.records()
            assert record["state"] == state and bridge.outbox.summary()["delivered"] == 0
            before = list(origin.requests)
            after = _Bridge(tmp_path / "state", origin.base)
            await after.drain()
            assert origin.requests == before  # no retry of an unknown or refused part
            assert after.records()[0]["state"] == state
            await after.stop()
    _run(scenario)


def test_pre_request_failure_on_an_empty_queue_is_visible_but_filtered_events_are_not(tmp_path):
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base, TELEGRAM_PROXY="not-a-proxy")
            await bridge.publish("chat.outbound", {"text": "Cannot start.", "transport": {}})
            assert origin.requests == []
            assert bridge.outbox.summary()["failed"] == 1
            assert _not_delivered(bridge).endswith(
                " · Reply\nStopped before sending. Only copy kept on this computer (Kept copies).")
            after = _Bridge(tmp_path / "state", origin.base, TELEGRAM_MIRROR_MODE="telegram_only")
            after.outbox._load()
            await after.publish("chat.outbound", {"text": "Filtered web event.", "transport": {"source": "web"}})
            assert after.outbox.summary()["failed"] == 1 and len(after.records()) == 1
            assert origin.requests == []
    _run(scenario)


_IDS = {"task_id": "t", "quiz_id": "q"}
_QUIZ = {**_IDS, "question": "Which db?", "options": [{"label": "Yes"}], "wait_for_answer": True}
# What a queued event may say in my human's English: the pinned keys, the slot their wording keeps, and the events to
# publish; the last message of the last one is refused.
_WORDED = {
    "question": (["Question", "code:tg.quiz.hint"], "", [("chat.quiz", _QUIZ)]),
    "keyboard": (["Question", "code:tg.quiz.hint"], "", [("chat.quiz", {**_QUIZ, "question": "q" * 3900})]),
    "closed": (["Question closed."], "", [("chat.quiz", _QUIZ), ("chat.quiz_state", {**_IDS, "state": "closed"})]),
    "relay": (["Your message in {place}:"], " {place}", [("chat.outbound", {
        "role": "assistant", "text": "Passed on.", "system_type": "relay_entry", "relay": {"quotes": [{"text": "Look."}]}})]),
    "finish": (["Done"], "", [("chat.outbound", {
        "role": "system", "text": "Finished", "system_type": "project_completion_summary", "target_label": "Atlas",
        "completion_notice": {"neutral": False, "detail": "", "phase": "done"}})]),
    "stop": (["Stopped."], "", [("chat.outbound", {
        "role": "system", "text": "Stopped.", "notice": {"lines": [[{"template": "Stopped."}]]}})]),
    "pause": (["Paused."], "", [("chat.outbound", {
        "role": "system", "text": "Paused.", "system_type": "task_pause_notice", "pause_reason": "authority"})]),
}


def _pin(state, text, *keys):
    from ouroboros import i18n_memory as memory

    def write(doc):
        for key in keys:
            memory.set_owner_entry(doc, key, {"text": text})
        return doc
    memory.update_memory(state, "en", write, create=True)


@pytest.mark.parametrize("part", _WORDED)
def test_a_retry_says_the_english_its_event_was_accepted_with(tmp_path, monkeypatch, part):
    """Flood control, a connection that never left and a restart, with my human's wording changed before each next
    attempt: every request is the first one again. The saved event counts the words it carries, and carries no other."""
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "en-GB")
    state, (keys, slot, events) = tmp_path / "state", _WORDED[part]

    async def scenario():
        async with _Origin(["ok"] * (part in ("keyboard", "closed")) + ["429:3"]) as origin:
            bridge = _Bridge(state, origin.base, TELEGRAM_NOTIFY_TASKS="on")
            _pin(state, "Original" + slot, *keys)
            _pin(state, "Elsewhere", "A label of the window")
            for event in events:
                await bridge.publish(*event)
            [record] = bridge.records()
            saved = (state / "outbox" / f"{record['id']}.event.json").read_bytes()
            assert record["reason"] == "HTTP 429" and record["payload_bytes"] == len(saved) and b"Elsewhere" not in saved
            _pin(state, "Revised" + slot, *keys)
            bridge.serve(_closed_base())
            bridge.now += 60
            await bridge.outbox._resume(record)
            assert (record["state"], record["reason"]) == ("retry_wait", "ConnectError")
            _pin(state, "Newest" + slot, *keys)
            after = _Bridge(state, origin.base, TELEGRAM_NOTIFY_TASKS="on")
            await after.drain()
            await after.stop()
            assert after.records() == [] and after.files() == []
            *_, refused, retried = origin.sent("editMessageText" if part == "closed" else "sendMessage")
            assert refused == retried and "original" in refused["text"].lower()
    _run(scenario)


@pytest.mark.parametrize(("chosen", "ahead"), [("", False), ("", True), ("ru", True)],
                         ids=["refused-before", "waiting-before", "accepted-in-russian"])
def test_an_event_saved_without_my_humans_english_says_it_as_written(tmp_path, monkeypatch, chosen, ahead):
    """A queue the former bridge left, or one filled under another language: a card already refused once, or still
    without a request behind another message. Wordings pinned since change none of its attempts."""
    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", chosen)
    state = tmp_path / "state"

    async def scenario():
        async with _Origin(["429:3"]) as origin:
            bridge = _Bridge(state, origin.base)
            monkeypatch.setattr(bridge.module("telegram_i18n"), "_wake_generator", lambda *_: None)
            if ahead:
                await bridge.publish("chat.outbound", {"text": "Ahead.", "transport": {}})
            await bridge.publish("chat.quiz", _QUIZ)
            assert bool(bridge.records()[-1]["parts"]) is not ahead
            monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "en")
            origin.script[:] = ["ok"] * ahead + ["429:3"]
            after = _Bridge(state, origin.base)
            await after.outbox._recover()
            after.now += 60
            _pin(state, "Original", *_WORDED["question"][0])
            for record in after.records():
                await after.outbox._resume(record)
            assert [record["reason"] for record in after.records()] == ["HTTP 429"]
            _pin(state, "Revised", *_WORDED["question"][0])
            await after.drain()
            await after.stop()
            assert after.records() == [] and after.files() == []
            cards = [form for form in origin.sent() if "reply_markup" in form]
            assert len(cards) == 3 - ahead and all(card == cards[0] for card in cards)
            assert cards[0]["text"].startswith("Question: Which db?")
    _run(scenario)


@pytest.mark.parametrize(("hint", "line"), [
    ("Ответь", "Answered: {answer}"),
    ("Ответь на это сообщение или выбери один из вариантов.", "Ответ: {answer} / {answer}"),
], ids=["short-hint", "repeated-answer"])
def test_a_translated_quiz_sent_by_1_6_31_retries_its_closing_edit_after_upgrade(tmp_path, monkeypatch, hint, line):
    """The close arrives before the question. Replaying its confirmed send as two messages would lose the edit."""
    from tests.test_telegram_i18n import _seed

    monkeypatch.setenv("OUROBOROS_UI_LANGUAGE", "ru")
    state = tmp_path / "state"
    question = "я" * (3857 - len(f"Question: \n1. Yes\n{hint}"))

    async def scenario():
        async with _Origin(["ok", "429:3"]) as origin:
            former = _Bridge(state, origin.base)
            quiz = former.module("telegram_quiz")
            rows = {**quiz._TEXTS_EN, "hint": hint, "answered_line": line}
            _seed(state, "ru", {f"code:tg.quiz.{key}": {"text": text} for key, text in rows.items()})
            # 1.6.31 measured the label with an empty answer. Both labels cost 10 units, as in English.
            monkeypatch.setattr(quiz, "answered_edit_reserve", lambda *_: 232)
            await former.publish("chat.quiz_state", {**_IDS, "state": "closed"})
            await former.publish("chat.quiz", {**_QUIZ, "question": question, "wait_for_answer": False})
            [record] = former.records()
            assert record["reason"] == "HTTP 429" and origin.sent()[0]["text"].endswith("\n" + hint)
            assert [part["state"] for part in record["parts"]] == ["confirmed", "retry_wait"]
            after = _Bridge(state, origin.base)
            await after.drain()
            await after.stop()
            assert [(r["state"], r["reason"]) for r in after.records()] == []
            assert origin.methods() == ["sendMessage", "editMessageText", "editMessageText"]
            refused, retried = origin.sent("editMessageText")
            assert retried == refused and retried["text"].endswith("\nQuestion closed.")
            assert json.loads(retried["reply_markup"]) == {"inline_keyboard": []}
    _run(scenario)


@pytest.mark.parametrize("change", [{"message_id": 502}, {"text": "Another question"}], ids=["moved", "changed"])
def test_a_closing_edit_stops_when_its_card_moved_or_says_something_else(tmp_path, change):
    async def scenario():
        async with _Origin(["ok", "429:3"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            for event in _WORDED["closed"][2]:
                await bridge.publish(*event)
            quiz = bridge.module("telegram_quiz")
            token = quiz.mint_token("t", "q")
            quiz.remember_quiz(bridge.api, _BOT, token, {**quiz.quiz_for_token(bridge.api, _BOT, token), **change})
            await bridge.drain()
            await bridge.stop()
            assert [(record["state"], record["reason"]) for record in bridge.records()] == [("failed", "changed")]
            assert len(origin.sent("editMessageText")) == 1
    _run(scenario)


def test_quiz_waiting_for_its_card_lock_survives_cancellation_and_reload(tmp_path):
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            quiz = bridge.module("telegram_quiz")
            lock = quiz.card_lock(quiz.mint_token("task-1", "q1"))
            await lock.acquire()
            task = asyncio.create_task(bridge.publish("chat.quiz", {
                "task_id": "task-1", "quiz_id": "q1", "question": "Keep this question?", "options": []}))
            await _until(lambda: bool(bridge.waiting()))
            assert origin.requests == []
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            lock.release()
            after = _Bridge(tmp_path / "state", origin.base)
            await after.drain()
            assert len(origin.sent()) == 1 and "Keep this question?" in origin.sent()[0]["text"]
            await after.stop()
    _run(scenario)


def test_refused_progress_edits_are_replaced_by_their_new_message(tmp_path):
    async def scenario():
        async with _Origin(["ok", "400", "400", "ok"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base, TELEGRAM_SILENT_MODE="on", TELEGRAM_MIRROR_PROGRESS="on")
            progress = {"is_progress": True, "task_id": "t1", "transport": {}}
            await bridge.publish("chat.outbound", {"text": "step one", **progress})
            await bridge.publish("chat.outbound", {"text": "step two", **progress})
            assert origin.methods() == ["sendMessage", "editMessageText", "editMessageText", "sendMessage"]
            assert origin.sent()[-1]["text"] == "step two"
            assert bridge.outbox.summary()["delivered"] == 2 and bridge.records() == []
    _run(scenario)


@pytest.mark.parametrize("restart", [False, True], ids=["same-load", "reload"])
@pytest.mark.parametrize("wait_answer", ["ok", "close"], ids=["confirmed-prefix", "unknown-prefix"])
def test_a_wait_ended_edit_replays_its_presentation_before_the_new_host_answer(tmp_path, monkeypatch,
                                                                           restart, wait_answer):
    """Real host producer -> initial card -> wait-ended edit gets 429 -> host answer -> retry. The answer edit
    also gets 429 and reloads: both earlier parts keep their exact identities, unknown never repeats, and the last
    card shows the authoritative answer with no buttons. No lifecycle event is published to rescue the retry."""
    from ouroboros import owner_quiz
    from tests._telegram_bridge import _bridge
    from tests.test_telegram_outbox_copies import _Producer

    data = tmp_path / "data"

    async def scenario():
        produce = _Producer(monkeypatch, data)
        owner_quiz.record_asked(data, "work-1", quiz_id="q1", question="Which db?",
                               options=["sqlite", "postgres"], wait_for_answer=True, chat_id=1)
        assert produce.bus.send_quiz(1, "q1", "Which db?", [{"label": "sqlite"}, {"label": "postgres"}],
                                     task_id="work-1", wait_for_answer=True)[0]
        asked = produce._one("chat.quiz")
        assert owner_quiz.mark_wait_ended(data, "work-1", "q1")
        async with _Origin(["ok", "429:3", wait_answer, "429:3"]) as origin:
            bridge = _bridge(data, origin.base)
            await bridge.publish(*asked)
            [original] = bridge.records()
            assert [p["state"] for p in original["parts"]] == ["confirmed", "retry_wait"]
            assert owner_quiz.record_answered(data, "work-1", quiz_id="q1", option_index=1, request_id="web-1")
            await bridge.stop()
            if restart:
                bridge = _bridge(data, origin.base)
            await bridge.outbox._recover()
            [record] = bridge.records()
            bridge.now += 60
            await bridge.outbox._resume(record)
            assert record["state"] == "retry_wait", record
            assert [p["state"] for p in record["parts"]] == [
                "confirmed", "confirmed" if wait_answer == "ok" else "unknown", "retry_wait"]
            await bridge.stop()
            bridge = _bridge(data, origin.base)  # the newer answer's edit has its own pending presentation too
            await bridge.drain()
            assert origin.methods() == ["sendMessage"] + ["editMessageText"] * 4
            wait, wait_retry, answer, answer_retry = origin.sent("editMessageText")
            assert wait == wait_retry and "Answered:" not in wait["text"]
            assert answer == answer_retry and "\nAnswered: 2. postgres" in answer["text"]
            assert "Waiting for your answer" not in answer["text"]
            assert json.loads(answer["reply_markup"]) == {"inline_keyboard": []}
            quiz = bridge.module("telegram_quiz")
            card = quiz.quiz_for_token(bridge.api, _BOT, quiz.mint_token("work-1", "q1"))
            assert (card["state"], card["answered_index"]) == ("answered", 1)
            if wait_answer == "close":
                [record] = bridge.records()
                assert record["state"] == "unknown" and record["parts"][1]["attempts"] == 2
                assert record["parts"][0]["attempts"] == 1
            else:
                assert bridge.records() == []
            print("WAIT_ENDED_FINAL", json.dumps({"methods": origin.methods(), "last_card": answer_retry,
                                                  "outcomes": [r["state"] for r in bridge.records()]}))
            await bridge.stop()
    _run(scenario)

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
import contextlib
import json
import os
import socket
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import pytest

from tests._store_shared import delete_result, seed_result, unreadable_result
from tests.test_telegram_proxy import _Api, _TOKEN, _load

_REPO = Path(__file__).resolve().parents[1]
_MESSAGE_METHODS = frozenset({"sendMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio", "editMessageText"})
_BOT = _TOKEN.split(":", 1)[0]
_LONG = " ".join(f"word{index}" for index in range(1200))  # three Telegram messages


class _Origin:
    """A Bot API origin: each message request takes the next ``script`` action (``ok`` once it runs out):
    ``close`` (read the request, answer nothing), ``hang``, ``429:<seconds>`` or an HTTP status to refuse with.
    ``close_after`` stops listening after that many answered message requests."""

    def __init__(self, script=(), *, close_after=None):
        self.script, self.close_after = list(script), close_after
        self.requests: list[tuple[str, str, dict, bytes]] = []  # (method, path, form, body)
        self.answered, self.next_id, self.port = 0, 500, 0
        self.hanging = asyncio.Event()
        self._server, self._handlers = None, set()

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def sent(self, method="sendMessage") -> list[dict]:
        return [form for name, _path, form, _body in self.requests if name == method]

    def methods(self) -> list[str]:
        return [name for name, *_rest in self.requests]

    async def __aenter__(self):
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc):
        self._server.close()
        for handler in list(self._handlers):  # a hung request ends with its origin
            handler.cancel()
        await asyncio.gather(*self._handlers, return_exceptions=True)

    async def _serve(self, reader, writer):
        self._handlers.add(asyncio.current_task())
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            first, *lines = head.decode("latin-1").split("\r\n")
            headers = dict(line.lower().split(": ", 1) for line in lines if ": " in line)
            body = await reader.readexactly(int(headers.get("content-length", 0)))
            path = urllib.parse.urlsplit(first.split(" ")[1]).path
            method = path.rsplit("/", 1)[-1]
            form = {}
            if headers.get("content-type", "").startswith("application/x-www-form-urlencoded"):
                form = {key: values[-1] for key, values in urllib.parse.parse_qs(body.decode()).items()}
            self.requests.append((method, path, form, body))
            action = self.script.pop(0) if method in _MESSAGE_METHODS and self.script else "ok"
            if action == "close":
                return
            if action == "hang":
                self.hanging.set()
                await asyncio.Event().wait()
            status, payload = self._answer(method, form, action)
            writer.write(f"HTTP/1.1 {status} X\r\nContent-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                         "Connection: close\r\n\r\n".encode() + payload)
            await writer.drain()
            if method in _MESSAGE_METHODS and status == 200:
                self.answered += 1
                if self.close_after is not None and self.answered >= self.close_after:
                    self._server.close()  # a later request finds nothing listening: it never left
        finally:
            writer.close()
            self._handlers.discard(asyncio.current_task())

    def _answer(self, method: str, form: dict, action: str) -> tuple[int, bytes]:
        if action.startswith("429:"):
            wait = int(action.split(":", 1)[1])
            body = {"ok": False, "error_code": 429, "description": f"Too Many Requests: retry after {wait}",
                    "parameters": {"retry_after": wait}}
            return 429, json.dumps(body).encode()
        if action == "missing":  # Telegram refusing a strict native reply whose message is gone
            return 400, json.dumps({"ok": False, "error_code": 400,
                                    "description": "Bad Request: message to be replied not found"}).encode()
        if action != "ok":
            return int(action), json.dumps({"ok": False, "error_code": int(action), "description": "No"}).encode()
        if method == "editMessageText":
            result = {"message_id": int(form.get("message_id") or 0), "chat": {"id": 42}}
        elif method in _MESSAGE_METHODS:
            self.next_id += 1
            result = {"message_id": self.next_id, "chat": {"id": 42}}
        else:
            result = True
        return 200, json.dumps({"ok": True, "result": result}).encode()


class _Registrar(_Api):
    """The PluginAPI ``register()`` meets; it keeps the subscriptions and supervised tasks registered."""

    def __init__(self, state_dir, token=_TOKEN):
        super().__init__(state_dir, {"TELEGRAM_BOT_TOKEN": token})
        self.subscriptions, self.tasks = {}, {}

    def subscribe_event(self, topic, handler):
        self.subscriptions[topic] = handler

    def register_supervised_task(self, name, factory, **_policy):
        self.tasks[name] = factory

    def register_route(self, *_args, **_kwargs):
        pass

    def register_settings_section(self, *_args, **_kwargs):
        pass

    def on_unload(self, _callback):
        pass


def _not_delivered(bridge) -> str:
    """The Delivery issues list of Settings' Telegram form, as its route answers it."""
    return bridge.module("telegram_connection")._outcomes_words(bridge.outbox.summary(), time.time())


def _closed_base() -> str:
    """An origin with nothing listening: every request to it fails before it leaves."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


class _Bridge:
    """One load of the shipped skill on ``state``: its own modules, PluginAPI, journal and sender."""

    def __init__(self, state: Path, base: str, *, token=_TOKEN, **settings):
        state.mkdir(exist_ok=True)
        self.state, self.settings = state, settings
        self.serve(base)
        self.plugin, self.telegram_api, _notifier = _load()
        self.plugin._HONOR_ENV_PROXIES = False
        self.plugin.register_miniapp = lambda _api: False
        self.api = _Registrar(state, token)
        self.plugin.register(self.api)
        self.outbox = self.plugin.outbox_for(self.api)
        self.now = 1_800_000_000.0
        self.outbox.clock = lambda: self.now
        self.sender = None

    def module(self, name: str):
        return sys.modules[f"{self.plugin.__package__}.lib.{name}"]

    def serve(self, base: str) -> None:
        """Save ``base`` as the Bot API server; the next request goes there (as a Save in Settings does)."""
        (self.state / "settings.json").write_text(json.dumps({"TELEGRAM_CHAT_ID": "42", "TELEGRAM_API_BASE": base,
                                                              **self.settings}), encoding="utf-8")

    async def publish(self, topic: str, event: dict) -> None:
        await self.api.subscriptions[topic](event)

    def start(self) -> None:
        self.sender = asyncio.ensure_future(self.api.tasks["outbox"]())

    async def stop(self) -> None:
        if self.sender is not None:
            self.sender.cancel()
            await asyncio.gather(self.sender, return_exceptions=True)

    def waiting(self) -> list[dict]:
        return [record for record in self.outbox._ops.values() if record["state"] in {"pending", "retry_wait", "sending"}]

    async def drain(self, timeout: float = 10.0) -> None:
        """Let the sender run every waiting operation, moving the clock to each one's due time."""
        if self.sender is None:
            self.start()
        await _until(lambda: self.outbox.summary()["loaded"])  # a new load reads what waited at the last stop
        deadline = time.monotonic() + timeout
        while self.waiting() or self.outbox._fifo().locked():  # until the last run has settled its files
            assert time.monotonic() < deadline, f"still waiting: {self.waiting()}"
            record, wait = self.outbox._next()
            if record is None and wait:  # the oldest one waits: its time comes
                self.now += wait
            self.outbox.wake()
            await asyncio.sleep(0.01)

    def records(self) -> list[dict]:
        return sorted(self.outbox._ops.values(), key=lambda record: record["seq"])

    def files(self) -> list[str]:
        root = self.state / "outbox"
        return sorted(path.name for path in root.iterdir()) if root.exists() else []


async def _until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def _run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), timeout=60))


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


def _child_incident(text="The child failed."):
    """A child's typed incident: the web shows it inside the child's card, Telegram may mirror it."""
    return {"text": text, "transport": {}, "delegation_role": "subagent", "root_task_id": "root-one",
            "system_type": "terminal_incident"}


@pytest.mark.parametrize("root, due", [
    ({"status": "completed"}, True),
    ({"status": "failed", "root_phase_checkpoint": {"post_task_synthesis": "completed"}}, True),
    ({"status": "completed", "root_phase_checkpoint": {"post_task_synthesis": "running"}}, False),
    ({"status": "failed", "root_phase_checkpoint": {"post_task_synthesis": "pending_once"}}, False),
    ({"status": "cancelled", "root_phase_checkpoint": {"post_task_synthesis": "running"}}, True),
], ids=["finished", "synthesis_settled", "synthesis_running", "synthesis_owed", "cancelled"])
def test_a_child_incident_goes_out_once_its_root_is_confirmed_finished(tmp_path, root, due):
    """A child's incident reaches the phone when its root is confirmed finished: its stored status is final and its
    post-task synthesis is not open, unless it was cancelled, the criterion the window's history uses. Before that
    the row stays on its card and the bridge takes nothing for delivery."""
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            seed_result(bridge.state, "root-one", root)
            await bridge.publish("chat.outbound", _child_incident())
            assert bridge.records() == [] and bridge.files() == []
            await bridge.publish("chat.outbound", {"text": "The root's own note.", "transport": {}})
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["The child failed."] * due + ["The root's own note."]
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("queue", ["free", "busy"])
def test_an_unreadable_root_leaves_a_fresh_child_incident_on_its_card(tmp_path, monkeypatch, queue):
    """A child's incident whose root's status cannot be read is not decided by that read, whether it runs at once or
    is decided while another operation holds the queue (``busy``): the row stays on the card in the app, the phone
    gets no early alarm, and the bridge never took the incident into its journal."""
    async def scenario():
        async with _Origin() as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            seed_result(bridge.state, "root-one", {"status": "completed"})
            unreadable_result(monkeypatch, "root-one")
            async with bridge.outbox._fifo() if queue == "busy" else contextlib.nullcontext():
                await bridge.publish("chat.outbound", _child_incident())
            await bridge.drain()
        assert origin.sent() == [], "no early alarm on the phone"
        assert bridge.records() == [] and bridge.files() == [], "the incident was never taken for delivery"
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("later", ["unreadable", "gone"])
def test_an_accepted_child_incident_survives_an_undecided_root_at_its_retry(tmp_path, monkeypatch, later):
    """An incident the outbox already accepted still goes out when, at its retry, its root's status cannot be read or
    its stored outcome is gone: the acceptance rests on a completion confirmed earlier, so a later undecided read must
    not cancel what Telegram already owed the owner."""
    async def scenario():
        async with _Origin(["429:2"]) as origin:
            bridge = _Bridge(tmp_path / "state", origin.base)
            seed_result(bridge.state, "root-one", {"status": "completed"})
            await bridge.publish("chat.outbound", _child_incident())
            [record] = bridge.records()
            assert record["state"] == "retry_wait", "accepted, then Telegram's flood control"
            if later == "gone":
                assert delete_result(bridge.state, "root-one")
            else:
                unreadable_result(monkeypatch, "root-one")
            await bridge.drain()
        assert [form["text"] for form in origin.sent()] == ["The child failed."] * 2
        assert bridge.records() == [], "delivered: nothing is kept"
        await bridge.stop()
    _run(scenario)


@pytest.mark.parametrize("initial", ["settings_error", "busy", "legacy_empty", "legacy_429", "missing_token"])
def test_only_a_decided_child_incident_survives_an_unknown_root_after_reload(tmp_path, monkeypatch, initial):
    """A readable event file alone does not show that its first decision reached the root check.

    The incident is the host's own shape (a System row, no card placement), content whose only copy is the saved
    event. Accepted after its root read finished (behind a busy queue, at a flood-controlled first request, or while
    the token was missing), it goes out after the reload although that root's outcome is now gone. A run whose
    decision failed before the root check says so in its record, and held now it leaves nothing: no Delivery issue, no
    kept copy. A record an older bridge saved (no ``delivery_accepted``, with or without a request part) proves no
    such decision: it is not sent while the root is unknown and ends as accepted content not sent, its copy kept."""
    async def scenario():
        base = "http://127.0.0.1:1"
        state = tmp_path / "state"
        sent = []

        def fake_bot(bridge, *, flood=False):
            async def request(_client, method, *, data, **_kwargs):
                assert method == "sendMessage" and str(data["chat_id"]) == "42"
                sent.append(data["text"])
                if flood:
                    raise bridge.telegram_api.TelegramRequestRejected("Flood control", status_code=429, retry_after=2)
                return {"ok": True, "result": {"message_id": len(sent)}}

            monkeypatch.setattr(bridge.telegram_api.TelegramClient, "request", request)

        bridge = _Bridge(state, base, token="" if initial == "missing_token" else _TOKEN)
        seed_result(state, "root-one", {"status": "completed"})
        fake_bot(bridge, flood=initial == "legacy_429")
        event = {**_child_incident(), "role": "system"}
        if initial in ("legacy_429", "missing_token"):
            await bridge.publish("chat.outbound", event)
        else:
            async with bridge.outbox._fifo():
                if initial == "settings_error":
                    (state / "settings.json").write_text("{", encoding="utf-8")
                await bridge.publish("chat.outbound", event)
        [record] = bridge.records()
        assert (bool(record["parts"]), record["copy"]) == (initial == "legacy_429", "only")
        assert record["delivery_accepted"] is (initial != "settings_error")
        if initial.startswith("legacy_"):
            path = state / "outbox" / f"{record['id']}.json"
            legacy = json.loads(path.read_text(encoding="utf-8"))
            legacy.pop("delivery_accepted")
            path.write_text(json.dumps(legacy), encoding="utf-8")

        assert delete_result(state, "root-one")
        bridge = _Bridge(state, base)
        fake_bot(bridge)
        await bridge.publish("chat.outbound", {"text": "The root's own note."})
        try:
            await bridge.drain()
            count = {"busy": 1, "legacy_429": 1, "missing_token": 1}.get(initial, 0)
            assert sent == ["The child failed."] * count + ["The root's own note."]
            assert bridge.waiting() == []
            ended = [(r["state"], r.get("held"), r["copy"]) for r in bridge.records()]
            if initial.startswith("legacy_"):  # the older bridge's acceptance stands as content: not sent, copy kept
                assert ended == [("superseded", True, "only")]
            else:  # delivered, or a run that never chose to send: nothing listed, nothing kept
                assert ended == [] and _not_delivered(bridge) == "No recent delivery issues."
                assert bridge.files() == []
        finally:
            await bridge.stop()
    _run(scenario)


def _rollback_notice(command):
    """A synthetic rollback notice as the host publishes it, its line already joined, on a Telegram binding."""
    notice = {"code": "managed_update_rolled_back", "phrase": "The last update was rolled back.",
              "line": "The last update was rolled back. Put them back.", "step": "restore_kept_changes",
              "instruction": command, "details": f"recovering with `{command}`"}
    return {"text": "The last update was rolled back.", "markdown": False, "role": "system",
            "system_type": "managed_update_notice", "transport": {"kind": "telegram", "conversation_id": "42"},
            "notice": notice}


def _on_disk(state):
    """Each record saved under ``state`` with its event, as the next load reads them."""
    root = state / "outbox"
    return [(json.loads(path.read_text(encoding="utf-8")),
             json.loads((root / f"{path.stem}.event.json").read_text(encoding="utf-8")))
            for path in sorted(root.glob("*.json")) if not path.name.endswith(".event.json")]


@pytest.mark.parametrize("settings, full", [({}, True), ({"TELEGRAM_MIRROR_MODE": "telegram_only"}, False),
                                            ({"TELEGRAM_CHAT_ID": ""}, False), (None, False)],
                         ids=["paired_all", "quiet", "unpaired", "unreadable"])
def test_a_held_rollback_notice_is_saved_as_this_chat_may_get_it(tmp_path, settings, full):
    """#4070: a rollback notice the host hands over with ``hold`` is saved for the next load, outside this load's
    queue, before any request, and its run says so (True). What is saved is what this chat may get: for the paired
    full mirror its line and command as its text (what a 7.11 bridge sends) and no conversation binding, so a run
    that finds the mirror quiet or unpaired sends nothing; a quiet or unpaired chat, or settings that cannot be read,
    save the phrase alone on its binding, without the command or the details (Git's note names it). The published
    event never changes."""
    command = "git stash apply " + "a" * 40
    event = _rollback_notice(command)
    published = json.loads(json.dumps(event))

    async def scenario():
        bridge = _Bridge(tmp_path / "state", _closed_base(), **(settings or {}))
        if settings is None:
            (bridge.state / "settings.json").write_text("{", encoding="utf-8")
        assert await bridge.api.subscriptions["chat.outbound"](event, hold=True) is True
        assert bridge.records() == [] and bridge.outbox._next() == (None, None), "this load's sender has nothing to take"
        [(record, saved)] = _on_disk(bridge.state)
        assert (record["state"], record["parts"]) == ("pending", []), "saved, no request made"
        notice = published["notice"]
        phrase = {**{k: v for k, v in notice.items() if k != "details"}, "step": "", "instruction": "",
                  "line": notice["phrase"]}
        expected = ((notice, {}, f"{notice['line']}\n\n{command}") if full
                    else (phrase, published["transport"], published["text"]))
        assert (saved["notice"], saved["transport"], saved["text"]) == expected
        assert event == published, "the published event is never changed"
        await bridge.stop()
    _run(scenario)


@contextlib.contextmanager
def _live_bridge(state, script=()):
    """A bridge on the real bus and its extension loop: its supervised sender running, its Bot API origin there too."""
    from ouroboros.event_bus import EventBus

    bus = EventBus()
    loop = bus.start_loop()
    try:
        origin = _Origin(script)
        asyncio.run_coroutine_threadsafe(origin.__aenter__(), loop).result(10)
        bridge = _Bridge(state, origin.base)
        bus.subscribe("telegram", "chat.outbound", bridge.api.subscriptions["chat.outbound"])
        asyncio.run_coroutine_threadsafe(bridge.api.tasks["outbox"](), loop)

        def settled(text):  # it went out and its operation ended (its files go before the queue's lock is free)
            lock = bridge.outbox._lock
            return text in [form["text"] for form in origin.sent()] and not bridge.outbox._ops and not (
                lock and lock.locked())

        def publish(text):  # an ordinary message through the bus, until delivered: by the sender when it had to wait
            bus.publish("chat.outbound", {"text": text, "transport": {}})
            deadline = time.monotonic() + 10
            while not settled(text):
                assert time.monotonic() < deadline, f"not delivered: {text}"
                bridge.now += 1
                loop.call_soon_threadsafe(bridge.outbox.wake)
                time.sleep(0.01)
        yield bus, bridge, origin, publish
        asyncio.run_coroutine_threadsafe(origin.__aexit__(), loop).result(10)
    finally:
        bus.stop_loop()  # the restart's teardown cancels whatever still runs


@pytest.mark.parametrize("then", ["all", "telegram_only", "unpaired"])
def test_a_live_sender_leaves_a_held_rollback_notice_to_the_next_load(tmp_path, then):
    """#4070 over the real bus, its extension loop and the running supervised sender: what is mirrored before the
    rollback notice goes out at once, what comes after it and must wait (Telegram's 429) is sent by that sender in its
    turn, and the held notice never is from this process. The host waits only for the run that declares
    ``holds_before_sending`` (a subscriber that never returns is not waited for), True once its record, still
    ``pending`` without a part, and its event are on disk. After the loop's teardown the next load sends it once, line
    and command, while the mirror is still full; one the owner made quiet or unpaired meanwhile gets nothing, though
    the published notice rode a Telegram binding."""
    from ouroboros.event_bus import held_before_sending, held_deliveries

    command = "git stash apply " + "b" * 40
    said = f"The last update was rolled back. Put them back.\n\n{command}"
    state = tmp_path / "state"
    with _live_bridge(state, ["ok", "429:3"]) as (bus, _bridge, origin, publish):
        async def foreign(_event):
            await asyncio.Event().wait()
        bus.subscribe("other", "chat.outbound", foreign)
        publish("Before.")
        with held_deliveries() as held:
            bus.publish("chat.outbound", _rollback_notice(command))
        assert len(held) == 1 and held_before_sending(held, 5.0)
        publish("After.")
        assert [form["text"] for form in origin.sent()] == ["Before.", "After.", "After."], "refused once, then the sender"
        [(record, event)] = _on_disk(state)
        assert (record["state"], record["parts"], event["text"]) == ("pending", [], said)

    async def next_load():
        changed = {"telegram_only": {"TELEGRAM_MIRROR_MODE": "telegram_only"}, "unpaired": {"TELEGRAM_CHAT_ID": ""}}
        async with _Origin() as origin:
            for _load_again in range(2):  # a further load finds nothing left to send
                bridge = _Bridge(state, origin.base, **changed.get(then, {}))
                await bridge.drain()
                await bridge.stop()
        return [form["text"] for form in origin.sent()]
    assert asyncio.run(asyncio.wait_for(next_load(), timeout=60)) == [said] * (then == "all")


def test_a_rollback_notice_is_held_only_for_a_restart_and_not_forever(tmp_path, monkeypatch):
    """#4070: without a restart ahead (``held_deliveries(False)``) the notice goes out at once like any row and nothing
    is waited for; one held for a restart that never came joins this load's own queue after ``HOLD_SEC``, once."""
    from ouroboros.event_bus import held_before_sending, held_deliveries

    ordinary, held_one = "git stash apply " + "d" * 40, "git stash apply " + "e" * 40
    state = tmp_path / "state"
    with _live_bridge(state) as (bus, bridge, origin, publish):
        with held_deliveries(False) as held:
            bus.publish("chat.outbound", _rollback_notice(ordinary))
        assert held == []
        publish("Between.")
        assert [form["text"].split("\n\n")[-1] for form in origin.sent()] == [ordinary, "Between."]
        monkeypatch.setattr(bridge.module("telegram_outbox"), "HOLD_SEC", 0.3)
        with held_deliveries() as held:
            bus.publish("chat.outbound", _rollback_notice(held_one))
        assert held_before_sending(held, 5.0) and len(_on_disk(state)) == 1
        deadline = time.monotonic() + 10
        while len(origin.sent()) < 3:
            assert time.monotonic() < deadline, "the held notice never joined the queue"
            time.sleep(0.01)
        publish("Afterwards.")
        assert [form["text"].split("\n\n")[-1] for form in origin.sent()] == [ordinary, "Between.", held_one, "Afterwards."]
        assert _on_disk(state) == []


@pytest.mark.parametrize("fault", ["refused", "slow", "panic", "none"])
def test_a_rollback_notice_not_held_is_never_called_held_nor_holds_the_restart(tmp_path, monkeypatch, fault):
    """``held_before_sending`` is True only for a save: a refusal (the disk) is False once it ends, no bytes kept; a
    save slower than the bound is False at the bound; Panic ends the wait at once; with no run that declares
    ``holds_before_sending`` (only one that never returns) nothing is collected and nothing waited for."""
    from ouroboros.event_bus import EventBus, held_before_sending, held_deliveries

    state, bus, saving = tmp_path / "state", EventBus(), threading.Event()
    bus.start_loop()
    try:
        async def foreign(_event):
            await asyncio.Event().wait()
        bus.subscribe("other", "chat.outbound", foreign)
        if fault != "none":
            bridge = _Bridge(state, _closed_base())
            bus.subscribe("telegram", "chat.outbound", bridge.api.subscriptions["chat.outbound"])
            outbox, write = bridge.module("telegram_outbox"), bridge.module("telegram_outbox")._write_private

            def refused(*_args):
                raise OSError("disk refused")

            def slow(*args):  # still saving when the bound comes: it ends only after the check
                saving.wait(10)
                write(*args)
            monkeypatch.setattr(outbox, "_write_private", {"refused": refused, "slow": slow}.get(fault, write))
        started = time.monotonic()
        with held_deliveries() as held:
            bus.publish("chat.outbound", _rollback_notice("git stash apply " + "c" * 40))
        result = held_before_sending(held, 0.4 if fault == "slow" else 3.0, stop=lambda: fault == "panic")
        elapsed = time.monotonic() - started
        assert result is False and len(held) == int(fault != "none")
        assert elapsed >= 0.4 if fault == "slow" else elapsed < 3.0, "only a save still going waits, to the bound"
        if fault == "refused":
            assert not list((state / "outbox").glob("*.event.json"))
    finally:
        saving.set()
        bus.stop_loop()


@pytest.mark.parametrize("foreign", ["refuses", "fails"])
def test_another_subscribers_refusal_never_ends_the_wait_for_the_bridges_save(tmp_path, monkeypatch, foreign):
    """A foreign subscriber that opts in (``holds_before_sending``) and refuses or fails at once says nothing about the
    bridge's own save, still going: the one bounded wait covers both, so the notice is on disk when it returns, and it
    does not claim that every subscriber saved it."""
    from ouroboros.event_bus import EventBus, held_before_sending, held_deliveries

    state, bus, refused = tmp_path / "state", EventBus(), threading.Event()
    bus.start_loop()
    try:
        async def other(_event, hold=False):
            assert hold is True
            refused.set()
            if foreign == "fails":
                raise RuntimeError("no room")
            return False
        other.holds_before_sending = True
        bus.subscribe("other", "chat.outbound", other)
        bridge = _Bridge(state, _closed_base())
        bus.subscribe("telegram", "chat.outbound", bridge.api.subscriptions["chat.outbound"])
        outbox, write = bridge.module("telegram_outbox"), bridge.module("telegram_outbox")._write_private

        def after_the_refusal(*args):  # the bridge's first write comes well after the other's answer
            refused.wait(10)
            time.sleep(0.2)
            write(*args)
        monkeypatch.setattr(outbox, "_write_private", after_the_refusal)
        with held_deliveries() as held:
            bus.publish("chat.outbound", _rollback_notice("git stash apply " + "f" * 40))
        assert len(held) == 2 and held_before_sending(held, 10.0) is False
        [(record, _event)] = _on_disk(state)
        assert (record["state"], record["parts"]) == ("pending", [])
    finally:
        bus.stop_loop()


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


def _exact(card_message_id=0):
    """An accepted exact Reply's own turn as the host addresses it (``chat_references.exact_reply_transport``)."""
    return {"kind": "telegram", "conversation_id": "42", "bot_id": _BOT, "host_address": "reply", "exact_reply": {
        "owner_message_id": 10, "child_task_id": "helper",
        **({"card_message_id": card_message_id} if card_message_id else {})}}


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
    from tests.test_telegram_outbox_copies import _bridge, _Producer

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

"""A rollback's recovery notice is kept for the next process before the restart (#4070, PR #4685).

The boot code, message bus, extension loop, PluginAPI wrapper and its guard, Telegram handler and journal are the shipped
ones, over a disposable data root. Substituted: the Bot API (``tests._telegram_bridge._Origin``, on loopback), the
update marker with its boot result, and the process identity of "the next process". The command is only text here;
nothing runs it. ``tests/test_telegram_outbox.py`` owns the journal's ordinary paths.
"""
from __future__ import annotations

import asyncio
import errno
import functools
import gc
import json
import logging
import subprocess
import sys
import threading
import time
import uuid
import warnings
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import extension_plugin_api, host_notice, process_custody, server_boot
from ouroboros.event_bus import CHAT_OUTBOUND, EventBus, saving_for_restart
from ouroboros.extension_loader import _extensions, unload_extension
from ouroboros.extension_registry_state import _PluginAPIConfig
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.host_notice import STEPS
from supervisor import message_bus, state, update_merge
from supervisor.update_merge import boot_outcome_notice
from tests._extension_loader_shared import _clear_loader_state  # noqa: F401  (autouse here too)
from tests._telegram_bridge import _TOKEN, _Bridge, _closed_base, _Origin

_REPO = Path(__file__).resolve().parents[1]
_SKILL = _REPO / "skills" / "telegram"
OWNER = 1  # the app's Main, which no connector binds
COMMAND = "git stash apply 0123456789abcdef0123"
KEPT_NOTE = f"Inspect the saved work before recovering with `{COMMAND}`\nGit diagnostics:\nCONFLICT (content)"
PHRASE = "The last update was rolled back; Git kept your local changes aside, so they are not lost."
TAIL = f" {STEPS['restore_kept_changes']}\n\n{COMMAND}"
ROLLED_BACK = {"finalized": False, "rolled_back": True, "stash_restore_status": "preserved", "stash_note": KEPT_NOTE,
               "stash_command": COMMAND, "stash_interrupted": False}
FINISHED = {**ROLLED_BACK, "finalized": True, "rolled_back": False}  # the update stayed; its notice has a command too
IN_PLACE = "The update is in place; Git kept your local changes aside, so they are not lost."
MARKER = {"phase": "marker_cleanup_retry"}  # what a completed rollback leaves for the restored generation
OTHER_BOT = "654321:OTHER-BOT-TOKEN"
NAMELESS_BOT = "MALFORMED-BOT-TOKEN"  # nonempty, but no numeric ID opens it, so it names no bot
TELEGRAM_ONLY, UNPAIRED, GROUP = {"TELEGRAM_MIRROR_MODE": "telegram_only"}, {"TELEGRAM_CHAT_ID": ""}, {"TELEGRAM_CHAT_ID": "-10042"}
# Where a rollback's notice may go, whether the owner's room is itself bound to Telegram, and what that chat gets: only
# the paired private chat that mirrors everything gets the command; any other chat the notice reaches gets its phrase.
DESTINATIONS = [
    ({}, False, PHRASE + TAIL),
    ({}, True, PHRASE + TAIL),
    ({"TELEGRAM_SILENT_MODE": "true"}, False, PHRASE + TAIL),  # Silent mutes answers; a host row keeps its sound
    (GROUP, False, PHRASE),
    (TELEGRAM_ONLY, False, None),
    (TELEGRAM_ONLY, True, PHRASE),
    (UNPAIRED, False, None),
    (UNPAIRED, True, PHRASE),
]
DESTINATION_IDS = ["paired", "paired_bound", "silent", "group", "telegram_only", "telegram_only_bound", "unpaired",
                   "unpaired_bound"]


class _Host:
    """This server process: its message bus, its extension loop and the bridge its real PluginAPI publishes."""

    def __init__(self, root: Path, monkeypatch):
        self.root, self.monkeypatch, self.bus = root, monkeypatch, EventBus()
        self.loop, self.serving = self.bus.start_loop(), []  # a loop holds its tasks only weakly

    def origin(self, script=()) -> _Origin:
        """A Bot API origin on this process's loop; it ends with the process."""
        ready: Future = Future()

        async def serve():
            async with _Origin(script) as origin:
                ready.set_result(origin)
                await asyncio.Event().wait()
        self.serving.append(asyncio.run_coroutine_threadsafe(serve(), self.loop))
        return ready.result(30)

    def load(self, base: str, *, permissions=("subscribe_event", "supervised_task"), legacy=False, **settings) -> _Bridge:
        """Load the bridge as this process's loader does, its supervised sender running."""
        unload_extension("telegram")
        bridge = _Bridge(self.root, base, **settings)
        api = extension_plugin_api.PluginAPIImpl(_PluginAPIConfig(
            skill_name="telegram", permissions=list(permissions), env_allowlist=[], state_dir=self.root,
            settings_reader=dict, subscribe_events=[CHAT_OUTBOUND], skill_dir=_SKILL))
        handler = bridge.api.subscriptions[CHAT_OUTBOUND]
        if legacy:
            del handler.save_for_restart  # the former subscriber offered only its ordinary handler
        api.subscribe_event(CHAT_OUTBOUND, handler)
        if "supervised_task" in permissions:
            api.register_supervised_task("outbox", bridge.api.tasks["outbox"])
        api._publish_registrations()
        return bridge

    def bind(self) -> None:
        """An owner whose own room answers in Telegram: its rows carry that conversation."""
        self.monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": 7})
        message_bus.get_bridge().activate_update_transport(
            {"chat_id": 7, "transport": {"kind": "telegram", "conversation_id": "42"}})

    def say(self, text: str) -> None:
        message_bus.send_with_budget(OWNER, text)

    def roll_back(self, result=ROLLED_BACK, **kwargs) -> bool:
        return server_boot.publish_boot_stash_notice(dict(result), **kwargs)

    def published(self, result=ROLLED_BACK) -> dict:
        """The event the host publishes for this boot's notice, as every subscriber receives it."""
        seen = []
        self.monkeypatch.setattr(message_bus, "publish_event", lambda _topic, event: seen.append(event))
        try:
            owner = int(state.load_state().get("owner_chat_id") or 0)
            message_bus.send_with_budget(owner, **boot_outcome_notice(dict(result)), role="system",
                                         system_type="managed_update_notice")
        finally:
            self.monkeypatch.setattr(message_bus, "publish_event", self.bus.publish)
        [event] = seen
        return event

    def saved(self) -> list[tuple[dict, dict]]:
        """What waits on disk, oldest first, as the next process will read it: each record and its event."""
        folder = self.root / "outbox"
        return [(json.loads(path.read_text(encoding="utf-8")),
                 json.loads((folder / f"{path.stem}.event.json").read_text(encoding="utf-8")))
                for path in sorted(folder.glob("*.json")) if not path.name.endswith(".event.json")]

    def on_disk(self) -> str:
        return "\n".join(path.read_text(encoding="utf-8") for path in sorted((self.root / "outbox").glob("*.json")))

    def restart(self, *, token: str = _TOKEN, probe: str = "", script=(), **settings) -> tuple[list[dict], _Bridge]:
        """End this process as its teardown does and run the next one over the same disk: what its bridge sends."""
        self.bus.stop_loop()
        self.monkeypatch.setattr(process_custody, "_SESSION_ID", uuid.uuid4().hex)

        async def drained():
            async with _Origin(script) as origin:
                bridge = _Bridge(self.root, origin.base, token=token, **settings)
                await bridge.drain(30.0)
                if probe:
                    await bridge.publish(CHAT_OUTBOUND, {"text": probe, "markdown": False})
                await bridge.stop()
                return origin.sent(), bridge
        return asyncio.run(asyncio.wait_for(drained(), timeout=60))


def _texts(forms) -> list[str]:
    return [form["text"] for form in forms]


def _until(condition, timeout: float = 30.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


@pytest.fixture
def host(tmp_path, monkeypatch):
    root = tmp_path / "data"
    (root / "logs").mkdir(parents=True)
    (root / "logs" / "progress.jsonl").touch()
    host = _Host(root, monkeypatch)
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "publish_event", host.bus.publish)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus, "_BRIDGE", message_bus.LocalChatBridge({}))
    monkeypatch.setattr(state, "load_state", lambda: {"owner_chat_id": OWNER})
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: MARKER)
    monkeypatch.setattr(extension_plugin_api, "get_global_event_bus", lambda: host.bus)
    monkeypatch.setattr(extension_plugin_api, "is_server_process", lambda: True)
    yield host
    unload_extension("telegram")
    host.bus.stop_loop()


@pytest.mark.parametrize("busy, first, tail", [
    ("hang", [], TAIL), ("hang", [], ""), ("429:30", ["An earlier answer."], TAIL), ("ended", [], TAIL),
], ids=["blocked", "blocked_without_command", "rate_limited", "sender_ended"])
def test_the_notice_is_on_disk_before_the_restart_and_the_next_process_sends_it_once(host, monkeypatch, busy, first, tail):
    """An earlier answer hangs in its handler (the real wrapper's per-skill lease then lets no other handler of the
    skill in), or waits out Telegram's flood control, or the supervised sender has ended: the boot still saves the
    notice before it asks for the restart, with nothing of it requested, and reads the marker once for both. The next
    process sends it once, in its place, as plain text."""
    import server
    from supervisor import workers

    origin = host.origin([] if busy == "ended" else [busy])
    bridge = host.load(origin.base)
    if busy == "ended":
        for task in _extensions["telegram"].supervised_futures:
            task.cancel()
        _until(lambda: bridge.outbox._sender_down)
    else:
        host.say("An earlier answer.")
        _until(lambda: origin.sent() and (busy == "hang" or bridge.waiting()[0]["state"] == "retry_wait"))
    before, at_exit, marker = _texts(origin.sent()), [], dict(MARKER)

    def publish(topic, event):
        marker.clear()  # a second read after publication would now disagree with the handoff
        return host.bus.publish(topic, event)

    monkeypatch.setattr(message_bus, "publish_event", publish)
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: marker)
    monkeypatch.setattr(server, "_wait_for_supervisor_update_finalize", lambda: False)
    monkeypatch.setattr(server.body_adoption, "settle_on_boot", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server, "_request_restart_exit", lambda: at_exit.append((host.saved(), host.on_disk())))
    monkeypatch.setattr(workers, "close_repo_writer_admission", lambda _reason: None)
    result = dict(ROLLED_BACK) if tail else dict(ROLLED_BACK, stash_note="Check the returned files.", stash_command="")
    monkeypatch.setattr(update_merge, "finalize_managed_update_on_boot", lambda **_kwargs: result)
    assert server._boot_managed_update_tasks() is False

    [(saved, on_disk)] = at_exit
    assert not marker
    record, event = saved[-1]
    assert event["text"] == PHRASE + tail and "notice" not in event and "transport" not in event
    assert [(part["state"], part["attempts"]) for part in record["parts"]] == [("pending", 0)]
    assert record["handoff_from"] == process_custody.current_custody_session_id()
    assert "Git diagnostics" not in on_disk and on_disk.count(COMMAND) == int(bool(tail))
    assert _texts(origin.sent()) == before  # this process asked Telegram for nothing of it
    sent, _bridge = host.restart()
    assert _texts(sent) == [*first, PHRASE + tail]
    assert sent[-1] == {"chat_id": "42", "text": PHRASE + tail}  # plain text, with its sound
    assert host.restart()[0] == []


def test_this_process_never_sends_it_and_nothing_waits_behind_it(host, monkeypatch):
    """A request the exit cuts off would be ``unknown`` and never sent again, so this process leaves the notice alone,
    a new load of the skill before the exit included. Later messages pass it; the journal's bounds still count it."""
    from ouroboros import extension_loader

    # Publication and unload must use the same private bus; otherwise the old handler stays subscribed.
    monkeypatch.setattr(extension_loader, "get_global_event_bus", lambda: host.bus)
    origin = host.origin()
    bridge = host.load(origin.base)
    [old_subscription] = host.bus.snapshot()
    assert host.roll_back() is True
    host.say("A later answer.")
    _until(lambda: bridge.outbox.summary()["delivered"] == 1)
    again = host.load(origin.base)
    [new_subscription] = host.bus.snapshot()
    assert new_subscription != old_subscription
    host.say("After a reload.")
    _until(lambda: again.outbox.summary().get("delivered") == 1)
    assert again.outbox.summary()["waiting"] == 1
    monkeypatch.setattr(again.module("telegram_outbox"), "MAX_ACTIVE", 1)
    host.say("One too many.")
    _until(lambda: again.outbox.summary()["not_sent"] == 1)
    assert [outcome["reason"] for outcome in again.outbox.summary()["outcomes"]] == ["full"]
    assert _texts(origin.sent()) == ["A later answer.", "After a reload."]
    assert _texts(host.restart()[0]) == [PHRASE + TAIL]


@pytest.mark.parametrize("settings, bound, text", DESTINATIONS, ids=DESTINATION_IDS)
def test_only_the_paired_private_chat_that_mirrors_everything_gets_the_kept_command(host, settings, bound, text):
    """Any other destination that was to get this notice gets its phrase, and one that was not gets nothing."""
    if bound:
        host.bind()
    host.load(_closed_base(), **settings)
    host.roll_back()
    assert [event["text"] for _record, event in host.saved()] == ([text] if text else [])
    assert (COMMAND in host.on_disk()) is (text == PHRASE + TAIL)
    sent, _bridge = host.restart(**settings)
    assert sent == ([{"chat_id": settings.get("TELEGRAM_CHAT_ID") or "42", "text": text}] if text else [])


@pytest.mark.parametrize("settings, bound, text", DESTINATIONS, ids=DESTINATION_IDS)
def test_a_notice_sent_at_once_follows_the_same_rule_only_for_a_rollback(host, settings, bound, text):
    """No restart follows: the same rule, from the one reading of the settings the handler routes by. A finished
    update's notice brings its command to every chat it reaches."""
    if bound:
        host.bind()
    events = [host.published(), host.published(FINISHED)]
    for event in events:
        assert event["notice"]["instruction"] == COMMAND and "Git diagnostics" in event["notice"]["details"]

    async def delivered():
        async with _Origin() as origin:
            bridge = _Bridge(host.root, origin.base, **settings)
            for event in events:
                await bridge.publish(CHAT_OUTBOUND, event)
            return origin.sent()
    sent = asyncio.run(asyncio.wait_for(delivered(), timeout=60))
    chat = settings.get("TELEGRAM_CHAT_ID") or "42"
    assert sent == ([{"chat_id": chat, "text": said} for said in (text, IN_PLACE + TAIL)] if text else [])


@pytest.mark.parametrize("token, asked, later", [
    ("", [], {}),  # no request could be chosen: what waits is the event itself
    (_TOKEN, ["retry_wait"], {"token": OTHER_BOT}),  # its first request never left
], ids=["no_token", "another_bot"])
def test_a_finished_updates_notice_reaches_every_subscriber_and_waits_whole(host, monkeypatch, token, asked, later):
    """The limits belong to a rollback's command. The boot's notice of a finished update reaches an ordinary subscriber
    with its typed fields, and a Telegram-only bridge bound to the owner's room sends its command: after waiting for a
    token, or after a request that never left, through the bot then in force."""
    host.bind()
    journal = host.load(_closed_base(), token=token, **TELEGRAM_ONLY).module("telegram_outbox")
    write, written = journal._write_private, []

    def observed(path, content):  # polling the file itself can make the journal's replace fail on Windows
        write(path, content)  # replaced on disk, or it raises here as it would anyway
        written.append(json.loads(content))
    monkeypatch.setattr(journal, "_write_private", observed)
    seen = []
    host.bus.subscribe("ordinary", CHAT_OUTBOUND, seen.append)
    assert host.roll_back(FINISHED) is False
    [event] = seen
    assert event["text"] == IN_PLACE and event["notice"]["instruction"] == COMMAND
    assert "Git diagnostics" in event["notice"]["details"]
    _until(lambda: any(item.get("next_at") for item in written))  # the last write, as the bridge's clock stands still
    [(record, saved)] = host.saved()
    assert record["next_at"]  # on disk, waiting for its next try
    assert [part["state"] for part in record["parts"]] == asked and saved["notice"] == event["notice"]
    sent, _bridge = host.restart(**TELEGRAM_ONLY, **later)
    assert sent == [{"chat_id": "42", "text": IN_PLACE + TAIL}]


@pytest.mark.parametrize("restarts", [False, True], ids=["at_once", "before_restart"])
def test_an_older_subscriber_receives_only_the_phrase_while_the_app_keeps_the_instruction(host, monkeypatch, restarts):
    monkeypatch.setattr(update_merge, "active_update_tx", lambda: MARKER if restarts else {})
    origin = host.origin()
    host.load(origin.base, legacy=True)
    seen = []
    host.bus.subscribe("legacy-raw", CHAT_OUTBOUND, seen.append)

    assert host.roll_back() is restarts
    [legacy_event] = seen
    assert legacy_event["text"] == PHRASE and "notice" not in legacy_event
    _until(lambda: origin.answered == 1)
    assert origin.sent() == [{"chat_id": "42", "text": PHRASE}]
    shown = asyncio.run(make_chat_history_endpoint(host.root)(SimpleNamespace(query_params={})))
    notice = json.loads(shown.body)["messages"][-1]["notice"]
    assert notice["instruction"] == COMMAND and notice["step"] == "restore_kept_changes"
    assert "Git diagnostics" in notice["details"]


@pytest.mark.parametrize("queue", ["free", "busy", "legacy"])
@pytest.mark.parametrize("before, after, bound", [
    ({}, {"TELEGRAM_CHAT_ID": "43"}, False),
    (GROUP, {}, False),
    (TELEGRAM_ONLY, {}, True),
], ids=["new_recipient", "group_to_private", "telegram_only_to_all"])
def test_an_unrequested_notice_cannot_gain_instruction_rights_on_restart(host, monkeypatch, queue, before, after, bound):
    if bound:
        host.bind()  # the event actually reaches the Telegram-only subscriber
    event = host.published()

    async def wait_for_token():
        async with _Origin() as origin:
            bridge = _Bridge(host.root, origin.base, token="", **before)
            if queue != "free":
                await bridge.publish(CHAT_OUTBOUND, {"text": "An earlier answer.", "markdown": False,
                                                     "transport": event.get("transport")})
            # A legacy no-token journal has the ordinary pending record and a full typed event, with no first part.
            await bridge.publish(CHAT_OUTBOUND, {**event, "notice": {}} if queue == "legacy" else event)
            assert origin.methods() == []  # even the first Bot API request did not leave

    asyncio.run(asyncio.wait_for(wait_for_token(), timeout=30))
    saved = host.saved()
    assert len(saved) == (1 if queue == "free" else 2)
    record, queued = saved[-1]
    assert record["state"] == "pending" and record["parts"] == []
    if queue == "legacy":
        assert not record["chat_id"]
        payload = json.dumps(event, ensure_ascii=False).encode("utf-8")
        folder = host.root / "outbox"
        (folder / f"{record['id']}.event.json").write_bytes(payload)
        (folder / f"{record['id']}.json").write_text(
            json.dumps({**record, "payload_bytes": len(payload)}), encoding="utf-8")
        # The bridge can survive a core downgrade. Move the legacy notice through a refused first request:
        # _resume then rereads the event file, so a phrase chosen only in memory would never be delivered.
        monkeypatch.delattr(host_notice, "phrase_only")
    else:
        assert queued["text"] == PHRASE and "notice" not in queued
    assert event["notice"]["instruction"] == COMMAND  # the caller's event is still intact

    script = ["ok", "429:1"] if queue == "legacy" else []
    sent, _bridge = host.restart(probe="Delivery check.", script=script, **after)
    chat = after.get("TELEGRAM_CHAT_ID", "42")
    assert sent.pop() == {"chat_id": chat, "text": "Delivery check."}
    if queue != "free":
        assert sent.pop(0) == {"chat_id": chat, "text": "An earlier answer."}
    assert sent == [{"chat_id": chat, "text": PHRASE}] * (2 if queue == "legacy" else 1)


@pytest.mark.parametrize("change, reason", [
    ({"TELEGRAM_CHAT_ID": "43"}, "changed"),
    ({"token": OTHER_BOT}, "token_changed"),
], ids=["another_chat", "another_bot"])
def test_an_interrupted_admission_already_saved_the_first_request(host, monkeypatch, change, reason):
    """If the process stops after saving the event but before marking its first part sending, the command is pinned
    to its chat and its bot."""
    event = host.published()

    async def interrupted_send():
        async with _Origin() as origin:
            bridge = _Bridge(host.root, origin.base)

            async def stop_before_sending(_op):
                raise asyncio.CancelledError()

            monkeypatch.setattr(bridge.outbox, "_save", stop_before_sending)
            with pytest.raises(asyncio.CancelledError):
                await bridge.publish(CHAT_OUTBOUND, event)
            assert origin.sent() == []

    asyncio.run(interrupted_send())
    [(record, _event)] = host.saved()
    assert [(part["state"], part["attempts"]) for part in record["parts"]] == [("pending", 0)]
    sent, bridge = host.restart(**change)
    assert sent == [] and bridge.records()[0]["reason"] == reason


@pytest.mark.parametrize("change, state_, reason", [
    ({"TELEGRAM_CHAT_ID": "43"}, "failed", "changed"),
    (TELEGRAM_ONLY, "superseded", ""),
    (UNPAIRED, "superseded", ""),
    ({"token": OTHER_BOT}, "failed", "token_changed"),
    ({"TELEGRAM_SILENT_MODE": "true"}, None, ""),
], ids=["another_chat", "telegram_only", "unpaired", "another_bot", "silent"])
@pytest.mark.parametrize("bound", [False, True], ids=["main", "bound"])
def test_a_pairing_changed_since_gets_no_command_and_the_copy_stays_on_this_computer(host, bound, change, state_, reason):
    if bound:  # the room's own conversation is no second way to the chat
        host.bind()
    host.load(_closed_base())
    host.roll_back()
    sent, bridge = host.restart(**change)
    if state_ is None:
        assert _texts(sent) == [PHRASE + TAIL]
        return
    assert sent == []
    [record] = bridge.records()
    assert (record["state"], record["reason"], record["held"]) == (state_, reason, True)


def test_a_pairing_that_changes_while_the_notice_is_chosen_saves_no_command(host, monkeypatch, caplog):
    """The words and the chat come from one reading of the settings; the request the handler then asks for must go to
    that chat. Re-paired in between, nothing is saved: the command is never redirected to the new chat."""
    bridge = host.load(_closed_base())
    journal = bridge.module("telegram_outbox")
    read = journal._load_settings

    def then_repaired(api):
        chosen = read(api)
        bridge.settings["TELEGRAM_CHAT_ID"] = "43"
        bridge.serve(_closed_base())
        return chosen
    monkeypatch.setattr(journal, "_load_settings", then_repaired)
    with caplog.at_level(logging.WARNING):
        host.roll_back()
    assert host.saved() == [] and "not confirmed as saved for the next start" in caplog.text
    assert any("its chat changed" in message for _level, message in bridge.api.logs)
    assert host.restart(TELEGRAM_CHAT_ID="43")[0] == []


def test_a_waiting_notice_keeps_its_chat_and_a_retry_never_redirects_the_command(host):
    """Sent at once but queued behind an earlier message: a rollback's command keeps the chat chosen when it was
    accepted, while a finished update's notice, like an ordinary message, follows the settings in force."""
    events = [host.published(), host.published(FINISHED)]

    async def scenario():
        bridge = _Bridge(host.root, _closed_base())
        for event in ({"text": "An earlier answer.", "transport": {}}, *events):
            await bridge.publish(CHAT_OUTBOUND, event)
        [_earlier, notice, finished] = bridge.records()
        assert [part["state"] for part in notice["parts"]] == ["pending"]  # decided for 42 before it waits
        assert finished["parts"] == []  # its chat is chosen when its turn comes
        bridge.settings["TELEGRAM_CHAT_ID"] = "43"
        async with _Origin() as origin:
            bridge.serve(origin.base)
            await bridge.drain()
        await bridge.stop()
        return origin.sent(), bridge.records()
    sent, records = asyncio.run(asyncio.wait_for(scenario(), timeout=60))
    assert sent == [{"chat_id": "43", "text": IN_PLACE + TAIL}]
    assert [(record["state"], record["reason"]) for record in records] == [("failed", "changed")] * 2


@pytest.mark.parametrize("queued", [False, True], ids=["at_once", "queued"])
@pytest.mark.parametrize("token, legacy, text", [
    (_TOKEN, False, PHRASE + TAIL),
    (NAMELESS_BOT, False, PHRASE),
    (_TOKEN, True, PHRASE + TAIL),
], ids=["known_bot", "nameless_bot", "legacy_nameless_bot"])
def test_a_waiting_command_goes_only_through_the_known_bot_it_was_saved_for(host, queued, token, legacy, text):
    """No later bot can be told from a token that names none: what waits under it, refused (429) or queued, is the
    phrase alone, which the bot then in force sends. A command an earlier bridge saved under one goes nowhere."""
    event, earlier = host.published(), ["An earlier answer."] if queued else []

    async def refused():
        async with _Origin(["429:30"]) as origin:
            bridge = _Bridge(host.root, origin.base, token=token)
            for said in (*({"text": words, "markdown": False} for words in earlier), event):
                await bridge.publish(CHAT_OUTBOUND, said)
            return _texts(origin.sent())
    assert asyncio.run(asyncio.wait_for(refused(), timeout=60)) == (earlier or [text])
    assert (COMMAND in host.on_disk()) is (text != PHRASE)
    if legacy:  # as a bridge that pinned no known bot left it
        record, _event = host.saved()[-1]
        (host.root / "outbox" / f"{record['id']}.json").write_text(json.dumps({**record, "bot": ""}), encoding="utf-8")
    sent, bridge = host.restart()
    assert _texts(sent) == [*earlier, *([] if legacy else [text])]
    assert [record["reason"] for record in bridge.records()] == (["token_changed"] if legacy else [])


@pytest.mark.parametrize("fault", ["disk", "full", "no_token", "nameless_bot", "loop_ended"])
def test_a_notice_that_could_not_be_saved_is_said_so_and_holds_no_restart(host, monkeypatch, caplog, fault):
    bridge = host.load(_closed_base(), token={"no_token": "", "nameless_bot": NAMELESS_BOT}.get(fault, _TOKEN))
    journal = bridge.module("telegram_outbox")
    if fault == "disk":
        def refuses(*_args):
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(journal, "_write_private", refuses)
    elif fault == "full":
        monkeypatch.setattr(journal, "MAX_ACTIVE", 0)
    elif fault == "loop_ended":
        host.bus.stop_loop()
    with caplog.at_level(logging.WARNING), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert host.roll_back() is True
        gc.collect()
    assert not [warning for warning in caught if "was never awaited" in str(warning.message)]
    words = "without running event loop" if fault == "loop_ended" else "not confirmed as saved for the next start"
    assert [record.levelname for record in caplog.records if words in record.getMessage()] == ["WARNING"]
    assert COMMAND not in host.on_disk()
    shown = asyncio.run(make_chat_history_endpoint(host.root)(SimpleNamespace(query_params={})))
    assert json.loads(shown.body)["messages"][-1]["notice"]["instruction"] == COMMAND  # the app's own row has it
    assert host.restart()[0] == []


@pytest.mark.parametrize("ended_by", ["stop", "deadline"])
def test_a_disk_that_never_answers_holds_neither_a_stop_nor_the_restart(host, monkeypatch, caplog, ended_by):
    bridge = host.load(_closed_base())
    writing, released = threading.Event(), threading.Event()
    monkeypatch.setattr(bridge.module("telegram_outbox"), "_write_private",
                        lambda *_args: writing.set() or released.wait(60))
    monkeypatch.setattr(server_boot, "_wait_restart_saves", functools.partial(
        server_boot._wait_restart_saves, timeout=float("inf") if ended_by == "stop" else 0.2))
    try:
        host.roll_back(stopping=writing.is_set if ended_by == "stop" else lambda: False)
        assert not released.is_set() and "not confirmed as saved for the next start" in caplog.text
    finally:
        released.set()


def _unreadable():
    raise OSError(errno.EIO, "the marker cannot be read")


@pytest.mark.parametrize("result, marker, restarts, text", [
    ({}, lambda: {}, False, PHRASE + TAIL),
    ({}, _unreadable, OSError, PHRASE + TAIL),
    ({"stash_command": ""}, lambda: {}, False, PHRASE),
    (FINISHED, _unreadable, False, IN_PLACE + TAIL),
], ids=["marker_cleared", "marker_unreadable", "no_command", "update_in_place"])
def test_a_notice_no_restart_follows_goes_out_at_once(host, monkeypatch, result, marker, restarts, text):
    """An unreadable marker still lets the notice out at once and then fails the boot step as it always did."""
    monkeypatch.setattr(update_merge, "active_update_tx", marker)
    origin = host.origin()
    bridge = host.load(origin.base)
    if restarts is OSError:
        with pytest.raises(OSError):
            host.roll_back({**ROLLED_BACK, **result})
    else:
        assert host.roll_back({**ROLLED_BACK, **result}) is restarts
    _until(lambda: origin.sent() and not bridge.files())  # delivered: nothing waits for the next process
    assert origin.sent() == [{"chat_id": "42", "text": text}]


def test_the_plugin_api_offers_a_restart_save_only_guarded_and_only_while_the_skill_is_live(tmp_path, monkeypatch):
    """``functools.wraps`` copies a handler's attributes onto its wrapper; the published handler offers only the API's
    own guard, never the raw callable: given the ``supervised_task`` permission, not once unload has started."""
    bus, seen = EventBus(), []
    bus.start_loop()
    monkeypatch.setattr(extension_plugin_api, "get_global_event_bus", lambda: bus)
    monkeypatch.setattr(extension_plugin_api, "is_server_process", lambda: True)

    def api(name, permissions):
        async def handler(event):
            seen.append((name, "handler", event["text"]))

        async def save_for_restart(event):
            seen.append((name, "saved", event["text"]))
            return True
        handler.save_for_restart = save_for_restart
        plugin_api = extension_plugin_api.PluginAPIImpl(_PluginAPIConfig(
            skill_name=name, permissions=permissions, env_allowlist=[], state_dir=tmp_path / name,
            settings_reader=dict, subscribe_events=[CHAT_OUTBOUND], skill_dir=_SKILL))
        plugin_api.subscribe_event(CHAT_OUTBOUND, handler)
        plugin_api._publish_registrations()
        [published] = [sub.handler for sub in bus._subscriptions.values() if sub.skill_name == name]
        return plugin_api, published, save_for_restart

    try:
        guarded, published, raw = api("guarded", ["subscribe_event", "supervised_task"])
        _plain, plain, _raw = api("plain", ["subscribe_event"])
        assert published.save_for_restart is not raw and not hasattr(plain, "save_for_restart")
        with saving_for_restart() as saves:
            bus.publish(CHAT_OUTBOUND, {"text": "kept"})
        assert [save.result(10) for save in saves] == [True]
        guarded._runtime_closing = True  # unload has begun: nothing of it runs
        with saving_for_restart() as closing:
            bus.publish(CHAT_OUTBOUND, {"text": "late"})
        assert [save.result(10) for save in closing] == [None]
        _until(lambda: len(seen) == 3)
    finally:
        for name in ("guarded", "plain"):
            unload_extension(name)
        bus.stop_loop()
    assert sorted(seen) == [("guarded", "saved", "kept"), ("plain", "handler", "kept"), ("plain", "handler", "late")]


def test_only_this_threads_events_are_kept_and_only_a_subscriber_that_offers_it_is_waited_for():
    """The bus's side for any subscriber: an absent or ordinary one adds nothing to wait for, however long it runs; a
    thread publishing at the same time, and every later event, meet the ordinary handler."""
    bus, seen = EventBus(), []

    async def ordinary(event):
        seen.append(("ordinary", event["text"]))

    async def save_for_restart(event):
        seen.append(("saved", event["text"]))
        return True

    async def endless(_event):
        await asyncio.Event().wait()
    ordinary.save_for_restart = save_for_restart
    bus.start_loop()
    try:
        with saving_for_restart() as nobody:
            bus.publish(CHAT_OUTBOUND, {"text": "no connector"})
        bus.subscribe("other", CHAT_OUTBOUND, endless)
        bus.subscribe("other", CHAT_OUTBOUND, lambda event: seen.append(("at once", event["text"])))
        bus.subscribe("bridge", CHAT_OUTBOUND, ordinary)
        with saving_for_restart() as saves:
            bus.publish(CHAT_OUTBOUND, {"text": "mine"})
            other = threading.Thread(target=bus.publish, args=(CHAT_OUTBOUND, {"text": "theirs"}))
            other.start()
            other.join()
        bus.publish(CHAT_OUTBOUND, {"text": "later"})
        assert nobody == [] and [save.result(10) for save in saves] == [True]
        server_boot._wait_restart_saves(nobody, lambda: False, timeout=float("inf"))
        _until(lambda: len(seen) == 6)
    finally:
        bus.stop_loop()
    assert sorted(seen) == sorted([("saved", "mine"), ("ordinary", "theirs"), ("ordinary", "later"),
                                   ("at once", "mine"), ("at once", "theirs"), ("at once", "later")])


def test_a_restarted_server_has_a_new_custody_identity():
    """What keeps the notice from this process's sender is its custody identity, minted at import and handed to
    workers only as a spawn argument: the process a restart starts reads a new one, so its sender sends the notice."""
    code = "from ouroboros.process_custody import current_custody_session_id as s; print(s())"
    minted = {subprocess.run([sys.executable, "-B", "-c", code], cwd=_REPO, capture_output=True, text=True,
                             check=True, timeout=120).stdout.strip() for _ in range(2)}
    assert len(minted) == 2 and process_custody.current_custody_session_id() not in minted

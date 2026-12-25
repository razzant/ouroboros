"""The poller's binding to one Bot API server: its cursor, and its stop after a refusal.

The servers are the loopback fakes of test_telegram_api_base_loopback (or the same fake behind
an in-memory transport when two URLs must reach one backend, or the cloud must be modelled).
The poller, the Save handler and, for the refusal cases, the host's real supervised-task
runner are the shipped code. Nothing leaves the machine.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import sys
import threading
import time
import types
import urllib.parse

import httpx
import pytest

from ouroboros import extension_plugin_api
from ouroboros.extension_registry_state import _StagedSupervisedTask
from tests._telegram_bridge import _closed_base
from tests.test_telegram_api_base_loopback import (
    _BotServer,
    _RefusingServer,
    _host_inbox,
    _owner_message,
    _recording_clients,
    _state,
    _until,
)
from tests.test_telegram_proxy import _PACKAGE, _TOKEN, _load
from tests.test_telegram_settings import _RouteRequest

_CLOUD = "https://api.telegram.org"


class _CloudServer(_BotServer):
    """The cloud's documented getUpdates: every update below the offset is confirmed and gone."""

    def _get_updates(self, offset: int) -> list[dict]:
        self.queue = [item for item in self.queue if item[0] >= offset]
        return [update for _id, update in self.queue]


class _ConflictingServer(_BotServer):
    """Another poller holds this token for the first few getUpdates, then stops."""

    def __init__(self, conflicts: int, **kwargs):
        super().__init__(**kwargs)
        self.conflicts = conflicts

    def respond(self, http_method, path, form):
        if path.endswith("/getUpdates") and self.conflicts:
            self.conflicts -= 1
            self.calls.append(("getUpdates", form))
            return 409, b'{"ok": false, "error_code": 409, "description": "Conflict"}', "application/json"
        return super().respond(http_method, path, form)


def _in_memory(monkeypatch, servers: dict[str, _BotServer]) -> list[str]:
    """Route each host to its fake server in memory; any other host is unreachable."""
    hosts: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        hosts.append(f"{request.url.scheme}://{request.url.host}:{request.url.port or 443}")
        server = servers.get(request.url.host)
        if server is None:
            raise httpx.ConnectError("unreachable", request=request)
        form = {key: values[-1] for key, values in urllib.parse.parse_qs(request.content.decode(errors="ignore")).items()}
        if request.headers.get("content-type", "").startswith("application/json"):
            form = json.loads(request.content or b"{}")
        status, payload, payload_type = server.respond(request.method, request.url.path, form)
        return httpx.Response(status, content=payload, headers={"content-type": payload_type})

    _recording_clients(monkeypatch, transport=httpx.MockTransport(handler))
    return hosts


async def _poll(plugin, api, condition, *, pause: float = 0.01) -> None:
    """The poller until ``condition``, looked at every ``pause`` (0: at each turn of the loop, as Windows does anyway:
    its clock is coarser than a hundredth of a second). One that lives on after its stop fails here, and hangs no run."""
    poller = asyncio.create_task(plugin._poller(api))
    try:
        await _until(condition, pause=pause)
    finally:
        poller.cancel()
        ended, _ = await asyncio.wait({poller}, timeout=10)
        poller.cancel()  # a second one ends it: the first was lost
        with contextlib.suppress(asyncio.CancelledError):
            await poller
        assert ended, "the poller lived on after its stop"


def _cursor(state) -> dict:
    """The saved position; before the first save, which a test may look ahead of, there is none."""
    saved = state / "poll_offset.json"
    return json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {"offset": None}


def _texts(received) -> list[str]:
    return [item["text"] for item in received]


def test_a_new_server_numbering_into_the_old_range_delivers_every_unseen_update_once(tmp_path, monkeypatch):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)

    async def scenario():
        async with _BotServer(first_update_id=2000000) as old, _BotServer(first_update_id=2000005) as new:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=old.origin)
            for number in range(8):
                old.push(_owner_message(f"old {number}"))
            poller = asyncio.create_task(plugin._poller(api))
            try:
                await _until(lambda: len(received) == 8 and len(old.methods("getUpdates")) >= 2)
                for number in range(3):
                    new.push(_owner_message(f"new {number}"))
                reply = await plugin._make_settings_save(api)(
                    _RouteRequest({"TELEGRAM_API_BASE": new.origin}, host="127.0.0.1"))
                assert reply.status_code == 200
                await _until(lambda: len(received) == 11 and len(new.methods("getUpdates")) >= 2)
            finally:
                poller.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await poller
            return old, new, state

    old, new, state = asyncio.run(scenario())
    assert _texts(received) == [f"old {n}" for n in range(8)] + [f"new {n}" for n in range(3)]
    assert old.methods("getUpdates")[-1]["offset"] == "2000008"
    assert new.methods("getUpdates")[0]["offset"] == "0"
    assert _cursor(state)["offset"] == 2000008 and _cursor(state)["base"] == new.origin


def test_a_return_to_the_cloud_reads_its_lower_numbers_without_contacting_the_old_server(tmp_path, monkeypatch):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)
    cloud = _CloudServer(first_update_id=8)
    hosts = _in_memory(monkeypatch, {"api.telegram.org": cloud})
    state, api = _state(tmp_path)
    old = "http://127.0.0.1:8081"
    (state / "poll_offset.json").write_text(json.dumps({"offset": 900001, "base": old}), encoding="utf-8")
    cloud.push(_owner_message("back on the cloud"))

    asyncio.run(_poll(plugin, api, lambda: received and len(cloud.methods("getUpdates")) >= 2))

    assert _texts(received) == ["back on the cloud"]
    assert [form["offset"] for form in cloud.methods("getUpdates")][:2] == ["0", "9"]
    assert all(host == "https://api.telegram.org:443" for host in hosts)
    assert _cursor(state)["base"] == _CLOUD and _cursor(state)["offset"] == 9


def test_a_second_spelling_of_the_same_server_does_not_handle_the_last_batch_again(tmp_path, monkeypatch):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)
    backend = _BotServer(first_update_id=500)
    _in_memory(monkeypatch, {"127.0.0.1": backend, "localhost": backend})
    handled = _owner_message("/help")
    backend.push(handled)  # handled through 127.0.0.1, never confirmed there
    backend.push(_owner_message("fresh"))
    state, api = _state(tmp_path, TELEGRAM_API_BASE="http://localhost:8081")
    (state / "poll_offset.json").write_text(json.dumps({
        "offset": 501, "base": "http://127.0.0.1:8081",
        "handled": {"http://127.0.0.1:8081": [f"m:42:{handled['message']['message_id']}"]},
    }), encoding="utf-8")

    asyncio.run(_poll(plugin, api, lambda: received and len(backend.methods("getUpdates")) >= 2))

    assert _texts(received) == ["fresh"]
    assert not backend.methods("sendMessage")  # no second /help reply
    assert [form["offset"] for form in backend.methods("getUpdates")][:2] == ["0", "502"]


def test_an_unchanged_cloud_restart_keeps_a_legacy_offset(tmp_path, monkeypatch):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)
    cloud = _CloudServer(first_update_id=4243)
    _in_memory(monkeypatch, {"api.telegram.org": cloud})
    state, api = _state(tmp_path)
    (state / "poll_offset.json").write_text(json.dumps({"offset": 4243}), encoding="utf-8")
    cloud.push(_owner_message("still here"))

    asyncio.run(_poll(plugin, api, lambda: received and len(cloud.methods("getUpdates")) >= 2))

    assert _texts(received) == ["still here"]
    assert cloud.methods("getUpdates")[0]["offset"] == "4243"
    assert _cursor(state)["offset"] == 4244 and _cursor(state)["base"] == _CLOUD
    assert _cursor(state)["bot"] == "123456"


class _AnyTokenCloud(_CloudServer):
    """The cloud fake answering every token of the bot as its own (the queue is the bot's)."""

    def respond(self, http_method, path, form):
        path = re.sub(r"^/(file/)?bot[^/]+/", lambda match: f"/{match.group(1) or ''}bot{_TOKEN}/", path)
        return super().respond(http_method, path, form)


def test_another_bot_on_the_same_server_reads_its_own_queue_from_the_start(tmp_path, monkeypatch):
    # The cursor was the bot 999999's; the token is now the bot 123456's, whose IDs are lower
    # and whose owner chat shares the chat ID, so its message IDs can equal the old bot's.
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)
    cloud = _AnyTokenCloud(first_update_id=10)
    _in_memory(monkeypatch, {"api.telegram.org": cloud})
    state, api = _state(tmp_path)
    first = _owner_message("first for the new bot")
    cloud.push(first)
    cloud.push(_owner_message("second for the new bot"))
    (state / "poll_offset.json").write_text(json.dumps({
        "offset": 5000, "base": _CLOUD, "bot": "999999",
        "handled": {_CLOUD: [f"m:42:{first['message']['message_id']}"]},
    }), encoding="utf-8")

    asyncio.run(_poll(plugin, api, lambda: len(received) == 2 and len(cloud.methods("getUpdates")) >= 2))

    assert _texts(received) == ["first for the new bot", "second for the new bot"]
    assert [form["offset"] for form in cloud.methods("getUpdates")][:2] == ["0", "12"]
    assert _cursor(state)["bot"] == "123456" and _cursor(state)["offset"] == 12
    assert list(_cursor(state)["handled"]) == [_CLOUD]


def test_a_rotated_token_of_the_same_bot_keeps_its_position_and_no_secret_is_saved(tmp_path, monkeypatch):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)
    cloud = _AnyTokenCloud(first_update_id=4243)
    _in_memory(monkeypatch, {"api.telegram.org": cloud})
    state, api = _state(tmp_path)
    api.granted["TELEGRAM_BOT_TOKEN"] = "123456:ROTATED-SECRET"
    (state / "poll_offset.json").write_text(json.dumps({"offset": 4243, "base": _CLOUD, "bot": "123456"}),
                                            encoding="utf-8")
    cloud.push(_owner_message("after rotation"))

    asyncio.run(_poll(plugin, api, lambda: received and len(cloud.methods("getUpdates")) >= 2))

    assert _texts(received) == ["after rotation"]
    assert cloud.methods("getUpdates")[0]["offset"] == "4243"
    saved = (state / "poll_offset.json").read_text(encoding="utf-8")
    assert _cursor(state)["bot"] == "123456" and "SECRET" not in saved


def test_a_server_that_lost_its_queue_is_read_past_one_poll_of_updates(tmp_path, monkeypatch):
    # The same base answers from an oldest update far below the saved offset (its queue was
    # reset). Each returned update is confirmed, so the next poll moves past this one's limit
    # instead of being answered the same head again.
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    received = _host_inbox(monkeypatch, plugin)

    async def scenario():
        async with _BotServer(first_update_id=1) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin, TELEGRAM_MAX_UPDATES_PER_POLL="2")
            (state / "poll_offset.json").write_text(
                json.dumps({"offset": 900001, "base": server.origin, "bot": "123456"}), encoding="utf-8")
            for number in range(5):
                server.push(_owner_message(f"message {number}"))
            await _poll(plugin, api, lambda: len(received) == 5 and len(server.methods("getUpdates")) >= 4)
            return server, state

    server, state = asyncio.run(scenario())
    assert _texts(received) == [f"message {number}" for number in range(5)]
    assert [form["offset"] for form in server.methods("getUpdates")][:4] == ["900001", "3", "5", "6"]
    assert _cursor(state)["offset"] == 6


@contextlib.contextmanager
def _host_loop(monkeypatch):
    """The server's shared event loop on its own thread, as the host runs extension tasks."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    monkeypatch.setattr(extension_plugin_api, "is_server_process", lambda: True)
    monkeypatch.setattr(extension_plugin_api, "get_global_event_bus", lambda: types.SimpleNamespace(_loop=loop))
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(5)
        loop.close()


def _supervise(plugin, api):
    """The host's real supervised-task runner, with the poller's restart budget and a fast backoff."""
    spec = _StagedSupervisedTask(name="poller", factory=plugin._make_poller(api), restart_policy="on_failure",
                                 max_restarts=10, backoff_seconds=0.01)
    host = types.SimpleNamespace(_skill="telegram", _disclose_model_capable_dispatch=lambda *_args: None)
    return extension_plugin_api.PluginAPIImpl._start_supervised_task(host, spec)


def _wait(condition, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        time.sleep(0.01)


# The product's own refusal sentences of a Save (skills/telegram/scripts/telegram_settings.py). A refused Save names
# its class from this list only: any other body, or a message that is not a string, is "unknown" and never printed.
_SAVE_REFUSALS = {
    "Telegram settings are busy.": "busy",
    "Telegram settings lock is unsafe.": "lock_unsafe",
    "Could not persist Telegram settings.": "persist_failed",
    "Could not read Telegram settings.": "unreadable",
    "Telegram settings are invalid.": "invalid_stored",
    "Telegram settings are an unsafe link.": "unsafe_link",
    "Telegram state must be a real directory.": "state_directory",
    "This Telegram skill was reinstalled meanwhile; nothing was saved.": "stale_publication",
}
# The Save's own lines about a refusal (``telegram_settings._refusal_facts``). One is reported only in this closed
# form, its step and its error's class and integer codes; any other line with the same start reads "unrecognized".
_SAVE_FACTS = ("Telegram settings were not saved", "Telegram settings save retries")
_SAVE_FACT = re.compile(r"Telegram settings (?:were not saved|save retries after a refusal) \(phase=[a-z]+"
                        r"(?: error=[A-Za-z][A-Za-z0-9]*)?(?: errno=-?[0-9]+)?(?: winerror=[0-9]+)?\)\.")


def _refusal_class(reply) -> str:
    """The HTTP status and the safe class of a refused Save: never the body itself."""
    status = getattr(reply, "status_code", None)
    try:
        message = json.loads(reply.body).get("message")
    except (AttributeError, TypeError, ValueError):
        message = None
    kind = _SAVE_REFUSALS.get(message, "unknown") if isinstance(message, str) else "unknown"
    return f"HTTP {status if isinstance(status, int) else 'unknown'}, class={kind}"


def _save_facts(api) -> list[str]:
    return [message if _SAVE_FACT.fullmatch(message) else "unrecognized"
            for _level, message in api.logs if message.startswith(_SAVE_FACTS)]


def _save(plugin, api, base: str) -> None:
    reply = asyncio.run(plugin._make_settings_save(api)(_RouteRequest({"TELEGRAM_API_BASE": base}, host="127.0.0.1")))
    if reply.status_code != 200:  # the corrected save must succeed; only its safe class is reported
        pytest.fail(f"the save was refused: {_refusal_class(reply)}")


def _save_while_read(plugin, api, settings, base: str) -> None:
    """The Save while the test holds exactly the settings file open for reading, as the parked poller's check or a
    scanner holds it for a moment. CPython opens it without delete sharing, so Windows refuses a rename onto it;
    POSIX does not. The Save's first report of a refusal lets the file go; a refused Save names what it met."""
    held = open(settings, "rb")  # noqa: SIM115 — closed by the Save's first refusal, or below
    log = api.log

    def observed(level, message, **fields):
        log(level, message, **fields)
        if message.startswith(_SAVE_FACTS):
            held.close()

    api.log = observed
    try:
        _save(plugin, api, base)
    except pytest.fail.Exception as refused:
        pytest.fail(f"{refused}; {_save_facts(api) or 'no step recorded'}")
    finally:
        api.log = log
        held.close()


def _status(state) -> dict:
    path = state / "bridge_status.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


_UNREADABLE = "Telegram settings could not be read while polling waits; still waiting."


def _refusal_then_correction(tmp_path, monkeypatch, *, refused_at_startup: bool, read_failure: bool = False,
                             held_open: bool = False):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"], "_PARK_CHECK_SEC", 0.02)
    received = _host_inbox(monkeypatch, plugin)
    with _host_loop(monkeypatch) as loop:
        servers = [_BotServer(first_update_id=10), _RefusingServer(), _BotServer(first_update_id=70)]
        for server in servers:
            asyncio.run_coroutine_threadsafe(server.__aenter__(), loop).result(5)
        first, refusing, corrected = servers
        state, api = _state(tmp_path, TELEGRAM_API_BASE=(refusing if refused_at_startup else first).origin)
        future = None
        try:
            if not refused_at_startup:
                first.push(_owner_message("before"))
            future = _supervise(plugin, api)
            if not refused_at_startup:
                _wait(lambda: _texts(received) == ["before"])
                _save(plugin, api, refusing.origin)
            _wait(lambda: refusing.calls and _status(state).get("state") == "error")
            time.sleep(0.5)  # ten restarts with this backoff take well under this
            assert len(refusing.calls) == 1 and not future.done()
            if read_failure:
                settings = state / "settings.json"
                saved = settings.read_text(encoding="utf-8")
                settings.write_text("{", encoding="utf-8")
                _wait(lambda: ("warning", _UNREADABLE) in api.logs)
                time.sleep(0.1)
                settings.write_text(saved, encoding="utf-8")  # readable again and unchanged
                time.sleep(0.1)
                assert len(refusing.calls) == 1 and not future.done()
                assert api.logs.count(("warning", _UNREADABLE)) == 1
            corrected.push(_owner_message("after"))
            if held_open:
                _save_while_read(plugin, api, state / "settings.json", corrected.origin)
            else:
                _save(plugin, api, corrected.origin)
            _wait(lambda: "after" in _texts(received) and len(corrected.methods("getUpdates")) >= 2)
        finally:
            if future is not None:
                future.cancel()
            for server in servers:
                asyncio.run_coroutine_threadsafe(server.__aexit__(None, None, None), loop).result(5)
    assert [method for method, _form in refusing.calls] == ["getMe"]
    assert _status(state) == {"state": "ready", "reason_code": "", "bot": "123456"}
    assert ("info", "Telegram settings changed after a rejection; polling resumes.") in api.logs
    return api


def test_a_refused_new_server_parks_polling_until_a_corrected_save(tmp_path, monkeypatch):
    api = _refusal_then_correction(tmp_path, monkeypatch, refused_at_startup=False)
    assert any(level == "error" and message.startswith("Telegram token validation failed")
               for level, message in api.logs)


def test_a_refusal_at_startup_parks_polling_until_a_corrected_save(tmp_path, monkeypatch):
    _refusal_then_correction(tmp_path, monkeypatch, refused_at_startup=True)


def test_a_settings_read_failure_while_parked_asks_nothing_and_resumes_nothing(tmp_path, monkeypatch):
    _refusal_then_correction(tmp_path, monkeypatch, refused_at_startup=False, read_failure=True)


def test_a_corrected_save_meeting_the_settings_held_open_lands_and_names_what_it_met(tmp_path, monkeypatch):
    """#4385, a probe that tells the platforms apart: the corrected Save meets exactly the test's settings file held
    open. On Windows the first rename is refused as a sharing violation (5 or 32) and the Save writes again once the
    file is let go; elsewhere a reader never refuses a rename. Either way it is one Save, the refused server was
    asked once, and polling resumes on the corrected one."""
    api = _refusal_then_correction(tmp_path, monkeypatch, refused_at_startup=True, held_open=True)
    met = _save_facts(api)
    if sys.platform == "win32":
        assert met and re.fullmatch(r"Telegram settings save retries after a refusal \(phase=replace "
                                    r"error=PermissionError errno=13 winerror=(5|32)\)\.", met[0]), met
        assert all(line.startswith("Telegram settings save retries") for line in met), met
    else:
        assert met == []


def _parked(tmp_path, monkeypatch):
    _load()
    binding = sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"]
    monkeypatch.setattr(binding, "_PARK_CHECK_SEC", 0.01)
    state, api = _state(tmp_path, TELEGRAM_API_BASE="http://127.0.0.1:8081")
    return binding, state / "settings.json", api


def test_a_failed_read_is_no_change_and_only_a_changed_valid_read_ends_the_wait(tmp_path, monkeypatch):
    binding, settings, api = _parked(tmp_path, monkeypatch)
    fingerprint = binding.server_fingerprint(api)
    assert fingerprint is not None
    saved = settings.read_text(encoding="utf-8")

    async def scenario():
        parked = asyncio.create_task(binding.park_until_settings_change(api, fingerprint))
        for content in ("{", saved, "{", saved):  # failing and unchanged reads, in turn
            settings.write_text(content, encoding="utf-8")
            await asyncio.sleep(0.05)
            assert not parked.done()
        assert api.logs.count(("warning", _UNREADABLE)) == 1
        settings.write_text(saved.replace("8081", "8082"), encoding="utf-8")
        await asyncio.wait_for(parked, 5)

    asyncio.run(scenario())
    assert ("info", "Telegram settings changed after a rejection; polling resumes.") in api.logs


def test_a_wait_begun_without_a_reading_ends_only_on_a_successful_one(tmp_path, monkeypatch):
    binding, settings, api = _parked(tmp_path, monkeypatch)
    saved = settings.read_text(encoding="utf-8")
    settings.write_text("{", encoding="utf-8")
    assert binding.server_fingerprint(api) is None

    async def scenario():
        parked = asyncio.create_task(binding.park_until_settings_change(api, None))
        await asyncio.sleep(0.05)
        assert not parked.done() and api.logs.count(("warning", _UNREADABLE)) == 1
        settings.write_text(saved, encoding="utf-8")
        await asyncio.wait_for(parked, 5)

    asyncio.run(scenario())


@pytest.mark.parametrize("unavailable", [{}, {"TELEGRAM_BOT_TOKEN": ""}, {"TELEGRAM_BOT_TOKEN": None}])
def test_an_unavailable_token_is_no_reading_and_only_a_changed_token_ends_the_wait(tmp_path, monkeypatch, unavailable):
    # A closing host answers {} for the token: that says nothing about the saved token.
    binding, _settings, api = _parked(tmp_path, monkeypatch)
    fingerprint = binding.server_fingerprint(api)
    granted = dict(api.granted)

    async def scenario():
        parked = asyncio.create_task(binding.park_until_settings_change(api, fingerprint))
        api.granted = dict(unavailable)
        assert binding.server_fingerprint(api) is None
        await asyncio.sleep(0.05)
        assert not parked.done()
        api.granted = granted  # available again and unchanged
        await asyncio.sleep(0.05)
        assert not parked.done()
        api.granted = {"TELEGRAM_BOT_TOKEN": "123456:CORRECTED"}
        await asyncio.wait_for(parked, 5)

    asyncio.run(scenario())
    assert api.logs.count(("warning", _UNREADABLE)) == 1


_CLEARED = "Telegram bot token was cleared while polling waits; still waiting for a saved one."


def test_a_parked_wait_says_each_change_of_reason_and_a_closing_binding_says_nothing(tmp_path, monkeypatch):
    """Parked with the bridge's token binding: each change between a cleared token and settings that cannot be
    read is said (cleared, unreadable, cleared; then unreadable, cleared, unreadable), the same reason again
    says nothing, a new token ends the wait, and a closing binding claims no reason in either wait."""
    binding_mod, settings, api = _parked(tmp_path, monkeypatch)
    token_mod = sys.modules[f"{_PACKAGE}.lib.telegram_token"]
    saved = settings.read_text(encoding="utf-8")
    fingerprint = binding_mod.server_fingerprint(api, _TOKEN)
    cleared, unknown = {"status": "ok", "values": {}}, {"status": "unknown"}
    corrected = {"status": "ok", "values": {"TELEGRAM_BOT_TOKEN": "123456:CORRECTED"}}

    def bound(token: str):
        binding = token_mod.TokenBinding()
        binding.observe({"status": "ok", "values": {"TELEGRAM_BOT_TOKEN": token}})
        return binding

    def said() -> list:
        return [entry for entry in api.logs if "while polling waits" in entry[1] or "the bridge waits" in entry[1]]

    async def reach(count: int) -> None:
        """``count`` lines, and no more over further checks of the same reason."""
        deadline = time.monotonic() + 5
        while len(said()) < count:
            assert time.monotonic() < deadline, said()
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        assert len(said()) == count, said()

    async def scenario():
        binding = bound(_TOKEN)
        parked = asyncio.create_task(binding_mod.park_until_settings_change(api, fingerprint, binding))
        for count, reply in enumerate((cleared, unknown, cleared), start=1):
            binding.observe(reply)
            binding.observe(reply)  # the same state once more
            await reach(count)
        binding.observe(corrected)
        await asyncio.wait_for(parked, 5)

        binding = bound(_TOKEN)
        parked = asyncio.create_task(binding_mod.park_until_settings_change(api, fingerprint, binding))
        settings.write_text("{", encoding="utf-8")  # the saved settings cannot be read; the token stays in force
        await reach(4)
        binding.observe(cleared)
        await reach(5)
        binding.observe(unknown)
        await reach(6)
        settings.write_text(saved, encoding="utf-8")
        binding.observe(corrected)
        await asyncio.wait_for(parked, 5)

        closing = bound(_TOKEN)
        parked = asyncio.create_task(binding_mod.park_until_settings_change(api, fingerprint, closing))
        await asyncio.sleep(0.05)
        closing.close()
        waiting = asyncio.create_task(token_mod._wait_for_bot_token(api, closing, poll_sec=0.01))
        await reach(6)
        for task in (parked, waiting):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

    asyncio.run(scenario())
    assert said() == [("info", _CLEARED), ("warning", _UNREADABLE), ("info", _CLEARED),
                      ("warning", _UNREADABLE), ("info", _CLEARED), ("warning", _UNREADABLE)]
    assert api.logs.count(("info", "Telegram settings changed after a rejection; polling resumes.")) == 2


@pytest.mark.parametrize("readable", [True, False])
def test_a_parked_wait_stays_cancellable(tmp_path, monkeypatch, readable):
    binding, settings, api = _parked(tmp_path, monkeypatch)
    fingerprint = binding.server_fingerprint(api)
    if not readable:
        settings.write_text("{", encoding="utf-8")

    async def scenario():
        parked = asyncio.create_task(binding.park_until_settings_change(api, fingerprint))
        await asyncio.sleep(0.05)
        parked.cancel()
        with pytest.raises(asyncio.CancelledError):
            await parked

    asyncio.run(scenario())
    assert not any("resumes" in message for _level, message in api.logs)


@pytest.mark.parametrize("conflicts", [1, 15])  # 15 outlasts the supervisor's ten restarts
def test_a_competing_poll_is_retried_without_a_save_or_the_restart_budget(tmp_path, monkeypatch, conflicts):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "TELEGRAM_RETRY_INITIAL_SEC", 0.01)
    monkeypatch.setattr(plugin, "next_telegram_retry_delay", lambda delay: delay)
    received = _host_inbox(monkeypatch, plugin)
    written: list[tuple[str, str]] = []
    save_status = plugin._save_bridge_status
    monkeypatch.setattr(plugin, "_save_bridge_status",
                        lambda api, state, reason_code="", bot="", **kw: (written.append((state, reason_code)),
                                                                          save_status(api, state, reason_code, bot, **kw))[-1])
    server = _ConflictingServer(conflicts, first_update_id=30)
    with _host_loop(monkeypatch) as loop:
        asyncio.run_coroutine_threadsafe(server.__aenter__(), loop).result(5)
        state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
        server.push(_owner_message("after the conflict"))
        future = None
        try:
            future = _supervise(plugin, api)
            _wait(lambda: _texts(received) == ["after the conflict"]
                  and len(server.methods("getUpdates")) >= conflicts + 2)
            assert not future.done()
        finally:
            if future is not None:
                future.cancel()
            asyncio.run_coroutine_threadsafe(server.__aexit__(None, None, None), loop).result(5)
    assert len(server.methods("getMe")) == 1  # one run of the poller: nothing restarted it
    # Degraded while the token is held, ready after the first successful poll: one write each.
    assert written == [("ready", ""), ("degraded", "telegram_conflict"), ("ready", "")]
    assert _status(state) == {"state": "ready", "reason_code": "", "bot": "123456"}
    warnings = [message for level, message in api.logs if level == "warning" and "degraded" in message]
    assert warnings == ["Telegram poller degraded (TelegramRequestRejected): Telegram API getUpdates returned HTTP 409."]
    assert ("info", "Telegram poller recovered after TelegramRequestRejected; polling resumed.") in api.logs
    assert not any(level == "error" for level, _message in api.logs)


def test_the_observer_applies_settings_to_the_mini_app_on_its_first_read_and_after_each_change(monkeypatch):
    """Refresh is asked on the first read and after each accepted change, naming the token read, retried while it
    cannot settle, confirmed from the host's memory at each read after an applied answer, never asked for an
    unknown document, and the observer ends when the API closes."""
    plugin, _api, _notifier = _load()
    token_mod = sys.modules[plugin.__package__ + ".lib.telegram_token"]
    replies = iter([{"status": "ok", "values": {"TELEGRAM_BOT_TOKEN": "1:a"}, "missing": []},
                    {"status": "ok", "values": {"TELEGRAM_BOT_TOKEN": "1:a"}, "missing": []},
                    {"status": "unknown", "values": {}, "missing": []},
                    {"status": "ok", "values": {}, "missing": ["TELEGRAM_BOT_TOKEN"]},
                    {"status": "ok", "values": {}, "missing": ["TELEGRAM_BOT_TOKEN"]},
                    {"status": "access_closed", "values": {}, "missing": []}])
    outcomes = iter(["unchanged", "unchanged", "stop_unconfirmed", "restarted"])
    asked = []

    class Api:
        logs = []

        def get_settings_state(self, keys):
            return next(replies)

        def refresh_companion_process(self, name, expected=None, only_if_differs=False):
            asked.append((name, expected, only_if_differs))
            return next(outcomes)

        def log(self, level, message, **_fields):
            self.logs.append((level, message))

    api = Api()
    monkeypatch.setattr(token_mod, "WATCH_SEC", 0)
    woken = []  # the typing cue's wake: told of each accepted change, never of an unchanged or unknown read
    asyncio.run(token_mod.make_token_observer(api, "miniapp_gateway",
                                              lambda: woken.append(token_mod.binding_for(api).snapshot()))())
    assert woken == [("1:a", 1), ("", 2)]
    # First read; its confirmation at the next read; the change; its retry. Unknown asks nothing.
    assert asked == [("miniapp_gateway", {"TELEGRAM_BOT_TOKEN": token}, confirm)
                     for token, confirm in (("1:a", False), ("1:a", True), ("", False), ("", False))]
    assert token_mod.binding_for(api).state == "closed" and token_mod.binding_for(api).snapshot() == ("", 3)  # closing advanced it


@pytest.mark.parametrize("outcome,asks", [("not_desired", 1), ("disabled", 1), ("missing_grants", 1),
                                          ("settings_unknown", 3), ("settings_changed", 3), ("unchanged", 3)])
def test_the_observer_settles_on_each_refusal_of_the_closed_set_and_asks_again_only_after_the_others(
    monkeypatch, outcome, asks,
):
    """PluginAPI 2.4 answers any other reason not to run as ``not_desired``: one ask per generation, never a
    runtime-state read every tick; a state worth asking again (unreadable settings, or a save after this read)
    is asked each read, and a newer save warns nobody. After an applied answer each read only confirms it
    (``only_if_differs``), which the host answers from memory."""
    plugin, _api, _notifier = _load()
    token_mod = sys.modules[plugin.__package__ + ".lib.telegram_token"]
    replies = iter([{"status": "ok", "values": {"TELEGRAM_BOT_TOKEN": "1:a"}, "missing": []}] * 3
                   + [{"status": "access_closed", "values": {}, "missing": []}])
    asked = []

    class Api:
        logs = []

        def get_settings_state(self, keys):
            return next(replies)

        def refresh_companion_process(self, name, expected=None, only_if_differs=False):
            asked.append(only_if_differs)
            return outcome

        def log(self, level, message, **_fields):
            self.logs.append((level, message))

    monkeypatch.setattr(token_mod, "WATCH_SEC", 0)
    api = Api()
    asyncio.run(token_mod.make_token_observer(api, "miniapp_gateway")())
    assert asked == ([False] + [True] * (asks - 1) if outcome == "unchanged" else [False] * asks)
    warned = [message for level, message in api.logs if level == "warning"]
    once = f"Telegram Mini App could not apply the saved token yet ({outcome}); retrying."
    assert warned == ([once] if outcome == "settings_unknown" else [])  # settled, or a newer save to apply


def test_a_missing_token_waits_past_the_former_restart_budget(tmp_path, monkeypatch):
    """Without a token the supervised poller and notifier wait instead of failing: the host's runner with
    the poller's ten restarts and a fast backoff would have spent them all in this time."""
    plugin, _api, notifier = _load()
    state, api = _state(tmp_path)
    api.granted.clear()
    sends = []
    monkeypatch.setattr(plugin, "TelegramClient", lambda *a, **k: sends.append(a) or (_ for _ in ()).throw(AssertionError))
    with _host_loop(monkeypatch):
        poller = _supervise(plugin, api)
        spec = _StagedSupervisedTask(name="notifier", factory=notifier._make_notifier(api), restart_policy="on_failure",
                                     max_restarts=10, backoff_seconds=0.01)
        host = types.SimpleNamespace(_skill="telegram", _disclose_model_capable_dispatch=lambda *_args: None)
        notifying = extension_plugin_api.PluginAPIImpl._start_supervised_task(host, spec)
        try:
            time.sleep(1.0)
            assert not poller.done() and not notifying.done()
        finally:
            poller.cancel()
            notifying.cancel()
    assert sends == []
    assert plugin._bridge_status(api)["state"] == "missing_token"
    assert not [message for level, message in api.logs if level in {"error", "warning"}]


def _scripted_host(monkeypatch, plugin, answers: list[str]) -> tuple[list[dict], list[str]]:
    """The host's /chat/inject answering each post with the next scripted answer, then accepting: ``posts`` holds
    every delivery, ``accepted`` the owner message ids the host took (one entry per acceptance)."""
    posts: list[dict] = []
    accepted: list[str] = []

    async def host_post(_api, path, payload, *, method="POST"):
        if path != "/chat/inject":
            return 200, {}
        posts.append(payload)
        if payload.get("text") == "/panic":  # an inert stand-in for the host's Panic door: nothing is stopped
            return 202, {"ok": True, "status": "accepted"}
        answer = answers.pop(0) if answers else "accept"
        if answer == "not_accepted":  # the host's refusal before this attempt was recorded
            return 503, {"ok": False, "error": "the store is busy before acceptance", "code": "not_accepted"}
        if answer == "server_error":
            return 500, {"ok": False, "error": "busy while writing"}
        if answer == "unavailable":  # a 503 that does not say this attempt was not recorded
            return 503, {"ok": False, "error": "busy"}
        if answer == "silent":
            raise httpx.ReadTimeout("the host gave no answer")
        if payload["client_message_id"] in accepted:  # as the host knows a repeat (test_host_service_operation_identity)
            return 202, {"ok": True, "status": "accepted", "rejoined": True}
        accepted.append(payload["client_message_id"])
        if answer == "lost":
            raise httpx.ReadError("the host's answer was lost")
        return 202, {"ok": True, "status": "queued"}

    monkeypatch.setattr(plugin, "_host_post", host_post)
    return posts, accepted


@pytest.mark.parametrize("answers", [["not_accepted", "not_accepted"], ["silent", "lost"]], ids=["refused", "unanswered"])
def test_an_update_the_host_did_not_accept_is_delivered_again_and_accepted_once(tmp_path, monkeypatch, answers):
    """Refused before it was kept, or left without an answer by a stalled host, which may have taken it all the same."""
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    posts, accepted = _scripted_host(monkeypatch, plugin, list(answers))

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            server.push(_owner_message("first"))
            server.push(_owner_message("second"))
            await _poll(plugin, api, lambda: len(accepted) == 2 and len(server.methods("getUpdates")) >= 4)
            return server, state

    server, state = asyncio.run(scenario())
    assert [post["text"] for post in posts] == ["first", "first", "first", "second"], "the refused update came again"
    assert accepted == [posts[0]["client_message_id"], posts[3]["client_message_id"]], "each accepted once, in order"
    assert len({post["client_message_id"] for post in posts[:3]}) == 1, "the same delivery, not a new message"
    assert [form["offset"] for form in server.methods("getUpdates")][:3] == ["0", "0", "0"]
    assert _cursor(state)["offset"] == 12
    assert not server.methods("sendMessage"), "a delivery the host will take later is no failure to report"


@pytest.mark.parametrize("answer", ["server_error", "unavailable"])
def test_a_failure_the_host_answers_with_is_said_once_and_never_delivered_again(tmp_path, monkeypatch, answer):
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    posts, accepted = _scripted_host(monkeypatch, plugin, [answer])

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            server.push(_owner_message("first"))
            server.push(_owner_message("second"))
            await _poll(plugin, api, lambda: len(accepted) == 1 and _cursor(state)["offset"] == 12)
            return server, state

    server, state = asyncio.run(scenario())
    assert [post["text"] for post in posts] == ["first", "second"], "a failure is an answer: nothing is held behind it"
    assert accepted == [posts[1]["client_message_id"]]
    assert _cursor(state)["offset"] == 12
    assert len(server.methods("sendMessage")) == 1, "the owner is told once that the update failed"


def test_a_panic_already_received_goes_before_an_earlier_update_and_only_once(tmp_path, monkeypatch):
    """The owner's /panic, received past the per-poll limit of one, reaches the host's Panic door first and once, a
    stranger's /panic never does. After the next start the words before it start nothing, and those after it keep
    their id while the host refuses them twice. The Panic door here is an inert recorder."""
    plugin, _api_mod, _notifier = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    posts, accepted = _scripted_host(monkeypatch, plugin, ["not_accepted", "not_accepted"])
    stranger = {"message": {"message_id": 9001, "date": int(time.time()) + 5, "chat": {"id": 7, "type": "private"},
                            "from": {"id": 7, "first_name": "Stranger"}, "text": "/panic"}}

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin, TELEGRAM_MAX_UPDATES_PER_POLL=1)
            for update in (_owner_message("first"), _owner_message("second"), stranger, _owner_message("/panic"),
                           _owner_message("third")):
                server.push(update)
            await _poll(plugin, api, lambda: bool(posts))
            assert {form["offset"] for form in server.methods("getUpdates")} == {"0"}, "the cursor stays"
            await _poll(plugin, api, lambda: len(accepted) == 1 and _cursor(state)["offset"] == 15)  # the next start
            return server

    server = asyncio.run(scenario())
    assert [post["text"] for post in posts] == ["/panic", "third", "third", "third"]
    assert len({post["client_message_id"] for post in posts[1:]}) == 1 and accepted == [posts[1]["client_message_id"]]
    assert all(post["chat_id"] == 42 for post in posts), "a stranger's /panic is never delivered"
    assert [form["text"] for form in server.methods("sendMessage") if form["chat_id"] == "42"] == [
        plugin._LOCALIZED_TEXTS["en"]["before_panic"]]


@pytest.mark.parametrize("remember_early", [True, False], ids=["fixed", "mutation-control"])
def test_d3_lost_panic_answer_survives_rotation_inside_retried_batch(tmp_path, monkeypatch, remember_early):
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    if not remember_early:
        from importlib import import_module

        cursor = import_module(plugin.__package__ + ".lib.telegram_poll_binding").PollCursor
        monkeypatch.setattr(cursor, "remember_early", lambda *_: None)
    posts = []

    async def host_post(_api, path, payload):
        if path != "/chat/inject":
            return 200, {}
        text = payload["text"]
        posts.append(text)
        if text == "first" and posts.count(text) == 1:
            return 503, {"ok": False, "code": "not_accepted"}
        if text == "/panic":   # the inert host took the request, but its answer was lost
            raise httpx.ReadError("no delivery receipt")
        return 202, {"ok": True, "status": "queued"}

    monkeypatch.setattr(plugin, "_host_post", host_post)
    original_message = plugin._handle_owner_message
    rotations = []
    rotated_token = _TOKEN.split(":", 1)[0] + ":new-test-token"

    async def rotate_after_accepting_first(api, client, update, *args, **kwargs):
        await original_message(api, client, update, *args, **kwargs)
        if update["message"]["text"] == "first":
            binding = plugin.binding_for(api)
            previous = binding.snapshot()[1]
            api.granted["TELEGRAM_BOT_TOKEN"] = rotated_token
            assert binding.read_now(api) and not binding.current(previous)
            rotations.append(previous)

    monkeypatch.setattr(plugin, "_handle_owner_message", rotate_after_accepting_first)

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            respond = server.respond
            server.respond = lambda method, path, form: respond(method, path.replace(rotated_token, _TOKEN, 1), form)
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin, TELEGRAM_MAX_UPDATES_PER_POLL=1)
            for text in ("/panic", "first", "second", "third", "fourth"):
                server.push(_owner_message(text))
            await _poll(plugin, api, lambda: "fourth" in posts and _cursor(state)["offset"] == 15)

    asyncio.run(scenario())
    assert len(rotations) == 1
    assert [text for text in posts if text != "/panic"] == ["first", "first", "second", "third", "fourth"]
    assert posts[0] == "/panic"
    if remember_early:
        assert posts.count("/panic") == 1, posts
    else:
        assert posts.count("/panic") > 1, posts  # the same assertion above fails with the early record disabled


@pytest.mark.parametrize("host,lines", [
    ("takes it", ["before_panic"]), ("stops unsaved", ["panic_unconfirmed", "before_panic"]),
    ("takes it later", ["panic_waits", "panic_taken", "before_panic"]), ("fails", ["panic_unconfirmed", "before_panic"]),
    ("takes it later, on a full disk", ["panic_waits", "panic_taken"])])
def test_a_panic_sent_while_an_update_is_being_handled_does_not_wait_for_it(tmp_path, monkeypatch, host, lines):
    """A file on its way, a slow host: the reader asks on from the same position, so the Panic is heard within a
    moment. It ends the batch before it is asked, the unfinished update unconfirmed: that one starts nothing later, after
    the next start or where nobody knows what became of the Panic, and the phone is told so. One not taken yet is asked
    again, before anything else, until it is taken; the phone hears that once it is saved here, or cannot be."""
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    reader = sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"]
    monkeypatch.setattr(reader, "_PANIC_PEEK_SEC", 0.02)
    posts, saved, polls, say, later, full = [], [], [], reader._say_under, "later" in host, "full" in host

    def no_space(*_args):
        raise OSError("fixture: no space left")

    if full:
        monkeypatch.setattr(plugin.PollCursor, "save", no_space)

    async def scenario():
        async def say_under(client, update, lang, key):
            if key == "panic_taken":
                saved.append(bool(_cursor(state).get("early")))
                polls.append(len(server.methods("getUpdates")))
                await asyncio.sleep(0.1)
            await say(client, update, lang, key)

        monkeypatch.setattr(reader, "_say_under", say_under)
        host_answers = asyncio.Event()

        async def host_post(_api, path, payload):
            if path != "/chat/inject":
                return 404, {}
            posts.append(payload["text"])
            if payload["text"] == "/panic":
                answer = {"stops unsaved": (503, {"ok": False, "code": "panic_unconfirmed"}), "fails": (500, {})}
                if later and posts.count("/panic") < 3:
                    return 503, {"ok": False, "code": "not_accepted"}
                return answer.get(host, (202, {"ok": True}))
            if len(posts) == 1:
                await host_answers.wait()
            return 202, {"ok": True, "status": "queued"}

        monkeypatch.setattr(plugin, "_host_post", host_post)
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            server.push(_owner_message("read this file"))
            poller = asyncio.create_task(plugin._poller(api))
            try:
                await _until(lambda: posts == ["read this file"])
                server.push(_owner_message("/panic"))
                await _until(lambda: posts.count("/panic") == asks)
                assert {form["offset"] for form in server.methods("getUpdates")} == {"0"}, "nothing was confirmed"
                if host != "fails":
                    await _until(lambda: len(server.methods("sendMessage")) == len(lines) - (not full))
                    asked = polls[0] if polls else len(server.methods("getUpdates"))
                    await asyncio.sleep(0.2)
                    assert len(server.methods("getUpdates")) == asked, "a stopping app is given nothing more"
                else:
                    await _until(lambda: _cursor(state)["offset"] == 12)
            finally:
                poller.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await poller
            if host != "fails" and not full:  # the next start
                await _poll(plugin, api, lambda: _cursor(state)["offset"] == 12)
            return [form["text"] for form in server.methods("sendMessage")]

    asks = 3 if later else 1
    said = asyncio.run(scenario())
    assert posts == ["read this file", *["/panic"] * asks] and saved == [not full] * later
    assert said == [plugin._LOCALIZED_TEXTS["en"][line] for line in lines]


def test_a_panic_sent_now_does_not_wait_for_the_line_an_earlier_one_gets(tmp_path, monkeypatch):
    """One sent before this start stops nothing and is told so; Telegram may take that line slowly."""
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"], "_PANIC_PEEK_SEC", 0.02)
    posts, _accepted = _scripted_host(monkeypatch, plugin, [])
    earlier, told = _owner_message("/panic"), []
    earlier["message"]["date"] = 1

    async def scenario():
        async def send_message(_client, _chat_id, text, *_args, **_kwargs):
            told.append(text)
            await asyncio.Event().wait()

        monkeypatch.setattr(plugin.TelegramClient, "send_message", send_message)
        async with _CloudServer(first_update_id=10) as server:
            _saved, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            server.push(earlier)

            def asked():
                if told and len(server.queue) == 1:
                    server.push(_owner_message("/panic"))
                return bool(posts)

            await _poll(plugin, api, asked, pause=0)  # the app may end this reader the moment the host has answered

    asyncio.run(scenario())
    assert told == [plugin._LOCALIZED_TEXTS["en"]["panic_earlier"]] and [post["text"] for post in posts] == ["/panic"]


@pytest.mark.parametrize("door", ["closed", "silent", "broken", "refuses"])
@pytest.mark.parametrize("owner", ["known", "unsaved", "unknown", "another"])
def test_a_panic_its_host_service_does_not_answer_reaches_the_process_it_runs_in(tmp_path, monkeypatch, owner, door):
    """An ordinary restart closes that service before this reader stops, and a busy server loop answers late. The
    process's own emergency door then hears the same owner, at once; a stop it could not save is said. While nobody knows
    the owner the phone hears that nothing is stopped yet, and it is asked again. A refusal of the service's own, as
    after my human took this skill's permission back, stands."""
    from ouroboros import server_control

    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    words, stopped = plugin._LOCALIZED_TEXTS["en"], threading.Event()
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr(server_control, "_PANIC_INPUTS", {})
    monkeypatch.setattr("ouroboros.config.resolve_data_dir", lambda: tmp_path)
    monkeypatch.setattr("ouroboros.panic_source.record_source", lambda *_a, **_k: None)
    if owner == "unsaved":
        def full_disk(_root):
            raise OSError("fixture: no space left")

        monkeypatch.setattr(server_control, "_write_panic_flag", full_disk)
    process_door = server_control.PanicIngress(stopped.set, tmp_path)
    if owner != "unknown":
        pair = 77 if owner == "another" else 42
        process_door.observe_owner({"initialization_id": "i", "owner_external_id": pair, "owner_external_chat_id": pair})
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: types.SimpleNamespace(panic=process_door))
    if door != "closed":
        async def host_post(*_args, **_kwargs):
            if door == "refuses":
                return 403, {"error": "permission denied"}
            if door == "broken":  # its own code failed before it could ask anybody
                return 500, {}
            raise httpx.ReadTimeout("no answer")

        monkeypatch.setattr(plugin, "_host_post", host_post)
    stops = owner in ("known", "unsaved") and door != "refuses"

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            monkeypatch.setenv("OUROBOROS_HOST_SERVICE_PORT", _closed_base().rsplit(":", 1)[1])
            server.push(_owner_message("delete the old branches"))
            server.push(_owner_message("/panic"))
            if stops:
                await _poll(plugin, api, lambda: stopped.is_set() and len(server.methods("sendMessage")) == (owner == "unsaved"))
            await _poll(plugin, api, lambda: _cursor(state)["offset"] == 12 or door == "closed" and not stops
                        and len(server.methods("getUpdates")) >= 4)
            return [form["text"] for form in server.methods("sendMessage")]

    said = asyncio.run(scenario())
    assert stopped.is_set() is stops and server_control._restart_stop_requested is stops
    assert said == ([words["before_panic"]] if stops and owner == "known" else
                    [words["panic_waits"]] if door == "closed" and not stops else
                    [words["panic_unconfirmed"], words["before_panic"]])


def test_a_closed_door_is_known_before_a_panic_stops_waiting_for_it(tmp_path, monkeypatch):
    """Windows refuses a closed port after two seconds, the whole time a Panic waits for its answer. Taken for a silent
    door, that Panic was dropped with "will not be retried"; a closed one asked nobody, so it is asked again."""
    plugin, _, _ = _load()
    _saved, api = _state(tmp_path)

    class ClosedOnWindows(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            limit = request.extensions["timeout"]["connect"]
            await asyncio.sleep(min(limit, 2.03))
            raise (httpx.ConnectTimeout if limit < 2.03 else httpx.ConnectError)("fixture: a closed port", request=request)

    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(**kwargs, transport=ClosedOnWindows()))
    monkeypatch.setattr("supervisor.message_bus.try_get_bridge", lambda: None)
    with pytest.raises(plugin.InjectNotAccepted):
        asyncio.run(plugin._handle_owner_message(
            api, types.SimpleNamespace(bot_id="1"), {"update_id": 1, **_owner_message("/panic")}, 1, "all", "en"))


def test_words_the_host_was_not_there_to_take_are_delivered_when_it_is(tmp_path, monkeypatch):
    """An ordinary restart closes the host's door before this reader stops: a refused connection carried nothing."""
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_TOLD_SEC", 0.02)
    posts = []

    async def host_post(_api, _path, payload):
        posts.append(payload["text"])
        return 202, {"ok": True, "status": "queued"}

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            monkeypatch.setenv("OUROBOROS_HOST_SERVICE_PORT", _closed_base().rsplit(":", 1)[1])
            server.push(_owner_message("are you back?"))
            await _poll(plugin, api, lambda: len(server.methods("getUpdates")) >= 6)
            assert {form["offset"] for form in server.methods("getUpdates")} == {"0"}
            monkeypatch.setattr(plugin, "_host_post", host_post)
            await _poll(plugin, api, lambda: _cursor(state)["offset"] == 11)
            return [form["text"] for form in server.methods("sendMessage")]

    assert asyncio.run(scenario()) == [plugin._LOCALIZED_TEXTS["en"]["message_waits"]], "a long wait is said, once"
    assert posts == ["are you back?"]


def test_the_minutes_a_host_is_silent_count_as_waiting(tmp_path, monkeypatch):
    """The phone hears of the wait after the first attempt that got no answer, not after eight of them, and once."""
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_TOLD_SEC", 0.2)
    posts, heard, telegram = [], [], []

    async def host_post(_api, _path, payload):
        posts.append(payload["client_message_id"])
        heard.append(len(telegram[0].methods("sendMessage")))
        if len(posts) < 3:
            await asyncio.sleep(0.25)
            raise httpx.ReadTimeout("no answer")
        return 202, {"ok": True, "status": "queued"}

    monkeypatch.setattr(plugin, "_host_post", host_post)

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            telegram.append(server)
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            server.push(_owner_message("are you there?"))
            await _poll(plugin, api, lambda: _cursor(state)["offset"] == 11)
            return [form["text"] for form in server.methods("sendMessage")]

    assert asyncio.run(scenario()) == [plugin._LOCALIZED_TEXTS["en"]["message_waits"]]
    assert heard == [0, 1, 1] and len(set(posts)) == 1, "the same message each time"


def test_a_progress_index_that_cannot_be_saved_fails_no_accepted_message(tmp_path, monkeypatch):
    """Which bubble Silent Mode edits next is cosmetic: the words were taken, and the phone hears no failure."""
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    _posts, accepted = _scripted_host(monkeypatch, plugin, [])
    index = sys.modules[f"{_PACKAGE}.lib.telegram_state"]

    def full_disk(*_args):
        raise OSError("fixture: no space left")

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            index._set_silent_msg(api, "", 42, 7)
            monkeypatch.setattr(index, "_save_editable_state", full_disk)
            server.push(_owner_message("first"))
            await _poll(plugin, api, lambda: _cursor(state)["offset"] == 11)
            return server.methods("sendMessage")

    assert asyncio.run(scenario()) == [] and len(accepted) == 1


def test_d7_held_reply_keeps_its_row_and_native_card_after_restart_at_server_alias(tmp_path, monkeypatch):
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.5)
    posts, accepted = _scripted_host(monkeypatch, plugin, ["not_accepted"])
    targets = {"address": "task:first-card", "child": "first-card", "card_message_id": 8}
    monkeypatch.setattr(plugin, "_reply_target", lambda *_args, **_kwargs: dict(targets))

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            update = _owner_message("Can you check this?")
            update["message"]["reply_to_message"] = {"message_id": 8, "from": {"id": 123, "is_bot": True}}
            server.push(update)
            await _poll(plugin, api, lambda: bool(posts) and bool(_cursor(state).get("held")))
            targets.clear()  # neither the Project reference nor the native card is in the mutable lookup now
            plugin.merge_settings(state, {"TELEGRAM_API_BASE": server.origin.replace("127.0.0.1", "localhost")})
            await _poll(plugin, api, lambda: bool(accepted))
            assert not _cursor(state).get("held")
            assert _cursor(state)["base"] != server.origin and _cursor(state)["offset"] == 11

    asyncio.run(scenario())
    assert len(posts) == 2 and len(accepted) == 1
    assert [post["reply_to"] for post in posts] == ["task:first-card"] * 2
    assert [post["transport"]["reply_card_message_id"] for post in posts] == [8, 8]


def test_c3_missing_token_waits_even_with_an_existing_reply_destination(tmp_path, monkeypatch):
    plugin, api_mod, notifier = _load()
    _, api = _state(tmp_path)
    api.granted.clear()
    event = {"transport": {"kind": "telegram", "conversation_id": "42", "bot_id": "123"}}

    def never_compare(*_args):
        pytest.fail("an empty token is not another bot")

    monkeypatch.setattr(plugin, "_mirror_options", never_compare)
    monkeypatch.setattr(notifier, "_mirror_options", never_compare)
    with pytest.raises(api_mod.TelegramTokenMissing):
        plugin._bridge_client(api, event, 42)
    outcome, error = asyncio.run(notifier._push_notification(api, 42, "Completed", event=event))
    assert outcome == "transient" and isinstance(error, api_mod.TelegramTokenMissing)


def test_a2_reply_panic_is_unconfirmed_only_when_the_host_says_not_accepted(tmp_path, monkeypatch):
    plugin, _, _ = _load()
    monkeypatch.setattr(plugin, "_HONOR_ENV_PROXIES", False)
    monkeypatch.setattr(plugin, "_NOT_ACCEPTED_RETRY_SEC", 0.01)
    posts = []

    async def host_post(_api, path, payload):
        if path == "/chat/inject":
            posts.append(payload)
            if len(posts) == 1:
                return 503, {"ok": False, "code": "not_accepted"}
        return 202, {"ok": True, "status": "accepted"}

    monkeypatch.setattr(plugin, "_host_post", host_post)

    async def scenario():
        async with _CloudServer(first_update_id=10) as server:
            state, api = _state(tmp_path, TELEGRAM_API_BASE=server.origin)
            update = _owner_message("/panic")
            update["message"]["reply_to_message"] = {"message_id": 8}
            server.push(update)
            await _poll(plugin, api, lambda: len(posts) >= 2)
            assert {form["offset"] for form in server.methods("getUpdates")} == {"0"}
            await _poll(plugin, api, lambda: _cursor(state)["offset"] == 11)  # the next start

    asyncio.run(scenario())
    assert len(posts) == 2 and posts[0] == posts[1] and posts[0]["text"] == "/panic"


@pytest.mark.parametrize(("raised", "expected"), [
    ("Telegram settings are busy.", "HTTP 409, class=busy"),
    ("Could not persist Telegram settings.", "HTTP 409, class=persist_failed"),
    ("http://127.0.0.1:9/bot123:SECRET", "HTTP 409, class=unknown"),
])
def test_a_refused_corrected_save_reports_only_its_safe_class(tmp_path, monkeypatch, raised, expected):
    """The real Save handler refusing, read through ``_save``: its failure line, never the body or the address."""
    plugin, _api_mod, _notifier = _load()
    _state_dir, api = _state(tmp_path)
    module = sys.modules[plugin._make_settings_save.__module__]

    def refuse(_state_dir, _payload, _api):
        raise module.TelegramSettingsError(raised)

    monkeypatch.setattr(module, "merge_settings", refuse)
    with pytest.raises(pytest.fail.Exception) as failure:
        _save(plugin, api, "http://127.0.0.1:8081")
    assert str(failure.value) == f"the save was refused: {expected}"


def test_a_save_refusal_message_that_is_not_a_string_is_unknown_not_a_crash():
    for body in (b'{"message": {"a": 1}}', b'{"message": [1]}', b'{"message": 5}', b"not json", b"[]", None):
        line = _refusal_class(types.SimpleNamespace(status_code=409, body=body))
        assert line == "HTTP 409, class=unknown"

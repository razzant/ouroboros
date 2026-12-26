"""The shipped Telegram skill for its tests: its modules loaded afresh, a PluginAPI stand-in, the registered bridge with
its journal, and a Bot API origin on loopback. Nothing leaves the machine; no owner token or setting is read.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import socket
import sys
import time
import types
import urllib.parse
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1] / "skills" / "telegram"
_PACKAGE = "telegram_proxy_test"
_TOKEN = "123456:SECRET-BOT-TOKEN"
_MESSAGE_METHODS = frozenset({"sendMessage", "sendRichMessage", "sendPhoto", "sendVideo", "sendDocument", "sendAudio",
                              "editMessageText"})
_BOT = _TOKEN.split(":", 1)[0]
_LONG = " ".join(f"word{index}" for index in range(1200))  # three Telegram messages


def _load():
    for name in [key for key in sys.modules if key == _PACKAGE or key.startswith(f"{_PACKAGE}.")]:
        sys.modules.pop(name, None)
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(_ROOT)]
    sys.modules[_PACKAGE] = package
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}.plugin", _ROOT / "plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    assert spec.loader is not None
    spec.loader.exec_module(plugin)
    # Tests count the polls of a batch: on a slow machine the look for a Panic beside it would be one more.
    sys.modules[f"{_PACKAGE}.lib.telegram_poll_binding"]._PANIC_PEEK_SEC = 60.0
    return plugin, sys.modules[f"{_PACKAGE}.lib.telegram_api"], sys.modules[f"{_PACKAGE}.lib.telegram_notifier"]


class _Api:
    """PluginAPI stand-in: ``get_settings`` answers only what was granted and asked for."""

    def __init__(self, state_dir, granted):
        self.state_dir = Path(state_dir)
        self.granted = dict(granted)
        self.logs = []

    def get_state_dir(self):
        return str(self.state_dir)

    def get_settings(self, keys):
        return {key: self.granted[key] for key in keys if key in self.granted}

    def get_runtime_info(self):
        return {"data_dir": str(self.state_dir)}

    def get_skill_token(self):
        return types.SimpleNamespace(use_in_request=lambda: "skill-token")

    def log(self, level, message, **_fields):
        self.logs.append((level, message))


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


def _bridge(data: Path, base: str, **settings) -> _Bridge:
    """One load of the skill with its state where an installation keeps it: ``<data>/state/skills/telegram``."""
    (data / "state" / "skills").mkdir(parents=True, exist_ok=True)
    bridge = _Bridge(data / "state" / "skills" / "telegram", base, **settings)
    bridge.api.get_runtime_info = lambda: {"data_dir": str(data)}
    return bridge


async def _until(condition, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def _run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), timeout=60))


def _exact(card_message_id=0):
    """An accepted exact Reply's own turn as the host addresses it (``chat_references.exact_reply_transport``)."""
    return {"kind": "telegram", "conversation_id": "42", "bot_id": _BOT, "host_address": "reply", "exact_reply": {
        "owner_message_id": 10, "child_task_id": "helper",
        **({"card_message_id": card_message_id} if card_message_id else {})}}

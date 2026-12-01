"""The shipped Telegram skill for tests, and the owner's chat 42 behind the real message bus.

``load_skill`` loads the skill afresh, replacing its package's entries in ``sys.modules``. ``telegram_phone``, the
body of a suite's ``phone`` fixture, gives that load a private state and data folder, records every Bot API request
instead of making it and hands each outbound event the bus publishes to the skill's outbound handler; its
``register()`` runs the skill's own ``register()`` over the same folders and returns what it subscribed, unstarted.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import httpx

_PACKAGE = "telegram_shared_test"
ASK = "Добавь в экспорт оглавление"


def load_skill():
    """The skill's plugin module and its Bot API client module, from a fresh load."""
    root = Path(__file__).resolve().parents[1] / "skills" / "telegram"
    for name in [key for key in sys.modules if key == _PACKAGE or key.startswith(f"{_PACKAGE}.")]:
        sys.modules.pop(name, None)
    package = types.ModuleType(_PACKAGE)
    package.__path__ = [str(root)]
    sys.modules[_PACKAGE] = package
    spec = importlib.util.spec_from_file_location(f"{_PACKAGE}.plugin", root / "plugin.py")
    plugin = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = plugin
    assert spec.loader is not None
    spec.loader.exec_module(plugin)
    return plugin, sys.modules[f"{_PACKAGE}.lib.telegram_api"]


class Api:
    def __init__(self, state_dir, data_dir):
        self.state_dir, self.data_dir, self.logs = state_dir, data_dir, []

    def get_state_dir(self):
        return str(self.state_dir)

    def get_runtime_info(self):
        return {"data_dir": str(self.data_dir)}

    def get_settings(self, _keys):
        return {"TELEGRAM_BOT_TOKEN": "test-token"}

    def log(self, level, message):
        self.logs.append((level, message))


class Registrar(Api):
    """The PluginAPI ``register()`` meets: it keeps what is subscribed, by topic, and the supervised tasks."""

    def __init__(self, state_dir, data_dir):
        super().__init__(state_dir, data_dir)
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


def telegram_phone(tmp_path, monkeypatch):
    """The owner's Telegram chat 42 behind the real bus; ``calls`` holds every Bot API request."""
    from ouroboros.event_bus import CHAT_OUTBOUND
    from ouroboros.utils import append_jsonl
    from supervisor import message_bus, queue

    plugin, transport = load_skill()
    data, skill = tmp_path / "data", tmp_path / "skill"
    data.mkdir()
    skill.mkdir()
    (skill / "settings.json").write_text(json.dumps({"TELEGRAM_CHAT_ID": "42"}), encoding="utf-8")
    api = Api(skill, data)
    calls = []

    class Wire:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            pass

        async def post(self, url, *, data, files):
            calls.append((url.rsplit("/", 1)[-1], dict(data or {})))
            return httpx.Response(200, json={"ok": True, "result": {"message_id": 100 + len(calls)}})

    monkeypatch.setattr(transport.httpx, "AsyncClient", Wire)
    handle = plugin._make_outbound(api)
    frames = []

    def publish(topic, event):
        if topic == CHAT_OUTBOUND:
            asyncio.run(handle(dict(event)))

    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    for name, value in (("DATA_DIR", data), ("get_bridge", lambda: bridge),
                        ("load_state", lambda: {"owner_id": 42}), ("publish_event", publish)):
        monkeypatch.setattr(message_bus, name, value)
    for name, value in (("DRIVE_ROOT", str(data)), ("RUNNING", {}), ("PENDING", []),
                        ("ADMISSION_RESERVATIONS", {}), ("ACCEPTANCE_FENCES", {})):
        monkeypatch.setattr(queue, name, value)
    ctx = SimpleNamespace(DRIVE_ROOT=data, RUNNING={}, PENDING=[], bridge=bridge, append_jsonl=append_jsonl,
                          send_with_budget=message_bus.send_with_budget, persist_queue_snapshot=lambda **_kw: None)
    state = sys.modules[plugin.__package__ + ".lib.telegram_state"]

    def owner(mid, text=ASK, *, accept=True):
        """One owner message of this Telegram chat, through the bridge's map and the real ingress."""
        message = {"message_id": mid, "chat": {"id": 42, "type": "private"}, "from": {"id": 42}, "text": text}
        state._owner_message_seen(api, "", 42, mid)
        fields = state._owner_ingress_fields(api, "", 42, message, mid)
        if not accept:
            return fields
        receiver = SimpleNamespace(enqueue_local_message=lambda *_a, **_k: None)
        row, _ = message_bus.accept_local_message(receiver, data, text, chat_id=42, user_id=42,
                                                  source="skill:telegram", **fields)
        return row

    def register():
        """The skill's own ``register()`` over these folders, its Mini App and environment proxies off."""
        registrar = Registrar(skill, data)
        plugin.register_miniapp = lambda _api: False
        plugin._HONOR_ENV_PROXIES = False
        plugin.register(registrar)
        return registrar

    return SimpleNamespace(
        plugin=plugin, api=api, ctx=ctx, bridge=bridge, data=data, calls=calls, frames=frames, owner=owner,
        register=register, sent=lambda: [data for method, data in calls if method == "sendMessage"],
        acks=lambda: [f for f in frames if f.get("type") == "message_annotation"],
        rows=lambda: [f for f in frames if f.get("type") == "chat" and f.get("role") == "system"])

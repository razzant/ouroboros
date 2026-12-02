"""Fake provider wire and provider fixtures for the Grok and OpenAI realtime adapters.

No provider, credentials or network: the wire speaks the adapters' JSON directly.
The provider-contract checks and the live-call checks share these doubles.
"""
import asyncio
import copy
import importlib.util
import json
import socket
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.contracts.live_conversation import LiveOptions
from ouroboros.contracts.realtime import RealtimeInput, canonical_json
from tests._socket_seal import block_network_except_socketpair


@pytest.fixture(autouse=True)
def deny_network(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("Provider tests use fake sockets only")
    block_network_except_socketpair(monkeypatch, refused)
    monkeypatch.setattr(socket, "create_connection", refused)


@pytest.fixture
def providers(monkeypatch):
    result = {}
    for engine in ("grok", "openai"):
        directory = Path(__file__).resolve().parents[1] / "skills" / (engine + "_realtime")
        name = "_test_voice_" + engine
        spec = importlib.util.spec_from_file_location(name, directory / "plugin.py", submodule_search_locations=[str(directory)])
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        registrations = {}
        api = SimpleNamespace(register_realtime_provider=lambda name, **kw: registrations.update(kw),
                              get_settings=lambda _: pytest.fail("Injected sockets never read credentials"))
        module.register(api)
        result[engine] = SimpleNamespace(module=module, **registrations)
    yield result
    for name in list(sys.modules):
        if name.startswith("_test_voice_") and "." in name:
            sys.modules.pop(name)


def selected(messages=None, tools=()):
    return RealtimeInput("synthetic-model", canonical_json(messages if messages is not None else [
        {"role": "system", "content": "Host rules."},
        {"role": "system", "content": "The owner opened this call and can hear you."},
    ]), canonical_json(tools), 256, "nano", "core", "view")


class Wire:
    def __init__(self, engine="openai"):
        self.engine = engine
        self.sent, self.received, self.session = [], [], {}
        self.events = asyncio.Queue()
        self.closed = False
        self.after_close = lambda: None

    def put(self, event):
        self.events.put_nowait(copy.deepcopy(event))

    async def recv(self):
        value = await self.events.get()
        self.received.append(value)
        return canonical_json(value)

    async def send(self, raw):
        event = json.loads(raw)
        self.sent.append(event)
        if event["type"] == "session.update":
            for key, value in event["session"].items():
                if key == "audio":
                    for direction, fields in value.items():
                        self.session.setdefault("audio", {}).setdefault(direction, {}).update(fields)
                else:
                    self.session[key] = value
            self.put({"type": "session.updated", "session": self.session})
        elif event["type"] == "conversation.item.create":
            kind = "conversation.item.added" if self.engine == "grok" else "conversation.item.done"
            self.put({"type": kind, "item": event["item"],
                      "previous_item_id": event.get("previous_item_id")})
        elif event["type"] == "conversation.item.truncate":
            self.put({"type": "conversation.item.truncated", "item_id": event["item_id"],
                      "audio_end_ms": event["audio_end_ms"]})

    @asynccontextmanager
    async def connect(self, model):
        try:
            yield self
        finally:
            self.after_close()
            self.closed = True


def make(providers, engine, options=None, value=None, wire=None, observe=None):
    wire = wire or Wire(engine)
    adapter = providers[engine].session(value or selected(), options or LiveOptions(),
        connect=wire.connect, observe=observe or (lambda *_: None))
    return adapter, wire


async def drain(adapter, wire):
    while not wire.events.empty():
        await adapter.receive()

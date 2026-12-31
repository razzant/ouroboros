"""A local chat host and worker event passes for delivery and replay tests."""

import time
from collections import OrderedDict, deque
from threading import Event
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_retry as retry, dialogue_store, server_liveness, utils
from supervisor import events_chat_delivery as delivery, message_bus, progress_delivery, terminal_delivery as td
from supervisor.event_observation import ObservedEventQueue
from tests._dialogue import confirm_first_use


@pytest.fixture
def host(tmp_path, monkeypatch):
    confirm_first_use(tmp_path)
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "text": "seed", "ts": "2026-01-01T00:00:00Z"})
    frames = []
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    wire = ObservedEventQueue()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(utils, "_log_sink", None)
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(delivery, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(delivery, "_DEFERRED_DELIVERIES", set())
    monkeypatch.setattr(progress_delivery, "_fences", {})
    monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
    monkeypatch.setattr(retry, "_rows", OrderedDict())
    monkeypatch.setattr(retry, "_bytes", 0)
    monkeypatch.setattr(retry, "_offer_seq", 0)
    monkeypatch.setattr(retry, "_in_flight", None)
    monkeypatch.setattr(retry, "_retry_after", 0)
    monkeypatch.setattr(retry, "_counts", dict.fromkeys(retry._counts, 0))
    monkeypatch.setattr(retry, "_requested", Event())
    monkeypatch.setattr(retry, "_wake", None)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=wire,
                          send_with_budget=message_bus.send_with_budget, append_jsonl=utils.append_jsonl)
    return SimpleNamespace(root=tmp_path, ctx=ctx, wire=wire, frames=frames)


def drain(trace):
    server_liveness.drain_worker_events(trace.bus, trace.ctx, [time.monotonic(), {}, time.thread_time(), None],
                                       on_restart=lambda *_: pytest.fail("no restart event"))


def sweep(trace):
    """One duty pass (deferred continuations, aged replay), then the consumer sends what it queued."""
    replayed = td.replay_pending_deliveries(trace.root, event_queue=trace.bus)
    drain(trace)
    return replayed

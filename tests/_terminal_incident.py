"""The worker's terminal receipt and its projections through the host and history."""
import asyncio
import json
from collections import deque
from types import SimpleNamespace

from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.utils import append_jsonl
from supervisor import events_chat_delivery as delivery
from supervisor import message_bus

RAW = "RAW INTERMEDIATE OUTPUT " * 40
SALVAGE_ENGLISH = (
    "⚠️ A model-provider outage stopped this task before Ouroboros produced "
    "a complete answer. The full intermediate output and technical details are preserved in the task details."
)
SALVAGE_NOTICE = {"code": "host_salvage", "template": SALVAGE_ENGLISH, "values": {}}
LINEAGE = {"delegation_role": "subagent", "parent_task_id": "root-1", "root_task_id": "root-1",
           "subagent_role": "researcher"}
CHILD_TASK = {"id": "kid-1", "chat_id": 1, **LINEAGE}


def _wire(tmp_path, monkeypatch):
    bridge = message_bus.LocalChatBridge({})
    frames, published = [], []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda _topic, event: published.append(dict(event)))
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, append_jsonl=append_jsonl,
                           send_with_budget=message_bus.send_with_budget)
    return host, frames, published


def _replayed_rows(tmp_path):
    response = asyncio.run(
        make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"}))
    )
    return json.loads(response.body)["messages"]


def _worker_final(tmp_path, task, *, origin="host_salvage", text=RAW, **usage):
    """The worker's own terminal frame, as ``emit_task_results`` builds it."""
    from ouroboros.subagent_messages import subagent_message_meta
    from ouroboros.task_finalization import prepare_terminal_send_event

    send_event = {"type": "send_message", "chat_id": task["chat_id"], "text": text, "log_text": text,
                  "format": "markdown", "task_id": task["id"], "ts": "2026-09-20T00:00:00Z"}
    meta = subagent_message_meta(task, task_id=task["id"])
    if meta:
        send_event["progress_meta"] = dict(meta)
    return prepare_terminal_send_event(
        tmp_path, task, text, {"terminal_origin": origin, **usage}, send_event, presence=False,
    )

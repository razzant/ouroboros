"""A subagent's host-salvage receipt is a row of that child's card.

The producer names the placement (``card_row`` with a stable ``card_row_id``) on
the ``terminal_incident`` row of a task whose lineage says ``subagent``; a root's
receipt stays the ordinary System row. The placement rides ``progress_meta``, so
it reaches the stored chat row, history replay, the live frame and the owed
outbox row through the plumbing every other card row already uses.
"""

from tests import _dialogue as dialogue_test

import asyncio
import json
from collections import deque
from types import SimpleNamespace

import pytest

from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.memory_inventory import terminal_status
from ouroboros.utils import append_jsonl
from supervisor import events_chat_delivery as delivery, message_bus
from supervisor.terminal_delivery import (
    delivery_id_for,
    pending_deliveries,
    project_terminal_result_event,
    register_pending_delivery,
    replay_pending_deliveries,
)
from tests._store_shared import seed_result


RAW = "RAW INTERMEDIATE OUTPUT " * 40
SALVAGE_ENGLISH = (
    "⚠️ A model-provider outage stopped this task before Ouroboros produced "
    "a complete answer. The full intermediate output and technical details are preserved in the task details."
)
SALVAGE_NOTICE = {"code": "host_salvage", "template": SALVAGE_ENGLISH, "values": {}}
LINEAGE = {"delegation_role": "subagent", "parent_task_id": "root-1", "root_task_id": "root-1",
           "subagent_role": "researcher"}
CHILD_TASK = {"id": "kid-1", "chat_id": 1, **LINEAGE}
ROW_ID = delivery_id_for("kid-1", RAW) + ":terminal_incident"


def _project(task, *, origin="host_salvage", meta=None, task_id="kid-1"):
    base = {"type": "send_message", "chat_id": 1, "task_id": task_id, "text": RAW,
            "log_text": RAW, "format": "markdown"}
    if meta is not None:
        base["progress_meta"] = dict(meta)
    return project_terminal_result_event(
        "unused", task, task_id, result_text=RAW, terminal_origin=origin, base_event=base,
    )


def test_subagent_salvage_row_names_its_card_placement():
    event = _project(CHILD_TASK)
    assert event["system_type"] == "terminal_incident" and event["role"] == "system"
    assert event["progress_meta"] == {"card_row": "timeline", "card_row_id": ROW_ID, "notice": SALVAGE_NOTICE}
    assert len(ROW_ID) <= 200, "the stored row keeps an id only up to 200 characters"


def test_lineage_carried_by_the_send_event_is_enough_and_is_kept():
    """The worker's final frame already carries the child lineage in its meta;
    the stamp joins those facts instead of replacing them."""
    meta = {"subagent_task_id": "kid-1", **LINEAGE}
    event = _project({"id": "kid-1", "chat_id": 1}, meta=meta)
    assert event["progress_meta"] == {**meta, "card_row": "timeline", "card_row_id": ROW_ID, "notice": SALVAGE_NOTICE}


@pytest.mark.parametrize("task", [
    {"id": "root-1", "chat_id": 1},
    {"id": "root-1", "chat_id": 1, "delegation_role": "", "root_task_id": "root-1"},
    None,
])
def test_root_salvage_row_carries_no_placement(task):
    event = _project(task, task_id="root-1")
    assert event["system_type"] == "terminal_incident"
    assert event["progress_meta"] == {"notice": SALVAGE_NOTICE}


@pytest.mark.parametrize("origin", ["host_notice", "model_final", None])
def test_only_the_salvage_receipt_of_a_subagent_is_placed(origin):
    event = _project(CHILD_TASK, origin=origin)
    assert "card_row" not in (event.get("progress_meta") or {})
    assert "system_type" not in event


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


def _stored_rows(tmp_path):
    lines = dialogue_test.log_text(tmp_path / "logs" / "chat.jsonl").splitlines()
    return [json.loads(line) for line in lines]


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


def test_placement_reaches_the_stored_row_history_the_live_frame_and_the_skill_event(tmp_path, monkeypatch):
    from pathlib import Path

    from ouroboros import i18n_memory
    from ouroboros.observability import preserved_salvage_path
    from supervisor.terminal_delivery import build_completed_result_event
    from tests.test_telegram_i18n import _seed

    host, frames, published = _wire(tmp_path, monkeypatch)
    event = _worker_final(tmp_path, CHILD_TASK)  # no provider cause or description
    reconstructed = build_completed_result_event(tmp_path, CHILD_TASK, "kid-1",
                                                  {"result": RAW, "terminal_origin": "host_salvage"})
    assert reconstructed["delivery_id"] == event["delivery_id"] == delivery_id_for("kid-1", RAW)
    for key in ("notice", "card_row", "card_row_id"):
        assert reconstructed["progress_meta"][key] == event["progress_meta"][key]
    assert Path(preserved_salvage_path(tmp_path, "kid-1")).read_bytes() == RAW.encode()

    delivery._handle_send_message(event, host)

    (stored,) = _stored_rows(tmp_path)
    assert stored["direction"] == "system" and stored["type"] == "terminal_incident"
    assert stored["card_row"] == "timeline" and stored["card_row_id"] == ROW_ID
    assert stored["delegation_role"] == "subagent" and stored["parent_task_id"] == "root-1"
    assert RAW not in stored["text"], "the receipt, never the raw salvage"
    (replayed,) = _replayed_rows(tmp_path)
    assert replayed["system_type"] == "terminal_incident" and replayed["task_id"] == "kid-1"
    assert replayed["card_row"] == "timeline" and replayed["card_row_id"] == ROW_ID
    (live,) = [frame for frame in frames if frame.get("type") == "chat"]
    assert live["role"] == "system" and live["system_type"] == "terminal_incident"
    assert live["card_row"] == "timeline" and live["card_row_id"] == ROW_ID
    assert live["delegation_role"] == "subagent" and live["task_id"] == "kid-1"
    (outbound,) = published
    assert outbound["card_row"] == "timeline" and outbound["delegation_role"] == "subagent"
    assert outbound["root_task_id"] == "root-1"
    for row in (stored, replayed, live, outbound):
        assert (row.get("text") or row.get("content")) == SALVAGE_ENGLISH
        assert {key: row["notice"][key] for key in SALVAGE_NOTICE} == SALVAGE_NOTICE
    translated = "Задача прервана. Промежуточный вывод сохранён."
    _seed(tmp_path, "ru", {i18n_memory.key_text(SALVAGE_ENGLISH): {"text": translated}})
    monkeypatch.setattr(i18n_memory, "current_language", lambda: "ru")
    (localized,) = _replayed_rows(tmp_path)
    assert localized["notice"]["line"] == translated and localized["text"] == SALVAGE_ENGLISH


@pytest.mark.parametrize(("task", "origin", "own"), [
    (CHILD_TASK, "model_final", True), (CHILD_TASK, "host_notice", False), (CHILD_TASK, "host_salvage", False),
    (CHILD_TASK, "", False), ({"id": "root-1", "chat_id": 1}, "model_final", False),
], ids=["child", "host-notice", "host-salvage", "no-origin", "root"])
def test_only_a_childs_own_final_says_so_live_stored_and_on_replay(tmp_path, monkeypatch, task, origin, own):
    """The origin makes the row the report an ending's notice may name (#1698); host words, a final whose author is not
    recorded and a root's answer stay as they were, and the custody fact split off an answer is the host's own row.
    An attempt the host ends later says so on that row, and the words keep their author."""
    host, frames, _published = _wire(tmp_path, monkeypatch)
    event = _worker_final(tmp_path, task, origin=origin, text="Found it.")
    delivery._handle_send_message({**event, "terminal_custody_notice": "Open delegated execution: run-x."}, host)

    live = [frame for frame in frames if frame.get("type") == "chat"]
    for rows in (live, _stored_rows(tmp_path), _replayed_rows(tmp_path)):
        assert [row.get("terminal_origin") for row in rows] == (["model_final", None] if own else [None, None])
        assert (rows[0].get("system_type") or rows[0].get("type")) != "custody_notice"
    assert [row.get("delivery_id") for row in _replayed_rows(tmp_path)] == [event["delivery_id"] if own else None, None]
    if own:
        report = _stored_rows(tmp_path)[0]
        unmarked = {key: value for key, value in report.items() if key != "terminal_origin"}
        assert terminal_status(report) is terminal_status(unmarked) is None, "memory reads the row as it did without the mark"
        seed_result(tmp_path, task["id"], {**LINEAGE, "chat_id": 1, "status": "failed", "terminal_origin": "host_notice"})
        ended = _replayed_rows(tmp_path)[0]
        assert (ended["task_terminal_status"], ended["terminal_origin"]) == ("failed", "model_final")


def test_root_salvage_row_stays_an_ordinary_system_row_end_to_end(tmp_path, monkeypatch):
    host, frames, _published = _wire(tmp_path, monkeypatch)

    delivery._handle_send_message(_worker_final(tmp_path, {"id": "root-1", "chat_id": 1}), host)

    (stored,) = _stored_rows(tmp_path)
    assert stored["type"] == "terminal_incident"
    assert "card_row" not in stored and "card_row_id" not in stored
    (live,) = [frame for frame in frames if frame.get("type") == "chat"]
    assert live["system_type"] == "terminal_incident" and "card_row" not in live


@pytest.mark.parametrize("task", [CHILD_TASK, {"id": "root-1", "chat_id": 1}], ids=["child", "root"])
@pytest.mark.parametrize("status, phase", [("failed", "cancelled"), ("cancelled", "cancelled"), ("completed", "done")])
def test_a_host_notice_ends_its_task_on_replay_as_the_stored_result_did(tmp_path, monkeypatch, task, status, phase):
    """The host's own final (``host_notice``) is the one untyped System row a task's terminal producer writes, and with no
    other row of that task on the page it is the row that ends it: as the stored result ended, never a bare Done (#4549)."""
    host, _frames, _published = _wire(tmp_path, monkeypatch)
    delivery._handle_send_message(_worker_final(tmp_path, task, origin="host_notice", text="It ended before the model answered."), host)
    seed_result(tmp_path, task["id"], {"task_id": task["id"], "status": status, "terminal_origin": "host_notice",
                                       **{key: value for key, value in task.items() if key != "id"}})
    (stored,) = _stored_rows(tmp_path)
    assert (stored["direction"], stored.get("type", "")) == ("system", "")
    (replayed,) = _replayed_rows(tmp_path)
    assert (replayed["role"], replayed["system_type"], replayed["text"]) == ("system", "", "It ended before the model answered.")
    assert (replayed["task_terminal_status"], replayed["outcome_phase"], replayed["outcome_final"]) == (status, phase, True)
    assert replayed.get("delegation_role") == task.get("delegation_role")


def test_a_childs_host_notice_without_a_stored_result_is_no_ending(tmp_path, monkeypatch):
    host, _frames, _published = _wire(tmp_path, monkeypatch)
    delivery._handle_send_message(_worker_final(tmp_path, CHILD_TASK, origin="host_notice", text="It ended early."), host)
    (replayed,) = _replayed_rows(tmp_path)
    assert (replayed["delegation_role"], replayed["task_phase"]) == ("subagent", "unfinished")
    assert "task_terminal_status" not in replayed and not replayed.get("outcome_final")


@pytest.mark.parametrize(("origin", "cause", "code", "words"), [
    ("host_salvage", "server_is_overloaded", "provider_overloaded", "reported overload"),
    ("host_notice", "server_error", "provider_server_error", "returned a server error"),
])
@pytest.mark.parametrize("direct", [True, False])
def test_server_incident_keeps_the_cause_and_exact_details_on_delivery_and_reload(
    tmp_path, monkeypatch, direct, origin, cause, code, words,
):
    from pathlib import Path

    from supervisor.terminal_delivery import build_completed_result_event

    host, frames, published = _wire(tmp_path, monkeypatch)
    task_id = "root-1"
    task = {"id": task_id, "chat_id": 1, "root_task_id": task_id, "_is_direct_chat": direct}
    phrase = f"The provider for test-model {words}. The last alternative was not sent because the request did not fit its context window."
    sizing = "The last alternative was not sent: request input estimated 284,792 tokens; assumed window 220,000 total."
    notice_text = f"⚠️ {phrase}\n{sizing}"
    text = RAW if origin == "host_salvage" else notice_text
    usage = {"terminal_provider_cause": cause, "terminal_provider_notice": notice_text}
    event = _worker_final(tmp_path, task, origin=origin, text=text, **usage)
    replay = build_completed_result_event(tmp_path, task, task_id,
                                          {"result": text, "terminal_origin": origin, **usage})
    assert replay["delivery_id"] == event["delivery_id"] == delivery_id_for(task_id, text)
    assert replay["text"] == event["text"] and replay["progress_meta"]["notice"] == event["progress_meta"]["notice"]
    if origin == "host_salvage":
        from ouroboros.observability import preserved_salvage_path

        assert Path(preserved_salvage_path(tmp_path, task_id)).read_bytes() == text.encode()
        assert "Intermediate output is saved" in event["text"] and text not in event["text"]
    else:
        assert event["terminal_record"] == text and "system_type" not in event

    delivery._handle_send_message(event, host)
    (stored,) = _stored_rows(tmp_path)
    (history,) = _replayed_rows(tmp_path)
    (live,) = [frame for frame in frames if frame.get("type") == "chat"]
    (outbound,) = published
    for surface in (stored, live, history, outbound):
        assert surface["notice"]["code"] == code and surface["notice"]["details"] == sizing
        display = surface.get("text") or surface["content"]
        assert phrase in display and sizing not in display
        assert "card_row" not in surface and "card_row_id" not in surface


def test_owed_outbox_replay_keeps_the_same_row_identity(tmp_path):
    """A crash between the settle and the send replays the owed row: the
    replayed event names the same card row, so the card never grows a twin."""
    from tests._cancel_intents_shared import DeliveryBus

    event = _worker_final(tmp_path, CHILD_TASK)
    assert register_pending_delivery(tmp_path, event)
    (owed,) = pending_deliveries(tmp_path)
    assert owed["progress_meta"]["card_row_id"] == ROW_ID
    assert owed["progress_meta"]["notice"] == SALVAGE_NOTICE

    events = DeliveryBus()
    registry = tmp_path / "state" / "terminal_deliveries.json"
    data = json.loads(registry.read_text(encoding="utf-8"))
    data["pending"][event["delivery_id"]]["registered_at"] = "2026-01-01T00:00:00+00:00"
    registry.write_text(json.dumps(data), encoding="utf-8")
    assert replay_pending_deliveries(tmp_path, event_queue=events) == [event["delivery_id"]]
    replayed = events.get_nowait()
    assert replayed["system_type"] == "terminal_incident"
    assert replayed["progress_meta"]["card_row"] == "timeline"
    assert replayed["progress_meta"]["card_row_id"] == ROW_ID
    assert replayed["progress_meta"]["notice"] == SALVAGE_NOTICE


def test_a_host_notice_beside_a_salvaged_child_answer_yields_no_second_row(tmp_path, monkeypatch):
    """A salvaged child answer that also carries a host notice: the notice stays a
    field of the RESULT (chat-voice C3) and never rides the send event, so the
    receipt is the only row and keeps its own placement."""
    host, _frames, _published = _wire(tmp_path, monkeypatch)
    notice = "Plan review stayed open; inspect the task details."
    event = _worker_final(tmp_path, CHILD_TASK, terminal_host_notice=notice)
    assert "terminal_host_notice" not in event

    delivery._handle_send_message(event, host)

    (receipt,) = _stored_rows(tmp_path)
    assert receipt["type"] == "terminal_incident" and receipt["card_row_id"] == ROW_ID
    assert notice not in receipt["text"]


def test_telegram_holds_a_child_row_only_while_its_root_is_unfinished(tmp_path):
    """The bot has no cards: a child's card row waits for its root, a root's does not.

    Both directions matter. The hold must fire for a child under a live root and
    stay quiet for the root's own placed row, which is an ordinary progress note
    there and follows the owner's progress toggle.
    """
    from tests.test_telegram_health_tasks import _api_with_data, _load_plugin

    held = _load_plugin()._child_row_held_for_root
    api, data = _api_with_data(tmp_path)
    child = {"delegation_role": "subagent", "root_task_id": "root-one", "card_row": "timeline"}
    assert held(api, child), "an unreadable root counts as unfinished"
    assert held(api, {**child, "card_row": "", "system_type": "terminal_incident"})
    seed_result(data, "root-one", {"status": "running"})
    assert held(api, child)
    seed_result(data, "root-one", {"status": "completed"})
    assert not held(api, child)
    assert not held(api, {"card_row": "timeline", "is_progress": True}), "a root's own row is never held"
    assert not held(api, {**child, "card_row": ""}), "an ordinary child message is not a card row"

"""The #198 routing picker: durable refusal row -> owner click -> the SAME
supervisor handlers the LLM routing tools use, confirmed by the SAME durable
receipts. Everything here runs against real files under tmp_path; only the
worker-event queue is faked (its handlers live in the supervisor process)."""

import json

import pytest

from ouroboros.gateway.routing_decision import (
    _derived_identity,
    handle_routing_decision,
    parse_routing_decision_id,
)
from ouroboros.project_dialogue import (
    append_chat_annotation,
    chat_annotation_receipt,
)
from tests import _dialogue as dialogue_test

OPTIONS = [
    {"action": "steer_task", "task_id": "t-live", "label": "Fix CI"},
    {"action": "new_task_in_project", "project_id": "p1", "label": "New task in Web"},
]


def _seed_refusal(root, cmid="cm-1", token="tok-1", options=OPTIONS, **extra):
    assert append_chat_annotation(
        root, cmid, action="route_decision", status="needs_manual_target",
        routing_token=token, options=options, **extra,
    )


def _seed_origin(root, cmid="cm-1", text="original owner words", chat_id=0, **fields):
    from ouroboros import dialogue_store as ds

    ds.append(root, "chat", {
        "direction": "in", "client_message_id": cmid,
        "text": text, "chat_id": chat_id,
        "ts": "2026-10-06T12:00:00+00:00", **fields,
    })


class _Queue:
    def __init__(self, on_put=None):
        self.events = []
        self._on_put = on_put

    def put_nowait(self, evt):
        self.events.append(evt)
        if self._on_put:
            self._on_put(evt)


def _wire_queue(monkeypatch, queue):
    import supervisor.workers as workers

    monkeypatch.setattr(workers, "get_event_q", lambda: queue)


def test_decision_id_parse_keeps_colons_inside_the_message_id():
    assert parse_routing_decision_id("routing:cm:with:colons:tok") == ("cm:with:colons", "tok")
    assert parse_routing_decision_id("routing:cm-1:tok-1") == ("cm-1", "tok-1")
    for bad in ("", "routing:", "routing:cm", "quiz:cm:tok", "routing::tok"):
        assert parse_routing_decision_id(bad) == ("", "")


def test_derived_identity_is_deterministic_and_task_shaped():
    token_a, task_a = _derived_identity("cm-1", "tok-1", 0)
    token_b, task_b = _derived_identity("cm-1", "tok-1", 0)
    assert (token_a, task_a) == (token_b, task_b)
    assert len(task_a) == 16 and int(task_a, 16) >= 0
    assert _derived_identity("cm-1", "tok-1", 1) != (token_a, task_a)


def test_malformed_and_unknown_rows_refuse_honestly(tmp_path):
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing::", option_index=0)
    assert (status, body["error"]) == (400, "malformed_decision_id")
    # No refusal row at all -> the card settles as superseded, never retries.
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["state"]) == (409, "superseded")


def test_option_bounds_and_undispatchable_rows(tmp_path):
    _seed_refusal(tmp_path, options=OPTIONS + [{"action": "answer_inline"}])
    for bad_index in (-1, 3, "0"):
        status, body = handle_routing_decision(
            tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1",
            option_index=bad_index)
        assert (status, body["error"]) == (400, "option_out_of_range")
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=2)
    assert (status, body["error"]) == (400, "option_not_dispatchable")


def test_missing_origin_text_settles_instead_of_forging_a_message(tmp_path, monkeypatch):
    _seed_refusal(tmp_path)
    _wire_queue(monkeypatch, _Queue())
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["error"]) == (409, "origin_text_unavailable")


@pytest.mark.parametrize("stored_chat,room", [(1, 1), (None, 1), (0, 0)])
def test_steer_click_dispatches_the_verbatim_message_and_settles(tmp_path, monkeypatch, stored_chat, room):
    _seed_refusal(tmp_path, attachment_manifest=[{"path": "/up/a.png", "label": "a.png"}])
    _seed_origin(tmp_path, text="please fix the CI flake", chat_id=stored_chat)
    dispatch_token, _ = _derived_identity("cm-1", "tok-1", 0)

    def _supervisor_delivers(evt):
        # The real steer handler appends the delivered receipt under the
        # DISPATCH token; the wait below reads exactly that seam.
        append_chat_annotation(
            tmp_path, "cm-1", action="steer_task", target="t-live",
            status="delivered", routing_token=evt["routing_token"],
        )

    queue = _Queue(on_put=_supervisor_delivers)
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1",
        option_index=0, comment="prefer a revert")
    assert status == 200 and body["dispatched"] == "delivered"
    assert body["answered_index"] == 0
    (evt,) = queue.events
    assert evt["type"] == "steer_task" and evt["target_task_id"] == "t-live"
    assert evt["routing_token"] == dispatch_token
    assert evt["chat_id"] == evt["source_ref"]["chat_id"] == room
    # His words travel verbatim as a verified quote of his retained row; the note is his comment.
    [quote] = evt["quotes"]
    assert quote["text"] == quote["owner_row"]["text"] == "please fix the CI flake"
    assert quote["source"]["chat_id"] == room
    assert quote["owner_row"]["chat_id"] == stored_chat
    assert quote["source"]["client_message_id"] == "cm-1"
    assert evt["message"] == "[Owner picker comment] prefer a revert"
    assert evt["attachment_uploads"] == [{"path": "/up/a.png", "label": "a.png"}]
    # Origin provenance rides BY VALUE, same rail as the LLM promote path.
    assert evt["source_ref"]["client_message_id"] == "cm-1"
    assert evt["source_text"] == "please fix the CI flake"
    # The closing row under the ORIGINAL token is the replay's confirmation.
    closing = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert closing["source_row_address"] == quote["source"]["address"]
    assert closing["status"] == "delivered" and closing["detail"] == "request:r1"
    # Same request replays as its own confirmation; a different click loses.
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=1)
    assert status == 200 and body["duplicate"] is True
    status, body = handle_routing_decision(
        tmp_path, request_id="r2", decision_id="routing:cm-1:tok-1", option_index=1)
    assert (status, body["error"]) == (409, "decision_closed")
    assert len(queue.events) == 1  # neither replay nor loser re-dispatched


@pytest.mark.parametrize("recarry", [False, True])
def test_refused_steer_click_anchors_its_ack_to_the_saved_selected_reply(tmp_path, monkeypatch, recarry):
    from types import SimpleNamespace

    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, resolve_row, row_address
    from ouroboros.chat_references import ingress_reply, reference_from_row
    from supervisor.steering import _handle_steer_task

    chat_id = 7
    source = {"direction": "out", "chat_id": chat_id, "text": "Follow the moon.",
              "ts": "2026-10-06T12:00:00+00:00"}
    dialogue_store.append(tmp_path, "chat", source)
    selection = ingress_reply(tmp_path, {"reply_to": format_address(row_address(source)),
                                         "reply_excerpt": {"text": "moon", "start_utf16": 11}})
    saved = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "chat_id": chat_id, "client_message_id": "cm-1", "type": "photo",
        "text": "Map caption", "caption": "Map caption", "reply_to": selection,
        "ts": "2026-10-06T12:01:00+00:00",
    }).row
    _seed_refusal(tmp_path)
    acks = []
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, PENDING=[],
                          bridge=SimpleNamespace(send_routing_ack=lambda chat, **ack: acks.append((chat, ack))))
    def _steer(evt):
        if recarry:
            evt = dict(evt)
            # An ordinary handoff adds local presentation to the SAME original row.
            evt["quotes"] = [{**evt["quotes"][0], "owner_row": {
                **evt["quotes"][0]["owner_row"],
                "carried": {"from": "other-task", "went_to": "next-task", "at": "2026-10-06T12:02:00+00:00"},
            }}]
        return _handle_steer_task(evt, ctx)

    _wire_queue(monkeypatch, _Queue(on_put=_steer))

    status, body = handle_routing_decision(tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["reason"]) == (409, "target_unknown")
    dispatch_token, _ = _derived_identity("cm-1", "tok-1", 0)
    assert chat_annotation_receipt(tmp_path, "cm-1", dispatch_token)["reason"] == "target_unknown"
    [(ack_room, ack)] = acks
    assert ack_room == chat_id and ack["routing_notice_carrier"] == "routing_ack"
    ref = ack["reply_to"]
    row, found = resolve_row(tmp_path, ref)
    assert found["status"] == "ok" and row == saved
    assert ref == reference_from_row(saved) and ref["snippet"] == "Map caption"


def _manual_picker(tmp_path, monkeypatch, *, origin=None, **effort):
    """The real tool/annotation/WS producer, consumed later via the HTTP door."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import task_decision
    from ouroboros.gateway.history import _user_annotation
    from ouroboros.project_dialogue import latest_chat_annotations
    from ouroboros.projects_registry import create_project
    from supervisor import events, message_bus
    from tests.test_root_effort_ingress import (
        _install_queue, _pool_ready, _supervisor_ctx, _tool_ctx,
    )

    if "reasoning_effort" in effort:  # a root Ouroboros creates itself takes an explicit effort in Cyber Pro only
        monkeypatch.setattr("ouroboros.config._BOOT_RUNTIME_MODE", "cyber_pro")
    q, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_ready(monkeypatch, workers)
    workspace = tmp_path.with_name(tmp_path.name + "-project")
    workspace.mkdir()
    create_project(tmp_path, "p1", name="Web", working_dir=str(workspace))
    sup = _supervisor_ctx(tmp_path, workers)
    sup.persist_queue_snapshot = q.persist_queue_snapshot
    frames = []
    sup.bridge = message_bus.LocalChatBridge.__new__(message_bus.LocalChatBridge)
    sup.bridge._broadcast_fn = frames.append
    sup.bridge._chat_transports = {}
    monkeypatch.setattr(message_bus, "publish_event", lambda *a, **k: None)
    # Best-effort rows stay quiet; a durable write (require_write) returns its stored row or raises.
    real_log_chat = message_bus.log_chat
    monkeypatch.setattr(message_bus, "log_chat",
                        lambda *a, **k: real_log_chat(*a, **k) if k.get("require_write") else None)
    handlers = {
        "promote_chat_to_task": events._handle_promote_chat_to_task,
        "steer_task": events._handle_steer_task,
    }
    queue = _Queue(on_put=lambda evt: handlers[evt["type"]](evt, sup))
    _wire_queue(monkeypatch, queue)
    ctx = _tool_ctx(tmp_path, sup, client_message_id="cm-1",
                    routing_contract={"manual_options": OPTIONS})
    ctx.is_direct_chat, ctx.event_queue = True, queue
    _seed_origin(tmp_path, chat_id=7, **(origin or {}))
    # Historical card fixture: the producer tool is retired; its persisted cards still resolve.
    manual = {"type": "routing_manual_target", "client_message_id": "cm-1", "routing_token": "legacy-token",
              "chat_id": 7, "options": OPTIONS, "reason": "target_unspecified"}
    if effort.get("reasoning_effort"):
        manual["reasoning_effort"] = effort["reasoning_effort"].strip().lower()
    from supervisor.events_project_routing import _emit_routing_receipt

    queue.events.append(manual)
    _emit_routing_receipt(sup, manual, action="route_decision", status="needs_manual_target",
                          reason="target_unspecified", options=OPTIONS,
                          reasoning_effort=str(manual.get("reasoning_effort") or ""))
    card = _user_annotation("user", "cm-1", latest_chat_annotations(tmp_path))
    assert card["routing_token"] == manual["routing_token"]
    [frame] = frames
    assert frame["type"] == "message_annotation"
    assert frame.get("reasoning_effort") == card.get("reasoning_effort") == manual.get("reasoning_effort")
    monkeypatch.setattr(task_decision, "request_drive_root", lambda request: tmp_path)
    app = Starlette(routes=[Route("/api/decisions", task_decision.api_decision_answer, methods=["POST"])])
    click = {"request_id": "r1", "decision_id": f"routing:cm-1:{card['routing_token']}"}
    return TestClient(app), click, card, queue, workers, frames


def test_picker_starts_with_the_selected_table_file_and_no_caption(tmp_path, monkeypatch):
    from pathlib import Path
    from ouroboros.chat_uploads import store_upload
    from ouroboros.project_dialogue import resolve_owner_message_source

    path, file = store_upload(b"plot,legend\n", "legend.csv", data_dir=tmp_path)
    client, click, _, _, workers, _ = _manual_picker(tmp_path, monkeypatch, origin={
        "text": "(file attached)", "source": "web", "text_placeholder": True, "attachments": [file]})
    response = client.post("/api/decisions", json={**click, "option_index": 1})
    assert response.status_code == 200, response.text
    [task] = workers.PENDING
    assert task["origin_message_text"] == ""
    assert task["metadata"]["origin_message_snapshot"]["attachments"] == [file]
    assert resolve_owner_message_source(tmp_path, task["origin_message_ref"])["attachments"] == [file]
    assert Path(task["attachment_manifest"][0]["abs_path"]).read_bytes() == path.read_bytes()


@pytest.mark.parametrize("requested,expected", [("XHigh ", "xhigh"), (None, None)])
def test_promote_click_confirms_from_the_admission_record(tmp_path, monkeypatch, requested, expected):
    from ouroboros.gateway.history import _user_annotation
    from ouroboros.task_results import load_task_result

    client, click, card, queue, workers, _frames = _manual_picker(
        tmp_path, monkeypatch, **({"reasoning_effort": requested} if requested is not None else {}))
    assert card.get("reasoning_effort") == expected
    click["option_index"] = 1
    dispatch_token, task_id = _derived_identity("cm-1", card["routing_token"], 1)
    # A delayed supervisor leaves only the durable pending claim. Reload and
    # replay it through the same API, then let the real handler consume it.
    from ouroboros import routing_wait

    dispatch = queue._on_put
    with monkeypatch.context() as delayed:
        delayed.setattr(queue, "_on_put", None)
        delayed.setattr(routing_wait, "wait_for_promotion_admission",
                        lambda *a, **k: {"status": "unconfirmed"})
        pending = client.post("/api/decisions", json=click)
    assert pending.status_code == 503 and pending.json()["error"] == "dispatch_unconfirmed"
    assert queue._on_put is dispatch and workers.PENDING == []
    pending_row = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert pending_row["status"] == "dispatch_pending"
    assert _user_annotation("user", "cm-1", {"cm-1": pending_row}).get("reasoning_effort") == expected
    response = client.post("/api/decisions", json=click)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["dispatched"] == "scheduled" and body["task_id"] == task_id
    assert body.get("reasoning_effort") == expected
    [task] = workers.PENDING
    assert task["id"] == task_id and task["project_id"] == "p1"
    row = load_task_result(tmp_path, task_id)
    assert row["status"] == "scheduled"
    assert row["promotion_admission"]["routing_token"] == dispatch_token
    assert row["promotion_admission"]["queue_snapshot_persisted"] is True
    assert row.get("reasoning_effort") == task.get("reasoning_effort") == expected
    for value in (card, pending_row, body, row, task):
        assert ("reasoning_effort" in value) is (expected is not None)
    from supervisor import queue as supervisor_queue

    snapshot = json.loads(supervisor_queue.QUEUE_SNAPSHOT_PATH.read_text())
    assert snapshot["pending"][0]["id"] == task_id
    assert snapshot["pending"][0]["task"].get("reasoning_effort") == expected
    closing = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    hydrated = _user_annotation("user", "cm-1", {"cm-1": closing})
    assert hydrated.get("reasoning_effort") == expected
    assert queue.events[-1]["host_initiated"] is True
    replay = client.post("/api/decisions", json=click)
    assert replay.status_code == 200 and replay.json()["duplicate"] is True
    assert queue.events[1]["routing_token"] == queue.events[2]["routing_token"]
    assert queue.events[1]["task_id"] == queue.events[2]["task_id"]
    assert len(queue.events) == 3 and len(workers.PENDING) == 1
    assert load_task_result(tmp_path, task_id) == row


def test_existing_task_picker_click_does_not_apply_or_report_new_root_effort(tmp_path, monkeypatch):
    from ouroboros.gateway.history import _user_annotation
    from ouroboros.owner_mailbox import _mailbox_path
    from ouroboros.task_results import load_task_result, write_task_result

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch, reasoning_effort="max")
    workers.PENDING.append({"id": "t-live", "type": "task", "chat_id": 7,
                            "root_task_id": "t-live", "reasoning_effort": "low"})
    write_task_result(tmp_path, "t-live", "scheduled", reasoning_effort="low", root_task_id="t-live")
    before = load_task_result(tmp_path, "t-live")
    click["option_index"] = 0
    response = client.post("/api/decisions", json=click)
    assert response.status_code == 200, response.text
    assert response.json()["dispatched"] == "delivered"
    assert "reasoning_effort" not in response.json()
    assert queue.events[-1]["type"] == "steer_task" and "reasoning_effort" not in queue.events[-1]
    assert len(workers.PENDING) == 1 and workers.PENDING[0]["reasoning_effort"] == "low"
    assert load_task_result(tmp_path, "t-live") == before
    mailbox = _mailbox_path(tmp_path, "t-live")
    [mail] = [json.loads(line) for line in mailbox.read_text().splitlines()]
    # His own click delivers his retained words as a verified quote (owner force), not as context.
    assert mail["kind"] == "relay_entry" and mail["text"] == ""
    assert [row["text"] for row in mail["owner_rows"]] == ["original owner words"]
    assert [quote["text"] for quote in mail["relay"]["quotes"]] == ["original owner words"]
    closing = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert "reasoning_effort" not in closing
    assert frames[-1]["status"] == "delivered" and "reasoning_effort" not in frames[-1]

    hydrated = _user_annotation("user", "cm-1", {"cm-1": closing})
    assert "reasoning_effort" not in hydrated
    replay = client.post("/api/decisions", json=click)
    assert replay.status_code == 200 and replay.json()["duplicate"] is True
    assert "reasoning_effort" not in replay.json()
    assert len(queue.events) == 2 and len(mailbox.read_text().splitlines()) == 1
    # One visible relay row in the work's room, even after the replay (K4).
    [relay_row] = [row for row in dialogue_test.chat_rows(tmp_path) if row.get("type") == "relay_entry"]
    assert relay_row["task_id"] == "t-live" and relay_row["relay"]["quotes"][0]["text"] == "original owner words"


def test_dead_queue_returns_a_retriable_503(tmp_path, monkeypatch):
    import supervisor.workers as workers

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)

    def _broken():
        raise RuntimeError("supervisor down")

    monkeypatch.setattr(workers, "get_event_q", _broken)
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["error"]) == (503, "dispatch_unavailable")
    # The refusal row is untouched: the card stays open for a real retry.
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "needs_manual_target"


def test_ingress_routes_the_routing_family(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway import task_decision as td

    monkeypatch.setattr(td, "request_drive_root", lambda request: tmp_path)
    app = Starlette(routes=[Route("/api/decisions", endpoint=td.api_decision_answer,
                                  methods=["POST"])])
    res = TestClient(app).post("/api/decisions", json={
        "request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0,
    })
    # No refusal row exists in this drive: the routing handler answered (409
    # superseded), which proves the family is served end-to-end, not 501.
    assert res.status_code == 409
    assert res.json()["state"] == "superseded"




def test_click_identity_reaches_both_presentation_paths(monkeypatch):
    """C1 wiring pin: the refusal's routing_token must survive BOTH surfaces
    the picker card is built from — the live WS ack and the history replay
    projection. Without it the card cannot compose its decision_id."""
    from ouroboros.gateway.history import _user_annotation
    from supervisor.message_bus import LocalChatBridge

    projected = _user_annotation("user", "cm-1", {"cm-1": {
        "status": "needs_manual_target", "routing_token": "tok-1",
        "options": [{"action": "steer_task", "task_id": "t1"}], "action": "route_decision",
    }})
    assert projected["routing_token"] == "tok-1"

    published = []
    import supervisor.message_bus as mb

    monkeypatch.setattr(mb, "publish_event", lambda topic, evt: published.append(evt))
    bus = LocalChatBridge.__new__(LocalChatBridge)
    ws_frames = []
    bus._broadcast_fn = ws_frames.append
    bus._chat_transports = {}
    bus.send_routing_ack(
        0, client_message_id="cm-1", action="route_decision",
        status="needs_manual_target", options=[{"action": "steer_task", "task_id": "t1"}],
        routing_token="tok-1", reasoning_effort="max",
    )
    (frame,) = ws_frames
    assert frame["routing_token"] == "tok-1"
    assert frame["reasoning_effort"] == "max"
    assert frame["type"] == "message_annotation"
    (bus_evt,) = published
    assert bus_evt["routing_token"] == "tok-1"
    assert bus_evt["reasoning_effort"] == "max"


def test_rejected_dispatch_reopens_the_original_card(tmp_path, monkeypatch):
    """C2: the handler's rejection receipt lands under the DISPATCH token; the
    gateway re-asserts the refusal under the ORIGINAL token so 'pick another'
    is a real invitation — the next click still validates and dispatches."""
    _seed_refusal(tmp_path, attachment_manifest=[{"path": "/up/a.png", "label": "a"}])
    _seed_origin(tmp_path)

    def _supervisor_rejects(evt):
        append_chat_annotation(
            tmp_path, "cm-1", action="steer_task", target="t-live",
            status="needs_manual_target", routing_token=evt["routing_token"],
            reason="target_closed",
        )

    queue = _Queue(on_put=_supervisor_rejects)
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["state"]) == (409, "open")
    # R5/R16: the toast shows the host's sentence for the refused act, not the code.
    assert body["reason"] == "target_closed"
    assert body["cause"] == "Not delivered: that task has already finished"
    reopened = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert reopened["status"] == "needs_manual_target"
    assert [row["action"] for row in reopened["options"]] == [
        "steer_task", "new_task_in_project"]
    assert reopened["attachment_manifest"] == [{"path": "/up/a.png", "label": "a"}]


def test_competing_click_refused_while_dispatch_pending(tmp_path, monkeypatch):
    """M3: first-wins BEFORE the side effect — while r1's dispatch is
    unconfirmed, a different request cannot dispatch a second event; r1's
    replay re-enters and settles."""
    import ouroboros.routing_wait as rw

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)
    queue = _Queue()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(rw, "wait_for_routing_annotation",
                        lambda *a, **k: {"status": "unconfirmed"})
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["error"]) == (503, "dispatch_unconfirmed")
    assert len(queue.events) == 1
    # A competing click is refused without dispatching anything.
    status, body = handle_routing_decision(
        tmp_path, request_id="r2", decision_id="routing:cm-1:tok-1", option_index=1)
    assert (status, body["error"], body["state"]) == (409, "dispatch_in_flight", "pending")
    assert len(queue.events) == 1
    # The winner's replay re-dispatches the SAME identity and settles.
    monkeypatch.setattr(rw, "wait_for_routing_annotation",
                        lambda *a, **k: {"status": "delivered"})
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert status == 200 and body["dispatched"] == "delivered"
    assert len(queue.events) == 2
    assert queue.events[0]["routing_token"] == queue.events[1]["routing_token"]


def test_actionable_refusal_persists_the_numbered_list_for_the_router(monkeypatch, tmp_path):
    """Owner decision 4=A: a plain '2' reply must ground against EXACTLY the
    list the owner was shown — the bus persists it as a durable outbound chat
    row the router's Recent chat renders (web history skips the typed row)."""
    import supervisor.message_bus as mb
    from supervisor.message_bus import LocalChatBridge

    logged = []
    monkeypatch.setattr(mb, "publish_event", lambda topic, evt: None)
    monkeypatch.setattr(mb, "log_chat", lambda *a, **k: logged.append((a, k)))
    bus = LocalChatBridge.__new__(LocalChatBridge)
    bus._broadcast_fn = None
    bus._chat_transports = {}
    bus.send_routing_ack(
        0, client_message_id="cm-1", action="route_decision",
        status="needs_manual_target", routing_token="tok-1",
        options=[{"action": "steer_task", "task_id": "t1", "label": "Fix CI"},
                 {"action": "new_task_in_project", "project_id": "p1",
                  "project_name": "Web"}],
    )
    ((args, kwargs),) = logged
    assert args[0] == "out"
    assert "1. Fix CI" in args[3] and "2. New task in Web" in args[3]
    assert kwargs["record_type"] == "routing_options"
    # A settled ack persists nothing.
    bus.send_routing_ack(0, client_message_id="cm-1", action="steer_task",
                         status="delivered", routing_token="tok-2")
    assert len(logged) == 1


def test_same_request_id_cannot_switch_options_and_stale_tokens_cannot_claim(
    tmp_path, monkeypatch,
):
    """Scope findings: the claim binds (request_id AND option); the CAS binds
    the token, so neither a same-id different-option replay nor a click on a
    superseded card can dispatch a second identity."""
    import ouroboros.routing_wait as rw

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)
    queue = _Queue()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(rw, "wait_for_routing_annotation",
                        lambda *a, **k: {"status": "unconfirmed"})
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["error"]) == (503, "dispatch_unconfirmed")
    # Same id, DIFFERENT option: refused, nothing new dispatched.
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=1)
    assert (status, body["error"]) == (409, "request_option_mismatch")
    assert len(queue.events) == 1
    # A NEWER routing attempt re-mints the card under tok-2: the stale tok-1
    # card can no longer claim (its receipt is gone -> superseded), and the
    # fresh card claims fine.
    _seed_refusal(tmp_path, token="tok-2")
    status, body = handle_routing_decision(
        tmp_path, request_id="r9", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["state"]) == (409, "superseded")
    monkeypatch.setattr(rw, "wait_for_routing_annotation",
                        lambda *a, **k: {"status": "delivered"})
    status, body = handle_routing_decision(
        tmp_path, request_id="r2", decision_id="routing:cm-1:tok-2", option_index=0)
    assert status == 200 and len(queue.events) == 2


def test_grounding_row_never_consumes_the_history_quota():
    """Scope finding: the hidden routing_options row is skipped by the render
    loop, so it must not count toward the human-row quota either."""
    from ouroboros.gateway.history_paging import chat_quota_predicate

    counts = chat_quota_predicate(lambda chat_id, entry: True, lambda chat_id, default: chat_id or default)
    assert counts({"direction": "out", "chat_id": 1, "text": "hi"})
    assert not counts({"direction": "out", "chat_id": 1,
                       "type": "routing_options", "text": "1. A"})


def test_compare_and_append_refuses_under_the_lock(tmp_path):
    """Delta-review follow-up: the CAS branches inside append_chat_annotation
    — losing the status race and hitting a foreign token — refuse WITHOUT
    writing, and an unconditional append still works."""
    _seed_refusal(tmp_path, token="tok-1")
    # Status mismatch: latest is needs_manual_target, caller requires closed.
    assert not append_chat_annotation(
        tmp_path, "cm-1", action="route_decision", status="dispatch_pending",
        routing_token="tok-1", require_latest_status={"delivered"},
    )
    # Token mismatch: a newer attempt owns the card.
    assert not append_chat_annotation(
        tmp_path, "cm-1", action="route_decision", status="dispatch_pending",
        routing_token="tok-0", require_latest_status={"needs_manual_target"},
        require_latest_token={"tok-0"},
    )
    untouched = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert untouched["status"] == "needs_manual_target"
    # Matching guards write; unconditional append never checks.
    assert append_chat_annotation(
        tmp_path, "cm-1", action="route_decision", status="dispatch_pending",
        routing_token="tok-1", require_latest_status={"needs_manual_target"},
        require_latest_token={"tok-1"},
    )
    assert append_chat_annotation(
        tmp_path, "cm-1", action="route_decision", status="needs_manual_target",
        routing_token="tok-1",
    )


# --- the deciding turn is SHOWN an existing receipt (disclosure, never a gate) ---

def _decision_ctx(tmp_path):
    import types

    return types.SimpleNamespace(
        DRIVE_ROOT=tmp_path,
        PENDING=[],
        RUNNING={},
        load_state=lambda: {"owner_id": 1, "owner_chat_id": 1},
        update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}),
    )


def test_a_turn_nobody_typed_is_given_the_same_main_lane_facts(tmp_path):
    """P3c: a consciousness wake-up has no owner message, so nothing used to build its
    Main manifest and every predecessor it named was refused as not addressable. The
    same facts now come through ONE seam over the owner path, never a second copy that
    could drift; only what an owner MESSAGE carries is absent."""
    from ouroboros.projects_registry import create_project
    from ouroboros.server_routing_context import _decision_turn_metadata, main_lane_routing_metadata

    create_project(tmp_path, "racer", name="Racer")
    ctx = _decision_ctx(tmp_path)

    owner = _decision_turn_metadata(ctx, 1, "cm-owner", {})
    wake = main_lane_routing_metadata(ctx, 1)

    assert wake["main_routing_manifest"] == owner["main_routing_manifest"]
    assert [row["project_id"] for row in wake["main_routing_manifest"]["projects"]] == ["racer"]
    assert wake["routing_contract"]["source_lane"] == "main"
    assert "client_message_id" not in wake


def test_decision_turn_is_shown_the_existing_receipt_for_the_same_message(tmp_path):
    """I7 (owner decision B5=A): one owner message became task c405c824 and was then
    steered into three more live roots, each paying a review wave, because the
    deciding turn was never told a receipt already existed. It is a FACT on the
    contract the turn already receives; the choice stays with the model."""
    from ouroboros.server_routing_context import _decision_turn_metadata

    _seed_origin(tmp_path, cmid="cm-dup", chat_id=1)
    append_chat_annotation(
        tmp_path, "cm-dup", source_chat_id=1, action="promote_chat_to_task", target="c405c824",
        target_label="MLConf deck", status="scheduled", routing_token="tok-dup",
    )

    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-dup", {})
    receipt = metadata["routing_contract"]["message_routing_receipt"]

    assert receipt["action"] == "promote_chat_to_task"
    assert receipt["target"] == "c405c824"
    assert receipt["target_label"] == "MLConf deck"
    assert receipt["ts"]
    # Disclosure only: the model keeps every action it had.
    assert "start_task" in metadata["routing_contract"]["valid_actions"]
    # The admission is the positive authority, read as the promote's own waiter reads it: the
    # annotation alone, or another attempt's admission, is not a scheduled task.
    assert receipt["status"] == "unconfirmed"
    _admit(tmp_path, "c405c824", "tok-other")
    assert _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-dup", {})[
        "routing_contract"]["message_routing_receipt"]["status"] == "unconfirmed"
    _admit(tmp_path, "c405c824", "tok-dup")
    assert _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-dup", {})[
        "routing_contract"]["message_routing_receipt"]["status"] == "scheduled"


def _admit(root, task_id, token, status="scheduled"):
    from ouroboros.task_results import write_task_result

    write_task_result(root, task_id, "scheduled", promotion_admission={"status": status, "routing_token": token})


def test_decision_turn_without_a_receipt_carries_no_such_key(tmp_path):
    from ouroboros.server_routing_context import _decision_turn_metadata

    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-fresh", {})

    assert "message_routing_receipt" not in metadata["routing_contract"]


def test_unreadable_annotations_do_not_break_the_decision_turn(tmp_path):
    from ouroboros.server_routing_context import _decision_turn_metadata

    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs" / "chat_annotations.jsonl").write_text("{ torn", encoding="utf-8")

    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-dup", {})

    assert "message_routing_receipt" not in metadata["routing_contract"]
    assert metadata["routing_contract"]["llm_first"] is True


def test_decision_turn_reads_every_recorded_act_on_the_same_message_as_facts(tmp_path):
    """The latest receipt alone hid an earlier act on the same owner message (a promote,
    then a steer relaying it): each act keeps its own receipt, listed oldest first, and
    the contract says these are facts, not a ban."""
    from ouroboros.server_routing_context import _decision_turn_metadata

    _seed_origin(tmp_path, cmid="cm-fan", chat_id=1)
    _seed_origin(tmp_path, cmid="cm-other", chat_id=1)
    append_chat_annotation(tmp_path, "cm-fan", source_chat_id=1, action="promote_chat_to_task", target="root-a",
                           target_label="Deck", status="dispatched", routing_token="tok-1")
    append_chat_annotation(tmp_path, "cm-fan", source_chat_id=1, action="steer_task", target="root-b",
                           target_label="Build", status="delivered", routing_token="tok-2")
    append_chat_annotation(tmp_path, "cm-other", source_chat_id=1, action="steer_task", target="root-c",
                           target_label="Else", status="delivered", routing_token="tok-3")

    contract = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-fan", {})["routing_contract"]

    assert contract["message_routing_receipt"]["target"] == "root-b"  # the latest act, as before
    assert [(act["action"], act["target"], act["status"]) for act in contract["message_routing_acts"]] == [
        ("promote_chat_to_task", "root-a", "unconfirmed"), ("steer_task", "root-b", "delivered")]
    assert "Each receipt identifies the work" in contract["message_routing_acts_note"]
    # The verbs are start_task/tell_task; the recorded acts keep their frozen receipt names.
    assert set(contract["valid_actions"]) >= {"start_task", "tell_task"}
    single = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-other", {})["routing_contract"]
    assert "message_routing_acts" not in single and single["message_routing_receipt"]["target"] == "root-c"


# --- how each listed result's work ended: the facts the consciousness wake already reads ---

STOP_REASON = "Ending at a full window while my review runs; next: read its verdict and fix what it finds."
_STOPPED_AXES = {"execution": {"status": "ok", "reason_code": "final_message", "task_completion": {
    "action": "stop", "rationale": STOP_REASON, "answer_sha256": "a" * 64, "source": "finish_task"}},
    "objective": {"status": "fail", "source": "task_completion", "reason": "author_stop"}}


def _ended(root, task_id, ts, status="completed", *, stop=False, project_id="room", **fields):
    """One root result of project ``room`` (``""``: Main's) through the real lifecycle writer, its terminal time
    observed; ``stop`` is the author's own typed ``finish_task(action="stop")``."""
    from ouroboros.task_results import write_task_result

    write_task_result(root, task_id, status, _terminal_observed=True, project_id=project_id, root_task_id=task_id,
                      delegation_role="root", objective=f"work {task_id}", ts=ts,
                      **({"outcome_axes": _STOPPED_AXES} if stop else {}),
                      **{"reason_code": "final_message", **fields})


def test_every_listed_result_says_how_its_work_ended_and_whether_its_continue_is_open(tmp_path):
    """The incident: a root stopped with its review running; the owner asked why in the room, and the turn that
    answered read only `status: completed`. Every reference now carries the card's word, the recorded cause, the
    end time, the Continue offer and the stop's own reason labelled as that author's account (never an owner
    instruction), computed on the loaded row; an answer-only turn newer than the stop moves the room's pointer,
    never the stopped root's open offer; continue_task is a valid action."""
    from ouroboros.projects_registry import create_project
    from ouroboros.server_routing_context import STOP_REASON_LABEL, _decision_turn_metadata, _main_routing_manifest
    from ouroboros.task_results import load_task_result

    project = create_project(tmp_path, "room", name="Room")
    _ended(tmp_path, "r-bound", "2026-11-10T09:00:00Z", stop=True,
           continued_by={"successor_task_id": "r-next", "state": "bound", "action_nonce": "nonce-0001"})
    _ended(tmp_path, "r-owner", "2026-11-10T10:00:00Z", "cancelled", stop=True, reason_code="",
           cancel_origin={"source": "http_single", "reason": "owner stopped it"})
    _ended(tmp_path, "r-paused", "2026-11-10T08:00:00Z", "cancelled", reason_code="owner_paused",
           cancel_origin={"source": "agent_tool", "reason": "superseded by a newer plan"})
    # An inline Presence turn that Stop now ended writes its own cancelled row under the rail's reason.
    _ended(tmp_path, "r-inline", "2026-11-10T07:00:00Z", "cancelled", reason_code="owner_requested_finalization",
           cancel_origin={"source": "http_single", "stop_policy": "immediate", "reason": "owner pressed Stop now"})
    _ended(tmp_path, "r-finish", "2026-11-10T11:00:00Z")
    _ended(tmp_path, "r-stop", "2026-11-10T11:23:57Z", stop=True, reason_code="plan_review_advisory")
    _ended(tmp_path, "r-answer", "2026-11-10T11:42:29Z")  # the owner asked why; this turn answered and ended

    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), int(project["chat_id"]), "cm-why", {"project_id": "room"})
    listed = {row["task_id"]: row for row in metadata["project_routing_manifest"]["final_results"]}
    assert list(listed) == ["r-answer", "r-stop", "r-finish", "r-owner", "r-bound", "r-paused", "r-inline"]
    stopped = listed["r-stop"]
    assert (stopped["status"], stopped["outcome"], stopped["cause"]) == ("completed", "Stopped", "plan_review_advisory")
    assert stopped["ended_at"] == load_task_result(tmp_path, "r-stop")["terminal_time"]["occurred_at"]
    assert stopped["continuation_offer"] == {"eligible": True, "cause": "author_stop", "refusal": ""}
    assert stopped["stop_reason"] == {"verbatim": STOP_REASON, "label": STOP_REASON_LABEL}
    assert "not an owner instruction" in STOP_REASON_LABEL
    finished = listed["r-finish"]
    assert finished["outcome"] == "Done" and "stop_reason" not in finished
    assert finished["continuation_offer"] == {"eligible": False, "cause": "finished", "refusal": "author_finished"}
    assert listed["r-owner"]["outcome"] == "Stopped" and listed["r-owner"]["continuation_offer"]["refusal"] == "stopped_by_owner"
    assert "stop_reason" not in listed["r-owner"], "an owner's Stop is never the author's account"
    # A cancel ended these two (audit 08-11.11 item 6): the cause is the cancel and who asked for it; the
    # reason code a row kept from the stop before the cancel is the earlier stop, never the cause.
    assert (listed["r-owner"]["cause"], listed["r-owner"]["cancelled_by"]) == ("cancelled", "http_single")
    assert "earlier_stop" not in listed["r-owner"]
    paused = listed["r-paused"]
    assert (paused["cause"], paused["cancelled_by"], paused["earlier_stop"]) == ("cancelled", "agent_tool", "owner_paused")
    # One press of Stop now is one event: the rail's own reason code is that stop, not a stop before it.
    inline = listed["r-inline"]
    assert (inline["cause"], inline["cancelled_by"]) == ("cancelled", "http_single") and "earlier_stop" not in inline
    assert "cancelled_by" not in stopped and "earlier_stop" not in stopped  # a work no cancel ended reads as before
    assert listed["r-bound"]["continuation_offer"] == {"eligible": False, "refusal": "continuation_unconfirmed",
                                                       "state": "bound", "successor_task_id": "r-next"}  # no nonce
    pointer = metadata["project_last_task_result"]
    assert pointer["task_id"] == "r-answer" and pointer["continuation_offer"]["refusal"] == "author_finished"
    assert "continue_task" in metadata["routing_contract"]["valid_actions"]
    main = {row["task_id"]: row for row in _main_routing_manifest(_decision_ctx(tmp_path))["final_results"]}
    assert main["r-stop"]["continuation_offer"]["eligible"] is True and main["r-stop"]["stop_reason"] == stopped["stop_reason"]


def test_main_without_projects_reads_a_root_as_main_beside_them_does_and_a_new_install_reads_nothing(
        tmp_path, monkeypatch):
    """Owner decision of 21.11.2026: Main's routing facts are the same with Projects or without. A Main message of an
    install with no Project and no live work used to get none, so a stopped root's open Continue reached it only by
    digging. Any root's record now opens the decision lane through the owner ingress and keeps the manifest, a wake
    gets the same, and an unreadable store is unknown, never "no ended work"; a new install's store holds no root, so
    its message stays exactly as it was, and an install beside Projects never reads the root index for its gate."""
    from ouroboros import server_owner_routing, store, task_store
    from ouroboros.projects_registry import create_project
    from ouroboros.server_routing_context import STOP_REASON_LABEL, main_lane_routing_metadata
    from ouroboros.store import StoreBusy

    turns, gate_reads = [], []
    ctx = _decision_ctx(tmp_path)
    ctx.handle_chat_direct = lambda *_a, **kwargs: turns.append(kwargs["task_metadata"])
    real_gate = server_owner_routing._root_results_exist
    monkeypatch.setattr(server_owner_routing, "_root_results_exist",
                        lambda gate_ctx: gate_reads.append(1) or real_gate(gate_ctx))

    def route(message_id):
        server_owner_routing._route_owner_message(object(), ctx, {
            "chat_id": 1, "text": "why did it stop?", "client_message_id": message_id, "log_text": "why did it stop?",
            "origin_message_ref": {"chat_id": 1, "client_message_id": message_id}})
        return turns[-1]

    fresh = route("m-new")
    assert not {"main_routing_manifest", "routing_contract", "current_chat"} & set(fresh)
    assert main_lane_routing_metadata(ctx, 1) == {}

    _ended(tmp_path, "r-stop", "2026-11-10T11:23:57Z", stop=True, project_id="")
    owner = route("m-why")
    manifest = owner["main_routing_manifest"]
    assert (manifest["projects"], manifest["root_tasks"]) == ([], [])
    [stopped] = manifest["final_results"]
    assert (stopped["task_id"], stopped["outcome"]) == ("r-stop", "Stopped")
    assert stopped["continuation_offer"] == {"eligible": True, "cause": "author_stop", "refusal": ""}
    assert stopped["stop_reason"] == {"verbatim": STOP_REASON, "label": STOP_REASON_LABEL}
    assert "continue_task" in owner["routing_contract"]["valid_actions"]
    assert owner["routing_contract"]["source_lane"] == "main"
    wake = main_lane_routing_metadata(ctx, 1)
    assert wake["main_routing_manifest"] == manifest and "client_message_id" not in wake

    def busy(*_args, **_kwargs):
        raise StoreBusy("index busy", reason="contention")

    monkeypatch.setattr(task_store, "newest_root_ids", busy)
    unknown = route("m-busy")["main_routing_manifest"]
    assert unknown["final_results"] == []
    assert unknown["omissions"]["final_results_error"].startswith("result_store_unreadable")
    assert main_lane_routing_metadata(ctx, 1)["main_routing_manifest"]["omissions"]["final_results_error"]

    create_project(tmp_path, "racer", name="Racer")
    before = len(gate_reads)
    beside = route("m-racer")["main_routing_manifest"]
    assert [row["project_id"] for row in beside["projects"]] == ["racer"] and len(gate_reads) == before == 3

    # The probe never waits on the store: owner-message intake runs on the supervisor loop.
    waits = []
    monkeypatch.setattr(task_store, "newest_root_ids", lambda *_a, **_k: waits.append(store.bounded_wait(10.0)) or [])
    assert real_gate(ctx) is False and waits == [0.0]


def test_an_unreadable_listed_result_is_unknown_never_a_finished_author(tmp_path, monkeypatch):
    """A row that cannot be read, or whose facts cannot be read from it, stays listed with its reader and an explicit
    unknown, and the window goes on; a failing store is read once: that row and every row not yet read are unknown,
    with no further read waiting on the store (owner-message intake runs on the supervisor loop)."""
    from ouroboros import owner_continue, task_results
    from ouroboros import server_routing_context as routing
    from ouroboros.projects_registry import create_project
    from ouroboros.store import StoreBusy

    project = create_project(tmp_path, "room", name="Room")
    _ended(tmp_path, "r-stop", "2026-11-10T11:23:57Z", stop=True)
    _ended(tmp_path, "r-torn", "2026-11-10T11:30:00Z", stop=True)
    _ended(tmp_path, "r-bad", "2026-11-10T11:40:00Z", stop=True)
    real_load, real_offer = task_results.load_task_result, owner_continue.offer_view
    reads, busy = [], set()

    def load(root, task_id, **kwargs):
        reads.append(task_id)
        if task_id in busy:
            raise StoreBusy("store busy", reason="contention")
        if task_id == "r-bad":
            raise ValueError("unreadable body")
        return real_load(root, task_id, **kwargs)

    monkeypatch.setattr(task_results, "load_task_result", load)
    monkeypatch.setattr(owner_continue, "offer_view", lambda row, task_id: (
        (_ for _ in ()).throw(ValueError("torn facts")) if task_id == "r-torn" else real_offer(row, task_id)))
    metadata = routing._decision_turn_metadata(_decision_ctx(tmp_path), int(project["chat_id"]), "cm-gap",
                                               {"project_id": "room"})
    listed = {row["task_id"]: row for row in metadata["project_routing_manifest"]["final_results"]}
    assert listed["r-bad"] == {"task_id": "r-bad", "status": "unknown", "title": "",
                               "authority_source": listed["r-bad"]["authority_source"], "outcome": "unknown",
                               "continuation_offer": "unknown", "read_error": "ValueError"}
    assert listed["r-bad"]["authority_source"]["arguments"] == {"task_id": "r-bad", "include_authority": True}
    assert (listed["r-torn"]["outcome"], listed["r-torn"]["continuation_offer"], listed["r-torn"]["read_error"]) == (
        "unknown", "unknown", "ValueError")
    assert listed["r-stop"]["continuation_offer"]["eligible"] is True

    reads.clear()
    busy.add("r-bad")  # the store itself now refuses: the newest row's read is the window's only one
    finals, _omissions = routing._recent_root_results(_decision_ctx(tmp_path), "room")
    assert reads == ["r-bad"]
    assert [(row["task_id"], row["outcome"], row["continuation_offer"], row["read_error"]) for row in finals] == [
        (task, "unknown", "unknown", "StoreBusy") for task in ("r-bad", "r-torn", "r-stop")]


def test_an_event_copy_keeps_each_routing_lists_length_and_the_task_keeps_the_lists(tmp_path):
    """``task_received`` goes to ``events.jsonl``, whose archive is never deleted, and to the live log frame. It
    repeated the turn's routing lists whole (Main's manifest alone about 70 KB a Main turn and a wake on a long-lived
    install) while the task document keeps them and the request record a compressed copy. Once the start record holds
    them, the event copy keeps each list's length and every other fact, a manifest that could not be built included;
    the task keeps every list."""
    import copy

    from ouroboros.projects_registry import create_project
    from ouroboros.server_routing_context import RootSnapshot, _decision_turn_metadata
    from ouroboros.utils import count_routing_lists, sanitize_task_for_event

    room = create_project(tmp_path, "room", name="Room")
    _ended(tmp_path, "r-stop", "2026-11-10T11:23:57Z", stop=True)
    live = {"task_id": "live-1", "status": "running", "project_id": "room"}
    roots = RootSnapshot(pairs=((live, frozenset({1, int(room["chat_id"])})),))
    ctx, lists = _decision_ctx(tmp_path), ("main_routing_manifest", "project_routing_manifest", "current_chat")
    main = _decision_turn_metadata(ctx, 1, "cm-main", {}, roots)
    project = _decision_turn_metadata(ctx, int(room["chat_id"]), "cm-room", {"project_id": "room"}, roots)
    assert [row["task_id"] for row in main["main_routing_manifest"]["final_results"]] == ["r-stop"]
    assert main["current_chat"]["running_tasks"] and project["project_routing_manifest"]["active_roots"]
    copies = []
    for metadata in (main, project, {"main_routing_manifest": {"error": "routing_manifest_unavailable"}}):
        task = {"id": "turn", "text": "Why did it stop?", "metadata": metadata}
        original = copy.deepcopy(task)
        event = count_routing_lists(sanitize_task_for_event(task, tmp_path / "logs"))["metadata"]
        assert task == original, "the task document and the turn's context keep every list whole"
        for key in set(lists) & set(metadata):
            facts = metadata[key]
            assert event[key] == {**{name: value for name, value in facts.items() if not isinstance(value, list)},
                                  **{f"{name}_len": len(value) for name, value in facts.items() if isinstance(value, list)}}
        assert {k: v for k, v in event.items() if k not in lists} == {k: v for k, v in metadata.items() if k not in lists}
        copies.append(event)
    assert copies[0]["main_routing_manifest"]["final_results_len"] == 1
    assert copies[0]["main_routing_manifest"]["omissions"] == main["main_routing_manifest"]["omissions"]


def _boundary(tmp_path, metadata, messages, *, delivery=None, own=None):
    from types import SimpleNamespace

    return SimpleNamespace(tools=SimpleNamespace(_ctx=SimpleNamespace(
        task_metadata=metadata, last_owner_delivery=delivery, unconfirmed_routing_acts=own or [])),
        messages=messages, drive_root=tmp_path)


def test_routing_acts_taken_during_the_turn_reach_its_next_model_boundary_as_append_only_facts(tmp_path):
    """The decision metadata is captured once, at start; an act recorded since — the turn's own
    steer, a status the rail later wrote — is read from the same receipts at the next boundary
    and appended once, never rewritten, never phrased as a ban. Acts with no link to the
    message are named as not listed, not inferred."""
    from ouroboros.routing_wait import ROUTING_RECEIPTS_HEADER, append_routing_receipts as _append_routing_receipts
    from ouroboros.server_routing_context import _decision_turn_metadata

    _seed_origin(tmp_path, chat_id=1)
    _seed_origin(tmp_path, cmid="cm-2", chat_id=7)
    append_chat_annotation(tmp_path, "cm-1", action="promote_chat_to_task", target="root-a",
                           target_label="Deck", status="dispatched", routing_token="tok-1")
    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "cm-1", {})
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "owner text"}]
    ctx = _boundary(tmp_path, metadata, messages)
    assert _append_routing_receipts(ctx) is False  # the startup receipt already said exactly this
    append_chat_annotation(tmp_path, "cm-1", action="steer_task", target="root-b", target_label="Build",
                           status="delivered", routing_token="tok-2")
    append_chat_annotation(tmp_path, "agent-steer:tok-9", action="steer_task", target="root-c",
                           status="delivered", routing_token="tok-9")
    before = [dict(message) for message in messages]
    assert _append_routing_receipts(ctx) is True
    assert messages[:2] == before and len(messages) == 3
    note = messages[-1]["content"]
    assert note.startswith(ROUTING_RECEIPTS_HEADER) and "recorded outcome" in note
    acts = [line for line in note.splitlines() if line.startswith("- ")]
    assert [line.split(":", 1)[0] for line in acts] == [
        "- promote_chat_to_task → Deck (root-a)", "- steer_task → Build (root-b)"]
    assert "root-c" not in note and "Not listed: another turn's act under its own agent-steer id" in note
    assert _append_routing_receipts(ctx) is False  # unchanged receipts: no second row
    # The rail records a scheduled annotation: alone it is not the admission, so the new row
    # still reads unconfirmed; the admission landing is the next row. Sent rows stay as they were.
    append_chat_annotation(tmp_path, "cm-1", action="promote_chat_to_task", target="root-a",
                           target_label="Deck", status="scheduled", routing_token="tok-1")
    assert _append_routing_receipts(ctx) is True and messages[2]["content"] == note
    assert "- promote_chat_to_task → Deck (root-a): unconfirmed, recorded" in messages[3]["content"]
    _admit(tmp_path, "root-a", "tok-1")
    assert _append_routing_receipts(ctx) is True and messages[2]["content"] == note
    assert [line.split(", recorded")[0] for line in messages[4]["content"].splitlines() if line.startswith("- ")] == [
        "- steer_task → Build (root-b): delivered", "- promote_chat_to_task → Deck (root-a): scheduled"]
    # An owner message relayed into the turn mid-run brings its own receipts.
    append_chat_annotation(tmp_path, "cm-2", action="steer_task", target="root-d", status="delivered",
                           routing_token="tok-4")
    relayed = _boundary(tmp_path, metadata, messages, delivery={"client_message_id": "cm-2"})
    assert _append_routing_receipts(relayed) is True and "root-d" in messages[-1]["content"]
    child = _boundary(tmp_path, {**metadata, "delegation_role": "subagent"}, [])
    assert _append_routing_receipts(child) is False


@pytest.mark.parametrize("rooms", [[], [1, 7]], ids=["absent", "ambiguous"])
def test_a_roomless_receipt_requires_one_canonical_source_at_both_model_boundaries(tmp_path, rooms):
    from ouroboros.routing_wait import append_routing_receipts as _append_routing_receipts
    from ouroboros.server_routing_context import _decision_turn_metadata

    for room in rooms:
        _seed_origin(tmp_path, cmid="shared", chat_id=room)
    append_chat_annotation(tmp_path, "shared", action="steer_task", status="delivered",
                           target="legacy-work", routing_token="old")
    metadata = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "shared", {})
    assert "message_routing_receipt" not in metadata["routing_contract"]
    messages = []
    ctx = _boundary(tmp_path, metadata, messages)
    assert not _append_routing_receipts(ctx)

    for room in (7, 1):
        if room not in rooms:
            _seed_origin(tmp_path, cmid="shared", chat_id=room)
        append_chat_annotation(tmp_path, "shared", source_chat_id=room, action="steer_task",
                               status="delivered", target=f"work-{room}", routing_token=f"act-{room}")
    assert _append_routing_receipts(ctx)
    assert "work-1" in messages[-1]["content"]
    assert "work-7" not in messages[-1]["content"] and "legacy-work" not in messages[-1]["content"]
    assert not _append_routing_receipts(ctx)
    restart = _decision_turn_metadata(_decision_ctx(tmp_path), 1, "shared", {})
    assert restart["routing_contract"]["message_routing_receipt"]["target"] == "work-1"
    assert not _append_routing_receipts(_boundary(tmp_path, restart, []))


def test_roomless_picker_with_the_same_client_id_in_two_rooms_stays_open(tmp_path):
    for room in (1, 7):
        _seed_origin(tmp_path, chat_id=room)
    _seed_refusal(tmp_path)
    status, answer = handle_routing_decision(tmp_path, request_id="click",
                                             decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, answer["error"], answer["state"]) == (409, "origin_text_unavailable", "open")
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "needs_manual_target"


def test_the_turns_own_unconfirmed_acts_report_their_recorded_outcome_once(tmp_path):
    """An act whose wait ended unconfirmed may still land: the turn kept its exact ids, so the
    next acting round reads that receipt even where no owner message carries it (its own
    agent-steer id, a wake's promote that writes no annotation at all) and says it once. Still
    unconfirmed says nothing new; another attempt's admission confirms nothing; another turn's
    agent-steer row stays unlisted."""
    from ouroboros.routing_wait import append_routing_receipts as _append_routing_receipts

    own = [{"action": "steer_task", "client_message_id": "agent-steer:tok-s", "routing_token": "tok-s",
            "target": "root-s"},
           {"action": "promote_chat_to_task", "client_message_id": "", "routing_token": "tok-p", "target": "wake-root"}]
    messages = [{"role": "system", "content": "s"}]
    ctx = _boundary(tmp_path, {"routing_contract": {"llm_first": True}}, messages, own=own)
    append_chat_annotation(tmp_path, "agent-steer:tok-x", action="steer_task", target="root-x",
                           status="delivered", routing_token="tok-x")  # another turn's act
    _admit(tmp_path, "wake-root", "tok-other")
    assert _append_routing_receipts(ctx) is False and len(messages) == 1
    append_chat_annotation(tmp_path, "agent-steer:tok-s", action="steer_task", target="root-s", status="rejected",
                           routing_token="tok-s", reason="target_not_steerable",
                           attachment_manifest=[{"ordinal": 0, "label": "a.png", "status": "rejected"}])
    assert _append_routing_receipts(ctx) is True
    acts = [line.split(", recorded")[0] for line in messages[-1]["content"].splitlines() if line.startswith("- ")]
    assert acts == ["- steer_task → root-s: rejected (target_not_steerable), 1 file(s) not attached"]
    assert "root-x" not in messages[-1]["content"]
    assert _append_routing_receipts(ctx) is False  # said once
    _admit(tmp_path, "wake-root", "tok-p")
    assert _append_routing_receipts(ctx) is True
    assert "- promote_chat_to_task → wake-root: scheduled" in messages[-1]["content"]
    assert not hasattr(ctx.tools._ctx, "_confirmed_reply_works")


def test_only_this_turns_exact_positive_late_handoff_can_address_a_final(tmp_path):
    from ouroboros.routing_wait import append_routing_receipts as _append_routing_receipts

    own = [{"action": "promote_chat_to_task", "client_message_id": "", "routing_token": "launch-own",
            "target": "launched", "about_work": "launched"},
           {"action": "steer_task", "client_message_id": "owner-reply", "routing_token": "relay-own",
            "target": "relayed", "about_work": "relayed"}]
    ctx = _boundary(tmp_path, {"client_message_id": "owner-reply"}, [], own=own)
    append_chat_annotation(tmp_path, "owner-reply", action="steer_task", target="relayed", status="delivered",
                           routing_token="relay-other-turn")
    _admit(tmp_path, "launched", "launch-other-turn")
    _append_routing_receipts(ctx)
    assert not hasattr(ctx.tools._ctx, "_confirmed_reply_works")
    append_chat_annotation(tmp_path, "owner-reply", action="steer_task", target="relayed", status="delivered",
                           routing_token="relay-own")
    _admit(tmp_path, "launched", "launch-own")
    assert _append_routing_receipts(ctx)
    assert ctx.tools._ctx._confirmed_reply_works == {"launched", "relayed"}
    assert "finish_task(about_work='launched'" in ctx.messages[-1]["content"]

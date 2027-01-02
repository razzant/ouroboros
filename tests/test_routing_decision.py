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
from tests import _swarm_host

swarm_host = _swarm_host.host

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


def _record_steer(root, event, status, **override):
    source = event["quotes"][0]["source"]
    fields = {"source_chat_id": source["chat_id"], "source_row_address": source["address"],
              "routing_token": event["routing_token"], "target": event["target_task_id"], **override}
    assert append_chat_annotation(root, event["client_message_id"], action="steer_task", status=status, **fields)


def _journal(root):
    """Every saved routing row in append order (a test journal stays below the compaction size)."""
    path = root / "logs" / "chat_annotations.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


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


@pytest.mark.parametrize("when", ["first-wait", "at-append", "after-close"])
def test_picker_closes_and_replays_when_its_steer_was_already_read(tmp_path, monkeypatch, when):
    from ouroboros import project_dialogue

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue(on_put=lambda evt: _record_steer(tmp_path, evt, "read" if when == "first-wait" else "delivered"))
    _wire_queue(monkeypatch, queue)
    if when == "at-append":
        def before_closing(*args, **kwargs):
            # The old outside-lock reread would have already seen only the delivered row.
            if kwargs["routing_token"] == "tok-1" and kwargs["status"] == "delivered":
                _record_steer(tmp_path, queue.events[0], "read")
            return append_chat_annotation(*args, **kwargs)

        monkeypatch.setattr(project_dialogue, "append_chat_annotation", before_closing)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    status, body = handle_routing_decision(tmp_path, **click)
    closing_status = "delivered" if when == "after-close" else "read"
    assert (status, body["state"], body["dispatched"], body["answered_index"]) == (200, "answered", closing_status, 0)
    (evt,) = queue.events
    source = evt["quotes"][0]["source"]
    scope = {"source_chat_id": source["chat_id"], "source_row_address": source["address"]}
    closing = chat_annotation_receipt(tmp_path, "cm-1", "tok-1", **scope)
    assert (closing["status"], closing["detail"]) == (closing_status, "request:r1")
    if when == "after-close":
        _record_steer(tmp_path, evt, "read")
    assert chat_annotation_receipt(tmp_path, "cm-1", evt["routing_token"], **scope)["status"] == "read"
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["duplicate"], body["dispatched"], len(queue.events)) == (200, True, "read", 1)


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
    _q, _state, workers = _install_queue(tmp_path, monkeypatch)
    _pool_ready(monkeypatch, workers)
    workspace = tmp_path.with_name(tmp_path.name + "-project")
    workspace.mkdir()
    create_project(tmp_path, "p1", name="Web", working_dir=str(workspace))
    sup = _supervisor_ctx(tmp_path, workers)
    sup.send_with_budget = lambda *_args, **_kwargs: None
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
    assert (pending.json()["state"], pending.json()["reason"]) == ("unconfirmed", "confirmation_timeout")  # only queued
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


def test_torn_steer_mail_reopens_the_saved_picker_for_the_same_choice(tmp_path, monkeypatch):
    """A relay append that tore before its row was whole is refused under the mail lock: the saved card reopens
    with its options, and the same choice then delivers once beside the skipped fragment."""
    from ouroboros import utils
    from ouroboros.owner_mailbox import _mailbox_path, mail_records
    from ouroboros.task_results import write_task_result

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    workers.PENDING.append({"id": "t-live", "type": "task", "chat_id": 7, "root_task_id": "t-live"})
    write_task_result(tmp_path, "t-live", "scheduled", root_task_id="t-live")
    append, torn = utils.append_jsonl, []

    def tear_first_relay(path, entry, **kwargs):
        if path.name != "t-live.jsonl" or entry.get("kind") != "relay_entry" or torn:
            return append(path, entry, **kwargs)
        torn.append(entry["msg_id"])
        kwargs["outcome"]["write_attempted"] = True
        path.write_text('{"kind":', encoding="utf-8")
        return False

    monkeypatch.setattr(utils, "append_jsonl", tear_first_relay)
    click["option_index"] = 0
    first = client.post("/api/decisions", json=click)
    assert first.status_code == 409, first.text
    assert (first.json()["state"], first.json()["reason"], first.json()["cause"]) == (
        "open", "mailbox_write_failed", "Not delivered: the message could not be saved")
    reopened = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert reopened["status"] == "needs_manual_target"
    assert [row["action"] for row in reopened["options"]] == ["steer_task", "new_task_in_project"]
    second = client.post("/api/decisions", json=click)
    assert second.status_code == 200 and second.json()["dispatched"] == "delivered", second.text
    mailbox = _mailbox_path(tmp_path, "t-live")
    assert [row["msg_id"] for row in mail_records(mailbox)] == torn
    assert mailbox.read_text().splitlines()[0] == '{"kind":'
    steers = [event for event in queue.events if event.get("type") == "steer_task"]
    assert len(steers) == 2 and steers[0]["routing_token"] == steers[1]["routing_token"]
    closing = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert (closing["status"], closing["detail"]) == ("delivered", "request:r1")


def test_dead_queue_returns_a_retriable_503(tmp_path, monkeypatch):
    import supervisor.workers as workers

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)

    def _broken():
        raise RuntimeError("supervisor down")

    monkeypatch.setattr(workers, "get_event_q", _broken)
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["error"], body["state"]) == (503, "dispatch_unavailable", "open")
    # The prequeue refusal reopens the card, so another press can actually dispatch.
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "needs_manual_target"
    queue = _Queue(on_put=lambda evt: _record_steer(tmp_path, evt, "delivered"))
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["dispatched"], len(queue.events)) == (200, "delivered", 1)


@pytest.mark.parametrize("fault", ["landed", "not-landed", "rival-same-choice"])
def test_claim_whose_append_raises_reopens_only_its_own_unhanded_claim(tmp_path, monkeypatch, fault):
    """The claim row can land before its fsync fails. Nothing was handed off yet: the card reopens only from the row
    this click wrote (its one-time claim_id), a claim that never landed leaves it open, and another click's claim of
    the same request and option, landing first, keeps the card."""
    import errno
    import os

    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.project_dialogue import unique_inbound_message

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    address = format_address(row_address(unique_inbound_message(tmp_path, {1}, "cm-1")))
    journal = tmp_path / "logs" / "chat_annotations.jsonl"
    queue = _Queue(on_put=lambda event: _record_steer(tmp_path, event, "delivered"))
    _wire_queue(monkeypatch, queue)
    real_open, real_fsync, faults = os.open, os.fsync, []

    def fail_once():
        faults.append(fault)
        raise OSError(errno.EIO, "synthetic journal failure")

    def journal_open(path, flags, *args, **kwargs):
        if path == str(journal) and flags & os.O_APPEND and fault != "landed" and not faults:
            if fault == "rival-same-choice":  # another click's identical claim lands first
                with journal.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps({
                        "ts": "2026-10-06T12:00:01+00:00", "type": "chat_annotation", "client_message_id": "cm-1",
                        "source_chat_id": 1, "source_row_address": address, "action": "route_decision", "target": "",
                        "status": "dispatch_pending", "routing_token": "tok-1", "reason": "claimed_option:0",
                        "detail": "request:r1", "claim_id": "rival", "options": OPTIONS}) + "\n")
            fail_once()
        return real_open(path, flags, *args, **kwargs)

    def journal_fsync(fd):
        real_fsync(fd)
        if fault == "landed" and not faults and os.fstat(fd).st_ino == journal.stat().st_ino:
            fail_once()

    monkeypatch.setattr(os, "open", journal_open)
    monkeypatch.setattr(os, "fsync", journal_fsync)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    status, body = handle_routing_decision(tmp_path, **click)
    assert faults == [fault] and not queue.events
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    if fault == "rival-same-choice":
        assert (status, body["error"], body["state"]) == (409, "dispatch_in_flight", "pending")
        assert (card["status"], card["detail"], card["claim_id"]) == ("dispatch_pending", "request:r1", "rival")
        return
    assert (status, body["error"], body["state"]) == (503, "dispatch_unavailable", "open")
    assert card["status"] == "needs_manual_target"
    assert [row["action"] for row in card["options"]] == ["steer_task", "new_task_in_project"]
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], len(queue.events)) == (200, "delivered", 1)


@pytest.mark.parametrize("journal", ["busy", "rival-claim"])
def test_a_claim_that_does_not_land_answers_with_the_card_the_journal_holds(tmp_path, monkeypatch, journal):
    """The claim's compare-and-append returns False when it lost and when the journal lock stayed busy. A busy
    journal compared and wrote nothing: the card is still open for the same choice, which then delivers once. A
    claim another click landed first keeps the card under that click."""
    from ouroboros import chat_annotations
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.project_dialogue import unique_inbound_message

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    address = format_address(row_address(unique_inbound_message(tmp_path, {1}, "cm-1")))
    path = tmp_path / "logs" / "chat_annotations.jsonl"
    queue = _Queue(on_put=lambda event: _record_steer(tmp_path, event, "delivered"))
    _wire_queue(monkeypatch, queue)
    real_lock, locks = chat_annotations.acquire_exclusive_file_lock, []

    def contended_once(*args, **kwargs):
        locks.append(journal)
        if len(locks) == 1 and journal == "busy":
            return None  # the lock wait ran out: nothing was compared or written
        if len(locks) == 1:  # another click's claim of the other option landed first
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({
                    "ts": "2026-10-06T12:00:01+00:00", "type": "chat_annotation", "client_message_id": "cm-1",
                    "source_chat_id": 1, "source_row_address": address, "action": "route_decision", "target": "",
                    "status": "dispatch_pending", "routing_token": "tok-1", "reason": "claimed_option:1",
                    "detail": "request:r2", "claim_id": "rival", "options": OPTIONS}) + "\n")
        return real_lock(*args, **kwargs)

    monkeypatch.setattr(chat_annotations, "acquire_exclusive_file_lock", contended_once)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    status, body = handle_routing_decision(tmp_path, **click)
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert not queue.events
    if journal == "rival-claim":
        assert (status, body["error"], body["state"]) == (409, "dispatch_in_flight", "pending")
        assert (card["status"], card["detail"], card["claim_id"]) == ("dispatch_pending", "request:r2", "rival")
        return
    assert (status, body["error"], body["state"]) == (503, "dispatch_unavailable", "open")
    assert card["status"] == "needs_manual_target"
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], len(queue.events)) == (200, "delivered", 1)


@pytest.mark.parametrize("fault", ["queue-down", "claim-raised"])
def test_an_unsent_steer_claim_whose_reopen_fails_stays_for_its_own_replay(tmp_path, monkeypatch, fault):
    """Nothing reached the queue (it was down, or the claim's own append raised after its row landed), and the
    reopen of that unsent claim met a busy journal. The claim stays, so the click answers 503 without a state: the
    window keeps the card and its request, whose replay reopens the claim, claims again and sends once. Another
    request still waits behind the claim."""
    import errno
    import os

    import supervisor.workers as workers
    from ouroboros import chat_annotations

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    path = tmp_path / "logs" / "chat_annotations.jsonl"
    real_lock, real_fsync, locks, faults = chat_annotations.acquire_exclusive_file_lock, os.fsync, [], []

    def busy_for_the_reopen(*args, **kwargs):
        locks.append(len(locks) + 1)  # 1: the claim, 2: the reopen of that unsent claim
        return None if len(locks) == 2 else real_lock(*args, **kwargs)

    def queue_down():
        raise RuntimeError("supervisor down")

    def fail_once_after_the_claim_lands(fd):
        real_fsync(fd)
        if not faults and os.fstat(fd).st_ino == path.stat().st_ino:
            faults.append("claim landed")
            raise OSError(errno.EIO, "synthetic journal failure")

    monkeypatch.setattr(chat_annotations, "acquire_exclusive_file_lock", busy_for_the_reopen)
    if fault == "queue-down":
        monkeypatch.setattr(workers, "get_event_q", queue_down)
    else:
        _wire_queue(monkeypatch, _Queue())
        monkeypatch.setattr(os, "fsync", fail_once_after_the_claim_lands)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], "state" in body, locks) == (503, "dispatch_unavailable", False, [1, 2])
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert (card["status"], card["detail"]) == ("dispatch_pending", "request:r1")
    status, body = handle_routing_decision(tmp_path, **{**click, "request_id": "r2", "option_index": 1})
    assert (status, body["error"], body["state"]) == (409, "dispatch_in_flight", "pending")
    queue = _Queue(on_put=lambda event: _record_steer(tmp_path, event, "delivered"))
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], len(queue.events)) == (200, "delivered", 1)
    closing = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert (closing["status"], closing["detail"]) == ("delivered", "request:r1")


def test_overlapping_same_request_promotion_retry_waits_out_a_failed_claim_window(tmp_path, monkeypatch):
    """The claim row can land before its fsync fails. While the failing click still owns that window — it is
    entitled to reopen its unhanded claim — an overlapping same-request retry of the same option is refused
    without putting an event or touching that click's saved intent; once the card reopens, the same retry claims,
    hands off exactly one event and settles."""
    import errno
    import os
    import threading

    from ouroboros import routing_wait
    from ouroboros.task_results import load_task_result

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "wait_for_promotion_admission",
                        lambda _root, _task_id, token, **_kwargs: {"status": "scheduled", "routing_token": token})
    journal = tmp_path / "logs" / "chat_annotations.jsonl"
    real_fsync, faults = os.fsync, []
    row_landed, reopen = threading.Event(), threading.Event()

    def fail_once_after_the_claim_row_lands(fd):
        real_fsync(fd)
        if not faults and os.fstat(fd).st_ino == journal.stat().st_ino:
            faults.append("claim landed")
            row_landed.set()  # the first click hangs between its visible claim and its handoff or reopen
            assert reopen.wait(10)
            raise OSError(errno.EIO, "synthetic journal failure")

    monkeypatch.setattr(os, "fsync", fail_once_after_the_claim_row_lands)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}
    _, task_id = _derived_identity("cm-1", "tok-1", 1)
    first = {}

    def first_click():
        first["answer"] = handle_routing_decision(tmp_path, **click)

    thread = threading.Thread(target=first_click)
    thread.start()
    try:
        assert row_landed.wait(10), "the first click never reached its claim row"
        status, body = handle_routing_decision(tmp_path, **click)
        assert queue.events == [] and first == {}
        assert (status, body["error"], body["state"]) == (409, "dispatch_in_flight", "pending")
        claim, saved = _journal(tmp_path)[-1], load_task_result(tmp_path, task_id)["promotion_admission"]
        assert (claim["status"], saved["phase"], saved["claim_id"]) == ("dispatch_pending", "prepared", claim["claim_id"])
    finally:
        reopen.set()
        thread.join(10)
    assert not thread.is_alive() and faults == ["claim landed"]
    status, body = first["answer"]
    assert (status, body["error"]) == (503, "dispatch_unavailable")
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert card["status"] == "needs_manual_target"
    assert [row["action"] for row in card["options"]] == ["steer_task", "new_task_in_project"]
    # The retried click now claims for itself, hands off exactly one event and settles from admission.
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], body["task_id"]) == (200, "scheduled", task_id)
    (event,) = queue.events
    assert event["type"] == "promote_chat_to_task"
    stored = load_task_result(tmp_path, task_id) or {}
    assert (stored.get("status"), (stored.get("promotion_admission") or {}).get("status")) == ("requested", "emitted")
    closing = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert (closing["status"], closing["detail"]) == ("scheduled", "request:r1")


@pytest.mark.parametrize("failure", ["saved-unconfirmed", "torn", "queue-response-lost"])
def test_picker_rejoins_uncertain_steer_without_a_second_dispatch(tmp_path, monkeypatch, failure):
    from ouroboros import routing_wait

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)

    def first_result(event):
        if failure == "saved-unconfirmed":
            _record_steer(tmp_path, event, "unconfirmed", reason="mailbox_write_unconfirmed")
        elif failure == "torn":
            path = tmp_path / "logs" / "chat_annotations.jsonl"
            with path.open("ab") as fh:
                fh.write(b'{"type":"chat_annotation","routing_token":"' + event["routing_token"].encode("ascii"))
        else:
            raise BrokenPipeError("lost reply after queue acceptance")  # _Queue already took the event

    queue = _Queue(on_put=first_result)
    _wire_queue(monkeypatch, queue)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    for _ in range(2):
        status, body = handle_routing_decision(tmp_path, **click)
        assert (status, body["error"], body["state"]) == (503, "dispatch_unconfirmed", "unconfirmed")
    status, body = handle_routing_decision(tmp_path, **{**click, "request_id": "r2"})
    assert (status, body["error"]) == (409, "dispatch_in_flight")
    status, body = handle_routing_decision(tmp_path, **{**click, "option_index": 1})
    assert (status, body["error"]) == (409, "request_option_mismatch")
    (event,) = queue.events
    _record_steer(tmp_path, event, "read" if failure == "saved-unconfirmed" else "delivered")
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], body["duplicate"], len(queue.events)) == (
        200, "read" if failure == "saved-unconfirmed" else "delivered", True, 1)


@pytest.mark.parametrize("foreign", ["target", "source"])
def test_picker_recovery_does_not_borrow_a_different_steer_receipt(tmp_path, monkeypatch, foreign):
    from ouroboros import routing_wait
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.project_dialogue import unique_inbound_message

    _seed_origin(tmp_path, chat_id=1)
    address = format_address(row_address(unique_inbound_message(tmp_path, {1}, "cm-1")))
    _seed_refusal(tmp_path, source_chat_id=1, source_row_address=address)
    queue = _Queue()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    assert handle_routing_decision(tmp_path, **click)[0] == 503
    (event,) = queue.events
    if foreign == "source":
        _seed_origin(tmp_path, chat_id=7, text="other room's row")
        other = unique_inbound_message(tmp_path, {7}, "cm-1")
        _record_steer(tmp_path, event, "read", source_chat_id=7, source_row_address=format_address(row_address(other)))
    else:
        _record_steer(tmp_path, event, "read", target="another-work")
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], len(queue.events)) == (503, "dispatch_unconfirmed", 1)
    source = event["quotes"][0]["source"]
    claim = chat_annotation_receipt(tmp_path, "cm-1", "tok-1", source_chat_id=1, source_row_address=source["address"])
    assert claim["status"] == "dispatch_pending"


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


@pytest.mark.parametrize("second", ["delivered", "refused-again", "late-refusal"])
def test_repicked_steer_waits_past_its_own_earlier_refusal(tmp_path, monkeypatch, second):
    """Re-picking a refused steer reuses its derived token. Only a receipt after the new claim answers it: the
    wait keeps polling past the old refusal, and a refusal that lands after the wait still reopens on replay."""
    import time
    from types import SimpleNamespace

    from ouroboros import routing_wait

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    later = {"delivered": ("delivered", {}), "refused-again": ("needs_manual_target", {"reason": "target_finished"})}
    pending = [later[second]] if second in later else []

    def first_refusal(event):
        if len(queue.events) == 1:
            _record_steer(tmp_path, event, "needs_manual_target", reason="target_closed")

    def sleep(_seconds):  # the new dispatch answers only while its click is already waiting
        if pending and len(queue.events) == 2:
            status, extra = pending.pop()
            _record_steer(tmp_path, queue.events[1], status, **extra)

    queue = _Queue(on_put=first_refusal)
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep))
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0 if second == "late-refusal" else 5)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["state"], body["reason"]) == (409, "open", "target_closed")
    status, body = handle_routing_decision(tmp_path, **click)
    assert len(queue.events) == 2 and queue.events[0]["routing_token"] == queue.events[1]["routing_token"]
    if second == "late-refusal":
        assert (status, body["state"], body["reason"]) == (503, "unconfirmed", "confirmation_timeout")
        _record_steer(tmp_path, queue.events[1], "needs_manual_target", reason="target_finished")
        status, body = handle_routing_decision(tmp_path, **click)
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    if second == "delivered":
        assert (status, body["dispatched"], card["status"]) == (200, "delivered", "delivered")
    else:
        assert (status, body["state"], body["reason"]) == (409, "open", "target_finished")
        assert card["status"] == "needs_manual_target"
        assert [row["action"] for row in card["options"]] == ["steer_task", "new_task_in_project"]
    assert len(queue.events) == 2


def test_late_refusal_never_reopens_an_identical_later_claim(tmp_path, monkeypatch):
    """Two handlers of one choice read one steer refusal. The replay reopens, the same request and option claim and
    send again, then the first handler's reopen runs: a sent steer's refusal reopens only right after its own claim
    row, so the new dispatch keeps the card until its own receipt closes it."""
    from ouroboros import routing_wait
    from ouroboros.gateway import routing_decision

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)

    def supervisor(event):
        if len(queue.events) == 1:
            _record_steer(tmp_path, event, "needs_manual_target", reason="target_closed")

    queue = _Queue(on_put=supervisor)
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 0}
    reopen, nested = routing_decision._reopen_claim, []

    def late_reopen(*args, **kwargs):
        if not nested:  # the first handler has read the refusal; its write waits behind both clicks below
            nested.append("first handler")
            nested.append(handle_routing_decision(tmp_path, **click))  # the replay reads it and reopens
            nested.append(handle_routing_decision(tmp_path, **click))  # the same choice claims and sends again
        return reopen(*args, **kwargs)

    monkeypatch.setattr(routing_decision, "_reopen_claim", late_reopen)
    status, body = handle_routing_decision(tmp_path, **click)
    _, (replayed, replay_body), (repicked, repick_body) = nested
    assert (replayed, replay_body["state"], replay_body["reason"]) == (409, "open", "target_closed")
    assert (repicked, repick_body["state"]) == (503, "unconfirmed")
    assert (status, body["state"], body["reason"]) == (503, "unconfirmed", "routing_receipt_unavailable")
    card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
    assert (card["status"], card["detail"], card["reason"]) == ("dispatch_pending", "request:r1", "claimed_option:0")
    assert len(queue.events) == 2 and queue.events[0]["routing_token"] == queue.events[1]["routing_token"]
    _record_steer(tmp_path, queue.events[1], "delivered")
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], len(queue.events)) == (200, "delivered", 2)


@pytest.mark.parametrize("late", ["reopen", "closure"])
def test_late_promotion_outcome_never_overrides_a_later_act(tmp_path, monkeypatch, late):
    """A promotion's refusal reopens, and its admission closes, the card only in order after its own claim: an
    earlier click's late write never replaces a later steer's closing or another act on the same message."""
    from ouroboros import routing_wait

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    promote = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}

    def supervisor(event):
        if event["type"] == "steer_task":
            _record_steer(tmp_path, event, "delivered")
        elif len(queue.events) == 1:  # the first admission's own receipt; replaying it writes none
            assert append_chat_annotation(
                tmp_path, "cm-1", action="route_to_project", target=event["task_id"], routing_token=event["routing_token"],
                status="needs_manual_target" if late == "reopen" else "scheduled")

    queue = _Queue(on_put=supervisor)
    _wire_queue(monkeypatch, queue)
    waits = []

    def admission(_root, _task_id, dispatch_token, **_kwargs):
        waits.append(dispatch_token)
        if len(waits) == 1 and late == "reopen":
            # While the first click waits, its retry reads the same refusal and reopens; the owner then steers.
            status, body = handle_routing_decision(tmp_path, **promote)
            assert (status, body["state"]) == (409, "open")
            status, body = handle_routing_decision(tmp_path, **{**promote, "option_index": 0})
            assert (status, body["dispatched"]) == (200, "delivered")
        elif len(waits) == 1:
            # Another act on the same message supersedes the card before the admission is read.
            assert append_chat_annotation(tmp_path, "cm-1", action="steer_task", target="t-other",
                                          status="delivered", routing_token="tok-other")
        return {"status": "rejected" if late == "reopen" else "scheduled", "reason": "worker_pool_unavailable",
                "routing_token": dispatch_token}

    monkeypatch.setattr(routing_wait, "wait_for_promotion_admission", admission)
    status, body = handle_routing_decision(tmp_path, **promote)
    if late == "reopen":
        # Its reopen loses to the steer this same request recorded later: the click answers with that closing.
        assert (status, body["state"], body["dispatched"], body["answered_index"]) == (200, "answered", "delivered", 0)
        card = chat_annotation_receipt(tmp_path, "cm-1", "tok-1")
        assert (card["action"], card["status"], card["reason"]) == ("steer_task", "delivered", "answered_option:0")
    else:
        assert (status, body["dispatched"]) == (200, "scheduled")
        status, body = handle_routing_decision(tmp_path, **{**promote, "request_id": "r2"})
        assert (status, body["state"]) == (409, "superseded")


@pytest.mark.parametrize("phase", ["prepared", "admitting"], ids=["at-reservation", "after-claim"])
def test_a_transient_promotion_refusal_reopens_the_card_live_and_a_delayed_repick_waits_for_its_admission(
        tmp_path, monkeypatch, phase):
    """The exact-id lookup fails before the queue put: admission refuses as task_id_lookup_failed and keeps
    the replayable intent. The supervisor reopens the card after that claim and sends it after the refusal's ACK; the
    click answers with the refusal it recorded, and answers that same request so again. The owner picks New task
    again, and that handoff still sits in the queue while the click waits. Neither the earlier refusal nor an old bus
    copy can settle the new claim."""
    from types import SimpleNamespace

    from ouroboros import routing_wait, store, task_results
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    dispatch_token, task_id = _derived_identity("cm-1", token, 1)
    dispatch, read = queue._on_put, task_results.read_document

    def unreadable(root, tid, **kwargs):
        row = read(root, tid, **kwargs)
        if tid == task_id and (row or {}).get("promotion_admission", {}).get("phase") == phase:
            raise store.StoreBusy("task store unavailable")
        return row

    def first_dispatch(event):
        with monkeypatch.context() as down:
            down.setattr(task_results, "read_document", unreadable)
            return dispatch(event)

    monkeypatch.setattr(queue, "_on_put", first_dispatch)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _: 0)
    first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert first.status_code == 409, first.text
    body = first.json()
    assert (body["error"], body["state"], body["reason"]) == ("dispatch_rejected", "open", "task_id_lookup_failed")
    assert body["cause"] == "Not started: the task record could not be read"
    stored = load_task_result(tmp_path, task_id) or {}
    assert (stored.get("status"), (stored.get("promotion_admission") or {}).get("status")) == ("requested", "emitted")
    assert stored["promotion_admission"]["phase"] == phase
    assert not workers.PENDING and task_id not in supervisor_queue.ADMISSION_RESERVATIONS
    annotations = [frame for frame in frames if frame.get("type") == "message_annotation"]
    [refusal] = [frame for frame in annotations if frame.get("routing_token") == dispatch_token]
    shown, reopened = [frame for frame in annotations if frame.get("routing_token") == token]
    assert (refusal["status"], refusal["cause"], "options" in refusal) == ("needs_manual_target", body["cause"], False)
    assert frames.index(refusal) < frames.index(reopened)
    claim = next(row for row in _journal(tmp_path) if row.get("status") == "dispatch_pending")
    assert (reopened["action"], reopened["status"], reopened["chat_id"]) == ("route_decision", "needs_manual_target", 7)
    assert [option["action"] for option in reopened["options"]] == ["steer_task", "new_task_in_project"]
    assert reopened["source_row_address"] == claim["source_row_address"]
    old, held = dict(queue.events[-1]), []

    def deliver(_seconds):
        assert held[0]["picker_claim"]["claim_id"] != old["picker_claim"]["claim_id"]
        assert dispatch(old)["status"] == "superseded"
        assert not workers.PENDING
        dispatch(held.pop())

    monkeypatch.setattr(queue, "_on_put", held.append)  # the re-pick's handoff waits until its click is waiting
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 5)
    monkeypatch.setattr(routing_wait, "time", SimpleNamespace(monotonic=lambda: 0 if held else 5, sleep=deliver))
    journal = _journal(tmp_path)
    again = client.post("/api/decisions", json={**click, "option_index": 1})  # the refused request, repeated
    assert (again.status_code, again.json(), held, _journal(tmp_path)) == (409, body, [], journal)
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert second.status_code == 200, second.text
    assert (second.json()["dispatched"], second.json()["task_id"]) == ("scheduled", task_id)
    [task] = workers.PENDING
    assert (task["id"], task["promotion_admission_token"], held) == (task_id, dispatch_token, [])
    stored = load_task_result(tmp_path, task_id) or {}
    assert (stored.get("status"), stored["promotion_admission"]["routing_token"]) == ("scheduled", dispatch_token)
    card_rows = [(row["status"], row.get("detail", "")) for row in _journal(tmp_path)
                 if row.get("routing_token") == token]
    assert card_rows == [("needs_manual_target", ""), ("dispatch_pending", "request:r1"), ("needs_manual_target", ""),
                         ("dispatch_pending", "request:r2"), ("scheduled", "request:r2")]


def test_uncertain_queue_publication_does_not_free_a_picker_claim(tmp_path, monkeypatch):
    """A start whose queue save failed is unknown, so its card stays taken. Once a later save has its row, the record
    proves the start beside that old line: the same POST repeated hears that it is scheduled and closes the card."""
    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue
    from supervisor.worker_promotion import restore_start_receipts

    monkeypatch.setattr(supervisor_queue, "persist_queue_snapshot", lambda **_: False)
    client, click, card, queue, workers, _ = _manual_picker(tmp_path, monkeypatch)
    first = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (first.status_code, first.json()["error"], first.json()["reason"]) == (
        503, "dispatch_unconfirmed", "queue_snapshot_persist_failed")
    [task] = workers.PENDING
    pending = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert pending["status"] == "dispatch_pending"
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert (second.status_code, second.json()["error"]) == (409, "dispatch_in_flight")
    admission = load_task_result(tmp_path, task["id"])["promotion_admission"]
    assert (admission["phase"], admission["claim_id"]) == ("admitting", pending["claim_id"])
    assert workers.PENDING == [task] and len(queue.events[1:]) == 1

    assert restore_start_receipts(tmp_path, [task]) == {task["id"]}  # the saved row met again, as by a boot
    admission = load_task_result(tmp_path, task["id"])["promotion_admission"]
    assert (admission["status"], admission["queue_snapshot_persisted"]) == ("unconfirmed", True)
    again = client.post("/api/decisions", json={**click, "option_index": 1})
    assert (again.status_code, again.json()["dispatched"], again.json()["task_id"]) == (200, "scheduled", task["id"])
    closed = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert (closed["status"], closed["detail"]) == ("scheduled", "request:r1") and workers.PENDING == [task]


@pytest.mark.parametrize("first", ["lookup-failed", "never-sent"])
def test_a_press_with_another_comment_after_an_unsettled_start_begins_with_its_own_words(tmp_path, monkeypatch, first):
    """A failed id lookup, or a queue that took nothing, settles nothing about a New task press: its saved start waits
    for the same words. The owner presses again with another comment. That is another assignment, so it starts under an
    id of its own with exactly those words, and the saved start stays as it was."""
    import queue as queue_module

    from ouroboros.task_results import load_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    original = _derived_identity("cm-1", card["routing_token"], 1)[1]

    def press(request, comment):
        answer = client.post("/api/decisions", json={
            **click, "request_id": request, "option_index": 1, "comment": comment})
        return answer.status_code, answer.json()

    def full(_evt):
        raise queue_module.Full

    with monkeypatch.context() as failing:
        if first == "lookup-failed":
            failing.setattr(supervisor_queue, "reserve_task_admission",
                            lambda *_a, **_k: {"status": "blocked", "reason": "task_id_lookup_failed"})
        else:
            failing.setattr(queue, "put_nowait", full)
        refused = press("r1", "on the staging branch")
    assert (refused[0], refused[1]["error"]) == (
        (409, "dispatch_rejected") if first == "lookup-failed" else (503, "dispatch_unavailable")), refused
    saved = load_task_result(tmp_path, original)
    assert saved["promotion_admission"]["status"] == "emitted"
    assert saved["promotion_intent"]["objective"].endswith("on the staging branch")
    assert first == "never-sent" or press("r1", "on the staging branch") == refused

    status, body = press("r2", "on the main branch")
    assert (status, body.get("dispatched")) == (200, "scheduled"), body
    [task] = workers.PENDING
    assert task["id"] == body["task_id"] != original
    assert task["objective"] == "original owner words\n\n[Owner picker comment] on the main branch"
    assert load_task_result(tmp_path, original) == saved


def test_a_start_the_saved_queue_has_closes_its_card_though_its_receipt_line_failed(tmp_path, monkeypatch):
    """The saved queue has the start, and only the line that tells the owner so could not be written: the record says
    unconfirmed beside that proof. The click goes by the proof. It answers that the work is scheduled and closes the card;
    the same POST again hears that too, and there is one work."""
    from ouroboros import project_dialogue
    from ouroboros.task_results import load_task_result

    client, click, card, _queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    monkeypatch.setattr(project_dialogue, "append_chat_annotation", lambda *args, **fields: (
        (fields["action"], fields["status"]) != ("route_to_project", "scheduled")
        and append_chat_annotation(*args, **fields)))
    press = {**click, "option_index": 1}
    first = client.post("/api/decisions", json=press)
    assert (first.status_code, first.json().get("dispatched")) == (200, "scheduled"), first.text
    [task] = workers.PENDING
    admission = load_task_result(tmp_path, task["id"])["promotion_admission"]
    assert (admission["status"], admission["queue_snapshot_persisted"]) == ("unconfirmed", True)
    closed = chat_annotation_receipt(tmp_path, "cm-1", card["routing_token"])
    assert (closed["status"], closed["detail"]) == ("scheduled", "request:r1")
    again = client.post("/api/decisions", json=press)
    assert (again.status_code, again.json()["duplicate"], workers.PENDING) == (200, True, [task])


@pytest.mark.parametrize("sender", [False, True], ids=["host-button", "possible-replay"])
def test_unreadable_start_id_refuses_a_host_button_but_keeps_a_possible_replay_unknown(swarm_host, monkeypatch, sender):
    from ouroboros import promotion_intent, store, task_results
    from supervisor import events, queue

    root, tid, token = swarm_host.root, "button-task", "start-token"
    event = {"type": "promote_chat_to_task", "task_id": tid, "routing_token": token,
             "chat_id": 1, "client_message_id": "cm-1", "objective": "Repair the skill.", "host_initiated": not sender}
    if sender:
        event["objective_author"] = {"kind": "task", "task_id": "sender"}
        promotion_intent.prepare_promotion_intent(root, event)
        promotion_intent.claim_promotion_intent(root, event)
    before = task_results.load_task_result(root, tid)

    def busy(*args, **kwargs):
        raise store.StoreBusy("task store unavailable")

    with monkeypatch.context() as down:
        down.setattr(task_results, "read_document", busy)
        outcome = events._handle_promote_chat_to_task(event, swarm_host.ctx)
    assert outcome["reason"] == "task_id_lookup_failed" and not swarm_host.pending
    assert task_results.load_task_result(root, tid) == before
    line = chat_annotation_receipt(root, "cm-1", token)
    if sender:
        assert outcome["status"] == "unconfirmed" and queue.ADMISSION_RESERVATIONS == {tid: token}
        assert not line and not swarm_host.notices
    else:
        assert outcome["status"] == line["status"] == "needs_manual_target" and not queue.ADMISSION_RESERVATIONS
        [notice] = swarm_host.notices
        assert notice["system_type"] == "task_not_started" and notice["task_id"] == tid


def test_late_admission_restores_private_start_sources_without_overwriting_later_choices(swarm_host):
    from ouroboros.owner_continue import owner_sources
    from ouroboros.promotion_intent import claim_promotion_intent, prepare_promotion_intent
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor.worker_promotion import restore_start_receipts

    root, tid, token = swarm_host.root, "private-task", "start-token"
    author = {"kind": "task", "task_id": "sender"}
    relation = {"presence_binding_relation": {"binding_id": "origin-place"}}
    event = {"type": "promote_chat_to_task", "task_id": tid, "routing_token": token,
             "objective": "Compare the drafts.", "objective_author": author, "origin_message_absent": True, **relation}
    prepare_promotion_intent(root, event)
    claim_promotion_intent(root, event)
    later = {**relation, "resource_intent": {"kind": "explicit_none", "project_id": "p1"}}
    write_task_result(root, tid, "cancelled", result="Stopped.", metadata=later)
    opening = {"objective_author": author, "owner_corpus": [], "origin_message_absent": True}
    assert restore_start_receipts(root, [{
        "id": tid, "source": "presence_promote", "_admission_owner_token": token, "_promotion_receipt": {"bound_room": ""},
        "metadata": {**opening, "resource_intent": {"kind": "room_default", "project_id": "p1"}}}]) == {tid}
    stored = load_task_result(root, tid)
    assert (stored["status"], stored["result"], stored["promotion_admission"]["status"]) == (
        "cancelled", "Stopped.", "scheduled")
    assert stored["metadata"] == {**opening, **later}
    assert owner_sources(root, stored, tid)["start"]["author"] == author


@pytest.mark.parametrize("first", ["refused", "admitted"])
def test_a_queued_twin_of_a_settled_promotion_admits_nothing_and_says_nothing(tmp_path, monkeypatch, first):
    """A New task click times out while the supervisor is busy, and its exact replay queues an identical twin (one
    task id, token and claim). The first copy settles: refused while the task store cannot be read, which keeps the
    replayable intent and reopens the card, so the owner steers instead; or admitted while the click no longer
    waits. The twin then meets that later act on its card and admits nothing. A store read failing for it never
    writes a second refusal that reopens the card over the admitted task, and no second ACK follows."""
    from ouroboros import routing_wait
    from ouroboros.task_results import load_task_result, write_task_result
    from supervisor import queue as supervisor_queue

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    workers.PENDING.append({"id": "t-live", "type": "task", "chat_id": 7, "root_task_id": "t-live"})
    write_task_result(tmp_path, "t-live", "scheduled", root_task_id="t-live")
    token = card["routing_token"]
    dispatch_token, task_id = _derived_identity("cm-1", token, 1)
    real_reserve, reservations = supervisor_queue.reserve_task_admission, []

    def reserve(*args, **kwargs):
        reservations.append(args[:2])
        if len(reservations) == (1 if first == "refused" else 2):  # the exact-id store read fails
            return {"status": "blocked", "reason": "task_id_lookup_failed"}
        return real_reserve(*args, **kwargs)

    monkeypatch.setattr(supervisor_queue, "reserve_task_admission", reserve)
    dispatch, held = queue._on_put, []
    monkeypatch.setattr(queue, "_on_put", held.append)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)
    promote = {**click, "option_index": 1}
    for _ in range(2):
        answer = client.post("/api/decisions", json=promote)
        assert (answer.status_code, answer.json()["error"]) == (503, "dispatch_unconfirmed"), answer.text
    copy, twin = held
    assert copy is not twin and all(copy[key] == twin[key] for key in ("task_id", "routing_token", "picker_claim"))
    claim = next(row for row in _journal(tmp_path) if row.get("status") == "dispatch_pending")
    assert (twin["picker_claim"]["claim_id"], twin["picker_claim"]["source_chat_id"]) == (claim["claim_id"], 7)
    assert "picker_claim" not in load_task_result(tmp_path, task_id)["promotion_intent"]
    dispatch(held.pop(0))
    monkeypatch.setattr(queue, "_on_put", dispatch)
    steer = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 0})
    if first == "refused":  # the reopened card took another choice
        assert (steer.status_code, steer.json()["dispatched"]) == (200, "delivered"), steer.text
    else:  # the admitted copy still holds its claim: nothing else is sent
        assert (steer.status_code, steer.json()["state"]) == (409, "pending"), steer.text
    shown = len(frames)
    dispatch(held.pop())
    assert (held, reservations, len(frames)) == ([], [(task_id, dispatch_token)], shown)
    assert [row["status"] for row in _journal(tmp_path) if row.get("routing_token") == dispatch_token] == (
        ["needs_manual_target"] if first == "refused" else ["scheduled"])
    stored = load_task_result(tmp_path, task_id) or {}
    if first == "refused":
        assert [task["id"] for task in workers.PENDING] == ["t-live"]
        assert (stored["status"], stored["promotion_admission"]["status"]) == ("requested", "emitted")
        assert [event["type"] for event in queue.events[1:]] == ["promote_chat_to_task"] * 2 + ["steer_task"]
        assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "delivered"
    else:
        assert sorted(task["id"] for task in workers.PENDING) == sorted(["t-live", task_id])
        assert (stored["status"], stored["promotion_admission"]["status"]) == ("scheduled", "scheduled")
        assert [event["type"] for event in queue.events[1:]] == ["promote_chat_to_task"] * 2
        assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "dispatch_pending"


def test_a_steer_refused_after_its_click_timed_out_reopens_the_card_live(tmp_path, monkeypatch):
    """A steer handed to the queue answers 503 unconfirmed while its reader has not answered, and its claim stays.
    The supervisor refuses it later (the work is no longer running), when no wait reads that refusal: it reopens
    the card after that exact claim itself and sends it after the refusal's ACK. The window picks again; one steer
    and one new task are all the effects."""
    from ouroboros import routing_wait

    client, click, card, queue, workers, frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    dispatch, held = queue._on_put, []
    monkeypatch.setattr(queue, "_on_put", held.append)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)
    first = client.post("/api/decisions", json={**click, "option_index": 0})
    assert first.status_code == 503, first.text
    assert (first.json()["error"], first.json()["state"], first.json()["reason"]) == (
        "dispatch_unconfirmed", "unconfirmed", "confirmation_timeout")
    assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "dispatch_pending"
    dispatch(held.pop())  # the supervisor reads the steer only now: t-live is not a running work
    dispatch_token, _ = _derived_identity("cm-1", token, 0)
    annotations = [frame for frame in frames if frame.get("type") == "message_annotation"]
    [refusal] = [frame for frame in annotations if frame.get("routing_token") == dispatch_token]
    shown, reopened = [frame for frame in annotations if frame.get("routing_token") == token]
    assert (refusal["status"], refusal["cause"]) == (
        "needs_manual_target", "Not delivered: that task is no longer running")
    assert frames.index(refusal) < frames.index(reopened)
    assert (reopened["status"], [option["action"] for option in reopened["options"]]) == (
        "needs_manual_target", ["steer_task", "new_task_in_project"])
    assert chat_annotation_receipt(tmp_path, "cm-1", token)["status"] == "needs_manual_target"
    monkeypatch.setattr(queue, "_on_put", dispatch)
    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert second.status_code == 200 and second.json()["dispatched"] == "scheduled", second.text
    [task] = workers.PENDING
    assert [event["type"] for event in queue.events[1:]] == ["steer_task", "promote_chat_to_task"]


def test_unconfirmed_promotion_handoff_keeps_its_claim_for_the_idempotent_replay(tmp_path, monkeypatch):
    """A lost queue response cannot tell whether the new task left, and a replay failing before its own handoff
    cannot tell for the first one: neither reopens the card for another option. The same request then sends the
    identical event again (one derived task id and token), and its admission closes the card."""
    import supervisor.workers as workers
    from ouroboros import routing_wait

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)

    class _LostResponse(_Queue):
        def put_nowait(self, evt):
            super().put_nowait(evt)
            if len(self.events) == 1:
                raise RuntimeError("queue response lost")

    def queue_down():
        raise RuntimeError("supervisor down")

    queue = _LostResponse()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "wait_for_promotion_admission",
                        lambda _root, _task_id, token, **_kwargs: {"status": "scheduled", "routing_token": token})
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], body["reason"]) == (503, "dispatch_unconfirmed", "queue_handoff_unconfirmed")
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "dispatch_pending"
    monkeypatch.setattr(workers, "get_event_q", queue_down)
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], "state" in body) == (503, "dispatch_unavailable", False)
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "dispatch_pending"
    _wire_queue(monkeypatch, queue)
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"]) == (200, "scheduled")
    first, second = queue.events
    assert (first["task_id"], first["routing_token"]) == (second["task_id"], second["routing_token"])
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "scheduled"


def _record_refusal(root, event, status="rejected", reason="worker_pool_unavailable"):
    """The supervisor's recorded refusal of one promotion dispatch — ``events_project_routing``'s
    ``_persist_promote_rejection`` writer, cut to the facts the picker reads — final for its own token."""
    from ouroboros.routing_wait import is_own_admission_stub
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso

    write_task_result(
        root, event["task_id"], "failed",
        _field_projector=lambda current, incoming: (
            incoming if not current or is_own_admission_stub(current, event["routing_token"]) else None),
        promotion_admission={"status": status, "reason": reason, "routing_token": event["routing_token"],
                             "confirmed_at": utc_now_iso()},
    )


def test_an_explicit_repick_after_a_recorded_refusal_admits_under_its_own_fresh_identity(tmp_path, monkeypatch):
    """A New task press the pool refused is recorded ``rejected`` and its card reopens. The next explicit press must
    not reread that refusal forever: it claims under its own one-time identity, the healthy pool admits the fresh
    attempt, and the refused record stays exactly as the refusing press read it."""
    import supervisor.workers as workers_module
    from ouroboros.task_results import load_task_result

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]
    refused_token, refused_id = _derived_identity("cm-1", token, 1)
    real_state, down = workers_module.worker_pool_admission_state, [True]

    def pool_state(ctx):
        if down[0]:
            down[0] = False
            return {"available": False, "disabled_reason": "the pool is down"}
        return real_state(ctx)

    monkeypatch.setattr(workers_module, "worker_pool_admission_state", pool_state)
    first = client.post("/api/decisions", json={**click, "request_id": "r1", "option_index": 1})
    assert first.status_code == 409, first.text
    body = first.json()
    assert (body["error"], body["state"], body["reason"]) == ("dispatch_rejected", "open", "worker_pool_unavailable")
    refused = load_task_result(tmp_path, refused_id) or {}
    assert (refused.get("status"), refused["promotion_admission"]["status"],
            refused["promotion_admission"]["routing_token"]) == ("failed", "rejected", refused_token)
    assert not workers.PENDING  # nothing was ever queued under the refused identity

    second = client.post("/api/decisions", json={**click, "request_id": "r2", "option_index": 1})
    assert second.status_code == 200, second.text
    fresh = second.json()
    assert fresh["dispatched"] == "scheduled" and fresh["task_id"] != refused_id
    fresh_event = [e for e in queue.events if e.get("type") == "promote_chat_to_task"][-1]
    assert fresh_event["task_id"] == fresh["task_id"] and fresh_event["routing_token"] != refused_token
    started = load_task_result(tmp_path, fresh["task_id"]) or {}
    assert (started["status"], started["promotion_admission"]["status"],
            started["promotion_admission"]["routing_token"]) == ("scheduled", "scheduled", fresh_event["routing_token"])
    [task] = workers.PENDING
    assert task["id"] == fresh["task_id"]
    card_now = chat_annotation_receipt(tmp_path, "cm-1", token)
    assert (card_now["status"], card_now["detail"]) == ("scheduled", "request:r2")
    # The refused record is preserved exactly as it was read: no second write touched it.
    assert load_task_result(tmp_path, refused_id)["promotion_admission"]["status"] == "rejected"


def test_a_refused_request_repeated_on_its_reopened_card_hears_its_refusal_and_starts_nothing(tmp_path, monkeypatch):
    """The pool refuses two New task presses and recovers. A late copy of either POST, or the button of a window that
    missed the reopened card, still carries a request this card has answered: it gets that answer again, and the card
    goes to the windows once more without naming those requests. Only a new press starts the task, and only once."""
    from types import SimpleNamespace

    import supervisor.workers as workers_module
    from ouroboros.gateway.history import _user_annotation
    from supervisor import message_bus

    client, click, card, queue, workers, _frames = _manual_picker(tmp_path, monkeypatch)
    token = card["routing_token"]

    def press(request):
        answer = client.post("/api/decisions", json={**click, "request_id": request, "option_index": 1})
        return answer.status_code, answer.json()

    with monkeypatch.context() as down:
        down.setattr(workers_module, "worker_pool_admission_state",
                     lambda _ctx: {"available": False, "disabled_reason": "the pool is down"})
        refused = [press("r1"), press("r2")]
    assert [(status, body["state"], body["reason"]) for status, body in refused] == [
        (409, "open", "worker_pool_unavailable")] * 2
    reopened = chat_annotation_receipt(tmp_path, "cm-1", token)
    assert [row["request"] for row in reopened["refused_requests"]] == ["request:r1", "request:r2"]
    assert "refused_requests" not in _user_annotation("user", "cm-1", {"cm-1": reopened})
    journal, sent = _journal(tmp_path), []
    with monkeypatch.context() as window:
        window.setattr(message_bus, "try_get_bridge", lambda: SimpleNamespace(broadcast=sent.append))
        assert [press("r1"), press("r2"), press("r1")] == [refused[0], refused[1], refused[0]]
    assert _journal(tmp_path) == journal and not workers.PENDING
    assert [(frame["routing_token"], frame["status"], len(frame["options"]), "refused_requests" in frame)
            for frame in sent] == [(token, "needs_manual_target", 2, False)] * 3

    status, body = press("r3")
    assert (status, body.get("dispatched")) == (200, "scheduled"), body
    starts = [event["task_id"] for event in queue.events if event["type"] == "promote_chat_to_task"]
    assert len(starts) == len(set(starts)) == 3 and [task["id"] for task in workers.PENDING] == starts[-1:]
    assert body["task_id"] == starts[-1]
    status, body = press("r1")
    assert (status, body["error"]) == (409, "decision_closed")


def test_a_card_drops_no_refused_request_however_many_follow_it(tmp_path, monkeypatch):
    """A copy of a refused POST may arrive at any time, so neither a count nor an age frees its request. The first of
    several hundred refused presses, repeated after one more refusal, still hears its own and starts nothing."""
    from ouroboros import routing_wait

    told = [{"request": f"request:r{index}", "option": "claimed_option:1", "reason": "worker_pool_unavailable"}
            for index in range(300)]
    _seed_refusal(tmp_path, refused_requests=told)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue(on_put=lambda evt: _record_refusal(tmp_path, evt, reason="project_unavailable"))
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)

    def press(request):
        status, body = handle_routing_decision(
            tmp_path, request_id=request, decision_id="routing:cm-1:tok-1", option_index=1)
        return status, body["state"], body["reason"], len(queue.events)

    assert press("r300") == (409, "open", "project_unavailable", 1)
    journal = _journal(tmp_path)
    assert journal[-1]["refused_requests"] == [*told, {**told[0], "request": "request:r300", "reason": "project_unavailable"}]
    assert press("r0") == (409, "open", "worker_pool_unavailable", 1) and _journal(tmp_path) == journal


def test_a_new_task_press_whose_intent_cannot_be_saved_claims_and_sends_nothing(tmp_path, monkeypatch):
    """A claim shows only once an intent names it, so that a boot can give it back. A busy store stops the press before
    its claim: the card stays open and nothing is sent, and the same request works once the store answers."""
    from ouroboros import promotion_intent, routing_wait
    from ouroboros.store import StoreBusy

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue()
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "wait_for_promotion_admission",
                        lambda _root, _task_id, token, **_kwargs: {"status": "scheduled", "routing_token": token})
    journal = _journal(tmp_path)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}

    def busy(*_args, **_kwargs):
        raise StoreBusy("store busy", reason="contention")

    with monkeypatch.context() as contended:
        contended.setattr(promotion_intent, "prepare_promotion_intent", busy)
        status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], queue.events, _journal(tmp_path)) == (503, "dispatch_unavailable", [], journal)
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["dispatched"], len(queue.events)) == (200, "scheduled", 1)


def test_a_fresh_press_claims_its_own_identity_its_duplicate_replays_it_and_boot_gives_its_card_back(
        tmp_path, monkeypatch):
    """The fresh press after a recorded rejection claims under an identity tied to its own one-time claim; a
    transport duplicate of that outstanding claim replays the same identity instead of pressing anew; and once boot
    settles the fresh attempt never started, the give-back opens exactly that claim, not the refused record's stale
    copy of the deterministic identity. The replay keeps that identity even when the refused record can no longer
    be read: the recorded claim alone answers, never the old verdict or its clocks."""
    from ouroboros import routing_wait
    from ouroboros.gateway import routing_decision
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.utils import utc_now_iso

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue(on_put=lambda evt: _record_refusal(tmp_path, evt))
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "_confirm_wait_sec", lambda _timeout: 0)
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}
    refused_token, refused_id = _derived_identity("cm-1", "tok-1", 1)

    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"], body["state"], body["reason"]) == (
        409, "dispatch_rejected", "open", "worker_pool_unavailable")
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "needs_manual_target"
    # The card its own waiter reopened remembers that request too: repeated, it is no new press.
    assert handle_routing_decision(tmp_path, **click) == (status, body) and len(queue.events) == 1

    held = []
    monkeypatch.setattr(queue, "_on_put", held.append)
    fresh_click = {**click, "request_id": "r2"}
    status, body = handle_routing_decision(tmp_path, **fresh_click)
    assert (status, body["error"], body["reason"]) == (503, "dispatch_unconfirmed", "confirmation_timeout")
    status, body = handle_routing_decision(tmp_path, **fresh_click)  # its transport duplicate
    assert (status, body["error"]) == (503, "dispatch_unconfirmed")
    refused_press, fresh_press, duplicate = [e for e in queue.events if e.get("type") == "promote_chat_to_task"]
    assert fresh_press["task_id"] == duplicate["task_id"] and fresh_press["task_id"] != refused_id
    assert refused_press["task_id"] == refused_id
    assert fresh_press["routing_token"] == duplicate["routing_token"] != refused_token
    claims = [row for row in _journal(tmp_path) if row.get("status") == "dispatch_pending"]
    assert len(claims) == 2  # the refused press and the fresh one; the duplicate claimed nothing anew
    stub = load_task_result(tmp_path, fresh_press["task_id"]) or {}
    assert (stub["status"], stub["promotion_admission"]["status"]) == ("requested", "emitted")
    assert stub["promotion_admission"]["claim_id"] == claims[-1]["claim_id"]  # its identity is tied to its claim

    # A reader that cannot load the old refused record must not fall back to the deterministic identity: the retry
    # claim's recorded form alone derives the press's identity, so the replay stays stable without the old result.
    from ouroboros import task_results as task_results_module

    real_load = task_results_module.load_task_result

    def unreadable_old(root, task_id, *args, **kwargs):
        if str(task_id) == refused_id:
            raise OSError("the refused record is unreadable")
        return real_load(root, task_id, *args, **kwargs)

    monkeypatch.setattr(task_results_module, "load_task_result", unreadable_old)
    status, body = handle_routing_decision(tmp_path, **fresh_click)
    assert (status, body["error"]) == (503, "dispatch_unconfirmed")
    events = [e for e in queue.events if e.get("type") == "promote_chat_to_task"]
    assert events[-1]["task_id"] == fresh_press["task_id"]
    assert events[-1]["routing_token"] == fresh_press["routing_token"]
    monkeypatch.setattr(task_results_module, "load_task_result", real_load)

    # Boot, with every worker gone, settles the fresh attempt never started; the give-back opens exactly its claim.
    admission = stub["promotion_admission"]
    write_task_result(tmp_path, fresh_press["task_id"], "failed", promotion_admission={
        **admission, "status": "not_started", "reconciled_at": utc_now_iso(),
        "reason": "the program restarted before it was admitted"})
    assert routing_decision._give_back(tmp_path, fresh_press["task_id"], claims[-1]["claim_id"]) is True
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "needs_manual_target"
    # That verdict answered the fresh request: one more duplicate hears it and starts nothing.
    status, body = handle_routing_decision(tmp_path, **fresh_click)
    assert (status, body["state"], body["reason"]) == (409, "open", "the program restarted before it was admitted")
    assert [e for e in queue.events if e.get("type") == "promote_chat_to_task"] == events


def test_a_duplicate_of_a_claim_whose_own_refusal_just_landed_is_not_a_new_press(tmp_path, monkeypatch):
    """This claim pressed with the derived identity (its refusal answered its own dispatch, so its press minted no
    retry claim): a transport duplicate between settlement and reopen reads the refusal, returns the card, and
    never reaches the queue a second time."""
    from ouroboros import routing_wait
    from ouroboros.task_results import load_task_result

    _seed_refusal(tmp_path)
    _seed_origin(tmp_path, chat_id=1)
    queue = _Queue(on_put=lambda evt: _record_refusal(tmp_path, evt))
    _wire_queue(monkeypatch, queue)
    monkeypatch.setattr(routing_wait, "wait_for_promotion_admission",
                        lambda *_args, **_kwargs: {"status": "unconfirmed", "reason": "confirmation_timeout"})
    click = {"request_id": "r1", "decision_id": "routing:cm-1:tok-1", "option_index": 1}
    status, body = handle_routing_decision(tmp_path, **click)
    assert (status, body["error"]) == (503, "dispatch_unconfirmed")
    assert chat_annotation_receipt(tmp_path, "cm-1", "tok-1")["status"] == "dispatch_pending"
    refused_token, refused_id = _derived_identity("cm-1", "tok-1", 1)
    assert load_task_result(tmp_path, refused_id)["promotion_admission"]["status"] == "rejected"

    status, body = handle_routing_decision(tmp_path, **click)  # the same request again, while its reopen is owed
    assert (status, body["error"], body["state"]) == (409, "dispatch_rejected", "open")
    [first] = [e for e in queue.events if e.get("type") == "promote_chat_to_task"]
    assert (first["task_id"], first["routing_token"]) == (refused_id, refused_token)
    assert len([row for row in _journal(tmp_path) if row.get("status") == "dispatch_pending"]) == 1


def test_competing_click_refused_while_dispatch_pending(tmp_path, monkeypatch):
    """M3: first-wins BEFORE the side effect — while r1's dispatch is
    unconfirmed, a different request cannot dispatch a second event; r1's
    replay re-enters and settles."""
    import ouroboros.routing_wait as rw

    real_wait = rw.wait_for_routing_annotation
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
    # The first dispatch lands late; rejoining its receipt does not resend.
    _record_steer(tmp_path, queue.events[0], "delivered")
    monkeypatch.setattr(rw, "wait_for_routing_annotation", real_wait)
    status, body = handle_routing_decision(
        tmp_path, request_id="r1", decision_id="routing:cm-1:tok-1", option_index=0)
    assert status == 200 and body["dispatched"] == "delivered"
    assert len(queue.events) == 1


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

    real_wait = rw.wait_for_routing_annotation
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
    # An old reply arriving after the new card does not restore the old claim.
    _record_steer(tmp_path, queue.events[0], "delivered")
    status, body = handle_routing_decision(
        tmp_path, request_id="r9", decision_id="routing:cm-1:tok-1", option_index=0)
    assert (status, body["state"]) == (409, "superseded")
    _seed_refusal(tmp_path, token="tok-2")
    queue._on_put = lambda event: _record_steer(tmp_path, event, "delivered")
    monkeypatch.setattr(rw, "wait_for_routing_annotation", real_wait)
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
    # Who ended it stands beside the word: a stop never sounds like its human's wish unless it was one.
    assert {tid: row.get("stopped_by") for tid, row in listed.items()} == {
        "r-answer": None, "r-finish": None, "r-stop": "by its own author", "r-owner": "by my human",
        "r-bound": "by its own author", "r-paused": "cancelled by agent_tool", "r-inline": "by my human"}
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
    live = {"task_id": "live-1", "status": "running", "chat_id": 1}
    other = {"task_id": "live-2", "status": "running", "chat_id": room["chat_id"], "project_id": "room"}
    roots = RootSnapshot(pairs=((live, frozenset({1})), (other, frozenset({room["chat_id"]}))))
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


def test_the_turns_own_queued_acts_tell_their_landing_once_and_leave_a_refusal_to_its_letter(tmp_path):
    """A queued act may land any time later: the turn kept its exact ids, so the next acting round reads that receipt
    even where no owner message carries it (its own agent-steer id, a wake's start that writes no annotation at all)
    and says it once. Still queued says nothing; another attempt's admission proves nothing; another turn's agent-steer
    row stays unlisted; a refused act is told by its letter, never here; a move, which has none, tells its refusal here."""
    from ouroboros.routing_wait import append_routing_receipts as _append_routing_receipts

    own = [{"action": action, "client_message_id": message, "routing_token": token, "target": target,  # as the tools keep it
            **({"letter": True} if action != "ensure_project_scope" else {})} for action, message, token, target in (
        ("steer_task", "agent-steer:tok-s", "tok-s", "root-s"), ("steer_task", "agent-steer:tok-r", "tok-r", "root-r"),
        ("promote_chat_to_task", "", "tok-p", "wake-root"), ("ensure_project_scope", "agent-steer:tok-m", "tok-m", "turn"))]
    messages = [{"role": "system", "content": "s"}]
    ctx = _boundary(tmp_path, {"routing_contract": {"llm_first": True}, "delegation_role": "subagent"}, messages, own=own)

    def told():
        before = len(messages)
        shown = _append_routing_receipts(ctx)
        assert shown is (len(messages) == before + 1)
        return [line.split(", recorded")[0] for message in messages[before:] for line in message["content"].splitlines()
                if line.startswith("- ")]

    append_chat_annotation(tmp_path, "agent-steer:tok-x", action="steer_task", target="root-x",
                           status="delivered", routing_token="tok-x")  # another turn's act
    _admit(tmp_path, "wake-root", "tok-other")
    assert told() == [] and len(messages) == 1
    append_chat_annotation(tmp_path, "agent-steer:tok-s", action="steer_task", target="root-s", status="delivered",
                           routing_token="tok-s", attachment_manifest=[{"ordinal": 0, "label": "a.png", "status": "rejected"}])
    append_chat_annotation(tmp_path, "agent-steer:tok-r", action="steer_task", target="root-r", status="rejected",
                           routing_token="tok-r", reason="cancel_pending")
    assert told() == ["- steer_task → root-s: delivered, 1 file(s) not attached"]
    assert told() == []  # said once
    _admit(tmp_path, "wake-root", "tok-p")
    append_chat_annotation(tmp_path, "agent-steer:tok-m", action="ensure_project_scope", target="room",
                           status="rejected", routing_token="tok-m", reason="project_unavailable")
    assert sorted(told()) == ["- ensure_project_scope → room: rejected (project_unavailable)",
                              "- promote_chat_to_task → wake-root: scheduled"]
    assert told() == [] and all(act["told"] for act in own)

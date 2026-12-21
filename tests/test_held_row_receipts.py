"""A row shown before its write lands names itself until the retry saves it; then the server says which row it is.

The live frame and its ``CHAT_*`` event carry ``pending_row`` (``dialogue_retry.pending_key``), never an address;
once the server's retry saves the row, one ``chat_row_saved`` frame gives the address history gives it
(``gateway/chat_receipts``), and ``GET /api/chat/receipts`` answers a window that missed it. Contention is a real
SQLite lock (``pinned``); all words and names here are synthetic.
"""
import contextlib
import hashlib
import sqlite3
import time
from types import SimpleNamespace

import pytest

from ouroboros import card_store, store, utils
from ouroboros import dialogue_retry as retry
from ouroboros import dialogue_store as ds
from ouroboros.chat_references import projection_fields
from ouroboros.event_bus import CHAT_CARD, CHAT_DOCUMENT, CHAT_LINKS, CHAT_OUTBOUND, CHAT_PHOTO, CHAT_VIDEO
from ouroboros.gateway import chat_receipts
from supervisor import card_delivery
from supervisor import message_bus as bus
from tests._dialogue import chat_rows, confirm_first_use, progress_rows
from tests._dialogue import isolated_retry  # noqa: F401 - shared autouse fixture
from tests._dialogue import pin_retry_store as pinned, retry_bridge as bridge, seed_retry_store as seed

TS = "2026-12-20T10:00:00+00:00"
ACTION = {"type": "action", "label": "Pick A", "submit": {"id": "a"}}


def live(root, monkeypatch):
    """The server's windows (``frames``) and its ``CHAT_*`` events, with the bus bound to ``root``."""
    frames, events = bridge(root, monkeypatch), []
    monkeypatch.setattr(bus, "_BRIDGE", bus.get_bridge())
    for module in (bus, card_delivery):
        monkeypatch.setattr(module, "publish_event", lambda kind, payload: events.append((kind, payload)))
    return frames, events


def receipts_of(frames):
    return [frame for frame in frames if frame.get("type") == "chat_row_saved"]


@contextlib.contextmanager
def exclusive(root):
    """A writer mid-commit: in a rollback journal it shuts readers out too."""
    conn = sqlite3.connect(ds.path(root), isolation_level=None)
    conn.execute("BEGIN EXCLUSIVE")
    try:
        yield
    finally:
        conn.rollback()
        conn.close()


def files(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("mode", ["PERSIST", "WAL"])
def test_two_held_rows_with_one_time_and_one_text_keep_their_own_names_and_addresses(tmp_path, monkeypatch, mode):
    """Same room, time and visible words from two writers are two rows: each frame names its own, each receipt
    answers it, and the retry announces each once, with no second message or ``CHAT_*`` event."""
    seed(tmp_path, monkeypatch, mode)
    frames, events = live(tmp_path, monkeypatch)
    with pinned(tmp_path, writer=mode == "WAL"):
        started = time.monotonic()
        for source in ("writer-a", "writer-b"):
            bus.send_with_budget(1, "Same words", ts=TS, progress_meta={"source": source})
        assert time.monotonic() - started < 2  # never the store's own wait (10 s): a producer does not wait
        assert retry.snapshot()["rows"] == 2
    keys = [frame["pending_row"] for frame in frames]
    assert len(set(keys)) == 2 and all(key.startswith(f"pending:chat:1@{TS}#") for key in keys)
    assert not any("row_address" in frame or "stored_history_id" in frame for frame in frames)
    assert [payload["pending_row"] for kind, payload in events if kind == CHAT_OUTBOUND] == keys
    assert [retry.resolve_pending(tmp_path, key) for key in keys] == [None, None]  # held: no row, no guess
    published = len(events)
    assert retry.drain() == 2
    receipts = receipts_of(frames)
    assert len(frames) == 4 and [receipt["pending_row"] for receipt in receipts] == keys and len(events) == published
    stored = {row["source"]: row for row in chat_rows(tmp_path) if row.get("ts") == TS}
    for receipt, source in zip(receipts, ("writer-a", "writer-b")):
        found = retry.resolve_pending(tmp_path, receipt["pending_row"])
        assert found.row == stored[source] and receipt["stored_history_id"] == f"chat:{found.seq}"
        assert receipt["row_address"] == projection_fields(stored[source])["row_address"]
        assert (receipt["chat_id"], receipt["ts"], receipt["task_id"]) == (1, TS, "")
        assert not {"content", "text", "source"} & set(receipt)  # a receipt carries no words
    assert receipts[0]["row_address"] != receipts[1]["row_address"]
    assert retry.drain() == 0 and len(frames) == 4  # announced once


def test_an_identical_resend_is_one_row_with_one_name(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    frames, _events = live(tmp_path, monkeypatch)
    with pinned(tmp_path):
        for _ in range(2):
            bus.send_with_budget(1, "Once", ts=TS)
    assert frames[0]["pending_row"] == frames[1]["pending_row"] and retry.snapshot()["rows"] == 1
    assert retry.drain() == 1 and len(receipts_of(frames)) == 1
    assert len([row for row in chat_rows(tmp_path) if row.get("ts") == TS]) == 1


def test_rows_equal_but_for_their_attempt_are_one_saved_row_with_one_confirmation(tmp_path, monkeypatch):
    """Two held writes the idempotent append takes for one row (they differ only in ``reply_attempt``) wait as two
    entries under one name: the retry saves one row and announces that name once."""
    seed(tmp_path, monkeypatch)
    frames, _events = live(tmp_path, monkeypatch)
    with pinned(tmp_path):
        for attempt in (0, 1):
            bus.send_with_budget(1, "Same answer", ts=TS, reply_attempt=attempt)
    assert retry.snapshot()["rows"] == 2 and frames[0]["pending_row"] == frames[1]["pending_row"]
    assert retry.drain() == 2
    [row] = [row for row in chat_rows(tmp_path) if row.get("ts") == TS]
    [receipt] = receipts_of(frames)
    assert row["reply_attempt"] == 0 and receipt["row_address"] == projection_fields(row)["row_address"]
    assert retry.resolve_pending(tmp_path, receipt["pending_row"]).row == row
    assert retry.drain() == 0 and len(frames) == 3 and not retry._announced and not retry._holders


def test_held_progress_is_named_then_announced_as_its_progress_row(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    frames, events = live(tmp_path, monkeypatch)
    with pinned(tmp_path):
        bus.send_with_budget(1, "Working", is_progress=True, ts=TS)
    [frame] = frames
    assert frame["pending_row"].startswith(f"pending:progress:1@{TS}#") and "row_address" not in frame
    assert [payload["pending_row"] for kind, payload in events if kind == CHAT_OUTBOUND] == [frame["pending_row"]]
    assert retry.drain() == 1
    [row], [receipt] = progress_rows(tmp_path), receipts_of(frames)
    assert receipt["pending_row"] == frame["pending_row"]
    assert receipt["row_address"] == projection_fields(row)["row_address"]
    assert receipt["stored_history_id"] == f"progress:{retry.resolve_pending(tmp_path, frame['pending_row']).seq}"


@pytest.mark.parametrize("carrier", ["conversation", "inline", "unproved"])
def test_direct_progress_reply_keeps_proven_author_through_held_write(tmp_path, monkeypatch, carrier):
    from queue import Queue

    from ouroboros.agent import OuroborosAgent
    from ouroboros.chat_references import LINEAGE_UNREAD_AUTHOR, reply_target, resolve_reply
    from ouroboros.gateway.history import _collect_progress_rows
    from ouroboros.loop_messages import _emit_round_progress
    from supervisor import conversation_lane, events_chat_delivery, log_addressing, queue, worker_chat_lane
    from supervisor.active_activity import get_direct_activity_registry

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch, "WAL")
    frames, _events = live(tmp_path, monkeypatch)
    task = worker_chat_lane._seed_task(1, "Check the trail", None, None, None)
    task.update(drive_root=tmp_path, id="trail-turn")
    conversation_lane.stamp_conversation_seed(task, "opening", quiet=False, reply_expected=True, census={})
    assert task["root_task_id"] == task["id"] and "delegation_role" not in task
    running = {task["id"]: {"task": task}} if carrier == "conversation" else {}
    monkeypatch.setattr(queue, "RUNNING", running)
    monkeypatch.setattr(queue, "PENDING", [])
    monkeypatch.setattr(log_addressing, "_TASK_ENDPOINTS", {})
    inner = Queue()
    actor = SimpleNamespace(_event_queue=log_addressing.task_event_queue(inner, task), _current_chat_id=1,
                            _current_task_id=task["id"], _busy=True, _accepting_owner_messages=True)
    activities = get_direct_activity_registry()
    if carrier == "inline":
        activities.register(task["id"], chat_id=1, actor=actor)
    host = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING=running, send_with_budget=bus.send_with_budget,
                           append_jsonl=utils.append_jsonl)
    try:
        def emit(text, **facts):
            assert OuroborosAgent._emit_progress(actor, text, _progress_meta_override={}, **facts)

        _emit_round_progress("The trail marker is in place.", {}, emit, {"reasoning_notes": []})
        event = inner.get_nowait()
        assert event["_is_direct_chat"] is True and "delegation_role" not in event["progress_meta"]
        with pinned(tmp_path, writer=True):
            assert events_chat_delivery._handle_send_message(event, host)
            [frame] = frames
            assert frame["role"] == "assistant" and frame["narration"] is True and "row_address" not in frame
            assert retry.resolve_pending(tmp_path, frame["pending_row"]) is None
    finally:
        if carrier == "inline":
            activities.unregister(task["id"])

    assert retry.drain() == 1
    [receipt] = receipts_of(frames)
    [saved] = progress_rows(tmp_path)
    history, _ = _collect_progress_rows(tmp_path / "logs" / "progress.jsonl", tmp_path / "archive", 1,
                                       lambda *_: True, selected_entries=[saved])
    ref = resolve_reply(tmp_path, receipt["row_address"])
    assert receipt["row_address"] == history[0]["row_address"] == ref["address"]
    assert (frame.get("reply_author_label", "Ouroboros"), receipt["reply_author_label"],
            history[0]["reply_author_label"], ref["author_label"]) == ("Ouroboros",) * 4
    assert ref["author_default"] is receipt["reply_author_default"] is history[0]["reply_author_default"] is True
    source = reply_target(tmp_path, ref, with_source=True)
    expected = "Ouroboros (task trail-turn)" if carrier != "unproved" else LINEAGE_UNREAD_AUTHOR
    assert source["author"] == expected and source["text"] == frame["content"] and source["source_available"] is True
    assert saved.get("delegation_role") == ("root" if carrier != "unproved" else None)


@pytest.mark.parametrize("contended", [False, True], ids=["saved", "held"])
@pytest.mark.parametrize("socket_accepts_chat", [True, False], ids=["chat-and-log", "log-only"])
def test_production_log_sink_reports_only_a_progress_log_with_a_socket_companion(
        tmp_path, monkeypatch, contended, socket_accepts_chat):
    from ouroboros.host_notice import phrase
    from ouroboros.task_results import STATUS_RUNNING, write_task_result
    from supervisor.log_addressing import make_server_log_sink
    from supervisor.owner_pause_control import _announce_finishing_reviews

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch, "WAL")
    frames, events = live(tmp_path, monkeypatch)
    transport = bus.get_bridge()

    def broadcast(frame):
        if frame["type"] == "chat" and not socket_accepts_chat:
            return False
        frames.append(frame)
        return True

    monkeypatch.setattr(transport, "_broadcast_fn", broadcast)
    utils.set_log_sink(make_server_log_sink(transport, tmp_path, running={}))
    write_task_result(tmp_path, "work-1", STATUS_RUNNING, chat_id=1)
    frames.clear()  # the task store's setup is not the owner-pause producer
    with pinned(tmp_path, writer=True) if contended else contextlib.nullcontext():
        _announce_finishing_reviews(tmp_path, "work-1", [], ["review-1"])
        [log] = [frame["data"] for frame in frames if frame["type"] == "log"]
        assert log["type"] == "send_message" and log["is_progress"] is True and log["chat_id"] == 1
        assert log["system_type"] == "owner_pause_notice" and log["task_id"] == "work-1"
        assert ("chat_row_companion" in log) is socket_accepts_chat
        [outgoing] = [payload for kind, payload in events if kind == CHAT_OUTBOUND]
        identity_keys = ("pending_row",) if contended else ("row_address", "stored_history_id")
        assert [log[key] for key in identity_keys] == [outgoing[key] for key in identity_keys]
        assert ("row_address" in log, "stored_history_id" in log, "pending_row" in log) == (not contended, not contended, contended)
        if socket_accepts_chat:
            assert [frame["type"] for frame in frames] == ["chat", "log"]
            chat = frames[0]
            assert log["chat_row_companion"] is True and log["ts"] == chat["ts"]
            assert log["content"] == chat["content"] and chat["role"] == "system" and chat["is_progress"] is True
            assert [log[key] for key in identity_keys] == [chat[key] for key in identity_keys]
        else:
            assert [frame["type"] for frame in frames] == ["log"]
        assert len(progress_rows(tmp_path)) == (0 if contended else 1)
    assert retry.drain() == int(contended)
    [saved] = [row for row in progress_rows(tmp_path) if row.get("task_id") == "work-1"]
    assert "chat_row_companion" not in saved and len([frame for frame in frames if frame["type"] == "log"]) == 1
    assert len([payload for kind, payload in events if kind == CHAT_OUTBOUND]) == 1
    identity = receipts_of(frames)[0] if contended else log
    if contended:
        assert identity["pending_row"] == log["pending_row"]
    [entry] = ds.rows_by_identity(tmp_path, 1, saved["ts"], stream="progress")
    assert identity["stored_history_id"] == f"progress:{entry.seq}"
    assert identity["row_address"] == projection_fields(saved)["row_address"]

    frames.clear()
    ds.append(tmp_path, "progress", {**saved, "ts": TS, "text": "Log only"})
    assert [frame["type"] for frame in frames] == ["log"] and "chat_row_companion" not in frames[0]["data"]
    frames.clear()
    text, said = phrase("pause_owner", "A saved pause notice.")
    bus.send_with_budget(1, text, ts=TS, role="system", system_type="task_pause_notice", require_write=True,
                         progress_meta={"card_row": "timeline", "card_row_id": "pause:work-1:episode", **said})
    assert not any(frame["type"] == "log" for frame in frames)  # a chat append is not a progress log


@pytest.mark.parametrize("contended", [False, True], ids=["saved", "held"])
def test_a_rerouted_progress_log_keeps_its_own_timeline_row(tmp_path, monkeypatch, contended):
    from starlette.routing import Route

    from ouroboros import projects_registry as projects
    from ouroboros.gateway.history import make_chat_history_endpoint
    from supervisor.log_addressing import make_server_log_sink
    from tests._task_file_http import task_file_client

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch, "WAL")
    project = projects.create_project(tmp_path, "trail", name="Trail")
    other = projects.create_project(tmp_path, "other-trail", name="Other trail")
    room, task_id, words = project["chat_id"], "trail-task", "Inspect the trail marker."
    frames, events = live(tmp_path, monkeypatch)
    transport = bus.get_bridge()
    utils.set_log_sink(make_server_log_sink(transport, tmp_path, running={}))

    def broadcast(frame):
        frames.append(frame)
        if frame["type"] == "chat":
            assert frame["chat_id"] == 1
            # The synchronous log still uses the normal sink's current binding, even after Chat was admitted.
            projects.bind_task_to_project(tmp_path, task_id, project["id"], origin={"absent": "system"})
        return True

    monkeypatch.setattr(transport, "_broadcast_fn", broadcast)
    with pinned(tmp_path, writer=True) if contended else contextlib.nullcontext():
        bus.send_with_budget(1, words, ts=TS, task_id=task_id, is_progress=True, narration=True,
                             progress_meta={"row_address": "unconfirmed", "stored_history_id": "progress:999"})
    [chat] = [frame for frame in frames if frame["type"] == "chat"]
    [log] = [frame for frame in frames if frame["type"] == "log" and frame["data"].get("type") == "send_message"]
    assert chat["chat_id"] == 1 and log["chat_id"] == log["data"]["chat_id"] == room
    assert log["project_thread"] is True and "chat_row_companion" not in log["data"]
    assert log["data"]["content"] == chat["content"] == words
    assert sum(topic == CHAT_OUTBOUND for topic, _payload in events) == 1
    assert retry.drain() == int(contended)
    with task_file_client(tmp_path) as client:
        client.app.router.routes.extend([
            Route("/api/chat/history", make_chat_history_endpoint(tmp_path)),
            Route("/api/chat/receipts", chat_receipts.make_chat_receipts_endpoint(tmp_path)),
        ])
        history = client.get("/api/chat/history", params={"chat_id": room})
        assert history.status_code == 200
        [saved] = [row for row in history.json()["messages"] if row.get("task_id") == task_id]
        if contended:
            pending = log["data"]["pending_row"]
            assert pending == chat["pending_row"] and pending.startswith(f"pending:progress:1@{TS}#")
            assert all(not ({"row_address", "stored_history_id"} & view.keys()) for view in (chat, log["data"]))
            [live_receipt] = receipts_of(frames)
            assert live_receipt["chat_id"] == 1 and "also_rooms" not in live_receipt
            got = client.get("/api/chat/receipts", params={"chat_id": room, "pending": pending})
            assert got.status_code == 200
            [identity] = got.json()["receipts"]
            assert identity == live_receipt and identity["pending_row"] == pending
            foreign = client.get("/api/chat/receipts", params={"chat_id": other["chat_id"], "pending": pending})
            assert foreign.status_code == 200 and foreign.json()["receipts"] == []
        else:
            identity = log["data"]
            assert identity["row_address"] == chat["row_address"] and identity["stored_history_id"] == chat["stored_history_id"]
        assert identity["row_address"] == saved["row_address"] and identity["row_address"].startswith(f"row:1@{TS}#")
        assert identity["stored_history_id"] == saved["history_id"]


@pytest.mark.parametrize("after_socket", [False, True], ids=["before-send", "after-effect"])
def test_a_withdrawal_does_not_turn_a_pending_socket_delivery_into_a_log_only_send(tmp_path, monkeypatch, after_socket):
    from ouroboros import task_activity_facts
    from supervisor.log_addressing import make_server_log_sink

    seed(tmp_path, monkeypatch, "WAL")
    frames, events = live(tmp_path, monkeypatch)
    transport, stopped = bus.get_bridge(), False
    utils.set_log_sink(make_server_log_sink(transport, tmp_path, running={}))

    def after_write(*_args, **_kwargs):
        nonlocal stopped
        stopped = not after_socket

    def broadcast(frame):
        nonlocal stopped
        frames.append(frame)
        if frame["type"] == "chat":
            stopped = True
        return True

    monkeypatch.setattr(task_activity_facts, "record_narration", after_write)
    monkeypatch.setattr(transport, "_broadcast_fn", broadcast)
    result = bus.send_with_budget(1, "A step before withdrawal", is_progress=True, ts=TS, may_send=lambda: not stopped)
    [saved] = progress_rows(tmp_path)
    if not after_socket:
        assert result is False and not frames and not events
        return
    assert result == {"chat_id": 1} and [frame["type"] for frame in frames] == ["chat", "log"]
    assert [topic for topic, _ in events] == [CHAT_OUTBOUND]
    assert frames[1]["data"]["chat_row_companion"] is True
    assert frames[0]["row_address"] == frames[1]["data"]["row_address"] == projection_fields(saved)["row_address"]


@pytest.mark.parametrize(("named_alias", "quote"), [
    (False, None), (True, None), (False, "row"), (False, "excerpt"),
    (False, "notice"), (False, "notice-unreadable"),
], ids=["different-id", "same-id-different-row", "whole-reply", "excerpt-reply", "notice", "notice-unreadable"])
def test_unnamed_skill_inject_late_receipt_names_its_actual_dequeue(tmp_path, monkeypatch, named_alias, quote):
    """Use the real granted inject and supervisor dequeue (which mints the id). The dispatch boundary is observed
    once; retry writes only its dialogue row. An older record of the same words/time cannot prove this bubble."""
    import server
    from starlette.testclient import TestClient

    from ouroboros import chat_references, host_notice, projects_registry
    from ouroboros.gateway.host_service import create_host_service_app
    from tests._host_service_shared import _seed_token

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch, "WAL")
    frames, events = live(tmp_path, monkeypatch)
    transport = bus.get_bridge()
    _seed_token(tmp_path, skill="synthetic", permissions=["inject_chat"])
    app = create_host_service_app(tmp_path, bridge_getter=lambda: transport)
    notice = quote in ("notice", "notice-unreadable")
    words, room = "A message from a test skill", 1 if notice else 42
    payload = {"text": words, "chat_id": room, "user_id": 7}
    if quote:
        body = "Opening clue. " + "Some context. " * 16 + "Tail outside the preview."
        source = {"chat_id": room, "direction": "out", "ts": "2026-12-20T09:59:00+00:00", "text": body}
        if notice:
            target = projects_registry.create_project(tmp_path, "target", name="Target")["chat_id"]
            unrelated = projects_registry.create_project(tmp_path, "unrelated", name="Unrelated")["chat_id"]
            source.update(chat_id=target, direction="system", role="system", type="project_notice",
                          system_type="project_notice", source="synthetic", client_message_id="project-notice:synthetic",
                          text=host_notice.project_notice_receipt("synthetic"), agent_note_text=body)
        if quote == "excerpt":
            source["attachments"] = [{"name": "Only the recipient sees this.txt"}]
        payload["reply_to"] = projection_fields(ds.append(tmp_path, "chat", source).row)["row_address"]
        if quote == "excerpt":
            payload["reply_excerpt"] = {"text": "Opening clue.", "start_utf16": 0}
    response = TestClient(app).post("/chat/inject", headers={"X-Skill-Token": "token"},
                                    json=payload)
    assert response.status_code == 202 and response.json() == {"ok": True, "status": "queued"}
    [update] = transport.get_updates(0, timeout=0)
    assert update["message"]["_authenticated_inject"] is True and "client_message_id" not in update["message"]
    if quote == "excerpt":
        captured = update["message"]["accepted_reply"]
        assert captured["text"] == body and captured["attachments"] == source["attachments"] and "source_author" in captured
    routed = []
    monkeypatch.setattr(server, "utc_now_iso", lambda: TS)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_route_owner_message", lambda _bridge, _ctx, payload: routed.append(payload))
    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 1})
    def unavailable(_root, address):
        assert address == payload["reply_to"]  # the read-only public preview asks for the exact original
        raise store.StoreBusy("notice source unavailable", reason="contention")

    with pinned(tmp_path, writer=True), monkeypatch.context() as reads:
        if quote == "notice-unreadable":
            reads.setattr(chat_references, "resolve_row", unavailable)
        assert server._handle_bridge_update_batch(transport, [update], 0, ctx, [0]) == update["update_id"] + 1
        [bubble] = frames
        assert bubble["client_message_id"].startswith("host-") and bubble["content"] == words
        pending = bubble["pending_row"]
        assert pending.startswith(f"pending:chat:{room}@{TS}#")
        assert not {"row_address", "stored_history_id", "room_revisions"} & bubble.keys()
        assert (bubble["chat_id"], bubble.get("also_rooms", [])) == (room, [target] if notice else [])
        if quote:
            reply = bubble["reply_to"]
            assert reply["address"] == payload["reply_to"]
            if quote == "notice-unreadable":
                assert reply["unresolved"] is True and reply["snippet"] == ""
            else:
                assert not reply.get("unresolved") and reply["snippet"].startswith("Opening clue.")
            if notice:
                assert reply["author_label"] == 'Program "synthetic" (host-signed skill)'
                assert reply["project_notice"] is True and source["text"] not in repr(reply)
            assert reply.get("excerpt") == payload.get("reply_excerpt")
            assert not {"text", "attachments", "source_author"} & reply.keys()
            assert "Tail outside the preview." not in repr(reply)
            assert "Only the recipient sees this.txt" not in repr(bubble)
        else:
            assert "reply_to" not in bubble
        assert routed[0]["origin_unkept"] is True
        assert retry.resolve_pending(tmp_path, pending) is None
    earlier = ds.append(tmp_path, "chat", {"chat_id": room, "user_id": 99, "direction": "in", "ts": TS,
                                          "client_message_id": bubble["client_message_id"] if named_alias else "older",
                                          "source": "skill:another-test", "text": words})
    assert retry.resolve_pending(tmp_path, pending) is None
    assert retry.drain() == 1 and len(routed) == 1 and events == [] and list(ds.pending_dispatches(tmp_path)) == []
    found = retry.resolve_pending(tmp_path, pending)
    if named_alias:
        assert found is None and frames == [bubble]  # same-name fallback returned the older row; it proved nothing
    else:
        [receipt] = receipts_of(frames)
        assert found.seq != earlier.seq and found.row["source"] == "skill:synthetic"
        assert found.row["client_message_id"] == bubble["client_message_id"] and found.row["dequeued_inject"] is True
        assert receipt["pending_row"] == pending and receipt["row_address"] == projection_fields(found.row)["row_address"]
        assert "reply_to" not in receipt
        if notice:
            assert found.row["reply_to"]["snippet"] == source["text"]  # neutral on disk for older readers
            public = projection_fields(found.row, tmp_path)["reply_to"]
            assert public["chars"] == len(body) and public["snippet"].startswith("Opening clue.")
            if quote == "notice":
                assert bubble["reply_to"] == public
            # An inbound row does not advance unread, so its socket receipt keeps just the written chat.
            # The pending frame showed both rooms, and each can look up its saved address without guessing.
            assert receipt["chat_id"] == 1 and "also_rooms" not in receipt
            assert chat_receipts.saved_receipts(tmp_path, 1, [pending]) == [receipt]
            assert chat_receipts.saved_receipts(tmp_path, target, [pending]) == [receipt]
            assert chat_receipts.saved_receipts(tmp_path, unrelated, [pending]) == []
        else:
            assert bubble.get("reply_to") == found.row.get("reply_to")


def test_photo_video_document_links_and_card_rows_name_themselves_and_the_card_learns_its_address(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    frames, events = live(tmp_path, monkeypatch)
    card = card_store.write_card(tmp_path, chat_id=1, task_id="", title="Pick", fallback_text="A or B",
                                 kind="components", body={"components": [ACTION]})
    transport = bus.get_bridge()
    with pinned(tmp_path):
        transport.send_photo(1, b"\x89PNG\r\n\x1a\nsynthetic", caption="A photo")
        transport.send_video(1, b"synthetic video", caption="A clip")
        transport.send_document(1, b"synthetic notes", filename="notes.txt", caption="Notes")
        transport.send_links(1, [{"label": "Docs", "url": "https://example.com/docs"}], title="Read this")
        card_delivery.send_card(transport, card, 1, task_id="", interactive=False)
        transport.send_routing_ack(1, client_message_id="m-1", action="needs_target", status="needs_manual_target",
                                   options=[{"label": "Alpha"}, {"label": "Beta"}])
    kinds = ("photo", "video", "document", "links", "card")
    shown = [frame for frame in frames if frame["type"] in kinds]
    keys = [frame["pending_row"] for frame in shown]
    assert [frame["type"] for frame in shown] == list(kinds) and len(set(keys)) == 5
    assert not any({"row_address", "stored_history_id"} & frame.keys() for frame in shown)
    events_of = dict(events)
    assert [events_of[kind]["pending_row"] for kind in (CHAT_PHOTO, CHAT_VIDEO, CHAT_DOCUMENT, CHAT_LINKS)] == keys[:4]
    for frame, topic, fields in zip(shown, (CHAT_PHOTO, CHAT_VIDEO, CHAT_DOCUMENT, CHAT_LINKS), (
        ("caption", "image_base64", "mime"),
        ("caption", "video_base64", "mime"),
        ("caption", "file_base64", "mime", "filename", "download_url", "download_url_compat", "file_ref"),
        ("title", "actions"),
    )):
        carrier = {"chat_id", "task_id", "ts", "pending_row", *fields}
        assert events_of[topic].keys() == carrier | {"transport", "message_origin"}
        assert {key: events_of[topic][key] for key in carrier} == {key: frame[key] for key in carrier}
    card_outbound, picker_outbound = [payload for kind, payload in events if kind == CHAT_OUTBOUND]
    assert card_outbound["pending_row"] == keys[4] and "pending_row" not in events_of[CHAT_CARD]
    picker_key = picker_outbound["pending_row"]  # its connectors' copy names it; the window draws its own card
    assert retry.drain() == 6
    receipts = receipts_of(frames)
    assert [receipt["pending_row"] for receipt in receipts] == keys  # the picker's list is no message of its own
    stored = {row.get("type"): row for row in chat_rows(tmp_path)}
    for receipt, kind in zip(receipts, kinds):
        assert receipt["row_address"] == projection_fields(stored[kind])["row_address"]
    assert card_store.publication_address(tmp_path, card_store.load_card(tmp_path, card["card_id"])) == receipts[4]["row_address"]
    assert retry.resolve_pending(tmp_path, picker_key).row["type"] == "routing_options"


def test_immediately_saved_media_frames_name_their_exact_history_rows(tmp_path, monkeypatch):
    from starlette.routing import Route

    from ouroboros.gateway.history import make_chat_history_endpoint
    from tests._task_file_http import task_file_client

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch)
    frames, events = live(tmp_path, monkeypatch)
    monkeypatch.setattr(bus, "utc_now_iso", lambda: TS)
    transport = bus.get_bridge()
    caption = "Lantern, rotating slowly."
    transport.send_photo(1, b"synthetic photo", caption=caption)
    transport.send_video(1, b"mpeg", caption=caption, mime="video/mpeg")
    transport.send_document(1, b"synthetic notes", filename="notes.txt", caption=caption)

    assert [frame["type"] for frame in frames] == ["photo", "video", "document"]
    assert [topic for topic, _ in events] == [CHAT_PHOTO, CHAT_VIDEO, CHAT_DOCUMENT]
    with task_file_client(tmp_path) as client:
        client.app.router.routes.append(Route("/api/chat/history", make_chat_history_endpoint(tmp_path)))
        history = client.get("/api/chat/history", params={"chat_id": 1})
    assert history.status_code == 200
    rows = {row.get("msg_type"): row for row in history.json()["messages"]}
    for frame, (_, event) in zip(frames, events, strict=True):
        row = rows[frame["type"]]
        assert row["caption"] == caption and row["ts"] == TS
        assert frame["stored_history_id"] == row["history_id"]
        assert frame["row_address"] == row["row_address"] == event["row_address"]
        assert "pending_row" not in frame and "stored_history_id" not in event
    # History may arrive with just the caption before the only frame that carries the video bytes.
    video = frames[1]
    assert video["video_base64"] == "bXBlZw==" and not video.get("download_url")
    assert not rows["video"]["download_url"] and "video_base64" not in rows["video"]


def test_a_pending_name_is_exact_and_its_reader_never_guesses(tmp_path, monkeypatch):
    seed(tmp_path, monkeypatch)
    row = {"chat_id": 1, "ts": TS, "direction": "out", "text": "Held words"}
    key = retry.pending_key("chat", row)
    digest = key.rsplit("#", 1)[1]
    assert retry.parse_pending(key) == ("chat", 1, TS, digest) and len(digest) == 64
    # Neither the attempt that wrote it nor the in-transaction revision stamp is its identity; its words are.
    assert retry.pending_key("chat", {**row, "reply_attempt": 2, "room_revisions": {"1": 3}}) == key
    assert retry.pending_key("chat", {**row, "text": "Other words"}) != key
    assert retry.pending_key("progress", row) == key.replace(":chat:", ":progress:", 1)
    # Nothing is named that its reader could not find at the row's own slot.
    for unnamed in ({k: v for k, v in row.items() if k != "chat_id"}, {**row, "ts": ""}, {**row, "ts": "a\nb"}):
        assert retry.pending_key("chat", unnamed) == ""
    assert retry.pending_key("quiz", row) == ""
    # A row the append answers by more than that identity has no name one digest could keep; nor has a hidden one.
    for unnamed in ({**row, "delivery_id": "final:t:1"}, {**row, "direction": "in", "client_message_id": "c-1"},
                    {**row, "type": "project_notice", "client_message_id": "project-notice:x"}, {**row, "chat_id": -5},
                    {**row, "chat_id": 2**63}, {**row, "ts": "t" * 300}):
        assert retry.pending_key("chat", unnamed) == ""
    assert retry.pending_key("chat", {**row, "client_message_id": "out-1"}).startswith("pending:chat:1@")
    widest = key.replace(":1@", f":{2**63 - 1}@")
    assert retry.parse_pending(widest)[1] == 2**63 - 1
    for bad in ("", "row:1@t#" + "a" * 12, key.upper(), key[:-1], key + "0", key.replace(":chat:", ":quiz:"),
                key.replace(":1@", ":01@"), key.replace(TS, TS + "\n"), key.replace(":1@", ":-1@"),
                key.replace(":1@", f":{2**63}@"), key.replace(TS, "t" * 200), None, 7):
        with pytest.raises(ValueError):
            retry.resolve_pending(tmp_path, bad)
    assert retry.resolve_pending(tmp_path, key) is None  # not saved
    first = ds.append(tmp_path, "chat", row)
    ds.append(tmp_path, "chat", {**row, "reply_attempt": 2})  # an equal row written again, not idempotently
    assert retry.resolve_pending(tmp_path, key).seq == first.seq  # the earliest: the row the idempotent append answers
    with exclusive(tmp_path), store.acquisition_budget(0), pytest.raises(store.StoreBusy):
        retry.resolve_pending(tmp_path, key)  # a busy store is never "not saved"


def test_the_receipts_read_answers_exact_saved_names_its_room_shows_and_changes_nothing(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch)
    frames, _events = live(tmp_path, monkeypatch)
    with pinned(tmp_path):
        bus.send_with_budget(1, "Held words", ts=TS)
        bus.send_with_budget(1, "Working", is_progress=True, ts=TS)
    keys = [frame["pending_row"] for frame in frames]
    app = Starlette(routes=[Route("/api/chat/receipts", chat_receipts.make_chat_receipts_endpoint(tmp_path))])
    client = TestClient(app)

    def read(room, names):
        return client.get("/api/chat/receipts", params=[("chat_id", room), *(("pending", name) for name in names)])

    assert read("1", keys).json() == {"receipts": []}  # still held: no answer, never a guess
    assert retry.drain() == 2
    announced = receipts_of(frames)
    before = files(tmp_path)
    got = read("1", [*keys, keys[0]])  # a repeated name is one name
    assert got.status_code == 200 and got.json() == {"receipts": announced}
    assert read("2", keys).json() == {"receipts": []}  # a room that does not show these rows
    assert files(tmp_path) == before  # the read wrote nothing and marked nothing read
    app.state.served_ui = SimpleNamespace(serving_profile_scope=lambda: "profile-a")
    assert read("1", keys[1:]).json() == {"receipts": announced[1:], "profile_scope": "profile-a"}
    unknown = [f"pending:chat:1@{TS}#{n:064x}" for n in range(chat_receipts.MAX_KEYS + 1)]
    assert read("1", unknown[:-1]).json() == {"receipts": [], "profile_scope": "profile-a"}
    for room, names in (("", keys), ("0", keys), ("01", keys), ("1x", keys), (str(2**53), keys), ("1", []),
                        ("1", unknown), ("1", [*keys, "row:1@x#" + "a" * 12]),
                        ("1", [keys[0].replace(":1@", f":{2**63}@")]), ("1", [keys[0].replace(":1@", f":{10**30}@")]),
                        ("1", [keys[0].replace(":1@", ":-7@")]), ("1", [keys[0].replace(TS, "t" * 300)])):
        refused = read(room, names)
        assert refused.status_code == 400 and refused.json()["reason_code"] == "invalid_receipts_request"

    def busy(*_args):
        raise store.StoreBusy("held by a writer", reason="contention")

    monkeypatch.setattr(chat_receipts, "saved_receipts", busy)
    unavailable = read("1", keys)
    assert unavailable.status_code == 503 and unavailable.json()["reason_code"] == "history_source_unavailable"


def test_only_a_named_row_of_the_servers_root_is_announced(tmp_path, monkeypatch):
    """A writer that shows no frame names nothing; a worker (no bus of this root) announces nothing; a row evicted
    before its write is never announced; a receipt that fails never stops the retry."""
    seed(tmp_path, monkeypatch)
    frames, events = live(tmp_path, monkeypatch)
    row = {"chat_id": 1, "ts": TS, "direction": "out", "text": "Held"}
    assert retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "free"})[1] == {}  # written: no name
    with pinned(tmp_path):
        assert ds.append_quietly(tmp_path, "chat", row) is None
        written, held = retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "named"})
    assert written is None and held == {"pending_row": retry.pending_key("chat", {**row, "ts": "named"})}
    assert retry.drain() == 2 and [receipt["pending_row"] for receipt in receipts_of(frames)] == [held["pending_row"]]

    with pinned(tmp_path):
        retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "worker"})
    with monkeypatch.context() as worker:
        worker.setattr(bus, "DATA_DIR", None)
        assert retry.drain() == 1 and len(frames) == 1

    monkeypatch.setattr(retry, "MAX_ROWS", 1)
    with pinned(tmp_path):
        retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "evicted"})
        retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "kept"})
    assert retry.drain() == 1 and receipts_of(frames)[-1]["ts"] == "kept" and len(frames) == 2
    assert not retry._announced and not retry._holders  # a name never outlives its held row

    def failing(*_args):
        raise RuntimeError("synthetic receipt failure")

    monkeypatch.setattr(chat_receipts, "announce", failing)
    with pinned(tmp_path):
        retry.held_write(ds.append_quietly, tmp_path, "chat", {**row, "ts": "failing"})
    assert retry.drain() == 1 and retry.snapshot()["rows"] == 0 and not retry._announced and not retry._holders
    assert any(saved.get("ts") == "failing" for saved in chat_rows(tmp_path)) and events == []


def test_rows_history_shows_as_no_message_of_their_own_get_no_receipt(tmp_path):
    words = {"chat_id": 1, "ts": TS, "direction": "out", "text": "Words", "task_id": "t-1"}
    carrier = {**words, "card_row": "reviews", "card_row_id": "merge-receipt:m-1"}
    picker = {**words, "type": "routing_options"}
    for row in (carrier, picker):
        assert chat_receipts.receipt(tmp_path, SimpleNamespace(stream="chat", seq=7, row=row), "k") is None
    got = chat_receipts.receipt(tmp_path, SimpleNamespace(stream="chat", seq=9, row=words), "k")
    assert got == {"type": "chat_row_saved", "pending_row": "k", "chat_id": 1, "ts": TS, "task_id": "t-1",
                   "stored_history_id": "chat:9", "row_address": projection_fields(words)["row_address"],
                   "reply_author_label": projection_fields(words)["reply_author_label"],
                   **({"reply_author_default": True} if projection_fields(words).get("reply_author_default") else {})}


def test_a_held_system_row_work_row_and_reply_name_themselves_and_take_addresses_a_reply_resolves(tmp_path, monkeypatch):
    """A System row, a work's own row (``card_row``) and Ouroboros's held answer quoting the owner: each frame names its
    row and still shows what it shows (the answer its Reply's target), and each receipt's address is one a Reply to
    that message resolves (``chat_references.resolve_reply``, the acceptance's reader) to these words."""
    from ouroboros.chat_references import resolve_reply

    seed(tmp_path, monkeypatch)
    frames, _events = live(tmp_path, monkeypatch)
    asked = ds.append(tmp_path, "chat", {"chat_id": 1, "ts": "2026-12-20T09:59:00+00:00", "direction": "in",
                                         "text": "Which one?", "client_message_id": "owner-1"})
    question = projection_fields(asked.row)["row_address"]
    with pinned(tmp_path):
        bus.send_with_budget(1, "Storage is busy", ts=TS, role="system", system_type="startup_notice")
        bus.send_with_budget(1, "Step one is done", ts=TS, is_progress=True, task_id="work-1", role="system",
                             system_type="host_progress",
                             progress_meta={"card_row": "timeline", "card_row_id": "step-1", "narration": False})
        bus.send_with_budget(1, "This one", ts=TS, progress_meta={"reply_to": resolve_reply(tmp_path, question)})
    system, step, answer = frames
    assert [frame["pending_row"].split(":", 2)[1] for frame in frames] == ["chat", "progress", "chat"]
    assert step["card_row"] == "timeline" and answer["reply_to"]["address"] == question
    assert not any("row_address" in frame or "stored_history_id" in frame for frame in frames)
    assert retry.drain() == 3
    receipts = receipts_of(frames)
    assert [receipt["pending_row"] for receipt in receipts] == [frame["pending_row"] for frame in (system, step, answer)]
    for receipt, words in zip(receipts, ("Storage is busy", "Step one is done", "This one")):
        target = resolve_reply(tmp_path, receipt["row_address"])
        assert not target.get("unresolved") and target["address"] == receipt["row_address"]
        assert target["snippet"] == words and target["ts"] == TS
    assert retry.resolve_pending(tmp_path, answer["pending_row"]).row["reply_to"]["address"] == question


def test_receipts_follow_the_rooms_history_shows_a_mirrored_or_hidden_row_in(tmp_path, monkeypatch):
    """Work speech written in Main is also its Project's (a mirror): the receipt names that room and the read answers
    in both rooms, nowhere else. A row of the hidden partition (chat 0) is in no room history reads: no answer."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import projects_registry as registry

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch)
    alpha = registry.create_project(tmp_path, "alpha", name="Alpha")["chat_id"]
    other = registry.create_project(tmp_path, "other", name="Other")["chat_id"]
    registry.bind_task_to_project(tmp_path, "work", "alpha", alpha, origin={"absent": "system"})
    frames, _events = live(tmp_path, monkeypatch)
    revisions = {room: (ds.room(tmp_path, room) or {}).get("revision", 0) for room in (1, alpha, other)}
    with pinned(tmp_path):
        bus.send_with_budget(1, "Heads-up from Alpha", ts=TS, task_id="work", system_type="main_notice")
        bus.send_with_budget(0, "Hidden words", ts=TS)
        assert {room: (ds.room(tmp_path, room) or {}).get("revision", 0) for room in revisions} == revisions
    mirror_frame, hidden_frame = frames
    assert mirror_frame["chat_id"] == 1 and mirror_frame["also_rooms"] == [alpha]
    assert (mirror_frame["project_id"], mirror_frame["project_name"]) == ("alpha", "Alpha")
    assert not {"room_revisions", "row_address", "stored_history_id"} & mirror_frame.keys()
    assert "also_rooms" not in hidden_frame
    mirrored, hidden = (frame["pending_row"] for frame in frames)
    assert mirrored.startswith(f"pending:chat:1@{TS}#") and hidden.startswith(f"pending:chat:0@{TS}#")
    assert retry.drain() == 2
    by_name = {receipt["pending_row"]: receipt for receipt in receipts_of(frames)}
    assert by_name[mirrored]["also_rooms"] == [alpha] and by_name[hidden]["chat_id"] == 0
    assert by_name[mirrored]["room_revisions"] == {str(room): revisions[room] + 1 for room in (1, alpha)}
    assert (ds.room(tmp_path, other) or {}).get("revision", 0) == revisions[other]
    client = TestClient(Starlette(routes=[
        Route("/api/chat/receipts", chat_receipts.make_chat_receipts_endpoint(tmp_path))]))

    def read(room):
        got = client.get("/api/chat/receipts", params=[("chat_id", str(room)), ("pending", mirrored), ("pending", hidden)])
        assert got.status_code == 200
        return [receipt["pending_row"] for receipt in got.json()["receipts"]]

    assert read(1) == [mirrored] and read(alpha) == [mirrored] and read(other) == []


def test_receipts_only_resolve_legacy_origins_when_an_exact_row_needs_them(tmp_path, monkeypatch):
    from ouroboros import project_dialogue, projects_registry
    from tests._bindings import save_bindings

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch, "WAL")
    chat = projects_registry.create_project(tmp_path, "trail", name="Trail")["chat_id"]

    def owner(words, ts):
        return ds.append(tmp_path, "chat", {"chat_id": 1, "ts": ts, "direction": "in", "text": words}).row

    original = owner("Count the trail markers", "2026-12-20T09:00:00Z")
    other = owner("Condition of the bridge", "2026-12-20T09:10:00Z")
    opening = project_dialogue.build_owner_message_ref(chat_id=1, client_message_id="", ts="", text=original["text"])
    binding = {"project_id": "trail", "project_chat_id": chat, "source_ref": opening, "source_text": original["text"]}
    save_bindings(tmp_path, {"bindings": {"legacy-turn": binding}})
    frames, _events = live(tmp_path, monkeypatch)
    with pinned(tmp_path, writer=True):
        bus.send_with_budget(chat, "Checking the trail", is_progress=True, ts=TS)
    [frame] = frames
    assert retry.drain() == 1

    walks, probe = [], ds.iter_probes

    def count_walk(root, stream, probes, **kwargs):
        if stream == "chat" and ("chat_id", 1) in probes:
            walks.append(root)
        return probe(root, stream, probes, **kwargs)

    monkeypatch.setattr(ds, "iter_probes", count_walk)
    monkeypatch.setattr(projects_registry, "all_task_bindings",
                        lambda *_: pytest.fail("a receipt does not create a history cursor"))
    pending = frame["pending_row"]
    assert chat_receipts.saved_receipts(tmp_path, chat, [pending]) == receipts_of(frames)
    assert not walks  # a checksum-only origin in a different room cannot cost this read a scan

    # Genuine legacy keys still select their one original, never a different owner row in the same source room.
    assert ds.range_coverage(tmp_path, "chat")["imported"]
    origin_key, other_key = (retry.pending_key("chat", row) for row in (original, other))
    found = chat_receipts.saved_receipts(tmp_path, chat, [other_key, pending, origin_key])
    assert [row["pending_row"] for row in found] == [pending, origin_key] and walks == [tmp_path]
    assert found[-1]["row_address"] == projection_fields(original)["row_address"]


def test_a_held_main_notice_without_readable_placement_does_not_guess_a_mirror(tmp_path, monkeypatch):
    from ouroboros import projects_registry, room_appearances

    confirm_first_use(tmp_path)
    seed(tmp_path, monkeypatch)
    alpha = projects_registry.create_project(tmp_path, "alpha", name="Alpha")["chat_id"]
    projects_registry.bind_task_to_project(tmp_path, "work", "alpha", alpha, origin={"absent": "system"})
    frames, _ = live(tmp_path, monkeypatch)

    def unreadable(_root):
        raise store.StoreBusy("placement unavailable", reason="contention")

    with monkeypatch.context() as blocked:
        blocked.setattr(room_appearances, "_rule", unreadable)
        with pinned(tmp_path):
            bus.send_with_budget(1, "Placement pending", ts=TS, task_id="work", system_type="main_notice")
    [frame] = frames
    assert frame["pending_row"] and not {"also_rooms", "project_id", "room_revisions", "row_address"} & frame.keys()
    assert retry.drain() == 1


def test_one_name_held_in_two_roots_is_still_announced_for_the_servers_own(tmp_path, monkeypatch):
    """A name does not carry its root: the same row held for another root first never takes the server's receipt."""
    server, other = tmp_path / "server", tmp_path / "other"
    for root in (server, other):
        root.mkdir()
        seed(root, monkeypatch)
    frames, _events = live(server, monkeypatch)
    row = {"chat_id": 1, "ts": TS, "direction": "out", "text": "Same in two roots"}
    with pinned(other), pinned(server):
        names = [retry.held_write(ds.append_quietly, root, "chat", dict(row))[1]["pending_row"] for root in (other, server)]
    assert names[0] == names[1] and retry.snapshot()["rows"] == 2
    assert retry.drain() == 2 and [receipt["pending_row"] for receipt in receipts_of(frames)] == [names[1]]
    assert not retry._announced and not retry._holders

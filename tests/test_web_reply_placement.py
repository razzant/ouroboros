"""A Telegram owner's turn has a physical chat number. Only a move gives it a Project.

Both transports run in memory. A lane slot holds the dispatched task without starting
a worker or model. The exception for a selected part of a peer letter does not apply.
"""
import asyncio
import json
import re
from contextlib import contextmanager
from copy import deepcopy
from queue import Queue
from types import SimpleNamespace

import httpx
import pytest
from starlette.applications import Starlette
from starlette.routing import WebSocketRoute

import server
from ouroboros import project_admission, server_restart, store, store_binding_index, store_bindings, work_reply
from ouroboros.agent import OuroborosAgent
from ouroboros.agent_startup_checks import persist_early_origin_stub
from ouroboros.chat_uploads import store_upload
from ouroboros.composer_cognition import accepted_web_choices
from ouroboros.conversation_lease import open_root_intake
from ouroboros.dialogue_provenance import run_origin
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.gateway.projects import _prepare_conversion
from ouroboros.gateway.ws import ws_endpoint
from ouroboros.loop_round_limits import _drain_incoming_messages
from ouroboros.owner_held_state import REPLY_RECEIPT
from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT, _mailbox_path, mail_records
from ouroboros.owner_relay import held_owner_messages, owner_row_address, owner_row_source
from ouroboros.project_placement import move_task_to_project
from ouroboros.projects_registry import create_project, project_binding_for_task
from ouroboros.server_routing_context import addressable_roots
from ouroboros.task_results import load_task_result, write_task_result
from skills.telegram import plugin as telegram
from supervisor import message_bus, worker_chat_lane, workers
from tests._bindings import load_bindings, save_bindings
from tests._host_service_shared import _seed_token
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401
from tests._vision_media_fixtures import GEMINI, PDF
from tests._web_chat import _web_bridge
from tests.conversation_carrier_support import dispatched_tasks, isolate_lane_pool


def _open_turn(root, phone, monkeypatch):
    save_owner({"OUROBOROS_MODEL": GEMINI, "OPENROUTER_API_KEY": "sk-or-test-synthetic"})
    rooms = {pid: create_project(root, pid, name=pid.title())["chat_id"] for pid in ("garden", "harbor")}
    chat = rooms[phone] if phone else 777001
    assert (chat in rooms.values()) == bool(phone)
    bridge, frames = _web_bridge(root, monkeypatch)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_kw: None)
    first, spare = isolate_lane_pool(monkeypatch, root, spares=2, event_q=Queue())
    monkeypatch.setattr(server_restart, "_AGENT_RESTART", {})
    state = {"owner_id": 1, "owner_chat_id": 1, "owner_external_id": chat, "owner_external_chat_id": chat}
    ctx = SimpleNamespace(DRIVE_ROOT=root, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          load_state=lambda: state, update_state=lambda change: change(state),
                          handle_chat_direct=worker_chat_lane.handle_chat_direct)
    monkeypatch.setattr(message_bus, "load_state", ctx.load_state)

    # Enter after pairing. Route the bundled skill's POST to the host's in-process ASGI app.
    _seed_token(root, skill="telegram", permissions=["inject_chat"], bundled=True)
    app = create_host_service_app(root, bridge_getter=lambda: bridge)
    folder = root / "state" / "skills" / "telegram"
    telegram.merge_settings(folder, {"TELEGRAM_CHAT_ID": str(chat)})

    async def post(_api, path, payload):
        assert path == "/chat/inject"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://fixture.invalid") as client:
            response = await client.post(path, json=payload, headers={"X-Skill-Token": "token"})
        assert response.status_code == 202, response.text
        return response.status_code, response.json()

    monkeypatch.setattr(telegram, "_host_post", post)
    update = {"message": {"message_id": 8, "chat": {"id": chat, "type": "private"},
                          "from": {"id": chat, "first_name": "Sam"}, "text": "Check the planting dates."}}
    asyncio.run(telegram._handle_owner_message(SimpleNamespace(get_state_dir=lambda: folder),
                                              SimpleNamespace(bot_id="123"), update, 8, "full_access", "en"))
    server._process_bridge_updates(bridge, 0, ctx, timeout=0)
    [packet] = dispatched_tasks(first)
    task = deepcopy(packet)  # preparation in the worker cannot edit the supervisor's copy
    actor = SimpleNamespace(env=SimpleNamespace(drive_root=root))
    worker_chat_lane.prepare_conversation_task(actor, task, root)
    persist_early_origin_stub(root, task)
    assert OuroborosAgent._persist_running_record(actor, task)
    tid = task["id"]
    opened = message_bus.accepted_chat_message(root, chat, f"tg:123:{chat}:8")
    saved = load_task_result(root, tid, strict=True)
    assert opened["source"] == "skill:telegram" and run_origin(saved)["owner_ingress"]
    assert saved["origin_message_ref"] == owner_row_source(opened)[0] == task["origin_message_ref"]
    assert saved["chat_id"] == task["chat_id"] == chat and not (task.get("project_id") or saved.get("project_id"))
    assert not project_binding_for_task(root, tid, strict=True)
    for pid, room in rooms.items():
        observer = {"id": "reader-" + pid, "chat_id": room, "project_id": pid}
        write_task_result(root, observer["id"], "running", chat_id=room, project_id=pid)
        ctx.RUNNING[observer["id"]] = {"task": observer, "attempt": 1}
        assert open_root_intake(root, observer)
    return SimpleNamespace(root=root, rooms=rooms, tid=tid, task=task, bridge=bridge, frames=frames, ctx=ctx, spare=spare)


def _move(host, pid):
    source, basis, *_ = _prepare_conversion(host.root, host.tid, pid, "", False)
    assert source["ref"] == host.task["origin_message_ref"]
    result = move_task_to_project(host.root, host.tid, pid, origin=source, basis=basis, initiated_by="owner",
                                  running=host.ctx.RUNNING, pending=host.ctx.PENDING)
    assert result["binding"]["project_chat_id"] == host.rooms[pid]


def _reply(host, mid):
    path, ref = store_upload(PDF, "calendar.pdf", data_dir=host.root)
    frame = {"type": "chat", "chat_id": 1, "content": f"Use the dates in this calendar. {mid}",
             "client_message_id": mid, "reply_to": f"task:{host.tid}",
             "attachments": [{"filename": path.name, "display_name": ref["name"], "mime": ref["mime"]}]}
    # A disconnect waits for the socket's ordered acceptance. No socket listener or polling.
    events = iter([{"type": "websocket.connect"}, {"type": "websocket.receive", "text": json.dumps(frame)},
                   {"type": "websocket.disconnect", "code": 1000}])

    async def receive():
        return next(events)

    async def send(event):
        assert event["type"] == "websocket.accept", event

    app = Starlette(routes=[WebSocketRoute("/ws", ws_endpoint)])
    asyncio.run(app({"type": "websocket", "path": "/ws", "headers": []}, receive, send))
    row = message_bus.accepted_chat_message(host.root, 1, mid)
    assert row["text"] == frame["content"] and row["attachments"][0]["mime"] == "application/pdf"
    reply = row["reply_to"]
    assert (reply["kind"], reply["address"], reply["work_task_id"]) == ("work_card", frame["reply_to"], host.tid)
    return row


def _visible(root, chat, address):
    request = SimpleNamespace(query_params={"chat_id": str(chat)})
    response = asyncio.run(make_chat_history_endpoint(root)(request))
    assert response.status_code == 200, response.body
    return [row["row_address"] for row in json.loads(response.body)["messages"] if row.get("row_address") == address]


@pytest.mark.parametrize("phone,destination", [
    ("", ""), ("garden", ""), ("", "garden"), ("garden", "garden"), ("garden", "harbor"),
], ids=["physical", "collision", "moved", "moved-to-same-number", "moved-elsewhere"])
def test_main_work_card_follows_only_a_real_move(isolated_runtime, monkeypatch, phone, destination):  # noqa: F811
    root = isolated_runtime
    host = _open_turn(root, phone, monkeypatch)
    if destination:
        _move(host, destination)
    roots = addressable_roots(host.ctx)
    assert not roots.gap
    assert {"reader-" + pid for pid in host.rooms} <= {r["task_id"] for r in roots.rows() if r["room_reader"]}
    row = _reply(host, "web-reply")
    address = owner_row_address(row)
    server._process_bridge_updates(host.bridge, 0, host.ctx, timeout=0)
    [echo] = [f for f in host.frames if f.get("type") == "chat" and f.get("client_message_id") == "web-reply"]
    turns = dispatched_tasks(host.spare)
    mail = mail_records(_mailbox_path(root, host.tid))
    recipient = SimpleNamespace(drive_root=root, current_chat_id=host.task["chat_id"], task_id=host.tid,
                                task_metadata=host.task["metadata"], task_attempt=1)
    messages = []
    controls = _drain_incoming_messages(messages, Queue(), root, host.tid, None, set(), recipient)
    held = held_owner_messages(recipient).get(address, {})
    place = [str(host.rooms[destination]), destination] if destination else None
    copies = {pid: mail_records(_mailbox_path(root, "reader-" + pid)) for pid in host.rooms}
    assert _visible(root, 1, address) == [address] and echo["row_address"] == address
    assert {
        "next turns": [task["chat_id"] for task in turns],
        "addressed mail": [entry.get("work_reply") for entry in mail],
        "file recipient": (row.get("_attachment_route") or {}).get("task_id"),
        "place": work_reply.received_place(root, host.tid),
        "held receipt": held.get("carried", {}).get(REPLY_RECEIPT),
        "open replies": len(getattr(recipient, "_open_relays", {})),
        "addressed at drain": bool(controls.get("asks_this_work")),
        "words at drain": any(row["text"] in str(message["content"]) for message in messages),
        "live": echo.get("also_rooms", []),
        "history": {pid: _visible(root, room, address) for pid, room in host.rooms.items()},
        "observers": {pid for pid, entries in copies.items() if entries},
    } == {
        "next turns": [] if destination else [1],
        "addressed mail": [True] if destination else [],
        "file recipient": host.tid if destination else None,
        "place": place,
        "held receipt": {"holder": host.tid, "destination": place} if destination else None,
        "open replies": 1 if destination else 0,
        "addressed at drain": bool(destination),
        "words at drain": bool(destination),
        "live": [host.rooms[destination]] if destination else [],
        "history": {pid: [address] if pid == destination else [] for pid in host.rooms},
        "observers": {destination} if destination else set(),
    }
    if not destination:
        assert "_attachment_route" not in row and not held
        assert turns[0]["text"] == row["text"]
        fallback = turns[0]["metadata"]
        assert "_attachment_route" not in fallback and fallback["origin_message_ref"] == owner_row_source(row)[0]
        assert fallback["routing_contract"]["work_reply"]["state"] == "unresolved"
        return
    pin = row["_attachment_route"]
    assert pin["key"] and pin["model"] == GEMINI and mail[0]["_attachment_route"] == pin
    [copy] = copies[destination]
    assert copy["host_carried"] == {"went_to": host.tid, "context_only": True, PROJECT_REPLY_CONTEXT: True}
    assert copy["owner_rows"][0]["text"] == row["text"] and not copy.get("work_reply")
    assert "_attachment_route" not in copy


@contextmanager
def _meter(monkeypatch):
    """Count statements touching task_bindings, their VM work and the facts decoded after release."""
    cost = dict(sql=0, steps=0, decoded=0, foreign=0, registry=0)
    lease, decode, snapshot = store.connection, store_binding_index.decode_facts, project_admission._registry_snapshot

    @contextmanager
    def connection(*args, **kwargs):
        with lease(*args, **kwargs) as conn:
            reading = False

            def trace(sql):
                nonlocal reading
                reading = bool(re.search(r"\b(?:from|join)\s+task_bindings\b", sql, re.I))
                cost["sql"] += int(reading)

            def step():
                if reading:
                    cost["steps"] += 1
                return 0

            conn.set_trace_callback(trace)
            conn.set_progress_handler(step, 1)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_trace_callback(None)

    def decoded(raw):
        row = decode(raw)
        cost["decoded"] += 1
        cost["foreign"] += int(row["task_id"].startswith("unrelated-"))
        return row

    def registry(*args, **kwargs):
        cost["registry"] += 1
        return snapshot(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(store, "connection", connection)
        patch.setattr(store_binding_index, "decode_facts", decoded)
        patch.setattr(project_admission, "_registry_snapshot", registry)
        yield cost


def test_web_reply_binding_reads_cold_and_repeated(isolated_runtime, monkeypatch):  # noqa: F811
    """Fresh input on each pass so mailbox deduplication cannot skip the second admission check.

    Measure each decision with its own cold binding cache. A surrounding read of the full
    map (the echo's appearances, live root census or history) could otherwise hide a scan.
    """
    root = isolated_runtime
    host = _open_turn(root, "garden", monkeypatch)
    _move(host, "garden")
    archive = create_project(root, "archive", name="Archive")["chat_id"]
    kept = load_bindings(root)["bindings"]
    costs = {}
    for size in (10, 2000):
        noise = {f"unrelated-{i}": {"task_id": f"unrelated-{i}", "project_id": "archive",
                                    "project_chat_id": archive} for i in range(size)}
        save_bindings(root, {"bindings": {**kept, **noise}})
        with _meter(monkeypatch) as control:
            assert store_bindings.task_row(root, f"unrelated-{size - 1}")[0]
        assert control["steps"] > 0 and control["foreign"] == 1, control

        def pair(stage, read):
            store_bindings.forget(root)
            results = []
            for i, mode in enumerate(("cold", "repeat")):
                with _meter(monkeypatch) as cost:
                    results.append(read(i))
                costs[size, stage, mode] = cost
            return results

        rows = pair("ws including appearances", lambda i: _reply(host, f"web-{size}-{i}"))
        packets = [update["message"] for update in host.bridge.get_updates(0, timeout=0)]
        assert len(packets) == 2
        refs = [packet["task_metadata"]["reply_reference"] for packet in packets]
        pins = pair("pin", lambda i: accepted_web_choices(root, 1, rows[i]["text"], refs[i], None,
                                                        rows[i]["attachments"])[1])
        assert all(pin["task_id"] == host.tid and pin == row["_attachment_route"] for pin, row in zip(pins, rows))
        roots = pair("root census", lambda _: addressable_roots(host.ctx))
        assert all(not snapshot.gap for snapshot in roots)
        deliveries = pair("delivery", lambda i: work_reply.route_work_reply(
            host.ctx, refs[i], packets[i]["accepted_source_ref"], packets[i]["accepted_source_row"]))
        assert all(d.outcome == "delivered" and d.target == host.tid for d in deliveries)
        pair("observers", lambda i: work_reply.carry_reply_context(host.ctx, roots[i], 1, deliveries[i]))
        copies = mail_records(_mailbox_path(root, "reader-garden"))
        assert [copy["owner_rows"][0]["text"] for copy in copies[-2:]] == [row["text"] for row in rows]
        assert pair("receipt", lambda _: work_reply.received_place(root, host.tid)) == [
            [str(host.rooms["garden"]), "garden"]] * 2
        visible = pair("history", lambda i: _visible(root, host.rooms["garden"], owner_row_address(rows[i])))
        assert visible == [[owner_row_address(row)] for row in rows]

    for (size, stage, mode), cost in costs.items():
        print(f"Web Reply | {size:4} unrelated | {stage:24} | {mode:6} | {cost}")
    for stage in ("ws including appearances", "root census", "pin", "delivery", "observers", "receipt"):
        for mode in ("cold", "repeat"):
            small, large = (costs[size, stage, mode] for size in (10, 2000))
            assert small["foreign"] == large["foreign"] == 0, (stage, mode, small, large)
            assert large["steps"] <= 2 * small["steps"] + 100, (stage, mode, small, large)


def test_the_work_opened_on_a_phone_requires_a_resolvable_origin_when_no_transport_is_carried(tmp_path):
    from ouroboros import dialogue_store, room_membership

    chat = 1234
    message = {"direction": "in", "source": "skill:telegram", "chat_id": chat, "user_id": chat,
               "client_message_id": "tg:123:1234:20", "ts": "2026-07-13T12:00:13Z", "text": "Blue gate"}
    row = dialogue_store.append(tmp_path, "chat", message).row
    ref = owner_row_source(row)[0]

    def private(**change):
        record = {"metadata": {"origin_message_ref": {**ref, **change}}}
        return room_membership.private_owner_turn(tmp_path, "work", chat, record, {})

    assert private() is True
    with pytest.raises(ValueError):
        private(row_sha256="0" * 64)
    with pytest.raises(ValueError):
        private(text_sha256="not-a-digest")
    reply = dialogue_store.append(tmp_path, "chat", {**message, "ts": "2026-07-13T12:01:13Z",
        "client_message_id": "tg:123:1234:21", "reply_to": {"telegram_room_chat_id": chat}}).row
    assert private(**owner_row_source(reply)[0]) is False


def test_letter_selection_matches_the_history_page(isolated_runtime):  # noqa: F811
    from ouroboros.chat_references import ingress_reply
    from ouroboros.contracts.chat_id_policy import project_chat_id
    from ouroboros.peer_letter_reply import PeerLetterReplyUnavailable
    from ouroboros.projects_registry import bind_task_to_project
    from tests._peer_letter_reply import _row, _selection

    root, chat, task = isolated_runtime, project_chat_id("garden"), "writer"
    write_task_result(root, task, "running", chat_id=chat,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:7"})
    roles = {"chat_id": chat, "task_id": task}
    card = _row(root, roles=roles)
    selected = _selection(card, "letter")

    def choose(room):
        return ingress_reply(root, selected, web_chat_id=room, route_work=True)

    def visible(room):
        request = SimpleNamespace(query_params={"chat_id": str(room)})
        response = asyncio.run(make_chat_history_endpoint(root)(request))
        assert response.status_code == 200
        return [m["peer_letter_card"]["letter_id"] for m in json.loads(response.body)["messages"]
                if m.get("peer_letter_card")]

    previous = choose(1)
    assert visible(1) == ["sample-letter"]
    assert previous["kind"] == "peer_letter"
    assert create_project(root, "garden", name="Garden")["chat_id"] == chat
    # Old unstamped progress keeps the legacy history lens until both readers can change together.
    assert visible(chat) == ["sample-letter"] and not visible(1)
    assert choose(chat)["address"] == previous["address"]
    with pytest.raises(PeerLetterReplyUnavailable):
        choose(1)
    bind_task_to_project(root, task, "garden", chat, origin={"absent": "system"})
    assert visible(chat) == ["sample-letter"] and not visible(1)
    with pytest.raises(PeerLetterReplyUnavailable):
        choose(1)
    assert choose(chat)["address"] == previous["address"]


def test_missing_opener_retains_a_recheckable_gap_across_a_long_continuation(tmp_path):
    from ouroboros.room_appearances import write_facts
    from ouroboros.room_membership import GAP_KEYS, reply_rooms, unknown_target_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    for n in range(1, 12):
        write_task_result(tmp_path, f"work-{n}", "running", chat_id=chat,
                          metadata={"objective_author": {"predecessor_task_id": f"work-{n - 1}"}})
    row = {"chat_id": 1, "direction": "in", "source": "web", "text": "Use these dates",
           "reply_to": {"address": "task:work-11", "work_task_id": "work-11", "chat_id": chat}}
    keys = [f"room:{chat}", "task:work-11"]
    assert write_facts(tmp_path, row) == (sorted(keys + [p + key for key in keys for p in GAP_KEYS]), [])
    assert unknown_target_rooms(row, {chat}, reply_rooms(tmp_path, ["work-11"])) == {chat}
    write_task_result(tmp_path, "work-0", "running", chat_id=chat,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:7"})
    assert write_facts(tmp_path, row) == (["task:work-11"], [])
    assert not unknown_target_rooms(row, {chat}, reply_rooms(tmp_path, ["work-11"]))


def test_opening_cycle_does_not_establish_a_project(tmp_path):
    from ouroboros.room_membership import OpeningUnavailable, private_owner_turn

    for name, previous in (("author", "timer"), ("timer", "author")):
        write_task_result(tmp_path, name, "running", chat_id=42, metadata={"origin_task_id": previous})
    with pytest.raises(OpeningUnavailable):
        private_owner_turn(tmp_path, "timer", 42, None, {})


def test_one_unknown_target_does_not_strand_older_main_messages(isolated_runtime):  # noqa: F811
    from ouroboros import dialogue_store as ds
    root = isolated_runtime
    chat = create_project(root, "garden")["chat_id"]
    write_task_result(root, "writer", "running", chat_id=chat, metadata={"origin_task_id": "lost"})
    first = {"chat_id": 1, "direction": "in", "source": "web", "ts": "2026-07-13T12:00:13Z", "text": "Before"}
    ds.append(root, "chat", first)
    ds.append(root, "chat", {**first, "ts": "2026-07-13T12:00:15Z", "text": "After",
                             "reply_to": {"address": "task:writer", "work_task_id": "writer", "chat_id": chat}})

    def page(**query):
        request = SimpleNamespace(query_params={"chat_id": "1", **query})
        response = asyncio.run(make_chat_history_endpoint(root)(request))
        assert response.status_code == 200
        return json.loads(response.body)

    newest = page(n_human="1")
    assert newest["has_more"] and newest["next_cursor"] and newest["after_cursor"]
    assert [m["text"] for m in newest["messages"]] == ["After"]
    assert [m["text"] for m in page(cursor=newest["next_cursor"])["messages"]] == ["Before"]


@pytest.mark.parametrize("indexed", [False, True])
@pytest.mark.parametrize("first", [False, True])
def test_an_admission_never_warms_a_binding_or_hides_a_hint(tmp_path, indexed, first):
    from ouroboros.projects_registry import RoomResolver, bind_task_to_project

    garden, harbor = (create_project(tmp_path, pid)["chat_id"] for pid in ("garden", "harbor"))
    write_task_result(tmp_path, "reader", "running", chat_id=garden)
    bind_task_to_project(tmp_path, "moved", "harbor", harbor, origin={"absent": "system"})
    rooms = (RoomResolver(tmp_path, indexed=True) if indexed else
             RoomResolver.for_tasks(tmp_path, ("reader", "moved")))
    for admitted in (first, not first, first):
        assert rooms("reader", admitted=admitted) == (garden if admitted else 0)
        assert rooms("reader", "moved", admitted=admitted) == harbor
        assert rooms("reader", root_task_id="moved", admitted=admitted) == harbor
        assert rooms("moved", admitted=admitted) == harbor


def test_legacy_parent_only_helper_inherits_opening_turn_when_indexed_root_is_self_or_role_absent(tmp_path):
    from ouroboros.room_membership import OpeningUnavailable, opening_predecessor
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    write_task_result(
        tmp_path, "tg-root", "running", chat_id=chat, _is_direct_chat=True,
        metadata={
            "client_surface": {"channel": "skill:telegram", "received_at": "2026-07-13T12:00:00Z"},
            "client_message_id": f"tg:123:{chat}:8",
            "work_kind": "owner",
            "origin_suppressed": True,
        },
    )
    write_task_result(tmp_path, "helper-sub", "running", chat_id=chat,
                      parent_task_id="tg-root", delegation_role="subagent")
    write_task_result(tmp_path, "helper-norole", "running", chat_id=chat, parent_task_id="tg-root")
    write_task_result(tmp_path, "helper-nested", "running", chat_id=chat, parent_task_id="helper-norole")
    write_task_result(tmp_path, "helper-orphan", "running", chat_id=chat, delegation_role="subagent")

    for tid in ("helper-sub", "helper-norole", "helper-nested"):
        rooms = reply_rooms(tmp_path, [tid])
        lineage = rooms.lineage(tid)
        assert lineage["root_task_id"] == tid
        saved = load_task_result(tmp_path, tid, strict=True, body_only=True)
        expected_parent = "helper-norole" if tid == "helper-nested" else "tg-root"
        assert opening_predecessor(saved, lineage) == expected_parent
        assert reply_project(rooms, tid) == 0

    orphan_rooms = reply_rooms(tmp_path, ["helper-orphan"])
    assert orphan_rooms.lineage("helper-orphan")["root_task_id"] == "helper-orphan"
    with pytest.raises(OpeningUnavailable):
        reply_project(orphan_rooms, "helper-orphan")

    bind_task_to_project(tmp_path, "tg-root", "garden", chat, origin={"absent": "system"})
    for tid in ("tg-root", "helper-sub", "helper-norole", "helper-nested"):
        assert reply_project(reply_rooms(tmp_path, [tid]), tid) == chat


def test_host_telegram_without_origin_ref_and_raw_wire_reply_to_never_shadows_reply_reference(tmp_path):
    from ouroboros.room_membership import reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    wire_reply = f"row:{chat}@2026-07-13T11:59:00Z#{'a' * 64}"
    surface = {"channel": "skill:telegram", "received_at": "2026-07-13T12:00:00Z"}

    write_task_result(
        tmp_path, "host-dm", "running", chat_id=chat, _is_direct_chat=True,
        metadata={"client_surface": surface, "client_message_id": f"tg:123:{chat}:8",
                  "work_kind": "owner", "origin_suppressed": True, "reply_to": wire_reply},
    )
    write_task_result(
        tmp_path, "host-exact", "running", chat_id=chat, _is_direct_chat=True,
        metadata={"client_surface": surface, "client_message_id": f"tg:123:{chat}:9",
                  "work_kind": "owner", "origin_suppressed": True, "reply_to": wire_reply,
                  "reply_reference": {"address": wire_reply, "telegram_room_chat_id": chat}},
    )
    write_task_result(
        tmp_path, "legacy-exact", "running", chat_id=chat,
        metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:10",
                  "reply_to": wire_reply,
                  "reply_reference": {"address": wire_reply, "telegram_room_chat_id": chat}},
    )
    write_task_result(
        tmp_path, "late-answer", "running", chat_id=chat, _is_direct_chat=True,
        metadata={"client_surface": surface, "client_message_id": "late_answer:asker:q1",
                  "work_kind": "owner", "origin_suppressed": True,
                  "late_answer": {"task_id": "asker", "quiz_id": "q1"}},
    )
    write_task_result(
        tmp_path, "card-press", "running", chat_id=chat, _is_direct_chat=True,
        metadata={"client_surface": surface, "client_message_id": "card_press:c1:r1",
                  "work_kind": "owner", "origin_suppressed": True,
                  "card_press": {"card_id": "c1", "request_id": "r1", "task_id": "asker"}},
    )

    assert reply_project(reply_rooms(tmp_path, ["host-dm"]), "host-dm") == 0
    for tid in ("host-exact", "legacy-exact", "late-answer", "card-press"):
        assert reply_project(reply_rooms(tmp_path, [tid]), tid) == chat


def test_untrusted_api_and_schedule_source_vs_genuine_ambiguity(tmp_path):
    from ouroboros.room_membership import OpeningUnavailable, opening_predecessor
    from ouroboros.room_membership import reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    surface = {"channel": "skill:telegram", "received_at": "2026-07-13T12:00:00Z"}
    write_task_result(
        tmp_path, "api-spoof", "running", chat_id=chat, project_id="garden",
        api_admission={"status": "accepted"},
        metadata={"source": "skill:telegram", "client_surface": {"channel": "skill:telegram"},
                  "client_message_id": f"tg:123:{chat}:1", "objective_author": {"kind": "task_api"},
                  "work_kind": "owner", "origin_task_id": "missing-dm"},
    )
    write_task_result(
        tmp_path, "sched-spoof", "running", chat_id=chat, actor_id="scheduler", schedule_id="s1",
        metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:2",
                  "schedule_id": "s1", "schedule_occurrence": {"schedule_id": "s1", "token": "tok"},
                  "followup_origin": {}, "objective_author": {"kind": "schedule_api"}},
    )
    assert opening_predecessor(load_task_result(tmp_path, "api-spoof", strict=True, body_only=True)) is None
    assert reply_project(reply_rooms(tmp_path, ["api-spoof"]), "api-spoof") == chat
    assert reply_project(reply_rooms(tmp_path, ["sched-spoof"]), "sched-spoof") == chat

    ambiguous = {
        "unattested-channel": {"client_surface": {"channel": "skill:telegram"},
                               "client_message_id": f"tg:123:{chat}:3"},
        "bare-tg-cmid": {"client_message_id": f"tg:123:{chat}:4"},
        "tg-surface-no-cmid": {"client_surface": surface, "work_kind": "owner", "origin_suppressed": True},
        "browser-vs-tg": {"client_surface": {"pywebview": True, "received_at": "2026-07-13T12:00:00Z"},
                          "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:5"},
        "tg-vs-web-source": {"client_surface": surface, "source": "web",
                             "client_message_id": f"tg:123:{chat}:6"},
    }
    for tid, metadata in ambiguous.items():
        write_task_result(tmp_path, tid, "running", chat_id=chat, metadata=metadata)
        with pytest.raises(OpeningUnavailable):
            reply_project(reply_rooms(tmp_path, [tid]), tid)


def test_schedule_and_continue_chains_preserve_privacy_and_legitimate_moves(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    surface = {"channel": "skill:telegram", "received_at": "2026-07-13T12:00:00Z"}
    write_task_result(
        tmp_path, "dm-root", "running", chat_id=chat, _is_direct_chat=True,
        metadata={"client_surface": surface, "client_message_id": f"tg:123:{chat}:10",
                  "work_kind": "owner", "origin_suppressed": True},
    )
    write_task_result(
        tmp_path, "sched-1", "running", chat_id=chat, actor_id="scheduler",
        schedule_id="followup-dm-root-abcdef",
        metadata={"source": "task_followup", "origin_task_id": "dm-root",
                  "schedule_id": "followup-dm-root-abcdef",
                  "schedule_occurrence": {"schedule_id": "followup-dm-root-abcdef", "token": "t1"},
                  "objective_author": {"kind": "schedule_api"}},
    )
    write_task_result(
        tmp_path, "cont-1", "running", chat_id=chat,
        metadata={"client_surface": surface,
                  "objective_author": {"kind": "continuation", "predecessor_task_id": "sched-1"},
                  "continuation": {"predecessor_task_id": "sched-1"}},
    )
    write_task_result(
        tmp_path, "cont-dm", "running", chat_id=chat,
        metadata={"client_surface": surface,
                  "objective_author": {"kind": "continuation", "predecessor_task_id": "dm-root"},
                  "continuation": {"predecessor_task_id": "dm-root"}},
    )
    write_task_result(
        tmp_path, "promoted-dm", "running", chat_id=chat, source="promote_chat_to_task",
        metadata={"client_surface": surface, "origin_suppressed": True,
                  "objective_author": {"kind": "task", "task_id": "dm-root"}},
    )
    receipt = {
        "schedule_id": "s-receipt", "token": "tok-r",
        "task": {"id": "sched-receipt", "text": "Check status",
                 "metadata": {"schedule_occurrence": {"schedule_id": "s-receipt", "token": "tok-r"},
                              "schedule_basis": {"origin": {"task_id": "dm-root"}}}},
    }
    write_task_result(
        tmp_path, "sched-receipt", "scheduled", chat_id=chat, actor_id="scheduler",
        schedule_id="s-receipt", schedule_admission=receipt,
        metadata={"schedule_id": "s-receipt",
                  "schedule_occurrence": {"schedule_id": "s-receipt", "token": "tok-r"}},
    )

    for tid in ("sched-1", "cont-1", "cont-dm", "promoted-dm", "sched-receipt"):
        assert reply_project(reply_rooms(tmp_path, [tid]), tid) == 0

    bind_task_to_project(tmp_path, "dm-root", "garden", chat, origin={"absent": "system"})
    assert reply_project(reply_rooms(tmp_path, ["dm-root"]), "dm-root") == chat
    assert reply_project(reply_rooms(tmp_path, ["sched-1"]), "sched-1") == 0
    assert reply_project(reply_rooms(tmp_path, ["cont-1"]), "cont-1") == 0

    write_task_result(
        tmp_path, "sched-admitted", "running", chat_id=chat, project_id="garden",
        actor_id="scheduler", schedule_id="followup-dm-root-abcdef",
        metadata={"source": "task_followup", "origin_task_id": "dm-root", "project_id": "garden",
                  "schedule_id": "followup-dm-root-abcdef",
                  "schedule_occurrence": {"schedule_id": "followup-dm-root-abcdef", "token": "t2"}},
    )
    write_task_result(
        tmp_path, "cont-admitted", "running", chat_id=chat, project_id="garden",
        metadata={"project_id": "garden", "client_surface": surface,
                  "objective_author": {"kind": "continuation", "predecessor_task_id": "sched-admitted"},
                  "continuation": {"predecessor_task_id": "sched-admitted"}},
    )
    assert reply_project(reply_rooms(tmp_path, ["sched-admitted"]), "sched-admitted") == chat
    assert reply_project(reply_rooms(tmp_path, ["cont-admitted"]), "cont-admitted") == chat

    bind_task_to_project(tmp_path, "cont-1", "garden", chat, origin={"absent": "system"})
    assert reply_project(reply_rooms(tmp_path, ["cont-1"]), "cont-1") == chat


def test_promotion_inherits_transport_from_the_starter_even_with_another_owner_source(tmp_path):
    from ouroboros import dialogue_store
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    refs = {}
    for tid, source, mid in (("phone", "skill:telegram", f"tg:123:{chat}:8"), ("web", "web", "web-8")):
        row = dialogue_store.append(tmp_path, "chat", {
            "direction": "in", "source": source, "chat_id": chat, "client_message_id": mid,
            "ts": "2026-07-13T12:00:13Z", "text": "Check the dates.",
        }).row
        refs[tid] = owner_row_source(row)[0]
        write_task_result(tmp_path, tid, "running", chat_id=chat, _is_direct_chat=True, origin_message_ref=refs[tid])

    for starter, selected, expected in (("phone", "web", 0), ("web", "phone", chat)):
        tid = "from-" + starter
        author = {"kind": "task", "task_id": starter}
        fields = {"chat_id": chat, "origin_message_ref": refs[selected], "metadata": {"objective_author": author}}
        # The scheduled receipt carries the author in metadata before the worker writes source.
        write_task_result(tmp_path, tid, "scheduled", promotion_admission={"status": "scheduled"}, **fields)
        live = {"id": tid, "source": "promote_chat_to_task", "objective_author": author, **fields}
        rooms = reply_rooms(tmp_path, [tid])
        assert reply_project(rooms, tid) == reply_project(rooms, tid, record=live) == expected
        write_task_result(tmp_path, "next-" + tid, "running", chat_id=chat, metadata={
            "objective_author": {"kind": "continuation", "predecessor_task_id": tid},
            "origin_message_ref": refs[selected]})
        assert reply_project(reply_rooms(tmp_path, ["next-" + tid]), "next-" + tid) == expected

    bind_task_to_project(tmp_path, "from-phone", "garden", chat, origin={"absent": "system"})
    assert work_reply.received_place(tmp_path, "from-phone") == [str(chat), "garden"]


@pytest.mark.parametrize("without_folder", [False, True])
@pytest.mark.parametrize("legacy_time", [False, True])
def test_a_private_folder_start_keeps_its_continue_and_helper_out_of_the_project_until_bound(
        tmp_path, tmp_path_factory, without_folder, legacy_time):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import reply_project, reply_rooms

    folder = str(tmp_path_factory.mktemp("orchard").resolve())
    chat = create_project(tmp_path, "garden", working_dir=folder)["chat_id"]
    scope = project_admission.project_scope_admission(tmp_path, workspace_root=folder)
    assert scope["project_id"] == "garden"
    scope.pop("workspace_claims", None)  # enqueue_task discards the temporary folder census.
    write_task_result(tmp_path, "phone", "running", chat_id=chat, _is_direct_chat=True,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    intent = {"kind": "explicit_resource", "root": folder}
    write_task_result(tmp_path, "start", "interrupted", chat_id=chat, project_id="garden", _project_admission=scope,
                      workspace_root=folder, source="promote_chat_to_task",
                      metadata={"objective_author": {"kind": "task", "task_id": "phone"}, "resource_intent": intent})
    # Continue takes a fresh basis by id. Its helper inherits that basis and the physical chat.
    basis = project_admission.project_admission_view(tmp_path, "garden", frozen=True)
    fields = dict(chat_id=chat, project_id="garden", _project_admission=basis, root_task_id="next")
    write_task_result(tmp_path, "next", "running", **fields, workspace_root=folder, delegation_role="root",
                      metadata={"project_id": "garden", "resource_intent": intent,
                                "objective_author": {"kind": "continuation", "predecessor_task_id": "start"},
                                "continuation": {"predecessor_task_id": "start"}})
    write_task_result(tmp_path, "helper", "running", **fields, parent_task_id="next", delegation_role="subagent")

    def placements():
        return {tid: reply_project(reply_rooms(tmp_path, [tid]), tid) for tid in ("start", "next", "helper")}

    assert placements() == {"start": 0, "next": 0, "helper": 0}
    bind_task_to_project(tmp_path, "next", "garden", chat, origin={"absent": "system"})
    assert placements() == {"start": 0, "next": chat, "helper": chat}

    # API admission puts work in the registered folder's room. The phone start only took its scope.
    write_task_result(tmp_path, "api", "completed", chat_id=chat, project_id="garden", _project_admission=scope,
                      workspace_root=folder, api_admission={"status": "accepted", "token": "request"},
                      metadata={"objective_author": {"kind": "task_api"}, "resource_intent": intent})

    def followup(parent):
        from ouroboros.utils import utc_now_iso

        # schedule_followup carries the author's id and explicit folder. Each occurrence is its own root.
        tid = "timer-" + parent
        origin = {"task_id": parent, "root_task_id": parent}
        occurrence = {"schedule_id": f"followup-{parent}-abcdef", "token": tid}
        if not legacy_time:
            occurrence["claimed_at"] = utc_now_iso()
        meta = {"source": "task_followup", "origin_task_id": parent, "origin_root_task_id": parent,
                "objective_author": {"kind": "task", "task_id": parent}, "followup_origin": origin,
                "schedule_basis": {"author": parent, "origin": origin}, "schedule_occurrence": occurrence,
                "schedule_id": occurrence["schedule_id"], "resource_intent": (
                    {"kind": "explicit_none", "project_id": "garden"} if without_folder else intent)}
        carried = dict(chat_id=chat, project_id="garden", root_task_id=tid, delegation_role="root",
                       actor_id="scheduler", metadata=meta)
        live = dict(id=tid, text="Check again", _project_admission=basis, **carried)
        if not without_folder:
            live["workspace_root"] = meta["workspace_root"] = folder
        receipt = {**occurrence, "status": "accepted", "dispatch": "none", "task": live}
        write_task_result(tmp_path, tid, "scheduled", schedule_id=occurrence["schedule_id"],
                          schedule_admission=receipt, **carried)
        return live

    def check_timer(live, expected):
        tid = live["id"]
        rooms = reply_rooms(tmp_path, [tid])
        assert reply_project(rooms, tid) == reply_project(rooms, tid, record=live) == expected
        assert work_reply.received_place(tmp_path, tid) == ([str(chat), "garden"] if expected else None)
        observer = work_reply._reader_project(tmp_path, rooms, tid, tid, live, {"garden": chat})
        assert observer == ("garden" if expected else None)

    private = followup("start")
    check_timer(private, 0)
    check_timer(followup("api"), chat)
    # Earlier runs without a claim time cannot prove the author moved before the launch.
    check_timer(followup("next"), 0 if legacy_time else chat)
    # A later move of the author cannot retroactively admit an earlier occurrence or its Continue.
    bind_task_to_project(tmp_path, "start", "garden", chat, origin={"absent": "system"})
    check_timer(private, 0)
    write_task_result(tmp_path, "again", "running", chat_id=chat, project_id="garden", metadata={
        "objective_author": {"kind": "continuation", "predecessor_task_id": private["id"]},
        "resource_intent": intent})
    assert reply_project(reply_rooms(tmp_path, ["again"]), "again") == 0
    # An older launch has no frozen room proof. Its author can resume at a new address.
    harbor = create_project(tmp_path, "harbor")["chat_id"]
    bind_task_to_project(tmp_path, "phone", "harbor", harbor, origin={"absent": "system"})
    write_task_result(tmp_path, "phone", "running", chat_id=harbor, project_id="harbor",
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    assert load_task_result(tmp_path, "phone", body_only=True)["chat_id"] == harbor
    check_timer(private, 0)
    bind_task_to_project(tmp_path, private["id"], "garden", chat, origin={"absent": "system"})
    check_timer(private, chat)


def test_followup_keeps_the_phone_number_when_admitted_to_another_project(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project
    from ouroboros.room_membership import opening_predecessor, private_owner_turn, reply_project, reply_rooms

    chat = create_project(tmp_path, "garden")["chat_id"]
    create_project(tmp_path, "harbor")
    write_task_result(tmp_path, "phone", "running", chat_id=chat, metadata={
        "source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    origin = {"task_id": "phone", "root_task_id": "phone"}
    for pid, expected in (("harbor", 0), ("garden", chat)):
        tid = "timer-" + pid
        occurrence = {"schedule_id": "followup-phone-abcdef", "token": tid}
        meta = {"source": "task_followup", "origin_task_id": "phone",
                "objective_author": {"kind": "task", "task_id": "phone"},
                "followup_origin": origin, "schedule_basis": {"origin": origin}, "schedule_occurrence": occurrence}
        fields = {"chat_id": chat, "project_id": pid, "actor_id": "scheduler", "metadata": meta}
        live = {"id": tid, "text": "Check again", **fields,
                "_project_admission": project_admission.project_admission_view(tmp_path, pid)}
        receipt = {**occurrence, "status": "accepted", "dispatch": "none", "task": live}
        write_task_result(tmp_path, tid, "scheduled", schedule_admission=receipt, **fields)
        rooms = reply_rooms(tmp_path, [tid])
        assert reply_project(rooms, tid) == reply_project(rooms, tid, record=live) == expected
        assert work_reply.received_place(tmp_path, tid) == ([str(chat), pid] if expected else None)
        from ouroboros.projects_registry import RoomResolver
        assert reply_project(RoomResolver(tmp_path), tid) == expected
        sparse = {"id": tid, "schedule_admission": receipt}
        assert opening_predecessor(sparse) == "phone"
        assert private_owner_turn(tmp_path, tid, chat, sparse, {}) is (expected == 0)

    bind_task_to_project(tmp_path, "timer-harbor", "garden", chat, origin={"absent": "system"})
    assert work_reply.received_place(tmp_path, "timer-harbor") == [str(chat), "garden"]


def test_a_reply_indexed_before_its_opener_was_lost_discloses_the_project_gap(isolated_runtime, monkeypatch):  # noqa: F811
    from ouroboros import dialogue_store as ds, room_appearances, task_results
    from ouroboros.chat_references import format_address, row_address

    root = isolated_runtime
    chat = create_project(root, 'garden')['chat_id']
    write_task_result(root, 'writer', 'running', chat_id=chat, metadata={'origin_task_id': 'lost'})
    row = {'chat_id': 1, 'direction': 'in', 'source': 'web', 'ts': '2026-07-13T12:00:15Z', 'text': 'After',
           'reply_to': {'address': 'task:writer', 'work_task_id': 'writer', 'chat_id': chat}}
    saved = ds.append(root, 'chat', row, appearances=[f'room:{chat}', 'task:writer'])
    address = format_address(row_address(saved.row))

    def page(status=200, **query):
        request = SimpleNamespace(query_params={'chat_id': str(chat), **query})
        response = asyncio.run(make_chat_history_endpoint(root)(request))
        assert response.status_code == status, response.body[:300]
        return json.loads(response.body)

    assert not room_appearances.unknown_targets(root, [f'room:{chat}'], saved.seq, saved.seq + 1)
    from ouroboros.dialogue_recall import Showing
    assert "rooms_unreadable" in Showing(root, [saved.row]).gap
    result = page()
    assert 'chat_reply_target_unreadable' in result['window']['truncated_by'], result['window']
    assert result['window']['latest_message'] is None and 'after_cursor' not in result
    assert not result['messages'] and not result['next_cursor']
    assert 'chat_reply_target_unreadable' not in page(chat_id='1')['window']['truncated_by']
    write_task_result(root, 'lost', 'running', chat_id=chat)
    read = task_results.load_task_result

    def busy(path, tid, **kwargs):
        if tid == 'lost':
            raise store.StoreError('unavailable during lookup')
        return read(path, tid, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(task_results, 'load_task_result', busy)
        assert page(503, around=address)['reason_code'] == 'history_source_unavailable'
    assert page(around=address)['anchor']['state'] == 'found'
    assert [m['text'] for m in page()['messages']] == ['After']


def test_prior_index_opening_gap_preserves_the_older_project_page(isolated_runtime):  # noqa: F811
    from ouroboros import dialogue_store as ds

    root = isolated_runtime
    chat = create_project(root, 'garden')['chat_id']
    write_task_result(root, 'writer', 'running', chat_id=chat, metadata={'origin_task_id': 'lost'})
    note = {'direction': 'in', 'chat_id': chat, 'source': 'web'}
    ds.append(root, 'chat', {**note, 'ts': '2026-07-13T12:00:13Z', 'text': 'Before'})
    ds.append(root, 'chat', {**note, 'ts': '2026-07-13T12:00:14Z', 'text': 'After'})
    ds.append(root, 'chat', {**note, 'chat_id': 1, 'ts': '2026-07-13T12:00:15Z', 'text': 'Reply',
                            'reply_to': {'address': 'task:writer', 'work_task_id': 'writer', 'chat_id': chat}},
              appearances=[f'room:{chat}', 'task:writer'])

    def page(**query):
        request = SimpleNamespace(query_params={'chat_id': str(chat), 'n_human': '1', **query})
        response = asyncio.run(make_chat_history_endpoint(root)(request))
        assert response.status_code == 200
        return json.loads(response.body)

    newest = page()
    assert 'chat_reply_target_unreadable' in newest['window']['truncated_by']
    assert 'after_cursor' not in newest and newest['window']['latest_message'] is None
    assert [m['text'] for m in newest['messages']] == ['After']
    assert newest['has_more'] and newest['next_cursor']
    assert [m['text'] for m in page(cursor=newest['next_cursor'])['messages']] == ['Before']


@pytest.mark.parametrize('private', [False, True])
def test_one_opening_read_per_target_in_a_capture_and_a_new_read_for_the_next(tmp_path, monkeypatch, private):
    from ouroboros import task_results
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import row_rooms, unknown_target_rooms
    chat = create_project(tmp_path, 'garden')['chat_id']
    meta = {'source': 'skill:telegram', 'client_message_id': f'tg:123:{chat}:1'} if private else {}
    write_task_result(tmp_path, 'writer', 'running', chat_id=chat, metadata=meta)
    row = {'chat_id': 1, 'direction': 'in', 'reply_to': {'address': 'task:writer', 'work_task_id': 'writer'}}
    read, calls = task_results.load_task_result, []

    def counted(path, tid, **kwargs):
        calls.append(tid)
        return read(path, tid, **kwargs)

    monkeypatch.setattr(task_results, 'load_task_result', counted)
    for _ in range(2):
        rooms = RoomResolver(tmp_path, indexed=True)
        assert row_rooms(1, row, {chat}, rooms) == ({1} if private else {1, chat})
        assert not unknown_target_rooms(row, {chat}, rooms)
    assert calls == ['writer', 'writer']


def test_ambiguous_reservations_are_not_absent(tmp_path):
    from ouroboros.projects_registry import RoomResolver
    from ouroboros.room_membership import HistoryReservations
    rooms = RoomResolver(tmp_path, indexed=True, reserved=HistoryReservations([
        {'id': 'garden', 'chat_id': 42}, {'id': 'port', 'chat_id': 42}]))
    assert rooms.home_reservations(43) == []
    with pytest.raises(store.StoreError):
        rooms.home_reservations(42)

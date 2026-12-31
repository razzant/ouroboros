"""One root snapshot per owner message: typed columns, no result body, a failed read disclosed.

Routing runs on the supervisor loop thread. It used to walk every RUNNING and PENDING root
three or four times per message, decoding each one's result body (and its child drive's) to
read one status, and two of those walks were unguarded: a busy store dropped the message.
"""

from __future__ import annotations

import pytest

from ouroboros import server_owner_routing, server_routing_context as routing, store, task_store
from ouroboros.projects_registry import bind_task_to_project, create_project
from ouroboros.task_results import write_task_result
from tests.test_project_routing_v664 import _ctx


class _Now:
    def __init__(self, target, args=(), kwargs=None, daemon=False):
        self.target, self.args, self.kwargs = target, args, kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)


def _root(task_id, **fields):
    return {"id": task_id, "chat_id": 1, "root_task_id": task_id, "delegation_role": "root",
            "objective": f"work {task_id}", **fields}


@pytest.fixture
def main_host(tmp_path, monkeypatch):
    """Main with a running root, a split root running in its child drive, a pending root and a root
    whose answer settled while paid post-work keeps it RUNNING."""
    child = tmp_path / "child-drive"
    child.mkdir()
    write_task_result(tmp_path, "run-a", "running")
    write_task_result(child, "run-split", "running")
    write_task_result(tmp_path, "pend-c", "scheduled")
    write_task_result(tmp_path, "done-d", "completed", result="answered")
    turns = []
    ctx = _ctx(tmp_path, running={
        "run-a": {"task": _root("run-a"), "started_at": 1.0},
        "run-split": {"task": _root("run-split", drive_root=str(child)), "started_at": 2.0},
        "done-d": {"task": _root("done-d"), "started_at": 3.0},
    }, pending=[_root("pend-c")], direct=lambda *_a, **kwargs: turns.append(kwargs["task_metadata"]))
    monkeypatch.setattr(server_owner_routing.threading, "Thread", _Now)
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))  # the result window's own reads
    return ctx, turns


def _route(ctx, client_message_id="m-1", chat_id=1, *, row=None, bridge=None, **task_metadata):
    from ouroboros.owner_relay import owner_row_source

    text = row["text"] if row is not None else "how is it going?"
    server_owner_routing._route_owner_message(bridge if bridge is not None else object(), ctx, {
        "chat_id": chat_id, "text": text, "client_message_id": client_message_id, "log_text": text,
        **({"origin_message_ref": owner_row_source(row)[0]} if row is not None else {}),
        **({"task_metadata": task_metadata} if task_metadata else {})})


def _count(monkeypatch, owner, name, calls, *, key):
    real = getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *args, **kwargs: calls.append(key) or real(*args, **kwargs))


def test_a_main_message_reads_its_roots_once_and_decodes_no_result_body(main_host, monkeypatch):
    ctx, turns = main_host
    decoded, snapshots = [], []
    _count(monkeypatch, store, "materialize", decoded, key="body")
    _count(monkeypatch, task_store, "_decode", decoded, key="bodies")
    _count(monkeypatch, server_owner_routing, "addressable_roots", snapshots, key="route")
    _count(monkeypatch, routing, "addressable_roots", snapshots, key="rebuild")

    _route(ctx)

    assert decoded == [] and snapshots == ["route"]
    [metadata] = turns
    listed = [row["task_id"] for row in metadata["current_chat"]["addressable_root_tasks"]]
    assert listed == ["run-a", "run-split", "pend-c"]  # the settled post-work root is not steerable
    assert [row["task_id"] for row in metadata["main_routing_manifest"]["root_tasks"]] == listed
    assert "live_roots_unavailable" not in metadata["routing_contract"]


def test_a_project_message_reads_its_roots_once_for_delivery_and_the_room_manifest(main_host, monkeypatch):
    ctx, turns = main_host
    room = create_project(ctx.DRIVE_ROOT, "snapshot-room")
    ctx.PENDING.append(_root("room-queued", chat_id=room["chat_id"], project_id=room["id"]))
    write_task_result(ctx.DRIVE_ROOT, "room-queued", "scheduled")
    monkeypatch.setattr(routing, "_latest_project_task_result", lambda *_a: None)  # the pointer's own read
    decoded, snapshots = [], []
    _count(monkeypatch, store, "materialize", decoded, key="body")
    _count(monkeypatch, task_store, "_decode", decoded, key="bodies")
    _count(monkeypatch, server_owner_routing, "addressable_roots", snapshots, key="route")
    _count(monkeypatch, routing, "addressable_roots", snapshots, key="rebuild")

    _route(ctx, "m-room", chat_id=room["chat_id"])  # a queued root reads no room input: a decision turn

    assert decoded == [] and snapshots == ["route"]
    [metadata] = turns
    assert [row["task_id"] for row in metadata["project_routing_manifest"]["active_roots"]] == ["room-queued"]


def test_a_busy_store_is_a_disclosed_gap_and_the_message_still_gets_its_turn(main_host, monkeypatch):
    ctx, turns = main_host

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("index busy", reason="contention")

    create_project(ctx.DRIVE_ROOT, "listed-room")  # Main's manifest stays: it lists the room
    monkeypatch.setattr(task_store, "task_drive_status", busy)
    _route(ctx)

    [metadata] = turns
    assert metadata["routing_contract"]["live_roots_unavailable"] == "StoreBusy"
    assert "current_chat" not in metadata
    assert metadata["main_routing_manifest"]["omissions"]["root_tasks"] is None  # unknown, not zero


def test_a_converted_root_never_vanishes_from_its_room_while_the_bindings_cannot_be_read(tmp_path, caplog, monkeypatch):
    """A Project room with a converted root (begun in Main) and a native one. Readable bindings: both are the room's
    roots, and the owner's room words reach both. Unreadable (an owed import): the snapshot names its gap, never the
    native root alone, which the single target rule would have taken; the words still reach the live roots this host
    admitted to the Project (the native one, as before the bindings moved into the store), never fewer, and the
    log names the gap and the count."""
    import logging
    from types import SimpleNamespace

    from ouroboros import owner_relay, store_bindings
    from tests._bindings import break_bindings, heal_bindings

    carried = []
    monkeypatch.setattr(owner_relay, "carry_room_context", lambda _drive, _chat, _mid, members, *_a, **_kw:
                        carried.append(sorted(member["task_id"] for member in members)))

    room = create_project(tmp_path, "alpha", name="Alpha")["chat_id"]
    write_task_result(tmp_path, "t-conv", "running", root_task_id="t-conv", chat_id=1)
    write_task_result(tmp_path, "t-nat", "running", root_task_id="t-nat", chat_id=room)
    bind_task_to_project(tmp_path, "t-conv", "alpha", origin={"absent": "system"})
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, PENDING=[], WORKERS={}, RUNNING={
        "t-conv": {"task": {"id": "t-conv", "type": "task", "chat_id": 1}},
        "t-nat": {"task": {"id": "t-nat", "type": "task", "chat_id": room, "project_id": "alpha"}}})
    snap = routing.addressable_roots(ctx)
    assert snap.gap == "" and sorted(row["task_id"] for row in snap.rows(room)) == ["t-conv", "t-nat"]
    server_owner_routing._carry_project_room_context(ctx, room, "alpha", room, "m-1", snap, "")
    assert carried == [["t-conv", "t-nat"]]
    break_bindings(tmp_path)
    store_bindings.forget(tmp_path)
    snap = routing.addressable_roots(ctx)
    assert snap.gap and snap.rows(room) == [], "unknown roots, never a room of one"
    with caplog.at_level(logging.WARNING, logger=server_owner_routing.__name__):
        server_owner_routing._carry_project_room_context(ctx, room, "alpha", room, "m-2", snap, "")
    assert carried[-1] == ["t-nat"], "the gap narrows nothing the admitted Project names"
    assert "reach the 1 live root(s) admitted to Project alpha" in caplog.text
    heal_bindings(tmp_path)


def test_web_project_context_requires_membership_when_numeric_chat_matches(tmp_path, monkeypatch):
    from ouroboros import owner_relay

    room = create_project(tmp_path, "relay-members")
    chat = room["chat_id"]
    bind_task_to_project(tmp_path, "bound-member", room["id"], origin={"absent": "system"})
    roots = routing.RootSnapshot(pairs=tuple((row, frozenset({chat})) for row in (
        {"task_id": "bound-member"},
        {"task_id": "admitted-member", "project_id": room["id"]},
        {"task_id": "unrelated-private"},
    )))
    relays = []
    ctx = _ctx(tmp_path, direct=lambda *_a, **_kw: None)
    monkeypatch.setattr(server_owner_routing, "addressable_roots", lambda _ctx: roots)
    monkeypatch.setattr(server_owner_routing, "_route_project_chat_to_running_task", lambda *_a, **_kw: "")
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))

    def carry(_drive, source, message, members, routed_to, *, reply=None, source_ref=None, delivery_unconfirmed=False,
              accepted_row=None):
        assert delivery_unconfirmed is False
        relays.append((source, message, [member["task_id"] for member in members], routed_to, source_ref))

    monkeypatch.setattr(owner_relay, "carry_room_context", carry)

    row = {"direction": "in", "chat_id": chat, "text": "A note for this Project",
           "ts": "2026-11-20T10:15:00+00:00", "client_message_id": "m-members"}
    from ouroboros.dialogue_store import append
    row = append(tmp_path, "chat", row).row
    _route(ctx, "m-members", chat_id=chat, row=row)

    assert relays == [(chat, "m-members", ["bound-member", "admitted-member"], "", owner_relay.owner_row_source(row)[0])]


@pytest.mark.parametrize("from_main", [False, True], ids=["project", "main-mirror"])
@pytest.mark.parametrize("split_busy", [False, True], ids=["root-snapshot", "snapshot-gap"])
def test_web_work_reply_carries_only_to_proved_project_members(tmp_path, monkeypatch, from_main, split_busy):
    from ouroboros import delegate_interactions, dialogue_store
    from ouroboros.chat_references import resolve_reply
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT, drain_owner_entries

    project = create_project(tmp_path, "project-members")
    chat = project["chat_id"]
    split = tmp_path / "other-drive"
    split.mkdir()
    tasks = {
        "target": _root("target", chat_id=chat, project_id=project["id"]),
        "admitted": _root("admitted", chat_id=chat, project_id=project["id"]),
        "converted": _root("converted"),
        # An owner-bot Main turn keeps its physical chat id, even when it equals a Project's number.
        "private-turn": _root("private-turn", chat_id=chat, _is_direct_chat=True, _project_scope_none=True),
        "unrelated-split": _root("unrelated-split", drive_root=str(split)),
    }
    for tid, task in tasks.items():
        write_task_result(tmp_path, tid, "running", chat_id=task["chat_id"], title=tid, root_task_id=tid)
        write_task_result(tmp_path, f"{tid}-helper", "running", parent_task_id=tid, root_task_id=tid,
                          delegation_role="subagent")
    bind_task_to_project(tmp_path, "converted", project["id"], origin={"absent": "system"})
    turns, frames = [], []
    ctx = _ctx(tmp_path, running={tid: {"task": task} for tid, task in tasks.items()},
               direct=lambda *args, **kwargs: turns.append((args, kwargs)))
    assert "private-turn" in {row["task_id"] for row in routing.addressable_roots(ctx).rows(chat)}
    if split_busy:
        status = task_store.task_drive_status

        def read_status(root, ids):
            if root == split:
                raise store.StoreBusy("unrelated split store busy", reason="contention")
            return status(root, ids)

        monkeypatch.setattr(task_store, "task_drive_status", read_status)
        assert routing.addressable_roots(ctx).gap == "StoreBusy"
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda _root, tree, _rows: frames.append(tree))
    source = 1 if from_main else chat
    reply = {**resolve_reply(tmp_path, "task:target"), "work_task_id": "target"}
    row = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "source": "web", "chat_id": source, "text": "Send the revised chart.",
        "ts": "2026-11-20T10:15:00+00:00", "client_message_id": "project-reply", "reply_to": reply,
    }).row
    _route(ctx, "project-reply", chat_id=source, row=row, reply_reference=reply)

    assert not turns
    [addressed] = drain_owner_entries(tmp_path, "target")
    assert addressed["work_reply"] is True
    heard = {"admitted"} if split_busy else {"admitted", "converted"}
    for tid in heard:
        [observer] = drain_owner_entries(tmp_path, tid)
        [member] = drain_owner_entries(tmp_path, f"{tid}-helper")
        assert observer["host_carried"] == {"went_to": "target", "context_only": True, PROJECT_REPLY_CONTEXT: True}
        assert member["host_carried"] == {"went_to": "target"} and member["owner_rows"][0]["text"] == row["text"]
    for tid in tasks.keys() - heard - {"target", "unrelated-split"}:
        assert drain_owner_entries(tmp_path, tid) == drain_owner_entries(tmp_path, f"{tid}-helper") == []
    assert sorted(frames) == sorted(heard | {"target"})


def test_a_room_row_reaches_the_other_live_roots_as_context_once_whatever_the_routing_outcome(tmp_path, monkeypatch):
    """Two live readers: the row is addressed to none and a labelled context entry lands in both, no corpus and no
    seal generation moves; a sole reader gets the addressed mail and the other root the context entry naming it;
    a sealed reader's refusal still writes the context entry once, under the head-routed marker; a late answer is
    my human's words too (routed to its asker's head, carried to the other root with its card); a press on a card is
    a typed act, not words: it follows its author's thread and reaches no other root."""
    from ouroboros import dialogue_store, owner_pause
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD
    from supervisor import queue as q

    room = create_project(tmp_path, "carry-room")
    chat = int(room["chat_id"])
    turns = []
    running = {tid: {"task": _root(tid, chat_id=chat, project_id=room["id"], drive_root=str(tmp_path)), "started_at": 1.0}
               for tid in ("root-a", "root-b")}
    for tid in running:
        write_task_result(tmp_path, tid, "running")
    ctx = _ctx(tmp_path, running=running, direct=lambda *_a, **kwargs: turns.append(kwargs["task_metadata"]))
    monkeypatch.setattr(server_owner_routing.threading, "Thread", _Now)
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    fence = {"token": "f" * 32, "root_task_id": "root-a", "task_id": "root-a", "status": "active", "owner_message_generation": 0}
    monkeypatch.setattr(q, "ACCEPTANCE_FENCES", {"root-a": fence})

    def arrives(client_message_id, text, **typed):
        row = {"chat_id": chat, "direction": "in", "ts": f"2026-10-01T00:0{client_message_id[-1]}:00Z", "text": text,
               "client_message_id": client_message_id, **typed}
        dialogue_store.append(tmp_path, "chat", row)
        _route(ctx, client_message_id, chat_id=chat, row=row, **typed)
        return format_address(row_address(row))

    def mail(tid):
        return {entry["msg_id"]: entry for entry in drain_owner_entries(tmp_path, tid)}

    first = arrives("m-1", "how is it going?")
    assert len(turns) == 1 and fence["owner_message_generation"] == 0  # a head decides; nothing was delivered
    for tid in ("root-a", "root-b"):
        [entry] = mail(tid).values()
        assert entry["msg_id"] == f"relay:carry-context:{first}:{tid}" and entry["source_task_id"] == tid
        assert entry["host_carried"] == {"went_to": ROUTED_BY_HEAD} and entry["relay"]["source"]["label"] == "carry-room"
        assert entry["owner_rows"][0]["text"] == "how is it going?" and entry["text"] == ""
    # The sole reader (the other root paused) takes the row as addressed mail; the other hears where it went.
    owner_pause.install_fence(tmp_path, "root-b", request_id="press-1")
    second = arrives("m-2", "and the charts?")
    assert len(turns) == 1 and fence["owner_message_generation"] == 1
    assert set(mail("root-a")) == {f"relay:carry-context:{first}:root-a", "m-2:root-a"}
    assert mail("root-b")[f"relay:carry-context:{second}:root-b"]["host_carried"] == {"went_to": "root-a"}
    assert "m-2:root-b" not in mail("root-b")
    # A sealed reader refuses the row: no addressed mail, and the context entry is still written once.
    fence["status"] = "sealed"
    third = arrives("m-3", "one more thing")
    assert len(turns) == 2 and fence["owner_message_generation"] == 1
    assert "m-3:root-a" not in mail("root-a")
    assert mail("root-a")[f"relay:carry-context:{third}:root-a"]["host_carried"] == {"went_to": ROUTED_BY_HEAD}
    assert mail("root-b")[f"relay:carry-context:{third}:root-b"]["host_carried"] == {"went_to": ROUTED_BY_HEAD}
    assert len(mail("root-a")) == 3 and len(mail("root-b")) == 3
    # A late answer: its asker's head (root-a, unsealed) takes it as addressed mail; the other root hears, as
    # context, where it went, with the card the accepted row kept; the head gets no second, context copy.
    fence["status"] = "active"
    running["root-a"]["task"]["metadata"] = {"late_answer": {"task_id": "asker", "quiz_id": "q0"}}
    card = {"quiz_id": "q1", "state": "answered", "answered_after_terminal": True, "question": "Which db?",
            "options": ["sqlite", "postgres"], "answered_index": 1}
    fourth = arrives("m-4", "2. postgres", late_answer={"task_id": "asker", "quiz_id": "q1",
                                                        "answer_snapshot": {"task_id": "asker", "quiz": card}})
    assert len(turns) == 2 and fence["owner_message_generation"] == 2 and "m-4:root-a" in mail("root-a")
    [context] = [entry for entry in mail("root-b").values() if fourth in entry["msg_id"]]
    assert context["msg_id"] == f"relay:carry-context:{fourth}:root-b" and context["host_carried"] == {"went_to": "root-a"}
    assert "Question was: Which db?" in context["relay"]["quotes"][0]["question_frame"]
    assert context["owner_rows"][0]["text"] == "2. postgres" and f"relay:carry-context:{fourth}:root-a" not in mail("root-a")
    # A press on a card: the same thread takes it; no root of the room hears it as context.
    fifth = arrives("m-5", "Book it", card_press={"task_id": "asker", "card_id": "card_" + "0" * 16, "request_id": "r1"})
    assert "m-5:root-a" in mail("root-a") and fence["owner_message_generation"] == 3
    assert not any(fifth in msg_id for tid in ("root-a", "root-b") for msg_id in mail(tid))
    assert len(mail("root-a")) == 5 and len(mail("root-b")) == 4


def test_a_split_reader_observes_canonical_pause_before_the_queue_latch(main_host):
    from ouroboros import owner_pause

    ctx, _ = main_host
    write_task_result(ctx.DRIVE_ROOT, "run-split", "running", child_drive_root=str(ctx.DRIVE_ROOT / "child-drive"))
    owner_pause.install_fence(ctx.DRIVE_ROOT, "run-split", request_id="pause-reader")
    readers = {r["task_id"] for r in routing.addressable_roots(ctx).rows() if r["room_reader"]}
    assert readers == {"run-a"}


def test_settlement_is_read_on_the_actors_own_drive(tmp_path):
    child = tmp_path / "child"
    child.mkdir()
    write_task_result(tmp_path, "running-in-child", "completed")  # settled canonically, its actor still runs
    write_task_result(child, "running-in-child", "running")
    write_task_result(tmp_path, "settled-in-child", "running")  # settled where it runs; copyback lags
    write_task_result(child, "settled-in-child", "completed")
    ctx = _ctx(tmp_path, running={
        "running-in-child": {"task": _root("running-in-child", drive_root=str(child))},
        "settled-in-child": {"task": _root("settled-in-child", child_drive_root=str(child))},
        "unknown-yet": {"task": _root("unknown-yet")},  # no row anywhere: unsettled, as an absent body was
    })

    assert [row["task_id"] for row in routing.addressable_roots(ctx).rows()] == ["running-in-child", "unknown-yet"]


def test_rows_of_a_chat_keep_the_membership_rule(tmp_path):
    room = create_project(tmp_path, "rows-room")
    bind_task_to_project(tmp_path, "bound", room["id"], origin={"absent": "system"})
    ctx = _ctx(tmp_path, running={tid: {"task": _root(tid, **fields)} for tid, fields in (
        ("bound", {}), ("main-only", {}), ("malformed", {"chat_id": "not-a-chat"}), ("chatless", {"chat_id": None}),
    )})
    snapshot = routing.addressable_roots(ctx)

    def ids(chat_id):
        return [row["task_id"] for row in snapshot.rows(chat_id)]

    assert ids(None) == ["bound", "main-only", "malformed", "chatless"]
    assert ids(1) == ["bound", "main-only"]  # its own chat, whatever room it is bound to
    assert ids(room["chat_id"]) == ["bound"]  # the binding's room
    assert ids(0) == ["main-only", "malformed", "chatless"]  # unbound: room 0, as the binding answers
    assert ids(5) == []
    rows = snapshot.rows(1)
    rows[0]["task_id"] = "edited"
    assert ids(1) == ["bound", "main-only"]  # callers get copies


def test_a_reading_direct_turn_replaces_its_own_queue_row(tmp_path, monkeypatch):
    queue_row = {"task": _root("same")}
    ctx = _ctx(tmp_path, running={"same": queue_row, "other": {"task": _root("other")}})
    direct = {"task_id": "same", "status": "running", "chat_id": 1, "direct_chat": True, "room_reader": True}
    monkeypatch.setattr(routing, "_active_direct_roots", lambda _ctx: [direct])

    assert [(row["task_id"], bool(row.get("direct_chat"))) for row in routing.addressable_roots(ctx).rows(1)] == [
        ("other", False), ("same", True)]
    monkeypatch.setattr(routing, "_active_direct_roots", lambda _ctx: [{**direct, "room_reader": False}])
    assert [(row["task_id"], bool(row.get("direct_chat"))) for row in routing.addressable_roots(ctx).rows(1)] == [
        ("same", False), ("other", False)]


def test_root_bindings_cost_one_addressed_read_with_unrelated_history(main_host, monkeypatch):
    from unittest.mock import Mock

    from ouroboros import conversation_lease, store_bindings
    from tests._bindings import _traced, save_bindings

    ctx, _ = main_host
    ctx.PENDING.extend([_root("helper", delegation_role="subagent"), _root("carrier", _presence_turn=True)])
    direct = [{"task_id": tid, "direct_chat": True, "chat_id": 0, "room_reader": True}
              for tid in ("run-a", "direct")]
    monkeypatch.setattr(routing, "_active_direct_roots", lambda _ctx: direct)
    turns = [{"task_id": tid, "local": local, "state": "running", "row": {"chat_id": 77}}
             for tid, local in (("local", True), ("closed", True), ("remote", False), ("unmoved", False))]
    monkeypatch.setattr(conversation_lease, "resolved_presence_turns", lambda _root: {"roots": turns})
    monkeypatch.setattr(conversation_lease, "author_intake_open", lambda _root, tid: tid == "local")
    monkeypatch.setattr(conversation_lease, "author_intake_accepting", lambda _root, tid: tid in {"remote", "unmoved"})

    keys = {"direct", "local", "pend-c", "remote", "run-a", "run-split", "unmoved"}
    costs = []
    placed = {"project_id": "atlas", "project_chat_id": 101}
    for count in (10, 2000):
        # Cold each time. A whole-map read also takes one statement, but steps over every unrelated row.
        save_bindings(ctx.DRIVE_ROOT, {"bindings": {
            **{f"old-{i}": placed for i in range(count)},
            **{tid: placed for tid in ("run-split", "pend-c", "direct", "local", "remote")},
            "closed": None, "done-d": None,
        }})
        steps = []
        with monkeypatch.context() as patch:
            reads = Mock(wraps=store_bindings.slim_rows)
            patch.setattr(store_bindings, "slim_rows", reads)
            statements = _traced(patch, steps=steps)
            snapshot = routing.addressable_roots(ctx)
        assert not snapshot.gap
        reads.assert_called_once_with(ctx.DRIVE_ROOT, keys, strict=True)
        assert sum("FROM task_bindings" in sql for sql in statements) == 1
        assert not any("binding_texts" in sql for sql in statements)
        costs.append(len(steps))
        assert [row["task_id"] for row in snapshot.rows()] == ["run-split", "pend-c", "run-a", "direct", "local", "remote"]
        assert [row["task_id"] for row in snapshot.rows(0)] == ["run-a", "direct"]
        assert [row["task_id"] for row in snapshot.rows(101)] == ["run-split", "pend-c", "direct", "local", "remote"]
        assert [(row["task_id"], row["project_id"], row["inline_presence"]) for row in snapshot.rows(77)] == [
            ("local", "atlas", True), ("remote", "atlas", True)]
    assert 0 < costs[0] and 0 < costs[1] <= 2 * costs[0], costs

    # A busy read after success must not reuse remembered addresses or retry by role.
    busy = Mock(side_effect=store.StoreBusy("bindings busy", reason="contention"))
    monkeypatch.setattr(store_bindings, "slim_rows_in", busy)
    assert routing.addressable_roots(ctx) == routing.RootSnapshot(gap="StoreBusy")
    busy.assert_called_once()


def test_presence_intake_precedes_binding_and_only_a_move_exposes_a_status_gap(tmp_path, monkeypatch):
    from ouroboros import conversation_lease, store_bindings
    from tests._bindings import save_bindings

    ctx = _ctx(tmp_path)
    fact = {"task_id": "author", "local": False, "state": "unreadable", "error": "StoreBusy", "row": {}}
    monkeypatch.setattr(conversation_lease, "resolved_presence_turns", lambda _root: {"roots": [fact]})
    monkeypatch.setattr(conversation_lease, "author_intake_accepting", lambda *_: False)
    calls = []
    _count(monkeypatch, store_bindings, "slim_rows", calls, key="bindings")
    assert routing.addressable_roots(ctx) == routing.RootSnapshot()
    assert calls == []  # no candidate keys

    monkeypatch.setattr(conversation_lease, "author_intake_accepting", lambda *_: True)
    assert routing.addressable_roots(ctx) == routing.RootSnapshot()  # unbound
    assert calls == ["bindings"]
    save_bindings(tmp_path, {"bindings": {"author": {"project_id": "atlas", "project_chat_id": 101}}})
    assert routing.addressable_roots(ctx) == routing.RootSnapshot(gap="OSError")
    fact["state"] = "preparing"
    assert routing.addressable_roots(ctx) == routing.RootSnapshot()


@pytest.mark.parametrize("damaged", [
    None, {"project_id": "atlas", "project_chat_id": "101"},
    {"task_id": "other", "project_id": "atlas", "project_chat_id": 101},
])
def test_a_damaged_direct_binding_makes_the_whole_snapshot_unknown(tmp_path, damaged):
    from tests._bindings import save_bindings

    save_bindings(tmp_path, {"bindings": {"damaged": damaged}})
    ctx = _ctx(tmp_path, pending=[_root("ordinary"), _root("damaged")])
    assert routing.addressable_roots(ctx) == routing.RootSnapshot(gap="InvalidBinding")


def test_root_rooms_respect_an_outer_binding_snapshot_and_a_later_failure(tmp_path):
    from ouroboros import store_bindings
    from tests._bindings import break_bindings, save_bindings

    ctx = _ctx(tmp_path, pending=[_root("task"), _root("retry", root_task_id="task")])
    save_bindings(tmp_path, {"bindings": {"task": {"project_id": "atlas", "project_chat_id": 101}}})
    with store_bindings.one_read():
        assert "task" in store_bindings.projection(tmp_path)
        break_bindings(tmp_path)
        snapshot = routing.addressable_roots(ctx)
        assert [row["task_id"] for row in snapshot.rows(101)] == ["task"]
        assert [row["task_id"] for row in snapshot.rows(0)] == ["retry"]  # no inherited binding
    assert routing.addressable_roots(ctx) == routing.RootSnapshot(gap="StoreMigrating")


def test_one_field_readers_take_the_typed_column_not_the_body(tmp_path, monkeypatch):
    from ouroboros.owner_mailbox import mailbox_drain_ended
    from supervisor import queue as q

    child = tmp_path / "child"
    write_task_result(tmp_path, "split", "running", child_drive_root=str(child))
    write_task_result(tmp_path, "done", "completed")
    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    decoded = []
    _count(monkeypatch, store, "materialize", decoded, key="body")
    _count(monkeypatch, task_store, "_decode", decoded, key="bodies")

    assert q._task_drive_for_task({"id": "split"}, "split") == child
    assert q._task_drive_for_task({"id": "absent"}, "absent") == tmp_path
    assert mailbox_drain_ended(tmp_path, "done") is True and mailbox_drain_ended(tmp_path, "split") is False
    assert mailbox_drain_ended(tmp_path, "absent") is False
    assert decoded == []


@pytest.fixture
def running_roots(tmp_path):
    running = {f"run-{index}": {"task": _root(f"run-{index}"), "started_at": float(index)} for index in range(6)}
    for tid in running:
        write_task_result(tmp_path, tid, "running")
    return _ctx(tmp_path, running=running)


def test_the_running_roots_pause_fences_cost_one_store_read(running_roots, monkeypatch):
    """Whether a running root still reads its room depends on its owner-Pause fence: one read of the store
    answers every root (one statement over ``json_each``), however many run; a paused root reads no input."""
    from ouroboros import owner_pause, store_hot_facts

    owner_pause.install_fence(running_roots.DRIVE_ROOT, "run-3", request_id="press-1")
    reads = []
    _count(monkeypatch, store_hot_facts, "_read_rows", reads, key="fences")

    readers = {row["task_id"]: row["room_reader"] for row in routing.addressable_roots(running_roots).rows()}

    assert readers == {**{f"run-{index}": True for index in range(6)}, "run-3": False}
    assert len(reads) == 1


def test_a_fence_store_that_cannot_answer_is_a_disclosed_gap(running_roots, monkeypatch):
    from ouroboros import store_hot_facts

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("index busy", reason="contention")

    monkeypatch.setattr(store_hot_facts, "_read_rows", busy)
    snapshot = routing.addressable_roots(running_roots)
    assert snapshot.gap == "StoreBusy" and snapshot.rows() == []

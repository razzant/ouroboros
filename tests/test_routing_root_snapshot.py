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
    def __init__(self, target, args=(), kwargs=None, daemon=False, name=None):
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


def test_a_binding_gap_retains_native_candidates_but_proves_no_sole_reader(tmp_path, caplog, monkeypatch):
    """A converted and a native root both qualify. With an owed import, only the native one
    remains a candidate for a fresh check at delivery. Neither may take the primary turn."""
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
    assert "checking 1 live candidate(s) admitted to Project alpha" in caplog.text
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
    ctx = _ctx(tmp_path, running={
        "bound-member": {"task": _root("bound-member")},
        "admitted-member": {"task": _root("admitted-member", chat_id=chat, project_id=room["id"])},
        "unrelated-private": {"task": _root("unrelated-private", chat_id=chat, _project_scope_none=True)},
    })
    monkeypatch.setattr(server_owner_routing, "addressable_roots", lambda _ctx: roots)
    monkeypatch.setattr(server_owner_routing, "_route_project_chat_to_running_task", lambda *_a, **_kw: "")
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))

    def carry(_drive, source, message, members, routed_to, *, reply=None, source_ref=None, delivery_unconfirmed=False,
              accepted_row=None, **kwargs):
        assert delivery_unconfirmed is False
        relays.append((source, message, [member["task_id"] for member in members], routed_to, source_ref))

    monkeypatch.setattr(owner_relay, "carry_room_context", carry)

    row = {"direction": "in", "chat_id": chat, "text": "A note for this Project",
           "ts": "2026-11-20T10:15:00+00:00", "client_message_id": "m-members"}
    from ouroboros.dialogue_store import append
    row = append(tmp_path, "chat", row).row
    _route(ctx, "m-members", chat_id=chat, row=row)

    assert relays == [(chat, "m-members", ["bound-member", "admitted-member"], "", owner_relay.owner_row_source(row)[0])]


@pytest.mark.parametrize("telegram", [False, True], ids=["ordinary", "telegram-room"])
@pytest.mark.parametrize("outage", [False, True], ids=["available", "binding-gap"])
def test_project_context_checks_the_opening_even_with_a_matching_folder(
        tmp_path, tmp_path_factory, monkeypatch, caplog, telegram, outage):
    from ouroboros import delegate_interactions, dialogue_store
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_row_source
    from ouroboros.project_admission import project_scope_admission
    from tests._bindings import break_bindings

    folder = str(tmp_path_factory.mktemp("garden").resolve())
    chat = create_project(tmp_path, "garden", working_dir=folder)["chat_id"]
    scope = project_scope_admission(tmp_path, workspace_root=folder)
    assert scope["project_id"] == "garden"
    write_task_result(tmp_path, "phone", "completed", chat_id=chat, _is_direct_chat=True,
                      metadata={"source": "skill:telegram", "client_message_id": f"tg:123:{chat}:8"})
    private = _root("from-phone", chat_id=chat, project_id="garden", _project_admission=scope,
                    workspace_root=folder, source="promote_chat_to_task",
                    metadata={"objective_author": {"kind": "task", "task_id": "phone"}})
    asleep = _root("asleep", chat_id=chat, project_id="garden",
                   _budget_pause={"reason": "sleep", "sleep": {"sleep_id": "s"}})
    for tid in ("from-phone", "asleep"):
        write_task_result(tmp_path, tid, "running", root_task_id=tid, chat_id=chat)
        write_task_result(tmp_path, tid + "-helper", "running", parent_task_id=tid,
                          root_task_id=tid, delegation_role="subagent")
    turns, frames = [], []
    damaged = _root("damaged", chat_id=chat, project_id="garden", _project_admission=None)
    ctx = _ctx(tmp_path, running={"from-phone": {"task": private}}, pending=[damaged, asleep],
               direct=lambda chat, *a, **kw: turns.append((chat, kw["task_metadata"]["project_id"])))
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda root, tree, rows: frames.append(tree))
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    if outage:
        break_bindings(tmp_path)
    ingress = 42 if telegram else chat
    mid = "tg:123:42:50" if telegram else "web-50"
    reply = {"address": "task:asleep", "telegram_room_chat_id": chat} if telegram else {}
    row = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "chat_id": ingress, "client_message_id": mid,
        "source": "skill:telegram" if telegram else "web", "text": "Check the dates.",
        "ts": "2026-12-30T10:15:00+00:00", **({"reply_to": reply} if telegram else {}),
    }).row
    server_owner_routing._route_owner_message(object(), ctx, {
        **row, "log_text": row["text"], "origin_message_ref": owner_row_source(row)[0],
        "accepted_source_row": row,
        "task_metadata": {"_host_operation": True, "reply_reference": reply} if telegram else {},
    })
    assert turns == [(chat, "garden")]
    assert not drain_owner_entries(tmp_path, "from-phone")
    assert not drain_owner_entries(tmp_path, "from-phone-helper")
    assert not drain_owner_entries(tmp_path, "damaged")
    if outage:
        assert "binding unavailable at delivery to asleep" in caplog.text
        assert not drain_owner_entries(tmp_path, "asleep") and not drain_owner_entries(tmp_path, "asleep-helper")
        assert frames == []
        return
    for tid in ("asleep", "asleep-helper"):
        [entry] = drain_owner_entries(tmp_path, tid)
        assert entry["host_carried"]["went_to"] == ROUTED_BY_HEAD
        assert entry["owner_rows"][0]["chat_id"] == ingress
        assert entry["owner_rows"][0]["client_message_id"] == mid
    assert frames == ["asleep"]


@pytest.mark.parametrize("before,after", [(True, True), (False, True), (True, False), (False, False)])
def test_context_follows_moves_after_the_roster(tmp_path, monkeypatch, before, after):
    from ouroboros import conversation_lease as lease, owner_relay

    chat = create_project(tmp_path, "here")["chat_id"]
    create_project(tmp_path, "away")
    ctx = _ctx(tmp_path, running={
        "joining": {"task": _root("joining")},
        "leaving": {"task": _root("leaving", chat_id=chat, project_id="here")},
    })
    facts = [{"task_id": state, "state": state, "local": False, "row": {"chat_id": 42}}
             for state in ("running", "preparing", "unreadable")]
    monkeypatch.setattr(lease, "resolved_presence_turns", lambda root: {"roots": facts})
    monkeypatch.setattr(lease, "author_intake_accepting", lambda *_a: before)
    roots = routing.addressable_roots(ctx)
    assert not roots.gap
    monkeypatch.setattr(lease, "author_intake_accepting", lambda *_a: after)
    for tid in ("joining", "running", "preparing", "unreadable", "leaving"):
        bind_task_to_project(tmp_path, tid, "away" if tid == "leaving" else "here",
                             origin={"absent": "system"})
    carried = []
    monkeypatch.setattr(owner_relay, "carry_room_context", lambda root, chat, mid, members, *a, **kw:
                        carried.extend(r["task_id"] for r in members))
    server_owner_routing._carry_project_room_context(ctx, chat, "here", chat, "m", roots, "")
    assert sorted(carried) == (["joining", "running"] if after else ["joining"])


@pytest.mark.parametrize("moved", [False, True], ids=["native", "moved-before-mail"])
def test_binding_outage_at_context_append_withholds_only_that_tree(tmp_path, monkeypatch, moved):
    from contextlib import contextmanager
    from ouroboros import delegate_interactions, dialogue_store, store_bindings, task_custody
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import ROUTED_BY_HEAD, owner_row_source

    here = create_project(tmp_path, "here")["chat_id"]
    away = create_project(tmp_path, "away")["chat_id"]
    sleep = {"reason": "sleep", "sleep": {"sleep_id": "s"}}
    observers = [_root(tid, chat_id=here, project_id="here", _budget_pause=sleep) for tid in ("first", "second")]
    for tid in ("first", "second"):
        write_task_result(tmp_path, tid, "running", root_task_id=tid, chat_id=here)
        write_task_result(tmp_path, tid + "-helper", "running", parent_task_id=tid,
                          root_task_id=tid, delegation_role="subagent")
    turns, frames, faulted = [], [], []
    ctx = _ctx(tmp_path, pending=observers,
               direct=lambda chat, *a, **kw: turns.append((chat, kw["task_metadata"]["project_id"])))
    monkeypatch.setattr(delegate_interactions, "place_at_receipt", lambda root, tree, rows: frames.append(tree))
    monkeypatch.setattr(routing, "_recent_root_results", lambda *_a: ([], {}))
    real_mail = task_custody.task_mail_lock

    def busy(*args, **kwargs):
        faulted.append("first")
        raise store.StoreBusy("bindings busy", reason="contention")

    @contextmanager
    def mail(drive, tid, *args, **kwargs):
        if tid == "first" and not faulted:
            if moved:
                bind_task_to_project(tmp_path, "first", "away", origin={"absent": "system"})
            with real_mail(drive, tid, *args, **kwargs) as held, monkeypatch.context() as patch:
                patch.setattr(store_bindings, "slim_rows_in", busy)
                yield held
        else:
            with real_mail(drive, tid, *args, **kwargs) as held:
                yield held

    monkeypatch.setattr(task_custody, "task_mail_lock", mail)

    def send(chat, mid):
        row = dialogue_store.append(tmp_path, "chat", {
            "direction": "in", "chat_id": chat, "client_message_id": mid,
            "source": "web", "text": mid, "ts": "2026-12-30T10:15:00+00:00"}).row
        server_owner_routing._route_owner_message(object(), ctx, {
            **row, "log_text": row["text"], "origin_message_ref": owner_row_source(row)[0], "accepted_source_row": row})

    def received(tid):
        rows = drain_owner_entries(tmp_path, tid)
        assert all(entry["host_carried"]["went_to"] == ROUTED_BY_HEAD for entry in rows)
        return [entry["owner_rows"][0]["client_message_id"] for entry in rows]

    send(here, "m-1")
    assert faulted == ["first"] and turns == [(here, "here")]
    assert received("first") == received("first-helper") == []
    assert received("second") == received("second-helper") == ["m-1"]
    assert frames == ["second"]
    send(here, "m-2")
    assert turns == [(here, "here"), (here, "here")]
    assert received("second") == received("second-helper") == ["m-1", "m-2"]
    if not moved:
        assert received("first") == received("first-helper") == ["m-2"]
        assert frames == ["second", "first", "second"]
    else:
        assert received("first") == received("first-helper") == []
        assert frames == ["second", "second"]
        send(away, "m-3")
        assert turns[-1] == (away, "away")
        assert received("first") == received("first-helper") == ["m-3"]
        assert frames == ["second", "second", "first"]


@pytest.mark.parametrize("role", ["reader", "observer", "unconfirmed", "moved", "unrelated"])
def test_ordinary_mail_reaches_a_retrys_tree_at_receipt(tmp_path, monkeypatch, role):
    """Bind only the old attempt for a real retry. A separate work has its own binding
    and cannot borrow the old tree by naming it. Check mail before and after the drain."""
    import json
    from types import SimpleNamespace

    from ouroboros import delegate_custody, delegate_interactions, dialogue_store, owner_mailbox, task_custody
    from ouroboros.owner_relay import owner_row_address
    from ouroboros.projects_registry import project_id_for_task
    from tests._delegate_start_shared import _Stub, _install, _open_run
    from tests._helper_owner_words_shared import _drain, _root as worker_root

    chat = create_project(tmp_path, "here")["chat_id"]
    lineage = dict(root_task_id="first", original_task_id="first", timeout_retry_from="first",
                   supersedes_task_id="first")
    write_task_result(tmp_path, "first", "interrupted", chat_id=1, delegation_role="root", root_task_id="first",
                      **({} if role == "unrelated" else {"superseded_by": "second", "retry_task_id": "second"}))
    write_task_result(tmp_path, "second", "running", chat_id=1, delegation_role="root", **lineage)
    bind_task_to_project(tmp_path, "second" if role == "unrelated" else "first", "here", origin={"absent": "system"})
    observer = role in ("observer", "unconfirmed", "moved")
    task = _root("second", **lineage, _owner_hold=observer)
    running = {"second": {"task": task}}
    if observer:
        running["answerer"] = {"task": _root("answerer", project_id="here", chat_id=chat)}
    turns, acks = [], []
    ctx = _ctx(tmp_path, running=running, direct=lambda *a, **kw: turns.append(a))
    monkeypatch.setattr(delegate_custody, "_CUSTODY", {})
    monkeypatch.setattr(delegate_interactions, "threading", SimpleNamespace(Thread=_Now))
    stub = _install(monkeypatch, _Stub(result={"outcome": "delivered", "reason": ""}))
    for helper, parent in (("early", "first"), ("late", "second")):
        write_task_result(tmp_path, helper, "running", parent_task_id=parent, root_task_id="first",
                          delegation_role="subagent")
    for starter in ("early", "late", "second"):
        _open_run(tmp_path, f"run-{starter}", task_id=starter, root_task_id="first")
    _open_run(tmp_path, "run-review", task_id="early", root_task_id="first", source="review_substrate")
    _open_run(tmp_path, "run-elsewhere", task_id="elsewhere", root_task_id="elsewhere")

    if role == "unconfirmed":
        append = owner_mailbox.append_jsonl

        def lose_confirmation(path, *args, **kwargs):
            return append(path, *args, **kwargs) and path != owner_mailbox._mailbox_path(tmp_path, "answerer")

        monkeypatch.setattr(owner_mailbox, "append_jsonl", lose_confirmation)
    elif role == "moved":
        create_project(tmp_path, "away")
        lock = task_custody.task_mail_lock

        def move_before_append(root, tid, **kwargs):
            if tid == "second":
                bind_task_to_project(root, tid, "away", origin={"absent": "system"})
            return lock(root, tid, **kwargs)

        monkeypatch.setattr(task_custody, "task_mail_lock", move_before_append)

    row = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "chat_id": chat, "source": "web", "client_message_id": "correction",
        "ts": "2026-12-30T10:15:00+00:00", "text": "Include the early measurements."}).row
    address = owner_row_address(row)
    _route(ctx, "correction", chat_id=chat, row=row, bridge=SimpleNamespace(broadcast=acks.append),
           root_task_id="elsewhere")

    def mail(tid):
        return owner_mailbox.mail_records(owner_mailbox._mailbox_path(tmp_path, tid))

    target = "answerer" if observer else "second"
    quiet = role == "unconfirmed"
    [ack] = acks
    assert (ack["target"], ack["status"]) == (target, "unconfirmed" if quiet else "delivered")
    assert not turns and not mail("first")
    [primary] = mail(target)
    assert (primary["kind"], primary["msg_id"], primary["text"]) == ("owner_text", f"correction:{target}", row["text"])
    if role == "moved":
        assert project_id_for_task(tmp_path, "second", strict=True) == "away"
        assert not mail("second") and not mail("early") and not mail("late") and not stub.posts
        return
    if role == "unrelated":  # no reciprocal retry: a root id alone cannot reach the earlier tree
        assert not mail("early") and not any(post["run_id"] == "run-early" for post in stub.posts)
        return

    fact = {"went_to": target if observer else ""}
    if quiet:
        fact.update(context_only=True, delivery_unconfirmed=True, project_reply_context=True)
    if observer:
        [copy] = mail("second")
        assert copy["host_carried"] == fact and copy["source_task_id"] == "second"
    kind = "carry-context" if observer else "carry"
    for helper in ("early", "late"):
        [entry] = mail(helper)
        assert entry["msg_id"] == f"relay:{kind}:{address}:{helper}" and entry["source_task_id"] == "first"
        assert entry["host_carried"] == fact and entry["owner_rows"][0]["text"] == row["text"]
        assert not owner_mailbox.asks_this_work(entry) and owner_mailbox.passive_mail(entry) == quiet
    assert sorted(post["run_id"] for post in stub.posts) == ([] if quiet else ["run-early", "run-late", "run-second"])
    for post in stub.posts:
        frame = json.loads(post["text"])["frame"]
        assert frame["owner_words"]["address"] == address and post["run_id"] == "run-" + frame["source_task_id"]

    worker = worker_root(tmp_path, metadata=task, owner_said=False)
    worker.task_id, worker.task_attempt = "second", 1
    messages, _ = _drain(worker)
    assert row["text"] in str(messages)
    delegate_interactions.place_rows_into_runs(worker)
    assert len(mail("second")) == len(mail("early")) == len(mail("late")) == 1
    assert len(stub.posts) == (0 if quiet else 3)


def test_move_away_just_before_context_append_reaches_neither_root_nor_helper(tmp_path, monkeypatch):
    from ouroboros import dialogue_store, owner_relay
    from ouroboros.owner_mailbox import drain_owner_entries

    chat = create_project(tmp_path, "here")["chat_id"]
    create_project(tmp_path, "away")
    task = _root("leaving", chat_id=chat, project_id="here")
    write_task_result(tmp_path, "leaving", "running", chat_id=chat)
    write_task_result(tmp_path, "helper", "running", parent_task_id="leaving", root_task_id="leaving",
                      delegation_role="subagent")
    row = dialogue_store.append(tmp_path, "chat", {
        "direction": "in", "chat_id": chat, "client_message_id": "m-move", "source": "web",
        "text": "For this room.", "ts": "2026-12-30T10:15:00+00:00"}).row
    ctx = _ctx(tmp_path, running={"leaving": {"task": task}})
    send, calls = owner_relay.write_relay, []

    def moving(root, tid, **kwargs):
        calls.append(tid)
        if tid == "leaving":
            bind_task_to_project(root, tid, "away", origin={"absent": "system"})
        return send(root, tid, **kwargs)

    monkeypatch.setattr(owner_relay, "write_relay", moving)
    server_owner_routing._carry_project_room_context(ctx, chat, "here", chat, "m-move",
        routing.addressable_roots(ctx), "", source_ref=owner_relay.owner_row_source(row)[0], accepted_row=row)
    assert calls == ["leaving"]
    assert not drain_owner_entries(tmp_path, "leaving") and not drain_owner_entries(tmp_path, "helper")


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

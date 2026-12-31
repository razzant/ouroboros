"""The addresses in Main's recent dialogue survive a move, an import and changes to other work."""
import contextlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros import chat_chain, dialogue_import, dialogue_store as ds, project_admission
from ouroboros import projects_registry as registry, room_membership, routing_dialogue, store, store_bindings
from ouroboros import server_routing_context as routing
from ouroboros.chat_references import TELEGRAM_SOURCE
from ouroboros.project_dialogue import build_owner_message_ref
from ouroboros.task_results import write_task_result
from ouroboros.tools.chronicle import chronicle_tools
from ouroboros.tools.registry import ToolContext
from tests._bindings import break_bindings, save_bindings
from tests._cost_meter import GAP_JITTER, CostMeter, tagged, vm_allowance
from tests._dialogue import import_all, seed


def _world(root, **bindings):
    path = registry._registry_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"projects": [{"id": "alpha", "chat_id": 71}, {"id": "beta", "chat_id": 82},
                                             {"id": "other", "chat_id": 93}]}), encoding="utf-8")
    save_bindings(root, {"bindings": bindings})


def _binding(task, chat=71):
    return dict(task_id=task, project_id={71: "alpha", 82: "beta"}[chat], project_chat_id=chat)


def _row(name, **fields):
    return {"ts": "2026-10-17T00:00:00Z", "chat_id": 1, "direction": "out",
            "client_message_id": name, "text": f"  {name} · words\n", **fields}


def _expected(row, room):
    address = chat_chain.format_address(chat_chain.row_address(row))
    return {"direction": row["direction"], "ts": row["ts"], "chat_id": row["chat_id"],
            "chars": len(row["text"].strip()), "client_message_id": row["client_message_id"],
            "task_id": row.get("task_id", ""),
            "reader": {"tool": "memory_read", "arguments": {
                "room_id": str(room), "rows": True, "from": address, "to": address}}}


def _read(root):
    rows, gaps = [], set()
    routing_dialogue._recent_routing_dialogue(root, rows, gaps)
    return rows, gaps


def _assert_issued_readers(root, shown_rows, originals):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="reader", current_chat_id=1)
    handlers = {entry.name: entry.handler for entry in chronicle_tools()}
    for item, original in zip(shown_rows, originals, strict=True):
        reader = item["reader"]
        read, args = handlers[reader["tool"]], reader["arguments"]
        shown = read(ctx, **args)
        assert f"{args['from']}] {original['text']}" in shown
        for candidate in {"1", "71", "82"} - {args["room_id"]}:
            refused = read(ctx, **{**args, "room_id": candidate})
            assert "did not return that row" in refused and original["text"].strip() not in refused


def test_spoken_window_retains_written_ids_through_move_and_deletion(tmp_path):
    chat = registry.create_project(tmp_path, "garden", settings={})["chat_id"]
    ds.append(tmp_path, "chat", _row("outside", task_id="older"))
    spoken = [_row(f"word-{i}", task_id="turn", chat_id="1" if i % 2 else 777) for i in range(20)]
    for row in spoken:
        ds.append(tmp_path, "chat", row)
        ds.append(tmp_path, "chat", _row("silent", text=" \t\n", task_id="blank"))
    assert _read(tmp_path) == ([_expected(r, r["chat_id"]) for r in spoken], set())
    registry.bind_task_to_project(tmp_path, "turn", "garden", origin={"absent": "system"})
    expected = [_expected(r, chat) for r in spoken]
    assert _read(tmp_path) == (expected, set())
    registry.begin_project_deletion(tmp_path, "garden")
    assert _read(tmp_path) == (expected, set())
    registry.complete_project_deletion(tmp_path, "garden")
    assert _read(tmp_path) == (expected, set())


def test_history_uses_each_rows_own_links_and_the_nearest_stored_parent(tmp_path):
    _world(tmp_path, ancestor=_binding("ancestor"), nearer=_binding("nearer", 82),
           legacy={**_binding("legacy"), "project_chat_id": "71"})
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task(dict(task_id="grandchild", status="running", parent_task_id="middle", root_task_id="ancestor"))
        txn.store_task(dict(task_id="middle", status="running", parent_task_id="nearer"))
        txn.store_task(dict(task_id="admitted", status="running", chat_id=" 82 "))
        txn.store_task(dict(task_id="leaf", status="running", root_task_id="ancestor"))
        txn.store_task(dict(task_id="padded", status="running", parent_task_id=" nearer "))
        assert txn.row("padded", "parent_task_id") == "nearer"
        txn.conn.execute("UPDATE tasks SET parent_task_id=' nearer ' WHERE task_id='padded'")
    cases = [
        (_row("closer", task_id="grandchild"), 82),
        (_row("exact stored link", task_id="padded"), 1),
        (_row("normalized hint", task_id="padded", parent_task_id=" nearer "), 82),
        (_row("root", task_id="leaf"), 71),
        (_row("stamped", task_id="absent", parent_task_id="middle", root_task_id="ancestor"), 82),
        (_row("bare", task_id="absent"), 1),
        (_row("hint", task_id="unseen", root_task_id="ancestor"), 71),
        (_row("born", task_id="admitted"), 82),
        (_row("string binding", task_id="legacy", chat_id="777"), 777),
        (_row("still in Main", task_id="free", chat_id="71", logical_room_chat_id=1), 1),
        (_row("since moved", task_id="nearer", chat_id="71", logical_room_chat_id=1), 82),
        (_row("notice", task_id="nearer", type="project_handoff"), 1),
        (_row("hidden", chat_id=0), 0),
        (_row("peer", direction="in", chat_id=-7, reply_to={"address": "peer address"}), -7),
        (_row("outside", direction="in", source="presence", chat_id=777, reply_to={"address": "external"}), 777),
    ]
    for row, _ in cases:
        ds.append(tmp_path, "chat", row)
    assert _read(tmp_path) == ([_expected(*case) for case in cases], set())


def test_a_reply_uses_the_host_decision_and_keeps_its_original_address(tmp_path):
    _world(tmp_path, own=_binding("own", 82), target=_binding("target"))
    owner = _row("tg:71:4", direction="in", source=TELEGRAM_SOURCE, chat_id=71)
    ds.append(tmp_path, "chat", owner)
    address = chat_chain.format_address(chat_chain.row_address(owner))
    # The Reply's work belongs to 82. An additional appearance in 71
    # wins the tie unless that number was only the bridge's physical address.
    expected = [_expected(owner, 1)]
    for name, ref, room in [
        ("work card", {"address": "task:target"}, 71),
        ("stamped", {"target_home": "none", "work_task_id": "target"}, 71),
        ("written", {"target_home": "room", "chat_id": "71"}, 71),
        ("legacy wire", {"target_home": "room", "chat_id": 71, "role": "user", "address": address}, 82),
        ("chosen room", {"telegram_room_chat_id": 71, "address": "unused"}, 71),
        ("no room", {"telegram_room_chat_id": 0, "work_task_id": "target"}, 82),
        ("unresolved", {"unresolved": True, "address": "unused"}, 82),
    ]:
        row = _row(name, direction="in", task_id="own", reply_to=ref)
        ds.append(tmp_path, "chat", row)
        expected.append(_expected(row, room))
    assert _read(tmp_path) == (expected, set())


def test_old_private_contact_stamp_follows_only_the_exact_target(tmp_path):
    _world(tmp_path, writer=_binding("writer"), own=_binding("own", 82))
    contact = _row("contact", task_id="writer", presence_contact={
        "task_id": "writer", "binding_id": "place", "source_event_id": "event"})
    saved = ds.append(tmp_path, "chat", contact)
    reply = _row("reply", direction="in", task_id="own", reply_to={
        "address": chat_chain.format_address(chat_chain.row_address(contact)),
        "role": "assistant", "target_home": "none", "task_id": "writer", "chat_id": 1})
    ds.append(tmp_path, "chat", reply)
    assert _read(tmp_path) == ([_expected(contact, 1), _expected(reply, 71)], set())
    revised = ds.revise_text(tmp_path, "chat", saved.seq, "Updated")
    assert _read(tmp_path) == ([_expected(revised, 1), _expected(reply, 82)], set())


def test_unproved_reply_opening_keeps_the_speakers_own_room(tmp_path):
    _world(tmp_path, own=_binding("own", 82))
    write_task_result(tmp_path, "writer", "running", chat_id=71, metadata={"origin_task_id": "lost"})
    reply = _row("reply", direction="in", task_id="own", reply_to={"work_task_id": "writer", "chat_id": 71})
    ds.append(tmp_path, "chat", reply)
    assert _read(tmp_path) == ([_expected(reply, 82)], {"A Reply's saved target could not be placed"})
    write_task_result(tmp_path, "lost", "running", chat_id=71)
    assert _read(tmp_path) == ([_expected(reply, 71)], set())


@pytest.mark.parametrize("damage", [
    "set aside", "target set aside", "broken predecessor", "broken target", "array", "wrong id", "bad status", "bad origin",
    "followup binding", "binding import", "quarantine", "legacy address", "overflow", "unencodable stamp",
])
def test_unreadable_reply_fact_keeps_independent_readers_and_main_manifest(tmp_path, damage):
    from ouroboros.store_import import OCCUPIED

    _world(tmp_path, own=_binding("own", 82), launcher=_binding("launcher"))
    target = dict(task_id="writer", status="running", chat_id=71)
    if damage in ("set aside", "broken predecessor", "bad origin"):
        target["metadata"] = {"origin_task_id": "bad/id" if damage == "bad origin" else "earlier"}
    if damage == "followup binding":
        # Before room_proven, the launcher's move could establish the follow-up's opening.
        target.update(project_id="alpha", actor_id="scheduler", metadata={
            "source": "task_followup", "origin_task_id": "launcher", "resource_intent": {"kind": "explicit_none"},
            "schedule_occurrence": {"claimed_at": "2026-10-17T00:00:00Z"}})
    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task(dict(task_id="finished", status="completed", ts="2026-10-17T00:00:00Z"))
        if damage == "quarantine":  # the importer also removed the task's lineage
            txn.set_meta(OCCUPIED, {"writer": "quarantined_before_import"})
            assert txn.row("writer", "chat_id") is None
        else:
            txn.store_task(target)
            assert txn.row("writer", "chat_id") == "71"
        if damage == "set aside":
            txn.set_meta(OCCUPIED, {"earlier": "quarantined_before_import"})
        elif damage == "target set aside":
            # The addressed chat is still available to the lineage read.
            txn.conn.execute("DELETE FROM task_bodies WHERE task_id='writer'")
            txn.set_meta(OCCUPIED, {"writer": "quarantined_before_import"})
        elif damage == "broken predecessor":
            txn.store_task(dict(task_id="earlier", status="running", chat_id=71))
            txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='earlier'")
        elif damage == "followup binding":
            txn.conn.execute("UPDATE task_bindings SET facts='{' WHERE task_id='launcher'")
        elif damage in ("broken target", "array", "wrong id", "bad status"):
            body = {"broken target": "{", "array": "[]", "wrong id": '{"task_id":"other","status":"running"}',
                    "bad status": '{"task_id":"writer","status":42}'}[damage]
            txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='writer'", (body,))

    bad = {"legacy address": "bad", "overflow": "row:9223372036854775808@x#0123456789ab",
           "unencodable stamp": "row:71@\udcff#0123456789ab"}
    ref = {"address": bad[damage]} if damage in bad else {"work_task_id": "writer", "chat_id": 71}
    reply = _row("reply", direction="in", task_id="own", reply_to=ref)
    bridge = _row("tg:71:4", direction="in", source=TELEGRAM_SOURCE, chat_id=71, reply_to=ref)
    after = _row("after", task_id="own")
    for row in (reply, bridge, after):
        ds.append(tmp_path, "chat", row)
    if damage == "binding import":
        break_bindings(tmp_path)

    roots = routing.RootSnapshot((({"task_id": "running"}, {1}),))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path)
    manifest = routing._decision_turn_metadata(ctx, 1, "", {}, roots, decided_project_id="")["main_routing_manifest"]
    assert "error" not in manifest
    assert {p["project_id"] for p in manifest["projects"]} == {"alpha", "beta", "other"}
    assert manifest["root_tasks"] == [{"task_id": "running"}]
    assert "finished" in {result["task_id"] for result in manifest["final_results"]}
    room = 1 if damage == "binding import" else 82
    assert manifest["recent_canonical_dialogue"] == [_expected(reply, room), _expected(bridge, 1), _expected(after, room)]
    gap = (chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"] if damage in ("followup binding", "binding import")
           else "A Reply's saved target could not be placed")
    assert manifest["omissions"]["dialogue_gaps"] == [gap]
    if damage != "binding import":  # no proof of the speaker's move while all bindings are unavailable
        _assert_issued_readers(tmp_path, manifest["recent_canonical_dialogue"], (reply, bridge, after))


@pytest.mark.parametrize("chat", [-(1 << 63), 0, (1 << 63) - 1])
def test_legacy_reply_accepts_the_full_sqlite_room_range_and_opaque_stamps(tmp_path, chat):
    _world(tmp_path, writer=_binding("writer"), own=_binding("own", 82))
    target = _row("before", chat_id=chat, ts="spring#🌱", task_id="writer")
    ds.append(tmp_path, "chat", target)
    ref = {"address": chat_chain.format_address(chat_chain.row_address(target))}
    reply = _row("reply", direction="in", task_id="own", reply_to=ref)
    ds.append(tmp_path, "chat", reply)
    rows, gaps = _read(tmp_path)
    assert not gaps and rows[-1] == _expected(reply, 71)


def test_bad_binding_cannot_erase_the_other_membership(tmp_path):
    _world(tmp_path, broken=None, moved=_binding("moved", 82))
    own = _row("own", direction="in", task_id="moved", reply_to={"work_task_id": "broken"})
    extra = _row("extra", direction="in", task_id="broken", reply_to={"work_task_id": "moved"})
    bridge = _row("tg:71:4", direction="in", source=TELEGRAM_SOURCE, chat_id=71, reply_to={"work_task_id": "broken"})
    for row in (own, extra, bridge):
        ds.append(tmp_path, "chat", row)
    assert _read(tmp_path) == ([_expected(own, 82), _expected(extra, 82), _expected(bridge, 1)],
                               {chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"]})


@pytest.mark.parametrize("damage", ["missing", "no readable rows", "invalid JSON", "I/O error"])
def test_independent_reservation_failure_keeps_the_manifest_and_written_readers(tmp_path, damage):
    _world(tmp_path, moved=_binding("moved"))
    moved = _row("moved", task_id="moved", chat_id="777")
    bridge = _row("tg:71:4", direction="in", source=TELEGRAM_SOURCE, chat_id=71)
    for row in (moved, bridge):
        ds.append(tmp_path, "chat", row)
    write_task_result(tmp_path, "finished", "completed", result="Done")
    roots = routing.RootSnapshot((({"task_id": "running"}, {1}),))
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path)
    window = routing._routing_projects(tmp_path, foreground=True)
    path = registry._registry_path(tmp_path)
    if damage == "missing":
        registry._registry_witness_path(tmp_path).touch()
        path.unlink()
    elif damage == "no readable rows":
        path.write_text('{"projects":[null,{"id":"bad","chat_id":true}]}', encoding="utf-8")
    elif damage == "invalid JSON":
        path.write_text("{", encoding="utf-8")
    else:
        path.unlink()
        path.mkdir()

    manifest = routing._main_routing_manifest(ctx, roots, foreground=True, project_window=window)
    assert {p["project_id"] for p in manifest["projects"]} == {"alpha", "beta", "other"}
    assert manifest["omissions"]["projects"] == 0 and "error" not in manifest
    assert manifest["root_tasks"] == [{"task_id": "running"}]
    assert [r["task_id"] for r in manifest["final_results"]] == ["finished"]
    assert manifest["recent_canonical_dialogue"] == [_expected(moved, 777), _expected(bridge, 71)]
    assert manifest["omissions"]["dialogue_gaps"] == ["Project reservations unavailable; recent dialogue rooms unknown"]


def test_an_ambiguous_reply_destination_does_not_hide_the_other_readers(tmp_path):
    _world(tmp_path, own=_binding("own", 82))
    write_task_result(tmp_path, "writer", "running", chat_id=71)
    records = [dict(id=pid, chat_id=chat) for pid, chat in [("alpha", 71), ("rival", 71), ("beta", 82)]]
    registry._registry_path(tmp_path).write_text(json.dumps({"projects": records}), encoding="utf-8")
    reply = _row("reply", direction="in", task_id="own", reply_to={"work_task_id": "writer", "chat_id": 71})
    intact = _row("after", task_id="own")
    for row in (reply, intact):
        ds.append(tmp_path, "chat", row)
    assert _read(tmp_path) == ([_expected(reply, 82), _expected(intact, 82)],
                               {chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"]})


@pytest.mark.parametrize("mismatch", [False, True])
def test_importing_a_reply_opening_keeps_the_rest_of_the_window(tmp_path, mismatch):
    _world(tmp_path, own=_binding("own", 82))
    opener = _row("tg:71:4", direction="in", source=TELEGRAM_SOURCE, chat_id=71)
    ref = build_owner_message_ref(**{k: opener[k] for k in ("chat_id", "client_message_id", "ts", "text")})
    write_task_result(tmp_path, "writer", "running", chat_id=71, metadata={"origin_message_ref": ref})
    reply = _row("reply", direction="in", task_id="own", reply_to={"work_task_id": "writer", "chat_id": 71})
    rest = [_row(f"after-{i}", task_id="own") for i in range(19)]
    seed(tmp_path, archives={"chat_20261016T000000.jsonl": [opener]}, live={"chat": [reply, *rest]})
    ds.ensure(tmp_path)
    [segment] = dialogue_import.pending_segments(tmp_path)
    expected = [_expected(r, 82) for r in (reply, *rest)]
    assert _read(tmp_path) == (expected, {"history is still importing"})
    if mismatch:
        (tmp_path / "archive" / segment["name"]).write_text("changed after cutover\n", encoding="utf-8")
    dialogue_import.import_segment(tmp_path, "chat", segment["name"])
    assert _read(tmp_path) == (expected, {"a segment could not be imported"} if mismatch else set())


@pytest.mark.parametrize("failure", [store.StoreError, store.StoreBusy, store.StoreMigrating])
def test_an_import_does_not_explain_an_unrelated_read_error(tmp_path, failure):
    _world(tmp_path)
    seed(tmp_path, archives={"progress_20261016T000000.jsonl": [_row("archive")]})
    ds.append(tmp_path, "chat", _row("live", direction="in", reply_to={"work_task_id": "target"}))
    assert dialogue_import.pending_segments(tmp_path)
    for module, name in ((store_bindings, "slim_rows_in"), (room_membership, "reply_project"),
                         (room_membership, "row_rooms")):
        with patch.object(module, name, side_effect=failure("other store")), pytest.raises(failure, match="other store"):
            _read(tmp_path)


def test_one_placement_read_includes_misses_and_rejects_other_keys(tmp_path, monkeypatch):
    _world(tmp_path, parent=_binding("parent"))
    row = _row("before", task_id="child", parent_task_id="parent")
    ds.append(tmp_path, "chat", row)
    ds.append(tmp_path, "chat", _row("empty", task_id="blank", text=""))
    membership = room_membership.row_rooms
    seen = []

    def move_between_reads(written, view, projects, rooms, **kwargs):
        assert set(projects) == {71}
        with pytest.raises(KeyError):
            rooms("blank")
        with pytest.raises(RuntimeError, match="whole bindings"):
            rooms.bindings
        seen.append(True)
        store_bindings.bind(tmp_path, _binding("child", 82), {})
        return membership(written, view, projects, rooms, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(room_membership, "row_rooms", move_between_reads)
        assert _read(tmp_path) == ([_expected(row, 71)], set())
    assert seen and _read(tmp_path) == ([_expected(row, 82)], set())


@pytest.mark.parametrize("claims, room, passes", [
    ([("alpha", 71)], 71, 1),
    ([("alpha", 82)], 82, 2),
    ([("beta", 82), ("alpha", 82)], 1, 2),
    ([("alpha", 82), ("beta", 82)], 1, 2),
    ([(None, 82), ("alpha", 82)], 1, 2),
])
def test_only_a_unique_current_reservation_can_replace_the_bound_chat(tmp_path, claims, room, passes):
    """Only the registry names 82. A competing claim there cannot hide a healthy move elsewhere."""
    _world(tmp_path, moved=_binding("moved"), stable=dict(task_id="stable", project_id="other", project_chat_id=93))
    moved, stable = _row("a", task_id="moved"), _row("b", task_id="stable")
    for row in (moved, stable):
        ds.append(tmp_path, "chat", row)
    records = [dict(id=pid, chat_id=chat) for pid, chat in [*claims, ("other", 93)]]
    registry._registry_path(tmp_path).write_text(json.dumps({"projects": records}), encoding="utf-8")
    gaps = {chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"]} if room == 1 else set()
    with (patch.object(project_admission, "_registry_snapshot", wraps=project_admission._registry_snapshot) as read,
          patch.object(project_admission, "_addressed_rows", wraps=project_admission._addressed_rows) as select):
        assert _read(tmp_path) == ([_expected(moved, room), _expected(stable, 93)], gaps)
    read.assert_called_once()
    assert select.call_count == passes


def test_an_admitted_chat_needs_a_unique_id_only_if_no_move_wins(tmp_path):
    _world(tmp_path, moved=_binding("moved", 82))
    with store.open_store(tmp_path, write=True) as txn:
        for task in ("admitted", "moved"):
            txn.store_task(dict(task_id=task, status="running", chat_id=71))
    records = [dict(id="alpha", chat_id=chat) for chat in (93, 71)] + [dict(id="beta", chat_id=82)]
    registry._registry_path(tmp_path).write_text(json.dumps({"projects": records}), encoding="utf-8")
    admitted = _row("a", task_id="admitted", chat_id=777)
    moved = _row("b", task_id="moved")
    for row in (admitted, moved):
        ds.append(tmp_path, "chat", row)
    assert _read(tmp_path) == ([_expected(admitted, 777), _expected(moved, 82)],
                               {chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"]})


@pytest.mark.parametrize("facts", ["{", "[]", '{"project_id":"alpha","project_chat_id":false}'])
def test_bad_binding_only_affects_its_own_row(tmp_path, facts):
    _world(tmp_path, broken=_binding("broken"), intact=_binding("intact", 82))
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bindings SET facts=? WHERE task_id='broken'", (facts,))
    broken = _row("a", task_id="broken", parent_task_id="intact")
    intact = _row("b", task_id="intact")
    for row in (broken, intact):
        ds.append(tmp_path, "chat", row)
    assert _read(tmp_path) == ([_expected(broken, 1), _expected(intact, 82)],
                               {chat_chain.ROOM_RULE_GAPS["rooms_unreadable_bindings"]})


def test_a_newly_filled_chat_segment_cannot_erase_the_gap_of_a_prior_read(tmp_path, monkeypatch):
    older = _row("archive")
    seed(tmp_path, archives={"chat_20261016T000000.jsonl": [older]})
    ds.ensure(tmp_path)
    latest = _row("live")
    ds.append(tmp_path, "chat", latest)
    newest = ds.newest

    def finish_after_last_page(*args, **kwargs):
        page = newest(*args, **kwargs)
        if not page:
            import_all(tmp_path)
        return page

    with monkeypatch.context() as race:
        race.setattr(ds, "newest", finish_after_last_page)
        assert _read(tmp_path) == ([_expected(latest, 1)], {"history is still importing"})
    assert _read(tmp_path) == ([_expected(older, 1), _expected(latest, 1)], set())


def test_an_interrupted_cutover_finishing_after_the_first_lease_still_leaves_a_gap(tmp_path):
    _world(tmp_path)
    assert _read(tmp_path) == ([], set())
    old = _row("before-cutover")
    seed(tmp_path, live={"chat": [old]})
    ds.create(tmp_path)  # The file exists; the first plan did not commit.
    assert chat_chain.import_floor(tmp_path, "chat") == 0
    assert chat_chain.import_floor(tmp_path, "chat", before=0) is None
    transaction, finished = ds.transaction, False

    @contextlib.contextmanager
    def finish_after_read(*args, **kwargs):
        nonlocal finished
        with transaction(*args, **kwargs) as conn:
            yield conn
        if not finished:
            finished = True
            dialogue_import.cutover(tmp_path)

    with patch.object(ds, "transaction", finish_after_read):
        assert _read(tmp_path) == ([], {"history is still importing"})
    assert finished and _read(tmp_path) == ([_expected(old, 1)], set())


def test_an_import_just_outside_the_twenty_rows_does_not_leave_a_gap(tmp_path):
    _world(tmp_path)
    tail = [_row(f"after-{i}") for i in range(20)]
    seed(tmp_path, archives={"chat_20261016T000000.jsonl": [_row("older")]}, live={"chat": tail})
    dialogue_import.cutover(tmp_path)
    [pending] = dialogue_import.pending_segments(tmp_path)
    first = ds.newest(tmp_path, "chat", limit=20)[0]
    assert first.seq == pending["base"] + pending["size"]
    assert _read(tmp_path) == ([_expected(row, 1) for row in tail], set())


def test_spoken_window_keeps_the_gap_when_an_earlier_archive_reaches_farther(tmp_path):
    _world(tmp_path)
    first, delayed, extra = _row("first"), _row("delayed"), _row("backfilled")
    seed(tmp_path, archives={"chat_99991231T235959.jsonl": [delayed]}, live={"chat": [first]})
    dialogue_import.cutover(tmp_path)
    [pending] = dialogue_import.pending_segments(tmp_path)
    base = pending["base"]
    assert base > 0 and pending["size"] > 1
    assert chat_chain.import_floor(tmp_path, "chat", before=base) == 0
    assert chat_chain.import_floor(tmp_path, "chat", before=base + 1) == base + 1
    web = ds.append(tmp_path, "chat", _row("web", direction="in"), emit_live=False)
    tail = [_row(f"after-{i}") for i in range(19)]

    # The matching first line keeps base zero. The extra row lands at web.end.
    seed(tmp_path, archives={"chat_00010101T000000.jsonl": [first, delayed, web.row, extra]},
         live={"chat": tail})
    dialogue_import.cutover(tmp_path)
    later, earlier = dialogue_import.pending_segments(tmp_path)
    assert earlier["base"] == 0 < later["base"]
    assert later["base"] + later["size"] == web.seq
    assert earlier["size"] > web.end
    newest = ds.newest

    def finish_after_page(*args, **kwargs):
        page = newest(*args, **kwargs)
        assert page[0].seq == web.seq
        assert dialogue_import.run_dialogue_import(tmp_path)["state"] == "done"
        return page

    expected_tail = [_expected(row, 1) for row in tail]
    with patch.object(ds, "newest", finish_after_page):
        assert _read(tmp_path) == ([_expected(web.row, 1), *expected_tail], {"history is still importing"})
    assert _read(tmp_path) == ([_expected(extra, 1), *expected_tail], set())


@pytest.mark.parametrize("when, room", [
    ("already imported", 71), ("after absence", 82), ("after gap", 82), ("before gap check", 82),
])
def test_legacy_reply_uses_the_target_seen_when_collecting_keys(tmp_path, monkeypatch, when, room):
    """The actual target is absent from the recent rows and the reference names a different task.
    The incoming row also has a work, so its selected room makes both appearances observable."""
    _world(tmp_path, writer=_binding("writer"), own=_binding("own", 82))
    target = _row("earlier", task_id="writer", direction="system", type="message_annotation")
    ref = {"address": chat_chain.format_address(chat_chain.row_address(target)), "task_id": "obsolete"}
    reply = _row("reply", direction="in", task_id="own", reply_to=ref)
    neighbor = _row("neighbor", task_id="own")
    archive = {"progress_20261016T000000.jsonl": [target]}
    seed(tmp_path, archives={} if when == "after absence" else archive, live={"chat": [reply, neighbor]})
    ds.ensure(tmp_path)
    if when == "already imported":
        import_all(tmp_path)
    observed = []
    original = room_membership._target_facts

    def target_facts(rooms, reference):
        observed.append(reference["address"])
        try:
            return original(rooms, reference)
        except ds.StoreMigrating:
            if when == "before gap check":
                import_all(tmp_path)  # the first reason must survive a clean coverage query
            raise

    read_registry = project_admission._registry_snapshot
    imported = []

    def after_keys(*args, **kwargs):
        if when in ("after absence", "after gap") and not imported:
            imported.append(True)
            if when == "after absence":
                seed(tmp_path, live={"progress": [target]})
            import_all(tmp_path)  # a fresh lookup would ask for an uncaptured task
        return read_registry(*args, **kwargs)

    with monkeypatch.context() as race:
        race.setattr(room_membership, "_target_facts", target_facts)
        race.setattr(project_admission, "_registry_snapshot", after_keys)
        gaps = {"history is still importing"} if when in ("after gap", "before gap check") else set()
        assert _read(tmp_path) == ([_expected(reply, room), _expected(neighbor, 82)], gaps)
        assert observed == [ref["address"]]
    assert not dialogue_import.pending_segments(tmp_path)
    assert _read(tmp_path) == ([_expected(reply, 71), _expected(neighbor, 82)], set())


@pytest.mark.scale
def test_recent_dialogue_cost_is_independent_of_unrelated_bindings(tmp_path, monkeypatch):
    """The registry stays fixed here. test_cost_contract measures its physical JSON decode separately."""

    spoken = [_row(f"message-{i}", task_id=f"child-{i}") for i in range(20)]
    expected = [_expected(row, 71) for row in spoken], set()
    captures, tuples = [], store_bindings._Rows.tuples

    def counted(selection):
        rows = tuples(selection)
        captures.append((selection.texts, len(rows), rows[0][0] if rows else None))
        return rows

    monkeypatch.setattr(store_bindings._Rows, "tuples", counted)

    def measure(root, meter, phase):
        captures.clear()
        assert tagged(phase, lambda: _read(root)) == expected
        snap = meter.snapshot(phase)
        counts = snap["counts"]
        assert counts["rows_decoded"] == len(spoken) and counts["statements:current"] > 0
        assert counts["vm_steps"] > 0 and not counts.get("writes")
        assert counts["begins:current"] == 1
        assert captures == [(False, 1, "parent")]
        assert not store_bindings.last_known(root)
        assert counts["json_chars"] < 100_000, "retained opening reached the reader"
        return {
            "bindings": captures.copy(),
            "queries": sum(n for sql, n in snap["statements"].items() if not sql.startswith("PRAGMA")),
            **{key: counts[key] for key in ("begins:current", "rows_crossed", "json_loads", "json_chars", "vm_steps")},
        }

    def sample(count):
        root = tmp_path / f"n{count:04d}"
        _world(root, parent={**_binding("parent"), "source_text": "x" * 100_000},
               **{f"other-{i}": _binding(f"other-{i}") for i in range(count)})
        with store.open_store(root, write=True) as txn:
            for row in spoken:
                txn.store_task(dict(task_id=row["task_id"], status="running", parent_task_id="parent"))
        for row in spoken:
            ds.append(root, "chat", row)
        origin = build_owner_message_ref(chat_id=1, client_message_id="new-origin",
                                         ts="2026-10-10T00:00:00Z", text="New source")
        store_bindings.forget(root)
        store.close_connections_under(root)
        try:
            with CostMeter(root) as meter:
                readings = {phase: measure(root, meter, phase) for phase in ("cold", "repeat")}
                assert store_bindings.bind(root, _binding("other-0"), {"source_ref": origin})[1] == "enriched"
                readings["changed"] = measure(root, meter, "changed")
                return readings
        finally:
            store.close_connections_under(root)

    low, high = 10, 2000
    small, large = sample(low), sample(high)
    print(f"Recent dialogue with {low} and {high} unrelated bindings", small, large)
    for phase, before in small.items():
        after = large[phase]
        for key in ("queries", "json_loads", "rows_crossed"):
            assert after[key] == before[key], (phase, before, after)
        assert after["json_chars"] <= before["json_chars"] + GAP_JITTER["json_chars"]  # revision digits
        assert after["vm_steps"] <= before["vm_steps"] + vm_allowance(high, low)

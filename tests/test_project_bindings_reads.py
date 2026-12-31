"""Every whole-map reader of the task bindings shares one projection per revision; a bind moves it by its delta.

The bindings grow with every bound task (thousands of rows on long-lived installs) and routing, the census and the
live-log addressing seam read them per root and per frame: one process map per ``(epoch, seq)``
(``store_bindings.projection``), refreshed by the rows written since, never re-read whole while it stands.
"""

from __future__ import annotations

import pytest

from ouroboros import projects_registry as registry
from ouroboros import store_bindings
from tests._bindings import load_bindings, save_bindings


@pytest.fixture
def bound(tmp_path):
    """A room with one bound task."""
    registry.bind_task_to_project(tmp_path, "t1", "alpha", origin={"absent": "system"})
    yield tmp_path
    store_bindings.forget(tmp_path)


def _row_reads(monkeypatch) -> list:
    """The ``where`` of every bindings row read (``store_bindings._Rows``): whole map, delta or addressed."""
    seen, real = [], store_bindings._Rows.__init__

    def spy(self, txn, where="", params=(), **kwargs):
        seen.append(where)
        real(self, txn, where, params, **kwargs)

    monkeypatch.setattr(store_bindings._Rows, "__init__", spy)
    return seen


def test_sqlite_work_for_fixed_addresses_and_roster_does_not_grow_with_other_bindings(bound, monkeypatch):
    from ouroboros.live_works import live_works_present
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    binding = load_bindings(bound)["bindings"]["t1"]
    write_queue_document(bound / "state/queue_snapshot.json", {"ts": utc_now_iso(),
        "running": [{"id": "t1", "task": {"id": "t1", "chat_id": 1}}],
        "pending": [{"id": "unbound", "task": {"id": "unbound", "chat_id": 1}}]})
    capture, steps = store_bindings._Rows.__init__, []

    def measure(self, txn, *args, **kwargs):
        txn.conn.set_progress_handler(lambda: steps.append(1) or 0, 1)
        try:
            capture(self, txn, *args, **kwargs)
        finally:
            txn.conn.set_progress_handler(None, 0)

    monkeypatch.setattr(store_bindings._Rows, "__init__", measure)
    costs = []
    for count in (10, 2000):
        rows = {f"other-{n}": {**binding, "task_id": f"other-{n}"} for n in range(count)}
        save_bindings(bound, {"bindings": {"t1": binding, **rows}})
        measured = []
        for read, expected in (
            (lambda: registry.project_id_for_task(bound, "t1"), "alpha"),
            (lambda: registry.project_chat_for_task(bound, "t1", strict=True), binding["project_chat_id"]),
            (lambda: live_works_present(bound)["works"][0]["room"]["project_id"], "alpha"),
        ):
            store_bindings.forget(bound)
            steps.clear()
            assert read() == expected
            measured.append(len(steps))
        costs.append(measured)
    print("Binding VM steps (project, strict chat, roster) with 10 and 2000 unrelated bindings:", costs)
    assert all(0 < big <= 2 * small for small, big in zip(*costs)), costs


def test_address_and_live_works_decode_only_their_own_bindings(bound, monkeypatch):
    from ouroboros import dialogue_store, live_works, project_admission
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    alpha = registry.get_project(bound, "alpha")
    beta = registry.create_project(bound, "beta", name="Beta  Room")
    ids = ["t1", "t2", "ended"]
    rows = {tid: {"task_id": tid, "project_id": room["id"], "project_chat_id": room["chat_id"],
                  "source_text": "retained opening"} for tid, room in zip(ids, [alpha, beta, beta])}
    rows.update({f"other-{n}": {**rows["t1"], "task_id": f"other-{n}"} for n in range(1024)})
    save_bindings(bound, {"bindings": rows})
    write_queue_document(bound / "state/queue_snapshot.json", {"ts": utc_now_iso(),
        "running": [{"id": "t1", "task": {"id": "t1", "project_id": "beta", "chat_id": 1}},
                    {"id": "child", "task": {"id": "child", "parent_task_id": "ended", "root_task_id": "ended"}}],
        "pending": [{"id": "t2", "task": {"id": "t2", "chat_id": 1}},
                    {"id": "own", "task": {"id": "own", "project_id": " BETA ", "chat_id": 42}}]})

    reads, parses, activity = [], [], []
    tuples, snapshot, room = store_bindings._Rows.tuples, project_admission._registry_snapshot, dialogue_store.room

    def counted(self):
        records = tuples(self)
        reads.append((self.texts, [row[0] for row in records]))
        return records

    monkeypatch.setattr(store_bindings._Rows, "tuples", counted)
    monkeypatch.setattr(project_admission, "_registry_snapshot", lambda *a, **k: parses.append(1) or snapshot(*a, **k))
    monkeypatch.setattr(dialogue_store, "room", lambda *a, **k: activity.append(1) or room(*a, **k))
    assert registry.project_chat_for_task(bound, " t1 ", strict=True) == alpha["chat_id"]
    cold = reads[:]
    store_bindings.bind(bound, {**rows["t1"], "task_id": "another"}, {})
    reads.clear()
    assert registry.project_id_for_task(bound, "t2") == "beta"
    after = reads[:]
    store_bindings.forget(bound)
    reads.clear()
    present = live_works.live_works_present(bound)
    assert [row["room"] for row in present["works"]] == [
        {"project_id": "alpha", "chat_id": alpha["chat_id"], "project_name": alpha["name"]},
        {"project_id": "beta", "chat_id": beta["chat_id"], "project_name": "Beta  Room"},
        {"project_id": " BETA ", "chat_id": 42, "project_name": "Beta  Room"}]
    assert present["other_live_work"][0]["room"] == {"project_id": "beta", "chat_id": beta["chat_id"]}
    assert not present["incomplete"]
    costs = [(sum(len(tids) for _, tids in batch), sum(texts for texts, _ in batch)) for batch in (cold, after, reads)]
    print("Binding rows and text joins (cold, changed neighbour, works), registry parses, activity reads:",
          costs, len(parses), len(activity))
    assert cold == [(False, ["t1"])] and after == [(False, ["t2"])]
    assert reads == [(False, ["t1", "t2"]), (False, ["ended"])]
    assert len(parses) == 1 and not activity
    assert not store_bindings.last_known(bound), "a selection never supplies a whole map"


def test_a_moved_tasks_label_keeps_its_recent_address_while_the_store_is_busy(bound, monkeypatch):
    from ouroboros import store, store_capture

    whole = store_bindings.projection(bound)
    registry.create_project(bound, "garden", name="Garden")
    registry.bind_task_to_project(bound, "moved", "garden", origin={"absent": "system"})
    assert registry.project_id_for_task(bound, "moved") == "garden"
    assert "moved" not in whole

    def label(task_id="moved", **kwargs):
        return registry.task_presentation_snapshot(bound, task_id, task={"title": "Plant"}, **kwargs)["target_label"]

    def busy(*args, **kwargs):
        raise store.StoreBusy("busy", reason="contention")

    with monkeypatch.context() as fault:
        fault.setattr(store, "open_store", busy)
        assert label() == "Garden › Plant"
        assert label("unknown") == "Plant"
        with pytest.raises(store.StoreBusy):
            label(strict=True)
    assert store_bindings.last_known(bound) is whole

    plans, capture = [], store_capture.capture

    def inspect_read(conn, sql, params=(), columns=()):
        if "FROM task_bindings" in sql:
            assert "binding_texts" not in sql
            plans.append([row[3] for row in conn.execute("EXPLAIN QUERY PLAN " + sql, params)])
        return capture(conn, sql, params, columns)

    monkeypatch.setattr(store_capture, "capture", inspect_read)
    store_bindings.forget(bound)
    assert label() == "Garden › Plant"
    assert not store_bindings.last_known(bound)
    assert len(plans) == 1 and any("SEARCH" in step and "task_id=?" in step for step in plans[0]), plans
    with monkeypatch.context() as fault:
        fault.setattr(store, "open_store", busy)
        assert label() == "Garden › Plant"
        rooms = registry.RoomResolver(bound)
        assert not rooms.bindings and rooms("moved") == 0 and not rooms.complete
        assert registry.project_chat_for_task_tree(bound, "moved") == 0  # also used for Main notice permission


def test_a_keyed_read_cannot_change_the_ancestry_in_a_whole_snapshot(bound, monkeypatch):
    from contextvars import Context
    from types import SimpleNamespace

    from ouroboros import store, task_store
    from ouroboros.dialogue_evidence import own_room_chat
    from ouroboros.knowledge import focus_signature
    from tests._store_shared import seed_result

    garden = registry.create_project(bound, "garden", name="Garden")["chat_id"]
    seed_result(bound, "leaf", {"status": "running", "parent_task_id": "middle"})
    seed_result(bound, "middle", {"status": "running", "parent_task_id": "t1"})
    first = registry.RoomResolver(bound)
    old = first("leaf")
    assert old == first("t1") != garden

    def move():
        registry.bind_task_to_project(bound, "middle", "garden", origin={"absent": "system"})
        assert registry.project_chat_for_task(bound, "middle") == garden

    with store_bindings.one_read():
        assert store_bindings.projection(bound) is first.bindings
        Context().run(move)
        assert registry.RoomResolver(bound)("middle") == old  # this operation already has its revision

    def busy(*args, **kwargs):
        raise store.StoreBusy("busy", reason="contention")

    with monkeypatch.context() as fault:
        for module in (store, task_store, registry):
            fault.setattr(module, "open_store", busy)
        rooms = registry.RoomResolver(bound)
        assert rooms.bindings is first.bindings and "middle" not in rooms.bindings
        assert rooms("leaf") == rooms("middle") == old and not rooms.complete
        assert registry.project_chat_for_task(bound, "middle") == garden
        assert rooms("unknown") == 0 and rooms("t1") == old
        assert registry.project_chat_for_task_tree(bound, "leaf") == old
        for tid, meta in (("middle", {}), ("child", {"parent_task_id": "middle"})):
            ctx = SimpleNamespace(drive_root=bound, task_id=tid, current_chat_id=1, task_metadata=meta)
            assert own_room_chat(ctx, bound) == old
            assert focus_signature(ctx)["focus"]["room_id"] == str(old)
            with pytest.raises(store.StoreBusy):
                own_room_chat(ctx, bound, strict=True)
        ctx.task_id, ctx.task_metadata, ctx.current_chat_id = "unknown", {}, 0
        assert own_room_chat(ctx, bound) == 0
        ctx.current_chat_id = None
        assert own_room_chat(ctx, bound) is None
        for mode in ({"current": True}, {"strict": True}):
            with pytest.raises(store.StoreBusy):
                registry.RoomResolver(bound, **mode)("child", "middle")
    assert store_bindings.last_known(bound) is first.bindings and first("leaf") == old
    assert registry.RoomResolver(bound, strict=True)("leaf") == garden


def _read_everything(root) -> None:
    with store_bindings.one_read():
        registry.project_chat_for_task(root, "t1")
        registry.project_id_for_task(root, "t1", strict=True)
    registry.all_task_project_bindings(root)
    registry.all_task_project_bindings(root, strict=True)
    registry.project_task_bindings(root)
    registry.RoomResolver(root)("t1")
    registry.RoomResolver(root, strict=True)("t1")


def test_whole_map_readers_share_one_projection_until_a_bind_moves_it_by_its_delta(bound, monkeypatch):
    store_bindings.forget(bound)
    reads = _row_reads(monkeypatch)
    _read_everything(bound)
    assert reads == [""], "one whole read serves every map reader of this revision"
    shared = store_bindings.projection(bound)
    assert store_bindings.projection(bound) is shared and registry.RoomResolver(bound).bindings is shared
    assert load_bindings(bound)["bindings"] == dict(shared), "no reader mutated it"

    registry.bind_task_to_project(bound, "t2", "alpha", origin={"absent": "system"})
    reads.clear()
    with store_bindings.one_read():
        assert registry.project_id_for_task(bound, "t2", strict=True) == "alpha"
    assert reads == ["WHERE b.seq > ?"], "the next reader takes only the rows written since"
    assert store_bindings.projection(bound) is not shared and list(store_bindings.projection(bound)) == ["t1", "t2"]
    assert registry.project_binding_for_task(bound, "t2")["project_id"] == "alpha"


def test_display_bindings_place_a_card_only_by_an_exact_positive_binding(bound):
    """The display map keeps the binding its writer stored and places nothing for any other spelling of one."""
    data = load_bindings(bound)
    kept = data["bindings"]["t1"]
    odd = {"string-chat": {"project_chat_id": str(kept["project_chat_id"])}, "boolean-chat": {"project_chat_id": True},
           "negative-chat": {"project_chat_id": -5}, "padded-id": {"project_id": " alpha "},
           "number-id": {"project_id": 7}}
    data["bindings"].update({tid: {**kept, **change, "task_id": tid} for tid, change in odd.items()})
    save_bindings(bound, data)
    shown = registry.all_task_project_bindings(bound, strict=True)
    assert set(shown) == {"t1"} and shown["t1"]["project_id"] == "alpha"
    assert registry.all_task_bindings(bound) == {"t1": kept["project_chat_id"]}


def test_a_failed_bind_leaves_no_trace_in_any_reader(bound, monkeypatch):
    _read_everything(bound)  # the projection is warm

    def refused(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(store_bindings, "bind", refused)
        with pytest.raises(OSError):
            registry.bind_task_to_project(bound, "t2", "alpha", origin={"absent": "system"})

    assert registry.project_binding_for_task(bound, "t2") is None
    assert registry.project_id_for_task(bound, "t2", strict=True) == ""
    assert "t2" not in registry.project_task_bindings(bound) and "t2" not in registry.all_task_project_bindings(bound)
    assert registry.RoomResolver(bound)("t2") == 0
    assert registry.project_chat_for_task(bound, "t1") > 0  # the stored binding still reads


@pytest.mark.parametrize("held_chat", [None, True, "1200", 0, -1, 2**63])
def test_strict_binding_validates_the_held_address_before_using_the_reservation(tmp_path, monkeypatch, held_chat):
    data = {"work": {"project_id": "alpha", "project_chat_id": held_chat}}
    monkeypatch.setattr(registry, "_map", lambda *_: data)
    rooms = registry.RoomResolver(tmp_path, strict=True, reserved={"alpha": {"chat_id": 1300}})
    with pytest.raises(ValueError):
        rooms.binding_chat("work")
    assert rooms.binding_chat("unbound") == 0


def test_strict_binding_keeps_the_registry_address_for_a_valid_held_address(tmp_path):
    data = {"work": {"project_id": "alpha", "project_chat_id": 1200}}
    save_bindings(tmp_path, {"bindings": data})
    rooms = registry.RoomResolver(tmp_path, strict=True, reserved={"alpha": {"chat_id": 1300}})
    assert rooms.binding_chat("work") == 1300
    assert registry.RoomResolver(tmp_path).binding_chat("work") == 1200


def test_a_held_malformed_row_is_unavailable_to_a_strict_reader_and_absent_to_a_display(bound):
    save_bindings(bound, {"bindings": {**load_bindings(bound)["bindings"], "broken": None}})
    for read in (lambda: registry.project_binding_for_task(bound, "broken", strict=True),
                 lambda: registry.project_id_for_task(bound, "broken", strict=True),
                 lambda: registry.project_chat_for_task(bound, "broken", strict=True),
                 lambda: registry.project_task_bindings(bound, strict=True)):
        with pytest.raises(ValueError):
            read()
    assert registry.project_binding_for_task(bound, "broken") is None and registry.project_chat_for_task(bound, "broken") == 0
    assert registry.project_binding_for_task(bound, "absent", strict=True) is None, "an absent row is unbound"

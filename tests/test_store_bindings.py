"""Task-to-Project bindings as rows of ``state/current.sqlite`` (``ouroboros.store_bindings``): schema, exact-bytes
copies, the bind transaction, the whole-map projection, the boot import of the legacy file, the export for an
older body with its fence, and the non-creating evidence probe."""
from __future__ import annotations

import errno
import hashlib
import json
import pathlib
import sqlite3
from contextlib import closing

import pytest

from ouroboros import projects_registry as registry, store, store_bindings as sb
from ouroboros.store import StoreMigrating, StoreRetired
from tests._bindings import _traced, load_bindings


def _row(task_id, project="room-a", chat=101, *, text=None, ref=None, **extra):
    row = {"task_id": task_id, "project_id": project, "project_chat_id": chat, "bound_at": f"2026-11-30T10:00:{len(task_id):02d}Z"}
    if ref is not None:
        row["source_ref"] = ref
    if text is not None:
        row["source_text"] = text
    return {**row, **extra}


def _ref(ts="2026-11-30T09:00:00Z", client="c-1", chat=1):
    return {"chat_id": chat, "client_message_id": client, "ts": ts, "text_sha256": "0" * 64}


def _origin(row):
    return {key: value for key, value in row.items() if key.startswith("source_") or key == "origin_absent"}


def _bind(root, row):
    return sb.bind(root, row, _origin(row))


def _legacy(root, bindings, **extra):
    path = sb.legacy_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps({"bindings": bindings, "_schema_version": 1, **extra}, ensure_ascii=False).encode("utf-8")
    path.write_bytes(raw)
    return raw


def _meta(root, key):
    with store.open_store(root, write=False) as txn:
        return txn.meta(key)


@pytest.fixture
def root(tmp_path):
    sb.prepare(tmp_path)  # the first write: the store, its tables and the import receipt
    yield tmp_path
    sb.forget(tmp_path)


def test_a_fresh_store_holds_the_tables_and_an_epoch_and_a_schema_fourteen_store_upgrades(tmp_path, monkeypatch):
    sb.prepare(tmp_path)
    assert _meta(tmp_path, "schema_version") == store.SCHEMA_VERSION
    assert sb.VERSION == 15  # The bindings migration starts at 15 even as the store schema advances.
    assert _meta(tmp_path, sb.EPOCH) and _meta(tmp_path, sb.IMPORT)["state"] == "none"
    old = tmp_path / "old"
    with monkeypatch.context() as patch:
        patch.setattr(store, "_SCHEMA", store._SCHEMA.replace(sb.SCHEMA, ""))
        patch.setattr(store, "SCHEMA_VERSION", 14)
        with store.open_store(old, write=True) as txn:
            txn.set_meta("probe", 1)
    store.close_connections(store.store_path(old))
    with store.open_store(old, write=False) as txn:
        assert txn.meta("schema_version") == 14
        assert not sb._present(txn) and txn.meta(sb.EPOCH) is None
    assert sb.projection(old) == {}, "a store that predates the table holds no binding"
    assert sb.slim_rows(old, ["t1"]) == {} and _meta(old, "schema_version") == 14
    with pytest.raises(StoreMigrating):
        _bind(old, _row("t1"))  # a bind never writes past an unprepared store
    sb.prepare(old)
    with store.open_store(old, write=False) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
        assert txn.meta(sb.EPOCH) and txn.meta("probe") == 1
    assert _bind(old, _row("t1"))[1] == "inserted"
    assert sb.slim_rows(old, ["t1"]) == {"t1": _row("t1")}


def test_the_bind_inserts_once_enriches_one_way_and_refuses_another_project(root):
    stored, outcome, start, end = _bind(root, _row("t1", origin_absent="system"))
    epoch = _meta(root, sb.EPOCH)
    assert outcome == "inserted" and start == ["", 0] and end == [epoch, 1]
    assert _bind(root, _row("t1", origin_absent="system"))[1:] == ("unchanged", [epoch, 1], [epoch, 1])
    with pytest.raises(ValueError, match="immutable"):
        _bind(root, _row("t1", project="room-b"))
    enriched, outcome, start, end = _bind(root, _row("t1", ref=_ref(), text="opening words"))
    assert outcome == "enriched" and (start, end) == ([epoch, 1], [epoch, 2])
    assert "origin_absent" not in enriched and enriched["bound_at"] == _row("t1")["bound_at"]
    assert _bind(root, _row("t1", ref=_ref(ts="2026-11-30T09:59:00Z"), text="other"))[1] == "unchanged", \
        "an existing ref is never changed"
    assert sb.task_row(root, "t1")[1]["source_text"] == "opening words"
    with store.open_store(root, write=False) as txn:
        assert txn.conn.execute("SELECT first_seq, seq FROM task_bindings WHERE task_id='t1'").fetchone()[:] == (1, 2)


def test_copies_are_kept_once_per_exact_byte_sequence(root):
    words = ["Do it\nnow", "Do it\r\nnow", "Do it now", "Do it  now", "Do it now"]
    for index, text in enumerate(words):
        _bind(root, _row(f"t{index}", ref=_ref(client=f"c{index}"), text=text))
    with store.open_store(root, write=False) as txn:
        assert txn.conn.execute("SELECT count(*) FROM binding_texts").fetchone()[0] == 4, "whitespace is not identity"
    assert [sb.task_row(root, f"t{index}")[1]["source_text"] for index in range(5)] == words
    posix = "file \udcff name"  # a POSIX name byte kept as its surrogate
    _bind(root, _row("t-bytes", ref=_ref(client="cb"), text=posix))
    with store.open_store(root, write=False) as txn:
        kind = txn.conn.execute("SELECT typeof(text) FROM binding_texts WHERE digest=?",
                                (sb.text_digest(posix),)).fetchone()[0]
    assert kind == "blob" and sb.task_row(root, "t-bytes")[1]["source_text"] == posix
    assert sb.text_digest(posix) == hashlib.sha256(posix.encode("utf-8", "surrogatepass")).hexdigest()


def test_the_rows_hold_only_the_projections_a_reader_selects_by(root):
    """The task key, the insertion ordinal, the change sequence, the room (its index) and the copy's digest beside
    the facts: no column or index that no reader selects by."""
    with store.open_store(root, write=False) as txn:
        columns = [record[1] for record in txn.conn.execute("PRAGMA table_info(task_bindings)")]
        indexes = sorted(record[1] for record in txn.conn.execute("PRAGMA index_list(task_bindings)")
                         if not record[1].startswith("sqlite_autoindex"))
    assert columns == ["task_id", "first_seq", "seq", "project_chat_id", "text_digest", "facts"]
    assert indexes == ["task_bindings_room", "task_bindings_seq"]


def test_a_value_sqlite_cannot_hold_stays_in_the_facts_and_never_fails_the_import(tmp_path):
    huge = 2 ** 80
    _legacy(tmp_path, {"t1": _row("t1"), "t2": _row("t2", chat=huge, ref=_ref(chat=huge), text="words")})
    sb.prepare(tmp_path)  # the first write imports the file
    try:
        assert _meta(tmp_path, sb.IMPORT)["state"] == "done"
        kept = load_bindings(tmp_path)["bindings"]["t2"]
        assert kept["project_chat_id"] == huge and kept["source_ref"]["chat_id"] == huge, "the value as written"
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.conn.execute("SELECT project_chat_id FROM task_bindings WHERE task_id='t2'").fetchone()[0] is None
        assert registry.project_chat_for_task(tmp_path, "t1", strict=True) == 101, "the healthy neighbour reads"
        with pytest.raises(ValueError):
            registry.project_chat_for_task(tmp_path, "t2", strict=True)  # no room address: unavailable, not unbound
        assert registry.project_chat_for_task(tmp_path, "t2") == 0
    finally:
        sb.forget(tmp_path)


def test_a_room_address_is_an_exact_positive_integer_never_a_coerced_one(root):
    assert (sb.room_address(True), sb.room_address(2 ** 63), sb.room_address(0), sb.room_address("7")) == (0, 0, 0, 0)
    assert sb.room_address(2 ** 63 - 1) == 2 ** 63 - 1
    for tid, chat in (("t-true", True), ("t-text", "101"), ("t-zero", 0), ("t-big", 2 ** 63)):
        _bind(root, _row(tid, chat=chat))
        with pytest.raises(ValueError):
            registry.project_chat_for_task(root, tid, strict=True)
        with pytest.raises(ValueError):
            registry.RoomResolver(root, current=True)(tid)  # an effect's room rule: unavailable, never chat 1
        assert registry.project_chat_for_task(root, tid) == 0, "a display places nothing"
    _bind(root, _row("t-ok", chat=7))
    assert registry.project_chat_for_task(root, "t-ok", strict=True) == 7 == registry.RoomResolver(root, current=True)("t-ok")


def test_the_map_is_one_object_per_revision_and_a_cold_read_after_enrichment_keeps_the_order(root):
    _bind(root, _row("a", origin_absent="system"))
    _bind(root, _row("b", origin_absent="system"))
    warm = sb.projection(root)
    assert list(warm) == ["a", "b"] and sb.projection(root) is warm
    _bind(root, _row("a", ref=_ref(), text="words"))
    refreshed = sb.projection(root)
    assert refreshed is not warm and list(refreshed) == ["a", "b"] and "source_text" not in refreshed["a"]
    sb.forget(root)
    cold = sb.projection(root)
    assert json.dumps(cold, sort_keys=False) == json.dumps(refreshed, sort_keys=False), "warm and cold bytes agree"


def test_a_failed_refresh_is_never_remembered_and_only_a_display_takes_the_last_map(root, monkeypatch):
    _bind(root, _row("a", origin_absent="system"))
    held = sb.projection(root)
    _bind(root, _row("b", origin_absent="system"))  # another writer committed a new task id
    real = store.open_store

    def busy(*args, **kwargs):
        raise store.StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(store, "open_store", busy)
    with pytest.raises(store.StoreBusy):
        sb.projection(root)  # cannot answer now: never "b is unbound"
    assert sb.display(root) is held is sb.last_known(root), "a display may show the last map it read"
    with pytest.raises(store.StoreBusy):
        registry.project_chat_for_task(root, "a", strict=True)
    assert registry.project_chat_for_task(root, "a") == 101

    def untyped(*args, **kwargs):  # a read-only report's immutable reader raises SQLite's own errors
        raise sqlite3.OperationalError("unable to open database file")

    monkeypatch.setattr(store, "open_store", untyped)
    with pytest.raises(sqlite3.OperationalError):
        sb.projection(root)  # an effect read still fails loudly
    assert sb.display(root) is held, "a display shows its last map on a stand-in reader's untyped error too"
    assert registry.project_chat_for_task(root, "a") == 101
    monkeypatch.setattr(store, "open_store", real)
    assert list(sb.projection(root)) == ["a", "b"]


def test_a_recent_address_survives_contention_without_becoming_a_map(root, monkeypatch):
    def busy(*args, **kwargs):
        raise store.StoreBusy("busy", reason="contention")

    _bind(root, _row("before"))
    whole = sb.projection(root)
    _bind(root, _row("moved", origin_absent="system"))
    _bind(root, _row("no-chat", chat=0))
    selected = sb.slim_rows(root, ["moved", "no-chat"])
    assert selected["moved"]["project_id"] == "room-a" and not selected["no-chat"]["project_chat_id"]
    with monkeypatch.context() as fault:
        fault.setattr(store, "open_store", busy)
        assert registry.project_id_for_task(root, "moved") == "room-a"
        assert registry.project_id_for_task(root, "no-chat") == ""
        assert registry.RoomResolver(root).binding_chat("no-chat") == 0
        assert sb.display(root) is whole and "moved" not in whole
        with pytest.raises(store.StoreBusy):
            registry.project_id_for_task(root, "moved", strict=True)
        with sb.read_before(root, 0):
            fault.setattr(sb, "_identity", lambda *_: pytest.fail("file read under Q"))
            assert registry.project_chat_for_task(root, "moved") == 0
            assert registry.RoomResolver(root)("moved") == 0
            with pytest.raises(store.StoreBusy):
                registry.project_chat_for_task(root, "moved", strict=True)
    _bind(root, _row("moved", ref=_ref(), text="retained"))
    assert sb.slim_rows(root, ["moved"])["moved"]["source_ref"] == _ref()
    with monkeypatch.context() as fault:
        fault.setattr(store, "open_store", busy)
        rooms = registry.RoomResolver(root)
        assert rooms.binding_chat("moved") == 0 and rooms.bindings is whole and not rooms.complete
        assert sb.slim_rows(root, ["moved"], strict=False)["moved"] == {"project_id": "room-a", "project_chat_id": 101}
    new = sb.projection(root)
    with monkeypatch.context() as fault:
        fault.setattr(store, "open_store", busy)
        assert sb.slim_rows(root, ["moved"], strict=False)["moved"] == new["moved"]
        assert "source_ref" in new["moved"] and "source_text" not in new["moved"]
        sb.forget(root)
        assert registry.project_chat_for_task(root, "moved") == 0


def test_a_scope_remembers_a_current_read_and_its_failure_never_a_display_fallback(root, monkeypatch):
    _bind(root, _row("a", origin_absent="system"))
    held = sb.projection(root)
    _bind(root, _row("b", origin_absent="system"))
    real, waits = store.open_store, []

    def busy(*args, **kwargs):
        waits.append(store.bounded_wait(store.STORE_WAIT_SEC))
        raise store.StoreBusy("database is locked", reason="contention")

    monkeypatch.setattr(store, "open_store", busy)
    with sb.one_read():
        assert sb.display(root) is held and waits == [0.0], "a display reads without waiting, then shows the last map"
        with pytest.raises(store.StoreBusy):
            sb.projection(root)  # the fallback was not remembered: a strict read reads, and cannot answer
        with pytest.raises(store.StoreBusy):
            sb.projection(root)
        assert len(waits) == 3 and waits[1] > 0 and waits[2] > 0, "contention is transient: never remembered"
        assert sb.display(root) is held
    assert sb.slim_rows(root, ["a"], strict=False) == {"a": held["a"]} and waits[-1] == 0
    waits.clear()
    with sb.one_read(), sb.read_before(root, 0):  # read before a lock, inside a pass: contention is its answer
        for _ in range(2):
            with pytest.raises(store.StoreBusy):
                sb.projection(root)  # under the lock: raised again with no store wait
            with pytest.raises(store.StoreBusy):
                sb.slim_rows(root, ["a"])
            assert sb.slim_rows(root, ["a"], strict=False) == {"a": held["a"]}
    assert waits == [0.0], waits
    monkeypatch.setattr(store, "open_store", real)
    from tests._bindings import break_bindings, heal_bindings

    break_bindings(root)  # a typed unavailability (a failed import) is definitive for the operation
    with sb.one_read():
        with pytest.raises(StoreMigrating):
            sb.projection(root)
        monkeypatch.setattr(store, "open_store", busy)
        with pytest.raises(StoreMigrating):
            sb.projection(root)  # remembered: raised again with no second read
        with pytest.raises(StoreMigrating):
            sb.slim_rows(root, ["a"])
        monkeypatch.setattr(store, "open_store", real)
    heal_bindings(root)
    with sb.one_read():
        current = sb.projection(root)
        monkeypatch.setattr(store, "open_store", busy)
        assert sb.projection(root) is current and sb.display(root) is current, "one current read per operation"
        assert sb.slim_rows(root, ["a", "missing"]) == {"a": current["a"]}
    monkeypatch.setattr(store, "open_store", real)
    with sb.one_read():
        assert list(sb.projection(root)) == ["a", "b"]
        _bind(root, _row("c", origin_absent="system"))
        assert sb.slim_rows(root, ["c"]) == {"c": _row("c", origin_absent="system")}
        assert list(sb.projection(root)) == ["a", "b", "c"], "the operation's own bind is seen by its later reads"


def test_the_state_is_one_query_and_a_replaced_store_file_is_never_answered_from_the_old_map(root, monkeypatch):
    statements = []
    with store.open_store(root, write=False) as txn:
        txn.conn.set_trace_callback(statements.append)
        sb._state(txn)
        txn.conn.set_trace_callback(None)
    assert sum("FROM meta" in sql for sql in statements) == 1

    _bind(root, _row("a", origin_absent="system"))
    path, copy = store.store_path(root), root / "backup.sqlite"
    # closed, not only committed: an open handle keeps the store's -wal busy, and Windows refuses to delete it below
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as target:
        source.backup(target)  # the store at revision 1
    _bind(root, _row("b", origin_absent="system"))
    assert list(sb.projection(root)) == ["a", "b"]  # held at revision 2
    _bind(root, _row("selected"))
    assert registry.project_chat_for_task(root, "selected") == 101
    store.close_connections(path)
    for suffix in ("-wal", "-shm"):
        path.with_name(path.name + suffix).unlink(missing_ok=True)
    copy.replace(path)  # a restored copy: another file
    with monkeypatch.context() as fault:
        def busy(*args, **kwargs):
            raise store.StoreBusy("busy", reason="contention")
        fault.setattr(store, "open_store", busy)
        assert registry.project_chat_for_task(root, "b") == 0
        assert registry.project_chat_for_task(root, "selected") == 0
        rooms = registry.RoomResolver(root)
        assert rooms.binding_chat("b") == rooms.binding_chat("selected") == 0
    _bind(root, _row("c", origin_absent="system"))  # revision 2 again, another history
    assert list(sb.projection(root)) == ["a", "c"], "the same (epoch, seq) of another file is read anew"


def test_bindings_are_read_only_from_a_published_store_or_by_its_own_service_steps(root):
    _bind(root, _row("t1", origin_absent="system"))
    with store.open_store(root, write=True, service=True) as txn:
        txn.set_meta("phase", store.EXPORTING)  # an export's rows: the files are the authority now
    sb.forget(root)
    for read in (lambda: sb.projection(root), lambda: sb.task_row(root, "t1"), lambda: sb.room_rows(root, 101),
                 lambda: sb.revision(root), lambda: registry.project_id_for_task(root, "t1", strict=True)):
        with pytest.raises(StoreRetired):
            read()
    assert registry.project_id_for_task(root, "t1") == "", "a display with no map of its own shows none"
    with store.service_thread():
        assert list(sb.projection(root)) == ["t1"], "the store's own service steps read it"
    with store.open_store(root, write=True, service=True) as txn:
        txn.set_meta("phase", store.PUBLISHED)
    assert list(sb.projection(root)) == ["t1"]


def test_a_handoff_receipt_and_a_reply_room_never_read_an_unreadable_binding_as_unbound(root):
    from ouroboros import chat_references, project_handoff
    from tests._bindings import break_bindings, heal_bindings

    _bind(root, _row("t1", origin_absent="system"))
    assert project_handoff._receipt_state(root, "t1") != project_handoff.RECEIPT_UNAVAILABLE
    break_bindings(root)
    assert project_handoff._receipt_state(root, "t1") == project_handoff.RECEIPT_UNAVAILABLE, "never unbound"
    with pytest.raises(store.StoreError):
        chat_references._project_work_here(root, registry.RoomResolver(root), "t1", 101)  # never "not proven"
    heal_bindings(root)
    assert chat_references._project_work_here(root, registry.RoomResolver(root), "t1", 101) is True


def test_a_promotion_refused_by_a_busy_store_names_its_own_code_and_an_admission_refusal_keeps_its_reason(monkeypatch):
    from ouroboros import project_placement
    from ouroboros.project_admission import ProjectAdmissionError
    from supervisor import worker_promotion

    monkeypatch.setattr(worker_promotion, "_pool", lambda: type("Pool", (), {"DRIVE_ROOT": "/nonexistent"}))
    monkeypatch.setattr(worker_promotion, "_report_binding_failure", lambda *_a, **_k: None)
    monkeypatch.setattr(project_placement, "placement_basis", lambda *_a, **_k: {})
    for raised, reason in ((store.StoreBusy("database is locked", reason="contention"), "project_binding_failed"),
                           (ProjectAdmissionError("project_routing_fence_changed", "moved"), "project_routing_fence_changed")):
        def move(*_args, _raised=raised, **_kwargs):
            raise _raised

        monkeypatch.setattr(project_placement, "move_task_to_project", move)
        result = worker_promotion.ensure_project_scope({"task_id": "t1", "project_id": "alpha", "origin_absent": "x"},
                                                       type("Ctx", (), {"RUNNING": {}, "PENDING": []})())
        assert (result["status"], result["reason"]) == ("rejected", reason)


def test_a_continue_opening_names_an_unreadable_binding_as_a_gap(root):
    """owner_continue.owner_sources: an opening whose card answer only its binding retained, while the bindings
    cannot be read, records ``project_binding_unreadable`` (admission refuses on a gap) instead of sealing a
    degraded opening quietly; readable, no such gap."""
    from ouroboros import owner_continue
    from tests._bindings import break_bindings, heal_bindings

    ref = {**_ref(client="c-card"), "row_sha256": "1" * 64}
    _bind(root, _row("t1", ref=ref, text="yes", source_input={"source": "owner_card_input", "content": "yes"}))
    result = {"metadata": {"origin_message_ref": ref, "origin_message_text": "yes"}}
    assert "project_binding_unreadable" not in owner_continue.owner_sources(root, result, "t1")["gaps"]
    break_bindings(root)
    assert "project_binding_unreadable" in owner_continue.owner_sources(root, result, "t1")["gaps"]
    heal_bindings(root)


def test_a_sealed_page_never_silently_omits_a_founding_message_while_the_bindings_cannot_be_read(root):
    from ouroboros.chronicle_task_coverage import task_rows
    from tests._bindings import break_bindings, heal_bindings

    _bind(root, _row("t1", origin_absent="system"))

    def call():
        return task_rows(root, "101", ["t1"])

    call()  # readable: the covered task's rows are read
    break_bindings(root)
    with pytest.raises(StoreMigrating):
        call()  # the page write fails typed rather than sealing without the task's founding message
    heal_bindings(root)


def test_one_bind_runs_the_same_statements_over_ten_rows_as_over_thousands(tmp_path, monkeypatch):
    """The bind's cost is flat in the bindings it does not touch: one keyed read, one write, the two meta keys,
    whatever the table holds (never a whole-map read or rewrite)."""
    import re

    from tests._bindings import save_bindings

    shapes, reads = [], []
    for count in (10, 2000):
        root = tmp_path / str(count)
        registry.create_project(root, "alpha", name="alpha")  # the registry first: a binding row is its evidence
        save_bindings(root, {"bindings": {f"seed-{i}": _row(f"seed-{i}", origin_absent="system") for i in range(count)}})
        with monkeypatch.context() as scoped:
            seen = _traced(scoped)
            registry.bind_task_to_project(root, "fresh", "alpha", origin={"absent": "system"})
        shapes.append([re.sub(r"'[^']*'|\b\d+\b", "?", statement) for statement in seen])
        sb.forget(root)
        with monkeypatch.context() as scoped:
            # A full scan can return the same two rows in the same one statement.
            steps = []
            _traced(scoped, steps=steps)
            selected = sb.slim_rows(root, ["fresh", "not-bound", "seed-0"])
        assert list(selected) == ["seed-0", "fresh"]
        reads.append(len(steps))
        sb.forget(root)
    assert 0 < reads[0] and 0 < reads[1] <= 2 * reads[0], reads
    assert shapes[0] == shapes[1], "the same statements over 10 and 2,000 rows"
    assert not any("FROM task_bindings b" in shape and "WHERE" not in shape for shape in shapes[1]), shapes[1]


def test_a_bind_commits_inside_the_registry_hold_a_deletion_waits_for(root, monkeypatch):
    """Deletion is linearized with a bind: a deletion that begins while a bind is inside its store transaction waits
    for that commit (the registry writer lock spans it), and a store held by another writer fails the bind typed
    within the registry's own budget, never after the store's 10 s wait."""
    import threading
    import time

    registry.create_project(root, "alpha", name="alpha")
    inside, release, real = threading.Event(), threading.Event(), sb._put

    def paused(*args, **kwargs):
        inside.set()
        assert release.wait(30)
        return real(*args, **kwargs)

    monkeypatch.setattr(sb, "_put", paused)
    binder = threading.Thread(target=registry.bind_task_to_project, args=(root, "t1", "alpha"),
                              kwargs={"origin": {"absent": "system"}})
    binder.start()
    assert inside.wait(30)
    deletion = threading.Thread(target=registry.begin_project_deletion, args=(root, "alpha"))
    deletion.start()
    deletion.join(1.0)
    assert deletion.is_alive(), "a deletion never runs while a bind is inside its store transaction"
    release.set()
    binder.join(30)
    deletion.join(30)
    assert not binder.is_alive() and not deletion.is_alive()
    assert registry.project_binding_for_task(root, "t1", strict=True)["project_id"] == "alpha"
    monkeypatch.setattr(sb, "_put", real)
    registry.create_project(root, "beta", name="beta")
    holder = sqlite3.connect(store.store_path(root), timeout=0, isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")  # another writer holds the store
    try:
        started = time.monotonic()
        with pytest.raises(Exception) as caught:
            registry.bind_task_to_project(root, "t2", "beta", origin={"absent": "system"})
        assert time.monotonic() - started < store.STORE_WAIT_SEC, "the bind waited no longer than the registry budget"
        assert isinstance(caught.value, store.StoreError) or "busy" in str(caught.value).lower(), caught.value
    finally:
        holder.execute("ROLLBACK")
        holder.close()


def test_room_rows_and_supplied_rows_carry_their_copies(root, monkeypatch):
    _bind(root, _row("a", chat=101, ref=_ref(client="ca"), text="for room a"))
    _bind(root, _row("b", chat=202, ref=_ref(client="cb"), text="for room b"))
    _bind(root, _row("c", chat=101, origin_absent="system"))
    assert [(row["task_id"], row.get("source_text")) for row in sb.room_rows(root, 101)] == [
        ("a", "for room a"), ("c", None)]
    with monkeypatch.context() as patch:
        statements = _traced(patch)
        addressed = sb.slim_rows(root, ["c", *(f"miss-{i}" for i in range(1100)), "b", "c"])
    assert sum("FROM task_bindings" in sql for sql in statements) == 1
    assert not any("binding_texts" in sql for sql in statements)
    slim = sb.projection(root)
    assert addressed == {"b": slim["b"], "c": slim["c"]}
    assert [row.get("source_text") for row in sb.with_texts(root, [slim["b"], slim["c"]])] == ["for room b", None]


def test_room_openings_use_the_table_key_and_the_captured_placement(root):
    from ouroboros.gateway.history import _origin_fallback_rows
    from ouroboros.project_dialogue import build_owner_message_ref
    from tests._bindings import save_bindings

    def opening(tid):
        ref = build_owner_message_ref(chat_id=1, client_message_id=tid, ts="2026-01-01T00:00:00Z", text=tid)
        return _row(tid, ref=ref, text=tid, source_projectable=True)

    old = opening("legacy")
    old.pop("task_id")
    save_bindings(root, {"bindings": {"legacy": old, "enriched": _row("enriched", origin_absent="system")}})
    captured = sb.projection(root)
    _bind(root, opening("enriched"))
    _bind(root, opening("added"))
    before = _origin_fallback_rows(root, 101, [], bindings=captured)
    after = _origin_fallback_rows(root, 101, [], bindings=sb.projection(root))
    assert [row["text"] for row in before] == ["legacy"]
    assert {row["text"] for row in after} == {"legacy", "enriched", "added"}


def test_the_boot_import_merges_archives_and_removes_the_older_lock(tmp_path):
    raw = _legacy(tmp_path, {"t1": _row("t1", ref=_ref(), text="first words"), "t2": _row("t2", origin_absent="system"),
                             "bad": "not a row"})
    lock = sb.legacy_path(tmp_path).with_name("project_task_bindings.json.lock")
    lock.write_text("", encoding="utf-8")
    sb.prepare(tmp_path)  # the first write that creates the table imports the file
    receipt = _meta(tmp_path, sb.IMPORT)
    sha = hashlib.sha256(raw).hexdigest()
    assert receipt["state"] == "done" and receipt["legacy"] and receipt["file_sha256"] == sha and receipt["inserted"] == 3
    assert not sb.legacy_path(tmp_path).exists() and not lock.exists()
    assert (tmp_path / "archive" / f"project_task_bindings_{sha}.json").read_bytes() == raw
    assert list(sb.projection(tmp_path)) == ["t1", "t2", "bad"] and sb.projection(tmp_path)["bad"] == "not a row"
    assert sb.task_row(tmp_path, "t1")[1]["source_text"] == "first words"
    _legacy(tmp_path, {"t1": _row("t1", ref=_ref(), text="first words")})  # the same rows again: nothing moves
    seq = _meta(tmp_path, sb.SEQ)
    assert sb.import_legacy(tmp_path)["inserted"] == 0 and _meta(tmp_path, sb.SEQ) == seq


def test_a_cross_volume_archive_is_staged_and_verified_before_the_source_goes(tmp_path, monkeypatch):
    """An archive on another volume (EXDEV): a copy torn by a full disk never stands at the digest name and never
    lets the exact source go; the next boot's retry finishes the move; a torn file left at the name is replaced."""
    import os
    import shutil

    raw = _legacy(tmp_path, {"t1": _row("t1")})
    sha = hashlib.sha256(raw).hexdigest()
    target = sb._archive_path(tmp_path, sha)
    real_replace = os.replace

    def across(source, destination):
        if pathlib.Path(source) == sb.legacy_path(tmp_path):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real_replace(source, destination)

    def torn(source, destination):
        pathlib.Path(destination).write_bytes(pathlib.Path(source).read_bytes()[:9])
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", across)
    with monkeypatch.context() as scoped:
        scoped.setattr(shutil, "copyfile", torn)
        sb.prepare(tmp_path)  # the first write imports: the merge commits, the move fails
    receipt = _meta(tmp_path, sb.IMPORT)
    assert receipt["state"] == "done" and sb.legacy_path(tmp_path).read_bytes() == raw, "the exact source stays"
    assert not target.exists() and not list(target.parent.glob(".*.tmp")), "no torn copy at the name or staged"
    assert list(sb.projection(tmp_path)) == ["t1"], "the committed import reads"
    target.write_bytes(raw[:9])  # a torn file another attempt left at the digest name
    assert sb.import_legacy(tmp_path)["archived"] == target.name
    assert target.read_bytes() == raw and not sb.legacy_path(tmp_path).exists()
    sb.forget(tmp_path)


def test_a_malformed_legacy_file_fails_typed_stays_and_never_reads_as_no_bindings(tmp_path):
    _legacy(tmp_path, {})
    sb.legacy_path(tmp_path).write_text("{not json", encoding="utf-8")
    sb.prepare(tmp_path)
    assert _meta(tmp_path, sb.IMPORT)["state"] == "failed" and sb.legacy_path(tmp_path).exists()
    with pytest.raises(StoreMigrating):
        sb.projection(tmp_path)
    with pytest.raises(StoreMigrating):
        sb.task_row(tmp_path, "t1")
    assert sb.evidence(tmp_path) is True
    _legacy(tmp_path, {"t1": _row("t1", origin_absent="system")})  # repaired: the next boot imports it
    assert sb.import_legacy(tmp_path)["state"] == "done" and list(sb.projection(tmp_path)) == ["t1"]


def test_an_import_that_cannot_read_the_legacy_file_records_its_failure_never_an_empty_map(tmp_path, monkeypatch):
    """The first boot on this change: a store with the empty table and no receipt yet, a legacy file the process
    cannot read (a permission refused). The import records ``owed`` before its first read and ``failed`` after it;
    the boot step's last line records a failure that escaped. Readers answer unavailable, never "unbound"."""
    import pathlib

    from ouroboros import startup_migrations  # noqa: F401  (the boot step that calls record_failure)

    with store.open_store(tmp_path, write=True) as txn:  # a fresh schema-15 store, no receipt yet
        txn.set_meta("probe", 1)
    legacy = sb.legacy_path(tmp_path)
    _legacy(tmp_path, {"t1": _row("t1")})
    real, pending = pathlib.Path.read_bytes, []

    def refuse(path):
        if path == legacy:
            pending.append(_meta(tmp_path, sb.IMPORT))
            raise PermissionError(13, "Permission denied", str(path))
        return real(path)

    with monkeypatch.context() as scoped:
        scoped.setattr(pathlib.Path, "read_bytes", refuse)
        outcome = sb.import_legacy(tmp_path)
    assert pending[0]["state"] == "owed", "recorded before the first read of the file"
    assert outcome["state"] == "failed" == _meta(tmp_path, sb.IMPORT)["state"] and "PermissionError" in outcome["error"]
    sb.forget(tmp_path)
    with pytest.raises(StoreMigrating):
        sb.projection(tmp_path)
    with pytest.raises(StoreMigrating):
        registry.project_id_for_task(tmp_path, "t1", strict=True)
    assert sb.import_legacy(tmp_path)["state"] == "done", "the next boot that can read the file imports it"
    assert registry.project_id_for_task(tmp_path, "t1", strict=True) == "room-a"
    sb.record_failure(tmp_path, RuntimeError("an import that escaped"))
    with pytest.raises(StoreMigrating):
        sb.projection(tmp_path)
    assert _meta(tmp_path, sb.IMPORT)["legacy"] is True, "the receipt keeps what it proved"
    sb.forget(tmp_path)


def test_an_import_conflict_keeps_the_table_row_and_names_both_values(root):
    _bind(root, _row("t1", project="room-a", chat=101, origin_absent="system"))
    _legacy(root, {"t1": _row("t1", project="room-b", chat=202, origin_absent="system")})
    outcome = sb.import_legacy(root)
    assert outcome["conflicts"] == 1
    row = sb.task_row(root, "t1")[1]
    assert row["project_id"] == "room-a" and row["import_conflict"]["project_id"] == "room-b"
    events = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["kept"]["project_id"] for event in events if event["type"] == "binding_import_conflict"] == ["room-a"]


@pytest.mark.parametrize("damage", [
    None,
    "DELETE FROM binding_texts WHERE digest=?",
    "UPDATE binding_texts SET text=x'ff' WHERE digest=?",
], ids=["intact", "missing", "damaged"])
def test_an_import_conflict_adds_its_note_and_leaves_the_rows_copy_alone(root, damage):
    """Only the facts gain the note. The digest stays even when its copy cannot be read, so a content reader still
    names the gap and the export still lists the task. An enrichment later in the same file works as before."""
    digest = sb.text_digest("kept words")
    _bind(root, _row("t1", ref=_ref(client="c1"), text="kept words"))
    _bind(root, _row("t2", origin_absent="system"))
    if damage:
        with store.open_store(root, write=True) as txn:
            assert txn.conn.execute(damage, (digest,)).rowcount == 1
    before = sb.task_row(root, "t1")[1]
    assert (sb.COPY_UNREADABLE in before) is bool(damage)
    _legacy(root, {"t1": _row("t1", project="room-b", chat=202, ref=_ref(client="c2"), text="words of the file"),
                   "t2": _row("t2", ref=_ref(client="c3"), text="opening of t2")})
    outcome = sb.import_legacy(root)
    assert (outcome["conflicts"], outcome["enriched"], outcome["texts"]) == (1, 1, 1), "the file's words reach t2 alone"
    after = dict(sb.task_row(root, "t1")[1])
    assert after.pop("import_conflict")["project_id"] == "room-b"
    assert after == before, "a content reader meets the same opening or the same gap"
    assert sb.task_row(root, "t2")[1]["source_text"] == "opening of t2"
    with store.open_store(root, write=False) as txn:
        assert txn.conn.execute("SELECT first_seq, seq, project_chat_id, text_digest FROM task_bindings "
                                "WHERE task_id='t1'").fetchone()[:] == (1, 3, 101, digest)
        assert txn.meta("binding_dirty:t1") is None, "the reverse keys were written with the note"
    assert list(sb.select_bindings(root, project_ids=["room-a"]).rows) == ["t1", "t2"]
    assert sb.COPY_UNREADABLE not in sb.projection(root)["t1"], "the mark is the reader's, never stored"
    receipt = sb.export_for_older_body(root)
    exported = json.loads(sb.legacy_path(root).read_text(encoding="utf-8"))["bindings"]["t1"]
    assert receipt.get("texts_missing", []) == (["t1"] if damage else [])
    assert exported.get("source_text") == (None if damage else "kept words")
    assert sb.COPY_UNREADABLE not in exported


def test_an_older_bodys_file_beside_an_empty_table_or_a_pending_import_is_kept_and_the_export_proceeds(tmp_path):
    """R2-1: with no binding in the table, or an import still pending, the legacy file on disk is all the older body
    needs: kept as it is, no fence; a missing expected return (A6) still refuses."""
    with store.open_store(tmp_path, write=True) as txn:  # a store whose bindings import never ran
        txn.set_meta("probe", 1)
    raw = _legacy(tmp_path, {"t1": _row("t1")})
    assert _meta(tmp_path, sb.IMPORT) is None
    assert sb.export_for_older_body(tmp_path)["status"] == "legacy_file_kept"
    assert sb.legacy_path(tmp_path).read_bytes() == raw and _meta(tmp_path, sb.EXPORT) is None
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(sb.IMPORT, {"state": "owed", "reason": "import_pending"})
    assert sb.export_for_older_body(tmp_path)["status"] == "legacy_file_kept"
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(sb.IMPORT, {"state": "owed", "reason": "expected_export_missing", "notice": "put it back"})
    with pytest.raises(StoreMigrating, match="put it back"):
        sb.export_for_older_body(tmp_path)
    assert sb.legacy_path(tmp_path).read_bytes() == raw
    sb.forget(tmp_path)


def test_a_failed_import_is_told_to_the_owner_once_with_its_way_out(tmp_path):
    """R2-5: a failed (or still pending) import is told, once, with what it affects and the ways out."""
    _legacy(tmp_path, {})
    sb.legacy_path(tmp_path).write_text("{torn", encoding="utf-8")
    sb.prepare(tmp_path)
    notice = sb.owed_notice(tmp_path)
    assert "could not be imported" in notice and "Project rooms read as unavailable" in notice and "Restore" in notice
    text, said = sb.owed_notice_parts(tmp_path)
    part = said["notice"]
    assert part["values"]["error"] and part["values"]["error"] not in part["template"]
    assert notice == text == part["template"].format(**part["values"])
    sb.notice_told(tmp_path)
    assert sb.owed_notice(tmp_path) == "", "told once"
    sb.forget(tmp_path)
    other = tmp_path / "steady"
    sb.prepare(other)
    assert sb.owed_notice(other) == "", "a settled import tells nothing"
    sb.forget(other)


def test_the_export_writes_every_copy_inline_in_insertion_order_and_fences_binds(root):
    _bind(root, _row("b", ref=_ref(client="cb"), text="words of b"))
    _bind(root, _row("a", origin_absent="system"))
    _bind(root, _row("a", ref=_ref(client="ca"), text="words of a"))  # enrichment moves seq, not the order
    receipt = sb.export_for_older_body(root, door="ui_rollback")
    raw = sb.legacy_path(root).read_bytes()
    data = json.loads(raw)
    assert list(data["bindings"]) == ["b", "a"] and data["_schema_version"] == 1
    assert data["bindings"]["a"]["source_text"] == "words of a" and list(data["bindings"]["a"]).index("source_text") == \
        list(data["bindings"]["a"]).index("source_ref") + 1
    assert receipt["status"] == "completed" and receipt["sha256"] == hashlib.sha256(raw).hexdigest() and receipt["rows"] == 2
    with pytest.raises(StoreRetired):
        _bind(root, _row("c", origin_absent="system"))
    assert sb.abandon_export(root) is True and not sb.legacy_path(root).exists(), "the door removes its own file"
    assert _bind(root, _row("c", origin_absent="system"))[1] == "inserted", "a bind succeeds after the abandoned switch"
    assert list(sb.projection(root)) == ["b", "a", "c"], "the running body's bindings stay readable"


def test_an_unchanged_return_is_removed_and_an_extended_one_merges(root):
    _bind(root, _row("t1", origin_absent="system"))
    sb.export_for_older_body(root)
    sb.import_legacy(root)  # the next boot finds this store's own export unchanged
    assert not sb.legacy_path(root).exists() and not list((root / "archive").glob("*.json"))
    assert _meta(root, sb.EXPORT) is None and _bind(root, _row("t2", origin_absent="system"))[1] == "inserted"
    sb.export_for_older_body(root)
    data = json.loads(sb.legacy_path(root).read_text(encoding="utf-8"))
    data["bindings"]["old-body"] = _row("old-body", ref=_ref(client="co"), text="the older body's bind")
    sb.legacy_path(root).write_text(json.dumps(data), encoding="utf-8")  # an older body extended it
    outcome = sb.import_legacy(root)
    assert outcome["inserted"] == 1 and outcome["archived"] and _meta(root, sb.EXPORT) is None
    assert list(sb.projection(root)) == ["t1", "t2", "old-body"]
    assert sb.task_row(root, "old-body")[1]["source_text"] == "the older body's bind"


def test_a_missing_expected_return_stays_unavailable_and_is_told_once(root):
    _bind(root, _row("t1", origin_absent="system"))
    sb.export_for_older_body(root)
    sb.legacy_path(root).unlink()  # gone while the older body ran
    assert sb.import_legacy(root)["state"] == "owed"
    with pytest.raises(StoreMigrating):
        sb.projection(root)
    sb.import_legacy(root)
    events = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [event["type"] for event in events].count("bindings_export_missing") == 1, "recorded once"
    assert "Put that file back" in sb.owed_notice(root), "the owner's notice names the ways out"
    assert sb.owed_notice_parts(root)[1]["notice"]["values"]["n"] == "1"
    sb.notice_told(root)
    sb.import_legacy(root)
    assert sb.owed_notice(root) == "", "heard once"
    sb.legacy_path(root).write_text(json.dumps({"bindings": {"t1": _row("t1", origin_absent="system")},
                                                "_schema_version": 1}), encoding="utf-8")
    assert sb.import_legacy(root)["state"] == "done" and list(sb.projection(root)) == ["t1"], "the file put back"


def test_a_damaged_copy_is_named_by_the_export_and_never_fatal(root):
    _bind(root, _row("t1", ref=_ref(), text="kept words"))
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("DELETE FROM binding_texts")
    held, row = sb.task_row(root, "t1")
    assert held and "source_text" not in row and row["project_id"] == "room-a", "the binding stands without its copy"
    assert sb.task_row(root, "absent") == (False, None)
    receipt = sb.export_for_older_body(root)
    assert receipt["texts_missing"] == ["t1"] and "source_text" not in json.loads(
        sb.legacy_path(root).read_text(encoding="utf-8"))["bindings"]["t1"]


def test_a_damaged_copy_is_marked_for_content_readers_and_exported_without_its_text(root):
    """A copy whose bytes no decoding gives back (a corrupt BLOB): the room lookup stands, the content readers get
    the row marked (their words a named gap, never absent), and the export carries every other opening."""
    _bind(root, _row("t1", ref=_ref(client="c1"), text="kept words"))
    _bind(root, _row("t2", ref=_ref(client="c2"), text="other words"))
    with store.open_store(root, write=True) as txn:
        txn.conn.execute("UPDATE binding_texts SET text=x'ff' WHERE digest=?", (sb.text_digest("kept words"),))
    held, row = sb.task_row(root, "t1")
    assert held and row[sb.COPY_UNREADABLE] is True and "source_text" not in row and row["project_id"] == "room-a"
    assert sb.COPY_UNREADABLE not in sb.task_row(root, "t2")[1]
    assert [(r["task_id"], sb.COPY_UNREADABLE in r) for r in sb.room_rows(root, 101)] == [("t1", True), ("t2", False)]
    slim = sb.projection(root)
    assert [sb.COPY_UNREADABLE in r for r in sb.with_texts(root, [slim["t1"], slim["t2"]])] == [True, False]
    receipt = sb.export_for_older_body(root)
    exported = json.loads(sb.legacy_path(root).read_text(encoding="utf-8"))["bindings"]
    assert receipt["texts_missing"] == ["t1"] and exported["t2"]["source_text"] == "other words"
    assert "source_text" not in exported["t1"] and sb.COPY_UNREADABLE not in exported["t1"]


def test_nothing_to_export_writes_no_file_but_an_imported_empty_legacy_file_comes_back(tmp_path):
    fresh = tmp_path / "fresh"
    sb.prepare(fresh)
    assert sb.export_for_older_body(fresh)["status"] == "nothing_to_export" and not sb.legacy_path(fresh).exists()
    assert sb.evidence(fresh) is False, "a never-used root proves nothing"
    used = tmp_path / "used"
    _legacy(used, {})
    sb.prepare(used)
    assert sb.evidence(used) is True, "an imported empty legacy file is history"
    receipt = sb.export_for_older_body(used)
    assert receipt["status"] == "completed" and json.loads(sb.legacy_path(used).read_text(encoding="utf-8"))["bindings"] == {}


def test_after_a_failed_import_the_legacy_file_stays_for_the_older_body_and_no_fence_is_taken(tmp_path):
    _legacy(tmp_path, {})
    sb.legacy_path(tmp_path).write_text("{torn", encoding="utf-8")
    sb.prepare(tmp_path)
    assert _meta(tmp_path, sb.IMPORT)["state"] == "failed"
    assert sb.export_for_older_body(tmp_path)["status"] == "legacy_file_kept"
    assert sb.legacy_path(tmp_path).read_text(encoding="utf-8") == "{torn" and _meta(tmp_path, sb.EXPORT) is None


def test_an_owed_return_refuses_the_export_and_no_other_file_is_ever_overwritten(root):
    _bind(root, _row("t1", origin_absent="system"))
    assert sb.export_for_older_body(root)["status"] == "completed"
    assert sb.export_for_older_body(root)["status"] == "completed", "this store's own recorded export is rewritten"
    sb.legacy_path(root).unlink()  # the older body's return went missing
    assert sb.import_legacy(root)["state"] == "owed"
    with pytest.raises(StoreMigrating, match="did not come back"):
        sb.export_for_older_body(root)  # never the table written back over the debt
    assert not sb.legacy_path(root).exists()
    other = root / "other"
    sb.prepare(other)
    _bind(other, _row("t1", origin_absent="system"))
    raw = _legacy(other, {"older": _row("older", origin_absent="system")})  # an older body's file, not merged yet
    with pytest.raises(StoreMigrating, match="never overwritten"):
        sb.export_for_older_body(other)
    assert sb.legacy_path(other).read_bytes() == raw and _meta(other, sb.EXPORT) is None
    sb.forget(other)


def test_a_failed_export_lifts_its_fence_and_removes_only_the_bytes_it_wrote(root, monkeypatch):
    from ouroboros import utils

    _bind(root, _row("t1", origin_absent="system"))

    def full(*_args, **_kwargs):
        raise OSError(errno.ENOSPC, "No space left on device")

    with monkeypatch.context() as scoped:
        scoped.setattr(utils, "write_bytes_atomic", full)
        with pytest.raises(OSError):
            sb.export_for_older_body(root)
    assert _meta(root, sb.EXPORT) is None and not sb.legacy_path(root).exists()
    assert _bind(root, _row("t2", origin_absent="system"))[1] == "inserted", "binds open again"
    with monkeypatch.context() as scoped:
        scoped.setattr(store, "fsync_directory", full)  # the file is written, then the attempt fails
        with pytest.raises(OSError):
            sb.export_for_older_body(root)
    assert _meta(root, sb.EXPORT) is None and not sb.legacy_path(root).exists(), "its own bytes are gone"
    raw = _legacy(root, {"older": _row("older", origin_absent="system")})
    with pytest.raises(StoreMigrating):
        sb.export_for_older_body(root)
    assert sb.legacy_path(root).read_bytes() == raw, "bytes another writer left are never removed"


def test_the_evidence_probe_creates_nothing_and_counts_a_row(tmp_path):
    absent = tmp_path / "absent"
    assert sb.evidence(absent) is False and not store.store_path(absent).exists()
    sb.prepare(tmp_path)
    assert sb.evidence(tmp_path) is False
    _bind(tmp_path, _row("t1", origin_absent="system"))
    assert sb.evidence(tmp_path) is True


def test_the_offline_entry_exports(root, capsys):
    _bind(root, _row("t1", origin_absent="system"))
    assert sb.main(["export", str(root)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "completed" and sb.legacy_path(root).is_file()
    assert sb.main(["export"]) == 2


def test_activity_pins_the_import_proof_before_the_lock_even_on_a_warm_map(root, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("activity probed the file or store under the lock")

    def pinned():
        with sb.read_before(root), monkeypatch.context() as locked:
            locked.setattr(sb, "legacy_present", forbidden)
            locked.setattr(store, "open_store", forbidden)
            return sb.display_activity(root, {"room-a"})

    assert pinned() == (frozenset(), True)
    _legacy(root, {"t": _row("t")})
    assert pinned() == (frozenset(), False)
    assert sb.import_legacy(root)["state"] == "done"
    assert pinned() == ({"room-a"}, True)
    assert sb.export_for_older_body(root)["status"] == "completed"
    _legacy(root, {"t": _row("t"), "other": _row("other", project="room-b")})
    assert sb.display_activity(root, {"room-b"}) == (frozenset(), False)

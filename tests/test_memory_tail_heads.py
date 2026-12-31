"""The additive tail heads are disposable read aids, not a second chat history."""
import json
import sqlite3
from contextlib import closing, contextmanager
from contextvars import Context

import pytest

from ouroboros import chronicle_heads as heads, chronicle_pages, dialogue_store as dialogue
from ouroboros import maintenance, maintenance_jobs, memory_inventory as inventory, memory_view
from ouroboros.chronicle_store import ChronicleStore, capture
from ouroboros.platform_layer import kernel_file_locks_enforced
from tests import _memory_inventory_shared as shared

META = inventory._META_VERSION  # the facts' version a writer stores now; a prefix of another is another source


def _sql(chronicle, statement, params=()):
    with closing(sqlite3.connect(chronicle.index_path)) as db, db:
        return db.execute(statement, params).fetchall()


def _head_positions(chronicle):
    return {pos for pos, in _sql(chronicle, "SELECT pos FROM tail_heads")}


def _set_tail(chronicle, state):
    _sql(chronicle, "UPDATE state SET value=? WHERE key='tail'", (json.dumps(state),))


def _trace_index(monkeypatch, install):
    real = sqlite3.connect

    def connect(path, *args, **kwargs):
        db = real(path, *args, **kwargs)
        if str(path).split("?", 1)[0].replace("\\", "/").endswith("/index.sqlite3"):
            install(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)


def _grouping(chronicle, source):
    """Read the actual first-pass consumer's pages, without depending on the stored head encoding."""
    with capture(chronicle.data_root, read_only=True, view_plan=inventory.tail_read_plan(heads=True)):
        state, pages = chronicle.tail_fact_pages(source)
        return state, {fact[0]: fact for page in pages for fact in page.facts()}


def _codec_page(chronicle, source, *, use_heads):
    with capture(chronicle.data_root, read_only=True, view_plan=inventory.tail_read_plan(heads=use_heads)):
        _, (page,) = chronicle.tail_fact_pages(source)
    assert isinstance(page, heads.HeadPage) == use_heads
    return page


def _job(root, **kwargs):
    return maintenance.run_job(root, "memory_tail", **kwargs)


@pytest.fixture
def filled(tmp_path):
    shared.world(tmp_path)
    assert _job(tmp_path) == {"state": "done", "items": 10}
    chronicle = ChronicleStore(tmp_path)
    tail = chronicle.tail_state()
    assert tail["source"]["meta"] == META and tail["complete"]
    return chronicle, tail


def _without_heads(chronicle):
    # Model the parent body: its six fields, source and complete tail already exist.
    # A trigger on tail_rows would otherwise survive removing just the additive table.
    for name, in _sql(chronicle, "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='tail_rows' "
                      "AND instr(lower(sql), 'tail_heads') > 0"):
        quoted = name.replace('"', '""')
        _sql(chronicle, f'DROP TRIGGER "{quoted}"')
    _sql(chronicle, "DROP TABLE tail_heads")
    _sql(chronicle, "DELETE FROM state WHERE key='tail_heads'")


# The R4 reader (head format 1) framed each matching head in SQL from the stored row; ``tail_heads`` now stores those
# very bytes. Kept verbatim as the independent oracle of every stored frame and of an R4 reader meeting newer heads.
_R4_FRAME = (f"CASE WHEN head IS NULL THEN {chronicle_pages._FACT_HEAD} || (meta || ',null]') "
             f"WHEN unicode(head)=123 THEN {chronicle_pages._FACT_HEAD} || (head || ']') "
             "ELSE '[' || pos || ',' || seq || ',' || char(31) || row_sha256 || char(31) || coalesce(legacy,'') "
             "|| char(31) || head END")
_R4_PAGE = (f"SELECT CAST(group_concat({_R4_FRAME}, char(30)) FILTER (WHERE terminal IS NULL) AS BLOB), "
            f"CAST({chronicle_pages._TERMINAL_GROUP} FILTER (WHERE terminal IS NOT NULL) AS BLOB), "
            f"max(pos), min(seq), max(seq), count(*) FROM ({heads._JOINED})")
_ALL = (-(1 << 63), 1_000)  # after, size: every stored row in one page


def _r4_page(chronicle, texts, meta=META):
    """The page the R4 reader frames from the stored rows with the R4 head ``texts`` (``{pos: text}``), held in a
    connection-local table that stands in for ``tail_heads``."""
    with closing(sqlite3.connect(chronicle.index_path, isolation_level=None)) as db:
        db.execute("CREATE TEMP TABLE tail_heads (pos INTEGER PRIMARY KEY, seq INTEGER NOT NULL, "
                   "row_sha256 TEXT NOT NULL, meta INTEGER NOT NULL, format INTEGER NOT NULL, head TEXT NOT NULL)")
        db.executemany("INSERT INTO temp.tail_heads SELECT pos, seq, row_sha256, ?, 1, ? FROM main.tail_rows "
                       "WHERE pos=?", [(meta, text, pos) for pos, text in texts.items()])
        return db.execute(_R4_PAGE, (*_ALL, meta, 1)).fetchone()


def _stored_texts(chronicle, positions):
    """The R4 head text of each stored row at ``positions``, from its stored metadata."""
    return {pos: heads.head_text(json.loads(meta), sha)
            for pos, sha, meta in _sql(chronicle, "SELECT pos, row_sha256, meta FROM tail_rows") if pos in positions}


def _plain(fact):
    """A fact with a typed head's rebuilt owner keys spelled as lists, as JSON holds them."""
    meta = fact[4]
    if isinstance(meta.get("source_keys"), heads._OwnerKeys):
        meta = {**meta, "source_keys": [list(key) for key in meta["source_keys"]]}
    return [*fact[:4], meta, *fact[5:]]


def test_parent_v16_reads_without_writing_and_backfills_heads_in_resumable_batches(filled, monkeypatch):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    _, whole = chronicle.tail_facts(source)
    ordinary = [row[0] for row in whole if row[5] is None]
    journal = chronicle.log_path.read_bytes()
    schema = _sql(chronicle, "PRAGMA user_version")
    _without_heads(chronicle)
    before = chronicle.index_path.read_bytes()
    assert _grouping(chronicle, source) == (tail, {row[0]: row for row in whole})
    assert inventory.tail_owed(root) and chronicle.index_path.read_bytes() == before

    monkeypatch.setattr(heads, "_FILL", 3)
    stopped = _job(root, should_stop=lambda: bool(_head_positions(chronicle)))
    assert stopped == {"state": "pending", "items": 3}
    assert _head_positions(chronicle) == set(ordinary[:3])
    partial_tail, partial = _grouping(chronicle, source)
    assert partial_tail == tail and set(partial) == {row[0] for row in whole}
    assert {pos for pos, row in partial.items() if len(row) == 5} == set(ordinary[:3])
    assert all(partial[row[0]] == row for row in whole if row[0] not in ordinary[:3])

    assert _job(root) == {"state": "done", "items": len(ordinary) - 3}
    assert _head_positions(chronicle) == set(ordinary) and not inventory.tail_owed(root)
    assert chronicle.tail_facts(source) == (tail, whole)
    assert _sql(chronicle, "PRAGMA user_version") == schema and chronicle.log_path.read_bytes() == journal


@pytest.mark.parametrize("stop_at", [None, 0, 2], ids=["finish", "after-suffix", "during-heads"])
def test_resumed_v16_fill_finishes_heads_in_the_same_job_or_keeps_the_debt(tmp_path, monkeypatch, stop_at):
    shared.world(tmp_path)
    chronicle = ChronicleStore(tmp_path)
    with monkeypatch.context() as small_batch:
        small_batch.setattr(inventory, "_FILL_ROWS", 4)
        assert _job(tmp_path, should_stop=lambda: True) == {"state": "pending", "items": 4}
    pending = chronicle.tail_state()
    _, prefix = chronicle.tail_facts(pending["source"])
    inherited = {row[0] for row in prefix if row[5] is None}
    assert not pending["complete"] and len(inherited) == 4
    _without_heads(chronicle)
    monkeypatch.setattr(heads, "_FILL", 2)

    def stop():
        return stop_at is not None and len(inherited & _head_positions(chronicle)) >= stop_at

    resumed = _job(tmp_path, should_stop=stop)
    tail, whole = chronicle.tail_facts(pending["source"])
    assert tail["complete"] and len(whole) == 10 and whole[:4] == prefix
    if stop_at is None:
        assert resumed["state"] == "done" and not inventory.tail_owed(tmp_path)
        assert resumed["items"] == len(whole) - len(prefix) + len(inherited)
    else:
        assert resumed == {"state": "pending", "items": len(whole) - len(prefix) + stop_at}
        assert len(_head_positions(chronicle) & inherited) == stop_at and inventory.tail_owed(tmp_path)
        _, mixed = _grouping(chronicle, pending["source"])
        assert len(mixed) == len(whole) and all(mixed[row[0]] == row for row in prefix[stop_at:])
        assert _job(tmp_path) == {"state": "done", "items": len(inherited) - stop_at}
    assert _head_positions(chronicle) == {row[0] for row in whole if row[5] is None}
    assert _job(tmp_path) is None  # no retry just to finish work this pass already did


def test_head_fill_cas_loses_to_a_real_tail_extension_and_resumes(filled, monkeypatch):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    _sql(chronicle, "DELETE FROM tail_heads")
    _sql(chronicle, "DELETE FROM state WHERE key='tail_heads'")
    monkeypatch.setattr(heads, "_FILL", 2)
    assert _job(root, should_stop=lambda: True) == {"state": "pending", "items": 2}
    prefix = _head_positions(chronicle)
    real, winner = ChronicleStore._publishing, []

    @contextmanager
    def before_lock(self, *args, **kwargs):
        if not winner:
            winner.append(None)  # only the job's first write, before it acquires the lock
            dialogue.append(root, "chat", shared.msg("2026-09-04T00:00:00Z", "new row", client_message_id="new"))
            assert inventory.rows_after_frontier(root)[-1][1]["client_message_id"] == "new"
            winner[0] = self.tail_state(), self.tail_state("tail_heads"), _head_positions(self)
        with real(self, *args, **kwargs) as db:
            yield db

    with monkeypatch.context() as intercept:
        intercept.setattr(ChronicleStore, "_publishing", before_lock)
        assert _job(root) == {"state": "pending", "items": 0}
    advanced, cursor, stored = winner[0]
    assert advanced["upper"] > tail["upper"] and stored == prefix | {20}
    assert (chronicle.tail_state(), chronicle.tail_state("tail_heads"), _head_positions(chronicle)) == winner[0]
    assert cursor and inventory.tail_owed(root)
    _, whole = chronicle.tail_facts(source)
    ordinary = {row[0] for row in whole if row[5] is None}
    assert _job(root) == {"state": "done", "items": len(ordinary - stored)}
    assert _head_positions(chronicle) == ordinary and chronicle.tail_facts(source) == (advanced, whole)


def test_due_check_does_not_mix_cursors_across_a_real_tail_extension(filled, monkeypatch):
    chronicle, tail = filled
    root = chronicle.data_root
    anchored, observed = inventory._anchored, []

    def extend_at_anchor(root, state):
        assert state == tail
        dialogue.append(root, "chat", shared.msg("2026-09-04T00:00:00Z", "new row", client_message_id="new"))
        assert inventory.rows_after_frontier(root)[-1][1]["client_message_id"] == "new"
        observed.append(chronicle.tail_state())
        assert observed[-1]["upper"] > tail["upper"]
        assert chronicle.tail_state("tail_heads")["tail"] == observed[-1] and 20 in _head_positions(chronicle)
        return anchored(root, state)

    with monkeypatch.context() as interleave:
        interleave.setattr(inventory, "_anchored", extend_at_anchor)
        assert not inventory.tail_owed(root)  # neither coherent state owed heads; the interleaving must not create debt
    assert len(observed) == 1 and _job(root) is None


def test_refused_head_write_records_failed_job_without_arming_another_pass(filled, monkeypatch):
    chronicle, tail = filled
    root = chronicle.data_root
    _sql(chronicle, "DELETE FROM tail_heads")
    _sql(chronicle, "DELETE FROM state WHERE key='tail_heads'")

    def authorize(action, table, *_):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT and table == "state" else sqlite3.SQLITE_OK

    with monkeypatch.context() as fault:
        _trace_index(fault, lambda db: db.set_authorizer(authorize))
        with pytest.raises(sqlite3.DatabaseError):
            _job(root)
    assert maintenance_jobs.job(root, "memory_tail")["state"] == "failed"
    assert inventory.tail_owed(root) and "memory_tail" not in maintenance.due(root)
    assert chronicle.tail_state() == tail and chronicle.tail_state("tail_heads") is None
    assert _job(root)["state"] == "done" and not inventory.tail_owed(root)  # another child pass can recover


def test_busy_head_writer_keeps_debt_pending(filled, monkeypatch):
    chronicle, tail = filled
    root = chronicle.data_root
    _sql(chronicle, "DELETE FROM state WHERE key='tail_heads'")
    publishing = ChronicleStore._publishing
    monkeypatch.setattr(ChronicleStore, "_publishing", lambda self, *_args: publishing(self, 0))
    with closing(sqlite3.connect(chronicle.index_path, isolation_level=None)) as holder:
        holder.execute("BEGIN IMMEDIATE")  # a reserved writer allows the due and scan reads, not the cursor write
        assert _job(root) == {"state": "pending", "items": 0}
    assert chronicle.tail_state() == tail and chronicle.tail_state("tail_heads") is None
    assert maintenance_jobs.job(root, "memory_tail")["state"] == "pending" and "memory_tail" in maintenance.due(root)
    assert _job(root)["state"] == "done" and not inventory.tail_owed(root)


def test_name_only_lock_tier_extends_whole_tail_then_enforced_tier_catches_up(tmp_path, monkeypatch):
    import errno

    shared.world(tmp_path)
    chronicle = ChronicleStore(tmp_path)
    if not kernel_file_locks_enforced(chronicle.lock_path):
        pytest.skip("the catch-up leg needs a kernel-locking temporary directory")
    try:
        kernel_file_locks_enforced(chronicle.lock_path, known=(False, errno.ENOLCK), probe=False)
        with monkeypatch.context() as forbid:
            forbid.setattr(heads, "head_text", lambda *_: pytest.fail("head built while the name tier is known"))
            assert _job(tmp_path) == {"state": "done", "items": 10}
            dialogue.append(tmp_path, "chat", shared.msg("2026-09-04T00:00:00Z", "new row", client_message_id="new"))
            assert inventory.rows_after_frontier(tmp_path)[-1][1]["client_message_id"] == "new"
            assert not _head_positions(chronicle) and chronicle.tail_state("tail_heads") is None
            assert _job(tmp_path) is None
            state = chronicle.tail_state()
            with capture(tmp_path, view_plan=inventory.tail_read_plan(heads=True)):
                _, pages = chronicle.tail_fact_pages(state["source"])
                assert pages and all(not isinstance(page, heads.HeadPage) for page in pages)
    finally:
        kernel_file_locks_enforced(chronicle.lock_path, known=(True, None), probe=False)

    before = chronicle.tail_facts(state["source"])
    ordinary = {row[0] for row in before[1] if row[5] is None}
    assert 20 in ordinary and inventory.tail_owed(tmp_path)
    assert _job(tmp_path) == {"state": "done", "items": len(ordinary)}
    assert not inventory.tail_owed(tmp_path) and chronicle.tail_facts(state["source"]) == before
    assert _head_positions(chronicle) == ordinary


def test_idle_job_touches_no_history_rows_and_a_passive_suffix_does_not_write(filled, monkeypatch):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    before, reads = chronicle.index_path.read_bytes(), []

    def authorize(action, table, column, *_):
        if action == sqlite3.SQLITE_READ and table in {"tail_rows", "tail_heads"}:
            reads.append((table, column))
        return sqlite3.SQLITE_OK

    with monkeypatch.context() as trace:
        _trace_index(trace, lambda db: db.set_authorizer(authorize))
        assert _job(root) is None
        assert inventory.fill_tail(root, lambda: False) == {"state": "done", "items": 0}
    assert not reads and chronicle.index_path.read_bytes() == before

    dialogue.append(root, "chat", shared.msg("2026-09-04T00:00:00Z", "live suffix", client_message_id="live"))
    with capture(root, read_only=True):
        assert inventory.rows_after_frontier(root)[-1][1]["client_message_id"] == "live"
    assert chronicle.index_path.read_bytes() == before and chronicle.tail_state() == tail
    assert 20 not in _head_positions(chronicle)
    assert inventory.rows_after_frontier(root)[-1][1]["client_message_id"] == "live"
    assert 20 in _head_positions(chronicle) and chronicle.tail_facts(source)[1][-1][0] == 20


def test_complete_head_receipt_cannot_certify_individual_rows(filled):
    chronicle, tail = filled
    source = tail["source"]
    ready = chronicle.tail_state("tail_heads")
    assert ready and _head_positions(chronicle) >= {10, 11, 12, 13, 14, 15}
    _, whole = chronicle.tail_facts(source)
    exact = {row[0]: row for row in whole}
    _sql(chronicle, "UPDATE tail_heads SET meta=meta-1 WHERE pos=10")
    _sql(chronicle, "UPDATE tail_heads SET format=format+1 WHERE pos=11")
    _sql(chronicle, "UPDATE tail_heads SET seq=seq+1 WHERE pos=12")
    _sql(chronicle, "UPDATE tail_heads SET row_sha256='other row' WHERE pos=13")
    _sql(chronicle, "DELETE FROM tail_heads WHERE pos=14")

    state, grouped = _grouping(chronicle, source)
    assert chronicle.tail_state("tail_heads") == ready and state == tail
    assert {pos: grouped[pos] for pos in range(10, 15)} == {pos: exact[pos] for pos in range(10, 15)}
    assert len(grouped[15]) == 5 and grouped[15][:4] == exact[15][:4]


def test_a_legacy_only_row_update_drops_its_head_and_receipt_until_refilled(filled):
    # The page join compares pos, seq, sha and versions, not the legacy address a frame repeats: only the update
    # trigger keeps a head from reading back an address its row no longer stores.
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    _, whole = chronicle.tail_facts(source)
    exact = {row[0]: row for row in whole}
    _, grouped = _grouping(chronicle, source)
    moved = ["moved.jsonl", 99]
    assert len(grouped[12]) == 5 and exact[12][3] != moved and chronicle.tail_state("tail_heads")
    _sql(chronicle, "UPDATE tail_rows SET legacy=? WHERE pos=12", (json.dumps(moved),))
    assert _sql(chronicle, "SELECT pos, seq, row_sha256 FROM tail_rows WHERE pos=12") == [tuple(exact[12][:3])]
    assert 12 not in _head_positions(chronicle) and chronicle.tail_state("tail_heads") is None
    exact[12] = [*exact[12][:3], moved, *exact[12][4:]]
    assert chronicle.tail_facts(source) == (tail, [exact[row[0]] for row in whole])
    state, partial = _grouping(chronicle, source)  # the row reads whole, with the address it now stores
    assert state == tail and partial[12] == exact[12] and inventory.tail_owed(root)
    before = {pos: _plain(fact) for pos, fact in grouped.items()}
    assert {pos: _plain(fact) for pos, fact in partial.items() if pos != 12} == {
        pos: fact for pos, fact in before.items() if pos != 12}

    assert _job(root) == {"state": "done", "items": 1}
    assert 12 in _head_positions(chronicle) and not inventory.tail_owed(root)
    _, refilled = _grouping(chronicle, source)
    assert len(refilled[12]) == 5 and refilled[12][:4] == exact[12][:4]
    assert {pos: _plain(fact) for pos, fact in refilled.items()} == {**before, 12: [*before[12][:3], moved,
                                                                                   before[12][4]]}


def test_head_page_extracts_whole_metadata_only_for_missing_heads_and_terminals(tmp_path):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    rows = [[pos, seq, f"{pos:064x}", None, {"task_id": "t", "body": str(pos) * 8192},
             "completed" if pos == 3 else None] for pos, seq in enumerate((2, 6, 4, 8, 10))]
    source = {"meta": META}
    state = {"source": source, "complete": True, "upper": 11, "anchor": rows[-1][1:3]}
    assert chronicle.extend_tail(None, rows, state, replace=True)
    _sql(chronicle, "DELETE FROM tail_heads WHERE pos=2")  # an ordinary row from the old writer
    params = (0, 3, source["meta"], heads.HEAD_FORMAT)
    (ordinary, terminal, last, first_seq, last_seq, count), = _sql(chronicle, heads.HEAD_PAGE_SQL, params)
    assert (last, first_seq, last_seq, count) == (3, 4, 8, 3)
    page = heads.HeadPage(ordinary, terminal, count, (first_seq, last_seq))
    facts = list(page.facts())
    assert facts == [rows[2], [*rows[1][:4], {"task_id": "t"}], rows[3]]

    extracted = []

    def observe(pos, meta):
        extracted.append(pos)
        return meta

    # A connection-local view makes metadata extraction observable without pinning SQLite's bytecode.
    with closing(sqlite3.connect(chronicle.index_path)) as db:
        db.create_function("observe_meta", 2, observe)
        db.execute("CREATE TEMP VIEW tail_rows AS SELECT pos, seq, row_sha256, legacy, "
                   "observe_meta(pos, meta) AS meta, terminal FROM main.tail_rows")
        assert db.execute(heads.HEAD_PAGE_SQL, params).fetchone() == (
            ordinary, terminal, last, first_seq, last_seq, count,
        )
    assert sorted(extracted) == [2, 3]


@pytest.mark.parametrize("writer", ["direct", "backfill"])
def test_stored_head_frames_are_the_r4_page_bytes(tmp_path, writer):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    owner = inventory.row_meta(shared.msg("2026-09-04T00:00:00Z", "Words", source="web", client_message_id="typed",
                                          task_id="NaN", root_task_id="Infinity"))
    metas = (owner, {"chat_id": 7, "task_id": "t", "body": "-Infinity, NaN"},
             {"chat_id": 7, "task_id": "NaN", "reply_to": {"task_id": "Infinity"}},
             {"chat_id": 7, "task_id": "t3", "score": float("nan")}, {"task_id": "terminal"},
             {"chat_id": 7, "direction": "in", "task_id": "t5"})
    shas, addresses = {2: 'q"\\\n\x01é\x7f\u2028' + "c" * 40}, {0: ["archive.jsonl", 12], 2: ['odd\x1f".jsonl', 4]}
    rows = [[pos, seq, shas.get(pos, f"{pos:064x}"), addresses.get(pos), metas[pos], "completed" if pos == 4 else None]
            for pos, seq in enumerate((20, 10, 40, 30, 50, 60))]
    state = {"source": {"meta": META}, "complete": True, "upper": 81, "anchor": [80, "7" * 64]}
    assert chronicle.extend_tail(None, rows, state, replace=True)
    for stored in ((6, 70, "6" * 64, '[ "imp\\u043ert.jsonl" , 7 ]', '{"task_id": "imp\\u043ert", "chat_id": 7}'),
                   (7, 80, "7" * 64, None, '{"chat_id":7,  "task_id":"Infinity"}')):
        _sql(chronicle, "INSERT INTO tail_rows VALUES (?,?,?,?,?,NULL)", stored)  # another writer's spelling
    if writer == "direct":
        _sql(chronicle, "DELETE FROM tail_heads WHERE pos=5")  # an ordinary row from the old writer
        framed = {0, 1, 2}
    else:
        _sql(chronicle, "DELETE FROM tail_heads")
        _sql(chronicle, "DELETE FROM state WHERE key='tail_heads'")
        assert heads.fill_heads(chronicle, state, lambda: False) == {"state": "done", "items": 6}
        framed = {0, 1, 2, 5, 6, 7}
    assert _head_positions(chronicle) == framed  # a real NaN reads whole; a string spelling one does not
    assert {pos for pos, in _sql(chronicle, "SELECT pos FROM tail_heads WHERE instr(head, char(31))")} == framed - {2}

    page, = _sql(chronicle, heads.HEAD_PAGE_SQL, (*_ALL, META, heads.HEAD_FORMAT))
    full, = _sql(chronicle, chronicle_pages.TAIL_PAGE_SQL.format(terminal=""), _ALL)
    assert page == _r4_page(chronicle, _stored_texts(chronicle, framed)) and page[1:] == full[1:]
    # On every SQLite the framed rows decode by themselves: expect their grouping inputs from the stored rows.
    stored = _sql(chronicle, "SELECT pos, seq, row_sha256, legacy, meta FROM tail_rows")
    expected = {pos: [pos, seq, sha, None if legacy is None else json.loads(legacy), heads.head(json.loads(meta))]
                for pos, seq, sha, legacy, meta in stored if pos in framed}
    headed = heads.HeadPage(page[0], page[1], page[5], page[3:5])
    good = {pos: _plain(fact) for pos, fact in headed.heads_at(framed).items()}
    assert good == expected
    assert (good[0][4]["task_id"], good[0][4]["root_task_id"], good[2][4]["reply_to"]) == (
        "NaN", "Infinity", {"task_id": "Infinity"})
    if sqlite3.sqlite_version_info < (3, 42, 0):  # the full reader cannot read the real NaN either
        with pytest.raises(heads.HeadsUnproven):
            headed.facts()
        return
    actual = list(headed.facts())
    oracle = list(chronicle_pages.FactPage(full[0], full[1], full[5], full[3:5]).rows())
    assert [fact[:4] for fact in actual] == [fact[:4] for fact in oracle]
    assert {fact[0]: len(fact) for fact in actual} == {pos: 5 if pos in framed else 6 for pos in range(8)}
    assert {fact[0]: _plain(fact) for fact in actual if fact[0] in framed} == good


def test_heads_of_another_format_read_whole_until_refilled_as_frames(filled):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    framed, stored = _head_positions(chronicle), _sql(chronicle, "SELECT * FROM tail_heads ORDER BY pos")
    texts = _stored_texts(chronicle, framed)
    page, = _sql(chronicle, heads.HEAD_PAGE_SQL, (*_ALL, source["meta"], heads.HEAD_FORMAT))
    full, = _sql(chronicle, chronicle_pages.TAIL_PAGE_SQL.format(terminal=""), _ALL)
    assert page == _r4_page(chronicle, texts)
    assert _sql(chronicle, _R4_PAGE, (*_ALL, source["meta"], 1)) == [full]  # an R4 reader meets none of its heads

    # What the R4 writer left: its head texts, of format 1, complete for this very tail.
    for pos, text in texts.items():
        _sql(chronicle, "UPDATE tail_heads SET format=1, head=? WHERE pos=?", (text, pos))
    _sql(chronicle, "UPDATE state SET value=? WHERE key='tail_heads'",
         (json.dumps({"tail": tail, "format": 1, "after": None}),))
    assert _sql(chronicle, _R4_PAGE, (*_ALL, source["meta"], 1)) == [page]
    assert _sql(chronicle, heads.HEAD_PAGE_SQL, (*_ALL, source["meta"], heads.HEAD_FORMAT)) == [full]
    _, whole = chronicle.tail_facts(source)
    assert _grouping(chronicle, source) == (tail, {row[0]: row for row in whole})
    assert inventory.tail_owed(root)
    assert _job(root) == {"state": "done", "items": len(framed)}
    # The backfill frames every row exactly as the writer that added it did.
    assert _sql(chronicle, "SELECT * FROM tail_heads ORDER BY pos") == stored and not inventory.tail_owed(root)


def test_only_metadata_spelling_a_nonfinite_number_is_decoded_for_it(tmp_path, monkeypatch):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    metas = ({"task_id": "t"}, {"task_id": "NaN"}, {"task_id": "t", "note": "-Infinity"},
             {"task_id": "t", "score": float("-inf")})
    rows = [[pos, pos + 1, f"{pos:064x}", None, meta, None] for pos, meta in enumerate(metas)]
    decoded, finite = [], heads._finite

    def observe(text):
        decoded.append(text)
        return finite(text)

    monkeypatch.setattr(heads, "_finite", observe)
    state = {"source": {"meta": META}, "complete": True, "upper": 5, "anchor": rows[-1][1:3]}
    assert chronicle.extend_tail(None, rows, state, replace=True)
    assert decoded == [heads._dumps(meta) for meta in metas[1:]] and _head_positions(chronicle) == {0, 1, 2}


@pytest.mark.parametrize("text", ['{"task_id":"t2"}', '[12,0,"other",null,{}],[13,0,"another",null,{}]'],
                         ids=["unframed", "two-facts"])
def test_a_stored_head_that_is_not_one_frame_is_unproven(filled, text):
    chronicle, tail = filled
    _sql(chronicle, "UPDATE tail_heads SET head=? WHERE pos=12", (text,))
    page = _codec_page(chronicle, tail["source"], use_heads=True)
    with pytest.raises(heads.HeadsUnproven):
        page.facts()
    with pytest.raises(heads.HeadsUnproven):
        page.heads_at({12})
    if text.startswith("{"):  # the warm reads a fact's metadata, and this text is no fact
        with pytest.raises(heads.HeadsUnproven):
            page.tasks()


@pytest.mark.parametrize("meta", [15, None], ids=["superseded-version", "unversioned"])
def test_unversioned_or_wrong_tail_reads_dialogue_then_refills(filled, meta):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    wrong = {key: value for key, value in source.items() if key != "meta"}
    if meta is not None:
        wrong["meta"] = meta
    expected = shared.cold(root, source["frontier"])
    _set_tail(chronicle, {**tail, "source": wrong})
    with capture(root, read_only=True, view_plan=inventory.tail_read_plan(heads=True)):
        assert chronicle.tail_fact_pages(source) is None
        assert inventory.rows_after_frontier(root) == expected
    assert chronicle.tail_state()["source"] == wrong
    assert _job(root) == {"state": "done", "items": len(expected)}
    assert chronicle.tail_state()["source"] == source and inventory.rows_after_frontier(root) == expected


def test_ignored_duplicate_never_replaces_the_existing_rows_head(filled):
    chronicle, state = filled
    source = state["source"]
    _, whole = chronicle.tail_facts(source)
    original = next(row for row in whole if row[0] == 12)
    assert original[4]["task_id"] == "t2"
    duplicate = [*original[:4], {**original[4], "task_id": "ignored writer"}, original[5]]
    assert chronicle.extend_tail(state, [duplicate], state)
    assert chronicle.tail_facts(source) == (state, whole)
    assert _grouping(chronicle, source)[1][12][4]["task_id"] == "t2"


def test_old_six_field_replace_and_schema_reset_cannot_reuse_stale_heads(filled):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    facts = chronicle.tail_facts(source)
    previous = _sql(chronicle, "SELECT * FROM tail_rows ORDER BY pos")
    journal = chronicle.log_path.read_bytes()
    assert _grouping(chronicle, source)[1][12][4]["task_id"] == "t2"
    # The preceding body resets the six-field projection without touching the additive table.
    with closing(sqlite3.connect(chronicle.index_path)) as db, db:
        db.execute("DELETE FROM tail_rows")
        for pos, seq, sha, legacy, raw, terminal in previous:
            if pos == 12:
                raw = json.dumps({**json.loads(raw), "task_id": "older writer"})
            db.execute("INSERT OR IGNORE INTO tail_rows VALUES (?,?,?,?,?,?)", (pos, seq, sha, legacy, raw, terminal))
    assert not _head_positions(chronicle) and chronicle.tail_state("tail_heads") is None
    assert _grouping(chronicle, source)[1][12][4]["task_id"] == "older writer"

    _sql(chronicle, "PRAGMA user_version=4")  # reopen/replay through the real schema reset
    assert chronicle.tail_state() is None and _head_positions(chronicle) == set()
    assert _sql(chronicle, "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='tail_rows' ORDER BY name") == [
        ("tail_heads_delete",), ("tail_heads_update",),
    ]
    assert chronicle.log_path.read_bytes() == journal
    assert _job(root) == {"state": "done", "items": len(previous)}
    assert chronicle.tail_facts(source) == facts
    assert _grouping(chronicle, source)[1][12][4]["task_id"] == "t2"


def test_refused_replacement_rolls_back_rows_heads_and_the_old_writer_trigger(filled, monkeypatch):
    chronicle, tail = filled
    source, receipt = tail["source"], chronicle.tail_state("tail_heads")
    _, rows = chronicle.tail_facts(source)
    positions = _head_positions(chronicle)
    replacement = next(row for row in rows if row[0] == 12)

    def refuse_insert(action, table, *_):
        return sqlite3.SQLITE_DENY if action == sqlite3.SQLITE_INSERT and table == "tail_rows" else sqlite3.SQLITE_OK

    with monkeypatch.context() as intercept:
        _trace_index(intercept, lambda db: db.set_authorizer(refuse_insert))
        assert not chronicle.extend_tail(tail, [replacement], tail, replace=True)
    assert chronicle.tail_facts(source) == (tail, rows)
    assert _head_positions(chronicle) == positions and chronicle.tail_state("tail_heads") == receipt
    _sql(chronicle, "DELETE FROM tail_rows WHERE pos=12")  # the previous writer knows only the tail table
    assert _head_positions(chronicle) == positions - {12} and chronicle.tail_state("tail_heads") is None


def test_bulk_whole_facts_allow_extension_and_publication_but_refuse_unproved_rows(filled, monkeypatch):
    chronicle, tail = filled
    root, source = chronicle.data_root, tail["source"]
    exact = {row[0]: row for row in chronicle.tail_facts(source)[1] if row[0] in {11, 12, 16}}
    _, grouped = _grouping(chronicle, source)
    wanted = {pos: tuple(grouped[pos][1:3]) for pos in exact}
    assert len(wanted) == 3
    statements = []
    with monkeypatch.context() as trace:
        _trace_index(trace, lambda db: db.set_trace_callback(statements.append))
        assert heads.read_whole(chronicle, source, wanted) == exact
    assert len([sql for sql in statements if "tail_rows" in sql.lower()]) == 1

    def other_view():
        dialogue.append(root, "chat", shared.msg("2026-09-04T00:00:00Z", "later", client_message_id="later"))
        assert inventory.rows_after_frontier(root)[-1][1]["client_message_id"] == "later"
        assert chronicle.write_note(room_id="1", task_id="t1", text="a later publication", author=shared.MIND).ok
        assert chronicle.tail_state()["upper"] > tail["upper"]
        return chronicle.tail_facts(source)[1][-1]

    with capture(root, read_only=True, view_plan=inventory.tail_read_plan(heads=True)):
        # The captured pages keep no index transaction alive. A writer can append to
        # the tail and the journal between the capture and its addressed whole read.
        later = Context().run(other_view)  # an independent capture, same installation
        assert heads.read_whole(chronicle, source, wanted) == exact
    assert later[0] == 20
    assert heads.read_whole(chronicle, source, {20: tuple(later[1:3])}) == {20: later}

    for column, value in (("seq", 0), ("row_sha256", "different"), ("meta", "{")):
        original = _sql(chronicle, f"SELECT {column} FROM tail_rows WHERE pos=12")[0][0]
        _sql(chronicle, f"UPDATE tail_rows SET {column}=? WHERE pos=12", (value,))
        with pytest.raises(heads.HeadsUnproven):
            heads.read_whole(chronicle, source, wanted)
        _sql(chronicle, f"UPDATE tail_rows SET {column}=? WHERE pos=12", (original,))
        assert heads.read_whole(chronicle, source, wanted) == exact
    with pytest.raises(heads.HeadsUnproven):
        heads.read_whole(chronicle, source, {**wanted, 99: (999, "missing")})
    with pytest.raises(heads.HeadsUnproven):
        heads.read_whole(chronicle, {**source, "text_revision": source["text_revision"] + 1}, wanted)


def test_whole_read_batches_in_one_snapshot_then_decodes_off_connection(filled, monkeypatch):
    from ouroboros.store import acquisition_budget

    chronicle, tail = filled
    source = tail["source"]
    exact = {row[0]: row for row in chronicle.tail_facts(source)[1] if row[0] in {11, 12, 16}}
    assert sorted(exact) == [11, 12, 16]
    wanted = {pos: tuple(exact[pos][1:3]) for pos in reversed(sorted(exact))}
    opened, statements, decoded, waits = [], [], [], []
    current, load = chronicle._current, heads._load

    def observe_open(**kwargs):
        db = current(**kwargs)
        opened.append(db)
        waits.append(db.execute("PRAGMA busy_timeout").fetchone()[0])
        db.set_trace_callback(lambda sql: statements.append((sql, db.in_transaction)))
        return db

    def observe_decode(blob):
        with pytest.raises(sqlite3.ProgrammingError):
            _ = opened[-1].in_transaction  # the read connection must be closed before any decode
        result = load(blob)
        decoded.append([row[0] for row in result])
        return result

    monkeypatch.setattr(chronicle, "_current", observe_open)
    monkeypatch.setattr(heads, "_load", observe_decode)
    monkeypatch.setattr(heads, "_WHOLE_BATCH", 2)
    assert heads.read_whole(chronicle, source, wanted) == exact
    assert len(opened) == 1
    assert [in_transaction for sql, in_transaction in statements if "tail_rows" in sql] == [True, True]
    assert not any(sql.upper().startswith(("BEGIN", "COMMIT", "END", "ROLLBACK")) for sql, _ in statements)
    assert decoded == [[11, 12], [16]]
    assert 10000 < waits[-1] <= 11000  # a normal second pass can wait out the writer's longest drain
    with capture(chronicle.data_root, read_only=True, view_plan=inventory.tail_read_plan(heads=True)):
        assert heads.read_whole(chronicle, source, wanted) == exact
        assert 0 < waits[-1] <= 5000
        with acquisition_budget(0):
            assert heads.read_whole(chronicle, source, wanted) == exact
            assert waits[-1] == 0

    _sql(chronicle, "UPDATE tail_rows SET meta='{' WHERE pos=16")
    decoded.clear()
    with pytest.raises(heads.HeadsUnproven, match="does not decode"):
        heads.read_whole(chronicle, source, wanted)  # first batch succeeds; second cannot prove the whole read
    assert decoded == [[11, 12]]


def test_mixed_head_page_warms_only_top_level_tasks_and_keeps_grouping_keys(tmp_path, monkeypatch):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    stamp = "2026-09-04T00:00:00Z"
    normal = {**inventory.row_meta(shared.msg(stamp, "Words", source="web", client_message_id="typed",
                                               task_id="007🟩", parent_task_id=7, root_task_id=False,
                                               transport={"provider": "telegram"}, presence_provenance="legacy stamp",
                                               client_surface={"channel": "api_command"}, version_of={"address": "row:1@x#y"})),
              "quiet_finish": 1}
    assert normal["client_surface"] and normal["version_of"], "facts of a heading: read of the whole row, in no head"
    quiz_row = shared.msg(stamp, "Host frame", direction="system", type="quiz_answer",
                          source="owner_quiz_answer", task_id="quiz",
                          quiz={"state": "answered", "comment": "Words on the card"})
    quiz = inventory.row_meta(quiz_row)  # without a client ID, this host row has just its exact source key
    contact = {"task_id": "private", "binding_id": "fixture", "source_event_id": "fixture-contact"}
    private = inventory.row_meta({**quiz_row, "task_id": "private", "presence_provenance": {"binding_id": "fixture"},
                                  "quiz": {**quiz_row["quiz"], "presence_contact": contact}})
    private["quiz"] = {"presence_contact": private.pop("presence_contact")}  # old nested stamp
    reply = {"chat_id": 1, "direction": "in", "task_id": "reply", "parent_task_id": True,
             "reply_to": {"task_id": "nested only", "telegram_room_chat_id": 403}}
    separated = "id\x1e\x1f\0🟩"
    metas = (normal, quiz, private, reply, {"task_id": separated, "root_task_id": 1 << 63},
             {"task_id": {"old": "shape"}, "reply_to": {"root_task_id": "also nested"}},
             {"chat_id": 777, "presence": {"binding_id": "fixture", "task_id": "nested miss"}, "quiet_finish": True,
              "task_id": "unfilled"},
             {"task_id": "terminal", "parent_task_id": "terminal parent"})
    addresses = {0: ["archive.jsonl", 12], 4: ['odd\x1f".jsonl', 4]}
    rows = [[pos, seq, f"{pos:064x}", addresses.get(pos), metas[pos], "completed" if pos == 7 else None]
            for pos, seq in enumerate((20, 10, 40, 30, 60, 50, 70, 80))]
    source = {"meta": META}
    state = {"source": source, "complete": True, "upper": 81, "anchor": rows[-1][1:3]}
    assert chronicle.extend_tail(None, rows, state, replace=True)
    _sql(chronicle, "DELETE FROM tail_heads WHERE pos IN (5,6)")  # rows appended by a previous writer

    full = _codec_page(chronicle, source, use_heads=False)
    page = _codec_page(chronicle, source, use_heads=True)
    expected = full.tasks()
    assert expected == {"", "007🟩", "7", "quiz", "private", "reply", "True", separated, str(1 << 63),
                        "{'old': 'shape'}", "unfilled", "terminal", "terminal parent"}
    scanned, decoded = [], {}
    load, frame_tasks = chronicle_pages._load, chronicle_pages._frame_task_values

    def observe(lane):
        def decode(blob):
            result = load(blob)
            decoded.setdefault(lane, {}).update({fact[0]: len(fact) for fact in result})
            return result
        return decode

    def scan(frame):
        scanned.append(chronicle_pages._frame_pos(frame))
        return frame_tasks(frame)

    with monkeypatch.context() as trace:
        trace.setattr(heads, "_load", observe("exceptional"))
        trace.setattr(chronicle_pages, "_load", observe("full"))
        trace.setattr(chronicle_pages, "_frame_task_values", scan)
        assert page.tasks() == expected
    assert scanned == [5, 6]  # only the missing heads use the legacy task scanner
    assert decoded == {"exceptional": {2: 5, 3: 5, 4: 5}, "full": {5: 6, 7: 6}}  # row 6 never decoded to warm

    actual, oracle = list(page.facts()), list(full.rows())
    assert [fact[:4] for fact in actual] == [fact[:4] for fact in oracle]
    by_pos = {fact[0]: fact for fact in actual}
    assert by_pos[0][4]["root_task_id"] is False and type(by_pos[0][4]["quiet_finish"]) is int
    assert by_pos[0][4]["transport"] is True and by_pos[0][4]["presence_provenance"] is True
    assert by_pos[4][4]["task_id"] == separated
    wanted = {2, 3, 4, 5, 7}
    assert page.heads_at(wanted) == {pos: by_pos[pos] for pos in wanted}

    keys = {tuple(row["source_keys"][-1]): {401 + index} for index, row in enumerate((normal, quiz, private))}
    membership = inventory.MembershipFacts(frozenset({401, 402, 403}), {}, keys, lambda *_: 0)
    for small, whole in zip(actual, oracle):
        assert list(map(tuple, small[4].get("source_keys", []))) == list(map(tuple, whole[4].get("source_keys", [])))
        assert inventory.rooms_of_row(small[4], membership) == inventory.rooms_of_row(whole[4], membership)
    assert [inventory.rooms_of_row(by_pos[pos][4], membership) for pos in range(4)] == [
        {"1", "401"}, {"1", "402"}, {"1"}, {"1", "403"},
    ]
    assert inventory.rooms_of_row(by_pos[6][4], membership) == {"777"} and by_pos[6][4]["quiet_finish"] is True

    with monkeypatch.context() as no_origin:
        no_origin.setattr(heads._OwnerKeys, "__iter__", lambda *_: pytest.fail("unneeded owner keys expanded"))
        assert inventory.rooms_of_row(by_pos[0][4], membership._replace(projects_by_source_key={})) == {"1"}


def test_malformed_owner_key_retries_the_view_with_full_rows(filled, monkeypatch):
    chronicle, _ = filled
    root = chronicle.data_root
    spec = memory_view.ViewSpec("integrator", room_id="1", story=False, origin_words=False)
    task = {"id": "codec-fixture", "chat_id": 1, "_is_direct_chat": True}
    expected = memory_view.capture_memory_view(root, task, spec, heads=False)
    assert expected.active and "next please" in memory_view.render_room(expected)
    # Pos 11 is a typed owner row. An extra source-key token cannot describe its stored owner key.
    _sql(chronicle, "UPDATE tail_heads SET head=head || char(31) || 'sextra' WHERE pos=11")
    reads, facts = [], heads.HeadPage.facts

    def observe(page):
        reads.append(page)
        return facts(page)

    monkeypatch.setattr(heads.HeadPage, "facts", observe)
    with shared.capture_attempts(monkeypatch) as (attempts, unproven):
        actual = memory_view.capture_memory_view(root, task, spec)
    assert reads and actual.active and unproven == ["heads_unproven"]
    assert memory_view.snapshot_json(actual) == memory_view.snapshot_json(expected)
    assert memory_view.render_room(actual) == memory_view.render_room(expected)
    assert attempts == [True, False]  # the view was read twice: heads, then whole


def test_tail_writer_and_whole_decoder_keep_legacy_nonfinite_semantics(tmp_path):
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.publish([], scan_state={"probe": 1}).ok
    source = {"meta": META}
    normal = [0, 1, "a" * 64, None, {"task_id": "synthetic"}, None]
    reply = {"legacy": [float("nan"), float("inf"), float("-inf")]}
    legacy = [1, 2, "b" * 64, None, {"reply_to": reply, "task_id": float("inf"), "root_task_id": float("nan")}, None]
    state = {"source": source, "complete": True, "upper": 3, "anchor": legacy[1:3]}
    assert chronicle.extend_tail(None, [normal, legacy], state, replace=True)
    raw, = _sql(chronicle, "SELECT meta FROM tail_rows WHERE pos=1")
    assert all(token in raw[0] for token in ("NaN", "Infinity", "-Infinity"))
    assert heads.read_whole(chronicle, source, {0: tuple(normal[1:3])}) == {0: normal}
    page = _codec_page(chronicle, source, use_heads=True)
    if sqlite3.sqlite_version_info < (3, 42, 0):
        with pytest.raises(sqlite3.OperationalError, match="malformed JSON"):
            chronicle.tail_facts(source)
        with pytest.raises(heads.HeadsUnproven):
            heads.read_whole(chronicle, source, {1: tuple(legacy[1:3])})
        with pytest.raises(heads.HeadsUnproven):
            page.tasks()
    else:
        meta = {**legacy[4], "reply_to": {"legacy": [None, float("inf"), float("-inf")]}, "root_task_id": None}
        normalized = [*legacy[:4], meta, None]
        assert chronicle.tail_facts(source) == (state, [normal, normalized])
        assert heads.read_whole(chronicle, source, {1: tuple(legacy[1:3])}) == {1: normalized}
        assert page.tasks() == {"", "synthetic", "inf"}
        assert list(page.facts())[-1] == normalized


def test_a_seq_outside_sqlite_integer_range_gets_no_head():
    """``derive`` frames a head only for a ``seq`` SQLite's INTEGER holds exactly; any other row reads whole."""
    meta, sha, edge = {"chat_id": 1, "direction": "in"}, "a" * 64, 1 << 63
    seqs = {1: edge - 1, 2: edge, 3: -edge - 1, 4: -edge}
    rows = [[pos, seq, sha, None, meta, None] for pos, seq in seqs.items()]
    stored = [[pos, seq, sha, None, heads._dumps(meta), None] for pos, seq in seqs.items()]
    version, packed = heads.derive(rows, stored, {"source": {"meta": 7}})
    assert version == 7 and [(pos, seq) for pos, seq, _sha, _frame in json.loads(packed)] == [(1, edge - 1), (4, -edge)]

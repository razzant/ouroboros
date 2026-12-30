"""Real child-process SQL boundaries, with only disposable public-API stores."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
import sys
import threading
import time

import pytest

from ouroboros import query_data_sql as sql, store, store_import, usage_store
from ouroboros.tools.tool_context import ToolContext


@pytest.fixture
def ctx(tmp_path):
    store_import.ensure_current_store(tmp_path, with_children=False)
    store.update_task(tmp_path, "caller", lambda _: {"status": "completed", "result": "body only"})
    return ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller")


def run(ctx, query, **kwargs):
    # These cases test SQL/cleanup semantics, not completion within one second
    # on a saturated host. Explicit deadline cases override this allowance;
    # the registered-tool default is exercised by the mature-money test.
    args = dict(db="current", query=query, max_rows=100, max_bytes=65536,
                snapshot=False, timeout_sec=5.0)
    args.update(kwargs)
    return sql.run_sql(ctx, ctx.drive_root, **args)


def test_sql_child_keeps_windows_systemroot(ctx, monkeypatch):
    from ouroboros import process_custody

    # Windows enumerates os.environ keys in uppercase, including SystemRoot.
    system_root = os.environ.get("SystemRoot", str(ctx.drive_root / "Windows"))
    monkeypatch.setenv("SYSTEMROOT", system_root)
    monkeypatch.setenv("QUERY_TEST_SECRET", "fixture-only")
    original_spawn = process_custody.spawn_supervised

    def spawn(cmd, **kwargs):
        assert kwargs["env"].get("SYSTEMROOT") == system_root
        assert "QUERY_TEST_SECRET" not in kwargs["env"]
        return original_spawn(cmd, **kwargs)

    monkeypatch.setattr(process_custody, "spawn_supervised", spawn)
    reads = _refuse_deadline_reads(monkeypatch, denials=1)  # the #3865 case rides the same launch
    assert run(ctx, "SELECT 42")["data"]["rows"] == [[42]]
    assert len(reads) >= 2  # the refused first marker read and at least its retry


@pytest.mark.parametrize("query", [
    "ATTACH DATABASE ':memory:' AS other",
    "UPDATE tasks SET status='failed'",
    "SELECT body FROM task_bodies",
])
def test_sql_denials_and_working_select(ctx, query):
    blocked = run(ctx, query)
    assert blocked["status"] == "error", blocked
    assert run(ctx, "SELECT task_id, status FROM tasks")["data"]["rows"] == [["caller", "completed"]]
    with store.open_store(ctx.drive_root, write=False) as txn:
        assert txn.load("caller")["result"] == "body only"


def test_the_bindings_notice_source_reads_text_and_exact_bytes_in_one_result(ctx):
    """The history omission notice's source: the room's retained openings selected directly. A valid UTF-8 opening
    reads as its text and one whose bytes are not (a POSIX name byte) as its exact hex, in the same result."""
    from tests._bindings import save_bindings

    ref = {"chat_id": 1, "client_message_id": "c", "ts": "2026-12-01T00:00:00Z", "text_sha256": "0" * 64}
    save_bindings(ctx.drive_root, {"bindings": {
        task: {"task_id": task, "project_id": "alpha", "project_chat_id": 7, "source_ref": ref, "source_text": text}
        for task, text in (("words", "Do it now"), ("bytes", "name \udcff"))}})
    rows = run(ctx, "SELECT b.task_id, t.text FROM task_bindings b JOIN binding_texts t ON t.digest=b.text_digest "
                    "WHERE b.project_chat_id=7 ORDER BY b.task_id")["data"]["rows"]
    assert rows == [["bytes", {"hex": "6e616d6520edb3bf"}], ["words", "Do it now"]]


@pytest.mark.parametrize("snapshot", [False, True])
def test_a_statement_on_the_bindings_answers_unavailable_while_their_import_failed(ctx, snapshot):
    """Raw rows of an import that failed (or is owed) are never served as the bindings: a statement touching either
    table answers typed-unavailable; the other current facts still read; a ready import reads its rows."""
    from tests._bindings import break_bindings, heal_bindings, save_bindings

    save_bindings(ctx.drive_root, {"bindings": {"t1": {"task_id": "t1", "project_id": "alpha", "project_chat_id": 7}}})
    break_bindings(ctx.drive_root)
    for query in ("SELECT task_id FROM task_bindings", "SELECT digest FROM binding_texts"):
        refused = run(ctx, query, snapshot=snapshot)
        assert refused["status"] == "unavailable" and refused["code"] == "bindings_unavailable", refused
    assert run(ctx, "SELECT 42", snapshot=snapshot)["data"]["rows"] == [[42]]
    heal_bindings(ctx.drive_root)
    assert run(ctx, "SELECT task_id FROM task_bindings", snapshot=snapshot)["data"]["rows"] == [["t1"]]


@pytest.mark.parametrize("snapshot", [False, True])
def test_sql_reads_the_bindings_exactly_when_their_store_does(ctx, monkeypatch, snapshot):
    """A malformed import receipt withholds the two bindings tables as a failed import does, and no other table. A
    store without a receipt (older than the tables, or before its import) still reads."""
    import tempfile
    from contextlib import closing, nullcontext

    from ouroboros import store_bindings as sb
    from tests._bindings import save_bindings

    # The child's own answer in this process: a plain connection never sets SQLite's global heap limit in pytest.
    monkeypatch.setattr(sql, "_connection", lambda path, tier, budget: closing(
        sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)))

    def answer(query):
        with tempfile.TemporaryDirectory(dir=ctx.drive_root) as scratch:
            return sql._result(dict(root=str(ctx.drive_root), db="current", query=query, snapshot=snapshot,
                                    timeout_sec=5, scratch=scratch, max_rows=10, max_bytes=65536))

    row = {"task_id": "t1", "project_id": "alpha", "project_chat_id": 7, "source_text": "Do it"}
    save_bindings(ctx.drive_root, {"bindings": {"t1": row}})
    readable = (None, "{}")  # None: no receipt row. meta.value is NOT NULL, so a null is stored as JSON
    for raw in (*readable, "[]", '["bad"]', '{"unexpected": true}', '{"state": "strange"}', "null", "{"):
        with store.open_store(ctx.drive_root, write=True) as txn:
            txn.conn.execute("DELETE FROM meta WHERE key=?", (sb.IMPORT,))
            if raw is not None:
                txn.conn.execute("INSERT INTO meta (key, value) VALUES (?, ?)", (sb.IMPORT, raw))
        with nullcontext() if raw in readable else pytest.raises(store.StoreMigrating):
            assert sb.task_row(ctx.drive_root, "t1") == (True, row)
        for query, held in (("SELECT task_id FROM task_bindings", "t1"), ("SELECT text FROM binding_texts", "Do it")):
            got = answer(query)
            if raw in readable:
                assert got["status"] == "ok" and got["data"]["rows"] == [[held]], (raw, got)
            else:
                assert (got["status"], got["code"]) == ("unavailable", "bindings_unavailable"), (raw, got)
        others = answer("SELECT task_id FROM tasks")
        assert others["status"] == "ok" and others["data"]["rows"] == [["caller"]], (raw, others)


def test_a_current_query_reads_the_publication_and_the_import_receipt_once_each(ctx, monkeypatch):
    from tests._bindings import _traced

    statements = _traced(monkeypatch)
    with sql._source(ctx.drive_root, "current", sql._Budget(5)):
        assert len(statements) == 2, statements


@pytest.mark.parametrize(("query", "message", "snapshot", "db"), [
    ("DELETE FROM meta", "not authorized", False, "current"),
    ("SELECT )", 'near ")": syntax error', True, "money"),
    ("SELECT 1; SELECT 2", "You can only execute one statement at a time.", False, "current"),
])
def test_sql_errors_are_query_failures_not_store_damage(ctx, db, snapshot, query, message):
    if db == "money":
        usage_store.migrate_from_journal(ctx.drive_root)
    failed = run(ctx, query, db=db, snapshot=snapshot)
    assert failed == {"status": "error", "code": "query_failed", "phase": "sql",
                      "exception_class": "ValueError", "message": message}
    assert run(ctx, "SELECT 42", db=db, snapshot=snapshot)["data"]["rows"] == [[42]]


def test_attach_cannot_create_a_file(ctx):
    target = ctx.drive_root / "unexpected.sqlite"
    assert run(ctx, "ATTACH DATABASE '" + str(target) + "' AS other")["status"] == "error"
    assert not target.exists()
    assert run(ctx, "SELECT 42")["data"]["rows"] == [[42]]


@pytest.mark.parametrize("layer", ["mode_ro", "query_only"])
def test_sql_write_layers_independently(ctx, monkeypatch, layer):
    original_connect = sqlite3.connect

    class ProbeConnection(sqlite3.Connection):
        def set_authorizer(self, callback):
            return super().set_authorizer(lambda *args: sqlite3.SQLITE_OK)

        def execute(self, statement, *args, **kwargs):
            # Exercise the real connection setup without changing pytest's heap limit.
            if statement.startswith("PRAGMA hard_heap_limit="):
                statement = "SELECT 1"
            elif layer == "mode_ro" and statement == "PRAGMA query_only=ON":
                statement = "PRAGMA query_only=OFF"
            return super().execute(statement, *args, **kwargs)

    def connect(database, **kwargs):
        if layer == "query_only":
            database = database.replace("mode=ro", "mode=rw")
        return original_connect(database, factory=ProbeConnection, **kwargs)

    monkeypatch.setattr(sql.sqlite3, "connect", connect)
    request = dict(db="current", query="SELECT task_id FROM tasks", max_rows=10, max_bytes=4096)
    with sql._connection(store.store_path(ctx.drive_root), store.TIER_ENFORCED, sql._Budget(1)) as conn:
        assert sql._fetch(conn, request)["rows"] == [["caller"]]
        assert conn.execute("PRAGMA query_only").fetchone() == (int(layer == "query_only"),)
        with pytest.raises(sqlite3.OperationalError, match="readonly database"):
            sql._fetch(conn, {**request, "query": "CREATE TABLE query_probe(value)"})
        assert conn.execute("SELECT name FROM sqlite_master WHERE name='query_probe'").fetchall() == []


def test_authorizer_denies_extension_function_independently():
    conn = sqlite3.connect(":memory:")  # Writable, with query_only off.
    try:
        # A callable replacement removes SQLite's separate extension-loading refusal.
        conn.create_function("load_extension", 1, lambda name: "callable")
        assert conn.execute("SELECT load_extension('test-extension')").fetchone() == ("callable",)
        conn.set_authorizer(sql._authorizer("money"))
        assert conn.execute("SELECT length('readable')").fetchone() == (8,)
        with pytest.raises(sqlite3.DatabaseError, match="not authorized to use function: load_extension"):
            conn.execute("SELECT load_extension('test-extension')")
    finally:
        conn.close()


@pytest.mark.parametrize("pragma", ["table_info(tasks)", "table_list",
                                    "index_info(tasks_parent)"])
def test_metadata_pragmas_are_readable(ctx, pragma):
    result = run(ctx, "PRAGMA " + pragma)
    assert result["status"] == "ok", result
    assert result["data"]["rows"]


def test_the_table_valued_form_of_an_admitted_pragma_reads_the_same_schema(ctx):
    """Owner 09.11 (answer A): SELECT ... FROM pragma_table_info('tasks') reads what PRAGMA table_info(tasks)
    already reads; it opens no row of another table."""
    pragma = run(ctx, "PRAGMA table_info(tasks)")
    table = run(ctx, "SELECT * FROM pragma_table_info('tasks')")
    assert table["status"] == "ok" and table["data"]["rows"] == pragma["data"]["rows"], (table, pragma)
    assert run(ctx, "SELECT name FROM pragma_table_list")["status"] == "ok"
    assert run(ctx, "SELECT body FROM task_bodies")["status"] == "error"


def test_declaring_the_pragma_tables_passes_over_only_a_missing_one(monkeypatch):
    """SQLite 3.40 and older refuse that form unless the pragma tables are declared before the authorizer.
    A table this SQLite lacks is passed over; the deadline's interrupt landing there still stops the read."""
    monkeypatch.setattr(sql, "_PRAGMA_TABLES", sql._PRAGMA_TABLES | {"pragma_no_such_pragma"})
    request = {"db": "current", "query": "SELECT * FROM pragma_table_info('tasks')", "max_rows": 10,
               "max_bytes": 1 << 20}
    for interrupt in (False, True):
        conn = sqlite3.connect(":memory:")
        try:
            conn.execute("CREATE TABLE tasks (id TEXT)")
            pending = {"interrupt": interrupt, "declaring": False}

            def trace(statement):
                pending["declaring"] = statement.endswith(" LIMIT 0")

            def progress():  # the deadline's conn.interrupt(), landing in the first declaration
                fire = pending["interrupt"] and pending["declaring"]
                pending["interrupt"] = pending["interrupt"] and not fire
                return fire

            conn.set_trace_callback(trace)
            conn.set_progress_handler(progress, 1)
            if interrupt:
                with pytest.raises(sqlite3.OperationalError, match="interrupted"):
                    sql._fetch(conn, request)
                assert not pending["interrupt"]
            else:
                assert sql._fetch(conn, request)["rows"] == [[0, "id", "TEXT", 0, None, 0]]
        finally:
            conn.close()


def test_heap_is_limited_only_in_child(ctx):
    with sqlite3.connect(":memory:") as parent:
        before = parent.execute("PRAGMA hard_heap_limit").fetchone()
        failed = run(ctx, "SELECT zeroblob(419430400)")
        assert failed == {"status": "error", "code": "memory_limit", "phase": "sql", "exception_class": "MemoryError"}
        assert parent.execute("PRAGMA hard_heap_limit").fetchone() == before
        assert parent.execute("SELECT length(zeroblob(1000000))").fetchone() == (1000000,)
    assert run(ctx, "SELECT 3")["status"] == "ok"


@pytest.mark.parametrize("snapshot", [False, True])
def test_interrupt_byte_cap_and_row_cap(ctx, snapshot):
    started = time.monotonic()
    failed = run(ctx, "WITH RECURSIVE n(x) AS (VALUES(0) UNION ALL SELECT x+1 FROM n) SELECT sum(x) FROM n",
                 timeout_sec=0.05, snapshot=snapshot)
    assert failed["status"] == "error" and failed["code"] == "deadline", failed
    assert failed["phase"] in {"acquire", "snapshot_copy", "snapshot_check", "sql"}, failed
    assert time.monotonic() - started < 6
    limited = run(ctx, "SELECT printf('%010000d',1)", max_bytes=256)
    assert limited["data"] == {"columns": ["printf('%010000d',1)"], "rows": [], "truncated": True}
    rows = run(ctx, "SELECT 1 UNION ALL SELECT 2", max_rows=1)
    assert rows["data"]["rows"] == [[1]] and rows["data"]["truncated"]
    assert run(ctx, "SELECT 1")["data"]["truncated"] is False


def test_money_snapshot_and_direct_reads(ctx):
    usage_store.migrate_from_journal(ctx.drive_root)
    for snapshot in (True, False):
        result = run(ctx, "SELECT count(*) FROM sqlite_master", db="money", snapshot=snapshot)
        assert result["status"] == "ok" and result["data"]["rows"][0][0] > 0, result


def test_money_sql_reads_the_imported_history_from_the_summaries_not_the_typed_columns(ctx):
    """A string amount in an imported aggregate survives in the advertised summary."""
    from tests._usage_store_testing import write_compacted_journal

    write_compacted_journal(ctx.drive_root, [{
        "attempt_id": "fold-imported", "task_id": "t", "root_task_id": "r", "model": "m",
        "provider": "openai", "category": "task", "source": "old", "folded_attempt_count": 7,
        "cost_usd": "1.75", "cost_final": True}])
    usage_store.migrate_from_journal(ctx.drive_root)

    imported = run(ctx, "SELECT kind, cost_usd, extra FROM attempts WHERE kind='usage_baseline_group'",
                   db="money")
    assert imported["status"] == "ok", imported
    kind, cost, extra = imported["data"]["rows"][0]
    assert kind == "usage_baseline_group"
    assert cost is None  # the typed money column is NULL ...
    assert '"cost_usd":"1.75"' in extra  # ... and the amount is the string in extra
    # The negative: the typed columns alone miss the imported history.
    typed = run(ctx, "SELECT SUM(CAST(cost_usd AS REAL)) FROM attempts", db="money")
    assert typed["data"]["rows"] == [[None]], typed
    # The positive: the store's own summary carries it.
    totals = run(ctx, "SELECT settled, confirmed, estimated FROM summaries WHERE scope='global' AND key=''",
                 db="money")
    assert totals["data"]["rows"] == [["1.75", "1.75", "0"]], totals


@pytest.mark.parametrize("query,status", [("SELECT 1", "ok"), ("SELECT )", "error")])
def test_snapshot_removes_real_temporary_directory(ctx, monkeypatch, query, status):
    usage_store.migrate_from_journal(ctx.drive_root)
    original_temp, directories = sql.tempfile.TemporaryDirectory, []

    def temporary(**kwargs):
        directory = original_temp(**kwargs)
        path = Path(directory.name)
        assert path.is_dir()
        directories.append(path)
        return directory

    monkeypatch.setattr(sql.tempfile, "TemporaryDirectory", temporary)
    result = run(ctx, query, db="money", snapshot=True)
    assert result["status"] == status, result
    assert directories and all(not directory.exists() for directory in directories)


def test_snapshot_is_a_distinct_checked_database(ctx, tmp_path, monkeypatch):
    # Isolate the in-process probe too: never set SQLite's global heap in pytest.
    seen = []
    from contextlib import contextmanager

    @contextmanager
    def connection(path, tier, budget):
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        try:
            conn.set_trace_callback(lambda statement: seen.append((path, statement)))
            yield conn
        finally:
            conn.close()

    monkeypatch.setattr(sql, "_connection", connection)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    result = sql._execute(dict(root=str(ctx.drive_root), db="current", timeout_sec=1,
                               query="SELECT task_id FROM tasks", snapshot=True,
                               scratch=str(scratch), max_rows=10, max_bytes=65536))
    assert result["rows"] == [["caller"]]
    assert any("VACUUM INTO" in statement for _, statement in seen)
    assert any(statement == "PRAGMA quick_check" for _, statement in seen)
    assert next(path for path, statement in seen if statement == "SELECT task_id FROM tasks") == scratch / "snapshot.sqlite"


def test_current_store_hold_stays_within_half_the_writers_wait(ctx, tmp_path, monkeypatch):
    # Task writes wait store.STORE_WAIT_SEC on the lock a current-store read holds; a snapshot's own query holds nothing.
    from contextlib import contextmanager
    from itertools import count
    from types import SimpleNamespace

    # A clock that ticks on every read, as a fine one does: a coarse one (Windows) may not tick between two reads.
    clock = count(1000.0, 0.001)
    monkeypatch.setattr(sql, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    seen, real_source = [], sql._source

    @contextmanager
    def connection(path, tier, budget):
        seen.append((path.name, budget.remaining()))
        conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, isolation_level=None)
        try:
            yield conn
        finally:
            conn.close()

    @contextmanager
    def source(root, db, budget):
        seen.append(("source", budget.remaining()))
        with real_source(root, db, budget) as tier:
            assert tier == store.TIER_ENFORCED
            yield tier

    monkeypatch.setattr(sql, "_connection", connection)
    monkeypatch.setattr(sql, "_source", source)
    assert sql.CURRENT_HOLD_SEC == store.STORE_WAIT_SEC / 2
    for timeout, held in ((9, sql.CURRENT_HOLD_SEC), (1, 1)):
        seen.clear()
        scratch = tmp_path / f"scratch-{timeout}"
        scratch.mkdir()
        result = sql._execute(dict(root=str(ctx.drive_root), db="current", timeout_sec=timeout, snapshot=True,
                                   query="SELECT task_id FROM tasks", scratch=str(scratch), max_rows=10, max_bytes=65536))
        assert result["rows"] == [["caller"]]
        assert [name for name, _ in seen] == ["source", store.store_path(ctx.drive_root).name, "snapshot.sqlite"]
        assert 0 < seen[1][1] < seen[0][1] <= held
        assert 0 < seen[2][1] < timeout


def test_name_tier_uses_the_store_lock(tmp_path, monkeypatch):
    from ouroboros import platform_layer
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _, **_kw: False)
    store_import.ensure_current_store(tmp_path, with_children=False)
    store.update_task(tmp_path, "caller", lambda _: {"status": "completed"})
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller")
    with sql._source(tmp_path, "current", sql._Budget(1)) as tier:
        assert tier == store.TIER_NAME
    assert run(ctx, "SELECT task_id FROM tasks")["data"]["rows"] == [["caller"]]
    with store.name_lock(tmp_path, store.LOCK_NAME, timeout_sec=1):
        result = run(ctx, "SELECT 1", timeout_sec=0.05)
        assert result["status"] == "error" and result["code"] == "deadline" and result["phase"] == "acquire", result
    from ouroboros.process_custody import ledger_path
    ledger = ledger_path(tmp_path)
    records = [json.loads(line) for line in ledger.read_text(encoding="utf-8").splitlines()]
    assert any(record.get("purpose") == "query_data" for record in records)


def test_parent_deadline_reaps_child_and_removes_scratch(ctx, monkeypatch):
    from ouroboros import process_custody
    original_spawn, original_temp = process_custody.spawn_supervised, sql.tempfile.TemporaryDirectory
    children, directories = [], []

    def stalled(cmd, **kwargs):
        proc = original_spawn([sys.executable, "-c", "import time; time.sleep(30)"], **kwargs)
        children.append(proc)
        return proc

    def temporary(**kwargs):
        directory = original_temp(**kwargs)
        directories.append(Path(directory.name))
        return directory

    monkeypatch.setattr(process_custody, "spawn_supervised", stalled)
    monkeypatch.setattr(sql.tempfile, "TemporaryDirectory", temporary)
    monkeypatch.setattr(sql, "STARTUP_SEC", 0.1)
    assert run(ctx, "SELECT 1", timeout_sec=0.001) == {"status": "error", "code": "deadline", "phase": "executor"}
    assert children[0].poll() is not None
    assert children[0].stdin is None and children[0].stdout.closed
    assert directories and all(not directory.exists() for directory in directories)


def test_request_larger_than_a_pipe_reaches_a_late_child_whole(ctx, monkeypatch):
    # CPython <= 3.12 never finishes stdin input that a timed-out communicate() left
    # unsent: a request beyond any pipe buffer must still reach a late child whole.
    from ouroboros import process_custody
    original_spawn = process_custody.spawn_supervised

    def late(cmd, **kwargs):
        script = "import time; time.sleep(0.3); from ouroboros.query_data_sql import main; main()"
        return original_spawn([sys.executable, "-c", script, *cmd[3:]], **kwargs)

    monkeypatch.setattr(process_custody, "spawn_supervised", late)
    text = "я" * 12000  # 72 KB once JSON-escaped, yet within the tool's 16384-character query limit
    result = run(ctx, f"SELECT length(value) AS n, substr(value, -2) AS tail FROM (SELECT '{text}' AS value)", timeout_sec=5)
    assert result == {"status": "ok", "data": {"columns": ["n", "tail"], "rows": [[12000, "яя"]], "truncated": False}}


def test_child_answer_is_utf8_whatever_its_stdout_code_page(tmp_path, monkeypatch):
    """A Windows pipe hands the child cp1252 stdout: its answer is UTF-8 bytes there too, and the
    parent's ``json.loads`` reads them back whole."""
    import io
    from ouroboros import process_custody

    request = tmp_path / "request.json"
    request.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["query_data_sql", "session", str(request)])
    monkeypatch.setattr(process_custody, "adopt_session_id", lambda _session: None)
    monkeypatch.setattr(process_custody, "start_parent_lifeline", lambda **_kwargs: None)
    monkeypatch.setattr(sql, "_result", lambda _request: {"status": "ok", "data": {"rows": [["яё𐍈"]]}})
    wire = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(wire, encoding="cp1252"))
    sql.main()
    assert json.loads(wire.getvalue()) == {"status": "ok", "data": {"rows": [["яё𐍈"]]}}


def test_sqlite_failure_owns_only_its_interrupt_and_an_expired_busy_wait(tmp_path):
    # Real SQLite errors: Python 3.10 has no sqlite_errorcode and no sqlite3.SQLITE_* names.
    def failure(conn, statement):
        with pytest.raises((sqlite3.Error, sqlite3.Warning)) as caught:
            conn.execute(statement)
        conn.close()
        return caught.value

    interrupting = sqlite3.connect(":memory:")
    interrupting.set_progress_handler(lambda: 1, 1)  # SQLite's own interrupt path
    holder = sqlite3.connect(tmp_path / "held.sqlite", isolation_level=None)
    holder.execute("CREATE TABLE t(x)")
    holder.execute("BEGIN EXCLUSIVE")
    (tmp_path / "damaged.sqlite").write_bytes(b"not a database" * 512)
    errors = dict(interrupt=failure(interrupting, "SELECT 1"),
                  busy=failure(sqlite3.connect(tmp_path / "held.sqlite", timeout=0), "SELECT x FROM t"),
                  syntax=failure(sqlite3.connect(":memory:"), "SELECT )"),
                  damaged=failure(sqlite3.connect(tmp_path / "damaged.sqlite"), "SELECT * FROM sqlite_master"))
    holder.close()
    live, spent, fired, quiet = sql._Budget(60), sql._Budget(0), threading.Event(), threading.Event()
    fired.set()

    def owned(budget, error, timer):
        try:
            budget.sqlite_failure(error, timer)
        except sql.QueryDeadline as deadline:
            assert deadline.__cause__ is error
            return True
        return False

    assert owned(live, errors["interrupt"], fired)  # Our timer fired: the expiry is the query's.
    assert not owned(spent, errors["interrupt"], quiet)  # Anyone else's interrupt stays a failure.
    assert owned(spent, errors["busy"], quiet) and not owned(live, errors["busy"], quiet)
    for name in ("syntax", "damaged"):  # Genuine failures survive our fired timer and expiry.
        assert not owned(spent, errors[name], fired), name


@pytest.mark.parametrize(("returncode", "started"), [(None, True), (0, False), (1, True)])
def test_late_parent_observation_keeps_exited_child_answer(tmp_path, monkeypatch, started, returncode):
    from types import SimpleNamespace

    if started:
        (tmp_path / "deadline").write_text("1", encoding="ascii")
    clock = iter([0, 10])  # The parent resumes after either supervision bound.
    monkeypatch.setattr(sql, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    reads = []
    answer = b'{"status":"error","code":"query_failed","exception_class":"UsageLedgerCorrupt"}'

    def communicate():
        reads.append(True)
        return answer, None

    proc = SimpleNamespace(args=["fixture-child"], poll=lambda: returncode, communicate=communicate)
    if returncode is None:
        with pytest.raises(sql.subprocess.TimeoutExpired):
            sql._communicate(proc, tmp_path, 1)
        assert not reads
    else:
        assert sql._communicate(proc, tmp_path, 1) == answer
        assert reads == [True]


def _refuse_deadline_reads(monkeypatch, denials=0, error=None):
    """Refuse the parent's marker reads at the seam the shared retry owner reads
    (``pathlib.Path.read_text``): ``PermissionError`` (errno 13) on the first
    ``denials`` reads of the ``deadline`` marker, ``error`` instead when given, and
    the real method for every later or unrelated read. Patching the seam the owner
    calls keeps the owner's own bounded retry in the exercised path; replacing the
    owner itself would delete the retry under test. Returns every marker read
    taken, so a test can observe the owner's bounded retry versus unrelated I/O."""
    real, reads = Path.read_text, []

    def read_text(self, *args, **kwargs):
        if self.name == "deadline":
            reads.append(self)
            if error is not None:
                raise error
            if len(reads) <= denials:
                raise PermissionError(13, "Permission denied")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    return reads


@pytest.mark.parametrize(("denials", "error", "released", "poll", "clock", "expected", "marker_reads"), [
    (1, None, False, 0, (100.0, 100.0, 100.0), "answer", 2),
    (sql.utils._REPLACE_RETRY_ATTEMPTS, None, False, 0, (100.0,) * sql.utils._REPLACE_RETRY_ATTEMPTS,
     PermissionError, sql.utils._REPLACE_RETRY_ATTEMPTS),
    (0, NotADirectoryError, False, 0, (100.0,), NotADirectoryError, 1),
    (1, None, False, None, (100.0, 101.0, 101.0), sql.subprocess.TimeoutExpired, 2),
    (1, None, True, None, (100.0, 101.0, 101.0), "answer", 2),
    (sql.utils._REPLACE_RETRY_ATTEMPTS, None, False, 0, (100.0, 104.999, 105.001),
     PermissionError, 2),
], ids=["transient-denial-then-published-bound", "persistent-denial-propagates",
        "unrelated-oserror-not-retried", "spent-budget-live-child-not-released",
        "same-budget-released-still-answers", "persistent-denial-capped-at-startup-cutoff"])
def test_marker_denials_before_any_child_response(tmp_path, monkeypatch, denials, error,
                                                  released, poll, clock, expected, marker_reads):
    """The parent's marker read is the shared owner's bounded retry before any child
    response: a transient denial still yields the published bound, a denial that
    outlasts the owner's bound surfaces unchanged, an unrelated OSError is not
    retried, one deliberately chosen clock keeps a spent budget spent, and the
    parent's startup cutoff caps the owner's denial path — a persistent denial
    surfaces at the cutoff (two marker reads) instead of sleeping past it. The 101
    tick is before startup expiry (105), after the child's published source limit
    (100.5) and before the release margin (102), so ignoring the published bound for
    the startup fallback, or assuming release, would reach the child's ready stdout
    and fail this test."""
    from types import SimpleNamespace
    answer = b'{"status":"ok","data":{"rows":[[42]]}}'
    communicated = []

    def communicate(timeout=None):
        communicated.append(timeout)
        return answer, None

    ticks, sleeps = iter(clock), []
    fake = SimpleNamespace(monotonic=lambda: next(ticks), sleep=sleeps.append)
    monkeypatch.setattr(sql, "time", fake)
    monkeypatch.setattr(sql.utils, "time", fake)  # the parent and the owner share one clock
    (tmp_path / "deadline").write_text("100.0", encoding="ascii")
    if released:
        (tmp_path / "released").touch()
    reads = _refuse_deadline_reads(monkeypatch, denials=denials, error=error)
    proc = SimpleNamespace(args=["fixture-child"], poll=lambda: poll, communicate=communicate)
    if expected == "answer":
        assert sql._communicate(proc, tmp_path, 1) == answer
        assert len(communicated) == 1 and 0 < communicated[0]  # one child response poll
    else:
        with pytest.raises(expected) as caught:
            sql._communicate(proc, tmp_path, 1)
        if expected is PermissionError:
            assert caught.value.errno == 13  # EACCES, as a real access denial
        assert communicated == []  # a surfaced denial or a spent bound never polls the child
    assert len(reads) == marker_reads  # the refusal, exactly the owner's retries, or the cap's cutoff
    if denials == sql.utils._REPLACE_RETRY_ATTEMPTS and marker_reads == 2:
        # The capped row pins the clamp itself: the sleep equals the remaining startup
        # budget (1 ms here), not the full 2 ms step a no-min() mutant would take.
        assert sleeps == [pytest.approx(clock[0] + sql.STARTUP_SEC - clock[1])]
    else:
        assert all(0 < s <= sql.utils._REPLACE_RETRY_MAX_DELAY_SEC for s in sleeps)


@pytest.mark.parametrize("db,lock_name", [("money", "usage_attempts.lock"), ("packs", "packs_index.lock")])
def test_name_tier_money_and_index_reads_share_writer_locks(tmp_path, monkeypatch, db, lock_name):
    from ouroboros import evidence_packs, platform_layer
    if db == "packs":  # the cache in the tier the query's own process sees: no reader rebuilds one of another tier
        evidence_packs.ensure_index(tmp_path)
    monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced", lambda _, **_kw: False)
    store_import.ensure_current_store(tmp_path, with_children=False)
    if db == "money":
        usage_store.migrate_from_journal(tmp_path)
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="caller")
    assert run(ctx, "SELECT 1", db=db)["data"]["rows"] == [[1]]
    with store.name_lock(tmp_path, lock_name, timeout_sec=1):
        result = run(ctx, "SELECT 1", db=db, timeout_sec=0.05)
        assert result["status"] == "error" and result["code"] == "deadline" and result["phase"] == "acquire", result
    assert run(ctx, "SELECT 2", db=db, snapshot=True)["data"]["rows"] == [[2]]


@pytest.mark.parametrize("tier", [store.TIER_ENFORCED, store.TIER_NAME])
def test_pack_sql_holds_the_index_owner_lock(ctx, monkeypatch, tier):
    from ouroboros import evidence_packs as packs
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _task

    own = packs.index_tier(ctx.drive_root)  # the tier the query's own process sees
    monkeypatch.setattr(packs, "index_tier", lambda _root: tier)
    _task(ctx.drive_root, "packed", blobs=1)
    legacy.write_pack(ctx.drive_root, "packed", 1, legacy.task_members(ctx.drive_root, "packed"))
    packs.ensure_index(ctx.drive_root)
    with packs.open_index(ctx.drive_root, write=True):
        result = run(ctx, "SELECT count(*) FROM members", db="packs", timeout_sec=0.05)
        assert result["status"] == "error" and result["code"] == "deadline" and result["phase"] == "acquire", result
    answer = run(ctx, "SELECT count(*) FROM members", db="packs")
    if tier == own:
        assert answer["data"]["rows"] == [[2]], answer
    else:  # a cache of another tier is one the query may not use, and it rebuilds none
        assert (answer["status"], answer["code"], answer["reason"]) == (
            "unavailable", "evidence_unavailable", "tier_mismatch"), answer
    assert not packs.index_owed(ctx.drive_root)  # the subprocess cannot poison a healthy index of another tier
    # Admission retains the owner's one lock through the read-only query scope.
    with sql._source(ctx.drive_root, "packs", sql._Budget(1)) as observed:
        assert observed == tier
        with pytest.raises(store.StoreBusy):
            with store.name_lock(ctx.drive_root, packs.INDEX_LOCK_NAME, timeout_sec=0.01):
                pytest.fail("index owner lock was released before SQL")


def test_the_minds_sql_meeting_index_damage_marks_it_and_a_failed_statement_does_not(ctx, monkeypatch):
    """The mind's SQL on the evidence index (``db=packs`` through the real child process) answers a failed
    statement as ``query_failed`` either way; only SQLite's verdict that the file is damaged leaves the damage
    mark, so the index job owes the rebuild that heals it and the same SELECT answers again, while a mistyped
    column on a sound index marks nothing."""
    import contextlib

    from ouroboros import evidence_packs as packs, maintenance
    from tests import _legacy_packs as legacy
    from tests._store_journal_shared import use_journal
    from tests.test_evidence_packs import _task

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(ctx.drive_root))
    use_journal(monkeypatch, "PERSIST")  # the damaged page lies in the file itself, not in a WAL
    for task in ("a", "b", "c"):
        _task(ctx.drive_root, task, blobs=1)
    assert legacy.pack_settled(ctx.drive_root)["packed"] == 3
    index, mark = packs.packs_dir(ctx.drive_root) / packs.INDEX_NAME, packs.packs_dir(ctx.drive_root) / packs.DAMAGED_MARK
    query = "SELECT count(*) FROM members WHERE sha256 >= ''"  # through the members' key
    mistyped = run(ctx, "SELECT nope FROM members", db="packs", timeout_sec=60.0)
    assert (mistyped["status"], mistyped["code"], mark.exists()) == ("error", "query_failed", False), mistyped
    with contextlib.closing(sqlite3.connect(index)) as conn:  # that key's root page, behind a sound header and meta row
        page = conn.execute("SELECT rootpage FROM sqlite_master WHERE name='sqlite_autoindex_members_1'").fetchone()[0]
        size = conn.execute("PRAGMA page_size").fetchone()[0]
    with open(index, "r+b") as handle:
        handle.seek((page - 1) * size)
        handle.write(b"\0" * size)
    broken = run(ctx, query, db="packs", timeout_sec=60.0)
    assert (broken["status"], broken["code"]) == ("error", "query_failed") and "malformed" in broken["message"], broken
    assert mark.exists() and "evidence_index" in maintenance.due(ctx.drive_root)
    assert maintenance.run_job(ctx.drive_root, "evidence_index")["state"] == "done" and not mark.exists()
    assert run(ctx, query, db="packs", timeout_sec=60.0)["data"]["rows"] == [[6]]


def test_damage_met_inside_the_sql_of_a_retained_child_enrolls_its_rebuild(tmp_path, monkeypatch):
    """SQLite's verdict met by the statement itself (behind ``open_index``'s own checks) marks a retained child's
    index and records the parent's debt for it once the index lock is released, as a damaged open does; a caller's
    failed statement records nothing."""
    from ouroboros import evidence_index_retry, evidence_packs as packs, obligations, store_import
    from ouroboros.install_identity import acting_as
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _task

    child, real_enroll, free = tmp_path / "state/headless_tasks/child/data", evidence_index_retry.enroll_observed, []

    def enroll(drive, **kwargs):
        with store.name_lock(drive, packs.INDEX_LOCK_NAME, timeout_sec=0):  # the SQL read let the index lock go
            free.append(drive)
        return real_enroll(drive, **kwargs)

    monkeypatch.setattr(evidence_index_retry, "enroll_observed", enroll)
    with acting_as(tmp_path):
        for drive in (tmp_path, child):
            store_import.ensure_current_store(drive, with_children=False)
        _task(child, "packed", blobs=1)
        legacy.write_pack(child, "packed", 1, legacy.task_members(child, "packed"))
        packs.ensure_index(child)
        for cause, owed in ((sqlite3.OperationalError("no such column: nope"), False),
                            (sqlite3.DatabaseError("database disk image is malformed"), True)):
            with pytest.raises(ValueError):
                with sql._source(child, "packs", sql._Budget(5)):
                    raise ValueError("query failed") from cause
            assert packs.index_owed(child) is owed and free == ([child] if owed else [])
            assert bool(obligations.members(tmp_path, evidence_index_retry.CHILD_INDEX)) is owed

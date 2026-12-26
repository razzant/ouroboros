"""Access paths keep the same custody and projection answers as attempts grow."""
import json
import sqlite3
from contextlib import closing, nullcontext

import pytest

from ouroboros import _usage_open_sets as open_sets, local_custody_repair, usage_ledger, usage_store
from ouroboros.owner_pause import tree_model_custody


def _seed(conn, n):
    """A fixed set of active keys and increasing terminal/price-only history in the same root."""
    sql = ("INSERT INTO attempts (attempt_id, seq, seq_first, revision, state, settle_reason, root_task_id, task_id, "
           "provider, local_answer_owner_pid, local_answer_consumer_id, task_attempt, extra) "
           "VALUES (?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
    ended = '{"recovery":{"outcome":"terminal"}}'
    rows = [("live", "dispatched", None, "tree", "sending", "claudexor", 73, "live-consumer", 2, "{}"),
            ("abandoned-bound", "settled", "abandoned", "tree", "bound", "openrouter", 73, "owed", 1, "{}"),
            ("unknown-remote", "settled", "abandoned", "tree", "remote", "claudexor", None, None, None, "{}"),
            ("ended-remote", "settled", "abandoned", "tree", "ended", "claudexor", None, None, None, ended),
            ("no-proof", "settled", "abandoned", "tree", "damaged", "openrouter", 73, None, None, "{}"),
            ("other-tree", "unresolved", None, "other", "foreign", "openrouter", 74, "other", 1, "{}"),
            ("legacy-pid", "settled", "abandoned", "tree", None, "openrouter", None, "legacy", 1,
             '{"local_answer_owner_pid":"73","task_id":17}'),
            ("torn-extra", "settled", "abandoned", "other", "torn", "claudexor", None, None, None, '{')]
    rows += [(f"history-{i}", "settled", "abandoned" if i % 2 else "late_receipt", "tree", "damaged",
              "openrouter" if i % 2 else "claudexor", 73, None, None, "{}") for i in range(n)]
    rows += [(f"foreign-{i}", "settled", "abandoned", "foreign-tree", "other-worker", "openrouter",
              1000 + i, "bound", 2, "{}") for i in range(n)]
    conn.executemany(sql, ((row[0], i, i, *row[1:]) for i, row in enumerate(rows, 1)))


def _measured(conn, sql, params):
    steps = []
    conn.set_progress_handler(lambda: steps.append(True) or 0, 100)
    try:
        keys = {row[0] for row in conn.execute(sql, params)}
    finally:
        conn.set_progress_handler(None, 0)
    return keys, len(steps)


def test_open_read_plans_bound_work_by_the_relevant_set(monkeypatch):
    queries = [
        (open_sets.RECEIVER_PID_INDEX, f"{open_sets.RECEIVERS} AND {open_sets.BOUND_RECEIVER} "
         f"AND {open_sets.RECEIVER_PID_KEY} IN (?,0)", (73,),
         {"live", "abandoned-bound", "legacy-pid"}),
        (open_sets.RECEIVER_ROOT_INDEX, f"{open_sets.RECEIVERS} AND root_task_id=?", ("tree",),
         {"live", "abandoned-bound", "legacy-pid"}),
    ]
    linked_sql = []
    capture = open_sets.capture
    monkeypatch.setattr(open_sets, "capture", lambda conn, sql, params, columns:
                        linked_sql.append((sql, params)) or capture(conn, sql, params, columns))
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")  # also exercise SQL on SQLite where JSON is not innocuous in DDL
        conn.executescript(usage_store._SCHEMA)
        _seed(conn, 800)
        old = [_measured(conn, f"SELECT attempt_id FROM attempts WHERE {where}", params)
               for _, where, params, _ in queries]
        before = open_sets.linked_tasks(conn, "tree").tuples()
        _, old_work = _measured(conn, *linked_sql[-1])
        for ddl in open_sets.INDEXES.values():
            conn.execute(ddl)
        after = open_sets.linked_tasks(conn, "tree").tuples()
        assert set(after) == set(before)
        assert {open_sets.task_key(*row) for row in after} == {"sending", "bound", "remote", "ended", "damaged", "17"}
        assert _measured(conn, *linked_sql[-1])[1] < old_work
        for (name, where, params, keys), (old_keys, old_work) in zip(queries, old):
            sql = f"SELECT attempt_id FROM attempts{open_sets.index_clause(conn, name)} WHERE {where}"
            plan = [row[-1] for row in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
            found, work = _measured(conn, sql, params)
            assert found == old_keys == keys
            assert any(name in step for step in plan), plan
            if name == open_sets.RECEIVER_PID_INDEX:
                assert any(step.startswith("SEARCH") and name in step for step in plan), plan
            assert work < old_work
        # A rollback writer knows no new index; its ordinary row update must still work under this trust setting.
        assert conn.execute("UPDATE attempts SET seq=9999 WHERE attempt_id='unknown-remote'").rowcount == 1


def test_recovery_sql_steps_stay_flat_with_old_abandoned_engine_and_api_rows():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.executescript(usage_store._SCHEMA)
        _seed(conn, 0)
        open_sets.upgrade_working_index(conn)
        sql = open_sets.working_select(conn, "attempt_id")
        keys, work = _measured(conn, sql, ())
        assert keys == {"live", "other-tree", "unknown-remote", "torn-extra"}
        # Old history arriving from a pre-projection writer, then lifecycle boot.
        for provider, fact in (("openrouter", "terminal"), ("claudexor", "terminal"), ("claudexor", "operation_gone")):
            conn.executemany("INSERT INTO attempts (attempt_id, revision, seq, seq_first, state, settle_reason, provider, extra) "
                             "VALUES (?, 1, ?, ?, 'settled', 'abandoned', ?, ?)",
                             ((f"{provider}-{fact}-{i}", i, i, provider, json.dumps({"recovery": {"outcome": fact}}))
                              for i in range(600)))
        assert open_sets.upgrade_working_index(conn) == "present"
        grown_keys, grown_work = _measured(conn, sql, ())
        assert grown_keys == keys and grown_work <= work + 1  # allow one 100-step progress bucket of jitter
        # Emergency Stop's scope did not inherit recovery's narrower partition.
        remote = open_sets.working_select(conn, "attempt_id", remote=True)
        stop_keys = _measured(conn, remote, ())[0]
        assert len(stop_keys) == 1204 and {"unknown-remote", "ended-remote"} <= stop_keys
        plan = [row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + remote)]
        assert any(step.startswith("SEARCH") and open_sets.WORKING_INDEX in step for step in plan), plan


def test_recovery_sql_steps_stay_flat_with_unresolved_review_history():
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.executescript(usage_store._SCHEMA)
        _seed(conn, 0)
        insert = ("INSERT INTO attempts (attempt_id, revision, seq, seq_first, state, provider, "
                  "review_slot_id, review_skill) VALUES (?, 1, ?, ?, ?, ?, ?, ?)")
        conn.execute(insert, ("live-review", 9, 9, "dispatched", "claudexor", "slot", None))
        unindexed_cost = open_sets.working_select(conn, "attempt_id")
        unindexed_stop = open_sets.working_select(conn, "attempt_id", remote=True)
        assert open_sets.upgrade_working_index(conn) == "created"
        cost = open_sets.working_select(conn, "attempt_id")
        stop = open_sets.working_select(conn, "attempt_id", remote=True)
        keys, work = _measured(conn, cost, ())
        assert keys == {"live", "other-tree", "unknown-remote", "torn-extra"}
        assert "live-review" in _measured(conn, stop, ())[0]

        # The old writer supplies the same typed review fields, without a closed-revision hint.
        conn.executemany(insert, ((f"review-{i}", i, i, "unresolved", provider, slot, skill)
                                 for i, (provider, slot, skill) in enumerate(
                                     [("claudexor", "slot", None), ("openrouter", None, "skill")] * 600, 10)))
        assert conn.execute("UPDATE attempts SET revision=revision+1, state='unresolved' "
                            "WHERE attempt_id='live-review'").rowcount == 1
        grown_keys, grown_work = _measured(conn, cost, ())
        assert grown_keys == keys and grown_work <= work + 1
        assert _measured(conn, unindexed_cost, ())[0] == keys
        assert _measured(conn, stop, ())[0] == _measured(conn, unindexed_stop, ())[0] == {
            "live", "live-review", "unknown-remote", "ended-remote", "torn-extra",
            *(f"review-{i}" for i in range(10, 1210, 2)),
        }


def test_recovery_sql_steps_stay_flat_with_system_history(tmp_path, monkeypatch):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        conn.executescript(usage_store._SCHEMA)
        _seed(conn, 0)
        insert = ("INSERT INTO attempts (attempt_id, revision, seq, seq_first, state, provider, "
                  "task_id, root_task_id, category, local_answer_owner_pid, extra) "
                  "VALUES (?, 1, ?, ?, 'unresolved', ?, ?, ?, ?, ?, ?)")
        conn.execute("UPDATE attempts SET extra='{}' WHERE attempt_id='torn-extra'")  # This test decodes rows.
        conn.executemany(insert, [
            ("system-control", 9, 9, "claudexor", "system:provider_test", "system:provider_test", "provider_test", 75, "{}"),
            ("task-control", 10, 10, "claudexor", "system-provider-test", "tree", "provider_test", 76, "{}"),
            ("legacy-control", 11, 11, "openrouter", None, "tree", "provider_test", 77, '{"task_id":17}'),
            ("bound-system", 12, 12, "openrouter", "system:provider_test", "system:provider_test", "provider_test", 78, "{}"),
            ("empty-task-control", 13, 13, "claudexor", "", "", "private_place", 79, '{"non_task_operation":true}'),
            ("bound-empty-task", 14, 14, "openrouter", "", "", "private_place", 80, '{"non_task_operation":true}'),
        ])
        conn.execute("UPDATE attempts SET state='settled', settle_reason='abandoned', task_attempt=2, "
                     "local_answer_consumer_id='explicit' WHERE attempt_id IN ('bound-system', 'bound-empty-task')")
        txn = usage_store.Txn(conn, tmp_path, write=False)

        def keys():
            return {row["attempt_id"] for row in usage_store.decode_attempts(txn.recoverable_attempt_rows())}

        # Run the startup reader against the real in-memory Txn; capture its SQL and the inputs to its PID probes.
        monkeypatch.setattr(usage_store, "read", lambda _root: nullcontext(txn))
        probes = []
        monkeypatch.setattr(local_custody_repair, "owner_ended", lambda pid, *_: probes.append(("bound", pid)) or False)
        monkeypatch.setattr(local_custody_repair, "unbound_owner_ended", lambda pid, *_: probes.append(("unbound", pid)) or False)
        receiver_index = open_sets.RECEIVER_ROOT_INDEX

        def boot_receivers(indexed):
            probes.clear()
            statements, steps = [], []
            conn.set_trace_callback(statements.append)
            conn.set_progress_handler(lambda: steps.append(True) or 0, 100)
            try:
                assert local_custody_repair._repair_absent_receivers(tmp_path, None, None) == []
            finally:
                conn.set_progress_handler(None, 0)
                conn.set_trace_callback(None)
            assert probes == [("bound", 73), ("bound", 73), ("bound", 74), ("bound", "73"),
                              ("unbound", 76), ("unbound", 77), ("bound", 78), ("bound", 80)]
            select, = (sql for sql in statements if sql.startswith("SELECT json_group_array("))
            plan = [row[-1] for row in conn.execute(f"EXPLAIN QUERY PLAN {select}")]
            assert any(receiver_index in step for step in plan) is indexed, plan
            return len(steps)

        expected = {"live", "other-tree", "unknown-remote", "torn-extra", "task-control", "legacy-control"}
        assert keys() == expected  # No optional index yet; the same IDs must be eligible.
        boot_receivers(False)
        conn.execute(open_sets.INDEXES[receiver_index])
        receiver_work = boot_receivers(True)
        unindexed_stop = open_sets.working_select(conn, "attempt_id", remote=True)
        assert open_sets.upgrade_working_index(conn) == "created"
        cost = open_sets.working_select(conn, "attempt_id")
        stop = open_sets.working_select(conn, "attempt_id", remote=True)
        assert keys() == expected
        found, work = _measured(conn, cost, ())
        assert found == expected
        for offset, provider, task_id, category in (
            (100, "openrouter", "system:ui_translation", "ui_translation"),
            (1000, "claudexor", "system:provider_test", "provider_test"),
            (2000, "openrouter", "", "private_place"),
            (3000, "claudexor", "", "private_place"),
        ):
            conn.executemany(insert, ((f"system-{i}", i, i, provider, task_id, task_id, category, 2000 + i, "{}")
                                      for i in range(offset, offset + 600)))
            assert keys() == expected
            found, grown = _measured(conn, cost, ())
            assert found == expected and grown <= work + 1

        assert _measured(conn, stop, ())[0] == _measured(conn, unindexed_stop, ())[0] == {
            "live", "system-control", "empty-task-control", "task-control", "unknown-remote", "ended-remote", "torn-extra",
            *(f"system-{i}" for i in range(1000, 1600)),
            *(f"system-{i}" for i in range(3000, 3600)),
        }
        assert {open_sets.task_key(*row) for row in open_sets.linked_tasks(conn, "system:provider_test").tuples()} == {
            "system:provider_test",
        }
        grown_receiver_work = boot_receivers(True)
        assert grown_receiver_work <= receiver_work + 1
        conn.execute(f"DROP INDEX {receiver_index}")
        assert boot_receivers(False) > grown_receiver_work + 10
        assert usage_ledger.late_receipt_eligible(txn.attempt("system-control"))
        assert usage_ledger.late_receipt_eligible(txn.attempt("empty-task-control"))
        conn.execute(f"DROP INDEX {open_sets.WORKING_INDEX}")
        assert keys() == expected  # The legacy read keeps parity after system history grows.


def test_handoff_reader_seeks_only_dispatched_and_unresolved_rows_of_the_requested_roots(tmp_path):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.executescript(usage_store._SCHEMA)
        conn.execute("PRAGMA trusted_schema=OFF")
        _seed(conn, 0)
        txn = usage_store.Txn(conn, tmp_path, write=False)
        insert = ("INSERT INTO attempts (attempt_id, seq, seq_first, revision, state, settle_reason, root_task_id) "
                  "VALUES (?, ?, ?, 1, ?, ?, ?)")
        conn.execute(insert, ("wanted-unresolved", 19, 19, "unresolved", None, "tree"))
        conn.execute(insert, ("wanted-reserved", 20, 20, "reserved", None, "tree"))

        def read(*roots):
            steps = 0

            def tick():
                nonlocal steps
                steps += 1
                return 0

            conn.set_progress_handler(tick, 1)
            try:
                rows = txn.handoff_attempt_rows(roots)
            finally:
                conn.set_progress_handler(None, 0)
            return [row["attempt_id"] for row in usage_store.decode_attempts(rows)], steps

        wanted = ["live", "wanted-unresolved"]
        assert read("tree")[0] == wanted  # a database whose index migration was deferred
        name = open_sets.HANDOFF_ROOT_INDEX
        conn.execute(open_sets.INDEXES[name])
        assert read("tree", "other", "other")[0] == ["live", "other-tree", "wanted-unresolved"]
        assert read()[0] == []
        baseline = read("tree")[1]
        for offset, root, state, reason in ((100, "tree", "settled", "abandoned"),
                                            (1000, "foreign", "unresolved", None),
                                            (2000, "foreign", "dispatched", None)):
            conn.executemany(insert, ((f"noise-{i}", i, i, state, reason, root) for i in range(offset, offset + 600)))
            found, grown = read("tree")
            assert found == wanted and grown <= baseline + 10
        conn.execute(f"DROP INDEX {name}")
        old_rows, old_work = read("tree")
        assert old_rows == wanted and old_work > 10 * grown


def test_dirty_owner_selection_keeps_eligibility_and_order_with_any_index_subset(tmp_path):
    with closing(sqlite3.connect(":memory:")) as conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(usage_store._SCHEMA)
        conn.execute("PRAGMA trusted_schema=OFF")
        # Only typed addresses match. Review wave alone and a NULL kind still qualify;
        # a nonempty slot/skill, an empty kind and non-attempt kinds do not.
        attempts = [
            ("branch", "root", "attempt", None, None, None),
            ("same", "same", None, "", "", "direct-review-wave"),
            (None, "root-with-null-task", "usage_baseline_group", None, None, None),
            ("task-with-null-root", None, "attempt", None, None, None),
            ("system:probe", "system:probe", "attempt", "", None, None),
            ("seat", "seat-root", "attempt", "slot", None, None),
            ("skill", "skill-root", "usage_baseline_group", None, "skill", None),
            ("external", "external-root", "external_unmetered", None, None, None),
            ("blank", "blank-root", "", None, None, None),
            ("session", "session-root", "subscription_session", None, None, None),
            (None, None, "attempt", None, None, None),
        ]
        conn.executemany(
            "INSERT INTO attempts (attempt_id, revision, seq, seq_first, state, task_id, root_task_id, kind, "
            "review_slot_id, review_skill, review_wave_id, extra) VALUES (?, 1, ?, ?, 'released', ?, ?, ?, ?, ?, ?, ?)",
            ((f"a-{i}", i, i, *row, '{"task_id":"legacy-only"}') for i, row in enumerate(attempts, 1)),
        )
        debts = {key: 9 for task, root, *_ in attempts for key in (task, root) if key is not None}
        debts.update({"branch": 5, "root": 7, "same": 5, "legacy-only": 8, "missing": 10})
        conn.executemany("INSERT INTO dirty_owners VALUES (?, ?)", debts.items())
        expected = [("branch", 5), ("root", 7), ("root-with-null-task", 9), ("same", 5),
                    ("system:probe", 9), ("task-with-null-root", 9)]
        txn = usage_store.Txn(conn, tmp_path, write=False)

        def check():
            assert txn.dirty_owners() == expected
            assert txn.dirty_owners(since=5) == [row for row in expected if row[1] > 5]
            assert txn.dirty_owners(since=0) == sorted(expected, key=lambda row: (row[1], row[0]))
            assert txn.dirty_owners(since=9) == []
            assert dict(conn.execute("SELECT * FROM dirty_owners")) == debts

        task_index, root_index = open_sets.PROJECTION_TASK_INDEX, open_sets.PROJECTION_ROOT_INDEX
        check()  # pre-upgrade
        conn.execute(open_sets.INDEXES[task_index])
        check()
        conn.execute(open_sets.INDEXES[root_index])
        check()
        conn.execute(f"DROP INDEX {task_index}")
        check()


def test_dirty_owner_misses_seek_every_partial_index_as_history_grows(tmp_path):
    steps = {}
    indexes = tuple(name for name, _key, _predicate in open_sets._PROJECTION_KEYS)
    for n in (32, 256, 2048):
        with closing(sqlite3.connect(":memory:")) as conn:
            conn.row_factory = sqlite3.Row
            conn.executescript(usage_store._SCHEMA)
            conn.executemany("INSERT INTO dirty_owners VALUES (?, ?)",
                             [("task-miss", 2), ("root-miss", 3), ("standalone-miss", 4)])
            attempts = (
                (task, root, kind, slot, skill)
                for i in range(n)
                for task, root, kind, slot, skill in (
                    ("task-miss", "root-miss", "attempt", "review-seat", None),
                    ("task-miss", "root-miss", "external_unmetered", None, None),
                    ("standalone-miss", "standalone-miss", "attempt", None, "review-skill"),
                    (f"other-task-{i}", f"other-root-{i}", "attempt", None, None),
                )
            )
            conn.executemany(
                "INSERT INTO attempts (attempt_id, revision, seq, seq_first, state, task_id, root_task_id, "
                "kind, review_slot_id, review_skill) VALUES (?, 1, ?, ?, 'settled', ?, ?, ?, ?, ?)",
                ((f"a-{i}", i, i, *row) for i, row in enumerate(attempts, 1)),
            )
            for name in indexes:
                conn.execute(open_sets.INDEXES[name])
            txn = usage_store.Txn(conn, tmp_path, write=False)

            def measure(since):
                statements, work = [], []
                conn.set_trace_callback(statements.append)
                conn.set_progress_handler(lambda: work.append(None) or 0, 10)
                try:
                    assert txn.dirty_owners(since=since) == []
                finally:
                    conn.set_progress_handler(None, 0)
                    conn.set_trace_callback(None)
                select, = (sql for sql in statements if "FROM dirty_owners AS d" in sql)
                return len(work), [row[-1] for row in conn.execute("EXPLAIN QUERY PLAN " + select)]

            for analyzed in (False, True):
                if analyzed:
                    conn.execute("ANALYZE")
                for since in (None, 1):
                    work, plan = measure(since)
                    assert all(any(step.startswith("SEARCH") and name in step for step in plan)
                               for name in indexes), plan
                    floor = steps.setdefault((analyzed, since), work)
                    assert work <= floor + 2, (n, analyzed, since, work, floor)
            if n == 2048:  # negative control: the original unfiltered indexes visit each miss's history
                for name in indexes:
                    conn.execute(f"DROP INDEX {name}")
                for since in (None, 1):
                    assert measure(since)[0] > 10 * steps[(True, since)]


def test_old_store_uses_identical_custody_until_index_build_can_finish(tmp_path, monkeypatch):
    # An empty published store with the pre-projection table shape. Do not
    # require SQLite's newer DROP COLUMN for this compatibility fixture.
    with monkeypatch.context() as previous:
        previous.setattr(usage_store, "_SCHEMA",
                         usage_store._SCHEMA.replace(f", {open_sets.CLOSED_REVISION} INTEGER", ""))
        previous.setattr(open_sets, "WORKING_DDL", "")
        usage_store.migrate_from_journal(tmp_path)
    with usage_store.hold(tmp_path) as txn:
        _seed(txn.conn, 1)
        for name in open_sets.INDEXES:
            txn.conn.execute(f"DROP INDEX {name}")
        costs = _measured(txn.conn, open_sets.working_select(txn.conn, "attempt_id"), ())[0]
    before = tree_model_custody(tmp_path, "tree")
    assert before[0] == {"sending", "bound", "remote", "ended", "damaged", "17"}
    assert [row["attempt_id"] for row in before[1]] == ["live"]
    assert tree_model_custody(tmp_path, "tree", include_handoffs=False) == (before[0], [])
    connect = usage_store._connect

    def untrusted(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.execute("PRAGMA trusted_schema=OFF")
        return conn

    with monkeypatch.context() as patch:
        patch.setattr(usage_store, "_connect", untrusted)
        with monkeypatch.context() as failure:
            upgrade = open_sets.upgrade_working_index

            def interrupted(conn, _stop_requested=None):
                upgrade(conn)
                raise sqlite3.OperationalError("database is locked")

            failure.setattr(open_sets, "upgrade_working_index", interrupted)
            report = usage_store.migrate_from_journal(tmp_path, initialize_journal=True)["open_set_indexes"]
            assert report[open_sets.WORKING_INDEX] == "deferred: OperationalError"
        with usage_store.read(tmp_path) as txn:
            assert all(row[1] != open_sets.CLOSED_REVISION for row in txn.conn.execute("PRAGMA table_info(attempts)"))
            assert not open_sets.index_clause(txn.conn, open_sets.WORKING_INDEX)
            assert _measured(txn.conn, open_sets.working_select(txn.conn, "attempt_id"), ())[0] == costs
        report = usage_store.migrate_from_journal(tmp_path, initialize_journal=True)["open_set_indexes"]
        assert report[open_sets.WORKING_INDEX] == "created"
        with usage_store.read(tmp_path) as txn:
            assert _measured(txn.conn, open_sets.working_select(txn.conn, "attempt_id"), ())[0] == costs
        assert tree_model_custody(tmp_path, "tree") == before
    report = usage_store.migrate_from_journal(tmp_path, initialize_journal=True)["open_set_indexes"]
    assert set(report.values()) == {"present"}
    assert tree_model_custody(tmp_path, "tree") == before


def test_linked_legacy_payload_damage_cannot_be_reported_as_an_empty_tree(tmp_path):
    with usage_store.hold(tmp_path) as txn:
        _seed(txn.conn, 0)
        txn.conn.execute("UPDATE attempts SET extra='{' WHERE attempt_id='legacy-pid'")
    with pytest.raises(json.JSONDecodeError):
        tree_model_custody(tmp_path, "tree", include_handoffs=False)

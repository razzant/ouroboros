"""The rolling-24h consciousness allowance (P3).

``consciousness_allowance.allowance_window`` reads the money consciousness
(its wakes plus every root it started) accounted in the last 24 h straight off
the usage store: roots are named by the category of their current rows younger
than the 48 h root horizon, the window sums every money row kind under those
roots, and both selections are addressed queries filtered by the clock on
every call (owner decisions В11/В18; PLAN 5.5, 5.13 п.11, 5.14 п.1). Every
attempt keeps its own transition time (``ts``) for good: nothing folds.
"""

from __future__ import annotations

import datetime as _dt
import sqlite3
from contextlib import contextmanager, nullcontext

import pytest

from ouroboros import consciousness_allowance as allowance
from ouroboros import usage_accounting as ua
from ouroboros import usage_store
from tests import fixtures_usage_store as _fixtures
from tests._usage_store_testing import write_compacted_journal, write_journal
from tests.fixtures_usage_store import _ledger_rows, _request, _settle

data_root = _fixtures.data_root

T0 = _dt.datetime(2026, 9, 16, 12, 0, tzinfo=_dt.timezone.utc).timestamp()
HOUR = 3600.0


def _iso(ts: float) -> str:
    return _dt.datetime.fromtimestamp(ts, tz=_dt.timezone.utc).isoformat()


def _at(monkeypatch, ts: float) -> None:
    """Every row written from here on carries this transition stamp."""
    monkeypatch.setattr(usage_store, "utc_now_iso", lambda: _iso(ts))


def _wake(root, monkeypatch, ts, cost, task_id="wake-1"):
    _at(monkeypatch, ts)
    return _settle(root, cost=cost, cost_final=True, task_id=task_id, root_task_id=task_id,
                   category="consciousness")


def _started(root, monkeypatch, ts, cost, task_id="c-root", category="consciousness_task"):
    _at(monkeypatch, ts)
    return _settle(root, cost=cost, cost_final=True, task_id=task_id, root_task_id="c-root",
                   category=category)


def _imported_attempt(root_id, name, ts, *, task_id=None, category="review", state="settled", **fields):
    """A legal historical chain, including older attempts with no explicit kind."""
    base = {"attempt_id": f"{root_id}:{name}", "root_task_id": root_id, "task_id": task_id or root_id,
            "category": category, "ts": _iso(ts).replace("+00:00", "Z"), "model": "m", "provider": "p"}
    chain = [{**base, "state": "reserved"}] if state != "reserved" else []
    if state in {"settled", "unresolved"}:
        chain.append({**base, "state": "dispatched"})
    return [*chain, {**base, "state": state, **fields}]


# --- the window ----------------------------------------------------------------


def test_window_sums_the_whole_consciousness_tree_and_nothing_else(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.0)
    _started(data_root, monkeypatch, T0 - 3 * HOUR, 2.0)
    # A consolidation/review row of the SAME started tree keeps its own category yet counts.
    _started(data_root, monkeypatch, T0 - 1 * HOUR, 0.5, task_id="c-root-consolidation", category="consolidation")
    # The owner's own work never enters the window.
    _at(monkeypatch, T0 - 1 * HOUR)
    _settle(data_root, cost=50.0, cost_final=True, task_id="owner", root_task_id="owner", category="task")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == "available"
    assert window["accounted_usd"] == pytest.approx(3.5)
    assert window["remaining_usd"] == pytest.approx(16.5)
    assert window["roots"] == ["c-root", "wake-1"]
    assert window["window_rows"] == 3 and window["unknown_unmetered"] == 0
    assert window["resets_at"] == _iso(T0 - 3 * HOUR + 24 * HOUR)  # the oldest counted spend leaves first


def test_every_money_row_kind_counts_but_imported_aggregates_never_do(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    # An aggregate the retired compactor folded, arriving with the journal import.
    write_compacted_journal(data_root, [{
        "attempt_id": "baseline-x-g0001", "ts": _iso(T0 - HOUR), "cost_usd": "99", "cost_final": True,
        "model": "m", "provider": "p", "category": "consciousness_task", "source": "test",
        "task_id": "c-root", "root_task_id": "c-root", "parent_task_id": "", "folded_attempt_count": 3,
    }])
    _started(data_root, monkeypatch, T0 - 5 * HOUR, 1.0)
    _at(monkeypatch, T0 - 4 * HOUR)
    ua.record_subscription_session("sess-c", drive_root=data_root, route="claudexor:claude", model="fable",
                                   task_id="c-child", root_task_id="c-root", spend_usd=0.75,
                                   reset_at="2026-09-17T00:00:00Z", category="subagent")
    ua.record_unmetered_external_dispatch("ext-c", drive_root=data_root, model="ext-model", task_id="c-child",
                                          root_task_id="c-root", prompt_tokens=7, completion_tokens=3)
    assert any(row.get("kind") == "usage_baseline_group" for row in _ledger_rows(data_root))
    window = allowance.allowance_window(data_root, now=T0)
    assert window["accounted_usd"] == pytest.approx(1.75)
    assert window["unknown_unmetered"] == 1  # the external dispatch: cost unknown, counted as "at least"
    assert window["window_rows"] == 3


def test_the_time_filter_runs_on_every_call(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "3")
    _wake(data_root, monkeypatch, T0 - 20 * HOUR, 2.0)
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.5, task_id="wake-2")
    exhausted = allowance.allowance_window(data_root, now=T0)
    assert exhausted["status"] == "exhausted" and exhausted["accounted_usd"] == pytest.approx(3.5)
    assert exhausted["resets_at"] == _iso(T0 + 4 * HOUR)
    # No new rows: the same addressed selection, re-filtered by the clock.
    later = allowance.allowance_window(data_root, now=T0 + 4 * HOUR + 1)
    assert later["status"] == "available" and later["accounted_usd"] == pytest.approx(1.5)
    empty = allowance.allowance_window(data_root, now=T0 + 24 * HOUR + 1)
    assert empty["status"] == "available" and empty["accounted_usd"] == 0.0
    assert empty["resets_at"] == "" and empty["window_rows"] == 0
    # The roots are still attributable inside the 48 h horizon; past it they drop out too.
    assert empty["roots"] == ["wake-1", "wake-2"]
    assert allowance.allowance_window(data_root, now=T0 + 48 * HOUR + 1)["roots"] == []


def test_a_root_whose_consciousness_rows_aged_past_the_horizon_drops_out(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    # The started root's own (category-bearing) rows are 50 h old; a later consolidation
    # row of the same tree is fresh. Without a root index the tree is no longer attributable.
    _started(data_root, monkeypatch, T0 - 49 * HOUR, 5.0)
    _started(data_root, monkeypatch, T0 - 4 * HOUR, 4.0, task_id="c-root-consolidation", category="consolidation")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["roots"] == [] and window["accounted_usd"] == 0.0
    # Two hours earlier the tree was still inside the horizon and its consolidation counted.
    inside = allowance.allowance_window(data_root, now=T0 - 2 * HOUR)
    assert inside["roots"] == ["c-root"] and inside["accounted_usd"] == pytest.approx(4.0)


@pytest.mark.parametrize("old_index", [False, True], ids=["indexed", "older-store"])
def test_mixed_import_keeps_allowance_and_attribution_at_both_window_edges(data_root, monkeypatch, old_index):
    """Golden answers from the per-root contract, including causes discovered through other rows."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "2.000001")
    edge, horizon = T0 - 24 * HOUR, T0 - 48 * HOUR
    legacy, bound = "legacy\0root", "bound\0root"
    # An unstamped root's own row determines the cause even outside discovery; a stored binding
    # overrides even the root's own earlier unstamped row. An unbound child-only tree (no row of
    # the root task itself) takes its cause from its first historical row, not discovery's default.
    rows = [
        *_imported_attempt(legacy, "discover", horizon, task_id="legacy-helper", category="consciousness_task"),
        *_imported_attempt(legacy, "own", horizon - HOUR, category="consciousness", cost_usd="88"),
        *_imported_attempt(legacy, "price", edge, kind="", task_id="legacy-helper",
                           cost_usd="1.0000005000000000001", cost_final=True),
        {"attempt_id": "partial", "kind": "subscription_session", "root_task_id": legacy,
         "task_id": "legacy-helper", "category": "subagent", "ts": _iso(T0 - HOUR), "state": "settled",
         "cost_usd": "0.25", "cost_final": False, "cost_partial": True, "cost_estimated": False},
        *_imported_attempt(bound, "own", edge - HOUR, category="consciousness", cost_usd="81"),
        *_imported_attempt(bound, "price", edge, task_id="bound-helper", consciousness_cause="place:mail",
                           cost_usd="0.75", cost_final=True),
        *_imported_attempt(bound, "aged", edge - 0.001, cost_usd="60", cost_final=True),
        *_imported_attempt(bound, "hold", T0 - HOUR, state="reserved", reservation_upper_bound_usd="0.25"),
        *_imported_attempt(bound, "unresolved", T0 - HOUR, state="unresolved", pricing_known=False,
                           reservation_upper_bound_usd="0.5"),
        # Child-only and unstamped: the earlier ``consciousness`` row, outside the discovery
        # horizon, fixes the cause as "own" — a different answer than the recent
        # ``consciousness_task`` discovery row's "started" default would give.
        *_imported_attempt("orphan", "first", horizon - HOUR, task_id="orphan-helper", category="consciousness"),
        {"attempt_id": "unmetered", "kind": "external_unmetered", "root_task_id": "orphan",
         "task_id": "orphan-helper", "category": "consciousness_task", "ts": _iso(T0 - HOUR), "state": "settled"},
        *_imported_attempt("legacy", "price", T0 - HOUR, category="task", cost_usd="99"),  # prefix is a different root
    ]
    write_compacted_journal(data_root, [{
        "attempt_id": "folded", "root_task_id": "legacy", "task_id": "legacy",
        "category": "consciousness", "ts": _iso(T0 - HOUR), "cost_usd": "99", "folded_attempt_count": 2,
    }], rows)
    if old_index:
        with usage_store.hold(data_root, write=True) as txn:
            txn.conn.execute("DROP INDEX attempts_root_time")

    window = allowance.allowance_window(data_root, now=T0, forecast=True)
    # Losing the imported literal to REAL would round $2.0000005 down and admit a start.
    assert window == {
        "status": "exhausted", "limit_usd": 2.000001, "settled_usd": 2.000001, "remaining_usd": 0.0,
        "accounted_usd": 2.750001, "reserved_usd": 0.25, "unresolved_upper_bound_usd": 0.5,
        "unknown_unmetered": 3, "non_final_rows": 4, "accounting_open_rows": 3,
        "roots": [bound, legacy, "orphan"], "window_rows": 6, "integrity_degraded": False,
        "resets_at": _iso(T0), "room_after": _iso(T0), "window_changes_at": T0,
        "spend_by_cause": [
            {"cause": "own", "label": "own thoughts", "usd": 1.250001, "accounted_usd": 1.250001,
             "unmetered_calls": 2, "non_final_rows": 2},
            {"cause": "place:mail", "label": "mail", "usd": 0.75, "accounted_usd": 1.5,
             "unmetered_calls": 1, "non_final_rows": 2},
        ],
    }
    after = allowance.allowance_window(data_root, now=T0 + 0.001, forecast=True)
    assert (after["status"], after["settled_usd"], after["accounted_usd"], after["window_rows"]) == (
        "available", 0.0, 0.75, 3)
    assert after["roots"] == [bound, "orphan"] and after["unknown_unmetered"] == 2
    assert after["room_after"] is None and after["window_changes_at"] == T0 + 23 * HOUR


def test_allowance_read_batches_many_roots_and_uses_addressed_ranges(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    rows = []
    roots = [f"wake-{i:02d}" for i in range(66)]
    for i, root_id in enumerate(roots):
        rows += _imported_attempt(root_id, "old", T0 - 60 * HOUR, category="consciousness", cost_usd="99")
        cause = {"consciousness_cause": "place:mail"} if i % 2 == 0 else {}
        rows += _imported_attempt(root_id, "anchor", T0 - (1 if i < 3 else 47) * HOUR,
                                  category="consciousness", cost_usd="0", cost_final=True, **cause)
        rows += _imported_attempt(root_id, "helper", T0 - HOUR, task_id=f"{root_id}-helper", cost_usd="0.125")
    write_journal(data_root, rows)
    usage_store.migrate_from_journal(data_root)
    read = usage_store.read
    statements, plan = [], []

    @contextmanager
    def traced_read(root, **kwargs):
        with read(root, **kwargs) as txn:
            def record(sql):
                if sql.lstrip().upper().startswith(("SELECT", "WITH")):
                    statements.append(sql)

            txn.conn.set_trace_callback(record)
            var_limit = sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER if hasattr(txn.conn, "setlimit") else None
            if var_limit is not None:
                old = txn.conn.setlimit(var_limit, 65)  # one page plus the scope or time predicate
            try:
                yield txn
            finally:
                txn.conn.set_trace_callback(None)
                if var_limit is not None:
                    txn.conn.setlimit(var_limit, old)
            for sql in statements:
                plan.extend(row[-1] for row in txn.conn.execute(f"EXPLAIN QUERY PLAN {sql}"))

    monkeypatch.setattr(usage_store, "read", traced_read)
    few = allowance.allowance_window(data_root, now=T0 + 2 * HOUR, forecast=True)
    few_reads = len(statements)
    assert few["roots"] == roots[:3] and few["settled_usd"] == 0.375
    statements.clear()
    plan.clear()
    many = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert many["roots"] == roots and many["settled_usd"] == 8.25
    assert {part["cause"]: part["usd"] for part in many["spend_by_cause"]} == {"own": 4.125, "place:mail": 4.125}
    # One additional page of traced statements, including its legacy lookup and index check — the
    # trace counts statements, not SQLite crossings, and that is all this bound claims.
    assert 0 < few_reads and len(statements) <= few_reads + 4, statements
    for index in ("attempts_category_time", "attempts_root_time"):
        assert any(step.startswith("SEARCH ") and index in step and "ts_last_epoch" in step for step in plan), plan
    # Exclude scans of attempts, including its join alias in _JOIN_UNSTAMPED_CAUSES.
    assert not [step for step in plan if step.split()[:2] in (["SCAN", "a"], ["SCAN", "attempts"])], plan


@pytest.mark.skipif(not hasattr(sqlite3.Connection, "setlimit"), reason="Connection.setlimit needs Python 3.11+")
@pytest.mark.parametrize("one_root", [False, True], ids=["splittable", "irreducible"])
def test_allowance_splits_only_if_all_money_rows_can_still_be_read(data_root, monkeypatch, one_root):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "10")
    roots = ["wake-0"] if one_root else [f"wake-{i}" for i in range(6)]
    write_journal(data_root, [row for i in range(6) for row in _imported_attempt(
        roots[0] if one_root else roots[i], f"price-{i}", T0 - HOUR, category="consciousness",
        cost_usd="0" * 768 + "1.25", cost_final=True)])
    before = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert before["roots"] == roots and before["settled_usd"] == 7.5
    read = usage_store.read

    @contextmanager
    def limited_read(root, **kwargs):
        with read(root, **kwargs) as txn:
            limit = sqlite3.SQLITE_LIMIT_LENGTH
            old = txn.conn.setlimit(limit, 3000)
            try:
                yield txn
            finally:
                txn.conn.setlimit(limit, old)

    with limited_read(data_root) as txn:
        if not one_root:
            for root_id in roots:
                (row,) = usage_store.decode_attempts(txn.attempt_rows("root_task_id = ?", (root_id,)))
                assert row["cost_usd"] == "0" * 768 + "1.25"
        with pytest.raises(sqlite3.DataError, match="too big"):
            txn.attempt_rows()
    monkeypatch.setattr(usage_store, "read", limited_read)
    after = allowance.allowance_window(data_root, now=T0, forecast=True)
    if one_root:
        assert after["status"] == allowance.STATUS_UNKNOWN
        assert after["settled_usd"] is None and after["spend_by_cause"] is None
    else:
        assert after == before


@pytest.mark.parametrize("one_root", [False, True], ids=["splittable", "irreducible"])
def test_a_message_only_length_error_still_splits_the_read(data_root, monkeypatch, one_root):
    """Python 3.10 names SQLite's string limit only in the ``DataError`` message, with no
    ``sqlite_errorcode``: a monkeypatched stand-in for that limit on the real ``Txn.attempt_rows``
    proves the same read halves its root page and retries, and a single root past the limit
    still raises (``_root_batches``; ``store_capture``'s one-string answer) — on any Python."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "10")
    roots = ["wake-0"] if one_root else [f"wake-{i}" for i in range(6)]
    write_journal(data_root, [row for i in range(6) for row in _imported_attempt(
        roots[0] if one_root else roots[i], f"price-{i}", T0 - HOUR, category="consciousness",
        cost_usd="1.25", cost_final=True)])
    before = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert before["roots"] == roots and before["settled_usd"] == 7.5
    real_attempt_rows, calls = usage_store.Txn.attempt_rows, []

    def message_only_limit(self, where="1", params=(), *, index=""):
        page = len(params) - 1  # the selection's roots; the last parameter is the window edge
        calls.append(page)
        if page >= (1 if one_root else 2):  # the page's one captured string would pass SQLite's limit
            raise sqlite3.DataError("string or blob too big")  # message only, no error code
        return real_attempt_rows(self, where, params, index=index)

    monkeypatch.setattr(usage_store.Txn, "attempt_rows", message_only_limit)
    after = allowance.allowance_window(data_root, now=T0, forecast=True)
    if one_root:
        assert after["status"] == allowance.STATUS_UNKNOWN
        assert after["settled_usd"] is None and after["spend_by_cause"] is None
    else:
        assert calls == [6, 3, 1, 1, 1, 1, 1, 1]  # the too-big page halves until one root fits
        assert after == before


def test_zero_allowance_means_consciousness_may_not_spend(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "0")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == "exhausted" and window["limit_usd"] == 0.0 and window["remaining_usd"] == 0.0


def test_an_unreadable_ledger_is_the_typed_unknown_outcome(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")

    def boom(root, **_display_read):
        raise OSError("ledger locked")

    monkeypatch.setattr(usage_store, "read", boom)
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == "allowance_unknown" and "ledger locked" in window["error"]
    assert window["limit_usd"] == 20.0 and window["remaining_usd"] is None


def test_row_ts_epoch_reads_the_appender_stamp_and_refuses_to_guess():
    from ouroboros._usage_rows import row_ts_epoch

    assert row_ts_epoch({"ts": "2026-09-16T12:00:00+00:00"}) == T0
    assert row_ts_epoch({"ts": "2026-09-16T12:00:00Z"}) == T0
    assert row_ts_epoch({"ts": "2026-09-16T12:00:00"}) == T0  # naive = UTC
    assert row_ts_epoch({"ts": "not a time"}) is None
    assert row_ts_epoch({}) is None and row_ts_epoch(None) is None


# --- transition times ---------------------------------------------------------------


def test_every_attempt_keeps_its_own_transition_time(data_root, monkeypatch):
    """Nothing folds: an old chain and a fresh one both keep their own ``ts``."""
    _at(monkeypatch, T0 - 3 * 24 * HOUR)
    old = _settle(data_root, cost=1.25, cost_final=True, task_id="old", root_task_id="old")
    _at(monkeypatch, T0 - 2 * HOUR)
    fresh = _settle(data_root, cost=0.75, cost_final=True, task_id="fresh", root_task_id="fresh",
                    category="consciousness")
    live = {str(row.get("attempt_id")): row for row in _ledger_rows(data_root)}
    assert live[old.attempt_id]["ts"] == _iso(T0 - 3 * 24 * HOUR)
    assert live[fresh.attempt_id]["ts"] == _iso(T0 - 2 * HOUR)
    assert ua.usage_projection(data_root)["settled_usd"] == pytest.approx(2.0)
    assert allowance.allowance_window(data_root, now=T0)["accounted_usd"] == pytest.approx(0.75)


def test_the_root_horizon_is_twice_the_window():
    assert allowance.ROOT_HORIZON_SEC == 2 * allowance.WINDOW_SEC == 48 * 3600


def test_cause_rows_and_descendant_receipts_reduce_to_the_one_allowance(data_root, monkeypatch):
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_origin import task_usage_scope

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _at(monkeypatch, T0 - HOUR)
    for task_id, cause, category, cost in [("own", "own", "consciousness", 1.0),
                                          ("mail", "place:mail", "consciousness", 2.0),
                                          ("started", "started", "consciousness_task", 3.0)]:
        scope = task_usage_scope({"id": task_id, "metadata": {"consciousness_cause": cause, "usage_category": category}},
                                 drive_root=data_root, root_task_id=task_id, parent_task_id="", billing={})
        write_task_result(data_root, task_id, "running", root_task_id=task_id)
        with ua.usage_scope(scope):
            _settle(data_root, cost=cost, cost_final=True, task_id=task_id, root_task_id=task_id, category=category)
    # No bound scope after restart: the existing root's row supplies late receipts' cause.
    usage_store.forget(data_root)
    # The root's cause wins even when a descendant carries the generic started stamp.
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, root_task_id="mail", consciousness_cause="started")):
        _settle(data_root, cost=0.25, cost_final=True, task_id="mail-child", root_task_id="mail", category="subagent")
    ua.record_subscription_session("late-child", drive_root=data_root, route="fake:subscription", model="fake",
                                   task_id="child", root_task_id="started", spend_usd=0.5, category="subagent")
    ua.record_unmetered_external_dispatch("unknown-child", drive_root=data_root, model="fake",
                                          task_id="child", root_task_id="started")
    _settle(data_root, cost=9.0, cost_final=True, task_id="owner", root_task_id="owner", category="task")
    rows = list(_ledger_rows(data_root))
    child_rows = [row for row in rows if row.get("task_id") == "child"]
    assert len(child_rows) == 2 and {row["consciousness_cause"] for row in child_rows} == {"started"}
    assert {row["consciousness_cause"] for row in rows if row.get("task_id") == "mail-child"} == {"place:mail"}
    assert all("consciousness_cause" not in row for row in rows if row.get("task_id") == "owner")
    window = allowance.allowance_window(data_root, now=T0)
    parts = {part["cause"]: part for part in window["spend_by_cause"]}
    assert {cause: part["usd"] for cause, part in parts.items()} == {"own": 1.0, "place:mail": 2.25, "started": 3.5}
    assert parts["started"]["unmetered_calls"] == 1 and parts["own"]["unmetered_calls"] == 0
    assert sum(part["usd"] for part in parts.values()) == window["settled_usd"] == 6.75
    assert window["remaining_usd"] == 13.25
    # Export/re-import rebuilds attribution from the very same stamped money rows.
    usage_store.export_journal(data_root)
    usage_store.migrate_from_journal(data_root)
    with usage_store.read(data_root) as txn:
        assert txn.binding("consciousness", "started") == {"cause": "started"}
    assert allowance.allowance_window(data_root, now=T0)["spend_by_cause"] == window["spend_by_cause"]


def test_unrelated_request_never_inherits_bound_cause(data_root, monkeypatch):
    _at(monkeypatch, T0)
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, root_task_id="own", consciousness_cause="own")):
        _settle(data_root, cost=1.0, cost_final=True, task_id="other", root_task_id="other", category="task")
    assert all("consciousness_cause" not in row for row in _ledger_rows(data_root))


@pytest.mark.parametrize("category,cause", [("consciousness", "own"), ("consciousness_task", "started")])
def test_unstamped_historical_root_keeps_its_cause_across_new_descendants(data_root, monkeypatch, category, cause):
    import json
    from ouroboros.usage_ledger import LEDGER_REL

    _at(monkeypatch, T0 - HOUR)
    _settle(data_root, cost=1.0, cost_final=True, task_id="root", root_task_id="root", category=category)
    _settle(data_root, cost=2.0, cost_final=True, task_id="old-child", root_task_id="root", category="consciousness_task")
    usage_store.export_journal(data_root)
    path = data_root / LEDGER_REL
    history = [json.loads(line) for line in path.read_text().splitlines()]
    # A historical parent can finish after its child. Import then inserts the
    # child's current row first; physical tree order must not decide its cause.
    history.sort(key=lambda row: row.get("task_id") == "root" and row.get("state") == "settled")
    for seq, row in enumerate(history, 1):
        row.pop("consciousness_cause", None)
        row["seq"] = seq
    path.write_text("".join(json.dumps(row) + "\n" for row in history))
    usage_store.migrate_from_journal(data_root)
    with usage_store.read(data_root) as txn:
        assert txn.conn.execute("SELECT task_id FROM attempts ORDER BY rowid LIMIT 1").fetchone()[0] == "old-child"
    window = allowance.allowance_window(data_root, now=T0)
    assert [(part["cause"], part["usd"]) for part in window["spend_by_cause"]] == [(cause, 3.0)]
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, root_task_id="root",
                                    consciousness_cause="started" if cause == "own" else "own")):
        _settle(data_root, cost=1.0, cost_final=True, task_id="new-child", root_task_id="root", category="subagent")
    rows = _ledger_rows(data_root)
    assert next(row for row in rows if row["task_id"] == "new-child")["consciousness_cause"] == cause
    assert all("consciousness_cause" not in row for row in rows if row["task_id"] in {"root", "old-child"})
    window = allowance.allowance_window(data_root, now=T0)
    assert [(part["cause"], part["usd"]) for part in window["spend_by_cause"]] == [(cause, 4.0)]
    assert window["settled_usd"] == 4.0


def test_owner_commissioned_scope_does_not_charge_consciousness():
    from ouroboros.usage_origin import task_usage_scope
    metadata = {"work_kind": "owner", "initiator": "consciousness", "usage_category": "consciousness_task",
                "consciousness_cause": "started"}
    scope = task_usage_scope({"id": "commission", "metadata": metadata}, drive_root=None,
                             root_task_id="commission", parent_task_id="", billing={})
    assert scope.category == "task" and scope.consciousness_cause == ""
    metadata["work_kind"] = "consciousness"
    autonomous = task_usage_scope({"id": "commission", "metadata": metadata}, drive_root=None,
                                  root_task_id="commission", parent_task_id="", billing={})
    assert autonomous.category == "consciousness_task" and autonomous.consciousness_cause == "started"


# --- what a route's price actually costs the allowance ----------------------------
#
# The wake prompt asks this mind to tell incremental CASH from subscription quota
# and time. These pin what the EXISTING money reducer already answers, route by
# route, so the distinction the prompt draws is the one the allowance enforces.
# There is no quota budget here and none is wanted: quota and time are separate
# observed axes, and only cash is metered against the owner's daily dollars.


def _subscription(root, monkeypatch, ts, *, session, spend, estimated=False, task="c-child",
                  root_task="c-root", category="consciousness_task"):
    from ouroboros.task_results import load_task_result, write_task_result
    if load_task_result(root, root_task) is None:  # the session's lineage exists, as in a real tree
        write_task_result(root, root_task, "running", root_task_id=root_task)
    _at(monkeypatch, ts)
    return ua.record_subscription_session(
        session, drive_root=root, route="claudexor:claude", model="fable", task_id=task,
        root_task_id=root_task, spend_usd=spend, spend_estimated=estimated,
        reset_at="2026-09-17T00:00:00Z", category=category)


def test_a_confirmed_free_route_spends_no_cash_and_leaves_the_window_final(data_root, monkeypatch):
    """A settled zero the engine called FINAL is a fact, not a missing number."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 0.0)
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-free", spend=0.0)
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == "available"
    assert window["accounted_usd"] == pytest.approx(0.0)
    assert window["remaining_usd"] == pytest.approx(20.0)
    assert window["window_rows"] == 2
    # Free is not unknown and not open: nothing here makes the window "at least".
    assert window["unknown_unmetered"] == 0 and window["non_final_rows"] == 0


def test_an_estimated_zero_costs_nothing_yet_but_the_window_is_not_final(data_root, monkeypatch):
    """The engine reported $0 it has not settled; the honest answer says so."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.0)
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-est", spend=0.0, estimated=True)
    window = allowance.allowance_window(data_root, now=T0)
    assert window["accounted_usd"] == pytest.approx(1.0)  # the estimate adds no dollars
    assert window["non_final_rows"] == 1                  # but the window is still open
    assert window["unknown_unmetered"] == 0               # and the price is not unknown


def test_an_undisclosed_price_is_unknown_and_reads_as_at_least(data_root, monkeypatch):
    """No number at all: counted as unknown rather than silently as zero."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.0)
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-unknown", spend=None)
    window = allowance.allowance_window(data_root, now=T0)
    assert window["accounted_usd"] == pytest.approx(1.0)
    assert window["unknown_unmetered"] == 1 and window["non_final_rows"] == 1


def test_a_known_reservation_bound_stays_accounted_while_the_price_is_unknown(data_root, monkeypatch):
    """An unresolved attempt holds its upper bound: disclosed, not forgotten."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 3 * HOUR, 1.0)
    _at(monkeypatch, T0 - 2 * HOUR)
    reservation = ua.reserve_attempt(_request(data_root, reservation_usd=4.0, task_id="c-child",
                                              root_task_id="c-root", category="consciousness_task"))
    ua.mark_dispatched(reservation)
    ua.mark_unresolved(reservation, "the provider went dark")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["accounted_usd"] == pytest.approx(5.0)  # 1.0 settled + the 4.0 bound, disclosed
    assert window["settled_usd"] == pytest.approx(1.0)
    assert window["remaining_usd"] == pytest.approx(19.0)  # known spend decides (#1487)
    assert window["non_final_rows"] == 1


def test_a_refused_oversized_request_never_closes_the_allowance_for_a_day(data_root, monkeypatch):
    """The 2026-10-05 incident (#1487 comment): $31.68 known of a $50 allowance, then a
    provider-refused fallback recorded `unresolved` at its $41.27 bound. Its worst case is
    exposure beside the known spend, never spending: the next wake is admitted with the
    known $18.32 left, instead of 21 hours of `allowance_exhausted`."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "50")
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 31.68)
    _at(monkeypatch, T0 - HOUR)
    refused = ua.reserve_attempt(_request(data_root, reservation_usd=41.27, task_id="wake-1",
                                          root_task_id="wake-1", category="consciousness"))
    ua.mark_dispatched(refused)
    ua.mark_unresolved(refused, "HTTP 400 total text input size exceeds 8 MB")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == allowance.STATUS_AVAILABLE
    assert window["settled_usd"] == pytest.approx(31.68)
    assert window["remaining_usd"] == pytest.approx(18.32)
    assert window["accounted_usd"] == pytest.approx(72.95)  # the open bound stays disclosed


def test_a_positive_charge_and_a_descendants_charge_both_land_on_the_one_allowance(data_root, monkeypatch):
    """The wake, the root it started and that root's descendant share one window."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 4 * HOUR, 1.0)
    _started(data_root, monkeypatch, T0 - 3 * HOUR, 2.0)
    # A grandchild keeps its own category; the ROOT is what puts it in the window.
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-grandchild", spend=0.5,
                  task="c-grandchild", category="subagent")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["accounted_usd"] == pytest.approx(3.5)
    assert window["roots"] == ["c-root", "wake-1"] and window["window_rows"] == 3
    # The same money on a root that is NOT consciousness's stays out of the window.
    _at(monkeypatch, T0 - HOUR)
    from ouroboros.task_results import write_task_result
    write_task_result(data_root, "owner", "running", root_task_id="owner")  # that root's lineage exists
    ua.record_subscription_session("sess-owner", drive_root=data_root, route="claudexor:claude",
                                   model="fable", task_id="owner-child", root_task_id="owner",
                                   spend_usd=9.0, reset_at="2026-09-17T00:00:00Z", category="subagent")
    assert allowance.allowance_window(data_root, now=T0)["accounted_usd"] == pytest.approx(3.5)


def test_a_free_route_gets_no_exception_from_an_exhausted_or_zero_allowance(data_root, monkeypatch):
    """Cheap is not free of the owner's decision: the door is the same door."""
    import supervisor.queue as queue

    monkeypatch.setattr(queue, "DRIVE_ROOT", data_root)
    monkeypatch.setattr(queue, "live_consciousness_root_count", lambda: 0)
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_MAX_TASKS", "2")
    wake_task = {"id": "c-2", "root_task_id": "c-2",
                 "metadata": {"initiator": "consciousness", "usage_category": "consciousness_task"}}

    # Exhausted: the spend is real, and a zero-cost route does not reopen the door.
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "3")
    _wake(data_root, monkeypatch, T0 - HOUR, 3.5)
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-free-2", spend=0.0,
                  task="c-2", root_task="c-2")
    monkeypatch.setattr(allowance.time, "time", lambda: T0)
    reason, detail = queue._consciousness_admission_block(wake_task)
    assert reason == "consciousness_allowance_exhausted" and "3.50" in detail

    # Zero allowance is a real owner choice, stated as one.
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "0")
    reason, detail = queue._consciousness_admission_block(wake_task)
    assert reason == "consciousness_allowance_exhausted" and "DAILY_USD=0" in detail


def test_an_unreadable_ledger_refuses_the_start_instead_of_assuming_free(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")

    def _boom(*_args, **_kwargs):
        raise OSError("ledger unreadable")

    monkeypatch.setattr(usage_store, "read", _boom)
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == allowance.STATUS_UNKNOWN
    assert window["accounted_usd"] is None and window["remaining_usd"] is None


def test_the_wake_prompt_money_framing_matches_what_the_ledger_actually_records():
    """The reducer distinguishes free calls, unknown prices, and observed quota."""
    free = {"kind": "subscription_session", "state": "settled", "cost_usd": 0.0,
            "cost_final": True, "pricing_known": True}
    undisclosed = {"kind": "subscription_session", "state": "settled", "cost_usd": None,
                   "cost_final": False, "pricing_known": False}
    from ouroboros._usage_rows import _summary

    assert _summary([free])["accounted_usd"] == 0.0 and _summary([free])["unknown_unmetered"] == 0
    assert _summary([undisclosed])["unknown_unmetered"] == 1
    # The allowance is the only budget; observed quota is not another budget.
    assert not hasattr(allowance, "quota_window")
    # Time and quota stay separate OBSERVED axes of the same reducer, never budgets.
    session = _summary([{**free, "subscription_route": "r", "subscription_reset_at": "2026-09-17T00:00:00Z"}])
    assert session["subscription_sessions"] == 1
    assert session["subscription_windows"] == {"r": "2026-09-17T00:00:00Z"}
    assert "limit_usd" not in session


@pytest.mark.parametrize(("settled", "unresolved", "status", "remaining"), [
    ((2.0, True), 20.0, allowance.STATUS_AVAILABLE, 8.0),    # $2 known beside a $20 unknown
    ((9.0, False), None, allowance.STATUS_AVAILABLE, 1.0),   # a $9 estimate is known spend
    ((10.0, False), None, allowance.STATUS_EXHAUSTED, 0.0),  # equality: the allowance is reached
])
def test_the_daily_allowance_decides_on_known_spend(data_root, monkeypatch, settled, unresolved, status, remaining):
    """The same rule as every money limit (#1487): known spend (estimates included)
    decides; an unresolved bound is disclosed exposure."""
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "10")
    cost, final = settled
    _at(monkeypatch, T0 - 2 * HOUR)
    _settle(data_root, cost=cost, cost_final=final, task_id="wake-1", root_task_id="wake-1", category="consciousness")
    if unresolved is not None:
        _at(monkeypatch, T0 - HOUR)
        held = ua.reserve_attempt(_request(data_root, reservation_usd=unresolved, task_id="wake-1",
                                           root_task_id="wake-1", category="consciousness"))
        ua.mark_dispatched(held)
        ua.mark_unresolved(held, "provider outcome unknown")
    window = allowance.allowance_window(data_root, now=T0)
    assert window["status"] == status and window["remaining_usd"] == pytest.approx(remaining)
    assert window["settled_usd"] == pytest.approx(cost)
    assert window["accounted_usd"] == pytest.approx(cost + (unresolved or 0.0))


# --- when room returns: the display's forecast ------------------------------------------------
#
# The forecast answers with the window's own rules: each row leaves at min(its time + 24 h, its root's newest
# category row + 48 h), the edges inclusive, the one reducer's rounding deciding. Every case below checks the
# forecast against the window itself on both sides of its instant, so the two cannot drift apart.


def _frees_exactly_after(root, instant):
    """The real verdict is still exhausted AT the instant and available just after it."""
    assert allowance.allowance_window(root, now=instant)["status"] == allowance.STATUS_EXHAUSTED
    assert allowance.allowance_window(root, now=instant + 0.001)["status"] == allowance.STATUS_AVAILABLE


def test_room_returns_when_enough_old_spend_leaves_and_the_real_window_agrees(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "3")
    _wake(data_root, monkeypatch, T0 - 20 * HOUR, 2.0)
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.5, task_id="wake-2")
    window = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert window["status"] == "exhausted"
    assert window["room_after"] == _iso(T0 + 4 * HOUR) and window["window_changes_at"] == T0 + 4 * HOUR
    _frees_exactly_after(data_root, T0 + 4 * HOUR)


def test_a_later_leaving_row_decides_when_one_old_row_is_not_enough(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "3")
    _wake(data_root, monkeypatch, T0 - 20 * HOUR, 0.5)
    _wake(data_root, monkeypatch, T0 - 10 * HOUR, 2.0, task_id="wake-2")
    _wake(data_root, monkeypatch, T0 - 1 * HOUR, 1.5, task_id="wake-3")
    window = allowance.allowance_window(data_root, now=T0, forecast=True)
    # The first leaving row ($0.50) still leaves $3.50 counted; room needs the $2 row to go as well.
    assert window["window_changes_at"] == T0 + 4 * HOUR
    assert window["room_after"] == _iso(T0 + 14 * HOUR)
    _frees_exactly_after(data_root, T0 + 14 * HOUR)


def test_a_root_horizon_ends_a_descendants_row_before_its_own_24_hours(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "4")
    # The started root's own category row is 30 h old; a later review row of its tree carries another category.
    _started(data_root, monkeypatch, T0 - 30 * HOUR, 1.0)
    _started(data_root, monkeypatch, T0 - 1 * HOUR, 5.0, task_id="c-root-review", category="review")
    window = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert window["status"] == "exhausted" and window["settled_usd"] == pytest.approx(5.0)
    # Its own 24 h would end at T0 + 23 h; the root stops being discovered after T0 - 30 h + 48 h.
    assert window["room_after"] == _iso(T0 + 18 * HOUR)
    _frees_exactly_after(data_root, T0 + 18 * HOUR)


def test_rows_leaving_together_and_the_reducers_rounding_decide_like_the_window(data_root, monkeypatch):
    # Known spend is the reducer's six-decimal total: three $0.0000004 rows count as $0.000001, two of them too.
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "0.000001")
    _wake(data_root, monkeypatch, T0 - 23 * HOUR, 0.0000004)
    _wake(data_root, monkeypatch, T0 - 23 * HOUR, 0.0000004, task_id="wake-tied")
    _wake(data_root, monkeypatch, T0 - 22 * HOUR, 0.0000004, task_id="wake-3")
    window = allowance.allowance_window(data_root, now=T0, forecast=True)
    assert window["status"] == "exhausted"
    # The two tied rows leave together at T0 + 1 h: $0.0000004 left rounds to $0.00 (a float sum would say the
    # first single row's exit already freed room; the reducer's own total never passes through that state).
    assert window["room_after"] == _iso(T0 + HOUR)
    _frees_exactly_after(data_root, T0 + HOUR)


@pytest.mark.parametrize("case", ["available", "zero", "degraded", "admission"])
def test_the_forecast_is_withheld_where_it_would_not_be_true(data_root, monkeypatch, case):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", {"available": "20", "zero": "0"}.get(case, "1"))
    _wake(data_root, monkeypatch, T0 - 2 * HOUR, 1.5)
    if case == "degraded":
        monkeypatch.setattr(usage_store, "integrity_degraded", lambda _root: True)
    window = allowance.allowance_window(data_root, now=T0, forecast=case != "admission")
    if case == "admission":  # an admission's read is unchanged: no forecast, no horizon query
        assert "room_after" not in window and "window_changes_at" not in window
        return
    assert window["room_after"] is None
    assert window["window_changes_at"] == T0 + 22 * HOUR  # the cache's end stays known
    assert window["status"] == ("available" if case == "available" else "exhausted")


def test_open_rows_are_counted_apart_from_unpriced_ones(data_root, monkeypatch):
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    _wake(data_root, monkeypatch, T0 - 3 * HOUR, 1.0)
    _at(monkeypatch, T0 - HOUR)
    sent = ua.reserve_attempt(_request(data_root, reservation_usd=4.0, task_id="wake-1", root_task_id="wake-1",
                                       category="consciousness"))
    ua.mark_dispatched(sent)
    _subscription(data_root, monkeypatch, T0 - HOUR, session="sess-unknown", spend=None)
    window = allowance.allowance_window(data_root, now=T0)
    # The call in flight can still settle (open, its bound known); the session ended without a price (unknown, closed).
    assert window["accounting_open_rows"] == 1 and window["unknown_unmetered"] == 1 and window["non_final_rows"] == 2
    assert window["settled_usd"] == pytest.approx(1.0)


# --- resume decision: single coherent snapshot & explicit root ---------------------------------


def test_resume_decision_reads_one_coherent_snapshot_and_separates_live_wallet(data_root, monkeypatch):
    """Tree/group spend, hard caps, global wallet and the 24 h window come from ONE usage-store read.
    A positive narrower global wallet narrows ``available_now_usd`` without freezing the durable allowance."""
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.task_results import write_task_result

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "12")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    meta = wake_task_metadata("act", "test", root_cost_ceiling_usd=3.5, root_cost_ceiling_source="allowance")
    own_group = {"billing_group_id": "wake-1", "billing_group_limit_usd": 20.0,
                 "billing_group_limit_source": "initial_task_admission"}
    write_task_result(data_root, "wake-1", "running", root_task_id="wake-1", metadata=meta, billing_group=own_group)
    write_task_result(data_root, "wake-2", "running", root_task_id="wake-2")
    _wake(data_root, monkeypatch, T0 - 3 * HOUR, 2.0, task_id="wake-1")
    _at(monkeypatch, T0 - 2 * HOUR)
    _settle(data_root, cost=1.5, cost_final=True, task_id="wake-1-helper", root_task_id="wake-1", category="subagent")
    _wake(data_root, monkeypatch, T0 - 1 * HOUR, 4.0, task_id="wake-2")

    task = {"id": "wake-1", "root_task_id": "wake-1", "metadata": meta}
    pause = {"cost_ceiling": {"state": "active", "ceiling_usd": 3.5, "root_cap_usd": 20.0,
                              "basis": "producer_allowance"}}

    read_flags: list[bool] = []
    hold_calls = 0
    real_read = usage_store.read
    real_hold = usage_store.hold

    def spy_read(root, *, allow_stale=False):
        read_flags.append(bool(allow_stale))
        return real_read(root, allow_stale=allow_stale)

    def spy_hold(*args, **kwargs):
        nonlocal hold_calls
        hold_calls += 1
        return real_hold(*args, **kwargs)

    monkeypatch.setattr(usage_store, "read", spy_read)
    monkeypatch.setattr(usage_store, "hold", spy_hold)

    strict = allowance.allowance_resume_decision(data_root, task, pause, now=T0)
    assert strict == {"additional_usd": pytest.approx(4.5), "ceiling_usd": pytest.approx(8.0),
                      "available_now_usd": pytest.approx(4.5), "source": "allowance", "window_limit_usd": 12.0}
    assert read_flags == [False] and hold_calls == 1

    # Display consumer uses the same coherent snapshot with allow_stale=True and no external window.
    display = allowance.allowance_resume_decision(data_root, task, pause, now=T0, allow_stale=True)
    assert display == strict
    assert read_flags == [False, True] and hold_calls == 2

    # Positive narrower global wallet narrows available_now_usd without freezing durable allowance/ceiling.
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    narrowed = allowance.allowance_resume_decision(data_root, task, pause, now=T0)
    assert narrowed == {"additional_usd": pytest.approx(4.5), "ceiling_usd": pytest.approx(8.0),
                        "available_now_usd": pytest.approx(2.5), "source": "allowance", "window_limit_usd": 12.0}
    # Topping up the live wallet restores available_now_usd without re-issuing the durable ceiling.
    monkeypatch.setenv("TOTAL_BUDGET", "50")
    assert allowance.allowance_resume_decision(data_root, task, pause, now=T0) == strict
    # Zero global wallet still refuses budget_still_exhausted; unreadable store refuses unknown.
    monkeypatch.setenv("TOTAL_BUDGET", "7.5")
    assert allowance.allowance_resume_decision(data_root, task, pause, now=T0) == {"error": "budget_still_exhausted"}
    monkeypatch.setattr(usage_store, "read", lambda *_a, **_k: (_ for _ in ()).throw(OSError("temporarily unreadable")))
    assert allowance.allowance_resume_decision(data_root, task, pause, now=T0) == {
        "error": "consciousness_allowance_unknown",
    }


@pytest.mark.parametrize("capped", [False, True], ids=["no-live-cap", "raised-cap-with-wallet"])
def test_resume_decision_counts_explicit_root_once_even_past_discovery_horizon(data_root, monkeypatch, capped):
    """Through ``allowance_resume_decision``, a long wake past 48 h still counts its fresh 24 h helper
    spend once, and a fresh wake already within 48 h is never double-counted."""
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_admission import set_work_cap

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "15")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    meta_long = wake_task_metadata("act", "test", root_cost_ceiling_usd=7.0, root_cost_ceiling_source="allowance")
    meta_fresh = wake_task_metadata("act", "test", root_cost_ceiling_usd=5.0, root_cost_ceiling_source="allowance")
    group = {"billing_group_id": "wake-long", "billing_group_limit_usd": 8.0,
             "billing_group_limit_source": "initial_task_admission", "billing_group_limit_revision": "2026-01-01"}
    billing = {"billing_group": group} if capped else {}
    write_task_result(data_root, "wake-long", "running", root_task_id="wake-long", metadata=meta_long, **billing)
    write_task_result(data_root, "wake-fresh", "running", root_task_id="wake-fresh", metadata=meta_fresh)

    scope = ua.UsageScope(drive_root=data_root, task_id="wake-long", root_task_id="wake-long", **group)
    with ua.usage_scope(scope) if capped else nullcontext():
        # Only the helper is in the window; neither row can discover the aged root.
        _wake(data_root, monkeypatch, T0 - 60 * HOUR, 1.0, task_id="wake-long")
        _at(monkeypatch, T0 - 2 * HOUR)
        _settle(data_root, cost=6.0, cost_final=True, task_id="wake-long-helper", root_task_id="wake-long",
                category="subagent")
    # Another wake within 48 h (discovered normally).
    _wake(data_root, monkeypatch, T0 - 1 * HOUR, 5.0, task_id="wake-fresh")

    task_long = {"id": "wake-long", "root_task_id": "wake-long", "metadata": meta_long}
    pause_long = {"cost_ceiling": {"state": "active", "ceiling_usd": 7.0, "root_cap_usd": 8.0 if capped else 30.0,
                                   "basis": "producer_allowance"}}
    dec_long = allowance.allowance_resume_decision(data_root, task_long, pause_long, now=T0)
    if capped:
        # The $8 live cap binds before a raise even though the $11 window leaves $4.
        assert dec_long == {"additional_usd": 1.0, "ceiling_usd": 8.0, "available_now_usd": 1.0,
                            "source": "per_task_cap", "window_limit_usd": 15.0}
    else:
        # No live cap: $7 lifetime spend, $11 in the window, so $4 of allowance binds.
        assert dec_long == {"additional_usd": pytest.approx(4.0), "ceiling_usd": pytest.approx(11.0),
                            "available_now_usd": pytest.approx(4.0), "source": "allowance", "window_limit_usd": 15.0}

    # Resume for the fresh wake: already discovered within 48 h, counted once (window = $5, room = $10).
    pause_fresh = {"cost_ceiling": {"state": "active", "ceiling_usd": 5.0, "root_cap_usd": 30.0,
                                    "basis": "producer_allowance"}}
    dec_fresh = allowance.allowance_resume_decision(
        data_root, {"id": "wake-fresh", "root_task_id": "wake-fresh", "metadata": meta_fresh}, pause_fresh, now=T0)
    assert dec_fresh == {"additional_usd": pytest.approx(10.0), "ceiling_usd": pytest.approx(15.0),
                         "available_now_usd": pytest.approx(10.0), "source": "allowance", "window_limit_usd": 15.0}

    if not capped:
        return
    raised = set_work_cap(data_root, task_long, "wake-long", limit_usd=11.0,
                          by={"actor": "ouroboros", "task_id": "main-a", "text": "let it finish"},
                          basis={"kind": "owner_words", "source": {"ts": "2026-01-01T00:00:00Z"}})
    assert raised["ok"], raised
    monkeypatch.setenv("TOTAL_BUDGET", "13")
    # The fresh $6 under the aged root is what makes both limits tie. The wallet only narrows today's grant.
    assert allowance.allowance_resume_decision(data_root, task_long, pause_long, now=T0) == {
        "additional_usd": 4.0, "ceiling_usd": 11.0, "available_now_usd": 1.0,
        "source": "both", "window_limit_usd": 15.0,
    }


def test_resume_decision_honors_a_lawful_cap_raise(data_root, monkeypatch):
    """The pause's saved root cap is the cap as it stood at pause time, not an independent limit:
    after a lawful raise the wake's resume room follows the raised cap instead of freezing at the
    saved number. An unreadable live cap still falls back to the pause's own saved fence."""
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_admission import set_work_cap

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    meta = wake_task_metadata("act", "test", root_cost_ceiling_usd=7.0, root_cost_ceiling_source="allowance")
    own_group = {"billing_group_id": "wake-raise", "billing_group_limit_usd": 10.0,
                 "billing_group_limit_source": "initial_task_admission",
                 "billing_group_limit_revision": "2026-01-01"}
    write_task_result(data_root, "wake-raise", "running", root_task_id="wake-raise",
                     metadata=meta, billing_group=own_group)
    # Spend under the work's own published group, so the ledger carries the same binding the
    # task record pins — the raise amends a binding the money reads agree on.
    with ua.usage_scope(ua.UsageScope(drive_root=data_root, task_id="wake-raise", root_task_id="wake-raise",
                                      source="test", **own_group)):
        _wake(data_root, monkeypatch, T0 - HOUR, 10.0, task_id="wake-raise")  # the $10 cap is used up
    task = {"id": "wake-raise", "root_task_id": "wake-raise", "metadata": meta}
    pause = {"cost_ceiling": {"state": "active", "ceiling_usd": 7.0, "root_cap_usd": 10.0,
                              "basis": "producer_allowance"}}
    # The daily window still has $10 of $20; the exhausted cap is the work's own amendable cap.
    assert allowance.allowance_resume_decision(data_root, task, pause, now=T0) == {
        "error": "root_hard_cap_exhausted"}
    raised = set_work_cap(data_root, task, "wake-raise", limit_usd=15.0,
                          by={"actor": "ouroboros", "task_id": "main-a", "text": "let it finish"},
                          basis={"kind": "owner_words", "source": {"ts": "2026-01-01T00:00:00Z"}})
    assert raised["ok"], raised
    decided = allowance.allowance_resume_decision(data_root, task, pause, now=T0)
    assert decided == {"additional_usd": pytest.approx(5.0), "ceiling_usd": pytest.approx(15.0),
                       "available_now_usd": pytest.approx(5.0), "source": "per_task_cap",
                       "window_limit_usd": 20.0}


def test_resume_decision_uses_billing_group_basis_coherently(data_root, monkeypatch):
    """When a wake shares a billing group, spent, hard room and cumulative ceiling share the
    billing-group basis that loop_budget enforces."""
    from ouroboros.consciousness_wake import wake_task_metadata
    from ouroboros.task_results import write_task_result

    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "20")
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    group = {"billing_group_id": "group-origin", "billing_group_limit_usd": 12.0,
             "billing_group_limit_source": "initial_task_admission"}
    meta = wake_task_metadata("act", "test", root_cost_ceiling_usd=7.0, root_cost_ceiling_source="allowance")
    write_task_result(data_root, "group-origin", "completed", root_task_id="group-origin", billing_group=group)
    write_task_result(data_root, "wake-grp", "running", root_task_id="wake-grp", metadata=meta, billing_group=group)

    _at(monkeypatch, T0 - 3 * HOUR)
    with ua.usage_scope(ua.UsageScope(
        drive_root=data_root, task_id="group-origin", root_task_id="group-origin",
        billing_group_id="group-origin", billing_group_limit_usd=12.0,
        billing_group_limit_source="initial_task_admission",
    )):
        _settle(data_root, cost=5.0, cost_final=True, task_id="group-origin", root_task_id="group-origin",
                category="task")
    _at(monkeypatch, T0 - 1 * HOUR)
    with ua.usage_scope(ua.UsageScope(
        drive_root=data_root, task_id="wake-grp", root_task_id="wake-grp",
        billing_group_id="group-origin", billing_group_limit_usd=12.0,
        billing_group_limit_source="initial_task_admission",
    )):
        _settle(data_root, cost=2.0, cost_final=True, task_id="wake-grp", root_task_id="wake-grp",
                category="consciousness")

    pause = {"cost_ceiling": {"state": "active", "ceiling_usd": 7.0, "root_cap_usd": 12.0,
                              "basis": "producer_allowance"}}
    dec = allowance.allowance_resume_decision(
        data_root, {"id": "wake-grp", "root_task_id": "wake-grp", "metadata": meta}, pause, now=T0)
    # Group spent = $7 ($5 origin + $2 wake), group cap = $12 -> hard room = $5, ceiling = $12.
    assert dec == {"additional_usd": pytest.approx(5.0), "ceiling_usd": pytest.approx(12.0),
                   "available_now_usd": pytest.approx(5.0), "source": "per_task_cap", "window_limit_usd": 20.0}

    # Matching daily room ($5) and hard room ($5) stays source="both" even under a tighter live wallet ($2).
    monkeypatch.setenv("OUROBOROS_CONSCIOUSNESS_DAILY_USD", "7")
    monkeypatch.setenv("TOTAL_BUDGET", "9")
    both = allowance.allowance_resume_decision(
        data_root, {"id": "wake-grp", "root_task_id": "wake-grp", "metadata": meta}, pause, now=T0)
    assert both == {"additional_usd": pytest.approx(5.0), "ceiling_usd": pytest.approx(12.0),
                    "available_now_usd": pytest.approx(2.0), "source": "both", "window_limit_usd": 7.0}

    monkeypatch.setattr(usage_store, "integrity_degraded", lambda _root: True)
    assert allowance.allowance_resume_decision(
        data_root, {"id": "wake-grp", "root_task_id": "wake-grp", "metadata": meta}, pause, now=T0,
    ) == {"error": "consciousness_allowance_unknown"}

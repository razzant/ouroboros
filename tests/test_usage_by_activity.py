"""Behavior of the offline report against the runtime's Usage Store schema."""

import json
import sqlite3
from collections import Counter
from contextlib import closing

from devtools import usage_by_activity
from ouroboros import usage_store


WINDOW = ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-02T00:00:00+00:00"]
START = "2026-12-01T00:00:00+00:00"
END = "2026-12-02T00:00:00+00:00"


def make_snapshot(path):
    rows = [
        dict(attempt_id="first", category="task", prompt_tokens=10, cached_tokens=2,
             cache_write_tokens=3, completion_tokens=4),
        dict(attempt_id="equal-counters", category="task", prompt_tokens=10, cached_tokens=2,
             cache_write_tokens=3, completion_tokens=4),
        dict(attempt_id="extraction", category="commit_review_review", source="review_substrate.extraction",
             review_slot_id="private-slot", prompt_tokens=4, cached_tokens=0, cache_write_tokens=0,
             completion_tokens=0, ts="2026-12-01T01:00:00+01:00"),
        dict(attempt_id="review-run", kind="subscription_session", category="commit_review_review",
             provider="claudexor:synthetic", subscription_route="claudexor:synthetic",
             review_slot_id="private-slot", prompt_tokens=30, cached_tokens=10, cache_write_tokens=5,
             completion_tokens=8, harness_tokens={"prompt_tokens": 30, "cached_tokens": 10},
             attempt_execution=[{"prompt_tokens": 30, "completion_tokens": 8}]),
        dict(attempt_id="old-run", kind="subscription_session", category="subagent", parent_task_id="private-task",
             prompt_tokens=90, cached_tokens=17, completion_tokens=2),
        dict(attempt_id="open", state="dispatched", category="task", parent_task_id="private-task"),
        dict(attempt_id="wake", category="consciousness", consciousness_cause="place:private-place",
             prompt_tokens=10, cached_tokens=None, cache_write_tokens=2, completion_tokens=True),
        dict(attempt_id="bad-split", prompt_tokens=5, cached_tokens=6, cache_write_tokens=1, completion_tokens=-1),
        dict(attempt_id="bad-write", prompt_tokens=10, cached_tokens=2, cache_write_tokens_invalid=True),
        dict(attempt_id="outside", ts=END, completion_tokens=999),
        dict(attempt_id="reserved", state="reserved", completion_tokens=999),
        dict(attempt_id="unmetered", kind="external_unmetered", completion_tokens=999),
        dict(attempt_id="missing-time", ts=None, completion_tokens=999),
        dict(attempt_id="invalid-time", ts="2026-12-01", completion_tokens=999),
    ]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(usage_store._SCHEMA)
        conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(usage_store.SCHEMA_VERSION),))
        for seq, fields in enumerate(rows, 1):
            row = {"kind": "attempt", "state": "settled", "ts": START, "seq": seq, **fields}
            if row["attempt_id"] == "review-run":
                # The real writer materializes summary and one-shot rows for the same
                # session. Replaying the run with a different disclosure reuses it.
                txn = usage_store.Txn(conn, path.parent, write=True)
                txn.set_meta("publication_marker", [0, seq - 1])
                stored = txn.write(row)
                assert txn.recorded_one_shot({**row, "completion_tokens": 999}) == stored
                continue
            columns = usage_store._encode(row)
            columns.update(usage_store._derived(row, None, 1, seq))
            usage_store._insert_attempt(conn, columns)
        # A later receipt changes the same current row. It is not a second call.
        conn.execute("UPDATE attempts SET completion_tokens=7, seq=99, revision=2 WHERE attempt_id='first'")


def test_report_one_current_row_per_attempt_and_session(tmp_path, capsys):
    snapshot = tmp_path / "usage #%.sqlite"
    make_snapshot(snapshot)
    before = snapshot.read_bytes()
    mtime = snapshot.stat().st_mtime_ns

    assert usage_by_activity.main(["--snapshot", str(snapshot), *WINDOW]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)

    assert result["window"] == {"field": "attempts.ts_last", "since_inclusive": START, "until_exclusive": END}
    assert result["unassignable_timestamps_in_snapshot"] == {"missing": 1, "invalid": 1}
    assert result["excluded_in_window"] == {"other_kind": 1, "other_state": 1}
    assert result["total"]["rows"] == 9
    assert result["total"]["legacy_session_input_rows"] == 1
    assert result["total"]["tokens"] == {
        "input": dict(tokens=79, reported_rows=7, missing_rows=2, invalid_rows=0),
        "cached_input": dict(tokens=16, reported_rows=5, missing_rows=3, invalid_rows=1),
        "cache_write_input": dict(tokens=13, reported_rows=5, missing_rows=2, invalid_rows=2),
        "output": dict(tokens=21, reported_rows=5, missing_rows=2, invalid_rows=2),
        "uncached_input": dict(tokens=29, reported_rows=4, missing_rows=3, invalid_rows=2),
    }
    groups = result["groups"]
    review = [group for group in groups if group["review_attribution_recorded"]]
    assert [(group["kind"], group["source"], group["tokens"]["output"]["tokens"]) for group in review] == [
        ("attempt", "review_substrate.extraction", 0), ("subscription_session", None, 8)
    ]
    helper = next(group for group in groups if group["category"] == "subagent")
    assert helper["parent_task_recorded"] and helper["tokens"]["input"]["tokens"] is None
    wake = next(group for group in groups if group["category"] == "consciousness")
    assert wake["consciousness_cause"] == "place"
    assert "private-" not in output
    assert snapshot.read_bytes() == before
    assert snapshot.stat().st_mtime_ns == mtime
    assert list(tmp_path.iterdir()) == [snapshot]


def store_rows(path, rows):
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.row_factory = sqlite3.Row
        conn.executescript(usage_store._SCHEMA)
        conn.execute("INSERT INTO meta VALUES ('schema_version', ?)", (str(usage_store.SCHEMA_VERSION),))
        for seq, fields in enumerate(rows, 1):
            row = {"kind": "attempt", "state": "settled", "seq": seq, **fields}
            columns = usage_store._encode(row)
            columns.update(usage_store._derived(row, None, 1, seq))
            usage_store._insert_attempt(conn, columns)


def test_legacy_consciousness_origin_infers_only_from_linked_root_evidence(tmp_path, capsys):
    snapshot = tmp_path / "usage.sqlite"
    since, until = "2026-10-20T00:00:00Z", "2026-10-21T00:00:00Z"
    earlier = "2026-10-19T23:00:00Z"
    children = [
        ("legacy-session", "private-started", "subagent", "subscription_session", None),
        ("plan", "private-started", "plan_review", "attempt", None),
        ("plan", "private-ordinary", "plan_review", "attempt", None),
        ("binding-wins", "private-bound", "plan_review", "attempt", None),
        ("explicit-wins", "private-bound", "plan_review", "attempt", "place:private-row-place"),
        ("root-stamp", "private-stamped", "plan_review", "attempt", None),
        ("missing-root", "private-missing", "plan_review", "attempt", None),
        ("missing-link", None, "plan_review", "attempt", None),
        ("binding-only", "private-bound-no-root", "plan_review", "attempt", None),
        ("unknown-binding", "private-unknown-binding", "plan_review", "attempt", None),
    ]
    store_rows(snapshot, [
        # A child can appear first in an import. Its category is not the root's.
        dict(attempt_id=f"private-child-{n}", task_id=f"private-helper-{n}", root_task_id=root,
             parent_task_id="private-started", source=label, category=category, kind=kind,
             ts=since, completion_tokens=n, **({"consciousness_cause": cause} if cause else {}))
        for n, (label, root, category, kind, cause) in enumerate(children, 1)
    ] + [
        dict(attempt_id=root, task_id=root, root_task_id=root, category=category, ts=earlier,
             completion_tokens=999, **({"consciousness_cause": cause} if cause else {}))
        for root, category, cause in (
            ("private-started", "consciousness_task", None),
            ("private-ordinary", "task", None),
            ("private-bound", "consciousness_task", None),
            ("private-stamped", "consciousness", "place:private-root-place"),
            ("private-unknown-binding", "consciousness_task", None),
        )
    ] + [
        dict(attempt_id="private-sibling", task_id="private-sibling", root_task_id="private-missing",
             category="consciousness", ts=earlier),
    ])
    with closing(sqlite3.connect(snapshot)) as conn, conn:
        conn.executemany("INSERT INTO bindings VALUES ('consciousness', ?, ?)", [
            ("private-bound", '{"cause":"own"}'),
            ("private-bound-no-root", '{"cause":"place:private-binding-place"}'),
            ("private-unknown-binding", '{"cause":"unrecognized"}'),
        ])

    assert usage_by_activity.main(["--snapshot", str(snapshot), "--since", since, "--until", until]) == 0
    output = capsys.readouterr().out
    result = json.loads(output)
    keys = ("consciousness_cause", "inferred_consciousness_cause", "consciousness_cause_basis")
    unknown = (None, None, "unknown")
    assert Counter((group["source"], *(group[key] for key in keys)) for group in result["groups"]) == Counter([
        ("legacy-session", None, "started", "root_category"),
        ("plan", None, "started", "root_category"),
        ("plan", *unknown),
        ("binding-wins", None, "own", "root_binding"),
        ("explicit-wins", "place", None, "recorded"),
        ("root-stamp", None, "place", "root_recorded"),
        ("missing-root", *unknown),
        ("missing-link", *unknown),
        ("binding-only", None, "place", "root_binding"),
        ("unknown-binding", *unknown),
    ])
    assert result["total"]["rows"] == len(children) == sum(group["rows"] for group in result["groups"])
    assert result["total"]["tokens"]["output"]["tokens"] == 55
    assert sum(group["tokens"]["output"]["tokens"] for group in result["groups"]) == 55
    assert "private-" not in output


def test_session_input_generations_in_adjacent_utc_windows(tmp_path, capsys):
    snapshot = tmp_path / "usage.sqlite"
    harness_columns = dict(prompt_tokens=596, cached_tokens=146, completion_tokens=9)
    store_rows(snapshot, [
        # Before 2026-10-28 a settled session kept the harness's own counters in
        # the typed columns and the whole-input split in ``extra``.
        dict(attempt_id="split", kind="subscription_session", category="subagent", **harness_columns,
             ts="2026-12-01T23:59:59+01:00",
             input_token_usage={"total_tokens": 1000, "cache_read_tokens": 900, "cache_write_tokens": 50}),
        dict(attempt_id="split-unknown-part", kind="subscription_session", category="subagent",
             prompt_tokens=596, cached_tokens=146, completion_tokens=4,
             ts="2026-12-01T12:00:00+00:00",
             input_token_usage={"total_tokens": 800, "cache_read_tokens": None, "cache_write_tokens": 40}),
        dict(attempt_id="split-partial-object", kind="subscription_session", category="subagent", **harness_columns,
             ts="2026-12-01T12:00:00+00:00", input_token_usage={"total_tokens": 800, "cache_read_tokens": 1}),
        dict(attempt_id="split-bool", kind="subscription_session", category="subagent", **harness_columns,
             ts="2026-12-01T12:00:00+00:00",
             input_token_usage={"total_tokens": 800, "cache_read_tokens": True, "cache_write_tokens": 40}),
        dict(attempt_id="no-split", kind="subscription_session", category="subagent", prompt_tokens=596,
             cached_tokens=146, completion_tokens=2, ts="2026-12-01T12:00:00+00:00"),
        dict(attempt_id="empty-kind", kind="", category="task", prompt_tokens=3, cached_tokens=0,
             cache_write_tokens=0, completion_tokens=1, ts=START),
        # This offset places the current writer's session at exactly midnight UTC.
        dict(attempt_id="current", kind="subscription_session", category="subagent", prompt_tokens=100,
             cached_tokens=60, cache_write_tokens=5, completion_tokens=7, ts="2026-12-01T23:30:00-00:30",
             harness_tokens={"prompt_tokens": 40, "cached_tokens": 60}),
    ])

    first = ["--snapshot", str(snapshot), "--since", START, "--until", END]
    assert usage_by_activity.main([*first[:-1], "2026-12-03T00:00:00+00:00"]) == 0
    both = json.loads(capsys.readouterr().out)
    assert both["total"]["rows"] == 7
    assert both["total"]["legacy_session_input_rows"] == 1
    assert both["total"]["session_split_rows"] == 4
    assert both["total"]["tokens"]["input"]["tokens"] == 1903

    assert usage_by_activity.main(first) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total"]["rows"] == 6
    assert result["total"]["legacy_session_input_rows"] == 1
    assert result["total"]["session_split_rows"] == 4
    # The harness's uncached rest (596) never stands in for the whole input.
    assert result["total"]["tokens"] == {
        "input": dict(tokens=1803, reported_rows=3, missing_rows=1, invalid_rows=2),
        "cached_input": dict(tokens=900, reported_rows=2, missing_rows=2, invalid_rows=2),
        "cache_write_input": dict(tokens=90, reported_rows=3, missing_rows=1, invalid_rows=2),
        "output": dict(tokens=34, reported_rows=6, missing_rows=0, invalid_rows=0),
        "uncached_input": dict(tokens=53, reported_rows=2, missing_rows=2, invalid_rows=2),
    }
    split = next(group for group in result["groups"] if group["kind"] == "subscription_session")
    assert (split["tokens"]["input"]["tokens"], split["session_split_rows"]) == (1800, 4)
    assert "596" not in json.dumps(result["total"])
    assert usage_by_activity.main([*first[:2], "--since", END, "--until", "2026-12-03T00:00:00+00:00"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["total"]["rows"] == 1
    assert second["total"]["session_split_rows"] == 0
    assert second["total"]["tokens"]["input"] == dict(tokens=100, reported_rows=1, missing_rows=0, invalid_rows=0)


def test_undated_imports_and_folded_groups_do_not_belong_to_a_window(tmp_path, capsys):
    snapshot = tmp_path / "usage.sqlite"
    # The pre-ledger importer stamps all three kinds; the JSONL compactor
    # stamps its own groups later. Neither stamp is a call timestamp.
    store_rows(snapshot, [
        dict(attempt_id="legacy-row", kind="legacy_usage", source="legacy_llm_usage",
             legacy_line=1, ts=END, prompt_tokens=999),
        dict(attempt_id="legacy-count", kind="legacy_metadata", state="unresolved",
             source="legacy_state_call_delta", ambiguous_call_count=5, ts=END),
        dict(attempt_id="legacy-cash", kind="legacy_delta", source="legacy_state_delta",
             cost_usd=0.1, ts=END),
        dict(attempt_id="folded-row", kind="usage_baseline_group", baseline_id="baseline-fixture",
             folded_attempt_count=7, ts="2026-12-03T00:00:00+00:00", prompt_tokens=999),
        dict(attempt_id="live-row", ts=START, prompt_tokens=13),
    ])
    a = ["--snapshot", str(snapshot), "--since"]
    key = "undated_usage_may_overlap_window"

    assert usage_by_activity.main([*a, START, "--until", END]) == 0
    early = json.loads(capsys.readouterr().out)
    assert early[key] == {"rows_by_kind": {"usage_baseline_group": 1, "legacy_usage": 1,
                                          "legacy_metadata": 1, "legacy_delta": 1},
                          "folded_attempt_weight": 7}
    assert early["total"]["rows"] == 1 and early["total"]["tokens"]["input"]["tokens"] == 13

    assert usage_by_activity.main([*a, END, "--until", "2026-12-04T00:00:00+00:00"]) == 0
    crossing = json.loads(capsys.readouterr().out)
    assert crossing[key] == {"rows_by_kind": {"usage_baseline_group": 1, "legacy_usage": 0,
                                             "legacy_metadata": 0, "legacy_delta": 0},
                             "folded_attempt_weight": 7}
    assert crossing["total"]["rows"] == 0 and crossing["total"]["tokens"]["input"]["tokens"] is None
    assert crossing["excluded_in_window"] == {"other_kind": 0, "other_state": 0}

    assert usage_by_activity.main([*a, "2026-12-03T00:00:00+00:00", "--until", "2026-12-04T00:00:00+00:00"]) == 0
    late = json.loads(capsys.readouterr().out)
    assert list(late[key]["rows_by_kind"].values()) == [0, 0, 0, 0]
    assert late[key]["folded_attempt_weight"] == 0


def test_report_discloses_import_quarantine_without_changing_window_totals(tmp_path):
    snapshot = tmp_path / "usage.sqlite"
    store_rows(snapshot, [dict(attempt_id="kept", ts=START, prompt_tokens=13)])
    start, end = map(usage_by_activity.utc_instant, (START, END))
    later = usage_by_activity.utc_instant("2026-12-03T00:00:00Z")
    windows = [(start, end), (end, later)]
    key = "import_quarantine_present"
    baseline = [usage_by_activity.report(snapshot, *window) for window in windows]
    assert all(report.pop(key) is None for report in baseline)
    assert [report["total"]["tokens"]["input"]["tokens"] for report in baseline] == [13, None]

    for payload, expected in (
        ('{"quarantine_present":true,"source":{"path":"private-path"}}', True),
        ('{"quarantine_present":false}', False),
        ('{"quarantine_present":"false"}', None),
        ('{"status":"completed"}', None),
        ('{"quarantine_present":', None),
    ):
        with closing(sqlite3.connect(snapshot)) as conn, conn:
            conn.execute("INSERT OR REPLACE INTO meta VALUES ('import', ?)", (payload,))
        for window, unchanged in zip(windows, baseline):
            report = usage_by_activity.report(snapshot, *window)
            assert report.pop(key) is expected
            assert report == unchanged


def test_cli_rejects_submicrosecond_bounds_without_truncating(tmp_path, capsys):
    import pytest

    snapshot = tmp_path / "usage.sqlite"
    make_snapshot(snapshot)
    args = ["--snapshot", str(snapshot)]
    for since, until, flag in (
        ("2026-12-01T00:00:00.000000001Z", END, "--since"),
        (START, "2026-12-02T00:00:00.0000000+00:00", "--until"),
        (START, "2026-12-02T01:00:00+01:00:00.5000001", "--until"),
    ):
        with pytest.raises(SystemExit) as bad_bound:
            usage_by_activity.main([*args, "--since", since, "--until", until])
        assert bad_bound.value.code == 2
        output = capsys.readouterr()
        assert output.out == ""
        assert f"{flag} supports at most six fractional digits" in output.err

    assert usage_by_activity.main([
        *args, "--since", "2026-12-01T01:00:00.000001+01:00", "--until", END,
    ]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["window"]["since_inclusive"] == "2026-12-01T00:00:00.000001+00:00"
    assert result["total"]["rows"] == 0


def test_fractional_clock_and_offset_preserve_microseconds():
    from datetime import datetime, timezone

    import pytest

    parse = usage_by_activity.utc_instant
    for width in range(1, 7):
        digits = "543219"[:width]
        microseconds = int(digits.ljust(6, "0"))
        assert parse(f"2026-12-02T01:00:00.{digits}+01:00") == datetime(
            2026, 12, 2, microsecond=microseconds, tzinfo=timezone.utc)
    assert parse("2026-12-02T01:00:01.000001+01:00:00.5") == parse(
        "2026-12-02T00:00:00.500001Z")
    assert parse("2026-12-02T00:00:00-00:00:01.5") == parse("2026-12-02T00:00:01.5Z")
    assert parse("2026-12-02T00:00:00.5-00:00:00.0") == parse("2026-12-02T00:00:00.5Z")
    for offset in ("-00:00:00.5", "+00:00:00,000001", "+000000.500000", "-00.500000"):
        with pytest.raises(ValueError, match="offsets smaller than one second"):
            parse("2026-12-02T00:00:00" + offset)


def test_cli_refuses_subsecond_offset_bounds_and_counts_invalid_rows(tmp_path, capsys):
    import pytest

    snapshot = tmp_path / "usage.sqlite"
    bad = "2026-12-01T00:00:00-00:00:00.5"
    store_rows(snapshot, [
        dict(attempt_id="midnight", ts=START, completion_tokens=3),
        dict(attempt_id="subsecond-offset", ts=bad, completion_tokens=999),
    ])
    args = ["--snapshot", str(snapshot)]
    with pytest.raises(SystemExit) as bad_bound:
        usage_by_activity.main([*args, "--since", bad, "--until", END])
    assert bad_bound.value.code == 2
    output = capsys.readouterr()
    assert not output.out and "--since does not support nonzero UTC offsets" in output.err
    assert usage_by_activity.main([*args, *WINDOW]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["total"]["rows"] == 1 and result["total"]["tokens"]["output"]["tokens"] == 3
    assert result["unassignable_timestamps_in_snapshot"] == {"missing": 0, "invalid": 1}


def test_cli_fractional_boundary_matches_equivalent_ledger_instant(tmp_path, capsys):
    snapshot = tmp_path / "usage.sqlite"
    store_rows(snapshot, [
        dict(attempt_id="before-midnight", ts="2026-12-02T00:59:59.9+01:00", completion_tokens=2),
        dict(attempt_id="midnight", ts=END, completion_tokens=3),
        dict(attempt_id="fraction", ts="2026-12-02T00:00:00.500000Z", completion_tokens=5),
        dict(attempt_id="submicrosecond", ts="2026-12-02T00:00:00.5000001Z", completion_tokens=999),
    ])
    args = ["--snapshot", str(snapshot)]
    short = "2026-12-02T01:00:00.5+01:00"
    utc = "2026-12-02T00:00:00.500000+00:00"

    assert usage_by_activity.main([*args, "--since", START, "--until", short]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["window"]["until_exclusive"] == utc
    assert first["total"]["rows"] == 2 and first["total"]["tokens"]["output"]["tokens"] == 5
    assert first["unassignable_timestamps_in_snapshot"] == {"missing": 0, "invalid": 1}

    assert usage_by_activity.main([*args, "--since", short, "--until", "2026-12-03T00:00:00Z"]) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["window"]["since_inclusive"] == utc
    assert second["total"]["rows"] == 1 and second["total"]["tokens"]["output"]["tokens"] == 5


def test_requires_standalone_snapshot_and_valid_window(tmp_path, capsys):
    import pytest

    snapshot = tmp_path / "usage.sqlite"
    args = ["--snapshot", str(snapshot)]
    with pytest.raises(SystemExit) as missing_path:
        usage_by_activity.main([*args, *WINDOW])
    assert missing_path.value.code == 2
    assert list(tmp_path.iterdir()) == []

    make_snapshot(snapshot)
    with pytest.raises(SystemExit) as bad_window:
        usage_by_activity.main([*args, "--since", END, "--until", START])
    assert bad_window.value.code == 2
    assert "earlier" in capsys.readouterr().err

    sidecar = tmp_path / "usage.sqlite-wal"
    sidecar.write_bytes(b"synthetic sidecar")
    with pytest.raises(SystemExit) as incomplete_copy:
        usage_by_activity.main([*args, *WINDOW])
    assert incomplete_copy.value.code == 2
    assert "sidecars" in capsys.readouterr().err
    assert sidecar.read_bytes() == b"synthetic sidecar"

"""Behavior of the offline report against the runtime's Usage Store schema."""

import json
import sqlite3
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
        dict(attempt_id="legacy", kind="legacy_usage", completion_tokens=999),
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

"""Summarize recorded token usage from a standalone offline Usage Store snapshot."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3


TOKEN_COLUMNS = {
    "input": "prompt_tokens",
    "cached_input": "cached_tokens",
    "cache_write_input": "cache_write_tokens",
    "output": "completion_tokens",
}
TOKEN_AXES = (*TOKEN_COLUMNS, "uncached_input")
INVALID = object()
ATTEMPT_STATES = {"dispatched", "settled", "unresolved"}


def utc_instant(value: str) -> datetime:
    try:
        if value.endswith("Z"):
            value = value[:-1] + "+00:00"
        instant = datetime.fromisoformat(value)
        if instant.tzinfo is not None:
            return instant.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        pass
    raise ValueError("use an ISO 8601 timestamp with an explicit UTC offset")


@dataclass
class TokenCount:
    tokens: int | None = None
    reported_rows: int = 0
    missing_rows: int = 0
    invalid_rows: int = 0

    def add(self, value: int | None | object) -> None:
        if type(value) is int:
            self.tokens = (self.tokens or 0) + value
            self.reported_rows += 1
        elif value is None:
            self.missing_rows += 1
        else:
            self.invalid_rows += 1


@dataclass
class Bucket:
    rows: int = 0
    legacy_session_input_rows: int = 0
    tokens: dict[str, TokenCount] = field(
        default_factory=lambda: {axis: TokenCount() for axis in TOKEN_AXES}
    )

    def add(self, counts: dict, legacy_input: bool) -> None:
        self.rows += 1
        self.legacy_session_input_rows += legacy_input
        for axis, value in counts.items():
            self.tokens[axis].add(value)


def token_counts(row: sqlite3.Row, extra: dict, legacy_input: bool) -> dict:
    counts = {}
    explicit_nulls = extra.get("__none__") or ()
    for axis, column in TOKEN_COLUMNS.items():
        value = row[column]
        if value is None and column not in explicit_nulls:
            value = extra.get(column)
        counts[axis] = value if value is None or type(value) is int and value >= 0 else INVALID

    if legacy_input:
        # Older subscription rows held native harness counters with different meanings.
        counts.update(input=None, cached_input=None, cache_write_input=None)
    elif extra.get("cache_write_tokens_invalid"):
        counts["cache_write_input"] = INVALID

    total, cached, written = (counts[name] for name in ("input", "cached_input", "cache_write_input"))
    known_cache = sum(value for value in (cached, written) if type(value) is int)
    if type(total) is int and known_cache > total:
        for axis in ("cached_input", "cache_write_input"):
            if type(counts[axis]) is int:
                counts[axis] = INVALID
        counts["uncached_input"] = INVALID
    elif INVALID in (total, cached, written):
        counts["uncached_input"] = INVALID
    elif None in (total, cached, written):
        counts["uncached_input"] = None
    else:
        counts["uncached_input"] = total - cached - written
    return counts


def activity_key(row: sqlite3.Row, kind: str, extra: dict) -> tuple:
    # Keep the producer's category verbatim. The task, review and wake facts
    # are orthogonal and can coexist on a row.
    cause = extra.get("consciousness_cause")
    if isinstance(cause, str) and cause.startswith("place:") and cause[6:]:
        cause = "place"
    elif cause not in ("own", "started"):
        cause = ""
    return (
        kind, row["category"] or "", row["source"] or "", bool(row["parent_task_id"]),
        any(row[name] for name in ("review_wave_id", "review_slot_id", "review_skill")), cause,
    )


def collect(conn: sqlite3.Connection, since: datetime, until: datetime) -> dict:
    total = Bucket()
    groups = {}
    excluded = Counter()
    timestamps = Counter()
    # A current row appears once by primary key. Other tables contain
    # projections or identity receipts, and nested session telemetry can
    # repeat the session's normalized totals.
    rows = conn.execute("""
        SELECT kind, state, category, source, parent_task_id, review_skill, review_wave_id, review_slot_id,
               ts_last, prompt_tokens, cached_tokens, cache_write_tokens, completion_tokens, extra
          FROM attempts
    """)
    for row in rows:
        stamp = row["ts_last"]
        if stamp is None or stamp == "":
            timestamps["missing"] += 1
            continue
        if not isinstance(stamp, str):
            timestamps["invalid"] += 1
            continue
        try:
            instant = utc_instant(stamp)
        except ValueError:
            timestamps["invalid"] += 1
            continue
        if not since <= instant < until:
            continue

        kind = "attempt" if row["kind"] is None else row["kind"]
        if kind not in ("attempt", "subscription_session"):
            excluded["other_kind"] += 1
            continue
        states = ATTEMPT_STATES if kind == "attempt" else {"settled"}
        if row["state"] not in states:
            excluded["other_state"] += 1
            continue

        extra = json.loads(row["extra"])
        if not isinstance(extra, dict):
            raise ValueError("invalid attempt extra in snapshot")
        legacy_input = kind == "subscription_session" and not (
            "harness_tokens" in extra or "input_token_usage" in extra
        )
        counts = token_counts(row, extra, legacy_input)
        key = activity_key(row, kind, extra)
        if key not in groups:
            groups[key] = Bucket()
        groups[key].add(counts, legacy_input)
        total.add(counts, legacy_input)

    return {
        "window": {"field": "attempts.ts_last", "since_inclusive": since.isoformat(),
                   "until_exclusive": until.isoformat()},
        "excluded_in_window": {key: excluded[key] for key in ("other_kind", "other_state")},
        "unassignable_timestamps_in_snapshot": {key: timestamps[key] for key in ("missing", "invalid")},
        "total": asdict(total),
        "groups": [
            {"kind": kind, "category": category or None, "source": source or None, "parent_task_recorded": parent,
             "review_attribution_recorded": review, "consciousness_cause": cause or None, **asdict(bucket)}
            for (kind, category, source, parent, review, cause), bucket in sorted(groups.items())
        ],
    }


def report(snapshot: Path, since: datetime, until: datetime) -> dict:
    path = snapshot.resolve(strict=True)
    if not path.is_file():
        raise ValueError("provide a standalone copy of usage.sqlite")
    for suffix in ("-wal", "-shm", "-journal"):
        sidecar = path.with_name(path.name + suffix)
        if sidecar.exists() or sidecar.is_symlink():
            raise ValueError("snapshot has SQLite sidecars; provide a standalone copy")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA trusted_schema=OFF")
        version = conn.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if version is None or version[0] != "1":
            raise ValueError("expected Usage Store schema version 1")
        return collect(conn, since, until)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="standalone offline copy of usage.sqlite")
    parser.add_argument("--since", required=True, help="inclusive recorded timestamp (ISO 8601 with offset)")
    parser.add_argument("--until", required=True, help="exclusive recorded timestamp (ISO 8601 with offset)")
    args = parser.parse_args(argv)
    try:
        since, until = utc_instant(args.since), utc_instant(args.until)
        if since >= until:
            raise ValueError("--since must be earlier than --until")
        result = report(args.snapshot, since, until)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

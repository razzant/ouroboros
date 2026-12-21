"""Summarize recorded token usage from a standalone offline Usage Store snapshot."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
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
INPUT_SPLIT_KEYS = ("total_tokens", "cache_read_tokens", "cache_write_tokens")
UNDATED_USAGE_KINDS = ("usage_baseline_group", "legacy_usage", "legacy_metadata", "legacy_delta")
ROOT_CATEGORY_CAUSES = {"consciousness": "own", "consciousness_task": "started"}
UNKNOWN_CAUSE = ("", "unknown")


def utc_instant(value: str, *, label: str = "timestamp") -> datetime:
    # Reject excess precision before newer Pythons can truncate it. Normalize
    # clock and offset fractions for Python 3.10, which requires 3 or 6 digits.
    if re.search(r"[.,][0-9]{7}", value):
        raise ValueError(f"{label} supports at most six fractional digits")
    # fromisoformat treats an offset with zero whole seconds as UTC and loses
    # any nonzero fraction. Refuse that form rather than move the window.
    if re.search(r"[+-]00(?::?00){0,2}[.,][0-9]*[1-9][0-9]*\Z", value):
        raise ValueError(f"{label} does not support nonzero UTC offsets smaller than one second")
    value = re.sub(r"(?<=:[0-9]{2})[.,]([0-9]+)",
                   lambda match: "." + match[1].ljust(6, "0"), value)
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
    session_split_rows: int = 0
    tokens: dict[str, TokenCount] = field(
        default_factory=lambda: {axis: TokenCount() for axis in TOKEN_AXES}
    )

    def add(self, counts: dict, legacy_input: bool, session_split: bool = False) -> None:
        self.rows += 1
        self.legacy_session_input_rows += legacy_input
        self.session_split_rows += session_split
        for axis, value in counts.items():
            self.tokens[axis].add(value)


def session_input_split(extra: dict):
    """The whole valid input split a session row recorded before its typed columns carried it, else None.

    The same rule as the writer's ``_normalized_input_token_usage``: every key, each a
    non-negative integer or unknown. A partial object is never repaired.
    """
    raw = extra.get("input_token_usage")
    if not isinstance(raw, dict) or set(raw) != set(INPUT_SPLIT_KEYS):
        return None
    return {key: raw[key] for key in INPUT_SPLIT_KEYS} if all(
        value is None or type(value) is int and value >= 0 for value in raw.values()) else None


def token_counts(row: sqlite3.Row, extra: dict, legacy_input: bool, session_split=None) -> dict:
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
    elif session_split is INVALID:
        counts.update(input=INVALID, cached_input=INVALID, cache_write_input=INVALID)
    elif session_split is not None:
        # Rows settled before 2026-10-28 kept the harness's own counters in the typed
        # columns; the split kept in ``extra`` is their only whole-input source.
        for axis, key in (("input", "total_tokens"), ("cached_input", "cache_read_tokens"),
                          ("cache_write_input", "cache_write_tokens")):
            counts[axis] = session_split[key]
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


def public_cause(value: object) -> str:
    if isinstance(value, str):
        if value in ("own", "started"):
            return value
        if value.startswith("place:") and value[6:]:
            return "place"
    return ""


def evidence_cause(payload: str, key: str) -> tuple[str, bool]:
    """Read optional root evidence; malformed data is not proof of absence."""
    try:
        value = json.loads(payload)
    except (ValueError, TypeError):
        return "", False
    if not isinstance(value, dict):
        return "", False
    cause = value.get(key)
    return public_cause(cause), cause in (None, "")


def infer_root_cause(conn: sqlite3.Connection, root_id: str) -> tuple[str, str]:
    # usage_origin.root_cause prefers the immutable binding and the first row
    # of the root itself. Do not, for this report, substitute a descendant
    # when no row of the root survived. Evidence can predate the window.
    binding = conn.execute("SELECT binding FROM bindings WHERE scope='consciousness' AND key=?",
                           (root_id,)).fetchone()
    if binding is not None:
        cause, _ = evidence_cause(binding[0], "cause")
        return (cause, "root_binding") if cause else UNKNOWN_CAUSE
    root = conn.execute("SELECT category, extra FROM attempts WHERE task_id=? AND root_task_id=? "
                        "ORDER BY rowid LIMIT 1", (root_id, root_id)).fetchone()
    if root is not None:
        cause, absent = evidence_cause(root["extra"], "consciousness_cause")
        if cause:
            return cause, "root_recorded"
        if absent and (cause := ROOT_CATEGORY_CAUSES.get(root["category"])):
            return cause, "root_category"
    return UNKNOWN_CAUSE


def activity_key(row: sqlite3.Row, kind: str, recorded: str, inferred: str, basis: str) -> tuple:
    # Keep the producer's category verbatim. The task, review and wake facts
    # are orthogonal and can coexist on a row.
    return (
        kind, row["category"] or "", row["source"] or "", bool(row["parent_task_id"]),
        any(row[name] for name in ("review_wave_id", "review_slot_id", "review_skill")),
        recorded, inferred, basis,
    )


def collect(conn: sqlite3.Connection, since: datetime, until: datetime) -> dict:
    total = Bucket()
    groups = {}
    root_evidence = {}
    excluded = Counter()
    timestamps = Counter()
    undated = Counter()
    folded_attempt_weight = 0
    # A current row appears once by primary key. Other tables contain
    # projections or identity receipts, and nested session telemetry can
    # repeat the session's normalized totals.
    rows = conn.execute("""
        SELECT kind, state, category, source, root_task_id, parent_task_id, review_skill, review_wave_id, review_slot_id,
               ts_last, weight, prompt_tokens, cached_tokens, cache_write_tokens, completion_tokens, extra
          FROM attempts
    """)
    for row in rows:
        # The store reads an absent or empty kind as an ordinary attempt.
        kind = row["kind"] or "attempt"
        stamp = row["ts_last"]
        instant = None
        if stamp is None or stamp == "":
            timestamps["missing"] += 1
        elif isinstance(stamp, str):
            try:
                instant = utc_instant(stamp)
            except ValueError:
                timestamps["invalid"] += 1
        else:
            timestamps["invalid"] += 1

        # Compaction and pre-ledger import stamp these rows after the source activity.
        # A bound at or beyond `until` does not rule out earlier activity in the window.
        if kind in UNDATED_USAGE_KINDS:
            if instant is None or since < instant:
                undated[kind] += 1
                if kind == "usage_baseline_group":
                    folded_attempt_weight += row["weight"]
            continue
        if instant is None or not since <= instant < until:
            continue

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
        session_split, legacy_input = None, False
        if kind == "subscription_session" and "harness_tokens" not in extra:
            if "input_token_usage" in extra:
                session_split = session_input_split(extra) or INVALID
            else:
                legacy_input = True
        counts = token_counts(row, extra, legacy_input, session_split)
        raw_cause = extra.get("consciousness_cause")
        recorded = public_cause(raw_cause)
        inferred, basis = ("", "recorded") if recorded else UNKNOWN_CAUSE
        if raw_cause in (None, "") and (root_id := row["root_task_id"]):
            if root_id not in root_evidence:
                root_evidence[root_id] = infer_root_cause(conn, root_id)
            inferred, basis = root_evidence[root_id]
        key = activity_key(row, kind, recorded, inferred, basis)
        if key not in groups:
            groups[key] = Bucket()
        groups[key].add(counts, legacy_input, session_split is not None)
        total.add(counts, legacy_input, session_split is not None)

    return {
        "window": {"field": "attempts.ts_last", "since_inclusive": since.isoformat(),
                   "until_exclusive": until.isoformat()},
        "excluded_in_window": {key: excluded[key] for key in ("other_kind", "other_state")},
        "unassignable_timestamps_in_snapshot": {key: timestamps[key] for key in ("missing", "invalid")},
        "undated_usage_may_overlap_window": {
            "rows_by_kind": {kind: undated[kind] for kind in UNDATED_USAGE_KINDS},
            "folded_attempt_weight": folded_attempt_weight,
        },
        "total": asdict(total),
        "groups": [
            {"kind": kind, "category": category or None, "source": source or None, "parent_task_recorded": parent,
             "review_attribution_recorded": review, "consciousness_cause": recorded or None,
             "inferred_consciousness_cause": inferred or None, "consciousness_cause_basis": basis, **asdict(bucket)}
            for (kind, category, source, parent, review, recorded, inferred, basis), bucket in sorted(groups.items())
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
        row = conn.execute("SELECT value FROM meta WHERE key='import'").fetchone()
        try:
            provenance = json.loads(row[0]) if row is not None else None
        except (ValueError, TypeError):
            provenance = None
        present = provenance.get("quarantine_present") if isinstance(provenance, dict) else None
        return {"import_quarantine_present": present if type(present) is bool else None,
                **collect(conn, since, until)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", required=True, type=Path, help="standalone offline copy of usage.sqlite")
    parser.add_argument("--since", required=True, help="inclusive recorded timestamp (ISO 8601 with offset)")
    parser.add_argument("--until", required=True, help="exclusive recorded timestamp (ISO 8601 with offset)")
    args = parser.parse_args(argv)
    try:
        since = utc_instant(args.since, label="--since")
        until = utc_instant(args.until, label="--until")
        if since >= until:
            raise ValueError("--since must be earlier than --until")
        result = report(args.snapshot, since, until)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Byte accounting for addressed dialogue reads, independent of coordinate spans."""

import json
import sqlite3

# SQLite 3.43+ can size a TEXT column from the record header.
TEXT_BODY_BYTES = "octet_length(body)" if sqlite3.sqlite_version_info >= (3, 43) else "length(CAST(body AS BLOB))"
_TAKE = f"""
WITH RECURSIVE prefix(n, remaining) AS (
    VALUES (0, ?)
    UNION ALL
    SELECT n + 1, remaining - CASE WHEN typeof(body) = 'blob' THEN length ELSE {TEXT_BODY_BYTES} + 1 END
    FROM prefix CROSS JOIN dialogue
    WHERE (remaining > 0 OR n = 0) AND stream = ? AND seq = json_extract(?, '$[' || n || ']')
)
SELECT max(n), min(remaining) FROM prefix
"""


class ReadBudget:
    """Charge current stored JSON bytes plus one newline, including the crossing row.

    Packed progress has its decompressed line size in ``length``. The walk measures
    only the prefix it takes, even if the SQLite fallback must read TEXT to size it.
    """

    def __init__(self, remaining: int, *, reject_at_limit: bool = False):
        self.remaining = remaining
        self.reject_at_limit = reject_at_limit

    def take(self, conn: sqlite3.Connection, stream: str, seqs: list[int]) -> list[int]:
        """Measure selected coordinates in read order inside the caller's body snapshot."""
        for start in range(0, len(seqs), 500):
            batch = seqs[start:start + 500]
            count, self.remaining = conn.execute(_TAKE, (self.remaining, stream, json.dumps(batch))).fetchone()
            if self.remaining <= 0:
                # An oversize delta resets in full. Don't load a potentially huge
                # crossing body just to discard it; the caller checks remaining.
                return [] if self.reject_at_limit else seqs[:start + count]
        return seqs

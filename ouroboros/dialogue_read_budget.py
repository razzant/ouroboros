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
    WHERE remaining > 0 AND stream = ? AND seq = json_extract(?, '$[' || n || ']')
)
SELECT max(n), min(remaining) FROM prefix
"""


class ReadBudget:
    """Charge current stored UTF-8 body bytes plus one newline, including the crossing row.

    Packed progress keeps the decompressed line size in ``length``. The walk
    measures only the prefix it takes, even on SQLite without ``octet_length``.
    """

    def __init__(self, remaining: int):
        self.remaining = remaining

    def take(self, conn: sqlite3.Connection, stream: str, seqs: list[int]) -> list[int]:
        """Measure the selected coordinates in read order in the caller's body snapshot."""
        if not seqs:
            return seqs
        count, self.remaining = conn.execute(_TAKE, (self.remaining, stream, json.dumps(seqs))).fetchone()
        # A missing coordinate is not a byte cut. The reader still owns its gap handling.
        return seqs[:count] if self.remaining <= 0 else seqs


def within_bytes(conn: sqlite3.Connection, stream: str, seqs: list[int], max_bytes: int) -> list[int]:
    """Legacy allowance over allocated spans, independent of the current stored body."""
    lengths: dict[int, int] = {}
    for start in range(0, len(seqs), 900):  # within SQLite's parameter floor
        batch = seqs[start:start + 900]
        lengths.update(conn.execute(f"SELECT seq, length FROM dialogue WHERE stream=? AND seq IN "
                                    f"({','.join('?' * len(batch))})", (stream, *batch)).fetchall())
    total = 0
    for index, seq in enumerate(seqs, 1):
        total += lengths.get(seq, 0)
        if total >= max_bytes:
            return seqs[:index]
    return seqs

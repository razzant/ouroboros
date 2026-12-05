"""The growing service log both readiness-scan suites need.

One witness, two assertions: the executor-side scan that must stop at the bytes
present when it entered, and the user-facing status path where two observers
share one cursor.  The log, its boundary and the one-shot append are written
once here; each suite keeps its own assertions.
"""

from __future__ import annotations

import pathlib

MARKER = b"READY"
HEAD = b"x" * 126
TAIL = b"RE"            # the marker straddles the 128-byte scan boundary
GROWN = b"ADY\n"        # the marker's second half, appended once while the log is read


def write_split_marker_log(path: pathlib.Path) -> pathlib.Path:
    """A log whose READY marker straddles the 128-byte scan boundary."""
    path.write_bytes(HEAD + TAIL)
    return path


def install_growing_log(monkeypatch, log_path: pathlib.Path) -> list:
    """Append the marker's second half once, while the log is being read.

    Returns the list of (offset, length) byte ranges the reads delivered, so a
    suite can witness what was read without ordering the scans.
    """
    reads: list[tuple[int, int]] = []
    grown: list[bool] = []
    original_open = pathlib.Path.open

    class GrowingFile:
        """Reads the log and lands the marker's second half once, while it is read."""

        def __init__(self, handle):
            self._handle = handle
            self._pos = 0

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *args):
            return self._handle.__exit__(*args)

        def seek(self, offset):
            self._pos = offset
            return self._handle.seek(offset)

        def read(self, size=-1):
            if not grown:
                grown.append(True)
                with original_open(log_path, "ab") as out:
                    out.write(GROWN)
            data = self._handle.read(size)
            reads.append((self._pos, len(data)))
            self._pos += len(data)
            return data

    def growing_open(self, *args, **kwargs):
        handle = original_open(self, *args, **kwargs)
        if self == log_path and args and args[0] == "rb":
            return GrowingFile(handle)
        return handle

    monkeypatch.setattr(pathlib.Path, "open", growing_open)
    return reads

"""A work retries proven contention only before appending, with both locks released.

Activation, every release and a revised telling share the call's wait. Stop and the deadline end it.
The files and SQLite locks are real. _Pauses advances only the tool's clock.
"""
from __future__ import annotations

import contextlib
import json
import sqlite3

from ouroboros import store as sqlite
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.tools import chronicle_coverage as coverage
from ouroboros.tools.chronicle import _memory_mark
from ouroboros.tools.registry import ToolContext

WRITER = {"kind": "mind", "task_id": "root0001", "focus": {"role": "root", "task_id": "root0001"}}


def _work(root, **metadata):
    """A work's context, the store as anyone else opens it, and three marks the work keeps."""
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="root0001", current_chat_id=1, task_metadata=metadata)
    ids = [json.loads(_memory_mark(ctx, task_id="task0001", text=f"mark {n}"))["mark_id"] for n in range(3)]
    return ctx, ChronicleStore(root), ids


def _can_begin(store):
    """Whether a new lock-free reader can begin at this moment."""
    uri = f"{store.index_path.absolute().as_uri()}?mode=ro"
    with contextlib.closing(sqlite.counted_connect(uri, store.index_path, uri=True, timeout=0)) as db:
        try:
            return db.execute("SELECT count(*) FROM state").fetchone()[0] > 0
        except sqlite3.OperationalError as exc:
            assert sqlite.busy(exc, exact=True), exc
            return False


def _leave_index_behind(store):
    """A writer stopped between appending a journal transaction and updating the index."""
    died = json.loads(store.log_path.read_bytes().splitlines()[-1])
    died["records"][0].update(id="left-behind", text="left behind")
    with store.log_path.open("a", encoding="utf-8") as journal:
        journal.write(json.dumps(died) + "\n")


class _Pauses:
    """The pauses between two tries, each over at once: ``meanwhile(n)`` is what others do in the n-th one."""

    def __init__(self, monkeypatch, meanwhile=lambda n: None, **waits):
        self.now, self.slept, self.meanwhile = 0.0, [], meanwhile
        for name, value in {"time": self, "TRY_SEC": 0.02, **waits}.items():
            monkeypatch.setattr(coverage, name, value)

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds
        self.meanwhile(len(self.slept))

"""Test helpers over ``state/dialog.sqlite``: the rows a root holds, as the chain files held them.

Tests that used to read ``logs/chat.jsonl`` / ``logs/progress.jsonl`` after a write assert on
these instead (same assertions, the SQL truth). ``seed`` writes legacy chain files for the
importer and the cutover to read.
"""
from __future__ import annotations

import contextlib
import json
import pathlib
import sqlite3
import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, List

import pytest

from ouroboros import dialogue_store


def confirm_first_use(root: Any) -> None:
    """Confirm a fresh data root's empty Project registry, as normal first boot does."""
    from ouroboros.project_registry_recovery import initialize_new_root, registry_path

    root = pathlib.Path(root)
    initialize_new_root(root)
    assert registry_path(root).is_file()


@pytest.fixture(name="healthy_main")
def healthy_main_fixture(tmp_path):
    confirm_first_use(tmp_path)


def import_all(root: Any) -> None:
    """Finish the explicit legacy import before testing a settled SQL reader."""
    from ouroboros.dialogue_import import run_dialogue_import

    run_dialogue_import(pathlib.Path(root))


def _written(root: Any, stream: str) -> List[Any]:
    """Every stored row of ``stream`` in chain order, as it was written (a thread held once expanded)."""
    root = pathlib.Path(root)
    return dialogue_store.whole_rows(root, dialogue_store.newest(root, stream, limit=1 << 40))


def rows(root: Any, stream: str = "chat") -> List[Dict[str, Any]]:
    """Every stored row of ``stream`` in chain order (the decoded rows as written)."""
    return [entry.row for entry in _written(root, stream)]


def chat_rows(root: Any) -> List[Dict[str, Any]]:
    return rows(root, "chat")


def progress_rows(root: Any) -> List[Dict[str, Any]]:
    return rows(root, "progress")


def lines(root: Any, stream: str = "chat") -> List[str]:
    """The exact line texts (what the chain file would hold, without newlines)."""
    return [dialogue_store.encode(entry.row) for entry in _written(root, stream)]


def log_rows(address: Any) -> List[Dict[str, Any]]:
    """SQL rows at a test's ``root/logs/{chat,progress}.jsonl`` address; no file read.

    Retains the address vocabulary of multi-log fixtures while their dialogue
    assertions read the canonical store. Legacy import/export tests read files
    explicitly and do not use this helper.
    """
    address = pathlib.Path(address)
    assert address.parent.name == "logs" and address.name in {"chat.jsonl", "progress.jsonl"}, address
    return rows(address.parent.parent, address.stem)


def log_text(address: Any) -> str:
    """Serialized SQL bodies for existing text assertions, including the final newline."""
    return "".join(dialogue_store.encode(row) + "\n" for row in log_rows(address))


def log_bytes(address: Any) -> bytes:
    """A SQL dialogue snapshot for tests proving that an action wrote no new row."""
    return log_text(address).encode("utf-8")


@pytest.fixture(autouse=True)
def isolated_retry(monkeypatch):
    """A dialogue buffer and sink just for the test importing this fixture."""
    from ouroboros import dialogue_retry as retry, task_activity_facts as cards, utils

    for name, value in {"_rows": OrderedDict(), "_bytes": 0, "_eviction_burst": False, "_wake": None,
                        "_requested": threading.Event(), "_announced": {}, "_holders": {},
                        "_in_flight": None, "_offer_seq": 0, "_retry_after": 0.0,
                        "_counts": dict.fromkeys(retry._counts, 0)}.items():
        monkeypatch.setattr(retry, name, value)
    for name, value in (("_newest", OrderedDict()), ("_owed", OrderedDict()), ("_late", {}), ("_arrivals", 0)):
        monkeypatch.setattr(cards, name, value)
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    return frames


def seed_retry_store(root, monkeypatch, mode="PERSIST"):
    from ouroboros import store

    monkeypatch.setattr(store, "_journal_mode", lambda *_: mode)
    dialogue_store.append(root, "chat", {"ts": "seed", "chat_id": 1, "text": "seed"})
    dialogue_store._plan_first(root)
    with dialogue_store.transaction(root, write=False) as conn:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0] == mode.lower()
        assert conn.execute("PRAGMA synchronous").fetchone()[0] == 2


@contextlib.contextmanager
def pin_retry_store(root, *, writer=False):
    conn = sqlite3.connect(dialogue_store.path(root), isolation_level=None)
    conn.execute("BEGIN IMMEDIATE" if writer else "BEGIN")
    conn.execute("SELECT * FROM dialogue").fetchall()
    try:
        yield conn
    finally:
        conn.rollback()
        conn.close()


def retry_bridge(root, monkeypatch):
    from supervisor import message_bus as bus

    frames = []
    transport = bus.LocalChatBridge({})
    transport._broadcast_fn = frames.append
    monkeypatch.setattr(bus, "DATA_DIR", root)
    monkeypatch.setattr(bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(bus, "get_bridge", lambda: transport)
    monkeypatch.setattr(bus, "publish_event", lambda *_a, **_k: None)
    return frames


def advance_room_revision(root: Any, *, project_id: str = "", chat_id: int = 0):
    """Synthetic unread fixture for UI tests, independent of the retired registry writer.

    Legacy fixture rows are imported explicitly. Real row/revision atomicity is
    tested through the message bus in test_project_unread_producers.
    """
    from ouroboros.projects_registry import get_project, list_projects

    project = (get_project(root, project_id) if project_id else
               next((row for row in list_projects(root) if row["chat_id"] == chat_id), None))
    if project is None:
        return None
    import_all(root)
    with dialogue_store.transaction(root, write=True) as conn:
        conn.execute("INSERT INTO rooms (chat_id, revision) VALUES (?, 1) ON CONFLICT(chat_id) "
                     "DO UPDATE SET revision = rooms.revision + 1", (project["chat_id"],))
        dialogue_store.advance_revision(conn)
    return get_project(root, project["id"])


def write_segment(path: pathlib.Path, entries: Iterable[Any]) -> pathlib.Path:
    """A legacy chain file: dict rows are encoded as ``append_jsonl`` did, strings are written verbatim."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as handle:
        for entry in entries:
            if isinstance(entry, dict):
                handle.write((json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
            else:
                handle.write(entry.encode("utf-8") if isinstance(entry, str) else entry)
    return path


def seed(root: pathlib.Path, *, archives: Dict[str, Iterable[Any]] = None, live: Dict[str, Iterable[Any]] = None) -> None:
    """Archive segments (``archive/<name>``) and live files (``logs/<stream>.jsonl``) on a root."""
    for name, entries in (archives or {}).items():
        write_segment(root / "archive" / name, entries)
    for stream, entries in (live or {}).items():
        write_segment(root / "logs" / f"{stream}.jsonl", entries)


def resume_chat_import(root: Any, monkeypatch: Any, delayed: Iterable[Any], fresh: Iterable[Any]) -> None:
    """Reserve old coordinates, append live rows, then let the import assign ordinals."""
    from ouroboros import dialogue_import as di, store

    def interrupt(*_args):
        raise SystemExit("interrupted")

    confirm_first_use(root)
    di.cutover(root)
    dialogue_store.append(root, "chat", {"chat_id": 1, "direction": "in", "ts": "2026-11-04T10:00:00+00:00",
                                         "text": "before the downgrade"})
    di.export_for_older_body(root)
    seed(root, live={"chat": delayed})
    with monkeypatch.context() as stopped:
        stopped.setattr(di, "import_segment", interrupt)
        with pytest.raises(SystemExit, match="interrupted"):
            di.cutover(root)
    store.close_connections()
    for row in fresh:
        dialogue_store.append(root, "chat", row)
    di.cutover(root)

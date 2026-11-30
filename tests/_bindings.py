"""Test seams over the task bindings rows of ``state/current.sqlite`` (``ouroboros.store_bindings``).

``save_bindings`` replaces the whole map with exactly the given rows (malformed ones included), as a test arranges a
world; ``load_bindings`` reads every row back with its retained copy; ``break_bindings`` makes the store's bindings
unreadable the way a failed import records it (every reader then answers typed-unavailable) and ``heal_bindings``
lifts that. Production code writes through ``projects_registry.bind_task_to_project`` only.
"""
from __future__ import annotations

from typing import Any, Dict

from ouroboros import store, store_bindings as sb


def save_bindings(root: Any, data: Dict[str, Any]) -> None:
    """Replace every binding row with ``data["bindings"]`` (in its order), through the store's own codec."""
    sb.prepare(root)
    with store.open_store(root, write=True) as txn:
        state = sb._state(txn)
        txn.conn.execute(f"DELETE FROM {sb.TABLE}")
        seq = state["seq"]
        for task_id, value in (data.get("bindings") or {}).items():
            seq += 1
            facts, text, digest = sb._split(value)
            if text is not None:
                txn.conn.execute(f"INSERT OR IGNORE INTO {sb.TEXTS} (digest, text) VALUES (?, ?)", (digest, sb._stored(text)))
            txn.conn.execute(f"INSERT INTO {sb.TABLE} (task_id, first_seq, seq, {', '.join(sb._COLUMNS)}, facts) "
                             f"VALUES ({', '.join('?' * (4 + len(sb._COLUMNS)))})",
                             (str(task_id), seq, seq, *sb._columns(value, digest), facts))
        txn.set_meta(sb.SEQ, seq + 1)  # a new revision even for an emptied map
    sb.forget(root)


def load_bindings(root: Any) -> Dict[str, Any]:
    """``{"bindings": {task_id: row as written, its copy joined}}``: what the store holds now."""
    with store.open_store(root, write=False) as txn:
        rows = sb._Rows(txn, texts=True)
    return {"bindings": {task_id: row for task_id, row, _intact in rows.full()}}


def break_bindings(root: Any, error: str = "test: the bindings cannot be read") -> None:
    """Every bindings reader answers typed-unavailable (``StoreMigrating``), as after a failed import."""
    sb.prepare(root)
    with store.open_store(root, write=True) as txn:
        txn.set_meta(sb.IMPORT, {"state": "failed", "error": error})
    sb.forget(root)


def heal_bindings(root: Any) -> None:
    with store.open_store(root, write=True) as txn:
        txn.set_meta(sb.IMPORT, {"state": "done"})
    sb.forget(root)

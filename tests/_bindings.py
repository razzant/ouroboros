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
            sb._put(txn, str(task_id), value, seq, False)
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


def _bindings(root, project, refs):
    """The stored bindings of ``{task: the reference naming the owner message that opened it}``."""
    held = {task: {"task_id": task, "project_id": project["id"], "project_chat_id": project["chat_id"], "source_ref": ref}
            for task, ref in refs.items()}
    save_bindings(root, {"bindings": held})


def _owner_ref(row, *, exact=True):
    from ouroboros.owner_relay import owner_row_identity, source_words
    from ouroboros.project_dialogue import _text_sha256

    ref = {"chat_id": row["chat_id"], "client_message_id": row.get("client_message_id") or "",
           "ts": row["ts"], "text_sha256": _text_sha256(source_words(row))}
    if exact:
        ref["row_sha256"] = owner_row_identity(row)["row_sha256"]
    return ref

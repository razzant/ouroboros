"""A work's context as the relay and carriage suites build it: a teller or a receiver on one drive, in Main.

A suite that relays or carries my human's rows imports it from here, never from another test module
(docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

from types import SimpleNamespace


def context(tmp_path, row=None):
    from ouroboros.project_dialogue import build_owner_message_ref
    metadata = {} if row is None else {"origin_message_ref": build_owner_message_ref(
        chat_id=row["chat_id"], client_message_id=row["client_message_id"], ts=row["ts"], text=row["text"])}
    return SimpleNamespace(task_id="teller", drive_root=tmp_path, budget_drive_root=tmp_path,
                           current_chat_id=1, task_metadata=metadata, pending_events=[], event_queue=None,
                           drive_logs=lambda: tmp_path / "logs")


def continuation_metadata(predecessor: str, sources: dict) -> dict:
    """A Continue successor's metadata as the host stamps it (``supervisor.continuation_admission``:
    ``objective_author`` beside a ``continuation`` whose ``predecessor_task_id`` matches it) and
    ``ouroboros.api_continuation.successor_sources`` reads it back. Anything less — a bare
    ``continuation.owner_sources`` or a top-level ``held_owner_messages`` field — inherits nothing."""
    return {"objective_author": {"kind": "continuation", "predecessor_task_id": predecessor},
            "continuation": {"predecessor_task_id": predecessor, "owner_sources": sources}}

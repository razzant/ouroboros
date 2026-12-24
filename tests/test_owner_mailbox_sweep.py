"""CPL4-C18 pins: the drive-custody pass sweeps mailboxes whose task settled off-path.

A mailbox (and its acks file) goes only when the task's durable result is
SETTLED; no result, a non-terminal result, or an unclassifiable filename
keeps it — an undelivered owner directive must survive any ambiguity.
"""

from __future__ import annotations

import json

from ouroboros.owner_mailbox import (
    _ack_path,
    _mailbox_path,
    sweep_settled_owner_mailboxes,
    write_owner_message,
)
from ouroboros.task_result_schema import stamp_task_result_schema
from ouroboros import server_maintenance, store_import
from tests._store_shared import seed_result


def _settle(root, task_id, status="completed"):
    results = root / "task_results"
    results.mkdir(parents=True, exist_ok=True)
    row = stamp_task_result_schema({"task_id": task_id, "status": status})
    seed_result(root, task_id, row)


def test_settled_task_mailbox_swept_others_kept(tmp_path):
    write_owner_message(tmp_path, "goodbye", "t-done")
    _settle(tmp_path, "t-done")
    write_owner_message(tmp_path, "still live", "t-running")
    _settle(tmp_path, "t-running", status="running")
    write_owner_message(tmp_path, "orphan but unproven", "t-noresult")

    report = sweep_settled_owner_mailboxes(tmp_path)

    assert report["removed"] == ["t-done"]
    assert not _mailbox_path(tmp_path, "t-done").exists()
    assert not _ack_path(tmp_path, "t-done").exists()
    assert _mailbox_path(tmp_path, "t-running").exists()
    assert _mailbox_path(tmp_path, "t-noresult").exists()  # fail-closed
    assert report["kept"] == 2


def test_acks_file_travels_with_its_mailbox(tmp_path):
    write_owner_message(tmp_path, "hi", "t-done")
    _ack_path(tmp_path, "t-done").write_text("{}\n", encoding="utf-8")
    _settle(tmp_path, "t-done")

    sweep_settled_owner_mailboxes(tmp_path)

    assert not _ack_path(tmp_path, "t-done").exists()


def test_orphan_acks_without_mailbox_left_alone(tmp_path):
    # The .acks.jsonl glob entry is skipped as a mailbox candidate; nothing
    # else in the dir is guessed at.
    _ack_path(tmp_path, "t-ghost").parent.mkdir(parents=True, exist_ok=True)
    _ack_path(tmp_path, "t-ghost").write_text("{}\n", encoding="utf-8")

    report = sweep_settled_owner_mailboxes(tmp_path)

    assert report == {"removed": [], "kept": 0}
    assert _ack_path(tmp_path, "t-ghost").exists()


def test_the_sweep_records_an_event_only_when_it_removed_a_mailbox(tmp_path, monkeypatch):
    store_import.ensure_current_store(tmp_path)
    write_owner_message(tmp_path, "goodbye", "t-done")
    _settle(tmp_path, "t-done")
    monkeypatch.setattr(server_maintenance, "DATA_DIR", tmp_path)
    server_maintenance._sweep_settled_mailboxes()
    server_maintenance._sweep_settled_mailboxes()
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [(row["type"], row["report"]) for row in events if "report" in row] == [
        ("owner_mailbox_sweep", {"removed": ["t-done"], "kept": 0})]

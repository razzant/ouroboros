"""#2756: an own task-store file the council sees only in part keeps its whole source.

``plan_task`` attaches a file of the caller's own ``task_drive``/``artifact_store`` as a head cut at
the per-item bound or as a selection. The whole-file attachment keeps the original behind its head;
the selection keeps only its selected bytes. Both are retained at admission in the asking task's artifact store
(``store_actor_source_bytes``), and the ``task_source`` ref travels to the readers: each
participant's delivery, the ask row of the plan record and its source closure. Driven through the
real ``plan_task`` preparation, packet, ledger and record (fake substrate), the real task-drive
prune and child promotion, and the real readers."""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import pytest

from ouroboros import plan_record
from ouroboros.artifacts import read_actor_source_bytes, task_artifact_dir_path
from ouroboros.tools.plan_evidence import EVIDENCE_PER_ITEM_BYTES
from tests.test_plan_task_tool import _own_store, _record, _slots, _user_text, _write
from tests.test_plan_task_tool import harness as _plan_task_harness

harness = _plan_task_harness


def _evidence(size: int) -> bytes:
    """Numbered lines, exactly ``size`` bytes (the reproduction's 56033 by default)."""
    lines = b"".join(f"{n:06d} planning evidence line\n".encode() for n in range(1, size // 30 + 2))
    return lines[:size - 1] + b"\n"


def test_a_part_the_council_saw_keeps_its_whole_source_through_the_task_drive_prune(harness):
    """A folderless task's own ``task_drive`` file of 56033 bytes reaches the council as its head and as a line
    selection, an ``artifact_store`` log as a selection, a small file whole. A whole-file attachment
    keeps the original behind its head; each explicit selection keeps only its own bytes. The agent then rewrites
    the file, the task completes and the ordinary prune removes its drive: the ref still reads the bytes the
    council saw part of, through the byte reader and through ``read_file`` as the delivery says."""
    from ouroboros.headless import prune_task_drives
    from ouroboros.review_ledger import read_source
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry

    ctx = harness.make_ctx(active_workspace=False)
    ctx.project_id = "p1"
    drv, art = _own_store(ctx, "task_drive"), _own_store(ctx, "artifact_store")
    big, log = _evidence(56033), b"first\r\nsecond, the selected line\r\nthird\r\n"
    assert len(big) == 56033 > EVIDENCE_PER_ITEM_BYTES
    (drv / "evidence.md").write_bytes(big)
    (drv / "small.md").write_bytes(b"seen whole\n")
    (art / "run.log").write_bytes(log)
    harness.state["slots"] = _slots(("api1", "m/a"), ("sess1", "cursor=grok", "session"))
    sub = harness.install({})
    locators = ["evidence.md", "evidence.md::lines=1500-1501", "small.md", f"{art / 'run.log'}::lines=2-2"]
    _write(ctx, ask="council", attach=locators)

    ask = _record(harness)["asks"][0]
    rows = {row["locator"]: row for row in ask["attached"]}
    assert list(rows) == locators
    held = rows["evidence.md"]["ref"]
    line_ref = rows["evidence.md::lines=1500-1501"]["ref"]
    assert "ref" not in rows["small.md"]
    selected = b"".join(big.splitlines(keepends=True)[1499:1501])
    assert line_ref["sha256"] == hashlib.sha256(selected).hexdigest()
    assert (held["kind"], held["root"], held["size"], held["sha256"]) == (
        "task_source", "artifact_store", len(big), hashlib.sha256(big).hexdigest())
    assert rows["evidence.md"]["sha256"] == held["sha256"] and rows["evidence.md"]["bytes"] == len(big)
    log_ref = rows[f"{art / 'run.log'}::lines=2-2"]["ref"]
    log_selection = b"second, the selected line\r\n"
    assert (log_ref["size"], log_ref["sha256"]) == (len(log_selection), hashlib.sha256(log_selection).hexdigest())
    assert ask["omissions"] == [{"locator": "evidence.md", "reason": f"truncated_to_{EVIDENCE_PER_ITEM_BYTES}"}]

    request = sub.calls[0]["request"]
    store = task_artifact_dir_path(harness.drive, "task-1")
    packet = _user_text(request.slot_messages["api1"][-1]["content"])
    session = str(request.slot_session_tasks["sess1"])
    for delivery in (packet, session):
        assert big[:EVIDENCE_PER_ITEM_BYTES].decode() in delivery and "001501 planning evidence line" in delivery
        assert "001400 planning evidence line" not in delivery  # past the head, outside the selection
        assert held["sha256"] in delivery and log_ref["sha256"] in delivery
    assert "No file tools" in packet and "read_file(root=" not in packet
    deliveries = {p["seat_id"]: read_source(harness.drive, "task-1", p["delivery_ref"]).decode("utf-8")
                  for p in ask["participants"]}
    # A retained API delivery is a JSON message array; a retained session task is plain text.
    saved_messages = json.loads(deliveries["api1"])
    assert saved_messages == request.slot_messages["api1"] and deliveries["sess1"] == session
    saved_packet = _user_text(saved_messages[-1]["content"])
    # Check the native absolute path and its exact retained scope, not the store's POSIX-relative locator.
    for delivery, reader in ((saved_packet, "No file tools: ask for ranges of"), (deliveries["sess1"], "Read")):
        for ref, scope in ((held, "whole file"), (line_ref, "explicit selection"), (log_ref, "explicit selection")):
            assert (f"Retained {scope}: {ref['size']} bytes, sha256={ref['sha256']}. "
                    f"{reader} `{store / ref['path']}`") in delivery, ref["path"]

    (drv / "evidence.md").write_bytes(b"rewritten after the ask\n")
    old = time.time() - 8 * 86400
    write_task_result(harness.drive, "task-1", "completed", result="done",
                      ts=time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(old)))
    os.utime(drv, (old, old))
    report = prune_task_drives(harness.drive, retention_days=7, now=time.time(), live=lambda _task: False)
    assert [item["task_id"] for item in report["pruned"]] == ["task-1"] and not drv.exists()

    kept = plan_record.load_plan_record(harness.drive, "task-1")["asks"][0]["attached"]
    assert [row.get("ref") for row in kept] == [held, line_ref, None, log_ref]
    assert read_actor_source_bytes(harness.drive, "task-1", held) == big
    assert read_actor_source_bytes(harness.drive, "task-1", line_ref) == selected
    assert read_actor_source_bytes(harness.drive, "task-1", log_ref) == log_selection
    registry = ToolRegistry(repo_dir=harness.system, drive_root=harness.drive)
    registry.set_context(ctx)
    shown = registry.execute("read_file", {**held["read"]["arguments"], "start_line": 1400, "max_lines": 2})
    assert "001400 planning evidence line" in shown and "001401 planning evidence line" in shown, shown


@pytest.mark.parametrize("record", ["child_drive", "canonical_drive"])
def test_a_part_seen_in_a_child_drive_keeps_its_whole_source_through_promotion_and_removal(harness, record):
    """A forked child attaches a file of its execution drive's own ``task_drive``. Its plan record lives either in
    that drive (as in ``test_plan_record_sources_survive_real_child_promotion_and_cleanup``), where copy-back
    promotes the source the ask row names with the record's other sources, or on the canonical budget drive,
    where the source is kept beside it from the start. Once the drive is removed the parent reads the whole file
    the council saw the head of."""
    from ouroboros.headless import (copy_child_task_result, prepare_task_drive, remove_subagent_task_drive,
                                    retry_child_task_refs)
    from ouroboros.task_results import write_task_result

    parent = harness.drive
    child = prepare_task_drive(parent, "source", "empty")
    ctx = harness.make_ctx(task_id="source")
    ctx.drive_root = child
    if record == "canonical_drive":
        ctx.budget_drive_root = str(parent)
        ctx.task_metadata["budget_drive_root"] = str(parent)
    home = child if record == "child_drive" else parent
    harness.install({})
    raw = _evidence(EVIDENCE_PER_ITEM_BYTES + 4096)
    drv = _own_store(ctx, "task_drive")
    assert drv.is_relative_to(child)
    (drv / "draft.md").write_bytes(raw)
    _write(ctx, ask="council", attach=[str(drv / "draft.md")])
    [row] = plan_record.load_plan_record(home, "source")["asks"][0]["attached"]
    assert read_actor_source_bytes(home, "source", row["ref"]) == raw
    write_task_result(home, "source", "completed")
    if record == "child_drive":
        copy_child_task_result(parent, {"id": "source", "drive_root": str(child)})
        copied = retry_child_task_refs(parent, child, "source")
        assert copied["child_ref_promotion"]["status"] == "complete", copied["child_ref_promotion"]
    assert remove_subagent_task_drive(parent, "source", live=lambda _task: False) is True
    assert not child.exists()
    [promoted] = plan_record.load_plan_record(parent, "source")["asks"][0]["attached"]
    assert promoted == row
    assert read_actor_source_bytes(parent, "source", promoted["ref"]) == raw


@pytest.mark.parametrize("second_state", ["in_flight", "custody_lost"])
def test_pending_council_keeps_session_source_loose_until_its_last_reply(harness, second_state):
    """A finished author can leave council readers running. Their advertised paths must stay
    openable without an Ouroboros tool; after the last reply normal addressed packing resumes."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs, store
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import plan_ask

    ctx = harness.make_ctx(active_workspace=False)
    ctx.project_id = "p1"
    drv = _own_store(ctx, "task_drive")
    raw = _evidence(56033)
    (drv / "draft.md").write_bytes(raw)
    slots = _slots(("s1", "cursor=grok", "session"), ("s2", "cursor=grok", "session"))
    harness.state["slots"] = slots
    pending = {"status": "pending", "raw_text": "", "operation_state": "in_flight", "late_result_pending": True}
    sub = harness.install({"s1": pending, "s2": {**pending, "operation_state": second_state}})
    _write(ctx, ask="council", attach=["draft.md"])
    request = sub.calls[0]["request"]
    [attached] = _record(harness)["asks"][0]["attached"]
    file = task_artifact_dir_path(harness.drive, ctx.task_id) / attached["ref"]["path"]
    assert all(f"`{file}`" in str(request.slot_session_tasks[slot.slot_id]) for slot in slots)
    assert plan_record.gate_projection(_record(harness), cyber_pro=False)["allow"]
    write_task_result(harness.drive, ctx.task_id, "completed", result="author finished")
    with store.open_store(harness.drive, write=False) as txn:
        assert txn.row(ctx.task_id, "review_collection_pending", "plan_collection_pending") == (0, 1)
    before = packer.task_stamps(harness.drive, ctx.task_id)
    report = packer.run_pass(harness.drive)
    assert file.exists(), report  # plain filesystem read, as an external session reads it
    assert file.read_bytes() == raw and report["reading"] == 1 and report["packed"] == 0
    assert ctx.task_id in packer.keep_rows(harness.drive)

    for index, slot in enumerate(slots):
        since = packer.terminal_revision(harness.drive)
        actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok",
                                  raw_text='{"prose":"Read it.","objections":[],"withdrawn":[]}',
                                  operation_id=f"op-{slot.slot_id}-1", operation_state="late_settled")
        plan_ask.settle_released_reply(ctx, request=request, task_id=ctx.task_id, actor=actor,
                                       slot=slot, settled_wave={}, roster_size=2)
        report = packer.run_pass(harness.drive, since=since)
        assert report["faults"] == 0
        if index == 0:
            assert file.exists() and report["packed"] == 0
        else:
            assert packer.task_stamps(harness.drive, ctx.task_id) != before
            assert not file.exists() and report["packed"] == 1
            assert ctx.task_id not in packer.keep_rows(harness.drive)
    assert packs.handle_bytes(harness.drive, ctx.task_id, attached["ref"]["path"]) == raw


def test_packet_council_can_pack_before_a_late_producer_publishes(harness, monkeypatch):
    """An earlier packing pass already saw the hold. A packet seat has no plain-file reader;
    its later producer still wakes collection of the original operation from packed evidence."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job, review_ledger, store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tools.registry import ToolRegistry
    from tests import test_late_review_marks as late

    late.shared.projects(harness.drive)
    ctx = harness.make_ctx(active_workspace=False)
    raw = _evidence(EVIDENCE_PER_ITEM_BYTES + 2048)
    draft = _own_store(ctx, "task_drive") / "draft.md"
    draft.write_bytes(raw)
    harness.state["slots"] = _slots(("s1", "m/a"))
    transport = late._Council({"m/a": late.CLEAN})
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
    try:
        _write(ctx, ask="council", attach=[str(draft)])
        [ask] = late.plan_record_now(harness)["asks"]
        [pending] = ask["participants"]
        held = ask["attached"][0]["ref"]
        loose = task_artifact_dir_path(harness.drive, ctx.task_id) / held["path"]
        assert pending["status"] == "pending" and pending["operation_id"]
        assert pending["slot"]["delivery"] == "packet" and pending["retrieves"] is False
        late._end(harness)
        # Model the stamp an earlier body recorded while counting every pending seat as a reader.
        packs.ensure_index(harness.drive)
        projected = packer.task_rows(harness.drive, [ctx.task_id])[ctx.task_id]
        packer.record_swept(harness.drive, ctx.task_id,
                            packer._stamp(harness.drive, ctx.task_id, (*projected[:4], 1)))
        position = packer.terminal_revision(harness.drive)
        with store.open_store(harness.drive, write=True) as txn:
            body = {"sha": "same-body", "at": "boot"}  # no SHA-driven full census
            txn.set_meta("last_store_body", body)
            maintenance_jobs.record_in(txn, "evidence_packing", state="done", terminal=position,
                                       census=position, body=body, quiet=True)
            plan_collection_job.recover_startup(txn)
        assert maintenance.run_job(harness.drive, plan_collection_job.JOB) == {"state": "done", "items": 0}
        assert "evidence_packing" in maintenance.due(harness.drive)
        assert packer.terminal_revision(harness.drive) == position  # no task write drove the census
        with monkeypatch.context() as targeted:
            targeted.setattr(packer, "_loose_task_ids", lambda *args: pytest.fail("full census is not this backfill"))
            first = maintenance.run_job(harness.drive, "evidence_packing")
        assert first == {"state": "done", "items": 1} and not loose.exists(), first
        with store.open_store(harness.drive, write=False) as txn:
            assert txn.row(ctx.task_id, "plan_collection_pending") == 1
        assert read_actor_source_bytes(harness.drive, ctx.task_id, held) == raw
        registry = ToolRegistry(repo_dir=harness.system, drive_root=harness.drive)
        registry.set_context(ctx)
        assert "planning evidence line" in registry.execute("read_file", {**held["read"]["arguments"], "max_lines": 1})

        with monkeypatch.context() as lossy:
            lost = late._lose_settlement_callbacks(lossy)
            transport.release()
            late._until(lambda: lost)
        assert late._participant(harness, "s1")["status"] == "pending"
        assert maintenance.run_job(harness.drive, plan_collection_job.JOB) == {"state": "done", "items": 1}
        settled = late._participant(harness, "s1")
        assert settled["status"] == "answered" and settled["operation_id"] == pending["operation_id"]
        assert review_ledger.load_record(harness.drive, ask["record_id"])["rows"][0]["status"] == "responded"
        assert len(late._plan_marks(harness.drive)) == 1 and transport.calls == ["m/a"]
        assert maintenance.run_job(harness.drive, plan_collection_job.JOB) is None
        packer.run_pass(harness.drive)
        assert read_actor_source_bytes(harness.drive, ctx.task_id, settled["reply_ref"]["ref"])
    finally:
        transport.release()


@pytest.mark.parametrize("legacy", [False, True])
def test_reply_after_last_unlink_is_read_from_the_second_generation(harness, monkeypatch, legacy):
    from ouroboros import evidence_packer as packer, evidence_packs as packs, store, task_source_store as tss
    from ouroboros.review_ledger import read_source
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import plan_ask

    ctx = harness.make_ctx(active_workspace=False)
    raw = _evidence(EVIDENCE_PER_ITEM_BYTES + 2048)
    draft = _own_store(ctx, "task_drive") / "draft.md"
    draft.write_bytes(raw)
    slots = _slots(("s1", "m/a"), ("s2", "m/b"))
    first = slots[0]
    harness.state["slots"] = slots
    pending = {"status": "pending", "raw_text": "", "operation_state": "in_flight", "late_result_pending": True}
    call = harness.install({slot.slot_id: pending for slot in slots})
    _write(ctx, ask="council", attach=[str(draft)])
    request = call.calls[0]["request"]
    [ask] = _record(harness)["asks"]
    [one, two] = ask["participants"]
    assert [p["status"] for p in (one, two)] == ["pending", "pending"]
    assert all(p["slot"]["delivery"] == "packet" and p["retrieves"] is False for p in (one, two))
    attached = ask["attached"][0]["ref"]
    root, task = harness.drive, ctx.task_id
    artifact = task_artifact_dir_path(root, task)
    write_task_result(root, task, "completed", result="author finished")
    if legacy:
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("UPDATE tasks SET plan_collection_pending=NULL WHERE task_id=?", (task,))
    position = packer.terminal_revision(root)
    answer = '{"prose":"Late packet answer.","objections":[],"withdrawn":[]}'
    unlink = packs.unlink_loose

    def post_unlink(*args, **kwargs):
        result = unlink(*args, **kwargs)
        assert result["deferred"] == 0 and not (artifact / attached["path"]).exists()
        actor = ReviewActorRecord(slot_id=first.slot_id, model=first.model, status="ok", raw_text=answer,
                                  operation_id=one["operation_id"], operation_state="late_settled")
        plan_ask.settle_released_reply(ctx, request=request, task_id=task, actor=actor, slot=first,
                                       settled_wave={}, roster_size=2)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(packs, "unlink_loose", post_unlink)
        assert packer.run_pass(root)["packed"] == 1
    [settled, still_pending] = _record(harness)["asks"][0]["participants"]
    assert settled["status"] == "answered" and settled["operation_id"] == one["operation_id"]
    assert still_pending["status"] == "pending" and still_pending["operation_id"] == two["operation_id"]
    ref = settled["reply_ref"]["ref"]
    assert tss.get_source_bytes(root, task, ref["path"]) == answer.encode()
    assert packer.run_pass(root, since=position)["packed"] == 1
    gen1, gen2 = packs.published_generations(root, task)
    assert [gen1["generation"], gen2["generation"]] == [1, 2]
    assert ref["path"] not in {m.get("path") for m in gen1["members"]}
    assert ref["path"] in {m.get("path") for m in gen2["members"]}
    assert tss.get_source_bytes(root, task, ref["path"]) is None and not (artifact / ref["path"]).exists()
    assert read_source(root, task, settled["reply_ref"]) == answer.encode()
    assert read_actor_source_bytes(root, task, attached) == raw


def test_the_last_reply_stored_after_the_row_that_settles_it_is_packed_by_the_next_pass(harness, monkeypatch):
    """``record_reply`` writes the settled row (the last pending seat: the selector leaves 1 for 0), then the reply's
    own source, then the reference (0 stays 0). A pass between the first two has no reader proof to tell the late file
    by: the file itself keeps the task owed, whatever its selector, and both versions stay exact."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs, store, task_source_store as tss
    from ouroboros.review_ledger import read_source
    from ouroboros.review_records import ReviewActorRecord
    from ouroboros.task_results import write_task_result
    from ouroboros.tools import plan_ask

    ctx = harness.make_ctx(active_workspace=False)
    raw = _evidence(EVIDENCE_PER_ITEM_BYTES + 2048)
    draft = _own_store(ctx, "task_drive") / "draft.md"
    draft.write_bytes(raw)
    [slot] = harness.state["slots"] = _slots(("s1", "m/a"))
    call = harness.install({slot.slot_id: {"status": "pending", "raw_text": "", "operation_state": "in_flight",
                                           "late_result_pending": True}})
    _write(ctx, ask="council", attach=[str(draft)])
    [ask] = _record(harness)["asks"]
    [one], attached = ask["participants"], ask["attached"][0]["ref"]
    root, task = harness.drive, ctx.task_id
    artifact = task_artifact_dir_path(root, task)
    write_task_result(root, task, "completed", result="author finished")
    answer = '{"prose":"The last answer.","objections":[],"withdrawn":[]}'
    settle, unlink, reports, refs = plan_ask.settle_ledger_seat, packs.unlink_loose, [], []

    def between(*args, **kwargs):  # the settled row is written, the reply's source is not
        with store.open_store(root, write=False) as txn:
            assert txn.row(task, "plan_collection_pending") == 0

        def post_unlink(*a, **k):
            result = unlink(*a, **k)
            refs.append(settle(*args, **kwargs))  # it arrives after this pass's last unlink, before its stamp
            return result

        with monkeypatch.context() as patch:
            patch.setattr(packs, "unlink_loose", post_unlink)
            reports.append(packer.run_pass(root))
        return refs[0]

    monkeypatch.setattr(plan_ask, "settle_ledger_seat", between)
    actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", raw_text=answer,
                              operation_id=one["operation_id"], operation_state="late_settled")
    plan_ask.settle_released_reply(ctx, request=call.calls[0]["request"], task_id=task, actor=actor, slot=slot,
                                   settled_wave={}, roster_size=1)
    [report] = reports
    assert report["packed"] == 1 and report["unfinished"] == [task]
    [settled] = _record(harness)["asks"][0]["participants"]
    ref = settled["reply_ref"]["ref"]
    assert settled["status"] == "answered" and tss.get_source_bytes(root, task, ref["path"]) == answer.encode()
    position = packer.terminal_revision(root)  # nothing is written for the task after its reference
    assert packer.run_pass(root, since=position, owed=report["unfinished"])["packed"] == 1
    gen1, gen2 = packs.published_generations(root, task)
    assert ref["path"] not in {m.get("path") for m in gen1["members"]} and ref["path"] in {m.get("path") for m in gen2["members"]}
    assert tss.get_source_bytes(root, task, ref["path"]) is None and not (artifact / ref["path"]).exists()
    assert read_source(root, task, settled["reply_ref"]) == answer.encode()
    assert read_actor_source_bytes(root, task, attached) == raw
    assert packer.run_pass(root, since=position, owed=[task])["unfinished"] == []  # nothing is left owed


def test_plan_reader_projection_reads_only_pending_bodies_and_keeps_unknown_ones(harness, monkeypatch):
    from ouroboros import evidence_packer as packer, store
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.task_results import write_task_result

    root = harness.drive
    normal = [f"ordinary-{n}" for n in range(24)]
    for task in normal:
        write_task_result(root, task, "completed")
    all_pending = [
        ("legacy-reader", {"seat_id": "s1", "status": "pending", "unresolved": True}),
        ("native-reader", {"seat_id": "s1", "status": "pending", "route": "api_chat", "retrieves": True,
                           "slot": {"slot_id": "s1", "route": "api_chat", "delivery": "native"}}),
    ]
    files = []
    for task, seat in all_pending:
        ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="legacy-plan",
                                       data=b"original evidence", extension="txt", loose=True)
        files.append(task_artifact_dir_path(root, task) / ref["path"])
        plan_record.append_ask(root, task, {"ask_id": "old", "revision": None, "participants": [seat]})
        write_task_result(root, task, "failed")

    decoded = []
    proof = packer._pending_packets_only

    def observe(plan):
        decoded.append(plan)
        return proof(plan)

    monkeypatch.setattr(packer, "_pending_packets_only", observe)
    assert len(packer.task_rows(root, normal)) == 24 and not decoded
    rows = packer.task_rows(root, normal + [task for task, _ in all_pending])
    assert len(decoded) == 2 and all(rows[task][4] == 1 for task, _ in all_pending)
    with store.open_store(root, write=False) as txn:
        assert all(txn.row(task, "plan_collection_pending") == 1 for task, _ in all_pending)
    result = packer.run_pass(root)
    assert result["reading"] == 2 and result["packed"] == 0, result
    assert all(file.read_bytes() == b"original evidence" for file in files)


def test_changed_packet_row_cannot_unlink_after_the_census(harness, monkeypatch):
    from ouroboros import evidence_packer as packer, evidence_packs as packs
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.task_results import write_task_result

    root, task = harness.drive, "task-1"
    ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="plan",
                                   data=b"held evidence", extension="txt", loose=True)
    file = task_artifact_dir_path(root, task) / ref["path"]
    seat = {"seat_id": "s1", "status": "pending", "route": "api_chat", "retrieves": False,
            "slot": {"slot_id": "s1", "route": "api_chat", "delivery": "packet"}}
    plan_record.append_ask(root, task, {"ask_id": "a1", "revision": None, "participants": [seat]})
    write_task_result(root, task, "completed")
    unlink = packs.unlink_loose

    def changing_row(*args, **kwargs):
        native = {**seat, "retrieves": True, "slot": {**seat["slot"], "delivery": "native"}}
        plan_record.append_ask(root, task, {"ask_id": "a2", "revision": None, "participants": [native]})
        return unlink(*args, **kwargs)

    with monkeypatch.context() as racing:
        racing.setattr(packs, "unlink_loose", changing_row)
        result = packer.run_pass(root)
    assert result["deferred"] == 1 and result["packed"] == 1 and result["unlinked"] == 0, result
    guard = packer.run_pass(root)
    assert guard["reading"] == 1 and file.read_bytes() == b"held evidence", guard


def test_a_whole_source_that_could_not_be_kept_is_named_and_never_claimed(harness):
    """When the store refuses the whole source, the part still reaches the council with the full hash, and the
    absence is named (``source_unretained:<error>``) in the delivery's omissions, the ask row and the author's
    read; no ref and no read instruction claim a source the store does not hold."""
    from ouroboros import artifacts

    real = artifacts.store_actor_source_bytes

    def refusing(root, task_id, **kw):
        if kw.get("source_id") == "plan-evidence":
            raise OSError(28, "No space left on device")
        return real(root, task_id, **kw)

    harness.monkeypatch.setattr(artifacts, "store_actor_source_bytes", refusing)
    ctx = harness.make_ctx()
    drv = _own_store(ctx, "task_drive")
    raw = _evidence(EVIDENCE_PER_ITEM_BYTES + 100)
    (drv / "big.md").write_bytes(raw)
    locator = str(drv / "big.md")
    sub = harness.install({})
    text, _result = _write(ctx, ask=["s1"], attach=[locator])
    ask = _record(harness)["asks"][0]
    assert ask["attached"] == [{"locator": locator, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}]
    assert ask["omissions"] == [{"locator": locator, "reason": f"truncated_to_{EVIDENCE_PER_ITEM_BYTES}"},
                                {"locator": locator, "reason": "source_unretained:OSError"}]
    packet = _user_text(sub.calls[0]["request"].slot_messages["s1"][-1]["content"])
    assert raw[:EVIDENCE_PER_ITEM_BYTES].decode() in packet
    assert f"| {locator} | source_unretained:OSError |" in packet and "plan-evidence-" not in packet
    # The part attached; its cut and the unkept whole source stay beside it, never as "not attached".
    assert (f"evidence attached (prepared for the participants): {locator} (in part; source {len(raw)} bytes; "
            f"truncated_to_{EVIDENCE_PER_ITEM_BYTES}; source_unretained:OSError)") in text and "evidence not attached" not in text
    held = task_artifact_dir_path(harness.drive, "task-1") / "source_handles" / "context_checkpoints"
    assert not list(held.glob("plan-evidence-*"))


def test_an_earlier_schema_wave_still_owing_a_seat_keeps_its_names_whatever_the_selectors_say(harness):
    """A ``plan_review_state`` (v1/v2) is never rewritten and no selector reads it: its rows are 0/0 like any closed
    task. A wave whose seat may still be running (an agent session, an API seat whose retrieval no row states, a
    custody without its rows) keeps every loose name; a seat recorded as reading its packet alone, or a closed wave,
    packs as before."""
    from ouroboros import evidence_packer as packer, store
    from ouroboros.artifacts import store_actor_source_bytes
    from tests._store_shared import seed_result
    from tests.test_plan_gate import _v2

    root = harness.drive
    owed = {"operation_state": "pending_dispatch", "late_result_pending": True, "ok": False}
    waves = {
        "session": ([{"slot_id": "a", "route": "agent_session", **owed}], True),
        "session-unknown-review": ([{"slot_id": "a", "route": "agent_session", **owed}], True),
        "api-unstated": ([{"slot_id": "b", "route": "api_chat", **owed}], True),
        "custody-only": ([], True),
        "api-packet": ([{"slot_id": "c", "route": "api_chat", "retrieves": False, **owed}], False),
        "closed": (None, False),
    }
    files = {}
    for task, (actors, _held) in waves.items():
        state = _v2(closed=actors is None, blocking=())
        if actors is not None:
            state["waves"][0].update(custody_pending=True, actors=actors)
        ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="old-wave",
                                       data=f"evidence of {task}".encode(), extension="txt", loose=True)
        files[task] = task_artifact_dir_path(root, task) / ref["path"]
        seed_result(root, task, {"status": "completed", "plan_review_state": state})
    with store.open_store(root, write=False) as txn:
        assert all(txn.row(task, "review_collection_pending", "plan_collection_pending") == (0, 0) for task in waves)
        assert txn.row("closed", "legacy_plan_reader") == 0  # closed history is not a shared-blob reader candidate
    with store.open_store(root, write=True) as txn:  # a selector predating the column: the body proof path
        txn.conn.execute("UPDATE tasks SET review_collection_pending=NULL WHERE task_id='session-unknown-review'")
    result = packer.run_pass(root)
    held = {task for task, (_actors, keep) in waves.items() if keep}
    assert result["reading"] == len(held) and result["packed"] == len(waves) - len(held), result
    assert {task for task, file in files.items() if file.exists()} == held
    assert all(files[task].read_bytes() == f"evidence of {task}".encode() for task in held)
    again = packer.run_pass(root)  # a whole census reads each held body again and packs nothing more
    assert (again["packed"], again["unlinked"]) == (0, 0) and all(files[task].exists() for task in held), again


def _legacy_wave_task(root, task, operation="op-a", route="agent_session", **fields):
    """A settled task whose earlier-schema wave still owes its seat ``a`` (ROUTE; an API one retrieves) the outcome of
    OPERATION, the prompt its coordinator retained before any send, and one loose checkpoint: ``(the binding that seat
    recorded, the checkpoint's file)``."""
    from dataclasses import asdict

    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_records import ReviewRequest, ReviewRouteKind, ReviewSlot
    from tests._store_shared import seed_result
    from tests.test_plan_gate import _v2

    request = ReviewRequest(surface="plan_review", goal="the earlier plan review", task_id=task,
                            retry_key=f"plan:{task}:cycle-1", call_type="plan_review")
    slot = ReviewSlot(slot_id="a", model="m", route=ReviewRouteKind(route), max_tokens=65536, default_temperature=0.2,
                      **({"session_target": "cursor=grok"} if route == "agent_session" else {}))
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=task)
    binding = review_operation_binding(request, slot, operation)
    persist_call(root, task_id=task, call_id=f"{operation}_prompt", call_type="plan_review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)},
                 manifest={"review_operation_binding": binding})
    state = _v2(closed=False, blocking=())
    state["waves"][0].update(retry_key=request.retry_key, custody_pending=True, actors=[{
        "slot_id": "a", "model": "m", "route": route, **({"retrieves": True} if route == "api_chat" else {}),
        "operation_id": operation, "operation_state": "in_flight", "late_result_pending": True, "ok": False,
        "recovery_binding": {**binding, "pending_invocation_id": "inv-a"}}])
    ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="old-wave",
                                   data=f"evidence of {task}".encode(), extension="txt", loose=True)
    seed_result(root, task, {"status": "completed", "plan_review_state": state, **fields})
    return binding, task_artifact_dir_path(root, task) / ref["path"]


def _seat_outcome(root, task, binding, usage=None, **changed):
    """Seat ``a``'s outcome as its producer persists it (``review_substrate._persist_producer_outcome``): a settled
    answer whose binding is the seat's BINDING as CHANGED, with USAGE."""
    from ouroboros.observability import persist_call

    bound = {**binding, "pending_invocation_id": "inv-a", **changed}
    persist_call(root, task_id=task, call_id=f"{bound['operation_id']}_response", call_type="plan_review_response",
                 payload={"message": {"content": "NO_FINDINGS"}, "usage": dict(usage or {}), "producer_outcome": {
                     "slot_id": "a", "model": "m", "status": "ok", "operation_id": bound["operation_id"],
                     "operation_state": "late_settled", "recovery_binding": bound}},
                 manifest={"surface": "plan_review", "slot_id": "a", "model": "m", "producer_complete": True,
                           "review_operation_binding": bound})


@pytest.mark.parametrize("source", [
    pytest.param("current", id="False"),
    pytest.param("old_replace", id="True"),
    pytest.param("schema_15", id="schema-15"),
])
def test_legacy_reader_keeps_neighbours_first_page_shared_blob_until_exact_outcome(harness, monkeypatch, source):
    from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance, maintenance_jobs, store
    from ouroboros.store_hot_facts import run_hot_facts
    from ouroboros.store_import import upgrade_current_schema
    from tests.test_evidence_packs import _task

    root, name, owner = harness.drive, "evidence_packing", "older"
    shared, own = b'{"content":"shared"}', b'{"content":"neighbour only"}'
    _task(root, owner, blobs=1, payloads=[shared])
    binding, handle = _legacy_wave_task(root, owner, route="api_chat")
    with store.open_store(root, write=source != "current") as txn:
        assert txn.row(owner, "review_collection_pending", "plan_collection_pending", "legacy_plan_reader") == (0, 0, 1)
        if source == "old_replace":  # previous store_task's REPLACE omitted this column, without changing the body format
            columns = ",".join(row["name"] for row in txn.conn.execute("PRAGMA table_info(tasks)")
                               if row["name"] != "legacy_plan_reader")
            txn.conn.execute(f"INSERT OR REPLACE INTO tasks ({columns}) SELECT {columns} FROM tasks WHERE task_id=?",
                             (owner,))
            assert txn.row(owner, "legacy_plan_reader") is None
        if source == "schema_15":  # recreate the earlier schema, not just its version stamp or an old writer's NULL
            old_body = txn.body_text(owner)
            txn.conn.execute("DROP INDEX tasks_underived_legacy_plan_reader")
            txn.conn.execute("DROP INDEX tasks_legacy_plan_readers")
            txn.conn.execute("ALTER TABLE tasks DROP COLUMN legacy_plan_reader")
            txn.conn.execute("UPDATE meta SET value='15' WHERE key='schema_version'")
    if source == "schema_15":
        with store.open_store(root, write=False) as txn:
            assert txn.meta("schema_version") == 15
            assert "legacy_plan_reader" not in {row["name"] for row in txn.conn.execute("PRAGMA table_info(tasks)")}
        upgrade_current_schema(root)
        with store.open_store(root, write=False) as txn:
            assert txn.meta("schema_version") == store.SCHEMA_VERSION
            indexes = {row["name"] for row in txn.conn.execute("PRAGMA index_list(tasks)")}
            assert {"tasks_underived_legacy_plan_reader", "tasks_legacy_plan_readers"} <= indexes
            assert txn.row(owner, "legacy_plan_reader") is None and txn.body_text(owner) == old_body

    # REPLACE allocates a fresh rowid to older. Write the neighbour last so the real census sees it first.
    (shared_ref, own_ref), _ = _task(root, "newer", blobs=2, payloads=[shared, own])
    shared_path, own_path = (Path(ref["path"]) for ref in (shared_ref, own_ref))
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    assert [task for _, task, _ in packer.census_page(root)] == ["newer"]
    portions, packing = [], packer._pack_portion

    def observed(drive, ids, *args, **kwargs):
        first = not portions
        if first:
            assert ids == {"newer"}, "the sharer must not be classified by its ordinary census page yet"
        portions.append(ids)
        result = packing(drive, ids, *args, **kwargs)
        if first:
            assert packs.published_generations(root, "newer")
            assert gzip.decompress(shared_path.read_bytes()) == shared and handle.exists()
        return result

    monkeypatch.setattr(packer, "_pack_portion", observed)
    first = maintenance.run_job(root, name)
    assert portions and packs.published_generations(root, "newer")
    assert gzip.decompress(shared_path.read_bytes()) == shared and handle.exists()
    if source != "current":
        assert first["state"] == "pending" and own_path.exists()
        assert "newer" in maintenance_jobs.job(root, name)["pending"]
        run_hot_facts(root)
        with store.open_store(root, write=False) as txn:
            assert txn.row(owner, "legacy_plan_reader") == 1
        assert maintenance.due(root, lane="packing") == [name]
        maintenance.run_job(root, name)
    assert not own_path.exists() and gzip.decompress(shared_path.read_bytes()) == shared
    _seat_outcome(root, owner, binding)
    assert maintenance.due(root, lane="packing") == [name]
    maintenance.run_job(root, name)
    assert not shared_path.exists() and not handle.exists() and packs.blob_bytes(root, shared_ref) == shared


def test_a_held_legacy_seat_is_released_only_by_its_own_ended_outcome_and_wakes_the_lane(harness):
    """The packing job keeps each task an earlier-schema wave holds in its row (``held``, with its folders and its owed
    seat's call files) and rests. A seat's outcome written later wakes the lane by those stats alone, and its pass reads
    each moved task's outcome as the seat's own collector does (``review_operation.recover_review_producer``): the API
    seat whose operation's producer-complete outcome is bound as the seat and its prompt recorded, and settled, packs.
    Each other keeps its file and its place in ``held``: an outcome of another operation, bound to another request,
    still in flight (its invocation pending), of another invocation than the seat recorded, a session's that no
    delegated invocation on record names, and the task nothing was written for."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance, maintenance_jobs

    root, name = harness.drive, "evidence_packing"
    harness.monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    tasks = ("settled", "other-operation", "other-binding", "in-flight", "other-invocation", "session", "silent")
    made = {task: _legacy_wave_task(root, task, route="agent_session" if task == "session" else "api_chat")
            for task in tasks}
    assert maintenance.run_job(root, name)["state"] == "done"
    assert sorted(maintenance_jobs.job(root, name)["held"]) == sorted(made)
    assert maintenance.due(root, lane="packing") == []
    for task, changed in (("settled", {}), ("session", {}), ("other-operation", {"operation_id": "op-b"}),
                          ("other-binding", {"request_key": "another request"}),
                          ("in-flight", {"usage": {"pending_invocation_id": "inv-a"}}),
                          ("other-invocation", {"pending_invocation_id": "inv-b"})):
        _seat_outcome(root, task, made[task][0], **changed)
    waiting = sorted(set(tasks) - {"settled"})
    assert sorted(packer.moved_holds(root, maintenance_jobs.job(root, name)["held"])) == sorted(set(tasks) - {"silent"})
    assert maintenance.due(root, lane="packing") == [name] and maintenance.run_job(root, name)["state"] == "done"
    assert not made["settled"][1].exists() and len(packs.published_generations(root, "settled")) == 1
    for task in waiting:
        assert made[task][1].read_bytes() == f"evidence of {task}".encode()
        assert not packs.published_generations(root, task)
    assert sorted(maintenance_jobs.job(root, name)["held"]) == waiting
    maintenance.run_job(root, name)  # the look its unlinks owe
    assert maintenance.due(root, lane="packing") == [] and made["silent"][1].exists()


@pytest.mark.parametrize("request_state", ["missing", "different", "same"])
def test_legacy_session_continuation_retries_only_unknown_request(harness, monkeypatch, request_state):
    from types import SimpleNamespace

    from ouroboros import delegate_custody, evidence_packer as packer, maintenance, maintenance_jobs

    root, task, name = harness.drive, "continued", "evidence_packing"
    binding, handle = _legacy_wave_task(root, task)
    anchor = {**binding, "task_id": task, "root_task_id": task, "run_id": "run-parent", "state": "started"}
    successor = {**anchor, "run_id": "run-child"}
    successor["request"] = {"missing": None, "different": {"continueFrom": "wrong"},
                            "same": {"continueFrom": "run-parent"}}[request_state]
    monkeypatch.setattr(delegate_custody, "invocation_record", lambda _root, token:
                        anchor if token == "inv-a" else successor)
    monkeypatch.setattr(delegate_custody, "lookup", lambda *_:
                        (delegate_custody.OWNED, SimpleNamespace(continuation_of="run-parent", invocation_id="inv-b")))
    _seat_outcome(root, task, binding, usage={"delegated_run_id": "run-child"})
    maintenance.run_job(root, name)
    holds = maintenance_jobs.job(root, name).get("held") or {}
    assert handle.exists() is (request_state != "same")
    if request_state == "missing":
        assert holds[task]["retry"] is True
        successor["request"] = {"continueFrom": "run-parent"}
        assert packer.moved_holds(root, holds, retry=True) == [task]  # request CAS arrived without changing call manifests
        assert maintenance.due(root, lane="packing", retry_child_fault=True) == [name]
        maintenance.run_job(root, name, retry=True)
        assert not handle.exists()
    elif request_state == "different":
        assert isinstance(holds[task], list) and not packer.moved_holds(root, holds, retry=True)


@pytest.mark.parametrize("facts", ["0/0", "0/NULL"])
def test_an_outcome_written_while_its_seat_is_read_still_wakes_the_hold(harness, monkeypatch, facts):
    """A hold keeps its task's folders as statted before the seat was read, whichever branch read it (a 0/0 row at its
    census stamp; a plan fact a schema upgrade left unknown, ``store_import._upgrade_review_collection``, by its
    classification), and the seat's response and error call files as statted before its outcome was read: an outcome
    the producer writes just after that read found none is a new file, which alone names the task whatever its folder's
    timestamp can show (a coarse clock may repeat one), so the lane wakes and the next pass packs the task."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance, maintenance_jobs, store

    root, name = harness.drive, "evidence_packing"
    harness.monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    binding, file = _legacy_wave_task(root, "racing", route="api_chat")
    if facts == "0/NULL":
        with store.open_store(root, write=True) as txn:
            txn.conn.execute("UPDATE tasks SET plan_collection_pending=NULL WHERE task_id='racing'")
    read, written = packer._operation_settled, []

    def read_then_written(drive, task, actor, *rest):
        ended = read(drive, task, actor, *rest)
        if not written:
            written.append(_seat_outcome(drive, task, binding))
        return ended

    with monkeypatch.context() as patch:
        patch.setattr(packer, "_operation_settled", read_then_written)
        assert maintenance.run_job(root, name)["state"] == "done"
    held = maintenance_jobs.job(root, name)["held"]
    receipts = held["racing"][2:]  # after the two folders: the seat's call files, statted before its read found none
    assert written and list(held) == ["racing"] and file.exists()
    local = [(os.path.basename(entry[0]), entry[1:]) for entry in receipts if os.path.dirname(entry[0]) == os.path.join("observability", "calls", "racing")]
    assert local[:2] == [("op-a_response.json", [0]), ("op-a_error.json", [0])], held
    assert packer.moved_holds(root, {"racing": receipts}) == ["racing"] and packer.moved_holds(root, held) == ["racing"]
    assert maintenance.due(root, lane="packing") == [name] and maintenance.run_job(root, name)["state"] == "done"
    assert not file.exists() and len(packs.published_generations(root, "racing")) == 1


@pytest.mark.parametrize("source", ["retained", "transient"])
def test_legacy_hold_wakes_for_the_retained_result_or_its_recovered_proof(harness, monkeypatch, source):
    from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance, maintenance_jobs, observability
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes

    root, name, task = harness.drive, "evidence_packing", "legacy"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    binding, file = _legacy_wave_task(root, task, route="api_chat")
    raw = b"retained\x00evidence\n"
    ref = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="exact", data=raw, extension="txt")
    if source == "retained":
        receipt_root = root / "state" / "headless_tasks" / task / "data"
        assert maintenance.run_job(root, name)["state"] == "done"
        assert file.exists() and maintenance.due(root, lane="packing") == []
        _seat_outcome(receipt_root, task, binding)
    else:
        _seat_outcome(root, task, binding)
        read = observability.read_blob_ref
        manifest, _, _ = observability.read_call_payload(root, task_id=task, call_id="op-a_response")
        blocked = manifest["full_payload_ref"]["sha256"]

        def unavailable(drive, payload_ref, **kwargs):
            if payload_ref["sha256"] == blocked:
                raise packs.EvidenceUnavailable("temporarily unreadable producer CAS", reason="busy")
            return read(drive, payload_ref, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(observability, "read_blob_ref", unavailable)
            assert maintenance.run_job(root, name)["state"] == "done"
            assert file.exists() and maintenance.due(root, lane="packing", retry_child_fault=True) == []
        held = maintenance_jobs.job(root, name)["held"]
        assert packer.moved_holds(root, held) == [] and maintenance.due(root, lane="packing") == []
    retry = source == "transient"
    assert maintenance.due(root, lane="packing", retry_child_fault=retry) == [name]
    assert maintenance.run_job(root, name, retry=retry)["state"] == "done"
    assert not file.exists() and len(packs.published_generations(root, task)) == 1
    assert read_actor_source_bytes(root, task, ref) == raw
    assert maintenance_jobs.job(root, name)["held"] is None


def test_a_census_killed_past_a_saved_place_still_names_the_task_it_held_before_that_place(harness, monkeypatch):
    """A whole census saves each place it got to with the tasks it holds for a legacy reader (``held``): killed past
    that place, the next run goes on from it and never reads the held task's page again, yet the task stays named, so
    its seat's outcome written later wakes the lane by its call file and the task packs."""
    from ouroboros import evidence_packer as packer, evidence_packs as packs, maintenance, maintenance_jobs
    from ouroboros.artifacts import store_actor_source_bytes
    from tests._store_shared import seed_result

    root, name = harness.drive, "evidence_packing"
    harness.monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(packer, "CENSUS_PAGE", 1)
    store_actor_source_bytes(root, "plain", category="context_checkpoints", source_id="cp", data=b"plain",
                             extension="txt")
    seed_result(root, "plain", {"status": "completed"})
    binding, file = _legacy_wave_task(root, "held-first", route="api_chat")  # written last: the census's first page
    pack = packs.pack_task

    def killed(drive, task, **kwargs):
        if task == "plain":
            raise KeyboardInterrupt("the child is killed on the next page")
        return pack(drive, task, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(packs, "pack_task", killed)
        with pytest.raises(KeyboardInterrupt):
            maintenance.run_job(root, name)
    row = maintenance_jobs.job(root, name)
    assert row["cursor"] and list(row["held"]) == ["held-first"] and file.exists()
    _seat_outcome(root, "held-first", binding)
    assert packer.moved_holds(root, row["held"]) == ["held-first"]
    assert maintenance.run_job(root, name) is not None and not file.exists()
    assert len(packs.published_generations(root, "held-first")) == 1


@pytest.mark.parametrize("cause", ["rewritten", "unreadable"])
def test_a_legacy_row_whose_exact_body_is_not_at_hand_is_neither_packed_nor_recorded_looked_at(harness, monkeypatch,
                                                                                                  cause):
    """A 0/0 row's body is read by its write: a cost refresh written between the census and that read, or a body that
    cannot be read, proves no seat absent. The task waits unpacked (``deferred``), is not recorded as looked at, and
    is named among the pass's ``held``; the next pass reads its body and holds it for its wave."""
    from ouroboros import evidence_packer as packer
    from ouroboros.task_results import load_task_result
    from tests._store_shared import seed_result

    root = harness.drive
    _binding, file = _legacy_wave_task(root, "task-1")
    read, calls = packer._row_body, []

    def body_of(r, task, row):
        calls.append(task)
        if len(calls) == 1 and cause == "unreadable":
            return None
        if len(calls) == 1:  # a cost refresh of the same body lands between the census and this read
            seed_result(r, task, {**load_task_result(r, task), "cost_usd": 1.25})
        return read(r, task, row)

    with monkeypatch.context() as patch:
        patch.setattr(packer, "_row_body", body_of)
        first = packer.run_pass(root)
    assert (first["deferred"], first["packed"], first["unlinked"], first["swept"]) == (1, 0, 0, 0), first
    assert list(first["held"]) == ["task-1"] and file.read_bytes() == b"evidence of task-1"
    again = packer.run_pass(root)
    assert (again["reading"], again["deferred"], again["packed"]) == (1, 0, 0), again
    assert list(again["held"]) == ["task-1"] and file.read_bytes() == b"evidence of task-1"

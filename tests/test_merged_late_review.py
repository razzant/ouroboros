"""Late review facts join actual merge receipts, mailbox delivery and passive card history."""
import asyncio
import copy
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from urllib.parse import quote, urlencode

import pytest

from ouroboros import dialogue_store, merge_receipts, review_ledger, review_pause
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.gateway.history import make_chat_history_endpoint
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.task_store import patch_document
from tests.group_run import run_in_group
from ouroboros.tools import github
from tests import test_pr_merge_receipts as merges, test_receptive_commit_review as receptive
from tests.test_review_seat_outcome import _body
from tests.test_task_review_sources import client_for

world = merges.world
author = receptive.author


def _record(root, task_id, record_id="late-merge-review", *, head=merges.HEAD):
    return review_ledger.write_record(root, review_ledger.ReviewLedgerRecord(
        record_id=record_id, task_id=task_id, state="pending",
        subject={"kind": "base..head", "head": head, "base": merges.BASE},
        verdict={"aggregate": "NOT_PERFORMED"}, panel={"seats": [{"seat_id": "critic"}]}))


def _fail(root, record):
    source = review_ledger.retain_text_source(root, record["task_id"], record_id=record["record_id"],
        seat_id="critic", role="response", part="change", text="# Review\nFAIL: rollback loses data.\nREPORT-END")
    return review_ledger.revise_record(root, record["record_id"], lambda now: {
        **now, "state": "settled", "verdict": {"aggregate": "FAIL", "per_row": {"critic": "FAIL"}},
        "rows": [{"seat_id": "critic", "status": "responded", "source_refs": [source]}]})


@pytest.mark.parametrize("case", ["merged", "changed_head", "changed_head_delta", "queued", "other_record", "absent"])
def test_only_an_observed_merge_under_the_same_record_is_selected_without_writes(world, case):
    changed, delta = case.startswith("changed_head"), case == "changed_head_delta"
    record = _record(world.root, "merge-task", head="e" * 40 if changed else merges.HEAD)
    if case != "absent":
        world.gh.merge = "queued" if case == "queued" else "ok"
        merges._merge(world, review_record_id=record["record_id"], review_scope="delta" if delta else "full")
    before = load_task_result(world.root, "merge-task")
    asked = "another-review" if case == "other_record" else record["record_id"]
    found = merge_receipts.merged_under_record(world.root, "merge-task", asked)
    assert len(found) == (1 if changed or case == "merged" else 0)
    if found:
        assert found[0]["outcome"]["merge_sha"] == merges.MERGE
        words = merge_receipts.review_settlement_words(found, "7", 2)[0]
        assert "review dispatch unconfirmed." in words
        assert ("declared review scope: latest changes only" in words) is delta
        assert ("The head in the review record is another commit." in words) is changed
        assert "earlier code" not in words and "This review was for" not in words
        if changed:
            assert words.endswith("Coverage: delta_only." if delta else "Coverage: unknown.")
        found[0]["number"] = 999  # returned values cannot mutate the stored receipt
    assert load_task_result(world.root, "merge-task") == before


def _history(root, chat_id=7):
    return json.loads(asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={"chat_id": str(chat_id)}))).body)


@pytest.mark.parametrize("case", ["late_fail", "queued", "fail_at_merge"])
def test_card_history_reads_later_fail_with_a_working_saved_report_link_and_no_publication(world, case):
    record = _record(world.root, "merge-task", head="e" * 40 if case == "late_fail_changed_head" else merges.HEAD)
    if case == "fail_at_merge":
        record = _fail(world.root, record)
    world.gh.merge = "queued" if case == "queued" else "ok"
    merges._merge(world, review_record_id=record["record_id"])
    event = world.ctx.pending_events[0]
    dialogue_store.append(world.root, "progress", {**event, **event["progress_meta"], "type": "task_progress"})
    before = _history(world.root)
    if case == "other_record":
        _fail(world.root, _record(world.root, "merge-task", "unrelated-review"))
    elif case == "fail_at_merge":
        review_ledger.revise_record(world.root, record["record_id"], lambda now: {**now, "waiting": {"seen": True}})
    else:
        _fail(world.root, record)
        if case == "no_source":
            review_ledger.revise_record(world.root, record["record_id"], lambda now: {**now,
                "rows": [{**seat, "source_refs": []} for seat in now["rows"]]})
        if case in {"pass", "pending"}:
            review_ledger.revise_record(world.root, record["record_id"], lambda now: {**now,
                "state": "pending" if case == "pending" else "settled", "verdict": {"aggregate": "NOT_PERFORMED" if case == "pending" else "PASS"}})
    receipts, calls, events = copy.deepcopy(merges._receipts(world)), list(world.gh.calls), list(world.ctx.pending_events)
    after = _history(world.root)
    old, = [row for row in before["messages"] if row.get("card_row_id")]
    row, = [row for row in after["messages"] if row.get("card_row_id")]
    assert len(after["messages"]) == len(before["messages"])
    assert all(row[key] == old[key] for key in ("history_id", "card_row_id", "card_row_revision", "ts"))
    agent_text = merge_receipts.card_row_text(receipts[0], codes=True)
    assert merge_receipts.card_row_text(receipts[0], codes=True, later_review=row.get("late_evidence")) == agent_text
    if case in {"late_fail", "late_fail_changed_head"}:
        assert row["text"].startswith(old["text"] + "\nIts later review: FAIL")
        if case == "late_fail_changed_head":
            head, detail, later = row["text"].splitlines()
            assert head.endswith(" · earlier version reviewed") and row["text"].count("earlier version reviewed") == 1
            assert "earlier code" in detail and "does not cover what merged" in detail
            assert later == "Its later review: FAIL."
        selected = row["late_evidence"]["review_source"]
        assert selected["record_id"] == record["record_id"] and selected["seat_id"] == "critic"
        path = "/".join(quote(selected[key], safe="") for key in ("task_id", "record_id", "seat_id"))
        task, rec, seat = path.split("/")
        url = f"/api/tasks/{task}/reviews/{rec}/{seat}?" + urlencode({key: selected[key] for key in ("role", "part", "sha256")})
        with client_for(world.root) as client:
            response = client.get(url)
        assert response.status_code == 200 and response.text.endswith("REPORT-END")
        fixture = world.root / "late-merge-projection.json"
        fixture.write_text(json.dumps({"before": old, "after": row}), encoding="utf-8")
        result = run_in_group([shutil.which("node"), "--test", "--test-name-pattern=retained merge row refreshes",
                              "web/tests/chat_card_row_placement.test.js"], cwd=Path(__file__).resolve().parents[1],
                             env={**os.environ, "LATE_MERGE_PROJECTION": str(fixture)}, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
    elif case == "no_source":
        assert row["text"] == old["text"] + "\nIts later review: FAIL."
        assert "review_source" not in row["late_evidence"]
    else:
        assert row["text"] == old["text"]
    assert merges._receipts(world) == receipts and world.gh.calls == calls and world.ctx.pending_events == events


@pytest.mark.parametrize("ended_first", [False, True])
def test_late_fail_names_the_merge_in_mail_and_the_frozen_room_mark(author, monkeypatch, ended_first):
    a = author
    chat = a.reviewer.chat
    def fail_after_real_dispatch(*args, **kwargs):
        _answer, usage = chat(*args, **kwargs)
        return {"content": _body(True)}, usage
    monkeypatch.setattr(a.reviewer, "chat", fail_after_real_dispatch)
    wait, _attempt = receptive._leave_wave_by_mail(a)
    from ouroboros.projects_registry import get_project
    room = str(get_project(a.data, "alpha")["chat_id"])
    write_task_result(a.data, receptive.TASK, "running", chat_id=int(room))
    # A merge may happen while this paid review still runs. The real tool records its own facts.
    fake = merges.FakeGh(a.data)
    monkeypatch.setattr(github, "_gh_run", fake)
    ctx = SimpleNamespace(task_id=receptive.TASK, drive_root=a.data, task_metadata={}, repo_dir=a.repo,
                          current_chat_id=int(room), pending_events=[])
    assert "merge: merged" in github._pr_merge(ctx, number=7, method="squash", expected_head_sha=merges.HEAD,
                                              review_record_id=wait["record_id"])
    receipt, = merge_receipts.task_receipts(a.data, receptive.TASK)
    chat_rows = lambda room: [(r.get("history_id"), r["text"]) for r in _history(a.data, room)["messages"]]
    before_room, before_main = chat_rows(room), chat_rows(1)
    if ended_first:
        write_task_result(a.data, receptive.TASK, "completed", result="Merged before review settled.")
    a.reviewer.release()
    if not ended_first:
        notice, = receptive.until(lambda: receptive._notices(a))
        assert "PR #7" in notice["text"] and merges.MERGE in notice["text"] and f"Room {room}" in notice["text"]
        assert "reads FAIL" in notice["text"] and "That review call committed or applied nothing" in notice["text"]
        write_task_result(a.data, receptive.TASK, "completed", result="Read the late review.")
        from ouroboros.late_review_marks import replay_owed_late_reviews
        replay_owed_late_reviews(a.data)
    mark, = receptive.until(lambda: receptive._late_marks(a.data))
    assert f"Room {room}" not in mark["text"]
    assert mark["room_id"] == room and "PR #7" in mark["text"] and "Its record now reads FAIL" in mark["text"]
    frozen = read_actor_source_bytes(a.data, receptive.TASK, mark["target_ref"])
    source = json.loads(frozen)
    assert source["merged_under_record"] == [receipt] and source["room_id"] == room
    assert source["review_revision"] > receipt["review"]["record"]["revision"]
    # Publication/readback enrichment and later routing cannot change this settlement's identity or room.
    patch_document(a.data, receptive.TASK, lambda row: {**row, "chat_id": 1,
        "merge_receipts": [{**r, "revision": r["revision"] + 1, "number": 88} for r in row["merge_receipts"]]})
    assert review_pause.ended_left_review(receptive._left_record(a, wait)) == "unchanged"
    assert receptive._late_marks(a.data) == [mark]
    assert read_actor_source_bytes(a.data, receptive.TASK, mark["target_ref"]) == frozen
    assert chat_rows(room) == before_room and chat_rows(1) == before_main, "the late review adds no chat row"
    assert len(ctx.pending_events) == 1 and len([c for c in fake.calls if merges.sent(c)]) == 1


def test_failed_publication_replays_the_frozen_source_and_room_before_reading_new_merge_facts(world, monkeypatch):
    from ouroboros import late_review_marks as late

    record = _record(world.root, "merge-task")
    merges._merge(world, review_record_id=record["record_id"])
    settled = _fail(world.root, record)
    write_task_result(world.root, "merge-task", "completed", chat_id=1)
    left = {"surface": "commit", "task_id": "merge-task", "record_id": record["record_id"], "retry_key": "left",
            "drive_root": str(world.root), "attempt": 1}
    frozen = review_pause._left_review_mark(left, None, [], "", settled)
    with monkeypatch.context() as fail:
        fail.setattr(late, "_publish", lambda root, mark_id, facts: late.LateReviewMark("failed", mark_id))
        assert late.publish_late_review(world.root, frozen).status == "failed"
    patch_document(world.root, "merge-task", lambda row: {**row, "chat_id": 777, "merge_receipts": []})
    monkeypatch.setattr(review_pause, "_left_seats", lambda *_, **__: pytest.fail("a settled publication was recomposed"))
    assert review_pause.ended_left_review(left) == "saved"
    mark, = receptive._late_marks(world.root)
    assert mark["room_id"] == "1" and mark["target_ref"] == {**frozen["source_ref"], "task_id": "merge-task"}
    source = json.loads(read_actor_source_bytes(world.root, "merge-task", mark["target_ref"]))
    assert len(source["merged_under_record"]) == 1


@pytest.mark.parametrize("fault", ["room", "receipts", "missing-number"])
def test_merge_enrichment_cannot_lose_the_reviewers_mail(author, monkeypatch, fault):
    from ouroboros import late_review_marks as late

    a = author
    wait, _ = receptive._leave_wave_by_mail(a)
    fake = merges.FakeGh(a.data)
    monkeypatch.setattr(github, "_gh_run", fake)
    ctx = SimpleNamespace(task_id=receptive.TASK, drive_root=a.data, task_metadata={}, repo_dir=a.repo,
                          current_chat_id=1, pending_events=[])
    github._pr_merge(ctx, number=7, method="squash", expected_head_sha=merges.HEAD, review_record_id=wait["record_id"])
    def unreadable(*args, **kwargs):
        raise OSError("unreadable review enrichment")
    if fault == "room":
        monkeypatch.setattr(late, "owning_room", unreadable)
    elif fault == "receipts":
        monkeypatch.setattr(merge_receipts, "merged_under_record", unreadable)
    else:
        patch_document(a.data, receptive.TASK, lambda row: {**row,
            "merge_receipts": [{k: v for k, v in r.items() if k != "number"} for r in row["merge_receipts"]]})
    a.reviewer.release()
    notice, = receptive.until(lambda: receptive._notices(a))
    assert "[Review settled]" in notice["text"] and "Re-issue" in notice["text"]
    if fault != "missing-number":
        assert "was already merged" not in notice["text"]
    receptive.until(lambda: wait.get("noticed") is True)


def test_unsettled_merge_words_do_not_invent_a_settlement_revision(world):
    record = _record(world.root, "merge-task")
    merges._merge(world, review_record_id=record["record_id"])
    words = merge_receipts.review_settlement_words(merges._receipts(world), None, None)
    assert "Room unconfirmed" in words[0] and "None" not in words[0] and "at settlement" not in words[0]


def test_an_unreadable_frozen_mark_does_not_recompose_or_lose_its_pending_publication(world, monkeypatch):
    from ouroboros import late_review_marks as late

    record = _record(world.root, "merge-task")
    write_task_result(world.root, "merge-task", "completed", chat_id=1)
    left = {"surface": "commit", "task_id": "merge-task", "record_id": record["record_id"], "retry_key": "left",
            "drive_root": str(world.root), "attempt": 1}
    frozen = review_pause._left_review_mark(left, None, [], "", _fail(world.root, record))
    with monkeypatch.context() as fail:
        fail.setattr(late, "_publish", lambda root, mark_id, facts: late.LateReviewMark("failed", mark_id))
        assert late.publish_late_review(world.root, frozen).status == "failed"
    monkeypatch.setattr(review_pause, "_left_seats", lambda *_, **__: pytest.fail("unreadable custody must not be recomposed"))
    with monkeypatch.context() as fail:
        def unreadable(*args, **kwargs):
            raise OSError("unreadable mark")
        fail.setattr(late.ChronicleStore, "get", unreadable)
        assert late.replay_settled_late_review(world.root, review_pause._left_mark_id(left)).status == "failed"
    assert review_pause.ended_left_review(left) == "saved"


@pytest.mark.parametrize(("room_state", "merged"), [("unreadable", False), ("unproven", True)])
def test_an_unreadable_room_stays_owed_but_proven_absence_publishes_roomless(world, monkeypatch, merged, room_state):
    """Retry an unreadable binding; list proven absence once without putting a mark or prose in Main."""
    from ouroboros import late_review_marks as late, review_operation, store
    from tests.test_late_review_marks import _ctx, _memory_read, room_text

    record = _record(world.root, "merge-task")
    if merged:
        merges._merge(world, review_record_id=record["record_id"])
    _fail(world.root, record)
    write_task_result(world.root, "merge-task", "completed", chat_id=1)
    left = {"surface": "commit", "task_id": "merge-task", "record_id": record["record_id"], "retry_key": "left",
            "drive_root": str(world.root), "attempt": 1}
    mark_id = review_pause._left_mark_id(left)
    assert review_pause._owe_left_review(left)
    monkeypatch.setattr(review_operation, "controller_state", lambda *_: "dead")

    def owed():
        with store.open_store(world.root, write=False) as txn:
            return txn.get_row(late.OWED_SET, mark_id)

    def room(*args, **kwargs):
        if room_state == "unreadable":
            raise OSError("room registry temporarily unreadable")
        return None  # a successful read that proves no owning room

    with monkeypatch.context() as fault:
        fault.setattr(late, "owning_room", room)
        outcome = late.replay_owed_late_reviews(world.root)
    if room_state == "unproven":
        assert outcome == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
        mark, = receptive._late_marks(world.root)
        assert (mark["id"], mark["room_id"]) == (mark_id, "")
        assert "PR #7" not in mark["text"] and owed() is None
        ctx = _ctx(world.root, "main1", direct=True)
        listed = _memory_read(ctx, room_id="late_reviews")
        assert "Without a room: 1" in listed and mark_id in listed and "PR #7" not in listed
        assert mark_id not in room_text(world.root, {"id": "main-turn", "chat_id": 1})
        retained = json.loads(read_actor_source_bytes(world.root, "merge-task", mark["target_ref"]))
        assert [receipt["number"] for receipt in retained["merged_under_record"]] == [7]
        with monkeypatch.context() as fault:
            fault.setattr(late, "owning_room", room)
            assert late.replay_owed_late_reviews(world.root)["settled"] == 0
        assert owed() is None and receptive._late_marks(world.root) == [mark]
        return

    assert receptive._late_marks(world.root) == []
    assert outcome == {"settled": 0, "waiting": 0, "retired": 0, "failed": 1}
    frozen = owed()["record"]
    assert "room_id" not in frozen, "a failed lookup is not an observed absence"
    source = read_actor_source_bytes(world.root, "merge-task", frozen["source_ref"])
    assert "room_id" not in json.loads(source)
    assert late.replay_owed_late_reviews(world.root) == {"settled": 1, "waiting": 0, "retired": 0, "failed": 0}
    mark, = receptive._late_marks(world.root)
    assert mark["room_id"] == "1" and mark["target_ref"]["sha256"] == frozen["source_ref"]["sha256"]
    assert read_actor_source_bytes(world.root, "merge-task", mark["target_ref"]) == source
    assert owed() is None and late.replay_owed_late_reviews(world.root)["settled"] == 0


def test_a_merge_naming_another_works_record_is_noted_on_it_alone_and_changes_no_card(world):
    """1A RQ1 (Fable F1/F2, Astra F7/F10): a merge naming a record another task reviewed (a parent merging its child's
    change) keeps that merge on the record (``merged_under``), so the owning work's own reading concludes it; the
    merging task's accounts are told by the family alone, so the foreign record enters none of its rows and no gap,
    and no body returns as news. The note, and the author's later word, each name the revision they wrote: the card
    reads no later review from them (RQ1D, Astra D12), while a real later seat settlement still is one, an adviser's
    own verdict beside an unchanged counted verdict included, and a word after it leaves the card on that settlement's
    revision (RQ1M, Astra M3). A repeated readback of the receipt notes nothing."""
    from ouroboros import review_history_view as view
    from ouroboros.review_doctrine import MERGED_UNDER_KEY
    from ouroboros.review_history import review_dispute_history

    rid = review_ledger.write_record(world.root, review_ledger.ReviewLedgerRecord(
        record_id="child-review", task_id="child-task", state="settled",
        subject={"kind": "base..head", "head": merges.HEAD, "base": merges.BASE, "root": str(world.root / "child")},
        verdict={"aggregate": "PASS"}, panel={"seats": [{"seat_id": "critic"}]}))["record_id"]
    world.ctx._pending_review_context = {}
    merges._merge(world, review_record_id=rid)
    receipt, = merges._receipts(world)
    noted = review_ledger.load_record(world.root, rid)
    assert noted[MERGED_UNDER_KEY] == [{"task_id": "merge-task", "receipt_id": receipt["receipt_id"], "pr": 7,
                                        "merged_at": receipt["outcome"].get("merged_at"), "revision": noted["revision"]}]
    assert world.ctx._pending_review_context == {"commit": ""}
    rows = view.review_context_updates(world.ctx, families=world.ctx._pending_review_context, messages=[])
    assert [view._review_index_identity(row) for row in rows] == [("commit", "accounts")] and rid not in rows[0]["content"]
    assert not view._resident_view(rows[0]).get("gaps")
    child = review_dispute_history(drive_root=world.root, repo_root=None, task_id="child-task", discover=True)
    assert child["concluded"][rid] == {"by": "merge_receipt", **{k: v for k, v in noted[MERGED_UNDER_KEY][0].items()
                                                                 if k != "revision"}}
    assert merge_receipts.card_row_projection(world.root, receipt)["late_evidence"] == {}
    review_ledger.revise_record(world.root, rid, lambda now: {**now, "author_conclusions": [{  # as the writer keeps it
        "state": "in_work", "rationale": "One more delivery.", "recorded_at": "2099-01-01T00:00:00+00:00",
        "revision": now["revision"] + 1}]})
    assert merge_receipts.card_row_projection(world.root, receipt)["late_evidence"] == {}
    merges._merge(world, review_record_id=rid)
    assert review_ledger.load_record(world.root, rid)["revision"] == noted["revision"] + 1  # the word only
    review_ledger.revise_record(world.root, rid, lambda now: {**now, "rows": [{"seat_id": "adviser", "status": "responded",
        "additional": True}], "verdict": {**now["verdict"], "per_row": {"critic": "PASS", "adviser": "FAIL"}}})
    late = merge_receipts.card_row_projection(world.root, receipt)["late_evidence"]  # the counted verdict still PASS
    assert late["kind"] == "merge_review" and late["verdict"] == "PASS" and late["revision"] == noted["revision"] + 2
    review_ledger.revise_record(world.root, rid, lambda now: {**now, "author_conclusions": [
        *now["author_conclusions"], {"state": "merged", "rationale": "Delivered.",
                                     "recorded_at": "2099-01-02T00:00:00+00:00", "revision": now["revision"] + 1}]})
    assert merge_receipts.card_row_projection(world.root, receipt)["late_evidence"] == late  # the settlement's revision
    review_ledger.revise_record(world.root, rid, lambda now: {**now, "verdict": {"aggregate": "FAIL"}})
    late = merge_receipts.card_row_projection(world.root, receipt)["late_evidence"]
    assert late["verdict"] == "FAIL" and late["revision"] == noted["revision"] + 4

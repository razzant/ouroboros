"""#3418 R4: the public ``review_status`` of a change, result or skill wave.

A wave attempt is read where its rows live (the canonical root, also for a task whose own drive is a child drive) and
offers only the $0 read of the record it actually read, through that record's own door: ``review_change`` with the
record's reference for a change or result wave (and for a skill record kept without its digest), ``skill_review`` with
the exact content hash for a skill wave. It never offers the commit door, a reference for a record it did not read,
or a continuation of another task's seats. A commit attempt keeps its own commit reference. A recorded Continue
successor on its own fork finds its predecessor's wave where its custody is, through the registered Continue chain.
"""
from __future__ import annotations

import copy
import json

import pytest

from ouroboros import review_ledger
from ouroboros.task_results import write_task_result

TOOL = {"change": "review_change", "result": "review_result", "skill": "review_skill"}
DIGEST = "h" * 64


def _ctx(tmp_path, task="author-task", *, split=False):
    """``split``: the task runs on a child drive and its canonical (budget) root keeps the ledger and wave rows."""
    from ouroboros.tools.registry import ToolContext

    canonical = tmp_path / "canonical"
    drive = tmp_path / "child" if split else canonical
    for root in {canonical, drive}:
        (root / "locks").mkdir(parents=True, exist_ok=True)
    meta = {"budget_drive_root": str(canonical)} if split else {}
    return ToolContext(repo_dir=tmp_path, drive_root=drive, task_id=task, task_metadata=meta), canonical


def _row(root, tool, *, record_id="", task="author-task", phase="review_only", status="reviewed", repo_key="/repo",
         attempt=1):
    from ouroboros.review_state import CommitAttemptRecord, update_state

    update_state(root, lambda state: state.record_attempt(CommitAttemptRecord(
        ts=f"2026-12-0{attempt}T00:00:00+00:00", commit_message="wave", status=status, phase=phase, task_id=task,
        repo_key=repo_key, tool_name=tool, attempt=attempt, paid=True, review_record_id=record_id,
        review_retry_key=f"review:{repo_key}:{tool}", triad_raw_results=[
            {"slot_id": "s1", "model_id": "openai/gpt-5", "status": "responded", "raw_text": "[]"}])))


def _wave(root, surface, *, task="author-task", digest=True, row_root=None, **row):
    """One settled wave record of ``surface`` on ``root`` and the attempt row that links it (on ``row_root``, else
    ``root`` too)."""
    from tests.test_review_ledger import _answer, _facts, _raw

    part = surface if surface in {"result", "skill"} else "change"
    rows = [_raw("s1", "openai/gpt-5", parts=(part,), answers={part: _answer(part)})]
    record = review_ledger.build_wave_record(_facts(rows, task_id=task), surface=surface, drive_root=root)
    if surface == "skill":
        subject = {key: value for key, value in dict(record.subject or {}).items() if key != "tree_sha"}
        record.subject = {**subject, "skill": "alpha", **({"tree_sha": DIGEST} if digest else {})}
    review_ledger.write_record(root, record)
    _row(row_root or root, TOOL[surface], record_id=record.record_id, task=task, **row)
    return record.record_id


def _status(ctx, repo_key="/repo", **filters):
    from ouroboros.tools.preflight_review import _handle_review_status

    return json.loads(_handle_review_status(ctx, repo_key=repo_key, **filters))


def _no_commit_door(status):
    assert (status.get("review_reference") or {}).get("surface") != "commit", status.get("review_reference")
    assert "commit_reviewed" not in status["next_step"], status["next_step"]


def _expected_reader(surface, record_id, *, digest=True):
    if surface == "skill" and digest:
        return {"tool": "skill_review", "arguments": {
            "skill": "alpha", "review_reference": {"record_id": record_id, "content_hash": DIGEST}}}
    return {"tool": "review_change", "arguments": {"review_reference": {
        "record_id": record_id, "task_id": "author-task", "surface": surface}, "read": True}}


@pytest.mark.parametrize("surface", ["result", "skill"])
def test_a_split_drive_author_sees_its_canonical_wave_and_is_offered_only_that_records_own_read(surface, tmp_path):
    """The wave's row and record live on the canonical root; the author runs on a child drive that holds neither. Its
    status selects the wave, reads its record and offers the record's own $0 door, never the commit door."""
    ctx, canonical = _ctx(tmp_path, split=True)
    record_id = _wave(canonical, surface)
    status = _status(ctx, tool_name=TOOL[surface])
    assert status["selected_commit_attempt"]["tool_name"] == TOOL[surface], status["selected_commit_attempt"]
    assert (status["wave_record"]["record_id"], status["wave_record"]["state"]) == (record_id, "settled")
    assert status["wave_reader"] == _expected_reader(surface, record_id)
    assert status["review_reference"] == status["wave_reader"]["arguments"]["review_reference"]
    assert status["wave_reader"]["tool"] in status["next_step"]
    _no_commit_door(status)


@pytest.mark.parametrize("phase,state", [("review_only", "reviewed"), ("late_wait", "reviewing")])
@pytest.mark.parametrize("surface", ["change", "result"])
def test_a_received_change_or_result_outcome_is_never_offered_the_commit_door(surface, phase, state, tmp_path):
    """A wave whose outcome was received (the phases that used to mint a ``surface=commit`` reference) gets its
    record's reference under its own surface and a next step that names no commit."""
    ctx, root = _ctx(tmp_path)
    record_id = _wave(root, surface, phase=phase, status=state)
    status = _status(ctx, tool_name=TOOL[surface])
    assert status["review_reference"] == {"record_id": record_id, "task_id": "author-task", "surface": surface}
    assert status["wave_reader"]["tool"] == "review_change"
    _no_commit_door(status)


@pytest.mark.parametrize("continued", [True, False])
@pytest.mark.parametrize("surface", ["change", "result", "skill"])
def test_a_recorded_continue_successor_reads_the_same_record_and_a_stranger_or_unrecorded_successor_nothing(
        surface, continued, tmp_path):
    """On the shared root, the author's recorded Continue successor is offered the same read-only door (a read; neither
    tool continues another task's seats); a stranger, and a successor whose Continue is not recorded, are told only
    that the record is not read, with no reference, no reader and no commit or review step."""
    from tests.test_review_record_reads import _tasks

    ctx, root = _ctx(tmp_path)
    record_id = _wave(root, surface)
    own = _status(ctx, tool_name=TOOL[surface])
    _tasks(root, continued=continued)
    successor, stranger = copy.copy(ctx), copy.copy(ctx)
    successor.task_id, stranger.task_id = "successor-task", "stranger-task"
    for reader in (successor, stranger):
        status = _status(reader, tool_name=TOOL[surface])
        assert status["selected_commit_attempt"]["task_id"] == "author-task"
        if continued and reader is successor:
            assert status["wave_record"] == own["wave_record"] and status["wave_reader"] == own["wave_reader"]
            assert status["wave_reader"] == _expected_reader(surface, record_id)
        else:
            assert set(status["wave_record"]) == {"not_read"}, status["wave_record"]
            assert "review_reference" not in status and "wave_reader" not in status, status
            assert "not read here" in status["next_step"], status["next_step"]
        _no_commit_door(status)


def test_an_older_skill_record_without_its_digest_is_read_through_review_change(tmp_path):
    """A skill record kept without its reviewed bytes cannot enter ``skill_review``'s reference read; the shared door
    that reads any skill record for its task and Continue chain (``review_change``) is offered instead."""
    ctx, root = _ctx(tmp_path)
    record_id = _wave(root, "skill", digest=False)
    status = _status(ctx, tool_name="review_skill")
    assert status["wave_reader"] == _expected_reader("skill", record_id, digest=False)
    _no_commit_door(status)


def test_a_wave_row_that_links_no_record_offers_nothing(tmp_path):
    """An older wave row without a record id: nothing is read, so no reference, reader or commit step is offered."""
    ctx, root = _ctx(tmp_path)
    _row(root, "review_result")
    status = _status(ctx, tool_name="review_result")
    assert "wave_record" not in status and "review_reference" not in status and "wave_reader" not in status
    assert "links no wave record" in status["next_step"], status["next_step"]
    _no_commit_door(status)


def test_an_unreadable_canonical_root_is_named_and_offers_nothing(tmp_path):
    from ouroboros.review_state import _STATE_RELPATH

    ctx, canonical = _ctx(tmp_path, split=True)
    _wave(canonical, "result")
    (canonical / _STATE_RELPATH).write_text("{not json", encoding="utf-8")
    status = _status(ctx, tool_name="review_result")
    assert status["canonical_attempts_unreadable"] and status["selected_commit_attempt"] is None, status
    assert "review_reference" not in status and "wave_reader" not in status


def test_commit_evidence_keeps_joining_change_rows_alone(tmp_path):
    """Only ``review_status`` widens the canonical join; its other caller (commit evidence) reads change rows alone."""
    from ouroboros.review_status_projection import with_canonical_change_attempts

    _ctx(tmp_path, split=True)
    canonical, child = tmp_path / "canonical", tmp_path / "child"
    _wave(canonical, "result")
    _wave(canonical, "change")
    joined, gap = with_canonical_change_attempts([], canonical, child, "author-task")
    assert gap == "" and [row.tool_name for row in joined] == ["review_change"]
    widened, _ = with_canonical_change_attempts([], canonical, child, "author-task",
                                                tools=("review_change", "review_result"))
    assert sorted(row.tool_name for row in widened) == ["review_change", "review_result"]


def test_a_received_commit_attempt_keeps_its_commit_reference(tmp_path):
    """Control: a commit attempt whose outcome was received still offers the commit door, with no wave read."""
    ctx, root = _ctx(tmp_path)
    _row(root, "commit_reviewed", record_id="rl-commit")
    status = _status(ctx, tool_name="commit_reviewed")
    assert status["review_reference"]["surface"] == "commit"
    assert status["review_reference"]["review_record_id"] == "rl-commit"
    assert "commit_reviewed" in status["next_step"]
    assert "wave_record" not in status and "wave_reader" not in status


def test_a_dead_coordinator_on_a_commit_attempt_names_no_wave_record(tmp_path):
    """The confirmed-death wording is an attempt fact: a commit attempt's status carries no wave record to point at."""
    from ouroboros.review_state import CommitAttemptRecord, load_state

    (tmp_path / "locks").mkdir()
    state = load_state(tmp_path)
    state.attempts.append(CommitAttemptRecord(
        ts="2026-12-01T00:00:00+00:00", commit_message="commit", status="reviewing", phase="review",
        task_id="author-task", repo_key="/repo", tool_name="commit_reviewed", attempt=1, paid=True,
        review_owner_pid=424242, triad_raw_results=[{"slot_id": "s1", "model_id": "m", "status": "in_flight",
                                                     "operation_id": "op-s1", "operation_state": "in_flight"}]))
    [closed] = state.reconcile_process_local_review_custody_after_owner_loss(confirmed_dead_owner_pids={424242})
    assert (closed.status, closed.block_reason) == ("failed", "infra_failure")
    assert "confirmed dead" in closed.block_details and "wave_record" not in closed.block_details


@pytest.mark.parametrize("surface", ["change", "result", "skill"])
def test_the_offered_read_of_a_real_wave_reads_it_for_the_continue_successor_at_zero(surface, tmp_path, monkeypatch):
    """End to end over one real wave whose row and record stay on the author's canonical root: its recorded Continue
    successor runs on its own fork, which holds neither (the owner's forward claim and the successor's backward link
    are both recorded). The successor's status offers exactly the reader the author's own status offers; that reader,
    called with exactly those arguments, reads the same record (the same seats, operations and retained words) at $0,
    with no continuation, send, new attempt or write to the record."""
    from ouroboros.review_state import _STATE_RELPATH, load_state
    from ouroboros.task_store import patch_document
    from ouroboros.tools import skill_exec
    from ouroboros.tools.preflight_review import _handle_review_status
    from ouroboros.tools.review_change import _handle_review_change
    from tests.test_review_record_reads import _first_wave, _json, _read_payload, _tasks

    wave = _first_wave(surface, tmp_path, monkeypatch)
    canonical, author, record_id = wave.root, wave.ctx.task_id, wave.reference["record_id"]
    [attempt] = [row for row in load_state(canonical).attempts if row.review_record_id == record_id]
    status = _json(_handle_review_status(wave.ctx, repo_key=attempt.repo_key, tool_name=TOOL[surface]))
    reader = status["wave_reader"]
    assert reader["tool"] == ("skill_review" if surface == "skill" else "review_change"), reader
    _no_commit_door(status)
    _tasks(canonical, author=author)  # the owner's forward claim on the author's own result
    patch_document(canonical, "successor-task", lambda row: {**row, "metadata": {
        **(row.get("metadata") or {}), "continuation": {"predecessor_task_id": author}}})
    fork = canonical / "state" / "headless_tasks" / "successor-task" / "data"
    (fork / "locks").mkdir(parents=True, exist_ok=True)
    successor = copy.copy(wave.ctx)
    successor.task_id, successor.drive_root = "successor-task", fork
    successor.task_metadata = {**dict(wave.ctx.task_metadata or {}), "budget_drive_root": str(canonical)}
    assert review_ledger.ledger_root(successor) == canonical and not (fork / _STATE_RELPATH).exists()
    offered = _json(_handle_review_status(successor, repo_key=attempt.repo_key, tool_name=TOOL[surface]))
    assert (offered["selected_commit_attempt"]["task_id"], offered["wave_reader"]) == (author, reader), offered
    assert not offered.get("predecessor_attempts_gap"), offered["predecessor_attempts_gap"]
    _no_commit_door(offered)
    record = review_ledger.load_record(canonical, record_id)
    paid, rows = len(wave.sends), len(load_state(canonical).attempts)
    if reader["tool"] == "skill_review":
        head, read = _read_payload(skill_exec._handle_review_skill(successor, **reader["arguments"]))
        assert head.startswith("Recorded skill review read at $0"), head
    else:
        read = _json(_handle_review_change(successor, **reader["arguments"]))
    assert read["record_id"] == record_id and read.get("continuable_seats", []) == []
    assert read["review_reference"]["task_id"] == author, "the author's record, never a successor's identity"
    assert [(row["seat_id"], row.get("operation_id"), row.get("source_refs")) for row in read["rows"]] == [
        (row["seat_id"], row.get("operation_id"), row.get("source_refs")) for row in record["rows"]], "the same words"
    assert len(wave.sends) == paid and len(load_state(canonical).attempts) == rows, "no POST, no new attempt"
    assert review_ledger.load_record(canonical, record_id) == record and not (fork / _STATE_RELPATH).exists()


PRED, SUCC = "author-task", "successor-task"


def _split_chain(tmp_path, *, continued=True):
    """The author's own retained drive and canonical root, and its Continue successor running on a separate fork: the
    successor's drive holds neither the author's wave row nor its record. The backward link is the successor's
    ``metadata.continuation``; ``continued`` writes the owner's hash-bound forward claim (``_continue``)."""
    from ouroboros.review_state import make_repo_key
    from ouroboros.task_store import patch_document
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_record_reads import _continue

    base = tmp_path.resolve()
    canonical, repo = base / "canonical", base / "repo"
    retained, fork = (canonical / "state" / "headless_tasks" / task / "data" for task in (PRED, SUCC))
    for root in (canonical, retained, fork):
        (root / "locks").mkdir(parents=True, exist_ok=True)
    (repo / ".git").mkdir(parents=True)
    write_task_result(canonical, PRED, "completed", chat_id=7)
    write_task_result(canonical, SUCC, "running", chat_id=7)
    patch_document(canonical, SUCC, lambda row: {**row, "metadata": {
        **(row.get("metadata") or {}), "continuation": {"predecessor_task_id": PRED}}})
    if continued:
        _continue(canonical, PRED, SUCC)
    ctx = ToolContext(repo_dir=repo, drive_root=fork, task_id=SUCC, task_metadata={"budget_drive_root": str(canonical)})
    return ctx, canonical, retained, fork, make_repo_key(repo)


def _stored(root):
    """Every stored byte under ``root`` but lock files: what a read leaves as it found it."""
    return {path: path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file() and "locks" not in path.parts}


@pytest.mark.parametrize("surface", ["change", "result", "skill"])
def test_a_split_drive_continue_successor_finds_its_predecessors_wave_where_it_is_kept_and_reads_it_unchanged(
        surface, tmp_path):
    """The author's wave row and record live on the canonical root, its Continue successor on a fork that holds neither:
    the successor's own status, for this checkout, selects the author's row through the registered Continue chain,
    reads that record and offers the record's own $0 door. The successor is that record's admitted Continue reader, and
    asking again writes nothing and changes no allowance."""
    from ouroboros.review_state import _STATE_RELPATH
    from ouroboros.tools.review_collection import continued_review_author

    ctx, canonical, _retained, fork, key = _split_chain(tmp_path)
    assert key != "/repo" and key == str(ctx.repo_dir), "the checkout key the status computes"
    record_id = _wave(canonical, surface, task=PRED, repo_key=key)
    assert not (fork / _STATE_RELPATH).exists(), "the successor's drive keeps no copy"
    for filters in ({"repo_key": key, "tool_name": TOOL[surface]}, {"repo_key": "", "tool_name": TOOL[surface]}):
        status = _status(ctx, **filters)
        selected = status["selected_commit_attempt"]
        assert (selected["task_id"], selected["tool_name"]) == (PRED, TOOL[surface]), selected
        assert not status.get("predecessor_attempts_gap"), status["predecessor_attempts_gap"]
        assert (status["wave_record"]["record_id"], status["wave_record"]["state"]) == (record_id, "settled")
        assert status["wave_reader"] == _expected_reader(surface, record_id)
        _no_commit_door(status)
    stored = _stored(tmp_path)
    again = _status(ctx, repo_key=key, tool_name=TOOL[surface])
    assert again["wave_reader"] == status["wave_reader"]
    assert again.get("code_review_allowance") == status.get("code_review_allowance")
    assert continued_review_author(ctx, PRED), "the successor is the record's recorded Continue reader"
    assert _stored(tmp_path) == stored, "asking again wrote nothing"
    # The offered reader itself, called as offered on such a fork over a real wave:
    # ``test_the_offered_read_of_a_real_wave_reads_it_for_the_continue_successor_at_zero``.


@pytest.mark.parametrize("surface", ["result", "skill"])
def test_a_split_drive_successor_is_offered_nothing_without_the_admitted_link_or_for_another_checkout(
        surface, tmp_path):
    """Negatives of the same split lookup: without the owner's forward claim the backward link alone proves nothing (the
    gap names it, no row of the author is listed); the author's wave in another checkout is not this checkout's (it is
    read only under a filter for that checkout, where its custody keeps it)."""
    from ouroboros.review_state import make_repo_key

    ctx, canonical, _retained, _fork, key = _split_chain(tmp_path, continued=False)
    _wave(canonical, surface, task=PRED, repo_key=key)
    status = _status(ctx, repo_key=key, tool_name=TOOL[surface])
    assert status["selected_commit_attempt"] is None and "wave_reader" not in status, status
    assert PRED in status["predecessor_attempts_gap"], status.get("predecessor_attempts_gap")
    _no_commit_door(status)

    ctx, canonical, _retained, _fork, key = _split_chain(tmp_path / "other")
    other = tmp_path.resolve() / "other-checkout"
    (other / ".git").mkdir(parents=True)
    other_key = make_repo_key(other)
    record_id = _wave(canonical, surface, task=PRED, repo_key=other_key)
    for filters in ({"repo_key": key}, {"repo_key": ""}):
        status = _status(ctx, tool_name=TOOL[surface], **filters)
        assert status["selected_commit_attempt"] is None and "wave_reader" not in status, status
    status = _status(ctx, repo_key=other_key, tool_name=TOOL[surface])
    assert status["wave_reader"] == _expected_reader(surface, record_id), "that checkout's filter finds it"


@pytest.mark.parametrize("layout", ["custody", "retained", "fork_only"])
def test_a_split_drive_successor_reads_its_predecessors_own_drives_and_never_a_forks_stale_copy(layout, tmp_path):
    """The author's wave row is read from the author's own admitted drives: the canonical custody row wins its identity
    over a copy the author's retained drive still holds (``custody``), and a row only that retained drive keeps is still
    the author's own (``retained``). The fork's copies of the author's rows (its identity with another record, a newer
    attempt) are no source, so with nothing on the author's drives nothing is offered as the author's wave."""
    ctx, canonical, retained, fork, key = _split_chain(tmp_path)
    record_id = ""
    if layout == "custody":
        record_id = _wave(canonical, "result", task=PRED, repo_key=key)
        _row(retained, "review_result", record_id="rl-retained-copy", task=PRED, repo_key=key, status="failed")
    elif layout == "retained":
        record_id = _wave(canonical, "result", task=PRED, repo_key=key, row_root=retained)
    _row(fork, "review_result", record_id="rl-fork-copy", task=PRED, repo_key=key, status="reviewing")
    _row(fork, "review_result", record_id="rl-fork-newer", task=PRED, repo_key=key, attempt=2)
    status = _status(ctx, repo_key=key, tool_name="review_result")
    listed = [(row["task_id"], row["attempt"], row["status"]) for row in status["attempts"]]
    if record_id:
        assert listed == [(PRED, 1, "reviewed")] and not status.get("predecessor_attempts_gap"), status
        assert status["wave_record"]["record_id"] == record_id
        assert status["wave_reader"] == _expected_reader("result", record_id)
    else:
        assert listed == [] and status["selected_commit_attempt"] is None and "wave_reader" not in status, status


@pytest.mark.parametrize("buyer", ["gone", "this_process"])
def test_a_late_commit_wave_whose_buyer_is_gone_is_not_said_to_land_by_itself(tmp_path, buyer):
    """``review_status`` of a commit attempt held for its late result: when the process that bought it is gone,
    nothing will land it while the task runs, and the status names the $0 read instead; while its buyer lives, the
    result still settles into the ledger when it lands."""
    import os

    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.review_state import CommitAttemptRecord, update_state

    ctx, root = _ctx(tmp_path)
    owner = (4_194_301, "gone") if buyer == "gone" else (os.getpid(), str(current_custody_session_id() or ""))
    update_state(root, lambda state: state.record_attempt(CommitAttemptRecord(
        ts="2026-12-01T00:00:00+00:00", commit_message="wave", status="blocked", phase="late_wait", task_id="author-task",
        repo_key="/repo", tool_name="commit_reviewed", attempt=1, paid=True, block_reason="review_late_result_pending",
        review_retry_key="review:/repo:commit", review_owner_pid=owner[0], review_owner_session_id=owner[1],
        triad_raw_results=[{"slot_id": "s1", "model_id": "m", "status": "responded", "raw_text": "[]"}])))
    summary = _status(ctx, tool_name="commit_reviewed")["status_summary"]
    assert ("The process that bought it ended" in summary) is (buyer == "gone"), summary
    assert ("settles into the ledger when it lands" in summary) is (buyer != "gone"), summary

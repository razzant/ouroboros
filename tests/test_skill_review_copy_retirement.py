"""Local Skills page copies, using temporary seats, captures, custody and ledger records."""
import json
import os
import time
from dataclasses import asdict
from datetime import timedelta
from pathlib import Path

import pytest

from ouroboros import delegate_custody as custody, delegate_invocation, owner_keep
from ouroboros import review_checking as copies, review_checking_prune as prune
from ouroboros import review_continuation as cont, review_ledger as ledger, review_state
from ouroboros.review_execution import ReviewRouteKind
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_seat_outcome import finalize_seat_outcome, row_gap_actor
from ouroboros.triad_review import parse_seat_answer
from tests._review_checkout import EDIT, LATER, LOG, _boom, _frozen, _seat

TASK, SLOT = "api_skill_review", "review-s"
STOP = {"cause": "pool_exhausted"}
ATTEMPT = dict(task_id=TASK, tool_name="review_skill", review_record_id="wave", review_retry_key="retry",
               pre_review_fingerprint="hash", status="reviewed", paid=True, raw_stripped=True)


def _run(root, request, op, token, run, terminal, **facts):
    start = dict(request, operation_id=op, invocation_id=token, **facts)
    body = {"continueFrom": facts["continuation_of"]} if "continuation_of" in facts else {"prompt": "read"}
    assert custody.record_start_requested(root, **start, request=body)
    assert custody.emit(root, custody.STARTED, dict(start, run_id=run))
    assert custody.emit(root, custody.SETTLED, dict(start, run_id=run, state=terminal))


def _stop(root, source, wave="wave", *, capture=True, terminal="failed", task=TASK, **facts):
    op = f"first-{wave}"
    area = _seat(root, {**source, "content_hash": "payload"}, op, task=task)
    request = dict(task_id=task, surface="multi_model_review", slot_id=SLOT, review_skill="weather",
                   review_wave_id=wave, review_slot_id=SLOT, execution_root=str(area))
    if terminal is not None:
        _run(root, request, op, f"token-{wave}", wave, terminal, **facts)
    if capture:
        assert copies.capture_seat_evidence(root, task, op, hold=True)["status"] == "retained"
    seat = dict(seat_id=SLOT, operation_id=op, requested={"route": "agent_session"}, parts=["skill"],
                status="error", operation_state="settled", failure_details={"resumable": STOP},
                usage_ref={"delegated_run_id": wave})
    record = dict(record_id=wave, review_wave_id=wave, surface="skill", task_id=task, state="settled",
                  subject={"skill": "weather", "tree_sha": "payload"}, rows=[seat],
                  fingerprints={"retry_key": "retry", "binding": "hash"})
    path = ledger.record_path(root, wave)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))
    return area, request, record


def _pass(root, *, old=True):
    return prune.prune_review_checkouts(root, set(), retention_days=1, now=time.time() + (LATER if old else 0))


def _decision(record, end=""):
    seat = record["rows"][0]
    op = cont.successor_operation_id(record["record_id"], SLOT, seat["operation_id"])
    token = cont.successor_invocation_id(record["record_id"], SLOT, op)
    choice = dict(operation_id=op, invocation_id=token, surface="multi_model_review", supersedes=seat["operation_id"],
                  origin_invocation_id="token-wave", predecessor_invocation_id="token-wave", thread_id="",
                  predecessor_run="wave", continues_run="wave", window_end=end, stop=STOP)
    cont._reopen(seat, choice)
    return choice


def _start_choice(root, request, choice, **facts):
    token, target = choice["invocation_id"], choice["continues_run"]
    start = dict(request, operation_id=choice["operation_id"], invocation_id=token, idempotency_key=token,
                 continuation_of=target, handoff=delegate_invocation.HANDOFF_UNSENT, **facts)
    assert custody.record_start_requested(root, **start, request={"prompt": "continue", "continueFrom": target})
    return start


def _published_seat(ending, run="wave"):
    slot = ReviewSlot(SLOT, "model", route=ReviewRouteKind.AGENT_SESSION)
    request = ReviewRequest("multi_model_review", "read", task_id=TASK, policy={"parts": ["skill"]})
    if ending == "custody_lost":
        actor = row_gap_actor(slot, "first-wave", {}, state=ending, reason="worker lost")
    elif ending == "pending":
        actor = row_gap_actor(slot, "first-wave", {}, state="in_flight", reason="observation failed")
        actor.failure_code = "review_poll_unavailable" if run else "engine_claim_unsettled"
        actor.usage["delegated_run_id"] = run
        if not run:
            actor.failure_details["engine_claim"] = "unknown"
    else:
        text = {"parse_failure": "bad reply", "responded": "[]"}.get(ending, "")
        actor = ReviewActorRecord(SLOT, slot.model, "ok" if text else "error", raw_text=text, operation_id="first-wave",
                                  usage={"delegated_run_id": run}, failure_code={
                                      "interrupted": "review_run_cancelled", "error": "review_run_failed"}.get(ending, ""))
    finalize_seat_outcome(request, slot, actor)
    raw = parse_seat_answer(dict(asdict(actor), text=actor.raw_text), ["skill"]).to_dict()
    [seat] = ledger.build_rows({"triad_raw": [dict(raw, route=slot.route.value)]})
    assert seat["status"] == ("error" if ending == "custody_lost" else ending)
    return seat


@pytest.mark.parametrize("ending,terminal", [("error", "failed"), ("interrupted", "cancelled"),
                                            ("parse_failure", "succeeded"), ("custody_lost", "failed"),
                                            ("responded", "succeeded")])
def test_noncontinuable_seat_retries_its_save_without_waiting_for_another_reviewer(tmp_path, monkeypatch, ending, terminal):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, capture=False, terminal=terminal)
    other = dict(seat_id="other", status="pending", operation_state="in_flight")
    record.update(rows=[_published_seat(ending), other], state="pending")
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    with monkeypatch.context() as failed:
        failed.setattr(copies, "_directory_delta", _boom)
        receipt = copies.capture_seat_evidence(root, TASK, "first-wave")
    assert receipt["status"] == "capture_failed"
    prior = Path(receipt["evidence_dir"]) / "summary.json"
    saved = prior.read_bytes()
    report = _pass(root, old=False)
    assert report["released"] == 1 and not area.exists(), report
    assert prior.read_bytes() == saved
    current = copies._receipt(root, TASK, "first-wave")
    assert (Path(current["evidence_dir"]) / "files" / "check.py").read_bytes() == EDIT


@pytest.mark.parametrize("status,state,code", [
    ("error", "settled", "run_failed"), ("partial", "late_settled", "review_partial_response"),
    ("error", "custody_lost", "review_custody_legacy_gap"),
])
def test_old_settled_actor_without_an_outcome(tmp_path, status, state, code):
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME

    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, capture=False)
    seat, path = record["rows"][0], ledger.record_path(root, "wave")
    seat.update(operation_state=state, failure_code=UNREAD_OUTCOME, failure_details={})
    path.write_text(json.dumps(record))
    assert not _pass(root)["released"] and area.exists()
    seat.update(status=status, failure_code=code)
    path.write_text(json.dumps(record))
    assert _pass(root)["released"] == 1 and not area.exists()


def test_automatic_successor_owns_the_last_capture_of_the_same_operation(tmp_path):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source)
    op = "first-wave"
    previous = Path(copies._receipt(root, TASK, op)["evidence_dir"]) / "files" / "check.py"
    token = custody.idempotency_key("review_continue", "token-wave", "wave")
    _run(root, request, op, token, "head", "failed", continuation_of="wave", idempotency_key=token)
    (area / "check.py").write_bytes(b"later")
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave"))
    assert not _pass(root)["released"] and area.exists()  # two runs, no capture binding
    copies.prepare_legacy_successor_capture(root, TASK, op, run_id="head", execution_root=str(area))
    assert not _pass(root)["released"] and area.exists()  # still the predecessor's outcome
    record["rows"][0]["usage_ref"]["delegated_run_id"] = "head"
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    assert not _pass(root)["released"] and area.exists()  # the successor can still resume
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="head"))
    assert _pass(root)["released"] == 1 and not area.exists()
    assert (Path(copies._receipt(root, TASK, op)["evidence_dir"]) / "files" / "check.py").read_bytes() == b"later"
    assert previous.read_bytes() == EDIT


@pytest.mark.parametrize("case", ["unbound", "capture", "sync"])
def test_unmarked_automatic_chain_must_save_the_answering_run_afresh(tmp_path, monkeypatch, case):
    earlier_save = case == "unbound"
    root, source = _frozen(tmp_path)
    key = "review:weather"
    area, request, record = _stop(root, source, capture=earlier_save, review_wave_id=key)
    request["review_wave_id"] = record["review_wave_id"] = record["fingerprints"]["retry_key"] = key
    (root / "state/advisory_review.json").write_text(json.dumps({"attempts": [dict(ATTEMPT, review_retry_key=key)]}))
    op, path = "first-wave", ledger.record_path(root, "wave")
    token = custody.idempotency_key("review_continue", "token-wave", "wave")
    _run(root, request, op, token, "head", "succeeded", continuation_of="wave", idempotency_key=token)
    (area / "check.py").write_bytes(b"later")
    marker = area.parent / "checking.json"
    before = marker.read_bytes()
    path.write_text(json.dumps(dict(record, rows=[_published_seat("responded", "wave")])))
    assert not _pass(root)["released"] and area.exists()
    assert marker.read_bytes() == before
    path.write_text(json.dumps(dict(record, rows=[_published_seat("responded", "head")])))
    if earlier_save:
        assert not _pass(root)["released"] and area.exists()
        assert marker.read_bytes() == before
    elif case == "capture":
        with monkeypatch.context() as failed:
            failed.setattr(copies, "_directory_delta", _boom)
            assert _pass(root)["capture_failed"] == 1 and area.exists()
        assert _pass(root)["released"] == 1 and not area.exists()
    else:
        with monkeypatch.context() as keep:
            keep.setattr(owner_keep, "is_kept", lambda *_: True)
            assert not _pass(root)["released"] and marker.read_bytes() == before
        with monkeypatch.context() as failed:
            failed.setattr("ouroboros.utils.fsync_folder", _boom)
            assert _pass(root)["capture_failed"] == 1 and (area / "check.py").read_bytes() == b"later"
        bound = json.loads(marker.read_text())
        receipt = copies._receipt(root, TASK, op)
        evidence = Path(receipt["evidence_dir"])
        assert bound["legacy_run_id"] == "head" and evidence == area.parent / f"evidence-{bound['capture_id']}"
        assert receipt["status"] == "retained"
        files = {p: p.read_bytes() for p in evidence.rglob("*") if p.is_file()}
        monkeypatch.setattr(prune, "_capture_locked", _boom)
        assert _pass(root)["released"] == 1 and not area.exists()
        assert copies._receipt(root, TASK, op) == receipt and all(p.read_bytes() == data for p, data in files.items())
    saved = Path(copies._receipt(root, TASK, op)["evidence_dir"]) / "files" / "check.py"
    assert saved.read_bytes() == (EDIT if earlier_save else b"later")


@pytest.mark.parametrize("terminal", ["succeeded", "failed"])
@pytest.mark.parametrize("additional", [False, True], ids=["counted", "adviser"])
def test_worker_died_before_the_first_outcome(tmp_path, terminal, additional):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, capture=False, terminal=terminal)
    raw = dict(slot_id=SLOT, operation_id="first-wave", status="pending", operation_state="pending_dispatch",
               route="agent_session", parts=["skill"], additional=additional)
    record.update(revision=0, state="pending", rows=ledger.build_rows({"triad_raw": [raw]}))
    if additional:  # The counted panel can settle while its adviser is still open.
        record.update(state="settled", revision=1)
        record["rows"].append(dict(seat_id="other", status="responded", operation_state="settled"))
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    report = _pass(root)
    assert report["released"] == (terminal == "succeeded"), report
    assert area.exists() == (terminal == "failed")
    if terminal == "failed":
        assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave"))
        assert _pass(root)["released"] == 1 and not area.exists()


def test_repeated_terminal_keeps_the_copy_after_a_failed_sync(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, capture=False, terminal="succeeded")
    record.update(state="pending", rows=[_published_seat("pending")])
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    with monkeypatch.context() as failed:
        failed.setattr("ouroboros.utils.fsync_folder", _boom)
        assert _pass(root, old=False)["capture_failed"] == 1
    receipt = copies._receipt(root, TASK, "first-wave")
    assert receipt["status"] == "retained"
    saved = Path(receipt["evidence_dir"]) / "files" / "check.py"
    saved.write_bytes(b"x" * len(EDIT))
    terminal = {"summary": {"id": "wave", "state": "succeeded"}}
    assert copies.terminal_seat_evidence(root, TASK, "first-wave", terminal) == receipt
    assert (area / "check.py").read_bytes() == EDIT
    assert _pass(root)["capture_failed"] == 1 and (area / "check.py").read_bytes() == EDIT
    saved.write_bytes(EDIT)
    assert _pass(root)["released"] == 1 and not area.exists()


def test_expired_accepted_start_ignores_only_the_empty_run_id(tmp_path):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, max_seconds=60, window_started_at="2000-01-01T00:00:00+00:00")
    seat = _published_seat("pending", "")
    seat.update(failure_code="accepted_start_unbound", failure_details={"engine_claim": "accepted"})
    assert seat["outcome"]["usage_ref"]["delegated_run_id"] == ""
    conflict = dict(seat, usage_ref={"delegated_run_id": "other"})
    path = ledger.record_path(root, "wave")
    path.write_text(json.dumps(dict(record, state="pending", rows=[conflict])))
    assert not _pass(root)["released"] and area.exists()
    path.write_text(json.dumps(dict(record, state="pending", rows=[seat])))
    assert _pass(root)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("wave_state", ["settled", "pending"], ids=["buyer-ended", "other-seat-pending"])
def test_accepted_start_bound_after_the_buyer_dies(tmp_path, monkeypatch, wave_state):
    from ouroboros import deadline_utils, review_pause, review_state_custody

    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source, capture=False, terminal=None)
    start = dict(request, operation_id="first-wave", invocation_id="token-wave", max_seconds=60)
    assert custody.record_start_requested(root, **start, request={"prompt": "read"})
    rows = [_published_seat("pending", "")]
    if wave_state == "pending":
        rows.append(dict(seat_id="other", status="pending", operation_state="in_flight"))
    path = ledger.record_path(root, "wave")
    path.write_text(json.dumps(dict(record, state="pending", rows=rows)))

    monkeypatch.setattr(review_state_custody, "_attach_in_pass", _boom)  # read the saved acceptance offline
    claim = {**start, "state": "pending", delegate_invocation.MODE: True,
             delegate_invocation.RECEIPT: {"status": "accepted_unavailable", "reason": "generation_unavailable",
                                           "accepted_as": {"kind": "job", "id": "job"}}}
    slot = ReviewSlot(SLOT, "model", route=ReviewRouteKind.AGENT_SESSION)
    actor, _ = review_state_custody.pending_claim_observation(
        root, None, slot, {}, "first-wave", claim, decide=False, usage_ctx=None)
    review_pause._settle_left_record(dict(drive_root=root, task_id=TASK, record_id="wave"),
                                     [dict(asdict(actor), parts=["skill"])], final=True)
    saved = ledger.load_record(root, "wave")
    seat = saved["rows"][0]
    assert saved["state"] == wave_state and (seat["status"], seat["operation_state"]) == ("error", "custody_lost")
    assert seat["failure_code"] == "accepted_start_unbound" and seat["failure_details"]["engine_claim"] == "accepted"

    assert not _pass(root)["released"] and area.exists()
    run = dict(start, run_id="wave")
    assert custody.emit(root, custody.STARTED, run)
    assert not _pass(root)["released"] and area.exists()
    assert custody.emit(root, custody.SETTLED, dict(run, state="failed"))
    opened, cap = custody.run_timing(root, "wave", window=True)
    end = deadline_utils.parse_deadline_ts(opened) + timedelta(seconds=cap)
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end - timedelta(seconds=1))
    assert not _pass(root)["released"] and area.exists()
    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end)
    original = path.read_bytes()
    seat["usage_ref"] = {"delegated_run_id": "other"}
    path.write_text(json.dumps(saved))
    assert not _pass(root)["released"] and area.exists()
    path.write_bytes(original)
    assert _pass(root)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("pending", [None, "same", "unknown"])
def test_expired_choice_before_transfer_requires_no_outstanding_start(tmp_path, pending):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source)
    previous = copies._receipt(root, TASK, "first-wave")
    choice = _decision(record, "2000-01-01T00:00:00+00:00")
    ledger.record_path(root, "wave").write_text(json.dumps(dict(record, state="pending")))
    if pending:
        if pending == "unknown":
            request["execution_root"] = ""
        _start_choice(root, request, choice)
    report = _pass(root)
    assert report["released"] == (pending is None) and area.exists() == bool(pending), report
    assert copies._receipt(root, TASK, "first-wave") == previous
    assert not copies._receipt(root, TASK, choice["operation_id"])


@pytest.mark.parametrize("empty", [False, True], ids=["missing", "interrupted-mkdir"])
def test_only_a_missing_or_empty_successor_home_is_rebuilt(tmp_path, empty):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source)
    previous = copies._receipt(root, TASK, "first-wave")
    op = _decision(record, "2000-01-01T00:00:00+00:00")["operation_id"]
    ledger.record_path(root, "wave").write_text(json.dumps(dict(record, state="pending")))
    cont.transfer_checking_copy(root, TASK, "first-wave", op)
    home = copies.seat_dir(root, TASK, op)
    marker = home / "checking.json"
    marker.write_text("{")
    assert not _pass(root)["released"] and area.exists() and marker.read_text() == "{"
    home.rename(tmp_path / "removed")
    if empty:
        home.mkdir()
        conflict = home / "evidence"
        conflict.mkdir()
        assert not _pass(root)["released"] and area.exists() and not marker.exists()
        conflict.rmdir()
    report = _pass(root)
    assert report["released"] == 1 and not area.exists(), report
    receipt = copies._receipt(root, TASK, op)
    assert (Path(receipt["evidence_dir"]) / "files" / "check.py").read_bytes() == EDIT
    assert copies._receipt(root, TASK, "first-wave") == previous


def test_interrupted_first_save_and_failed_sync_retry_the_current_generation(tmp_path, monkeypatch):
    from ouroboros import utils

    root, source = _frozen(tmp_path)
    area, _, _ = _stop(root, source, capture=False)
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave", removal_outcome="removed"))
    home = area.parent
    partial = home / "evidence" / "files" / "check.py"
    partial.parent.mkdir(parents=True)
    partial.write_bytes(b"interrupted")
    sync_folder, sync_file = utils.fsync_folder, os.fsync
    folders, synced = set(), set()
    refuse = home

    def flush(folder):
        if folder == refuse:
            _boom()
        sync_folder(folder)
        folders.add(folder)

    monkeypatch.setattr(utils, "fsync_folder", flush)
    report = _pass(root, old=False)
    assert report["capture_failed"] == 1 and (area / "check.py").read_bytes() == EDIT, report
    receipt = copies._receipt(root, TASK, "first-wave")
    evidence = Path(receipt["evidence_dir"])
    edit = evidence / "files" / "check.py"
    log = evidence / "files" / copies.EVIDENCE_DIRNAME / "out.log"
    assert evidence != home / "evidence" and (edit.read_bytes(), log.read_bytes()) == (EDIT, LOG)
    edit.chmod(0o444)

    def identity(fd):
        info = os.fstat(fd)
        return info.st_dev, info.st_ino

    files = {}
    for path in (edit, log, evidence / "summary.json", home / "checking.json", partial):
        with path.open("rb") as reader:
            files[identity(reader.fileno())] = path

    def record(fd):
        path = files.get(identity(fd))
        if path and path == refuse:
            _boom()
        sync_file(fd)
        if path:
            synced.add(path)

    monkeypatch.setattr(os, "fsync", record)
    refuse = edit  # a readable receipt after a failed sync is still not durable
    assert _pass(root)["capture_failed"] == 1 and area.exists()
    assert not edit.stat().st_mode & 0o200
    refuse = None
    folders.clear()
    synced.clear()
    report = _pass(root)
    assert report["released"] == 1 and not area.exists(), report
    assert synced == {edit, log, evidence / "summary.json", home / "checking.json"}
    assert folders >= {log.parent, edit.parent, evidence, home, home.parent}
    assert not edit.stat().st_mode & 0o200
    assert partial.read_bytes() == b"interrupted" and copies._receipt(root, TASK, "first-wave") == receipt


@pytest.mark.parametrize("damage", ["wrong-bytes", "linked-parent", "inventory"])
def test_damaged_or_linked_retained_files_keep_the_original(tmp_path, damage):
    root, source = _frozen(tmp_path)
    area, _, _ = _stop(root, source)
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave", removal_outcome="removed"))
    receipt = copies._receipt(root, TASK, "first-wave")
    files = Path(receipt["evidence_dir"]) / "files"
    saved = files / "check.py"
    if damage == "wrong-bytes":
        saved.write_bytes(b"x" * len(EDIT))
        assert not _pass(root)["released"] and (area / "check.py").read_bytes() == EDIT
        saved.write_bytes(EDIT)
    elif damage == "inventory":
        summary = files.parent / "summary.json"
        original = summary.read_bytes()
        for broken in ({k: v for k, v in receipt.items() if k != "files"}, dict(receipt, named_evidence=None),
                       dict(receipt, files=[]), dict(receipt, retained_bytes=0),
                       dict(receipt, files=[], retained_bytes=len(LOG)),
                       dict(receipt, files="", named_evidence=""), dict(receipt, files=[{}]),
                       dict(receipt, named_evidence=[{"path": None}])):
            summary.write_text(json.dumps(broken))
            report = _pass(root)
            assert report["capture_failed"] == 1 and not report["errors"] and area.exists(), report
        summary.write_bytes(original)
    else:
        outside = files.rename(tmp_path / "outside")
        try:
            files.symlink_to(outside, target_is_directory=True)
        except OSError as exc:
            pytest.skip(str(exc))
        assert not _pass(root)["released"] and area.exists() and (outside / "check.py").read_bytes() == EDIT
        files.unlink()
        outside.rename(files)
    assert _pass(root)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("observed", ["stop", "unpublished", "poll", "claim"])
def test_original_clock_expires_during_the_custody_read(tmp_path, monkeypatch, observed):
    from ouroboros import deadline_utils, delegate_custody_current as current

    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source, max_seconds=60)
    if observed in {"poll", "claim"}:
        record.update(state="pending", rows=[_published_seat("pending", "wave" if observed == "poll" else "")])
    elif observed == "unpublished":
        raw = dict(slot_id=SLOT, operation_id="first-wave", status="pending", operation_state="in_flight",
                   route="agent_session", parts=["skill"])
        record.update(state="pending", rows=ledger.build_rows({"triad_raw": [raw]}))
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    start, cap = custody.run_timing(root, "wave", window=True)
    end = deadline_utils.parse_deadline_ts(start) + timedelta(seconds=cap)
    read = current.task_snapshot

    def crossing(*args, **kwargs):
        result = read(*args, **kwargs)
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: end)
        return result

    monkeypatch.setattr(deadline_utils, "utc_now", lambda: end - timedelta(seconds=1))
    monkeypatch.setattr(current, "task_snapshot", crossing)
    assert not _pass(root)["released"] and area.exists()
    with monkeypatch.context() as busy:
        busy.setattr(custody, "run_timing", _boom)
        report = _pass(root)
        assert not report["errors"] and not report["released"] and area.exists()
    assert _pass(root)["released"] == 1 and not area.exists()


def test_reused_copy_waits_for_its_new_run_only(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source, capture=False)
    with monkeypatch.context() as failed:
        failed.setattr(copies, "_directory_delta", _boom)
        assert copies.capture_seat_evidence(root, TASK, "first-wave")["status"] == "capture_failed"
    assert Path(copies.prepare_seat_area(root, TASK, "first-wave", {**source, "content_hash": "payload"})) == area
    record["rows"] = [_published_seat("error")]
    path = ledger.record_path(root, "wave")
    path.write_text(json.dumps(record))
    assert not _pass(root)["released"] and area.exists()
    _run(root, request, "first-wave", "next-token", "next", "failed")
    assert not _pass(root)["released"] and area.exists()  # old outcome
    record["rows"] = [_published_seat("error", "next")]
    path.write_text(json.dumps(record))
    assert _pass(root, old=False)["released"] == 1 and not area.exists()


def test_root_alias_matches_the_same_physical_copy_and_receipt(tmp_path):
    root, source = _frozen(tmp_path)
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(root, target_is_directory=True)
    except OSError as exc:
        pytest.skip(str(exc))
    area, _, _ = _stop(alias, source)
    assert not _pass(alias)["released"] and area.is_dir()
    assert custody.emit(alias, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave", removal_outcome="removed"))
    moved = area.rename(tmp_path / "original-area")
    area.symlink_to(moved, target_is_directory=True)
    assert not _pass(alias)["released"] and area.is_symlink() and (moved / "check.py").read_bytes() == EDIT
    area.unlink()
    moved.rename(area)
    assert _pass(alias)["released"] == 1 and not area.exists()


def test_marketplace_install_keeps_its_original_retirement_rule(tmp_path):
    root, source = _frozen(tmp_path)
    area, _, _ = _stop(root, source, task="marketplace_install")
    assert _pass(root)["released"] == 1 and not area.exists()


def test_retired_unsent_start_waits_for_finality_then_saves_for_the_new_holder(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source)
    previous = copies._receipt(root, TASK, "first-wave")
    choice = _decision(record)
    op, path = choice["operation_id"], ledger.record_path(root, "wave")
    path.write_text(json.dumps(dict(record, state="pending")))
    cont.transfer_checking_copy(root, TASK, "first-wave", op)
    assert not _pass(root)["released"] and area.is_dir()  # decided before START
    _start_choice(root, request, choice)
    cont._retire_start(root, TASK, SLOT, choice, cont.START_UNSENT)
    ledger._apply_raw(record["rows"][0], dict(operation_id=op, status="not_dispatched", operation_state="not_dispatched",
                                               failure_code=cont.START_UNSENT))
    path.write_text(json.dumps(record))
    owed = dict(ATTEMPT, raw_stripped=False, owed_roster_publication=True, triad_raw_results=[{"operation_id": op}])
    (root / "state/advisory_review.json").write_text(json.dumps({"attempts": [owed]}))
    assert not _pass(root)["released"] and area.exists() and not copies._receipt(root, TASK, op)
    choice["window_end"] = "2000-01-01T00:00:00+00:00"
    path.write_text(json.dumps(record))
    assert not _pass(root, old=False)["released"] and not copies._receipt(root, TASK, op)
    with monkeypatch.context() as keep:
        keep.setattr(owner_keep, "is_kept", lambda *_: True)
        assert not _pass(root)["released"] and not copies._receipt(root, TASK, op)
    with monkeypatch.context() as failed:
        failed.setattr(copies, "_directory_delta", _boom)
        report = _pass(root)
        assert report["capture_failed"] == 1 and not report["released"] and area.exists(), report
        assert copies._receipt(root, TASK, op).get("status") == "capture_failed", report
    with monkeypatch.context() as interrupted:
        def remove(folder, receipt, _git):
            (folder / "check.py").unlink()
            return {**receipt, "cleanup_error": "interrupted"}

        interrupted.setattr(prune, "_release_area", remove)
        assert _pass(root)["errors"] == ["interrupted"]
    receipt = copies._receipt(root, TASK, op)
    assert (Path(receipt["evidence_dir"]) / "files" / "check.py").read_bytes() == EDIT
    captures = []
    monkeypatch.setattr(prune, "_capture_locked", lambda *_a, **_kw: captures.append(op))
    summary = Path(receipt["evidence_dir"]) / "summary.json"
    saved = summary.read_bytes()
    with monkeypatch.context() as failed:
        read = Path.read_text

        def missing(path, *args, **kwargs):
            if path == unreadable:
                raise FileNotFoundError(path)
            return read(path, *args, **kwargs)

        failed.setattr(Path, "read_text", missing)
        for unreadable in (area.parent / "checking.json", copies.seat_dir(root, TASK, op) / "checking.json", summary):
            assert not _pass(root)["released"] and area.exists() and not captures
    summary.write_text("{")
    assert not _pass(root)["released"] and area.exists()
    summary.write_bytes(saved)
    assert _pass(root)["released"] == 1 and not area.exists() and not captures
    assert copies._receipt(root, TASK, op) == receipt and copies._receipt(root, TASK, "first-wave") == previous


def test_cold_non_dispatch_requires_the_exact_unsent_start(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source)
    choice = _decision(record, end="2000-01-01T00:00:00+00:00")
    op, token = choice["operation_id"], choice["invocation_id"]
    cont.transfer_checking_copy(root, TASK, "first-wave", op)
    _start_choice(root, request, choice)
    cont._retire_start(root, TASK, SLOT, choice, cont.START_UNSENT)
    slot = ReviewSlot(SLOT, "model", route=ReviewRouteKind.AGENT_SESSION)
    actor = row_gap_actor(slot, op, {}, state="not_dispatched", reason=delegate_invocation.NOTHING_RAN)
    ledger._apply_raw(record["rows"][0], asdict(actor))
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    start, bound = delegate_invocation.snapshot(root, [token])[token]
    for damaged in (dict(start, handoff=delegate_invocation.HANDOFF_ENTERED),
                    dict(start, request=dict(start["request"], idempotency_key="other"))):
        with monkeypatch.context() as gap:
            gap.setattr(delegate_invocation, "snapshot", lambda *_: {token: (damaged, bound)})
            held = _pass(root)
            assert held["kept"] == 1 and not held["errors"] and area.exists(), held
    report = _pass(root)
    assert report["released"] == 1 and not area.exists(), report


def test_only_exact_irreversible_roster_loss_closes_an_unlimited_stop(tmp_path, subtests):
    root, source = _frozen(tmp_path)
    area, _, _ = _stop(root, source)
    state = root / "state/advisory_review.json"
    for change in [
        {"paid": False}, {"raw_stripped": "yes"}, {"raw_stripped": False}, {"review_retry_key": "other"},
        {"review_record_id": "other"}, {"triad_raw_results": [{}]}, {"scope_raw_result": {"raw_results": [{}]}},
        {"owed_roster_publication": True}, {"status": "reviewing"}, {"status": "unknown"}, {"late_result_pending": True},
        {"pre_review_fingerprint": "another"}, {"task_id": "other"}, {"tool_name": "review_change"},
    ]:
        with subtests.test(change=change):
            state.write_text(json.dumps({"attempts": [{**ATTEMPT, **change}]}))
            assert not _pass(root)["released"] and area.exists()
    state.write_text(json.dumps({"attempts": [ATTEMPT, ATTEMPT]}))
    assert not _pass(root)["released"] and area.exists()
    state.write_text(json.dumps({"attempts": [ATTEMPT]}))
    assert _pass(root)["released"] == 1 and not area.exists()


def test_unreadable_attempts_tried_once_per_pass_across_waves(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    areas = [_stop(root, source, wave)[0] for wave in ("a", "b")]
    reads = []

    def unavailable(path, *, strict_attempt_authority):
        reads.append((path, strict_attempt_authority))
        raise OSError("busy")

    monkeypatch.setattr(review_state, "_load_state_unlocked", unavailable)
    assert not _pass(root)["released"] and all(area.exists() for area in areas)
    assert reads == [(root, True)]


def test_terminal_before_capture_and_missing_hold_flag_wait_for_an_exact_close(tmp_path, monkeypatch):
    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source, capture=False)
    path = ledger.record_path(root, "wave")
    for details in [{}, {"resumable": "unknown"}]:
        path.write_text(json.dumps(dict(record, rows=[dict(record["rows"][0], failure_details=details)])))
        assert not _pass(root)["released"] and area.exists() and not copies._receipt(root, TASK, "first-wave")
    path.write_text(json.dumps(record))
    assert not _pass(root)["released"] and not copies._receipt(root, TASK, "first-wave")
    with monkeypatch.context() as failed:
        failed.setattr(copies, "_directory_delta", _boom)
        assert copies.capture_seat_evidence(root, TASK, "first-wave", hold=True)["status"] == "capture_failed"
    assert not _pass(root)["released"] and copies._receipt(root, TASK, "first-wave")["status"] == "capture_failed"
    copies._capture_locked(root, TASK, "first-wave", release=False)
    assert not _pass(root)["released"] and area.exists()
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave", removal_outcome="removed"))
    for invalid in [{"state": "pending"}, {"rows": record["rows"] * 2}, {"subject": {"skill": "other"}}]:
        path.write_text(json.dumps({**record, **invalid}))
        assert not _pass(root)["released"] and area.exists()
    path.write_text(json.dumps(record))
    from ouroboros import delegate_custody_current as current

    snapshot = current.task_snapshot(root, TASK)
    monkeypatch.setattr(current, "task_snapshot", lambda *_: snapshot)
    for pending in [{}, {**request, "execution_root": ""}]:
        snapshot["pending"] = [pending]
        assert not _pass(root)["released"] and area.exists()
    snapshot["pending"] = [{**request, "review_wave_id": "another", "execution_root": ""}]
    snapshot["runs"]["other"] = custody.RunCustody(run_id="other", review_wave_id="wave", review_slot_id=SLOT)
    assert not _pass(root)["released"] and area.exists()
    snapshot["runs"]["other"].review_wave_id = "another"
    assert _pass(root)["released"] == 1 and not area.exists()


@pytest.mark.parametrize("published,retired", [(False, False), (False, True), (True, True)])
def test_only_the_current_target_and_original_window_decide_a_second_stop(tmp_path, monkeypatch, published, retired):
    from ouroboros import deadline_utils

    root, source = _frozen(tmp_path)
    area, request, record = _stop(root, source)
    choice = _decision(record, end="" if retired and not published else "2999-01-01T00:00:00+00:00")
    op = choice["operation_id"]
    cont.transfer_checking_copy(root, TASK, "first-wave", op)
    start = _start_choice(root, request, choice, max_seconds=1)
    assert custody.emit(root, custody.START_HANDOFF, {"task_id": TASK, "invocation_id": choice["invocation_id"]})
    assert custody.emit(root, custody.STARTED, dict(start, run_id="next", window_started_at="2000-01-01T00:00:00+00:00"))
    assert copies.capture_seat_evidence(root, TASK, op, hold=True)["status"] == "retained"
    assert custody.emit(root, custody.SETTLED, dict(start, run_id="next", state="failed"))
    if published:
        record["rows"][0].update(status="error", operation_state="settled", failure_details={"resumable": STOP},
                                 usage_ref={"delegated_run_id": "next"})
    else:
        record["state"] = "pending"
    ledger.record_path(root, "wave").write_text(json.dumps(record))
    assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="wave", removal_outcome="removed"))
    assert not _pass(root)["released"] and area.exists()
    if retired:
        assert custody.emit(root, custody.PROJECT_RETIRED, dict(task_id=TASK, run_id="next", removal_outcome="removed"))
    else:
        end = deadline_utils.parse_deadline_ts(choice["window_end"])
        monkeypatch.setattr(deadline_utils, "utc_now", lambda: end)
    assert _pass(root)["released"] == 1 and not area.exists()


def test_window_spent_before_start_needs_the_matching_closed_decision(tmp_path):
    root, source = _frozen(tmp_path)
    area, _, record = _stop(root, source)
    choice = _decision(record)
    seat, path = record["rows"][0], ledger.record_path(root, "wave")
    seat.update(failure_code=cont.WINDOW_SPENT)
    path.write_text(json.dumps(record))
    assert not _pass(root)["released"]
    seat.update(operation_state="not_dispatched", status="not_dispatched")
    choice["continues_run"] = "foreign"
    path.write_text(json.dumps(record))
    assert not _pass(root)["released"] and area.exists()
    choice["continues_run"] = "wave"
    path.write_text(json.dumps(record))
    assert _pass(root)["released"] == 1 and not area.exists()

"""An answerless start no longer keeps a finished work's folders on disk for good (#6952).

A pending start of the work holds its folders only while it could still have written there: a
read-only question naming no folder never holds them, and no start holds them past its bounded
settle. The start and its unknown cost stay on record either way — this is only about the folders.
"""

from datetime import datetime, timedelta, timezone

from ouroboros import drive_use, storage_free, store
from ouroboros.delegate_custody_current import OPEN_START_SETTLE_SEC
from ouroboros.task_results import write_task_result
from tests._child_drive_fixtures import TASK, _drive, _settle


def _finished_work(data, kind="headless"):
    """One finished work: its root failed, its only member settled, and the member's drive stands."""
    drive = _drive(data, kind)
    write_task_result(data, "lead", "failed", reason_code="provider_failure")
    write_task_result(data, TASK, "completed", parent_task_id="lead", root_task_id="lead",
                      delegation_role="subagent", child_drive_root=str(drive))
    return drive


def _open_start(data, **extra):
    """One start request of the work's member, open in custody (no STARTED, no definite refusal)."""
    request = {"task_id": TASK, "root_task_id": "lead", "invocation_id": "inv-6952", **extra}
    with store.open_store(data, write=True) as txn:
        txn.put_row("custody_open", "invocation:inv-6952", {"request": request})
    return request


def _iso(seconds_ago):
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)).isoformat()


def test_a_start_that_could_have_written_still_holds_within_its_settle(tmp_path):
    """A genuinely open start — recent, and nothing on its row proves it could not have written —
    holds the finished work's folders, named as its own hold rather than as generic related work."""
    data = tmp_path / "data"
    drive = _finished_work(data)
    _open_start(data, ts=_iso(60))
    outcome = _settle(data, drive)
    assert (outcome["status"], outcome["reason"]) == ("retained", drive_use.OPEN_START_UNANSWERED)
    assert drive.is_dir()
    assert storage_free._reason(drive_use.OPEN_START_UNANSWERED) == "in_use"


def test_an_answerless_start_past_its_bounded_settle_no_longer_holds_the_folders(tmp_path):
    """A start that never got an answer and is past the bounded settle holds nothing: the folders
    leave, and the start stays on record as it was (only the folders' reason expires)."""
    data = tmp_path / "data"
    drive = _finished_work(data)
    _open_start(data, ts=_iso(OPEN_START_SETTLE_SEC + 86400))
    outcome = _settle(data, drive)
    assert outcome["status"] == "removed" and not drive.exists()
    with store.open_store(data, write=False) as txn:
        assert txn.get_row("custody_open", "invocation:inv-6952") is not None, "the start stays on record"


def test_a_read_only_question_naming_no_folder_is_never_a_reason(tmp_path):
    """A read-only question that names no folder could not have written anywhere: it is no reason
    to keep the folders, however recent the start is."""
    data = tmp_path / "data"
    drive = _finished_work(data)
    _open_start(data, ts=_iso(60), execution_mode="ask", effective_access="readonly")
    outcome = _settle(data, drive)
    assert outcome["status"] == "removed" and not drive.exists()


def test_a_read_only_question_naming_a_folder_still_holds_within_its_settle(tmp_path):
    """The question's own proof is its grant AND the folder it names: one named, a start could have
    written there, so it holds like any other start within its settle."""
    data = tmp_path / "data"
    drive = _finished_work(data)
    _open_start(data, ts=_iso(60), execution_mode="ask", effective_access="readonly",
                execution_root=str(drive))
    outcome = _settle(data, drive)
    assert (outcome["status"], outcome["reason"]) == ("retained", drive_use.OPEN_START_UNANSWERED)
    assert drive.is_dir()


def test_an_open_run_still_holds_as_related_work(tmp_path):
    """The positive path survives: an open run of the family (not a start) holds as before."""
    data = tmp_path / "data"
    drive = _finished_work(data)
    with store.open_store(data, write=True) as txn:
        txn.put_custody("run-6952", {"task_id": TASK, "root_task_id": "lead", "settled": 0}, state="held")
    outcome = _settle(data, drive)
    assert (outcome["status"], outcome["reason"]) == ("retained", drive_use.RELATED_ACTIVE)
    assert drive.is_dir()

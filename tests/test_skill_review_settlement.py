"""A skill review hands back its own settlement and keeps the worker through setup."""

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from ouroboros import skill_review_runner as runner
from tests.test_review_skill import _leave, _state, _until
from tests.test_review_skill import harness as harness
from tests.test_review_skill import leaving as leaving
from tests.test_skill_review_runner import _passing_review_fixture


def test_detached_job_uses_the_manifest_it_reviewed(leaving, monkeypatch):
    from ouroboros import config
    from ouroboros.skill_loader import find_skill, grant_status_for_skill

    h = leaving.h
    monkeypatch.setattr(config, "DATA_DIR", h.drive)
    monkeypatch.setattr(config, "SETTINGS_PATH", h.drive / "settings.json")
    (h.drive / "settings.json").write_text(json.dumps({
        "FIXTURE_KEY": "saved-example", "OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS": True}))
    queued = runner.run_lifecycle_job_blocking

    def edit_before_start(**kwargs):
        manifest = h.skill_dir / "SKILL.md"
        manifest.write_text(manifest.read_text().replace("scripts:\n", "env_from_settings: [FIXTURE_KEY]\nscripts:\n"))
        return queued(**kwargs)

    monkeypatch.setattr(runner, "run_lifecycle_job_blocking", edit_before_start)
    reference = _leave(leaving)
    leaving.gate.set()
    _until(lambda: leaving.tail["settle"])
    assert _state(h).content_hash == reference["content_hash"]
    skill = find_skill(h.drive, "weather", repo_path="")
    assert "FIXTURE_KEY" in grant_status_for_skill(h.drive, skill)["granted_keys"]


def test_worker_probe_waits_for_detached_skill_setup(leaving, monkeypatch):
    from ouroboros import skill_source_install
    from supervisor.worker_process import local_work_settled

    entered, release = threading.Event(), threading.Event()
    original = skill_source_install.settle_pending_update

    def held(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return original(*args, **kwargs)

    monkeypatch.setattr(skill_source_install, "settle_pending_update", held)
    _leave(leaving)
    leaving.gate.set()
    try:
        assert entered.wait(15)
        assert not local_work_settled()
    finally:
        release.set()
    _until(local_work_settled)


@pytest.mark.parametrize("status", ["timeout", "interrupted"])
def test_terminal_job_releases_its_pending_wave(tmp_path, monkeypatch, status):
    from ouroboros import utils

    drive, repo, skills, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    path = runner.review_job_state_path(drive, "alpha")
    digest = outcome("alpha").content_hash
    running = {"status": "running", "job_id": "old", "skill": "alpha", "wave_pending": True,
               "content_hash": digest, "record_id": "old-record", "pid": 112233}
    utils.atomic_write_json(path, running)
    monkeypatch.setattr(runner, "_pid_alive", lambda pid: False)
    if status == "timeout":
        runner._mark_review_job_timeout(drive, "alpha", digest, job_id="old", reason="deadline")
    else:
        runner.mark_stale_review_job_interrupted(drive, "alpha")
    saved = json.loads(path.read_text())
    assert saved["status"] == status and saved["wave_pending"] is False


@pytest.mark.parametrize("status", ["timeout", "interrupted"])
def test_legacy_terminal_pending_job_allows_fresh_review(tmp_path, monkeypatch, status):
    import os

    from ouroboros import review_ledger, utils

    drive, repo, skills, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    digest = outcome("alpha").content_hash
    utils.atomic_write_json(runner.review_job_state_path(drive, "alpha"), {
        "status": status, "job_id": "old", "skill": "alpha", "wave_pending": True,
        "content_hash": digest, "record_id": "old-record", "pid": os.getpid()})
    monkeypatch.setattr(review_ledger, "load_record", lambda *_a, **_kw: {"state": "pending"})
    result = runner.run_skill_review_lifecycle_blocking(
        SimpleNamespace(task_id="task", drive_root=drive, repo_dir=repo), "alpha", source="tool",
        review_impl=lambda ctx, name: outcome(name), repo_path=str(skills))
    assert result["job_id"] != "old"


def test_legacy_future_timeout_marks_owned_job(tmp_path, monkeypatch):
    from concurrent import futures

    drive, repo, skills, outcome = _passing_review_fixture(tmp_path, monkeypatch)
    # Prior to Python 3.11 these exception classes were distinct.
    class FuturesTimeout(Exception):
        pass

    monkeypatch.setattr(futures, "TimeoutError", FuturesTimeout)
    entered, release = threading.Event(), threading.Event()
    def review(ctx, skill):
        entered.set()
        assert release.wait(10)
        return outcome(skill)

    class DeadlineFuture(futures.Future):
        def result(self, timeout=None):
            assert entered.wait(5)
            raise FuturesTimeout

    monkeypatch.setattr(runner, "Future", DeadlineFuture)

    async def check():
        with pytest.raises(FuturesTimeout):
            runner.run_skill_review_lifecycle_blocking(
                SimpleNamespace(drive_root=drive, repo_dir=repo), "alpha",
                source="skills", repo_path=str(skills), review_impl=review)
        assert runner.read_review_job(drive, "alpha")["status"] == "timeout"

    try:
        asyncio.run(check())
    finally:
        release.set()
        _until(lambda: not any(t.name == "skill-review-alpha" for t in threading.enumerate()))


def test_wave_returns_its_settlement_handle(leaving, monkeypatch):
    from ouroboros.tools import review_change

    change = review_change.run_review_change
    seen = {}
    def observe(ctx, **kwargs):
        result = change(ctx, **kwargs)
        seen.update(result)
        return result

    monkeypatch.setattr(review_change, "run_review_change", observe)
    reference = _leave(leaving)
    leaving.gate.set()
    _until(lambda: leaving.tail["settle"])
    record, event = seen["settlement"]
    assert record["record_id"] == reference["record_id"] and event.is_set()
    for request in ({"subject": "skill"}, {"subject": "index", "surface": "skill"}):
        assert "No reviewer was dispatched" in review_change._handle_new_review_change(leaving.h.ctx, **request)
    public = review_change._handle_review_change(leaving.h.ctx, review_reference={
        "record_id": reference["record_id"], "surface": "skill", "task_id": leaving.h.ctx.task_id})
    assert reference["record_id"] in public and '"settlement":' not in public and "threading.Event" not in public


def test_continued_wave_returns_its_settlement_handle(tmp_path, monkeypatch):
    from ouroboros.skill_review import continue_skill_review
    from ouroboros.tools import review_collection
    from ouroboros.tools.review_change import review_result
    from tests.test_skill_explicit_continuation import _reviewed

    ctx, _, _, outcome = _reviewed(tmp_path, monkeypatch)
    handle = ({"record_id": outcome.record_id}, threading.Event())

    def join(ctx, root, attempt, record, choices, **kwargs):
        assert kwargs["skill_lifecycle"]
        return {**review_result(record, reused=False), "state": "pending", "settlement": handle}

    monkeypatch.setattr(review_collection, "collect_wave", join)
    resumed = continue_skill_review(ctx, "alpha", reference={"record_id": outcome.record_id,
                                 "content_hash": outcome.content_hash}, continue_seats=[{"seat_id": "s", "operation_id": "op-s"}])
    assert resumed.settlement is handle


def test_progress_late_mark_describes_skill_setup(tmp_path):
    from ouroboros.review_pause import _left_review_mark

    duty = {"surface": "skill", "task_id": "task-skill", "retry_key": "skill-key", "record_id": "skill-record",
            "drive_root": str(tmp_path), "review_reference": {"record_id": "skill-record", "content_hash": "abc"},
            "skill": "weather"}
    mark = _left_review_mark(duty, None, [], "", {"record_id": "skill-record", "surface": "skill",
        "subject": {"skill": "weather", "tree_sha": "abc"}, "verdict": {"aggregate": "PASS"}})
    text = " ".join(mark["lines"])
    assert "setup automatically" in text and "addressed message" not in text
    assert "skill_review(skill=" in text and "abc" in text


def test_pending_status_points_to_the_free_reference_read():
    from ouroboros.tools.review_skill import outcome_status

    _, _, message = outcome_status({"state": "pending"})
    assert "skill_review" in message and "review_reference" in message and "$0" in message
    assert "the same skill_review call" not in message


def test_detached_continuation_rejoins_its_original_record(harness, monkeypatch):
    from ouroboros import review_ledger
    from ouroboros.tools import review_collection, skill_exec
    from ouroboros.tools.review_change import review_result

    h = harness
    first = skill_exec._handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    ref = json.loads(first.rsplit("Review reference: ", 1)[1])
    record = review_ledger.load_record(h.drive, ref["record_id"])
    settled, joined = threading.Event(), []
    load = review_ledger.load_record
    monkeypatch.setattr(review_ledger, "load_record", lambda root, rid:
                        dict(record) if rid == ref["record_id"] else load(root, rid))

    def collect(ctx, root, attempt, current, choices=None, **kwargs):
        assert current["record_id"] == record["record_id"] == attempt.review_record_id
        if choices is not None:
            # This collector stands in for the accepted continuation and its detach, including its durable binding.
            runner.checkpoint_review_wave(ctx, current["record_id"], current["review_wave_id"], skill_name="weather")
            record["state"] = "pending"
            return {**review_result(record, reused=False), "settlement": ({"record_id": ref["record_id"]}, settled)}
        assert kwargs["read_only"]
        joined.append(current["record_id"])
        record["state"] = "settled"
        settled.set()
        return review_result(record, reused=True)

    monkeypatch.setattr(review_collection, "collect_wave", collect)
    try:
        text = skill_exec._handle_review_skill(h.ctx, skill="weather", review_reference=ref,
                                               continue_seats=[{"seat_id": "t1", "operation_id": "stopped-seat"}])
        assert "still running" in text, text
        job = runner.read_review_job(h.drive, "weather")
        assert job["job_id"] != ref["job_id"]
        read = skill_exec._handle_review_skill(h.ctx, skill="weather")
        assert joined == [ref["record_id"]] and "Recorded skill review read at $0" in read, read
        assert job.get("wave_id") == record["review_wave_id"]
        assert len(h.sends) == 1
    finally:
        record["state"] = "settled"
        settled.set()
        _until(lambda: runner.read_review_job(h.drive, "weather").get("status") != "running", timeout=15)


def test_duplicate_waiting_for_file_lock_has_no_reference(harness, monkeypatch):
    from contextlib import asynccontextmanager

    from ouroboros import skill_lifecycle_queue
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    entered, release = threading.Event(), threading.Event()
    lock = skill_lifecycle_queue.async_skill_lifecycle_file_lock

    @asynccontextmanager
    async def hold(root):
        entered.set()
        assert release.wait(10)
        async with lock(root) as handle:
            yield handle

    monkeypatch.setattr(skill_lifecycle_queue, "async_skill_lifecycle_file_lock", hold)
    result = {}
    def start():
        result["text"] = _handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    first = threading.Thread(target=start)
    first.start()
    try:
        assert entered.wait(10)
        waiting = _handle_review_skill(h.ctx, skill="weather")
    finally:
        release.set()
        first.join(20)
    assert "Review reference: " not in waiting and "Check again" in waiting, waiting
    ref = json.loads(result["text"].rsplit("Review reference: ", 1)[1])
    assert "Recorded skill review read at $0" in _handle_review_skill(h.ctx, skill="weather", review_reference=ref)


@pytest.mark.parametrize("collision", [False, True], ids=["uninstalled", "name-collision"])
def test_reference_read_survives_payload_changes_through_registry(harness, tmp_path, collision):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    h.monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    text = _handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    ref = json.loads(text.rsplit("Review reference: ", 1)[1])
    if collision:
        from tests._skill_review_shared import _build_script_skill as _build_skill

        duplicate = _build_skill(tmp_path / "connected", "weather")
        h.monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(duplicate.parent))
    else:
        h.skill_dir.rename(tmp_path / "uninstalled")
    registry = ToolRegistry(repo_dir=h.system, drive_root=h.drive)
    registry._ctx.system_repo_dir, registry._ctx.task_id = h.system, h.ctx.task_id
    args = {"skill": "weather", "review_reference": ref}
    read = registry.execute("skill_review", args)
    assert "Recorded skill review read at $0" in read and ref["record_id"] in read, read
    assert ("could not be compared" if collision else "no longer installed") in read
    assert ("collision" if collision else "was not found") in registry.execute("skill_review", {"skill": "weather"})
    assert "does not identify" in registry.execute("skill_review", {**args, "review_reference": {**ref, "content_hash": "foreign"}})
    registry._ctx.task_constraint = TaskConstraint(skill_name="other", payload_root="skills/external/other")
    assert "SKILL_REDIRECT_BLOCKED" in registry.execute("skill_review", args)
    registry._ctx.task_constraint = None
    registry._ctx.task_id = "another-author"
    assert "does not identify" in registry.execute("skill_review", args)
    assert len(h.sends) == 1


def test_free_review_read_rejects_new_panel_options(harness):
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.skill_exec import _handle_review_skill

    h = harness
    h.monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    original = _handle_review_skill(h.ctx, skill="weather", reviewers=["t1"], reason="fixture")
    ref = json.loads(original.rsplit("Review reference: ", 1)[1])
    registry = ToolRegistry(repo_dir=h.system, drive_root=h.drive)
    registry._ctx.system_repo_dir, registry._ctx.task_id = h.system, h.ctx.task_id
    for extras in ({"review_rebuttal": "Recheck the amended finding"}, {"reviewers": ["t1"]}, {"reason": "second look"}):
        args = {"skill": "weather", "review_reference": ref, **extras}
        error = registry.execute_result("skill_review", args)
        assert error.code == "TOOL_ARG_ERROR" and "$0" in error.text and "omit review_reference" in error.text
        h.ctx._active_builtin_tool_result = None
        assert _handle_review_skill(h.ctx, **args) == error.text
        assert h.ctx._active_builtin_tool_result.code == error.code
    empty_finish = registry.execute("skill_review", {"skill": "weather", "review_reference": ref, "author_rationale": " "})
    assert "Recorded skill review read at $0" in empty_finish
    assert len(h.sends) == 1

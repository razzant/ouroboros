"""A stopped skill-review seat continues on its record's own bytes, never today's, from the tool or the Skills API.

``continue_skill_review`` collects the exact recorded review (the generic collector, after the
continuation choice) and projects that record the way its own wave would: an unchanged payload
gains the verdict, a payload changed since the review gains nothing. A real clean skill wave makes
the record and its frozen payload view; the collection of the continued seat is stubbed here
(``test_skill_review_continuation_api`` drives the real door, job and collector end to end).
"""
from __future__ import annotations

import asyncio
import json

import pytest

from ouroboros.review_continuation import ContinuationRefused
from ouroboros.review_ledger import ledger_root, load_record
from ouroboros.skill_loader import compute_content_hash, load_review_state
from ouroboros.skill_review import continue_skill_review, review_skill
from ouroboros.tools.registry import ToolContext
from tests.test_skill_review_persist_guard import _build_script_skill, _clean_wave


def _reviewed(tmp_path, monkeypatch):
    repo_dir, drive_root, skills_root = tmp_path / "repo", tmp_path / "drive", tmp_path / "skills"
    repo_dir.mkdir()
    drive_root.mkdir()
    skill_dir = _build_script_skill(skills_root)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    ctx = ToolContext(repo_dir=repo_dir, drive_root=drive_root, task_id="skill-author")
    _clean_wave(monkeypatch)
    outcome = review_skill(ctx, "alpha")
    assert outcome.record_id and outcome.status != "pending", outcome
    return ctx, skill_dir, drive_root, outcome


def _collected(monkeypatch, calls):
    from ouroboros.tools import review_collection
    from ouroboros.tools.review_change import review_result

    def collect(ctx, reference, continue_seats=None, *, skill_lifecycle):
        assert skill_lifecycle
        calls.append((reference, continue_seats))
        return {**review_result(load_record(ledger_root(ctx), reference["record_id"]), reused=False),
                "continuation": {"continued": [{"seat_id": "s", "operation_id": "review_continue_x", "rejoined": False}]}}
    monkeypatch.setattr(review_collection, "collect_change", collect)


def test_the_recorded_bytes_are_projected_and_a_wrong_reference_gains_nothing(tmp_path, monkeypatch):
    ctx, skill_dir, drive_root, outcome = _reviewed(tmp_path, monkeypatch)
    calls = []
    _collected(monkeypatch, calls)
    seats = [{"seat_id": "s", "operation_id": "op-s"}]
    wrong = continue_skill_review(ctx, "alpha", reference={"record_id": outcome.record_id, "content_hash": "other"},
                                  continue_seats=seats)
    assert wrong.status == "pending" and wrong.dispatch_refusal_code == "TOOL_ARG_ERROR" and not calls
    assert (wrong.total_tokens, wrong.total_usd) == (0, 0.0)
    continued = continue_skill_review(ctx, "alpha", reference={"record_id": outcome.record_id,
                                                               "content_hash": outcome.content_hash}, continue_seats=seats)
    assert calls == [({"record_id": outcome.record_id, "task_id": "skill-author", "surface": "skill"}, seats)]
    assert continued.status != "pending" and continued.record_id == outcome.record_id
    assert load_review_state(drive_root, "alpha").record_id == outcome.record_id


@pytest.mark.parametrize("change", ["content", "layout"])
def test_a_payload_changed_since_its_review_gains_no_projection(tmp_path, monkeypatch, change):
    ctx, skill_dir, drive_root, outcome = _reviewed(tmp_path, monkeypatch)
    if change == "content":
        (skill_dir / "scripts" / "run.py").write_text("print('changed after review')\n", encoding="utf-8")
        assert compute_content_hash(skill_dir) != outcome.content_hash
    else:
        (skill_dir / "empty").mkdir()
        assert compute_content_hash(skill_dir) == outcome.content_hash
        replaced = review_skill(ctx, "alpha")
        assert replaced.status == "clean" and replaced.record_id != outcome.record_id
    before = load_review_state(drive_root, "alpha")
    _collected(monkeypatch, [])
    continued = continue_skill_review(ctx, "alpha", reference={"record_id": outcome.record_id,
                                                               "content_hash": outcome.content_hash},
                                      continue_seats=[{"seat_id": "s", "operation_id": "op-s"}])
    assert continued.status == "pending" and "payload changed" in continued.error
    after = load_review_state(drive_root, "alpha")
    assert (after.content_hash, after.record_id, after.status) == (before.content_hash, before.record_id, before.status)


def test_a_refused_choice_names_the_current_offer(tmp_path, monkeypatch):
    ctx, _skill_dir, _drive_root, outcome = _reviewed(tmp_path, monkeypatch)
    from ouroboros.tools import review_collection

    def refuse(ctx, reference, continue_seats=None, *, skill_lifecycle):
        assert skill_lifecycle
        raise ContinuationRefused("not_continuable", "answered", [{"seat_id": "s", "operation_id": "op-now"}])
    monkeypatch.setattr(review_collection, "collect_change", refuse)
    refused = continue_skill_review(ctx, "alpha", reference={"record_id": outcome.record_id,
                                                             "content_hash": outcome.content_hash},
                                    continue_seats=[{"seat_id": "s", "operation_id": "op-old"}])
    assert refused.status == "pending" and "not_continuable" in refused.error and "op-now" in refused.error


def test_the_tool_and_the_skills_api_route_an_exact_choice_into_the_exact_path(tmp_path, monkeypatch):
    from ouroboros import skill_review
    from ouroboros.gateway import extensions
    from ouroboros import skill_review_runner
    from ouroboros.tools.skill_exec import _REVIEW_SCHEMA

    seen = []
    monkeypatch.setattr(skill_review, "continue_skill_review", lambda ctx, name, **kw: seen.append((ctx.task_id, name, kw)) or
                        skill_review.SkillReviewOutcome(skill_name=name, status="pending", error="collected"))

    async def lifecycle(ctx, skill_name, *, source, review_impl, **_kw):
        review_impl(ctx, skill_name)
        return {"status": "ok"}
    monkeypatch.setattr(skill_review_runner, "run_skill_review_lifecycle", lifecycle)

    class _Request:
        path_params = {"skill": "alpha"}

        async def body(self):
            return json.dumps({"review_reference": {"record_id": "rl-1", "content_hash": "h"},
                               "continue_seats": [{"seat_id": "s", "operation_id": "o"}]}).encode()
    monkeypatch.setattr(extensions, "_request_drive_root", lambda _r: tmp_path)
    monkeypatch.setattr(extensions, "_request_repo_dir", lambda _r: tmp_path)
    response = asyncio.run(extensions.api_skill_review(_Request()))
    assert json.loads(response.body) == {"status": "ok"}
    assert seen == [("api_skill_review", "alpha", {"reference": {"record_id": "rl-1", "content_hash": "h"},
                                                   "continue_seats": [{"seat_id": "s", "operation_id": "o"}]})]
    assert "continue_seats" in _REVIEW_SCHEMA["parameters"]["properties"]


@pytest.mark.parametrize("row", ["kept", "gone"])
@pytest.mark.parametrize(("failure", "expected_code"), [
    ("auth_required", "SKILL_REVIEW_AUTH_REQUIRED"),
    ("connection_unavailable", "SKILL_REVIEW_CONNECTION_UNAVAILABLE"),
])
def test_rejoined_access_failure_keeps_its_typed_result_and_delivery(tmp_path, monkeypatch, failure, expected_code, row):
    """A repeated call joins the running wave through its attempt row; with the row gone it reads what the reviewers
    saved. A reviewer refused its access is that typed refusal either way, never an ordinary read."""
    import os

    from ouroboros import review_ledger, skill_review_runner
    from ouroboros.review_state import update_state
    from ouroboros.skill_review import read_skill_review
    from ouroboros.tool_access import build_resolved_resource_binding
    from ouroboros.tools import review_collection, tool_result
    from ouroboros.tools.review_change import review_result

    ctx, _, drive, outcome = _reviewed(tmp_path, monkeypatch)
    ref = {"record_id": outcome.record_id, "content_hash": outcome.content_hash, "job_id": "job"}
    record = load_record(ledger_root(ctx), outcome.record_id)
    record["state"] = "pending"
    record["brief"]["skill"]["job_id"] = "job"
    monkeypatch.setattr(review_ledger, "load_record", lambda *_: record)
    monkeypatch.setattr(skill_review_runner, "read_review_job", lambda *a, **kw: {
        **ref, "pid": os.getpid(), "task_id": ctx.task_id, "skill": "alpha"})

    def refuse_access():
        record.update(state="settled", verdict={"aggregate": "QUORUM_FAILED"})
        record["rows"][0].update(status="error", failure_code=failure)

    def joined(_ctx, _root, attempt, _record, **kwargs):
        assert row == "kept" and attempt.review_record_id == outcome.record_id and kwargs["read_only"]
        refuse_access()
        return review_result(record, reused=True)

    def saved(_root, _record):
        assert row == "gone"
        refuse_access()
        return record, "", True
    monkeypatch.setattr(review_collection, "collect_wave", joined)
    monkeypatch.setattr(review_collection, "_recorded_producers", saved)
    if row == "gone":
        def evict(state):
            [attempt] = [item for item in state.attempts if item.review_record_id == outcome.record_id]
            state.attempts.remove(attempt)
        update_state(drive, evict)
    binding = build_resolved_resource_binding(ctx, root="skill_payload", operation="review", path=".", skill_name="alpha")
    monkeypatch.setattr(ctx, tool_result._TOOL_RESULT_ATTR, None, raising=False)
    text = read_skill_review(ctx, "alpha", ref, binding=binding, rejoin=True)
    typed = tool_result._published_tool_result(ctx, None)
    assert typed.text == text and typed.meta["review_delivery"]["record_id"] == outcome.record_id
    assert (typed.status, typed.code) == ("unavailable", expected_code)
    assert "Accounts and keys" in text


@pytest.mark.parametrize("notified", [False, True])
def test_a_detached_job_spaces_expensive_custody_reads_while_the_wave_is_open(tmp_path, monkeypatch, notified):
    import time
    from types import SimpleNamespace

    from ouroboros import review_ledger, review_pause
    from ouroboros.skill_review import await_skill_review_record

    records = iter([{"state": "pending"}, {"state": "settled"}])
    monkeypatch.setattr(review_ledger, "ledger_root", lambda ctx: tmp_path)
    monkeypatch.setattr(review_ledger, "load_record", lambda *_: next(records))
    monkeypatch.setattr(review_pause, "_left_roster_settled", lambda duty, *, waits=None, stop=None: False)
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    event = SimpleNamespace(wait=lambda timeout: True) if notified else None
    outcome = SimpleNamespace(record_id="record", settlement=({"retry_key": "wave"}, event))
    assert await_skill_review_record(None, outcome, lambda: True)["state"] == "settled"
    assert sleeps == [15]

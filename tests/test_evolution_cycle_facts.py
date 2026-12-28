"""What the record of an evolution cycle says to the two minds that read it: the chooser of the next improvement
(``post_task_evolution``) and the next cycle (``build_evolution_task_text``). What became of the code, the goal, who
judged it and each review are separate facts of the cycle they belong to, and a gap is never read as good news."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros import post_task_evolution as pte
from ouroboros.evolution_checkpoints import CHECKPOINTS_REL, cycle_facts, fold_cycle_row
from ouroboros.outcomes import AWAITING_PROJECTION
from ouroboros.review_records import build_author_disposition
from ouroboros.update_letter import record_path
from supervisor import evolution_lifecycle as lifecycle
from tests._evolution_state_shared import _active_transaction

SHA = "8" * 40
RUNNING, OFFERED, NEWER = "a" * 40, "b" * 40, "c" * 40

# The author finished over the reviewers' FAIL of this very answer: their own finish, never a reviewer's pass.
OVER_FAIL = {
    "execution": {"status": "ok"},
    "objective": {"status": "pass", "source": "author_acceptance", "review_status": "fail", "reason": "author_finish"},
    "review": {"status": "fail", "source": "result_review", "author_finish": "author_finish",
               "author_finish_over": {"kind": "same_answer", "verdict": "FAIL"}},
}


def _commit_over_fail(relation):
    """The receipt of a commit its author made over the reviewers' FAIL of the committed version or of another."""
    author = build_author_disposition(disposition="rejected", rationale="r", subject_hash="h", reviewer_signal="FAIL")
    return {"triad_scope_status": "author_continued",
            "author_disposition": {**author, "subject_delta": {"relation": relation}}}


def _said(**row):
    """What one task-done row says of its cycle."""
    cycle = {}
    fold_cycle_row(cycle, row)
    return cycle_facts(cycle)


@pytest.mark.parametrize("status", ["passed", "pending", "unknown", "author_continued"])
def test_a_word_that_is_no_reviewers_answer_is_not_read_as_one(status):
    """Old rows hold ``passed`` for every commit, reviewed or not, and going on is the author's own act."""
    said = _said(transaction={"commit_sha": SHA, "triad_scope_status": status})
    assert "commit review: not recorded" in said
    assert ("author continued" in said) is (status == "author_continued")


@pytest.mark.parametrize(("relation", "version"), [
    ("same", "of the committed version"), ("different", "of another version"), ("unknown", "not known to be")])
def test_the_commit_reviewers_fail_stands_beside_the_authors_decision(relation, version):
    said = _said(transaction={"commit_sha": SHA, **_commit_over_fail(relation)})
    assert f"commit review: FAIL ({version}" in said and "author continued (disposition: rejected)" in said


@pytest.mark.parametrize(("row", "facts"), [
    # An old row's one word tells how the run ended; neither a goal nor a review is made out of it.
    ({"result_status": "failed", "reason_code": "legacy_error"},
     ["execution: failed (legacy_error)", "goal and result review: not recorded"]),
    ({"outcome_axes": OVER_FAIL}, ["goal: pass by author_acceptance", "result review: fail", "same_answer FAIL"]),
    # It ended and nobody judged it: a recorded fact, not a gap.
    ({"outcome_axes": {"lifecycle": {"status": "completed"}}}, ["goal: not_evaluated", "result review: skipped"]),
    # A row tells of its own moment: a review can have answered since, and a stop leaves the last word as it was.
    ({"outcome_axes": {"review": {"status": AWAITING_PROJECTION}}}, ["result review: pending when recorded"]),
    ({"transaction": {"commit_sha": SHA, "cycle_outcome": "waiting_for_restart"}}, ["when last recorded"]),
    # Without a commit a cycle is a no_op, or abandoned when a rescue copy of its edits was made.
    ({"transaction": {"cycle_outcome": "no_op"}},
     ["no commit recorded; execution, goal and result review: not recorded"]),
    ({"transaction": {"cycle_outcome": "abandoned", "abandoned_reason": "rescue_ref_present"}},
     ["no commit recorded: given up (rescue_ref_present)"]),
    ({}, ["outcome not recorded", "execution, goal and result review: not recorded"]),
])
def test_a_record_says_what_it_holds_and_names_its_gaps(row, facts):
    said = _said(**row)
    assert all(fact in said for fact in facts), said


def test_a_cycle_keeps_its_own_objective_when_its_campaign_takes_another(tmp_path, monkeypatch):
    """The real writers from a commit to the start that adopts it, with a new objective given in between. Both rows,
    both histories, the campaign line and the owner's notice name what the cycle worked for; no reviewer's FAIL is
    lost."""
    from ouroboros import agent_startup_checks, process_custody
    from supervisor.events import _handle_evolution_task_done

    server, notices = {"generation": "server-a"}, []
    monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: server["generation"])
    monkeypatch.setattr("supervisor.message_bus.send_with_budget",
                        lambda *_args, **kw: notices.append(kw["progress_meta"]["notice"]["details"]))
    monkeypatch.setenv("OUROBOROS_EVOLUTION_AUTO_RESTART", "false")  # the claim is written, no restart is requested
    campaign, tx = _active_transaction(tmp_path)
    assert lifecycle.record_evolution_commit(campaign["id"], tx["transaction_id"], "evo-task", SHA,
                                             **_commit_over_fail("different"))["ok"]
    # The same words again are no new objective: admission compares the attached cycle whole, so it stays as it was.
    assert "objective" not in lifecycle.start_evolution_campaign("Improve", source="post_task")["active_transaction"]
    assert lifecycle.start_evolution_campaign("Restyle the page", source="post_task")["id"] == campaign["id"]
    assert "another objective (Improve)" in pte._campaign_on_record(tmp_path)
    _handle_evolution_task_done(
        SimpleNamespace(DRIVE_ROOT=tmp_path, REPO_DIR=tmp_path), evt={}, task_id="evo-task",
        task={"metadata": {"evolution_transaction": tx}}, task_done_event={"status": "completed"},
        outcome_axes=OVER_FAIL, cost=0.5, rounds=3)

    facts = ["commit review: FAIL (of another version", "goal: pass by author_acceptance", "result review: fail"]
    cycle = lifecycle.build_evolution_task_text(2)
    assert all(fact in cycle for fact in ["- evo-task (another objective): ", *facts]), cycle
    # The Evolution page's own line says less than those facts, so the next cycle does not read it beside them.
    assert "objective=pass" in lifecycle._read_evolution_campaign()["progress_notes"] and "objective=pass" not in cycle
    assert pte._closed_objectives_digest(tmp_path) == "", "a commit no start has adopted closes nothing"

    server["generation"] = "server-b"
    agent_startup_checks.verify_restart(
        SimpleNamespace(drive_path=lambda name: tmp_path / name, drive_root=tmp_path, repo_dir=tmp_path), SHA)
    lifecycle.deliver_pending_owner_report()
    rows = [json.loads(line) for line in (tmp_path / CHECKPOINTS_REL).read_text(encoding="utf-8").splitlines()]
    assert [(row.get("kind"), row["campaign_objective"]) for row in rows] == [
        (None, "Improve"), ("cycle_outcome", "Improve")]
    closed, [notice] = pte._closed_objectives_digest(tmp_path), notices
    assert "[ABSORBED] Improve\n" in closed and all(fact in closed for fact in facts), closed
    assert "Restyle the page" not in closed and "objective: Improve" in notice


def test_a_saved_objective_is_no_sign_of_running_work(tmp_path):
    """The campaign keeps its objective after a pause, a stop or the end of a cycle. Its status, its switch and the
    cycle attached to it say whether anything works on it, and a file that cannot be read is not an absent campaign."""
    def said(*facts):
        text = pte._campaign_on_record(tmp_path)
        return all(fact in text for fact in facts) or text

    assert said("no campaign on record") is True
    _active_transaction(tmp_path)
    lifecycle.pause_evolution_campaign("light_mode")
    assert said("paused (light_mode)", "switch: on", "cycle evo-task attached", "Improve") is True
    lifecycle.complete_evolution_campaign("owner_stop", cleanup_worktree=False)
    assert said("stopped (owner_stop)", "no cycle attached", "Improve") is True
    (tmp_path / "state" / "state.json").unlink()
    assert said("switch: unknown") is True
    (tmp_path / lifecycle.EVOLUTION_CAMPAIGN_FILE).write_text("{", encoding="utf-8")
    assert said("not readable now", "unknown") is True


@pytest.mark.parametrize(("head", "offered", "checked", "active", "inside", "status", "covers"), [
    (RUNNING, OFFERED, "stable", "stable", None, "update_available", "the whole update"),
    # The same commits offered by another channel: the text still describes them and says which channel it was for.
    (RUNNING, OFFERED, "development", "development", None, "update_available", "the whole update"),
    (RUNNING, NEWER, "stable", "stable", {OFFERED: True}, "update_available", "an earlier part of the update"),
    (RUNNING, NEWER, "stable", "stable", None, "update_available", None),  # nobody placed that range inside this one
    (RUNNING, OFFERED, "stable", "development", None, "unchecked", None),  # the check itself is of another channel
    (OFFERED, OFFERED, "stable", "stable", None, "up_to_date", None),  # it is already the running version
])
def test_a_saved_description_speaks_only_of_the_commits_it_covers(
        tmp_path, monkeypatch, head, offered, checked, active, inside, status, covers):
    key = {"base_sha": RUNNING, "target_sha": OFFERED, "update_channel": "stable", "target_ref": "managed/main"}
    record = {"schema": 1, "state": "ready", "text": "What changed", "target_version": "6.114.0", "written_at": "t",
              "key": key,
              **({"range_witness": {"base_sha": RUNNING, "target_sha": offered, "inside": inside}} if inside else {})}
    record_path(tmp_path).parent.mkdir()
    record_path(tmp_path).write_text(json.dumps(record), encoding="utf-8")
    (tmp_path / "state" / "state.json").write_text(json.dumps({"managed_update_cache": {
        "latest_sha": offered, "available": True, "behind": 3, "checked_at": "t", "update_channel": checked,
        "checked_head_sha": RUNNING}}), encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", active)
    monkeypatch.setattr("ouroboros.utils.get_git_info", lambda _repo: ("ouroboros", head))
    fact = json.loads(pte._official_version(SimpleNamespace(repo_dir=tmp_path), tmp_path))
    assert (fact["status"], fact["update_channel"]) == (status, active)
    assert fact.get("description") == (covers and {
        "covers": covers, "written_for": key, "target_version": "6.114.0", "written_at": "t", "text": "What changed"})


def test_the_chooser_and_the_cycle_read_one_rule_of_means(tmp_path, monkeypatch):
    asked = []

    def answer(_client, **call):
        asked.append(call["messages"][0]["content"])
        return {"content": '{"promote": false}'}, {}

    monkeypatch.setattr("ouroboros.llm_observability.chat_observed", answer)
    _active_transaction(tmp_path)
    env = SimpleNamespace(drive_root=tmp_path)
    assert pte._decide_promotion(env, {"id": "t", "text": "x"}, None, object())["promote"] is False
    [prompt] = asked
    assert pte.SMALLEST_MEANS in prompt and pte.SMALLEST_MEANS in lifecycle.build_evolution_task_text(1)
    assert pte._campaign_on_record(tmp_path) in prompt and pte._official_version(env, tmp_path) in prompt

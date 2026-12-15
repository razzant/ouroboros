"""Index review and the commit gate's review-only cycle share one subject, seats and body rules.
The only brief differences are the narrative line in ``## Informational context — commit message``
and the gate's test execution exhibit; a standalone operation has no execution fact."""

import hashlib
import json
from pathlib import Path

import pytest

import ouroboros.review_substrate as substrate
from ouroboros import review_ledger
from ouroboros.tools import git as git_mod
from ouroboros.tools import review as review_mod
from ouroboros.tools import review_change
from ouroboros.tools.git_review_cycle import _run_non_committing_review_cycle
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.review_change import run_review_change
from ouroboros.tools.review_subject import CHECKOUT_SUBDIR
from tests import _contributor_packet_shared as shared
from tests._worlds import clone_repository, world
from tests._review_change_fixtures import GOAL, SCOPE, _brief_text, staged_body as staged_body
from tests.review_pool_rosters import set_review_pool

COMMIT_MESSAGE = "fix: return the proposal's constant\n\nThe narrative body of the intended commit."


def test_review_change_on_the_system_index_is_the_commit_gates_brief(staged_body, tmp_path, monkeypatch):
    repo = Path(staged_body["repo"])
    operation_briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(operation_briefs))
    operation_ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "operation-drive")
    result = run_review_change(operation_ctx, root="system_repo", surface="change", goal=GOAL, scope=SCOPE,
                               subject="index")
    assert result["aggregate"] == "PASS" and result["state"] == "settled", result
    operation_record = review_ledger.load_record(operation_ctx.drive_root, result["record_id"])
    # The operation only reads: the staged index it reviewed is still staged.
    assert shared.git(repo, "write-tree") == staged_body["staged_tree_sha"]

    # The gate's review-only cycle is the second door onto the same index (it
    # unstages the index when it is done, which is why it goes second here).
    gate_briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(gate_briefs))
    gate_ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "gate-drive")
    outcome = _run_non_committing_review_cycle(gate_ctx, COMMIT_MESSAGE, skip_advisory_review=True,
                                               goal=GOAL, scope=SCOPE)
    assert outcome["status"] == "passed", outcome
    gate_record = review_ledger.load_record(gate_ctx.drive_root, outcome["review_record_id"])

    # Same subject, same seats, same rules, same verdict.
    assert operation_record["subject"]["tree_sha"] == gate_record["subject"]["tree_sha"] == staged_body["staged_tree_sha"]
    assert operation_record["subject"]["diff_sha"] == gate_record["subject"]["diff_sha"]
    operation_checklist = dict(operation_record["brief"]["checklist"])
    assert operation_checklist.pop("treat_as_body") is False  # the operation's own argument, recorded
    assert operation_checklist == gate_record["brief"]["checklist"]
    assert (operation_checklist["layer"], operation_checklist["body_fact"], operation_checklist["how"]) == (
        "body", "true", "dir")
    assert operation_checklist["rules_source"]["sha"] and operation_checklist["checklist_hash"]
    assert (operation_record["brief"]["goal"], operation_record["brief"]["scope"]) == (GOAL, SCOPE) == (
        gate_record["brief"]["goal"], gate_record["brief"]["scope"])
    seats = lambda record: [(row["seat_id"], row["requested"]["model"], row["effective"]["model"], row["parts"])  # noqa: E731
                            for row in record["rows"]]
    assert seats(operation_record) == seats(gate_record)
    shared_panel = ("seats", "distinct_models", "observed_unknown_seats", "distinct_engines", "single_model_panel",
                    "chosen_by", "assigned", "additional")
    assert {key: operation_record["panel"][key] for key in shared_panel} == {
        key: gate_record["panel"][key] for key in shared_panel}
    assert operation_record["panel"]["composition"] == "full_pool"
    # The whole pool sat on both surfaces (the operation's extra seat is `additional`),
    # and a full pool owes no reason: `reason_missing` is a fact only about a panel an
    # author narrowed without one (contract §1.6).
    assert (gate_record["panel"]["reason_missing"], operation_record["panel"]["reason_missing"]) == (False, False)
    assert operation_record["verdict"]["aggregate"] == gate_record["verdict"]["aggregate"] == "PASS"
    assert (operation_record["surface"], gate_record["surface"]) == ("change", "commit_gate")

    # Same brief per seat: the texts differ in the narrative wave line and in the
    # execution exhibit of the tests the gate ran (the operation was handed none).
    from ouroboros.preflight_receipts import execution_section

    exhibit = execution_section(gate_record["preflight_execution"])
    assert gate_record["preflight_execution"]["status"] == "passed" and exhibit
    assert operation_record["preflight_execution"] == {"status": "unobserved"}
    by_seat = lambda briefs: {brief["slot_id"]: brief for brief in briefs}  # noqa: E731
    gate, operation = by_seat(gate_briefs), by_seat(operation_briefs)
    assert sorted(gate) == sorted(operation) == ["s1", "t1", "t2"]
    label = review_change._wave_label(review_change.parse_request(
        {"root": "system_repo", "surface": "change", "goal": GOAL, "scope": SCOPE, "subject": "index"}), repo)
    for slot_id in ("t1", "t2", "s1"):
        assert gate[slot_id]["model"] == operation[slot_id]["model"]
        gate_text, operation_text = _brief_text(gate[slot_id]), _brief_text(operation[slot_id])
        assert gate_text.count(exhibit) == 1 and exhibit not in operation_text, slot_id
        gate_text = gate_text.replace("\n\n\n" + exhibit, "", 1)
        assert gate_text != operation_text, slot_id
        assert operation_text.count(label) == gate_text.count(COMMIT_MESSAGE) == 1, slot_id
        aligned = operation_text.replace(label, COMMIT_MESSAGE)
        assert hashlib.sha256(aligned.encode()).hexdigest() == hashlib.sha256(gate_text.encode()).hexdigest(), slot_id
        assert "## Informational context — commit message" in gate_text, slot_id

    # Reviewing the contribution does not authorize a neutral commit on the serving checkout.
    head = shared.git(repo, "rev-parse", "HEAD")
    commit_ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "commit-drive")
    git_mod._reset_commit_review_state(commit_ctx)
    monkeypatch.setattr(substrate, "run_review_request", lambda *a, **kw: pytest.fail("serving refusal precedes paid review"))
    refused = git_mod._run_reviewed_stage_cycle(commit_ctx, COMMIT_MESSAGE, 0, require_release_tag=False)
    assert refused["status"] == "blocked" and refused["block_reason"] == "preflight", refused
    assert "VERSION is not in scope" in refused["message"]
    assert shared.git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("case,reason,detail", [
    ("rename", "preflight", "removes the version carrier(s)"),
    ("head-moved", "infra_failure", "the reading folder's HEAD is not the pinned review parent"),
    ("tab-in-name", "preflight", "conftest.py contains test functions"),
])
def test_the_public_frozen_index_review_preserves_preflight_evidence(staged_body, tmp_path, monkeypatch, case, reason, detail):
    """Through review_change, a renamed carrier is removed and a moved HEAD is unavailable evidence."""
    import os

    repo = Path(staged_body["repo"])
    shared.git(repo, "config", "diff.renames", "true")
    readme = repo / "README.md"
    readme.write_text("[![Version 1.2.3](https://img.shields.io/badge/version-1.2.3-green.svg)]\n"
                      "## Version History\n| 1.2.3 | today | release |\n", encoding="utf-8")
    shared.git(repo, "add", "README.md")
    shared.git(repo, "commit", "-qm", "base with a release carrier")
    base = shared.git(repo, "rev-parse", "HEAD")
    if case == "tab-in-name":
        if os.name == "nt":
            pytest.skip("Windows does not permit a tab in a filename")
        added = repo / "fixtures\tarchive" / "conftest.py"
        added.parent.mkdir()
        added.write_text("def test_stays_in_a_test_file(): pass\n", encoding="utf-8")
        shared.git(repo, "add", "-A")
    else:
        shared.git(repo, "mv", "README.md", "archived-readme.md")
        assert shared.git(repo, "diff", "--cached", "--name-status") == "R100\tREADME.md\tarchived-readme.md"
    tree = shared.git(repo, "write-tree")
    classify = review_mod._review_preflight
    observed = []

    def observe(ctx, *args):
        same_parent = classify(ctx, *args)
        observed.append((ctx._last_review_block_reason, same_parent))
        return same_parent

    monkeypatch.setattr(review_mod, "_review_preflight", observe)
    if case == "head-moved":
        capture = review_mod._capture_triad_staged_diff

        def move_head(*args, **kwargs):  # after the review froze the previous HEAD and this exact index
            shared.git(repo, "commit", "-qm", "HEAD advances to the reviewed tree")
            assert shared.git(repo, "write-tree") == tree
            return capture(*args, **kwargs)

        monkeypatch.setattr(review_mod, "_capture_triad_staged_diff", move_head)
    sent = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(sent))
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "review-drive")
    result = run_review_change(ctx, root="system_repo", subject="index", goal="Inspect the prepared index.", scope="Fixture delta")
    assert observed == [(reason, case != "head-moved")] and sent, (observed, result)
    record = review_ledger.load_record(ctx.drive_root, result["record_id"])
    assert (record["subject"]["base"], record["subject"]["tree_sha"]) == (base, tree)
    [finding] = [row for row in record["preflight_execution"]["observed"] if row["source"] == "review_preparation"]
    expected = "PREFLIGHT_UNAVAILABLE" if case == "head-moved" else "PREFLIGHT_BLOCKED"
    assert expected in finding["message"] and detail in finding["message"], finding
    assert finding["continued_under"] == "the author's decision"
    if case == "rename":
        assert "in README.md" in finding["message"] and "in archived-readme.md" not in finding["message"]


QUESTIONS = ["Does the proposal's constant reach every caller of the helper?", "Which test pins the new value?"]
PRIOR_OBLIGATION = "ob-prior-round-7"


def _seed_open_obligation(drive_root: Path, repo: Path) -> None:
    """Seed the open obligation a body with Blocking left in the durable state both doors read."""
    from ouroboros.review_state import make_repo_key

    (drive_root / "state").mkdir(parents=True, exist_ok=True)
    (drive_root / "state" / "advisory_review.json").write_text(json.dumps({
        "state_version": 3, "attempts": [], "next_obligation_seq": 8, "open_obligations": [{
            "obligation_id": PRIOR_OBLIGATION, "item": "cross_module_bugs", "severity": "critical",
            "reason": "the helper's callers were not re-read", "source_attempt_ts": "2026-10-01T00:00:00+00:00",
            "source_attempt_msg": "fix: an earlier attempt", "status": "still_open",
            "repo_key": make_repo_key(repo)}]}), encoding="utf-8")


def test_the_public_builder_renders_the_brief_each_seat_was_sent(staged_body, tmp_path, monkeypatch):
    """``review_admission.build_two_part_brief`` is the one public builder of a seat's
    brief (step R; D5-004, D5-07): for the frozen subject and the intent of a wave it
    renders, byte for byte, the text the operation handed that seat at the delivery
    boundary — the author's questions as the seat read them and the prior rounds, never
    an obligation the checkout stored earlier, through the owners the runtime itself
    renders with.

    The builder takes as ARGUMENTS what a wave reads from its context; these, and only
    these, are where its text may differ from a wave's, and each is passed here as the
    wave had it:
      - ``commit_message``: the operation's wave label (``_wave_label``), the gate's
        intended commit message;
      - ``review_history`` / ``review_rebuttal`` / ``coupling_history``: this task's
        earlier rounds (none in a first round);
      - ``owner_words``: the owner's recorded words for the task as the wave renders
        them (``owner_words.owner_words_text(ctx)``, which says so when none are
        recorded); ``task_evidence_section``: the task's execution evidence (none here);
      - ``task_id`` / ``source_root``: the paging identity of a retrieving seat's sources;
      - a packet seat's governance share is sized for the one seat given, a wave's for
        its packet quorum (one packet seat sits in this pool, so the two coincide).
    """
    from ouroboros.owner_words import owner_words_text
    from ouroboros.review_ledger import PART_CHANGE
    from ouroboros.tools.review_admission import build_two_part_brief
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    repo = Path(staged_body["repo"])
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "operation-drive")
    _seed_open_obligation(ctx.drive_root, repo)
    sent: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(sent))
    args = {"root": "system_repo", "surface": "change", "goal": GOAL, "scope": SCOPE, "subject": "index",
            "author_questions": QUESTIONS}
    result = run_review_change(ctx, **args)
    assert result["state"] == "settled", result
    record = review_ledger.load_record(ctx.drive_root, result["record_id"])
    rows = {row["seat_id"]: row for row in record["rows"]}
    by_seat = {brief["slot_id"]: brief for brief in sent}
    assert sorted(by_seat) == sorted(rows) == ["s1", "t1", "t2"]

    label = review_change._wave_label(review_change.parse_request(dict(args)), repo)
    frozen = freeze_subject(ctx, ReviewSubjectSpec(root_kind="system_repo", root=str(repo), kind="index",
                                                   governance_root=str(repo), surface="change", layer="body"))
    assert frozen.tree_sha == record["subject"]["tree_sha"] == staged_body["staged_tree_sha"]
    for slot_id, row in rows.items():
        requested = row["requested"]
        seat = {"slot_id": slot_id, "model": requested["model"], "route": requested["route"],
                "retrieves": requested["delivery"] == "retrieving", "session_profile": requested["profile"],
                "subagent_id": row["subagent_id"]}
        brief = build_two_part_brief(frozen, seat, goal=GOAL, scope=SCOPE, author_questions=QUESTIONS,
                                     commit_message=label, owner_words=owner_words_text(ctx),
                                     drive_root=ctx.drive_root, task_id=ctx.task_id)
        assert brief["parts"] == row["parts"], slot_id
        # The builder's claim is not vacuous: the questions are in its text; the stored obligation is not.
        asked = "Author questions (answer each as asked):\n1. " + QUESTIONS[0] + "\n2. " + QUESTIONS[1]
        assert asked in brief["system"] and PRIOR_OBLIGATION not in brief["system"], slot_id
        # ... and its text IS the text the seat was sent, byte for byte.
        given = by_seat[slot_id]
        if brief["parts"] == [PART_CHANGE]:  # a packet seat: the system blocks and the one user turn
            [system, user] = given["messages"]
            assert "".join(block["text"] for block in system["content"]) == brief["system"], slot_id
            assert (user["content"], given["session_task"]) == (brief["user"], ""), slot_id
        else:  # a retrieving seat: the two-part brief is its session task
            assert (given["messages"], given["session_task"]) == ([], brief["system"]), slot_id
            assert row["brief_sha"] == brief["sha"]["brief"] == hashlib.sha256(brief["system"].encode()).hexdigest(), slot_id


REASON = "A tooling-only change: one api seat and the scout's second opinion suffice."


def _golden_with_critic(briefs: list, critic: str):
    """``golden_substrate`` plus one unmarked packet row (``critic``) that answers as t1 does
    (the gate sends one seat per substrate call)."""
    import dataclasses

    golden = shared.golden_substrate(briefs)

    def run_review_request(request, *, slots, drive_root, llm=None, usage_ctx=None):
        if [slot.slot_id for slot in slots] != [critic]:
            return golden(request, slots=slots, drive_root=drive_root, llm=llm, usage_ctx=usage_ctx)
        [slot] = slots
        result = golden(request, slots=[dataclasses.replace(slot, slot_id="t1")], drive_root=drive_root, llm=llm,
                        usage_ctx=usage_ctx)
        briefs[-1]["slot_id"] = critic
        reserved = (getattr(usage_ctx, "_review_reserved_operations", None) or {}).get(request.surface) or {}
        result.actors[0] = {**result.actors[0], "slot_id": critic, "operation_id": str(reserved.get(critic) or f"op-{critic}")}
        return result

    return run_review_request


def _gate_with_critic(staged_body, tmp_path, monkeypatch, *, mode: str, expected_status="passed", **args):
    """The gate's review-only cycle with an unmarked enabled row ``scout`` beside the golden pool."""
    from tests.review_pool_rosters import pool_seat

    set_review_pool(monkeypatch, shared.golden_pool(pool_seat("scout", "openai/gpt-5.6-sol", effort="high", marked=False)))
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: mode)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)  # the review authority reads the same Access
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", _golden_with_critic(briefs, "scout"))
    ctx = ToolContext(repo_dir=Path(staged_body["repo"]), drive_root=tmp_path / "gate-drive")
    outcome = _run_non_committing_review_cycle(ctx, COMMIT_MESSAGE, skip_advisory_review=True, goal=GOAL, scope=SCOPE, **args)
    assert outcome["status"] == expected_status, outcome
    reference = outcome["review_reference"] if expected_status == "reviewed" else outcome
    record = review_ledger.load_record(ctx.drive_root, reference["review_record_id"])
    return record, sorted(brief["slot_id"] for brief in briefs)


def test_in_cyber_pro_commit_reviewed_composes_its_panel_from_the_pool_and_records_why(staged_body, tmp_path, monkeypatch):
    """Decision 1A on the commit gate (D1-01, D5-001, AUDV_D1 V01): `reviewers`/`reason` go
    through the ONE composer `review_change` uses. In Cyber Pro the named pool row IS the
    counted panel, the unmarked row is an added critic, and the reason is in the record."""
    record, sent = _gate_with_critic(staged_body, tmp_path, monkeypatch, mode="cyber_pro",
                                     reviewers=["s1", "scout"], reason=REASON)
    assert sent == ["s1", "scout"]  # the rest of the pool was not paid
    panel = record["panel"]
    assert (panel["composition"], panel["chosen_by"], panel["reason"], panel["reason_missing"]) == (
        "composed", "ouroboros", REASON, False)
    assert (panel["assigned"], panel["additional"], panel["seats"], panel["additional_seats"]) == (["s1"], ["scout"], 1, 1)
    assert panel["reviewers_requested"] == ["s1", "scout"]
    assert {row["seat_id"]: row["additional"] for row in record["rows"]} == {"s1": False, "scout": True}
    assert record["verdict"]["aggregate"] == "PASS" and record["mode"] == "cyber_pro"


@pytest.mark.parametrize("mode", ["cyber_pro", "pro"])
def test_the_commit_panel_hears_any_enabled_catalog_row_as_an_added_critic(staged_body, tmp_path, monkeypatch, mode):
    """``commit_reviewed`` composes through the one composer: an unmarked api row and an
    unmarked agent-session row (its own effort kept) are added critics beside the named
    counted seat, in Cyber Pro and below (a reasoned narrowing is never widened); a
    switched-off row is refused before anything is staged, reviewed or recorded."""
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools import commit_gate
    from ouroboros.tools.review_change import ReviewChangeArgumentError
    from tests.review_pool_rosters import pool_seat

    set_review_pool(monkeypatch, shared.golden_pool(
        pool_seat("scout", "openai/gpt-5.6-sol", effort="high", marked=False),
        pool_seat("session-critic", "codex=gpt-5.6-sol", kind="agent_session", effort="xhigh", marked=False),
        pool_seat("retired", "openai/retired-model", marked=False, enabled=False)))
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: mode)
    ctx = ToolContext(repo_dir=Path(staged_body["repo"]), drive_root=tmp_path / "gate-drive")

    panel = commit_gate.compose_commit_panel(ctx, ["s1", "scout", "session-critic"], REASON)
    seats = {seat.slot.slot_id: seat for seat in panel.seats}
    assert panel.facts["additional"] == ["scout", "session-critic"]
    assert sorted(name for name, seat in seats.items() if not seat.additional) == ["s1"]
    critic = seats["session-critic"].slot
    assert (critic.route, critic.session_target, critic.effort) == (ReviewRouteKind.AGENT_SESSION, "codex=gpt-5.6-sol", "xhigh")
    assert panel.facts["composition"] == "composed" and "widened_from" not in panel.facts

    for names in (["s1", "retired"], ["retired"]):
        with pytest.raises(ReviewChangeArgumentError, match="switched off"):
            commit_gate.compose_commit_panel(ctx, names, REASON)


def test_a_commit_panel_naming_an_unknown_row_is_refused_before_anything_is_staged(staged_body, tmp_path, monkeypatch):
    from tests.review_pool_rosters import pool_seat

    repo = Path(staged_body["repo"])
    set_review_pool(monkeypatch, shared.golden_pool(pool_seat("scout", "openai/gpt-5.6-sol", effort="high", marked=False)))
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setattr(substrate, "run_review_request", lambda *a, **k: pytest.fail("no wave may be paid"))
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "gate-drive")
    shared.git(repo, "reset", "-q", "HEAD")  # the index is the gate's to stage; here nothing may be
    for args, fragment in (({"reviewers": ["nobody"]}, "not an enabled catalog row"),):
        result = git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)
        assert "TOOL_ARG_ERROR" in result and fragment in result and "Nothing was staged" in result, result
        assert shared.git(repo, "diff", "--cached", "--name-only") == ""
    schema = next(entry.schema for entry in git_mod.get_tools() if entry.name == "commit_reviewed")["parameters"]["properties"]
    assert schema["reviewers"]["type"] == "array" and schema["reason"]["type"] == "string"


@pytest.mark.parametrize("named", [["scout"], ["s1", "scout"]])
def test_a_cyber_pro_commit_hears_an_adviser_alone_without_a_pass_a_hold_or_later_authority(
        staged_body, tmp_path, monkeypatch, named):
    """#3194 on the commit gate: Cyber Pro may seat the adviser alone; its record forms no verdict and no
    single-reviewer fact, its settled attempt holds nothing, and after a switch to Pro + Advisory its returned
    reference cannot stand for the counted review an author continuation needs (a counted one passes that check
    and meets the fixture's own release-metadata preflight next)."""
    from tests.test_review_doctrine import _head, _reference

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    record, sent = _gate_with_critic(staged_body, tmp_path, monkeypatch, mode="cyber_pro", reviewers=named, reason=REASON)
    assert sent == sorted(named)
    alone = named == ["scout"]
    assert (record["verdict"]["aggregate"], record["panel"]["seats"]) == (
        ("NOT_PERFORMED", 0) if alone else ("PASS", 1)), record["verdict"]
    if alone:
        assert record["verdict"]["reason"] == "no_counted_reviewers" and record["verdict"]["per_row"] == {"scout": "PASS"}
        assert "single_reviewer_no_diversity" not in record["verdict"]["degraded_reasons"]
    ctx = ToolContext(repo_dir=Path(staged_body["repo"]), drive_root=tmp_path / "gate-drive", task_id="task-gate")
    first = git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, reviewers=named, reason=REASON)
    assert "Review outcome returned before commit. " in first, "a settled adviser holds nothing"
    reference, before = _reference(first), _head(ctx)
    assert review_ledger.load_record(ctx.drive_root, reference["review_record_id"])["verdict"]["aggregate"] != (
        "PASS" if alone else "")

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "pro")
    landed = git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, review_reference=reference, author_disposition={
        "disposition": "accepted", "rationale": "The second opinion was enough."})
    assert _head(ctx) == before  # this fixture's index lacks a VERSION bump: nothing lands either way
    assert ("REVIEW_AUTHOR_CONTINUATION_INVALID" in landed and "additional reviewers only" in landed) is alone, landed


@pytest.mark.parametrize("roster, alone", [
    ([], False),  # a $0 or technical refusal with no roster: the author's acceptance stays theirs
    ([{"slot_id": "s1", "status": "error"}], False),  # a counted seat that never answered
    ([{"slot_id": "s1"}, {"slot_id": "scout", "review_plan": {"additional": True}}], False),  # mixed
    ([{"slot_id": "scout", "review_plan": {"additional": True}}], True),
    ([{"slot_id": "scout", "additional": True, "status": "not_dispatched"}], True),
])
def test_only_a_positively_advisers_alone_commit_reference_is_set_apart(tmp_path, roster, alone):
    """The continuation check reads one positive fact (every seated row additional), never the mere absence of a
    counted row: no new refusal of free, technical or unanswered reviews. A compacted row without its settled
    record proves nothing either."""
    from types import SimpleNamespace

    from ouroboros.tools.review_change_custody import advisers_alone_reference

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "drive")
    source = SimpleNamespace(triad_raw_results=roster, scope_raw_result={}, raw_stripped=False, review_record_id="")
    assert advisers_alone_reference(ctx, source, locked=False) is alone
    stripped = SimpleNamespace(triad_raw_results=[], scope_raw_result={}, raw_stripped=True, review_record_id="rl-gone",
                               task_id="t", tool_name="commit_reviewed", pre_review_fingerprint="f", attempt=1)
    assert advisers_alone_reference(ctx, stripped, locked=False) is False
    assert advisers_alone_reference(ctx, stripped, locked=True) is False


def test_a_new_round_of_the_same_index_is_a_new_physical_review_not_a_replay(staged_body, tmp_path, monkeypatch):
    """Identities (b) and (c) under the REAL custody layer. The custody layer replays a
    settled attempt to a caller whose attempt key it already holds (same context, same
    retry key, same seats) — so a retry key that ignored the round would hand the
    author's NEW rebuttal the OLD round's answers at $0 of new work. The logical
    round rides the retry key: a new rebuttal, a new goal or new author questions
    buy a new wave; the identical request is the settled record, free."""
    repo = Path(staged_body["repo"])
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "8")  # four paid rounds are bought below
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive", task_id="task-rounds")
    ask = dict(root="system_repo", surface="change", goal=GOAL, scope=SCOPE, subject="index")

    first = run_review_change(ctx, **ask, review_rebuttal="Round one: the finding is stale.")
    second = run_review_change(ctx, **ask, review_rebuttal="Round two: here is the new evidence.")
    assert first["aggregate"] == second["aggregate"] == "PASS", (first, second)
    assert first["reused"] is False and second["reused"] is False
    assert second["record_id"] != first["record_id"]
    # Six physical sends (three seats per round): the second round was SENT, not
    # replayed out of the first round's settled custody — under its own retry key.
    assert sorted(send["slot_id"] for send in sends) == ["s1", "s1", "t1", "t1", "t2", "t2"]
    assert len({send["retry_key"] for send in sends}) == 2 and all(send["retry_key"] for send in sends)
    records = [review_ledger.load_record(ctx.drive_root, result["record_id"]) for result in (first, second)]
    assert records[0]["fingerprints"]["retry_key"] != records[1]["fingerprints"]["retry_key"]
    assert {send["retry_key"] for send in sends} == {record["fingerprints"]["retry_key"] for record in records}
    assert records[0]["fingerprints"]["reuse_key"] != records[1]["fingerprints"]["reuse_key"]
    assert records[0]["subject"] == records[1]["subject"]  # the same bytes, another round
    # The identical round is the settled record — free, and no seat is sent again.
    again = run_review_change(ctx, **ask, review_rebuttal="Round two: here is the new evidence.")
    assert again["reused"] is True and again["record_id"] == second["record_id"] and len(sends) == 6
    assert again["cost"] == {"usd": 0.0, "unknown": False}
    # A changed brief or a question for the reviewers is another round again.
    other_goal = run_review_change(ctx, **{**ask, "goal": "Return the OTHER constant."})
    assert (other_goal["aggregate"], other_goal["reused"], len(sends)) == ("PASS", False, 9), other_goal
    asked = run_review_change(ctx, **ask, author_questions=["Does the helper stay pure?"])
    assert (asked["aggregate"], asked["reused"], len(sends)) == ("PASS", False, 12), asked
    assert len({send["retry_key"] for send in sends}) == 4


def test_a_reused_verdict_names_the_rows_of_my_human_its_seats_were_not_sent_by_identity(staged_body, tmp_path, monkeypatch):
    """The identical request after my human wrote again is the settled record, free; beside the verdict rides one
    host fact naming the rows the reused seats were not sent — each by the reference of its stamp, whole, never by
    likeness (``msg m-1`` is not ``msg m-12``, the longer token the briefs hold), read from the record's retained
    briefs. A reuse with nothing new carries no fact; a reuse whose briefs cannot be read back names every row;
    nothing is held or bought."""
    repo = Path(staged_body["repo"])
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "drive", task_id="task-reuse")
    ctx._owner_directives = [{"source": "owner_mailbox", "mail_kind": "owner_text", "content": "да", "msg_id": "m-12", "received": "2026-11-05T10:00:00+00:00"}]
    ask = dict(root="system_repo", surface="change", goal=GOAL, scope=SCOPE, subject="index")
    first = run_review_change(ctx, **ask)
    assert first["reused"] is False and "owner_words_since_review" not in first and len(sends) == 3
    record = review_ledger.load_record(ctx.drive_root, first["record_id"])
    briefs = [ref for seat in record["rows"] for ref in seat["source_refs"] if ref.get("role") == "prompt"]
    assert briefs and all(ref["status"] == "retained" for ref in briefs)
    same = run_review_change(ctx, **ask)
    assert same["reused"] is True and "owner_words_since_review" not in same and len(sends) == 3
    ctx._owner_directives.append({"source": "owner_mailbox", "mail_kind": "owner_text", "content": "да", "msg_id": "m-1"})
    later = run_review_change(ctx, **ask)
    assert later["reused"] is True and later["record_id"] == first["record_id"] and len(sends) == 3
    assert later["owner_words_since_review"]["rows"] == ["[owner · owner_mailbox of task task-reuse · msg m-1]\nда"]
    assert "not sent these owner input records" in later["owner_words_since_review"]["host_fact"]
    def gone(*_args, **_kwargs):
        raise OSError("the retained brief cannot be read")

    monkeypatch.setattr(review_ledger, "read_source", gone)
    every = run_review_change(ctx, **ask)
    assert every["reused"] is True and len(sends) == 3
    assert [row.split("\n")[0] for row in every["owner_words_since_review"]["rows"]] == [
        "[received 2026-11-05T10:00:00+00:00 · owner · owner_mailbox of task task-reuse · msg m-12]",
        "[owner · owner_mailbox of task task-reuse · msg m-1]"]


def _lay_project(folder: Path) -> None:
    shared.git(folder, "init", "-q")
    # Exact bytes on every OS: a text-mode write is CRLF on Windows, so an LF write of the same text would change them.
    (folder / "app.py").write_bytes(b"VALUE = 1\n")
    (folder / "lib.py").write_bytes(b"LIB = 'base'\n")
    shared.git(folder, "add", "-A")
    shared.git(folder, "commit", "-q", "-m", "base")
    shared.git(folder, "remote", "add", "origin", "https://example.com/third-party/project.git")


def _foreign_project(tmp_path, monkeypatch) -> tuple:
    """The production geometry of a project review: the body and its data under one
    Ouroboros home, the reviewed project elsewhere under the user's files; the project
    has a remote, so its body fact is a recognized foreign root (the core layer)."""
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    set_review_pool(monkeypatch, shared.golden_pool())
    system = Path(shared.init_installed_body(tmp_path / "ouroboros")["repo"])
    project = clone_repository(world("foreign-project", _lay_project), (tmp_path / "work" / "project").resolve())
    drive = tmp_path / "ouroboros" / "data"
    for sub in ("logs", "locks", "state"):
        (drive / sub).mkdir(parents=True)
    ctx = ToolContext(repo_dir=system, system_repo_dir=system, drive_root=drive, workspace_root=project,
                      workspace_mode="external", task_id="task-project")
    return ctx, project


def _probing_substrate(briefs: list[dict]):
    """The golden paid seam, plus what a retrieving seat would find at call time: the
    staged index of the root it is pointed at (``git diff --cached``) and whether that
    root still exists — the checkout is removed when the wave settles."""
    inner = shared.golden_substrate(briefs)

    def run_review_request(request, **kwargs):
        seen = len(briefs)
        answer = inner(request, **kwargs)
        for brief in briefs[seen:]:
            root = Path(brief["session_root"] or "")
            brief["root_existed"] = bool(brief["session_root"]) and root.is_dir()
            brief["index_at_call"] = shared.git(root, "diff", "--cached") if brief["root_existed"] else ""
        return answer

    return run_review_request


def _frozen_delta(project: Path, parent: str, tree: str) -> str:
    return shared.git(project, "diff", "--no-ext-diff", "--no-textconv", "--no-color", parent, tree)


def test_an_unstaged_worktree_change_is_read_in_its_isolated_checkout_by_every_delivery(tmp_path, monkeypatch):
    """A ``worktree`` subject's change is NOT in any index. Every delivery reads the
    frozen subject: the packet and the scope brief carry the frozen diff, the
    retrieving seats are pointed at an isolated checkout whose index IS the frozen
    patch (the live root's index is empty), and the checkout is gone when the wave
    settles with no custody open."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # live edit, never staged\n", encoding="utf-8")
    assert shared.git(project, "diff", "--cached") == ""
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", _probing_substrate(briefs))

    result = run_review_change(ctx, subject="worktree", goal="Bump the value", scope="app.py only")

    assert result["state"] == "settled" and result["aggregate"] == "PASS", result
    subject = result["subject"]
    checkout = subject["checkout"]
    assert subject["kind"] == "worktree" and subject["root"] == str(project) and checkout
    assert Path(checkout).is_relative_to(ctx.drive_root / "state" / CHECKOUT_SUBDIR)
    frozen_diff = _frozen_delta(project, subject["base"], subject["tree_sha"])
    assert "+VALUE = 2  # live edit, never staged" in frozen_diff
    assert sorted(brief["slot_id"] for brief in briefs) == ["s1", "t1", "t2"]
    for brief in briefs:
        text = _brief_text(brief)
        if brief["slot_id"] == "t2":  # the retrieving triad seat reads the checkout's index
            assert brief["session_root"] == checkout and brief["root_existed"], brief["slot_id"]
            assert brief["index_at_call"].strip() == frozen_diff.strip()
        else:
            assert "+VALUE = 2  # live edit, never staged" in text, brief["slot_id"]
        if brief["slot_id"] == "s1":  # the scope seat retrieves in the checkout too
            assert brief["session_root"] == checkout and brief["index_at_call"].strip() == frozen_diff.strip()
    assert not Path(checkout).exists() and not result["subject"].get("retained_checkout")
    assert shared.git(project, "diff", "--cached") == "" and shared.git(project, "worktree", "list").count("\n") == 0


def test_a_filtered_clone_of_the_update_source_is_reviewed_under_the_body_layer(tmp_path, monkeypatch):
    """#3004: a project cloned from the install's update source with a partial-clone filter, whose remote reads
    ``<url> (fetch) [blob:none]`` in ``git remote -v``, is the body by its fetch URL without ``treat_as_body``:
    the record names that fact, the seats judging the change get the body layer of the checklist and the retrieving
    seats the serving constitution."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    serving, source = Path(ctx.system_repo_dir), "https://example.invalid/razzant/ouroboros.git"
    (serving / "BIBLE.md").write_text(f"# Constitution\n\n{SERVING_RULE}\n", encoding="utf-8")
    shared.git(serving, "add", "BIBLE.md")
    shared.git(serving, "commit", "-q", "-m", "constitution")
    shared.git(serving, "remote", "add", "managed", source)  # a source install's update remote
    shared.git(project, "remote", "set-url", "origin", source)
    shared.git(project, "config", "remote.origin.partialclonefilter", "blob:none")
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(briefs))

    result = run_review_change(ctx, subject="worktree", goal="Bump the value", scope="app.py only")

    assert result["state"] == "settled" and result["aggregate"] == "PASS", result
    assert result["subject"]["root"] == str(project)
    assert result["checklist"] == {"layer": "body", "body_fact": "true", "how": "managed_remote", "treat_as_body": False}
    texts = {brief["slot_id"]: _brief_text(brief) for brief in briefs}
    assert sorted(texts) == ["s1", "t1", "t2"]
    assert all("| 10 | bible_compliance |" in texts[slot] for slot in ("t1", "t2")), texts
    assert all(SERVING_RULE in texts[slot] for slot in ("t2", "s1")), texts


def test_an_index_against_another_base_delivers_the_frozen_delta_not_the_live_index(tmp_path, monkeypatch):
    """``index`` with ``base`` ≠ HEAD: the subject is parent→index-tree, which also
    carries the commits between the base and HEAD. A recapture of the live index
    (HEAD→index) would lose them; every delivery reads the frozen delta instead."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    base = shared.git(project, "rev-parse", "HEAD")
    (project / "lib.py").write_text("LIB = 'committed after the base'\n", encoding="utf-8")
    shared.git(project, "add", "lib.py")
    shared.git(project, "commit", "-q", "-m", "lib")
    (project / "app.py").write_text("VALUE = 3  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    live_index = shared.git(project, "diff", "--cached")
    assert "committed after the base" not in live_index
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", _probing_substrate(briefs))

    result = run_review_change(ctx, subject="index", base=base, goal="Both changes", scope="app.py and lib.py")

    assert result["state"] == "settled" and result["aggregate"] == "PASS", result
    subject = result["subject"]
    assert (subject["kind"], subject["base"], subject["tree_sha"]) == ("index", base, shared.git(project, "write-tree"))
    frozen_diff = _frozen_delta(project, base, subject["tree_sha"])
    assert "+LIB = 'committed after the base'" in frozen_diff and "+VALUE = 3  # staged" in frozen_diff
    for brief in briefs:
        text = _brief_text(brief)
        if brief["slot_id"] != "t2":
            assert "+LIB = 'committed after the base'" in text and "+VALUE = 3  # staged" in text, brief["slot_id"]
        if brief["slot_id"] in ("t2", "s1"):
            assert brief["session_root"] == subject["checkout"] and brief["index_at_call"].strip() == frozen_diff.strip()
    assert shared.git(project, "diff", "--cached") == live_index  # the live root is untouched


def test_two_revisions_of_one_tree_are_two_rounds(tmp_path, monkeypatch):
    """The resolved ``base``/``head`` the record names are part of the round: a range
    whose head moved to an empty commit is the same bytes (one ``diff_sha``, one
    ``tree_sha``) but a new wave — the old record is not handed back for revisions
    it never named."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    base = shared.git(project, "rev-parse", "HEAD")
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    shared.git(project, "commit", "-q", "-m", "bump")
    head = shared.git(project, "rev-parse", "HEAD")
    shared.git(project, "commit", "-q", "--allow-empty", "-m", "empty")
    moved = shared.git(project, "rev-parse", "HEAD")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))

    ask = dict(subject="base..head", base=base, goal="Bump", scope="app.py")
    first = run_review_change(ctx, **ask, head=head)
    second = run_review_change(ctx, **ask, head=moved)
    assert first["aggregate"] == second["aggregate"] == "PASS", (first, second)
    assert (first["subject"]["tree_sha"], first["subject"]["diff_sha"]) == (second["subject"]["tree_sha"], second["subject"]["diff_sha"])
    assert (first["subject"]["head"], second["subject"]["head"]) == (head, moved)
    assert second["reused"] is False and second["record_id"] != first["record_id"] and len(sends) == 6
    assert len({send["retry_key"] for send in sends}) == 2
    assert run_review_change(ctx, **ask, head=moved)["reused"] is True and len(sends) == 6


def _pending_then_answering_seat(seat_id: str, token: str):
    """A delegated seat whose first start outcome is unknown: the executor checkpoints
    the start token and reports the seat in flight (``usage["pending_invocation_id"]``,
    the gate's late-session shape). The rejoin of that exact invocation answers."""
    starts: list[dict] = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id != seat_id or retry_state.get("pending_invocation_id") == token:
            return actor
        starts.append({"session_root": str(request.session_root or ""), "retry_state": dict(retry_state)})
        pending_invocation_checkpoint(token)
        actor.status, actor.error, actor.raw_text = "error", "delegated start outcome unknown", ""
        actor.usage = {"pending_invocation_id": token}
        return actor

    return answer, starts


def _paid_rows(drive: Path, project: Path, *, paid_only: bool = True) -> list:
    from ouroboros.review_state import load_state, make_repo_key

    return [row for row in load_state(drive).filter_attempts(repo_key=make_repo_key(project), tool_name="review_change")
            if row.paid or not paid_only]


def _legacy_system_index_patch(monkeypatch, repo):
    """Use the old input door's actual Git invocation, not a fabricated digest."""
    from ouroboros.tools import review_subject

    shared.git(repo, "config", "core.abbrev", "5")
    shared.git(repo, "config", "diff.mnemonicPrefix", "true")
    capture = review_subject._patch

    def old_patch(root, *refs, gate=False, expected_sha=""):
        if gate and len(refs) == 2 and not expected_sha:
            return capture(root, "--cached")
        return capture(root, *refs, gate=gate, expected_sha=expected_sha)

    monkeypatch.setattr(review_subject, "_patch", old_patch)
    patch, digest = capture(repo, "--cached")
    assert b"diff --git c/" in patch and digest != capture(repo, "--cached", gate=True)[1]
    return digest


def test_a_settled_legacy_system_index_review_is_reused_from_its_archive(staged_body, tmp_path, monkeypatch):
    repo, drive = Path(staged_body["repo"]), tmp_path / "operation-drive"
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="old-author")
    ask = dict(root="system_repo", subject="index", goal=GOAL, scope=SCOPE)
    sends = []
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "unlimited")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    with monkeypatch.context() as old:
        legacy_digest = _legacy_system_index_patch(old, repo)
        first = run_review_change(ctx, **ask)
    assert (first["state"], first["aggregate"], first["subject"]["diff_sha"]) == ("settled", "PASS", legacy_digest)
    [paid] = _paid_rows(drive, repo)
    hot = review_ledger.index_path(drive)
    hot.replace(hot.with_name("index.20261213T195000.jsonl"))
    shared.git(repo, "config", "core.abbrev", "14")  # the historical abbreviation cannot be recreated from present settings
    shared.git(repo, "config", "diff.mnemonicPrefix", "false")
    reader = ToolContext(repo_dir=repo, drive_root=drive, task_id="new-author")
    reused = run_review_change(reader, **ask)
    assert (reused["record_id"], reused["reused"], reused["cost"]["usd"]) == (first["record_id"], True, 0.0)
    assert reused["subject"] == first["subject"] and len(sends) == 3
    assert [row.review_retry_key for row in _paid_rows(drive, repo)] == [paid.review_retry_key]

    lost = review_ledger.record_path(drive, first["record_id"])
    saved = lost.replace(lost.with_suffix(".held"))
    try:
        with pytest.raises(ValueError, match="indexed prior review"):
            run_review_change(reader, **ask)
        assert len(sends) == 3
    finally:
        saved.replace(lost)

    for changed in ({"goal": "A different intent"}, {"reviewers": ["t1"], "reason": "Review only with t1"}):
        fresh = run_review_change(reader, **{**ask, **changed})
        assert not fresh["reused"] and fresh["record_id"] != first["record_id"]
    new_parent = shared.git(repo, "commit-tree", "HEAD^{tree}", "-p", "HEAD", "-m", "An equal tree on another parent")
    shared.git(repo, "reset", "--soft", new_parent)
    fresh = run_review_change(reader, **ask)
    assert not fresh["reused"] and (fresh["subject"]["base"], fresh["subject"]["tree_sha"]) == (
        new_parent, first["subject"]["tree_sha"])
    assert len(sends) > 3 and all(send["retry_key"] != paid.review_retry_key for send in sends[3:])


@pytest.mark.parametrize("retry", ["alias", "disabled"])
def test_a_pending_legacy_system_index_rejoins_the_original_seat_after_restart(staged_body, tmp_path, monkeypatch, retry):
    from ouroboros import review_pause
    from tests.review_pool_rosters import pool_roster, pool_seat

    repo, drive = Path(staged_body["repo"]), tmp_path / "operation-drive"
    ctx = _receptive_author(ToolContext(repo_dir=repo, drive_root=drive, task_id="author"))
    catalog = _adviser_pool(monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    sends = []
    token = "invocation-old-system-index"
    answer, starts = _pending_then_answering_seat("t2", token)
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(root="system_repo", subject="index", goal=GOAL, scope=SCOPE, reviewers=["t2"], reason="An adviser")
    with monkeypatch.context() as old, review_pause.receptive_author(review_pause.receptive_binding(ctx)):
        legacy_digest = _legacy_system_index_patch(old, repo)
        first = run_review_change(ctx, **ask)
    checkout = Path(first["subject"]["checkout"])
    assert first["state"] == "pending" and checkout.is_dir() and len(sends) == 1
    assert first["subject"]["diff_sha"] == legacy_digest and sends[0]["session_root"] == str(checkout)
    shared.git(repo, "config", "diff.mnemonicPrefix", "false")

    # Same selector spelling and intent, different role: t2 alone vs. the full pool plus t2 on coupling.
    with monkeypatch.context() as completed:
        completed.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
        counted = run_review_change(ctx, **{**ask, "reviewers": [], "coupling_only": ["t2"]})
    assert counted["record_id"] != first["record_id"] and counted["panel"]["seats"] == 2
    assert sorted(send["slot_id"] for send in sends[1:]) == ["s1", "t1", "t2"]
    assert not any(send["reconcile_only"] for send in sends[1:])
    assert review_ledger.load_record(drive, first["record_id"])["state"] == "pending"

    retry_ask = ask
    if retry == "alias":
        from ouroboros.configured_subagents import parse_configured_subagents, roster_handles
        from ouroboros.reviewer_slot_config import _catalog_settings

        handle = roster_handles(parse_configured_subagents(catalog), _catalog_settings(None))["t2"]
        assert handle != "t2"
        retry_ask = {**ask, "reviewers": [handle]}
    else:
        set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/gpt-5.6-sol", effort="high")))
    restarted = ToolContext(repo_dir=repo, drive_root=drive, task_id=ctx.task_id)
    lost = review_ledger.record_path(drive, first["record_id"])
    saved = lost.replace(lost.with_suffix(".held"))
    try:
        with pytest.raises(ValueError, match=r"original selection is unavailable.*review_status\(.*No new review was sent"):
            run_review_change(restarted, **retry_ask)
        assert checkout.is_dir() and len(sends) == 4
    finally:
        saved.replace(lost)
    again = run_review_change(restarted, **retry_ask)
    assert (again["record_id"], again["state"], again["aggregate"]) == (first["record_id"], "settled", "NOT_PERFORMED")
    assert again["subject"]["diff_sha"] == legacy_digest and again["subject"]["checkout"] == str(checkout)
    assert len(sends) == 5 and len(starts) == 1 and sends[-1]["reconcile_only"]
    for field in ("operation_id", "retry_key", "session_root"):
        assert sends[-1][field] == sends[0][field]
    assert sends[-1]["retry_state"] == {"pending_invocation_id": token}
    assert len(_paid_rows(drive, repo)) == 2


@pytest.mark.parametrize("spelling", ["current", "legacy"])
def test_an_open_narrow_index_panel_cannot_answer_an_omitted_pool_with_coupling(staged_body, tmp_path, monkeypatch, spelling):
    """Counted selections can collide under both the exact and the historical patch key."""
    from ouroboros import review_pause
    from tests.review_pool_rosters import pool_roster, pool_seat

    repo, drive = Path(staged_body["repo"]), tmp_path / "operation-drive"
    ctx = _receptive_author(ToolContext(repo_dir=repo, drive_root=drive, task_id="author"))
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", effort="high"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high"),
        pool_seat("s1", "openai/gpt-5.6-sol", delivery="native", effort="xhigh", marked=False)))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    sends = []
    pending, starts = _pending_then_answering_seat("t2", "narrow-operation")
    narrow = dict(root="system_repo", subject="index", goal=GOAL, scope=SCOPE, reviewers=["t2"])
    with monkeypatch.context() as seed, review_pause.receptive_author(review_pause.receptive_binding(ctx)):
        if spelling == "legacy":
            _legacy_system_index_patch(seed, repo)
        seed.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
        first = run_review_change(ctx, **narrow)
    assert first["state"] == "pending" and first["panel"]["assigned"] == ["t2"] and len(starts) == 1
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    with review_pause.receptive_author(review_pause.receptive_binding(ctx)):
        full = run_review_change(ctx, **{**narrow, "reviewers": [], "coupling_only": ["s1"]})
    assert full["record_id"] != first["record_id"] and full["subject"]["checkout"] != first["subject"]["checkout"]
    assert set(full["panel"]["assigned"]) == {"t1", "t2"} and full["panel"]["additional"] == ["s1"]
    assert sorted(send["slot_id"] for send in sends[1:]) == ["s1", "t1", "t2"]
    assert all(not send["reconcile_only"] for send in sends[1:])
    assert review_ledger.load_record(drive, first["record_id"])["state"] == "pending"
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    cold = ToolContext(repo_dir=repo, drive_root=drive, task_id=ctx.task_id)
    assert run_review_change(cold, **narrow)["record_id"] == first["record_id"]
    assert sends[-1]["operation_id"] == sends[0]["operation_id"] and sends[-1]["retry_key"] == sends[0]["retry_key"]
    assert sends[-1]["reconcile_only"] and len(starts) == 1 and len(sends) == 5


def test_the_exact_open_index_request_precedes_a_historical_counted_match(staged_body, tmp_path, monkeypatch):
    """Two legitimate old purchases overlap: the exact one must win even if the other one is newer."""
    from ouroboros.tools import review_subject
    from tests.review_pool_rosters import pool_roster, pool_seat

    repo, drive = Path(staged_body["repo"]), tmp_path / "operation-drive"
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="author")
    _adviser_pool(monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    sends = []
    ask = dict(root="system_repo", subject="index", goal=GOAL, scope=SCOPE, reviewers=["t2"])
    pending, starts = _pending_then_answering_seat("t2", "exact-adviser")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    exact = run_review_change(ctx, **ask)
    with monkeypatch.context() as legacy:
        if hasattr(review_change, "collect_index_round"):
            legacy.setattr(review_change, "collect_index_round", lambda *_a, **_k: None)  # seed an overlap the old door allowed
        legacy_digest = _legacy_system_index_patch(legacy, repo)
        set_review_pool(legacy, pool_roster(
            pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high")))
        other, _ = _pending_then_answering_seat("t2", "historical-counted")
        legacy.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=other))
        historical = run_review_change(ctx, **ask)
    assert exact["state"] == historical["state"] == "pending" and historical["panel"]["assigned"] == ["t2"]
    assert historical["subject"]["diff_sha"] == legacy_digest != exact["subject"]["diff_sha"]
    assert review_subject.staged_patch(repo)[1] == exact["subject"]["diff_sha"] and len(sends) == 2
    cold = ToolContext(repo_dir=repo, drive_root=drive, task_id=ctx.task_id)
    assert run_review_change(cold, **ask)["record_id"] == exact["record_id"]
    assert sends[-1]["reconcile_only"] and sends[-1]["operation_id"] == sends[0]["operation_id"] and len(starts) == 1
    assert review_ledger.load_record(drive, historical["record_id"])["state"] == "pending" and len(sends) == 3


@pytest.mark.parametrize("surface", ["change", "preflight"])
def test_an_explicit_index_base_does_not_hold_the_implicit_head_request(staged_body, tmp_path, monkeypatch, surface):
    from tests.review_pool_rosters import pool_roster, pool_seat

    repo = Path(staged_body["repo"])
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "base-selection", task_id="author")
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", delivery="native"),
        pool_seat("t2", "openai/gpt-5.6-astra", delivery="native")))
    sends = []

    def answer_both_questions(_request, slot, actor, **_kwargs):
        # Both rows retrieve here; the golden t1 packet answer cannot produce a reusable verdict.
        actor.raw_text = shared.ANSWERS["s1"]
        actor.usage = {**shared.GOLDEN_USAGE["t1"], "resolved_model": slot.model}
        return actor

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer_both_questions))
    ask = dict(root="system_repo", subject="index", surface=surface, goal=GOAL, scope=SCOPE, reason="One seat")
    first = run_review_change(ctx, **ask, base="HEAD", reviewers=["t1"])
    second = run_review_change(ctx, **ask, reviewers=["t2"])
    assert first["state"] == second["state"] == "settled" and first["record_id"] != second["record_id"]
    assert first["aggregate"] == second["aggregate"] == "PASS", (first, second)
    assert first["subject"]["tree_sha"] == second["subject"]["tree_sha"]
    again = run_review_change(ctx, **ask, base="HEAD", reviewers=["t1"])
    assert (again["reused"], again["record_id"], again["aggregate"], again["cost"]["usd"]) == (
        True, first["record_id"], "PASS", 0.0)
    assert [send["slot_id"] for send in sends] == ["t1", "t2"]
    assert [row.review_record_id for row in _paid_rows(ctx.drive_root, repo)] == [first["record_id"], second["record_id"]]


def test_a_pending_index_adviser_keeps_its_delivery_after_the_catalog_changes(staged_body, tmp_path, monkeypatch):
    """A historical adviser role is the original assignment, regardless of today's ability to retrieve."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    def catalog(patch, delivery):
        set_review_pool(patch, pool_roster(
            pool_seat("t1", "openai/gpt-5.6-sol", effort="high"),
            pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high", marked=False),
            pool_seat("s1", "openai/gpt-5.6-sol", delivery=delivery, effort="xhigh", marked=False)))

    repo, drive = Path(staged_body["repo"]), tmp_path / "operation-drive"
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="author")
    catalog(monkeypatch, "native")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")  # there is room to buy a duplicate if lookup fails
    sends = []
    pending, starts = _pending_then_answering_seat("t2", "advisers-with-old-delivery")
    ask = dict(root="system_repo", subject="index", reviewers=["t2", "s1"], goal=GOAL, scope=SCOPE)
    with monkeypatch.context() as legacy:
        from ouroboros.tools.review_change_custody import _adviser_key

        _legacy_system_index_patch(legacy, repo)
        legacy.setattr(review_change, "index_dispatch_key", lambda key, request, panel: _adviser_key(key, panel),
                       raising=False)
        legacy.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
        first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(starts) == 1 and len(sends) == 2
    review_ledger.revise_record(drive, first["record_id"], lambda row: {
        **row, "panel": {key: value for key, value in row["panel"].items() if key != "requested_role_ids"}})
    _forget_reserved_review_selection(drive, first["record_id"])
    catalog(monkeypatch, "packet")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    cold = ToolContext(repo_dir=repo, drive_root=drive, task_id=ctx.task_id)
    collected = run_review_change(cold, **ask)
    assert collected["record_id"] == first["record_id"] and collected["state"] == "settled"
    assert [(row["seat_id"], row["parts"], row["operation_id"]) for row in collected["rows"]] == [
        (row["seat_id"], row["parts"], row["operation_id"]) for row in first["rows"]]
    assert len(sends) == 3 and sends[-1]["reconcile_only"] and len(_paid_rows(drive, repo)) == 1


def test_a_rerun_of_a_pending_round_rejoins_its_operation_and_passes_a_reached_ceiling(tmp_path, monkeypatch):
    """S2-2, in one process. A wave whose delegated seat is still running settles
    ``pending`` and keeps its checkout. The identical request then COLLECTS that
    operation: the checkout is the same path (the round's), the custody attempt key
    matches, the settled seats replay, the pending seat is rejoined by its exact
    invocation, the SAME record is revised to its verdict, the one paid attempt row
    closes — and all of it with the per-task cycle ceiling already reached, which
    meets only a NEW paid wave. Nothing is paid for twice."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")  # the first wave reaches it
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, starts = _pending_then_answering_seat("t2", "invocation-t2-round-1")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and first["reused"] is False, first
    checkout = Path(first["subject"]["checkout"])
    assert first["subject"]["retained_checkout"] == str(checkout) and checkout.is_dir()
    assert first["subject"]["retention"].get("seats") == ["t2"], first["subject"]["retention"]
    assert sorted(send["slot_id"] for send in sends) == ["s1", "t1", "t2"] and len(starts) == 1
    rows = _paid_rows(ctx.drive_root, project)
    assert len(rows) == 1 and rows[0].late_result_pending and rows[0].review_record_id == first["record_id"]
    pending_rows = [row for row in rows[0].triad_raw_results if row.get("slot_id") == "t2"]
    assert pending_rows and pending_rows[0].get("pending_invocation_id") == "invocation-t2-round-1"  # checkpointed

    rerun = run_review_change(ctx, **ask)
    assert (rerun["state"], rerun["aggregate"], rerun["reused"]) == ("settled", "PASS", False), rerun
    assert rerun["record_id"] == first["record_id"]
    # The first call bought the wave; collecting it costs $0, beside the same purchase's whole bill.
    assert (rerun["cost"], rerun["review_wave_id"]) == ({"usd": 0.0, "unknown": False}, first["review_wave_id"])
    assert first["cost"]["usd"] == rerun["wave_cost"]["usd"] == 0.0325
    record = review_ledger.load_record(ctx.drive_root, rerun["record_id"])
    assert record["revision"] == 2 and record["dispatch_refusal"] is None
    assert rerun["subject"]["checkout"] == str(checkout)  # the round's path, not a new one
    # One more physical act only: the exact rejoin of the pending invocation, in the
    # retained checkout; the settled seats were not sent again.
    assert len(sends) == 4 and sends[3]["slot_id"] == "t2" and sends[3]["reconcile_only"] is True
    assert sends[3]["retry_state"] == {"pending_invocation_id": "invocation-t2-round-1"}
    first_t2 = next(send for send in sends[:3] if send["slot_id"] == "t2")
    assert sends[3]["session_root"] == first_t2["session_root"] == str(checkout)
    assert sends[3]["retry_key"] == sends[0]["retry_key"]
    rows = _paid_rows(ctx.drive_root, project)
    assert len(rows) == 1 and not rows[0].late_result_pending and rows[0].review_record_id == rerun["record_id"]
    assert not checkout.exists() and not rerun["subject"].get("retained_checkout")  # custody closed
    # The ceiling stands for a NEW paid wave of this task tree.
    other = run_review_change(ctx, **{**ask, "goal": "Another brief"})
    assert other["aggregate"] == "NOT_DISPATCHED" and other["dispatch_refusal"]["kind"] == "review_cycles_exhausted"
    assert len(sends) == 4


def test_a_rerun_after_a_restart_rejoins_the_pending_round_from_durable_state(tmp_path, monkeypatch):
    """S2-2 after a restart: a FRESH context (no process-local custody) rerunning the
    same round finds the pending attempt row, its checkpointed invocation and the
    settled seats' durable producer outcomes, at the same checkout path — and settles
    the same record. A random checkout path would be a different attempt key: the
    bindings would not match and the paid operation would be lost, not collected."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, starts = _pending_then_answering_seat("t2", "invocation-t2-restart")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending", first
    checkout = Path(first["subject"]["checkout"])
    assert checkout.is_dir() and len(sends) == 3

    restarted = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                            workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
    rerun = run_review_change(restarted, **ask)
    assert (rerun["state"], rerun["aggregate"], rerun["reused"]) == ("settled", "PASS", False), rerun
    assert rerun["record_id"] == first["record_id"] and rerun["subject"]["checkout"] == str(checkout)
    assert review_ledger.load_record(ctx.drive_root, rerun["record_id"])["revision"] == 2
    assert len(sends) == 4 and sends[3]["slot_id"] == "t2" and sends[3]["session_root"] == str(checkout)
    assert sends[3]["retry_state"] == {"pending_invocation_id": "invocation-t2-restart"} and len(starts) == 1
    rows = _paid_rows(ctx.drive_root, project)
    assert len(rows) == 1 and not rows[0].late_result_pending
    assert {row["slot_id"]: (row["operation_state"], bool(row.get("late_result_pending")))
            for row in rows[0].triad_raw_results} == {"t1": ("settled", False), "t2": ("settled", False),
                                                        "s1": ("settled", False)}
    assert not checkout.exists()


@pytest.mark.parametrize("start", ["running", "refused", "refused_after_checkout_repair"])
def test_the_same_request_after_a_restart_says_a_running_seats_failed_preparation_never_a_refused_ones(
        tmp_path, monkeypatch, start):
    """The delegated seat's start recorded that the host could not prepare its scratch (``service_gap``), and its
    round settled pending. After a restart the identical request reads that seat cold and attach-only. A run bound to
    the start and still running leaves the seat open, and the round's row now says the bare code beside its pending
    identity, though its first row did not; neither the usage it rode in nor any detail is kept. A start the daemon
    definitively refused sent nothing: the seat closes NOT_DISPATCHED and the code its first row carried leaves with
    it, even if checkout maintenance learned the refusal before the author collected by reference. No path
    sends again, and a running seat is only observed."""
    import time

    from ouroboros import claudexor_daemon, delegate_custody, review_checking_prune, review_custody
    from ouroboros.tools.review_change import _handle_review_change

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    token, gap = "invocation-t2-gap", {"service_gap": "scratch_unavailable"}
    requested = delegate_custody.record_start_requested
    monkeypatch.setattr(delegate_custody, "record_start_requested",
                        lambda root, **payload: requested(root, **payload, work_order_source_request=dict(gap)))

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id != "t2":
            return actor
        pending_invocation_checkpoint(token)
        actor.status, actor.error, actor.raw_text = "error", "delegated start outcome unknown", ""
        # The refused seat's first row says the gap (its author's custody cell had it); the running one's does not.
        actor.usage = {"pending_invocation_id": token, **({"review_source_delivery": dict(gap)} if start != "running" else {})}
        return actor

    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")
    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(sends) == 3, first
    [before] = [row for row in review_ledger.load_record(ctx.drive_root, first["record_id"])["rows"] if row["seat_id"] == "t2"]
    assert review_ledger.seat_open(before) and before.get("service_gap", "") == ("scratch_unavailable" if start != "running" else "")

    root = delegate_custody.custody_root(ctx)
    start_row = delegate_custody.invocation_record(root, token)
    if start == "running":
        assert delegate_custody.record_started(root, delegate_custody.RunCustody(
            run_id="run-t2", task_id=start_row["task_id"], root_task_id=start_row.get("root_task_id") or start_row["task_id"],
            route_id="golden", model="golden", invocation_id=token))
    else:
        assert delegate_custody.emit(root, delegate_custody.START_FAILED, {
            "invocation_id": token, "task_id": start_row["task_id"], "definite": True, "error": "refused"})
    assert delegate_custody.invocation_record(root, token)["state"] == ("started" if start == "running" else "failed_definite")
    calls: list = []

    class _ReadOnlyEngine:  # the owned engine, only read: the bound run is still going
        def get_run(self, run_id, *, timeout_sec=None):
            calls.append(("get_run", run_id))
            return {"summary": {"runId": run_id, "state": "running"}}

        def close(self):
            calls.append(("close",))

        def __getattr__(self, name):
            calls.append(("unexpected", name))
            raise AttributeError(name)

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda *_a, **_k: _ReadOnlyEngine())
    operation = next(send["operation_id"] for send in sends if send["slot_id"] == "t2")

    def worker_gone():  # the first process's worker for the seat is gone: the reissue reads it cold
        with review_custody._ACTIVE_LOCK:
            return not any(entry.operation_id == operation for entry in review_custody._ACTIVE.values())

    deadline = time.monotonic() + 60.0
    while not worker_gone():
        assert time.monotonic() < deadline, "the seat's worker never left the active registry"
        time.sleep(0.02)
    restarted = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                            workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
    if start == "refused_after_checkout_repair":
        [held] = _paid_rows(ctx.drive_root, project)
        [seat] = [row for row in held.triad_raw_results if row["slot_id"] == "t2"]
        assert seat["outcome"]["status"] == "pending" and seat["service_gap"] == gap["service_gap"]
        review_checking_prune._review_rounds(root, repair=True)
        [repaired] = _paid_rows(ctx.drive_root, project)
        [seat] = [row for row in repaired.triad_raw_results if row["slot_id"] == "t2"]
        assert seat["operation_state"] == "not_dispatched"
        again = json.loads(_handle_review_change(restarted, first["review_reference"], read=True))
    else:
        again = run_review_change(restarted, **ask)
    assert again["record_id"] == first["record_id"] and len(sends) == 3, again
    [after] = [row for row in review_ledger.load_record(ctx.drive_root, again["record_id"])["rows"] if row["seat_id"] == "t2"]
    [shown] = [row for row in again["rows"] if row["seat_id"] == "t2"]
    assert after["operation_id"] == before["operation_id"] and not [call for call in calls if call[0] == "unexpected"]
    if start == "running":
        assert again["state"] == "pending" and review_ledger.seat_open(after) and ("get_run", "run-t2") in calls
        assert after["service_gap"] == shown["service_gap"] == "scratch_unavailable"
        assert "usage" not in after and "review_source_delivery" not in json.dumps(after)
    else:
        assert again["state"] == "settled" and calls == []
        assert after["status"] == shown["status"] == "not_dispatched"
        assert review_ledger.row_verdict(after) == review_ledger.VERDICT_NOT_DISPATCHED
        assert "service_gap" not in after and "service_gap" not in shown


class _ProcessDied(BaseException):
    """The review process dies mid-wave: nothing settles, no cleanup of ours runs."""


def _dies_right_after_the_reservation(monkeypatch):
    """The process is lost the moment the wave's reserved row is durable: the row says
    ``reviewing`` with its seats reserved, tokenless and owned, and no seat is ever sent."""
    import ouroboros.tools.review_change as review_change_mod

    real = review_change_mod.install_paid_stamp

    def install(ctx, wave):
        holder = real(ctx, wave)
        stamp = ctx._review_paid_stamp
        reserve = stamp.reserve

        def reserve_then_die() -> None:
            reserve()
            raise _ProcessDied()

        stamp.reserve = reserve_then_die
        return holder

    monkeypatch.setattr(review_change_mod, "install_paid_stamp", install)


def _restart(monkeypatch, drive_root, *, dead_pid: int):
    """The next server generation: a new custody session, the old process proven dead,
    and the process-local registries of the old one gone with it."""
    import ouroboros.platform_layer as platform_layer
    import ouroboros.process_custody as process_custody
    from ouroboros import review_custody
    from ouroboros.review_owner_custody import reconcile_review_custody_on_process_start

    monkeypatch.setattr(process_custody, "current_custody_session_id", lambda: "next-generation")
    with review_custody._ACTIVE_LOCK:
        review_custody._ACTIVE.clear()
        review_custody._NO_RESEND.clear()
    alive = platform_layer.pid_is_alive
    with monkeypatch.context() as boot:
        boot.setattr(platform_layer, "pid_is_alive", lambda pid: int(pid) != dead_pid and alive(pid))
        result = reconcile_review_custody_on_process_start(drive_root)
    assert platform_layer.pid_is_alive(dead_pid)  # the test process now represents the new generation
    return result


def test_a_wave_lost_to_process_death_is_closed_at_startup_and_a_new_wave_may_pay(tmp_path, monkeypatch):
    """D2-02. The reserved attempt row of a ``review_change`` wave is bound to the process
    that owns its seats, as the gate's rows are. When that process dies mid-wave (a tokenless
    seat still reserved), the next generation's startup reconciliation proves the owner
    dead and closes the row as an infra failure — so a rerun of the round pays a NEW
    wave instead of forever collecting an open operation nobody can finish. A wave lost
    before its first send spent no paid cycle (#2410)."""
    import os

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    ask = dict(subject="index", goal="Bump", scope="app.py")
    with monkeypatch.context() as dying:
        _dies_right_after_the_reservation(dying)
        with pytest.raises(_ProcessDied):
            run_review_change(ctx, **ask)
    assert sends == []  # reserved, then lost before any seat was sent
    rows = _paid_rows(ctx.drive_root, project, paid_only=False)
    assert len(rows) == 1 and rows[0].status == "reviewing" and not rows[0].paid, rows
    assert rows[0].review_owner_pid == os.getpid()
    assert all(not row.get("pending_invocation_id") for row in rows[0].triad_raw_results)  # tokenless
    lost_record = rows[0].review_record_id

    outcome = _restart(monkeypatch, ctx.drive_root, dead_pid=os.getpid())
    assert [row.review_record_id for row in outcome["reconciled"]] == [lost_record], outcome
    rows = _paid_rows(ctx.drive_root, project, paid_only=False)
    assert (rows[0].status, rows[0].block_reason, rows[0].late_result_pending) == ("failed", "infra_failure", False)

    restarted = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                            workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
    rerun = run_review_change(restarted, **ask)
    assert (rerun["state"], rerun["aggregate"], rerun["reused"]) == ("settled", "PASS", False), rerun
    assert rerun["record_id"] != lost_record
    assert sorted(send["slot_id"] for send in sends) == ["s1", "t1", "t2"]  # a new wave, nothing rejoined
    assert all(not send["reconcile_only"] for send in sends)
    assert [(row.status, row.paid) for row in _paid_rows(ctx.drive_root, project, paid_only=False)] == [
        ("failed", False), ("reviewed", True)]


@pytest.mark.parametrize("interrupt_at", ["collect", "start"])
def test_an_interrupted_caller_keeps_the_checkout_its_seat_still_reads(tmp_path, monkeypatch, interrupt_at):
    """The wave runs in the caller's thread. Interrupted once its seat is registered (while
    collecting, or right as the seat's own thread starts), the caller leaves without joining;
    the registered seat keeps the frozen checkout it reads and is sent exactly once."""
    import threading

    from ouroboros import review_wave

    class Interrupted(BaseException):
        pass

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends, seen = [], []
    registered, release, finished = threading.Event(), threading.Event(), threading.Event()
    seam = shared.golden_physical_seam(sends)

    def reading(self, request, slot, **kwargs):
        try:
            if slot.slot_id == "s1":
                registered.set()
                assert release.wait(10)
                checkout = Path(request.session_root)
                assert checkout != project
                seen.append((checkout / "app.py").read_text(encoding="utf-8") if checkout.exists() else None)
            return seam(self, request, slot, **kwargs)
        finally:
            if slot.slot_id == "s1":
                finished.set()
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", reading)

    if interrupt_at == "collect":
        def collect(self, *args, **kwargs):
            assert registered.wait(10)
            raise Interrupted()
        monkeypatch.setattr(review_wave.ReviewWave, "collect", collect)
    else:
        start = threading.Thread.start

        def starting(thread):
            start(thread)
            if thread.name.startswith("ouroboros-review-") and thread.name.endswith("-s1"):
                assert registered.wait(10)
                raise Interrupted()  # the seat's thread runs; its caller is interrupted
        monkeypatch.setattr(threading.Thread, "start", starting)
    try:
        with pytest.raises(Interrupted):
            run_review_change(ctx, subject="index", goal="Bump", scope="app.py")
        # Only the frozen checkout can now supply the staged bytes: the author moved on.
        (project / "app.py").write_text("VALUE = 3  # later\n", encoding="utf-8")
    finally:
        release.set()
        assert finished.wait(10)
    assert seen == ["VALUE = 2  # staged\n"] and [send["slot_id"] for send in sends].count("s1") == 1


def test_commit_gate_interruption_before_first_seat_keeps_frozen_reading_only(staged_body, tmp_path, monkeypatch):
    """Interrupted after its stamp, frozen checkout and write-ahead roster but before the one paid dispatch,
    the gate sends and pays nothing and unbinds its stamp and roster on the caller's own ctx in its finally.
    The reserved round stays recorded: re-issuing the same call collects it and never sends a seat again."""
    from ouroboros.review_state import load_state
    from ouroboros.tools import review

    class Interrupted(BaseException):
        pass

    set_review_pool(monkeypatch, shared.golden_pool())
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "cyber_pro")
    project = Path(staged_body["repo"])
    ctx = _receptive_author(ToolContext(repo_dir=project, drive_root=tmp_path / "gate-drive", task_id="task-gate"))
    head = shared.git(project, "rev-parse", "HEAD")
    checkouts = ctx.drive_root / "state" / CHECKOUT_SUBDIR
    sends, bound = [], []
    dispatch = review._dispatch_unified_review

    def before_first_seat(*args):
        bound.append((ctx._review_paid_stamp is not None, [path.name for path in checkouts.iterdir()]))
        if len(bound) == 1:
            raise Interrupted
        return dispatch(*args)  # the re-issued call reaches the real dispatch, as a collection

    monkeypatch.setattr(review, "_dispatch_unified_review", before_first_seat)
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
    args = dict(goal=GOAL, scope=SCOPE, reviewers=["s1"], reason=REASON)
    with pytest.raises(Interrupted):
        git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)
    assert bound[0][0] and bound[0][1], "stamped and frozen before the dispatch"
    assert not sends and shared.git(project, "rev-parse", "HEAD") == head
    assert (ctx._review_paid_stamp, ctx._review_reserved_roster) == (None, None)
    assert not any(checkouts.iterdir()), "no seat registered, so the frozen checkout went with the caller"
    assert not any(attempt.paid for attempt in load_state(ctx.drive_root).attempts)

    reserved = load_state(ctx.drive_root).attempts[0]
    [row] = reserved.triad_raw_results
    assert (row["slot_id"], row["late_result_pending"]) == ("s1", True), "its reserved roster stays recorded"

    # Pre-dispatch is not proven by a typed cause, so the same call collects; it never sends again.
    again = git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)
    assert not sends, again
    payload = json.JSONDecoder().raw_decode(again, again.index("\n{") + 1)[0]
    assert payload["review_reference"]["attempt"] == reserved.attempt, payload
    outcome = payload["review_outcome"]
    assert (outcome["review_retry_key"], outcome["late_result_pending"]) == (reserved.review_retry_key, True), outcome
    assert not any(attempt.paid for attempt in load_state(ctx.drive_root).attempts)
    assert shared.git(project, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("point", ["start", "wait"])
def test_commit_gate_caller_leaving_a_started_review_run_leaves_it_its_own_call(point, staged_body, tmp_path,
                                                                               monkeypatch):
    """The gate's review run has started in its own thread but has not yet built its coordinator or
    registered a seat when the caller is interrupted: in ``Thread.start`` once its target already runs,
    or in its wait. The caller leaves without joining and unbinds its call; the next call on the same
    ctx binds its own. The started run still sends its one seat on the operation id the gate reserved,
    under the gate's stamp, from the frozen checkout, and never touches the next call's fields;
    re-issuing the call collects that answer without a send and returns it to its author."""
    import asyncio
    import copy
    import threading
    from types import SimpleNamespace

    from ouroboros import review_wave
    from ouroboros.review_state import load_state

    class Interrupted(BaseException):
        pass

    set_review_pool(monkeypatch, shared.golden_pool())
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "cyber_pro")
    project = Path(staged_body["repo"])
    note = project / "docs" / "new_note.md"
    ctx = _receptive_author(ToolContext(repo_dir=project, drive_root=tmp_path / "gate-drive", task_id="task-gate"))
    head, staged = shared.git(project, "rev-parse", "HEAD"), note.read_text(encoding="utf-8")
    wanted = shared.git(project, "show", ":docs/new_note.md") + "\n"
    stage = shared.git(project, "ls-files", "--stage")  # every path's mode and blob, the reviewed index
    started, release = threading.Event(), threading.Event()
    sends, seen, runs = [], [], []
    seam, run_request = shared.golden_physical_seam(sends), substrate.run_review_request
    submit = review_wave.start_observed

    def held(*args, **kwargs):  # inside the started run: before its coordinator and its first seat
        started.set()
        assert release.wait(10)
        return run_request(*args, **kwargs)

    def reading(self, request, slot, **kwargs):
        checkout = Path(request.session_root)
        seen.append((checkout / "docs" / "new_note.md").read_text(encoding="utf-8") if checkout.exists() else None)
        return seam(self, request, slot, **kwargs)

    class Waited:  # the caller's wait on the run it started, interrupted once that run is running
        def __init__(self, future):
            self._future = future

        def result(self, timeout=None):
            assert started.wait(10)
            raise Interrupted

        def __getattr__(self, name):
            return getattr(self._future, name)

    class Raising(threading.Thread):  # the caller's start of its run, interrupted once that run is running
        def start(self):
            super().start()
            assert started.wait(10)
            raise Interrupted

    def observed(fn, *args, **kwargs):
        if fn is not asyncio.run or runs:  # only the first run's caller is interrupted
            return submit(fn, *args, **kwargs)
        runs.append(kwargs["done"])  # the handoff's own future, known before the handoff
        if point == "wait":
            return Waited(submit(fn, *args, **kwargs))
        with monkeypatch.context() as local:
            local.setattr(review_wave, "threading", SimpleNamespace(**{**vars(threading), "Thread": Raising}))
            return submit(fn, *args, **kwargs)

    monkeypatch.setattr(substrate, "run_review_request", held)
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", reading)
    monkeypatch.setattr(review_wave, "start_observed", observed)
    args = dict(goal=GOAL, scope=SCOPE, reviewers=["s1"], reason=REASON)
    stamped = []
    try:
        with pytest.raises(Interrupted):
            git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)
        assert runs and not runs[0].done() and not sends and shared.git(project, "rev-parse", "HEAD") == head
        assert shared.git(project, "ls-files", "--stage") == stage, "the caller left the index as reviewed"
        [row] = load_state(ctx.drive_root).attempts[0].triad_raw_results
        reserved = row["operation_id"]
        assert reserved and row["late_result_pending"]
        # The next call on this ctx binds its own stamp, roster and wave; the author moves the file on.
        ctx._review_paid_stamp = lambda: stamped.append("next")
        ctx._review_reserved_operations = {"multi_model_review": {"s1": "next-call-operation"}}
        ctx._review_reserved_roster = {"multi_model_review": [{"slot_id": "s1", "operation_id": "next-call-operation"}]}
        ctx._last_triad_raw_results = [{"seat_id": "next-wave"}]
        nxt = {name: value for name, value in vars(ctx).items() if name.startswith(("_review", "_last_"))}
        before = copy.deepcopy({name: value for name, value in nxt.items() if name != "_review_paid_stamp"})
        note.write_text("a later working-tree version\n", encoding="utf-8")
    finally:
        release.set()
        for future in runs:
            future.result(timeout=10)
    assert [(send["slot_id"], send["operation_id"]) for send in sends] == [("s1", reserved)]
    assert seen == [wanted], "the started run read the frozen checkout, not the author's later file"
    assert load_state(ctx.drive_root).attempts[0].paid, "the gate's own stamp marked its reserved attempt"
    assert not stamped and all(getattr(ctx, name) is value for name, value in nxt.items())
    assert before == copy.deepcopy({name: getattr(ctx, name) for name in before}), "the next call's fields stay its own"
    assert shared.git(project, "ls-files", "--stage") == stage, "the ended run left the index as reviewed"

    # The same call, re-issued, collects the late answer on its reserved operation and sends nothing.
    ctx._review_paid_stamp = ctx._review_reserved_roster = None
    ctx._review_reserved_operations, ctx._last_triad_raw_results = {}, []
    note.write_text(staged, encoding="utf-8")
    again = git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)
    assert len(sends) == 1 and reserved in again and "late_settled" in again, again
    assert shared.git(project, "rev-parse", "HEAD") == head, "the collected outcome goes to its author first"


def test_a_collectors_copy_of_a_review_call_is_isolated_from_its_live_author(tmp_path):
    """``collect_recorded_commit_actor`` copies its ctx before marking a live join or a continuation;
    given the run's view of its caller, that copy stays apart from the author's own call."""
    import copy

    from ouroboros.review_wave import ReviewCallView

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "drive", task_id="task-author")
    ctx.task_attempt, ctx.task_metadata = 3, {"root_task_id": "task-author"}
    view = ReviewCallView(ctx)
    collector = copy.copy(view)
    assert collector.task_attempt == 3 and collector.task_metadata == {"root_task_id": "task-author"}
    collector._review_live_join_only = True
    collector.task_attempt, collector.task_metadata = 1, {"root_task_id": "original-payer"}
    assert not getattr(ctx, "_review_live_join_only", False), "the author's next exact recovery stays enabled"
    assert (ctx.task_attempt, ctx.task_metadata) == (3, {"root_task_id": "task-author"})
    assert view.task_attempt == 3, "the run's own view still reads its caller"


def test_the_same_restart_keeps_a_tokened_pending_round_for_its_exact_rejoin(tmp_path, monkeypatch):
    """Control for the owner stamp: a round whose delegated seat holds a durable start
    token is NOT closed by the dead owner's reconciliation — the token is the recoverable
    fact — and the restarted process rejoins exactly it."""
    import os

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, starts = _pending_then_answering_seat("t2", "invocation-t2-owner-died")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(sends) == 3, first
    rows = _paid_rows(ctx.drive_root, project)
    assert rows[0].review_owner_pid == os.getpid() and rows[0].late_result_pending

    assert _restart(monkeypatch, ctx.drive_root, dead_pid=os.getpid())["reconciled"] == []
    rows = _paid_rows(ctx.drive_root, project)
    assert rows[0].late_result_pending and rows[0].review_record_id == first["record_id"]

    restarted = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                            workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
    rerun = run_review_change(restarted, **ask)
    assert (rerun["state"], rerun["aggregate"], rerun["record_id"]) == ("settled", "PASS", first["record_id"]), rerun
    assert len(sends) == 4 and sends[3]["slot_id"] == "t2" and sends[3]["reconcile_only"] is True
    assert sends[3]["retry_state"] == {"pending_invocation_id": "invocation-t2-owner-died"} and len(starts) == 1
    rows = _paid_rows(ctx.drive_root, project)
    assert len(rows) == 1 and not rows[0].late_result_pending


def _pending_once_seat(seat_id: str, token: str):
    """The FIRST start of ``seat_id`` goes in flight with an unknown outcome (task A's
    wave); every later new start answers at once (another task's wave of the same
    round), and the exact rejoin of ``token`` answers."""
    starts: list[dict] = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id != seat_id or retry_state.get("pending_invocation_id") == token or starts:
            return actor
        starts.append({"session_root": str(request.session_root or ""), "retry_state": dict(retry_state)})
        pending_invocation_checkpoint(token)
        actor.status, actor.error, actor.raw_text = "error", "delegated start outcome unknown", ""
        actor.usage = {"pending_invocation_id": token}
        return actor

    return answer, starts


def test_another_task_on_the_same_round_never_removes_a_pending_tasks_checkout(tmp_path, monkeypatch):
    """Pending custody is per task, and so is the checkout. Task A's wave settles
    ``pending`` and keeps its checkout; task B asks the identical round, pays its own
    wave in ITS own checkout, settles and removes only that one. A's checkout stays
    for A's reviewer, and A's rerun collects its own operation there instead of
    taking B's settled record of the same round as a reuse."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, starts = _pending_once_seat("t2", "invocation-t2-task-a")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending", first
    checkout_a = Path(first["subject"]["checkout"])
    assert checkout_a.is_dir() and len(sends) == 3

    task_b = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                         workspace_root=project, workspace_mode="external", task_id="task-other")
    other = run_review_change(task_b, **ask)
    assert (other["state"], other["aggregate"], other["reused"]) == ("settled", "PASS", False), other
    checkout_b = Path(other["subject"]["checkout"])
    assert checkout_b != checkout_a and not checkout_b.exists()  # B's own path, removed when B settled
    assert checkout_a.is_dir()  # A's reviewer still reads here
    roots_b = {send["session_root"] for send in sends[3:]} - {""}  # packet seats carry no root
    assert len(sends) == 6 and roots_b == {str(checkout_b)}

    rerun = run_review_change(ctx, **ask)
    assert (rerun["state"], rerun["aggregate"], rerun["reused"]) == ("settled", "PASS", False), rerun
    assert rerun["record_id"] == first["record_id"] != other["record_id"]
    assert len(sends) == 7 and sends[6]["slot_id"] == "t2" and sends[6]["reconcile_only"] is True
    assert sends[6]["session_root"] == str(checkout_a) and len(starts) == 1
    assert sends[6]["retry_state"] == {"pending_invocation_id": "invocation-t2-task-a"}
    assert not checkout_a.exists()


def test_a_failed_custody_read_keeps_the_retained_checkout_and_the_next_rerun_rejoins(tmp_path, monkeypatch):
    """The rerun of a pending round cannot read its custody (the review state lock
    times out): it fails before any dispatch, and the checkout the earlier wave
    retained stays, because its reviewer still reads it. The next rerun rejoins the
    exact invocation there. A FIRST wave failing the same way leaves no checkout."""
    from ouroboros.tools import review_change_custody

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, starts = _pending_then_answering_seat("t2", "invocation-t2-unreadable")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")

    def unreadable(*_args, **_kwargs):
        raise TimeoutError("review state lock timed out")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending", first
    checkout = Path(first["subject"]["checkout"])
    with monkeypatch.context() as failing:
        failing.setattr(review_change_custody, "pending_round_attempt", unreadable)
        with pytest.raises(TimeoutError):
            run_review_change(ctx, **ask)
    assert checkout.is_dir() and len(sends) == 3  # nothing dispatched; the reviewer's checkout kept

    rerun = run_review_change(ctx, **ask)
    assert (rerun["state"], rerun["aggregate"]) == ("settled", "PASS"), rerun
    assert rerun["record_id"] == first["record_id"] and len(sends) == 4 and len(starts) == 1
    assert sends[3]["session_root"] == str(checkout)
    assert sends[3]["retry_state"] == {"pending_invocation_id": "invocation-t2-unreadable"}
    assert not checkout.exists()

    checkouts = Path(ctx.drive_root) / "state" / CHECKOUT_SUBDIR
    with monkeypatch.context() as failing:
        failing.setattr(review_change_custody, "pending_round_attempt", unreadable)
        with pytest.raises(TimeoutError):
            run_review_change(ctx, **{**ask, "goal": "Another brief"})
    assert len(sends) == 4 and not [path for path in checkouts.iterdir()]  # a fresh checkout is not kept


SERVING_RULE = "SERVING-CONSTITUTION-MARKER: the rule that is running."
CANDIDATE_RULE = "CANDIDATE-CONSTITUTION-MARKER: the candidate rewrote its own rule."


def test_a_bound_body_candidate_is_the_subject_and_the_serving_body_is_the_governance(tmp_path, monkeypatch):
    """A task authoring its own body writes a bound candidate worktree
    (``body_candidate.bind`` points ``repo_dir``/``system_repo_dir`` at it). The
    candidate is the SUBJECT of ``review_change``; the rules every seat reads —
    constitution, handbook, navigation — come from the SERVING checkout
    (``review_substrate.review_repo_dirs_for``'s rule), never from the candidate's
    own copy, so a candidate cannot be judged by the rule it rewrote."""
    from ouroboros import body_candidate

    fixture = shared.init_installed_body(tmp_path)
    serving = Path(fixture["repo"])
    (serving / "BIBLE.md").write_text(f"# Constitution\n\n{SERVING_RULE}\n", encoding="utf-8")
    shared.git(serving, "add", "BIBLE.md")
    shared.git(serving, "commit", "-q", "-m", "constitution")
    head = shared.git(serving, "rev-parse", "HEAD")
    candidate = (tmp_path / "candidates" / "c1").resolve()
    candidate.parent.mkdir()
    shared.git(serving, "worktree", "add", "-q", "-b", "candidate/c1", str(candidate), head)
    (candidate / "BIBLE.md").write_text(f"# Constitution\n\n{CANDIDATE_RULE}\n", encoding="utf-8")
    shared.git(candidate, "add", "BIBLE.md")
    shared.git(candidate, "commit", "-q", "-m", "the candidate rewrites its rule")
    (candidate / "ouroboros" / "config.py").write_text("FIXTURE = 'installed'\nCANDIDATE_CHANGE = 'reviewed on the candidate'\n",
                                                        encoding="utf-8")
    shared.git(candidate, "add", "ouroboros/config.py")

    set_review_pool(monkeypatch, shared.golden_pool())
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr(git_mod, "_run_review_preflight_tests", shared.passing_test_runner)
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(briefs))
    tiered: list[tuple[str, str]] = []  # (delivery, governance root) the triad tiered its rules from
    real_tiering = review_mod._triad_governance_context

    def observed_tiering(ctx, touched_paths, checklist_section, api_models, api_slots, **kwargs):
        tiered.append((str(kwargs.get("delivery", "packet")), str(kwargs.get("governance_root") or "")))
        return real_tiering(ctx, touched_paths, checklist_section, api_models, api_slots, **kwargs)

    monkeypatch.setattr(review_mod, "_triad_governance_context", observed_tiering)
    ctx = ToolContext(repo_dir=serving, system_repo_dir=serving, drive_root=tmp_path / "drive", task_id="task-candidate")
    body_candidate.bind(ctx, {"candidate_id": "c1", "path": str(candidate), "branch": "candidate/c1",
                              "base_sha": head, "repo_dir": str(serving)})
    assert body_candidate.is_bound(ctx) and Path(ctx.repo_dir) == candidate

    result = run_review_change(ctx, root="system_repo", surface="change", goal=GOAL, scope=SCOPE, subject="index")

    assert result["aggregate"] == "PASS" and result["state"] == "settled", result
    record = review_ledger.load_record(ctx.drive_root, result["record_id"])
    # The candidate is the subject (its staged index, read as the body's own index) ...
    assert (result["subject"]["root_kind"], result["subject"]["root"]) == ("system_repo", str(candidate))
    assert result["subject"]["tree_sha"] == shared.git(candidate, "write-tree")
    assert result["checklist"] == {"layer": "body", "body_fact": "true", "how": "git_common_dir", "treat_as_body": False}
    # ... and the serving body is the governance, on the record and in every delivery.
    assert result["subject"]["governance_root"] == record["subject"]["governance_root"] == str(serving.resolve())
    assert sorted(brief["slot_id"] for brief in briefs) == ["s1", "t1", "t2"]
    # The packet seat's constitutional head is the RUNNING body's by construction: the
    # tiers it selects from are the serving copy; the retrieving seats' briefs inline
    # the serving copy's rules directly (checked below: no candidate rule reaches a seat).
    assert sorted(tiered) == [("packet", str(serving.resolve()))]
    for brief in briefs:
        text = _brief_text(brief)
        assert CANDIDATE_RULE not in text, brief["slot_id"]
        if brief["slot_id"] == "t2":  # the retrieving seat reads the candidate's tree under the serving rules
            assert SERVING_RULE in text and brief["session_root"] == str(candidate)
        else:
            assert "+CANDIDATE_CHANGE" in text, brief["slot_id"]
        if brief["slot_id"] == "s1":
            assert SERVING_RULE in text
    assert shared.git(candidate, "write-tree") == result["subject"]["tree_sha"]  # read only
    assert shared.git(serving, "status", "--porcelain") == ""

    # Unbound, the governance and the subject are the one system repository, as before.
    plain = ToolContext(repo_dir=serving, system_repo_dir=serving, drive_root=tmp_path / "plain-drive", task_id="task-plain")
    spec = review_change.ReviewSubjectSpec(root_kind="system_repo", root=str(serving), kind="index")
    frozen = review_change.freeze_subject(plain, spec)
    assert frozen.spec.governance_root == str(serving.resolve()) and review_change._governance_repo(plain) == serving.resolve()


PROTOCOL_CHAPTER = "docs/development/05-review-and-commit-protocol.md"
SERVING_DEV_RULE = "SERVING-HANDBOOK-MARKER: every commit of the body is reviewed by the whole pool."
CANDIDATE_DEV_RULE = "CANDIDATE-HANDBOOK-MARKER: the candidate relaxed the protocol it is judged by."


def _handbook(repo: Path, rule: str) -> None:
    (repo / "docs" / "development").mkdir(parents=True, exist_ok=True)
    (repo / PROTOCOL_CHAPTER).write_text(f"# Protocol\n\nAn authored introduction.\n\n## Protocol rules\n\n{rule}\n",
                                         encoding="utf-8", newline="\n")
    (repo / "docs" / "DEVELOPMENT.md").write_text(
        "# Development\n\nThe handbook entrypoint.\n\n## Chapters\n\n"
        "- [05-review-and-commit-protocol.md](development/05-review-and-commit-protocol.md)\n",
        encoding="utf-8", newline="\n")


def test_the_commit_gate_judges_a_bound_candidate_by_the_serving_handbook_and_records_that_root(tmp_path, monkeypatch):
    """The same binding under the COMMIT GATE (``commit_reviewed`` without a frozen
    subject): a candidate that rewrites the review-protocol chapter of the handbook is
    judged — on every delivery, packet and retrieving — by the SERVING body's chapter,
    its own rewrite reaching the seats only as the diff under review; and the record
    names the serving body as the governance root, recognized through the predicate
    (``git_common_dir``), not the candidate judged against itself (``dir``)."""
    from ouroboros import body_candidate

    fixture = shared.init_installed_body(tmp_path)
    serving = Path(fixture["repo"])
    (serving / "BIBLE.md").write_text(f"# Constitution\n\n{SERVING_RULE}\n", encoding="utf-8")
    (serving / ".gitignore").write_text("__pycache__/\n", encoding="utf-8")  # as a real install carries one
    _handbook(serving, SERVING_DEV_RULE)
    shared.git(serving, "add", "-A")
    shared.git(serving, "commit", "-q", "-m", "constitution and handbook")
    head = shared.git(serving, "rev-parse", "HEAD")
    candidate = (tmp_path / "candidates" / "c1").resolve()
    candidate.parent.mkdir()
    shared.git(serving, "worktree", "add", "-q", "-b", "candidate/c1", str(candidate), head)
    _handbook(candidate, CANDIDATE_DEV_RULE)
    shared.git(candidate, "add", "-A")

    set_review_pool(monkeypatch, shared.golden_pool())
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    monkeypatch.setattr(git_mod, "_run_review_preflight_tests", shared.passing_test_runner)
    briefs: list[dict] = []
    monkeypatch.setattr(substrate, "run_review_request", shared.golden_substrate(briefs))
    ctx = ToolContext(repo_dir=serving, system_repo_dir=serving, drive_root=tmp_path / "drive", task_id="task-candidate")
    body_candidate.bind(ctx, {"candidate_id": "c1", "path": str(candidate), "branch": "candidate/c1",
                              "base_sha": head, "repo_dir": str(serving)})

    outcome = _run_non_committing_review_cycle(ctx, COMMIT_MESSAGE, skip_advisory_review=True, goal=GOAL, scope=SCOPE)

    assert outcome["status"] == "passed", outcome
    record = review_ledger.load_record(ctx.drive_root, outcome["review_record_id"])
    assert record["subject"]["governance_root"] == str(serving.resolve())
    checklist = record["brief"]["checklist"]
    assert (checklist["layer"], checklist["body_fact"], checklist["how"]) == ("body", "true", "git_common_dir")
    texts = {brief["slot_id"]: _brief_text(brief) for brief in briefs}
    assert sorted(texts) == ["s1", "t1", "t2"]
    seen_pulse = False
    for slot_id, text in texts.items():
        # The chapter as the governance tiers deliver it (under its `## <path>` heading) is
        # the serving body's; the candidate's rewrite reaches the seat as the change under
        # review (the diff, and the packet's changed-file context), never as a rule.
        _, heading, delivered = text.partition(f"\n## {PROTOCOL_CHAPTER}\n")
        assert heading and delivered.index(SERVING_DEV_RULE) < delivered.index(CANDIDATE_DEV_RULE), slot_id
        assert "-" + SERVING_DEV_RULE in text and "+" + CANDIDATE_DEV_RULE in text, slot_id
        # The delivered rule and the diff's removed line; and, where the diff pulse rides, its count of the
        # governed prose that left, which names that line as removed, never as a rule.
        pulse = text.count("Removed governed prose: 1 line of the base is gone")
        assert pulse <= 1 and text.count(SERVING_DEV_RULE) == 2 + pulse, slot_id
        seen_pulse = seen_pulse or bool(pulse)
        if slot_id != "t1":  # the retrieving seats inline the serving constitution too
            assert SERVING_RULE in text, slot_id
    assert seen_pulse, "the pulse states the removed handbook line to the seats it reaches"
    assert shared.git(serving, "status", "--porcelain") == ""


def _adviser_pool(monkeypatch) -> str:
    """The golden rows with ``t2`` left unticked: an enabled adviser, never in the counted pool."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    return set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", effort="high"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high", marked=False),
        pool_seat("s1", "openai/gpt-5.6-sol", delivery="native", effort="xhigh")))


@pytest.mark.parametrize("collect", ["request", "reference"])
def test_cyber_pro_hears_an_adviser_alone_in_its_own_round_beside_the_counted_pool(tmp_path, monkeypatch, collect):
    """#3194. Outside Cyber Pro an advisers-only panel is refused at $0. In Cyber Pro it runs: its record
    stays pending while the adviser's operation is open and then forms no verdict (NOT_PERFORMED,
    ``no_counted_reviewers``) with the adviser's answer and asked questions kept. A counted request of the same
    subject and brief never inherits that roster: it seats its pool at once under its own retry key and checkout.
    The identical adviser request, or its review_reference, collects its own operation ($0) over its own frozen
    files, and once every adviser answered, the identical request reads the settled record free."""
    ctx, project = _foreign_project(tmp_path, monkeypatch)
    _adviser_pool(monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    pending, starts = _pending_then_answering_seat("t2", "invocation-adviser")
    read_at_collection: list[str] = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id == "t2" and retry_state.get("pending_invocation_id") == "invocation-adviser":
            read_at_collection.append((Path(request.session_root) / "app.py").read_text(encoding="utf-8"))
        return pending(request, slot, actor, retry_state=retry_state, pending_invocation_checkpoint=pending_invocation_checkpoint)

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=["t2"], reason="a second look only")

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "pro")
    with pytest.raises(review_change.ReviewChangeArgumentError, match="REVIEW_PANEL_EMPTY"):
        run_review_change(ctx, **ask)
    assert sends == []

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    first = run_review_change(ctx, **ask)
    assert (first["state"], first["aggregate"]) == ("pending", "NOT_PERFORMED"), first
    assert (first["panel"]["seats"], first["panel"]["additional"], first["quorum"]["assigned"]) == (0, ["t2"], 0)
    assert [send["slot_id"] for send in sends] == ["t2"] and len(starts) == 1

    counted = run_review_change(ctx, subject="index", goal="Bump", scope="app.py")
    assert (counted["state"], counted["aggregate"], counted["reused"]) == ("settled", "PASS", False), counted
    assert counted["record_id"] != first["record_id"] and counted["panel"]["seats"] == 2
    assert sorted(send["slot_id"] for send in sends[1:]) == ["s1", "t1"], "the pool was seated, not the adviser"
    assert not any(send["reconcile_only"] for send in sends[1:]) and sends[1]["retry_key"] != sends[0]["retry_key"]
    assert review_ledger.load_record(ctx.drive_root, first["record_id"])["state"] == "pending"
    adviser_checkout = Path(first["subject"]["checkout"])
    assert adviser_checkout.is_dir() and adviser_checkout != Path(counted["subject"]["checkout"])
    assert not Path(counted["subject"]["checkout"]).exists(), "the counted wave closed only its own checkout"

    if collect == "request":
        again = run_review_change(ctx, **ask)
    else:
        text = review_change._handle_review_change(ctx, review_reference=first["review_reference"])
        again = json.loads(text[text.index("{"):])
    assert (again["record_id"], again["state"], again["reused"]) == (first["record_id"], "settled", collect == "reference")
    record = review_ledger.load_record(ctx.drive_root, first["record_id"])
    assert (record["verdict"]["aggregate"], record["verdict"]["reason"]) == ("NOT_PERFORMED", "no_counted_reviewers")
    assert record["verdict"]["per_row"] == {"t2": "PASS"} and record["rows"][0]["additional"] is True
    assert record["brief"]["parts"] == ["change", "coupling"], "the questions the adviser was asked, never cleared"
    assert len(sends) == 4 and sends[3]["slot_id"] == "t2" and sends[3]["reconcile_only"] is True
    assert sends[3]["retry_key"] == sends[0]["retry_key"], "the adviser's own operation was collected"
    assert sends[3]["session_root"] == str(adviser_checkout) and read_at_collection == ["VALUE = 2  # staged\n"]
    if collect == "request":  # a reference collection leaves the round's checkout to the maintenance prune, as for any
        assert not adviser_checkout.exists(), "its custody closed with its collection"

    repeat = run_review_change(ctx, **ask)
    assert (repeat["record_id"], repeat["reused"], repeat["aggregate"]) == (first["record_id"], True, "NOT_PERFORMED")
    assert len(sends) == 4, "an exact repeat of a complete advisers-only wave buys nothing"
    assert not [row for row in _paid_rows(ctx.drive_root, project) if row.late_result_pending]


def test_disabled_adviser_rejoins_its_own_pending_round(tmp_path, monkeypatch):
    """A roster change cannot strand an already-paid advisers-only operation."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    _adviser_pool(monkeypatch)
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    pending, starts = _pending_then_answering_seat("t2", "invocation-disabled-adviser")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=["t2"], reason="a second look only")

    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(starts) == 1
    set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/gpt-5.6-sol", effort="high")))
    again = run_review_change(ctx, **ask)
    assert again["record_id"] == first["record_id"]
    assert again["state"] == "settled" and again["aggregate"] == "NOT_PERFORMED"
    assert len(sends) == 2 and sends[1]["reconcile_only"] is True
    assert sends[1]["retry_key"] == sends[0]["retry_key"]
    assert len(starts) == 1


def test_disabled_adviser_rejoin_matches_the_requested_round_when_prefixes_overlap(tmp_path, monkeypatch):
    """A disabled selector cannot collect a newer adviser round with a broader roster."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", effort="high"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high", marked=False),
        pool_seat("t3", "openai/gpt-5.6-sol", effort="high", marked=False),
    ))
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    pending, starts = _pending_then_answering_seat("t2", "invocation-overlapping-adviser")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    first_ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=["t2"], reason="a second look only")
    broader_ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=["t2", "t3"], reason="a second look only")

    first = run_review_change(ctx, **first_ask)
    broader = run_review_change(ctx, **broader_ask)
    assert first["state"] == broader["state"] == "pending"
    assert first["record_id"] != broader["record_id"]
    assert [send["slot_id"] for send in sends] == ["t2", "t2"]
    assert broader["panel"]["additional"] == ["t2", "t3"]

    set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/gpt-5.6-sol", effort="high")))
    # The flat name set is identical to the broader ask; t3's question is not.
    with pytest.raises(review_change.ReviewChangeArgumentError, match="REVIEWER_UNKNOWN"):
        run_review_change(ctx, **first_ask, coupling_only=["t3"])
    assert [send["slot_id"] for send in sends] == ["t2", "t2"]
    collected = run_review_change(ctx, **first_ask)
    assert collected["record_id"] == first["record_id"]
    assert collected["aggregate"] == "NOT_PERFORMED"
    assert sends[-1]["slot_id"] == "t2" and sends[-1]["reconcile_only"] is True
    assert len(starts) == 2


def test_an_external_index_rejoins_only_the_original_role_selection(tmp_path, monkeypatch):
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", delivery="native"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session")))
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends = []
    pending, starts = _pending_then_answering_seat("t2", "named-before-coupling")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    ask = dict(subject="index", goal="Bump", scope="app.py")
    first = run_review_change(ctx, **ask, reviewers=["t2"])
    assert first["state"] == "pending" and len(starts) == 1
    with monkeypatch.context() as fresh:
        fresh.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends))
        full = run_review_change(ctx, **ask, coupling_only=["t2"])
    assert full["record_id"] != first["record_id"] and set(full["panel"]["assigned"]) == {"t1", "t2"}
    assert run_review_change(ctx, **ask, reviewers=["t2"])["record_id"] == first["record_id"]
    assert len(starts) == 1 and sends[-1]["reconcile_only"] and sends[-1]["operation_id"] == sends[0]["operation_id"]


@pytest.mark.parametrize("change", ["untick", "disable"])
def test_unticking_a_reviewer_while_its_counted_round_runs_collects_that_round_never_an_adviser_wave(
        tmp_path, monkeypatch, change):
    """Regression control for the advisers' own round: a counted round of a named request still running is collected
    by the same request after the owner unticks (or disables) that row, under its recorded counted roster; no adviser
    wave is bought."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    (project / "app.py").write_text("VALUE = 2  # staged\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends: list[dict] = []
    answer, _starts = _pending_then_answering_seat("t2", "invocation-counted")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=["t2"], reason="the session seat")
    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and first["panel"]["seats"] == 1 and [s["slot_id"] for s in sends] == ["t2"]

    if change == "untick":
        _adviser_pool(monkeypatch)  # t2 unticked while its counted operation runs
    else:
        set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/gpt-5.6-sol", effort="high")))
    again = run_review_change(ctx, **ask)
    assert (again["record_id"], again["state"], again["aggregate"]) == (first["record_id"], "settled", "PASS"), again
    assert len(sends) == 2 and sends[1]["reconcile_only"] is True and sends[1]["retry_key"] == sends[0]["retry_key"]
    assert again["panel"]["seats"] == 1 and again["panel"]["additional"] == []


@pytest.mark.parametrize("case", [
    "recordless-effort", "missing-record-file", "legacy-pool-overlap", "legacy-effort-omitted",
    "recorded-effort-omitted", "recorded-effort-added", "recorded-exact", "head-alias",
])
def test_an_external_index_does_not_buy_a_replacement_for_an_unresolved_round(tmp_path, monkeypatch, case):
    from ouroboros.tools.preflight_review import _handle_review_status
    from ouroboros.review_state import update_state
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", delivery="native"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session")))
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends = []
    answer, starts = _pending_then_answering_seat("t2", "unanswered-external-start")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    brief = dict(subject="index", goal="Bump", scope="app.py")
    ask = {**brief, "reviewers": ["t2"]}
    original = dict(ask)
    if case == "legacy-pool-overlap":
        original = {**brief, "coupling_only": ["t2"]}
    elif case == "head-alias":
        original["base"] = "HEAD"
    elif case != "recorded-effort-added":
        original["reviewer_effort"] = "high"
    if case in {"recordless-effort", "missing-record-file", "recorded-exact", "recorded-effort-added"}:
        ask["reviewer_effort"] = "high"
    first = run_review_change(ctx, **original)
    assert first["state"] == "pending" and len(starts) == 1
    first_sends = list(sends)
    assert {s["slot_id"] for s in first_sends} == ({"t1", "t2"} if case == "legacy-pool-overlap" else {"t2"})
    [paid] = _paid_rows(ctx.drive_root, project)
    if case != "head-alias":
        assert paid.review_record_id == first["record_id"]
        if case.startswith("legacy-") or case in {"recordless-effort", "missing-record-file"}:
            def legacy(state):
                [row] = [item for item in state.attempts if item.paid]
                row.review_selection = {}
                row.adviser_selectors = ["t2"]  # the old writer kept this union, not the original roles or effort
                if case == "recordless-effort":
                    row.review_record_id = ""
            update_state(ctx.drive_root, legacy)
        review_ledger.record_path(review_ledger.ledger_root(ctx), first["record_id"]).unlink()
    if case not in {"head-alias", "recorded-exact"}:
        out = review_change._handle_review_change(ctx, **ask)
        args = {key: getattr(paid, key) for key in ("repo_key", "tool_name", "task_id", "attempt")}
        call = ", ".join(f"{key}={json.dumps(value)}" for key, value in args.items())
        assert f"review_status({call}, include_raw=true)" in out, out
        assert "No new review was sent" in out and sends == first_sends
        status = json.loads(_handle_review_status(ctx, **args, include_raw=True))
        assert status["selected_commit_attempt"]["paid"] and status["raw_evidence"]["attempt_number"] == paid.attempt
        assert "wave_reader" not in status and "review_reference" not in status
        if case != "recordless-effort":
            assert status["wave_record"]["record_id"] == paid.review_record_id
            assert "missing" in status["wave_record"]
    else:
        out = run_review_change(ctx, **ask)
        assert (out["record_id"], out["state"]) == (first["record_id"], "settled"), out
        assert len(sends) == 2 and sends[-1]["reconcile_only"]
        assert sends[-1]["operation_id"] == sends[0]["operation_id"]
    assert len(starts) == 1
    assert [row.attempt for row in _paid_rows(ctx.drive_root, project)] == [paid.attempt]


def _forget_reserved_review_selection(drive, record_id):
    from ouroboros.review_state import update_state

    def legacy(state):
        [row] = [item for item in state.attempts if item.review_record_id == record_id]
        row.review_selection = {}

    update_state(drive, legacy)


@pytest.mark.parametrize("source", [
    "readable", "missing_first", "missing_both", "missing_catalog",
    "settled_missing_first", "settled_missing_second", "settled_corrupt_second",
    "archived_missing_first", "archived_missing_second",
])
def test_an_open_round_is_not_selected_by_its_old_catalog_handle(tmp_path, monkeypatch, source):
    from ouroboros.configured_subagents import roster_handles
    from ouroboros.reviewer_slot_config import _catalog_settings, _parse_catalog
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "3")
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends = []

    def catalog(seat):
        set_review_pool(monkeypatch, pool_roster(pool_seat(seat, "codex=gpt-5.6-sol", kind="agent_session")))
        settings = _catalog_settings()
        return roster_handles(_parse_catalog(settings), settings)[seat]

    handle = catalog("s1")
    ask = dict(subject="index", goal="Bump", scope="app.py", reviewers=[handle])
    pending, first_starts = _pending_then_answering_seat("s1", "original-s1")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(first_starts) == 1

    assert catalog("t2") == handle
    settled = source.startswith(("settled_", "archived_"))
    pending, second_starts = _pending_then_answering_seat("t2", "replacement-t2")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot",
                        shared.golden_physical_seam(sends, answer=None if settled else pending))
    second = run_review_change(ctx, **ask)
    assert (second["state"], len(second_starts)) == (("settled", 0) if settled else ("pending", 1)), second
    assert first["record_id"] != second["record_id"]
    drive = review_ledger.ledger_root(ctx)
    assert sends[1]["retry_key"].startswith(sends[0]["retry_key"] + ":selection:")
    if settled:
        assert second["aggregate"] == "PASS"
        if source.startswith("archived_"):
            hot = review_ledger.index_path(drive)
            hot.replace(hot.with_name("index.20261215T000000.jsonl"))
        lost_first = source.endswith("_first")
        lost = review_ledger.record_path(drive, (first if lost_first else second)["record_id"])
        if source == "settled_corrupt_second":
            lost.write_text("{interrupted JSON", encoding="utf-8")
        else:
            lost.unlink()
        reader = ToolContext(repo_dir=ctx.repo_dir, system_repo_dir=ctx.system_repo_dir, drive_root=ctx.drive_root,
                             workspace_root=project, workspace_mode="external", task_id=ctx.task_id)
        if lost_first:
            result = run_review_change(reader, **ask)
            assert (result["reused"], result["record_id"], result["aggregate"], result["cost"]["usd"]) == (
                True, second["record_id"], "PASS", 0.0), result
        else:
            text = review_change._handle_review_change(reader, **ask)
            expected = (f"review ledger record {second['record_id']} could not be read"
                        if source == "settled_corrupt_second"
                        else f"indexed prior review {second['record_id']} cannot be verified")
            assert expected in text, text
            assert "No reviewer was dispatched" in text
        assert [(send["slot_id"], send["reconcile_only"]) for send in sends] == [("s1", False), ("t2", False)]
        assert [row.review_record_id for row in _paid_rows(drive, project)] == [first["record_id"], second["record_id"]]
        return
    if source != "readable":
        review_ledger.record_path(drive, first["record_id"]).unlink()
    if source in {"missing_both", "missing_catalog"}:
        review_ledger.record_path(drive, second["record_id"]).unlink()
    if source == "missing_catalog":
        set_review_pool(monkeypatch, pool_roster())
        out = review_change._handle_review_change(ctx, **ask)
        assert "review_status(" in out and "original selection is unavailable" in out
        assert len(sends) == 2
    else:
        collected = run_review_change(ctx, **ask)
        assert (collected["record_id"], collected["state"]) == (second["record_id"], "settled"), collected
        assert len(sends) == 3 and sends[-1]["reconcile_only"]
        assert sends[-1]["operation_id"] == sends[1]["operation_id"]
    assert [row.review_record_id for row in _paid_rows(drive, project)] == [first["record_id"], second["record_id"]]
    assert len(first_starts) == len(second_starts) == 1


@pytest.mark.parametrize("index_root", ["active_workspace", "system_repo"])
def test_a_legacy_index_panel_with_a_dropped_seat_proves_neither_match_nor_replacement(
        staged_body, tmp_path, monkeypatch, index_root):
    from ouroboros.tools.preflight_review import _handle_review_status
    from tests.review_pool_rosters import pool_roster, pool_seat

    if index_root == "system_repo":
        repo = Path(staged_body["repo"])
        ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "operation-drive", task_id="legacy-author")
    else:
        ctx, repo = _foreign_project(tmp_path, monkeypatch)
        (repo / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
        shared.git(repo, "add", "app.py")
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol"),
        pool_seat("s1", "openai/gpt-5.6-astra", delivery="native"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session")))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "2")
    sends = []
    pending, starts = _pending_then_answering_seat("t2", "legacy-fit-withheld")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=pending))
    ask = dict(root=index_root, subject="index", goal=GOAL, scope=SCOPE, reason="An explicit three-seat panel")
    selected = ["t1", "s1", "t2"]
    with monkeypatch.context() as seed:
        seed.setattr(review_mod, "_fit_triad_prompt", lambda *_a, **_kw: ("", 0, "fixture: the packet does not fit"))
        if index_root == "system_repo":
            _legacy_system_index_patch(seed, repo)
        first = run_review_change(ctx, **ask, reviewers=selected)
    assert first["state"] == "pending" and {row["seat_id"] for row in first["rows"]} == {"s1", "t2"}
    assert [row["slot_id"] for row in first["panel"]["withheld_before_dispatch"]] == ["t1"]
    drive, record_id = review_ledger.ledger_root(ctx), first["record_id"]
    original = review_ledger.load_record(drive, record_id)
    assert original["panel"]["reviewers_requested"] == selected
    # d06e2123 kept the requested literals and composed tally, not canonical role ids or a fit-withheld ledger row.
    legacy = {key: value for key, value in original["panel"].items()
              if key not in {"requested_role_ids", "withheld_before_dispatch"}}
    legacy.update(assigned=selected, seats=len(selected))
    review_ledger.revise_record(drive, record_id, lambda row: {**row, "panel": legacy})
    _forget_reserved_review_selection(drive, record_id)
    [paid] = _paid_rows(drive, repo)
    for request in (selected, ["s1", "t2"], ["s1", "unknown-historical-name", "t2"]):
        with pytest.raises(ValueError, match="original selection is unavailable.*No new review was sent"):
            run_review_change(ctx, **ask, reviewers=request)
        assert len(starts) == 1 and len(sends) == 2
        assert [row.attempt for row in _paid_rows(drive, repo)] == [paid.attempt]

    status = json.loads(_handle_review_status(ctx, repo_key=paid.repo_key, tool_name=paid.tool_name,
                                             task_id=paid.task_id, attempt=paid.attempt))
    assert status["wave_reader"]["tool"] == "review_change"
    text = review_change._handle_review_change(ctx, **status["wave_reader"]["arguments"])
    read = json.loads(text[text.index("{"):])
    assert read["record_id"] == record_id and read["cost"]["usd"] == 0.0
    assert not any(not send["reconcile_only"] for send in sends[2:])

    before = len(sends)
    different = run_review_change(ctx, **ask, reviewers=["s1"])  # cannot include the old panel's proven t2
    assert different["record_id"] != record_id and [send["slot_id"] for send in sends[before:]] == ["s1"]
    assert not sends[-1]["reconcile_only"] and len(_paid_rows(drive, repo)) == 2


@pytest.mark.parametrize("source", ["reference", "recovered_reservation"])
def test_a_change_ledger_keeps_a_fit_withheld_seat_outside_the_vote_during_collection(tmp_path, monkeypatch, source):
    from ouroboros.tools import review
    from tests.review_pool_rosters import pool_roster, pool_seat

    ctx, project = _foreign_project(tmp_path, monkeypatch)
    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol"),
        pool_seat("s1", "openai/gpt-5.6-astra", delivery="native"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session")))
    monkeypatch.setattr(review, "_fit_triad_prompt", lambda *_a, **_kw: ("", 0, "fixture: the packet does not fit"))
    (project / "app.py").write_text("VALUE = 2\n", encoding="utf-8")
    shared.git(project, "add", "app.py")
    sends = []
    answer, starts = _pending_then_answering_seat("t2", "fit-withheld-original-start")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ask = dict(subject="index", goal="Bump", scope="app.py")
    if source == "recovered_reservation":
        ask.update(reviewers=["t1", "s1", "t2"], reviewer_effort="high", reason="The three original seats")
    first = run_review_change(ctx, **ask)
    assert first["state"] == "pending" and len(starts) == 1, first
    if source == "reference":
        text = review_change._handle_review_change(ctx, review_reference=first["review_reference"])
        out = json.loads(text[text.index("{"):])
    else:
        drive = review_ledger.ledger_root(ctx)
        record_id = first["record_id"]
        original_key = review_ledger.load_record(drive, record_id)["fingerprints"]["reuse_key"]
        review_ledger.record_path(drive, record_id).unlink()
        out = run_review_change(ctx, **ask)
        for key in ("composition", "chosen_by", "reviewer_effort", "requested_role_ids", "reason"):
            assert out["panel"][key] == first["panel"][key]
        assert review_ledger.load_record(drive, record_id)["fingerprints"]["reuse_key"] == original_key
        third = run_review_change(ctx, **ask)
        assert (third["reused"], third["record_id"], third["cost"]["usd"]) == (True, record_id, 0.0), third
    assert (out["record_id"], out["state"], out["aggregate"]) == (first["record_id"], "settled", "PASS"), out
    for result in (first, out):
        assert {row["seat_id"] for row in result["rows"]} == {"s1", "t2"}
        [withheld] = result["panel"]["withheld_before_dispatch"]
        assert (withheld["slot_id"], withheld["operation_id"], withheld["operation_state"]) == (
            "t1", "", "not_dispatched")
        assert (result["panel"]["seats"], result["quorum"]["assigned"]) == (2, 2)
    assert out["panel_answers"] and len(starts) == 1
    assert sorted(send["slot_id"] for send in sends if not send["reconcile_only"]) == ["s1", "t2"]
    assert [row.review_record_id for row in _paid_rows(ctx.drive_root, project)] == [first["record_id"]]


def _receptive_author(ctx: ToolContext) -> ToolContext:
    """The gate's author with a continuation owner (``review_pause.receptive_binding``): its subject is frozen in the
    round's own isolated checkout, which open custody keeps after the call returns."""
    from ouroboros.task_results import write_task_result

    write_task_result(ctx.drive_root, ctx.task_id, "running", chat_id=7)
    ctx.task_attempt, ctx.current_task_type, ctx._loop_mailbox_seen_ids = 1, "task", set()
    ctx.owner_wait_callback = lambda *_a, **_k: "parked"
    return ctx


@pytest.mark.parametrize("author, collect", [("synchronous", "request"), ("synchronous", "reference"),
                                             ("receptive", "request"), ("receptive", "reference"),
                                             ("review_only", "request")])  # the operator lane returns no reference
def test_a_cyber_pro_commit_adviser_still_running_keeps_its_own_round_beside_the_counted_pool(
        staged_body, tmp_path, monkeypatch, collect, author):
    """#3194 on the commit gate, the reachable chain the shared composer opens: Cyber Pro seats the session adviser
    ``t2`` alone; it is still running when the author asks the pool for the same staged bytes and intent. The counted
    request seats its pool at once under its own retry key (``parallel_review._commit_review_retry_key``) and, for a
    receptive author, its own frozen checkout, never collecting or replacing the adviser's paid operation; the
    identical adviser request later collects that operation at $0 over the adviser's own retained checkout, never a
    second start (its returned review_reference reads the settled record back without touching that custody)."""
    from tests._review_change_fixtures import returned_reference

    _adviser_pool(monkeypatch)
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "cyber_pro")
    sends: list[dict] = []
    pending, starts = _pending_then_answering_seat("t2", "invocation-commit-adviser")
    read_at_collection: list[str] = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        if slot.slot_id == "t2" and retry_state.get("pending_invocation_id") == "invocation-commit-adviser":
            note = Path(request.session_root or ".") / "docs" / "new_note.md"
            read_at_collection.append(note.read_text(encoding="utf-8") if note.is_file() else "")
        return pending(request, slot, actor, retry_state=retry_state, pending_invocation_checkpoint=pending_invocation_checkpoint)

    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "5")
    ctx = ToolContext(repo_dir=Path(staged_body["repo"]), drive_root=tmp_path / "gate-drive", task_id="task-gate")
    receptive = author == "receptive"
    if receptive:
        _receptive_author(ctx)
    staged_note = shared.git(Path(staged_body["repo"]), "show", ":docs/new_note.md") + "\n"
    ask = dict(goal=GOAL, scope=SCOPE, reviewers=["t2"], reason=REASON)

    def call(**args):  # the commit tool, or the operator's review-only lane (``scripts/run_external_review.py``)
        if author == "review_only":
            return _run_non_committing_review_cycle(ctx, COMMIT_MESSAGE, skip_advisory_review=True, **args)
        return git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)

    first = call(**ask)
    assert [send["slot_id"] for send in sends] == ["t2"] and len(starts) == 1, first
    adviser_key, adviser_root = sends[0]["retry_key"], Path(sends[0]["session_root"] or ".")
    checkouts = ctx.drive_root / "state" / CHECKOUT_SUBDIR
    if receptive:  # frozen in the adviser round's own checkout, kept by its open custody
        assert adviser_root.is_relative_to(checkouts) and adviser_root.is_dir(), adviser_root
        assert (adviser_root / "docs" / "new_note.md").read_text(encoding="utf-8") == staged_note

    counted = call(goal=GOAL, scope=SCOPE)
    assert sorted(send["slot_id"] for send in sends[1:]) == ["s1", "t1"], counted
    assert {send["retry_key"] for send in sends[1:]} != {adviser_key}
    assert not any(send["reconcile_only"] for send in sends[1:]), "the pool was seated, the adviser not collected"
    if receptive:
        [counted_root] = {Path(send["session_root"]) for send in sends[1:] if send["session_root"]}
        assert counted_root.is_relative_to(checkouts) and counted_root != adviser_root
        assert not counted_root.exists(), "the settled counted wave closed only its own checkout"
        assert (adviser_root / "docs" / "new_note.md").read_text(encoding="utf-8") == staged_note, "the adviser's stays"

    if collect == "reference":  # its settled record is read back at $0; the operation stays in its own custody
        repo = Path(staged_body["repo"])
        # #4987: the handback keeps the hand-staged bytes, so the hand unstages them to read the record back
        # without the paid gate; a plain mixed reset (the cherry-pick ran with --no-commit and left no sequencer state)
        assert not (repo / ".git" / "CHERRY_PICK_HEAD").exists()
        assert shared.git(repo, "write-tree") == staged_body["staged_tree_sha"], "the handback kept the staged tree"
        shared.git(repo, "reset", "-q")
        read = git_mod._commit_reviewed(ctx, review_reference=returned_reference(first))
        assert '"aggregate": "NOT_PERFORMED"' in read and "no new reviewer was sent" in read and len(sends) == 3, read
        assert not receptive or adviser_root.is_dir(), "the read-back leaves the adviser's custody and checkout"
        assert shared.git(repo, "write-tree") == shared.git(repo, "rev-parse", "HEAD^{tree}"), "the read staged nothing"
        shared.git(repo, "add", "-A")
        assert shared.git(repo, "write-tree") == staged_body["staged_tree_sha"]
    again = call(**ask)
    later = sends[3:]
    assert [send["slot_id"] for send in later] == ["t2"] and later[0]["reconcile_only"] is True, (again, later)
    assert later[0]["retry_key"] == adviser_key and len(starts) == 1, "its own operation, never a second start"
    if receptive:  # the late collection read the adviser's frozen files where its operation left them
        assert later[0]["session_root"] == str(adviser_root) and read_at_collection == [staged_note]
        assert not adviser_root.exists(), "its custody closed with its collection"
    from ouroboros.review_state import load_state
    assert [a.paid for a in load_state(ctx.drive_root).attempts if a.review_retry_key == adviser_key].count(True) == 1
    record = review_ledger.load_record(ctx.drive_root, first["review_record_id"] if author == "review_only"
                                       else returned_reference(first)["review_record_id"])
    assert [(row["seat_id"], row["status"]) for row in record["rows"]] == [("t2", "responded")], record["rows"]
    assert (record["verdict"]["aggregate"], record["verdict"]["reason"]) == ("NOT_PERFORMED", "no_counted_reviewers")


@pytest.mark.parametrize("change", ["untick", "disable"])
@pytest.mark.parametrize("author", ["synchronous", "receptive", "review_only"])
def test_a_commit_round_counted_at_its_start_is_collected_after_its_reviewer_is_unticked(
        staged_body, tmp_path, monkeypatch, author, change):
    """The commit gate's regression control for the advisers' own retry key: ``t2`` counted when its round started
    and still running; the owner unticks it, so the identical request now names an adviser alone. A synchronous
    author's commit call collects the open round with its recorded panel. A receptive author's round is frozen, so
    its call composes the adviser alone and collects the open counted round through ``exact_open_peer``; the
    review-only lane (``_run_non_committing_review_cycle``) composes before its overlap check, so its resumed round
    is matched on the same counted key (``parallel_review.commit_round_keys``). The record keeps the counted roster;
    nobody buys an advisers-only wave. A disabled row: the synchronous commit call collects likewise; a call that
    composes first refuses it at $0 (nothing staged or sent), and the omitted panel collects the round."""
    from tests.review_pool_rosters import pool_roster, pool_seat

    set_review_pool(monkeypatch, pool_roster(
        pool_seat("t1", "openai/gpt-5.6-sol", effort="high"),
        pool_seat("t2", "codex=gpt-5.6-sol", kind="agent_session", profile_id="pinned", effort="high")))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setattr(git_mod, "get_runtime_mode", lambda: "cyber_pro")
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "5")  # a wrongly bought wave would not be refused by the cap
    sends: list[dict] = []
    answer, starts = _pending_then_answering_seat("t2", "invocation-commit-counted")
    monkeypatch.setattr(substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends, answer=answer))
    ctx = ToolContext(repo_dir=Path(staged_body["repo"]), drive_root=tmp_path / "gate-drive", task_id="task-gate")
    if author == "receptive":
        _receptive_author(ctx)

    def call(**args):
        if author == "review_only":
            return str(_run_non_committing_review_cycle(ctx, COMMIT_MESSAGE, skip_advisory_review=True, **args))
        return git_mod._commit_reviewed(ctx, COMMIT_MESSAGE, **args)

    ask = dict(goal=GOAL, scope=SCOPE, reviewers=["t2"], reason=REASON)
    first = call(**ask)
    assert [send["slot_id"] for send in sends] == ["t2"] and len(starts) == 1, first
    round_root = sends[0]["session_root"]
    if change == "untick":
        _adviser_pool(monkeypatch)
    else:
        set_review_pool(monkeypatch, pool_roster(pool_seat("t1", "openai/gpt-5.6-sol", effort="high")))
    again = call(**ask)
    if change == "disable" and author != "synchronous":
        assert "REVIEWER_UNKNOWN" in again and "Nothing was staged" in again and len(sends) == 1, again
        again = call(goal=GOAL, scope=SCOPE)
    assert [send["slot_id"] for send in sends[1:]] == ["t2"] and sends[1]["reconcile_only"] is True, (again, sends)
    assert sends[1]["retry_key"] == sends[0]["retry_key"] and len(starts) == 1
    assert sends[1]["session_root"] == round_root, "collected over the round's own reading root"
    from ouroboros.review_state import load_state
    assert sum(row.paid for row in load_state(ctx.drive_root).attempts) == 1, "no advisers-only wave was bought"
    [paid] = [row for row in load_state(ctx.drive_root).attempts if row.paid]
    record = review_ledger.load_record(ctx.drive_root, paid.review_record_id)
    assert (record["verdict"]["aggregate"], record["panel"]["assigned"], record["panel"]["additional"]) == (
        "PASS", ["t2"], []), "the collected round keeps its counted roster"


def test_the_commit_round_identity_sets_advisers_alone_apart_and_lets_them_collect_a_counted_round(tmp_path):
    """The identity owner (``parallel_review._commit_review_retry_key``) and its frozen-checkout reader
    (``commit_gate.exact_open_peer``): a panel of advisers alone names its own round, a counted or omitted panel the
    shared one; an advisers-only request still rejoins its intent's open counted round, a counted request never an
    advisers-only round."""
    from types import SimpleNamespace

    from ouroboros.tools.commit_gate import exact_open_peer
    from ouroboros.tools.parallel_review import _commit_review_retry_key

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "drive")
    intent = dict(goal=GOAL, scope=SCOPE, review_rebuttal="")

    def key(panel):
        ctx._commit_review_panel = panel
        return _commit_review_retry_key(ctx, COMMIT_MESSAGE, binding_fingerprint="fp", **intent)

    alone = {"seats": 0, "additional": ["t2"], "additional_seats": 1}
    counted = key(None)
    assert counted == key({"seats": 1, "additional": ["t2"]}) == key({"seats": 2, "additional": []})
    assert key(alone) not in {counted, key({"seats": 0, "additional": ["t3"], "additional_seats": 1})}
    assert key(alone).startswith("commit_review:"), "the custody layer keys commit cycles by this prefix"
    open_counted, open_alone = (
        SimpleNamespace(review_retry_key=k, review_contract_fingerprint="", pre_review_fingerprint="fp")
        for k in (counted, key(alone)))
    for panel, peers, found in ((alone, [open_counted], open_counted), (alone, [open_alone], open_alone),
                                (None, [open_alone], None), (None, [open_counted], open_counted)):
        ctx._commit_review_panel, ctx._review_open_peers = panel, peers
        assert exact_open_peer(ctx, COMMIT_MESSAGE, fingerprint="fp", **intent) is found

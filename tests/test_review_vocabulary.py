"""Model- and owner-facing texts name the review panel and the review pool (V-D4-07).

Commit, plan, skill and result review all run on one review pool, so "triad + scope", a
"reviewer-slot configuration" or a "configured triad row" describes lanes that no longer exist.
Comments are out of scope.
"""

from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_skill_review_tool_names_the_review_panel_and_the_pool():
    from ouroboros.tools.skill_exec import _REVIEW_SCHEMA

    assert "Run skill review by the review panel" in _REVIEW_SCHEMA["description"]
    assert "using the review pool configuration" in _REVIEW_SCHEMA["description"]


def test_the_gates_malformed_pool_refusals_name_the_review_pool():
    from pathlib import Path

    source = Path(REPO, "ouroboros/tools/review.py").read_text(encoding="utf-8")
    assert source.lower().count("invalid review pool configuration") == 2
    assert "reviewer-slot configuration" not in source
    # The result review reads the same pool and refuses a malformed one in the same words.
    result = Path(REPO, "ouroboros/tools/review_result.py").read_text(encoding="utf-8")
    assert result.count("invalid review pool configuration") == 1


def test_review_status_explains_the_pool_gate_codes_in_the_gates_words():
    """``review_status`` knows every code the pool gate can leave on a blocked attempt
    (the three NOT_PERFORMED reasons of ``reduce_verdict``, plus the retired ``pool_empty``
    an older attempt may still carry), and its line uses the gate's own phrase for each, not
    the bare token; the history line says what an empty pool does now."""
    from types import SimpleNamespace

    from ouroboros.review_ledger import NOT_PERFORMED_PHRASES
    from ouroboros.review_status_projection import _review_status_message

    def line(code):
        return _review_status_message({
            "selected_attempt": SimpleNamespace(status="blocked", block_reason=code),
            "effective_status": "stale",
        })

    assert "(history)" in line("pool_empty") and "the Main model alone" in line("pool_empty")
    for code, phrase in NOT_PERFORMED_PHRASES.items():
        rendered = line(code)
        assert f"({code})" in rendered and phrase in rendered and "NOT_PERFORMED" in rendered
        # The bare token is never the whole explanation.
        assert rendered.count(code) == 1
    assert set(NOT_PERFORMED_PHRASES) == {"coupling_not_performed", "change_unanswered", "critical_not_counted", "review_late_result_pending",
                                          "no_counted_reviewers", "result_unanswered", "skill_unanswered"}
    result = _review_status_message({
        "selected_attempt": SimpleNamespace(status="blocked", block_reason="result_unanswered", tool_name="review_result"),
        "effective_status": "stale"})
    assert result.startswith("Last result review BLOCKED (result_unanswered)"), result
    skill = _review_status_message({
        "selected_attempt": SimpleNamespace(status="blocked", block_reason="skill_unanswered", tool_name="review_skill"),
        "effective_status": "stale"})
    assert skill.startswith("Last skill review BLOCKED (skill_unanswered)"), skill
    # One ledger holds every kind: each row is named as its own, and what the row recorded is all that is said of it.
    # What may be done next, and what it costs, is ``next_step``'s: no kind is told to commit or to try again here.
    for tool, kind in (("review_change", "change review"), ("review_result", "result review"),
                       ("review_skill", "skill review"), ("commit_reviewed", "commit attempt")):
        for code in ("infra_failure", "critical_findings", "review_late_result_pending", "coupling_not_performed",
                     "change_unanswered", "pool_empty", "fingerprint_unavailable", "overlap_guard"):
            said = _review_status_message({
                "selected_attempt": SimpleNamespace(status="failed", block_reason=code, tool_name=tool),
                "effective_status": "stale"}).split("  |  ")[0]
            assert said.startswith(f"Last {kind} FAILED ({code}): "), said
            told = said.removeprefix(f"Last {kind} FAILED ({code}): ").lower()
            assert not any(word in told for word in ("commit_reviewed", "retry", "re-run", "rebut", "openrouter")), said
    # A row past the newest ones keeps its counts and its cause; that its seat rows are gone is said of such a row alone.
    for stripped in (True, False):
        said = _review_status_message({"selected_attempt": SimpleNamespace(
            status="blocked", block_reason="critical_findings", tool_name="review_change", raw_stripped=stripped),
            "effective_status": "stale"})
        assert ("Its seat rows were dropped with age" in said) is stripped, said


def test_a_recorded_exhaustion_is_past_tense_in_its_own_kind_and_guides_only_when_spent_now():
    """RQ2 F4, A8: a refused attempt's spent allowance is told in the past tense; a result or skill row keeps its own
    count and never points to the code allowance; present guidance appears only when the code allowance this
    status carries is spent now, never under an unlimited or raised cap (which show what is left)."""
    from types import SimpleNamespace

    from ouroboros.review_status_projection import _review_status_message

    def line(tool="commit_reviewed", **fact):
        projection = {"selected_attempt": SimpleNamespace(status="blocked", block_reason="review_cycles_exhausted",
                                                          tool_name=tool), "effective_status": "stale"}
        return _review_status_message({**projection, **({"code_review_allowance": fact} if fact else {})}).split("  |  ")[0]

    past, guidance = "was spent when this attempt was refused", "land with a plain statement of what was not reviewed"
    spent_now = line(remaining=0)
    assert past in spent_now and "It is spent now (code_review_allowance)" in spent_now and guidance in spent_now
    for room, shown in ((line(remaining=3), "remaining 3"), (line(remaining="unlimited"), "remaining unlimited"),
                        (line(remaining=3, floor=True), "remaining at most 3")):
        assert past in room and shown in room and guidance not in room and "spent now" not in room, room
    assert past in line() and guidance not in line() and "code_review_allowance" not in line()  # no live fact
    for tool in ("review_result", "review_skill"):
        neutral = line(tool, remaining=0)
        assert past in neutral and "keeps its own count" in neutral, neutral
        assert "code_review_allowance" not in neutral and "code-review" not in neutral and guidance not in neutral

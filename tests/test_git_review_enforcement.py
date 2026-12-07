"""Review verdict parsing, history, quorum and enforcement modes.

Split verbatim out of ``tests/test_git_review_pipeline.py`` by theme. This
module owns how a review verdict is read and applied: JSON parsing, the
history the reviewers see, quorum arithmetic, and what the gate returns for
critical findings.
"""
import json
import os
import sys

import pytest

from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


from tests._git_review_pipeline_shared import (
    _critical_triad_items,
    _get_review_module,
    _make_ctx,
)


@pytest.fixture(autouse=True)
def _mixed_default_panel(monkeypatch):
    """This module pins one pool of three factory seats: two PACKET seats
    (``review-1``, ``review-2``) that answer Part 1 only and one natively
    retrieving seat (``review-3``) that also answers the coupling question, so a
    verdict here is decided by the change findings under test and the coupling
    question is answered rather than NOT_PERFORMED."""
    from tests.review_pool_rosters import FACTORY_MODELS, pool_roster, pool_seat, set_review_pool

    set_review_pool(monkeypatch, pool_roster(
        pool_seat("review-1", FACTORY_MODELS[0]),
        pool_seat("review-2", FACTORY_MODELS[1]),
        pool_seat("review-3", FACTORY_MODELS[2], delivery="native"),
    ))


@pytest.fixture
def review_ctx(tmp_path):
    """Yield ``(review_module, ToolContext)``."""
    return _get_review_module(), _make_ctx(tmp_path)


_PARSE_REVIEW_JSON_CASES = [
    (
        "plain_json",
        '[{"item":"x","verdict":"PASS","severity":"critical","reason":"ok"}]',
        lambda r: r is not None and len(r) == 1,
    ),
    (
        "markdown_fenced",
        '```json\n[{"item":"x","verdict":"FAIL","severity":"advisory","reason":"bad"}]\n```',
        lambda r: r is not None and r[0]["verdict"] == "FAIL",
    ),
    (
        "text_around_json",
        'Here is my review:\n[{"item":"x","verdict":"PASS","severity":"critical","reason":"ok"}]\nDone.',
        lambda r: r is not None,
    ),
    (
        "invalid_json",
        "not json at all",
        lambda r: r is None,
    ),
]


def test_parse_review_json(subtests):
    for case_id, data, predicate in _PARSE_REVIEW_JSON_CASES:
        with subtests.test(case_id=case_id, data=data, predicate=predicate):
            review = _get_review_module()
            assert predicate(review._parse_review_json(data))


class TestReviewHistoryBuilding:
    def test_empty_history(self):
        review = _get_review_module()
        result = review._build_review_history_section([])
        assert result == ""

    def test_history_with_entries(self):
        review = _get_review_module()
        history = [{
            "attempt": 1,
            "commit_message": "test commit",
            "critical": ["[model] item: reason"],
            "advisory": [],
        }]
        result = review._build_review_history_section(history)
        assert "Round 1" in result
        assert "test commit" in result
        assert "CRITICAL" in result


class TestReviewQuorumLogic:
    def test_checklist_path_exists(self):
        review = _get_review_module()
        assert review._CHECKLISTS_PATH.exists()

    def test_load_checklist_succeeds(self):
        review = _get_review_module()
        section = review._load_checklist_section()
        assert "bible_compliance" in section
        assert "code_quality" in section


def _clean_coupling_matrix():
    from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS

    return [{"item": item, "verdict": "PASS", "severity": "advisory",
             "reason": "checked the touched modules and their consumers against the staged diff; clean"}
            for item in sorted(SCOPE_REQUIRED_ITEMS)]


class TestReviewEnforcementModes:
    @staticmethod
    def _fake_result(*review_texts):
        """One wave of the module's pinned pool: the change texts land on the
        packet seats ``review-1..n`` (contract A) and the retrieving seat
        ``review-3`` answers both parts (contract B: a clean change block and a
        clean coupling matrix), so a verdict here is decided by the change
        findings under test and not by an unanswered coupling question."""
        rows = [
            {
                "model": f"model-{idx}",
                "slot_id": f"review-{idx}",
                "verdict": "PASS",
                "text": text,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_estimate": 0.0,
            }
            for idx, text in enumerate(review_texts, start=1)
        ]
        rows.append({
            "model": "retrieving-seat", "slot_id": "review-3", "verdict": "PASS",
            "text": json.dumps({"change": [], "change_clean": True, "coupling": _clean_coupling_matrix()}),
            "tokens_in": 0, "tokens_out": 0, "cost_estimate": 0.0,
        })
        return json.dumps({"results": rows})

    @staticmethod
    def _mock_staged(monkeypatch, review_mod, changed_files="x.py", diff_text="diff --cached",
                     name_status_files=None):
        """Mock git commands for _run_unified_review.

        name_status_files: if provided, used as the --name-status output.
        Defaults to converting changed_files lines to "M  path" format.
        """
        if name_status_files is None:
            # Convert plain filenames to M\tpath format (what git --name-status emits)
            name_status_files = "\n".join(
                f"M\t{f.strip()}" for f in changed_files.splitlines() if f.strip()
            )

        def _fake_run_cmd(cmd, cwd=None):
            cmd = list(cmd)
            if cmd[:5] == ["git", "diff", "--cached", "--name-status"]:
                return name_status_files
            if cmd[:4] == ["git", "diff", "--cached", "--name-only"]:
                return changed_files
            if cmd[:3] == ["git", "diff", "--cached"]:
                return diff_text
            return ""
        monkeypatch.setattr(review_mod, "run_cmd", _fake_run_cmd)
        # The triad now reads its change evidence through the hardened
        # capture_staged_diff seam (imported function-locally), not run_cmd.
        import ouroboros.tools.review_binary_context as _rbc
        monkeypatch.setattr(_rbc, "capture_staged_diff",
                            lambda _repo, *, unified=3: diff_text)

    @pytest.mark.parametrize("retired", ["blocking", "advisory", None])
    def test_advisory_mode_downgrades_critical_findings(self, review_ctx, monkeypatch, retired):
        """A critical finding returns as the outcome and never refuses, whatever the retired key says."""
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        if retired:
            monkeypatch.setenv("OUROBOROS_REVIEW_ENFORCEMENT", retired)
        monkeypatch.setattr(
            review,
            "_handle_multi_model_review",
            lambda *args, **kwargs: self._fake_result(
                '[{"item":"code_quality","verdict":"FAIL","severity":"critical","reason":"broken"}]',
                '[{"item":"code_quality","verdict":"PASS","severity":"critical","reason":"ok"}]',
            ),
        )
        result = review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir)
        assert result is None
        assert any(
            isinstance(w, str) and "committing needs your explicit decision" in w.lower()
            for w in ctx._review_advisory
        )
        assert any(
            (isinstance(w, dict) and w.get("reason") == "broken")
            or (isinstance(w, str) and "broken" in w)
            for w in ctx._review_advisory
        )
        # Anti-thrashing state survives an advisory pass-through of critical
        # findings: repeats on the next attempt must still be recognized.
        assert ctx._review_iteration_count == 1

    def test_mixed_critical_minor_and_prior_warnings_survive(self, review_ctx, monkeypatch):
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        ctx._review_advisory = ["prior deterministic/preflight warning"]
        response = json.loads(self._fake_result(
            '[{"item":"contract","verdict":"FAIL","severity":"critical","reason":"material original finding"}]',
            '[{"item":"style","verdict":"FAIL","severity":"advisory","reason":"minor original finding"}]'))
        response["results"].append({"model": "failed-critic", "error": "Transport unavailable"})
        monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **kw: json.dumps(response))
        assert review._run_unified_review(ctx, "candidate", repo_dir=ctx.repo_dir) is None
        saved = json.dumps(ctx._review_advisory)
        assert "prior deterministic/preflight warning" in saved
        assert saved.count("material original finding") == 1
        assert saved.count("minor original finding") == 1
        assert saved.count("prior deterministic/preflight warning") == 1
        assert saved.count("Note: 1 of 4 review models") == 1  # three seated answers + the failed row

    def test_w2_an_empty_pool_reviews_on_the_main_model_alone_never_a_key_problem(self, review_ctx, monkeypatch):
        """The owner saved a catalog with no row marked Reviewer. The gate reviews on ONE
        seat, the Main model alone (owner decision B): it is dispatched, it answers both parts,
        and the review records a single reviewer with no diversity — never the retired typed
        ``pool_empty`` NOT_PERFORMED exit, and never a provider-key complaint about an empty
        model list (the executor still refuses one itself)."""
        from tests.review_pool_rosters import FACTORY_MODELS, pool_roster, pool_seat, set_review_pool

        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        monkeypatch.setenv("OUROBOROS_MODEL", "openai/main-model")
        set_review_pool(monkeypatch, pool_roster(pool_seat("helper", FACTORY_MODELS[0], marked=False)))
        dispatched = []

        def executor(*args, **kwargs):
            dispatched.append(kwargs.get("models"))
            if not kwargs.get("models"):
                return json.dumps({"error": "models list is required"})
            return json.dumps({"results": [{
                "model": "openai/main-model", "slot_id": "main", "verdict": "PASS",
                "text": json.dumps({"change": [], "change_clean": True, "coupling": _clean_coupling_matrix()}),
                "tokens_in": 0, "tokens_out": 0, "cost_estimate": 0.0}]})

        monkeypatch.setattr(review, "_handle_multi_model_review", executor)
        result = review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir)
        assert dispatched == [["openai/main-model"]], "the Main seat is the one reviewer"
        assert result is None, result
        assert getattr(ctx, "_last_review_block_reason", "") != "pool_empty"
        assert "single_reviewer_no_diversity" in ctx._review_degraded_reasons
        said = " ".join(w for w in getattr(ctx, "_review_advisory", []) if isinstance(w, str))
        assert "OPENROUTER_API_KEY" not in said and "models list is required" not in said

    def test_w2_the_not_performed_sentence_names_the_reason_that_decided(self, review_ctx, monkeypatch):
        """An unresolved physical operation reduces to
        NOT_PERFORMED ``review_late_result_pending``; the gate's sentence says so,
        and does not claim that no seat answered the change."""
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        response = json.loads(self._fake_result(
            '[{"item":"code_quality","verdict":"PASS","severity":"critical","reason":"ok"}]',
            '[{"item":"code_quality","verdict":"PASS","severity":"critical","reason":"ok"}]'))
        response["results"][0].update({"verdict": "ERROR", "text": "", "operation_state": "in_flight",
                                       "late_result_pending": True})
        monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **kw: json.dumps(response))
        assert review._run_unified_review(ctx, "candidate", repo_dir=ctx.repo_dir) is None
        assert ctx._last_review_verdict["reason"] == "review_late_result_pending"
        assert ctx._last_review_block_reason == "review_late_result_pending"
        not_performed = [w for w in ctx._review_advisory if isinstance(w, str) and "review NOT_PERFORMED" in w]
        assert len(not_performed) == 1, ctx._review_advisory
        assert "remain unresolved" in not_performed[0] and "model-1" in not_performed[0]
        assert "no seat answered the change" not in not_performed[0]

    def test_uncapturable_staged_diff_is_advisory_skip_not_placeholder_review(
        self, review_ctx, monkeypatch
    ):
        """An infra failure to capture the diff skips the triad with a durable warning
        instead of feeding a placeholder into it: no reviewer runs, the outcome returns
        (``None``) and the skip is recorded, never a review of ``(failed to get staged diff)``."""
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        import ouroboros.tools.review_binary_context as rbc
        monkeypatch.setattr(
            review, "_handle_multi_model_review",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("triad must not run")),
        )

        def broken(_repo, *, unified=3):
            raise rbc.StagedDiffUnavailable("staged diff capture failed: boom")

        monkeypatch.setattr(rbc, "capture_staged_diff", broken)

        result = review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir)

        assert result is None
        assert ctx._last_review_block_reason == "infra_failure"
        assert any(
            isinstance(w, str) and "staged diff capture failed" in w.lower()
            for w in ctx._review_advisory
        )

    @pytest.mark.parametrize("message,expected", [
        ("⚠️ PREFLIGHT_BLOCKED: Release metadata diagnostics (index).\n"
         "  - Missing from staged: README.md (badge + changelog).\n", "preflight"),
        ("⚠️ PREFLIGHT_UNAVAILABLE: Release metadata diagnostics (index).\n"
         "  - Unavailable: index:README.md could not be read (CalledProcessError).\n",
         "infra_failure"),
    ])
    def test_preflight_block_reason_separates_unavailable_evidence_from_a_defect(
        self, review_ctx, monkeypatch, message, expected
    ):
        """A release source the gate could not read is an infra failure, not the
        candidate's own defect. The split is read off the one tool-result
        classifier, so this gate cannot drift from the code the agent is shown."""
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="VERSION")
        monkeypatch.setattr(review, "_preflight_check", lambda *a, **kw: message)
        reviewed = []
        monkeypatch.setattr(review, "_handle_multi_model_review",
                            lambda *a, **k: reviewed.append(True) or self._fake_result("[]", "[]"))
        result = review._run_unified_review(ctx, "v1.0.0: bump version", repo_dir=ctx.repo_dir)
        assert result is None and reviewed, "the finding is returned beside the review, never a refusal"
        assert any(isinstance(w, str) and message.splitlines()[0] in w for w in ctx._review_advisory), ctx._review_advisory
        assert ctx._last_review_block_reason in {expected, ""}  # the wave's own outcome may overwrite it

    def test_triad_one_pass_fit_removes_only_duplicated_context(self, review_ctx, monkeypatch):
        """Oversized triad evidence is compacted before its single dispatch."""
        review, ctx = review_ctx
        huge_diff = "diff --git a/x.py b/x.py\n" + ("+changed line\n" * 190_000)
        compact_diff = "diff --git a/x.py b/x.py\n@@ -1 +1 @@\n-old\n+new\n"

        def fake_run_cmd(cmd, cwd=None):
            cmd = list(cmd)
            if cmd == ["git", "diff", "--cached", "--name-status"]:
                return "M\tx.py"
            if cmd == ["git", "diff", "--cached", "--name-only"]:
                return "x.py"
            if cmd == ["git", "diff", "--cached", "-U0"]:
                return compact_diff
            if cmd == ["git", "diff", "--cached"]:
                return huge_diff
            return ""

        windows = {"openai/gpt-5.5": 128_000, "google/gemini-3.5-flash": 256_000,
                   "anthropic/claude-fable-5": 1_000_000}
        monkeypatch.setattr(review, "reviewer_context_window", lambda model, **_kw: windows[model])
        captured = {}
        monkeypatch.setattr(review, "run_cmd", fake_run_cmd)
        import ouroboros.tools.review_binary_context as _rbc
        monkeypatch.setattr(
            _rbc, "capture_staged_diff",
            lambda _repo, *, unified=3: compact_diff if unified == 0 else huge_diff,
        )
        monkeypatch.setattr(
            review, "build_touched_file_pack",
            lambda *_a, **_k: ("FULL SNAPSHOT\n" + ("x = 1\n" * 400_000), []),
        )
        models = ["openai/gpt-5.5", "google/gemini-3.5-flash", "anthropic/claude-fable-5"]
        set_review_pool(monkeypatch, pool_roster(
            pool_seat("review-1", models[0]),
            pool_seat("review-2", models[1]),
            pool_seat("review-3", models[2], delivery="native"),
        ))

        def fake_review(*_args, **kwargs):
            captured["prompt"] = kwargs["prompt"]
            captured["models"] = kwargs["row_plan"]["models"]
            return self._fake_result(
                '[{"item":"code_quality","verdict":"PASS","severity":"advisory","reason":"ok"}]',
                '[{"item":"code_quality","verdict":"PASS","severity":"advisory","reason":"ok"}]',
            )

        monkeypatch.setattr(review, "_handle_multi_model_review", fake_review)

        assert review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir) is None
        assert captured["models"] == models
        prompt = captured["prompt"]
        assert "TRIAD FIT NOTE" in prompt
        assert "FULL SNAPSHOT" not in prompt
        assert compact_diff in prompt
        assert huge_diff not in prompt
        # Both packet seats are needed for their quorum; the native seat reads
        # its own brief and must not lend its larger window to this packet.
        for model in captured["models"][:2]:
            output, margin = review.window_scaled_reserves(
                windows[model], output_reserve=review._review_output_budget(), tokenizer_margin=50_000,
            )
            assert review.estimate_tokens(prompt) <= review.calibrated_input_token_limit(
                model, context_window=windows[model], output_reserve=output,
                tokenizer_margin=margin, budget_cap=review.REVIEW_PROMPT_TOKEN_BUDGET,
            )

    def test_triad_compact_rung_uses_hardened_capture_not_raw_run_cmd(self, review_ctx, monkeypatch):
        """The oversized ladder's compact rung called a RAW ``run_cmd(git diff
        --cached -U0)`` that inherits diff config/env and text decode, while only
        the primary diff used the hardened capture. The compact rung must use
        ``capture_staged_diff(unified=0)`` and never issue the raw ``-U0``
        command."""
        review, ctx = review_ctx
        huge_diff = "diff --git a/x.py b/x.py\n" + ("+changed line\n" * 190_000)
        compact_diff = "diff --git a/x.py b/x.py\n@@ -1 +1 @@\n-old\n+new\n"

        run_cmd_calls = []

        def fake_run_cmd(cmd, cwd=None):
            run_cmd_calls.append(list(cmd))
            cmd = list(cmd)
            if cmd == ["git", "diff", "--cached", "--name-status"]:
                return "M\tx.py"
            if cmd == ["git", "diff", "--cached", "--name-only"]:
                return "x.py"
            return ""

        monkeypatch.setattr(review, "run_cmd", fake_run_cmd)

        capture_calls = []
        import ouroboros.tools.review_binary_context as _rbc

        def fake_capture(_repo, *, unified=3):
            capture_calls.append(unified)
            return compact_diff if unified == 0 else huge_diff

        monkeypatch.setattr(_rbc, "capture_staged_diff", fake_capture)
        monkeypatch.setattr(
            review, "build_touched_file_pack",
            lambda *_a, **_k: ("FULL SNAPSHOT\n" + ("x = 1\n" * 400_000), []))
        models = ["openai/gpt-5.5", "google/gemini-3.5-flash", "anthropic/claude-fable-5"]
        set_review_pool(monkeypatch, pool_roster(
            pool_seat("review-1", models[0]),
            pool_seat("review-2", models[1]),
            pool_seat("review-3", models[2], delivery="native"),
        ))

        windows = {"openai/gpt-5.5": 128_000, "google/gemini-3.5-flash": 256_000,
                   "anthropic/claude-fable-5": 1_000_000}
        monkeypatch.setattr(review, "reviewer_context_window", lambda model, **_kw: windows[model])
        captured = {}

        def fake_review(*_args, **kwargs):
            captured["prompt"] = kwargs["prompt"]
            captured["models"] = kwargs["row_plan"]["models"]
            return self._fake_result(
                '[{"item":"code_quality","verdict":"PASS","severity":"advisory","reason":"ok"}]',
                '[{"item":"code_quality","verdict":"PASS","severity":"advisory","reason":"ok"}]')

        monkeypatch.setattr(review, "_handle_multi_model_review", fake_review)

        assert review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir) is None
        assert captured["models"] == models
        assert 0 in capture_calls, "compact rung must call capture_staged_diff(unified=0)"
        assert ["git", "diff", "--cached", "-U0"] not in run_cmd_calls, run_cmd_calls
        assert compact_diff in captured["prompt"]

    def test_advisory_mode_downgrades_quorum_failure(self, review_ctx, monkeypatch):
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        monkeypatch.setattr(
            review,
            "_handle_multi_model_review",
            # two of the three seats time out: one responded seat is below the quorum of two
            lambda *args, **kwargs: self._fake_result("Error: timeout", "Error: timeout"),
        )
        result = review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir)
        assert result is None
        assert any(
            isinstance(w, str) and (
                "only 1 of 3 review models responded successfully" in w.lower()
                or "review enforcement=advisory" in w.lower())
            for w in ctx._review_advisory
        )

    def test_advisory_mode_keeps_preflight_as_warning(self, review_ctx, monkeypatch):
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="VERSION")
        monkeypatch.setattr(
            review,
            "_handle_multi_model_review",
            lambda *args, **kwargs: self._fake_result(
                '[{"item":"version_bump","verdict":"PASS","severity":"critical","reason":"ok"}]',
                '[{"item":"readme_changelog","verdict":"PASS","severity":"critical","reason":"ok"}]',
            ),
        )
        result = review._run_unified_review(ctx, "version update", repo_dir=ctx.repo_dir)
        assert result is None
        assert any(
            isinstance(w, str) and "preflight warning (it does not stop the commit)" in w.lower()
            for w in ctx._review_advisory
        )

    @pytest.mark.parametrize("item_id", _critical_triad_items())
    def test_advisory_downgrades_every_critical_item(self, item_id, review_ctx, monkeypatch):
        """NW-2 guardrail (58a52c4 class): a critical LLM finding for EVERY checklist
        item returns as the outcome, with no per-item exception.

        The 58a52c4 incident added ``_ALWAYS_BLOCKING_ITEMS = {version_bump,
        forgotten_touchpoints}`` so those items blocked even under owner-chosen
        advisory mode. The pre-existing advisory test only used item
        ``code_quality``, so the hardcode passed the suite. This item-agnostic
        parametrization fails the moment any single item is special-cased to
        block under advisory.
        """
        review, ctx = review_ctx
        self._mock_staged(monkeypatch, review, changed_files="x.py")
        monkeypatch.setattr(
            review,
            "_handle_multi_model_review",
            lambda *args, **kwargs: self._fake_result(
                f'[{{"item":"{item_id}","verdict":"FAIL","severity":"critical","reason":"broken"}}]',
                f'[{{"item":"{item_id}","verdict":"PASS","severity":"critical","reason":"looks ok to me"}}]',
            ),
        )
        result = review._run_unified_review(ctx, "test commit", repo_dir=ctx.repo_dir)
        assert result is None, (
            f"advisory mode must NOT block critical item {item_id!r}; "
            "a per-item always-block hardcode (58a52c4 class) would fail here"
        )

    @staticmethod
    def _index(monkeypatch, review, *rows, source='"""What the module is for."""\n', files=None):
        """The subject's index for a new-module case: the manifest with one ``[modules]`` row per path in ``rows``,
        ``source`` as every ``.py`` file, and ``files`` as given (a ``None`` value reads as absent)."""
        from ouroboros import commit_admission

        manifest = '[domains]\nD01 = "Core"\n\n[modules]\n' + "".join(f'"{row}" = "D01"\n' for row in rows)
        index = {"ouroboros/domains.toml": manifest, **(files or {})}
        show = lambda repo_dir, path: index[path] if path in index else source if path.endswith(".py") else None  # noqa: E731
        monkeypatch.setattr(review, "_git_show_staged", show)
        monkeypatch.setattr(commit_admission, "_head_text", show)  # HEAD's carriers equal the index's

    def test_new_module_without_its_map_row_reaches_the_review_through_run_unified_review(self, tmp_path, monkeypatch):
        """The new-module check fires through the real _run_unified_review caller.

        This proves the name-status conversion in _run_unified_review feeds
        _preflight_check correctly, so added files are detected.
        """
        review = _get_review_module()
        ctx = _make_ctx(tmp_path)
        # Simulate: new ouroboros module added + tests staged, its `[modules]` row absent from the manifest
        # name-status format: git emits "A\tpath" for added files
        self._mock_staged(
            monkeypatch, review,
            changed_files="ouroboros/new_module.py\ntests/test_new_module.py",
            name_status_files="A\touroboros/new_module.py\nA\ttests/test_new_module.py",
        )
        self._index(monkeypatch, review)
        monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **k: self._fake_result("[]", "[]"))
        result = review._run_unified_review(ctx, "add new module", repo_dir=ctx.repo_dir)
        # The preflight finds the row missing and returns it beside the review, never a refusal.
        assert result is None
        said = " ".join(w for w in ctx._review_advisory if isinstance(w, str))
        assert "PREFLIGHT_BLOCKED" in said and "no `[modules]` row" in said and "ouroboros/new_module.py" in said

    def test_rename_out_of_ouroboros_without_tests_passes(self):
        """Regression (#447): a rename/deletion of a .py file out of
        ouroboros/ without staged tests is no longer refused — the lexical
        tests-required predicate was removed (CHECKLISTS.md item 4 owns
        coverage semantically)."""
        review = _get_review_module()
        result = review._preflight_check(
            "move module out of ouroboros",
            "D  ouroboros/old.py\nR  docs/old.py",  # src deleted, dest not in ouroboros/
            "/tmp",
        )
        assert result is None

    def test_rename_into_ouroboros_owes_its_map_row(self, monkeypatch):
        """Renaming a .py file INTO ouroboros/ without its `[modules]` row triggers the new-module check."""
        review = _get_review_module()
        self._index(monkeypatch, review)
        # Destination becomes "A ouroboros/new_module.py" → triggers new-module check
        result = review._preflight_check(
            "move module into ouroboros",
            "D  docs/old_module.py\nA  ouroboros/new_module.py\nM  tests/test_new.py",
            "/tmp",
        )
        assert result is not None
        assert "PREFLIGHT_BLOCKED" in result
        assert "no `[modules]` row" in result and "ouroboros/new_module.py" in result

    def test_rename_into_ouroboros_with_its_row_passes_and_a_staged_book_never_stands_in(self, monkeypatch):
        """Renaming a .py file into ouroboros/ with its `[modules]` row and a docstring passes; a staged
        ARCHITECTURE.md is neither demanded nor a substitute for the row (BIBLE P3: no mandatory touch).

        ARCHITECTURE.md is a version carrier: the version-neutral index lane reads
        the staged carrier to compare its span with HEAD, so the lexical case
        supplies an index and a HEAD of its own (an unreadable one is honest unavailable evidence).
        """
        review = _get_review_module()
        staged = "D  docs/old_module.py\nA  ouroboros/new_module.py\nM  tests/test_new.py"
        book = {"docs/ARCHITECTURE.md": "# Ouroboros v3.24.0\n"}
        self._index(monkeypatch, review, "ouroboros/new_module.py", files=book)
        assert review._preflight_check("move module into ouroboros", staged, "/tmp") is None
        assert review._preflight_check("move module into ouroboros", staged + "\nM  docs/ARCHITECTURE.md", "/tmp") is None
        self._index(monkeypatch, review, files=book)
        blocked = review._preflight_check("move module into ouroboros", staged + "\nM  docs/ARCHITECTURE.md", "/tmp")
        assert blocked and "no `[modules]` row" in blocked

    def test_rename_lines_parsed_correctly_by_preflight(self, tmp_path, monkeypatch):
        """Rename entries (R100\told\tnew) use the destination path for preflight checks."""
        review = _get_review_module()
        # Direct unit test of _preflight_check with a rename line
        # Renamed VERSION to VERSIONX — preflight should not care (it's not "VERSION")
        result = review._preflight_check(
            "rename version file",
            "R  VERSIONX",
            "/tmp",
        )
        # No version-ref in commit message, so no preflight block expected
        assert result is None

    @staticmethod
    def _mock_indexed_release(monkeypatch, review, *, readme: bool, version: str = "3.24.0"):
        """Give the name-status checks an index of their own.

        ``_preflight_check`` reads its release carriers out of the real Git
        index, and an index it cannot read is honestly reported as unavailable
        evidence. These cases pin the lexical name-status handling, so they
        supply the indexed carriers instead of leaving admission to fail on a
        directory that is not a repository.
        """
        indexed = {"VERSION": f"{version}\n"}
        if readme:
            indexed["README.md"] = (
                f"[![Version {version}](https://img.shields.io/badge/version-{version}-green.svg)]\n"
                f"| {version} | release |\n"
            )
        monkeypatch.setattr(review, "_git_show_staged", lambda repo_dir, path: indexed.get(path))

    def test_rename_of_readme_counts_as_present(self, tmp_path, monkeypatch):
        """If README.md appears as a rename destination, preflight sees it as staged."""
        review = _get_review_module()
        self._mock_indexed_release(monkeypatch, review, readme=True)
        # Simulate: VERSION staged + README.md arrived via rename
        result = review._preflight_check(
            "v1.0.0: rename readme",
            "M  VERSION\nR  README.md",
            tmp_path,
        )
        # Both VERSION and README.md present → no check 1 block
        # No ouroboros .py → no check 3 block
        assert result is None

    def test_copied_module_without_its_map_row_blocked(self, monkeypatch):
        """Copied .py file in ouroboros/ (status C) triggers the new-module preflight."""
        review = _get_review_module()
        self._index(monkeypatch, review)
        # C status means a new file that was copied from somewhere else — still a new module
        result = review._preflight_check(
            "add copied module",
            "C  ouroboros/new_copy.py\nM  tests/test_new_copy.py",
            "/tmp",
        )
        assert result is not None
        assert "PREFLIGHT_BLOCKED" in result
        assert "no `[modules]` row" in result and "ouroboros/new_copy.py" in result

    def test_copied_module_with_its_row_passes(self, monkeypatch):
        """Copied .py file in ouroboros/ with its `[modules]` row and a docstring → passes."""
        review = _get_review_module()
        self._index(monkeypatch, review, "ouroboros/new_copy.py")
        result = review._preflight_check(
            "add copied module",
            "C  ouroboros/new_copy.py\nM  tests/test_new_copy.py",
            "/tmp",
        )
        assert result is None

    def test_logic_change_with_deleted_test_passes(self):
        """Regression (#447): a modified logic file plus a deleted test file
        is no longer refused for missing tests — the lexical tests-required
        predicate was removed."""
        review = _get_review_module()
        result = review._preflight_check(
            "refactor module",
            "M  ouroboros/some_module.py\nD  tests/test_old.py",
            "/tmp",
        )
        assert result is None

    def test_deleted_logic_file_without_tests_passes(self):
        """Regression (#447): a deletion-only diff in ouroboros/ without
        staged tests is no longer refused (removed tests-required predicate)."""
        review = _get_review_module()
        result = review._preflight_check(
            "remove old module",
            "D  ouroboros/old_module.py",
            "/tmp",
        )
        assert result is None

    def test_a_deleted_manifest_gives_the_new_module_no_row(self, monkeypatch):
        """A manifest the same change deletes holds no row: the subject's index is read, never the name-status line."""
        review = _get_review_module()
        self._index(monkeypatch, review, files={"ouroboros/domains.toml": None})
        result = review._preflight_check(
            "add new module",
            "A  ouroboros/new_module.py\nM  tests/test_new.py\nD  ouroboros/domains.toml",
            "/tmp",
        )
        assert result is not None
        assert "PREFLIGHT_BLOCKED" in result
        assert "no `[modules]` row" in result

    def test_an_index_that_cannot_be_read_is_unavailable_evidence_for_the_new_module_check(self, tmp_path):
        """A folder that is no repository answers nothing about the row: unavailable, never a pass or a defect."""
        from ouroboros.commit_admission import preflight_evidence_unavailable

        review = _get_review_module()
        result = review._preflight_check("add new module", "A  ouroboros/new_module.py", tmp_path)
        assert result is not None and "PREFLIGHT_UNAVAILABLE" in result and "ouroboros/domains.toml" in result
        assert preflight_evidence_unavailable(result)

    def test_deleted_readme_does_not_satisfy_check1(self, tmp_path, monkeypatch):
        """Deleting README.md while VERSION is staged triggers check 1."""
        review = _get_review_module()
        self._mock_indexed_release(monkeypatch, review, readme=False)
        result = review._preflight_check(
            "v1.0.0: bump version",
            "M  VERSION\nD  README.md",
            tmp_path,
        )
        assert result is not None
        assert "Missing from staged: README.md" in result
        # The deleted README is also the release source the carrier checks need,
        # so its absence is reported as unavailable evidence beside the finding
        # rather than collapsing the two into one candidate defect.
        assert "PREFLIGHT_UNAVAILABLE" in result

    def test_copied_module_triggers_via_run_unified_review(self, tmp_path, monkeypatch):
        """The new-module check fires for C-status copy via _run_unified_review, but source NOT treated as deleted."""
        review = _get_review_module()
        ctx = _make_ctx(tmp_path)
        # Copy from ouroboros/base.py to ouroboros/new_copy.py.
        # The source (ouroboros/base.py) is unchanged — only the destination is new.
        # Its `[modules]` row is absent → the new-module check should fire.
        self._mock_staged(
            monkeypatch, review,
            changed_files="ouroboros/new_copy.py\ntests/test_new_copy.py",
            name_status_files="C100\touroboros/base.py\touroboros/new_copy.py\nA\ttests/test_new_copy.py",
        )
        self._index(monkeypatch, review, "ouroboros/base.py")
        monkeypatch.setattr(review, "_handle_multi_model_review", lambda *a, **k: self._fake_result("[]", "[]"))
        result = review._run_unified_review(ctx, "add copied module", repo_dir=ctx.repo_dir)
        assert result is None
        said = " ".join(w for w in ctx._review_advisory if isinstance(w, str))
        assert "PREFLIGHT_BLOCKED" in said and "no `[modules]` row" in said and "ouroboros/new_copy.py" in said

    # ``test_copy_source_not_treated_as_deletion`` was removed with the
    # tests-required preflight heuristic (#447): a false D entry for a copy
    # source no longer has any observable preflight effect to pin.


# --- the triad call site's pack exclusions (review economics, D-06a) ----------


def _mock_triad_gates(review, monkeypatch, *, changed=("uv.lock", "VERSION")):
    """Deterministic gates around the touched-pack seam of _prepare_unified_review."""
    name_status = "\n".join(f"M\t{p}" for p in changed)
    name_only = "\n".join(changed)

    def _run_cmd(cmd, cwd=None):
        cmd = list(cmd)
        if cmd[:5] == ["git", "diff", "--cached", "--name-status"]:
            return name_status
        if cmd[:4] == ["git", "diff", "--cached", "--name-only"]:
            return name_only
        if cmd[:3] == ["git", "diff", "--cached"]:
            return "diff --cached"
        return ""

    monkeypatch.setattr(review, "run_cmd", _run_cmd)
    import ouroboros.tools.review_binary_context as _rbc
    monkeypatch.setattr(_rbc, "capture_staged_diff", lambda _repo, *, unified=3: "diff --cached")
    monkeypatch.setattr(review, "_preflight_check", lambda *a, **k: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "## checklist")
    monkeypatch.setattr(review, "load_governance_doc", lambda repo, rel, **k: f"{rel} PREFIX TEXT")
    captured = {}

    def _fake_review(*_a, **kw):
        captured["prompt"] = kw["prompt"]
        return json.dumps({"results": [{
            "model": "m", "verdict": "PASS", "tokens_in": 1, "tokens_out": 1, "cost_estimate": 0.0,
            "text": '[{"item":"x","verdict":"PASS","severity":"advisory","reason":"ok"}]',
        }]})

    monkeypatch.setattr(review, "_handle_multi_model_review", _fake_review)
    return captured


def test_triad_pack_exclusions_reach_the_pack_and_the_prompt(review_ctx, monkeypatch):
    """The call site computes the two disclosed exclusion classes from the
    touched paths and the SAME prefix texts it inlines, hands them to the
    touched pack through the advisory seam's ``exclude_paths`` shape, and
    appends the disclosure note AFTER the builder's OMISSION NOTE.

    Since the governance tiers landed, the prefix texts are exactly what the
    packet inlined IN FULL (`governance_context.inline_whole_documents`): a book
    delivered as navigation is not a duplicate of anything, so a touched chapter
    keeps its full text in the pack. Here the change touches nothing governance
    activates, so there is nothing to deduplicate."""
    review, ctx = review_ctx
    captured = _mock_triad_gates(review, monkeypatch)
    seen = {}

    def _exclusions(repo_dir, paths, *, prefix_texts, files):
        seen["paths"] = list(paths)
        seen["prefix_texts"] = dict(prefix_texts)
        return {"uv.lock"}, "PACK-EXCLUSION-NOTE-SENTINEL"

    def _pack(repo_dir, paths, **kw):  # one entry per path: the call site joins them in order
        seen["exclude_paths"] = kw.get("exclude_paths")
        [path] = paths
        return {"uv.lock": ("### uv.lock\n\n*(omitted — withheld)*\n", ["uv.lock"]),
                "VERSION": ("### VERSION\n```\n1.0.1\n```\n", [])}[path]

    monkeypatch.setattr(review, "triad_pack_exclusions", _exclusions)
    monkeypatch.setattr(review, "build_touched_file_pack", _pack)

    review._run_unified_review(ctx, "release: 1.0.1", repo_dir=ctx.repo_dir)

    assert seen["paths"] == ["uv.lock", "VERSION"]
    assert seen["prefix_texts"] == {}
    assert seen["exclude_paths"] == {"uv.lock"}
    prompt = captured["prompt"]
    omission = prompt.index("⚠️ OMISSION NOTE: 1 file(s) omitted from direct context: uv.lock")
    assert prompt.index("PACK-EXCLUSION-NOTE-SENTINEL") > omission
    assert prompt.index("## Staged diff") > prompt.index("PACK-EXCLUSION-NOTE-SENTINEL")


def test_the_prepared_packet_carries_the_governance_disclosure_record(review_ctx, monkeypatch):
    """What the packet inlined and what it delivered as navigation is recorded
    on the prepared packet, so the durable prompt record and the packet rows'
    actor records can disclose it (BIBLE P1)."""
    review, ctx = review_ctx
    _mock_triad_gates(review, monkeypatch, changed=("web/modules/chat.js",))

    prepared, early, exited = review._prepare_unified_review(ctx, "ui: chat")

    assert not exited and early is None
    manifest = prepared["governance_manifest"]
    assert manifest and all(
        set(row) == {"path", "tier", "disposition", "chars", "reason"} for row in manifest)
    assert {row["tier"] for row in manifest} <= {1, 2, 3}
    plan = prepared["row_plan"]
    assert prepared["governance_packet_slots"] == [
        slot for slot, retrieves in zip(plan["slot_ids"], plan["retrieves"]) if not retrieves]
    assert ctx._last_triad_governance_manifest == manifest


def test_a_document_the_packet_inlines_is_the_duplicate_the_pack_withholds(review_ctx, monkeypatch):
    """The dedup seam receives the exact text of each document the packet
    inlined in full, so a touched DESIGN.md on a `web/` change is withheld from
    the touched pack instead of travelling twice."""
    review, ctx = review_ctx
    _mock_triad_gates(review, monkeypatch, changed=("web/modules/chat.js", "docs/DESIGN.md"))
    design = "# Design\n\nThe design system.\n"
    (ctx.repo_dir / "docs").mkdir(parents=True, exist_ok=True)
    (ctx.repo_dir / "docs" / "DESIGN.md").write_text(design, encoding="utf-8")
    seen = {}

    def _exclusions(repo_dir, paths, *, prefix_texts, files):
        seen["prefix_texts"] = dict(prefix_texts)
        return set(), ""

    monkeypatch.setattr(review, "triad_pack_exclusions", _exclusions)
    monkeypatch.setattr(review, "build_touched_file_pack", lambda *a, **k: ("(pack)", []))

    review._run_unified_review(ctx, "ui: chat", repo_dir=ctx.repo_dir)

    assert seen["prefix_texts"] == {"docs/DESIGN.md": design}


def test_a_managed_subject_keeps_every_full_text(review_ctx, monkeypatch):
    """A managed resolution's reviewed delta is M0→staged, not HEAD→staged, so
    the call site never computes the cut for it: the pack receives no
    ``exclude_paths`` and no exclusion note is appended."""
    from types import SimpleNamespace

    review, ctx = review_ctx
    captured = _mock_triad_gates(review, monkeypatch)
    import ouroboros.tools.review_subject as _subject
    fake_subject = SimpleNamespace(
        render_prompt_diff=lambda unified=3: "diff --managed", touched_paths=lambda: ["uv.lock"],
        m0_tree="", staged_tree="", name_status=[("M", "uv.lock")], diff="diff --managed",
        header=lambda body_rendered=True: "### Managed-update resolution subject (M0→S)",
    )
    monkeypatch.setattr(_subject, "managed_review_subject", lambda ctx_, repo: fake_subject)
    monkeypatch.setattr(review, "triad_pack_exclusions",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("no cut on a managed subject")))
    seen = {}

    def _pack(repo_dir, paths, **kw):
        seen["exclude_paths"] = kw.get("exclude_paths")
        seen["represent_binary"] = kw.get("represent_binary")
        return "### uv.lock\n```\nfull text\n```\n", []

    monkeypatch.setattr(review, "build_touched_file_pack", _pack)

    review._run_unified_review(ctx, "managed update", repo_dir=ctx.repo_dir)

    assert seen["exclude_paths"] == set() and seen["represent_binary"] is True
    assert "PACK EXCLUSION NOTE" not in captured["prompt"]
    assert "full text" in captured["prompt"]

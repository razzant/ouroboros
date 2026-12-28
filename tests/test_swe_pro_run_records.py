"""Inert Pro fixtures: no provider, container, dataset, or official evaluator."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.benchmarks.swe_bench_pro import grade_pro, run_records as records
from devtools.benchmarks.swe_bench_pro.e1v2 import build_predictions, run_pro
from tests._swe_pro_fixtures import record_answer, record_capture


PATCH = "diff --git a/example.txt b/example.txt\r\n"
MODEL = "synthetic-model"


def test_resume_checks_every_completed_row_and_preserves_retries(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a", "b"])
    record_answer(folder, "a", PATCH)
    first = records.attempt_id(tmp_path / "a")
    record_answer(folder, "a", PATCH + "new")
    old, = (tmp_path / "a").glob(f"attempt_{first}-*")
    assert (old / "patch.diff").read_bytes() == PATCH.encode()
    assert folder.rows["a"]["details"]["earlier_attempts"] == 1
    resumed = records.RunFolder(tmp_path, folder.configuration)
    assert resumed.open({"a": "synthetic-base"}) == {"a"}
    assert resumed.predictions["a"]["model_patch"] == PATCH + "new"
    with pytest.raises(records.ResultsFromAnotherRun, match="another_configuration"):
        records.RunFolder(tmp_path, {"model_label": "other-model"}).open({"b": "synthetic-base"})
    (tmp_path / records.CONFIGURATION).unlink()
    with pytest.raises(records.ResultsFromAnotherRun, match="unbound_run_configuration"):
        resumed.open({"b": "synthetic-base"})


def test_resume_keeps_a_genuine_no_patch_and_solves_a_provider_cut_again(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["none", "errors", "provider"])
    record_answer(folder, "none", "")
    record_answer(folder, "errors", "", api_errors=records.TRANSIENT_API_ERRORS)
    record_answer(folder, "provider", "", provider_failure="provider_unavailable")
    assert [(r["status"], r["reason_code"]) for r in folder.rows.values()] == [
        ("empty_patch", "no_patch"), ("empty_patch", "provider_errors"), ("empty_patch", "provider_failure")]
    assert [records.genuine_no_patch(row) for row in folder.rows.values()] == [True, False, False]
    bases = dict.fromkeys(folder.rows, "synthetic-base")
    resumed = records.RunFolder(tmp_path, folder.configuration)
    assert resumed.open(bases) == {"none"} and not resumed.predictions
    score = records.raw_score(folder.rows, {}, {})
    assert (score["assigned"], score["no_patch"], score["ended_by_provider_failure"]) == (3, 3, 1)
    assert score["headline_raw_pass_at_1_pct"] == 0.0
    (tmp_path / "none/patch.diff").write_text(PATCH)
    with pytest.raises(records.ResultsFromAnotherRun, match="patch_changed_since_capture"):
        resumed.open(bases)


def test_build_predictions_uses_recorded_label_and_full_subset(tmp_path, monkeypatch):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a", "b"], ["b"])
    record_answer(folder, "a", PATCH)
    order = tmp_path / "order.csv"
    order.write_text("idx,instance_id\n1,a\n2,b\n")
    monkeypatch.setattr(build_predictions, "FULL", tmp_path)
    monkeypatch.setattr(build_predictions, "CSV", order)
    out = tmp_path / "selected.jsonl"
    argv = ["build_predictions.py", "--start", "1", "--end", "2", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv + ["--model-name", "other-model"])
    assert build_predictions.main() == 2 and not out.exists()
    monkeypatch.setattr(sys, "argv", argv)
    assert build_predictions.main() == 0
    assert records.read_rows(out) == [{"instance_id": "a", "model_name_or_path": MODEL, "model_patch": PATCH}]
    assert set(records.read_ledger(out.with_name(out.name + ".ledger.jsonl"))) == {"a", "b"}


def test_capture_companions_follow_predictions_out_of_the_run(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    predictions.touch()
    sidecar = tmp_path / "predictions.jsonl.ledger.jsonl"
    records.write_rows(sidecar, [records.unanswered_row("a")])
    for suffix in (".run_manifest.json", ".errors.jsonl"):
        (tmp_path / (predictions.name + suffix)).touch()
    assert set(grade_pro.load_assigned([], predictions)) == {"a"}
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.reset(["a", "b"])
    folder.assign(["a", "b"])
    assert set(grade_pro.load_assigned([], predictions)) == {"a", "b"}
    archive, = tmp_path.glob("reset_results-*")
    assert {p.name for p in archive.iterdir()} == {
        "predictions.jsonl", sidecar.name, "predictions.jsonl.run_manifest.json", "predictions.jsonl.errors.jsonl"}


def test_grading_requires_an_explicit_choice_between_two_ledgers(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    capture, run = tmp_path / "predictions.jsonl.ledger.jsonl", tmp_path / records.LEDGER
    records.write_rows(capture, [records.unanswered_row("a")])
    records.write_rows(run, [records.unanswered_row(i) for i in ("a", "b")])
    with pytest.raises(ValueError, match="--ledger"):
        grade_pro.load_assigned([], predictions)
    assert set(grade_pro.load_assigned([str(capture)], predictions)) == {"a"}
    assert set(grade_pro.load_assigned([str(run)], predictions)) == {"a", "b"}
    with pytest.raises(ValueError, match="no ledger"):
        grade_pro.load_assigned([str(tmp_path / "missing")], predictions)


def test_reset_archives_old_cohort_and_leaves_no_reusable_answers(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["selected", "old_only"])
    for iid in folder.rows:
        record_answer(folder, iid, PATCH)
    old_predictions = (tmp_path / "predictions.jsonl").read_bytes()
    (tmp_path / "done_idx").mkdir()
    for name in ("done_idx/1.json", "timeline_all.jsonl", "auto_summary.json", "auto_run_manifest.json"):
        (tmp_path / name).write_text(name, encoding="utf-8")
    folder.reset([])  # the scope of reset is the old cohort, not the current selection
    folder.assign(["selected", "new"])
    assert records.read_rows(tmp_path / "predictions.jsonl") == []
    assert set(folder.rows) == {"selected", "new"}
    assert folder.open({"selected": "synthetic-base"}) == set()
    assert folder.rows["selected"]["status"] == "not_attempted"
    old, = tmp_path.glob("reset_results-*")
    assert (old / "predictions.jsonl").read_bytes() == old_predictions
    assert (old / "selected/patch.diff").read_bytes() == PATCH.encode()
    for name in ("done_idx/1.json", "timeline_all.jsonl", "auto_summary.json", "auto_run_manifest.json"):
        assert (old / name).read_text(encoding="utf-8") == name and not (tmp_path / name).exists()


def test_interrupted_capture_must_match_pending_ledger_attempt(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a"])
    folder.begin("a", "synthetic-base")
    task = tmp_path / "a"
    (task / "patch.diff").write_bytes(PATCH.encode())
    records.write_json(task / records.CAPTURE, {"attempt_id": records.attempt_id(task), **records.patch_digest(PATCH)})
    assert folder.open({"a": "synthetic-base"}) == {"a"}
    folder.rows["a"]["details"]["attempt_id"] = "0" * 32
    folder.write()
    with pytest.raises(records.ResultsFromAnotherRun, match="unbound_resumable_attempt"):
        folder.open({"a": "synthetic-base"})


def test_assignment_binds_before_solve_and_unchanged_reopen_reads_binding_once(tmp_path, monkeypatch):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a", "b"])
    assert (tmp_path / records.CONFIGURATION).is_file() and not (tmp_path / "a").exists()
    with pytest.raises(records.ResultsFromAnotherRun, match="another_configuration"):
        records.RunFolder(tmp_path, {"model_label": "different"}).open({})
    record_answer(folder, "a", PATCH)
    record_answer(folder, "b", PATCH)

    reads = []
    original = Path.read_text

    def read_config(path, *args, **kwargs):
        if path.name == records.CONFIGURATION:
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_config)
    same = records.RunFolder(tmp_path, folder.configuration)
    with monkeypatch.context() as no_write:
        no_write.setattr(records, "write_rows", lambda *a: pytest.fail("unchanged assignment wrote projections"))
        assert same.open({"a": "synthetic-base", "b": "synthetic-base"}) == {"a", "b"}
        same.assign(["a", "b"])
    assert reads == [tmp_path / records.CONFIGURATION]
    predictions_path = tmp_path / "predictions.jsonl"
    before = predictions_path.read_bytes()
    predictions_path.unlink()
    same.assign(["a", "b"])
    assert predictions_path.read_bytes() == before
    (tmp_path / records.CONFIGURATION).unlink()
    with pytest.raises(records.ResultsFromAnotherRun, match="unbound_run_configuration"):
        records.RunFolder(tmp_path, {"model_label": "different"}).open({})


def test_interrupted_empty_capture_requires_capture_file_and_genuine_outcome(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    ids = ["empty", "provider", "missing"]
    folder.assign(ids)
    captures = {iid: record_capture(folder, iid, "") for iid in ids}
    (captures["missing"] / "patch.diff").unlink()
    result = {"n_events": 2}

    def evidence(iid):
        return {**result, "task": {"provider_failure": "provider_timeout" if iid == "provider" else ""}}

    reopened = records.RunFolder(tmp_path, folder.configuration)
    assert reopened.open(dict.fromkeys(ids, "synthetic-base"), empty_result=evidence) == {"empty"}
    reopened.finish("empty", evidence("empty"))
    assert records.genuine_no_patch(reopened.rows["empty"])
    assert reopened.rows["empty"]["details"]["earlier_attempts"] == 0


def test_grade_round_trip_checks_attempts_partial_and_refuses_relabel(tmp_path, monkeypatch, capsys):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a", "b", "c", "d", "e"], ["d"])
    record_answer(folder, "a", PATCH)
    record_answer(folder, "a", PATCH, provider_failure="provider_timeout")
    for iid in ("b", "c"):
        record_answer(folder, iid, PATCH + iid)
    eval_repo = tmp_path / "eval"
    (eval_repo / "helper_code").mkdir(parents=True)
    records.write_rows(eval_repo / "helper_code/sweap_eval_full_v2.jsonl", [
        {"instance_id": iid, "FAIL_TO_PASS": ["new"], "PASS_TO_PASS": ["old"]} for iid in "abcde"])
    out = tmp_path / "grade"
    old = out / "c/ours_output.json"
    old.parent.mkdir(parents=True)
    stale = json.dumps({"tests": [{"name": t, "status": "PASSED"} for t in ("new", "old")]})
    old.write_text(stale)
    calls = []

    def evaluator(cmd, **kw):
        assert cmd[1] == "swe_bench_pro_eval.py" and kw["cwd"] == str(eval_repo)
        attempt = Path(cmd[cmd.index("--output_dir") + 1])
        assert old.is_file() and not (attempt / "c/ours_output.json").exists()
        calls.append(cmd)
        if len(calls) > 1:
            raise OSError("synthetic evaluator unavailable")
        for iid, pairs in {"a": [("new", "PASSED"), ("old", "PASSED")], "b": [("new", "FAILED")]}.items():
            path = attempt / iid / "ours_output.json"
            path.parent.mkdir(exist_ok=True)
            path.write_text(json.dumps({"tests": [{"name": name, "status": status} for name, status in pairs]}))
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(grade_pro.subprocess, "run", evaluator)
    argv = ["grade_pro.py", "--predictions", str(tmp_path / "predictions.jsonl"), "--out-dir", str(out),
            "--eval-repo", str(eval_repo), "--csv", str(tmp_path / "no-baseline.csv")]
    monkeypatch.setattr(sys, "argv", argv)
    assert grade_pro.main() == 0 and len(calls) == 1
    assert old.read_text() == stale
    summary = json.loads((out / "grade_summary.json").read_text())
    assert (summary["assigned"], summary["solved"], summary["raw_assigned_pct"], summary["headline_raw_pass_at_1_pct"]) == (5, 1, 20.0, None)
    assert summary["passed_after_provider_failure"] == 1
    assert [r["reason"] for r in summary["verdicts"]] == ["", "partial_official_output", "no_official_output"]

    first_output = Path(summary["verdicts"][0]["official_output"])
    first_bytes = first_output.read_bytes()
    grades = out / grade_pro.GRADED_PATCHES
    receipts = grades.read_bytes()
    capsys.readouterr()
    assert grade_pro.main() == 0 and len(calls) == 2  # same patch, no new official output
    retried = json.loads((out / "grade_summary.json").read_text())
    assert retried["solved"] == 0 and retried["ungraded"] == 3
    assert retried["assigned"] == 5 and retried["raw_assigned_pct"] is None
    assert retried["pass_over_submitted_pct"] is retried["diagnostic_pass_over_graded_pct"] is None
    assert retried["evaluator_status"] == "start_failed"
    assert "5 assigned" in capsys.readouterr().out
    assert retried["verdicts"][0]["reason"] == "no_official_output"
    assert first_output.read_bytes() == first_bytes
    assert any(p.read_bytes() == receipts for p in out.glob("grade_attempt-*/previous_graded_patches.json"))
    grades.write_bytes(receipts)  # explicitly select the old receipt
    first_output.write_bytes(first_bytes + b"\n")
    monkeypatch.setattr(sys, "argv", argv + ["--skip-run"])
    assert grade_pro.main() == 0 and len(calls) == 2
    summary = json.loads((out / "grade_summary.json").read_text())
    assert summary["verdicts"][0]["reason"] == "unbound_official_output"
    preds = records.read_rows(tmp_path / "predictions.jsonl")
    preds[0]["model_name_or_path"] = "other-model"
    records.write_rows(tmp_path / "predictions.jsonl", preds)
    assert grade_pro.main() == 2 and len(calls) == 2
    # A blank prediction is still a task: one the ledger never assigned cannot vanish from the denominator.
    records.write_rows(tmp_path / "predictions.jsonl", [{"instance_id": "z", "model_patch": ""}])
    assert grade_pro.main() == 2 and len(calls) == 2


@pytest.mark.parametrize("statuses, expected", [
    (("PASSED", "PASSED"), ("pass", "")),
    (("FAILED", "FAILED"), ("fail", "")),
    (("PASSED", "FAILED"), ("ungraded", "conflicting_test_statuses")),
    (("FAILED", "PASSED"), ("ungraded", "conflicting_test_statuses")),
])
def test_duplicate_test_outcomes_are_order_independent(tmp_path, statuses, expected):
    path = tmp_path / "output.json"
    records.write_json(path, {"tests": [{"name": "example", "status": s} for s in statuses]})
    assert grade_pro.instance_verdict(path, {"FAIL_TO_PASS": ["example"]})[:2] == expected


def test_only_required_test_conflicts_affect_the_verdict(tmp_path):
    path = tmp_path / "output.json"
    required = "test_例"
    output = {"tests": [{"name": required, "status": "PASSED"},
                        {"name": "extra", "status": "PASSED"},
                        {"name": "extra", "status": "FAILED"}]}
    path.write_text(json.dumps(output, ensure_ascii=False), encoding="utf-8")
    assert grade_pro.instance_verdict(path, {"PASS_TO_PASS": [required]}) == ("pass", "", "1/0/1")


def test_grade_joins_utf8_sample_and_output_with_literal_line_separator(tmp_path):
    iid = "instance_пример"
    required = "test_例\u2028second_part"
    raw_sample = tmp_path / "sample.jsonl"
    payload = json.dumps({"instance_id": iid, "FAIL_TO_PASS": [required]}, ensure_ascii=False)
    raw_sample.write_bytes(b'\r\n{invalid}\r\n' + payload.encode("utf-8") + b"\r\n")
    output = tmp_path / "ours_output.json"
    output.write_text(json.dumps({"tests": [{"name": required, "status": "PASSED"}]},
                                 ensure_ascii=False), encoding="utf-8")

    row = grade_pro.raw_sample_index(raw_sample).get(records.norm(iid))
    assert grade_pro.instance_verdict(output, row) == ("pass", "", "1/0/1")


def test_assigned_score_does_not_invent_pass_at_1_for_capture():
    assigned = {"a": {"status": "completed", "details": {"patch": {"sha256": "hash"},
                                                         "source": "prepared_workspace_capture"}}}
    score = records.raw_score(assigned, {"a": "pass"}, {"a": "hash"})
    assert score["raw_assigned_pct"] == 100
    assert score["retried"] is score["headline_raw_pass_at_1_pct"] is None
    assert score["retry_history_unknown"] == 1


@pytest.mark.parametrize("iid", ["a", "instance_a"])
def test_grader_binds_either_instance_spelling_and_refuses_alias_duplicates(tmp_path, monkeypatch, capsys, iid):
    other = "instance_a" if iid == "a" else "a"
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign([iid])
    record_answer(folder, iid, PATCH)
    with pytest.raises(records.ResultsFromAnotherRun, match="assignment_id_alias"):
        records.RunFolder(tmp_path, folder.configuration).open({other: "synthetic-base"})
    eval_repo = tmp_path / "eval"
    (eval_repo / "helper_code").mkdir(parents=True)
    records.write_rows(eval_repo / "helper_code/sweap_eval_full_v2.jsonl", [
        {"instance_id": "instance_a", "FAIL_TO_PASS": ["required"]}])
    calls = []

    def evaluator(cmd, **kwargs):
        pairs = json.loads(Path(cmd[cmd.index("--patch_path") + 1]).read_text(encoding="utf-8"))
        calls.append(pairs)
        assert [row["instance_id"] for row in pairs] == ["instance_a"]
        dest = Path(cmd[cmd.index("--output_dir") + 1]) / "instance_a/ours_output.json"
        dest.parent.mkdir()
        records.write_json(dest, {"tests": [{"name": "required", "status": "PASSED"}]})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(grade_pro.subprocess, "run", evaluator)
    predictions = tmp_path / "predictions.jsonl"
    rows = records.read_rows(predictions)
    # The grader accepts aliases even when the ledger used the other spelling.
    records.write_rows(predictions, [{**rows[0], "instance_id": other}])
    out = tmp_path / "grade"
    baseline = tmp_path / "baseline.csv"
    baseline.write_text(f"instance_id,verdict\n{other},BASELINE\n", encoding="utf-8")
    argv = ["grade_pro.py", "--predictions", str(predictions), "--out-dir", str(out),
            "--eval-repo", str(eval_repo), "--csv", str(baseline)]
    monkeypatch.setattr(sys, "argv", argv)
    assert grade_pro.main() == 0 and len(calls) == 1
    monkeypatch.setattr(sys, "argv", [*argv, "--skip-run"])
    assert grade_pro.main() == 0 and len(calls) == 1
    summary = json.loads((out / "grade_summary.json").read_text(encoding="utf-8"))
    assert summary["assigned"] == summary["solved"] == 1
    assert summary["verdicts"][0]["instance_id"] == other

    grades = out / grade_pro.GRADED_PATCHES
    if other == "instance_a":  # older same-spelling receipts omitted the evaluator's spelling
        legacy = json.loads(grades.read_bytes())
        legacy["ours"][other].pop("evaluation_instance_id", None)
        records.write_json(grades, legacy)
    # Re-spelling the same prediction leaves the confirmed grade and CSV comparison intact.
    records.write_rows(predictions, rows)
    capsys.readouterr()
    assert grade_pro.main() == 0 and len(calls) == 1
    assert "BASELINE" in capsys.readouterr().out
    respelled = json.loads((out / "grade_summary.json").read_text(encoding="utf-8"))
    assert respelled["verdicts"][0]["instance_id"] == iid
    assert respelled["verdicts"][0]["official_output"] == summary["verdicts"][0]["official_output"]
    assert respelled["solved"] == 1

    original = grades.read_bytes()
    receipt = json.loads(original)["ours"][other]
    for field in ("attempt_id", "patch_sha256", "model_name_or_path", "output_sha256"):
        records.write_json(grades, {"ours": {other: {**receipt, field: "mismatch"}}})
        assert grade_pro.main() == 0 and len(calls) == 1
        mismatched = json.loads((out / "grade_summary.json").read_text(encoding="utf-8"))
        assert mismatched["verdicts"][0]["reason"] == "unbound_official_output"
    for conflict in (iid, other):  # equivalent spellings and repeated literal JSON keys
        grades.write_text('{"ours": {' + ','.join(f'{json.dumps(k)}:{json.dumps(receipt)}'
                                                  for k in (other, conflict)) + '}}', encoding="utf-8")
        assert grade_pro.main() == 2 and len(calls) == 1
        assert not (out / "grade_summary.json").exists()
    grades.write_bytes(original)

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    # A regrade of the same patch under its other spelling supersedes the previous receipt too.
    records.write_rows(predictions, rows)
    with monkeypatch.context() as patch:
        patch.setattr(sys, "argv", argv)
        patch.setattr(grade_pro.subprocess, "run", interrupt)
        with pytest.raises(KeyboardInterrupt):
            grade_pro.main()
    assert not (out / "grade_summary.json").exists()
    records.write_rows(predictions, [{**rows[0], "instance_id": other}])
    assert grade_pro.main() == 0 and json.loads((out / "grade_summary.json").read_text())["ungraded"] == 1
    with monkeypatch.context() as patch:
        patch.setattr(grade_pro, "raw_sample_index", interrupt)
        with pytest.raises(KeyboardInterrupt):
            grade_pro.main()
    assert not (out / "grade_summary.json").exists()
    records.write_rows(predictions, [rows[0], {**rows[0], "instance_id": other}])
    assert grade_pro.main() == 2 and len(calls) == 1
    records.write_rows(predictions, rows)
    alias_shard = tmp_path / "other-ledger.jsonl"
    records.write_rows(alias_shard, [records.unanswered_row(other)])
    monkeypatch.setattr(sys, "argv", [*argv, "--ledger", str(tmp_path / records.LEDGER), "--ledger", str(alias_shard)])
    assert grade_pro.main() == 2 and len(calls) == 1


def test_ungraded_patch_is_not_a_measured_zero_but_a_recorded_empty_answer_is(tmp_path):
    folder = records.RunFolder(tmp_path, {"model_label": MODEL})
    folder.assign(["a"])
    record_answer(folder, "a", PATCH)
    ungraded = records.raw_score(folder.rows, {"a": "ungraded"}, {"a": records.patch_digest(PATCH)["sha256"]})
    assert (ungraded["assigned"], ungraded["solved"], ungraded["ungraded"]) == (1, 0, 1)
    assert ungraded["headline_raw_pass_at_1_pct"] is ungraded["raw_assigned_pct"] is None
    empty = records.RunFolder(tmp_path / "empty", {"model_label": MODEL})
    empty.assign(["a"])
    record_answer(empty, "a", "")
    score = records.raw_score(empty.rows, {}, {})
    assert score["headline_raw_pass_at_1_pct"] == score["raw_assigned_pct"] == 0.0


def test_score_requires_ledger_and_matching_digests():
    for assigned, submitted, reason in (
        (None, {"a": "hash"}, "no_task_ledger"),
        ({"a": {}}, {"a": "hash"}, "submitted_patch_digest_missing"),
        ({"a": {"details": {"patch": {"sha256": "other"}}}}, {"a": "hash"}, "submitted_patch_is_not_the_recorded_one"),
    ):
        assert records.raw_score(assigned, {"a": "pass"}, submitted)["denominator_gap"] == reason


def test_pro_profile_has_fresh_bounds_and_no_web(tmp_path):
    from devtools.benchmarks.common.run_profile import expected_view, open_web_routes
    from devtools.benchmarks.swe_bench_pro.e1v2.run_settings import BY_ENVIRONMENT
    args = run_pro.parse_args(["--full-set", "--out-dir", str(tmp_path), "--solve-model", "openai/gpt-5.6-sol"])
    clean = {"head": "synthetic", "tracked_diff_available": True, "tracked_diff_sha256": ""}
    _, actors, source, config = run_pro.requested_run(args, clean)
    env = {key: str(value) for key, (value, _) in BY_ENVIRONMENT.items()}
    view = expected_view(config["settings"], env)
    assert view["OUROBOROS_MAX_ROUNDS"] == view["OUROBOROS_TASK_ABS_CEILING_SEC"] == "unlimited"
    assert int(view["OUROBOROS_MAX_SUBAGENT_DEPTH"]) == 2
    assert int(view["OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT"]) == 3
    assert source["source"] == "product_fresh_install"
    # A shipped template's own reason is published; an edited checkout's or a caller's copy keeps its notes private.
    why = json.loads((run_pro.PRO / "settings_base.json").read_text())["_why"]["OUROBOROS_EFFORT_TASK"]
    assert source["deviations"]["OUROBOROS_EFFORT_TASK"]["reason"] == why
    copy = tmp_path / "settings.json"
    copy.write_bytes((run_pro.PRO / "settings_base.json").read_bytes())
    for path, state in ((args.settings, {**clean, "tracked_diff_sha256": "edited"}), (str(copy), clean)):
        args.settings = path
        reason = run_pro.requested_run(args, state)[2]["deviations"]["OUROBOROS_EFFORT_TASK"]["reason"]
        assert reason == "chosen in the settings template"
    assert not open_web_routes(config["settings"], args.disable_tools, tmp_path)
    assert actors and '"delivery":"packet"' not in config["settings"]["OUROBOROS_SUBAGENTS"]


@pytest.mark.parametrize("recheck", ["", "openai/synthetic", "openai/other", "openai/synthetic:online"])
def test_fixed_pro_profile_checks_optional_second_safety_model(tmp_path, recheck):
    profile = tmp_path / "settings.json"
    records.write_json(profile, {"OUROBOROS_MODEL_SAFETY_RECHECK": recheck})
    args = run_pro.parse_args(["--out-dir", str(tmp_path), "--settings", str(profile), "--solve-model", "openai/synthetic"])
    if recheck not in ("", args.solve_model):
        with pytest.raises(run_pro.SettingsRefused, match="second Safety checker"):
            run_pro.requested_run(args, {"head": "synthetic"})
    else:
        _, _, _, config = run_pro.requested_run(args, {"head": "synthetic"})
        assert not recheck or config["settings"]["OUROBOROS_MODEL_SAFETY_RECHECK"] == recheck

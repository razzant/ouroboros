#!/usr/bin/env python3
"""Run official SWE-bench Pro eval, then print a diagnostic summary.

This wrapper does not replace Pro scoring. The official ``swe_bench_pro_eval.py``
output remains the source of truth. The post-run table only helps inspect
per-instance output files.

The headline divides solved tasks by every task the run was asked to solve, which only the run's
own ledger knows. Without one it is reported as unknown, beside the passes over submitted patches.

  python pro/grade_pro.py --predictions runs/pro_smoke/predictions.jsonl --workers 4
"""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, pathlib, shutil, subprocess, sys, tempfile

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.run_roots import (
    ensure_outside_repo,
    latest_run_root,
    repo_root_from_devtools,
    run_root,
)
from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.swe_bench_pro.run_records import (
    LEDGER, duplicate_assignments, norm, patch_digest, raw_score, read_ledger, read_rows,
)

PRO = pathlib.Path(__file__).resolve().parent
CSV_DEFAULT = PRO / "task_order_pro_70.csv"


def _default_run_root() -> pathlib.Path:
    """Resolve grading defaults to the most recent existing run, not a fresh
    empty timestamped dir. Computing ``run_root(...)`` at import time made every
    default point at a brand-new dir that never held the predictions to grade.
    """
    return latest_run_root("swe_bench_pro") or run_root("swe_bench_pro")


GRADED_PATCHES = "graded_patches.json"


def load_predictions(path: pathlib.Path) -> list[dict]:
    return read_rows(path)


def load_assigned(ledgers: list[str], predictions: pathlib.Path) -> dict[str, dict] | None:
    """Every task the graded run was asked to solve; ``None`` when no ledger says so.

    Shards name theirs with a repeated ``--ledger``; one run's own lies beside its predictions."""
    named = [pathlib.Path(name).expanduser() for name in ledgers]
    if not named:
        beside = (pathlib.Path(str(predictions) + ".ledger.jsonl"), predictions.parent / LEDGER)
        named = [path for path in beside if path.is_file()]
        if len(named) > 1:
            raise ValueError("two assignment ledgers beside the predictions; select the intended one with --ledger")
    assigned: dict[str, dict] | None = None
    for path in named:
        rows = read_ledger(path)
        if rows is None:
            raise ValueError(f"no ledger at {path}")
        if twice := duplicate_assignments((*rows, *(assigned or {}))):
            raise ValueError(f"{len(twice)} task(s) are in more than one ledger, first {twice[0]}")
        assigned = {**(assigned or {}), **rows}
    return assigned


def official_output(out_dir: pathlib.Path, iid: str, prefix: str, *, legacy: bool = False) -> pathlib.Path:
    """The official evaluator's own file for one instance, wherever under ``out_dir`` it put it."""
    name = f"{prefix}_output.json"
    usual = out_dir / iid / name
    if usual.is_file():
        return usual
    paths = [path for path in out_dir.glob(f"**/{name}") if path.parent.name == iid
             and (not legacy or not path.relative_to(out_dir).parts[0].startswith("grade_attempt-"))]
    return paths[0] if len(paths) == 1 else usual


def set_aside(output: pathlib.Path, graded_sha256: str) -> pathlib.Path:
    """Keep an output that did not grade the patch at hand, under a name the evaluator does not reuse."""
    stem = f"{output.stem}.{graded_sha256[:12] or 'unrecorded'}"
    target, copy = output.with_name(f"{stem}.json"), 1
    while target.exists():
        copy += 1
        target = output.with_name(f"{stem}-{copy}.json")
    return output.rename(target)


def graded_patches(out_dir: pathlib.Path) -> dict[str, dict]:
    """Receipts for the exact patch, attempt and output of each completed evaluation."""
    def unique_object(pairs: list[tuple[str, object]]) -> dict:
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key in grade receipts")
        return result

    try:
        recorded = json.loads((out_dir / GRADED_PATCHES).read_text(encoding="utf-8"),
                              object_pairs_hook=unique_object)
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    by_prefix = {prefix: rows for prefix, rows in recorded.items() if isinstance(rows, dict)} if isinstance(
        recorded, dict) else {}
    for prefix, rows in by_prefix.items():
        if twice := duplicate_assignments(rows):
            raise ValueError(f"duplicate grade receipts for {prefix}/{twice[0]}")
    return by_prefix


def colleague_verdicts(csv_path: pathlib.Path) -> dict:
    with csv_path.open(encoding="utf-8", newline="") as f:
        return {norm(r["instance_id"]): r["verdict"] for r in csv.DictReader(f)}


def raw_sample_index(raw_sample: pathlib.Path) -> dict:
    """Return raw official sample rows by instance id for diagnostic inspection."""
    idx = {}
    with raw_sample.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if isinstance(row, dict) and isinstance(iid := row.get("instance_id"), str):
                idx[norm(iid)] = row
    return idx


def as_set(v) -> set:
    if isinstance(v, str):
        try:
            return set(json.loads(v))
        except Exception:
            try:
                return set(ast.literal_eval(v))
            except Exception:
                return set()
    return set(v or [])


def instance_verdict(
    output_path: pathlib.Path,
    raw_row: dict | None,
) -> tuple[str, str, str]:
    """Classify one instance as ``pass`` / ``fail`` / ``ungraded`` plus a typed reason.

    Third state, not a third opinion: an instance the official evaluator never scored is NOT
    a model failure, and folding it into the FAIL bucket is what made earlier headlines
    unfalsifiable. The returned verdict feeds the reported denominator; it never re-scores
    anything (the official per-instance output stays the authority).
    Returns ``(verdict, reason, tests_column)``.
    """
    if raw_row is None:
        return "ungraded", "instance_not_in_dataset", "-"
    if not output_path.is_file():
        return "ungraded", "no_official_output", "-"
    need = as_set(raw_row.get("FAIL_TO_PASS") or raw_row.get("fail_to_pass")) | as_set(
        raw_row.get("PASS_TO_PASS") or raw_row.get("pass_to_pass")
    )
    try:
        out = json.loads(output_path.read_text(encoding="utf-8"))
        # The SHAPE of the parsed output is part of parsing: an unexpected-but-valid JSON body
        # (tests as a dict, rows without `name`) must land in the same `ungraded` bucket, never
        # produce a headline through a raised KeyError/TypeError.
        tests = {}
        for test in out["tests"]:
            name, status = test["name"], test["status"]
            if name not in need:
                continue
            if name in tests and tests[name] != status:
                return "ungraded", "conflicting_test_statuses", "-"
            tests[name] = status
        passed = {name for name, status in tests.items() if status == "PASSED"}
    except Exception as exc:  # noqa: BLE001 - an unparseable output is ungraded, never a FAIL
        return "ungraded", f"output_unparseable:{type(exc).__name__}", "-"
    column = f"{len(passed)}/{len(need - passed)}/{len(need)}"
    if not need:
        return "ungraded", "no_required_tests", column
    if need - tests.keys():
        return "ungraded", "partial_official_output", column
    return ("pass" if need <= passed else "fail"), "", column


def _output_sha(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else ""


def _matches(record: object, subject: dict, output: pathlib.Path) -> bool:
    digest = _output_sha(output)
    return bool(digest and isinstance(record, dict) and record.get("output_sha256") == digest
                and all(record.get(key) == subject[key] for key in ("patch_sha256", "model_name_or_path", "attempt_id")))


def _grade_attempt(out_dir: pathlib.Path, prefix: str, subjects: dict, patches: list[dict],
                   recorded: dict, eval_repo: pathlib.Path, raw_sample: pathlib.Path, args) -> int | None:
    """The evaluator sees a fresh output directory even when the patch bytes are unchanged."""
    attempt = pathlib.Path(tempfile.mkdtemp(prefix="grade_attempt-", dir=out_dir))
    receipt = out_dir / GRADED_PATCHES
    if receipt.is_file():
        shutil.copyfile(receipt, attempt / "previous_graded_patches.json")
    current = recorded[prefix]
    # A task may switch between its CSV and dataset spelling across invocations.
    replaced = {norm(iid) for iid in subjects}
    for iid in list(current):
        if norm(iid) in replaced:
            del current[iid]
    current.update({iid: {**subject, "evaluation": attempt.name} for iid, subject in subjects.items()})
    # An interrupted invocation must not leave the old grade current; its files and receipt remain.
    write_json(receipt, recorded)
    patches_path = attempt / "patches.json"
    write_json(patches_path, patches)
    cmd = [sys.executable, "swe_bench_pro_eval.py",
           "--raw_sample_path", str(raw_sample), "--patch_path", str(patches_path),
           "--output_dir", str(attempt), "--scripts_dir", "run_scripts", "--num_workers", str(args.workers),
           "--dockerhub_username", "jefzda", "--use_local_docker", "--docker_platform", args.platform]
    print("[swe-pro] running official eval:\n  " + " ".join(cmd), file=sys.stderr)
    try:
        code = subprocess.run(cmd, cwd=str(eval_repo)).returncode
    except OSError as exc:
        print(f"[swe-pro] official eval could not start: {exc}", file=sys.stderr)
        return None
    for iid, subject in subjects.items():
        if digest := _output_sha(official_output(attempt, subject["evaluation_instance_id"], prefix)):
            current[iid]["output_sha256"] = digest
    write_json(receipt, recorded)
    if code != 0:
        print(f"[swe-pro] official eval returned {code}; summarizing only this attempt's output", file=sys.stderr)
    return code


def _recorded_output(out_dir: pathlib.Path, receipt_id: str, prefix: str, record: dict) -> pathlib.Path | None:
    evaluation = record.get("evaluation")
    # Old receipts omitted evaluation_instance_id when the evaluator used the exact receipt key.
    evaluation_id = record.get("evaluation_instance_id", receipt_id)
    if not isinstance(evaluation_id, str) or norm(evaluation_id) != norm(receipt_id):
        return None
    # Old receipts used files directly under out_dir. A new receipt must never search the root recursively.
    if "evaluation" not in record:
        return official_output(out_dir, evaluation_id, prefix, legacy=True)
    if isinstance(evaluation, str) and evaluation.startswith("grade_attempt-") and pathlib.Path(evaluation).name == evaluation:
        return official_output(out_dir / evaluation, evaluation_id, prefix)
    return None


def main() -> int:
    default_run_root = _default_run_root()
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", default=str(default_run_root / "predictions.jsonl"))
    ap.add_argument("--out-dir", default=str(default_run_root / "pro_eval"))
    ap.add_argument("--eval-repo", default=str(default_run_root / "SWE-bench_Pro-os"), help="external checkout of scaleapi/SWE-bench_Pro-os")
    ap.add_argument("--prefix", default="ours")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--platform", default="linux/amd64")
    ap.add_argument("--skip-run", action="store_true", help="aggregate an existing out-dir without running official eval")
    ap.add_argument("--csv", default="", help="optional CSV with instance_id,verdict columns for baseline comparison")
    ap.add_argument("--ledger", action="append", default=[],
                    help="ledger.jsonl of the run that made these predictions: every assigned task, the denominator "
                         "of the headline. Repeat it for each shard. Default: the one beside --predictions")
    args = ap.parse_args()

    # Reading the inputs can fail or be interrupted before we reach the evaluator.
    out_dir = ensure_outside_repo(pathlib.Path(args.out_dir), repo_root_from_devtools())
    summary_path = out_dir / "grade_summary.json"
    if summary_path.is_file():
        set_aside(summary_path, "")
    eval_repo = pathlib.Path(args.eval_repo).expanduser().resolve()
    raw_sample = eval_repo / "helper_code" / "sweap_eval_full_v2.jsonl"
    if not eval_repo.is_dir():
        print(f"error: eval harness clone is missing: {eval_repo}\n  git clone --depth 1 https://github.com/scaleapi/SWE-bench_Pro-os.git {eval_repo}", file=sys.stderr)
        return 2
    if not raw_sample.is_file():
        print(f"error: raw_sample is missing: {raw_sample}", file=sys.stderr); return 2

    predictions_path = pathlib.Path(args.predictions).expanduser()
    preds = load_predictions(predictions_path)
    ids = [str(p.get("instance_id") or "") for p in preds]
    if twice := duplicate_assignments(ids):
        print(f"error: {len(twice)} task(s) have more than one prediction, first {twice[0]}", file=sys.stderr)
        return 2
    try:
        assigned = load_assigned(args.ledger, predictions_path)
    except ValueError as exc:
        print(f"error: --ledger: {exc}", file=sys.stderr)
        return 2
    if assigned is not None:
        spelled = {norm(iid): iid for iid in ids}
        assigned = {spelled.get(norm(iid), iid): row for iid, row in assigned.items()}
    if strangers := sorted(set(ids) - set(assigned)) if assigned is not None else []:
        print(f"error: {len(strangers)} prediction(s) are for tasks outside the ledger, first {strangers[0]}", file=sys.stderr)
        return 2
    preds = [p for p in preds if (p.get("model_patch") or "").strip()]
    submitted = {p["instance_id"]: patch_digest(p["model_patch"])["sha256"] for p in preds}
    if assigned is not None:
        for prediction in preds:
            iid = prediction["instance_id"]
            details = (assigned.get(iid) or {}).get("details") or {}
            if (not details.get("attempt_id") or (details.get("patch") or {}).get("sha256") != submitted[iid]
                    or details.get("model_name_or_path") != prediction.get("model_name_or_path")):
                print(f"error: {iid}: prediction is not bound to the ledger's attempt and patch", file=sys.stderr)
                return 2
    rs = raw_sample_index(raw_sample)
    evaluation_ids = {iid: rs.get(norm(iid), {}).get("instance_id", iid) for iid in submitted}
    subjects = {p["instance_id"]: {"patch_sha256": submitted[p["instance_id"]],
                                  "model_name_or_path": p.get("model_name_or_path"),
                                  "attempt_id": (((assigned or {}).get(p["instance_id"]) or {}).get("details") or {}).get("attempt_id"),
                                  "evaluation_instance_id": evaluation_ids[p["instance_id"]]}
                for p in preds}
    patches = [{"instance_id": evaluation_ids[p["instance_id"]], "patch": p["model_patch"], "prefix": args.prefix}
               for p in preds]
    try:
        recorded = graded_patches(out_dir)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    graded_from = recorded.setdefault(args.prefix, {})
    eval_exit = None
    evaluator_status = "skip_run" if args.skip_run else "no_submissions"
    if patches and not args.skip_run:
        eval_exit = _grade_attempt(out_dir, args.prefix, subjects, patches, recorded, eval_repo, raw_sample, args)
        evaluator_status = "start_failed" if eval_exit is None else "exited"
    receipts = {norm(iid): (iid, receipt) for iid, receipt in graded_from.items()}

    csv_path = pathlib.Path(args.csv).expanduser() if args.csv else CSV_DEFAULT
    if csv_path.is_file():
        verd = colleague_verdicts(csv_path)
    else:
        verd = {}
        hint = " (pass --csv <path> to enable baseline comparison)" if args.csv else ""
        print(f"[swe-pro] note: baseline CSV not found at {csv_path}; baseline column blank{hint}", file=sys.stderr)
    print("\n[diagnostic] Non-leaderboard summary derived from official per-instance outputs.")
    print(f"{'instance':52} {'verdict':10} {'reason':26} {'baseline':10} {'tests P/missing/total'}")
    verdict_rows: list[dict] = []
    for iid, digest in submitted.items():
        tid = norm(iid)
        receipt_id, receipt = receipts.get(tid, (iid, None))
        od = _recorded_output(out_dir, receipt_id, args.prefix, receipt if isinstance(receipt, dict) else {})
        bound = od is not None and _matches(receipt, subjects[iid], od)
        if od is None:
            verdict, reason, ntp = "ungraded", "invalid_evaluation_receipt", "-"
        elif bound or not od.is_file():
            verdict, reason, ntp = instance_verdict(od, rs.get(tid))
        else:
            verdict, reason, ntp = "ungraded", "unbound_official_output", "-"
        verdict_rows.append({"instance_id": iid, "verdict": verdict, "reason": reason, "tests": ntp,
                             "attempt_id": subjects[iid]["attempt_id"],
                             "official_output": str(od) if od is not None else None, "patch_sha256": digest,
                             "graded_patch": "recorded" if bound else "unbound"})
        print(f"{iid[:52]:52} {verdict:10} {reason[:26]:26} {verd.get(tid, '?'):10} {ntp}")
    # The RAW headline is solved over ASSIGNED tasks. Nothing is re-scored: contamination and
    # benchmark-defect notes (e.g. the `interface`-field false-negatives on some instances) live
    # ONLY in the separate diagnostic CONTAMINATION_AUDIT.md and never adjust it.
    score = raw_score(assigned, {row["instance_id"]: row["verdict"] for row in verdict_rows}, submitted)
    unsubmitted = [{"instance_id": iid, "status": row.get("status"), "reason": row.get("reason_code")}
                   for iid, row in (assigned or {}).items() if iid not in submitted]
    total, n_res, n_ungraded = score["submitted"], score["pass"], score["ungraded"]
    graded = total - n_ungraded
    if score["assigned"] is None:
        print(f"\n[headline] RAW assigned score: unknown ({score['denominator_gap']}). "
              "Name the run's ledger with --ledger.")
    else:
        if score["raw_assigned_pct"] is None:
            gap = "no submitted patch was graded" if total else "no recorded solve outcome"
            print(f"\n[headline] RAW assigned score: unknown ({gap}; {score['assigned']} assigned task(s)).")
        else:
            label = ("RAW Pass@1" if score["headline_raw_pass_at_1_pct"] is not None
                     else "RAW assigned score (retry history unknown)" if score["retried"] is None
                     else f"RAW assigned score ({score['retried']} retried)")
            print(f"\n[headline] {label}: {score['solved']}/{score['assigned']} = {score['raw_assigned_pct']:.1f}% "
                  "of assigned tasks (official Pro eval output remains source of truth)")
        print(f"[headline] without a graded patch: not_run={score['not_run']} "
              f"infrastructure_failed={score['infrastructure_failed']} no_patch={score['no_patch']} "
              f"patch_not_submitted={score['patch_not_submitted']}; ended by a provider failure: "
              f"{score['ended_by_provider_failure']} ({score['passed_after_provider_failure']} passed official evaluation)")
    print(f"[headline] submitted patches: pass={n_res} fail={score['fail']} ungraded={n_ungraded} of {total}"
          + (f" = {score['pass_over_submitted_pct']:.1f}% pass over submitted (not the headline)" if graded else ""))
    graded_pct = 100.0 * n_res / graded if graded else None
    if n_ungraded and graded_pct is not None:
        print(f"[diagnostic] pass/(submitted-ungraded) = {n_res}/{graded} = {graded_pct:.1f}% "
              "— DIAGNOSTIC ONLY, NOT leaderboard-valid (it shrinks the denominator).")
    print("[headline] Contamination/benchmark-defect notes are diagnostic only — see "
          "devtools/benchmarks/swe_bench_pro/CONTAMINATION_AUDIT.md (the raw headline above is NOT adjusted by them).")
    write_json(summary_path, {
        "schema": "ouroboros.swe_bench_pro.grade_summary.v2",
        "evaluator_exit_code": eval_exit,
        "evaluator_status": evaluator_status,
        **score,
        "diagnostic_pass_over_graded_pct": round(graded_pct, 2) if graded_pct is not None else None,
        "diagnostic_not_leaderboard_valid": True,
        "verdicts": verdict_rows,
        "unsubmitted": unsubmitted,
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

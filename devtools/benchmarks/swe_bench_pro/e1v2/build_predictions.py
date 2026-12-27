#!/usr/bin/env python3
"""Build predictions_<N>_<M>.jsonl from consolidated E1v2 patch outputs.

The consolidated run root is $SWEBENCH_RUNS/pro_e1_full/ (default OBOCACHE/swebench-runs). Older DIRS-list build_predictions_*.py scripts are obsolete (folders merged).

  python3 pro/build_predictions.py --start 1 --end 60 [--out runs.jsonl]
  SWEBENCH_RUNS=/path python3 pro/build_predictions.py --start 1 --end 60
"""
import argparse, csv, os, pathlib, sys

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from devtools.benchmarks.common.run_roots import ensure_file_output_outside_repo
from devtools.benchmarks.swe_bench_pro.run_records import (
    LEDGER, ResultsFromAnotherRun, duplicate_assignments, norm, read_ledger, recorded_predictions, write_rows,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
CSV = ROOT / "task_order_pro_70.csv"
RUNS_ROOT = pathlib.Path(os.environ.get("SWEBENCH_RUNS", "/Volumes/OBOCACHE/swebench-runs"))
FULL = RUNS_ROOT / "pro_e1_full"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--model-name", help="optional assertion of the recorded model label")
    a = ap.parse_args()
    if not FULL.is_dir():
        print(f"[build] MISSING {FULL} - is OBOCACHE mounted? (mount | grep OBOCACHE)")
        return 2
    rows = sorted(csv.DictReader(CSV.open()), key=lambda r: int(r["idx"]))
    sel = [r for r in rows if a.start <= int(r["idx"]) <= a.end]
    # Both the explicit --out and the default $SWEBENCH_RUNS path must satisfy the
    # devtools outside-repo output contract (SWEBENCH_RUNS could point inside the repo).
    out = ensure_file_output_outside_repo(
        pathlib.Path(a.out) if a.out else FULL / f"predictions_{a.start}_{a.end}.jsonl",
        REPO_ROOT,
    )
    ledger_out = out.with_name(out.name + ".ledger.jsonl")
    try:
        ledger = read_ledger(FULL / LEDGER) or {}
        ids = [row["instance_id"] for row in sel]
        if twice := duplicate_assignments(ids):
            raise ValueError(f"duplicate assignment: {twice[0]}")
        by_identity = {norm(iid): iid for iid in ledger}
        selected = [by_identity[norm(iid)] for iid in ids]
        assigned = {iid: ledger[iid] for iid in selected}
        predictions = recorded_predictions(FULL, assigned, model_name=a.model_name)
        if out.exists() or ledger_out.exists():
            raise ValueError("the requested output or its ledger already exists; name a new output")
    except (KeyError, ValueError, ResultsFromAnotherRun) as exc:
        print(f"[build] refused: {exc}", file=sys.stderr)
        return 2
    write_rows(ledger_out, assigned.values())
    write_rows(out, predictions)
    print(f"[build] {len(predictions)} predictions for {len(assigned)} assigned tasks -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

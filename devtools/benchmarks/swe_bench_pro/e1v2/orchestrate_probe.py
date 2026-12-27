#!/usr/bin/env python3
"""Parallel orchestrator for the fixed-version SWE-bench Pro probe.

Drives N workers over a run CSV. Each task is one isolated `run_pro.py --limit 1
--reset-state --volume-suffix=-wN` invocation, so:
  * per-task hard-reset: --reset-state recreates the worker's obo-repo/obo-data
    volumes => every task starts pristine and independent (matches v25 per-instance
    independence; no cross-task contamination, incl. /obo-repo);
  * worker isolation: the run folder and worker number scope volumes and container names.

Disk-bounded by design: images are pulled just-in-time by run_pro, each task is
graded inline (official eval) right after it solves, then its task image is removed
(`docker rmi`) unless --keep-images. Peak disk stays ~workers*image instead of
40*image. The orchestrator owns the run-level $ cap (run_pro sees a high
per-invocation budget; the real ceiling is enforced here on accumulated spend),
merges per-task predictions/timeline, and writes a run manifest with per-task
new-vs-v25 verdicts.

  OPENROUTER_API_KEY=... OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 \
  python orchestrate_probe.py --run-csv run_csv_probe.csv --out-dir runs/probe-1 \
    --workers 3 --solve-model anthropic/claude-sonnet-4.6 \
    --settings .../settings_sonnet46_probe.json --eval-repo .../SWE-bench_Pro-os
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, subprocess, sys, threading, time, pathlib

PRO = pathlib.Path(__file__).resolve().parent
SRC = pathlib.Path(__file__).resolve().parents[4]
if str(SRC) not in sys.path:  # run standalone — put the repo root on the path for the shared helpers
    sys.path.insert(0, str(SRC))
from devtools.benchmarks.common.run_roots import ensure_outside_repo
from devtools.benchmarks.swe_bench_pro.e1v2.run_pro import (
    SETTINGS_REFUSED_EXIT, child_refusal, default_model_label, read_spent_usd, run_volume_suffix,
)
from devtools.benchmarks.swe_bench_pro import run_records
from devtools.benchmarks.swe_bench_pro.grade_pro import set_aside
from ouroboros.platform_layer import kill_process_tree, subprocess_new_group_kwargs  # cross-platform process group/tree
RUN_PRO = PRO / "run_pro.py"
GRADE_PRO = PRO.parent / "grade_pro.py"
IMG_REPO = "jefzda/sweap-images"
DEFAULT_DOCKER_HOST = os.environ.get("DOCKER_HOST", "")  # portable: respect the operator's DOCKER_HOST; never hardcode a host-specific socket


def reap_timed_out_runpro(proc, worker: int, env: dict, *, suffix: str = "") -> int | None:
    """On a host timeout, kill the run_pro process TREE (cross-platform via platform_layer —
    not a raw POSIX os.killpg) AND reap any leaked solving container for THIS worker (run_pro
    names them ``obopro{suffix}-w{worker}-*``)."""
    try:
        kill_process_tree(proc)
    except Exception:
        pass
    exit_code = None
    try:
        exit_code = proc.wait(timeout=30)
    except Exception:
        pass
    try:
        ids = subprocess.run(["docker", "ps", "-q", "--filter", f"name=obopro{suffix}-w{worker}-"],
                             capture_output=True, text=True, env=env, timeout=60).stdout.split()
        for cid in ids:
            subprocess.run(["docker", "rm", "-f", cid], capture_output=True, env=env, timeout=60)
    except Exception:
        pass
    return exit_code


def read_graded_verdict(eval_dir: pathlib.Path, instance_id: str) -> tuple[str, str]:
    """Read one instance's verdict from ``grade_pro.py``'s TYPED artefact.

    ``grade_pro`` writes ``grade_summary.json`` (``verdicts[]`` with ``verdict`` in
    ``pass|fail|ungraded`` plus ``reason``/``tests``); this reads that structure instead of
    scraping the grader's console output. The previous log string-matching (``DIAGNOSTIC_PASS``
    and friends) silently returned ``ERR`` for EVERY task once the grader's printing changed,
    which reports a healthy run as a broken harness.
    Returns ``(verdict_in_probe_vocabulary, tests_column)``.
    """
    summary_path = pathlib.Path(eval_dir) / "grade_summary.json"
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return "ERR", ""
    rows = [r for r in (summary.get("verdicts") or []) if isinstance(r, dict)]
    row = next((r for r in rows if str(r.get("instance_id")) == str(instance_id)), None)
    if row is None:
        return "ERR", ""
    verdict = str(row.get("verdict") or "")
    reason = str(row.get("reason") or "")
    tests = str(row.get("tests") or "")
    if verdict == "pass":
        return "PASS", tests
    if verdict == "fail":
        return "FAIL", tests
    if verdict == "ungraded":
        return ("NO_OUTPUT" if reason == "no_official_output" else f"UNGRADED:{reason}" if reason else "UNGRADED"), tests
    return "ERR", tests


def grade_one(tdir: pathlib.Path, pred: pathlib.Path, iid: str, *,
              host_python: str, eval_repo: str, run_csv: pathlib.Path) -> tuple[str, str]:
    """Grade ONE task and return its verdict, or ``("ERR", "")`` — never a stale one.

    Preserve an older summary before starting the grader and read only its newly written result.
    """
    ev = tdir / "pro_eval"
    summary = ev / "grade_summary.json"
    try:
        if summary.exists():
            set_aside(summary, "")
    except FileNotFoundError:
        pass
    except OSError as exc:
        # Cannot guarantee freshness => refuse to read the file at all.
        (tdir / "grade.log").write_text(f"GRADE_STALE_SUMMARY_UNREMOVABLE {exc!r}\n", encoding="utf-8")
        return "ERR", ""
    cmd = [host_python, str(GRADE_PRO), "--predictions", str(pred),
           "--out-dir", str(ev), "--eval-repo", eval_repo,
           "--workers", "1", "--csv", str(run_csv)]
    rc = None
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=2400, env=dict(os.environ))
        rc = r.returncode
        out = (r.stdout or "") + "\n" + (r.stderr or "")
    except subprocess.TimeoutExpired:
        out = "GRADE_TIMEOUT"
    except Exception as exc:
        out = f"GRADE_INVOCATION_FAILED {exc!r}"
    (tdir / "grade.log").write_text(out, encoding="utf-8")
    # The log stays for humans; the VERDICT comes from the typed artefact only, and only
    # when this invocation succeeded and actually wrote it.
    if rc != 0 or not summary.is_file():
        return "ERR", ""
    return read_graded_verdict(ev, iid)


def sha256(p: pathlib.Path) -> str:
    try:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    except Exception:
        return ""


def read_run_csv(path: pathlib.Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return sorted(csv.DictReader(f), key=lambda r: int(r["idx"]))


def resolve_tags(run_csv: pathlib.Path, host_py: str) -> dict:
    """instance_id (both prefixed + normalized) -> dockerhub_tag, from the HF dataset."""
    code = (
        "import csv,sys,json; from datasets import load_dataset\n"
        "def n(i): return i[len('instance_'):] if i.startswith('instance_') else i\n"
        "ds=load_dataset('ScaleAI/SWE-bench_Pro',split='test'); idx={}\n"
        "for r in ds:\n"
        "    idx[r['instance_id']]=r['dockerhub_tag']; idx[n(r['instance_id'])]=r['dockerhub_tag']\n"
        "want=[r['instance_id'] for r in csv.DictReader(open(sys.argv[1]))]\n"
        "print(json.dumps({w:(idx.get(w) or idx.get(n(w)) or idx.get('instance_'+n(w))) for w in want}))\n"
    )
    env = dict(os.environ); env["PYTHONPATH"] = str(SRC)
    r = subprocess.run([host_py, "-c", code, str(run_csv)], capture_output=True, text=True, timeout=1800, env=env)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        print(f"[orch] tag resolve failed: {e!r}\n{r.stderr[-500:]}", file=sys.stderr)
        return {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--solve-model", default="anthropic/claude-sonnet-4.6")
    ap.add_argument("--settings", default=str(PRO / "settings_sonnet46_probe.json"))
    ap.add_argument("--eval-repo", default=os.environ.get("OBO_SWEPRO_EVAL_REPO", ""),
                    help="SWE-bench_Pro-os grader clone for inline grading (or set OBO_SWEPRO_EVAL_REPO)")
    ap.add_argument("--per-task-cost", type=float, default=15.0)
    ap.add_argument("--total-budget", type=float, default=300.0)
    ap.add_argument("--solve-timeout", type=int, default=4500)
    ap.add_argument("--review-slots", type=int, default=1)
    ap.add_argument("--mem-limit", default="8g")
    ap.add_argument("--model-name", help="prediction label (default: derived from --solve-model)")
    ap.add_argument("--disable-tools",
                    default="web_search,browse_page,browser_action,analyze_screenshot,vlm_query,view_image,youtube_transcript,claude_code_edit,switch_model")
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--limit", type=int, default=10_000)
    ap.add_argument("--host-python", default=sys.executable)
    ap.add_argument("--docker-host", default=DEFAULT_DOCKER_HOST)
    ap.add_argument("--keep-images", action="store_true", help="do NOT docker rmi the task image after grading")
    ap.add_argument("--no-grade", action="store_true", help="solve only; skip inline official grading")
    args = ap.parse_args()
    if args.model_name is None:
        args.model_name = default_model_label(args.solve_model)

    if not os.environ.get("OPENROUTER_API_KEY", "").strip() and not os.environ.get("OPENAI_API_KEY", "").strip():
        print("error: neither OPENROUTER_API_KEY nor OPENAI_API_KEY set", file=sys.stderr); return 2
    # Injecting the provider key into UNTRUSTED Pro task containers requires an audited, EXPLICIT
    # operator opt-in — the same contract run_pro.py enforces. NEVER silently default it on (review
    # round-2 CRITICAL): a silent setdefault here bypassed run_pro's refusal guard.
    if os.environ.get("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "").lower() not in {"1", "true", "yes"}:
        print("error: refusing to inject the provider key into untrusted Pro task containers; "
              "set OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 explicitly (audited local opt-in)", file=sys.stderr)
        return 2
    if args.docker_host:
        os.environ["DOCKER_HOST"] = args.docker_host  # docker SDK (grade) + CLI (solve)

    run_csv = pathlib.Path(args.run_csv).expanduser().resolve()
    out_dir = ensure_outside_repo(pathlib.Path(args.out_dir).expanduser(), SRC)  # never dirty repo/ (DEVELOPMENT)
    if any(out_dir.iterdir()):
        ap.error("the probe needs a fresh --out-dir; prior per-task results are left in place")
    order = read_run_csv(run_csv)
    if twice := run_records.duplicate_assignments(r["instance_id"] for r in order):
        ap.error(f"duplicate probe assignment: {twice[0]}")
    rows = order[args.start - 1: args.start - 1 + args.limit]
    positions = {row["instance_id"]: position for position, row in enumerate(order, 1)}
    scope = run_volume_suffix(out_dir)
    assigned = {r["instance_id"]: run_records.unanswered_row(r["instance_id"]) for r in rows}
    run_records.write_rows(out_dir / run_records.LEDGER, assigned.values())
    tags = resolve_tags(run_csv, args.host_python)
    print(f"[orch] {len(rows)} tasks, {args.workers} workers, budget=${args.total_budget}, "
          f"grade={'off' if args.no_grade else 'inline'}, rmi={'off' if args.keep_images else 'on'}", file=sys.stderr)

    parts: list[list[dict]] = [[] for _ in range(args.workers)]
    for i, r in enumerate(rows):
        parts[i % args.workers].append(r)

    lock = threading.Lock()
    stop = threading.Event()
    state = {"known_spent": 0.0, "n_spend_unknown": 0, "results": []}

    def budget_accounted() -> float:
        return state["known_spent"] + state["n_spend_unknown"] * args.per_task_cost

    def run_task(w: int, r: dict) -> None:
        idx = int(r["idx"]); iid = r["instance_id"]
        tag = tags.get(iid) or tags.get(iid[len("instance_"):] if iid.startswith("instance_") else "instance_" + iid)
        tdir = out_dir / f"w{w}" / f"t{idx:02d}"
        tdir.mkdir(parents=True, exist_ok=True)
        cmd = [args.host_python, str(RUN_PRO),
               "--csv", str(run_csv), "--start", str(positions[iid]), "--limit", "1",
               "--reset-state", "--baseline", "--cadence", "off", f"--volume-suffix={scope}-w{w}",
               "--solve-model", args.solve_model, "--review-slots", str(args.review_slots),
               "--runtime-mode", "pro", "--settings", str(args.settings),
               "--per-task-cost", str(args.per_task_cost), "--total-budget", "999999",
               "--solve-timeout", str(args.solve_timeout), "--absorb-max", "60",
               "--model-name", args.model_name, "--disable-tools", args.disable_tools,
               "--mem-limit", args.mem_limit, "--pause-on-api-err", "-1", "--out-dir", str(tdir)]
        t0 = time.time()
        # Launch run_pro in its OWN session so a host timeout can kill the whole group (the
        # run_pro process + its `docker run` child), then reap any leaked solving container for
        # THIS worker in THIS run.
        with open(tdir / "orchestrator_run.log", "w") as lg:
            proc = subprocess.Popen(cmd, stdout=lg, stderr=subprocess.STDOUT,
                                    env=dict(os.environ), **subprocess_new_group_kwargs())
            try:
                exit_code = proc.wait(timeout=args.solve_timeout + 3600)
            except subprocess.TimeoutExpired:
                print(f"[orch] w{w} t{idx} {iid[:36]}: HOST TIMEOUT — reaping this worker's containers", file=sys.stderr)
                exit_code = reap_timed_out_runpro(proc, w, dict(os.environ), suffix=scope)
        refusal = child_refusal(tdir, exit_code) if exit_code in (2, SETTINGS_REFUSED_EXIT) else {}
        if refusal.get("stage") == "volume_reset":
            with lock:
                assigned[iid] = run_records.unanswered_row(iid, "volume_reset_failed", status="failed")
                run_records.write_rows(out_dir / run_records.LEDGER, assigned.values())
            return  # this worker's reset never started a solve; other work can continue
        if refusal:
            with lock:
                state.setdefault("refusal", {**refusal, "task_index": idx, "instance_id": iid})
                stop.set()
            print(f"[orch] w{w} t{idx}: run_pro refused its configuration; check the task log.", file=sys.stderr)
            return
        spent = None; patch_bytes = 0; infra = ""; pred = None
        tl = tdir / "timeline.jsonl"
        if tl.exists():
            try:
                row = [json.loads(l) for l in tl.read_text().splitlines() if l.strip()][-1]
                amount = row.get("spent_after_usd")
                if row.get("instance_id") == iid and type(amount) in (int, float) and math.isfinite(amount) and amount >= 0:
                    spent = float(amount)
                patch_bytes = int(row.get("patch_bytes") or 0)
                infra = row.get("infra_reason") or ("secret" if row.get("secret_opt_in_required") else "") or row.get("libc_skip") or ""
            except Exception:
                pass
        pf = tdir / "predictions.jsonl"
        try:
            ledger = run_records.read_ledger(tdir / run_records.LEDGER)
            record = (ledger or {}).get(iid) or run_records.unanswered_row(
                iid, "no_task_record", status="not_attempted" if ledger is None else "failed")
            if record["status"] == "not_attempted":
                spent = 0.0
            if matches := run_records.recorded_predictions(tdir, {iid: record}) if record.get("status") == "completed" else []:
                if run_records.read_rows(pf) == matches:
                    pred = matches[0]
                else:
                    record = run_records.unanswered_row(iid, "prediction_artifact_mismatch", status="failed")
        except (ValueError, OSError, run_records.ResultsFromAnotherRun):
            record = run_records.unanswered_row(iid, "prediction_evidence_unavailable", status="failed")
        if spent is None:
            # --reset-state and the worker suffix leave only this task's spend in the volume.
            spent = read_spent_usd(f"obo-data{scope}-w{w}")
        with lock:
            if spent is None:
                state["n_spend_unknown"] += 1
            else:
                state["known_spent"] += spent
            if budget_accounted() >= args.total_budget:
                stop.set(); print(f"[orch] !! TOTAL BUDGET ${args.total_budget} reached — stop scheduling", file=sys.stderr)
        verdict_new, tests = "", ""
        if pred and not args.no_grade:
            verdict_new, tests = grade_one(tdir, pf, iid, host_python=args.host_python,
                                           eval_repo=args.eval_repo, run_csv=run_csv)
        if tag and not args.keep_images:
            subprocess.run(["docker", "rmi", "-f", f"{IMG_REPO}:{tag}"], capture_output=True, env=dict(os.environ))
        with lock:
            assigned[iid] = record
            run_records.write_rows(out_dir / run_records.LEDGER, assigned.values())
            state["results"].append({"idx": idx, "instance_id": iid, "repo": r.get("repo") or "",
                                     "verdict_v25": r.get("verdict"), "bucket": r.get("bucket"), "worker": w,
                                     "spent_usd": round(spent, 4) if spent is not None else None,
                                     "patch_bytes": patch_bytes, "infra": infra,
                                     "verdict_new": verdict_new, "tests": tests, "has_pred": bool(pred),
                                     "secs": int(time.time() - t0), "pred": pred})
            amount = f"${spent:.2f}" if spent is not None else f"unknown (counts ${args.per_task_cost:.2f})"
            print(f"[orch] w{w} t{idx:02d} {iid[len('instance_'):][:34]:34} v25={r.get('verdict'):4} -> new={verdict_new or '-':9} "
                  f"patch={patch_bytes}B spend={amount} budget accounted=${budget_accounted():.2f} {infra or ''} ({int(time.time()-t0)}s)", file=sys.stderr)

    def worker(w: int) -> None:
        for r in parts[w]:
            if stop.is_set():
                break
            run_task(w, r)

    threads = [threading.Thread(target=worker, args=(w,)) for w in range(args.workers)]
    for t in threads: t.start()
    for t in threads: t.join()

    results = sorted(state["results"], key=lambda x: x["idx"])
    preds = [r["pred"] for r in results if r["pred"]]
    refusal = state.get("refusal")
    run_records.write_rows(out_dir / "predictions.jsonl", preds)
    run_records.write_rows(out_dir / "timeline.jsonl", ({k: v for k, v in r.items() if k != "pred"} for r in results))
    try:
        repo_sha = subprocess.run(["git", "-C", str(SRC), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        repo_sha = ""
    npass = sum(1 for r in results if r["verdict_new"] == "PASS")
    manifest = {
        "run_csv": str(run_csv), "out_dir": str(out_dir), "workers": args.workers,
        "solve_model": args.solve_model, "model_name_or_path": args.model_name, "review_slots": args.review_slots,
        "per_task_cost": args.per_task_cost, "total_budget": args.total_budget,
        "repo_sha": repo_sha, "src": str(SRC), "settings": str(args.settings),
        "settings_sha": sha256(pathlib.Path(args.settings)), "prompt_sha": sha256(PRO / "prompt_baseline.txt"),
        "disable_tools": args.disable_tools, "eval_repo": args.eval_repo,
        "n_tasks": len(results), "n_assigned": len(assigned), "n_predictions": len(preds),
        "n_infra_skip": sum(1 for r in results if r["infra"]),
        "n_pass_new": npass, "cum_spent_usd": None if state["n_spend_unknown"] else round(state["known_spent"], 4),
        "known_spent_usd": round(state["known_spent"], 4), "n_spend_unknown": state["n_spend_unknown"],
        "budget_accounted_usd": round(budget_accounted(), 4), "volume_scope": scope,
        "stopped_on_budget": stop.is_set() and budget_accounted() >= args.total_budget,
        "results": [{k: v for k, v in r.items() if k != "pred"} for r in results],
    }
    if refusal:
        manifest.update(outcome="refused", exit_code=refusal["exit_code"], refusal=refusal,
                        aggregates_written=True)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if refusal:
        return refusal["exit_code"]
    print(f"\n[orch] DONE: tasks={len(results)} preds={len(preds)} new_PASS={npass} "
          f"infra_skip={manifest['n_infra_skip']} known spend=${state['known_spent']:.2f} "
          f"unknown spends={state['n_spend_unknown']} -> {out_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

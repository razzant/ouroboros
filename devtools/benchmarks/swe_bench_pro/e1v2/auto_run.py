#!/usr/bin/env python3
"""Autonomous SWE-Pro range runner with retry-on-network-transient behavior.

Runs run_pro.py one task at a time. A patch or a genuine empty answer advances
the checkpoint. A provider cutoff can follow paid work, even with no patch.
Only code and memory roll back. The volume's usage store covers every attempt.

Parallel shards: pass a unique --volume-suffix and --out-dir per shard (isolates obo-repo/obo-data
volumes, container names, and container cleanup to this shard). Completed indices
leave a sentinel in <out-dir>/done_idx/ so a restarted shard never re-solves an
already-recorded task (k=1 integrity). A restart with another model, settings, checkout or
task order is refused (exit 78) and leaves the recorded results as they are. <out-dir>/ledger.jsonl
counts every task of the range from the start, solved or not. Every attempt's timeline row is appended to
<out-dir>/timeline_all.jsonl before run_pro rewrites timeline.jsonl, and a retried
attempt's artifacts move to <instance>/attempt_<its id>-*/ — retry disclosure needs
the failed attempts themselves, not just their count.

  OPENROUTER_API_KEY=<fallback .env> python3 pro/auto_run.py --start 27 --end 50 \
      --out-dir runs/pro_e1_27_50 --volume-suffix -w01 --full-set
"""
from __future__ import annotations
import argparse, json, os, pathlib, subprocess, sys, time
from datetime import datetime, timezone

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[4]))

from devtools.benchmarks.common.manifests import (
    CAMPAIGN_FATAL_PROVENANCE_REASONS,
    SeedShapeRefused,
    admit_benchmark_run,
    finalize_run_manifest,
)
from devtools.benchmarks.common.run_roots import assert_outside_repo
from devtools.benchmarks.swe_bench_pro import run_records
from devtools.benchmarks.swe_bench_pro.e1v2.run_pro import (
    BUDGET_EXHAUSTED,
    BUDGET_EXHAUSTED_EXIT,
    BUDGET_UNOBSERVED,
    DATA_ROOT_UNPROVEN,
    SETTINGS_MISMATCH,
    SETTINGS_REFUSED_EXIT,
    SettingsRefused,
    child_refusal,
    parse_args,
    read_csv_order,
    read_full_order,
    read_spent_usd,
    requested_run,
    run_volume_suffix,
    served_settings_summary,
)
from devtools.benchmarks.swe_bench_pro.e1v2.run_settings import provider_environment
from ouroboros.platform_layer import kill_process_tree, subprocess_new_group_kwargs

HARN = pathlib.Path(__file__).resolve().parent
REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
RUN_PRO = HARN / "run_pro.py"

# Deterministic PER-TASK failures: retrying them only burns wall clock, but the next task can
# still run (an image/env problem is specific to that instance).
PERMANENT_INFRA = {"pyexpat_abi_mismatch", "server_import_failed", "pip_bootstrap_failed", "libc_skip"}


class BudgetUnobserved(SystemExit):
    """run_pro stopped before dispatch because the usage store could not be read."""


def log(msg: str) -> None:
    t = time.strftime("%m-%d %H:%M:%S")
    print(f"[auto {t}] {msg}", file=sys.stderr, flush=True)


# Only these two trees participate in rollback. Keep state/, including SQLite
# journals, the root's birth record, and the evidence of every physical attempt.
_CHECKPOINT = ("obo-memory.tgz", "obo-repo.tgz")
_SNAPSHOT = """
cd "$1"
if [ -d memory ]; then
    test ! -L memory
    tar czf "$3/obo-memory.tgz.partial" memory
else
    test ! -e memory && test ! -L memory || exit 1
    empty=$(mktemp -d)
    tar czf "$3/obo-memory.tgz.partial" -C "$empty" .
fi
tar czf "$3/obo-repo.tgz.partial" -C "$2" .
"""
_RESTORE = """
stage=$(mktemp -d)
tar xzf "$3/obo-memory.tgz" -C "$stage"
tar tzf "$3/obo-repo.tgz" >/dev/null
cd "$2"
for entry in * .[!.]* ..?*; do rm -rf -- "$entry"; done
tar xzf "$3/obo-repo.tgz"
rm -rf -- "$1/memory"
if [ -d "$stage/memory" ]; then mv "$stage/memory" "$1/memory"; fi
"""


def _checkpoint(folder: pathlib.Path, vsuf: str, *, saving: bool) -> bool:
    volumes, files = (":ro", "") if saving else ("", ":ro")
    try:
        result = subprocess.run([
            "docker", "run", "--rm", "--pull=never", "-v", f"obo-data{vsuf}:/data{volumes}",
            "-v", f"obo-repo{vsuf}:/repo{volumes}", "-v", f"{folder}:/dump{files}",
            "--entrypoint", "sh", "alpine:3", "-ec", _SNAPSHOT if saving else _RESTORE,
            "checkpoint", "/data", "/repo", "/dump",
        ], capture_output=True, timeout=1800)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        log(f"checkpoint unavailable ({type(exc).__name__})")
        return False


def snapshot(dst: pathlib.Path, vsuf: str) -> bool:
    """Advance only after the complete pair was captured."""
    dst.mkdir(parents=True, exist_ok=True)
    if not _checkpoint(dst, vsuf, saving=True):
        return False
    for name in _CHECKPOINT:
        os.replace(dst / (name + ".partial"), dst / name)
    return True


def restore(src: pathlib.Path, vsuf: str) -> bool:
    """Leave both volumes in place. Never extract a data-volume archive over live accounting."""
    return all((src / name).is_file() for name in _CHECKPOINT) and _checkpoint(src, vsuf, saving=False)


def _rollback(lastgood: pathlib.Path, vsuf: str, row: dict, budget: float) -> str:
    """Do not let a restart turn a partial restore into the next baseline."""
    volume = f"obo-data{vsuf}"
    # Image / bootstrap failures may precede the first server boot. A missing
    # timeline or an executed task cannot establish that a blank volume is fresh.
    preboot = row.get("infra_reason") in PERMANENT_INFRA | {"image_unavailable"}
    pending = lastgood.parent / run_records.RESTORE_PENDING
    pending.touch(exist_ok=False)
    before = read_spent_usd(volume, require_store=not preboot)
    reported = row.get("spent_after_usd")
    if before is None or (reported is not None and before < reported):
        return BUDGET_UNOBSERVED
    if before >= budget:
        pending.unlink()
        return BUDGET_EXHAUSTED
    if not restore(lastgood, vsuf):
        return "lastgood_restore_failed"
    if read_spent_usd(volume, require_store=not preboot) != before:
        return "usage_changed_during_restore"
    pending.unlink()
    return ""


def seed_stamp(vsuf: str) -> str:
    """Read the immutable seed stamp `<VERSION> <HEAD>` written into the obo-repo volume.

    Read BEFORE the baseline last-good snapshot: the stamp is what the campaign's provenance is
    anchored to, and a volume carried over from an earlier campaign would otherwise be
    snapshotted as this campaign's baseline with no record of whose code it holds. Empty string
    when the volume is fresh (the container writes the stamp while seeding)."""
    r = subprocess.run(["docker", "run", "--rm", "--pull=never", "-v", f"obo-repo{vsuf}:/d:ro",
                        "--entrypoint", "cat", "alpine:3", "/d/.git/ouroboros_seed"],
                       capture_output=True, text=True)
    return (r.stdout or "").strip() if r.returncode == 0 else ""


def knowledge_revisions(vsuf: str) -> int:
    """Authored knowledge revisions in the data volume: the mind's own memory-carry signal."""
    r = subprocess.run(["docker", "run", "--rm", "--pull=never", "-v", f"obo-data{vsuf}:/d:ro", "alpine:3",
                        "sh", "-c", "wc -l </d/memory/knowledge_history.jsonl 2>/dev/null || echo 0"],
                       capture_output=True, text=True)
    try:
        return int((r.stdout or "0").strip().split()[0])
    except Exception:
        return -1


def _rm_obopro_containers(vsuf: str) -> None:
    """Remove leftover benchmark containers OF THIS SHARD ONLY (named
    ``obopro<vsuf>-*`` solve and ``obopro<vsuf>-dump-*`` teardown containers) after a
    task-wall-timeout. A bare ``obopro-`` filter would kill every other shard's
    in-flight solve and silently record up to N-1 poisoned 0-byte results. Avoids the
    GNU-only ``xargs -r`` (BSD/macOS xargs lacks it) by listing ids in Python."""
    try:
        ids = subprocess.run(["docker", "ps", "-aq", "--filter", f"name=obopro{vsuf}-"],
                             capture_output=True, text=True, timeout=60).stdout.split()
    except Exception:
        ids = []
    if ids:
        try:
            subprocess.run(["docker", "rm", "-f", *ids], capture_output=True, timeout=300)
        except Exception:
            pass


def _rmi(ref: str) -> None:
    """Remove one completed task's image. Plain (non-forced) rmi: if anything still
    references it (another shard mid-use of a duplicate tag), docker refuses and the
    image survives — losing a few GB of disk beats un-tagging an image in use."""
    try:
        subprocess.run(["docker", "rmi", ref], capture_output=True, timeout=300)
    except Exception:
        pass


def _append_timeline_all(out_dir: pathlib.Path, row: dict, idx: int, attempt: int) -> None:
    rec = dict(row)
    rec["idx"] = idx
    rec["attempt"] = attempt
    rec["logged_at"] = datetime.now(timezone.utc).isoformat()
    try:
        with (out_dir / "timeline_all.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as e:
        log(f"!! timeline_all append failed: {e}")


def child_argv(i: int, out_dir: pathlib.Path, args) -> list[str]:
    """run_pro's command line for the 1-based task index `i`."""
    cmd = ["--start", str(i), "--limit", "1",
           "--out-dir", str(out_dir), "--total-budget", str(args.total_budget),
           "--per-task-cost", str(args.per_task_cost), "--pause-on-api-err", "-1"]
    if args.volume_suffix is not None:
        # `=` form: the suffix conventionally starts with a dash (-w01) and argparse
        # would otherwise parse it as an option flag.
        cmd += [f"--volume-suffix={args.volume_suffix}"]
    if args.full_set:
        cmd += ["--full-set"]
    if args.csv:
        cmd += ["--csv", args.csv]
    if args.settings:
        cmd += ["--settings", args.settings]
    if args.solve_model:
        cmd += ["--solve-model", args.solve_model]
    if args.model_name:
        cmd += ["--model-name", args.model_name]
    if args.review_slots is not None:
        cmd += ["--review-slots", str(args.review_slots)]
    if args.review_effort:
        cmd += ["--review-effort", args.review_effort]
    if args.solve_timeout is not None:
        cmd += ["--solve-timeout", str(args.solve_timeout)]
    if args.memory_mode:
        cmd += ["--memory-mode", args.memory_mode]
    if args.baseline:
        cmd += ["--baseline"]
    if getattr(args, "allow_dirty_seed", False):
        cmd += ["--allow-dirty-seed"]
    return cmd


def claim_range(args, out_dir: pathlib.Path, done_dir: pathlib.Path, source: dict) -> tuple[dict, list[int]]:
    """Check that what the folder holds belongs to this shard, then count its whole range as assigned.

    Runs before docker is touched and in the children's own terms: run_pro's parser reads the command
    line they will get. Returns the settings record and requested indices. Raises `SettingsRefused` or `ResultsFromAnotherRun`
    with the recorded results unchanged."""
    request = parse_args(child_argv(args.start, out_dir, args))
    _template, _actors, record, configuration = requested_run(request, source)
    order = read_full_order() if request.full_set else read_csv_order(pathlib.Path(request.csv).expanduser())
    if twice := run_records.duplicate_assignments(order):
        raise run_records.ResultsFromAnotherRun("duplicate_assignments", instance_id=twice[0])
    assigned = dict(enumerate(order[args.start - 1:args.end], args.start))
    folder = run_records.RunFolder(out_dir, configuration)
    folder.open({})
    for index, instance_id in assigned.items():
        try:
            marker = json.loads((done_dir / f"{index}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, AttributeError):
            raise run_records.ResultsFromAnotherRun("unreadable_done_marker", index=index) from None
        detail = (folder.rows.get(instance_id) or {}).get("details") or {}
        if (not isinstance(marker, dict) or marker.get("instance_id") != instance_id
                or not detail.get("attempt_id") or marker.get("attempt_id") != detail["attempt_id"]):
            raise run_records.ResultsFromAnotherRun("unbound_done_marker", index=index, instance_id=instance_id)
    folder.assign(assigned.values())
    return record, list(assigned)


def run_one(i: int, out_dir: pathlib.Path, args, attempt: int) -> dict:
    """Run run_pro once for 1-based task index `i`.

    Returns {"pb": patch_bytes|None, "ae": api_errors|None, "iid": instance_id,
    "degraded": bool, "permanent_skip": bool, "row": timeline_row|None}.
    pb None => run_pro failure / non-executed task (caller retries)."""
    cmd = [sys.executable, str(RUN_PRO), *child_argv(i, out_dir, args)]
    env = dict(os.environ)
    for p in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        env.pop(p, None)
    tl = out_dir / "timeline.jsonl"
    tl.unlink(missing_ok=True)        # Freshness: run_pro rewrites timeline; if it did not write (failure/disk-full),
                                      # there is nothing to read -> None -> retry, not a stale previous-task record
    # Launch run_pro in its OWN process group/session (cross-platform via
    # platform_layer) so a wall-clock overrun can kill the whole subprocess tree
    # (run_pro + its docker client + zstd children), not just the direct child —
    # otherwise a hung teardown keeps contending with the next task.
    proc = subprocess.Popen(cmd, env=env, **subprocess_new_group_kwargs())
    exit_code = None
    try:
        exit_code = proc.wait(timeout=args.task_wall_timeout)
    except subprocess.TimeoutExpired:
        # Almost always a post-solve teardown stall (volume dump / next image
        # load), NOT the solve itself. Kill the whole process tree (cross-platform),
        # reap the direct child so it does not linger as a zombie, then remove any
        # leftover container OF THIS SHARD. The patch (if any) is already on
        # disk and run_pro writes the timeline row BEFORE teardown, so the read below
        # still sees a LEGIT task instead of a phantom failure that gets re-solved.
        log(f"idx{i} TASK-WALL-TIMEOUT after {args.task_wall_timeout}s — killing run_pro process tree + shard containers; continuing")
        kill_process_tree(proc)
        try:
            exit_code = proc.wait(timeout=10)
        except Exception:
            pass
        _rm_obopro_containers(args.volume_suffix)
    if exit_code == BUDGET_EXHAUSTED_EXIT:
        raise SystemExit(BUDGET_EXHAUSTED_EXIT)
    if exit_code == SETTINGS_REFUSED_EXIT:
        log(f"FATAL: run_pro refused its configuration at idx{i}; correct the settings and resume.")
        raise SystemExit(SETTINGS_REFUSED_EXIT)
    if exit_code == 2:
        try:
            extra = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
        except (OSError, ValueError, KeyError, TypeError):
            extra = {}
        if isinstance(extra, dict) and extra.get("stop_reason") == BUDGET_UNOBSERVED:
            log(f"STOP: cannot read cumulative spend at idx{i}; keeping recorded answers")
            raise BudgetUnobserved(2)
    if exit_code == 2 and not tl.exists() and (refusal := child_refusal(out_dir, exit_code)):
        log(f"FATAL: run_pro refused the shard at idx{i}: {refusal['reason']}")
        raise SystemExit(exit_code)
    try:
        rows = [json.loads(l) for l in tl.read_text().splitlines() if l.strip()]
        last = rows[-1]
        _append_timeline_all(out_dir, last, i, attempt)
        if last.get("secret_opt_in_required"):
            # Hard configuration error, NOT a transient: run_pro refused to inject the
            # provider key (OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS unset), so the task
            # never executed. Stop the whole autonomous run rather than retrying a
            # config error or counting an unexecuted task as LEGIT.
            log("FATAL: OPENROUTER_API_KEY was not injected into the task container "
                "(set OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1 for audited local smoke). Stopping.")
            raise SystemExit(2)
        base = {"iid": last.get("instance_id", "?"),
                "degraded": bool(last.get("evolution_degraded", False)), "row": last}
        if last.get("infra_suspect"):
            reason = str(last.get("infra_reason") or "")
            if reason in CAMPAIGN_FATAL_PROVENANCE_REASONS:
                # Provenance refusal: the same volume + seed would refuse every remaining task.
                log(f"FATAL: provenance refusal reason={reason}; stopping the shard "
                    f"(fix the volume/seed, or set OBO_ALLOW_EVOLVED_VOLUME=1 to run against a "
                    f"deliberately evolved volume and record it).")
                raise SystemExit(2)
            if reason == SETTINGS_MISMATCH:
                # The container's server serves other settings, or an open web route: so will the next one.
                log("FATAL: the task's server does not run on this shard's settings; stopping the shard "
                    f"(served_settings.json in the task's folder names what differs) :: {base['iid'][:46]}")
                raise SystemExit(2)
            if reason == DATA_ROOT_UNPROVEN:
                log("FATAL: data root ownership is unproven; use fresh volumes or reset them explicitly.")
                raise SystemExit(2)
            if reason in PERMANENT_INFRA:
                log(f"idx{i} permanent infra_suspect reason={reason}; recording non-run and continuing without retry")
                return {**base, "pb": 0, "ae": 0, "permanent_skip": True}
            # Task did not actually execute (e.g. a missing env volume, image
            # eviction). Never snapshot a non-run task as a LEGIT last-good: surface
            # as pb=None so the caller treats it as a failure (retry/stop).
            return {**base, "pb": None, "ae": None, "permanent_skip": False}
        return {**base, "pb": int(last.get("patch_bytes", 0)),
                "ae": int(last.get("api_errors", 0)), "permanent_skip": False}
    except Exception as e:
        log(f"!! timeline was not written after idx{i} (run_pro failure): {e}")
        return {"pb": None, "ae": None, "iid": "?", "degraded": False,
                "permanent_skip": False, "row": None}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)
    ap.add_argument("--end", type=int, required=True, help="inclusive")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--retry-wait", type=int, default=300, help="sleep before retrying a transient (s)")
    ap.add_argument("--max-retries", type=int, default=5, help="max retries for one task before stopping")
    ap.add_argument("--total-budget", type=float, default=None,
                    help="shard budget forwarded to run_pro. Default: DERIVED as "
                         "per_task_cost × scheduled tasks in [start, end]. run_pro treats "
                         "CUMULATIVE ledger spend as the shard budget (run_pro.py budget rail), "
                         "so a value equal to the per-task cap starves every task after the "
                         "first (shard_07: task 1 spent $47.38 of a $50 'total'). With parallel "
                         "workers the ceiling is a bounded in-flight overshoot, not strict.")
    ap.add_argument("--per-task-cost", type=float, default=50.0)
    ap.add_argument("--keep-images", type=int, default=2,
                    help="keep the N most recent completed OWN-task images loaded; older own images "
                         "are rmi'd (per-shard bookkeeping — a global newest-N window is ordered by "
                         "image BUILD date and races other shards)")
    ap.add_argument("--task-wall-timeout", type=int, default=9000,
                    help="kill run_pro + its obopro container and continue if one task exceeds this wall-clock "
                         "(s). The captured patch.diff is already on disk and run_pro writes the timeline row "
                         "before teardown, so a teardown stall under a loaded docker daemon does not hang the run.")
    ap.add_argument("--volume-suffix", help="explicit volume namespace; default: derived from --out-dir")
    ap.add_argument("--full-set", action="store_true", help="forward to run_pro (HF-split order)")
    ap.add_argument("--csv", default="", help="forward a custom task-order CSV to run_pro")
    ap.add_argument("--settings", default="", help="forward the settings profile to run_pro")
    ap.add_argument("--solve-model", default="", help="forward to run_pro")
    ap.add_argument("--model-name", default="", help="forward to run_pro")
    ap.add_argument("--review-slots", type=int, default=None, help="forward to run_pro")
    ap.add_argument("--review-effort", default="", help="forward to run_pro")
    ap.add_argument("--solve-timeout", type=int, default=None, help="forward to run_pro")
    ap.add_argument("--memory-mode", default="", help="forward to run_pro")
    ap.add_argument("--baseline", action="store_true", help="forward to run_pro (evolution off)")
    ap.add_argument("--allow-dirty-seed", action="store_true",
                    help="forward to run_pro: record and proceed with an unclean seed checkout")
    args = ap.parse_args()

    # v6.74.0 (C4): the shard budget is DERIVED from the schedule by default.
    # run_pro.py's budget rail compares CUMULATIVE ledger spend against
    # --total-budget, so a total equal to the per-task cap starves every task
    # after the first (verified root cause: shard_07 task 1 spent $47.38/$50 and
    # the second instance started exhausted).
    scheduled_tasks = max(1, int(args.end) - int(args.start) + 1)
    derived_budget = float(args.per_task_cost) * scheduled_tasks
    if args.total_budget is None:
        args.total_budget = derived_budget
        log(f"total-budget derived: ${derived_budget:.2f} "
            f"({scheduled_tasks} task(s) × ${args.per_task_cost:.2f}). "
            "NOTE: run_pro compares this against the volume's CUMULATIVE ledger — "
            "a narrowed-range resume on a spent volume must pass an explicit "
            "full-shard --total-budget (fable review r2 #2).")
    elif float(args.total_budget) <= float(args.per_task_cost) and scheduled_tasks > 1:
        log(f"error: --total-budget ${float(args.total_budget):.2f} <= --per-task-cost "
            f"${float(args.per_task_cost):.2f} with {scheduled_tasks} scheduled tasks — "
            "run_pro counts cumulative shard spend against this total, so every task "
            f"after the first would start exhausted. Pass a real shard budget "
            f"(derived: ${derived_budget:.2f}) or narrow the range.")
        return 2
    elif float(args.total_budget) < derived_budget:
        log(f"warning: --total-budget ${float(args.total_budget):.2f} is below "
            f"per_task_cost×tasks ${derived_budget:.2f}; later tasks may start with a "
            "reduced or exhausted remainder (cumulative shard accounting). "
            "With parallel workers this ceiling is a bounded in-flight overshoot, "
            "not a strict per-task guarantee.")

    if not provider_environment():
        log("error: neither OPENROUTER_API_KEY nor OPENAI_API_KEY is set"); return 2

    out_dir = assert_outside_repo(pathlib.Path(args.out_dir).expanduser(), REPO_ROOT)
    args.volume_suffix = vsuf = run_volume_suffix(out_dir, args.volume_suffix)
    lastgood = out_dir / "_lastgood"
    done_dir = out_dir / "done_idx"

    # Campaign-level provenance gate + record, BEFORE anything that costs money or touches the
    # SHARED docker daemon: the util-image pull, the volume reads (`knowledge_revisions`, `seed_stamp`)
    # and the baseline snapshot all now run AFTER admission. `--reset-state` stays a deliberate
    # ONE-OFF campaign action the operator passes to run_pro directly: forwarding it per
    # run_one() would wipe the carried volumes on every task and turn an evolution campaign
    # into a sequence of cold starts.
    manifest_path = out_dir / "auto_run_manifest.json"
    manifest = admit_benchmark_run(
        manifest_path,
        benchmark="swe_bench_pro",
        run_root=out_dir,
        repo_dir=REPO_ROOT,
        requested_task_ids=[str(i) for i in range(args.start, args.end + 1)],
        require_clean=not args.allow_dirty_seed,
        argv=sys.argv,
        dataset="ScaleAI/SWE-bench_Pro",
        output_paths={"run_root": str(out_dir), "manifest": str(manifest_path),
                      "summary": str(out_dir / "auto_summary.json"),
                      "ledger": str(out_dir / run_records.LEDGER),
                      "timeline_all": str(out_dir / "timeline_all.jsonl")},
        harness={"driver": "e1v2/auto_run.py", "volume_suffix": vsuf,
                 "solve_model": args.solve_model,
                 "per_task_cost": args.per_task_cost, "total_budget": args.total_budget},
        extra={"volume_seed_stamp": "", "start": args.start, "end": args.end,
               "outcome": "started"},
    )
    # On disk ALREADY (`admit_benchmark_run` writes before the gate can raise): a refusal must
    # leave a durable record of WHAT was refused, not just a line on a stderr a shard launcher
    # discards. The shared finalization seam then guarantees the FINAL typed outcome on every
    # exit path, including an unhandled one.

    results: list = []

    with finalize_run_manifest(manifest_path, manifest, outcome="completed") as final:
        def _finish(code: int, *, outcome: str, stopped_at=None, refusal=None) -> int:
            """Name the FINAL outcome; the shared seam writes the retained manifest."""
            try:
                ledger = run_records.read_ledger(out_dir / run_records.LEDGER) or {}
            except ValueError:
                ledger = {}
            manifest["extra"].update({
                "stopped_at": stopped_at,
                "task_count": len(results),
                "n_with_patch": sum(1 for r in results if int(r.get("patch_bytes") or 0) > 0),
                "assigned_count": len(ledger),
                "task_statuses": run_records.status_counts(ledger),
            })
            final.update({"outcome": outcome, "exit_code": int(code)})
            if refusal:
                final["refusal"] = refusal
            return code

        # Seed SHAPE, then the run's own scratch dir — both AFTER the manifest is persisted. A
        # worktree-pointer seed makes the provenance record describe a checkout the container
        # cannot use at all (`cp -a` copies the pointer verbatim); it is a filesystem assertion,
        # so running it before admission left that refusal with no durable record and made the
        # admission seam stop being the outer boundary.
        from devtools.benchmarks.swe_bench_pro.e1v2.run_pro import (
            assert_seed_is_git_directory,
            ensure_util_image,
        )
        try:
            assert_seed_is_git_directory(REPO_ROOT)
        except SeedShapeRefused as refused:
            log(f"FATAL: {refused}")
            return _finish(2, outcome="refused",
                           refusal={"stage": "seed_shape", "exit_code": 2,
                                    "reason": refused.reason})
        try:
            manifest["settings_source"], indices = claim_range(args, out_dir, done_dir, manifest.get("source") or {})
        except (SettingsRefused, run_records.ResultsFromAnotherRun) as refused:
            log(f"REFUSED: {refused}. The recorded results were not changed; correct the settings, use a new "
                "--out-dir, or move this folder aside.")
            return _finish(SETTINGS_REFUSED_EXIT, outcome="refused",
                           refusal={**refused.refusal, "exit_code": SETTINGS_REFUSED_EXIT})
        done_dir.mkdir(parents=True, exist_ok=True)

        # The utility image backs every snapshot/restore (below) and run_pro's state
        # reads, all with --pull=never. Guarantee it here — the first snapshot() runs
        # before any run_pro call, so run_pro's own preflight is too late — but AFTER
        # admission, because the pull mutates the SHARED docker daemon.
        ensure_util_image()
        log(f"START autonomous run idx{args.start}..{args.end} vsuf='{vsuf}'; current volume knowledge revisions={knowledge_revisions(vsuf)}")
        stamp = seed_stamp(vsuf)
        log(f"seed stamp (obo-repo{vsuf}): {stamp or '<absent: fresh volume>'}")
        manifest["extra"]["volume_seed_stamp"] = stamp

        log("capturing baseline last-good (= state before first task)...")
        if not snapshot(lastgood, vsuf):
            log("FATAL: baseline last-good snapshot incomplete — refusing to start without a "
                "valid rollback point (a transient would roll back to blank state). Check docker/volumes.")
            return _finish(3, outcome="refused",
                           refusal={"stage": "baseline_snapshot", "exit_code": 3,
                                    "reason": "lastgood_snapshot_incomplete"})

        own_images: list[str] = []   # image refs of completed own tasks, oldest first
        cleaned: set[str] = set()
        consecutive_exhausted = 0
        for i in indices:
            marker = done_dir / f"{i}.json"
            if marker.exists():
                rec = json.loads(marker.read_text(encoding="utf-8"))
                results.append(rec)
                log(f"idx{i} SKIP-DONE (sentinel exists; not re-solving) :: {str(rec.get('instance_id'))[:46]}")
                continue
            tries = 0
            exhausted = False
            while True:
                try:
                    r = run_one(i, out_dir, args, attempt=tries)
                except SystemExit as exc:
                    if exc.code == BUDGET_EXHAUSTED_EXIT or isinstance(exc, BudgetUnobserved):
                        reason = BUDGET_EXHAUSTED if exc.code == BUDGET_EXHAUSTED_EXIT else BUDGET_UNOBSERVED
                        log(f"STOP: {reason} before idx{i}; keeping recorded answers and volumes")
                        final["stop_reason"] = reason
                        _write_summary(out_dir, results, stopped_at=i)
                        return _finish(exc.code, outcome="stopped_early", stopped_at=i)
                    if exc.code == SETTINGS_REFUSED_EXIT:
                        return _finish(SETTINGS_REFUSED_EXIT, outcome="refused", stopped_at=i,
                                       refusal=child_refusal(out_dir))
                    # run_one raises SystemExit on a CAMPAIGN-fatal stop (volume-wide provenance
                    # refusal, missing container secret opt-in). That is a deliberate refusal, not
                    # a crash, and it carries the shard's real exit status — record both, then let
                    # it propagate exactly as before.
                    _finish(int(exc.code) if isinstance(exc.code, int) else 2,
                            outcome="refused", stopped_at=i,
                            refusal={"stage": "campaign_fatal_infra",
                                     "exit_code": int(exc.code) if isinstance(exc.code, int) else 2,
                                     "reason": "run_one_campaign_fatal"})
                    raise
                pb, ae, row = r["pb"], r["ae"], (r.get("row") or {})
                # run_pro writes the ledger before its timeline. Event counts alone can't tell
                # a genuine empty answer from a task that the provider ended after two events.
                ledger = run_records.read_ledger(out_dir / run_records.LEDGER) or {}
                recorded = ledger.get(r["iid"]) or {}
                infra_cut = bool(row.get("oom")) or ("TIMEOUT" in (row.get("flags") or []))
                genuine_0b = pb == 0 and not r["permanent_skip"] and run_records.genuine_no_patch(recorded)
                ok = (pb is not None) and (pb > 0 or genuine_0b or r["permanent_skip"])
                if not ok or r["permanent_skip"]:
                    reason = _rollback(lastgood, vsuf, row, args.total_budget)
                    if reason:
                        final["stop_reason"] = reason
                        _write_summary(out_dir, results, stopped_at=i)
                        if reason == BUDGET_EXHAUSTED:
                            log(f"STOP: shard budget exhausted at idx{i}; keeping the attempt and volumes")
                            return _finish(BUDGET_EXHAUSTED_EXIT, outcome="stopped_early", stopped_at=i)
                        log(f"STOP: {reason} at idx{i}. No retry. Check {vsuf} volumes and usage.sqlite "
                            "before resuming. An interrupted restore requires recovery or an explicit reset.")
                        code = 2 if reason == BUDGET_UNOBSERVED else 4
                        return _finish(code, outcome="stopped_early", stopped_at=i,
                                       refusal={"stage": "restore_lastgood", "exit_code": code, "reason": reason})
                if not ok:
                    kind = "run_pro-failure" if pb is None else \
                        f"TRANSIENT(0B,api_err={ae},n_events={row.get('n_events', '?')},infra_cut={infra_cut})"
                    tries += 1
                    if tries > args.max_retries:
                        # Retries exhausted on a task that keeps failing to execute
                        # (e.g. deterministic OOM). Record THIS failed attempt as the
                        # final result with full disclosure and move on — one
                        # pathological instance must not stop the whole shard.
                        exhausted = True
                        log(f"idx{i} EXHAUSTED_RETRIES ({args.max_retries}): recording final "
                            f"failure (patch=0B) and continuing :: {str(r['iid'])[:46]}")
                    else:
                        log(f"idx{i} {kind} - retry {tries}/{args.max_retries} after "
                            f"{args.retry_wait}s; restored last-good")
                        time.sleep(args.retry_wait)
                        continue
                if ok and r["permanent_skip"]:
                    log(f"idx{i} SKIP_PERMANENT_INFRA: patch={pb}B api_err={ae} degraded={r['degraded']} :: {str(r['iid'])[:46]}")
                elif ok:
                    if not snapshot(lastgood, vsuf):
                        log(f"STOP: incomplete checkpoint after idx{i}; keeping the recorded answer and volumes")
                        return _finish(3, outcome="stopped_early", stopped_at=i,
                                       refusal={"stage": "snapshot", "exit_code": 3,
                                                "reason": "lastgood_snapshot_incomplete"})
                    tag = "LEGIT" if pb > 0 else "LEGIT-0B(genuine)"
                    log(f"idx{i} {tag}: patch={pb}B api_err={ae} n_events={row.get('n_events', '?')} "
                        f"knowledge_rows={knowledge_revisions(vsuf)} degraded={r['degraded']} :: {str(r['iid'])[:46]}")
                # exhausted path: volumes already restored above
                attempt_id = (recorded.get("details") or {}).get("attempt_id")
                rec = {"idx": i, "instance_id": r["iid"], "attempt_id": attempt_id,
                       "patch_bytes": pb if pb is not None else 0,
                       "api_err": ae, "retries": min(tries, args.max_retries),
                       "evolution_degraded": r["degraded"],
                       "permanent_skip": r["permanent_skip"], "genuine_0b": genuine_0b,
                       "exhausted_retries": exhausted, "infra_cut": infra_cut,
                       "served_settings": row.get("served_settings") or {"available": False}}
                results.append(rec)
                try:
                    if attempt_id:
                        marker.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
                except Exception as e:
                    log(f"!! done-sentinel write failed for idx{i}: {e}")
                ref = str(row.get("image_ref") or "")
                if ref and ref not in own_images:
                    own_images.append(ref)
                keep = max(1, args.keep_images)
                for old in own_images[:-keep]:
                    if old not in cleaned:
                        _rmi(old)
                        cleaned.add(old)
                if r["degraded"]:
                    log(f"idx{i}: evolution degraded (benign telemetry); run continues")
                consecutive_exhausted = consecutive_exhausted + 1 if exhausted else 0
                if consecutive_exhausted >= 2:
                    log("two consecutive tasks exhausted retries — provider/infra is likely down; stopping shard.")
                    _write_summary(out_dir, results, stopped_at=i)
                    return _finish(1, outcome="stopped_provider_down", stopped_at=i)
                break

        _write_summary(out_dir, results, stopped_at=None)
        log(f"DONE idx{args.start}..{args.end}: {len(results)} tasks, volume knowledge revisions={knowledge_revisions(vsuf)}")
        return _finish(0, outcome="completed")


def _write_summary(out_dir: pathlib.Path, results: list, stopped_at) -> None:
    s = {"completed": [{k: v for k, v in row.items() if k != "served_settings"} for row in results],
         "served_settings": served_settings_summary(results), "stopped_at": stopped_at,
         "n_done": len(results), "n_with_patch": sum(1 for r in results if r.get("patch_bytes", 0) > 0),
         "n_genuine_0b": sum(1 for r in results if r.get("genuine_0b")),
         "n_permanent_skip": sum(1 for r in results if r.get("permanent_skip")),
         "n_exhausted_retries": sum(1 for r in results if r.get("exhausted_retries")),
         "total_retries": sum(r.get("retries", 0) for r in results)}
    (out_dir / "auto_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())

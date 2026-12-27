#!/usr/bin/env python3
"""Copy ProgramBench submissions into a separate run dir for targeted eval.

Creates a minimal ``programbench eval``-compatible tree::

    <dest_run>/<instance_id>/submission.tar.gz

Only instances with a non-empty ``submission.tar.gz`` in the source run are copied.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tempfile
import uuid
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from devtools.benchmarks.common.manifests import write_json
from devtools.benchmarks.common.run_roots import assert_outside_repo, live_data_roots, run_root, safe_benchmark_id
from devtools.benchmarks.programbench.programbench_adapter import REDO_PENDING, copy_submissions
from devtools.benchmarks.programbench.run_programbench_e2e import TASK_CHECKPOINT_BASENAME, _has_task_files, _load_instances
from devtools.benchmarks.swe_bench_pro.run_records import CONFIGURATION
from ouroboros.tool_access_paths import paths_overlap_casefold


def _parse_instance_ids(raw: str) -> list[str]:
    return [part.strip() for part in str(raw or "").split(",") if part.strip()]


def export_submissions(
    *,
    source_run: pathlib.Path,
    dest_run: pathlib.Path,
    instance_ids: list[str],
    overwrite: bool,
    shuffle: bool = False,
) -> dict[str, Any]:
    """Stage the entire export before moving a previous tree, including all grader output."""
    if dest_run.is_symlink():
        raise ValueError("the export destination cannot be a link")
    source_run, dest_run = source_run.resolve(), dest_run.resolve()
    if paths_overlap_casefold(source_run, dest_run):
        raise ValueError("source and destination runs must not overlap")
    if not source_run.is_dir() or not instance_ids:
        raise ValueError("choose an existing source run and at least one instance")
    if (source_run / REDO_PENDING).exists():
        raise ValueError("finish preparing the interrupted redo before exporting from this folder")
    archive = None
    if dest_run.exists() and any(dest_run.iterdir()):
        if not overwrite:
            raise ValueError("choose an empty destination or use --overwrite to archive the old export")
        if (any((dest_run / name).exists() for name in (CONFIGURATION, REDO_PENDING, "run_manifest.json"))
                or _has_task_files(dest_run, TASK_CHECKPOINT_BASENAME)):
            raise ValueError("a solve run cannot be replaced by an export")
        archive = dest_run.with_name(f"{dest_run.name}.previous-{uuid.uuid4().hex}")

    dest_run.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=dest_run.parent) as staging:
        fresh = pathlib.Path(staging) / "run"
        fresh.mkdir()
        copied, missing = copy_submissions(source_run, fresh, instance_ids)
        summary = {
            "source_run": str(source_run), "dest_run": str(dest_run),
            "requested": len(instance_ids), "copied": len(copied), "missing_submission": len(missing),
            "copied_ids": sorted(copied), "missing_ids": sorted(missing),
            "skipped_existing": 0, "skipped_ids": [],
            **({"archived_run": str(archive)} if archive else {}),
        }
        write_json(fresh / "export_manifest.json", summary)
        write_json(fresh / "instance_order.json", {
            "count": len(instance_ids), "shuffle": shuffle, "shuffle_seed": 42 if shuffle else None,
            "instance_ids": instance_ids, "exported_from": str(source_run),
        })
        if archive:
            dest_run.rename(archive)
        elif dest_run.exists():
            dest_run.rmdir()  # Only an empty directory. Windows cannot rename over one.
        try:
            fresh.rename(dest_run)
        except BaseException:
            if archive and not dest_run.exists():
                archive.rename(dest_run)
            raise
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Export ProgramBench submissions to a separate run dir")
    parser.add_argument("--repo-dir", default=str(pathlib.Path(__file__).resolve().parents[3]))
    parser.add_argument("--source-run-id", required=True, help="existing run under bench_runs/programbench/")
    parser.add_argument("--dest-run-id", required=True, help="export run id (created under bench_runs/programbench/)")
    parser.add_argument("--instance-id", action="append", default=[], help="repeatable instance id filter")
    parser.add_argument("--instance-ids", default="", help="comma-separated instance ids")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--slice", default="", dest="slice_spec", help="e.g. 0:25 or 50:65")
    parser.add_argument("--filter", default="", dest="filter_spec")
    parser.add_argument("--overwrite", action="store_true", help="archive the whole previous export beside its replacement")
    args = parser.parse_args()

    repo_dir = pathlib.Path(args.repo_dir).expanduser().resolve(strict=False)
    base = run_root("programbench", ".")
    source_run = assert_outside_repo(base / safe_benchmark_id(args.source_run_id, field="source run id"), repo_dir)
    dest_run = base / safe_benchmark_id(args.dest_run_id, field="destination run id")
    checked = assert_outside_repo(dest_run, repo_dir)
    if checked.parent != base or any(paths_overlap_casefold(root, checked) for root in (repo_dir, *live_data_roots())):
        parser.error("choose a destination under the benchmark root, separate from the checkout and live data")

    explicit = list(args.instance_id or []) + _parse_instance_ids(args.instance_ids)
    if explicit:
        instance_ids = explicit
    else:
        instances = _load_instances(
            difficulty="",
            filter_spec=str(args.filter_spec or ""),
            slice_spec=str(args.slice_spec or ""),
            instance_id="",
            shuffle=bool(args.shuffle),
        )
        instance_ids = [str(item["instance_id"]) for item in instances]

    if not instance_ids:
        raise SystemExit("no instance ids selected")

    try:
        summary = export_submissions(source_run=source_run, dest_run=dest_run, instance_ids=instance_ids,
                                     overwrite=args.overwrite, shuffle=args.shuffle)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summary, indent=2))
    print(dest_run)
    return 0 if summary["copied"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Generate tests/protected_tests.json: the tests no retirement rule may take.

    GH_TOKEN=... python -m devtools.protected_tests [--since 2026-10-22] [--keep-list keep.csv]

The file has three sections:

files      Whole files: the gate floor (`test_selection.FLOOR_TESTS`, read live), then the release,
           security, process-safety and system witnesses of a keep list. A rerun without
           --keep-list carries these rows over, so the file is its own source.
functions  `file::qualname` -> issue numbers: every function named in a post-merge-red, FLAKY or
           ACCEPTED record created since `since`, from issue bodies (read-only), the verdict tables
           CI publishes and the post-merge check's classifications (read-only), and
           `tests/accepted_failures.json`. A verdict row that names no issue carries the workflow
           run that reported it. Such a function keeps all its cases: it is never deleted
           or trimmed, and folded only with every case and its real process intact.
witnesses  `file::qualname` -> issue numbers: functions that cite an issue in their docstring or
           body at this tree. A row of a keep list that only cites an issue is one of these, not
           a whole file. The closest witness of a cited defect stays; its cartesian rows may go.
           The census finds citations in the source itself; this section is for a reader.

A retirement step subtracts `files` and `functions` mechanically, and the census marks what it
spared. The file is rewritten in place and bounded by `since` (about 140 KB for one release
cycle). `gh` must see GH_TOKEN; a failed query fails the run rather than protect less. A verdict
artifact can be read only while its retention lasts (a run's table 90 days, the check after a
merge 14); an expired one is skipped and counted, and a red it named lives on in its issue.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import subprocess
import zipfile
import zlib
from collections import defaultdict
from pathlib import Path

from devtools.test_census import function_key, scan_tests
from ouroboros.test_selection import FLOOR_TESTS

REPOSITORY = "razzant/ouroboros"
FLOOR_REASON = "gate floor"
NODE_ID = re.compile(r"((?:\w+/)*test_\w+\.py)::((?:\w+::)*test_\w+)")
# The artifacts a verdict stands in: a run's table (ci.yml's test-verdict job and its macOS leg) and
# the evidence of the check after a merge (post-merge.yml), carrying classification.json.
VERDICT_PREFIXES = ("test-verdict-", "macos-verdict-", "post-merge-evidence-")
PAGE = 100  # GitHub's largest artifact page; the scan stops at the file's since, GitHub listing newest first.


def _api(path: str) -> bytes:
    """One `gh api` GET: GitHub's own client, which follows an artifact's storage redirect."""
    return subprocess.run(["gh", "api", path], capture_output=True, check=True).stdout


def fetch_records(repository: str, since: str) -> list:
    """Issue bodies of the records since `since`: post-merge reds, ACCEPTED and FLAKY reports."""
    records = {}
    for label, words in (("post-merge-red", ""), ("not-a-product-bug", ""), ("", "flaky ")):
        command = ["gh", "issue", "list", "--repo", repository, "--state", "all", "--limit", "1000",
                   "--json", "number,body", "--search", f"{words}created:>={since}"]
        done = subprocess.run(command + (["--label", label] if label else []), capture_output=True, text=True,
                              encoding="utf-8", check=True)
        records.update({record["number"]: record for record in json.loads(done.stdout)})
    return [records[number] for number in sorted(records)]


def fetch_verdicts(repository: str, since: str, *, read=_api) -> tuple[list, list]:
    """(verdicts, skipped) of the runs published since `since`, over `read(api path) -> bytes`.

    A run's verdict table (`test-verdict-<run>-<attempt>`, `macos-verdict-...`) and the check after
    a merge (`post-merge-evidence-<leg>-...`, carrying `classification.json`) name the tests a real
    run failed on, whether or not an issue names them. GitHub lists the artifacts newest first, so
    the scan stops at the first row older than `since`; an expired artifact is skipped and counted,
    a retention shorter than the release cycle cannot be read back, and its reds live on in their
    issues. A failed query fails the run rather than protect less.
    """
    verdicts, skipped, page = [], [], 1
    while True:
        listed = json.loads(read(f"repos/{repository}/actions/artifacts?per_page={PAGE}&page={page}"))
        artifacts = listed.get("artifacts") if isinstance(listed, dict) else None
        if not isinstance(artifacts, list):
            raise ValueError("invalid artifact listing")
        older = False
        for artifact in artifacts:
            name = str(artifact.get("name") or "")
            created = str(artifact.get("created_at") or "")
            if created and created[:10] < since:
                older = True  # newest first: every row after this one is older than the file's since
                continue
            if not name.startswith(VERDICT_PREFIXES):
                continue
            if artifact.get("expired"):
                skipped.append(f"{name}: expired")
                continue
            artifact_id = artifact.get("id")
            if type(artifact_id) is not int or artifact_id <= 0:
                skipped.append(f"{name}: its listing row names no artifact")
                continue
            try:
                table = _verdict_table(read(f"repos/{repository}/actions/artifacts/{artifact_id}/zip"))
            except (ValueError, KeyError, TypeError, AttributeError, zipfile.BadZipFile, zlib.error):
                skipped.append(f"{name}: its archive is unreadable")
                continue
            if table is None:
                skipped.append(f"{name}: it carries no verdict")
                continue
            run = (artifact.get("workflow_run") or {}).get("id")
            if type(run) is not int or run <= 0:
                skipped.append(f"{name}: its listing row names no run")
                continue
            verdicts.append({"run": run, "table": table})
        if older or len(artifacts) < PAGE:
            return verdicts, skipped
        total = listed.get("total_count")
        if type(total) is int and page * PAGE >= total:
            return verdicts, skipped
        page += 1


def _verdict_table(archive: bytes) -> dict | None:
    """The verdict an artifact carries: a run's `test-verdict.json` or the post-merge check's
    `classification.json` — the shallowest member of either name; None when it carries neither."""
    with zipfile.ZipFile(io.BytesIO(archive)) as package:
        for wanted in ("test-verdict.json", "classification.json"):
            members = [entry for entry in package.namelist() if entry.rpartition("/")[2] == wanted]
            if members:
                table = json.loads(package.read(min(members, key=lambda entry: entry.count("/"))).decode("utf-8"))
                if isinstance(table, dict):
                    return table
    return None


def verdict_functions(verdicts: list) -> dict:
    """`file::qualname` -> the runs that reported it: the FLAKY, ACCEPTED and FAILED rows of a run's
    verdict table (`nodeid`) and of the check after a merge's classification (`id`) name a function
    whatever parametrize case they named. A never-run test failed on nothing; a lint, size or lane
    id is no function. A verdict row carries no issue: the run is its provenance.
    """
    named = defaultdict(set)
    for verdict in verdicts:
        run, table = verdict.get("run"), verdict.get("table") or {}
        for section in ("flaky", "accepted", "failed"):
            for row in table.get(section) or ():
                node = (row.get("nodeid") or row.get("id")) if isinstance(row, dict) else None
                if isinstance(node, str):
                    key = "::".join(function_key(node))
                    if NODE_ID.fullmatch(key):
                        named[key].add(run)
    return {key: sorted(numbers) for key, numbers in named.items()}


def named_functions(records: list, accepted: list, verdicts: list = ()) -> dict:
    """`file::qualname` -> issue numbers and the runs that reported a verdict, whatever case a record named."""
    named = defaultdict(set)
    for record in records:
        for match in NODE_ID.finditer(record.get("body") or ""):
            named[f"tests/{match[1].rpartition('tests/')[2]}::{match[2]}"].add(record["number"])
    for entry in accepted:
        named["::".join(function_key(entry["nodeid"]))].add(entry["issue"])
    for key, runs in verdict_functions(verdicts).items():
        named[key].update(runs)
    return {key: sorted(numbers) for key, numbers in named.items()}


def keep_list_files(path: Path) -> dict:
    """Whole-file rows of a keep list (columns file, reason); a row citing an issue is no whole file."""
    with path.open(newline="", encoding="utf-8") as stream:
        return {row["file"]: row["reason"].split(" (")[0] for row in csv.DictReader(stream)
                if not row["reason"].startswith("cites issue")}


def protected_files(root: Path, previous: dict, keep_list: dict) -> dict:
    """The whole-file section; a file that left the floor or the tree leaves with it."""
    files = {path: why for path, why in previous.items() if not why.startswith(FLOOR_REASON)}
    files.update(keep_list)
    files.update({path: f"{FLOOR_REASON}: {why}" for path, why in FLOOR_TESTS.items()})
    return {path: why for path, why in files.items() if (root / path).is_file()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path("."), help="checkout the set is generated for")
    parser.add_argument("--since", help="oldest record date, default: the date in the existing file")
    parser.add_argument("--keep-list", type=Path, help="CSV of whole-file keep rows to add (columns file, reason)")
    parser.add_argument("--repository", default=REPOSITORY)
    args = parser.parse_args(argv)
    output = args.root / "tests" / "protected_tests.json"
    previous = json.loads(output.read_text(encoding="utf-8")) if output.is_file() else {}
    since = args.since or previous.get("since")
    if not since:
        parser.error("--since is required until the file exists")
    accepted = json.loads((args.root / "tests" / "accepted_failures.json").read_text(encoding="utf-8"))["entries"]
    records = fetch_records(args.repository, since)
    verdicts, skipped = fetch_verdicts(args.repository, since)
    functions = named_functions(records, accepted, verdicts)
    rows = scan_tests(args.root)
    witnesses = {f"{row['file']}::{row['qual']}": [int(number) for number in row["cited"].split()]
                 for row in rows if row["cited"] and not row["lane_marked"]}
    keep_list = keep_list_files(args.keep_list) if args.keep_list else {}
    files = protected_files(args.root, previous.get("files", {}), keep_list)
    output.write_text(json.dumps({"format": 1, "since": since, "files": files, "functions": functions,
                                  "witnesses": witnesses}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    known = {f"{row['file']}::{row['qual']}" for row in rows}
    print(f"{len(records)} records since {since}; {len(verdicts)} verdicts"
          + (f" ({len(skipped)} verdict artifacts skipped)" if skipped else "")
          + f"; {len(files)} files, {len(functions)} named functions "
          f"({len(set(functions) - known)} not statically visible at this tree), {len(witnesses)} witnesses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

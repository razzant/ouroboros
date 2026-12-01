"""One-off ordinary UI qualification. No route to a complete or implicit selection."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


ALLOWLIST = Path(__file__).with_name("allowlist.json")
PATH = r"tests/(?:[A-Za-z0-9_]+/)*test_[A-Za-z0-9_]+\.py"
SELECTOR = re.compile(PATH + r"(?:::(?:[A-Za-z_][A-Za-z0-9_]*::)*test_[A-Za-z0-9_]+)?")
CASE_KEY = re.compile(r"\[case-sha256-[0-9a-f]{64}\]")
SOURCE_FILE = r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.py"
SOURCE_LOCATION = re.compile(SOURCE_FILE + r":[1-9][0-9]{0,7}")
ERROR_TYPE = re.compile(r"[A-Za-z_][A-Za-z_0-9]{0,79}")
PHASES = ("setup", "call", "teardown", "crash")
REVIEWED_ALLOWLIST_SHA256 = "3140004cfdf6f343d9ad79bccb443169e12e994565d4348cc3b080b48df152d7"
REVIEWED_OMISSIONS = {"count": 46, "summary_sha256": "c74c02513455fd73a23ae373f6d403c22608e6f7d114092631bed22cdd30a64a"}
CADDY_FILES = {"tests/test_separate_ui_browser.py", "tests/test_client_views_browser.py"}
AUX_LANES = frozenset({"integration", "credential_required", "skill_smoke", "ui_browser_docker",
                       "portable_detail", "size_ratchet"})
STATES = {"passed", "failed", "skipped", "xfailed", "xpassed", "unrun"}


class Refusal(ValueError):
    """Public error with no raw selectors, fixture text, or exception bodies."""


def need(value, message):
    if not value:
        raise Refusal(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        need(key not in result, "Duplicate JSON key")
        result[key] = value
    return result


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_keys)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_suffix(".tmp")
    stage.write_text(json.dumps(value, sort_keys=True, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
    stage.replace(path)


def plan():
    read_env = lambda key: os.environ.get(key, "")
    need(read_env("GITHUB_ACTIONS") == "true" and read_env("RUNNER_ENVIRONMENT") == "github-hosted"
         and read_env("GITHUB_EVENT_NAME") == "workflow_dispatch"
         and read_env("GITHUB_REPOSITORY") == "razzant/ouroboros"
         and read_env("GITHUB_REF").startswith("refs/heads/"), "Only manual runs on the repository's hosted runners")
    product, carrier = read_env("PRODUCT_SHA"), read_env("GITHUB_SHA")
    run, attempt = read_env("GITHUB_RUN_ID"), read_env("GITHUB_RUN_ATTEMPT")
    need(all(re.fullmatch(r"[0-9a-f]{40}", sha) for sha in (product, carrier)) and product != carrier,
         "Product and QA carrier must be two distinct pinned commits")
    need(all(re.fullmatch(r"[1-9][0-9]*", n) for n in (run, attempt)), "Missing Actions run identity")
    raw = ALLOWLIST.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    need(read_env("DIAGNOSTIC") == "ordinary-pr4652-" + digest, "No matching explicit approval of this allowlist digest")
    scope = json.loads(raw, object_pairs_hook=unique_keys)
    need(type(scope) is dict and set(scope) <= {"ui_browser", "browser"} and "ui_browser" in scope,
         "Expected ui_browser and optional browser selector lists")
    shards, used_paths = [], set()
    for lane, count in (("ui_browser", 14), ("browser", 1)):
        selectors = scope.get(lane, [])
        need(type(selectors) is list and (selectors or lane == "browser"), "Missing or empty ordinary UI allowlist")
        files = defaultdict(list)
        for selector in selectors:
            need(type(selector) is str and SELECTOR.fullmatch(selector), "Bad selector; expected an exact test file/function")
            files[selector.split("::", 1)[0]].append(selector)
        need(len(selectors) == len(set(selectors)) and not used_paths.intersection(files),
             "Duplicate selector or a file assigned to both lanes")
        need(all(path not in ids or ids == [path] for path, ids in files.items()),
             "Whole-file selector overlaps a function in that file")
        used_paths.update(files)
        count = min(count, len(files))
        for offset in range(count):
            paths = sorted(files)[offset::count]
            shards.append({"index": len(shards) + 1, "lane": lane, "files": paths,
                           "selectors": sorted(s for path in paths for s in files[path])})
    return {"scope": "PARTIAL_ORDINARY_BY_DESIGN", "product_sha": product, "carrier_sha": carrier,
            "allowlist_sha256": digest, "run_id": run, "run_attempt": attempt, "shards": shards,
            "excluded": ["All tests outside the approved positive selectors; no full-lane collection.",
                         "Active-content reproduction, live-provider and unrelated batteries.",
                         "Non-Ubuntu/native-device lanes and automatic test retries."]}


def assignment(manifest, index):
    need(1 <= index <= len(manifest["shards"]), "Unassigned shard")
    return manifest["shards"][index - 1]


def bind(manifest):
    return {key: value for key, value in manifest.items() if key not in ("shards", "excluded")}


def git(*args):
    return subprocess.run(["git", "--no-optional-locks", *args], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout.strip()


def verify_source(manifest, shard):
    root = Path.cwd().resolve()
    need(Path(git("rev-parse", "--show-toplevel")).resolve() == root
         and git("rev-parse", "HEAD") == manifest["product_sha"], "Wrong product checkout")
    need(not git("status", "--porcelain=v1", "--untracked-files=all"), "Product checkout is not clean")
    paths = shard["files"]
    need(bool(paths) and set(git("ls-files", "--", *paths).splitlines()) == set(paths), "Untracked or absent test path")
    need(all((root / path).is_file() and (root / path).resolve() == root / path for path in paths),
         "Selected path is not a regular non-symlink test module")


def matching(node, allowed):
    stem = node.split("[", 1)[0]
    path, separator, _ = stem.partition("::")
    return (stem if stem in allowed else path if path in allowed else None) if separator else None


def public_node(node):
    """Same key for this attempt and a later collection from original pytest nodeids."""
    stem, pattern, value = node.partition("[")
    if "::" not in stem or not SELECTOR.fullmatch(stem):
        return None
    if not pattern:
        return stem
    # Always hash the exact full id, even when the parameter label looks harmless.
    digest = hashlib.sha256(node.encode("utf-8", "surrogatepass")).hexdigest()
    return f"{stem}[case-sha256-{digest}]"


def public_node_valid(node, allowed):
    if type(node) is not str or not matching(node, allowed):
        return False
    stem, bracket, tail = node.partition("[")
    return bool(SELECTOR.fullmatch(stem) and (not bracket or CASE_KEY.fullmatch(bracket + tail)))


def error_type(value):
    return value if type(value) is str and ERROR_TYPE.fullmatch(value) else None


def collection_failure(node, selected_files):
    module = node.split("::", 1)[0] if type(node) is str else None
    return {"phase": "collection", "module": module if module in selected_files else None}


def failure_location(tb, root, tracked, line_counts):
    """Nearest verifiable repository frame to the failure, not a traceback or a diagnosis."""
    location = None
    while tb is not None:
        path = Path(tb.tb_frame.f_code.co_filename)
        line, tb = tb.tb_lineno, tb.tb_next
        try:
            relative = path.relative_to(root).as_posix()
            if relative not in tracked or not re.fullmatch(SOURCE_FILE, relative):
                continue
            if path.resolve(strict=True) != root / relative or not path.is_file():
                continue
            if relative not in line_counts:
                line_counts[relative] = len(path.read_bytes().splitlines())
            if 0 < line <= line_counts[relative]:
                location = f"{relative}:{line}"
        except (OSError, RuntimeError, ValueError):
            continue
    return location


def worker(manifest, shard, private):
    # Only the keyless test child in the approved hosted runner imports pytest.
    verify_source(manifest, shard)
    sys.path.insert(0, str(Path.cwd()))  # Same checkout imports as `python -m pytest`.
    import pytest

    allowed = set(shard["selectors"])
    need(allowed and shard["files"], "There is no runnable selection")
    root = Path.cwd().resolve()
    binding = bind(manifest)
    listed = private / "listed.txt"
    listed.write_text("\n".join(sorted(allowed)) + "\n", encoding="ascii")

    class Fence:
        tracked = None
        line_counts = {}

        def diagnose(self, **facts):
            entry = {"binding": binding, "index": shard["index"], **facts}
            try:
                with (private / "diagnostics.jsonl").open("a", encoding="ascii") as stream:
                    stream.write(json.dumps(entry, ensure_ascii=True) + "\n")
            except OSError:
                pass  # Missing supplemental evidence stays unknown and cannot change the test result.

        def pytest_collectreport(self, report):
            if report.failed:
                self.diagnose(**collection_failure(report.nodeid, shard["files"]))

        @pytest.hookimpl(hookwrapper=True, tryfirst=True)
        def pytest_runtest_makereport(self, item, call):
            outcome = yield
            report = outcome.get_result()
            if not report.failed or call.excinfo is None or report.when not in PHASES:
                return
            node = public_node(item.nodeid)
            if not public_node_valid(node, allowed):
                return
            try:
                if self.tracked is None:
                    self.tracked = set(git("-C", str(root), "ls-files", "-z").split("\0"))
                location = failure_location(call.excinfo.tb, root, self.tracked, self.line_counts)
            except (AttributeError, OSError, ValueError, subprocess.SubprocessError):
                return  # No provable location; the native failure record still supplies phase and type.
            if location is not None:
                self.diagnose(nodeid=node, phase=report.when, error_type=error_type(call.excinfo.type.__name__),
                              location=location)

        def accepts(self, item):
            return (matching(item.nodeid, allowed) and item.get_closest_marker(shard["lane"])
                    and not any(item.get_closest_marker(mark) for mark in AUX_LANES))

        @pytest.hookimpl(trylast=True)
        def pytest_collection_finish(self, session):
            self.ids = {item.nodeid for item in session.items}
            if len(self.ids) != len(session.items) or any(not self.accepts(item) for item in session.items):
                raise pytest.UsageError("Ordinary scope refused the collected items")
            write(private / "collection.json", {**bind(manifest), "shard": shard, "ids": sorted(self.ids)})

        @pytest.hookimpl(tryfirst=True)
        def pytest_runtest_protocol(self, item, nextitem):
            if item.nodeid not in getattr(self, "ids", ()) or not self.accepts(item):
                raise pytest.UsageError("No positive assignment for this test")

    return int(pytest.main(["-o", "addopts=", "-m", shard["lane"], "-q", "--tb=no", "--timeout=900",
                            "--session-timeout=4500", "--ci-listed", str(listed),
                            "--ci-evidence-dir", str(private / "native"), *shard["files"]], plugins=[Fence()]))


def run(manifest, shard, private):
    verify_source(manifest, shard)
    private.mkdir(exist_ok=False)
    # The inherited wrapper isolates configuration and owns cleanup; neither stdout/stderr nor its raw
    # evidence leave RUNNER_TEMP. No ci_retry: its whole-file fallback is wrong for an ordinary subset.
    command = ["xvfb-run", "-a", sys.executable, "-I", "-S", "scripts/safe_test.py",
               "--timeout", "5100", "--evidence-dir", str(private / "raw"), "--",
               sys.executable, str(Path(__file__).resolve()), "worker", str(shard["index"]), str(private)]
    code = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    write(private / "exit.json", {**bind(manifest), "code": code})
    print(f"Ordinary shard {shard['index']}: test process exit {code}; see structured proof, not raw logs.")
    return 0 if code == 0 else 1


def maybe_read(path):
    try:
        return read(path)
    except (OSError, ValueError, UnicodeError):
        return None


def jsonl(path):
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if type(row) is dict:
                    yield row
    except (OSError, UnicodeError):
        return


def case(node, rows, locations):
    key = public_node(node)
    useful = [row for row in rows if row.get("phase") in PHASES
              and row.get("outcome") in ("passed", "failed", "skipped")]
    passed = {row["phase"] for row in useful if row["outcome"] == "passed" and not row.get("is_subtest")}
    if any(row["outcome"] == "failed" for row in useful):
        outcome = "failed"
    elif any(row["outcome"] == "skipped" for row in useful):
        outcome = "xfailed" if any(row.get("wasxfail") for row in useful) else "skipped"
    elif {"setup", "call", "teardown"} <= passed:
        outcome = "xpassed" if any(row.get("wasxfail") for row in useful) else "passed"
    else:
        outcome = "unrun"
    failures = []
    for row in useful:
        if row["outcome"] == "failed":
            phase, kind = row["phase"], error_type(row.get("error_type"))
            # Native subtest reports do not give the identity of a specific subtest.
            matches = () if row.get("is_subtest") else locations.get((key, phase, kind), ())
            failures.append({"phase": phase, "error_type": kind,
                             "location": next(iter(matches)) if len(matches) == 1 else None})
    return {"nodeid": key, "outcome": outcome, "phases": sorted({row["phase"] for row in useful}),
            "error_types": sorted({row["error_type"] for row in failures if row["error_type"]}),
            "failures": failures}


def diagnostics(private, bound, shard, allowed):
    locations, failures = defaultdict(set), []
    for row in jsonl(private / "diagnostics.jsonl"):
        if row.get("binding") != bound or row.get("index") != shard["index"]:
            continue
        node, phase, location = row.get("nodeid"), row.get("phase"), row.get("location")
        if phase == "collection":
            failures.append(collection_failure(row.get("module"), shard["files"]))
        elif (phase in PHASES and public_node_valid(node, allowed) and type(location) is str
              and SOURCE_LOCATION.fullmatch(location)):
            locations[node, phase, error_type(row.get("error_type"))].add(location)
    return locations, failures


def public_case_valid(row, allowed):
    if (type(row) is not dict or set(row) != {"nodeid", "outcome", "phases", "error_types", "failures"}
            or not public_node_valid(row["nodeid"], allowed) or type(row["outcome"]) is not str
            or row["outcome"] not in STATES):
        return False
    phases, failures = row["phases"], row["failures"]
    if (type(phases) is not list or any(phase not in PHASES for phase in phases)
            or type(failures) is not list or bool(failures) != (row["outcome"] == "failed")):
        return False
    for detail in failures:
        if (type(detail) is not dict or set(detail) != {"phase", "error_type", "location"}
                or detail["phase"] not in phases or detail["error_type"] != error_type(detail["error_type"])
                or (detail["location"] is not None and (type(detail["location"]) is not str
                    or not SOURCE_LOCATION.fullmatch(detail["location"])))):
            return False
    return row["error_types"] == sorted({detail["error_type"] for detail in failures if detail["error_type"]})


def state(key):
    value = os.environ.get(key, "")
    return value if value in {"success", "failure", "skipped", "cancelled"} else "unknown"


def report(manifest, shard, private, public):
    bound = bind(manifest)
    snapshot = maybe_read(private / "collection.json")
    ids = snapshot.get("ids") if isinstance(snapshot, dict) else None
    allowed = set(shard["selectors"])
    collection_ok = (type(ids) is list and all(type(i) is str and public_node_valid(public_node(i), allowed) for i in ids)
                     and len(ids) == len(set(ids)) and snapshot.get("shard") == shard
                     and all(snapshot.get(k) == v for k, v in bound.items()))
    ids = ids if collection_ok else []
    native_dir = private / "native"
    data = maybe_read(native_dir / "results.json")
    identity = {"sha": bound["carrier_sha"], "run_id": bound["run_id"], "run_attempt": bound["run_attempt"]}
    selected = data.get("selected_nodeids") if isinstance(data, dict) else None
    identity_ok = isinstance(data, dict) and data.get("format") == 1 and data.get("github") == identity
    export_ok = (identity_ok and isinstance(data.get("reports"), list) and type(selected) is list
                 and all(type(node) is str for node in selected) and sorted(selected) == ids)
    # Fallback journal rows never stand for a successful final export.
    reports = data["reports"] if export_ok else (row for row in jsonl(native_dir / "events.jsonl")
                                                 if row.get("event") == "report")
    by_node = {node: [] for node in ids}
    extraneous = 0
    for row in reports:
        node = row.get("nodeid") if isinstance(row, dict) else None
        if type(node) is str and node in by_node:
            by_node[node].append(row)
        else:
            extraneous += 1
    exit_record = maybe_read(private / "exit.json")
    exit_ok = isinstance(exit_record, dict) and all(exit_record.get(k) == v for k, v in bound.items())
    locations, collection_failures = diagnostics(private, bound, shard, allowed)
    collection_failures = collection_failures or None  # Silence in the journal is not a zero-count export.
    collection_issues = None
    if identity_ok:
        # Collection can fail before the final selection is known. Its facts cannot prove execution.
        failed, skipped = data.get("collection_failures"), data.get("collection_skips")
        if type(failed) is list:
            collection_failures = [collection_failure(row.get("nodeid") if type(row) is dict else None,
                                                      shard["files"]) for row in failed]
            if type(skipped) is list:
                collection_issues = len(failed) + len(skipped)
    cases = [case(node, rows, locations) for node, rows in by_node.items()]
    missing = sorted(allowed - {matching(node, allowed) for node in ids})
    steps = {key.lower(): state(key + "_STEP") for key in ("SETUP", "CADDY", "BROWSER", "SANDBOX", "TEST")}
    write(public / "shard.json", {**bound, "shard": shard, "steps": steps, "collection_observed": collection_ok,
          "complete_session_export": bool(export_ok),
          "session_exit_code": integer_or_none(data.get("session_exit_code")) if export_ok else None,
          "process_exit_code": integer_or_none(exit_record.get("code")) if exit_ok else None,
          "extraneous_report_count": extraneous, "collection_issue_count": collection_issues,
          "collection_failures": collection_failures,
          "uncollected_selectors": missing, "cases": cases})
    return 0


def integer_or_none(value):
    return value if type(value) is int else None


def reconcile(manifest, proof, public):
    bound = bind(manifest)
    suffix = bound["run_id"] + "-" + bound["run_attempt"]
    gaps, cases, observed, seen = [], [], [], set()
    proof_plan = proof / f"ordinary-pr4652-plan-{suffix}" / "manifest.json"
    if state("PLAN_JOB") != "success" or maybe_read(proof_plan) != manifest:
        gaps.append("Approved plan artifact missing or not identical on this attempt")
    if state("SHARD_JOB") != "success":
        gaps.append("At least one shard job did not succeed")
    for shard in manifest["shards"]:
        index, allowed = shard["index"], set(shard["selectors"])
        row = maybe_read(proof / f"ordinary-pr4652-shard-{index}-{suffix}" / "shard.json")
        if not isinstance(row, dict) or row.get("shard") != shard or any(row.get(k) != v for k, v in bound.items()):
            gaps.append(f"Shard {index}: missing or mismatched evidence")
            observed.append({"shard": index, "uncollected_selectors": shard["selectors"], "status": "unobserved"})
            continue
        reported = row.get("cases")
        rows_ok = type(reported) is list and all(public_case_valid(item, allowed) for item in reported)
        nodeids = [item.get("nodeid") for item in reported] if rows_ok else []
        if not rows_ok or len(nodeids) != len(set(nodeids)) or seen.intersection(nodeids):
            gaps.append(f"Shard {index}: invalid or duplicate per-node projection")
            observed.append({"shard": index, "uncollected_selectors": shard["selectors"], "status": "unobserved"})
            continue
        seen.update(nodeids)
        cases.extend({"shard": index, "lane": shard["lane"], **item} for item in reported)
        missing = sorted(allowed - {matching(node, allowed) for node in nodeids})
        failures = row.get("collection_failures")
        issues_ok = type(failures) is list and all(
            type(item) is dict and item == collection_failure(item.get("module"), shard["files"])
            for item in failures)
        facts = {key: integer_or_none(row.get(key)) for key in ("session_exit_code", "process_exit_code",
                                                                 "collection_issue_count", "extraneous_report_count")}
        steps = row.get("steps")
        steps_ok = type(steps) is dict and set(steps) == {"setup", "caddy", "browser", "sandbox", "test"} and all(
            value in ("success", "failure", "skipped", "cancelled", "unknown") for value in steps.values())
        observed.append({"shard": index, "uncollected_selectors": missing, **facts,
                         "steps": steps if steps_ok else None, "collection_failures": failures if issues_ok else None})
        if (missing or missing != row.get("uncollected_selectors") or row.get("collection_observed") is not True
                or row.get("complete_session_export") is not True or not steps_ok or steps["test"] != "success"
                or not issues_ok or failures
                or any(facts[key] != 0 for key in ("session_exit_code", "process_exit_code",
                                                 "collection_issue_count", "extraneous_report_count"))):
            gaps.append(f"Shard {index}: incomplete or failed collection/execution/export; see per-selector evidence")
    counts = Counter(item["outcome"] for item in cases)
    if any(counts[k] for k in STATES - {"passed"}):
        gaps.append("Nonpassing selected nodes require adjudication; skips, xfails and unrun nodes are not passes")
    write(public / "reconciliation.json", {**manifest, "observed_shards": observed, "cases": cases,
                                          "reviewed_omissions": REVIEWED_OMISSIONS if bound["allowlist_sha256"]
                                          == REVIEWED_ALLOWLIST_SHA256 else None,
                                          "counts": dict(sorted(counts.items())), "gaps": gaps,
                                          "ordinary_subset_status": "needs_attention" if gaps else "passed"})
    heading = "## Partial by design — PR 4652 ordinary browser checks\n\n"
    note = (f"Product `{bound['product_sha']}`; QA carrier `{bound['carrier_sha']}`; "
            f"allowlist `{bound['allowlist_sha256']}`. Never full browser, release, or merge proof.\n\n"
            + ", ".join(f"{key}: {counts[key]}" for key in sorted(STATES)) + ".\n\n"
            + "\n".join(f"- {gap}" for gap in gaps) + "\n\nPer-node and missing-selector facts are in reconciliation.json.\n")
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a", encoding="utf-8") as stream:
        stream.write(heading + note)
    return int(bool(gaps))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "verify", "run", "worker", "report", "reconcile"))
    parser.add_argument("args", nargs="+")
    args = parser.parse_args()
    manifest = plan()
    if args.mode == "plan":
        (out,) = map(Path, args.args)
        write(out / "manifest.json", manifest)
        matrix = {"index": [row["index"] for row in manifest["shards"]]}
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
            stream.write("matrix=" + json.dumps(matrix, separators=(",", ":")) + "\n")
        return 0
    if args.mode == "reconcile":
        return reconcile(manifest, *map(Path, args.args))
    index, *paths = args.args
    shard = assignment(manifest, int(index))
    if args.mode == "verify":
        need(not paths, "Unexpected source verification arguments")
        verify_source(manifest, shard)
        caddy = bool(CADDY_FILES.intersection(shard["files"]))
        with Path(os.environ["GITHUB_OUTPUT"]).open("a", encoding="utf-8") as stream:
            stream.write("caddy=" + str(caddy).lower() + "\n")
        return 0
    return {"run": run, "worker": worker, "report": report}[args.mode](manifest, shard, *map(Path, paths))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Refusal as failure:
        print(f"Ordinary QA refused: {failure}", file=sys.stderr)
        raise SystemExit(2) from None
    except Exception as failure:
        print(f"Ordinary QA unavailable ({type(failure).__name__}); no fallback", file=sys.stderr)
        raise SystemExit(2) from None

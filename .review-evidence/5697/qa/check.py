"""Validate the paired synthetic benchmark and summarize the exact pytest sessions."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import json
import re
import statistics
import sys

ROOT = Path(sys.argv[1])
CASES = {
    "bounded_page": 3, "edited_member": 2, "clipped_span": 3, "reversed_span": 3,
    "clipped_no_span": 3, "reversed_no_span": 3, "two_nested": 6,
}
KEYS = set(product(("same_room", "foreign_room"), (0, 256, 2048), CASES))
RUNS = ("base-cost", "head-cost", "head-probe", "head-targeted", "head-structure", "head-size")
PROBE_IDS = {"telling", "task-page", "stored-reversed", "stored-clipped", "stored-exact"}
MARKER = re.compile(r"^[.\s]*MEMBER_COST\s+(.*)$")
errors = []


def require(condition, message):
    if not condition:
        errors.append(message)


def benchmark(leg):
    rows = []
    path = ROOT / f"{leg}-cost.log"
    if path.is_file():
        rows = [m[1] for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
                if (m := MARKER.match(line))]
    (ROOT / f"{leg}-member-cost.jsonl").write_text("".join(row + "\n" for row in rows), encoding="utf-8")
    seen = Counter()
    outcomes = Counter()
    versions = set()
    for line in rows:
        try:
            row = json.loads(line)
            key = (row["noise"], row["noise_rows"], row["case"])
            _, size, case = key
            seen[key] += 1
            status, returned = row["status"], row["returned"]
            outcomes[status] += 1
            versions.add(row["sqlite"])
            count = CASES[case]
            known_missing = int(case == "edited_member")
            expected_status = "edited_sha_gap" if known_missing else "exact"
            numbers = ("expected_readable", "known_missing", "returned", "printed_readers",
                       "cpu_ns_median", "python_peak_bytes", "chat_bodies_materialized")
            require(all(type(row[name]) is int and row[name] >= 0 for name in numbers), f"{leg} {key}: invalid counter")
            require(type(size) is int and key in KEYS, f"{leg} {key}: unexpected case")
            require(row["expected_readable"] == count and row["known_missing"] == known_missing,
                    f"{leg} {key}: wrong expected count")
            require((status == expected_status and returned == count) or
                    (leg == "base" and case not in {"bounded_page", "edited_member"} and
                     status == "recoverable_gap" and 0 <= returned < count), f"{leg} {key}: wrong status or returned count")
            require(bool(row["printed_readers"]) == bool(returned), f"{leg} {key}: inconsistent reader count")
            samples = row["cpu_ns_samples"]
            require(isinstance(samples, list) and len(samples) == 3 and
                    all(type(n) is int and n > 0 for n in samples) and row["cpu_ns_median"] == statistics.median(samples),
                    f"{leg} {key}: incomplete samples or incorrect median")
        except (ValueError, KeyError, TypeError) as exc:
            errors.append(f"{leg}: invalid benchmark row: {exc}")
    want = Counter({key: 1 for key in KEYS})
    require(seen == want and len(rows) == 42, f"{leg}: expected 42 distinct rows; got {len(rows)}; missing {want - seen}; extra {seen - want}")
    require(leg != "base" or outcomes["recoverable_gap"] > 0, "base: known recovery failure was not observed")
    require(len(versions) == 1 and all(isinstance(v, str) and v for v in versions), f"{leg}: invalid SQLite identity")
    return {"rows": len(rows), "outcomes": dict(outcomes), "sqlite": sorted(versions, key=str)}


def session(label):
    try:
        doc = json.loads((ROOT / label / "focused" / "results.json").read_text(encoding="utf-8"))
        phases = Counter()
        by_case = defaultdict(dict)
        for row in doc["reports"]:
            node, phase, outcome = (row[name] for name in ("nodeid", "phase", "outcome"))
            if row.get('is_subtest'):
                phases[f"subtest:{phase}:{outcome}"] += 1
                require(phase == 'call' and outcome == 'passed', f"{label}: unsuccessful subtest for {node}")
                continue
            require(phase not in by_case[node], f"{label}: duplicate {phase} for {node}")
            phases[f"{phase}:{outcome}"] += 1
            by_case[node][phase] = outcome
        counts = Counter()
        passed = set()
        for node, facts in by_case.items():
            if "failed" in facts.values() or "crash" in facts:
                counts["failed"] += 1
            elif "skipped" in facts.values():
                counts["skipped_or_xfailed"] += 1
            elif facts == {"setup": "passed", "call": "passed", "teardown": "passed"}:
                counts["passed"] += 1
                passed.add(node)
            else:
                counts["incomplete"] += 1
        n = doc["tests_collected"]
        require(n > 0 and len(by_case) == n and not counts["incomplete"], f"{label}: incomplete pytest phases")
        require(doc["session_exit_code"] == 0 and not counts["failed"] and counts["passed"] > 0 and
                not doc["collection_failures"] and not doc["collection_skips"], f"{label}: pytest or collection failed/skipped")
        if label.endswith("-cost") or label == "head-probe":
            control = "tests/test_memory_members.py::test_a_page_counts_its_recorded_found_and_missing_rows"
            require(control in passed, f"{label}: the control did not pass")
            cases = {node.rsplit("[", 1)[-1].removesuffix("]") for node in passed - {control}}
            expected = PROBE_IDS if label == "head-probe" else {"same_room", "foreign_room"}
            require(n == len(expected) + 1 and cases == expected, f"{label}: missing passing parametrized cases")
        if label == "head-size":
            expected = {"test_a_change_does_not_grow_the_body_map", "test_a_change_does_not_grow_bible_or_the_prompts",
                        "test_a_change_does_not_grow_first_request_low_max", "test_a_change_does_not_grow_first_request_nano",
                        "test_size_ratchet_transition_against_explicit_base"}
            require(expected <= {node.split("::")[-1] for node in passed}, f"{label}: a pairwise size test did not pass")
        return {"collected": n, "phases": dict(phases), "cases": dict(counts),
                "pytest_exit": doc["session_exit_code"], "environment": doc["environment"]}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        errors.append(f"{label}: cannot read terminal pytest evidence: {exc}")
        return None


ROOT.mkdir(parents=True, exist_ok=True)
cost = {leg: benchmark(leg) for leg in ("base", "head")}
require(cost["base"]["sqlite"] == cost["head"]["sqlite"], "SQLite versions differ")
sessions = {label: session(label) for label in RUNS}
if sessions["base-cost"] and sessions["head-cost"]:
    def environment(label):
        facts = sessions[label]["environment"]
        return {**facts, "machine": {k: v for k, v in facts["machine"].items() if k != "calibration_sec"}}
    require(environment("base-cost") == environment("head-cost"), "benchmark pytest environments differ")
exits_file = ROOT / "exits.tsv"
exits = [tuple(line.split("\t")) for line in exits_file.read_text().splitlines()] if exits_file.is_file() else []
require(exits == [(label, "0") for label in RUNS], "producer exit missing, duplicated or non-zero; see exits.tsv")
report = {"benchmark": cost, "pytest": sessions, "producer_exits": exits, "validation_errors": errors}
text = json.dumps(report, indent=2, sort_keys=True) + "\n"
(ROOT / "qualification.json").write_text(text, encoding="utf-8")
print(text, end="")
sys.exit(bool(errors))

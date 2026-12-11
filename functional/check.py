#!/usr/bin/env python3
"""The exact-case checker of the Windows/Linux functional run. Standard library only.

``cases.json`` is the whole declared set. A suite passes only when what ran is exactly that set, every case in it
passed with the evidence it declares, and the commands that produced the result ended as that result says they should.
A case that did not run is NOT-RUN; a skipped, not-proven or blocked case is not a pass.

Two kinds of failure are kept apart. A CASE has its own status. INFRASTRUCTURE problems are about the run itself (a
command's exit code, a missing or ill-formed report, a job that did not succeed) and fail the suite whatever its cases
say.

What leaves a runner is typed: suite and case ids from ``cases.json``, statuses and categories from fixed lists,
durations, commit ids, and the transfer facts below (numbers, SHA-256, booleans, counts). No reason text, message,
transcript or log is copied or printed.

  check.py pin                          validate cases.json and print the product commit (also to $GITHUB_OUTPUT)
  check.py source --repo DIR            every declared case exists in the runners and in the product checkout
  check.py pytest-ids SUITE             the suite's pytest node IDs, one per line
  check.py scenarios SUITE --report FILE --runner-exit CODE [--precondition-exit CODE] --out DIR
  check.py junit SUITE --xml FILE --runner-exit CODE [--host-fact NAME=VALUE] --out DIR
  check.py verdict --dir DIR --needs-env VAR
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import os
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

HERE = pathlib.Path(__file__).resolve().parent
MANIFEST = HERE / "cases.json"
MANIFEST_SCHEMA = "windows-peer-functional/cases/2"
REPORT_SCHEMA = "windows-peer-functional/report/1"
OUTCOME_SCHEMA = "windows-peer-functional/outcome/2"
PASS = "PASS"
KINDS = ("scenarios", "pytest")
STATUSES = (PASS, "FAIL", "ERROR", "SKIPPED", "NOT-PROVEN", "BLOCKED", "NOT-RUN", "INVALID")
CATEGORIES = ("", "check-failed", "timeout", "harness-error", "process-read-failed", "condition-not-created",
              "drop-not-proven", "blocked", "test-failed", "test-error", "skipped", "not-run", "invalid-record",
              "evidence-missing")
# What pytest's JUnit XML holds: <testsuites> around one <testsuite> of <testcase>s.
JUNIT_RESULTS = (("error", "ERROR", "test-error"), ("failure", "FAIL", "test-failed"),
                 ("skipped", "SKIPPED", "skipped"))
JUNIT_IN_CASE = frozenset(("error", "failure", "skipped", "system-out", "system-err", "properties"))
JUNIT_TOTALS = ("tests", "errors", "failures", "skipped")
INFRASTRUCTURE = (
    "runner-exit-missing", "runner-crashed", "runner-failed-although-every-case-passed",
    "runner-succeeded-although-a-case-did-not-pass", "precondition-exit-missing",
    "precondition-command-failed-although-its-case-passed",
    "report-unreadable", "report-duplicate-key", "report-ill-formed", "report-empty", "report-wrong-suite",
    "report-undeclared-case", "junit-unreadable", "junit-empty", "junit-ill-formed", "junit-duplicate-test",
    "junit-undeclared-test", "host-fact-invalid",
)
HOST_FACTS = {"sshd_before": ("present", "absent", "unknown")}
# A transfer is one synthetic text that crossed the link. Its kind says what a passing case must show of it.
TRANSFER_KINDS = ("whole", "once", "resumed")
TRANSFER_TEXT = ("expected_sha256", "received_sha256")
TRANSFER_NUMBERS = ("expected_chars", "received_chars", "receiver_tasks", "acceptances", "deliveries", "runs_shown",
                    "resumed")
TRANSFER_BOOLS = ("run_id_match", "sender_completed", "same_receiver_task")
TRANSFER_KEYS = frozenset(("id", "status", *TRANSFER_TEXT, *TRANSFER_NUMBERS, *TRANSFER_BOOLS))
SHA_RE = re.compile(r"[0-9a-f]{40}")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
NAME_RE = re.compile(r"[a-z0-9][a-z0-9-]{0,60}")
RESULTS = ("success", "failure", "cancelled", "skipped")


class CheckError(Exception):
    pass


class DuplicateKey(ValueError):
    pass


def _unique(pairs: list) -> dict:
    out = {}
    for key, value in pairs:
        if key in out:  # json.loads would keep the last one: a later PASS could hide an earlier FAIL
            raise DuplicateKey("a JSON key appears twice")
        out[key] = value
    return out


def read_json(path: pathlib.Path):
    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)


# -- the declared set -------------------------------------------------------------------------------------------------
def load(path: pathlib.Path = MANIFEST) -> dict:
    try:
        data = read_json(path)
    except (OSError, ValueError) as exc:
        raise CheckError(f"cases.json cannot be read: {type(exc).__name__}") from None
    if data.get("schema") != MANIFEST_SCHEMA:
        raise CheckError(f"cases.json schema is {data.get('schema')!r}")
    suites = data.get("suites")
    if not isinstance(suites, dict) or not suites:
        raise CheckError("cases.json declares no suite")
    jobs = data.get("jobs")
    if not isinstance(jobs, list) or not jobs or len(set(jobs)) != len(jobs):
        raise CheckError("cases.json declares no list of jobs")
    for name, suite in suites.items():
        cases = suite.get("cases") if isinstance(suite, dict) else None
        if not NAME_RE.fullmatch(name):
            raise CheckError(f"{name!r} is not a suite name")
        if not isinstance(cases, list) or not cases or not all(isinstance(c, str) and c for c in cases):
            raise CheckError(f"{name}: no cases declared")
        if len(set(cases)) != len(cases):
            raise CheckError(f"{name}: a case is declared twice")
        if suite.get("kind") not in KINDS:
            raise CheckError(f"{name}: kind is {suite.get('kind')!r}")
        for case, wanted in (suite.get("transfers") or {}).items():
            if case not in cases or not wanted or not set(wanted.values()) <= set(TRANSFER_KINDS):
                raise CheckError(f"{name}: transfers of {case!r} are not declared properly")
        if "precondition" in suite and suite["precondition"] not in cases:
            raise CheckError(f"{name}: its precondition case is not one of its cases")
        if "requires_operator" in suite:  # a suite this workflow does not run would pass the verdict by its absence
            raise CheckError(f"{name}: a suite is run by its job or is not declared here (manual checks go to 'manual')")
    for item in data.get("manual") or []:
        if not isinstance(item, dict) or not all(isinstance(item.get(k), str) and item[k] for k in ("what", "where")):
            raise CheckError("a manual check needs 'what' and 'where'")
    return data


def suite_of(data: dict, name: str, kind: str = "") -> dict:
    suite = data["suites"].get(name)
    if suite is None:
        raise CheckError(f"cases.json declares no suite {name!r}")
    if kind and suite["kind"] != kind:
        raise CheckError(f"{name} is a {suite['kind']} suite, not {kind}")
    return suite


def suites_run_by(runner: str) -> tuple:
    """The scenario suites ``runner`` runs (its ``--suite`` choices)."""
    try:
        data = load()
    except CheckError:
        return ()
    return tuple(name for name, suite in data["suites"].items()
                 if suite["kind"] == "scenarios" and suite.get("runner") == runner)


def cases_of(name: str) -> list:
    return list(suite_of(load(), name, "scenarios")["cases"])


def pinned_sha(data: dict) -> str:
    sha = str(data.get("product_sha") or "")
    if not SHA_RE.fullmatch(sha):
        raise CheckError(f"cases.json product_sha is {sha!r}: set it to the 40-hex product commit to test")
    return sha


def qa_sha() -> str | None:
    sha = os.environ.get("GITHUB_SHA", "")
    return sha if SHA_RE.fullmatch(sha) else None


def source_problems(data: dict, repo: pathlib.Path) -> list:
    """Every declared case must exist where it is claimed to be; read from source, nothing is imported or run. A test
    this repository provides (``provided``) must exist here and must not already exist in the product checkout, so the
    copy the workflow makes replaces nothing."""
    provided = data.get("provided") or {}
    out = []
    for target, source in provided.items():
        if not (HERE / source).is_file():
            out.append(f"provided test source {source} is missing")
        if (repo / target).exists():
            out.append(f"the product commit already has {target}")
    for name, suite in data["suites"].items():
        if suite["kind"] == "scenarios":
            path = HERE / suite["runner"]
            tree = ast.parse(path.read_text(encoding="utf-8"))
            cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == suite["class"]), None)
            if cls is None:
                out.append(f"{name}: {suite['runner']} has no class {suite['class']}")
                continue
            known = {n.name for n in cls.body if isinstance(n, ast.FunctionDef)}
            known |= {t.id for n in cls.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
            out += [f"{name}: {suite['runner']} has no case {case}" for case in suite["cases"] if case not in known]
            continue
        for case in suite["cases"]:
            file, _, func = case.partition("::")
            func = func.partition("[")[0]  # a parametrized id names one case of the function
            path = HERE / provided[file] if file in provided else repo / file
            if not path.is_file():
                out.append(f"{name}: the product commit has no file {file}")
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == func for n in tree.body):
                out.append(f"{name}: the product commit has no test {case}")
    return out


# -- typed pieces -----------------------------------------------------------------------------------------------------
def seconds_of(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return round(number, 1) if math.isfinite(number) and 0 <= number < 1e6 else None


def category_fits(status: str, category) -> bool:
    """A category from the fixed list; a PASS carries none."""
    return isinstance(category, str) and category in CATEGORIES and not (status == PASS and category)


def case_row(status: str, category: str = "", seconds=None, transfers=None) -> dict:
    row = {"status": status, "category": category, "seconds": seconds_of(seconds)}
    if transfers is not None:
        row["transfers"] = transfers
    return row


def transfer_problem(row, kinds: dict) -> str:
    """Why ``row`` is not a well-formed transfer record of a declared id (empty when it is one)."""
    if not isinstance(row, dict) or set(row) != TRANSFER_KEYS:
        return "fields"
    if row["id"] not in kinds or row["status"] not in STATUSES:
        return "id"
    if any(row[k] is not None and not (isinstance(row[k], str) and DIGEST_RE.fullmatch(row[k])) for k in TRANSFER_TEXT):
        return "digest"
    if any(row[k] is not None and not (type(row[k]) is int and 0 <= row[k] < 10**9) for k in TRANSFER_NUMBERS):
        return "number"
    if any(row[k] is not None and type(row[k]) is not bool for k in TRANSFER_BOOLS):
        return "boolean"
    return ""


def transfer_shows(row: dict, kind: str) -> bool:
    """Whether the numbers themselves show what a passing transfer of ``kind`` must: the whole text under its accepted
    run id; for a dropped connection also one receiver task and one acceptance; for work resumed after a restart also
    the same receiver task, one delivery and one run."""
    whole = (row["status"] == PASS and row["run_id_match"] is True
             and row["expected_chars"] is not None and row["expected_chars"] > 0
             and row["received_chars"] == row["expected_chars"]
             and row["expected_sha256"] is not None and row["received_sha256"] == row["expected_sha256"])
    if kind == "whole":
        return whole
    once = whole and row["sender_completed"] is True and row["receiver_tasks"] == 1 and row["acceptances"] == 1
    if kind == "once":
        return once
    return once and row["same_receiver_task"] is True and row["deliveries"] == 1 and row["runs_shown"] == 1


def checked_transfers(rows, kinds: dict) -> tuple[list, bool, bool]:
    """``(publishable rows, well formed, every declared transfer shown exactly once)``."""
    if not isinstance(rows, list):
        return [], rows is None, False
    good = [dict(row) for row in rows if not transfer_problem(row, kinds)]
    ids = [row["id"] for row in good]
    formed = len(good) == len(rows) and len(set(ids)) == len(ids)
    shown = formed and set(ids) == set(kinds) and all(transfer_shows(row, kinds[row["id"]]) for row in good)
    return good if formed else [], formed, shown


def exit_problems(code: str, cases: dict) -> list:
    """The runner's own exit code must agree with its cases: 0 with every case passed, 1 otherwise."""
    if not re.fullmatch(r"-?\d{1,10}", code or ""):
        return ["runner-exit-missing"]
    passed = bool(cases) and all(c["status"] == PASS for c in cases.values())
    if code == "0":
        return [] if passed else ["runner-succeeded-although-a-case-did-not-pass"]
    if code != "1":
        return ["runner-crashed"]
    return ["runner-failed-although-every-case-passed"] if passed else []


# -- one suite's outcome ----------------------------------------------------------------------------------------------
def judge_report(suite: dict, name: str, report_path: pathlib.Path) -> tuple[dict, list]:
    declared, wanted = suite["cases"], suite.get("transfers") or {}
    problems, ran = [], {}
    try:
        report = read_json(report_path)
    except DuplicateKey:
        problems.append("report-duplicate-key")
    except (OSError, ValueError):
        problems.append("report-unreadable")
    else:
        if (not isinstance(report, dict) or report.get("schema") != REPORT_SCHEMA
                or not isinstance(report.get("scenarios"), dict)):
            problems.append("report-ill-formed")
        elif report.get("suite") != name:
            problems.append("report-wrong-suite")
        else:
            ran = report["scenarios"]
            if not ran:
                problems.append("report-empty")
    if set(ran) - set(declared):
        problems.append("report-undeclared-case")
    cases = {}
    for case in declared:
        if case not in ran:
            cases[case] = case_row("NOT-RUN", "not-run")
            continue
        rec = ran[case]
        status = rec.get("status") if isinstance(rec, dict) else None
        if status not in STATUSES:
            cases[case] = case_row("INVALID", "invalid-record")
            problems.append("report-ill-formed")
            continue
        category = rec.get("category", "")
        if not category_fits(status, category):
            status, category = "INVALID", "invalid-record"
            problems.append("report-ill-formed")
        transfers = None
        if case in wanted:
            transfers, formed, shown = checked_transfers(rec.get("transfers"), wanted[case])
            if not formed:
                status, category = "INVALID", "invalid-record"
                problems.append("report-ill-formed")
            elif status == PASS and not shown:  # a PASS that does not carry its numbers is not one
                status, category = "INVALID", "evidence-missing"
        cases[case] = case_row(status, category, rec.get("seconds"), transfers)
    return cases, sorted(set(problems))


def junit_cases(root) -> list | None:
    """The ``testcase`` elements of a document shaped as pytest writes it, or ``None`` when it is not: a
    ``<testsuites>`` root holding one ``<testsuite>``, test cases directly in it and only the known elements in each,
    and the suite's own totals agreeing with them."""
    if root.tag != "testsuites" or [child.tag for child in root] != ["testsuite"]:
        return None
    suite = root[0]
    if any(child.tag not in ("testcase", "properties") for child in suite):
        return None
    totals = {name: suite.get(name) or "" for name in JUNIT_TOTALS}
    if not all(re.fullmatch(r"\d{1,6}", value) for value in totals.values()):
        return None
    entries = suite.findall("testcase")
    inside = [child.tag for entry in entries for child in entry]
    if not set(inside) <= JUNIT_IN_CASE:
        return None
    counted = {"errors": inside.count("error"), "failures": inside.count("failure"), "skipped": inside.count("skipped")}
    if any(int(totals[name]) != number for name, number in counted.items()):
        return None
    if not any(counted.values()) and int(totals["tests"]) != len(entries):
        return None
    return entries


def judge_junit(suite: dict, xml_path: pathlib.Path) -> tuple[dict, list]:
    """Results are taken only from a document of pytest's shape; from any other, every case is INVALID."""
    declared = suite["cases"]
    try:
        root = ET.parse(xml_path).getroot()
    except (OSError, ET.ParseError):
        return {case: case_row("NOT-RUN", "not-run") for case in declared}, ["junit-unreadable"]
    entries = junit_cases(root)
    if entries is None:
        return {case: case_row("INVALID", "invalid-record") for case in declared}, ["junit-ill-formed"]
    problems = [] if entries else ["junit-empty"]
    ran: dict = {}
    for entry in entries:
        classname, test = entry.get("classname") or "", entry.get("name") or ""
        if not classname or not test:
            problems.append("junit-ill-formed")
            continue
        node = f"{classname.replace('.', '/')}.py::{test}"
        if node not in declared:
            problems.append("junit-undeclared-test")
            continue
        if node in ran:  # never the best, never the last: a test with two entries has no result
            problems.append("junit-duplicate-test")
            ran[node] = case_row("INVALID", "invalid-record")
            continue
        status, category = PASS, ""
        for tag, value, kind in JUNIT_RESULTS:
            if entry.find(tag) is not None:
                status, category = value, kind
                break
        ran[node] = case_row(status, category, entry.get("time"))
    return {case: ran.get(case) or case_row("NOT-RUN", "not-run") for case in declared}, sorted(set(problems))


def write_outcome(folder: pathlib.Path, suite: str, sha: str, cases: dict, problems: list, host: dict) -> bool:
    problems = sorted(set(problems))
    passed = not problems and bool(cases) and all(c["status"] == PASS for c in cases.values())
    folder.mkdir(parents=True, exist_ok=True)
    doc = {"schema": OUTCOME_SCHEMA, "suite": suite, "revisions": {"product": sha, "qa": qa_sha()},
           "result": PASS if passed else "FAIL", "infrastructure": problems, "host": host, "cases": cases}
    (folder / f"outcome-{suite}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for name, case in cases.items():
        print(f"{case['status']:11} {name} {case['category']}".rstrip())
    for problem in problems:
        print(f"INFRASTRUCTURE {problem}")
    print(f"{suite}: {doc['result']}")
    return passed


def host_facts(pairs: list) -> tuple[dict, list]:
    facts, problems = {}, []
    for pair in pairs or []:
        name, _, value = pair.partition("=")
        if value in HOST_FACTS.get(name, ()) and name not in facts:
            facts[name] = value
        else:
            problems.append("host-fact-invalid")
    return facts, problems


# -- the whole run ----------------------------------------------------------------------------------------------------
def job_problems(data: dict, text: str) -> list:
    """Every job the verdict depends on must have succeeded, whatever any outcome file says. ``text``: the workflow's
    ``toJSON(needs)``."""
    try:
        needs = json.loads(text, object_pairs_hook=_unique)
        if not isinstance(needs, dict):
            raise ValueError
    except ValueError:
        return ["the job results cannot be read"]
    out = []
    for job in data["jobs"]:
        entry = needs.get(job)
        result = entry.get("result") if isinstance(entry, dict) else None
        if result != "success":
            out.append(f"job {job} ended {result if result in RESULTS else 'without a result'}")
    if set(needs) - set(data["jobs"]):
        out.append("a job the manifest does not name reported a result")
    return out


def judge_all(data: dict, folder: pathlib.Path) -> tuple[list, list, list]:
    """``(rows, problems, hosts)``: one row per declared case. Statuses are judged from the cases and their transfer
    numbers, never from a suite's own ``result`` field. Every declared suite needs its outcome: one that did not run
    is NOT-RUN and fails the verdict."""
    sha = pinned_sha(data)
    found, rows, problems, hosts = {}, [], [], []
    for path in sorted(folder.rglob("outcome-*.json")):
        try:
            doc = read_json(path)
            name = doc["suite"]
            if name not in data["suites"] or path.name != f"outcome-{name}.json":
                problems.append("an outcome file does not belong to a declared suite")
                continue
        except (OSError, ValueError, KeyError, TypeError):
            problems.append("an outcome file is unreadable or has a key twice")
            continue
        if name in found:
            problems.append(f"{name}: more than one outcome")
        found[name] = doc
    for name, suite in data["suites"].items():
        doc = found.get(name)
        if doc is None:
            problems.append(f"{name}: no outcome (the job did not report)")
            rows += [(name, case, case_row("NOT-RUN", "not-run")) for case in suite["cases"]]
            continue
        if doc.get("schema") != OUTCOME_SCHEMA:
            problems.append(f"{name}: outcome schema is not {OUTCOME_SCHEMA}")
        revisions = doc.get("revisions") if isinstance(doc.get("revisions"), dict) else {}
        if revisions.get("product") != sha:
            problems.append(f"{name}: did not test the pinned product commit")
        if revisions.get("qa") != qa_sha():
            problems.append(f"{name}: was judged by another QA commit")
        infra = doc.get("infrastructure")
        if not isinstance(infra, list):
            problems.append(f"{name}: infrastructure result missing")
        else:
            problems += [f"{name}: infrastructure: {p if p in INFRASTRUCTURE else 'unknown'}" for p in infra]
        host = doc.get("host") if isinstance(doc.get("host"), dict) else {}
        hosts += [(name, key, value) for key, value in host.items() if value in HOST_FACTS.get(key, ())]
        cases = doc.get("cases") if isinstance(doc.get("cases"), dict) else {}
        if set(cases) != set(suite["cases"]):
            problems.append(f"{name}: the outcome's cases are not exactly the declared ones")
        for case in suite["cases"]:
            rec = cases.get(case) if isinstance(cases.get(case), dict) else {}
            status, category = (rec.get("status"), rec.get("category")) if rec else ("NOT-RUN", "not-run")
            if status not in STATUSES or not category_fits(status, category):
                status, category = "INVALID", "invalid-record"
            transfers = None
            wanted = (suite.get("transfers") or {}).get(case)
            if wanted:
                transfers, formed, shown = checked_transfers(rec.get("transfers"), wanted)
                if not formed or (status == PASS and not shown):
                    status, category = "INVALID", "evidence-missing"
            if status != PASS:
                problems.append(f"{name}: {case} is {status}")
            rows.append((name, case, case_row(status, category, rec.get("seconds"), transfers)))
    return rows, problems, hosts


def summary(data: dict, sha: str, rows: list, problems: list, hosts: list) -> str:
    result = "FUNCTIONAL-FAIL" if problems else "FUNCTIONAL-PASS"
    lines = [f"## Windows/Linux functional run: {result}", "",
             f"Product commit `{sha}`. QA commit `{qa_sha() or 'not recorded'}`.",
             "This covers the listed ordinary cases only. It is not the full qualification.", "",
             "| Suite | Case | Status | Category | Seconds |", "|---|---|---|---|---|"]
    lines += [f"| {suite} | `{case}` | {row['status']} | {row['category']} | "
              f"{'' if row['seconds'] is None else row['seconds']} |" for suite, case, row in rows]
    sent = [(suite, case, t) for suite, case, row in rows for t in row.get("transfers") or []]
    if sent:
        show = lambda value: "-" if value is None else str(value)  # noqa: E731
        lines += ["", "### Synthetic text that crossed the link", "",
                  "| Suite | Case | Transfer | Status | Chars sent / held | SHA-256 sent | SHA-256 held | Run id match "
                  "| Receiver tasks | Acceptances | Deliveries | Resumed |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {suite} | `{case}` | {t['id']} | {t['status']} | {show(t['expected_chars'])} / "
                  f"{show(t['received_chars'])} | `{show(t['expected_sha256'])}` | `{show(t['received_sha256'])}` | "
                  f"{show(t['run_id_match'])} | {show(t['receiver_tasks'])} | {show(t['acceptances'])} | "
                  f"{show(t['deliveries'])} | {show(t['resumed'])} |" for suite, case, t in sent]
    if hosts:
        lines += ["", "### Runner facts", *[f"- {suite}: {key} = {value}" for suite, key, value in hosts]]
    if problems:
        lines += ["", "### Problems", *[f"- {p}" for p in problems]]
    lines += ["", "### Not run here (no result either way)"]
    lines += [f"- {', '.join(f'`{c}`' for c in item['cases'])}: {item['why']}" for item in data.get("not_run") or []]
    lines += ["", "### Checked by hand, outside this verdict (not done by this run)"]
    lines += [f"- {item['what']} ({item['where']})" for item in data.get("manual") or []]
    lines += ["", "### Earlier runs (unchanged by this one)"]
    lines += [f"- {run['name']}, GitHub run {run['run_id']}, product `{run['product']}`: **{run['result']}**"
              for run in data.get("earlier_runs") or []]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("pin")
    sub.add_parser("source").add_argument("--repo", required=True)
    sub.add_parser("pytest-ids").add_argument("suite")
    scen = sub.add_parser("scenarios")
    scen.add_argument("suite")
    scen.add_argument("--report", required=True)
    scen.add_argument("--runner-exit", required=True)
    scen.add_argument("--precondition-exit")
    scen.add_argument("--out", required=True)
    junit = sub.add_parser("junit")
    junit.add_argument("suite")
    junit.add_argument("--xml", required=True)
    junit.add_argument("--runner-exit", required=True)
    junit.add_argument("--host-fact", action="append")
    junit.add_argument("--out", required=True)
    verdict = sub.add_parser("verdict")
    verdict.add_argument("--dir", required=True)
    verdict.add_argument("--needs-env", required=True, help="environment variable holding toJSON(needs)")
    args = ap.parse_args(argv)
    try:
        data = load()
        if args.mode == "pytest-ids":
            print("\n".join(suite_of(data, args.suite, "pytest")["cases"]))
            return 0
        sha = pinned_sha(data)
        if args.mode == "pin":
            print(f"product commit {sha}")
            if os.environ.get("GITHUB_OUTPUT"):
                with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
                    fh.write(f"sha={sha}\n")
            return 0
        if args.mode == "source":
            problems = source_problems(data, pathlib.Path(args.repo))
            print("\n".join(problems) or "every declared case exists")
            return 1 if problems else 0
        if args.mode == "scenarios":
            suite = suite_of(data, args.suite, "scenarios")
            cases, problems = judge_report(suite, args.suite, pathlib.Path(args.report))
            problems += exit_problems(args.runner_exit, cases)
            gate = suite.get("precondition")
            if gate and not re.fullmatch(r"-?\d{1,10}", args.precondition_exit or ""):
                problems.append("precondition-exit-missing")
            elif gate and args.precondition_exit != "0" and (cases.get(gate) or {}).get("status") == PASS:
                problems.append("precondition-command-failed-although-its-case-passed")
            return 0 if write_outcome(pathlib.Path(args.out), args.suite, sha, cases, problems, {}) else 1
        if args.mode == "junit":
            suite = suite_of(data, args.suite, "pytest")
            cases, problems = judge_junit(suite, pathlib.Path(args.xml))
            problems += exit_problems(args.runner_exit, cases)
            facts, bad = host_facts(args.host_fact)
            return 0 if write_outcome(pathlib.Path(args.out), args.suite, sha, cases, problems + bad, facts) else 1
        rows, problems, hosts = judge_all(data, pathlib.Path(args.dir))
        problems = job_problems(data, os.environ.get(args.needs_env, "")) + problems
        text = summary(data, sha, rows, problems, hosts)
        print(text)
        if os.environ.get("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
                fh.write(text)
        return 1 if problems else 0
    except CheckError as exc:
        print(f"check: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""One addressed, serial pytest run of exact node IDs on a pinned product tree, one runner per leg.

This file is `qa-checkpoints/run.py` of a single QA commit (see the hand-off README):
  check                           judge both legs of the committed QA commit locally; reads git only, writes nothing
  identity LEG OUT PRIVATE        stdlib only; runs before any repository code is set up
  test     LEG OUT PRIVATE        started by scripts/safe_test.py in the locked environment; one pytest process
  report   LEG OUT PRIVATE SUITE  stdlib only; reconciles phases with the private JUnit; exit 1 unless every node passed
OUT leaves the runner: normalized phases and outcomes, one short failure head per node, JUnit coverage. PRIVATE holds
the raw JUnit and never leaves it (docs/development/14-build-and-ci.md: never upload raw JUnit). Node IDs travel only
as JSON read here, never through a shell or a command line."""

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QA_REF = "refs/heads/qual/checkpoint-retention-pair"
OVERLAY = {
    ".github/workflows/qual-checkpoint-retention-pair.yml",
    "qa-checkpoints/run.py",
    "qa-checkpoints/subject.json",
    "qa-checkpoints/cases.json",
}
LEGS = ("ubuntu-24.04", "windows-latest")
PHASES = ("setup", "call", "teardown")
HEX40 = re.compile(r"[0-9a-f]{40}")
NODE = re.compile(r"tests/[\w./-]+\.py::\S+")


def put(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=REPO, text=True, encoding="utf-8", errors="replace").strip()


def sha256(name):
    return hashlib.sha256((REPO / name).read_bytes()).hexdigest()


def short(value, limit=200):
    """One bounded ASCII line, never a traceback or captured output."""
    line = next((part.strip() for part in str(value).splitlines() if part.strip()), "")
    line = re.sub(r"[\x00-\x1f\x7f]", " ", line)
    return line.encode("ascii", "backslashreplace").decode("ascii")[:limit]


def valid_node(node):
    if not (isinstance(node, str) and node.isascii() and node.isprintable() and NODE.fullmatch(node)):
        return False
    return all(part not in ("", ".", "..") for part in node.split("::")[0].split("/"))


def cases(leg):
    data = get(REPO / "qa-checkpoints/cases.json")
    if not isinstance(data, dict) or set(data) != set(LEGS):
        raise ValueError(f"cases.json must be an object with exactly the keys {list(LEGS)}.")
    nodes = data[leg]
    if not isinstance(nodes, list) or not nodes or not all(valid_node(node) for node in nodes) \
            or len(set(nodes)) != len(nodes):
        raise ValueError(f"cases.json[{leg}] must list unique, exact node IDs under tests/.")
    return nodes


def verify(leg):
    """What the checkout alone can prove about the QA commit; the same for `check` and `identity`."""
    subject = get(REPO / "qa-checkpoints/subject.json")
    if not isinstance(subject, dict) or set(subject) != {"product_commit", "product_tree"}:
        raise ValueError("subject.json must hold exactly product_commit and product_tree.")
    product, tree = subject["product_commit"], subject["product_tree"]
    if not all(isinstance(value, str) and HEX40.fullmatch(value) for value in (product, tree)):
        raise ValueError("Supply the full independently selected product commit and tree (40 hex), not a ref.")
    head = git("rev-parse", "HEAD")
    if git("rev-list", "--parents", "-n", "1", head).split() != [head, product]:
        raise ValueError("QA must be one single-parent commit on the exact pinned product commit.")
    if git("rev-parse", f"{product}^{{tree}}") != tree:
        raise ValueError("Pinned product tree does not match the parent commit.")
    changes = {tuple(line.split("\t")) for line in
               git("diff", "--name-status", "--no-renames", product, head).splitlines()}
    if changes != {("A", path) for path in OVERLAY} or git("status", "--porcelain"):
        raise ValueError(f"QA overlay is not exactly the named additions in a clean checkout: {sorted(changes)}")
    nodes = cases(leg)
    for path in sorted({node.split("::")[0] for node in nodes}):
        try:
            present = git("cat-file", "-t", f"{product}:{path}") == "blob"
        except subprocess.CalledProcessError:
            present = False
        if not present:
            raise ValueError(f"{path} is not a file of the pinned product tree.")
    return {"product_commit": product, "product_tree": tree, "qa_commit": head,
            "qa_tree": git("rev-parse", "HEAD^{tree}"), "qa_additions": sorted(OVERLAY),
            "cases_sha256": sha256("qa-checkpoints/cases.json"),
            "subject_sha256": sha256("qa-checkpoints/subject.json"), "nodes": nodes}


def runner_facts(leg):
    if leg == "ubuntu-24.04":
        release = {}
        if sys.platform.startswith("linux"):
            for line in Path("/etc/os-release").read_text(encoding="utf-8").splitlines():
                key, _, value = line.partition("=")
                release[key] = value.strip('"')
        ok = (release.get("ID"), release.get("VERSION_ID"), os.environ.get("RUNNER_OS")) == ("ubuntu", "24.04", "Linux")
    else:
        ok = sys.platform == "win32" and os.environ.get("RUNNER_OS") == "Windows"
    if not ok:
        raise ValueError(f"This runner is not {leg}.")
    return {"platform": platform.platform(), "machine": platform.machine(), "image": os.environ.get("ImageOS"),
            "image_version": os.environ.get("ImageVersion"), "environment": os.environ.get("RUNNER_ENVIRONMENT")}


def identity(leg, out):
    head = git("rev-parse", "HEAD")
    if os.environ.get("GITHUB_EVENT_NAME") != "push" or os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("Only the first run of a push to the explicit QA ref is admissible.")
    if (os.environ.get("GITHUB_REF"), os.environ.get("GITHUB_SHA")) != (QA_REF, head):
        raise ValueError("Not the pushed commit of the explicit QA ref.")
    runner = runner_facts(leg)
    put(out / "identity.json", {**verify(leg), "leg": leg, "runner": runner})


def reason(report):
    longrepr = report.longrepr
    crash = getattr(longrepr, "reprcrash", None)
    if crash is not None:
        return crash.message
    return longrepr[-1] if isinstance(longrepr, tuple) and longrepr else longrepr or ""


def test(leg, out, private):
    import sqlite3
    from importlib.metadata import version

    pin = get(out / "identity.json")
    if pin["leg"] != leg:
        raise ValueError("The identity check was made for another leg.")
    if not os.environ.get("OUROBOROS_TEST_TEMP_ROOT"):
        raise ValueError("Run only through scripts/safe_test.py.")
    if Path(sys.prefix).resolve() != (REPO / ".venv").resolve():
        raise ValueError("Run with the checkout's locked .venv interpreter.")
    if (out / "selection.json").exists() or (private / "junit.xml").exists():
        raise ValueError("Refusing to mix two attempts' observations.")
    nodes = cases(leg)
    if nodes != pin["nodes"]:
        raise ValueError("cases.json changed after the identity check.")
    wanted, files = set(nodes), sorted({node.split("::")[0] for node in nodes})
    events, t0 = out / "phases.jsonl", time.monotonic()
    sys.path.insert(0, str(REPO))  # like python -m pytest from the checked-out product
    import pytest

    put(out / "runtime.json", {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version, "files": files,
                               "pytest": pytest.__version__, "pytest_timeout": version("pytest-timeout")})

    def log(row):  # one append per event: a crash or a timeout kill keeps every phase already seen
        with events.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"t": round(time.monotonic() - t0, 1), **row}, sort_keys=True) + "\n")

    class Evidence:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            found = {}
            for item in items:
                found.setdefault(item.nodeid, []).append(item)
            problems = [f"{node}: expected 1 exact item, collected {len(found.get(node, []))}"
                        for node in nodes if len(found.get(node, [])) != 1]
            if not Path(str(config.rootpath)).samefile(REPO):
                problems.append("pytest rootdir is not the checkout")
            put(out / "selection.json", {"collected": len(items), "expected": nodes, "problems": problems})
            if problems:
                raise pytest.UsageError("; ".join(problems))
            config.hook.pytest_deselected(items=[item for item in items if item.nodeid not in wanted])
            items[:] = [item for item in items if item.nodeid in wanted]

        def pytest_runtest_logstart(self, nodeid, location):
            log({"event": "start", "nodeid": nodeid})

        def pytest_runtest_logreport(self, report):
            row = {"event": "phase", "nodeid": report.nodeid, "phase": report.when, "outcome": report.outcome,
                   "xfail": hasattr(report, "wasxfail")}
            if report.outcome != "passed":
                row["detail"] = short(reason(report))
            log(row)

    code = int(pytest.main(["-q", "-rs", "--tb=short", "-o", "addopts=", "-o", "junit_family=xunit2",
                            "-p", "no:xdist", "-p", "no:cacheprovider", "--timeout=300",
                            f"--junitxml={private / 'junit.xml'}",
                            *files], plugins=[Evidence()]))
    put(out / "pytest-exit.json", {"exit_code": code})
    return code


def classify(rows):
    if not rows:
        return "not_observed"
    if any(row.get("outcome") == "failed" for row in rows):
        return "failed"
    if any(row.get("xfail") for row in rows):
        return "xfail_or_xpass"
    if any(row.get("outcome") == "skipped" for row in rows):
        return "skipped"
    exact = [(row.get("phase"), row.get("outcome")) for row in rows] == [(phase, "passed") for phase in PHASES]
    return "passed" if exact else "incomplete"


def junit_key(node):
    """The (classname, name) pytest's JUnit writer derives from a node ID (_pytest.junitxml.mangle_test_address)."""
    path, bracket, params = node.partition("[")
    parts = path.split("::")
    parts[0] = re.sub(r"\.py$", "", parts[0].replace("/", "."))
    parts[-1] += bracket + params
    return ".".join(parts[:-1]), parts[-1]


def junit(path, nodes):
    """(problems, per-node status, bounded coverage) read from the raw JUnit, which stays in PRIVATE."""
    try:
        root = ET.parse(path).getroot()
    except (OSError, ET.ParseError) as error:
        return [f"junit.xml: missing or unreadable ({type(error).__name__})"], {}, {"readable": False}
    expected = {junit_key(node): node for node in nodes}
    seen, tags, extra = {}, {}, []
    for case in root.iter("testcase"):
        key = (case.get("classname") or "", case.get("name") or "")
        seen[key] = seen.get(key, 0) + 1
        if key in expected:
            tags.setdefault(key, set()).update({child.tag for child in case} & {"failure", "error", "skipped"})
        else:
            extra.append(".".join(part for part in key if part))
    status = {}
    for key, node in expected.items():
        status[node] = ("missing" if key not in seen else "duplicate" if seen[key] > 1
                        else "+".join(sorted(tags[key])) if tags.get(key) else "clean")
    suite = {name: sum(int(element.get(name) or 0) for element in root.iter("testsuite"))
             for name in ("tests", "failures", "errors", "skipped")}
    problems = [f"junit.xml: {node} is {state}" for node, state in status.items() if state != "clean"]
    if extra:
        problems.append(f"junit.xml: {len(extra)} unexpected testcase(s), first {extra[:3]}")
    if suite["tests"] != len(nodes) or suite["failures"] or suite["errors"] or suite["skipped"]:
        problems.append(f"junit.xml: suite totals {suite} are not {len(nodes)} clean cases")
    coverage = {"readable": True, "testcases": sum(seen.values()), "matched": sum(key in seen for key in expected),
                "unexpected": len(extra), "suite": suite}
    return problems, status, coverage


def report(leg, out, private, suite):
    errors = []

    def read(name, default):
        try:
            return get(out / name)
        except (OSError, ValueError) as error:
            errors.append(f"{name}: missing or unreadable ({type(error).__name__})")
            return default

    pin = read("identity.json", None)
    if pin is None:
        try:
            errors.append("identity refused: " + short(get(out / "identity-error.json").get("error"), 400))
        except (OSError, ValueError, AttributeError):
            pass
    nodes = pin["nodes"] if pin else []
    selection = read("selection.json", {})
    terminal = read("pytest-exit.json", {})
    runtime = read("runtime.json", None)
    if suite != "success" or terminal.get("exit_code") != 0:
        errors.append(f"terminal suite={suite}, pytest exit={terminal.get('exit_code')!r}")
    errors.extend(selection.get("problems") or [])
    if pin and selection.get("expected") != nodes:
        errors.append("selection.json does not hold the node IDs the identity check admitted")
    if pin:
        try:
            if sha256("qa-checkpoints/cases.json") != pin["cases_sha256"]:
                errors.append("cases.json changed after the identity check")
            if git("rev-parse", "HEAD") != pin["qa_commit"]:
                errors.append("the checkout moved off the QA commit during the run")
            if git("status", "--porcelain", "--untracked-files=no"):
                errors.append("tracked files of the checkout changed during the run")
        except (OSError, subprocess.CalledProcessError) as error:
            errors.append(f"checkout could not be re-read ({type(error).__name__})")
    rows = []
    try:
        for line in (out / "phases.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                errors.append("phases.jsonl contains an unreadable event")
    except OSError:
        errors.append("phases.jsonl is missing")
    phases = [row for row in rows if row.get("event") == "phase"]
    started = list(dict.fromkeys(row["nodeid"] for row in rows if row.get("event") == "start"))
    problems, status, coverage = junit(private / "junit.xml", nodes)
    errors.extend(problems)
    tests = []
    for node in nodes:
        mine = [row for row in phases if row.get("nodeid") == node]
        entry = {"nodeid": node, "status": classify(mine), "junit": status.get(node, "not_read"),
                 "phases": [[row.get("phase"), row.get("outcome")] for row in mine]}
        heads = [row["detail"] for row in mine if row.get("detail")]
        if heads:
            entry["detail"] = heads[0]
        tests.append(entry)
        if entry["status"] != "passed":
            errors.append(f"{node}: {entry['status']}")
    unexpected = sorted({row["nodeid"] for row in rows if "nodeid" in row} - set(nodes))
    if unexpected:
        errors.append(f"Unexpected executed nodes: {unexpected[:5]} ({len(unexpected)})")
    unfinished = [node for node in started if not any(
        row.get("nodeid") == node and row.get("phase") == "teardown" for row in phases)]
    if unfinished:
        errors.append(f"Started but did not finish (crash or timeout): {unfinished[:3]}")
    counts = {}
    for entry in tests:
        counts[entry["status"]] = counts.get(entry["status"], 0) + 1
    shown = errors[:40] + ([f"... and {len(errors) - 40} more"] if len(errors) > 40 else [])
    put(out / "summary.json", {
        "verdict": "failed" if errors else "passed", "leg": leg, "suite_outcome": suite,
        "pytest_exit": terminal.get("exit_code"), "expected": len(nodes), "counts": counts, "errors": shown,
        "identity": {key: value for key, value in (pin or {}).items() if key != "nodes"} or None,
        "runtime": runtime, "junit": coverage, "tests": tests})
    for entry in tests:
        print(f"{entry['status']:>14}  junit={entry['junit']:<9} {entry['nodeid']}")
    if errors:
        print(f"{leg}: incomplete or failed QA:\n" + "\n".join(shown), file=sys.stderr)
    else:
        print(f"{leg}: passed {len(nodes)} exact node IDs, every phase and the private JUnit agree.")
    return int(bool(errors))


if __name__ == "__main__":
    usage = "Use: check | identity|test LEG OUT PRIVATE | report LEG OUT PRIVATE SUITE_OUTCOME (OUT, PRIVATE absolute)."
    argv = sys.argv[1:]
    if argv == ["check"]:
        for each in LEGS:
            found = verify(each)
            print(f"OK {each}: {len(found['nodes'])} node IDs on QA commit {found['qa_commit']}")
        raise SystemExit(0)
    if len(argv) < 4 or argv[1] not in LEGS or not (Path(argv[2]).is_absolute() and Path(argv[3]).is_absolute()):
        raise SystemExit(usage)
    command, leg, out, private = argv[0], argv[1], Path(argv[2]), Path(argv[3])
    out.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    if command == "identity" and len(argv) == 4:
        try:
            identity(leg, out)
        except Exception as error:  # the reason is kept beside the other results, then the step fails
            put(out / "identity-error.json", {"leg": leg, "error": short(f"{type(error).__name__}: {error}", 400)})
            raise SystemExit(f"identity refused: {error}") from None
    elif command == "test" and len(argv) == 4:
        raise SystemExit(test(leg, out, private))
    elif command == "report" and len(argv) == 5:
        raise SystemExit(report(leg, out, private, argv[4]))
    else:
        raise SystemExit(usage)

"""One Ubuntu QA selection, two recovery paths side by side. identity/report are stdlib-only; test is run by safe_test."""

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QA_REF = "refs/heads/qual/checkpoint-ubuntu-r5-once"
BROWSER_FILE = "tests/test_archive_recovery_status_browser.py"
OVERLAY = {
    ".github/workflows/qual-checkpoint-ubuntu.yml",
    "qa-checkpoints/run.py",
    "qa-checkpoints/subject.json",
    BROWSER_FILE,
}
ENGINES = ("chromium", "webkit")
THEMES = ("light", "dark")
# The two work lists this run keeps: the frozen archive after a crash, and the root's own pause.
SCENARIOS = {
    "pause": {
        "projection": "3814-root-pause-projection.json",
        "frames": "3814-root-pause-work-list-{theme}.png",
        "rows": {"root-pause-wait", "root-pause-held", "root-pause-queued"},
    },
}


def case(label, path, function, **params):
    return {"label": label, "selector": f"{path}::{function}", "params": params}


# The first run preserved all other results. Only these two views lacked a successful observation.
CASES = tuple(case(f"pause-list-{engine}", BROWSER_FILE, "test_root_pause_recovery_in_main", room_ui=engine)
              for engine in ENGINES)


def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=REPO, text=True).strip()


def identity(out):
    pin = get(REPO / "qa-checkpoints/subject.json")
    product, tree = (pin[key] for key in ("product_commit", "product_tree"))
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (product, tree)):
        raise ValueError("Supply the full independently selected product commit and tree, not a ref.")
    head = git("rev-parse", "HEAD")
    if os.environ.get("GITHUB_EVENT_NAME") != "push" or os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("Only the first run of a push to the explicit QA ref is admissible.")
    if (os.environ.get("GITHUB_REF"), os.environ.get("GITHUB_SHA")) != (QA_REF, head):
        raise ValueError("Not the pushed commit of the explicit QA ref.")
    first_qa = "79b3caeb602764d8b5361d4deba8adf87fa153c1"
    previous_qa = "44f0e74f75edbceabd92980420108ef1cdcc65b7"
    if (git("rev-list", "--parents", "-n", "1", head).split() != [head, previous_qa]
            or git("rev-list", "--parents", "-n", "1", previous_qa).split() != [previous_qa, first_qa]
            or git("rev-list", "--parents", "-n", "1", first_qa).split() != [first_qa, product]):
        raise ValueError("The two-view supplement must follow the first QA commit on the same product.")
    if git("rev-parse", f"{product}^{{tree}}") != tree:
        raise ValueError("Pinned product tree does not match the parent commit.")
    changes = {tuple(line.split("\t")) for line in git("diff", "--name-status", "--no-renames", product, head).splitlines()}
    if changes != {("A", path) for path in OVERLAY} or git("status", "--porcelain"):
        raise ValueError(f"QA overlay is not exactly the named additions in a clean checkout: {sorted(changes)}")
    put(out / "identity.json", {"product_commit": product, "product_tree": tree, "qa_commit": head,
                                "qa_tree": git("rev-parse", "HEAD^{tree}"), "qa_additions": sorted(OVERLAY)})


def test(out):
    import sqlite3
    from importlib.metadata import version

    pin = get(out / "identity.json")
    if pin["qa_commit"] != git("rev-parse", "HEAD") or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Checkout moved or tracked files changed after identity check.")
    if not sys.platform.startswith("linux") or not os.environ.get("OUROBOROS_TEST_TEMP_ROOT"):
        raise ValueError("Only run on the authorized Linux runner through scripts/safe_test.py.")
    if (out / "selection.json").exists():
        raise ValueError("Refusing to mix two attempts' observations.")
    os.environ["OUROBOROS_UI_EVIDENCE_DIR"] = str(out / "ui")
    node = os.environ.get("PLAYWRIGHT_NODEJS_PATH")
    if node != str(REPO / "node-standalone/bin/node"):
        raise ValueError("Expected the explicitly pinned Playwright driver Node.")
    put(out / "runtime.json", {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
                               "playwright": version("playwright"),
                               "node": subprocess.check_output([node, "--version"], text=True).strip()})
    sys.path.insert(0, str(REPO))  # like python -m pytest from the checked-out product
    import pytest

    class Evidence:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            rows, picked, problems = [], [], []
            for target in CASES:
                hits = [item for item in items
                        if item.nodeid.split("[", 1)[0] == target["selector"]
                        and getattr(getattr(item, "callspec", None), "params", {}) == target["params"]]
                rows.append({**target, "matched": [item.nodeid for item in hits]})
                if len(hits) == 1:
                    picked.append(hits[0])
                else:
                    problems.append(f"{target['label']}: expected 1 exact item, collected {len(hits)}")
            if len({item.nodeid for item in picked}) != len(picked):
                problems.append("duplicate collected node id")
            put(out / "selection.json", {"cases": rows, "problems": problems})
            if problems:
                raise pytest.UsageError("; ".join(problems))
            keep = set(picked)
            config.hook.pytest_deselected(items=[item for item in items if item not in keep])
            items[:] = picked  # consumer witnesses / browsers first; one instance of the cost fixture last

        def pytest_runtest_logreport(self, report):
            row = {"nodeid": report.nodeid, "phase": report.when, "outcome": report.outcome,
                   "xfail": bool(getattr(report, "wasxfail", False))}
            with (out / "phases.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    selectors = list(dict.fromkeys(target["selector"] for target in CASES))
    code = int(pytest.main(["-q", "-rs", "--tb=short", "-o", "addopts=", "-p", "no:xdist",
                            "-p", "no:cacheprovider", "--junitxml", str(out / "cases.xml"), *selectors], plugins=[Evidence()]))
    put(out / "pytest-exit.json", {"exit_code": code})
    return code


def report(out, suite):
    errors = []

    def read(name, default):
        try:
            return get(out / name)
        except (OSError, ValueError) as error:
            errors.append(f"{name}: missing or unreadable ({type(error).__name__})")
            return default

    pin = read("identity.json", None)
    selection = read("selection.json", {})
    terminal = read("pytest-exit.json", {})
    runtime = read("runtime.json", None)
    if suite != "success" or terminal.get("exit_code") != 0:
        errors.append(f"terminal suite={suite}, pytest exit={terminal.get('exit_code')!r}")
    if selection.get("problems"):
        errors.extend(selection["problems"])
    by_label = {row["label"]: row for row in selection.get("cases", [])}
    try:
        phases = []
        for line in (out / "phases.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                phases.append(json.loads(line))
            except ValueError:
                errors.append("phases.jsonl contains an unreadable event")
    except OSError:
        errors.append("phases.jsonl is missing")
    observed = []
    for target in CASES:
        hits = by_label.get(target["label"], {}).get("matched", [])
        node = hits[0] if len(hits) == 1 else None
        events = [row for row in phases if row["nodeid"] == node]
        status = ("not_observed" if not events else "failed" if any(r["outcome"] == "failed" for r in events)
                  else "xfail_or_xpass" if any(r["xfail"] for r in events)
                  else "skipped" if any(r["outcome"] == "skipped" for r in events)
                  else "passed" if [(r["phase"], r["outcome"]) for r in events]
                  == [(phase, "passed") for phase in ("setup", "call", "teardown")] else "incomplete")
        observed.append({**target, "nodeid": node, "status": status, "phases": events})
        if status != "passed":
            errors.append(f"{node or target['label']}: {status}")
    unexpected = {row["nodeid"] for row in phases} - {row["nodeid"] for row in observed}
    if unexpected:
        errors.append(f"Unexpected executed nodes: {sorted(unexpected)}")
    nodes = [row["nodeid"] for row in observed if row["nodeid"] is not None]
    if len(nodes) != len(set(nodes)):
        errors.append("One collected node cannot confirm two different cases")

    frames = {}
    for engine in ENGINES:
        parent = f"ui/room-work/{engine}/"
        for scenario, plan in SCENARIOS.items():
            projection = read(parent + plan["projection"], {})
            if projection.get("engine") != engine or not projection.get("browser_version") or set(
                projection.get("themes", {})
            ) != set(THEMES):
                errors.append(f"{engine}/{scenario}: engine and both theme observations not confirmed")
            for theme in THEMES:
                rows = projection.get("themes", {}).get(theme, {})
                if set(rows) != plan["rows"]:
                    errors.append(f"{engine}/{scenario}/{theme}: incomplete work-row evidence")
                name = parent + plan["frames"].format(theme=theme)
                try:
                    raw = (out / name).read_bytes()
                    if not (raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                            and raw.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
                            and struct.unpack(">II", raw[16:24]) == (1100, 722)):
                        raise ValueError("expected a 1100×722 PNG")
                    frames[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
                except (OSError, ValueError, struct.error) as error:
                    errors.append(f"{name}: missing or invalid ({type(error).__name__})")
    if len(frames) != len(ENGINES) * len(THEMES) * len(SCENARIOS):
        errors.append(f"Expected {len(ENGINES) * len(THEMES) * len(SCENARIOS)} frames, kept {len(frames)}")
    put(out / "summary.json", {"automated_checks": "failed" if errors else "passed", "errors": errors,
                               "identity": pin, "runtime": runtime, "suite_outcome": suite, "tests": observed,
                               "png": frames, "visual_inspection": "not_performed_by_automation"})
    if errors:
        print("Incomplete or failed QA:\n" + "\n".join(errors), file=sys.stderr)
    else:
        print(f"Passed {len(observed)} exact test nodes; "
              f"{len(ENGINES) * len(THEMES) * len(SCENARIOS)} frames retained. Visual inspection still required.")
    return int(bool(errors))


if __name__ == "__main__":
    command, dest, *args = sys.argv[1:]
    output = Path(dest)
    if not output.is_absolute():
        raise SystemExit("Evidence destination must be absolute.")
    output.mkdir(parents=True, exist_ok=True)
    if command == "identity" and not args:
        identity(output)
    elif command == "test" and not args:
        raise SystemExit(test(output))
    elif command == "report" and len(args) == 1:
        raise SystemExit(report(output, args[0]))
    else:
        raise SystemExit("Use identity|test DIR, or report DIR SUITE_OUTCOME.")

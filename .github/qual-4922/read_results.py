"""Qualification only (.github/workflows/qual-4922-packet.yml): every target's outcome, read from results.json.

pytest's exit status counts a skip as a pass. Here a target passes only when it selected a test and each test it
selected passed its setup, call and teardown, on Windows with Python 3.10. A skip, an expected failure, an error, a
test outside the targets, a collection failure or a missing phase is a deviation. Prints one JSON verdict and exits 1
on any deviation.

    python .github/qual-4922/read_results.py <evidence folder> <targets file>
"""
import json
import sys
from pathlib import Path

PASSED = {"setup": "passed", "call": "passed", "teardown": "passed"}


def _owner(node: str, targets: list) -> str:
    return next((t for t in targets if node == t or node.startswith((t + "::", t + "["))), "")


def main(folder: str, targets_file: str) -> int:
    targets = Path(targets_file).read_text(encoding="utf-8").splitlines()
    deviations = [] if targets and all(targets) else ["the targets file is empty or has a blank line"]
    try:
        data = json.loads((Path(folder) / "run" / "focused" / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        print(json.dumps({"verdict": "fail", "deviations": [f"no readable results.json ({type(error).__name__})"]}))
        return 1
    environment = data.get("environment") or {}
    if environment.get("platform") != "Windows" or not str(environment.get("python", "")).startswith("3.10."):
        deviations.append(f"ran on {environment.get('platform')} Python {environment.get('python')}")
    if data.get("session_exit_code") != 0:
        deviations.append(f"pytest exit status {data.get('session_exit_code')}")
    deviations += [f"collection failed: {row.get('nodeid')}" for row in data.get("collection_failures") or []]
    selected = data.get("selected_nodeids") or []
    if data.get("tests_collected") != len(selected):
        deviations.append(f"{data.get('tests_collected')} tests collected, {len(selected)} selected")

    phases = {}
    for row in data.get("reports") or []:
        if row.get("is_subtest"):
            if row.get("outcome") != "passed":
                deviations.append(f"subtest {row.get('outcome')}: {row.get('nodeid')}")
            continue
        seen = phases.setdefault(row["nodeid"], {})
        if row["phase"] in seen:
            deviations.append(f"{row['nodeid']}: {row['phase']} reported twice")
        marked = row.get("wasxfail") is not None  # an xfail or xpass: these targets carry no such marker
        seen[row["phase"]] = row["outcome"] + (" (xfail-marked)" if marked else "")

    counts = {target: {"selected": 0, "passed": 0} for target in targets if target}
    for node in selected:
        target = _owner(node, targets)
        if not target:
            deviations.append(f"selected outside the targets: {node}")
            continue
        counts[target]["selected"] += 1
        if phases.get(node) == PASSED:
            counts[target]["passed"] += 1
        else:
            deviations.append(f"{node}: {phases.get(node) or 'never reported'}")
    deviations += [f"selected nothing: {target}" for target, count in counts.items() if not count["selected"]]
    deviations += [f"reported but not selected: {node}" for node in phases if node not in selected]

    print(json.dumps({
        "verdict": "fail" if deviations else "pass",
        "environment": environment, "github": data.get("github"),
        "session_exit_code": data.get("session_exit_code"), "tests_collected": data.get("tests_collected"),
        "passed": sum(count["passed"] for count in counts.values()), "targets": counts, "deviations": deviations,
    }, indent=2))
    return 1 if deviations else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

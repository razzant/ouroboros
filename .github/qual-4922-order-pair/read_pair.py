"""Qualification only (.github/workflows/qual-4922-order-pair.yml): what X and Y ran, in what order, and how.

Per run: environment and commit from tests/ci_evidence.py's results.json, the tests in the order events.jsonl started
them, each phase's outcome, the pytest log's collected line and, for a failed phase, the location its long traceback
ends on. A run's expected selection comes from the args files pytest read (X adds x.args). Outcomes are reported,
never judged: exit 1 only when evidence is missing or a run did not select, collect or run what the pair needs.

    python -I .github/qual-4922-order-pair/read_pair.py <folder with X/ and Y/> <args folder>
"""
import json
import re
import sys
from pathlib import Path

SENSOR_FILE = "tests/test_mcp_result_images.py"
IDENTITY = "assert control.load_settings is config.load_settings"
HEADER = re.compile(r"_+ (.+?) _+")  # `___ title ___`; a traceback's `_ _ _` separator has no title
LOCATION = re.compile(r"(\S+\.py):(\d+): (\S+)")  # a long traceback's last entry: path:line: ExceptionType
COLLECTED = re.compile(r"collected (\d+) items?(?: / \d+ \w+)*")


def _expected(common: list, extra: list) -> list:
    prefixes = tuple(arg.split("=", 1)[1] for arg in common + extra if arg.startswith("--deselect="))
    return [arg for arg in common if "::" in arg and not arg.startswith("-") and not arg.startswith(prefixes)]


def _failure_end(log: list, node: str, phase: str):
    """Where the failed phase's traceback ends (path:line: type), read up to its captured output or next section."""
    name = node.rsplit("::", 1)[-1]
    title, inside, end = name if phase == "call" else f"ERROR at {phase} of {name}", False, None
    for line in log:
        header = HEADER.fullmatch(line.rstrip())
        if header and line.strip("_ ") or line.startswith(("====", "----")):
            if inside:
                break
            inside = bool(header) and header.group(1) == title
        elif inside and (match := LOCATION.fullmatch(line.rstrip())):
            end = f"{match.group(1)}:{match.group(2)}: {match.group(3)}"
    return end


def _run(folder: Path, expected: list) -> tuple:
    gaps, rows, data = [], [], {}
    try:  # a killed session leaves events.jsonl without results.json: read each on its own
        data = json.loads((folder / "focused" / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        gaps.append(f"results.json unreadable ({type(error).__name__}: {error})")
    try:
        rows = [json.loads(line) for line in
                (folder / "focused" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    except (OSError, ValueError) as error:
        gaps.append(f"events.jsonl unreadable ({type(error).__name__}: {error})")
    log_file = folder / "pytest.log"
    log = log_file.read_text(encoding="utf-8", errors="replace").splitlines() if log_file.is_file() else []
    code = folder / "exit_code"
    collected = [match.group(0) for line in log for match in [COLLECTED.search(line)] if match]
    started = [row["nodeid"] for row in rows if row.get("event") == "start"]
    phases = {}
    for row in rows:
        if row.get("event") == "report" and not row.get("is_subtest"):
            phases.setdefault(row["nodeid"], []).append(
                (row["phase"], row["outcome"] + (f" ({row['error_type']})" if row.get("error_type") else "")))
    out = {"exit_code": code.read_text(encoding="utf-8").strip() if code.is_file() else None,
           "environment": data.get("environment"), "github": data.get("github"),
           "collected_line": collected[-1] if collected else None,
           "selected": data.get("selected_nodeids"), "started": started,
           "phases": {node: [f"{phase}: {outcome}" for phase, outcome in seen] for node, seen in phases.items()},
           "failure_ends": {f"{node} {phase}": _failure_end(log, node, phase) for node, seen in phases.items()
                            for phase, outcome in seen if outcome.startswith("failed")}}
    if data.get("collection_failures"):
        gaps.append(f"collection failed: {data['collection_failures']}")
    if out["selected"] != expected or started != expected:
        gaps.append(f"selected {out['selected']} and started {started}, expected {expected}")
    if not collected:
        gaps.append("the pytest log has no collected line")
    for node in expected:
        seen = dict(phases.get(node, []))
        if "setup" not in seen or "teardown" not in seen or (seen["setup"] == "passed" and "call" not in seen):
            gaps.append(f"{node}: incomplete phases {sorted(seen)}")
    return out, gaps


def main(folder: str, args_folder: str) -> int:
    common = (Path(args_folder) / "collection.args").read_text(encoding="utf-8").splitlines()
    x_extra = (Path(args_folder) / "x.args").read_text(encoding="utf-8").splitlines()
    runs, gaps = {}, []
    for label, extra in (("X", x_extra), ("Y", [])):
        runs[label], found = _run(Path(folder) / label, _expected(common, extra))
        gaps += [f"{label}: {gap}" for gap in found]
    x, y = runs["X"], runs["Y"]
    if x["environment"] != y["environment"] or x["github"] != y["github"]:
        gaps.append("X and Y ran on different environments or commits")
    if (x["environment"] or {}).get("platform") != "Linux":
        gaps.append("not a Linux run")
    counts = [run["collected_line"] and run["collected_line"].split()[1] for run in (x, y)]
    if counts[0] != counts[1]:
        gaps.append(f"X and Y collected different counts: {counts}")

    sensor = _expected(common, [])[-1]
    lines = [number for number, text in enumerate(Path(SENSOR_FILE).read_text(encoding="utf-8").splitlines(), 1)
             if text.strip() == IDENTITY]
    identity = f"{SENSOR_FILE}:{lines[0]}" if len(lines) == 1 and sensor.startswith(SENSOR_FILE) else None
    if identity is None:
        gaps.append("the sensor's identity assertion is not where expected")

    def setup(run):
        seen = dict(run["phases"].get(sensor) and [entry.split(": ", 1) for entry in run["phases"][sensor]] or [])
        end = run["failure_ends"].get(f"{sensor} setup")
        at = end and end.rsplit(": ", 1)[0]
        return {"setup": seen.get("setup"), "ends_at": end,
                "at_identity_assertion": bool(identity and at and (at == identity or at.endswith("/" + identity)))}

    print(json.dumps({"evidence": "incomplete" if gaps else "complete", "gaps": gaps,
                      "sensor": {"node": sensor, "identity_assertion": identity, "X": setup(x), "Y": setup(y)},
                      "X": x, "Y": y}, indent=2))
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))

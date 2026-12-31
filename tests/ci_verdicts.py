"""Retry verdicts, recorded durations and a run's verdict list: tests/ci_evidence.py's stdlib CLI half.

scripts/ci_retry.py writes a pass's verdict.json beside its projection (results.json and
events.jsonl, tests/ci_evidence.py) and runs each retry round in `retry-<k>` beside them.
Here is what both need to read them: a report row, the tests it shows failing as their
xfail marker expects, a session's final export, a verdict and whether it lets a red session pass, the run's weight table the lane plugins
shard by (`durations_table`), the table one run's projections make for the next ones
(`collect_durations`), and the complete list of a run's flaky, accepted, failed and
never-run tests and of its planned passes without a verdict (`render_run_verdict`). Stdlib
only: tests/ci_evidence.py's CLI runs these under `python3 -I -S` as its `durations` and
`run-verdict` subcommands.
"""
from __future__ import annotations

import fnmatch
import html
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import runpy
import sys
import tempfile

# These scripts run under -I -S; importing ouroboros.__init__ is not a CI operation.
_spec = importlib.util.spec_from_file_location(
    "_ci_case_facts", Path(__file__).resolve().parents[1] / "ouroboros" / "preflight_case_facts.py")
_case_facts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_case_facts)
PHASES = _case_facts.PHASES
CRASH_FACTS = _case_facts.CRASH_FACTS
attempt_text, error_text = _case_facts.attempt_text, _case_facts.error_text
valid = _case_facts.valid
observed_outcomes = _case_facts.observed_outcomes

# One spelling, the runner's: scripts/run_tests.py sets this marker aside with an attempt's files and takes no
# tests/ helper for it. Read from this checkout's own file by path, never by name: `scripts` is a namespace
# package, so an import finds whichever checkout stands first on sys.path (a miniature one's adapter runs the
# CLI as it loads), and a home in `ouroboros` would start the body's package on the bare interpreter this
# module's CLI runs on. That file's top level is stdlib imports and definitions; its CLI is under its main guard.
SESSION_UNAVAILABLE = runpy.run_path(str(Path(__file__).resolve().parents[1] / "scripts" / "run_tests.py"))[
    "SESSION_UNAVAILABLE"]
# scripts/ci_retry.py: retry round k of a pass runs in <pass>/retry-<k>.
ROUND_DIR = re.compile(r"retry-[1-9][0-9]*")
VERDICTS = frozenset({"green", "flaky", "accepted", "red"})
SYSTEMS = frozenset({"linux", "darwin", "windows"})
# The run's weight table (its frozen plan, scripts/ci_shard_plan.py); the lane plugins read it at collection.
DURATIONS_ENV = "OUROBOROS_CI_DURATIONS"
# The owner's persisted table (ouroboros.test_evidence.TEST_DURATIONS_ENV spells the same key): read for weights when
# CI's table is absent, and brought up to date by every owned session at its end (`record_session_durations`).
TEST_DURATIONS_ENV = "OUROBOROS_TEST_DURATIONS"
# The default lanes' shards that a CI run planned, as ci.yml's `shard-plan` lists them: "Linux:4 Windows:8 macOS:4".
PLANNED_SHARDS_ENV = "OUROBOROS_CI_PLANNED_SHARDS"


def write_json(path: Path, value) -> None:
    """Write an already approved public projection, never a private source blob."""
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix="." + path.name, suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
        os.replace(temporary, path)  # one seam on every Python: 3.10's Path.replace binds os.replace at import
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def cell(value) -> str:
    return html.escape(str(value), quote=True).replace("|", "&#124;").replace("\n", "<br>")


def expected_failures(rows) -> dict[str, str]:
    """{nodeid: its marker's reason} of each test that ran and failed as its xfail marker expects (XFAIL).

    pytest reports that call as "skipped" with the reason in `wasxfail`; tests/ci_evidence.py keeps both and
    gives every skipped row the field (None for a real skip). Its setup and teardown must be on record as passed,
    and every other report of the test too: an xfail at setup (`run=False`, a failed fixture) never ran the test,
    one at teardown is a teardown error the marker absorbed, a call ended by `pytest.xfail()` (error type
    `XFailed`) opted out as a skip does, and a session that ended before one of the phases was reported (a lost
    worker, a torn journal) does not show the test ran whole. A skipped row without the field predates it and
    proves nothing; a strict XPASS is a failed call.
    """
    reasons, spoiled, passed = {}, set(), set()
    for row in rows:
        if (row["phase"] == "call" and row["outcome"] == "skipped" and isinstance(row.get("wasxfail"), str)
                and row.get("error_type") != "XFailed" and not row.get("is_subtest")):
            reasons.setdefault(row["nodeid"], row["wasxfail"])
        elif row["outcome"] != "passed":
            spoiled.add(row["nodeid"])
        elif row["phase"] in ("setup", "teardown") and not row.get("is_subtest"):
            passed.add((row["nodeid"], row["phase"]))
    return {node: reason for node, reason in reasons.items()
            if node not in spoiled and {(node, "setup"), (node, "teardown")} <= passed}


def session_unavailable(root: Path) -> bool:
    """The producer has not established a new journal in this reused directory."""
    return (Path(root) / SESSION_UNAVAILABLE).exists()


def final(root: Path, *, session: str | None = None) -> tuple[dict, str]:
    """The session's final projection, or the reason it cannot be trusted."""
    try:
        if session_unavailable(root):
            return {}, "the reused directory has no confirmed current session"
        data = json.loads((Path(root) / "results.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}, "result projection unavailable"
    # The controller starts its journal before any test. Even if an existing results.json
    # could neither be parked nor replaced, it cannot stand in for that controller.
    try:
        with (Path(root) / "events.jsonl").open("rb") as journal:
            first = journal.readline(128)
        header = json.loads(first) if first.startswith(b'{"event": "session"') else {}
        if header and (not isinstance(header.get("session"), str) or header["session"] != data.get("session")):
            return {}, "result projection belongs to another session"
    except FileNotFoundError:
        pass  # Historical or export-only evidence. A caller's expected identity still applies.
    except (OSError, ValueError, AttributeError):
        return {}, "session identity unavailable"
    if session is not None and (not isinstance(data, dict) or data.get("session") != session):
        return {}, "result projection belongs to another session"
    if _case_facts.valid_final(data):
        return data, ""
    return {}, "invalid result projection"


def journal_rows(root: Path) -> list[dict] | None:
    """The rows of a session's incremental journal (events.jsonl) that name a node; None without one.

    A kill can tear the last line; unparsable rows are skipped.
    """
    try:
        if session_unavailable(root):
            return None
        text = (Path(root) / "events.jsonl").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return _case_facts.journal_reports(text)


def journal_projection(root: Path) -> dict | None:
    """A killed session's stand-in for its export: the lane blocks its journal recorded at
    collection (with that session's identity and system) and the reports it got to; None
    when the journal names no lane. Its exit status is unknown."""
    projection = None
    for row in journal_rows(root) or []:
        if (row.get("event") == "lane" and isinstance(row.get("block"), str)
                and isinstance(row.get("lane"), dict) and isinstance(row.get("github"), dict)):
            projection = projection or {"session_exit_code": None, "reports": [], "github": row["github"],
                                        "environment": row.get("environment") or {}}
            projection[row["block"]] = row["lane"]
        elif row.get("event") == "report" and valid(row) and projection is not None:
            projection["reports"].append(row)
    return projection


def _session_reports(root: Path) -> list[dict]:
    """One session's reports: its final export's, else its journal's valid report rows."""
    data, error = final(root)
    if not error:
        return data["reports"]
    return [row for row in journal_rows(root) or [] if row.get("event") == "report" and valid(row)]


def platform_name(value: str) -> str:
    """linux, darwin or windows, from `sys.platform` or `platform.system()`; anything else lowercased."""
    value = str(value).lower()
    if value.startswith("linux"):
        return "linux"
    return "windows" if value.startswith(("win", "cygwin")) else value


def system_of(data: dict) -> str:
    environment = data.get("environment") if isinstance(data.get("environment"), dict) else {}
    return platform_name(environment.get("platform", ""))


def _table_shape_holds(table) -> bool:
    def milliseconds(value):
        return isinstance(value, dict) and all(isinstance(key, str) and type(count) is int and count >= 0
                                               for key, count in value.items())

    def per_system(value):
        return isinstance(value, dict) and all(milliseconds(files) for files in value.values())
    source = table.get("source") if isinstance(table, dict) else None
    return bool(isinstance(source, dict) and table.get("format") == 1 and isinstance(source.get("run_id"), str)
                and source["run_id"] and per_system(table.get("platforms")) and milliseconds(table.get("ui_nodes", {})))


def durations_table() -> tuple[dict | None, str]:
    """(the run's weight table, "") from $OUROBOROS_CI_DURATIONS, or (None, why it is not used).

    Unset is no table and no reason. A table that cannot be read or has another shape is a reason, and the
    lanes fall back to their positional weights. Only this table may weigh a whole-lane proof's shards: every
    session of a run reads the same copy, so their packing agrees; the owner's table (`recorded_durations_table`)
    changes while the run goes on.
    """
    return _read_table(os.environ.get(DURATIONS_ENV))


def recorded_durations_table() -> tuple[dict | None, str]:
    """The run's table (`durations_table`), else the owner's persisted one ($OUROBOROS_TEST_DURATIONS): what sizes
    and orders the xdist pass's serial groups (tests/conftest.py, scripts/run_tests.py), never a lane's shards.
    An owner's table that no session has written yet is no table and no reason."""
    if os.environ.get(DURATIONS_ENV):
        return durations_table()
    path = os.environ.get(TEST_DURATIONS_ENV)
    return _read_table(path) if path and Path(path).exists() else (None, "")


def _read_table(path) -> tuple[dict | None, str]:
    if not path:
        return None, ""
    try:
        table = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        return None, f"the durations table is unreadable ({type(error).__name__})"
    if not _table_shape_holds(table):
        return None, "the durations table has another shape"
    return table, ""


def session_file_durations(reports) -> dict:
    """Milliseconds per file of one session's reports: the setup, call and teardown time of every test, subtests
    excluded (their time lies within their test's call). A file with a crashed worker's report is left out: its
    time is not whole."""
    files, broken = {}, set()
    for row in reports:
        path = str(row.get("nodeid", "")).split("::", 1)[0]
        if row.get("phase") == "crash":
            broken.add(path)
            continue
        seconds = row.get("duration_seconds")
        if row.get("is_subtest") or row.get("phase") not in PHASES or type(seconds) not in (int, float):
            continue
        seconds = max(seconds, 0) if math.isfinite(seconds) else 0
        files[path] = files.get(path, 0) + seconds
    return {path: round(files[path] * 1000) for path in sorted(files) if path not in broken}


def _complete_times(reports) -> dict:
    """Seconds per node of the tests one session completed: setup, call and teardown, subtests excluded.

    A test is complete once its setup passed and its call and teardown are reported, whatever those two's
    outcomes: a red phase took its time too. A failed or skipped setup ran no body (pytest still reports a
    teardown), so its short time must not stand for the execution a retry really makes. One a crashed worker's
    report names, or one the session left before its teardown (stopped or killed while it ran), has no whole
    time."""
    seconds, seen, broken = {}, set(), set()
    for row in reports:
        node = row["nodeid"]
        if row["phase"] == "crash":
            broken.add(node)
        elif not row.get("is_subtest"):
            if row["phase"] != "setup" or row["outcome"] == "passed":
                seen.add((node, row["phase"]))
            value = row.get("duration_seconds")
            value = max(value, 0) if type(value) in (int, float) and math.isfinite(value) else 0
            seconds[node] = seconds.get(node, 0) + value
    return {node: value for node, value in seconds.items()
            if node not in broken and all((node, phase) in seen for phase in PHASES)}


def record_session_durations(path, reports, *, system: str, rootpath, run_id: str, sha: str = "") -> str:
    """Fold one session's file times into the owner's table at ``path`` (format 1, the shape `durations_table`
    reads): the files this session ran replace their entries for this system, entries for files absent from
    ``rootpath`` are dropped, other systems' entries stay, and an unreadable or misshapen table starts afresh
    (a table with the retired `serial` part loses it). Returns "" or why nothing was written."""
    files = session_file_durations(reports)
    if not files:
        return "no whole test file ran"
    path, system = Path(path), platform_name(system)
    try:
        table = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        table = None
    if not _table_shape_holds(table):
        table = {"format": 1, "platforms": {}, "source": {}, "ui_nodes": {}}
    table.pop("serial", None)  # no producer can fill it (ids stay plain) and its reader, `serial_shards`, is gone
    platforms = table["platforms"].setdefault(system, {})
    platforms.update(files)
    for part in (platforms,):
        for name in [name for name in part if not (Path(rootpath) / name).exists()]:
            del part[name]
        ordered = {name: part[name] for name in sorted(part)}
        part.clear()
        part.update(ordered)
    table["source"] = {"run_id": run_id, "sha": sha}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        staging = path.with_name(path.name + ".tmp")
        staging.write_text(json.dumps({key: table[key] for key in sorted(table)}, indent=1, sort_keys=True) + "\n",
                           encoding="utf-8")
        os.replace(staging, path)
    except OSError as error:
        return f"the durations table could not be written ({type(error).__name__}: {error})"
    return ""


def verdict_shape(verdict) -> bool:
    """A retry verdict as scripts/ci_retry.py writes it, as far as its readers rely on it."""
    def rows(value, key="nodeid"):
        return isinstance(value, list) and all(isinstance(row, dict) and isinstance(row.get(key), str)
                                               for row in value)
    return (isinstance(verdict, dict) and verdict.get("format") == 1
            and isinstance(verdict.get("verdict"), str) and verdict["verdict"] in VERDICTS
            and isinstance(verdict.get("github"), dict) and isinstance(verdict.get("rounds"), list)
            and bool(verdict["rounds"])
            and all(isinstance(row, dict) and isinstance(row.get("dir"), str)
                    and (row["dir"] == "." or ROUND_DIR.fullmatch(row["dir"])) for row in verdict["rounds"])
            and rows(verdict.get("flaky")) and rows(verdict.get("failed")) and rows(verdict.get("accepted"))
            and all(type(row.get("issue")) is int for row in verdict["accepted"])
            and isinstance(verdict.get("not_run"), list)
            and all(isinstance(node, str) for node in verdict["not_run"]))


def verdict_counts(verdict: dict) -> dict[str, int]:
    """Flaky, accepted, blocking failed and never-run tests; `failed` lists accepted ones too."""
    accepted = {row["nodeid"] for row in verdict["accepted"]}
    return {"flaky": len(verdict["flaky"]), "accepted": len(accepted), "not_run": len(verdict["not_run"]),
            "failed": len({row["nodeid"] for row in verdict["failed"]} - accepted)}


def verdict_passes(verdict: dict) -> bool:
    """Green, flaky or accepted, and its own lists agree: nothing failed unaccepted, nothing left unrun."""
    counts = verdict_counts(verdict)
    return verdict["verdict"] != "red" and not counts["failed"] and not counts["not_run"]


def verdict_file(root: Path) -> tuple[dict | None, str]:
    """(the retry verdict beside a pass's projection, why it cannot be read); (None, "") without one."""
    path = Path(root) / "verdict.json"
    if not path.exists():
        return None, ""
    try:
        verdict = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, "its retry verdict is unreadable"
    return (verdict, "") if verdict_shape(verdict) else (None, "its retry verdict is invalid")


def _ui_times(directory: Path, data: dict) -> dict:
    """Seconds per node of a UI pass: each node of its assignment once, by its first complete execution.

    The pass's own session comes first, then the retry rounds in the order its verdict lists them
    (scripts/ci_retry.py): a test the session stopped or was killed before reaching first runs in a
    round, and counts there. A retry of a test that completed before adds nothing, and a test that
    never completed stays out. A round's test outside the assignment is another shard's."""
    lane = data["ui_browser"]
    assigned = lane.get("assigned", lane.get("full"))
    if not (isinstance(assigned, list) and all(isinstance(node, str) for node in assigned)):
        return {}
    wanted, times = set(assigned), {}
    verdict, _ = verdict_file(directory)
    rounds = [row["dir"] for row in verdict["rounds"] if row["dir"] != "."] if verdict else []
    for reports in [data["reports"]] + [_session_reports(directory / name) for name in rounds]:
        for node, seconds in _complete_times(reports).items():
            if node in wanted:
                times.setdefault(node, seconds)
    return times


def collect_durations(root: Path, *, run_id: str, sha: str, planned: str = "") -> dict:
    """One run's weight table for the shards of later runs (tests/default_lane.py, tests/browser_lane.py).

    Integer milliseconds, keys sorted: per test FILE and system, the setup, call and
    teardown time of every report of the default lanes' passes (`platforms`); per node,
    the time of the UI lane's first complete execution of each node (`ui_nodes`,
    `_ui_times`: a continuation round's included). A pass is a projection carrying a
    `default_parallel`, `default_serial` or `ui_browser` block, or an unsharded `parallel`
    or `serial` pass directory without one (run_tests.py's battery): the caller decides
    which artifacts lie under root. A UI session killed before its export is the lane
    block its journal recorded (`journal_projection`). The default lanes' retry rounds,
    collections without reports, projections of an unknown system and subtest reports
    (their time lies within their test's call) are left out. Of one pass (system, lane,
    shard) the highest run attempt counts, then the larger projection (for UI, the more
    nodes timed), then the first path, so a projection downloaded twice counts once.

    ``planned`` names the run's shards ($OUROBOROS_CI_PLANNED_SHARDS). Unless every one
    of them left both its passes, each with a report of every test assigned to it,
    `platforms` stays empty: the next plan takes the newest table's file times whole
    (scripts/ci_shard_plan.py), and a part of them, after a red download or a killed
    shard, must not displace the last complete ones.
    """
    chosen, passes = {}, set()
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not ROUND_DIR.fullmatch(name))
        directory = Path(directory)
        if "results.json" in files:
            data, error = final(directory)
            if error:
                continue
        else:
            data = journal_projection(directory) if "events.jsonl" in files else None
            if data is None or not isinstance(data.get("ui_browser"), dict):
                continue
        if system_of(data) not in SYSTEMS:
            continue
        lane = next((key for key in ("default_parallel", "default_serial", "ui_browser")
                     if isinstance(data.get(key), dict)), None)
        if lane is None and directory.name not in ("parallel", "serial"):
            continue
        key = (system_of(data), lane or directory.name, str(data[lane].get("shard")) if lane else "")
        measured = _ui_times(directory, data) if lane == "ui_browser" else data["reports"]
        if lane and lane != "ui_browser":
            if set(data[lane].get("assigned") or ()) - {row["nodeid"] for row in measured}:
                continue  # Broken off: a test assigned to it has no report.
            passes.add(key)  # Also a pass that was given no test: a shard may hold none of its kind.
        if not measured:
            continue
        identity = data.get("github") if isinstance(data.get("github"), dict) else {}
        attempt = identity.get("run_attempt")
        rank = (int(attempt) if isinstance(attempt, str) and attempt.isdecimal() else 0, len(measured))
        if key not in chosen or rank > chosen[key][0]:
            chosen[key] = (rank, measured)
    lacking = [f"{name} shard {shard}/{count}" for name, _, count in (spec.partition(":") for spec in planned.split())
               for shard in range(1, int(count) + 1)
               if not {({"macOS": "darwin"}.get(name, name.lower()), lane, str([shard, int(count)]))
                       for lane in ("default_parallel", "default_serial")} <= passes]
    if lacking:
        print(f"::notice::no whole proof of {', '.join(lacking)}: this run's table carries no file times.")
    files, nodes = {}, {}
    for (name, lane, _), (_, measured) in chosen.items():
        if lane == "ui_browser":
            for node, seconds in measured.items():
                nodes[node] = nodes.get(node, 0) + seconds
            continue
        for row in measured:
            seconds = row.get("duration_seconds")
            if row.get("is_subtest") or type(seconds) not in (int, float) or not math.isfinite(seconds):
                seconds = 0
            path = row["nodeid"].split("::", 1)[0]
            totals = files.setdefault(name, {})
            totals[path] = totals.get(path, 0) + max(seconds, 0)

    def milliseconds(totals):
        return {key: round(totals[key] * 1000) for key in sorted(totals)}
    return {"format": 1, "platforms": {} if lacking else {name: milliseconds(files[name]) for name in sorted(files)},
            "source": {"run_id": run_id, "sha": sha}, "ui_nodes": milliseconds(nodes)}


def durations_command(args) -> int:
    table = collect_durations(args.evidence_root, run_id=args.run_id, sha=args.sha,
                              planned=os.environ.get(PLANNED_SHARDS_ENV, ""))
    write_json(args.out, table)
    counts = [f"{name} {len(files)} files" for name, files in table["platforms"].items()]
    print(f"DURATIONS run {args.run_id}: " + ", ".join(counts + [f"{len(table['ui_nodes'])} UI nodes"]))
    if not counts and not table["ui_nodes"]:
        print("::warning::no whole default lane and no UI lane pass was found; the table weighs nothing.")
    return 0


# ci.yml uploads the same full-test passes as mandatory proof and as diagnostic evidence.
ARTIFACT = re.compile(r"(.+)-([0-9]+)-([1-9][0-9]*)")
DEFAULT_PROOF = re.compile(r"default-ci-shard-(Linux|macOS|Windows)-([0-9]+)-([0-9a-f]{40})")
UI_PROOF = re.compile(r"ui-ci-full-shard-[0-9]+-([0-9a-f]{40})")
RUNNER_MATRIX_OS = {"Linux": "ubuntu-latest", "macOS": "macos-latest", "Windows": "windows-latest"}
DESKTOP_ARTIFACT = re.compile(r"ci-evidence-(?:full-test|journal-persist)-(ubuntu|macos|windows)-[^-]+(?:-shard-[0-9]+)?")
LINUX_ARTIFACT = re.compile(r"ci-evidence-(?:quick-test-[0-9]+|system-e2e-mock)")


def _matrix_shards(workflow: str, job: str) -> list[int]:
    """The shards a job's matrix lists in this checkout's workflow file, read without a YAML parser."""
    text = (Path(__file__).resolve().parents[1] / ".github/workflows" / workflow).read_text(encoding="utf-8")
    body = re.search(rf"^  {job}:\n((?:    .*\n|\n)*)", text, re.MULTILINE)
    matrix = re.search(r"^        shard: (\[.*\])$", body[1], re.MULTILINE) if body else None
    shards = json.loads(matrix[1]) if matrix else None
    if not shards or any(type(shard) is not int or shard < 1 for shard in shards):
        raise ValueError("unreadable shard matrix")
    return shards


def planned_passes(*, run_id: str, sha: str, scope: str, legs: str, persist: str) -> tuple[list[str], list[str]]:
    """Known retry passes, and which components of the plan could not be read.

    The desktop lists are independent outputs of `shard-plan`. The other jobs are known
    from the scope and the checked-out matrices, even when that job never ran.
    """
    both = ("parallel", "serial")
    jobs, notes = [], []
    for name, value in (("full-test-runs", legs), ("journal-persist", persist)):
        try:
            rows = json.loads(value)
            if not isinstance(rows, list):
                raise ValueError("expected a list")
            if name == "full-test-runs":
                if not all(isinstance(leg, dict) and isinstance(leg.get("os"), str)
                           and type(leg.get("shard")) is int and leg["shard"] > 0 for leg in rows):
                    raise ValueError("invalid desktop leg")
                jobs.extend((f"ci-evidence-full-test-{leg['os']}-shard-{leg['shard']}", both) for leg in rows)
            else:
                if not all(isinstance(system, str) and system for system in rows):
                    raise ValueError("invalid PERSIST system")
                jobs.extend((f"ci-evidence-journal-persist-{system}", both) for system in rows)
        except ValueError:
            notes.append(f"the {name} plan is unreadable: which of its passes are absent is unknown")
    if scope != "tests":
        jobs.append(("ci-evidence-system-e2e-mock", ("scenarios", "cancellation")))
        matrices = [("ci.yml", "quick-test", "ci-evidence-quick-test-{}", both)]
        if sha:
            matrices.append(("ui-browser.yml", "ui-shard", "ui-ci-full-shard-{}-" + sha, ("host",)))
        else:
            notes.append("the commit SHA is unavailable: which UI shard artifacts are absent is unknown")
        for workflow, job, artifact, passes in matrices:
            try:
                jobs.extend((artifact.format(k), passes) for k in _matrix_shards(workflow, job))
            except (OSError, ValueError):
                notes.append(f"the {job} matrix is unreadable: which of its passes are absent is unknown")
    return [f"{job}-{run_id}/{directory}" for job, directories in jobs for directory in directories], notes


def _verdict_artifact(name: str):
    """Read identity from a known CI artifact name, including its proof aliases."""
    version = ARTIFACT.fullmatch(name)
    job, run, attempt = (version[1], version[2], int(version[3])) if version else (name, "", 0)
    default, ui = DEFAULT_PROOF.fullmatch(job), UI_PROOF.fullmatch(job)
    sha = default[3] if default else ui[1] if ui else ""
    if default:
        job = f"ci-evidence-full-test-{RUNNER_MATRIX_OS[default[1]]}-shard-{default[2]}"
    if desktop := DESKTOP_ARTIFACT.fullmatch(job):
        system = {"ubuntu": "linux", "macos": "darwin", "windows": "windows"}[desktop[1]]
    elif ui or LINUX_ARTIFACT.fullmatch(job):
        system = "linux"
    else:
        return None
    return job + ("-" + run if run else ""), run, attempt, sha, system, bool(default)


def run_verdicts(root: Path, planned=(), *, run_id="", sha="", run_attempt=0
                 ) -> list[tuple[str, dict | None, str, int | None]]:
    """Newest matching verdict per job/pass, plus named gaps, retaining older results when evidence is lost.

    On a rerun a job may have carried forward or run again without a new artifact. A
    successful wildcard download and an older verdict alone cannot distinguish them.
    Rows carry (label, verdict, gap reason, earlier attempt); evidence from a newer
    archive can name a gap even when the old report remains readable.
    """
    root, latest, kept, invalid, artifacts = Path(root).resolve(), {}, {}, {}, {}
    for directory, dirs, files in os.walk(root):
        dirs[:] = sorted(name for name in dirs if not ROUND_DIR.fullmatch(name))
        directory = Path(directory)
        label = directory.relative_to(root).as_posix()
        # The artifact may be the root itself or sit beneath grouping folders.
        if identity := _verdict_artifact(directory.name):
            artifacts[directory] = identity
            job, _, attempt, _, _, _ = identity
            latest[job] = max(latest.get(job, (0, "")), (attempt, label))
        if "verdict.json" not in files:
            continue
        source = next((path for path in (directory, *directory.parents) if path in artifacts), None)
        if source is None:
            # A loose report keeps its relative path without inferring a run or attempt from a folder name.
            key = label
            artifact_run, attempt, artifact_sha, system, default = "", 0, "", "", False
        else:
            job, artifact_run, attempt, artifact_sha, system, default = artifacts[source]
            key = "/".join((job, *directory.relative_to(source).parts))
        verdict, why = verdict_file(directory)
        expected = (("run_id", run_id), ("run_id", artifact_run), ("sha", sha), ("sha", artifact_sha),
                    ("run_attempt", str(attempt) if attempt else ""))
        if verdict is not None:
            mismatch = dict.fromkeys(field for field, wanted in expected
                                     if wanted and verdict["github"].get(field) != wanted)
            if verdict.get("pass") != directory.name:
                mismatch["pass"] = None
            if system and platform_name(verdict.get("platform", "")) != system:
                mismatch["platform"] = None
            if run_attempt and attempt > run_attempt:
                mismatch["run_attempt"] = None
            if mismatch:
                verdict, why = None, "its retry verdict does not match " + ", ".join(mismatch)
        if verdict is None:
            invalid[key] = max(invalid.get(key, (0, "", "")), (attempt, label, why))
            continue
        # Same-attempt copies cover one pass. A conflicting copy cannot erase a blocking row.
        rank = (attempt, not verdict_passes(verdict), not default)
        if key not in kept or rank > kept[key][0]:
            kept[key] = (rank, label, verdict)

    rows = []
    for key in {*planned, *kept, *invalid}:
        job, slash, directory = key.partition("/")
        newest, artifact = latest.get(job, (0, ""))
        record = kept.get(key)
        source_attempt = record[0][0] if record else 0
        issue = invalid.get(key)
        if issue and issue[0] >= newest and (not record or issue[0] > source_attempt):
            missing_label, why = issue[1:]
        elif newest > source_attempt and (record or issue):
            missing_label, why = artifact + slash + directory, f"attempt {newest} left no verdict of this pass"
        elif not record:
            missing_label, why = key, "no downloaded artifact carries its verdict"
        else:
            why = ""
        if record:
            earlier = source_attempt if max(newest, run_attempt) > source_attempt else None
            rows.append((record[1], record[2], "", earlier))
        if why:
            rows.append((missing_label, None, why + ("; the table keeps an older one" if record else ""), None))
    return sorted(rows, key=lambda row: row[0])


SECTIONS = (
    ("flaky", "FLAKY", "failed, then passed on its one retry; does not block"),
    ("accepted", "ACCEPTED", "failed; its open issue carries the owner's not-a-product-bug label; does not block"),
    ("failed", "FAILED", "failed twice, or its retry never ran; blocks"),
    ("not_run", "NOT RUN", "assigned, never executed; blocks"),
)


def render_run_verdict(root: Path, *, repo: str = "", planned=None, required=(), notes=(),
                       run_id="", sha="", run_attempt=0) -> tuple[str, dict]:
    """(markdown section, JSON facts) of the run's retry verdicts and evidence gaps, uncapped.

    `failed` lists only blocking failures; an accepted one is listed once, as accepted.
    `missing` names what these lists may lack: each pass without a verdict (`run_verdicts`), each `required`
    label pattern (fnmatch) no verdict matches, then the caller's `notes`. `earlier_attempts` names retained
    reports not verified for the current attempt. `not_run` stays the tests a verdict says never ran.
    """
    rows = {key: [] for key, _, _ in SECTIONS}
    lanes, missing, earlier_attempts = [], [], []
    for label, verdict, why, earlier in run_verdicts(root, planned or (), run_id=run_id, sha=sha,
                                                    run_attempt=run_attempt):
        if verdict is None:
            missing.append(f"{label}: {why}")
            continue
        if earlier is not None:
            earlier_attempts.append(label)
        continued = verdict.get("continued")
        lanes.append({"label": label, "verdict": verdict["verdict"], "rounds": len(verdict["rounds"]),
                      "reason": "; ".join(filter(None, [
                          f"{continued} test(s) a stopped session left ran in a later round"
                          if type(continued) is int and continued else "", str(verdict.get("reason") or ""),
                          (f"From attempt {earlier}" if earlier else "Source attempt unknown")
                          if earlier is not None else ""]))})
        issues = {row["nodeid"]: row["issue"] for row in verdict["accepted"]}
        rows["flaky"] += [{"label": label, "nodeid": row["nodeid"],
                           **(row["first"] if isinstance(row.get("first"), dict) else {})} for row in verdict["flaky"]]
        rows["accepted"] += [{"label": label, "nodeid": node, "issue": issue} for node, issue in issues.items()]
        rows["failed"] += [{"label": label, "nodeid": row["nodeid"],
                            "attempts": row["attempts"] if isinstance(row.get("attempts"), list) else []}
                           for row in verdict["failed"] if row["nodeid"] not in issues]
        rows["not_run"] += [{"label": label, "nodeid": node} for node in verdict["not_run"]]
    missing += [f"{pattern}: no retry verdict matches this required lane" for pattern in required
                if not any(fnmatch.fnmatchcase(lane["label"], pattern) for lane in lanes)]

    def detail(key, row):
        if key == "flaky":
            first = attempt_text(row)
            return f" (first: {cell(first)})" if first else ""
        if key == "accepted":
            link = f"https://github.com/{repo}/issues/{row['issue']}" if repo else ""
            return f" — [#{row['issue']}]({link})" if link else f" — #{row['issue']}"
        if key == "failed":
            tries = "; ".join(attempt_text(attempt) for attempt in row["attempts"] if isinstance(attempt, dict))
            return f" ({cell(tries)})" if tries else ""
        return ""
    if planned is None and not required:
        notes = (*notes, "which passes were planned is unknown")
    no_verdict = (str(len(missing)) if not notes else
                  f"{len(missing)} named (total unknown)" if missing else "unknown")
    lines = ["## CI test verdicts — " + ", ".join(f"{name} {len(rows[key])}" for key, name, _ in SECTIONS)
             + f", NO VERDICT {no_verdict}", ""]
    if earlier_attempts:
        lines[0] += f", EARLIER REPORT {len(earlier_attempts)}"
        lines += ["The table keeps reports from earlier attempts. Their current status is unverified: "
                  "the jobs may have carried forward or rerun without a report.", ""]
    missing += notes
    if missing:
        lines += ["**Incomplete:** counts describe the reports available to this table; each job's own result stands.",
                  "", *(f"- {cell(item)}" for item in missing), ""]
    if lanes:
        lines += ["| Job / pass | Verdict | Rounds | Note |", "| --- | --- | --- | --- |"]
        lines += [f"| {cell(lane['label'])} | {cell(lane['verdict'])} | {lane['rounds']} | {cell(lane['reason'])} |"
                  for lane in lanes]
    else:
        lines.append("No retry verdict was found beneath the evidence root.")
    for key, name, meaning in SECTIONS:
        if not rows[key]:
            continue
        lines += ["", f"### {name} ({len(rows[key])}) — {meaning}"]
        current = None
        for row in rows[key]:
            if row["label"] != current:
                current = row["label"]
                lines += ["", f"**{cell(current)}**", ""]
            lines.append(f"- {cell(row['nodeid'])}{detail(key, row)}")
    return "\n".join(lines) + "\n", {**rows, "lanes": lanes, "missing": missing, "earlier_attempts": earlier_attempts}


def run_verdict_command(args) -> int:
    """Diagnostic: the verdicts themselves decided their jobs; nothing here fails a step."""
    notes = [f"the download of the {name} did not succeed ({outcome})"
             for name, _, outcome in (pair.partition("=") for pair in args.download)
             if outcome not in ("success", "skipped")]
    planned, run_attempt = None, 0
    # Label patterns alone are the caller's whole list of what must have a verdict: no plan is asked for beside them.
    if any((args.run_id, args.sha, args.scope, args.legs, args.persist, args.run_attempt)):
        if args.run_id:
            planned, gaps = planned_passes(run_id=args.run_id, sha=args.sha, scope=args.scope, legs=args.legs,
                                           persist=args.persist)
            notes.extend(gaps)
        else:
            notes.append("the run identity is unavailable: the run plan cannot name its artifacts")
        if re.fullmatch(r"[1-9][0-9]*", args.run_attempt):
            run_attempt = int(args.run_attempt)
        else:
            notes.append("the run attempt is unknown: the freshness of the downloaded reports cannot be verified")
    try:
        text, facts = render_run_verdict(args.evidence_root, repo=os.environ.get("GITHUB_REPOSITORY", ""),
                                         planned=planned, required=args.required_lanes, notes=notes,
                                         run_id=args.run_id, sha=args.sha, run_attempt=run_attempt)
    except Exception as error:
        print(f"::warning::the run's test verdicts are unavailable ({type(error).__name__}).")
        return 0
    try:
        write_json(args.out, facts)
    except OSError as error:
        print(f"::warning::{args.out} is unavailable ({type(error).__name__}).")
    try:
        with args.summary.open("a", encoding="utf-8") as handle:
            handle.write(text)
    except OSError as error:
        print(f"::warning::the verdict summary is unavailable ({type(error).__name__}).")
    sys.stdout.buffer.write(text.encode("utf-8", "replace"))
    sys.stdout.flush()
    return 0

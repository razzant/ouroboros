#!/usr/bin/env python3
"""Run the local test battery the fast, correct way.

    python scripts/run_tests.py                  full battery (node lane + every default-lane test)
    python scripts/run_tests.py --selected --base HEAD  commit/PR floor + affected tests, with both lanes
    python scripts/run_tests.py --selected --keep-going ...  the same, but a red lane does not skip the next
    python scripts/run_tests.py --selected --each-commit ...  also what each first-parent commit since --base changed
    python scripts/run_tests.py --selected --plan ...  the machines that share its xdist pass; --part K/N runs one share of
                                                 it, --parts N --parts-from DIR takes over what they finished and does the rest
    python scripts/run_tests.py --whose --base B [TESTS]  a change's affected tests (or the named ones); each red runs again
                                                 alone, then on B, and the last lines say what the change broke and what
                                                 was red before it (--screens: the browser tests it touches)
    python scripts/run_tests.py --node            only the complete Node lane (CI runs it as its own step)
    python scripts/run_tests.py --evidence-dir DIR  pytest diagnostics in DIR/<phase>, passed by argv; with --node, DIR/node.json
    python scripts/run_tests.py tests/test_x.py  focused run; every argument is forwarded to pytest
    python scripts/run_tests.py --lane-pass parallel|exclusive PATHS ...  one CI pass over explicit test targets

A bare call always means the FULL battery — it never skips a test on the
strength of an earlier run. It runs the two passes of `ouroboros.preflight_runner`
and `.github/workflows/ci.yml`: one xdist pass in which `serial("<resource>")`
tests take turns per resource beside everything else (tests/conftest.py), then the
`serial("exclusive")` tests alone in one process.
The reviewed-commit gate and CI stay the authority: this script is feedback.

Re-executes through safe_test: isolated HOME/data, owner/provider env scrubbed,
durable logs/source/diagnostics in <checkout>/../.test-evidence by default, where
`test-durations.json` keeps every session's file times (`OUROBOROS_TEST_DURATIONS`,
tests/ci_evidence.py): the table the xdist groups are ordered by, longest first.
Ctrl-C reaches each phase's runner, allowing pytest JUnit/results export before escalation.
Marker exclusions/xdist flags come from the gate's SSOT
(`LANE_EXCLUSION_EXPR`, `PARALLEL_PASS_FLAGS`), including CI's `--lane-pass`.
That form takes test targets (or ci_retry's targets-only @file) and the existing
CI output and shard options, not arbitrary pytest switches. The @file path is
relative to the caller; its test targets are still relative to the checkout.
Conftest isolates test roots.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

_PYTEST_EXIT_NO_TESTS = 5
# What a deferral that could not select the other changes records in selection.json as `selection_problem`: fixed text, so no
# exception and no path reaches the public evidence. The floor and the Node lane still run.
_DEFER_FALLBACK = ("the deferral could not select the other changes (their scan failed or they escalate for a cause this leg "
                   "does not name): this leg ran only the contract floor, the Node lane and the author's extra tests")
# xdist's worker identity of a session this script may be started FROM (a test of the runner under
# `-n`): inherited, it would make the battery's own controller take itself for a worker.
_OUTER_WORKER_KEYS = ("PYTEST_XDIST_WORKER", "PYTEST_XDIST_TESTRUNUID", "PYTEST_XDIST_WORKER_COUNT")
_INTERRUPT_EXPORT_SEC, _INTERRUPT_TERM_SEC = 7, 2  # busy xdist workers already spend ~5 s in teardown
# In a pass's evidence directory while its producer (tests/ci_evidence.py) has put no new journal there: the
# results.json and events.jsonl an earlier session left describe no current one. Spelled once, here, where a
# selected run sets it aside with an attempt's files; the producer and its readers take it from this file
# (tests/ci_verdicts.py), which is why this module's top level stays stdlib imports and definitions.
SESSION_UNAVAILABLE = "evidence-session-unavailable"
# The test source one machine of post-merge.yml takes on (``--plan``). The slowest hosted Windows machine seen needs six to
# seven minutes a megabyte (AMD family 25, four workers, 24 December 2026; the newest needs under two), so a share takes it
# less than two thirds of the step's 280 minutes. It runs its share in so many passes: one that a dead worker breaks off costs
# the machine that answers for them all a part of a share, and a further pass costs the slowest machine two or three minutes.
MACHINE_BYTES, MACHINE_PASSES = 25_000_000, 4
# How many times an xdist pass goes on after a test took its worker with it (``_goes_on``). Each costs a quarter of an hour for a
# test that hangs and some minutes for what it left, and beside its share the slowest machine has about an hour.
FURTHER_ROUNDS = 3


def _cpu_default() -> int:
    """xdist's own CPU default: physical cores whenever psutil is importable, else the logical count."""
    try:
        import psutil
        physical = psutil.cpu_count(logical=False)
    except Exception:
        physical = None
    return physical or os.cpu_count() or 1


def _pass_slots(argv: list[str], workers: int) -> int:
    """The slots one pass really uses, for its ledger row: the admitted workers for an xdist pass (`-n`), a Node
    lane's `--test-concurrency` or the warm's `--workers` within them, one for the one-process pass."""
    if "-n" in argv:
        return workers
    for index, arg in enumerate(argv):
        if arg.startswith("--test-concurrency=") and arg.partition("=")[2].isdecimal():
            return min(int(arg.partition("=")[2]), workers)
        if arg == "--workers" and index + 1 < len(argv) and argv[index + 1].isdecimal():
            return min(int(argv[index + 1]), workers)
    return 1


def _fold(current: int, code: int) -> int:
    """The status a battery reports once another lane ended with ``code``. The first abnormal status (neither 0 nor the
    exactly-1 of a normal test red) stands, and a normal red never hides a later abnormal one; ``--keep-going`` still
    never hides an earlier red. An empty pass's 5 is no error: the caller has turned it into 0 before."""
    return current if current not in (0, 1) else code or current


def point_at_durations() -> None:
    """Name the owner's durations table for this battery: beside the evidence parent (`.test-evidence/`), unless
    the caller named one. Every session of the battery reads it for its weights and folds its whole files' seconds
    into it at its end (tests/ci_evidence.py); without an evidence root nobody owns a table."""
    from ouroboros.test_evidence import DURATIONS_FILE, EVIDENCE_ENV, TEST_DURATIONS_ENV

    if (root := os.environ.get(EVIDENCE_ENV)) and not os.environ.get(TEST_DURATIONS_ENV):
        os.environ[TEST_DURATIONS_ENV] = str(pathlib.Path(root).parent / DURATIONS_FILE)


def recorded_durations() -> tuple[dict | None, str]:
    """The table the xdist groups are ordered by, and what it is: the run's ``OUROBOROS_CI_DURATIONS`` (the
    table tests/default_lane.py shards CI by), else the owner's persisted table (`point_at_durations`)."""
    from tests.ci_verdicts import recorded_durations_table

    table, why = recorded_durations_table()
    if table is None:
        return None, why or "no recorded durations"
    source = table["source"]["run_id"]
    return table, source if " " in source else f"run {source}"  # CI names a run id, a session names itself


def lane_pass_args(lane: str) -> list[str]:
    """One default pass's selection and execution flags, shared by CI and the battery."""
    from ouroboros.preflight_runner import EXCLUSIVE_MARKER, LANE_EXCLUSION_EXPR, PARALLEL_PASS_FLAGS, SERIAL_PASS_FLAGS

    if lane == "parallel":
        return ["-m", f"not {EXCLUSIVE_MARKER} and {LANE_EXCLUSION_EXPR}", *PARALLEL_PASS_FLAGS]
    return ["-m", f"{EXCLUSIVE_MARKER} and {LANE_EXCLUSION_EXPR}", *SERIAL_PASS_FLAGS]


def _lane_target_args(parser: argparse.ArgumentParser, args: list[str], caller_dir: pathlib.Path) -> list[str]:
    """Validate the lane inputs and give pytest the same retry file we read."""
    args = args.copy()
    targets = False
    for index, arg in enumerate(args):
        if arg in ("-q", "--tb=short"):
            continue
        name, equals, value = arg.partition("=")
        if equals and value and name in ("--ci-evidence-dir", "--default-suite-shard"):
            continue
        if not arg or arg.startswith("-"):
            parser.error("--lane-pass accepts test targets, -q, --tb=short, --ci-evidence-dir=DIR "
                         "and --default-suite-shard=K/N")
        if arg.startswith("@"):
            # Keep the file as one argv entry: Windows cannot carry a long retry
            # list inline. Rebase only the file path, not the tests listed in it.
            path = pathlib.Path(arg[1:])
            if not path.is_absolute():
                path = caller_dir / path
                args[index] = f"@{path}"
            try:
                lines = path.read_text(encoding="ascii").splitlines()
            except (OSError, UnicodeError):
                parser.error("--lane-pass could not read the retry target file")
            if any(not line or line.lstrip().startswith(("-", "@")) for line in lines):
                parser.error("--lane-pass requires test targets only in the retry file")
            targets = targets or bool(lines)
        else:
            targets = True
    if not targets:
        parser.error("--lane-pass requires at least one test target")
    return args


def battery_commands() -> list[tuple[str, list[str]]]:
    """The gate's two passes; the xdist pass's groups go longest-first by the table named out loud."""
    base = [sys.executable, "-m", "pytest", "tests/"]
    print(f"=== xdist groups ordered by {recorded_durations()[1]}", flush=True)
    return [("parallel", [*base, *lane_pass_args("parallel")]), ("serial", [*base, *lane_pass_args("exclusive")])]


def _run(label: str, argv, cwd: pathlib.Path, node: str = "", memory_stop: dict | None = None) -> int:
    """``argv``: the pass's command, or a function of the ``Admission`` its one reservation took (after any wait for
    memory) that returns it: a pass sized by its workers or recording its admission reads nothing earlier.
    ``--whose`` takes the two facts of a memory stop for its CapturedPass, apart from the exit code."""
    from ouroboros.preflight_node import node_environment
    from ouroboros.process_containment import ProcessContainer
    from ouroboros.test_parallelism import NESTED_WORKERS_ENV, bounded_test_command, reserve

    started = time.monotonic()
    env = node_environment(os.environ, node)  # the Node this battery's lane ran; none: one named without running it
    for key in _OUTER_WORKER_KEYS:  # a battery is a run of its own, never a worker of the session that started it
        env.pop(key, None)
    # One reservation under the ledger's lock: the admission, and this pass's row holding what the pass uses.
    # Under critical memory pressure it waits first, saying so here. An interrupt then cancels the whole run, not
    # this pass: no caller's continuation (a warm decides nothing, --keep-going) may start the next pass's wait.
    built = []

    def slots(admitted) -> int:  # called once, under the ledger lock, with the admission reserve returns
        built.append(argv(admitted) if callable(argv) else argv)
        return _pass_slots(built[-1], admitted.workers)

    try:
        admitted, lease = reserve(f"run_tests.py {label}", _cpu_default(), slots=slots,
                                  say=lambda text: print(f"=== {label}: {text}", flush=True))
    except KeyboardInterrupt:
        print(f"=== {label}: interrupted before it started; the run ends with exit 130", flush=True)
        raise SystemExit(130) from None
    env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = str(admitted.workers)
    env[NESTED_WORKERS_ENV] = env["PYTEST_XDIST_AUTO_NUM_WORKERS"]
    argv = bounded_test_command(built[-1], env)
    print(f"\n=== {label}: {shlex.join(argv[2:] if argv[0] == sys.executable else argv)}", flush=True)
    if disclosure := admitted.host.disclosure():
        print(f"=== {label}: {admitted.workers} worker(s); {disclosure}", flush=True)
    container = ProcessContainer(lifeline=True, overload=True)
    proc = None
    try:
        proc = container.spawn(argv, cwd=str(cwd), env=env)
        code = proc.wait()
    except KeyboardInterrupt:
        code = 130
        if proc is not None:
            _stop_interrupted(container, proc)
    finally:
        try:
            diagnostic = container.reap()
            stop = getattr(container, "overload_stop", None) if memory_stop is not None else None
            if stop:
                diagnostic = container.unproven  # the combined answer includes a private process sample
            if proc is not None:
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    diagnostic = "; ".join(filter(None, [diagnostic, "test root did not exit after reap"]))
            if stop:
                memory_stop.update(overload_stop=stop, containment_error=diagnostic)
            elif diagnostic:
                print(f"=== {label}: {diagnostic}", file=sys.stderr, flush=True)
        finally:
            container.close()
            lease.close()
    if (diagnostic or stop) and code in (0, 1, _PYTEST_EXIT_NO_TESTS):
        # Exit 1 alone means a test failed. Pytest also records its own exit; Node does not.
        code = 2 if code == 1 or label == "node" else 1
    print(f"=== {label}: exit {code} in {time.monotonic() - started:.0f}s", flush=True)
    return code


def _stop_interrupted(container, proc) -> None:
    """Pass the INT safe_test forwarded here on to the runner, whose own session hides it.

    The export wait and the TERM grace are allotted inside safe_test's INT window for
    this process (its `_GRACE_SEC`); the following reap has its own deadline, so that
    window, not this allotment, bounds the whole. On overrun safe_test stops and reaps
    the tree itself: still 130, but this runner's own report may be incomplete.
    """
    if container.interrupt_root():
        try:
            proc.wait(timeout=_INTERRUPT_EXPORT_SEC)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            pass  # A slow export or a repeated INT only ends this wait; the tree is still stopped.
    container.terminate_tree(_INTERRUPT_TERM_SEC)


def _warm_bytecode(files=(), evidence=None) -> None:
    """Warm the run's bytecode prefix once before a battery (ouroboros/test_bytecode.py): compile the checkout into
    it and collect the tree, or a selection's modules (listed beside the selection's evidence), with as many walkers
    as the run has workers. It decides nothing: a warm that fails or is stopped leaves the passes cold and says so."""
    from ouroboros.test_bytecode import command

    files_from = None
    if files:
        files_from = pathlib.Path(evidence) / "warm-files.txt"
        files_from.write_text("\n".join(files) + "\n", encoding="utf-8")
    if code := _run("warm", lambda admitted: command(sys.executable, REPO, workers=admitted.workers,
                                                     files_from=files_from), REPO):
        print(f"=== warm: exit {code} decides nothing; the passes run cold", flush=True)


def _node_lane(files=None) -> tuple[int, str]:
    """The Node lane, complete unless ``files`` names a selected run's floor (``test_selection.node_scope``): its exit
    status and the Node it ran (``""``: none), for the passes after it."""
    from ouroboros.preflight_node import (
        NODE_MIN_VERSION, WEB_DIR, _version_tuple, candidate_node_tests, probe_node_version, resolve_node,
    )

    files = candidate_node_tests(REPO) if files is None else list(files)
    if not files:
        return 0, ""
    node = resolve_node()
    version = probe_node_version(node) if node else ""
    floor = ".".join(str(part) for part in NODE_MIN_VERSION)
    if not version or _version_tuple(version) < NODE_MIN_VERSION:
        found = f"{node} is v{version}" if version else (f"{node} did not answer --version" if node else "no node found")
        print(f"\n=== node: NOT_RUN — {found}; the web lane needs node >= {floor}, so this is not the full "
              "battery: install node or pass focused targets", flush=True)
        return 1, ""
    from ouroboros.claudexor_runtime import get_runtime_manager
    from ouroboros.preflight_node import NODE_TEST_TIMEOUT_FLAG

    pinned = getattr(get_runtime_manager().pin, "node_version", "")
    # Named, never silent; another version means no copy of the pin was found (bundled, prepared or carried).
    print(f"=== node: {node} v{version}" + (f", not the reviewed Node {pinned}" if pinned and version != pinned
                                            else ""), flush=True)
    return _run("node", lambda admitted: [node, "--test", NODE_TEST_TIMEOUT_FLAG,
                                          f"--test-concurrency={admitted.workers}", *files], REPO / WEB_DIR, node), node


def _node_only(evidence: pathlib.Path | None) -> int:
    """`--node`: the Node lane's exit status and, with `--evidence-dir`, its terminal result as `node.json`.

    An exit 1 alone does not say whose it is: a runner that predates the receipt returns it for a lane that never ran, and
    any launcher that crashes does too. scripts/post_merge_check.py therefore trusts a 0 or 1 only beside this receipt. It is
    written after the lane and its cleanup ended, only for a Node that exited 0 or 1; one an earlier run left is removed
    before the lane starts, and a record that cannot be kept ends the run as the launcher's failure: exit 2.
    """
    receipt = None if evidence is None else evidence / "node.json"
    try:
        if receipt is not None:
            receipt.parent.mkdir(parents=True, exist_ok=True)
            receipt.unlink(missing_ok=True)  # only a result written after this lane ends may stand
    except OSError as exc:
        print(f"=== node: {receipt.parent} cannot hold its result: {exc}", file=sys.stderr, flush=True)
        return 2
    code, node = _node_lane()
    code = 2 if code == 1 and not node else code
    if receipt is not None and node and code in (0, 1):
        from tests.ci_verdicts import write_json

        try:
            write_json(receipt, {"exit": code})
        except OSError as exc:
            print(f"=== node: its result could not be recorded: {exc}", file=sys.stderr, flush=True)
            return 2
    return code


def _retain_selected_evidence(root: pathlib.Path) -> None:
    """Park the files an earlier run left here (``--selected``, ``--whose``) together before any lane can replace them.

    The shared suffix pairs private inventory and selection with each pass's public export and
    journal. No archived file takes a current filename, even when the new run skips a pass.
    """
    from uuid import uuid4

    labels = sorted({"parallel", "serial", *(path.stem.removeprefix("inventory-") for path in root.glob("inventory-*.jsonl")
                                             if ".previous-" not in path.name)})
    paths = [root / "selection.json", root / "whose.json", *(root / f"inventory-{label}.jsonl" for label in labels),
             *(root / label / name for label in labels for name in ("results.json", "events.jsonl", SESSION_UNAVAILABLE, "ui"))]
    previous = [path for path in paths if path.is_symlink() or path.is_file() or (path.name == "ui" and path.is_dir())]
    if not previous:
        return
    while True:
        suffix = ".previous-" + uuid4().hex
        destinations = [path.with_stem(path.stem + suffix) for path in previous]
        if not any(map(os.path.lexists, destinations)):
            break
    moved = []
    try:
        for path, destination in zip(previous, destinations):
            path.rename(destination)
            moved.append((path, destination))
    except OSError:
        for path, destination in reversed(moved):
            destination.rename(path)
        raise
    print(f"=== selected: earlier evidence kept with suffix {suffix}", flush=True)


def _keep(path: pathlib.Path, record: dict) -> None:
    """Put ``record`` in the place of the one at ``path``: a run cut here leaves the last whole one. Its draft holds raw test
    ids too, and the dot of its name keeps it out of every artifact."""
    draft = path.with_name("." + path.name)
    draft.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def _select(args):
    """The selection the options ask for. A --defer-full leg, escalated or not, runs every web test; its Python scope is this."""
    from ouroboros.test_selection import select_tests

    return select_tests(REPO, base=args.base or "HEAD", extra_tests=args.extra_test, full_tests=args.full_tests,
                        test_reason=args.test_reason, each_commit=args.each_commit, whole_node=args.defer_full)


def _plan(args) -> int:
    """``--plan``: the machines that share this selection's xdist pass beside the one that answers for it, as the numbers of
    a workflow's matrix: one for each ``MACHINE_BYTES`` of its modules begun, none where one machine is enough."""
    summary = os.environ.pop("GITHUB_STEP_SUMMARY", "")  # what is deferred, the run that answers for the selection says once
    selection = _select(args)
    if args.defer_full and selection.tier == "full":
        selection = _defer_full(selection)
    size = sum((REPO / path).stat().st_size for path in selection.files)
    count = -(-size // MACHINE_BYTES)
    numbers = list(range(1, count + 1)) if count > 1 else []
    said = (f"{len(selection.files)} modules, {size / 1e6:.1f} MB of tests: "
            + (f"{count} machines share the parallel pass" if numbers else "one machine is enough"))
    print(f"=== {said}", flush=True)
    for destination, text in ((os.environ.get("GITHUB_OUTPUT"), f"parts={json.dumps(numbers)}\nmachines={len(numbers)}\n"),
                              (summary, said + "\n")):
        if destination:
            with open(destination, "a", encoding="utf-8") as stream:
                stream.write(text)
    return 0


def _sealed(inventory: dict) -> dict:
    """``inventory`` as a machine hands it on: each test by its module and a digest of its raw id. The id may hold a value
    made at collection, which the public evidence leaves out (tests/ci_evidence.py), and its reader only compares them."""
    seal = lambda node: f"{node.split('::', 1)[0]}::{hashlib.sha256(node.encode('utf-8', 'replace')).hexdigest()}"  # noqa: E731
    return {key: [seal(node) for node in value] if key in ("expected", "executed", "skipped", "failed", "in_flight") else value
            for key, value in inventory.items()}


def _goes_on(spec, code, inventory, root):
    """The pass over the tests ``spec`` still owed when one took its worker with it, which ends the session there; nothing after
    any other end, whose tests stay unmeasured. ``inventory`` then names that pass in the place of its problem (``went_on``,
    empty where no test was left), and the post-merge check adds the two up."""
    from ouroboros.preflight_inventory import IDS_DIFFER, failed_reports, repeat_pass

    killers = failed_reports({"": inventory})["worker_lost"]
    if not (spec.parallel and killers and code == inventory["exitcode"] == 1 and inventory.get("problem") == IDS_DIFFER):
        return None
    label, _, turn = spec.label.partition("-round-")
    left, turn = set(inventory["expected"]) - set(inventory["executed"]) - set(killers), int(turn or 1)
    if left and turn > FURTHER_ROUNDS:
        return None
    del inventory["problem"]
    inventory["went_on"] = f"{label}-round-{turn + 1}" if left else ""
    if not left:
        return None
    print(f"=== {spec.label}: a test took its worker with it; the {len(left)} test(s) it left run in {inventory['went_on']}, "
          "after the other passes", flush=True)
    return repeat_pass(spec, left, inventory["went_on"], alone=False, temp_root=root, inventory_dir=root)


def _taken_over(source, machines, root, held, record) -> set:
    """Put the passes that the machines sharing this run finished (``--part``) beside its own: their labels.

    A pass counts when the post-merge check would count it had it run here, with each round it went on in. What one that broke
    off saw stays under ``cut/`` for that check (no second run excuses a crash), and its modules run here. ``record["shared"]``
    says of each pass why it runs here, or nothing."""
    from scripts.post_merge_check import rounds, unfinished

    shared, record["cut"] = dict.fromkeys(held, "no record of it came from another machine"), {}
    numbers = lambda path: [int(part) for part in path.parent.name.split("-") if part.isdecimal()]  # noqa: E731
    for path in sorted(source.glob("*/selection.json"), key=numbers, reverse=True):  # a later attempt of a machine comes first
        try:
            theirs = json.loads(path.read_text(encoding="utf-8"))
            if (theirs["part"][1], theirs["files"]) != (machines, record["files"]):
                continue  # an earlier attempt over another range
            passes = theirs["outcomes"]
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            continue
        for label in [label for label in passes if shared.get(label)]:
            why = unfinished(path.parent, label) or ("" if (path.parent / label).is_dir() else "left no files")
            shared[label] = why and f"on its machine: {why}"
            for name in rounds(theirs["inventory"], label):
                folder = f"cut/{path.parent.name}/{name}" if why else name
                if (left := path.parent / name).is_dir():
                    shutil.copytree(left, root / folder, dirs_exist_ok=True)
                    if why:
                        record["cut"][folder] = label
                if not why:
                    record["outcomes"][name], record["inventory"][name] = passes[name], theirs["inventory"][name]
    record["shared"], record["machines"] = shared, machines
    for label, why in shared.items():
        print(f"=== {label}: " + (f"left to this machine ({why})" if why else "done on another machine"), flush=True)
    return {label for label, why in shared.items() if not why}


def _selected(args, evidence) -> int:
    from ouroboros.preflight_inventory import in_parts, inventory_problem, launch_args, parts, read_inventory, selection_passes
    from ouroboros.preflight_probe import probe_dir, record_admission, write_worker_probe
    from ouroboros.test_parallelism import admission

    if evidence is not None:
        try:
            _retain_selected_evidence(evidence)
        except OSError as exc:
            print(f"could not retain previous selected evidence: {exc}", file=sys.stderr)
            return 2
    try:
        selection = _select(args)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"selection failed: {exc}", file=sys.stderr)
        return 2
    # The Node lane `test_selection.node_scope` chose: its floor, every web test (None) or, without any, none (()).
    lane = ("complete Node lane" if selection.node_tests is None else f"Node floor of {len(selection.node_tests)}"
            if selection.node_tests else "no Node lane (no web tests)")
    print(f"=== {selection.tier}: {len(selection.files)}/{selection.available} Python modules; "
          f"{selection.record()['rule']}; base {selection.base}; {lane}", flush=True)
    # Retained diagnostics; process ownership belongs to _run, as in the full CLI.
    root = evidence or pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-selected-"))
    root.mkdir(parents=True, exist_ok=True)
    record = selection.record()
    record["inventory"] = {}
    # One reading divides the xdist pass; each part then reserves for itself, and a run that holds slots now may have ended.
    admitted = admission(_cpu_default(), alone=True)
    number, machines = args.part or (0, args.parts)  # a machine that shares the run does its passes of the xdist pass and no more

    def held() -> dict:  # the modules of each part of the xdist pass this run answers for
        divided = parts(selection.files, admitted, machines * MACHINE_PASSES)
        return {label: files for place, (label, files) in enumerate(divided.items(), 1) if not number or place % machines == number % machines}

    record["outcomes"] = dict.fromkeys((*held(), *(() if number else ("serial",))), "skipped")
    output = root / "selection.json"
    _keep(output, record)
    print(f"=== selection evidence: {output}", flush=True)
    if args.defer_full and selection.tier == "full":
        fell_back = []
        selection = _defer_full(selection, fell_back)
        outcomes = dict.fromkeys((*held(), *(() if number else ("serial",))), "skipped")
        record = {**selection.record(), "inventory": {}, "outcomes": outcomes, "deferred_full": True,
                  **({"selection_problem": fell_back[0]} if fell_back else {})}
        _keep(output, record)
    taken, warmed, code, node = set(), selection.files, 0, ""
    if number:
        record["part"], warmed = [number, machines], [path for files in held().values() for path in files]
    else:
        if machines and args.parts_from:
            taken = _taken_over(args.parts_from, machines, root, held(), record)
            _keep(output, record)  # whatever cuts this run, their reds stand
        code, node = _node_lane(selection.node_tests) if selection.node_tests else _node_lane()  # (): its glob finds none
        record["node"] = "success" if code == 0 else "failure"
    carried = [node] if node else []  # the passes run the Node the lane ran
    if code and (not node or code != 1):
        record["node_problem"] = f"the {lane} did not run to completion (runner exit {code})"
    # The typed Node outcome is written before the warm: a warm interrupted or stopped on its way (its memory
    # wait, its walk) exits the run before the passes write the record again, and the observed Node result
    # must not die with it.
    _keep(output, record)
    if code == 0 or args.keep_going:
        _warm_bytecode(warmed, root)
    # With --keep-going a later lane runs on, but never hides an earlier red, one another machine saw included.
    red = code or int("failure" in (record["outcomes"][label] for label in taken))
    previous = os.environ.get("PYTHONPATH")
    completed = False
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(probe_dir(root)), previous)))
    try:
        probe = write_worker_probe(root)  # its admission is the one its pass reserves
        passes = in_parts(selection_passes(selection, probe_module=probe, temp_root=root), selection.files, admitted,
                          temp_root=root, count=machines * MACHINE_PASSES) if code == 0 or args.keep_going else []
        for spec in passes:
            if spec.label in taken or number and spec.label not in record["outcomes"]:
                continue  # another machine's
            if red and not args.keep_going and not spec.parallel:
                break  # a red ends the run before its next pass
            command = [sys.executable, "-m", "pytest", *launch_args(spec.args),
                       "--ci-evidence-dir", str(root / spec.label)]
            if args.test_seconds:
                command.append(f"--timeout={args.test_seconds}")  # the last one given is pytest-timeout's
            if probe in command:
                command = lambda admitted, command=command: record_admission(root, admitted) or command  # noqa: E731
            code = _run(spec.label, command, REPO, *carried)
            inventory, problem = read_inventory(root, spec.label)
            if inventory.get("exitcode") is not None and inventory["exitcode"] != code and not inventory.get("problem"):
                problem = inventory["problem"] = f"runner exit {code} disagrees with pytest exit {inventory['exitcode']}"
            if args.keep_going and (further := _goes_on(spec, code, inventory, root)):
                passes.append(further)  # this loop reaches it after the passes that are still to come
                record["outcomes"][further.label] = "skipped"
            record["inventory"][spec.label] = _sealed(inventory) if number else inventory
            record["outcomes"][spec.label] = "success" if code in (0, _PYTEST_EXIT_NO_TESTS) and not problem else "failure"
            _keep(output, record)
            if problem and (inventory.get("problem") or code in (0, _PYTEST_EXIT_NO_TESTS)):
                print(f"{spec.label} inventory failed: {problem}", file=sys.stderr)
            tests_failed = code == inventory.get("exitcode") == 1 and not inventory.get("problem")
            if code in (0, _PYTEST_EXIT_NO_TESTS):
                code = int(bool(problem))
            if code:
                red = _fold(red, code)  # a later abnormal status is never hidden by an earlier normal red
                if not (args.keep_going or tests_failed):
                    break  # only failed tests let the other parts of their pass run, as one pass would
        code = red or code
        # A test failure and a missing floor can coexist. Check the floor only against readable collections, and those of
        # every lane: a machine that shares the run holds a part of one.
        if not number and (code == 0 or args.keep_going and all(
                row.get("collection_reports") for row in record["inventory"].values())):
            if problem := inventory_problem(selection, record["inventory"]):
                record["floor_problem"] = problem
                print(problem, file=sys.stderr)
                code = code or 1
        completed = True
    finally:
        if previous is None:
            os.environ.pop("PYTHONPATH", None)
        else:
            os.environ["PYTHONPATH"] = previous
        record["outcome"] = "success" if completed and code == 0 else "failure"
        _keep(output, record)
        if destination := os.environ.get("GITHUB_OUTPUT"):
            with open(destination, "a", encoding="utf-8") as stream:
                for label, outcome in record["outcomes"].items():
                    stream.write(f"{label}_outcome={outcome}\n")
    print(f"=== {selection.tier} battery: {'GREEN' if code == 0 else 'RED'}", flush=True)
    return code


def _change_passes(args, named, root) -> tuple:
    """``(selection, passes, web test files, notes)`` of a ``--whose`` run: the test modules or tests its caller named,
    else those the change affects; with ``--screens`` the browser tests of either (``scripts/browser_select.py``), in one
    session. ``notes``: what the change also reaches and this run leaves out."""
    from ouroboros import preflight_runner as gate
    from ouroboros.preflight_inventory import repeat_pass, selection_passes
    from ouroboros.preflight_node import candidate_node_tests
    from ouroboros.preflight_probe import write_worker_probe
    from ouroboros.test_selection import TestSelection, _git, policy_digest, select_from_paths, select_tests
    from scripts import browser_select

    probe, notes = write_worker_probe(root), []
    base = _git(REPO, "merge-base", args.base or "HEAD", "HEAD").decode().strip()  # a branch means where this one left it
    if not named and not args.screens:
        selection = select_tests(REPO, base=base, extra_tests=args.extra_test, full_tests=args.full_tests,
                                 test_reason=args.test_reason, whole_node=args.defer_full)
        if args.defer_full and selection.tier == "full":
            notes.append("the whole suite, which the check after the merge runs ("
                         + "; ".join(f"{path}: {reason}" for path, reason in selection.reasons if _escalates(reason)) + ")")
            selection = select_from_paths(REPO, selection.changed, base=base, extra_tests=selection.extra_tests,
                                          test_reason=selection.test_reason, whole_node=True, escalate=False)
        return (selection, selection_passes(selection, probe_module=probe, temp_root=root),
                candidate_node_tests(REPO) if selection.node_tests is None else list(selection.node_tests), notes)
    own = [path for path, jobs in named.items() if ("screens" if args.screens else "systems") in jobs]
    tests = [path for path in own if not path.startswith("web/")]
    web = sorted({path.split("::", 1)[0].removeprefix("web/") for path in own if path.startswith("web/")})
    if args.screens and not named:
        tests, notes = browser_select.plan(base)
    modules = tuple(sorted({path.split("::", 1)[0] for path in tests}))
    selection = TestSelection("selected", base, modules, (), (), policy_digest(), len(modules))
    screens = ["tests/", "-m", browser_select.SCREEN_EXPR, "--continue-on-collection-errors",
               "-p", "timeout", "--timeout=900", "-vv", "--tb=short", "-p", ""]
    specs = [gate._make_pass("screens", screens)] if args.screens else selection_passes(selection, probe_module=probe)
    return selection, [repeat_pass(spec, tests, spec.label, alone=False, temp_root=root, inventory_dir=root)
                       for spec in specs if tests], web, notes


def _whose(args, evidence, names) -> int:
    """Use preflight_whose to retry failures alone, then on --base in a separate tree. Only new or unexplained
    failures and unfinished runs fail the check. The job summary and whose.json keep the verdict."""
    from ouroboros import preflight_whose as whose
    from ouroboros.preflight_diagnosis import lane_block
    from ouroboros.preflight_inventory import inventory_problem, launch_args, read_inventory
    from ouroboros.preflight_lanes import Lanes, Stopped
    from ouroboros.preflight_node import run_node_tests
    from ouroboros.preflight_probe import probe_dir, record_admission
    from ouroboros.test_environment import DIAGNOSTIC_OUTPUT_KEYS
    from ouroboros.test_evidence import CapturedPass, EVIDENCE_ENV, EVIDENCE_POINTER, TEST_DURATIONS_ENV
    from ouroboros.test_parallelism import reserve
    from ouroboros.test_selection import NOT_CHOSEN, _release_versions, _version_only_change
    from scripts import browser_select
    from tests.ci_verdicts import expected_failures, final

    for stream in (sys.stdout, sys.stderr):  # a Windows console's encoding lacks what a test may say
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")
    root = evidence or pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-whose-"))
    root.mkdir(parents=True, exist_ok=True)
    try:
        _retain_selected_evidence(root)
        named = browser_select.named_jobs(names)
        selection, passes, web, notes = _change_passes(args, named, root)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"nothing ran: {exc}", file=sys.stderr)
        return 2
    print(f"=== whose: {len(selection.files)} Python modules, {len(web)} web test files; base {selection.base}", flush=True)
    scratch, unfinished = pathlib.Path(tempfile.mkdtemp(prefix="whose-")), []
    (scratch / EVIDENCE_POINTER).write_text(str(root), encoding="utf-8")
    # Anchor explicit folders here even on the base. Four producers read unprefixed overrides. Container output is a file.
    keys = (*DIAGNOSTIC_OUTPUT_KEYS, "CHAT_SEARCH_EVIDENCE_DIR", "DIRECT_ADMISSION_UI_EVIDENCE_DIR", "OURO_QUOTE_FRAME_DIR", "QA_OUT")
    explicit = {key: REPO / path for key in keys if key != "OUROBOROS_CONTAINER_EVIDENCE" and (path := os.getenv(key, "").strip())}
    ui = "OUROBOROS_UI_EVIDENCE_DIR"  # safe_test defaults only this one. Unset outputs keep per-producer publication.
    if (owner := os.environ.get(EVIDENCE_ENV)) and explicit.get(ui) == pathlib.Path(owner) / "ui":
        del explicit[ui]
    python_stop = {}  # A stop ends the run. Only Node prints its own diagnosis.

    def run_pytest(spec, _left, node=""):
        if args.screens:
            for key, path in explicit.items():
                os.environ[key] = str(path if spec.label == "screens" else path / spec.label)
            if ui not in explicit:
                os.environ[ui] = str(root / spec.label / "ui")
            pathlib.Path(os.environ[ui]).mkdir(parents=True, exist_ok=True)
        command = [sys.executable, "-m", "pytest", *launch_args(spec.args), "--ci-evidence-dir", str(root / spec.label)]
        code = _run(spec.label, lambda admitted: record_admission(root, admitted) or command, lanes.worktree, node, python_stop)
        if python_stop:
            return CapturedPass(code, "", **python_stop)  # Lanes._again also checks this before reading the journal
        if code not in (0, 1, _PYTEST_EXIT_NO_TESTS):  # a repeat too: it was cut, or left a process behind
            unfinished.append(f"{spec.label} ended with {code}")
        return code, "", ""

    def run_web(_left, files, alone=False):
        admitted, lease = reserve("run_tests.py node", _cpu_default(), slots=lambda found: 1 if alone else found.workers,
                                  say=lambda text: print(f"=== node: {text}", flush=True))
        try:
            record_admission(scratch, admitted)
            result = run_node_tests(lanes.worktree, scratch, None, 20_000, files, alone=alone) or {}
        finally:
            lease.close()
        print(f"\n=== node: {len(files)} file(s), exit {result.get('returncode')}\n{result.get('error') or ''}", flush=True)
        return result

    class Beside(Lanes):
        def _set_to(self, commit):  # the base stands beside the author's checkout, which stays as it is
            if subprocess.run(["git", "diff", "--quiet", commit, "--", "uv.lock"], cwd=str(REPO)).returncode and (
                    not _version_only_change(REPO, commit, "uv.lock", _release_versions(REPO, commit))):
                return "the change moves the packages of uv.lock, and only one set of them is installed here"
            if problem := self._forget_built():
                return problem
            self.worktree = scratch / "base"
            os.environ["OUROBOROS_REPO_DIR"] = str(self.worktree)  # safe_test named the author's to every test
            added = subprocess.run(["git", "worktree", "add", "--detach", "--quiet", str(self.worktree), commit], cwd=str(REPO),
                                   capture_output=True, text=True, encoding="utf-8", errors="replace")
            return "" if added.returncode == 0 else added.stderr.strip() or f"git exited {added.returncode}"

    lanes = Beside({"path": root}, REPO, root, None, 20_000, run_pytest=run_pytest, run_web=run_web, run_git=None)
    lanes.shared = pathlib.Path(os.environ.get("OUROBOROS_TEST_TEMP_ROOT") or root)
    outer = {key: os.environ.get(key) for key in ("PYTHONPATH", "OUROBOROS_REPO_DIR", TEST_DURATIONS_ENV, ui, *explicit)}
    red, inventory, record, node, web_ran = [], {}, None, {}, False
    ran, skipped, xfailed, met = 0, 0, 0, set()
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(probe_dir(root)), outer["PYTHONPATH"])))
    try:
        os.environ.pop(TEST_DURATIONS_ENV, None)  # a file asked only for its red tests is no weight
        if web:
            node = lanes.web(web)
            lanes.node = [node["node"]] if node.get("node") else []  # the passes run the Node the lane ran
            if node.get("overload_stop") or node.get("reap_error"):
                # Only the diagnosis header belongs in whose.json and the job summary. The body names processes.
                diagnosis = node.get("error") or f"the Node lane ended with {node.get('returncode')}"
                raise Stopped(diagnosis, "memory_stop" if node.get("overload_stop") else "containment")
            code = node.get("returncode")
            found = (whose.read_session(node["journal"], code) if named and code == 0 and node.get("journal")
                     else whose.red_session(code, node.get("journal")))
            web_ran = bool(found.finished - found.skipped) if found and found.whole else bool(node.get("ran"))
            if named:
                met.update("web/" + path for path in node.get("ran", ()))
                if found and found.whole:
                    met.update(found.expected, found.failures)  # a collector can report a module without titles
                    notes.extend(f"{name}: skipped by Node" for name in named if "::" in name and name in found.skipped)
            if code != 0:
                if found:
                    red.append((None, found))
                else:
                    unfinished.append(f"the Node lane ended with {node.get('returncode')} and its record does not say why")
        for spec in passes:
            result = lanes.pytest(spec)
            code = result[0]
            journal = root / f"inventory-{spec.label}.jsonl"
            session, (inventory[spec.label], problem) = whose.read_session(journal, code), read_inventory(root, spec.label)
            skips = session.skipped
            if skips:
                data, _ = final(root / spec.label, session=inventory[spec.label].get("session"))
                xfails = skips & expected_failures(data.get("reports", ())).keys()
                xfailed += len(xfails)
                skips -= xfails
            ran += len(session.finished - skips)
            skipped += len(skips)
            met |= session.expected | session.skipped | session.failures.keys()
            if stop := getattr(result, "overload_stop", None):
                if session.failures:
                    red.append((spec, session))
                cause, refusal = lane_block(f"the {spec.label} pass", result[2], stop, lanes.max_output)
                raise Stopped(refusal, cause)
            if code == 1 and session.whole:
                red.append((spec, session))
            elif (problem or not session.whole) and code in (0, 1, _PYTEST_EXIT_NO_TESTS):
                unfinished.append(f"{spec.label} ended with {code}: {problem or 'its record says otherwise'}")
        absent, missing = browser_select.reconcile(named, met, args.screens)
        notes.extend(absent)
        unfinished.extend(missing)
        if red:
            record = lanes.without_change(lanes.with_change(red), [selection.base])
        if not named and not args.screens and (problem := inventory_problem(selection, inventory, record)):
            unfinished.append(problem)
    except Stopped as stopped:
        message = str(stopped)
        header, _, detail = message.partition("\n")
        if python_stop:
            print(detail, file=sys.stderr, flush=True)
        unfinished.append(header if stopped.cause in ("memory_stop", "containment") else message)
        if red:  # A stopped comparison answers for none of the first failures, even in an earlier lane.
            record = whose.together([
                whose.judge({node: [("red", failures)] for node, failures in session.failures.items()},
                            session.unrun() if session.whole else (), [])
                for _, session in red])
            for row in record["unsettled"]:
                row["why"] = "the comparison did not finish"
    finally:
        for key, value in outer.items():
            os.environ.pop(key, None) if value is None else os.environ.update({key: value})
        subprocess.run(["git", "worktree", "remove", "--force", str(scratch / "base")], cwd=str(REPO), capture_output=True)
        shutil.rmtree(scratch, ignore_errors=True)  # else the run's own root is kept for what this left in it
    if not (ran or web_ran or record or unfinished):
        unfinished.append("no test ran")
    notes += [f"{name} by itself: a web test runs with its whole file" for name in named if web and name.startswith("web/") and "::" in name]
    count = {key: len((record or {}).get(key, ())) for key in ("broken", "before", "flaky", "unsettled")}
    among = ("only the named ones" if named else "only the screens that name a changed file and the sentinels" if args.screens else
             f"from {len(selection.files):,} of {selection.available:,} test modules"
             + ("" if selection.tier == "full" else f"; {NOT_CHOSEN}"))
    text = "\n".join([*(f"DID NOT FINISH: {why}" for why in unfinished), *([whose.render(record, 200_000)] if record else []),
                      *(f"NOT RUN HERE: {note}" for note in notes),
                      f"Against {selection.base[:12]}: {count['broken']} broken by this change, {count['before']} red before it, "
                      f"{count['flaky']} red once, {count['unsettled']} not established; {ran:,} Python tests ran"
                      + (f" (including {xfailed:,} XFAIL)" if xfailed else "")
                      + (f", {skipped:,} skipped (they check nothing here)" if skipped else "") + f", {among}."])
    (root / "whose.json").write_text(json.dumps({"base": selection.base, "ran": ran, "skipped": skipped, "xfailed": xfailed,
                                                 "unfinished": unfinished,
                                                 "not_run": notes, "reds": record}, indent=1) + "\n", encoding="utf-8")
    print("\n=== whose")
    if node.get("reap_error") and not node.get("error"):  # no diagnosis printed the raw detail above
        print(node["reap_error"])
    print(text, flush=True)
    if destination := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(destination, "a", encoding="utf-8") as stream:
            stream.write(f"```text\n{text[:60_000]}\n```\n")
    return int(bool(unfinished or record and whose.stops(record)))


def _share(value: str) -> tuple[int, int]:
    number, slash, count = value.partition("/")
    if not (slash and number.isdecimal() and count.isdecimal() and 1 <= int(number) <= int(count)):
        raise argparse.ArgumentTypeError(f"{value!r} is not K/N with 1 <= K <= N")
    return int(number), int(count)


def _escalates(reason: str) -> bool:
    return reason in ("verification apparatus changed", "body cutover/recovery changed") or reason.startswith("author requested full")


def _defer_full(selection, fell_back=None):
    """A full escalation this leg leaves to the landed matrix, which runs full on Windows in eight shards.

    The leg still runs the contract floor, the Node lane, the author's extra tests and what the changes that did
    not escalate select by themselves (changed test modules, direct importers, widening), and says what it left
    to the landed matrix. The selector names a changed helper (one that pytest configuration loads, or that
    nothing imports) only while nothing else already forces full, so an answer that is still full is read for
    the causes it names, those changes are set aside and the selector is asked again; an answer that names none
    leaves only the floor and the extra tests. That fallback is no selection: with a list as ``fell_back`` it gets
    ``_DEFER_FALLBACK``, which the caller records in selection.json as ``selection_problem``.
    """
    import dataclasses

    from ouroboros.test_selection import FLOOR_TESTS, select_from_paths

    def forcing(reasons):  # the (changed path, reason) pairs the selector recorded as forcing full
        return [(path, reason) for path, reason in reasons if _escalates(reason)]

    named, problems, files = forcing(selection.reasons), [], ()
    aside = {path for path, _reason in named}
    rest = [path for path in selection.changed if path not in aside]
    try:
        while rest:  # a pass that goes on sets at least one more path aside, so this ends
            chosen = select_from_paths(REPO, rest, base=selection.base, extra_tests=selection.extra_tests,
                                       test_reason=selection.test_reason)
            if chosen.tier != "full":
                files = chosen.files
                break
            more = [(path, reason) for path, reason in forcing(chosen.reasons) if path in rest]
            if not more:  # an escalation this leg cannot name: the floor and the extra tests only
                problems.append(f"the other changes escalate too ({'; '.join(r for _p, r in chosen.reasons)})")
                break
            named += more
            aside.update(path for path, _reason in more)
            rest = [path for path in rest if path not in aside]
    except (ValueError, OSError, subprocess.SubprocessError) as exc:  # the floor and the extra tests still run
        problems.append(f"the other changes could not be selected: {exc}")
    why = "; ".join([*(f"{path}: {reason}" for path, reason in named), *problems])
    extra = set(selection.extra_tests) - set(FLOOR_TESTS)  # the author's widening is kept whatever else was chosen
    widened = f", plus {len(extra)} extra test module(s) named by the author" if extra else ""
    note = (f"full scope deferred to the landed matrix; this leg runs the contract floor, the Node lane and "
            f"{len(set(files) - set(FLOOR_TESTS) - extra)} module(s) the other changes select{widened} ({why})")
    print(f"=== {note}", flush=True)
    if destination := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(destination, "a", encoding="utf-8") as stream:
            stream.write(f"**{note}**\n")
    if fell_back is not None and problems:  # the scan failed or the escalation went unnamed: only the floor and the extras run
        fell_back.append(_DEFER_FALLBACK)
    return dataclasses.replace(selection, tier="selected", files=tuple(sorted(set(FLOOR_TESTS) | set(files) | extra)))


def main(argv: list[str] | None = None, *, caller_dir: pathlib.Path | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--selected", action="store_true",
                        help="floor + affected tests; the Node floor, or every web test when the lane's inputs "
                             "change or with --each-commit or --defer-full")
    parser.add_argument("--base", help="Git base for --selected; defaults to HEAD")
    parser.add_argument("--extra-test", action="append", default=[], help="widen selection with a test module")
    parser.add_argument("--full-tests", action="store_true", help="widen --selected to the full battery")
    parser.add_argument("--test-reason", default="", help="reason for authored widening")
    parser.add_argument("--defer-full", action="store_true",
                        help="with --selected: every web test; on a full escalation the contract floor, the "
                             "--extra-test modules and what the changes that do not escalate select by themselves, "
                             "saying what is left to the landed matrix")
    parser.add_argument("--keep-going", action="store_true",
                        help="with --selected: a red lane does not skip the next one (the post-merge check "
                             "wants every failure of the run, not the first)")
    parser.add_argument("--each-commit", action="store_true",
                        help="with --selected: also select what each first-parent commit since --base changed, "
                             "which their net diff hides once a later commit reverts it (the post-merge window)")
    parser.add_argument("--test-seconds", type=int, default=0, metavar="N",
                        help="with --selected: how long one test may take, where a slow machine is no hang (default: the pass's own bound)")
    parser.add_argument("--plan", action="store_true",
                        help="with --selected: run nothing, name the machines that share the xdist pass (`parts` of GITHUB_OUTPUT)")
    parser.add_argument("--part", type=_share, metavar="K/N",
                        help="with --selected: only what machine K of N does of the xdist pass, in a few passes of its own")
    parser.add_argument("--parts", type=int, default=0, metavar="N",
                        help="with --selected: divide the xdist pass as the N machines of --part did")
    parser.add_argument("--parts-from", type=pathlib.Path, metavar="DIR",
                        help="with --selected --parts: the evidence those machines left, one directory each; what no machine "
                             "finished runs here")
    parser.add_argument("--whose", action="store_true",
                        help="run the change's affected tests, or the named modules and tests, then each red again alone and on "
                             "--base: what the change broke fails, what was red before it is named")
    parser.add_argument("--screens", action="store_true",
                        help="with --whose: the browser tests of the change (scripts/browser_select.py), or the named ones")
    parser.add_argument("--node", action="store_true", help="only the complete Node lane, owned like every pass")
    parser.add_argument("--lane-pass", choices=("parallel", "exclusive"),
                        help="one CI pass over test targets; keeps the gate's -m, process and timeout policy")
    parser.add_argument("--evidence-dir", type=pathlib.Path,
                        help="write pytest diagnostics under DIR/<phase> (never inherited by nested pytest); with --node, "
                             "the terminal DIR/node.json",
                        metavar="DIR")
    args, pytest_args = parser.parse_known_args(argv)
    evidence = args.evidence_dir.resolve() if args.evidence_dir is not None else None
    explicit_pytest_evidence = any(arg.split("=", 1)[0] == "--ci-evidence-dir" for arg in pytest_args)
    if evidence is None and not explicit_pytest_evidence and os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT"):
        evidence = pathlib.Path(os.environ["OUROBOROS_TEST_EVIDENCE_ROOT"]) / "pytest"
    if not (REPO / "tests" / "conftest.py").is_file():
        print(f"{REPO} is not an Ouroboros checkout (no tests/conftest.py)", file=sys.stderr)
        return 2
    only_selected = args.plan or args.part or args.parts or args.parts_from or args.test_seconds
    if args.whose:
        if args.selected or args.node or args.lane_pass or args.each_commit or only_selected or any(arg.startswith("-") for arg in pytest_args):
            parser.error("--whose takes --base, --screens, --defer-full, widening and test modules")
        names = [pathlib.PurePath(path).as_posix() + sep + suffix
                 for path, sep, suffix in (arg.partition("::") for arg in pytest_args)]
        return _whose(args, evidence, names)
    point_at_durations()
    if args.screens:
        parser.error("--screens requires --whose")
    if not args.selected and (args.base or args.extra_test or args.full_tests or args.test_reason or args.defer_full
                              or args.keep_going or args.each_commit):
        parser.error("--base, --defer-full, --keep-going, --each-commit and widening options require --selected or --whose")
    if only_selected and not args.selected:
        parser.error("--plan, --part, --parts, --parts-from and --test-seconds require --selected")
    if bool(args.plan) + bool(args.part) + bool(args.parts or args.parts_from) > 1:
        parser.error("--plan, --part and --parts are three different runs")
    if args.node:
        if args.selected or pytest_args or args.lane_pass:
            parser.error("--node runs only the Node lane")
        return _node_only(evidence if args.evidence_dir is not None else None)
    if args.selected:
        if pytest_args or args.lane_pass:
            parser.error("--selected cannot be combined with --lane-pass or arbitrary pytest arguments")
        if args.part:
            os.environ.pop("GITHUB_STEP_SUMMARY", None)  # as in _plan
        return _plan(args) if args.plan else _selected(args, evidence)
    if args.lane_pass:
        pytest_args = _lane_target_args(parser, pytest_args, caller_dir or pathlib.Path.cwd())
        pytest_args = [*lane_pass_args(args.lane_pass), *pytest_args]
    if pytest_args:
        if evidence is not None:
            pytest_args = ["--ci-evidence-dir", str(evidence / "focused"), *pytest_args]
        return _run("focused", [sys.executable, "-m", "pytest", *pytest_args], REPO)
    started = time.monotonic()
    print(f"=== full: {sum(1 for _ in (REPO / 'tests').rglob('test_*.py'))} Python modules; "
          "full default suite; complete Node lane", flush=True)
    code, node = _node_lane()
    carried = [node] if node else []  # the passes run the Node the lane ran
    if code == 0:
        _warm_bytecode()
    ran = 0
    for label, command in battery_commands() if code == 0 else []:
        if evidence is not None:
            command = [*command, "--ci-evidence-dir", str(evidence / label)]
        code = _run(label, command, REPO, *carried)
        if code == _PYTEST_EXIT_NO_TESTS:
            code = 0
            continue
        ran += 1
        if code != 0:
            break
    if code == 0 and ran == 0:
        print("no tests were collected in any lane", file=sys.stderr)
        code = 1
    print(f"\n=== battery: {'GREEN' if code == 0 else 'RED'} in {time.monotonic() - started:.0f}s", flush=True)
    return code


if __name__ == "__main__":
    # CLI execution always acquires a real outer owner. A merely present temp
    # variable cannot prove one exists; in-process main() remains a plain helper.
    # safe_test starts its command in REPO. Carry the caller's cwd separately.
    bootstrap = (
        "import pathlib,runpy,sys; "
        "raise SystemExit(runpy.run_path(sys.argv[1])['main'](sys.argv[3:], caller_dir=pathlib.Path(sys.argv[2])))"
    )
    owner = [sys.executable, "-I", "-S", str(REPO / "scripts/safe_test.py"), "--",
             sys.executable, "-c", bootstrap, str(pathlib.Path(__file__).resolve()), os.getcwd(), *sys.argv[1:]]
    if os.name == "nt":
        sys.exit(subprocess.call(owner))  # Windows exec is a new process; keep the waiting parent.
    os.execv(sys.executable, owner)  # POSIX: the signalled PID is the owner itself.

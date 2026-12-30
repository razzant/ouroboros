"""Host-written pytest inventory for selected gate attempts (never receipt authority)."""
from __future__ import annotations

from collections import Counter
import contextlib
import hashlib
import json
from pathlib import Path
import re
import subprocess
import uuid

from ouroboros.preflight_case_facts import PHASES


MODULE = "ouroboros_selection_inventory"
SELECT = "--select-test"
# Loaded explicitly by each controller; worker hooks forward their collection via
# xdist. No candidate module imports or persisted selection manifest are needed.
# A selected scope is ONE walk of tests/ that keeps the modules it carries (the spec
# names them as SELECT options) before any is imported: pytest walks the tree once
# per module given as an argument (30 modules, the same 848 nodes: 8.4-10.1 CPU-s
# per collecting process that way, 4.6-5.0 from one walk). Every process loads the
# plugin with `-p`, so the scope needs no command line of its own (see launch_args).
SOURCE = '''import json
import os
from pathlib import Path
import re
import sys
import tempfile
import pytest

_path = Path(__RESULT_PATH__)
_scope = __SCOPE__
_only = __ONLY__  # None, or the exact tests, tests with every parameter and whole modules this session owes
_root = ""
_roots = ()
_installed = ()
_worker = False
_selected = None
_reached = set()
_collected = None
_named_loss = False

def _emit(event, **fields):
    if not _worker:
        with _path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event=event, **fields)) + "\\n")

def _emit_collection(ids):
    # Every xdist worker reports the whole collection: it is written once, and again only where a worker's differs.
    global _collected
    known, _collected = _collected, _collected or ids
    _emit("collection", ids=None if ids == known else ids)

def _selection(config):
    global _selected
    if _selected is None:
        _selected = frozenset(config.invocation_params.dir / path for path in _scope)
    return _selected

def pytest_ignore_collect(collection_path, config):
    selected = _selection(config)
    if not selected or not (collection_path.name.startswith("test_") and collection_path.suffix == ".py"):
        return None
    if collection_path in selected:
        _reached.add(collection_path)
        return None
    return True

def pytest_configure(config):
    global _worker, _root, _roots, _installed
    _worker, _root = hasattr(config, "workerinput"), os.path.realpath(config.invocation_params.dir)
    _roots = (_root, str(config.invocation_params.dir))
    # An interpreter kept inside the checkout (.venv, python-standalone) is no part of the tree: a copy beside it has none.
    _installed = tuple(prefix + os.sep for prefix in map(os.path.realpath, (sys.prefix, sys.base_prefix))
                       if prefix.startswith(_root + os.sep))
    _emit("start")

def _names(nodeid):
    # What may be asked of a test: itself, without its parameters, its class or its module.
    steps = nodeid.split("[", 1)[0].split("::")
    return {nodeid, *("::".join(steps[:n]) for n in range(1, len(steps) + 1))}

@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    # The modules of a repeat are collected whole and only what it owes is kept: a test this tree lacks stops no other.
    if _only is not None:
        items[:] = [item for item in items if not _only.isdisjoint(_names(_plain(item.nodeid)))]

def _source_of(path):
    # A frame of no file (`<frozen importlib._bootstrap>`, in every failed import; `<string>`) has no source to name.
    path = os.path.realpath(str(path))
    own = path.startswith(_root + os.sep) and not path.startswith(_installed) and os.path.isfile(path)
    return os.path.relpath(path, _root).replace(os.sep, "/") if own else ""

def _words(text):
    """``text`` without what differs between two runs of one tree: colours, addresses, this checkout's folder and
    temporary ones."""
    temporary = [place for place in (os.environ.get("OUROBOROS_TEST_TEMP_ROOT"), tempfile.gettempdir()) if place]
    folders = [re.escape(place) + r"(?:[/\\\\]|(?![\\w.-]))" for place in _roots] + [
        re.escape(place) + r"""[^\\s'"]*[/\\\\]""" for place in (*temporary, *map(os.path.realpath, temporary))]
    return re.sub("0x[0-9a-fA-F]+", "0x", re.sub("|".join(folders), "", re.sub("\\x1b\\\\[[0-9;]*m", "", str(text))))

def _step(source, entry):
    """``(statement under its function's name, the whole function)``. A method is named with its class, which tells two of
    one name apart; a module or a lambda gives no function."""
    held = entry.frame.f_locals.get("self", entry.frame.f_locals.get("cls"))
    owner = "" if held is None else (held if isinstance(held, type) else type(held)).__name__ + "."
    try:
        function = "" if entry.name.startswith("<") else " ".join(str(entry.frame.code.source()).split())
    except Exception:
        function = ""
    return f"{source}::{owner}{entry.name}: " + " ".join(str(entry.statement).split()), function

def _cause(error, own=True):
    """``(cause, within, words)``: the exception's type and the statements of this tree that led to it, then the same of
    each error of a group and of the one it was raised over; beside each statement, the function it stands in.

    No line number (an edit above moves it) and no value (it varies): preflight_whose.py compares these. A module
    that does not import is the exception behind pytest's CollectError; a syntax error is also its own line, and an
    error no statement of the tree led to is told by its words, unless it only lies under another one (not ``own``: a
    library's says a port). A test pytest-timeout ended was interrupted wherever it happened to wait, so its place says
    nothing.
    """
    if type(error).__name__ == "CollectError" and error.__cause__ is not None:
        error = error.__cause__
    info = pytest.ExceptionInfo.from_exc_info((type(error), error, error.__traceback__))
    words = _words(info.exconly(tryshort=True))
    entries = info.traceback if error.__traceback__ else ()  # a member of a group may never have been raised
    if any(Path(str(entry.path)).name == "pytest_timeout.py" for entry in entries):
        return ["Timeout"], [""], words
    steps = [_step(source, entry) for entry in entries if (source := _source_of(entry.path))]
    if isinstance(error, SyntaxError):
        steps.append((f"{_source_of(error.filename) or error.filename}: {(error.text or '').strip()}", ""))
    cause, within = map(list, zip((type(error).__name__, ""), *(steps or [(words, "")] * own)))
    members = getattr(error, "exceptions", ())
    under = error.__cause__ or (None if error.__suppress_context__ else error.__context__)
    for inner in (*(members if isinstance(members, (tuple, list)) else ()), under):
        if isinstance(inner, BaseException):
            more = _cause(inner, own=own and inner is not under)
            cause, within, words = cause + more[0], within + more[1], f"{words}; over {more[2]}"
    return cause, within, words

def _explain(report, call):
    try:
        if call is not None and call.excinfo:
            found = _cause(call.excinfo.value)
        else:  # a strict xfail that passed, a skip the lane forbids: its words are all there is
            found = ["no exception", _words(report.longrepr)], ["", ""], _words(report.longrepr)
    except Exception as failure:  # stays a failure, with no cause: the comparison settles nothing by it
        found = [], [], f"its failure could not be read ({type(failure).__name__})"
    report.gate_cause, report.gate_within, report.gate_text = found

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    report = (yield).get_result()
    if report.failed:
        _explain(report, call)

@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    report = (yield).get_result()
    if report.failed:
        _explain(report, getattr(report, "call", None))

def _case(report):
    # Which case of a test this is (`subtests.test(kind="page")`): one of them red already excuses no other.
    context = getattr(report, "context", None)
    said = [context.msg, *(f"{name}={value}" for name, value in sorted(context.kwargs.items()))] if context else []
    return dict(case=_words(", ".join(filter(None, said)))) if any(said) else {}

def _failure(report):
    if not report.failed:
        return {}
    if report.when == "???":  # a dead worker says nothing; tests/ci_evidence.py found whether pytest-timeout had ended it
        ended = ["at the test's time limit"] if getattr(report, "ci_timeout_callback", None) else []
        return dict(cause=["worker lost", *ended], within=[], text="")
    if not hasattr(report, "gate_cause"):  # made a failure after its report was (tests/browser_lane.py: no screen may skip)
        _explain(report, None)
    return dict(cause=report.gate_cause, within=report.gate_within, text=report.gate_text)

def pytest_sessionstart(session):
    identity = getattr(session.config, "_ci_evidence_session", None)
    if identity:
        _emit("evidence_session", session=identity)

def pytest_collection_finish(session):
    missing = sorted(str(path) for path in _selection(session.config) - _reached)
    if missing:
        raise pytest.UsageError("selected test modules the collection never reached: " + ", ".join(missing))
    # A local collector can report an empty pass. An xdist controller gets its collections from workers.
    if not _worker and (session.items or not session.config.getoption("numprocesses", default=0)):
        _emit_collection([item.nodeid for item in session.items])

def _plain(nodeid):
    # `--dist loadgroup` schedules by a group at the end of an id (`id@group`); a test's name is the id without it.
    head, at, group = nodeid.rpartition("@")
    return head if at and "]" not in group else nodeid

@pytest.hookimpl(optionalhook=True)
def pytest_xdist_node_collection_finished(node, ids):
    _emit_collection([_plain(nodeid) for nodeid in ids])

def pytest_runtest_logstart(nodeid):
    _emit("running", nodeid=_plain(nodeid))

def pytest_runtest_logreport(report):
    global _named_loss
    _named_loss |= report.when == "???"  # xdist's report of the test a dead worker was running
    if report.failed and re.fullmatch("contains [0-9]+ failed subtests?", str(report.longrepr)):
        return  # pytest's count of cases each reported by itself: no failure of its own
    if report.when == "teardown" or report.skipped or report.failed:
        _emit("report", nodeid=_plain(report.nodeid), when=report.when, outcome=report.outcome, **_case(report), **_failure(report))

def pytest_collectreport(report):
    if report.failed or report.skipped:
        _emit("collector", nodeid=report.nodeid, outcome=report.outcome, **_failure(report))

class _Given(int):
    """The status pytest gave the session, told apart from an equal one a check of the whole session assigned."""

@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_sessionfinish(session, exitstatus):
    given = session.exitstatus = _Given(session.exitstatus)
    yield
    # tests/conftest.py fails a session that left files in the repository, and one whose worker died between tests: a
    # red no test owns, whatever else is red.
    unowned = (session.exitstatus is not given and int(session.exitstatus) != 0
               or getattr(session.config, "_ouroboros_worker_crash", None) and not _named_loss)
    _emit("finish", exitcode=int(session.exitstatus), **({"session_red": True} if unowned else {}))
'''


def _placed(args, names, only, *, temp_root, inventory_dir, label) -> list:
    """``args`` with an inventory plugin of their own: written to scratch for a run (``temp_root``), named by its stem
    where only the workload is described."""
    from ouroboros import preflight_probe

    module = MODULE
    if temp_root is not None:
        module += "_" + uuid.uuid4().hex
        probe = preflight_probe.probe_dir(Path(temp_root))
        probe.mkdir(parents=True, exist_ok=True)
        result = Path(inventory_dir or temp_root) / f"inventory-{label}.jsonl"
        result.write_text("", encoding="utf-8")
        # ``repr`` escapes whatever a path holds, so the source stays one literal; one pass fills the
        # template's own fields, so a value that spells another field (a results directory or a module
        # named ``__SCOPE__``) is never read as one.
        fields = {"__RESULT_PATH__": repr(str(result)), "__SCOPE__": repr(names),
                  "__ONLY__": "None" if only is None else f"frozenset({only!r})"}
        (probe / f"{module}.py").write_text(re.sub("|".join(fields), lambda match: fields[match[0]], SOURCE),
                                            encoding="utf-8")
    return [*(f"{SELECT}={path}" for path in names), "tests/", *args, "-p", module]


def selection_passes(selection, *, probe_module="", temp_root=None, inventory_dir=None):
    """Probe modules live in scratch; ``inventory_dir`` (default temp_root) keeps the full JSONL. ``selection=None``:
    the whole default suite, recorded the same way.

    The argv names every selected module (it is the workload a proof binds) and never
    begins with ``tests/`` for a selected scope, so no reader takes it for the full one.
    ``launch_args`` is what a process is started with: the plugin written here carries the scope.
    """
    from ouroboros import preflight_runner as pr

    names = [] if selection is None or selection.tier == "full" else list(selection.files)
    return [pr._make_pass(spec.label, _placed([arg for arg in spec.args if arg != "tests/"], names, None,
                                              temp_root=temp_root, inventory_dir=inventory_dir, label=spec.label))
            for spec in pr._preflight_pass_specs(probe_module=probe_module)]


def pass_modules(admitted) -> int:
    """The most modules one xdist pass may hold in the memory its run was admitted into.

    A worker imports every module of its pass and keeps every test of it to the end, whoever runs them, and what tests leave
    behind grows with their number. The whole suite (3,969 modules) took 1.7 GiB a worker before its first test and 13 GiB
    for four at the peak, more than a 16 GB computer spares (#6040, #6078). By those measurements, rounded up (Linux, 24
    December 2026), a worker takes half a GiB and a third more for each thousand modules, and all else (the runner, the
    programs of the tests, the largest test, what tests leave) two and a half, and one and a half for each thousand; a
    pass's ``peak_rss_bytes`` in the run's evidence is where to check them. Never under 500: a computer short of memory
    would do little but collect."""
    gib, workers = 1024**3, admitted.workers
    return max(500, 1000 * (6 * admitted.room_bytes - (3 * workers + 15) * gib) // ((2 * workers + 9) * gib))


def parts(files, admitted, count=0) -> dict:
    """The modules of an xdist pass by the label each part of it runs under: all in one where the memory holds them, else
    as few parts as fit it. A part takes each n-th module, so their sizes differ by one at most. The one-process rollback
    (``OUROBOROS_PREFLIGHT_SERIAL``) has no workers to fill and stays whole. ``count``: so many, whatever the memory here, so
    that every machine of a shared run finds the same modules under the same label (``run_tests.py --part``)."""
    from ouroboros import preflight_runner as pr

    count = min(count, len(files)) or max(1, -(-len(files) // pass_modules(admitted)))
    count = count if pr._preflight_pass_specs()[0].parallel else 1
    return {f"parallel-{part + 1}" if part else "parallel": files[part::count] for part in range(count)}


def in_parts(passes, files, admitted, *, temp_root, inventory_dir=None, count=0) -> list:
    """``passes`` as a run carries them out: the xdist pass over ``files`` in its ``parts``, one after another, each in
    workers of its own and with a journal of its own; the others as they are."""
    from ouroboros import preflight_runner as pr

    if len(divided := parts(files, admitted, count)) == 1:
        return list(passes)
    flags = passes[0].args[passes[0].args.index("tests/") + 1:-2]  # what ``_placed`` put around them goes
    return [*(pr._make_pass(label, _placed(flags, modules, None, temp_root=temp_root, inventory_dir=inventory_dir, label=label))
              for label, modules in divided.items()), *passes[1:]]


def as_passes(timings, empty) -> tuple[list, list]:
    """A run's ``(label, seconds)`` and its empty labels by the passes its proof names: the seconds of the parts together,
    and a divided pass empty only when each part was."""
    seconds, nothing = {}, {}
    for label, took in timings:
        name = re.sub(r"^parallel-\d+$", "parallel", label)
        seconds[name] = round(seconds.get(name, 0) + took, 1)
        nothing[name] = nothing.get(name, True) and label in empty
    return list(seconds.items()), [name for name, held in nothing.items() if held]


def repeat_pass(spec, ids, label, *, alone, temp_root, inventory_dir, here=True):
    """``spec`` again over exactly ``ids`` (tests, and modules that did not collect), in the process that pass runs
    its tests in: a break only one of them shows is a break. ``alone``: one xdist worker, so neither load nor a
    neighbour decides and a dead worker costs one round, not the session. Not ``here`` (a starting commit): which
    pass a test belongs to may be what the change changed, so the ids alone choose."""
    from ouroboros import preflight_runner as pr

    args = spec.args[spec.args.index("tests/") + 1:-2]  # what ``_placed`` put around it goes
    if alone and spec.parallel:
        args[args.index("-n") + 1] = "1"
    if not here and "-m" in args and pr.LANE_EXCLUSION_EXPR in args[args.index("-m") + 1]:
        args[args.index("-m") + 1] = pr.LANE_EXCLUSION_EXPR
    modules = sorted({node.split("::", 1)[0] for node in ids})
    return pr._make_pass(label, _placed(args, modules, sorted(ids), temp_root=temp_root,
                                        inventory_dir=inventory_dir, label=label))


def launch_args(args):
    """``args`` as a process is started with them: without the options that name the scope.

    The spec names the scope (the workload a proof binds); the plugin ``selection_passes`` writes for a run
    (``temp_root``) carries it, escaped, and every process loads that with ``-p``. A Windows command line holds
    32,767 characters: past them a launch fails (WinError 206) before pytest starts, however the names are
    spelled. The gate and ``scripts/run_tests.py`` start their passes through here.
    """
    return [arg for arg in args if not arg.startswith(SELECT + "=")]


def collections(rows) -> list:
    """Every collection a session's journal recorded, whole: one a worker shared with the first is written as ``None``."""
    found = [row["ids"] for row in rows if row["event"] == "collection"]
    return [found[0] if ids is None else ids for ids in found]


IDS_DIFFER = "expected and executed test ids differ (missing or duplicate execution)"


def read_inventory(temp_root, label):
    """Return the inventory and its error. Only damage to the inventory itself stays in the record.

    ``failed_phases[i]`` is the phase of the report behind ``failed[i]`` when present."""
    try:
        rows = [json.loads(line) for line in
                (Path(temp_root) / f"inventory-{label}.jsonl").read_text(encoding="utf-8").splitlines()]
        collected = collections(rows)
        reports = [row for row in rows if row["event"] == "report"]
        failures = [r for r in reports if r["outcome"] == "failed"]
        result = {"expected": collected[0] if collected else [], "collection_reports": len(collected),
                  "executed": [r["nodeid"] for r in reports if r["when"] == "teardown"],
                  "skipped": [r["nodeid"] for r in reports if r["outcome"] == "skipped"],
                  "failed": [r["nodeid"] for r in failures],
                  "exitcode": rows[-1].get("exitcode") if rows and rows[-1]["event"] == "finish" else None}
        if failures:
            result["failed_phases"] = [r["when"] for r in failures]
        began = {r["nodeid"] for r in rows if r["event"] == "running"}
        if cut := sorted(began - set(result["executed"]) - set(result["failed"])):
            result["in_flight"] = cut  # started, with no end on record: what a stopped session was running
        if sessions := [row["session"] for row in rows if row["event"] == "evidence_session"]:
            if len(sessions) != 1 or not isinstance(sessions[0], str) or not sessions[0]:
                raise ValueError("ambiguous evidence session")
            result["session"] = sessions[0]
        expected, executed = result["expected"], result["executed"]
        collectors = [row["outcome"] for row in rows if row["event"] == "collector"]
        if collectors or not expected:
            result["collectors"] = collectors
        if not all(isinstance(value, list) and all(isinstance(item, str) for item in value)
                   for value in (expected, executed, result["skipped"], result["failed"])):
            raise ValueError("invalid node inventory")
        problem = ""
        if any(ids != expected for ids in collected):
            problem = "worker collections disagree"
        elif {r["nodeid"] for r in failures if r["when"] == CRASH_PHASE} - began:
            problem = "a worker died before the test that xdist names for it began"  # the next one it had to run
        elif len(set(expected)) != len(expected) or Counter(executed) != Counter(expected):
            problem = IDS_DIFFER
        elif type(result["exitcode"]) is not int:
            problem = "test inventory has no terminal exit code"
        elif not collected:
            problem = "test inventory recorded no collection"
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result, problem = {}, f"test inventory unavailable: {exc}"
    if problem:
        result["problem"] = problem  # A retry can settle a test failure, never damage to the inventory.
    elif result["exitcode"] not in (0, 5) or result["failed"]:
        return result, "test session did not finish green"
    return result, problem


_LISTED_IDS = 50  # bounded excerpt of ids worth reading; counts and the digest cover the rest


def compact_inventory(inventory):
    """Counts, an expected-id digest and short lists, with phases aligned to failed reports.

    The complete inventory stays with the run (and in the CLI's selection.json); a
    durable record repeated in events, exhibits, ledgers and handoffs never carries it.
    """
    compact = {}
    for label, row in (inventory or {}).items():
        expected, executed = row.get("expected", []), row.get("executed", [])
        failed, phases = row.get("failed", []), row.get("failed_phases")
        compact[label] = {
            "expected": len(expected), "executed": len(executed), "skipped": len(row.get("skipped", [])),
            "digest": hashlib.sha256("\n".join(sorted(expected)).encode("utf-8")).hexdigest(),
            "failed": failed[:_LISTED_IDS],
            **({"failed_phases": phases[:_LISTED_IDS]} if isinstance(phases, list) and len(phases) == len(failed)
               else {}),
            **({"in_flight": row["in_flight"][:_LISTED_IDS]} if row.get("in_flight") else {}),
            "missing": sorted((Counter(expected) - Counter(executed)).elements())[:_LISTED_IDS],
            "unexpected": sorted((Counter(executed) - Counter(expected)).elements())[:_LISTED_IDS],
            "exitcode": row.get("exitcode"),
        }
    return compact


CRASH_PHASE = "???"  # pytest-xdist's phase for its report of the test a dead worker was running


def failed_reports(inventory) -> dict:
    """The failed reports a compact inventory lists, in their order, by what they are.

    ``failed``: the test's own setup, call or teardown failed. ``worker_lost``: xdist's report
    (``DSession.handle_crashitem``) for the test a worker was running when it died; no assertion
    of that test is known to have failed. ``unclassified``: an unknown phase, or a lane record
    without ``failed_phases`` (written before the phase was kept), where both read alike.
    """
    classes = {"failed": [], "worker_lost": [], "unclassified": []}
    for row in (inventory or {}).values():
        ids = row.get("failed") if isinstance(row, dict) else None
        if not isinstance(ids, list):
            continue
        phases = row.get("failed_phases")
        phases = phases if isinstance(phases, list) and len(phases) == len(ids) else [None] * len(ids)
        for node, phase in zip(ids, phases):
            if isinstance(node, str):
                classes["failed" if isinstance(phase, str) and phase in PHASES else "worker_lost" if phase == CRASH_PHASE
                        else "unclassified"].append(node)
    return classes


def scope_record(proof, inventory=None):
    selection = getattr(proof, "selection", None)
    rule = "full default suite" if proof.tier == "full" else "custom pytest selection"
    return {"tier": proof.tier, **(selection.record() if selection else {"rule": rule}),
            "candidate": proof.tree, "head": proof.head, "index_tree": proof.index_tree,
            **({"inventory": compact_inventory(inventory)} if inventory is not None else {})}


def inventory_problem(selection, inventory, settled=None):
    """Every floor module must collect; opt-in-only affected modules may be excluded. One that did not import and is
    not the change's (``settled``, ``preflight_whose``: neither without it, or it did when asked again) is already named."""
    from ouroboros.test_selection import FLOOR_TESTS

    collected = {node.split("::", 1)[0] for row in inventory.values() for node in row.get("expected", [])}
    collected.update(row["id"] for key in ("before", "flaky") for row in (settled or {}).get(key, ()))
    missing = sorted(set(FLOOR_TESTS) & set(selection.files) - collected)  # the selection owes the floor it named
    return "floor modules collected no tests: " + ", ".join(missing) if missing else ""


def lane_teardown(container, proc, answer: str, lane: str) -> tuple:
    """A lane's first ``reap`` ``answer`` as its two facts: what was not proven gone, and the memory stop or ``None``.

    Only a container that names a stop has the two apart: any other text is something not proven gone. The lane's own
    process, if it does not exit now, is added to that, whatever else the answer says."""
    stop = getattr(container, "overload_stop", None)
    unproven = container.unproven if stop else answer
    if proc is not None and proc.poll() is None:
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            unproven = "; ".join(filter(None, (unproven, f"direct {lane} process did not exit after reap")))
    return unproven, stop


def note_lane_process(exc: BaseException, container, proc, lane: str) -> None:
    """What a contained lane that raised had acquired, for ``launching``: ``True`` once
    ``spawn`` returned its process, ``False`` while the container never created one,
    ``None`` (unknown) when it created one but raised before handing it over, or cannot
    say. Its first reap's answer (``lane_teardown``) travels too: a missing handle proves nothing
    either way. Never raises: the lane's own exception is what propagates."""
    created = getattr(container, "root_created", None)
    try:
        teardown, stop = lane_teardown(container, proc, container.reap(), lane)
    except Exception as failure:
        teardown, stop = f"the lane's teardown is unconfirmed: {failure}", getattr(container, "overload_stop", None)
    try:
        exc.preflight_lane_process = True if proc is not None else False if created is False else None
        exc.preflight_lane_teardown, exc.preflight_lane_stop = teardown, stop
        exc.preflight_lane_token = container.token
    except (AttributeError, TypeError):  # an exception that takes no attributes stays unknown
        pass


@contextlib.contextmanager
def launching(evidence: dict):
    """One contained lane's launch in the runner, keeping its ``execution`` true to what it
    acquired: ``attempted`` while the lane runs, ``executed`` once it returns (a pytest pass
    returns only after its spawn did; the node lane then states its own phase). A lane that
    raises leaves ``executed`` once its process was acquired, the earlier phase when it
    never created one, and ``attempted`` (unknown) otherwise. Only a raising lane's own
    teardown answer may later replace the runner's armed "did not return"; it has no lane
    row, so its memory stop is kept beside that answer."""
    before, evidence["execution"] = evidence.get("execution", "not_run"), "attempted"
    try:
        yield
    except BaseException as exc:
        acquired = getattr(exc, "preflight_lane_process", None)
        evidence["execution"] = "executed" if acquired is True else before if acquired is False else "attempted"
        if isinstance(teardown := getattr(exc, "preflight_lane_teardown", None), str):
            evidence["lane_teardown"] = teardown
        if stop := getattr(exc, "preflight_lane_stop", None):
            evidence["overload_stop"] = str(stop)
        evidence.setdefault("containment_tokens", []).append(getattr(exc, "preflight_lane_token", ""))
        raise
    evidence["execution"] = "executed"


def attempt_outcome(run) -> str:
    """What a run that minted no green proof observed, read from the runner's own
    execution phase and lane exits (its evidence dict, or the ``result.json`` it wrote):
    ``not_started`` (no lane process was created), ``failed`` (a test lane exited red, never the bytecode warm),
    ``interrupted`` (a lane process was acquired but the run stopped before an accepted
    verdict: a timeout, a memory stop, a containment, worker, inventory or empty-collection
    refusal, or a later lane that never started) or ``start_unknown`` (the first lane raised
    before the runner could tell whether its process was created). The phase says ``executed``
    only for an acquired process (``launching``); a recorded lane is one that returned. A
    missing terminal is the reader's ``no_terminal``, never ``running``."""
    from ouroboros.preflight_runner import _PYTEST_EXIT_NO_TESTS

    execution = str(run.get("execution") or "not_run")
    if execution == "not_run":
        return "not_started"
    lanes = [lane for lane in run.get("lanes") or [] if isinstance(lane, dict)]
    red = any(lane.get("lane") != "warm" and lane.get("returncode") not in (0, None)
              and not (lane.get("lane") == "pytest" and lane["returncode"] == _PYTEST_EXIT_NO_TESTS)
              and not (lane.get("containment_error") or lane.get("overload_stop")) for lane in lanes)
    return "failed" if red else "interrupted" if execution == "executed" or lanes else "start_unknown"


def record_failed_attempt(ctx, selection, subject, inventory, evidence=None):
    """Keep a run that minted no green proof visible without granting it any proof authority.

    Both tiers: ``subject`` is the tested checkout when the run bound one (a full run's
    too), ``evidence`` the runner's own record of its path, execution phase and lanes.
    The row stays on the ctx as the reviewer exhibit's holder (``preflight_receipts``)."""
    if ctx is None or getattr(ctx, "_preflight_tests_passed", False):
        return
    from ouroboros.commit_admission import workload_fingerprint
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.utils import append_jsonl, utc_now_iso

    run = evidence if isinstance(evidence, dict) else {}
    event = {"type": "preflight_test_attempt", "ts": utc_now_iso(), "status": "failed",
             "outcome": attempt_outcome(run), "execution": run.get("execution"),
             **(scope_record(subject, inventory) if subject else selection.record() if selection else {}),
             **({"workload_fingerprint": workload_fingerprint(subject.workload)} if subject else {}),
             "lanes": [{key: lane.get(key) for key in ("lane", "pass", "returncode") if key in lane}
                       | {key: lane[key] for key in ("containment_error", "overload_stop", "peak_rss_bytes") if lane.get(key)}
                       for lane in run.get("lanes") or [] if isinstance(lane, dict)],
             "evidence": str(run["path"]) if run.get("path") else None}
    # A stopped lane that raised has no exit row. The runner moved its lane_teardown
    # to cleanup before calling us. Keep the scratch root for masking if result.json is lost.
    if cleanup := run.get("cleanup"):
        event["scratch"] = str(cleanup[1])
    if stop := run.get("overload_stop"):
        event["overload_stop"] = stop
        teardown = run.get("lane_teardown", cleanup[4] if cleanup else None)
        if isinstance(teardown, str):
            event["lane_teardown"] = teardown
    ctx._preflight_test_disclosure = event
    try:
        root = canonical_data_root(ctx)
        if root:
            append_jsonl(Path(root) / "logs/events.jsonl", event)
    except Exception:
        pass  # Diagnostics cannot replace the actual failure.

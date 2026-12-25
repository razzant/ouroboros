"""Node lane of the hermetic commit gate: `node --test` over web/tests/*.test.js.

A sibling of ``preflight_runner.run_hermetic_pytest`` (which sits at its
module-size band ceiling, hence a separate module): once the candidate worktree
is assembled, this lane runs the browser-module tests as both CI jobs and
``web/package.json`` do, so client-side regressions stop sailing through a
gate that previously executed no JavaScript at all. A full run, like CI, runs
every web test; a selected run executes the Node floor unless its change
touches a Node input, then every web test (``test_selection.node_scope``).

The lane keys on CONTENT, not configuration: it is active only when the
candidate tree carries ``web/tests/*.test.js`` files, so the gate's synthetic
fixture repositories (which have none) never require a node runtime. While the
lane IS active, a missing or too-old node is a typed hard block — never a
silent skip, because a gate that quietly drops a suite is indistinguishable
from a green one (the same stance ``PREFLIGHT_PLUGIN_MISSING`` takes for the
pytest plugins).
"""

from __future__ import annotations

import pathlib
import os
import shutil
import subprocess
import time
from typing import Optional

from ouroboros.node_runtime import discovered_host_node, pinned_node_wait
from ouroboros.platform_layer import probe_node_version, resolve_bundled_node

# Version floor for the browser-module suite: the object form of
# `t.mock.timers.enable({apis: [...]})` used by web/tests needs Node >= 20.11.
# The bound of one Node test, the pytest passes' `--timeout=300` in milliseconds (`--test-timeout`: Node >= 20.11).
NODE_TEST_TIMEOUT_FLAG = "--test-timeout=300000"
# CI provisions 22; the bundled runtime is 24.x.
NODE_MIN_VERSION = (20, 11)

# The web package boundary and its test glob. `web/package.json` runs
# `node --test tests/*.test.js` FROM web/; the gate and both CI jobs (through
# `scripts/run_tests.py --node`) list the suite with `candidate_node_tests` over
# these two constants, and a selected run's floor is chosen from that list
# (`test_selection.node_scope`), so the gate, CI, and the package script cannot
# drift apart silently. The lane globs in Python (sorted, cross-platform)
# instead of relying on a shell.
WEB_DIR = "web"
TESTS_GLOB = "tests/*.test.js"

_REMEDIATION = (
    "The hermetic gate runs the browser-module tests (web/tests/*.test.js) with "
    "`node --test` as both CI jobs do: all of them on a full run, the Node floor "
    "on a selected one that changes no Node input. It takes the reviewed pinned Node "
    "first (prepared by the app, or staged under node-standalone/ by "
    "`python scripts/download_node_standalone.py` from the repository root), else "
    "a `node` >= 20.11 on PATH, which it names. The gate does NOT skip the lane when "
    "node is absent — a gate that silently drops a suite is indistinguishable "
    "from a green one."
)


def candidate_node_tests(worktree: "pathlib.Path | str") -> list:
    """Sorted web-relative test paths in the CANDIDATE tree; empty = lane off.

    Globbed BEFORE any node resolution, so a repository without a browser suite
    never pays for — or hard-fails on — a runtime it does not need.
    """
    web = pathlib.Path(worktree) / WEB_DIR
    return sorted(
        entry.relative_to(web).as_posix()
        for entry in web.glob(TESTS_GLOB)
        if entry.is_file()
    )


def resolve_node() -> Optional[str]:
    """The pin's Node first (``resolve_bundled_node``: prepared, carried or an exact shipped copy at any base), then
    PATH: ordinary web tests may run on a developer's own Node (owner's choice, 14 Nov 2026), and the lane names it
    and its version. A pin's Node, when there is one, always wins over PATH.

    The packaged app's macOS code-signing enforcement can SIGKILL a Homebrew
    node launched from its process tree; the bundled official runtime is
    re-signed by the build and always safe.
    """
    try:
        bundled = resolve_bundled_node()
    except Exception:
        bundled = None
    return bundled or shutil.which("node")


def node_environment(env: dict, node: Optional[str] = None) -> dict:
    """Give Python tests and their children the Node selected for the web lane: ``node``, the one the lane runs, else
    that selection named without running anything (``discovered_host_node``, else PATH). Preserve other PATH entries;
    discovery alone adds no runtime requirement or probe."""
    projected = dict(env)
    node = node or discovered_host_node() or shutil.which("node")
    if node:
        current = shutil.which("node", path=env.get("PATH", os.defpath))
        if pathlib.Path(node).is_absolute() and os.path.normcase(node) == os.path.normcase(current or ""):
            return projected  # The selected Node is already reachable; keep other tool precedence.
        directory = str(pathlib.Path(node).absolute().parent)
        entries = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        projected["PATH"] = os.pathsep.join([directory, *(entry for entry in entries
            if os.path.normcase(entry) != os.path.normcase(directory))])
    return projected


def node_scope_error(result: Optional[dict], owed) -> str:
    """Why the lane's ``result`` cannot stand for ``owed``, the web tests a bound workload names (``None``: no proof
    to mint), or ``""``. Only the files its run took to its own end count (``ran``, its argv's), exactly those: a count
    or an exit status alone could hide a floor run in place of the whole lane (#5253)."""
    ran = (result or {}).get("ran") or []
    if owed is None or sorted(ran) == sorted(owed):
        return ""
    return ("⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_NODE_SCOPE (hard block): the Node lane proved "
            f"{len(ran)} web test file(s), not exactly the {len(owed)} this candidate's workload names; "
            "no proof is minted")


def _version_tuple(version: str) -> tuple:
    """Leading numeric components of a `--version` string, floor-comparable."""
    parts = []
    for piece in version.strip().removeprefix("v").split(".")[: len(NODE_MIN_VERSION)]:
        digits = ""
        for ch in piece:
            if not ch.isdigit():
                break
            digits += ch
        parts.append(int(digits or 0))
    return tuple(parts)


def run_node_tests(
    worktree: pathlib.Path,
    temp_root: pathlib.Path,
    timeout: Optional[float],
    max_output: int,
    files=None,
    *,
    alone: bool = False,
) -> Optional[dict]:
    """Run the candidate's browser-module tests (all, or ``files``) once, contained, or block typed.

    ``files`` (web-relative) is a selected run's Node floor (``test_selection.node_scope``); ``None`` runs every
    web test. ``alone`` runs one file at a time (red ones asked again). Returns ``None`` while the lane is inactive
    (no ``web/tests/*.test.js`` in the candidate). Otherwise a small result dict whose ``error`` key carries
    the bounded typed diagnosis — ``None`` on green. A run that reached its own end, green or with failed tests, names
    in ``ran`` the files it ran, for the caller to match to its workload, and in ``journal`` the record of each test
    (``preflight_whose.NODE_REPORTER``). The caller runs this as
    the FIRST consumer of the shared preflight budget, before any pytest pass.
    ``reap_error`` is the container's reason when a process the lane spawned
    was not proven gone (empty otherwise): the caller then keeps the tree.
    """
    # Lazy sibling import: preflight_runner imports this module at its top, so
    # the shared helpers must be reached at call time, not import time.
    from ouroboros import preflight_runner as pr
    from ouroboros.preflight_inventory import note_lane_process
    from ouroboros.process_containment import ProcessContainer

    files = candidate_node_tests(worktree) if files is None else list(files)
    if not files:
        return None
    result = {"files": len(files), "node": None, "returncode": None, "error": None, "reap_error": "", "execution": "not_run"}
    node = resolve_node()
    version = probe_node_version(node) if node else ""
    if not version and pinned_node_wait()[1]:  # no usable Node: the gate asks for the pin's, as an acting consumer
        from ouroboros.server_boot import request_pinned_node

        request_pinned_node()
    if not node:
        result["error"] = pr._diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_NODE_MISSING (hard block): no "
            f"Node.js runtime for the {len(files)} web/tests suite file(s) in the candidate",
            _REMEDIATION, "", max_output,
        )
        return result
    result["node"], result["version"] = node, version  # a PATH Node is named with its version, never as the pin's
    if not version:
        result["error"] = pr._diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_NODE_MISSING (hard block): "
            f"{node} exists but `--version` failed, so it cannot run the suite",
            _REMEDIATION + " (On macOS a Homebrew node launched from the packaged "
            "app is SIGKILLed by code-signing enforcement — the bundled runtime "
            "is the fix.)",
            "", max_output,
        )
        return result
    if _version_tuple(version) < NODE_MIN_VERSION:
        floor = ".".join(str(part) for part in NODE_MIN_VERSION)
        result["error"] = pr._diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_NODE_TOO_OLD (hard block): "
            f"{node} is v{version}, below the v{floor} floor the suite needs",
            _REMEDIATION, "", max_output,
        )
        return result

    # Same containment pattern as the pytest passes (`_execute_pytest_pass`):
    # spawned INSIDE the container — `node --test` forks one worker per file —
    # reaped unconditionally, and a live-or-undeterminable leftover is a hard
    # block whatever the exit code said. Run from the candidate's web/ with
    # web-relative paths so imports resolve exactly as under `npm test`.
    container = ProcessContainer(lifeline=True, overload=True)
    started = time.monotonic()
    # NODE_OPTIONS admits --test-only/--test-*-pattern/--require: an inherited
    # operator value can silently green a red suite — same class the pytest
    # lane closes by scrubbing PYTEST_* (see _preflight_env).
    env = pr._preflight_env(temp_root, worktree, cwd=pathlib.Path(worktree) / WEB_DIR, node=node)  # its children too
    env.pop("NODE_OPTIONS", None)
    from ouroboros.preflight_whose import NODE_REPORTER
    from ouroboros.test_evidence import EVIDENCE_ENV, FileOutput

    capture = FileOutput(temp_root, "node")
    reporter = pr.probe_dir(temp_root) / "ouroboros_node_reporter.mjs"
    reporter.parent.mkdir(parents=True, exist_ok=True)
    reporter.write_text(NODE_REPORTER, encoding="utf-8")
    evidence = pathlib.Path(env[EVIDENCE_ENV])
    evidence.mkdir(parents=True, exist_ok=True)
    journal = evidence / f"inventory-node-{len(list(evidence.glob('inventory-node-*.jsonl'))) + 1}.jsonl"
    proc = None
    # `--test-timeout` (Node >= 20.11): the per-test bound the pytest passes have (`--timeout=300`), so a hung
    # web test ends that test, not a full run that has no total deadline (owner 5A).
    argv = [node, "--test", NODE_TEST_TIMEOUT_FLAG,
            f"--test-concurrency={1 if alone else env['PYTEST_XDIST_AUTO_NUM_WORKERS']}",
            "--test-reporter=spec", "--test-reporter-destination=stdout",
            f"--test-reporter={reporter.resolve().as_uri()}", f"--test-reporter-destination={journal}", *files]
    try:
        proc = container.spawn(argv, background=True, cwd=str(pathlib.Path(worktree) / WEB_DIR),
                               env=env, stdout=capture.stdout, stderr=capture.stderr)
        result["execution"] = "executed"
        try:
            returncode: Optional[int] = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            pr._terminate_preflight_tree(proc, temp_root)
            returncode = None
        reap_error = container.reap()
        if proc.poll() is None:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                reap_error = reap_error or "direct node process did not exit after reap"
        output = capture.finish(returncode=returncode, containment_error=reap_error, argv=argv)
        result["evidence_errors"] = list(capture.errors)
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            pr._terminate_preflight_tree(proc, temp_root)
        note_lane_process(exc, container, proc)
        raise
    finally:
        if proc is not None and proc.poll() is None:
            pr._terminate_preflight_tree(proc, temp_root)
        container.reap()
        container.close()
        capture.close()
    elapsed = time.monotonic() - started
    result["returncode"] = returncode
    result["reap_error"], result["containment_token"] = reap_error, container.token
    if reap_error:
        result["error"] = pr._diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_CONTAINMENT_FAILED (hard block): "
            "the node pass ran, but processes it spawned were still alive "
            "afterwards (or could not be determined to be gone)",
            "The container DETECTS leaked processes; the pass verdict is not "
            "accepted, whatever it was. Find the web test that spawns or leaks "
            "a real process and make it clean up.",
            reap_error, max_output,
        )
    elif returncode is None:
        result["error"] = pr._with_timeout_excerpt(
            f"⚠️ PRE_PUSH_TEST_ERROR: node --test timed out after {timeout:.0f} "
            "seconds in the node pass (it shares the preflight total budget)",
            output, max_output,
        )
    elif returncode != 0:
        result["error"] = pr._diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: NODE_TESTS_FAILED (hard block): "
            f"node pass, exit {returncode}, {elapsed:.0f}s",
            f"`node --test` over {len(files)} {WEB_DIR}/tests file(s) of the candidate failed "
            f"under {node} (v{version}). Fix the failing browser-module test "
            "named below; both CI jobs run every web test, these included.",
            output, max_output,
        )
    if not reap_error and returncode in (0, 1):  # it reached its own end: the web tests it ran, as its argv named them
        result["ran"], result["journal"] = list(files), str(journal)
    return result

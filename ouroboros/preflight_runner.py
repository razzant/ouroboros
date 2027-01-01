"""Hermetic pytest preflight for reviewed repository changes."""

from __future__ import annotations

import contextlib
import functools
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import NamedTuple, Optional, Sequence

from ouroboros import preflight_packages, preflight_whose as whose
from ouroboros.preflight_lanes import Lanes, Stopped, beside_earlier_reds, record_lane, settled_block
from ouroboros.preflight_diagnosis import (
    _PYTEST_EXIT_NO_TESTS as _PYTEST_EXIT_NO_TESTS,
    _TIMEOUT_CALLBACK_LINE, _WORKER_CRASH_PATTERNS, _classify_pass_result as _render_pass_result,
    _diagnosis as _diagnosis, _plugin_missing_remediation, _strip_decoration,
    _with_timeout_excerpt as _with_timeout_excerpt, gate_command_timeout, lane_block,
)
from ouroboros.preflight_probe import (  # the gate's plugin in the candidate run and the admission beside it: its public contract
    MIN_PREFLIGHT_WORKERS, WORKER_PROBE_MODULE, allocated_worker_count, install_worker_probe, observed_worker_ids,
    fresh_collection, fresh_results_pointer, fresh_worker_log, probe_dir, recorded_admission, recorded_collection, recorded_session,
)

# Node lane of the gate (`run_hermetic_pytest` calls it once the candidate is
# assembled, as the first consumer of the shared budget): content-keyed on the
# candidate's web/tests/*.test.js — see ouroboros/preflight_node.py. Imported
# by name so tests/operators can stub `preflight_runner.run_node_tests`.
from ouroboros.preflight_node import node_scope_error, run_node_tests
from ouroboros.test_environment import gate_root


DEFAULT_PYTEST_ARGS = ["tests/", "-q", "--tb=line", "--no-header"]
# The one legacy pass: like every other, it runs on past a module that does not import.
SINGLE_PASS_ARGS = [*DEFAULT_PYTEST_ARGS, "--continue-on-collection-errors"]

# SSOT for the costly marker lanes that never belong in a local/gate run. It is
# byte-identical to the ``-m`` expression in pyproject.toml ``addopts`` and is
# the tail of both passes' expressions. A command-line ``-m`` REPLACES the addopts
# ``-m`` entirely, so every pass below must re-state this conjunction or the
# excluded lanes silently come back. Kept as a constant (not a runtime
# tomllib parse): README pins Python 3.10+ and tomllib is 3.11+.
LANE_EXCLUSION_EXPR = (
    "not integration and not browser and not ui_browser and not ui_browser_docker "
    "and not portable_detail and not skill_smoke and not size_ratchet"
)

# Shared flags for ci.yml `quick-test`/`full-test-runs`, including the hang timeout.
# CI appends `--default-suite-shard` on every OS; the local full run is unsharded.
# No `--timeout-method`: pytest-timeout's default is SIGALRM where the platform has
# it, which fails only the hung test, and its thread method elsewhere (Windows),
# which stops the worker. `--dist loadgroup`: the one xdist pass in which a
# `serial("<resource>")` test takes turns per resource beside everything else
# (tests/conftest.py pins the groups, longest first by recorded time).
PARALLEL_PASS_FLAGS = [
    "-n", "auto",
    "--dist", "loadgroup",
    "--max-worker-restart=0",
    "--timeout=300",
]
# The serial pass (`serial("exclusive")` alone, one process) carries the same per-test hang bound and none of
# the xdist flags. One process stops at a module that does not import; xdist runs the rest, and so must this pass.
SERIAL_PASS_FLAGS = ["--timeout=300", "--continue-on-collection-errors"]
# The marker that splits the two passes: tests/conftest.py derives it from `serial("exclusive")`.
EXCLUSIVE_MARKER = "exclusive"

# Verifying the INTERPRETER (see `_verify_preflight_plugins`) proves the plugins
# are installed; it does not prove the candidate's own pytest configuration lets
# them LOAD. A candidate `pytest.ini`/`pyproject.toml` `addopts` carrying
# `-p no:xdist -p no:timeout` — together with a conftest that declares
# `-n`/`--dist`/`--timeout` via `pytest_addoption` and ignores them — would
# otherwise run the nominal parallel lane serially and exit 0. So the parallel
# pass loads them explicitly.
#
# ini `addopts` are PREPENDED to the command line, so these entries are the LAST
# `-p` pytest processes, and `consider_pluginarg` unblocks exactly the names a
# `no:` entry blocked ("xdist" also unblocks "pytest_xdist", "timeout" also
# unblocks "pytest_timeout"). ENTRY-POINT names, not module paths, on purpose:
# entry-point autoload skips a name that is already registered, so forcing
# `xdist` cannot double-register the same module under a second name — which
# `-p xdist.plugin` would, turning an ordinary green run into a pluggy
# "Plugin already registered" error.
#
# NOT part of the pass flags consumed by CI's run_tests.py --lane-pass: that
# lane provisions its plugins, whereas the hermetic gate checks candidate configuration.
_FORCED_PLUGIN_FLAGS = ["-p", "xdist", "-p", "timeout"]
# The serial pass carries `--timeout` too, so it forces the timeout plugin the same way.
_FORCED_SERIAL_PLUGIN_FLAGS = ["-p", "timeout"]

# Option NAMES that only a parallel pass carries, derived from the SSOT above so
# the classifier can never disagree with the flags actually passed. Compared as
# WHOLE tokens: a substring test would match "-n" inside "--no-header", which
# DEFAULT_PYTEST_ARGS passes on every single invocation.
_PARALLEL_FLAG_NAMES = frozenset(
    flag.split("=", 1)[0] for flag in PARALLEL_PASS_FLAGS if flag.startswith("-")
)

# Flags that mean "xdist is distributing this run". Read off the argv rather
# than the pass label so a caller-supplied `pytest_args` carrying its own `-n`
# still gets the xdist-specific diagnoses.
_XDIST_ARGV_FLAGS = frozenset({"-n", "--numprocesses", "--dist"})

# xdist also accepts pytest's combined short-option form as ONE token (`-n4`,
# `-nauto`, `-nlogical`). The gate's own passes always use the separated form,
# but a caller-supplied argv using the combined one really does hand the run to
# xdist, so it must reach the xdist-specific diagnoses too. `--no-header` (in
# DEFAULT_PYTEST_ARGS, on EVERY invocation) cannot match: its second character
# is `-`, not `n`.
_XDIST_COMBINED_NUMPROCESSES = re.compile(r"^-n\S+$")

def _classify_pass_result(*args, **kwargs):
    return _render_pass_result(*args, parallel_flags=_PARALLEL_FLAG_NAMES, **kwargs)


class PreflightPass(NamedTuple):
    """One labeled pytest invocation inside the shared hermetic worktree.

    ``parallel`` records whether this argv actually hands the run to xdist. Both
    hard-block diagnoses below describe xdist-specific failures, so they must
    only be reachable for a pass that really carried those flags.
    """

    label: str
    args: list[str]
    parallel: bool


def _make_pass(label: str, args: list[str]) -> PreflightPass:
    parallel = any(
        arg.split("=", 1)[0] in _XDIST_ARGV_FLAGS
        or _XDIST_COMBINED_NUMPROCESSES.match(arg)
        for arg in args
    )
    return PreflightPass(label, args, parallel)


def _serial_escape_hatch_enabled() -> bool:
    """`OUROBOROS_PREFLIGHT_SERIAL=1` forces the legacy single serial pass.

    Operator rollback lever for the two-pass gate. The value never reaches the
    candidate suite: `_preflight_env` scrubs every `OUROBOROS_*` key.
    """
    raw = os.environ.get("OUROBOROS_PREFLIGHT_SERIAL", "")
    return raw.strip().lower() in {"1", "true", "yes"}


def _preflight_pass_specs(
    pytest_args: Optional[Sequence[str]] = None,
    *,
    probe_module: str = "",
) -> list[PreflightPass]:
    """The gate mirrors CI: one xdist pass of everything but `serial("exclusive")`, then those alone.

    An explicit ``pytest_args=`` (or the escape hatch) collapses to the single
    legacy pass, forwarding that argv unchanged, so callers that pin their own
    argv keep running exactly the tests they asked for. (The VERDICTS are also
    unchanged, but the failure TEXT now carries this pass's header — see
    ``_classify_pass_result``.)

    The test is ``is not None``, not truthiness, so the two-pass default is
    reserved for "no argv supplied": silently upgrading an explicit argv to the
    two-pass suite would run tests the caller never asked for under xdist
    requirements they never opted into. An explicitly EMPTY sequence is the one
    exception — it selects ``DEFAULT_PYTEST_ARGS`` exactly as the pre-two-pass
    runner's truthiness test did, because forwarding a bare ``pytest`` with no
    argv at all changes the discovery target and the output flags rather than
    preserving any caller contract.

    ``probe_module`` is the NONCE name ``install_worker_probe`` actually wrote.
    It must be threaded through: ``-p name`` is an ordinary import, so a parallel
    pass built against the bare stem loads a module no file is named after and
    pytest exits ``EXIT_USAGEERROR`` before collecting a single test. The stem is
    the fallback purely so inspecting the spec shape without installing a probe
    never emits an empty ``-p``.
    """
    if pytest_args is not None:
        explicit = list(pytest_args)
        return [_make_pass("single", explicit or list(DEFAULT_PYTEST_ARGS))]
    if _serial_escape_hatch_enabled():
        return [_make_pass("single", list(SINGLE_PASS_ARGS))]
    target, *output_flags = DEFAULT_PYTEST_ARGS
    return [
        _make_pass(
            "parallel",
            [
                target, "-m", f"not {EXCLUSIVE_MARKER} and {LANE_EXCLUSION_EXPR}",
                *PARALLEL_PASS_FLAGS,
                # Neither of these mirrors CI: they defend the parallel lane
                # against candidate-controlled pytest configuration, which CI
                # does not have. `-p xdist -p timeout` overrides a `no:` block in
                # the candidate's addopts; the probe module reports the worker
                # ids the run actually started. An explicit `pytest_args=` gets
                # neither — the caller's argv is forwarded verbatim, and the
                # worker-count check keys on the probe flag being present.
                *_FORCED_PLUGIN_FLAGS,
                "-p", probe_module or WORKER_PROBE_MODULE,
                *output_flags,
            ],
        ),
        _make_pass(
            "serial",
            [target, "-m", f"{EXCLUSIVE_MARKER} and {LANE_EXCLUSION_EXPR}", *SERIAL_PASS_FLAGS,
             *_FORCED_SERIAL_PLUGIN_FLAGS, "-p", probe_module or WORKER_PROBE_MODULE, *output_flags],
        ),
    ]


def _run_git(
    repo_dir: pathlib.Path,
    args: Sequence[str],
    *,
    input_text: "str | bytes" = "",
    timeout: Optional[int] = 30,
    binary_stdout: bool = False,
) -> subprocess.CompletedProcess:
    # BINARY pipes, decoded here so callers keep the str contract: text-mode pipes
    # translate \n to os.linesep, and on Windows a CRLF-mangled stdin corrupts a
    # multi-line git payload (a replayed diff's context lines stop matching the
    # LF worktree, so `git apply` rejects the candidate diff wholesale).
    #
    # ``binary_stdout`` skips the decode for the ONE payload that must survive
    # byte-for-byte — the candidate capture that is fed straight back into
    # `git apply`. Git classifies NUL-free non-UTF-8 content (latin-1 logs,
    # cp1251 fixtures) as TEXT, so its bytes travel on plain diff lines, and
    # decode(errors="replace") would substitute U+FFFD for each of them —
    # silently corrupting the candidate while the gate stays green.
    # ``input_text`` symmetrically accepts those captured bytes unmodified.
    payload = input_text.encode("utf-8") if isinstance(input_text, str) else input_text
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_dir),
        input=payload or None,
        capture_output=True,
        timeout=timeout,
    )
    return subprocess.CompletedProcess(
        proc.args,
        proc.returncode,
        (proc.stdout or b"") if binary_stdout else (proc.stdout or b"").decode("utf-8", "replace"),
        (proc.stderr or b"").decode("utf-8", "replace"),
    )


# The refs consulted for "did this repository have a test suite?" — and they are
# NOT the same for both entry points, because the two run on opposite sides of
# the commit.
#
# POST-commit (`tools/git.py::_run_pre_push_tests`): `_post_commit_result` is
# reached only once `commit_sha` exists, which is why its failure text says "the
# commit was already created and preserved". By then a whole-suite deletion is
# already IN HEAD, so a HEAD-only check answers False and the hard block below is
# unreachable from the entry point that most needs it. Hence HEAD~1. Only the
# IMMEDIATELY preceding commit is consulted, so a suite deliberately removed
# several commits ago stays out of scope rather than blocking forever.
#
# PRE-commit (`review_helpers::_run_review_preflight_tests`): the candidate is
# still a working-tree change, so HEAD alone already answers the question — and
# consulting HEAD~1 there is actively WRONG. Immediately after a deliberate
# removal commit, HEAD legitimately carries no suite while HEAD~1 still does, so
# an `any()` over both rejected the next unrelated staged change as "removes the
# entire tests/ tree". The one-commit horizon does expire, but only once that
# next commit exists — which is after the pre-commit gate has already refused it.
_TESTS_BASELINE_REFS = ("HEAD", "HEAD~1")
_PRE_COMMIT_BASELINE_REFS = ("HEAD",)

# Phase label the pre-commit review passes; anything else keeps the wider
# post-commit baseline, so an unrecognised value fails toward MORE blocking.
PRE_COMMIT_PHASE = "pre_commit"


def _baseline_refs(phase: str) -> tuple:
    return _PRE_COMMIT_BASELINE_REFS if phase == PRE_COMMIT_PHASE else _TESTS_BASELINE_REFS


def _baseline_commit_oids(
    repo: pathlib.Path, refs: Sequence[str]
) -> tuple[tuple[str, str], ...]:
    """Resolve the phase baselines without mistaking unreadable history for absence."""
    # Deliberately do not peel here: rev-parse returns the ref's recorded OID
    # even when the commit object itself is missing. A quiet rc=1 with no output
    # can mean either an unborn HEAD or a broken ref, so only a successfully read
    # symbolic HEAD proves the former; every other failure is an operational
    # error the caller must hard-block.
    resolved = _run_git(repo, ["rev-parse", "--verify", "--quiet", "HEAD"])
    if resolved.returncode != 0:
        if (
            resolved.returncode == 1
            and not (resolved.stdout or "").strip()
            and not (resolved.stderr or "").strip()
        ):
            symbolic = _run_git(repo, ["symbolic-ref", "--quiet", "HEAD"])
            if symbolic.returncode == 0 and (symbolic.stdout or "").strip():
                return ()
            detail = (
                symbolic.stderr.strip()
                or symbolic.stdout.strip()
                or f"exit {symbolic.returncode}"
            )
            raise RuntimeError(f"git could not prove HEAD is unborn: {detail}")
        detail = (
            resolved.stderr.strip()
            or resolved.stdout.strip()
            or f"exit {resolved.returncode}"
        )
        raise RuntimeError(f"git could not resolve HEAD: {detail}")

    head_oid = (resolved.stdout or "").strip()
    head_commit = _run_git(repo, ["cat-file", "commit", head_oid])
    if head_commit.returncode != 0:
        detail = (
            head_commit.stderr.strip()
            or head_commit.stdout.strip()
            or f"exit {head_commit.returncode}"
        )
        raise RuntimeError(f"git could not read HEAD commit {head_oid}: {detail}")

    headers = (head_commit.stdout or "").partition("\n\n")[0].splitlines()
    first_parent = next(
        (line.removeprefix("parent ") for line in headers if line.startswith("parent ")),
        None,
    )
    by_ref = {"HEAD": head_oid}
    if first_parent is not None:
        by_ref["HEAD~1"] = first_parent
    return tuple((ref, by_ref[ref]) for ref in refs if ref in by_ref)


def _head_tracks_tests(repo: pathlib.Path, refs: Sequence[str] = _TESTS_BASELINE_REFS) -> bool:
    """Whether the committed history already carries a ``tests/`` directory.

    Distinguishes "this repository has no test suite" (out of scope for the
    gate) from "this candidate deleted the test suite" (a hard block). A
    repository with no commits at all answers False. ``refs`` is the caller's
    phase baseline — see above; it defaults to the post-commit pair, which is the
    conservative direction for a caller that does not say.
    """
    for ref, oid in _baseline_commit_oids(repo, refs):
        listed = _run_git(repo, ["ls-tree", "-r", "--name-only", oid, "--", "tests"])
        if listed.returncode != 0:
            detail = (
                listed.stderr.strip()
                or listed.stdout.strip()
                or f"exit {listed.returncode}"
            )
            raise RuntimeError(
                f"git could not read tests/ from baseline {ref} ({oid}): {detail}"
            )
        if (listed.stdout or "").strip():
            return True
    return False


def _apply_diff(worktree: pathlib.Path, diff_text: "str | bytes") -> None:
    # Accepts bytes so the candidate capture reaches `git apply` undecoded —
    # see ``binary_stdout`` on `_run_git` for why the round-trip must not
    # pass through UTF-8.
    #
    # `--unidiff-zero`: the capture's flag tail pins away every operator config
    # that reshapes diff CONTENT, but hunk WIDTH still leaks through — a user
    # `diff.context=0` (or `GIT_DIFF_OPTS=--unified=0` in the environment)
    # makes `git diff` emit zero-context hunks, which `git apply` REJECTS by
    # default, hard-blocking an ordinary textual candidate before any test
    # runs. The flag accepts zero-context hunks and is a no-op for hunks that
    # carry context, so it covers both the config and the env route without
    # scrubbing either.
    if not diff_text.strip():
        return
    proc = _run_git(
        worktree,
        # `-c core.autocrlf=false -c core.eol=lf`: the candidate capture is
        # byte-exact (`--binary`, no textconv), so the apply must not re-run
        # end-of-line conversion either. On a Windows runner (`core.autocrlf=true`
        # by default) an LF payload applied against a CRLF-converted checkout
        # otherwise mangles every line ending, breaking the byte-faithful
        # guarantee this whole capture exists to hold. Where `.gitattributes`
        # names a line ending (this repository's `* text=auto eol=lf`), the
        # attribute decides and agrees; elsewhere this override is authoritative.
        ["-c", "core.autocrlf=false", "-c", "core.eol=lf",
         "apply", "--whitespace=nowarn", "--binary", "--unidiff-zero"],
        input_text=diff_text,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git apply failed")


def _copy_untracked(repo_dir: pathlib.Path, worktree: pathlib.Path) -> None:
    # The NAMES arrive as bytes and are decoded with the filesystem's own codec
    # (surrogateescape on POSIX), not utf-8/replace: a filename carrying a raw
    # non-UTF-8 byte would otherwise become a U+FFFD name that no longer exists on
    # disk, `is_file()` would answer False, and the file would drop out of the
    # candidate silently — an inexact candidate with no assembly failure raised.
    listed = _run_git(
        repo_dir, ["ls-files", "--others", "--exclude-standard", "-z"], binary_stdout=True
    )
    if listed.returncode != 0:
        raise RuntimeError(listed.stderr.strip() or "git ls-files failed")
    for rel in [os.fsdecode(part) for part in (listed.stdout or b"").split(b"\0") if part]:
        src = (repo_dir / rel).resolve()
        dst = (worktree / rel).resolve()
        try:
            dst.relative_to(worktree.resolve())
            src.relative_to(repo_dir.resolve())
        except ValueError as exc:
            raise RuntimeError(f"Unsafe untracked path: {rel}") from exc
        if not src.is_file():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _shared_qa_caches(source=None) -> dict:
    """The package cache and browser folder every gate run shares instead of filling its own tree.

    The host's own ``UV_CACHE_DIR`` / ``PLAYWRIGHT_BROWSERS_PATH`` when it names an existing directory
    (Playwright's ``0``, its bundled browsers, passes through as it is), else the data root's
    ``package-downloads/uv`` and ``playwright-browsers`` (PERSISTENCE). Nothing is created here: uv and
    Playwright make the folder on first use."""
    from ouroboros.config import resolve_data_dir
    from ouroboros.workspace_preflight import package_downloads_root

    source, data = os.environ if source is None else source, resolve_data_dir()
    fallbacks = {"UV_CACHE_DIR": package_downloads_root(data) / "uv",
                 "PLAYWRIGHT_BROWSERS_PATH": data / "playwright-browsers"}
    chosen = {}
    for key, fallback in fallbacks.items():
        value = str(source.get(key) or "").strip()
        bundled = key == "PLAYWRIGHT_BROWSERS_PATH" and value == "0"
        chosen[key] = value if bundled or (value and os.path.isdir(value)) else str(fallback)
    return chosen


def _preflight_env(temp_root: pathlib.Path, repo_worktree: pathlib.Path, *, create=True, cwd=None,
                   workers: Optional[int] = None, node: Optional[str] = None) -> dict:
    from ouroboros.test_environment import (
        DIAGNOSTIC_OUTPUT_KEYS, isolated_environment, retain_diagnostic_outputs, without_launch_descriptors,
    )
    from ouroboros.preflight_node import node_environment
    from ouroboros.test_parallelism import NESTED_WORKERS_ENV

    user_base = preflight_packages.user_base(temp_root)
    temp_root = pathlib.Path(temp_root).resolve(strict=False)
    # The scrub drops settings keys (`test_environment.settings_keys`), secret suffixes,
    # `NODE_OPTIONS`, `VIRTUAL_ENV`, `PLAYWRIGHT_NODEJS_PATH`, OUROBOROS_/GH_/GIT_/PYTEST_/PYTHON/UV_/PIP_
    # prefixes and launch descriptors; writable paths are re-rooted under `temp_root`, except the shared
    # package cache and browser folder (`_shared_qa_caches`).
    env = node_environment(without_launch_descriptors(isolated_environment(  # ``node``: the one the gate's lane ran
        temp_root, repo_worktree, create=create, keep=DIAGNOSTIC_OUTPUT_KEYS)), node)
    env.update(_shared_qa_caches())
    # PREPENDED, so `-p ouroboros_preflight_probe` resolves to the gate's own
    # worker-count plugin and not to anything the candidate tree or the
    # operator's PYTHONPATH happens to shadow it with.
    env["PYTHONPATH"] = str(probe_dir(temp_root))
    if user_base:  # a verified copy of the managed packages, read as Python reads them: the user site (empty is unset,
        env.update(PYTHONUSERBASE=user_base, PYTHONNOUSERSITE="")  # named: tests/conftest.py refills what is absent)
    # Re-injected AFTER the scrub, so `-n auto` resolves to a count this process
    # chose rather than one the operator environment happened to carry. Inert for
    # the serial/legacy passes, which pass no `-n` at all.
    env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = str(allocated_worker_count(temp_root) if workers is None else workers)
    env[NESTED_WORKERS_ENV] = env["PYTEST_XDIST_AUTO_NUM_WORKERS"]
    from ouroboros.test_evidence import DURATIONS_POINTER, EVIDENCE_ENV, EVIDENCE_POINTER, TEST_DURATIONS_ENV
    pointer = temp_root / EVIDENCE_POINTER
    evidence = pointer.read_text(encoding="utf-8").strip() if create and pointer.is_file() else str(temp_root / "evidence")
    env.update({"OUROBOROS_TEST_TEMP_ROOT": str(temp_root), EVIDENCE_ENV: evidence})
    # The gate's child must know the REAL data folder (#6668 defect 5): the scrub above points
    # ``OUROBOROS_DATA_DIR`` and ``HOME`` at scratch and drops any inherited ``OUROBOROS_TEST_LIVE_DATA_ROOT``,
    # so the child's pytest write guard (``assert_test_data_path``) would protect a temporary folder instead.
    # The inherited value wins when this gate itself runs under a session that already named the real
    # folder (a test's pytest); otherwise the host's own data root is the real one.
    from ouroboros.config import resolve_data_dir
    env["OUROBOROS_TEST_LIVE_DATA_ROOT"] = (
        str(os.environ.get("OUROBOROS_TEST_LIVE_DATA_ROOT") or "").strip() or str(resolve_data_dir()))
    durations = temp_root / DURATIONS_POINTER  # the install's table (`_durations_target`): read and brought up to date
    if create and durations.is_file():
        env[TEST_DURATIONS_ENV] = durations.read_text(encoding="utf-8").strip()
    if create:
        retain_diagnostic_outputs(temp_root, env, cwd=cwd or repo_worktree)
    env.setdefault("OUROBOROS_UI_EVIDENCE_DIR", str(pathlib.Path(evidence) / "ui"))
    return env


# (import name, distribution name, minimum version) for the plugins the parallel
# pass cannot work without. Kept in step with pyproject.toml.
_REQUIRED_PREFLIGHT_PLUGINS = (
    ("xdist", "pytest-xdist", (3, 5)),
    ("pytest_timeout", "pytest-timeout", (2, 1)),
)

# Runs in the passes' environment (`_verify_preflight_plugins`) from a non-candidate
# directory, which it takes off its import path before it imports anything startup
# did not already load; `sys.argv[1]` carries the spec above as JSON and stdout
# carries the problem list as JSON. Kept stdlib-only and free of
# f-strings/interpolation so nothing candidate-controlled can reach it.
_PLUGIN_PROBE_SOURCE = """
import os, sys
sys.path[:] = [entry for entry in sys.path if os.path.abspath(entry) != os.getcwd()]
import importlib, json
try:
    from importlib import metadata as md
except Exception:
    md = None
problems = []
for module, dist, minimum in json.loads(sys.argv[1]):
    try:
        importlib.import_module(module)
    except Exception as exc:
        problems.append("%s: %s is not importable (%s: %s)" % (dist, module, type(exc).__name__, exc))
        continue
    version = ""
    if md is not None:
        try:
            version = md.version(dist)
        except Exception:
            version = ""
    if not version:
        continue
    found = []
    for part in (version.split(".") + ["0"] * len(minimum))[:len(minimum)]:
        digits = ""
        for ch in part:
            if not ch.isdigit():
                break
            digits += ch
        found.append(int(digits or 0))
    if found < list(minimum):
        problems.append("%s %s is older than the required %s" % (
            dist, version, ".".join(str(p) for p in minimum)))
print(json.dumps(problems))
"""


def _probe_plugins(
    agent_python: str,
    probe_root: pathlib.Path,
    *,
    env: dict,
    spec: Optional[Sequence[tuple]] = None,
) -> list[str]:
    """One plugin probe run with ``env`` as its whole environment. Returns the problem list; empty means all present.

    ``spec`` is resolved at CALL time rather than bound as a default argument, so
    the required-plugin table stays one substitutable module attribute.
    """
    if spec is None:
        spec = _REQUIRED_PREFLIGHT_PLUGINS
    payload = json.dumps([[module, dist, list(minimum)] for module, dist, minimum in spec])
    argv = [agent_python, "-c", _PLUGIN_PROBE_SOURCE, payload]
    try:
        proc = subprocess.run(
            argv, cwd=str(probe_root), env=env, capture_output=True, text=True, timeout=60
        )
    except FileNotFoundError:
        # The caller already renders a precise "no such interpreter" message.
        raise
    except (subprocess.SubprocessError, OSError) as exc:
        return [f"could not probe {agent_python} for the preflight plugins: {exc}"]
    if proc.returncode != 0:
        detail = ((proc.stderr or "") + (proc.stdout or "")).strip()
        return [f"{agent_python} could not run the plugin probe: {detail}"]
    try:
        problems = json.loads((proc.stdout or "").strip() or "[]")
    except ValueError:
        return [f"unreadable plugin probe output from {agent_python}"]
    return [str(problem) for problem in problems]


def _verify_preflight_plugins(agent_python: str, probe_root: pathlib.Path) -> list[str]:
    """Prove the SELECTED interpreter really carries the parallel-pass plugins.

    Independent of the candidate on purpose. Inferring "the plugins are there"
    from the candidate's own pytest accepting ``-n``/``--dist``/``--timeout`` is
    not a check: a conftest can declare those exact option names with
    ``pytest_addoption`` and ignore them, so with xdist or pytest-timeout absent
    the nominal parallel lane would run serially, exit 0, and return green while
    proving nothing.

    The candidate-controlled import surface is the working directory, so the
    probe runs from ``probe_root``, the gate's own temp root: a directory apart
    from the diff-applied tree beneath it, which it takes off its import path.
    It runs before any candidate test, usually before the worktree exists; a
    held proof that no longer holds (``RunPackages.settle``) asks it once the
    candidate is assembled, still before the warm and the passes. No candidate
    conftest, sitecustomize or plugin can run before the answer is known.

    It imports each plugin once, as the passes will: in their own environment
    (``_preflight_env``), which reads no operator PYTHONPATH, only the gate's
    probe folder, and no user site but a gate's verified copy of the managed
    packages (``preflight_packages.user_base``). A plugin that only the operator's
    environment reaches is one no pass can load, so it is reported missing.

    Returns the list of problems; an empty list means verified.
    """
    env = _preflight_env(probe_root, probe_root / "repo", create=False, workers=1)  # no pass starts: no admission read
    return _probe_plugins(agent_python, probe_root, env=env)


def _unbounded(selection, pytest_args) -> bool:
    """What the owner's time limit for a selected run leaves alone: the whole default suite (a selection says so itself;
    without one, a run with no argv of its caller's) and an official update's resolution, which no repeat gets past it."""
    return selection.tier == "full" or getattr(selection, "official", False) if selection is not None else pytest_args is None


def _resolve_preflight_timeout(timeout: Optional[int] = None, *, unbounded: bool = False) -> Optional[int]:
    """The total budget, in seconds, of the lanes that decide a run (Node, the passes and what is asked again); None,
    the default, is no budget.

    How long a suite or a selection of it honestly takes is this install's to find: a constant below it makes every
    proof on a slow computer red, whatever the change did (owner 5A for the full suite; #2110 and a four-core server
    for a selection). A run therefore ends by its tests' own 300 s bound, the containment proof and the owner's Stop,
    and records how long it took. A bounded run (a selected tier, an explicit pytest argv) takes the env override
    (`OUROBOROS_PREFLIGHT_TIMEOUT_SEC`, one SSOT across callers), then the caller's own; an ``unbounded`` one only the
    latter. The residual: nothing bounds a run's collection or its bytecode warm, so a candidate whose test import
    blocks holds the gate until Stop."""
    raw = None if unbounded else os.environ.get("OUROBOROS_PREFLIGHT_TIMEOUT_SEC")
    if raw:
        try:
            parsed = int(float(raw))
            if parsed > 0:
                return parsed
        except (TypeError, ValueError, OverflowError):
            pass
    return timeout


def _terminate_preflight_tree(proc: "subprocess.Popen", temp_root: pathlib.Path) -> None:
    """Reap pytest and its WHOLE tree on timeout/crash.

    ``killpg`` alone reaps only pytest's own process group; descendants that
    started their own session/group (Ouroboros spawns servers/browsers/extension
    children with new sessions) or double-forked to init survive it. So collect
    the live descendant PIDs and their group ids FIRST (the ``pgrep -P`` chain
    breaks once pytest dies and children reparent), then kill pytest's group, the
    recursive PID tree and each captured escapee group. The caller's existing
    ProcessContainer then reaps detached/reparented members by its unique token
    or Windows job, and reports any unconfirmed cleanup. A path substring is
    not process ownership. Platform-specific operations stay in platform_layer.
    """
    from ouroboros.platform_layer import (
        IS_WINDOWS,
        collect_descendant_pids,
        kill_pid_tree,
        kill_process_group_id,
        kill_process_tree,
        process_group_id,
    )

    pid = getattr(proc, "pid", 0) or 0
    descendant_pgids: set[int] = set()
    if pid and not IS_WINDOWS:
        for dpid in collect_descendant_pids(pid):
            gid = process_group_id(dpid)
            if gid and gid != pid:
                descendant_pgids.add(gid)
    try:
        kill_process_tree(proc)
    except Exception:
        pass
    if pid:
        try:
            kill_pid_tree(pid)
        except Exception:
            pass
    for gid in descendant_pgids:
        kill_process_group_id(gid)


def _partial_stream_text(chunk) -> str:
    """Decode one `TimeoutExpired.output`/`.stderr` payload.

    `Popen.communicate` joins the RAW partial reads into the exception before it
    ever applies the text-mode decoding, so these attributes are bytes even when
    the process was opened with ``text=True``. Both forms are accepted rather
    than assumed, because the whole point of reading them is that this is the
    path where nothing else survived.
    """
    if not chunk:
        return ""
    return chunk.decode("utf-8", "replace") if isinstance(chunk, bytes) else str(chunk)


def _controller_diagnostics(output_root) -> str:
    """Keep the xdist crash label and the timeout line's display independent of a long preview."""
    patterns = (*_WORKER_CRASH_PATTERNS, _TIMEOUT_CALLBACK_LINE)
    found = {}
    for name in ("stdout.bin", "stderr.bin"):
        with (pathlib.Path(output_root) / name).open("rb") as stream:
            start = True
            while chunk := stream.readline(8192):
                if start:
                    text = _strip_decoration(chunk.decode("utf-8", "replace"))
                    for index, pattern in enumerate(patterns):
                        if index not in found and pattern.search(text):
                            found[index] = text
                start = chunk.endswith(b"\n")
    return "\n".join(found.values()) + ("\n" if found else "")


def _execute_lane(argv: Sequence[str], worktree: pathlib.Path, temp_root: pathlib.Path, timeout: Optional[float],
                  lane: str, node: Optional[str] = None, *, env: Optional[dict] = None, cwd: Optional[pathlib.Path] = None):
    """Run ONE contained lane of the gate (a pytest pass, the bytecode warm, the web tests) in the prepared worktree,
    or in ``cwd`` under it with the lane's own ``env``.

    ``timeout`` is the caller's exact remaining share of the TOTAL budget and stays a float — rounding it up
    would let the last lane outlive the total; None when the run has no total budget.

    Returns a ``CapturedPass``: ``(returncode, combined_output, containment_error)`` plus the lane's own
    diagnostic errors, container token, peak memory and memory stop. ``returncode is None`` means the lane
    exhausted its slice of the budget and its whole process tree was reaped; its output is whatever the child
    had flushed before the kill, the only evidence of WHICH test was running.

    A NON-EMPTY ``containment_error`` is a hard block the caller must not accept as green, whatever the return
    code says: the container's post-lane SCAN found a process the lane spawned still alive, or could not
    determine whether one is (which counts the same), so a green lane may be sitting on top of a live tree
    that survives into the next lane and past teardown. The reap therefore happens before the return rather
    than in the `finally` below, which cannot alter an already-computed tuple; only the handle release stays
    unconditional. A memory stop (``overload_stop``) blocks as hard and is said apart: it alone leaves nothing
    alive to keep the tree for. The lane's tree asks for background priority (``background=True``).
    """
    from ouroboros.process_containment import ProcessContainer

    from ouroboros.preflight_inventory import lane_teardown, note_lane_process
    from ouroboros.test_evidence import CapturedPass, FileOutput

    argv = list(argv)
    container = ProcessContainer(lifeline=True, overload=True)
    output = FileOutput(temp_root, lane)
    proc = None
    try:
        env = _preflight_env(temp_root, worktree, node=node) if env is None else env
        proc = container.spawn(argv, background=True, cwd=str(cwd or worktree), env=env,
                               stdout=output.stdout, stderr=output.stderr)
        try:
            returncode: Optional[int] = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _terminate_preflight_tree(proc, temp_root)
            returncode = None
        # Regular files do not wait for a detached child's pipe EOF. Reap even
        # after green, before reading or releasing anything the lane wrote.
        reap_error = container.reap()
        unproven, stop = lane_teardown(container, proc, reap_error, lane)
        preview = output.finish(returncode=returncode, containment_error=unproven, argv=argv,
                                **({"overload_stop": str(stop)} if stop else {}))
        if lane == "pytest":
            try:
                preview = _controller_diagnostics(output.root) + preview
            except OSError as exc:
                output.failed("controller diagnostics", exc)
        return CapturedPass(returncode, preview, unproven, output.errors, container.token, container.peak_rss_bytes, stop)
    except BaseException as exc:
        if proc is not None and proc.poll() is None:
            _terminate_preflight_tree(proc, temp_root)
        note_lane_process(exc, container, proc, lane)
        raise
    finally:
        if proc is not None and proc.poll() is None:
            _terminate_preflight_tree(proc, temp_root)
        container.reap()
        container.close()
        output.close()


def _execute_pytest_pass(
    agent_python: str,
    worktree: pathlib.Path,
    temp_root: pathlib.Path,
    args: Sequence[str],
    timeout: Optional[float],
    node: Optional[str] = None,
) -> tuple[Optional[int], str, str]:
    """Run ONE pytest invocation in the prepared worktree: ``_execute_lane`` with pytest's argv (a selected scope
    travels in its inventory plugin, not on the command line) and the controller's diagnostics ahead of the
    output. Both passes carry the same 300 s per-test timeout; a kill of the whole pass budget leaves the
    flushed output as the only evidence of which test was running. ``node``: the Node the gate's lane ran, so a
    test's own ``node`` children run it too (none: one named without running it, ``preflight_node``)."""
    from ouroboros.preflight_inventory import launch_args

    argv = [agent_python, "-m", "pytest", *launch_args(args)]
    return _execute_lane(argv, worktree, temp_root, timeout, "pytest", node)

_SOURCE_INDEX_BLOCK = "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_SOURCE_INDEX (hard block): "


def _capture_source_index_tree(
    repo: pathlib.Path,
    max_output: int,
) -> tuple[str | None, str | None]:
    """Return a merged index tree, or ``None`` only for proven unmerged entries."""
    try:
        source_index = _run_git(repo, ["write-tree"])
    except (subprocess.SubprocessError, OSError) as exc:
        return None, _diagnosis(
            _SOURCE_INDEX_BLOCK + "the source index could not be snapshotted",
            "The disposable preflight cannot reproduce an unreadable source index, "
            "so no test pass was run. Repair the Git/filesystem error shown below.",
            str(exc),
            max_output,
        )
    if source_index.returncode == 0:
        return str(source_index.stdout).strip(), None
    try:
        unmerged = _run_git(repo, ["ls-files", "-u"])
    except (subprocess.SubprocessError, OSError) as exc:
        return None, _diagnosis(
            _SOURCE_INDEX_BLOCK + "the failed source index could not be classified",
            "The preflight may preserve live resolution semantics only for a proven "
            "unmerged index. No test pass was run.",
            str(exc),
            max_output,
        )
    if unmerged.returncode == 0 and str(unmerged.stdout).strip():
        return None, None
    return None, _diagnosis(
        _SOURCE_INDEX_BLOCK + "the source index could not be snapshotted",
        "The source `git write-tree` failed without real unmerged entries. "
        "The disposable preflight cannot reproduce the staged candidate, so no "
        "test pass was run. Repair the index error shown below.",
        str(source_index.stderr).strip() or "git write-tree failed",
        max_output,
    )


def _install_source_index_tree(
    worktree: pathlib.Path,
    source_index_tree: str,
    max_output: int,
) -> str | None:
    """Install and verify the immutable source index without updating files.

    A Git call that raised and one that exited nonzero are the same typed block.
    """
    try:
        read_tree = _run_git(worktree, ["read-tree", source_index_tree])
        failure = None if read_tree.returncode == 0 else read_tree.stderr.strip() or "git read-tree failed"
    except (subprocess.SubprocessError, OSError) as exc:
        failure = str(exc)  # may be empty: an exception is a block whatever its message
    if failure is not None:
        return _diagnosis(
            _SOURCE_INDEX_BLOCK + "the source index tree could not be installed",
            "The disposable index must exactly reproduce the source index before "
            "tests run. No candidate test pass was started.",
            failure,
            max_output,
        )
    try:
        projected_index = _run_git(worktree, ["write-tree"])
    except (subprocess.SubprocessError, OSError) as exc:
        problem, detail = "the disposable index could not be verified", str(exc)
    else:
        if projected_index.returncode == 0 and str(projected_index.stdout).strip() == source_index_tree:
            return None
        problem = "the disposable index does not match the source index tree"
        detail = projected_index.stderr.strip() or (
            f"expected {source_index_tree}, got {str(projected_index.stdout).strip() or '<empty>'}"
        )
    return _diagnosis(
        _SOURCE_INDEX_BLOCK + problem,
        "The source and disposable indexes must have identical `write-tree` "
        "identities before tests run. No candidate test pass was started.",
        detail,
        max_output,
    )


def _with_retention_notice(verdict: str, unproven: str, worktree: pathlib.Path, max_output: int) -> str:
    """Name the kept tree (``worktree.parent``) right after the verdict's header.

    Ahead of any bounded body, which is what yields when the budget is tight —
    the priority ``_diagnosis`` keeps — and never past ``max_output``."""
    if not unproven:
        return verdict
    header, _, rest = verdict.partition("\n")
    notice = (
        f"RETAINED (not deleted): {worktree.parent}, with the git worktree registration of "
        f"{worktree}, because processes of this run were not proven gone; remove both "
        f"(`git worktree remove --force {worktree}`) only once they are."
    )
    return "\n".join(part for part in (header, notice, rest) if part)[:max_output]


def _warm_bytecode(agent_python, worktree, temp_root, evidence, timeout, files=()):
    """The gate's warm before its passes (ouroboros/test_bytecode.py): one contained root compiles the candidate
    and collects its tests, or a selection's modules, in as many shards as the gate admitted workers; its facts
    join the run's lanes. Returns its ``CapturedPass``, for ``Lanes.warm`` to say what blocks: never a warm that
    failed or ran out of ``timeout`` (what the run's budget still held, None for none; the passes are charged
    nothing for it), which leaves the passes cold, recorded as such."""
    from ouroboros.test_bytecode import command

    files_from = None
    if files:
        files_from = probe_dir(temp_root) / "warm-files.txt"
        files_from.write_text("\n".join(files) + "\n", encoding="utf-8")
    argv = command(agent_python, worktree, workers=allocated_worker_count(temp_root), files_from=files_from)
    started = time.monotonic()
    returncode, preview, unproven = result = _execute_lane(argv, worktree, temp_root, timeout, "warm")
    facts = next((line.removeprefix("WARM_BYTECODE ").strip() for line in preview.splitlines()
                  if line.startswith("WARM_BYTECODE ")), "")
    record_lane(evidence, "warm", result, returncode=returncode, containment_error=unproven,
                seconds=round(time.monotonic() - started, 1), facts=json.loads(facts) if facts else None)
    return result


def _durations_target(ctx) -> Optional[pathlib.Path]:
    """The install's durations table for a caller with a canonical data root (the receipts' root); None otherwise."""
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.test_evidence import durations_path

    root = canonical_data_root(ctx)
    return durations_path(root) if root is not None else None


def _ready_interpreter(passes, agent_python, temp_root, ctx, evidence, repo, lock, *, max_output) -> tuple[dict, str]:
    """``(the run's managed packages, "")`` once their copy is verified and, for a parallel pass, its plugins are proven
    importable with it; ``({}, the block)`` otherwise. Before ANY candidate code runs."""
    packages, blocked = preflight_packages.prepare(agent_python, temp_root, ctx, evidence, repo, lock, max_output)
    if blocked or not any(spec.parallel for spec in passes):
        return packages, blocked
    if problems := _verify_preflight_plugins(agent_python, temp_root):
        evidence["block_cause"] = "plugin_missing"
        return {}, _diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_PLUGIN_MISSING (hard block): "
            "interpreter verification",
            _plugin_missing_remediation(agent_python),
            "\n".join(problems), max_output,
        )
    return packages, ""


def _add_hermetic_worktree(repo, worktree, timeout: Optional[float] = None) -> tuple[int, str, str]:
    """``git worktree add --detach worktree HEAD`` (HEAD's LF bytes on Windows too, paired with ``_apply_diff``) as a
    tracked process group: ``(returncode, stderr, unproven)``. No limit by default: a loaded computer took over five
    minutes for these files, and a refusal there would blame the change for the disk; Stop ends the tracked group.
    ``retire_tracked``'s measurement decides ``unproven``,
    never the returncode's sign: an add that exited by itself but whose whole tree that measurement did not find gone
    is ``unproven`` exactly like one that timed out or died by a signal (``subprocess.run``'s own kill reaches the
    parent only), and nothing is removed under it.
    The C locale keeps the add's own lock reason reading ``initializing``, which the release recognises. A top-level
    gate's owner marker says ``materializing`` before Git starts and until this measurement proves its end, so a
    sweep after the owner died keeps the whole container meanwhile; no marker written, no Git started."""
    from ouroboros.git_observation import host_git_env
    from ouroboros.platform_layer import subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell_process import (
        CommandAdmissionClosed, _kill_process_group, contained_popen, retire_tracked, tracked_start)
    from ouroboros.test_evidence import stamp_preflight_owner

    argv = ["git", "-c", "core.autocrlf=false", "-c", "core.eol=lf", "worktree", "add", "--detach", str(worktree), "HEAD"]
    container = worktree.parent.parent
    try:
        stamp_preflight_owner(container, repo=repo, materializing=True)
    except (OSError, ValueError, TypeError) as exc:
        return 127, f"git worktree add did not start: its owner marker could not be written: {exc}", ""
    try:
        with tracked_start() as publish:
            proc = publish(contained_popen(subprocess.Popen, argv, cwd=str(repo), env=host_git_env(),
                                           stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                           **subprocess_new_group_kwargs()))
    except (OSError, CommandAdmissionClosed) as exc:
        with contextlib.suppress(OSError, ValueError, TypeError):  # no child; a failed clear only holds the container
            stamp_preflight_owner(container, materializing=False)
        return 127, f"git worktree add did not start: {exc}", ""
    rc, error, stop_by = None, "", None
    try:
        _out, raw = proc.communicate(timeout=timeout)
        rc, error = int(proc.returncode), (raw or b"").decode("utf-8", "replace").strip()
    except subprocess.TimeoutExpired:
        error = f"git worktree add exceeded {timeout:g}s"
    finally:
        if rc is None:
            stop_by = time.monotonic() + 10
            requested = _kill_process_group(proc, deadline=stop_by)
            if error:
                error += "; termination requested" if requested is True else "; termination request unconfirmed"
            with contextlib.suppress(subprocess.TimeoutExpired, OSError, ValueError):
                proc.communicate(timeout=seconds_left(stop_by))
        settled = retire_tracked(proc, deadline=stop_by)
    if settled:  # only this measurement ends ``materializing``; a failed clear leaves the container held, not removed
        with contextlib.suppress(OSError, ValueError, TypeError):
            stamp_preflight_owner(container, materializing=False)
    unproven = "" if settled else "git worktree add's process tree was not proven gone"
    if rc is not None and rc >= 0:
        return rc, error, unproven
    return 124 if rc is None else rc, error or f"git worktree add ended by signal {-rc}", unproven


def _release_hermetic_tree(repo, temp_root, worktree, worktree_added: bool, unproven: str) -> tuple[str, bool] | None:
    """Delete the disposable tree, unless a contained lane left its teardown unproven.

    ``worktree_added`` means a ``worktree add`` was attempted, so Git may list this exact path whatever the add
    returned (``remove_worktree_registration`` asks Git; a path it does not list costs nothing).
    ``unproven`` is armed before each contained lane starts and cleared only by
    that lane's own proven reap, returned or carried by its exception, so a lane
    that RAISED without proof keeps the tree exactly like one whose container
    reported a live or undeterminable leftover: a surviving process never loses
    the worktree it runs in, and the source repository keeps the registration
    for whoever proves those processes gone.
    The marker is the enclosing layers' retention protocol; this decision does
    not depend on the marker write succeeding. A marker beneath the proven root
    keeps its own folder and everything else goes (``retained_folders``), the
    worktree's registration with it unless the marker sits in that worktree.
    Once its writers are gone, allow ``remove_worktree_registration`` to override
    a Git-listed ``initializing`` lock on this owned worktree.
    Return ``(why, marker_published)`` when retaining the whole tree, otherwise None."""
    from ouroboros.test_environment import release_except_retained, retain_tree, retained_folders
    from ouroboros.test_evidence import remove_scratch_tree
    kept = {} if unproven else retained_folders(temp_root)
    if unproven or temp_root in kept:
        why = f"hermetic preflight: {unproven or 'retention marker or unreadable subtree'}"
        return why, retain_tree(temp_root, why)
    if worktree_added and worktree not in kept:
        from ouroboros.worktree_removal import remove_worktree_registration
        if removal := remove_worktree_registration(repo, worktree, override_initializing=True):
            why = f"git worktree removal failed: {removal}"
            return why, retain_tree(temp_root, why)
    if kept:
        release_except_retained(temp_root, kept, remove_scratch_tree)
    else:
        remove_scratch_tree(temp_root)
    return None


def _assemble_live_source(repo, worktree, evidence):
    """Apply the admitted live projection and retain the actual tested recipe once.

    Source evidence is exported AFTER the disposable index/files agree with their
    respective source projections. Exporting twice paid twice and left ambiguous
    earlier inputs if the second export only partly completed.
    """
    from ouroboros.test_evidence import describe_gaps, source_evidence, write_record

    combined = _run_git(repo, ["diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
                             "--src-prefix=a/", "--dst-prefix=b/", "HEAD"], binary_stdout=True)
    if combined.returncode != 0:
        raise RuntimeError(combined.stderr.strip() or "git diff HEAD failed")
    _apply_diff(worktree, combined.stdout or b"")
    _copy_untracked(repo, worktree)
    try:
        source = source_evidence(worktree, evidence["path"] / "source")
        if source.get("gaps"):
            # A proof covers its whole recorded candidate: a gap makes this run ineligible.
            raise RuntimeError("untracked inputs not recorded: " + describe_gaps(source["gaps"]))
        source["source_repository"] = str(repo)
        write_record(evidence["path"] / "source" / "source.json", source)
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        evidence["retain_reason"] = f"candidate evidence incomplete: {exc}"
        from ouroboros.test_evidence import diagnostics_incomplete
        diagnostics_incomplete(str(exc))  # Preserve an enclosing disposable Git owner too.
        raise


def _missing_tests_tree(repo: pathlib.Path, phase: str, max_output: int) -> Optional[str]:
    """No `tests/` in the candidate: out of scope (None) when the baseline never had one, a hard block when it did.

    Git does not track empty directories, so staging the removal of every test file removes `tests/` with
    them. An early return here once skipped the passes entirely, so the all-passes-empty hard block never
    ran and the change that deleted the gate sailed through it.
    """
    baseline_refs = _baseline_refs(phase)
    try:
        baseline_tracks_tests = _head_tracks_tests(repo, baseline_refs)
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        return _diagnosis(
            "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_TESTS_BASELINE_UNREADABLE (hard block): "
            f"could not read {' or '.join(baseline_refs)}",
            "The working tree just lost its tests/ directory and git could not read "
            "one of the baseline refs well enough to say whether that loss is real. "
            "Treating an unreadable ref as 'never tracked tests' would let this "
            "candidate through the gate it exists to trip. This is not a test failure.",
            str(exc), max_output,
        )
    if baseline_tracks_tests:
        return (
            "⚠️ PRE_PUSH_TEST_ERROR: the candidate change removes the entire tests/ tree "
            f"that {' or '.join(baseline_refs)} carries. The preflight cannot verify "
            "a change that deletes its own gate — restore tests/ (git does not track empty "
            "directories, so deleting every test file deletes the directory with them)."
        )
    return None


def _parallelism_lost(spec, probe_module, temp_root, max_output) -> Optional[str]:
    """The block of a nominally parallel pass that ran on fewer xdist workers than its admitted budget requires."""
    if not spec.parallel or probe_module not in spec.args:
        return None
    observed = observed_worker_ids(temp_root)
    required = min(MIN_PREFLIGHT_WORKERS, allocated_worker_count(temp_root))
    if len(observed) >= required:
        return None
    return _diagnosis(
        "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_PARALLELISM_LOST (hard block): "
        f"the {spec.label} pass ran on {len(observed)} xdist "
        f"worker(s), fewer than the {required} its admitted budget requires",
        "A pass that never ran concurrently proves nothing about the "
        "parallel-only defects this gate exists to catch, so it is not "
        "accepted as green. Check the repository's pytest configuration for "
        "an addopts entry that disables xdist, and the interpreter for a "
        "pytest-xdist that cannot start workers. Set "
        "OUROBOROS_PREFLIGHT_SERIAL=1 to take the legacy single serial pass "
        "deliberately instead of getting a silently serial one.",
        "workers observed: " + (", ".join(sorted(observed)) or "none"), max_output)


def _pass_block(spec, result, elapsed, remaining, timeout, inventory_error, in_flight,
                recorded, collected, probe_module, temp_root, agent_python, max_output):
    """The runner's order of blockers. ``pytest_exit`` is the one a red test explains (``whose.red_session``)."""
    returncode, output, unproven = result
    cause, refusal = lane_block(f"the {spec.label} pass", unproven, getattr(result, "overload_stop", None), max_output)
    if refusal:
        return cause, refusal
    if returncode is None:
        running = ", ".join(map(whose.label, in_flight[:5]))
        return "timeout", _with_timeout_excerpt(
            f"⚠️ PRE_PUSH_TEST_ERROR: pytest timed out after {remaining:.0f} seconds "
            f"in the {spec.label} pass (total budget {timeout} seconds)"
            + (f"; {len(in_flight)} test(s) were running, first {running}" if running else ""), output, max_output)
    if inventory_error and returncode in (0, _PYTEST_EXIT_NO_TESTS):
        return "inventory", f"⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_INVENTORY: {spec.label}: {inventory_error}"
    if returncode == _PYTEST_EXIT_NO_TESTS or returncode == 0 and collected == 0:
        return None, None
    if returncode == 0 and (lost := _parallelism_lost(spec, probe_module, temp_root, max_output)):
        return "parallelism", lost
    if returncode != 0:
        # Even an output budget too small to render a diagnosis must not green a red pass.
        return "pytest_exit", _classify_pass_result(
            spec.label, returncode, output, max_output, parallel=spec.parallel,
            agent_python=agent_python, elapsed=elapsed, recorded=recorded,
        ) or f"⚠️ PRE_PUSH_TEST_ERROR: {spec.label} pass, exit {returncode}, {elapsed:.0f}s"
    return None, None


def _starting_commits(repo: pathlib.Path, phase: str, base: Optional[str], ctx) -> tuple:
    """``(starts, official)``. STARTS: the commits the tested change started from, where its red tests are asked again:
    where a candidate left the serving line (``base`` once it is committed; what an earlier commit of its own broke is
    its change), else its own parent. An official update being resolved has two, the person's HEAD and the official
    version: a test red in either on this computer is not the resolution's. Whatever else a merge brings in is its
    change. What Git cannot name is left out, and a red with no starting commit stays unsettled. OFFICIAL: that second
    commit, from which the resolution's own tests are chosen; "" when Git cannot name it, None for any other run."""
    from ouroboros import body_candidate
    from ouroboros.tools.registry_guards import _authorized_managed_update_resolver

    names = ["HEAD", "MERGE_HEAD"] if phase == PRE_COMMIT_PHASE else ["HEAD^1", "HEAD^2"]
    if ordinary := ctx is None or not _authorized_managed_update_resolver(ctx):
        names = [base or (body_candidate.adoption_base(ctx) if ctx is not None and body_candidate.is_bound(ctx) else names[0])]
    found = [_run_git(repo, ["rev-parse", "--verify", "--quiet", f"{name}^{{commit}}"]) for name in names if name]
    starts = [proc.stdout.strip() if proc.returncode == 0 else "" for proc in found]
    return list(dict.fromkeys(filter(None, starts))), None if ordinary else starts[1]


def _accept_reused(ctx, evidence, phase, receipt, proof, inventory) -> None:
    """Accept the subject by an earlier run: a durable ``receipt``, or without one this process's own ``proof``."""
    from ouroboros.commit_admission import log_preflight_test_proof

    evidence.update(reuse="receipt" if receipt else "process_proof",
                    reused_from=receipt.evidence if receipt else getattr(ctx, "_preflight_previous_evidence", None))
    ctx._preflight_test_proof, ctx._preflight_test_inventory, ctx._preflight_tests_passed = proof, inventory, True
    log_preflight_test_proof(ctx, proof, reused=True, phase=phase, receipt=receipt and receipt.disclosure(),
                             empty_lanes=receipt and receipt.empty_lanes, kept=receipt and receipt.kept)


def _open_preflight_root(evidence, repo, ctx=None) -> pathlib.Path:
    """Publish the sweep's ownership proof before handing out a fresh workspace."""
    from ouroboros.install_identity import canonical_root
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.session_scratch_removal import preflight_keep_binding
    from ouroboros.test_evidence import preflight_owner_record

    owner = preflight_owner_record(repo)
    task_id = str(getattr(ctx, "task_id", "") or "") or None
    if store := canonical_data_root(ctx) or (canonical_root() if task_id is None else None):
        owner["task_keep"] = preflight_keep_binding(store, task_id)
    return gate_root(evidence=evidence, preflight_owner=(json.dumps(owner) + "\n").encode("utf-8"))


def _run_hermetic_pytest(
    repo_dir: pathlib.Path | str,
    *,
    timeout: Optional[int] = None,
    pytest_args: Optional[Sequence[str]] = None,
    max_output: int = 8000,
    phase: str = "post_commit",
    ctx=None,
    selected: bool = False, base: str | None = None, extra_tests=(), full_tests=False, test_reason="",
    evidence=None,
) -> Optional[str]:
    """Run Node and both pytest lanes in one disposable candidate checkout.

    A full run is the default; reviewed ordinary commits request ``selected`` against
    ``base`` (default HEAD before commit, HEAD~1 after) plus authored widening, an official
    update's resolution against the version it merges, whatever ``base`` says. Green
    runs mint receipts: full ones as full, selected ones only of an exact commit or of such a resolution.
    Skip/no suite returns None without proof; failures return bounded diagnostics.
    Node and the passes share one total budget (``_resolve_preflight_timeout``; the
    full suite and an official update's have none). The bytecode warm decides nothing, so it takes none of it:
    it is bounded by what the budget still held when it started. The run records
    its budget and how long it took.

    Assembly captures one hardened, raw-byte worktree-vs-HEAD diff (including
    live merge resolutions), applies it with LF preserved, and copies non-ignored
    untracked files. Untracked symlinks are dereferenced, non-files skipped.
    A merged source index is installed and verified without changing files; an
    unmerged index retains the live-resolution projection. The phase also selects
    the deleted-suite baseline: HEAD before commit, HEAD plus HEAD~1 afterwards.
    Unconfirmed teardown retains the checkout and its Git registration.
    """
    previous_proof = getattr(ctx, "_preflight_test_proof", None)
    previous_inventory = getattr(ctx, "_preflight_test_inventory", None)
    if ctx is not None:
        ctx._preflight_test_proof, ctx._preflight_tests_passed, ctx._preflight_test_inventory = None, False, None
    began = time.monotonic()
    # Check before execution: an unrenderable failure used to become an empty
    # string, which the caller reads as success. Never silently green a red run.
    if max_output <= 0:
        if evidence is not None:
            evidence["block_cause"] = "invalid_output_budget"
        return (
            f"⚠️ PRE_PUSH_TEST_ERROR: max_output must be positive (got {max_output}); "
            "refusing to run the preflight with an output budget that cannot render a "
            "failure, because an unrenderable diagnosis reads as success"
        )
    repo = pathlib.Path(repo_dir).resolve()
    if not (repo / ".git").exists():
        return None
    if not (repo / "tests").exists():
        if evidence is not None:
            evidence["block_cause"] = "tests_tree"
        return _missing_tests_tree(repo, phase, max_output)
    agent_python = os.environ.get("OUROBOROS_AGENT_PYTHON") or sys.executable or "python3"
    source_index_tree, source_index_error = _capture_source_index_tree(repo, max_output)
    if source_index_error is not None:
        if evidence is not None:
            evidence["block_cause"] = "source_index"
        return source_index_error
    temp_root = _open_preflight_root(evidence, repo, ctx)
    worktree = temp_root / "repo"
    worktree_added = False
    unproven_teardown = ""
    selection, subject, inventory, lease, lanes = None, None, {}, None, None
    try:
        from ouroboros.test_evidence import DURATIONS_POINTER, EVIDENCE_POINTER
        from ouroboros.test_parallelism import WaitStopped, reserve
        from ouroboros.tools.shell_process import turn_control_reader
        (temp_root / EVIDENCE_POINTER).write_text(str(evidence["path"]), encoding="utf-8")
        if (durations := _durations_target(ctx)) is not None:  # every session of this gate keeps it current
            (temp_root / DURATIONS_POINTER).write_text(str(durations), encoding="utf-8")
        # One reservation under the ledger's lock: the admission and this run's row, which stays leased in the
        # host ledger until the run ends, whatever the verdict. A wait for critical memory pressure comes first:
        # its dated readings on the gate's stderr, the owner's words on the progress line; Stop ends it, no verdict.
        progress = getattr(ctx, "emit_progress_fn", None) or (lambda _text: None)
        try:
            admitted, lease = reserve("hermetic gate", say=lambda text: print(
                f"PREFLIGHT_MEMORY_WAIT {text}", file=sys.stderr, flush=True),
                tell=lambda text: progress(f"Tests preflight {text}"), stop=turn_control_reader(ctx))
        except WaitStopped as stopped:
            evidence["block_cause"] = "admission_stopped"
            return f"⚠️ PRE_PUSH_TEST_ERROR: {stopped}; no tests ran"
        # Install before compiling specs: -p must name the actual nonce module.
        probe_module = install_worker_probe(temp_root, admitted)
        evidence["workers"] = recorded_admission(temp_root)
        passes = _preflight_pass_specs(pytest_args, probe_module=probe_module)  # their shape: whether plugins are owed
        # The managed packages' copy and, for a parallel pass, the plugin check come before ANY candidate code is on
        # disk, let alone imported, unless a process proof that tested packages defers them (``RunPackages``).
        baseline = base or ("HEAD" if phase == PRE_COMMIT_PHASE else "HEAD~1")
        request = {"base": baseline, "extra_tests": extra_tests, "full_tests": full_tests, "test_reason": test_reason}
        from ouroboros.commit_admission import PreflightTestProof, preflight_proof_disclosure
        starts, official = _starting_commits(repo, phase, base, ctx)
        if official is not None:  # what this installation has apart from the version it merges (``select_tests``)
            request.update({"base": official, "official": True} if official else
                           {"full_tests": True, "test_reason": "Git could not name the official version being merged"})
        proof = previous_proof if isinstance(previous_proof, PreflightTestProof) and whose.still_holds(
            preflight_proof_disclosure(ctx, previous_proof, previous=True).get("not_this_change"), starts) else None
        packages = preflight_packages.RunPackages(functools.partial(_ready_interpreter, max_output=max_output),
                                                  agent_python, temp_root, ctx, evidence, repo, baseline, proof,
                                                  max_output)
        if not packages.held and (blocked := packages.prepare(passes)):
            return blocked

        worktree_added = True  # from here Git may list this exact path, even when the add never returns
        unproven_teardown = "git worktree add did not return"  # armed like a lane: only its own answer clears it
        add_rc, add_error, unproven_teardown = _add_hermetic_worktree(repo, worktree)
        if add_rc != 0 or unproven_teardown:
            # No pass starts in a tree whose add's process tree is not proven gone: the release keeps that tree and
            # its registration, so a process that may still run there never loses the worktree it runs in.
            evidence["block_cause"] = "worktree_create"
            detail = "; ".join(part for part in (add_error if add_rc != 0 else "", unproven_teardown) if part)
            return _with_retention_notice(f"⚠️ PRE_PUSH_TEST_ERROR: could not create hermetic worktree: {detail}",
                                          unproven_teardown, worktree, max_output)

        if source_index_tree is not None:
            if (source_index_error := _install_source_index_tree(worktree, source_index_tree, max_output)) is not None:
                evidence["block_cause"] = "source_index"
                return source_index_error

        # One worktree-vs-HEAD capture includes live resolutions. A staged +
        # unstaged pair emits unmerged stubs/combined hunks that git apply can
        # reject or silently drop. Pin content-changing diff config and retain
        # raw bytes end to end (the byte/EOL contracts live in _run_git/_apply_diff).
        try:
            _assemble_live_source(repo, worktree, evidence)
        # Capture/apply timeouts and filesystem faults are assembly failures,
        # not pytest timeouts or missing interpreters from the outer handlers.
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            evidence["block_cause"] = "candidate_assembly"
            return _diagnosis(
                "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_CANDIDATE_ASSEMBLY (hard block): "
                "the candidate tree could not be assembled from the live worktree",
                "The worktree-vs-HEAD capture could not be built or applied, so "
                "there is no candidate worth testing and no pass was run. An "
                "unmerged index is NOT the cause — a merge in progress is a "
                "supported source state for this capture — so this block means "
                "the capture or apply itself failed: read the git/filesystem "
                "error in the body below. This is not a test failure.",
                str(exc), max_output,
            )
        from ouroboros.commit_admission import capture_preflight_test_subject, log_preflight_test_proof
        from ouroboros.preflight_receipts import GateReceipt
        from ouroboros.preflight_inventory import as_passes, in_parts, inventory_problem, read_inventory, selection_passes
        from ouroboros.test_bytecode import test_files
        if selected:
            from ouroboros.test_selection import select_tests
            selection = select_tests(worktree, **request)
            if pytest_args is not None:
                raise ValueError("selected scope cannot be combined with custom pytest arguments")
        if pytest_args is None:  # every pass of the gate's own recipe records what it ran, a full one too
            passes = selection_passes(selection, probe_module=probe_module, temp_root=temp_root, inventory_dir=evidence["path"])
        # The tier is known only now: a selection may have widened to the whole suite.
        timeout = evidence["budget_seconds"] = _resolve_preflight_timeout(timeout, unbounded=_unbounded(selection, pytest_args))

        describe = functools.partial(
            capture_preflight_test_subject, worktree, timeout=timeout, pytest_args=pytest_args, passes=passes,
            agent_python=agent_python, probe_module=probe_module, selection=selection)
        subject = describe(packages=packages.identity) if ctx is not None else None
        if selection is not None and ctx is not None and subject is None:
            raise ValueError("selected test subject could not be bound")
        subject, can_reuse, blocked = packages.settle(passes, subject, describe, worktree)
        if blocked:
            return blocked
        receipt = None if can_reuse else GateReceipt.prepare(ctx, subject, passes, probe_module, agent_python, temp_root, worktree)
        reused = can_reuse or receipt.covered(starts)
        if reused and (blocked := packages.drift("since the run read them")):  # its packages, read where accepted
            return blocked
        if reused:
            return _accept_reused(ctx, evidence, phase, receipt, *((previous_proof, previous_inventory) if can_reuse else (subject, None)))
        lanes = Lanes(
            evidence, worktree, temp_root, timeout, max_output,
            run_pytest=lambda spec, left, *node: _execute_pytest_pass(agent_python, worktree, temp_root, spec.args, left, *node),
            run_web=lambda left, files, **alone: run_node_tests(worktree, temp_root, left, max_output, files, **alone),
            run_git=lambda args: _run_git(worktree, args, timeout=None))
        node_result = lanes.web(getattr(selection, "node_tests", None)) or {}
        owed = None if subject is None else subject.workload[4][1] if subject.workload[4] else ()  # web tests bound
        red, said, lost = [], evidence.setdefault("said", []), None  # red lanes are asked about before anything is decided
        scope_error = node_scope_error(node_result, owed)
        if node_error := node_result.get("error") or scope_error:
            web = None if lanes.unproven or node_result.get("overload_stop") or scope_error else whose.red_session(
                node_result.get("returncode"), node_result.get("journal"))
            if web is None:
                evidence["block_cause"] = "memory_stop" if node_result.get("overload_stop") else "node"
                return _with_retention_notice(node_error, lanes.unproven, worktree, max_output)
            red.append((None, web))
            said.append(node_error)
        lanes.node = [node_result["node"]] if node_result.get("node") else []  # the passes run the lane's Node
        if warm_error := lanes.warm(functools.partial(_warm_bytecode, agent_python, worktree, temp_root, evidence),
                                    selection.files if selection is not None else ()):
            return _with_retention_notice(warm_error, lanes.unproven, worktree, max_output)
        empty_passes: list[str] = []
        timings: list[tuple[str, float]] = []
        workers: list[Optional[int]] = []  # seen in each part of the xdist pass; None: it ran no test
        # The whole suite's xdist pass goes in parts where the memory does not hold it; the proof names two passes all the same.
        whole = selection.files if selection is not None and selection.tier == "full" else (
            test_files(worktree) if selection is None and pytest_args is None else ())
        runs = in_parts(passes, whole, admitted, temp_root=temp_root, inventory_dir=evidence["path"])
        for spec in runs:
            # Do not round the remaining shared budget up.
            remaining = lanes.left()
            if remaining is not None and remaining <= 0:
                evidence["block_cause"] = "budget_before_pass"
                return (
                    f"⚠️ PRE_PUSH_TEST_ERROR: the {spec.label} pass never started — the "
                    f"total budget of {timeout} seconds was exhausted by the earlier pass(es)"
                )
            if lease is not None and not spec.parallel and not red:
                lease.hold(1)  # a one-process pass holds one slot, unless a red xdist pass may need its workers again
            # Headers report this pass, not cumulative shared-budget time.
            pass_started = time.monotonic()
            if spec.parallel:
                fresh_worker_log(temp_root)
            probed = probe_module in spec.args
            fresh = probed and fresh_results_pointer(temp_root)
            fresh_count = probed and fresh_collection(temp_root)
            # Unknown is not empty: the count refines exit 0, but its absence
            # does not alter the existing exit, inventory or worker checks.
            lane_result = lanes.pytest(spec, lambda: recorded_collection(temp_root) if fresh_count else None)
            returncode, collected = lane_result[0], evidence["lanes"][-1]["tests_collected"]
            inventory_error = ""
            if pytest_args is None:  # the full native inventory is run evidence; ledgers stay compact
                inventory[spec.label], inventory_error = read_inventory(evidence["path"], spec.label)
                if ctx is not None and selection is not None:
                    ctx._preflight_test_inventory = inventory
            elapsed = time.monotonic() - pass_started
            timings.append((spec.label, round(elapsed, 1)))
            recorded = recorded_session(temp_root) if fresh and returncode not in (0, _PYTEST_EXIT_NO_TESTS, None) else None
            cause, message = _pass_block(spec, lane_result, elapsed, remaining, timeout,
                                         inventory_error if selection is not None or len(runs) > len(passes) else "",
                                         (inventory.get(spec.label) or {}).get("in_flight") or [], recorded, collected, probe_module, temp_root, agent_python, max_output)
            if message is not None:
                session = whose.red_session(returncode, evidence["path"] / f"inventory-{spec.label}.jsonl") if (
                    cause == "pytest_exit" and pytest_args is None) else None
                if session is None:
                    evidence["block_cause"] = cause
                    return _with_retention_notice(message, lane_result[2], worktree, max_output)
                red.append((spec, session))
                said.append(message)
                lost = lost or _parallelism_lost(spec, probe_module, temp_root, max_output)
            if empty := returncode == _PYTEST_EXIT_NO_TESTS or returncode == 0 and collected == 0:
                empty_passes.append(spec.label)
            if spec.parallel:
                workers.append(None if empty else len(observed_worker_ids(temp_root)))
        settled = None
        if red:
            progress("Tests preflight: red tests are asked once more, then without this change")
            asked = lanes.with_change(red)
        took, empty_passes = as_passes(timings, empty_passes)
        if len(empty_passes) == len(passes):
            evidence["block_cause"] = "all_passes_empty"
            return (
                "⚠️ PRE_PUSH_TEST_ERROR: no tests were collected in any preflight pass — "
                "a repository with a tests/ directory must yield at least one runnable test"
            )
        # Read while the checkout still holds the candidate. The Node lane ran exactly the web tests the subject owes
        # (``node_scope_error`` above), or none.
        bound = bool(subject) and packages.unchanged(subject, worktree, timeout=timeout, pytest_args=pytest_args,
                                                     selection=selection)
        if red:
            settled = evidence["whose"] = lanes.without_change(asked, starts)
            if whose.stops(settled) or lost:
                evidence["block_cause"] = "red_tests" if whose.stops(settled) else "parallelism"
                return settled_block(settled, "\n\n".join(said), max_output) if whose.stops(settled) else lost
        if ctx is not None and (blocked := packages.drift()):  # where a verdict is accepted: a red keeps its own
            return blocked
        if selection and (problem := inventory_problem(selection, inventory, settled)):
            evidence["block_cause"] = "floor_inventory"
            return f"⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_INVENTORY: {problem}"
        if ctx is not None:
            ctx._preflight_tests_passed = True
            if bound:
                ctx._preflight_test_proof, kept = subject, whose.excused(settled)
                receipt.publish(ctx, temp_root, worktree, agent_python, empty_passes, phase, took,
                                node_result.get("ran") or (), workers, kept)
                log_preflight_test_proof(ctx, subject, reused=False, phase=phase, passes=timings, receipt=receipt.disclosure(),
                                         empty_lanes=empty_passes, kept=kept)
            if selection and ctx._preflight_test_proof is None:
                ctx._preflight_tests_passed = False
                raise ValueError("selected test scope changed during execution; no proof was minted")
        return None
    except subprocess.TimeoutExpired as exc:  # a command of the gate's own; the lanes report their budget themselves
        evidence["block_cause"] = "gate_command_timeout"
        failure = gate_command_timeout(exc)
    except Stopped as stopped:
        evidence["block_cause"], failure = stopped.cause, str(stopped)
    except FileNotFoundError:
        evidence["block_cause"] = "unavailable_file"
        failure = f"⚠️ PRE_PUSH_TEST_ERROR: pytest not available via interpreter: {agent_python}"
    except Exception as exc:
        failure = f"⚠️ PRE_PUSH_TEST_ERROR: hermetic preflight failed: {exc}"
    finally:
        preflight_packages.forget(temp_root)
        if lease is not None:
            lease.close()
        evidence["elapsed_seconds"] = round(time.monotonic() - began, 1)
        unproven_teardown = evidence.pop("lane_teardown", lanes.unproven if lanes is not None else unproven_teardown)
        evidence["cleanup"] = (repo, temp_root, worktree, worktree_added, unproven_teardown)
        from ouroboros.preflight_inventory import record_failed_attempt
        record_failed_attempt(ctx, selection, subject, inventory, evidence)
    return _with_retention_notice(failure, unproven_teardown, worktree, max_output)


def run_hermetic_pytest(repo_dir, *, timeout=None, pytest_args=None,
                       max_output=8000, phase="post_commit", ctx=None, selected=False, base=None,
                       extra_tests=(), full_tests=False, test_reason="") -> Optional[str]:
    """Existing gate, with durable raw evidence also on green and ctx-less calls.

    Evidence location is diagnostic, never part of the reusable test identity.
    The internal runner still owns assembly, selection, lane verdicts and green receipts.
    """
    from ouroboros.test_evidence import evidence_directory, finish_gate

    repo = pathlib.Path(repo_dir).resolve()
    try:
        from ouroboros.preflight_receipts import canonical_data_root
        from ouroboros import test_scratch_custody
        from ouroboros.test_evidence import sweep_abandoned_preflight_trees
        sweep_abandoned_preflight_trees(repo, data_root=canonical_data_root(ctx))
        test_scratch_custody.sweep()
    except Exception:
        pass
    try:
        evidence = {"path": evidence_directory(repo, ctx=ctx,
            parent=getattr(ctx, "_preflight_evidence_parent", None))} if (repo / ".git").exists() else None
    except OSError as exc:
        evidence = f"⚠️ PRE_PUSH_TEST_ERROR: preflight evidence destination unavailable: {exc}"
    if not isinstance(evidence, dict):
        if ctx is not None:
            ctx._preflight_tests_passed, ctx._preflight_test_proof, ctx._preflight_test_inventory = False, None, None
        return evidence
    if ctx is not None:
        ctx._preflight_previous_evidence = getattr(ctx, "_preflight_test_evidence", None)
        ctx._preflight_test_evidence = str(evidence["path"])
    print(f"PREFLIGHT_EVIDENCE {evidence['path']}", file=sys.stderr, flush=True)
    verdict = "preflight interrupted before a verdict"
    try:
        verdict = beside_earlier_reds(_run_hermetic_pytest(
            repo, timeout=timeout, pytest_args=pytest_args, max_output=max_output, phase=phase, ctx=ctx, evidence=evidence,
            selected=selected, base=base, extra_tests=extra_tests, full_tests=full_tests, test_reason=test_reason),
            evidence, max_output)
        return verdict
    finally:
        finish_gate(evidence, verdict, phase, _release_hermetic_tree, ctx=ctx)

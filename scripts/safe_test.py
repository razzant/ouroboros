#!/usr/bin/env python3
"""Run a verification command with disposable filesystem and configuration roots.

Use `python -I -S scripts/safe_test.py [--temp-parent DIR] -- <venv-python> -m pytest ...`;
the root goes under DIR as given, else where docs/PERSISTENCE.md "Outside the data root" says.
This stdlib launcher audits its environment helper before loading it, then prints
the boundary before starting the command. It installs nothing and is not a sandbox.

Stage two retains complete raw output and declared diagnostics, reaps the
contained command, then releases declared reproducible test scratch on green
and red, including a command that could not be launched (exit 2, `launch_error`
in its result). Unknown command data, debug and unconfirmed teardown stay in place;
a retention marker keeps only its own test's folder.
When no evidence destination is selected, a registered private copy's existing
record sends the run to its owning task's source evidence; an operator checkout
keeps the checkout-parent `.test-evidence` location.
`OUROBOROS_TEST_MIN_FREE_BYTES` sets an optional minimum on each chosen
filesystem before source capture or command launch (DEVELOPMENT "Safe local
verification"). Unset or zero skips this check.
The last stderr line names the root once: `SAFE_TEST_RETAINED` or
`SAFE_TEST_RELEASED` describes that path, not every process anywhere.

`--timeout SECONDS` is a deadline for everything the command started, which
`subprocess.run(timeout=)` or killing the runner's PID is not: `node --test`, for
one, keeps each test file in a child that outlives its runner. At the deadline
the attributed tree gets SIGTERM, ten seconds of grace, then the forced reap;
the launcher exits 124 like GNU `timeout`. A first SIGINT, SIGTERM or SIGHUP is
passed to stage two, which exits 128+signal; repeated signals never interrupt
teardown. SIGTERM and SIGHUP stop the tree the same way. SIGINT first reaches
only the command's root, which gets the ten seconds to export its results
(pytest's JUnit and KeyboardInterrupt report; `scripts/run_tests.py` passes it on
to its pytest within them); whatever remains, even once the root has exited,
then gets SIGTERM, grace and the forced reap. Windows has no tree-wide SIGTERM:
its kill-on-close Job stops the tree at once, and the console's Ctrl-C already
reaches stage two, so nothing is forwarded there.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import runpy
import signal
import subprocess
import sys
import tempfile
from contextlib import suppress
from pathlib import Path


_MIN_FREE_BYTES_ENV = "OUROBOROS_TEST_MIN_FREE_BYTES"


def _minimum_free_bytes(value: str) -> int:
    if not value.isascii() or not value.isdecimal():
        raise ValueError
    return int(value)


def _default_data_root() -> str:
    """This caller's data root as ``launch_roots.data_dir`` derives it, a ``Path`` in every branch
    (``OUROBOROS_DATA_DIR``, else ``<OUROBOROS_APP_ROOT or ~/Ouroboros>/data``), ``""`` if unreadable. Derived here:
    stage one imports nothing from the tree under verification beyond the audited helper
    (``tests/test_run_tests_script.py`` holds the two equal, empty and unnormalized spellings included)."""
    try:
        app_root = Path(os.environ.get("OUROBOROS_APP_ROOT", Path.home() / "Ouroboros"))
        return str(Path(os.environ.get("OUROBOROS_DATA_DIR", app_root / "data")))
    except Exception:  # an unreadable root (for the run's owner and its Node) never stops the command
        return ""


def _wait_owning(argv: list[str], repo: Path, env: dict) -> int:
    """Start stage two and wait for it; a first POSIX stop signal is passed on, never acted on here."""
    received: list[int] = []
    supervisor = None

    def forward(signum, _frame):
        # Windows Popen.send_signal(SIGINT) is invalid; that console's Ctrl-C reached stage two itself.
        if not received:
            received.append(signum)
            if supervisor is not None and os.name != "nt":
                try:
                    supervisor.send_signal(signum)
                except OSError:
                    pass  # Already gone: its own exit status says how.

    stops = ([signal.SIGINT] if os.name == "nt"
             else [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
    for signum in stops:
        signal.signal(signum, forward)
    if received:  # A stop before stage two existed: nothing to run or tear down.
        return 128 + received[0]
    supervisor = subprocess.Popen(argv, cwd=repo, env=env)
    if received and os.name != "nt":
        supervisor.send_signal(received[0])  # Arrived while Popen was starting it.
    code = supervisor.wait()  # Handlers return, so PEP 475 resumes this wait.
    return code if code >= 0 else 128 - code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temp-parent", type=Path)
    parser.add_argument("--evidence-dir", type=Path, help="persistent parent for a fresh evidence directory")
    parser.add_argument("--keep", action="store_true", help="retain the complete scratch environment for debugging")
    parser.add_argument("--timeout", type=float, metavar="SECONDS",
                        help="stop the command and every process it started after SECONDS; exit 124")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("supply a verification command after --")
    if args.timeout is not None and not args.timeout > 0:
        parser.error("--timeout must be a positive number of seconds")
    try:
        minimum_free_bytes = _minimum_free_bytes(os.environ.get(_MIN_FREE_BYTES_ENV, "0"))
    except ValueError:
        parser.error(f"{_MIN_FREE_BYTES_ENV} must be a nonnegative decimal number of bytes")
    repo = Path(__file__).resolve().parents[1]
    helper = repo / "ouroboros" / "test_environment.py"
    tree = ast.parse(helper.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        names = ([item.name for item in node.names] if isinstance(node, ast.Import)
                 else [node.module] if isinstance(node, ast.ImportFrom) else [])
        if any(name not in {"__future__", "ast", "os", "pathlib", "shutil", "sys", "tempfile"} for name in names):
            raise RuntimeError("test environment helper must import only its audited stdlib leaves")
    environment = runpy.run_path(str(helper))
    boundary = environment["isolated_environment"]
    refusal = environment["disposable_parent_problem"]

    # Importing ouroboros runs its pending-adoption hook. Verification must not
    # switch the checkout or create a temporary root for a run that cannot start.
    git_dir = repo / ".git"
    if git_dir.is_file():
        target = git_dir.read_text(encoding="utf-8").removeprefix("gitdir:").strip()
        git_dir = (repo / target).resolve()
    if (git_dir / "ouroboros-body-adoption").exists():
        parser.error("source checkout has a pending body adoption; finish it before verification")

    def made_under(parent: Path) -> Path:
        return Path(tempfile.mkdtemp(prefix="ob-", suffix=".noindex", dir=parent)).resolve()

    if args.temp_parent:
        parent = args.temp_parent.resolve()
        if problem := refusal(parent, repo):
            parser.error(f"--temp-parent {problem}")
        root = made_under(parent)
    else:
        try:
            root = Path(environment["bulky_temp_dir"]("ob-", ".noindex", repo=repo))
        except OSError as exc:  # a parent the caller names is used as given (above)
            parser.error(f"no temporary root could be made by default: {exc}; name a parent with --temp-parent DIR")
    # Short on purpose: server sockets live several levels below this root and
    # macOS caps an AF_UNIX path at 104 bytes. Born `.noindex`: Spotlight never
    # registers the fixtures below it (fake `Ouroboros.app` bundles among them).
    # Unselected: /tmp, or on Linux a disk /var/tmp when /tmp is in memory and /var/tmp qualifies and is outside
    # every Git working tree; either parent refused, the other one is used, both, none. A chosen parent is used
    # as given. test_environment.bulky_temp_dir retries one failed allocation in the former when both are allowed.
    # The boundary replaces OUROBOROS_DATA_DIR with scratch state. Carry only the
    # caller's data-root fact to stage two so the existing private-copy record can
    # select task-owned evidence and find the caller's prepared pinned Node; no task
    # data or credentials cross the boundary. Without either variable it is the
    # launchers' own default (``launch_roots.data_dir``), read before the boundary
    # replaces HOME: a run started inside a private copy still records under its task.
    owner_data_root = (os.environ.get("OUROBOROS_DATA_DIR", "") or os.environ.get("OUROBOROS_OWNER_DATA_ROOT", "")
                       or _default_data_root())
    try:
        try:
            environment["require_test_disk_space"]("scratch", root, minimum_free_bytes)
        except environment["TestDiskSpaceError"] as exc:
            with suppress(OSError):
                root.rmdir()  # This invocation made the empty directory and has no command to reap.
            parser.exit(2, f"{exc}\n")
        with suppress(OSError):  # stage two takes over; a killed run's folder goes with a commit gate (test_scratch_custody.py)
            (root / ".ouroboros-test-owner.json").write_text(
                json.dumps({"pid": os.getpid(), "inode": root.stat().st_ino}), encoding="utf-8")
        env = boundary(root, repo, keep=(
            "OUROBOROS_RUN_UI_SMOKE", "OUROBOROS_EXPECT_BROWSER_ENGINES",
            "OUROBOROS_TEST_PRIVATE_BROWSER_HOST", "OUROBOROS_TEST_PRIVATE_BROWSER_ADDRESS",
            "OUROBOROS_EXPECT_PRIVATE_BROWSER",
            # A person's explicit engine for env-driven UI tests. The hermetic gate keeps scrubbing it.
            "OUROBOROS_UI_BROWSER_ENGINE",
            "OUROBOROS_PREFLIGHT_TEST_WORKERS", "OUROBOROS_PREFLIGHT_SERIAL",
            # CI requires these dependencies so a missing plugin, Node or sshd cannot quietly skip.
            "OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS", "OUROBOROS_PREFLIGHT_REQUIRE_NODE", "OUROBOROS_REQUIRE_REAL_SSHD",
            "PLAYWRIGHT_BROWSERS_PATH", "OUROBOROS_E2E_DEEP",
            # Playwright's driver Node: an operator's literal choice, or the pinned Node a caller selected (marker
            # beside it); and the pinned Node a caller carried, which lookups inside find by its record. The
            # hermetic gate scrubs all three.
            "PLAYWRIGHT_NODEJS_PATH", "OUROBOROS_PLAYWRIGHT_NODE_SELECTED", "OUROBOROS_PINNED_NODE_CARRIED",
            # The run's shard weights (ci.yml `shard-plan`): tests/default_lane.py, tests/browser_lane.py;
            # and the owner's persisted table every session brings up to date (tests/ci_evidence.py).
            "OUROBOROS_CI_DURATIONS", "OUROBOROS_TEST_DURATIONS",
            # Opt-in native desktop qualification; ordinary runs remain skipped.
            "OUROBOROS_WINDOWS_DESKTOP_QA", "OUROBOROS_MACOS_DESKTOP_QA",
            # The evidence parent, and whether the host named it as its default (test_evidence.EVIDENCE_DEFAULT_ENV).
            "OUROBOROS_TEST_EVIDENCE_ROOT", "OUROBOROS_TEST_EVIDENCE_ROOT_IS_DEFAULT",
            *environment["DIAGNOSTIC_OUTPUT_KEYS"],
        ))
        # Each pytest controller claims its own fresh basetemp beneath this owned
        # root (tests/conftest.py): pytest deletes an EXISTING --basetemp, so no two
        # invocations — e.g. run_tests.py's two passes — may ever share one.
        env["OUROBOROS_TEST_TEMP_ROOT"] = str(root)
        # The command's Python children write their bytecode under this prefix (test processes, nested
        # runners); only a warm declared it, so a green focused run whose child wrote one .pyc ended
        # RETAINED. Declared here, the release at the end takes it with the root.
        prefix = Path(env["PYTHONPYCACHEPREFIX"])
        prefix.mkdir(parents=True, exist_ok=True)
        environment["declare_scratch"](prefix, "bytecode-prefix", owner="the bytecode prefix of one scripts/safe_test.py command")
        print("SAFE_TEST_BOUNDARY " + json.dumps({key: value for key, value in env.items()
              if key in {"HOME", "PYTHONUSERBASE", "PYTHONPYCACHEPREFIX"}
              or key.startswith("OUROBOROS_")}), flush=True)
        # Complete environment replacement reaches the interpreter BEFORE site,
        # plugins, conftest or any application module can import.
        bootstrap = (
            "import sys; sys.dont_write_bytecode=True; "
            "sys.path.insert(0, sys.argv[1]); "
            "from ouroboros.safe_test_supervisor import main; "
            "raise SystemExit(main(sys.argv[2], sys.argv[1], sys.argv[8:], "
            "evidence_parent=sys.argv[3] or None, keep=sys.argv[4]=='1', "
            "timeout=float(sys.argv[5]) if sys.argv[5] else None, "
            "owner_data_root=sys.argv[6] or None, minimum_free_bytes=int(sys.argv[7])))"
        )
        return _wait_owning(
            [sys.executable, "-I", "-S", "-c", bootstrap, str(repo), str(root),
             str(args.evidence_dir.resolve()) if args.evidence_dir else "", "1" if args.keep else "0",
             repr(args.timeout) if args.timeout is not None else "", owner_data_root, str(minimum_free_bytes), *command],
            repo, env,
        )
    finally:
        # The one final line: stage two has ended (or never started), so this
        # describes the root as it is now. A failed stderr cannot change the status.
        try:
            print(f"SAFE_TEST_{'RETAINED' if root.exists() else 'RELEASED'} {root}", file=sys.stderr, flush=True)
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())

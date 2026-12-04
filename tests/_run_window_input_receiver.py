"""Entry point for the announced, consented native GUI receiver probe."""

import argparse
import os
import runpy
import signal
from pathlib import Path


def expired(_signum, _frame):
    raise TimeoutError("native receiver budget expired")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--consented-owned-windows", action="store_true", required=True)
    parser.add_argument("--owner-warning-ref", required=True, help="parent's already-delivered warning reference")
    parser.add_argument("--mode", choices=("discover", "exact"), default="discover")
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if not args.owner_warning_ref.strip():
        parser.error("the parent must supply its warning reference")
    if not args.receiver.is_file() or not os.access(args.receiver, os.X_OK) or args.report.exists():
        parser.error("a precompiled receiver and a new report path are required")
    if not args.report.parent.is_dir() or args.report.with_suffix(".frames").exists():
        parser.error("report parent must exist and its sibling .frames directory must be new")
    if args.mode == "exact":
        route = Path(__file__).resolve().parents[1] / "skills/unix_computer_use/macos_route.py"
        if runpy.run_path(str(route))["QUALIFIED_ROUTE"] is None:
            parser.error("select and materialize the measured route in production before exact confirmation")
    os.environ["OB_WINDOW_INPUT_RECEIVER"] = str(args.receiver.resolve())
    os.environ["OB_WINDOW_INPUT_REPORT"] = str(args.report.resolve())
    os.environ["OB_WINDOW_INPUT_MODE"] = args.mode
    os.environ["OB_WINDOW_INPUT_WARNING_REF"] = args.owner_warning_ref

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(108)
    try:
        import pytest

        return pytest.main(["-o", "addopts=", "-q",
                            "tests/test_macos_window_input_receiver_probe.py::test_owned_receiver_matrix"])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

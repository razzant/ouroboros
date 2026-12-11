"""Entry point for the announced, consented native GUI receiver probe and the owner demo.

Run by the integrating parent only, after it warned the owner and agreed the interval (at most five minutes),
under safe_test with an existing Screen Recording and post-event grant. Nothing here opens personal applications,
reads the clipboard or changes a setting; the windows are the precompiled receiver's.

  xcrun swiftc -swift-version 5 -O -o <scratch>/receiver tests/fixtures/macos_window_input_receiver.swift
  python -m tests._run_window_input_receiver --consented-owned-windows --owner-warning-ref <ref> \\
      --mode demo --receiver <scratch>/receiver --report <evidence>/demo.jsonl [--typist owner] [--record-seconds 45] \\
      [--ends-at <unix seconds>]

Modes: discover (probe arms, downscaled), exact (the repository's own QUALIFIED_ROUTE; refused while it is unset),
candidate (a copy that appends QUALIFIED_ROUTE = ExtraFieldsPoster and reports it unqualified), demo (D1: act on
an NSButton and an NSTextField, routed click on a custom view, while window A keeps the keyboard). Evidence: the
JSONL report and its sibling .frames directory (model PNGs, display frames before/after each effect, demo.mov).

Each run's budget alarm is its mode's own; the budgets of several modes add up to more than five minutes, so runs
sharing one announced interval pass the same ``--ends-at``: a run's alarm then leaves ``TEARDOWN_S`` before that end,
and a run that cannot fit is refused before anything opens.
"""

import argparse
import os
import runpy
import signal
import time
from pathlib import Path

BUDGET_S = {"discover": 240, "exact": 150, "candidate": 150, "demo": 240}
# After the alarm: the recorder's stop (5 s), the pixel witness's (3 s), three receivers (2 + 2 s each) and the task
# sessions' close (2 s) are the code's own waits, 22 s; an allowance read from those timeouts, not a measurement.
TEARDOWN_S = 25
TESTS = {"demo": "test_owned_demo"}


def budget_s(mode, ends_at=None, now=None):
    """This run's alarm in whole seconds: its mode's budget, shortened so that the run and its teardown end by the
    shared ``ends_at`` (Unix seconds); below one second it cannot fit (``signal.alarm(0)`` would set no alarm)."""
    budget = BUDGET_S[mode]
    if ends_at is not None:
        budget = min(budget, int(ends_at - (time.time() if now is None else now) - TEARDOWN_S))
    return budget


def expired(_signum, _frame):
    raise TimeoutError("native receiver budget expired")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--consented-owned-windows", action="store_true", required=True)
    parser.add_argument("--owner-warning-ref", required=True, help="parent's already-delivered warning reference")
    parser.add_argument("--mode", choices=tuple(BUDGET_S), default="discover")
    parser.add_argument("--receiver", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--typist", choices=("synthetic", "owner"), default="synthetic",
                        help="demo: who types in window A (owner: their own keys, counted, never logged; the owner "
                             "keeps typing throughout, since a step proves typing only by owner keys during its call)")
    parser.add_argument("--record-seconds", type=int, default=0,
                        help="demo: also record a playable .mov of both windows for this many seconds (max 120)")
    parser.add_argument("--ends-at", type=float, default=None,
                        help="the announced interval's end in Unix seconds, the same for every run in it")
    args = parser.parse_args()
    if not args.owner_warning_ref.strip():
        parser.error("the parent must supply its warning reference")
    if not args.receiver.is_file() or not os.access(args.receiver, os.X_OK) or args.report.exists():
        parser.error("a precompiled receiver and a new report path are required")
    if not args.report.parent.is_dir() or args.report.with_suffix(".frames").exists():
        parser.error("report parent must exist and its sibling .frames directory must be new")
    if not 0 <= args.record_seconds <= 120:
        parser.error("--record-seconds must be between 0 and 120")
    if args.mode == "exact":
        route = Path(__file__).resolve().parents[1] / "skills/unix_computer_use/macos_route.py"
        if runpy.run_path(str(route))["QUALIFIED_ROUTE"] is None:
            parser.error("exact mode needs the repository's own QUALIFIED_ROUTE: run --mode candidate first, and set "
                         "it only after that run passes")
    budget = budget_s(args.mode, args.ends_at)
    if budget < 1:
        parser.error("the announced interval has too little time left for this run; nothing was opened")
    if args.mode == "demo" and args.record_seconds >= budget:
        parser.error(f"--record-seconds must be shorter than this run's {budget} s budget")
    os.environ["OB_WINDOW_INPUT_RECEIVER"] = str(args.receiver.resolve())
    os.environ["OB_WINDOW_INPUT_REPORT"] = str(args.report.resolve())
    os.environ["OB_WINDOW_INPUT_MODE"] = args.mode
    os.environ["OB_WINDOW_INPUT_WARNING_REF"] = args.owner_warning_ref
    os.environ["OB_WINDOW_INPUT_TYPIST"] = args.typist
    os.environ["OB_WINDOW_INPUT_RECORD_SECONDS"] = str(args.record_seconds)

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(budget)
    try:
        import pytest

        test = TESTS.get(args.mode, "test_owned_receiver_matrix")
        return pytest.main(["-o", "addopts=", "-q", f"tests/test_macos_window_input_receiver_probe.py::{test}"])
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


if __name__ == "__main__":
    raise SystemExit(main())

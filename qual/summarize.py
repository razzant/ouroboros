#!/usr/bin/env python3
"""Writes the qualification table to the job summary (or stdout): the scenarios, then the native pytest step."""
from __future__ import annotations

import json
import os
import sys
import xml.etree.ElementTree as ET


_H2_NATIVE = 2  # tests/test_peer_door.py::test_r7_h2_native_*


def _outcomes(path: str) -> list[tuple[str, str]]:
    """``(classname::name, passed|failed|skipped)`` of every test case in the native pytest step's JUnit file."""
    found = []
    for case in ET.parse(path).getroot().iter("testcase"):
        if case.find("failure") is not None or case.find("error") is not None:
            outcome = "failed"
        elif case.find("skipped") is not None:
            outcome = "skipped"
        else:
            outcome = "passed"
        found.append((f"{case.get('classname', '')}::{case.get('name', '')}", outcome))
    return found


def _native(path: str) -> str:
    """Totals of the native pytest step, every failure by name and each H2 native test's outcome."""
    try:
        found = _outcomes(path)
    except (OSError, ET.ParseError) as exc:
        return f"## native Windows tests\n\nno result: {exc}\n"
    counts = {kind: sum(1 for _name, outcome in found if outcome == kind) for kind in ("passed", "failed", "skipped")}
    h2 = [f"- {name.rsplit('::', 1)[-1]}: {outcome}" for name, outcome in found if "r7_h2_native" in name]
    failed = [name for name, outcome in found if outcome == "failed"]
    lines = ["## native Windows tests", "",
             f"{counts['passed']} passed, {counts['failed']} failed, {counts['skipped']} skipped", "",
             "H2 (door listener kept by its ssh.exe):", *(h2 or ["- not run"])]
    if failed:
        lines += ["", "Failed:", *(f"- {name}" for name in failed[:40])]
    return "\n".join(lines) + "\n"


def _channel(view) -> str:
    """The Windows channel's state and why, as a failing scenario recorded it (coordinator ``_channel_note``)."""
    if not isinstance(view, dict):
        return str(view)[:120]
    keys = ("state", "reason", "subreason", "next_retry_at", "unreadable")
    shown = " ".join(f"{k}={view[k]}" for k in keys if view.get(k))
    detail = str(view.get("detail") or "")[:120]
    return (shown + (f" detail={detail!r}" if detail else "")) or "empty"


def check_native(path: str) -> int:
    """0 only when both native H2 tests ran and passed (a skip proves nothing)."""
    h2 = [(name, outcome) for name, outcome in _outcomes(path) if "r7_h2_native" in name]
    print("native H2:", h2)
    return 0 if len(h2) == _H2_NATIVE and all(outcome == "passed" for _name, outcome in h2) else 1


def main() -> int:
    if sys.argv[1] == "--check-native":
        return check_native(sys.argv[2])
    path = sys.argv[1]
    try:
        report = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        text = f"## windows-peer-qual\n\nno report: {exc}\n"
    else:
        rows = [f"| {name} | {rec.get('status')} | {rec.get('seconds', '')} | {str(rec.get('reason', ''))[:160]}"
                + (f" (side process restarted: {rec['side_restarted']})" if rec.get("side_restarted") else "")
                + (f" (channel at the end: {_channel(rec['channel_at_end'])})" if rec.get("channel_at_end") else "")
                + " |" for name, rec in report.get("scenarios", {}).items()]
        env = report.get("environment") or {}
        latency = ", ".join(f"{k} {v.get('seconds')} s (rc {v.get('rc')})"
                            for k, v in env.items() if isinstance(v, dict))
        text = ("## windows-peer-qual — verdict: " + str(report.get("verdict", "incomplete")) + "\n\n"
                "| scenario | status | s | reason |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
                + (f"Guest latency (TCG, --slow {report.get('slow')}): {latency}\n\n" if latency else "")
                + "\n".join(f"- {d}" for d in report.get("disclosures", [])) + "\n")
    if len(sys.argv) > 2:
        text += "\n" + _native(sys.argv[2])
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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


def _num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _s2(ev: dict) -> list[str]:
    """Per s2 direction: how the sender came to hold the result and whether it is exactly the receiver's text."""
    lines = []
    for leg in ("windows_to_linux", "linux_to_windows"):
        rec = ev.get(leg) if isinstance(ev.get(leg), dict) else {}
        if not rec:
            continue
        same = (rec.get("expected_sha256") and rec.get("full_sha256") == rec.get("expected_sha256")
                and rec.get("full_chars") == str(rec.get("expected_chars")))
        lines.append(f"- s2 {leg}: via={rec.get('via')} artifact_sha_ok={rec.get('artifact_sha_ok')} "
                     f"read_calls={rec.get('read_calls')} received {rec.get('full_chars')} chars, "
                     f"{'exactly the text the receiver produced' if same else 'NOT the text the receiver produced'} "
                     f"(expected {rec.get('expected_chars')} chars)")
    return lines


def _s8(ev: dict) -> list[str]:
    """Per s8 restart: when the restarted door listened, when the Windows card left and regained the verified state,
    sessions and owned ssh.exe PIDs before and after; per work item, how the work ended."""
    lines = []
    for item in ev.get("items") or []:
        for r in item.get("restarts") or []:
            t0, door, broke, back = r.get("t_stop"), r.get("door_listen_at"), r.get("broke_at"), r.get("returned_at")

            def at(t, t0=t0) -> str:
                return f"+{t - t0:.0f} s" if _num(t) and _num(t0) else "never"

            if r.get("superseded"):
                ret = "superseded by the next stop"
            elif _num(back) and _num(door):
                ret = f"back {back - door:.0f} s after the door listened (bound {r.get('bound_s')} s)"
            else:
                ret = "NOT back within the bound"
            lines.append(f"- s8 {r.get('label')}: door listening {at(door)}, card left the verified state {at(broke)}, "
                         f"verified again {at(back)}; {ret}; session {(r.get('card_before') or {}).get('session')} -> "
                         f"{(r.get('last_view') or {}).get('session')}; owned ssh.exe {r.get('ssh_before')} -> "
                         f"{r.get('ssh_after')}; owner writes before the return {r.get('owner_actions')}")
        work = item.get("work") if isinstance(item.get("work"), dict) else None
        if work:
            before, after = work.get("receiver_tasks_before") or [], work.get("receiver_tasks_after") or []
            lines.append(f"  - work {item.get('direction')}: sender {work.get('sender_status')}, result delivered "
                         f"{work.get('delivered')} time(s), run ids {work.get('runs')}, receiver tasks {len(before)} -> "
                         f"{len(after)}, Resume answers {[res.get('status') for res in work.get('resumed') or []]}")
    if ev.get("intervals_s"):
        lines.append(f"- s8 seconds between stops: {ev['intervals_s']}")
    return lines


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
        scenarios = report.get("scenarios", {})
        details = (_s2((scenarios.get("s2_work_both_ways") or {}).get("evidence") or {})
                   + _s8((scenarios.get("s8_linux_restart_reconnect") or {}).get("evidence") or {}))
        reason = report.get("verdict_reason")
        text = ("## windows-peer-qual — verdict: " + str(report.get("verdict", "incomplete"))
                + (f" ({reason})" if reason else "") + "\n\n"
                "| scenario | status | s | reason |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
                + ("\n".join(details) + "\n\n" if details else "")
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

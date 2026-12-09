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
        same_run = bool(rec.get("run")) and rec.get("run") == rec.get("result_run") == rec.get("payload_run")
        lines.append(f"- s2 {leg}: via={rec.get('via')} artifact_sha_ok={rec.get('artifact_sha_ok')} "
                     f"read_calls={rec.get('read_calls')} received {rec.get('full_chars')} chars, "
                     f"{'exactly the text the receiver produced' if same else 'NOT the text the receiver produced'} "
                     f"(expected {rec.get('expected_chars')} chars); accepted run {rec.get('run')}, "
                     f"{'the same run in the result and its payload' if same_run else 'NOT the run of the result read'}"
                     f" ({rec.get('result_run')}, {rec.get('payload_run')})")
    return lines


def _exchange(ex, door) -> str:
    """One judged restart's fresh exchange both ways: per direction how it ended and when its reply came."""
    if not isinstance(ex, dict):
        return f"exchange not run ({str(ex)[:80]})"
    parts = []
    for direction in ("W2L", "L2W"):
        leg = ex.get(direction) if isinstance(ex.get(direction), dict) else {}
        reply = leg.get("reply_at")
        when = f"reply {reply - door:.0f} s after the door's earliest listening" if _num(reply) and _num(door) \
            else "no reply"
        if _num(reply) and _num(ex.get("started_at")):  # round 16: its own budget runs from its start
            when += f", {reply - ex['started_at']:.0f} s after its start"
        parts.append(f"{direction} {leg.get('status') or str(leg.get('error') or 'not run')[:60]} ({when})")
    return "exchange " + "; ".join(parts)


def _s8(ev: dict) -> list[str]:
    """Per s8 restart: whether the stop landed in a boot, when the restarted door listened, the fresh exchange that
    proves the return (judged) and, as facts, when the Windows card left the verified state and the sessions before
    and after; R6's unit-restart attempts; per work item, how the work ended."""
    lines = []
    for item in ev.get("items") or []:
        if item.get("status"):  # H5 (round 15): each step judged in its own item
            first = (item.get("problems") or [""])[0]
            lines.append(f"- s8 step {item.get('label')}: {item['status']}"
                         + (f" (not attempted: {str(item.get('not_attempted'))[:160]})" if item.get("not_attempted")
                            else f" ({len(item.get('problems') or [])} problems; first: {str(first)[:200]})"
                            if first else ""))
        for r in item.get("restarts") or []:
            t0, door, seen, broke = r.get("t_stop"), r.get("door_listen_at"), r.get("door_seen_at"), r.get("broke_at")
            stop = r.get("stop") if isinstance(r.get("stop"), dict) else {}
            pre = r.get("pre_stop") if isinstance(r.get("pre_stop"), dict) else {}

            def at(t, t0=t0) -> str:
                return f"+{t - t0:.0f} s" if _num(t) and _num(t0) else "never"

            if r.get("kind") == "unit":
                read = r.get("stop_receipt") if isinstance(r.get("stop_receipt"), dict) else {}
                rec = read.get("previous_stop") if isinstance(read.get("previous_stop"), dict) else {}
                probe = rec.get("ready_probe") if isinstance(rec.get("ready_probe"), dict) else {}
                door_rec = rec.get("door") if isinstance(rec.get("door"), dict) else {}
                landed = (f"unit restart rc {stop.get('unit_rc')}; the stopped side's receipt: pid {rec.get('pid')}, "
                          f"booting {rec.get('side_booting')}, door listening {door_rec.get('listening')}, "
                          f"ready {probe.get('ready')} after the signal (aimed by /info: booting "
                          f"{stop.get('booting_before')}, door listening {stop.get('door_listening_before')}); side pid "
                          f"{r.get('side_pid_before')} -> {r.get('side_pid_after')}")
            else:
                landed = (f"stopped a boot {stop.get('was_booting')} (before the stop: booting {pre.get('booting')}, "
                          f"door listening {pre.get('door_listening')}), stop leftovers {stop.get('leftovers')}, "
                          f"started {(r.get('start_async') or {}).get('started')}")
            if r.get("superseded"):
                ret = "superseded by the next stop" + (" (missed the boot)" if r.get("missed_boot") else "")
            else:
                card = r.get("card_after") if isinstance(r.get("card_after"), dict) else {}
                back, ex = r.get("channel_back"), r.get("exchange") if isinstance(r.get("exchange"), dict) else {}
                judged = ""  # round 16: the bound is judged on the channel's return in host records
                if isinstance(back, dict):
                    judged = (f"; channel back {back['at'] - door:.0f} s after the door's earliest listening "
                              f"({back.get('source')})" if _num(back.get("at")) and _num(door)
                              else "; no host record of the channel's return")
                if _num(ex.get("budget_s")):
                    judged += f"; exchange budget {ex['budget_s']:.0f} s from its start"
                ret = (f"{_exchange(r.get('exchange'), door)} (bound {r.get('bound_s')} s{judged}); card at the end "
                       f"{card.get('state')}/{card.get('subreason')}; owner writes before the exchange "
                       f"{r.get('owner_actions')}")
            lines.append(f"- s8 {r.get('label')}: {landed}; door listening {at(door)} (seen {at(seen)}); {ret}; "
                         f"facts: card left the verified state {at(broke)}, session "
                         f"{(r.get('card_before') or {}).get('session')} -> {r.get('session_after')}, owned ssh.exe "
                         f"{r.get('ssh_before')} -> {r.get('ssh_after')}")
        if item.get("unit_attempts"):
            lines.append(f"  - unit restart attempts: {item['unit_attempts']}; Windows side "
                         f"{item.get('windows_before')} -> {item.get('windows_after')}")
        work = item.get("work") if isinstance(item.get("work"), dict) else None
        if work:
            before, after = work.get("receiver_tasks_before") or [], work.get("receiver_tasks_after") or []
            saved = work.get("saved") if isinstance(work.get("saved"), dict) else {}
            lines.append(f"  - work {item.get('direction')}: sender {work.get('sender_status')}, result delivered "
                         f"{work.get('delivered')} time(s) over {work.get('conversation_calls')} requests, run ids "
                         f"{work.get('runs')} (accepted {work.get('run')}), delivery ids {work.get('delivery_ids')}, "
                         f"receiver tasks {len(before)} -> {len(after)}, Resume answers "
                         f"{[res.get('status') for res in work.get('resumed') or []]}, holds released "
                         f"{[[e.get('hold_reason') for e in res.get('released') or []] for res in work.get('resumed') or []]}"
                         f", other holds {saved.get('foreign_holds')}")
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
                   + _s2((scenarios.get("b2_work_both_ways") or {}).get("evidence") or {})
                   + _s8((scenarios.get("s8_linux_restart_reconnect") or {}).get("evidence") or {})
                   + _s8((scenarios.get("b19_host_restart_work_in_flight") or {}).get("evidence") or {}))
        reason = report.get("verdict_reason")
        suite_tag = (f" (Suite {report['suite']}" + (f", part {report['part']}" if report.get("part") else "") + ")"
                     if report.get("suite") else "")
        text = ("## windows-peer-qual" + suite_tag + " — verdict: " + str(report.get("verdict", "incomplete"))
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

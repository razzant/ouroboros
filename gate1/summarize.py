#!/usr/bin/env python3
"""Gate 1: render the probe records of one output folder as Markdown.

Usage: python summarize.py DIR [DIR ...]
Each DIR may hold report.json (probe_gate1.py) with <probe>.json records, and/or p13-*.json (tls_stack_probe.py).
Prints the tables and appends them to the file named by GITHUB_STEP_SUMMARY, if set. Every check keeps its own
verdict (PASS, FAIL, INFO, NOT_PROVEN); nothing is folded. The full observations stay in the JSON files.
"""
import json
import os
import sys
from pathlib import Path

# PLAN-INBOUND.md §4 item(s) each probe answers (README.md has the full map).
PLAN_MAP = {"P1": "P5 P6", "P2": "P2 P5", "P2b": "P5", "P3": "P11", "P4": "P7 P10", "P5": "P1 P2 P3 P5",
            "P6": "P5", "P7": "P4", "P8": "P10", "P9": "P1 P6", "P10": "P3 P4 P9", "P11": "P9",
            "P12": "P12", "P13": "P2", "P14": "P7 P8 P10", "P15": "P9 P11", "P16": "§7 Q1 Q2 (owner 12-08)",
            "tls": "P13"}


def cell(text, limit: int = 300) -> str:
    text = " ".join(str(text if text is not None else "").split())
    if len(text) > limit:
        text = text[:limit] + " ..."
    return text.replace("|", "\\|")


def load(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def checks_line(record: dict) -> str:
    parts = []
    for c in record.get("checks") or []:
        parts.append(f"{c.get('id') or c.get('name')}={c.get('verdict')}")
    return ", ".join(parts)


def render_probes(folder: Path) -> list:
    report = load(folder / "report.json")
    if not report:
        return []
    inv = (report.get("setup") or {}).get("inventory") or {}
    win = inv.get("windows") or {}
    lines = [f"### Gate 1 probes ({folder.name})", "",
             f"Windows {win.get('ProductName')} {win.get('DisplayVersion')} build {win.get('CurrentBuild')}."
             f"{win.get('UBR')}; ssh -V: {cell(inv.get('ssh_V'), 80)}; sshd.exe {inv.get('sshd_file_version')}; "
             f"WSL opener usable: {((report.get('setup') or {}).get('wsl') or {}).get('usable')}; "
             f"fatal: {report.get('fatal')}; finished: {report.get('finished_utc', 'no')}.", "",
             "| Probe | PLAN §4 | Verdict | Done | s | Checks |", "|---|---|---|---|---|---|"]
    for name, entry in (report.get("probes") or {}).items():
        rec = load(folder / f"{name}.json") or {}
        if entry.get("skipped") and not rec:
            lines.append(f"| {name} | {PLAN_MAP.get(name, '')} | not run | - | - | {cell(entry['skipped'])} |")
            continue
        run = entry.get("run") or {}
        done = rec.get("completed")
        note = checks_line(rec) or cell(rec.get("error") or run.get("skipped") or "no record")
        if run.get("timed_out"):
            note = "TIMED OUT; " + note
        lines.append(f"| {name} | {PLAN_MAP.get(name, '')} | {rec.get('verdict', '-')} | {done} | "
                     f"{rec.get('seconds', '-')} | {cell(note, 900)} |")
    lines.append("")
    return lines


def render_tls(folder: Path) -> list:
    lines = []
    for path in sorted(folder.glob("p13-*.json")):
        rec = load(path) or {}
        env = (rec.get("observations") or {}).get("environment") or {}
        lines += [f"### P13 TLS stack: {path.stem} — {rec.get('verdict')}", "",
                  f"{cell(env.get('platform'), 120)}; Python {env.get('python')}; {cell(env.get('openssl'), 60)}", "",
                  "| Check | Verdict | Detail |", "|---|---|---|"]
        for c in rec.get("checks") or []:
            lines.append(f"| {cell(c.get('name'), 80)} | {c.get('verdict')} | {cell(c.get('detail'), 200)} |")
        lines.append("")
    return lines


def main() -> int:
    out = []
    for arg in sys.argv[1:]:
        folder = Path(arg)
        if folder.is_file():
            folder = folder.parent
        out += render_probes(folder) + render_tls(folder)
    text = "\n".join(out) if out else "Gate 1: no report.json or p13-*.json found."
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Gate 0: render report.json as a short Markdown table.

Usage: python summarize.py gate0-out/report.json
Prints the table and appends it to the file named by GITHUB_STEP_SUMMARY, if set.
The full facts stay in report.json; each row shows only the check's one-line summary.
"""
import json
import os
import sys


def cell(text, limit: int = 400) -> str:
    """One table cell: a single line, clipped, with `|` escaped."""
    text = " ".join(str(text or "").split())
    if len(text) > limit:
        text = text[:limit] + " ..."
    return text.replace("|", "\\|")


def render(report: dict) -> str:
    env = report.get("environment") or {}
    inputs = report.get("inputs") or {}
    lines = [
        f"### Gate 0 on {report.get('runner')}",
        "",
        f"Image {env.get('ImageOS')} {env.get('ImageVersion')}; requested {inputs.get('distribution')} "
        f"on WSL{inputs.get('wsl_version_requested')}; setup-wsl step: {inputs.get('setup_wsl_outcome')}; "
        f"finished: {report.get('finished_utc', 'no (the probe stopped early)')}.",
        "",
        "| Check | Status | Result |",
        "|---|---|---|",
    ]
    # Sections appear in the order the probe ran them. A section without a status was cut off.
    for name, sec in (report.get("sections") or {}).items():
        note = sec.get("summary") or sec.get("reason") or sec.get("error") or ""
        lines.append(f"| {name} | {sec.get('status', 'unfinished')} | {cell(note)} |")
    lines += ["", f"Full facts: artifact `gate0-{report.get('runner')}`, files report.json and logs/."]
    return "\n".join(lines) + "\n"


def main() -> int:
    path = sys.argv[1] if len(sys.argv) > 1 else "gate0-out/report.json"
    try:
        with open(path, encoding="utf-8") as f:
            text = render(json.load(f))
    except (OSError, ValueError) as e:
        text = f"### Gate 0\n\nNo readable report at `{path}`: {e}. See the probe step's log.\n"
    print(text)
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as f:
            f.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

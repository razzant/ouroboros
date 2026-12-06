#!/usr/bin/env python3
"""Writes the qualification table to the job summary (or stdout)."""
from __future__ import annotations

import json
import os
import sys


def main() -> int:
    path = sys.argv[1]
    try:
        report = json.load(open(path, encoding="utf-8"))
    except (OSError, ValueError) as exc:
        text = f"## windows-peer-qual\n\nno report: {exc}\n"
    else:
        rows = [f"| {name} | {rec.get('status')} | {rec.get('seconds', '')} | {str(rec.get('reason', ''))[:160]} |"
                for name, rec in report.get("scenarios", {}).items()]
        text = ("## windows-peer-qual — verdict: " + str(report.get("verdict", "incomplete")) + "\n\n"
                "| scenario | status | s | reason |\n|---|---|---|---|\n" + "\n".join(rows) + "\n\n"
                + "\n".join(f"- {d}" for d in report.get("disclosures", [])) + "\n")
    target = os.environ.get("GITHUB_STEP_SUMMARY")
    if target:
        with open(target, "a", encoding="utf-8") as fh:
            fh.write(text)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

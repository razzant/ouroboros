#!/usr/bin/env python3
"""Gate 0: render report.json as a short Markdown table.

Usage: python summarize.py gate0-out/report.json
Prints the table and appends it to the file named by GITHUB_STEP_SUMMARY, if set.
The full facts stay in report.json; each row shows only the check's one-line summary.
A second table lists the extension checks (G0-a..G0-i, probe_ext.py) with the PLAN.md §2
item each one answers and its `facts`, the few values the decision table needs.
"""
import json
import os
import sys

# Extension sections -> the PLAN.md §2 check and decision-table rows they answer.
PLAN_ITEMS = {
    "g0_setup": "shared setup (user config, spaced door)",
    "g0i_env_bisect": "G0-i, row 7 (env allowlist)",
    "g0a_production_argv": "G0-a, rows 1 and 3",
    "g0b_default_config_agent": "G0-b, row 7",
    "g0c_nested_return": "G0-c, row 1",
    "g0d_tcp_attribution": "G0-d, row 6",
    "g0e_suspended_job": "G0-e, row 8",
    "g0f_ssh_G": "G0-f, row 5",
    "g0g_remote_cli": "G0-g, row 9",
    "g0h_negatives": "G0-h, rows 2 and 3",
}


def facts_text(facts) -> str:
    if not isinstance(facts, dict):
        return str(facts or "")
    return "; ".join(f"{k}={json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v}"
                     for k, v in facts.items())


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
    sections = report.get("sections") or {}
    for name, sec in sections.items():
        note = sec.get("summary") or sec.get("reason") or sec.get("error") or ""
        lines.append(f"| {name} | {sec.get('status', 'unfinished')} | {cell(note)} |")
    ext = [(name, sec) for name, sec in sections.items() if name in PLAN_ITEMS]
    if ext:
        lines += ["", "#### Extension checks: decision facts (PLAN.md §2)", "",
                  "| Check | Plan item | Status | Facts |", "|---|---|---|---|"]
        for name, sec in ext:
            facts = sec.get("facts") or sec.get("reason") or sec.get("error") or ""
            lines.append(f"| {name} | {PLAN_ITEMS[name]} | {sec.get('status', 'unfinished')} | "
                         f"{cell(facts_text(facts), 900)} |")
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

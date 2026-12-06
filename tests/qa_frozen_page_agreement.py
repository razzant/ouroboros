"""Evaluate the witness's ``_agreement`` on saved flow records, without pytest, SQLite work or product imports.

Usage: python -I offline_agreement.py <witness.py> <evidence-dir> <summary-out.json> [--flows A,B,...] [--journal MODE]
Reads every <evidence-dir>/**/flows/<flow>/phases.json (one safe_test run directory, or a parent of several:
one pytest process per flow), runs the witness file's own ``_agreement`` (extracted by ``ast`` with the constants
it reads) and writes its summary; exits 1 when it names a problem. A flow recorded twice is a problem. With
``--flows`` the records must be exactly those flows, each of them run; with ``--journal`` each recorded flow's own
store must have run that journal mode (its ``PRAGMA journal_mode``). A missing flow, an extra one, or one measured
in another journal leaves the package incomplete: a problem, never evidence.
"""
import argparse
import ast
import json
import pathlib
import sys

parser = argparse.ArgumentParser(description="The witness's _agreement on saved flow records.")
parser.add_argument("witness", type=pathlib.Path)
parser.add_argument("evidence", type=pathlib.Path)
parser.add_argument("out", type=pathlib.Path)
parser.add_argument("--flows", default="", help="comma-separated: the records must be exactly these flows, each run")
parser.add_argument("--journal", default="", help="the journal mode every recorded flow's store must have run")
args = parser.parse_args()
tree = ast.parse(args.witness.read_text(encoding="utf-8"))
wanted = {"PHASES", "OFF_PRAGMA", "LATER"}
namespace = {"json": json, "DIALOG": "state/dialog.sqlite"}
body = [node for node in tree.body if isinstance(node, ast.Assign) and any(
    isinstance(target, ast.Name) and target.id in wanted for target in node.targets)]
body += [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_agreement"]
exec(compile(ast.Module(body=body, type_ignores=[]), str(args.witness), "exec"), namespace)
paths = sorted(args.evidence.glob("**/flows/*/phases.json"))
recorded = sorted(path.parent.name for path in paths)
results = {path.parent.name: json.loads(path.read_text(encoding="utf-8")) for path in paths}
problems, summary = namespace["_agreement"](results)
if len(results) != len(paths):
    problems.append(f"a flow recorded twice: {[str(path) for path in paths]}")
expected = sorted(flow for flow in args.flows.split(",") if flow)
if expected and recorded != expected:
    problems.append(f"flows recorded {recorded}, expected exactly {expected}")
problems += [f"{flow} did not run (same_as_native)" for flow in expected
             if results.get(flow, {}).get("same_as_native")]
journal = args.journal.upper()
for flow, result in sorted(results.items()) if journal else ():
    ran_in = str((result.get("store") or {}).get("journal_mode", "")).upper()
    if ran_in != journal:
        problems.append(f"{flow}: its store ran {ran_in or 'no journal'}, not {journal}")
summary["problems"] = problems
summary["evaluated"] = {"offline": True, "witness": args.witness.name, "expected_flows": expected or None,
                        "expected_journal": journal or None,
                        "records": [path.relative_to(args.evidence).as_posix() for path in paths]}
args.out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
print(json.dumps({"problems": problems, "comparison": summary["comparison"]}, indent=2, sort_keys=True))
sys.exit(1 if problems else 0)

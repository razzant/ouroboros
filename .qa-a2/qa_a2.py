#!/usr/bin/env python3
"""A2 temporary QA: freeze real pytest IDs, replay and settle every phase.

Run from the clean product checkout root, except detach (QA branch checkout).
Only `freeze` is for the operator's configured, disposable collection checkout.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

SUITES = {
    "size": (
        "tests/test_smoke.py", "tests/test_reference_book_budgets.py", "tests/test_repo_health_smoke.py",
    ),
    "static": (
        "tests/test_docs_sync.py", "tests/test_generated_inventories.py", "tests/test_architecture_facts.py",
        "tests/test_domain_manifest.py", "tests/test_domain_report.py",
        "tests/test_status_marks_static.py", "tests/test_web_typography_static.py", "tests/test_design_system_css_static.py",
    ),
    "layout": ("tests/test_task_map_layout.py",),
    "browser": (
        "tests/test_task_map_browser.py", "tests/test_task_map_cold_continue_browser.py",
        "tests/test_task_card_b_browser.py::test_a_narrow_root_over_its_map_keeps_its_two_rows_before_any_telemetry",
        "tests/test_task_card_b_browser.py::test_root_cards_compose_head_whole_text_and_one_foot_band",
        "tests/test_task_card_b_browser.py::test_root_card_live_terminal_and_reload_keep_one_composition",
        "tests/test_task_card_b_browser.py::test_a_swarm_receipt_stands_on_its_own_line_above_the_foot_band",
        "tests/test_task_card_b_browser.py::test_a_root_proven_solo_closes_its_foot_and_an_open_fact_reopens_it",
        "tests/test_task_card_b_browser.py::test_a_place_born_card_says_the_place_what_called_it_and_who_under_its_name",
        "tests/test_task_card_b_browser.py::test_a_main_portal_keeps_its_own_composition",
        "tests/test_task_card_b_browser.py::test_a_translated_install_says_its_own_details_on_the_card_and_its_lines",
        "tests/test_main_background_deck_browser.py::test_main_map_pick_does_not_open_its_stack_or_fold_the_neighbor",
        "tests/test_chat_history_paging_browser.py::test_history_details_selection_replay_and_project_reopen",
        "tests/test_ui_smoke_status_attention.py",
        "tests/test_result_review_cards_browser.py::test_a_late_pass_repaints_a_finished_child_card_through_its_own_terminal_path",
        "tests/test_ui_smoke_playwright.py::test_ui_smoke_live_card_mutations_preserve_viewport",
        "tests/test_ui_smoke_playwright.py::test_ui_smoke_live_cards_keep_usable_geometry_at_depth_and_in_project_panel",
        "tests/test_ui_smoke_nested_cards.py",
        "tests/test_card_model_browser.py::test_a_works_model_on_its_card_the_fallback_and_a_changed_main",
        "tests/test_verification_check_row_browser.py::test_failed_check_row_live_expanded_finished_and_replayed",
        "tests/test_chat_row_gestures_browser.py::test_a_line_inside_a_work_card_answers_for_the_target_the_reader_meant",
    ),
}
NODE_FILES = tuple(f"web/tests/{name}.test.js" for name in (
    "chat_row_menu", "chat_row_sleep", "chat_history_reveal", "chat_relay_deck", "chat_activity_block",
    "status_marks", "status_marks_cards", "harness_presentation", "task_activity_projection", "task_presentation",
    "work_portal", "work_status", "card_model", "task_control_menu", "verification_check_row", "no_undef",
    "chat_cap_rebuild", "chat_reconnect_history", "ui_primitives", "chat_dom_fixture",
))
PHASES = {"setup", "call", "teardown"}
LIMIT = {"inventories": 360, "size": 1080, "static": 600, "layout": 360, "node": 600, "browser": 7200}


class Refused(ValueError):
    """An operator-actionable diagnostic that is safe to print publicly."""


def require(condition, message):
    if not condition:
        raise Refused(message)


def git(*args):
    return subprocess.check_output(["git", "--no-optional-locks", *args], text=True).strip()


def sha(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value), "Expected a full Git SHA")
    return value


def bind(base, product, tree):
    require(git("rev-parse", "--show-prefix") == "", "Run from the checkout root")
    require(git("rev-parse", "HEAD") == sha(product), "Product commit does not match")
    require(git("rev-parse", "HEAD^{tree}") == sha(tree), "Product tree does not match")
    require(git("status", "--porcelain", "--untracked-files=no") == "", "Tracked checkout/index is dirty")
    require(sha(base) != product, "Base and product are identical")
    check = subprocess.run(["git", "merge-base", "--is-ancestor", base, product], stderr=subprocess.DEVNULL)
    require(check.returncode == 0, "Actual PR base is missing/not an ancestor: qualify a fresh composition")


def write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def belongs(node, target):
    return node == target or node.startswith(target + "::") or node.startswith(target + "[")


def ids(values, lane):
    require(isinstance(values, list) and bool(values), f"{lane}: empty/missing ID list")
    require(all(isinstance(x, str) and x.startswith("tests/") and x.isprintable() and
                any(belongs(x, target) for target in SUITES[lane]) for x in values), f"{lane}: invalid ID")
    require(len(set(values)) == len(values), f"{lane}: duplicate IDs")
    require(all(any(belongs(x, target) for x in values) for target in SUITES[lane]), f"{lane}: empty selector")
    if lane == "browser":
        for module in SUITES[lane][:2]:  # Full map and cold-Continue suites have real two-engine parametrizations.
            for engine in ("chromium", "webkit"):
                require(any(belongs(x, module) and re.search(rf"\[[^\]]*\b{engine}\b", x) for x in values),
                        f"{module}: no collected {engine} witness")
    return sorted(values)


def command(argv, timeout, tmp, env=None):
    # Keep raw exception bodies and captured stdout/stderr away from the public job log/artifact.
    with (tmp / "process.log").open("wb") as out:
        rc = subprocess.run([sys.executable, "-I", "-S", "scripts/safe_test.py", "--timeout", str(timeout),
                             "--evidence-dir", str(tmp / "private"), "--", *argv],
                            env=env, stdout=out, stderr=subprocess.STDOUT).returncode
    if rc and os.environ.get("GITHUB_ACTIONS") == "true":
        # Only source coordinates from this checkout. No exception text or private logs.
        text = (tmp / "process.log").read_text(encoding="utf-8", errors="replace")
        for file, number in dict.fromkeys(re.findall(r"^(tests/[\w/]+\.py):(\d+):", text, re.M)):
            if file.startswith("tests/") and Path(file).is_file():
                print(f"  traceback: {file}:{number}")
    return rc if rc >= 0 else 128 - rc


def pytest(lane, base, tmp, frozen=None, collecting=False):
    env = dict(os.environ, OUROBOROS_RUN_UI_SMOKE="1", OUROBOROS_EXPECT_BROWSER_ENGINES="chromium,webkit")
    env.pop("OUROBOROS_UI_BROWSER_ENGINE", None)
    if lane == "size":
        # This branch push is not the comparison range used by the size gate.
        env.pop("GITHUB_EVENT_NAME", None)
    if lane in ("layout", "browser") and not collecting:
        node = pinned_node()
        env.update(PATH=str(node.parent) + os.pathsep + env["PATH"], PLAYWRIGHT_NODEJS_PATH=str(node))
    evidence = tmp / "pytest-projection"
    argv = [sys.executable, "-m", "pytest", "-o", "addopts=", "-p", "no:cacheprovider", "-q",
            "--timeout=240", "--tb=short", "--ci-evidence-dir", str(evidence)]
    if collecting:
        argv += ["--collect-only"]
    else:
        listing = tmp / "frozen.ids"
        listing.write_text("\n".join(frozen) + "\n", encoding="utf-8")
        argv += ["--ci-listed", str(listing)]
    if lane == "size":
        # safe_test scrubs parent controls. Set these explicitly *inside* the disposable child.
        argv = ["env", "-u", "GITHUB_EVENT_NAME", f"OURO_SIZE_RATCHET_BASE_REF={base}",
                "OURO_BOOK_GROWTH_MODE=block", *argv, "-m", "size_ratchet"]
    rc = command([*argv, *SUITES[lane]], 150 if collecting else LIMIT[lane], tmp, env)
    return rc, evidence / "results.json"


def read_results(path):
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(result, dict) and result.get("format") == 1 and all(
            isinstance(result.get(key), list) for key in ("reports", "collection_failures", "collection_skips")
        ):
            return result
    except (OSError, ValueError):
        pass
    return None


def collect(base, scratch):
    result = {}
    for lane in SUITES:
        tmp = scratch / f"collect-{lane}"
        tmp.mkdir()
        rc, path = pytest(lane, base, tmp, collecting=True)
        data = read_results(path)
        require(rc == 0 and data and data.get("session_exit_code") == 0 and not data.get("collection_failures")
                and not data.get("collection_skips"), f"{lane}: collect incomplete (exit {rc})")
        result[lane] = ids(data.get("selected_nodeids"), lane)
        require(data.get("tests_collected") == len(result[lane]), f"{lane}: collect count disagrees with IDs")
    return result


def reconcile(data, frozen):
    want = set(frozen)
    seen = {node: {} for node in frozen}
    subtests = {}
    unexpected, duplicates, invalid = 0, 0, 0
    collected = (data or {}).get("selected_nodeids")
    collection_matches = (isinstance(collected, list) and all(isinstance(x, str) for x in collected)
                          and len(collected) == len(frozen) and set(collected) == want)
    for row in (data or {}).get("reports", []):
        if not isinstance(row, dict):
            invalid += 1
            continue
        node = row.get("nodeid")
        if not isinstance(node, str) or node not in want:
            unexpected += 1
            continue
        phase, outcome = row.get("phase"), row.get("outcome")
        if not isinstance(phase, str) or phase not in PHASES | {"crash"} or outcome not in ("passed", "failed", "skipped"):
            invalid += 1
            continue
        if row.get("wasxfail") is not None and outcome != "failed":
            outcome = "xfailed" if outcome == "skipped" else "xpassed"
        if row.get("is_subtest") is True:
            subtests.setdefault(node, []).append({"phase": phase, "outcome": outcome})
            continue
        if phase in seen[node]:
            duplicates += 1
        error = row.get("error_type")
        seen[node][phase] = {"outcome": outcome}
        if isinstance(error, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,79}", error):
            seen[node][phase]["error_type"] = error
    passed = sum(set(phases) == PHASES and all(p["outcome"] == "passed" for p in phases.values())
                 and all(p["outcome"] == "passed" and p["phase"] in PHASES for p in subtests.get(node, ()))
                 for node, phases in seen.items())
    faults = {"unexpected_reports": unexpected, "duplicate_phases": duplicates, "invalid_reports": invalid,
              "collection_matches": collection_matches, "collection_count": (data or {}).get("tests_collected"),
              "collection_failures": len((data or {}).get("collection_failures", [])),
              "collection_skips": len((data or {}).get("collection_skips", [])),
              "unmatched": len((data or {}).get("listed", {}).get("unmatched", [])),
              "missing_phases": sum(len(PHASES - phases.keys()) for phases in seen.values()),
              "outcomes_by_phase": dict(Counter(f"{phase}:{fact['outcome']}" for phases in seen.values()
                                                for phase, fact in phases.items())),
              "unreported_cases": sum(not phases for phases in seen.values())}
    code = (data or {}).get("session_exit_code")
    ok = (code == 0 and passed == len(frozen) and collection_matches and faults["collection_count"] == len(frozen)
          and not any((unexpected, duplicates, invalid, faults["collection_failures"], faults["collection_skips"], faults["unmatched"])))
    return {"projection_present": data is not None, "pytest_exit": code, "expected": len(frozen),
            "passed_cases": passed, "checks": faults, "reports": seen, "subtests": subtests}, ok


def pinned_node():
    node = Path("node-standalone/bin/node").resolve()
    require(node.is_file() and os.access(node, os.X_OK), "Pinned Node is not installed")
    return node


def run(lane, plan, tmp):
    if lane in SUITES:
        rc, path = pytest(lane, plan["base"], tmp, frozen=plan["pytest"][lane])
        facts, ok = reconcile(read_results(path), plan["pytest"][lane])
        return rc, ok, facts
    if lane == "inventories":
        rc = command([sys.executable, "scripts/regenerate_inventories.py", "--check"], LIMIT[lane], tmp)
        return rc, rc == 0, {}
    node = pinned_node()
    version = subprocess.check_output([str(node), "--version"], text=True).strip()
    require(re.fullmatch(r"v\d+\.\d+\.\d+", version), "Invalid Node version")
    rc = command([str(node), "--test", "--test-concurrency=1", "--test-timeout=120000",
                  "--test-reporter=tap", *NODE_FILES], LIMIT[lane], tmp)
    raw = (tmp / "process.log").read_text(encoding="utf-8", errors="replace")
    counts = {k: re.findall(rf"^# {k} (\d+)$", raw, flags=re.M) for k in ("tests", "pass", "fail", "skipped", "todo", "cancelled")}
    counts = {k: int(v[0]) if len(v) == 1 else None for k, v in counts.items()}
    ok = bool(counts["tests"]) and counts["tests"] == counts["pass"] and all(counts[k] == 0 for k in ("fail", "skipped", "todo", "cancelled"))
    return rc, ok, {"node_version": version, "suite_files": list(NODE_FILES), "tap_totals": counts}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("freeze", "detach", "verify", "run"))
    cli.add_argument("manifest", type=Path)
    cli.add_argument("lane", nargs="?", choices=tuple(LIMIT))
    cli.add_argument("--base")
    cli.add_argument("--tree")
    cli.add_argument("--scratch", type=Path, help="Operator freeze only; private scratch outside Git")
    args = cli.parse_args()
    require((args.mode == "run") == bool(args.lane), "A lane is required only for run")
    if args.mode == "freeze":
        product = git("rev-parse", "HEAD")
        bind(sha(args.base), product, sha(args.tree))
        require(args.scratch is not None and args.scratch.is_dir(), "Supply an existing private scratch directory")
        require(not any((parent / ".git").exists() for parent in (args.scratch.resolve(), *args.scratch.resolve().parents)),
                "Private scratch must be outside Git")
        require(not args.manifest.exists(), "Freeze destination already exists; use a new name")
        scratch = Path(tempfile.mkdtemp(prefix="a2-freeze-", dir=args.scratch))
        print(f"Private freeze receipts: {scratch}", flush=True)
        plan = {"base": args.base, "product": product, "tree": args.tree, "pytest": collect(args.base, scratch),
                "node_files": list(NODE_FILES)}
        bind(plan["base"], plan["product"], plan["tree"])
        write(args.manifest, plan)
        print("Frozen " + ", ".join(f"{lane}={len(nodes)}" for lane, nodes in plan["pytest"].items()))
        return 0

    body = args.manifest.read_bytes()
    plan = json.loads(body)
    base, product, tree = (sha(plan[k]) for k in ("base", "product", "tree"))
    digest = hashlib.sha256(body).hexdigest()
    require(set(plan["pytest"]) == set(SUITES) and plan["node_files"] == list(NODE_FILES), "Manifest lanes drifted")
    for lane, frozen in plan["pytest"].items():
        require(frozen == ids(frozen, lane), f"{lane}: manifest IDs are not sorted")
    if args.mode == "detach":
        require(git("rev-list", "--parents", "-n1", "HEAD").split()[1:] == [product],
                "QA branch must have precisely one workflow commit on the frozen product SHA")
        subprocess.run(["git", "-c", "advice.detachedHead=false", "checkout", "--detach", "--quiet", product], check=True)
    bind(base, product, tree)
    receipt = dict(base=base, product=product, tree=tree, manifest_sha256=digest)
    safe = Path(os.environ["RUNNER_TEMP"]) / "a2-safe"
    if args.mode == "detach":
        write(safe / "identity.json", receipt)
        print(f"Bound product {product}, base {base}, tree {tree}, case manifest {digest}")
        return 0
    tmp = Path(tempfile.mkdtemp(prefix=f"a2-{args.mode}-", dir=os.environ["RUNNER_TEMP"]))
    if args.mode == "verify":
        actual = collect(base, tmp)
        diff = {k: {"missing": len(set(plan["pytest"][k]) - set(v)), "extra": len(set(v) - set(plan["pytest"][k]))}
                for k, v in actual.items()}
        ok = actual == plan["pytest"]
        write(safe / "collection.json", dict(receipt, ok=ok, counts={k: len(v) for k, v in actual.items()}, diff=diff))
        print("Exact-ID collection " + ("matched" if ok else "differed") + ": " +
              ", ".join(f"{k}={len(v)}" for k, v in actual.items()))
        return 0 if ok else 1
    rc, ok, facts = run(args.lane, plan, tmp)
    write(safe / f"{args.lane}.json", dict(receipt, safe_test_exit=rc, ok=bool(ok and rc == 0), **facts))
    counts = f"; passed {facts['passed_cases']}/{facts['expected']}" if "expected" in facts else ""
    print(f"{args.lane}: launcher exit {rc}; evidence {'complete/pass' if ok and rc == 0 else 'red/incomplete'}{counts}")
    return rc or (0 if ok else 1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, KeyError, TypeError, AttributeError, OSError, subprocess.CalledProcessError) as error:
        if sys.argv[1:2] == ["freeze"]:
            print(f"Freeze refused: {error}", file=sys.stderr)
        else:
            print("QA refused: " + (str(error) if isinstance(error, Refused) else type(error).__name__), file=sys.stderr)
        raise SystemExit(2)

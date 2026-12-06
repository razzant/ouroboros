"""One Ubuntu QA selection, two recovery paths side by side. identity/report are stdlib-only; test is run by safe_test."""

import hashlib
import json
import os
import re
import struct
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
QA_REF = "refs/heads/qual/checkpoint-ubuntu-r5-once"
BROWSER_FILE = "tests/test_archive_recovery_status_browser.py"
OVERLAY = {
    ".github/workflows/qual-checkpoint-ubuntu.yml",
    "qa-checkpoints/run.py",
    "qa-checkpoints/subject.json",
    BROWSER_FILE,
}
B7_FILE = "tests/test_cost_contract.py"
ENGINES = ("chromium", "webkit")
THEMES = ("light", "dark")
B7_PHASES = ("rest", "work", "unrelated", "money", "drive")
# The two work lists this run keeps: the frozen archive after a crash, and the root's own pause.
SCENARIOS = {
    "frozen": {
        "projection": "3814-frozen-archive-projection.json",
        "frames": "3814-frozen-archive-work-list-{theme}.png",
        "rows": {"frozen-archive-wait", "frozen-archive-held", "frozen-ordinary-queued"},
    },
    "pause": {
        "projection": "3814-root-pause-projection.json",
        "frames": "3814-root-pause-work-list-{theme}.png",
        "rows": {"root-pause-wait", "root-pause-held", "root-pause-queued"},
    },
}


def case(label, path, function, **params):
    return {"label": label, "selector": f"{path}::{function}", "params": params}


SHARED = "tests/test_working_checkpoint_shared.py"
KEEP = "tests/test_worked_copy_retirement.py"
RETURN = "tests/test_execution_timeout_carry.py"
CASES = (
    case("earliest-source", SHARED, "test_three_folds_still_name_and_restore_the_earliest_packed_source"),
    case("ack-after-replace", SHARED, "test_reused_parts_never_ack_new_owner_words_before_replace"),
    *(case(f"keep-{arrives}", KEEP, "test_keep_covers_the_first_working_checkpoint_published_before_custody",
           arrives=arrives) for arrives in ("before_inventory", "before_custody")),
    *(case(f"keep-first-{when}", KEEP, "test_keep_pins_first_state_while_the_same_loop_keeps_rolling", when=when)
      for when in ("before_first", "after_ready")),
    *(case(f"keep-replace-{link_error}", KEEP,
           "test_keep_failed_atomic_replacement_leaves_the_canonical_checkpoint_readable", link_error=link_error)
      for link_error in ("native", "linkless", "no_nofollow")),
    case("reuse-unchanged-encoding", SHARED, "test_reuse_does_not_replace_sorted_identity_with_ordered_identity"),
    case("restore-pending-digest-in-fresh-queue", RETURN, "test_a_second_planned_restart_names_a_successor_still_owed_its_digest"),
    case("definitive-missing-part", RETURN, "test_restart_return_keeps_its_exact_checkpoint_before_a_worker_gets_it",
         outcome="lost-packed-part"),
    case("archive-index-busy", RETURN, "test_crash_retry_waits_for_a_checkpoint_part_in_another_tasks_pack", index="busy"),
    case("refusal-result-retry", RETURN, "test_a_busy_result_gets_the_duty_refusal_on_a_later_pass_without_a_new_read",
         later="none"),
    case("second-boot-and-resume", RETURN, "test_a_slow_successful_archive_read_holds_no_launch_and_decides_once",
         control="second_boot"),
    *(case(f"launch-ordinary-neighbour-{answer}", RETURN,
           "test_a_successor_the_outbox_refuses_leaves_the_one_slot_to_its_neighbour_on_the_admission_lane", answer=answer)
      for answer in ("unreadable", "owed")),
    *(case(f"launch-answer-{answer}", RETURN, "test_an_answer_registered_during_the_launch_read_sends_no_second_attempt", answer=answer)
      for answer in ("owed", "delivered", "unreadable", "none")),
    *(case(f"pause-loss-after-restart-{later}", RETURN,
           "test_a_decided_pause_loss_keeps_its_owed_write_over_an_unreadable_record_at_the_next_restart", later=later)
      for later in ("none", "stop", "answer", "park")),
    case("prior-answer-during-background-read", RETURN, "test_an_answer_registered_during_the_decision_read_keeps_the_attempt_held"),
    case("true-second-boot-owed-refusal", RETURN, "test_a_refusal_still_owed_to_its_result_survives_an_ordinary_save_and_load", later="none"),
    case("verified-bytes-stop-copy-search", "tests/test_answer_path_addressed_reads.py", "test_a_verdict_on_the_blob_ends_its_copies_and_a_copy_s_wrong_record_yields_the_next"),
    case("real-work-projection", "tests/test_work_projection_web_fixture.py", "test_the_web_fixture_is_the_servers_projection"),
    *(case(f"frozen-list-{engine}", BROWSER_FILE, "test_frozen_archive_recovery_in_main", room_ui=engine)
      for engine in ENGINES),
    *(case(f"pause-list-{engine}", BROWSER_FILE, "test_root_pause_recovery_in_main", room_ui=engine)
      for engine in ENGINES),
    case("b7-rest", B7_FILE, "test_b7_each_duty_rests_on_its_second_pass", measured=30, name="archive_recovery"),
    *(case(f"b7-{phase}", B7_FILE, "test_b7_each_duty_costs_the_same_after_unrelated_activity",
           measured=30, phase=phase, name="archive_recovery") for phase in ("unrelated", "money", "drive")),
    case("b7-work", B7_FILE, "test_b7_each_duty_works_again_when_its_input_changes", measured=30,
         name="archive_recovery"),
    case("b7-inventory", B7_FILE, "test_b7_every_duty_has_a_companion"),
)


def put(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")


def get(path):
    return json.loads(path.read_text(encoding="utf-8"))


def git(*argv):
    return subprocess.check_output(["git", *argv], cwd=REPO, text=True).strip()


def identity(out):
    pin = get(REPO / "qa-checkpoints/subject.json")
    product, tree = (pin[key] for key in ("product_commit", "product_tree"))
    if not all(re.fullmatch(r"[0-9a-f]{40}", value) for value in (product, tree)):
        raise ValueError("Supply the full independently selected product commit and tree, not a ref.")
    head = git("rev-parse", "HEAD")
    if os.environ.get("GITHUB_EVENT_NAME") != "push" or os.environ.get("GITHUB_RUN_ATTEMPT") != "1":
        raise ValueError("Only the first run of a push to the explicit QA ref is admissible.")
    if (os.environ.get("GITHUB_REF"), os.environ.get("GITHUB_SHA")) != (QA_REF, head):
        raise ValueError("Not the pushed commit of the explicit QA ref.")
    if git("rev-list", "--parents", "-n", "1", head).split() != [head, product]:
        raise ValueError("QA must be one single-parent commit on the exact pinned product commit.")
    if git("rev-parse", f"{product}^{{tree}}") != tree:
        raise ValueError("Pinned product tree does not match the parent commit.")
    changes = {tuple(line.split("\t")) for line in git("diff", "--name-status", "--no-renames", product, head).splitlines()}
    if changes != {("A", path) for path in OVERLAY} or git("status", "--porcelain"):
        raise ValueError(f"QA overlay is not exactly the named additions in a clean checkout: {sorted(changes)}")
    put(out / "identity.json", {"product_commit": product, "product_tree": tree, "qa_commit": head,
                                "qa_tree": git("rev-parse", "HEAD^{tree}"), "qa_additions": sorted(OVERLAY)})


def test(out):
    import sqlite3
    from importlib.metadata import version

    pin = get(out / "identity.json")
    if pin["qa_commit"] != git("rev-parse", "HEAD") or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Checkout moved or tracked files changed after identity check.")
    if not sys.platform.startswith("linux") or not os.environ.get("OUROBOROS_TEST_TEMP_ROOT"):
        raise ValueError("Only run on the authorized Linux runner through scripts/safe_test.py.")
    if (out / "selection.json").exists():
        raise ValueError("Refusing to mix two attempts' observations.")
    os.environ["OUROBOROS_UI_EVIDENCE_DIR"] = str(out / "ui")
    node = os.environ.get("PLAYWRIGHT_NODEJS_PATH")
    if node != str(REPO / "node-standalone/bin/node"):
        raise ValueError("Expected the explicitly pinned Playwright driver Node.")
    put(out / "runtime.json", {"python": sys.version.split()[0], "sqlite": sqlite3.sqlite_version,
                               "playwright": version("playwright"),
                               "node": subprocess.check_output([node, "--version"], text=True).strip()})
    sys.path.insert(0, str(REPO))  # like python -m pytest from the checked-out product
    import pytest

    class Evidence:
        @pytest.hookimpl(trylast=True)
        def pytest_collection_modifyitems(self, config, items):
            rows, picked, problems = [], [], []
            for target in CASES:
                hits = [item for item in items
                        if item.nodeid.split("[", 1)[0] == target["selector"]
                        and getattr(getattr(item, "callspec", None), "params", {}) == target["params"]]
                rows.append({**target, "matched": [item.nodeid for item in hits]})
                if len(hits) == 1:
                    picked.append(hits[0])
                else:
                    problems.append(f"{target['label']}: expected 1 exact item, collected {len(hits)}")
            if len({item.nodeid for item in picked}) != len(picked):
                problems.append("duplicate collected node id")
            put(out / "selection.json", {"cases": rows, "problems": problems})
            if problems:
                raise pytest.UsageError("; ".join(problems))
            keep = set(picked)
            config.hook.pytest_deselected(items=[item for item in items if item not in keep])
            items[:] = picked  # consumer witnesses / browsers first; one instance of the cost fixture last

        @pytest.hookimpl(hookwrapper=True)
        def pytest_runtest_makereport(self, item, call):
            result = yield
            report = result.get_result()
            path = out / "b7-counters.json"
            if report.when != "call" or "measured" not in item.funcargs or path.exists():
                return
            measured = item.funcargs["measured"]
            if not isinstance(measured, dict) or measured.get("large") != 30:
                return
            counters = {}
            for size in (1, 30):
                passes = measured.get(size, {}).get("duties", {}).get("archive_recovery", {})
                for_size = counters.setdefault(str(size), {})
                for phase in B7_PHASES:
                    counts = (passes.get(phase) or {}).get("counts")
                    if isinstance(counts, dict):
                        for_size[phase] = counts
            put(path, {"duty": "archive_recovery", "from_node": item.nodeid, "counts": counters})

        def pytest_runtest_logreport(self, report):
            row = {"nodeid": report.nodeid, "phase": report.when, "outcome": report.outcome,
                   "xfail": bool(getattr(report, "wasxfail", False))}
            with (out / "phases.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    selectors = list(dict.fromkeys(target["selector"] for target in CASES))
    code = int(pytest.main(["-q", "-rs", "--tb=short", "-o", "addopts=", "-p", "no:xdist",
                            "-p", "no:cacheprovider", "--junitxml", str(out / "cases.xml"), *selectors], plugins=[Evidence()]))
    put(out / "pytest-exit.json", {"exit_code": code})
    return code


def report(out, suite):
    errors = []

    def read(name, default):
        try:
            return get(out / name)
        except (OSError, ValueError) as error:
            errors.append(f"{name}: missing or unreadable ({type(error).__name__})")
            return default

    pin = read("identity.json", None)
    selection = read("selection.json", {})
    terminal = read("pytest-exit.json", {})
    runtime = read("runtime.json", None)
    if suite != "success" or terminal.get("exit_code") != 0:
        errors.append(f"terminal suite={suite}, pytest exit={terminal.get('exit_code')!r}")
    if selection.get("problems"):
        errors.extend(selection["problems"])
    by_label = {row["label"]: row for row in selection.get("cases", [])}
    try:
        phases = []
        for line in (out / "phases.jsonl").read_text(encoding="utf-8").splitlines():
            try:
                phases.append(json.loads(line))
            except ValueError:
                errors.append("phases.jsonl contains an unreadable event")
    except OSError:
        errors.append("phases.jsonl is missing")
    observed = []
    for target in CASES:
        hits = by_label.get(target["label"], {}).get("matched", [])
        node = hits[0] if len(hits) == 1 else None
        events = [row for row in phases if row["nodeid"] == node]
        status = ("not_observed" if not events else "failed" if any(r["outcome"] == "failed" for r in events)
                  else "xfail_or_xpass" if any(r["xfail"] for r in events)
                  else "skipped" if any(r["outcome"] == "skipped" for r in events)
                  else "passed" if [(r["phase"], r["outcome"]) for r in events]
                  == [(phase, "passed") for phase in ("setup", "call", "teardown")] else "incomplete")
        observed.append({**target, "nodeid": node, "status": status, "phases": events})
        if status != "passed":
            errors.append(f"{node or target['label']}: {status}")
    unexpected = {row["nodeid"] for row in phases} - {row["nodeid"] for row in observed}
    if unexpected:
        errors.append(f"Unexpected executed nodes: {sorted(unexpected)}")
    nodes = [row["nodeid"] for row in observed if row["nodeid"] is not None]
    if len(nodes) != len(set(nodes)):
        errors.append("One collected node cannot confirm two different cases")

    counters = read("b7-counters.json", {})
    counts = counters.get("counts", {})
    b7_nodes = {row["nodeid"] for row in observed if row["label"].startswith("b7-") and row["nodeid"] is not None}
    if counters.get("duty") != "archive_recovery" or counters.get("from_node") not in b7_nodes \
            or set(counts) != {"1", "30"} or any(
        set(passes) != set(B7_PHASES) or any(not isinstance(values, dict) for values in passes.values())
        for passes in counts.values()
    ):
        errors.append("B7 duty counters not confirmed for both sizes and all five phases")
    frames = {}
    for engine in ENGINES:
        parent = f"ui/room-work/{engine}/"
        for scenario, plan in SCENARIOS.items():
            projection = read(parent + plan["projection"], {})
            if projection.get("engine") != engine or not projection.get("browser_version") or set(
                projection.get("themes", {})
            ) != set(THEMES):
                errors.append(f"{engine}/{scenario}: engine and both theme observations not confirmed")
            for theme in THEMES:
                rows = projection.get("themes", {}).get(theme, {})
                if set(rows) != plan["rows"]:
                    errors.append(f"{engine}/{scenario}/{theme}: incomplete work-row evidence")
                name = parent + plan["frames"].format(theme=theme)
                try:
                    raw = (out / name).read_bytes()
                    if not (raw.startswith(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
                            and raw.endswith(b"\x00\x00\x00\x00IEND\xaeB`\x82")
                            and struct.unpack(">II", raw[16:24]) == (1100, 722)):
                        raise ValueError("expected a 1100×722 PNG")
                    frames[name] = {"sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
                except (OSError, ValueError, struct.error) as error:
                    errors.append(f"{name}: missing or invalid ({type(error).__name__})")
    if len(frames) != len(ENGINES) * len(THEMES) * len(SCENARIOS):
        errors.append(f"Expected {len(ENGINES) * len(THEMES) * len(SCENARIOS)} frames, kept {len(frames)}")
    put(out / "summary.json", {"automated_checks": "failed" if errors else "passed", "errors": errors,
                               "identity": pin, "runtime": runtime, "suite_outcome": suite, "tests": observed,
                               "png": frames, "visual_inspection": "not_performed_by_automation"})
    if errors:
        print("Incomplete or failed QA:\n" + "\n".join(errors), file=sys.stderr)
    else:
        print(f"Passed {len(observed)} exact test nodes; "
              f"{len(ENGINES) * len(THEMES) * len(SCENARIOS)} frames retained. Visual inspection still required.")
    return int(bool(errors))


if __name__ == "__main__":
    command, dest, *args = sys.argv[1:]
    output = Path(dest)
    if not output.is_absolute():
        raise SystemExit("Evidence destination must be absolute.")
    output.mkdir(parents=True, exist_ok=True)
    if command == "identity" and not args:
        identity(output)
    elif command == "test" and not args:
        raise SystemExit(test(output))
    elif command == "report" and len(args) == 1:
        raise SystemExit(report(output, args[0]))
    else:
        raise SystemExit("Use identity|test DIR, or report DIR SUITE_OUTCOME.")

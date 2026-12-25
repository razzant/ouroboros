"""The post-merge workflow's boundaries (owner decisions 3A, 2026-10-21 and 2026-10-28).

It runs after pushes to `ouroboros` in the official repository only, coalesces merges instead of
cancelling a running check, holds exactly the permissions its hand-over needs, uses no secret but
the workflow token, pins every third-party action by commit and installs no project into the
environment its probe worktrees share. Two legs run the same affected tests: Linux on the shipped
interpreter (WAL) and Windows on setup-python's (PERSIST, as installs updated in place); only the
Linux leg runs what does not depend on the system (ruff F, the size check, the cost contract). A
selection too wide for one Windows machine is shared by several, which decide nothing (#6252).
"""
from __future__ import annotations

from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / ".github/workflows/post-merge.yml").read_text(encoding="utf-8")
WORKFLOW = yaml.safe_load(TEXT)
WINDOW = WORKFLOW["jobs"]["window"]
JOB = WORKFLOW["jobs"]["post-merge"]
WINDOWS = WORKFLOW["jobs"]["post-merge-windows"]
PART = WORKFLOW["jobs"]["windows-part"]
STEPS = {step.get("id") or step.get("uses") or step["name"]: step for step in JOB["steps"]}
LEGS = {leg["leg"]: leg for job in (JOB, WINDOWS) for leg in job["strategy"]["matrix"]["include"]}
OFFICIAL = "github.repository == 'razzant/ouroboros' && github.ref == 'refs/heads/ouroboros'"
# GitHub's own limit on one job of a GitHub-hosted runner: six hours, after which it ends the job without a summary.
HOSTED_JOB_MINUTES = 360
# The slowest hosted Windows machine on record (AMD family 25, three checks of 24 December 2026, #6252): minutes a megabyte
# of test source in the parallel pass on four workers, and the most that all else of the test step took there. Measurements,
# not a policy: a slower generation of machines needs a smaller share (scripts/run_tests.py MACHINE_BYTES).
SLOWEST_MINUTES_A_MEGABYTE, REST_OF_THE_STEP = 7.2, 17


def test_it_runs_after_pushes_to_ouroboros_only_and_in_the_official_repository_only():
    triggers = WORKFLOW.get("on", WORKFLOW.get(True))  # PyYAML's YAML 1.1 spelling of "on"
    assert set(triggers) == {"push", "workflow_dispatch"} and triggers["push"] == {"branches": ["ouroboros"]}
    assert triggers["workflow_dispatch"]["inputs"]["base"]["required"] is True
    assert set(WORKFLOW["jobs"]) == {"window", "post-merge", "windows-part", "post-merge-windows"}
    assert WINDOW["if"] == JOB["if"] == OFFICIAL and all(OFFICIAL in " ".join(job["if"].split()) for job in (PART, WINDOWS))
    assert JOB["runs-on"] == "${{ matrix.os }}" and JOB["timeout-minutes"] <= HOSTED_JOB_MINUTES


def test_a_linux_and_a_windows_leg_run_the_journal_modes_fresh_and_updated_installs_run():
    # One job written twice, so that only the Windows leg waits for the machines that help it: Linux waits for none.
    assert JOB["needs"] == "window" and WINDOWS["needs"] == ["window", "windows-part"]
    own = {"needs", "if", "strategy"}
    assert {key: value for key, value in JOB.items() if key not in own} == {key: value for key, value in WINDOWS.items() if key not in own}
    assert all(set(job["strategy"]["matrix"]) == {"include"} for job in (JOB, WINDOWS))
    assert LEGS == {
        "linux": {"os": "ubuntu-latest", "leg": "linux", "interpreter": "shipped", "journal": "WAL",
                  "gates": "--lint --size"},
        "windows": {"os": "windows-latest", "leg": "windows", "interpreter": "setup-python", "journal": "PERSIST",
                    "gates": ""}}
    assert JOB["defaults"] == {"run": {"shell": "bash"}}
    journal = STEPS["The stores run ${{ matrix.journal }} here"]
    assert journal["run"].endswith("sys.exit(mode != sys.argv[1])\" ${{ matrix.journal }}")
    # A drifted runner is an annotation, not the run's conclusion, which every install's update letter
    # reads (ouroboros/update_qualification.py); a red test on either system still is that conclusion.
    assert journal["continue-on-error"] is True and "print(f'::error title=Post-merge journal mode::" in journal["run"]
    assert "continue-on-error" not in next(step for step in JOB["steps"] if step.get("name") == "Publish the result")
    # The tests still run after a wrong journal mode: nothing waits on that step.
    order = [step.get("id") or step.get("name") for step in JOB["steps"]]
    later = JOB["steps"][order.index(journal["name"]) + 1:]
    assert all(step.get("if", "").startswith("${{ !cancelled()") for step in later), later
    assert all(journal["name"] not in step.get("if", "") for step in later)


def test_the_windows_leg_is_set_up_as_ci_yml_sets_up_the_same_tests_on_windows():
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    full = {step.get("id") or step.get("name"): step for step in ci["jobs"]["full-test-runs"]["steps"]}
    for name in ("posix_tools", "select_posix_tools"):
        assert {key: STEPS[name][key] for key in ("uses", "with", "run", "shell") if key in STEPS[name]} == {
            key: full[name][key] for key in ("uses", "with", "run", "shell") if key in full[name]}, name
    temp = STEPS["Put Windows test temp on the work disk"]
    assert temp["run"] == full["Put Windows test temp on the work disk"]["run"] and temp["if"] == "${{ runner.os == 'Windows' }}"
    assert JOB["env"]["OUROBOROS_PREFLIGHT_TEST_WORKERS"] == ci["jobs"]["full-test-runs"]["env"]["OUROBOROS_PREFLIGHT_TEST_WORKERS"]
    assert "runner.os == 'Windows'" in STEPS["posix_tools"]["if"]
    selected = STEPS["selected"]
    assert "steps.select_posix_tools.outcome == 'success'" in selected["if"] and "steps.setup_node.outcome" in selected["if"]
    # A full escalation on Windows is deferred to the release matrix, which ci.yml runs in eight shards.
    # A test that reaches its limit there ends the pass, so a slow machine gets three times the usual one.
    assert selected["env"]["ON_WINDOWS"] == "${{ runner.os == 'Windows' && '--defer-full --test-seconds 900' || '' }}"
    assert "--keep-going $ON_WINDOWS " in selected["run"]


def test_merges_coalesce_behind_a_running_check_that_is_never_cancelled():
    assert WORKFLOW["concurrency"] == {"group": "post-merge-${{ github.ref }}", "cancel-in-progress": False}
    assert "concurrency" not in JOB


def test_the_matrix_uses_one_shared_base_and_keeps_the_same_receipt_on_both_systems():
    assert WINDOW["steps"][0]["with"] == {"fetch-depth": 0}
    [choose] = [step for step in WINDOW["steps"] if step.get("id") == "base"]
    assert choose["run"] == 'python3 scripts/post_merge_check.py base --evidence-dir "$RUNNER_TEMP/post-merge-window"'
    assert choose["env"]["BEFORE"] == "${{ github.event.before }}"
    assert choose["env"]["INITIAL_BASE"] == "${{ inputs.base }}"
    # The receipts come before the count of machines, which may fail: the check is one machine's then, and says so.
    *_, receipt, plan, silent = WINDOW["steps"]
    assert receipt["name"] == (
        "Post-merge ${{ fromJSON(steps.base.outputs.window).continuous && 'confirmed' || 'provisional' }} "
        "base ${{ steps.base.outputs.base }}")
    assert plan["id"] == "plan" and plan["continue-on-error"] is True and plan["timeout-minutes"] <= 10
    assert silent["if"] == "${{ !cancelled() && steps.plan.outcome == 'failure' }}" and "::warning title=" in silent["run"]
    # A checkout without a limit hung here, and every later check waited behind it (run 51790282301).
    assert all(step.get("timeout-minutes") for step in WINDOW["steps"] if "uses" in step or "scripts/" in step["run"])
    assert WINDOW["outputs"] == {"window": "${{ steps.base.outputs.window }}",
                                 "parts": "${{ steps.plan.outputs.parts || '[]' }}",
                                 "machines": "${{ steps.plan.outputs.machines || '0' }}"}
    assert JOB["env"]["BASE"] == "${{ fromJSON(needs.window.outputs.window).base }}"
    assert STEPS["base"]["env"] == {"WINDOW": "${{ needs.window.outputs.window }}"}
    assert '"$WINDOW" > "$RUNNER_TEMP/$EVIDENCE_NAME/base.json"' in STEPS["base"]["run"]
    assert "post_merge_check.py base" not in str(JOB["steps"])
    for stage in ("growth", "selected", "classify", "attribute"):
        assert '--base "$BASE"' in STEPS[stage]["run"] and "BASE" not in STEPS[stage].get("env", {})


def test_reruns_use_fresh_evidence_and_carry_each_systems_hand_over():
    assert JOB["env"]["EVIDENCE_NAME"] == "post-merge-${{ github.run_id }}-${{ github.run_attempt }}"
    for name in ("base", "growth", "selected", "classify", "attribute", "route", "cost_contract", "publish"):
        assert "$RUNNER_TEMP/$EVIDENCE_NAME" in STEPS[name]["run"]
    assert any(step.get("name") == "Post-merge replay input ${{ steps.base.outputs.replay }}" for step in WINDOW["steps"])


def test_the_evidence_upload_leaves_the_raw_selection_payloads_on_the_runner():
    """Public diagnostic evidence leaves the runner: each pass's exports (results.json, events.jsonl) and the
    stages' records (base, growth, classification, attribution, routing, summary, the retry, recheck and
    cost-contract sessions). The raw selection payloads stay on it — selection.json, whose record still holds
    the complete inventory, the full inventory-*.jsonl, the probe plugins that carry the scope and the warm's
    file list — together with the `.previous-` copies run_tests.py parks from an earlier attempt of the same
    window: no reader of this artifact consumes them, and the hand-off's own dedicated upload carries the
    validated handoff.json."""
    upload = next(s for s in JOB["steps"] if s.get("name") == "Upload the evidence")
    [include, *excluded] = upload["with"]["path"].splitlines()
    assert include == "${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/"
    assert excluded == [
        "!${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/inventory-*.jsonl",
        "!${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/probe/",
        "!${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/selection.json",
        "!${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/selection.previous-*.json",
        "!${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/warm-files.txt",
    ]


def test_the_window_job_starts_the_check_on_the_runners_bare_interpreter(tmp_path):
    """The window job installs nothing before `python3 scripts/post_merge_check.py base` and the plan of the Windows
    machines: every module they reach must stay stdlib-only, or no leg runs and a wide window gets one machine. A real
    interpreter without site-packages (-S) and the environment (-I) starts them as that job does."""
    import subprocess
    import sys

    from ouroboros.test_selection import FLOOR_TESTS
    from tests.test_preflight_runner import _make_repo

    assert not any("setup-python" in str(step.get("uses", "")) for step in WINDOW["steps"])
    repo = _make_repo(tmp_path, {path: "def test_ok(): pass\n" for path in (*FLOOR_TESTS, "tests/conftest.py")})
    (repo / "server.py").write_text("changed = 1\n", encoding="utf-8")  # asks for the whole suite, which is deferred
    (repo / "tests/test_changed.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    plan = ("import pathlib, runpy, sys; main = runpy.run_path(sys.argv[1])['main']; "
            "main.__globals__['REPO'] = pathlib.Path(sys.argv[2]); sys.exit(main(sys.argv[3:]))")
    for command, said in (([str(ROOT / "scripts/post_merge_check.py"), "base", "--help"], "--evidence-dir"),
                          (["-c", plan, str(ROOT / "scripts/run_tests.py"), str(repo), *WINDOW["steps"][-2]["run"].replace(
                              '"$BASE"', "HEAD").split()[2:]], f"=== {len(FLOOR_TESTS) + 1} modules, 0.0 MB of tests: one machine is enough")):
        done = subprocess.run([sys.executable, "-I", "-S", *command], cwd=ROOT, capture_output=True, text=True,
                              encoding="utf-8", timeout=120)
        assert done.returncode == 0 and said in done.stdout, done.stdout + done.stderr


def test_it_holds_exactly_the_permissions_of_its_hand_over_and_no_secret():
    assert WORKFLOW["permissions"] == {"contents": "read", "actions": "read", "issues": "write",
                                       "pull-requests": "write"}
    assert "permissions" not in JOB
    assert WINDOW["permissions"] == {"contents": "read", "actions": "read"}
    assert "secrets." not in TEXT and "secrets:" not in TEXT
    steps = WINDOW["steps"] + JOB["steps"]
    tokens = {name: value for step in steps for name, value in (step.get("env") or {}).items()
              if "TOKEN" in name}
    assert tokens == {"GH_TOKEN": "${{ github.token }}"}  # base, growth and route read GitHub, nothing else does
    assert [step["id"] for step in steps if "GH_TOKEN" in (step.get("env") or {})] == ["base", "growth", "route"]


def test_every_action_is_pinned_by_commit_or_local():
    uses = [step["uses"] for step in WINDOW["steps"] + JOB["steps"] + PART["steps"][-1:] if "uses" in step]
    assert uses and all(re.fullmatch(r"[\w.-]+/[\w./-]+@[0-9a-f]{40}", use) or use.startswith("./.github/actions/")
                        for use in uses), uses
    assert sum(use.startswith("./.github/actions/") for use in uses) == 1


def test_probes_import_their_own_tree_because_no_project_is_installed():
    setup = STEPS["setup_python"]
    assert setup["uses"] == "./.github/actions/setup-python-env"
    assert setup["with"] == {"interpreter": "${{ matrix.interpreter }}", "install-project": "false"}
    assert STEPS["actions/checkout@11d5960a326750d5838078e36cf38b85af677262"]["with"] == {"fetch-depth": 0}
    assert STEPS["setup_node"]["with"] == {"node-version": "22"}


def test_the_steps_check_retry_attribute_hand_over_and_report_in_order():
    order = [step.get("id") for step in JOB["steps"] if step.get("id")]
    assert order == ["setup_python", "setup_node", "posix_tools", "select_posix_tools", "base", "growth", "selected",
                     "classify", "attribute", "route", "cost_contract", "publish"]
    selected = STEPS["selected"]
    assert selected["continue-on-error"] is True  # the retry, not this step, decides FAILED vs FLAKY
    # Each first-parent commit of the window selects: a held window still runs what a later commit reverted.
    assert "scripts/run_tests.py --selected --base \"$BASE\" --each-commit --keep-going" in selected["run"]
    assert "--sequential" not in selected["run"]  # gone with the serial pass's file groups (test diet, 2026-11-05)
    assert "steps.base.outcome == 'success'" in selected["if"]
    for name in ("classify", "attribute", "route"):
        assert f"scripts/post_merge_check.py {name} " in STEPS[name]["run"]
        assert "continue-on-error" not in STEPS[name] and STEPS[name]["if"].startswith("${{ !cancelled() &&")
    # Bisection needs a finished retry; the hand-over also takes what a killed retry or bisection recorded.
    assert "steps.classify.outcome == 'success'" in STEPS["attribute"]["if"]
    assert STEPS["route"]["if"] == "${{ !cancelled() && steps.base.outcome == 'success' }}"
    publish = STEPS["publish"]
    assert publish["run"].startswith("python scripts/post_merge_check.py summary ")
    assert publish["if"] == "${{ !cancelled() }}" and "continue-on-error" not in publish
    # Every step, the job timeout included, ends before GitHub would cancel the run: on each system, its own steps together.
    for system, others in (("Linux", ("runner.os == 'Windows'",)), ("Windows", ("runner.os == 'Linux'", "'--size'"))):
        own = [step for step in JOB["steps"] if not any(other in step.get("if", "") for other in others)]
        assert sum(step.get("timeout-minutes", 0) for step in own) < JOB["timeout-minutes"] <= HOSTED_JOB_MINUTES, system


def test_every_machine_can_finish_what_the_widest_window_gives_it():
    """The base moves only after one attempt measured its window on both systems (scripts/post_merge_window.py), and
    every merge the held window spans adds what it selects (--each-commit), up to the whole default battery. A test
    step that cannot finish therefore holds the base for good once a window outgrows it: at the 95-minute limit of
    November (#4863), and on the slowest of the Windows machines GitHub hands out (#6252). One Linux runner finishes the
    whole battery in about half of the limit. A Windows machine gets a share the slowest on record finishes, with all else
    of the leg's step beside it: the leg may have to run a share that its own machine did not finish."""
    from scripts.run_tests import MACHINE_BYTES

    selected = STEPS["selected"]
    [work] = [step for step in PART["steps"] if "--part " in step.get("run", "")]
    assert MACHINE_BYTES / 1e6 * SLOWEST_MINUTES_A_MEGABYTE + REST_OF_THE_STEP < min(selected["timeout-minutes"], work["timeout-minutes"])
    # A part cut by the limit of a step still hands over what it saw. Cut with its whole job it would not, and GitHub would
    # call the run `cancelled`, tolerated or not (run 51722502290): a measurement that no installed reader accepts.
    limits = [step.get("timeout-minutes") for step in PART["steps"] if "uses" in step or "scripts/" in step["run"]]
    assert work["continue-on-error"] is True and all(limits) and sum(limits) + 30 < PART["timeout-minutes"] <= HOSTED_JOB_MINUTES
    later = [STEPS[name] for name in ("classify", "attribute", "route", "cost_contract")]
    assert all(type(step["timeout-minutes"]) is int and step["timeout-minutes"] > 0 for step in later)
    assert selected["timeout-minutes"] + sum(step["timeout-minutes"] for step in [STEPS["growth"], *later]) < (
        JOB["timeout-minutes"]) <= HOSTED_JOB_MINUTES


def test_the_machines_that_share_a_wide_window_decide_nothing_and_look_like_no_leg():
    from ouroboros.update_qualification import _LEG

    named = PART["name"].replace("${{ matrix.part }}", "1").replace("${{ strategy.job-total }}", "4").replace(
        "${{ fromJSON(needs.window.outputs.window).base }}", "a" * 40)
    assert named == "windows part 1 of 4 from " + "a" * 40 and not _LEG.fullmatch(named)
    # GitHub refuses a matrix without rows and asks the condition first. A small window skips these, and the leg still runs:
    # after skipped, red, cut or lost ones alike, never without a window or in a cancelled run.
    assert PART["if"] == OFFICIAL + " && needs.window.outputs.parts != '[]'" and PART["needs"] == "window"
    assert " ".join(WINDOWS["if"].split()) == "${{ !cancelled() && needs.window.result == 'success' && " + OFFICIAL + " }}"
    assert PART["strategy"] == {"fail-fast": False, "matrix": {
        "part": "${{ fromJSON(needs.window.outputs.parts) }}", "include": [LEGS["windows"]]}}
    assert PART["continue-on-error"] is True  # the run's conclusion, which every install reads, is the legs'
    assert PART["permissions"] == {"contents": "read"} and "github.token" not in str(PART)
    # The same machine as the leg's: its steps up to the window's record, without what is Linux's or a notice of the leg's.
    setup = [step for step in JOB["steps"][:JOB["steps"].index(STEPS["base"])]
             if "'Linux'" not in step.get("if", "") and step.get("name") != "The stores run ${{ matrix.journal }} here"]
    *prepared, work, upload = PART["steps"]
    assert prepared == setup and (PART["env"], PART["defaults"]) == (JOB["env"], JOB["defaults"])
    # The plan, the parts and the leg ask for one selection.
    options = '--selected --base "$BASE" --each-commit '
    assert WINDOW["steps"][-2]["run"] == f"python3 scripts/run_tests.py {options}--defer-full --plan"
    assert work["run"] == (f"python scripts/run_tests.py {options}--keep-going --defer-full --test-seconds 900 --part "
                           '${{ matrix.part }}/${{ strategy.job-total }} --evidence-dir "$RUNNER_TEMP/part"')
    selected = STEPS["selected"]
    assert f"python scripts/run_tests.py {options}" in selected["run"]
    assert '--parts "$PARTS" --parts-from "$RUNNER_TEMP/post-merge-parts"' in selected["run"]
    assert selected["env"]["PARTS"] == "${{ runner.os == 'Windows' && needs.window.outputs.machines || '0' }}"
    # What a machine leaves reaches the leg from every attempt of this run and no other run; a failed download leaves the leg the work.
    fetch = STEPS["actions/download-artifact@d3f86a106a0bac45b974a628896c90dbdf5c8093"]
    assert upload["if"] == "${{ !cancelled() }}" and upload["with"]["name"] == (
        "post-merge-part-${{ matrix.part }}-${{ github.run_id }}-${{ github.run_attempt }}")
    assert fetch["with"] == {"pattern": "post-merge-part-*-${{ github.run_id }}-*", "path": "${{ runner.temp }}/post-merge-parts"}
    assert fetch["continue-on-error"] is True and fetch["if"] == (
        "${{ !cancelled() && runner.os == 'Windows' && needs.window.outputs.parts != '[]' }}")
    assert JOB["steps"].index(fetch) + 1 == JOB["steps"].index(selected)
    # Only what the leg reads leaves the machine: the raw journal and the plugins of the pass stay on it.
    assert upload["with"]["path"].split() == ["${{", "runner.temp", "}}/part/selection.json", "${{", "runner.temp", "}}/part/parallel*/"]


def test_the_system_independent_gates_and_the_cost_contract_run_on_the_linux_leg_only():
    classify = STEPS["classify"]["run"]
    assert classify.startswith('python scripts/post_merge_check.py classify --evidence-dir "$RUNNER_TEMP/$EVIDENCE_NAME" '
                               '${{ matrix.gates }} --base "$BASE"')
    assert '--selected-outcome "${{ steps.selected.outcome }}"' in classify
    growth = STEPS["growth"]
    assert "contains(matrix.gates, '--size')" in growth["if"] and "steps.base.outcome == 'success'" in growth["if"]
    assert growth["run"].startswith("python scripts/post_merge_check.py growth ") and growth["timeout-minutes"] == 5
    assert growth["env"] == {"GH_TOKEN": "${{ github.token }}", "REPO": "${{ github.repository }}",
                             "OWNER": "${{ github.repository_owner }}"}
    assert "runner.os == 'Linux'" in STEPS["cost_contract"]["if"]


def test_each_leg_owns_the_issues_and_the_evidence_of_its_system():
    from ouroboros.update_qualification import CONTINUOUS_STEP, MEASURED_STEP, RANGE_TITLE

    assert WORKFLOW["run-name"] == RANGE_TITLE
    assert JOB["name"] == "post-merge (${{ matrix.leg }}) from ${{ fromJSON(needs.window.outputs.window).base }}"
    debt = STEPS["Post-merge untracked ${{ steps.publish.outputs.untracked }}"]
    assert debt["if"] == "${{ !cancelled() && steps.publish.outputs.untracked != '' }}"
    handoff = next(step for step in JOB["steps"] if step.get("name") == "Upload the full hand-over result")
    assert JOB["steps"][-5:] == [STEPS["publish"], handoff, debt, STEPS[MEASURED_STEP], STEPS[CONTINUOUS_STEP]]
    assert handoff["if"] == "${{ !cancelled() && steps.publish.outputs.handoff_file == 'yes' }}"
    assert handoff["with"]["name"] == "post-merge-handoff-${{ matrix.leg }}-${{ github.run_id }}-${{ github.run_attempt }}"
    assert handoff["with"]["path"] == "${{ runner.temp }}/${{ env.EVIDENCE_NAME }}/handoff.json"
    shared = next(step for step in WINDOW["steps"] if step.get("name") == "Upload the full replay input")
    assert shared["if"] == "steps.base.outputs.handoff_file == 'yes'"
    assert shared["with"]["name"] == "post-merge-handoff-window-${{ github.run_id }}-${{ github.run_attempt }}"
    assert shared["with"]["path"] == "${{ runner.temp }}/post-merge-window/handoff.json"
    for step, scope in ((MEASURED_STEP, "push"), (CONTINUOUS_STEP, "chain")):
        assert STEPS[step]["if"] == "${{ !cancelled() && steps.publish.outputs.window_scope == '" + scope + "' }}"
    for name in ("route", "publish"):
        step = STEPS[name]
        assert step["run"].endswith("--attempt ${{ github.run_attempt }} --os ${{ matrix.leg }}"), name
    # The issue bodies name this exact attempt's page, where the red was measured — not the run's page, which
    # mixes attempts (post_merge_routing.py embeds the URL verbatim).
    expected_run_url = ("${{ github.server_url }}/${{ github.repository }}/actions/runs/"
                        "${{ github.run_id }}/attempts/${{ github.run_attempt }}")
    assert STEPS["route"]["env"]["RUN_URL"] == expected_run_url
    upload = next(step for step in JOB["steps"] if step.get("name") == "Upload the evidence")
    assert upload["with"]["name"] == "post-merge-evidence-${{ matrix.leg }}-${{ github.run_id }}-${{ github.run_attempt }}"


def test_nothing_reverts_pushes_or_schedules():
    lowered = TEXT.lower()
    for forbidden in ("git push", "git revert", "git reset", "schedule:", "pull_request"):
        assert forbidden not in lowered, forbidden


def test_cost_contract_runs_whole_module_even_when_selected_tests_fail():
    import shlex

    step = STEPS["cost_contract"]
    args = shlex.split(step["run"])
    assert args[:3] == ["python", "-m", "pytest"]
    assert args[args.index("-m", 3) + 1] == "scale and not integration"
    assert "tests/test_cost_contract.py" in args
    assert "-k" not in args and not any("::" in arg for arg in args)
    assert "--selected" not in args and "continue-on-error" not in step
    assert "!cancelled()" in step["if"] and "selected.outcome" not in step["if"]
    assert "--ci-evidence-dir" in args and step["timeout-minutes"] == 8
    publish = STEPS["publish"]
    assert publish["env"]["COST_CONTRACT_OUTCOME"] == "${{ steps.cost_contract.outcome }}"
    for stage in ("classify", "attribute", "route"):
        assert publish["env"][f"POST_MERGE_{stage.upper()}_OUTCOME"] == "${{ steps." + stage + ".outcome }}"

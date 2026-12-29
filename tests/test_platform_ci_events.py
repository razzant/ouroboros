"""PR, push, manual and release CI admission and the retained job/secret boundaries."""

from __future__ import annotations

import json
import re
from fnmatch import fnmatchcase
from pathlib import Path

import pytest
import yaml

from scripts.release_proof_macos import CHECKS_BY_EVENT
from tests._ci_workflow import desktop_plan, job_needs, job_results, matrix_rows, workflow_value as _value


ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
ENGINE_GATE = yaml.safe_load((ROOT / ".github/workflows/claudexor-platform-gate.yml").read_text(encoding="utf-8"))


THREE_SYSTEMS = ["ubuntu-latest", "macos-latest", "windows-latest"]
WITHOUT_MACOS = ["ubuntu-latest", "windows-latest"]
# The jobs a `scope=tests` dispatch runs: the operators' battery before a PR's review freeze. `ci-durations`
# is not among them: a run without macOS and the UI lane must not replace the complete table of the last
# release run, which the next release run's `shard-plan` packs by.
# (owner 6A/7A, 2026-11-05). Every other job keeps the release graph a tag or a plain dispatch runs.
BATTERY = ("shard-plan", "lint", "full-test-runs", "journal-persist", "full-test", "test-verdict")
DISPATCH_ONLY = {"sqlite-floor", "betterleaks-platform-smoke", "e2e-live"}
TAG_ONLY = {"android-build", "release-preflight", "build", "windows-sign", "windows-proof", "vendor-package-smoke",
            "release"}
# The macOS checks that start once `release` has published (owner, 2026-12-24), each named after the job it completes.
AFTER_RELEASE = {"macos-full-test-runs", "macos-journal-persist", "macos-full-test", "macos-verdict",
                 "macos-skill-smoke", "macos-claudexor-platform-gate"}
# The one of them that a release published by hand leaves for later too: no other job runs the engine's macOS rows.
AFTER_ANY_RELEASE = {"macos-claudexor-platform-gate"}
SIGNER = "c" * 40  # The certificate without which the official repository publishes nothing.


def _triggered(workflow, event, ref):
    """Positive push filters used here, per GitHub workflow-syntax on.push docs.

    Tags-only excludes the undefined branch ref type; check this BEFORE jobs.
    This is not a general GitHub event/path/expression emulator.
    """
    triggers = workflow.get("on", workflow.get(True))
    if event not in triggers:
        return False
    if event != "push":
        return True
    filters = triggers[event] or {}
    for prefix, kind, other in (("refs/heads/", "branches", "tags"),
                                 ("refs/tags/", "tags", "branches")):
        if ref.startswith(prefix):
            if kind not in filters:
                return other not in filters
            return any(fnmatchcase(ref[len(prefix):], pattern) for pattern in filters[kind])
    return False


@pytest.mark.parametrize("name", ["ci.yml", "ui-browser-push.yml", "provider-canary-push.yml"])
@pytest.mark.parametrize("event,ref", [
    ("push", "refs/heads/main"), ("push", "refs/heads/ouroboros"),
    ("push", "refs/heads/ouroboros-stable"), ("push", "refs/heads/v7.7.0"),
    ("pull_request", "refs/pull/42/merge"), ("pull_request_target", "refs/heads/ouroboros"),
    ("schedule", "refs/heads/main"), ("push", "refs/tags/other"),
    ("push", "refs/tags/v7.7.0"), ("push", "refs/tags/v8.0.0-rc.1"),
    ("workflow_dispatch", "refs/heads/candidate"), ("workflow_dispatch", "refs/tags/v7.7.0"),
])
def test_ordinary_ci_triggers_only_on_request_or_release(name, event, ref):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))
    expected = event == "workflow_dispatch" or (
        name == "ci.yml" and event == "push" and ref.startswith("refs/tags/v"))
    assert _triggered(workflow, event, ref) is expected


@pytest.mark.parametrize("event,ref,base,scope,macos,quick,platforms,after_release", [
    ("pull_request", "refs/pull/42/merge", "ouroboros", "", "", False, [], []),
    ("pull_request", "refs/pull/42/merge", "main", "", "", False, [], []),
    # Retained job predicates cannot bypass the removed workflow triggers.
    ("push", "refs/heads/ouroboros", "", "", "", False, [], []),
    ("push", "refs/heads/main", "", "", "", False, [], []),
    ("push", "refs/heads/ouroboros-stable", "", "", "", False, [], []),
    # quick-test runs on tags too: apps up to 7.11.0 update on Python 3.10 (owner 2026-11-17).
    # The macOS legs of a pushed tag wait for its release (owner, 2026-12-24).
    ("push", "refs/tags/v7.0.0", "", "", "", True, WITHOUT_MACOS, ["macos-latest"]),
    ("workflow_dispatch", "refs/tags/v7.0.0", "", "release", "false", True, THREE_SYSTEMS, []),
    ("workflow_dispatch", "refs/heads/candidate", "", "release", "false", True, THREE_SYSTEMS, []),
    # The operators' battery: Ubuntu + Windows (their post-merge red lists are disjoint), macOS on request.
    ("workflow_dispatch", "refs/heads/candidate", "", "tests", "false", False, WITHOUT_MACOS, []),
    ("workflow_dispatch", "refs/heads/candidate", "", "tests", "true", False, THREE_SYSTEMS, []),
    # On a tag it publishes nothing either, so the macOS it asks for has no release to wait for.
    ("workflow_dispatch", "refs/tags/v7.0.0", "", "tests", "false", False, WITHOUT_MACOS, []),
    ("workflow_dispatch", "refs/tags/v7.0.0", "", "tests", "true", False, THREE_SYSTEMS, []),
    ("schedule", "refs/heads/main", "", "", "", False, [], []),
])
def test_ordinary_matrix_requires_admitted_manual_or_tag_event(monkeypatch, tmp_path, event, ref, base, scope, macos,
                                                               quick, platforms, after_release):
    facts = {"event": event, "ref": ref, "base": base, "scope": scope, "macos": macos == "true"}
    triggered = _triggered(WORKFLOW, event, ref)
    assert (triggered and bool(_value(WORKFLOW["jobs"]["quick-test"]["if"], **facts))) is quick
    admitted = triggered and _value(WORKFLOW["jobs"]["full-test-runs"]["if"], **facts)
    for wave, part, platforms in (("", "", platforms), ("macos-", "mac_", after_release)):
        # The matrix, the PERSIST legs and the reconciliation read the legs `shard-plan` named for the run.
        job, journal, reconciliation = (
            WORKFLOW["jobs"][wave + name] for name in ("full-test-runs", "journal-persist", "full-test"))
        assert all("shard-plan" in job_needs(reader) for reader in (job, journal, reconciliation))
        assert job["strategy"]["matrix"] == {"include": f"${{{{ fromJSON(needs.shard-plan.outputs.{part}legs) }}}}"}
        assert journal["strategy"]["matrix"] == {"os": f"${{{{ fromJSON(needs.shard-plan.outputs.{part}persist) }}}}"}
        assert reconciliation["env"]["SYSTEMS"] == f"${{{{ needs.shard-plan.outputs.{part}systems }}}}"
        rows, systems, persist = (desktop_plan(WORKFLOW, monkeypatch, tmp_path, scope=scope, macos=macos,
                                               late=bool(wave)) if admitted else ([], "", []))
        actual = [row["os"] for row in rows]
        assert sorted(set(actual)) == sorted(platforms)
        # Every OS runs whole-file duration shards 1..N; macOS stays within the free plan's five slots.
        shards = {"ubuntu-latest": 4, "macos-latest": 4, "windows-latest": 8}
        for os, count in shards.items():
            assert actual.count(os) == (count if os in platforms else 0)
            mine = [row for row in rows if row["os"] == os]
            assert sorted(row["shard"] for row in mine) == (list(range(1, count + 1)) if os in platforms else [])
            assert {row["shards"] for row in mine} == ({count} if os in platforms else set())
        names = {"ubuntu-latest": "Linux", "macos-latest": "macOS", "windows-latest": "Windows"}
        assert systems == " ".join(f"{names[os]}:{shards[os]}" for os in THREE_SYSTEMS if os in platforms)
        # The PERSIST legs: every system of a release run, Ubuntu alone in the battery.
        proving = ["ubuntu-latest"] if scope == "tests" else THREE_SYSTEMS
        assert persist == [os for os in proving if os in platforms]
        assert job["strategy"]["fail-fast"] is False
        assert job["runs-on"] == "$" + "{{ matrix.os }}"


@pytest.mark.parametrize("event,ref,scope,macos,expected", [
    ("workflow_dispatch", "refs/heads/candidate", "tests", False, set(BATTERY)),
    ("workflow_dispatch", "refs/heads/candidate", "tests", True, set(BATTERY)),  # macOS adds legs, never jobs
    # On a tag the battery also builds that tag, and still publishes nothing.
    ("workflow_dispatch", "refs/tags/v7.7.0", "tests", True, {*BATTERY, *TAG_ONLY} - {"android-build", "release"}),
    # The release graph of a plain dispatch (here with the paid stand's opt-in): on a branch nothing is published,
    # and the emulator smoke needs an Android change. After a publication come the macOS checks it did not wait for.
    ("workflow_dispatch", "refs/heads/candidate", "release", False,
     {*WORKFLOW["jobs"]} - TAG_ONLY - AFTER_RELEASE - {"android-emulator-smoke"}),
    ("workflow_dispatch", "refs/tags/v7.7.0", "release", False,
     {*WORKFLOW["jobs"]} - (AFTER_RELEASE - AFTER_ANY_RELEASE)),
    ("push", "refs/tags/v7.7.0", "", False, {*WORKFLOW["jobs"]} - DISPATCH_ONLY),
])
def test_the_tests_scope_runs_the_battery_and_nothing_else(event, ref, scope, macos, expected):
    """`scope=tests` runs the default battery and `lint`: no provider, skill, smoke, docker, Android or release
    job, not even the paid stand its dispatch opts into; every other run keeps the whole graph."""
    assert _triggered(WORKFLOW, event, ref)
    results = job_results(WORKFLOW, event=event, ref=ref, scope=scope, macos=macos, e2e_live="true", signer=SIGNER)
    assert {name for name, result in results.items() if result != "skipped"} == expected


@pytest.mark.parametrize("event,scope,following", [
    ("push", "", AFTER_RELEASE), ("workflow_dispatch", "release", AFTER_ANY_RELEASE)])
def test_only_a_publication_starts_the_remaining_macos_checks_and_none_of_them_undoes_it(event, scope, following):
    """#5518: whatever keeps `release` from publishing keeps them all from starting, an optional red job keeps none,
    and their own end, `cancelled` for a Mac GitHub never provided included, changes no job of the release."""
    def run(cancelled=False, **ended):
        return job_results(WORKFLOW, ended=ended, event=event, ref="refs/tags/v7.7.0", scope=scope, signer=SIGNER,
                           cancelled=cancelled)

    def started(results):
        return {name for name in AFTER_RELEASE if results[name] != "skipped"}

    green = run()
    assert green["release"] == "success" and started(green) == following
    assert started(run(cancelled=True)) == set()
    for name in {job for job, result in green.items() if result == "success"} - AFTER_RELEASE - {"ci-durations"}:
        for end in ("failure", "cancelled"):
            results = run(**{name: end})
            assert started(results) == (started(green) if results["release"] == "success" else set()), (name, end)
            assert results["ci-durations"] == "success", "a finished run records its durations"
    for gate in set(job_needs(WORKFLOW["jobs"]["release"])) - {"android-build"}:
        assert run(**{gate: "failure"})["release"] == "skipped", gate
    assert started(run(**{"android-build": "failure"})) == started(green)
    for name in started(green):
        for end in ("failure", "cancelled"):
            results = run(**{name: end})
            assert {job: result for job, result in results.items() if job not in AFTER_RELEASE} == {
                job: result for job, result in green.items() if job not in AFTER_RELEASE}, (name, end)
            # The red shards are reconciled and tabled like the green ones.
            assert started(results) == started(green), (name, end)
    # `release` is green only after its last step. That one publishes, unless this run's release is public already:
    # test_release_proof.py runs the step that finds out.
    publish = WORKFLOW["jobs"]["release"]["steps"][-1]
    assert "--draft=false" in publish["run"] and "continue-on-error" not in publish
    assert publish.get("if") == "${{ steps.slot.outputs.published != 'true' }}"


def test_a_release_waits_for_one_mac_and_loses_no_macos_check(monkeypatch, tmp_path):
    """#5518: GitHub held five macOS jobs of 7.14.7 for sixteen hours. A pushed tag waits for the build's Mac alone and
    runs the macOS rows of a run by hand after publication, each once. A run by hand takes them all at once. What the
    evidence and the notes of a release say about its macOS checks (scripts/release_proof_macos.py) is this same plan."""
    def rows(event, ref, scope=""):
        plan = {}
        for late, part in ((False, ""), (True, "mac_")):
            legs, _, persist = desktop_plan(WORKFLOW, monkeypatch, tmp_path, scope=scope, late=late)
            plan |= {f"{part}legs": json.dumps(legs), f"{part}persist": json.dumps(persist)}
        facts = {"event": event, "ref": ref, "scope": scope, "signer": SIGNER, "outputs": {"shard-plan": plan}}
        results = job_results(WORKFLOW, **facts)
        return [(name, json.dumps({"os": job["runs-on"], **row}, sort_keys=True)) for name, job in
                WORKFLOW["jobs"].items() if results[name] != "skipped" and "uses" not in job
                for row in matrix_rows(job, **facts)]

    whole = rows("workflow_dispatch", "refs/heads/candidate", "release")
    assert {name for name, row in whole if "macos" in row} == {
        "full-test-runs", "journal-persist", "skill-smoke", "betterleaks-platform-smoke"}
    pushed, manual = rows("push", "refs/tags/v7.7.0"), rows("workflow_dispatch", "refs/tags/v7.7.0", "release")
    assert [name for name, row in pushed if "macos" in row and name not in AFTER_RELEASE] == ["build"]
    same = {name for name, _ in whole} & {name for name, _ in pushed}
    assert sorted((name.removeprefix("macos-"), row) for name, row in pushed
                  if name.removeprefix("macos-") in same and name not in ("macos-full-test", "macos-verdict")
                  ) == sorted(row for row in whole if row[0] in same)
    assert {*whole} <= {*manual} and AFTER_RELEASE.isdisjoint(name for name, _ in manual)
    assert {name for name, _ in manual} - {name for name, _ in pushed} == DISPATCH_ONLY - {"e2e-live"}

    # `full-test` judges the shards and the journal legs. The calls of the engine gate have no rows here.
    judge = {wave + name: f"{wave}full-test" for wave in ("", "macos-") for name in ("full-test-runs", "journal-persist")}
    for event, started, following in (
            ("push", pushed, AFTER_RELEASE), ("workflow_dispatch", manual, AFTER_ANY_RELEASE)):
        checks = {judge.get(name, name) for name, row in started if "macos" in row}
        assert {when: set(names) for when, names in CHECKS_BY_EVENT[event].items()} == {
            "beforePublication": checks & set(job_needs(WORKFLOW["jobs"]["release"])),
            "afterPublication": checks & following | AFTER_ANY_RELEASE}


def test_each_check_after_a_release_is_its_namesakes_on_the_released_commit():
    """The late jobs share their namesakes' steps, environment, permissions and limits by one anchor each. None names
    a ref, so each checks out the run's own commit, and the called gate gets its two keys by name."""
    jobs = WORKFLOW["jobs"]
    for name in ("macos-full-test-runs", "macos-journal-persist", "macos-full-test", "macos-skill-smoke"):
        late, early = jobs[name], jobs[name.removeprefix("macos-")]
        assert late["steps"] == early["steps"] and late.get("permissions") == early.get("permissions"), name
        if name != "macos-full-test":  # Its three results are the late jobs': tests/test_ci_windows_shards.py.
            assert late.get("env") == early.get("env"), name
        if name != "macos-skill-smoke":  # Its early limit differs by lane: tests/test_skill_smoke_ci_lane.py.
            assert late.get("timeout-minutes") == early.get("timeout-minutes"), name
    for name in AFTER_RELEASE:
        assert "release" in job_needs(jobs[name]), name
        assert not [step for step in jobs[name].get("steps", [])
                    if step.get("uses", "").startswith("actions/checkout@") and "ref" in step.get("with", {})], name
    call, gate = jobs["macos-claudexor-platform-gate"], ENGINE_GATE.get("on", ENGINE_GATE.get(True))["workflow_call"]
    assert call["uses"] == "./.github/workflows/claudexor-platform-gate.yml"
    assert call["with"] == {"macos_after_release": True} and set(gate["inputs"]) == {"macos_after_release"}
    assert call["secrets"] == {key: f"${{{{ secrets.{key} }}}}" for key in gate["secrets"]}
    assert set(gate["secrets"]) == {"ANTHROPIC_API_KEY", "OPENAI_API_KEY"}
    assert call["permissions"] == ENGINE_GATE["permissions"] == {"contents": "read"}


def test_every_job_waits_for_the_jobs_it_reads():
    """GitHub renders an undeclared `needs.<job>` as empty text, and the condition or step over it goes on."""
    for name, job in WORKFLOW["jobs"].items():
        assert set(re.findall(r"\bneeds\.([\w-]+)\.", json.dumps(job))) <= set(job_needs(job)), name


@pytest.mark.parametrize("name", ["sqlite-floor", "betterleaks-platform-smoke"])
@pytest.mark.parametrize("event,ref,expected", [
    ("workflow_dispatch", "refs/heads/candidate", True),
    ("push", "refs/tags/v7.7.0", False),
    ("push", "refs/heads/ouroboros", False),
    ("pull_request", "refs/pull/42/merge", False),
])
def test_additional_pre_tag_checks_require_manual_dispatch(name, event, ref, expected):
    admitted = _triggered(WORKFLOW, event, ref) and bool(_value(
        WORKFLOW["jobs"][name]["if"], event=event, ref=ref, base="ouroboros"))
    assert admitted is expected


def test_quick_test_reads_its_checkout_and_its_size_base_without_secrets():
    triggers = WORKFLOW.get("on") or WORKFLOW[True]  # PyYAML's YAML 1.1 spelling of "on".
    assert "pull_request" not in triggers
    assert "pull_request_target" not in triggers
    assert WORKFLOW["permissions"] == {"contents": "read"}
    job = WORKFLOW["jobs"]["quick-test"]
    assert "secrets." not in json.dumps(job)
    # The accepted-failure check reads issue label events, without any write grant.
    assert job["permissions"] == {"contents": "read", "issues": "read"}
    checkout = job["steps"][0]
    assert checkout["uses"] == "actions/checkout@v4"
    assert checkout["with"] == {"fetch-depth": 0}
    base = next(step["env"]["OURO_SIZE_RATCHET_BASE_REF"] for step in job["steps"]
                if "OURO_SIZE_RATCHET_BASE_REF" in step.get("env", {}))
    assert _value(base, event="push", ref="refs/tags/v7.7.0") == "previous-tip"


# This workflow carries no schedule (owner, 2026-10-05): an event bearing any
# cron, current or stale, admits no ordinary job.
@pytest.mark.parametrize("cron", ["37 4 * * *", pytest.param("17 3 * * *", id="foreign-cron")])
def test_scheduled_main_runs_do_not_enter_the_ordinary_matrix(cron):
    for name in ("quick-test", "full-test-runs"):
        assert not _value(
            WORKFLOW["jobs"][name]["if"], event="schedule", ref="refs/heads/main", schedule=cron,
        )


@pytest.mark.parametrize("event,ref,schedule,e2e_live,admitted", [
    ("workflow_dispatch", "refs/heads/ouroboros", "", "true", True),
    ("workflow_dispatch", "refs/heads/ouroboros", "", "false", False),
    ("schedule", "refs/heads/main", "37 4 * * *", "false", False),
    ("schedule", "refs/heads/main", "17 3 * * *", "false", False),
    ("push", "refs/heads/ouroboros", "", "false", False),
    ("push", "refs/heads/main", "", "false", False),
    ("push", "refs/tags/v7.0.0", "", "false", False),
    ("pull_request", "refs/pull/42/merge", "", "false", False),
])
def test_the_paid_live_stand_runs_only_on_a_dispatch_that_opts_in(event, ref, schedule, e2e_live, admitted):
    """The paid `e2e-live` job takes no schedule: only a dispatch with `e2e_live=true` admits it."""
    job = WORKFLOW["jobs"]["e2e-live"]
    facts = {"event": event, "ref": ref, "schedule": schedule, "e2e_live": e2e_live}
    assert bool(_value(job["if"], base="ouroboros" if event == "pull_request" else "", **facts)) is admitted


@pytest.mark.parametrize("name", [
    "integration-test", "build", "vendor-package-smoke",
])
def test_desktop_pr_coverage_does_not_admit_provider_or_release_jobs(name):
    job = WORKFLOW["jobs"][name]
    assert not _value(job["if"], event="pull_request", ref="refs/pull/42/merge", base="ouroboros")


@pytest.mark.parametrize("event,ref,schedule,called", [
    ("push", "refs/heads/main", "", False),
    ("push", "refs/heads/ouroboros", "", False),
    ("push", "refs/heads/ouroboros-stable", "", False),
    ("push", "refs/tags/v7.0.0", "", True),
    ("pull_request", "refs/pull/42/merge", "", False),
    ("schedule", "refs/heads/main", "37 4 * * *", False),
    ("schedule", "refs/heads/main", "17 3 * * *", False),
])
def test_provider_canaries_join_this_workflow_only_for_manual_runs_and_tags(event, ref, schedule, called):
    """Provider jobs retain their required/optional manual/tag qualification split."""
    for name, scope in (("integration-test", "required"), ("integration-optional", "optional")):
        job = WORKFLOW["jobs"][name]
        assert job["uses"] == "./.github/workflows/provider-canary.yml"
        assert job["with"] == {"scope": scope}
        for repository in ("razzant/ouroboros", "someone/private-copy"):
            assert bool(_value(job["if"], event=event, ref=ref, base="ouroboros",
                               schedule=schedule, repository=repository)) is called


@pytest.mark.parametrize(("event", "cancelled", "expected"), [
    ("pull_request", False, True), ("pull_request", True, False),
    ("schedule", False, False), ("schedule", True, False),
])
def test_status_checks_and_inequality_keep_independent_meanings(event, cancelled, expected):
    assert _value(
        "${{ always() && !cancelled() && github.event_name != 'schedule' }}",
        event=event, ref="refs/heads/candidate", cancelled=cancelled,
    ) is expected


@pytest.mark.parametrize("event,attempt,group", [
    ("push", 1, "ci-run-77-1"),
    # GitHub keeps one pending run per group: every attempt owns its group, so none displaces another.
    ("push", 2, "ci-run-77-2"),
    ("workflow_dispatch", 1, "ci-run-77-1"),
])
def test_every_run_attempt_has_its_own_group_and_cancels_nothing(event, attempt, group):
    concurrency = WORKFLOW["concurrency"]
    facts = {"event": event, "ref": "refs/heads/candidate", "attempt": attempt}
    assert _value(concurrency["group"], **facts) == group
    assert concurrency["cancel-in-progress"] is False


@pytest.mark.parametrize("ref,push_pays", [
    ("refs/heads/candidate", False), ("refs/heads/ouroboros", False),
    ("refs/heads/ouroboros-stable", True), ("refs/tags/v7.7.0", True),
])
def test_the_paid_engine_lane_obeys_the_tick_of_a_manual_run_and_the_ref_of_a_push(ref, push_pays):
    """A manual run on Stable or on a release tag pays only for a ticked box, though a push there pays by itself."""
    paid = ENGINE_GATE["jobs"]["live"]["if"]
    for tick in (True, False):
        assert bool(_value(paid, event="workflow_dispatch", ref=ref, run_live_lane=tick)) is tick
    assert bool(_value(paid, event="push", ref=ref)) is push_pays and (_triggered(ENGINE_GATE, "push", ref) or not push_pays)
    assert not _value(paid, event="pull_request", ref="refs/pull/42/merge", base="ouroboros")


def _gate_concurrency(workflow, **facts):
    policy = workflow["concurrency"]
    group = re.sub(r"\$\{\{.*?\}\}", lambda m: str(_value(m.group(), **facts)), policy["group"])
    return group, _value(str(policy["cancel-in-progress"]), **facts)


@pytest.mark.parametrize("event,ref,called,group,replaced", [
    ("workflow_dispatch", "refs/heads/ouroboros", False, "77", False),
    ("workflow_dispatch", "refs/tags/v7.7.0", False, "77", False),
    ("push", "refs/heads/ouroboros", False, "refs/heads/ouroboros", False),
    ("push", "refs/tags/v7.7.0", False, "refs/tags/v7.7.0", False),
    ("push", "refs/tags/v7.7.0", True, "77", False),
    ("workflow_dispatch", "refs/tags/v7.7.0", True, "77", False),
    ("pull_request", "refs/pull/42/merge", False, "refs/pull/42/merge", True),
])
def test_a_started_engine_check_is_cut_only_by_a_newer_run_of_its_pull_request(event, ref, called, group, replaced):
    """A manual run and ci.yml's call after a release have a group of their own, so no push and no other manual run
    meets them. Older copies of the workflow cancel in the group they knew, so the name differs from theirs."""
    facts = {"event": event, "ref": ref, "macos_after_release": called}
    assert _gate_concurrency(ENGINE_GATE, **facts) == ("claudexor-platform-gate-" + group, replaced)


def test_close_targets_only_the_same_pr_even_after_merge_retarget_or_full_revert():
    checks, cancellations = set(), set()
    for gate, cancel, branches in (
        ("context-gate", "cancel-closed-context-gate", {}),
        ("claudexor-platform-gate", "cancel-closed-platform-gate", {"branches": ["ouroboros"]}),
    ):
        opened, closed = (yaml.safe_load((ROOT / f".github/workflows/{name}.yml").read_text(encoding="utf-8"))
                          for name in (gate, cancel))
        # The original gate keeps its filters. By closure both the paths and the base may have changed.
        pr = opened[True]["pull_request"]
        assert pr["paths"] and pr == {**branches, "paths": pr["paths"]}
        assert closed[True] == {"pull_request": {"types": ["closed"]}}
        assert closed["permissions"] == {} and set(closed["jobs"]) == {"cancel"}
        job = closed["jobs"]["cancel"]
        assert job["if"] is False and "permissions" not in job and not any("uses" in step for step in job["steps"])
        # A skipped check must not reuse a real check's name in the PR rollup.
        checks.update(j.get("name", key) for key, j in opened["jobs"].items())
        assert "${{" not in job["name"]
        cancellations.add(job["name"])
        for number in (42, 77):
            ref = f"refs/pull/{number}/merge"
            facts = {"event": "pull_request", "pr_number": number}
            expected = (f"{gate}-{ref if gate == 'claudexor-platform-gate' else number}", True)
            assert _gate_concurrency(opened, ref=ref, base="ouroboros", **facts) == expected
            for base in ("ouroboros", "main"):
                for closing_ref in (ref, f"refs/heads/{base}"):
                    closing = dict(facts, ref=closing_ref, base=base)
                    assert _gate_concurrency(closed, **closing) == expected
                    assert job_results(closed, **closing) == {"cancel": "skipped"}
    assert len(cancellations) == 2 and cancellations.isdisjoint(checks)


def test_both_context_jobs_run_on_official_development_pushes_and_only_first_attempts_share_the_queue():
    gate = yaml.safe_load((ROOT / ".github/workflows/context-gate.yml").read_text(encoding="utf-8"))
    triggers = gate[True]
    assert triggers["push"] == {"branches": ["ouroboros"], "paths": triggers["pull_request"]["paths"]}
    assert triggers["push"]["paths"] is triggers["pull_request"]["paths"]
    assert gate["concurrency"].get("queue", "single") == "single"
    ref = "refs/heads/ouroboros"
    # Retrying an old push must leave the pending push alone, even when neither can cancel an active run.
    for run_id in (77, 78):
        push = dict(event="push", ref=ref, run_id=run_id)
        assert _gate_concurrency(gate, **push) == ("context-gate-push", False)
        assert _gate_concurrency(gate, attempt=2, **push) == (f"context-gate-rerun-{run_id}", False)
    for attempt in (1, 2):
        assert _gate_concurrency(gate, event="workflow_dispatch", ref=ref, attempt=attempt) == (
            "context-gate-manual-77", False)
    both = {"capacity": "success", "context": "success"}
    assert job_results(gate, event="pull_request", ref="refs/pull/42/merge") == both
    assert job_results(gate, event="workflow_dispatch", ref=ref) == both
    assert job_results(gate, event="workflow_dispatch", ref=ref, repository="a/fork") == both
    assert job_results(gate, event="push", ref=ref) == both
    assert job_results(gate, event="push", ref=ref, attempt=2) == both
    assert job_results(gate, event="push", ref=ref, repository="a/fork") == dict.fromkeys(both, "skipped")


def test_manual_and_tag_desktop_matrix_remains_available_to_forks():
    """No automatic branch tests; explicit qualification still covers three OSes."""
    job = WORKFLOW["jobs"]["full-test-runs"]
    assert not _triggered(WORKFLOW, "push", "refs/heads/ouroboros")
    for event, ref in (("workflow_dispatch", "refs/heads/candidate"), ("push", "refs/tags/v7.7.0")):
        assert _triggered(WORKFLOW, event, ref)
        assert _value(job["if"], event=event, ref=ref, repository="someone/private-copy")


@pytest.mark.parametrize("run_id,module", [
    ("attachment_browser", "tests/test_chat_attachments_browser.py"),
    ("composer_browser", "tests/test_chat_input_sizing_browser.py"),
    ("tracked_chromium", "tests/test_tracked_chromium_smoke.py"),
])
def test_the_windows_leg_runs_its_browser_modules_and_refuses_a_skip(tmp_path, run_id, module):
    """Real Windows browser cases in THIS matrix (no second one): the owner-attachment route's confined
    reads and the message field's sizing, each one module's Chromium cases from one shared install,
    never the UI lane's guard, and a run with no case or a skip fails."""
    import subprocess
    import sys

    job = WORKFLOW["jobs"]["full-test-runs"]
    steps = {step.get("id"): step for step in job["steps"] if step.get("id")}
    install, run = steps["attachment_browser_install"], steps[run_id]
    for step in (install, run):
        assert "!cancelled()" in step["if"] and "runner.os == 'Windows'" in step["if"]
        assert isinstance(step["timeout-minutes"], int) and "continue-on-error" not in step
    assert "steps.attachment_browser_install.outcome == 'success'" in run["if"]
    # The fixture refuses an interpreter that can import an installed ouroboros, and this job's
    # shared env installs the checkout: both steps use their own dependency-only env, synced from
    # the same lock as the setup action's test profile (safe_test keeps PATH, so a bare `python`
    # would be the shared env's).
    shared = next(step for step in job["steps"] if step.get("uses") == "./.github/actions/setup-python-env")
    assert shared.get("with", {}).get("install-project", "true") == "true", "the shared env is left as it is"
    action = yaml.safe_load((ROOT / ".github/actions/setup-python-env/action.yml").read_text(encoding="utf-8"))
    sync_script = next(step["run"] for step in action["runs"]["steps"] if step.get("name") == "Sync locked dependencies")
    profile = re.search(r'^\s*test\) (uv sync [^;]+?) "\$\{PROJECT_ARGS\[@\]\}"', sync_script, re.M).group(1)
    env_root = install["env"]["UV_PROJECT_ENVIRONMENT"]
    assert env_root.startswith("${{ runner.temp }}/"), "outside the checkout the fixture copies"
    assert run["env"]["ATTACHMENT_PYTHON"] == f"{env_root}/Scripts/python.exe"
    base, sync, playwright, pinned = install["run"].strip().splitlines()
    # No trailing newline to capture: Git Bash keeps a Windows CR inside $(...).
    assert base == 'base="$(python -c ' + "'import sys; print(sys._base_executable, end=\"\")'" + ')"'
    assert sync == f'{profile} --no-install-project --python "$base"'
    assert playwright == '"$UV_PROJECT_ENVIRONMENT/Scripts/python.exe" -m playwright install chromium'
    assert pinned == '"$UV_PROJECT_ENVIRONMENT/Scripts/python.exe" -m ouroboros.chromium_runtime install'
    assert run["env"]["OUROBOROS_RUN_UI_SMOKE"] == "1"
    assert install["env"]["PLAYWRIGHT_BROWSERS_PATH"] == run["env"]["PLAYWRIGHT_BROWSERS_PATH"]
    command, check, *evidence = run["run"].strip().splitlines()
    assert command.startswith('"$ATTACHMENT_PYTHON" -I -S scripts/safe_test.py -- "$ATTACHMENT_PYTHON" -m pytest '
                              + module)
    assert (" -m browser " if run_id == "tracked_chromium" else " -m ui_browser -k chromium ") in command
    assert "--require-ui-browser" not in command
    assert "matrix" not in run["run"]
    assert "matrix.shard == 1" in install["if"] and "matrix.shard == 1" in run["if"]
    assert job["strategy"]["matrix"].keys() == {"include"}
    # The skip guard, run as written against a junit report of each shape.
    shapes = [(3, 0, 0, 0, True), (3, 1, 0, 0, False), (0, 0, 0, 0, False)]
    if run_id == "tracked_chromium":
        shapes += [(3, 0, 1, 0, False), (3, 0, 0, 1, False), (2, 0, 0, 0, False)]
    for tests, skipped, failed, errors, ok in shapes:
        report = tmp_path / "attachment-browser.xml"
        report.write_text(f'<testsuites><testsuite tests="{tests}" skipped="{skipped}" failures="{failed}" '
                          f'errors="{errors}"/></testsuites>', encoding="utf-8")
        script = check.split('python -c "', 1)[1].rsplit('" "$RUNNER_TEMP', 1)[0]
        result = subprocess.run([sys.executable, "-c", script, str(report)], capture_output=True, text=True)
        assert (result.returncode == 0) is ok, (tests, skipped, failed, errors, result.stdout, result.stderr)
    if run_id == "tracked_chromium":
        assert run["env"]["OUROBOROS_EXPECT_BROWSER_ENGINES"] == "chromium"
        upload = next(step for step in job["steps"] if step.get("name") == "Preserve the Windows tracked Chromium evidence")
        assert upload["with"]["path"] == "${{ runner.temp }}/ci-evidence/tracked-chromium/"
        assert upload["with"]["if-no-files-found"] == "error" and "continue-on-error" not in upload
        assert "steps.tracked_chromium.outcome != 'skipped'" in upload["if"]
        assert job["steps"].index(upload) == job["steps"].index(run) + 1
        assert "--ci-evidence-dir=" in command
    if run_id != "composer_browser":
        assert not evidence
        return
    # The sizing evidence reaches the artifact: safe_test keeps the evidence root, the step fails
    # without the geometry it wrote, and the upload takes that root whatever the test's outcome.
    # Exercise the launcher rather than pinning a duplicated keep-list literal:
    # the shared diagnostic-key vocabulary may supply it through a splat.
    import os
    destination = tmp_path / "selected-composer-evidence"
    probe = ("import os,pathlib; p=pathlib.Path(os.environ['OUROBOROS_UI_EVIDENCE_DIR']); "
             "p.mkdir(parents=True); (p/'geometry.json').write_text('[]'); "
             "assert 'OPENAI_API_KEY' not in os.environ; print(p)")
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/safe_test.py"),
         "--temp-parent", str(tmp_path), "--evidence-dir", str(tmp_path / "launcher-evidence"),
         "--", sys.executable, "-c", probe], cwd=ROOT,
        env={**os.environ, "OUROBOROS_UI_EVIDENCE_DIR": str(destination),
             "OPENAI_API_KEY": "synthetic-must-be-scrubbed"},
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert str(destination) in result.stdout
    assert (destination / "geometry.json").read_text() == "[]"
    assert "SAFE_TEST_RELEASED " in result.stderr
    root = run["env"]["OUROBOROS_UI_EVIDENCE_DIR"]
    assert root == "${{ runner.temp }}/ci-evidence/composer"
    [written] = evidence
    script = written.split('python -c "', 1)[1].rsplit('" "$OUROBOROS_UI_EVIDENCE_DIR', 1)[0]
    assert written.endswith('"$OUROBOROS_UI_EVIDENCE_DIR/composer-sizing-chromium.json"')
    for content, ok in ((None, False), ("", False), ("[]", True)):
        geometry = tmp_path / "composer-sizing-chromium.json"
        geometry.unlink(missing_ok=True)
        if content is not None:
            geometry.write_text(content, encoding="utf-8")
        result = subprocess.run([sys.executable, "-c", script, str(geometry)], capture_output=True, text=True)
        assert (result.returncode == 0) is ok, (content, result.stdout, result.stderr)
    upload = next(step for step in job["steps"] if step.get("with", {}).get("name") == "composer-sizing-windows")
    assert job["steps"].index(upload) == job["steps"].index(run) + 1
    assert upload["uses"].startswith("actions/upload-artifact@") and upload["continue-on-error"] is True
    assert upload["with"]["path"].rstrip("/") == root
    assert "runner.os == 'Windows'" in upload["if"] and "steps.attachment_browser_install.outcome == 'success'" in upload["if"]

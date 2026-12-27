"""ProgramBench solves a task again without leaving the replaced answer where a grader would find it.

Offline: the server, Docker and the dataset are stand-ins; answers are small synthetic files."""
from __future__ import annotations

import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from devtools.benchmarks.common import manifests, run_profile
from devtools.benchmarks.common.model_slots import pin_single_model
from devtools.benchmarks.programbench import programbench_adapter as adapter
from devtools.benchmarks.programbench import run_programbench_e2e as programbench

ANSWERS = "*/submission.tar.gz"


@pytest.fixture
def bench(tmp_path, monkeypatch):
    """One run id with tasks ``a`` and ``b``: its folder, ``launch(*flags)``, and what the solver answers next."""
    root, repo, settings = tmp_path / "runs" / "programbench" / "same-id", tmp_path / "repo", tmp_path / "settings.json"
    repo.mkdir()
    target, state = {}, {"answer": "first", "solved": [], "seen": [], "cancelled": [], "version": "7.14.8"}
    pin_single_model("openai/gpt-5.5", review_delivery="packet", target=target)
    target.update({key: value for key, (value, _) in run_profile.no_web_deviations().items()})
    settings.write_text(json.dumps(target), encoding="utf-8")
    served = state["served"] = run_profile.expected_view(target)

    def get(_url, path, _timeout):
        return {
            "/api/settings": served, "/api/health": {"runtime_version": state["version"]},
            "/api/state": {"supervisor_ready": True, "workers_total": 1, "sha": "aaaabbbb",
                           "runtime_mode": served["OUROBOROS_RUNTIME_MODE"], "context_mode": served["OUROBOROS_CONTEXT_MODE"]},
            "/api/extensions": {"skills": []},
        }[path]

    def request(_url, method, path, **_kwargs):
        if path.endswith("/cancel"):
            state["cancelled"].append(path.split("/")[-2])
        elif path.startswith("/api/tasks/"):
            return {"status": "cancelled" if path.split("/")[-1] in state["cancelled"] else "running"}
        return served

    def solve(_url, body, *, timeout_sec, checkpoint_path):
        name = checkpoint_path.parent.name
        state["seen"].append(sorted(path.parent.name for path in root.glob(ANSWERS)))
        checkpoint_path.write_text(json.dumps({"task_id": f"task-{name}"}), encoding="utf-8")
        if state["answer"] is KeyboardInterrupt:
            raise KeyboardInterrupt
        if state["answer"] is None:
            return {"task_id": f"task-{name}", "status": "failed", "reason_code": "gave_up"}
        state["solved"].append(name)
        (checkpoint_path.parent / "workspace" / "main.c").write_text(state["answer"], encoding="utf-8")
        return {"task_id": f"task-{name}", "status": "completed"}

    monkeypatch.setenv("OUROBOROS_BENCH_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("PROGRAMBENCH_CLI", "synthetic-programbench")
    monkeypatch.setattr(manifests, "repo_provenance", lambda _repo: {"head": "a" * 40, "git_available": True})
    monkeypatch.setattr(run_profile, "_get", get)
    monkeypatch.setattr(adapter, "ensure_git_workspace", lambda _root: None)
    for name, stand_in in {
            "_ensure_docker_host": lambda: None,
            "runtime_attestation": lambda *_a: {"ok": True, "runtime_version": state["version"]},
            "ouroboros_api_request": request, "submit_and_wait": solve, "pull_cleanroom_image": lambda _image: {},
            "seed_workspace_from_image": lambda _image, workspace: workspace.mkdir(parents=True, exist_ok=True),
            "start_cleanroom_container": lambda *_a, **_kw: {}, "stop_cleanroom_container": lambda _name: None,
            "_load_instances": lambda **_kw: [{"instance_id": task, "image_name": "image"} for task in state.get("ids", "ab")],
    }.items():
        monkeypatch.setattr(programbench, name, stand_in)

    def launch(*flags):
        monkeypatch.setattr(programbench.sys, "argv", [
            "programbench", "--repo-dir", str(repo), "--run-id", "same-id", "--settings-path", str(settings),
            "--allow-dirty-seed", *flags])
        return programbench.main()

    return root, launch, state


def answers(root, pattern=ANSWERS) -> dict[str, str]:
    found = {}
    for path in root.glob(pattern):
        with tarfile.open(path) as tar:
            found[path.parent.name] = tar.extractfile("main.c").read().decode()
    return found


def test_a_redo_hides_every_replaced_answer_before_the_first_solve_and_keeps_it(bench):
    root, launch, state = bench
    assert launch() == 0
    state.update(answer="second", seen=[])

    assert launch("--redo-existing") == 0

    assert state["seen"] == [[], ["a"]]  # b's old answer is gone before a is solved again
    assert sorted(state["cancelled"]) == ["task-a", "task-b"]
    assert answers(root) == {"a": "second", "b": "second"}
    assert answers(root, "*/replaced_submission_*.tgz") == {"a": "first", "b": "first"}


def test_evaluation_sees_only_this_selection_and_reports_observed_coverage(bench, monkeypatch):
    root, launch, state = bench
    attempts = []
    original = subprocess.run

    def evaluate(cmd, **kwargs):
        if cmd[0] != "synthetic-programbench":
            return original(cmd, **kwargs)
        folder = Path(cmd[2])
        if cmd[1] == "eval":
            attempts.append((folder, answers(folder), list(folder.glob("*/score.json"))))
            if len(attempts) == 1:
                (folder / "a/score.json").write_text('{"score": 0}')
                (folder / "b/score.json").write_text('{"error": "incomplete"}')
        else:
            assert folder == attempts[-1][0]
        return subprocess.CompletedProcess(cmd, 0, stdout="external score", stderr="")

    monkeypatch.setattr(adapter.subprocess, "run", evaluate)
    assert launch("--eval") == 0
    first = json.loads((root / "run_manifest.json").read_text())
    state.update(answer="second", ids="ac")
    solve = programbench.submit_and_wait

    def partial(*args, **kwargs):
        if kwargs["checkpoint_path"].parent.name == "c":
            return {"status": "failed"}
        return solve(*args, **kwargs)

    monkeypatch.setattr(programbench, "submit_and_wait", partial)
    assert launch("--redo-existing", "--eval") == 1
    assert attempts[1][1:] == ({"a": "second"}, [])
    assert attempts[0][0] != attempts[1][0] and (attempts[0][0] / "a/score.json").is_file()
    coverage = first["extra"]["evaluation_coverage"]
    assert (coverage["assigned"], coverage["submitted"], coverage["evaluated_ids"], coverage["unknown_ids"]) == (
        2, 2, ["a"], ["b"])
    latest = json.loads((root / "programbench_eval_result.json").read_text())
    assert latest["info"]["stdout"] == "external score"
    assert latest["coverage"]["assigned"] == 2 and latest["coverage"]["unknown_ids"] == ["a"]
    assert latest["coverage"]["missing_ids"] == ["c"]
    assert latest["coverage"]["evaluated_ids"] == []
    assert json.loads((root / "run_manifest.json").read_text())["official_command"] == latest["eval"]["cmd"]
    old_a, old_b, new_a, new_c = map(json.loads, (root / "result_index.jsonl").read_text().splitlines())
    assert old_b["details"]["launch_id"] == old_a["details"]["launch_id"] == first["extra"]["launch_id"]
    assert new_a["details"]["launch_id"] != old_a["details"]["launch_id"]
    assert new_a["details"]["launch_id"] == new_c["details"]["launch_id"]


@pytest.mark.parametrize("ending", [None, KeyboardInterrupt], ids=["failed", "interrupted"])
def test_a_redo_without_a_new_answer_leaves_none_and_a_resume_solves_the_rest(bench, ending):
    root, launch, state = bench
    assert launch() == 0
    state.update(answer=ending, solved=[])
    try:
        launch("--redo-existing")
    except KeyboardInterrupt:
        pass
    assert answers(root) == {}
    assert answers(root, "*/replaced_submission_*.tgz") == {"a": "first", "b": "first"}

    state["answer"] = "second"
    assert launch() == 0
    assert state["solved"] == ["a", "b"] and answers(root) == {"a": "second", "b": "second"}


def test_a_resume_and_a_previewed_redo_leave_finished_answers_alone(bench):
    root, launch, state = bench
    assert launch() == 0
    finished = {path: path.read_bytes() for path in root.glob(ANSWERS)}
    state.update(answer="second", solved=[])

    assert launch() == 0
    with pytest.raises(SystemExit) as exc:
        launch("--redo-existing", "--dry-run")
    assert exc.value.code == 2

    assert state["solved"] == []
    assert state["cancelled"] == []
    assert {path: path.read_bytes() for path in root.glob("*/*submission*")} == finished


def test_resume_refuses_a_different_private_model_without_recording_its_name(bench, monkeypatch):
    root, launch, state = bench
    state["private_model"] = "private/first"

    def profile(*_args, raw=None):
        raw["OUROBOROS_MODEL_LIGHT"] = state["private_model"]
        return {"available": True, "refuse": [], "settings": {"OUROBOROS_MODEL_LIGHT": "withheld"}}

    monkeypatch.setattr(programbench, "served_profile", profile)
    assert launch() == 0
    original = answers(root)
    state["private_model"] = "private/changed"

    assert launch() == 2
    assert state["solved"] == ["a", "b"] and answers(root) == original
    for path in root.glob("*.json"):
        text = path.read_text(encoding="utf-8")
        assert "private/first" not in text and "private/changed" not in text


@pytest.mark.parametrize("change", ["version", "server", "provider", "connection", "processing", "attestation"])
def test_a_changed_target_cannot_take_over_a_run_or_its_records(bench, monkeypatch, change):
    root, launch, state = bench
    served = state["served"]
    served["OUROBOROS_OR_PROVIDER"] = '{"only":["private-host"]}'
    assert launch() == 0
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    state["ids"] = "a"
    flags = []
    if change == "version":
        state["version"] = "7.14.9"
    elif change == "server":
        flags = ["--ouroboros-url", "http://127.0.0.1:8771"]
    elif change == "provider":
        served["OUROBOROS_OR_PROVIDER"] = '{"only":["private-alternate"]}'
    elif change == "connection":
        served["OUROBOROS_CONNECTIONS"] = [{"kind": "openrouter", "name": "default",
                                           "provider_routing": '{"only":["private-alternate"]}'}]
    elif change == "processing":
        served["OUROBOROS_MODEL_PROCESSING_PREFERENCES"] = '{"main":"fast"}'
    else:
        def refuse(*_args):
            raise RuntimeError("unavailable")

        monkeypatch.setattr(programbench, "runtime_attestation", refuse)

    assert launch("--redo-existing", *flags) == (3 if change == "attestation" else 2)
    assert state["solved"] == ["a", "b"] and not state["cancelled"]
    assert all(p.read_bytes() == content for p, content in before.items())
    [refused] = root.glob("run_manifest_*.json")
    extra = json.loads(refused.read_text())["extra"]
    assert extra["outcome"] == "refused"
    assert extra["refusal"]["stage"] == ("runtime_attestation" if change == "attestation" else "resume_identity")
    digest = json.loads((root / "run_configuration.json").read_text())["served_settings_sha256"]
    for path in root.glob("*.json"):
        text = path.read_text()
        assert "private-host" not in text and "private-alternate" not in text
        if path.name != "run_configuration.json":
            assert digest not in text


def test_only_raising_the_served_budget_still_resumes(bench):
    root, launch, state = bench
    assert launch() == 0
    first = (root / "run_manifest.json").read_bytes()
    state["served"]["TOTAL_BUDGET"] = 500
    assert launch() == 0
    assert state["solved"] == ["a", "b"]
    assert [p.read_bytes() for p in root.glob("run_manifest_*.json")] == [first]


def test_redo_archives_the_manifest_without_hard_links(bench, monkeypatch):
    root, launch, state = bench
    assert launch() == 0
    latest = root / "run_manifest.json"
    first = latest.read_bytes()

    def unsupported(*_args, **_kwargs):
        raise OSError("hard links unavailable")

    monkeypatch.setattr(programbench.os, "link", unsupported)
    state["answer"] = "second"
    assert launch("--redo-existing") == 0
    assert answers(root) == {"a": "second", "b": "second"}
    assert [p.read_bytes() for p in root.glob("run_manifest_*.json")] == [first]
    assert json.loads(latest.read_bytes())["extra"]["launch_id"] != json.loads(first)["extra"]["launch_id"]


def test_linked_manifest_is_refused_before_redo(bench):
    root, launch, state = bench
    assert launch() == 0
    latest = root / "run_manifest.json"
    target = latest.rename(root / "target.json")
    try:
        latest.symlink_to(target)
    except OSError:
        pytest.skip("file symlinks unavailable")
    with pytest.raises(SystemExit) as refusal:
        launch("--redo-existing")
    assert refusal.value.code == 2
    assert latest.is_symlink() and not state["cancelled"]
    assert answers(root) == {"a": "first", "b": "first"}
    assert not list(root.glob("run_manifest_*.json"))


@pytest.mark.parametrize("failure", ["replace", "checkpoint"])
def test_interruption_before_selection_checkpoint_keeps_both_admissions(bench, monkeypatch, failure):
    root, launch, state = bench
    assert launch() == 0
    latest = root / "run_manifest.json"
    first = latest.read_bytes()
    state["ids"] = ["a"]
    replace = programbench.os.replace
    write = manifests.write_json

    def fail_publication(src, dst):
        if Path(dst) == latest:
            raise OSError("cannot publish manifest")
        replace(src, dst)

    def fail_checkpoint(path, payload):
        if path == latest:
            raise OSError("cannot publish manifest")
        write(path, payload)

    if failure == "replace":
        monkeypatch.setattr(programbench.os, "replace", fail_publication)
    else:
        monkeypatch.setattr(manifests, "write_json", fail_checkpoint)
    with pytest.raises(OSError, match="cannot publish manifest"):
        launch("--redo-existing")
    [other] = root.glob("run_manifest_*.json")
    previous, current = (latest, other) if failure == "replace" else (other, latest)
    assert previous.read_bytes() == first
    admitted = json.loads(current.read_text())
    assert admitted["extra"]["launch_id"] != json.loads(first)["extra"]["launch_id"]
    assert admitted["requested_task_ids"] == ["a"]
    assert admitted["output_paths"]["manifest"] == str(current)


@pytest.mark.parametrize("artifact, reason", [
    (adapter.SUBMISSION_BASENAME, "results_without_configuration"),
    (programbench.TASK_CHECKPOINT_BASENAME, "another_configuration"),
])
def test_an_unrelated_selection_cannot_claim_nested_work_without_a_ledger(bench, artifact, reason):
    root, launch, state = bench
    old = root / "group/b" / artifact
    old.parent.mkdir(parents=True)
    old.write_bytes(b'{"task_id":"prior"}')
    configuration = root / "run_configuration.json"
    if artifact == programbench.TASK_CHECKPOINT_BASENAME:
        configuration.write_bytes(b'{"solve_model":"prior"}')
    state["ids"] = ["a"]

    assert launch() == 2
    assert not state["solved"] and not state["cancelled"]
    assert old.read_bytes() == b'{"task_id":"prior"}'
    if artifact == programbench.TASK_CHECKPOINT_BASENAME:
        assert configuration.read_bytes() == b'{"solve_model":"prior"}'
    else:
        assert not configuration.exists()
    assert json.loads((root / "run_manifest.json").read_text())["extra"]["refusal"]["reason"] == reason


def test_private_routing_is_opt_in_and_excludes_even_masked_keys(bench):
    _, _, state = bench
    state["served"].update(OPENROUTER_API_KEY="prefix-one***", OUROBOROS_OR_PROVIDER="private-rule",
                           OUROBOROS_CONNECTIONS=[{"kind": "openrouter", "name": "secondary",
                                                  "provider_routing": "private-choice", "api_key": "prefix-two***"}])
    ordinary, private = {}, {}
    public = run_profile.observe_server("unused", raw=ordinary)
    assert public == run_profile.observe_server("unused", raw=private, raw_routing=True)
    assert "private-rule" not in json.dumps([public, ordinary])
    assert "private-choice" not in json.dumps([public, ordinary])
    assert private["OUROBOROS_OR_PROVIDER"] == "private-rule"
    assert private["OUROBOROS_CONNECTIONS"][0]["provider_routing"] == "private-choice"
    assert "prefix-" not in repr(private)


def test_dry_run_cannot_claim_the_folder_or_disturb_later_answers(bench):
    root, launch, state = bench
    assert launch("--dry-run", "--memory", "4g") == 0
    assert not state["solved"]
    [preview] = root.glob("dry_run_*")
    (preview / "a/workspace/submission.tar.gz").write_bytes(b"cleanroom input")
    assert launch() == 0
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    assert launch("--dry-run") == 0
    assert all(p.read_bytes() == content for p, content in before.items())
    assert state["solved"] == ["a", "b"] and not state["cancelled"]


def test_prepare_only_cannot_put_a_manual_answer_in_an_attested_folder(bench, monkeypatch, tmp_path):
    from devtools.benchmarks.programbench import run_programbench as prepare

    root, launch, _ = bench
    assert launch() == 0
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    monkeypatch.setattr(prepare, "preflight_cleanroom_container", lambda *_: pytest.fail("reached Docker"))
    monkeypatch.setattr(prepare.sys, "argv", [
        "prepare", "--repo-dir", str(tmp_path / "repo"), "--settings-path", str(tmp_path / "settings.json"),
        "--workspace", str(tmp_path), "--instruction-file", "unused", "--container-name", "unused",
        "--instance-id", "a", "--run-id", "same-id"])
    assert prepare.main() == 2
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before


def test_resume_finishes_archiving_old_submissions_before_solving(bench, monkeypatch):
    root, launch, state = bench
    assert launch() == 0
    archive = programbench.set_aside_submission

    def interrupt_after_first(instance_dir):
        archive(instance_dir)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(programbench, "set_aside_submission", interrupt_after_first)
        with pytest.raises(KeyboardInterrupt):
            launch("--redo-existing")
    assert answers(root) == {"b": "first"}

    state.update(answer="second", seen=[])
    assert launch() == 0
    assert state["seen"] == [[], ["a"]]
    assert answers(root) == {"a": "second", "b": "second"}
    assert answers(root, "*/replaced_submission_*.tgz") == {"a": "first", "b": "first"}


def test_export_refuses_answers_whose_redo_is_not_yet_prepared(tmp_path):
    from devtools.benchmarks.programbench.export_programbench_submissions import export_submissions

    source, dest = tmp_path / "source", tmp_path / "dest"
    (source / "a").mkdir(parents=True)
    (source / "a" / "submission.tar.gz").write_bytes(b"previous answer")
    (source / "redo_pending.json").write_text('["a"]', encoding="utf-8")
    with pytest.raises(ValueError, match="redo"):
        export_submissions(source_run=source, dest_run=dest, instance_ids=["a"], overwrite=False)
    assert not dest.exists()


def test_an_interrupted_packaging_is_never_a_submission(tmp_path, monkeypatch):
    workspace, target = tmp_path / "workspace", tmp_path / "a" / adapter.SUBMISSION_BASENAME
    workspace.mkdir()
    (workspace / "main.c").write_text("x", encoding="utf-8")

    def interrupted(self, *_args, **_kwargs):
        assert not target.exists()
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(tarfile.TarFile, "add", interrupted)
        with pytest.raises(KeyboardInterrupt):
            adapter.create_submission_tarball(workspace, target)
    assert list(target.parent.iterdir()) == []
    adapter.create_submission_tarball(workspace, target)
    assert [path.name for path in target.parent.iterdir()] == [adapter.SUBMISSION_BASENAME]


@pytest.mark.parametrize("flags, fields", [
    (["--cpus", "4.0", "--memory", "16384m", "--protected-path", "/workspace/secret/", "--protected-path", "tool"], []),
    (["--cpus", "8", "--protected-path", "tool", "--protected-path", "secret"], ["cleanroom_cpus"]),
    (["--memory", "8g", "--protected-path", "tool"], ["cleanroom_memory_bytes", "protected_paths"]),
], ids=["same", "cpus", "memory_and_paths"])
def test_a_folder_holds_answers_from_one_cleanroom_however_its_flags_are_spelled(bench, flags, fields):
    root, launch, state = bench
    assert launch("--protected-path", "/workspace/tool", "--protected-path", "secret") == 0
    before = {path: path.read_bytes() for path in root.glob(ANSWERS)}

    assert launch(*flags) == (2 if fields else 0)

    assert state["solved"] == ["a", "b"] and {path: path.read_bytes() for path in root.glob(ANSWERS)} == before
    if fields:
        [refusal] = [record["extra"]["refusal"] for record in
                     (json.loads(path.read_text(encoding="utf-8")) for path in root.glob("run_manifest_*.json"))]
        assert (refusal["reason"], sorted(refusal["fields"])) == ("another_configuration", fields)

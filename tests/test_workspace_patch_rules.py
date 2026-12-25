"""Who decides that a workspace change is junk.

A skill whose deliverable IS its build output (a bundled widget under
``dist/``) had that file silently dropped from ``workspace.patch``, because the
capture rules excluded generated-output directories by NAME — a rule inherited
from a benchmark capture script that owns its own copy and never imported this
module. The project's own ``.gitignore`` is the authority instead, and the
remaining host rules stay: the per-file size cap, git's binary verdict, and the
retained dotenv policy. Ordinary log and credential-named project files remain
captured content.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time

import pytest

from tests._workspace_git import git_repository


def _genesis_repo(root: pathlib.Path, gitignore: str = "") -> pathlib.Path:
    """A freshly created project: one commit, optionally a .gitignore."""
    git_repository(root, unborn=True)
    (root / "README.md").write_text("base\n", encoding="utf-8")
    tracked = ["README.md"]
    if gitignore:
        (root / ".gitignore").write_text(gitignore, encoding="utf-8")
        tracked.append(".gitignore")
    subprocess.run(["git", "add", *tracked], cwd=root, check=True, capture_output=True)
    subprocess.run(
        ["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-m", "init"],
        cwd=root, check=True, capture_output=True,
    )
    return root


def _capture(repo: pathlib.Path, out: pathlib.Path):
    from ouroboros.headless import write_workspace_patch_artifacts

    _artifacts, manifest = write_workspace_patch_artifacts(repo, out, task={})
    return (out / "workspace.patch").read_text(encoding="utf-8"), manifest


def test_a_project_without_a_gitignore_keeps_its_build_output_in_the_patch(tmp_path):
    repo = _genesis_repo(tmp_path / "repo")
    (repo / "dist").mkdir()
    (repo / "dist" / "widget.js").write_text("export const widget = 1;\n", encoding="utf-8")

    patch, manifest = _capture(repo, tmp_path / "artifacts")

    assert "dist/widget.js" in patch
    assert "dist/widget.js" in manifest["untracked_included"]
    assert manifest["exclude_rules_version"] == 5
    assert not [item["path"] for item in manifest["untracked_excluded"]]


def test_a_project_that_declares_dist_ignored_keeps_it_out_of_the_patch(tmp_path):
    repo = _genesis_repo(tmp_path / "repo", gitignore="dist/\n")
    (repo / "dist").mkdir()
    (repo / "dist" / "widget.js").write_text("export const widget = 1;\n", encoding="utf-8")
    (repo / "src.js").write_text("export const src = 1;\n", encoding="utf-8")

    patch, manifest = _capture(repo, tmp_path / "artifacts")

    assert "dist/widget.js" not in patch
    assert "src.js" in patch
    # Git-ignored files are outside the capture universe: they are not carried
    # and not reported as exclusions either.
    assert "dist/widget.js" not in [item["path"] for item in manifest["untracked_excluded"]]
    assert manifest["counts"]["untracked_excluded"] == 0


def test_the_remaining_host_vetoes_still_apply_to_generated_output(tmp_path, monkeypatch):
    repo = _genesis_repo(tmp_path / "repo")
    (repo / "dist").mkdir()
    (repo / "dist" / "widget.js").write_text("export const widget = 1;\n", encoding="utf-8")
    (repo / "dist" / "app.bin").write_bytes(b"\x7fELF\x00\x01\x02\x03binary\x00blob")
    (repo / "dist" / "build.log").write_text("noise\n", encoding="utf-8")
    (repo / "dist" / "big.js").write_text("x" * 200, encoding="utf-8")
    import ouroboros.workspace_patch_capture as patch_capture

    # v7: the capture predicate reads the cap through its own module binding
    # (workspace_patch_capture imports it from workspace_patch_rules); patch the reader.
    monkeypatch.setattr(patch_capture, "_PATCH_MAX_UNTRACKED_FILE_BYTES", 100)

    patch, manifest = _capture(repo, tmp_path / "artifacts")

    excluded = {item["path"]: item["reason"] for item in manifest["untracked_excluded"]}
    assert "dist/widget.js" in patch
    assert "binary file" in excluded.get("dist/app.bin", "")
    assert "dist/build.log" in patch
    assert "dist/build.log" in manifest["untracked_included"]
    assert "dist/build.log" not in excluded
    assert "size cap" in excluded.get("dist/big.js", "")


def test_the_snapshot_veto_agrees_with_the_patch_by_subtraction(tmp_path):
    """The delegated-run baseline snapshot asks the same predicate, so removing
    the name rule keeps the snapshot and the patch from drifting apart."""
    from ouroboros.headless import untracked_capture_veto_reason

    repo = _genesis_repo(tmp_path / "repo")
    (repo / "dist").mkdir()
    (repo / "dist" / "widget.js").write_text("export const widget = 1;\n", encoding="utf-8")
    (repo / "dist" / "run.log").write_text("noise\n", encoding="utf-8")

    assert untracked_capture_veto_reason(repo, "dist/widget.js") == ""
    assert untracked_capture_veto_reason(repo, "build/widget.js") == ""
    assert untracked_capture_veto_reason(repo, "dist/run.log") == ""


def test_the_benchmark_capture_script_owns_its_own_rule(tmp_path):
    """The comment that justified the host rule claimed consistency with the
    benchmark script. That script never imported this module and uses an
    any-depth rule of its own, so the two were never one rule."""
    from ouroboros import workspace_patch_rules

    script = pathlib.Path(__file__).resolve().parents[1] / "devtools" / "benchmarks" / "swe_bench_pro" / "capture_patch.sh"
    if script.is_file():
        text = script.read_text(encoding="utf-8")
        assert "dist/" in text
        assert "workspace_patch_rules" not in text
    assert workspace_patch_rules._patch_exclude_reason("dist/widget.js") == ""


def test_policy_exclusion_needs_verified_file_results_to_claim_delivery():
    from ouroboros.workspace_patch_rules import declared_capture_paths, format_patch_exclusions

    manifest = {"tracked_changed": ["lock", "tracked.bin", "edit.txt"],
                "tracked_excluded": [{"path": "lock", "reason": "incidental lockfile"},
                                     {"path": "tracked.bin", "reason": "file reference"}],
                "untracked_excluded": [{"path": "new.bin", "reason": "binary file"}],
                "file_output_changes": [{"path": "tracked.bin"}, {"path": "new.bin"}]}
    assert declared_capture_paths(manifest) == ["edit.txt", "new.bin", "tracked.bin"]
    out = format_patch_exclusions(manifest)
    assert "3 file(s) EXCLUDED" in out and "separate file result(s)" not in out
    out = format_patch_exclusions(manifest, [{"path": "tracked.bin"}, {"path": "new.bin"}], "applied", ["new.bin"])
    assert "1 file(s) EXCLUDED from this patch by capture policy: lock (incidental lockfile)" in out
    assert "2 separate file result(s) delivered and staged" in out
    assert "new.bin (binary file) [unstaged]; tracked.bin (file reference)." in out


def _files(repo: pathlib.Path, *names: str) -> None:
    for name in names:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x = 1\n", encoding="utf-8")


HELD_ENVIRONMENT_FILES = (".env", ".env.local", ".env-prod", ".envprod", ".envbak", ".env~", ".env_backup", ".envrc", ".envrc.local", "prod.env",
                          "prod.env.bak", ".env.android-dist", "settings.env.local", "cypress.env.json", "apps/web.env.production.local")
ORDINARY_LOOK_ALIKES = (".env.j2", ".env.d.ts", ".envoy.yaml", ".envoy/cds.yaml", ".environment.yml", ".envelopes/a.txt", "app.env.ts", "config/prod.env.js",
                        "environment.py", ".env.example", "prod.env.sample", ".env-example", "docker.env_sample")


def test_real_environment_files_stay_and_names_that_only_look_alike_travel(tmp_path):
    """One answer on every route: a capture, a declared output folder and the query door."""
    from ouroboros.tools.core_secret_paths import _is_runtime_secret_repo_path
    from ouroboros.tools.shell_outputs import _sensitive_output_component_reason

    repo = _genesis_repo(tmp_path / "repo")
    committed_by_its_template = ".envs/.local/.django"
    _files(repo, *HELD_ENVIRONMENT_FILES, *ORDINARY_LOOK_ALIKES, committed_by_its_template)
    _patch, manifest = _capture(repo, tmp_path / "artifacts")
    assert {row["path"] for row in manifest["sensitive_blocked"]} == set(HELD_ENVIRONMENT_FILES)
    assert set(manifest["untracked_included"]) == {*ORDINARY_LOOK_ALIKES, committed_by_its_template}
    assert _sensitive_output_component_reason(pathlib.PurePosixPath(committed_by_its_template).parts)  # as before
    for name in HELD_ENVIRONMENT_FILES:
        assert _sensitive_output_component_reason(pathlib.PurePosixPath(name).parts), name
        assert _is_runtime_secret_repo_path(name), name
    for name in ORDINARY_LOOK_ALIKES:
        assert not _sensitive_output_component_reason(pathlib.PurePosixPath(name).parts), name
        assert not _is_runtime_secret_repo_path(name), name


def test_a_folder_is_a_tools_own_by_its_reserved_name_or_its_marker_never_a_look_alike(tmp_path):
    repo = _genesis_repo(tmp_path / "repo")
    stores = ("node_modules/pkg/index.js", "src/__pycache__/m.pyc", ".yarn/cache/left-pad.zip", ".yarn/install-state.gz",
              "env311/pyvenv.cfg", "env311/lib/dep.py", "backend/.venv/pyvenv.cfg", "backend/.venv/lib/dep.py",
              "conda/conda-meta/history", "conda/lib/dep.py", "data/appendonlydir/x.aof", "htmlcov/index.html", "notes.tmp",
              "coverage.xml")
    own = ("env/production.yaml", "docs/venv/readme.md", ".yarn/patches/left-pad.patch", ".yarn/releases/yarn.cjs",
           "src/appendonlydir_reader.py", "src/htmlcov", "tools/.DS_Store_parser.py", "my_coverage.xml", "bin/env")
    _files(repo, *stores, *own)
    links = () if os.name == "nt" else ("web/node_modules", ".venv")  # one install linked into a copy is no result
    for link in links:
        (repo / link).parent.mkdir(exist_ok=True)
        (repo / link).symlink_to(tmp_path)
    _patch, manifest = _capture(repo, tmp_path / "artifacts")
    assert set(manifest["untracked_included"]) == set(own)
    assert {row["path"] for row in manifest["untracked_excluded"]} == {*stores, *links}


def test_a_report_left_in_an_emptied_environment_comes_home(tmp_path):
    """An engine's listing also names what the run deleted: a marker that is gone keeps nothing back."""
    from ouroboros.delegate_folder_results import RemoteReturn, _selected

    def state(text):
        return {"kind": "file", "sha256": text, "sizeBytes": 3}

    report = {"path": "results/report.csv", "before": None, "after": state("new")}
    for after, kept in ((None, False), (state("old"), True)):
        back = RemoteReturn(tmp_path, None)
        assert back.rows([{"path": "results/pyvenv.cfg", "before": state("old"), "after": after}, report]) == [(1, report)]
        assert bool(back.kept(report["path"], report["after"])) is kept
        saved = [{"source_path": "results/pyvenv.cfg", "side": side, "sha256": "old", "size": 3}
                 for side in ("before", "after")[:2 if after else 1]]
        chosen, held = _selected({"file_outputs": [*saved, {"source_path": report["path"], "side": "after", "sha256": "new", "size": 3}]})
        assert bool(held) is kept and bool(chosen) is not kept


def test_an_environment_stays_when_git_already_holds_or_ignores_its_marker(tmp_path):
    """A folder attached without Git, a helper's copy and a checkpoint commit the marker, so no new file shows it."""
    repo = _genesis_repo(tmp_path / "repo")
    _files(repo, "venv/pyvenv.cfg", "tools/py/pyvenv.cfg")
    (repo / ".gitignore").write_text("/tools/py/pyvenv.cfg\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "-c", "user.email=t@example.com", "-c", "user.name=T", "commit", "-qm", "as it was"],
                   cwd=repo, check=True, capture_output=True)
    installed = ("venv/lib/new_dep.py", "tools/py/lib/new_dep.py")
    _files(repo, *installed, "src/new.py")
    _patch, manifest = _capture(repo, tmp_path / "artifacts")
    assert manifest["untracked_included"] == ["src/new.py"]
    assert {row["path"] for row in manifest["untracked_excluded"]} == set(installed)


def test_every_skipped_file_is_named_and_what_tools_leave_is_one_row_with_its_count(tmp_path):
    from ouroboros.headless import write_workspace_patch_artifacts
    from ouroboros.workspace_patch_rules import format_patch_exclusions

    repo = _genesis_repo(tmp_path / "repo")
    _files(repo, "src/feature.py", *(f"part{i:02}.env" for i in range(60)),
           *(f"node_modules/pkg{i:02}/index.js" for i in range(12)), *(f"out/part{i}.tmp" for i in range(9)),
           "src/__pycache__/m.pyc", "tests/__pycache__/m.pyc", ".DS_Store", "export/orders.rdb")
    rows, manifest = write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})
    said = format_patch_exclusions(manifest)
    assert "85 file(s) EXCLUDED" in said and "more (see" not in said
    assert all(f"part{i:02}.env (dotenv secret)" in said for i in range(60))
    for kind in ("node_modules/ (12 files: env/cache directory)", "out/*.tmp (9 files: junk artifact)",
                 "**/__pycache__/ (2 files: env/cache directory)", ".DS_Store (junk artifact)", "export/orders.rdb (junk artifact)"):
        assert kind in said, kind
    [row] = [row for row in rows if row["kind"] == "workspace_patch_manifest"]
    # The card's own list: the first fifty, and nothing that only tools left there.
    assert (len(row["left_out"]), row["left_out_total"]) == (50, 62)
    assert {"path": "part00.env", "reason": "dotenv secret"} in row["left_out"]


def test_a_repository_or_a_folder_link_made_inside_is_named_as_left_out_not_as_delivered(tmp_path):
    """No patch carries a library a helper cloned into its folder; the manifest said "included", so nobody knew to take it."""
    from ouroboros.workspace_patch_rules import format_patch_exclusions

    repo = _genesis_repo(tmp_path / "repo")
    _files(repo, "app.py")
    git_repository(repo / "vendor" / "lib", unborn=True)
    links = () if os.name == "nt" else ("assets",)
    for link in links:
        (repo / link).symlink_to("vendor")
    patch, manifest = _capture(repo, tmp_path / "artifacts")
    assert "app.py" in patch and manifest["untracked_included"] == ["app.py"]
    assert {row["path"]: row["reason"].split(":")[0] for row in manifest["untracked_excluded"]} == {
        "vendor/lib/": "a folder with a Git repository of its own", **{link: "a link to a folder" for link in links}}
    assert "vendor/lib/ (a folder with a Git repository of its own" in format_patch_exclusions(manifest)


def test_a_terminal_reads_the_sentence_of_the_card():
    """The rows and the words of web/tests/result_files.test.js, and silence where nothing was left out or an older
    server does not say."""
    from ouroboros.workspace_patch_rules import left_out_line

    rows = [{"path": f"big{index}.bin" if index else "a<b>.env", "reason": "why", **({"files": 2} if index == 1 else {})}
            for index in range(9)]
    record = {"kind": "workspace_patch_manifest", "left_out": rows, "left_out_total": 12}
    names = ", ".join(["a<b>.env", "big1.bin (2 files)", *(f"big{index}.bin" for index in range(2, 8))])
    assert left_out_line({"artifacts": [None, {"kind": "workspace_patch"}, record]}) == (
        f"Not included in the result: {names}, … 4 more")
    assert left_out_line({"artifacts": [{**record, "left_out": rows[:1], "left_out_total": 1}]}) == (
        "Not included in the result: a<b>.env")
    for result in ({}, {"artifacts": None}, {"artifacts": [{"kind": "workspace_patch_manifest"}]}):
        assert left_out_line(result) == ""


def test_a_persons_own_old_file_is_not_named_on_every_later_card(tmp_path):
    from datetime import datetime, timezone

    from ouroboros.headless import write_workspace_patch_artifacts

    repo = _genesis_repo(tmp_path / "repo")
    _files(repo, ".env.local")
    time.sleep(0.05)  # a file system may date a file a few milliseconds late
    began = datetime.now(timezone.utc).isoformat()
    time.sleep(0.05)
    _files(repo, "copied.env", "made.env")
    os.utime(repo / "copied.env", (1, 1))  # as a copy that keeps its source's date
    ours = ["copied.env", "made.env"]
    for task, named in (({"started_at": began}, ours), ({}, [".env.local", *ours])):  # no start on record: unknown
        rows, manifest = write_workspace_patch_artifacts(repo, tmp_path / f"a{len(named)}", task=task)
        assert [row["path"] for row in next(r for r in rows if r["kind"] == "workspace_patch_manifest")["left_out"]] == named
        assert len(manifest["sensitive_blocked"]) == 3  # the reply and the manifest hold them all


def test_a_manifest_written_by_the_previous_rules_is_read_as_it_was_written():
    """The fixture is the previous version's own output for a project that has look-alikes, a real ``.env`` and
    twelve library files. Nothing in it is decided again: what that version held back is named as held back."""
    from ouroboros.workspace_patch_rules import format_patch_exclusions, left_out_rows

    old = json.loads((pathlib.Path(__file__).parent / "fixtures" / "workspace_patch_manifest_rules4.json")
                     .read_text(encoding="utf-8"))
    assert old["exclude_rules_version"] == 4
    said = format_patch_exclusions(old)
    for name in (".env (dotenv secret)", ".envoy.yaml (dotenv secret)", "app.env.ts (dotenv secret)",
                 "notes.tmp (junk artifact)", "env/ (env/cache directory)", "node_modules/ (12 files: "):
        assert name in said, name
    assert sum(row.get("files", 1) for row in left_out_rows(old)) == 17
    # A look-alike that version called junk keeps its own name: it is the very file a reader may be missing.
    held = {"untracked_excluded": [{"path": path, "reason": f"junk artifact: {path}"} for path in ("src/appendonlydir_a.py", "src/b_coverage.xml")]}
    assert [row["path"] for row in left_out_rows(held)] == ["src/appendonlydir_a.py", "src/b_coverage.xml"]
    probe = {"untracked_excluded": [{"path": "probe.py", "reason": "declared ephemeral scratch (v6.52.2)"}]}
    assert left_out_rows(probe) == [{"path": "probe.py", "reason": "declared ephemeral scratch (v6.52.2)"}]
    assert left_out_rows(probe, made=lambda _path: True) == []  # a person looks for no probe


@pytest.mark.parametrize("name,kept", [
    ("env/", True), ("backend/.venv/", True), ("node_modules/", True), (".env", True),
    ("env/production.yaml", False), (".yarn/", False), ("dist/", False), ("environment/", False)])
def test_where_only_names_are_known_an_ignored_folder_is_judged_by_its_usual_name(name, kept):
    from ouroboros.workspace_patch_rules import environment_roots, exclude_reason_by_name

    assert bool(exclude_reason_by_name(name)) is kept
    walked = environment_roots(["tools/py/pyvenv.cfg", "tools/py/lib/dep.py"])
    assert exclude_reason_by_name("tools/py/lib/dep.py", walked) and not exclude_reason_by_name("tools/py.md", walked)


def test_a_new_projects_listing_names_the_folders_it_did_not_open(tmp_path):
    from ouroboros.headless import _build_deliverable_manifest

    _files(tmp_path, "src/app.py", "docs/env/readme.md", "node_modules/pkg/index.js", "tool/.venv/pyvenv.cfg",
           "tool/.venv/lib/dep.py")
    listing = _build_deliverable_manifest(tmp_path, "task", "")
    assert [row["rel"] for row in listing["contents"]] == ["docs/env/readme.md", "src/app.py"]
    assert [(row["rel"], row["type"]) for row in listing["excluded"]] == [
        ("node_modules", "directory"), ("tool/.venv", "directory")]

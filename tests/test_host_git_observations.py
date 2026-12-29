"""Host Git reads preserve the index, writers take its lock, and only a complete local listing proves absence."""

import json
import os
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import git_observation
from ouroboros.git_observation import TargetReadError, read_target_files
from supervisor import git_ops
from tests._workspace_git import FIXTURE_AUTHOR, commit, git, world_git
from tests._worlds import clone, world
from tests.test_git_lock_owners import _git, _repo


def _index(repo):
    path = repo / ".git" / "index"
    stat = path.stat()
    return path.read_bytes(), stat.st_ino, stat.st_mtime_ns


@pytest.mark.parametrize(("reader", "changed"), [
    pytest.param("capture", False, id='capture-stat-dirty-same-content'),
    pytest.param("bounded", True, id='bounded-real-content'),
    pytest.param("shell", True, id='shell-real-content'),
    pytest.param("attribution", False, id='attribution-stat-dirty-same-content'),
    pytest.param("review", True, id='review-real-content'),
    pytest.param("tool", False, id='tool-stat-dirty-same-content'),
    pytest.param("preflight", True, id='preflight-real-content'),
    pytest.param("checkpoint", False, id='checkpoint-stat-dirty-same-content'),
    pytest.param("patch", True, id='patch-real-content'),
    pytest.param("streamed_patch", False, id='streamed_patch-stat-dirty-same-content'),
    pytest.param("subject", True, id='subject-real-content'),
    pytest.param("pr", False, id='pr-stat-dirty-same-content'),
    pytest.param("vcs_names", True, id='vcs_names-real-content'),
    pytest.param("vcs_diff", False, id='vcs_diff-stat-dirty-same-content'),
    pytest.param("selection", True, id='selection-real-content'),
])
def test_host_observations_never_write_the_index(tmp_path, monkeypatch, changed, reader):
    from ouroboros import mutation_attribution, utils
    from ouroboros.tools import review_file_pack, shell_effects, vcs_read

    monkeypatch.setattr(vcs_read, "_CONFIG_LOCATIONS", vcs_read._CONFIG_LOCATIONS | {"GIT_TRACE2_EVENT"})
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")  # defeat the test launcher's protective default
    trace = tmp_path / "git-trace.jsonl"
    _git(repo, "config", "trace2.eventTarget", str(trace))
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    seed = repo / "seed.txt"
    if changed:
        seed.write_text("different content\n", encoding="utf-8")
    stat = seed.stat()
    os.utime(seed, ns=(stat.st_atime_ns, stat.st_mtime_ns - 10_000_000_000))
    before = _index(repo)
    if reader in {"capture", "bounded"}:
        results = [git_ops.git_capture(["git", *args], timeout=10 if reader == "bounded" else None)
                   for args in (("status", "--porcelain"), ("diff", "--stat"))]
        assert all(row[0] == 0 for row in results)
        output = "".join(row[1] for row in results)
    elif reader == "shell":
        output = "".join(shell_effects._get_changed_files(repo))
    elif reader == "attribution":
        output = mutation_attribution._run_git(repo, "status", "--porcelain")
    elif reader == "review":
        output = "".join(review_file_pack.list_changed_paths_from_git_status(repo))
    elif reader == "tool":
        output = vcs_read._capture_read_git(repo, ["diff", "--stat"]).stdout.decode("utf-8")
    elif reader == "preflight":
        from ouroboros.workspace_preflight import _git_stdout
        output = _git_stdout(repo, ["git", "status", "--porcelain"], timeout=10)
    elif reader == "checkpoint":
        from ouroboros.coop_checkpoint import _run_git
        output = _run_git(["git", "status", "--porcelain"], repo).stdout
    elif reader in {"patch", "streamed_patch"}:
        from ouroboros.workspace_patch_capture import _git_bytes, _append_git_output
        cmd = ["git", "diff", "--stat"]
        if reader == "patch":
            output = _git_bytes(cmd, repo).decode("utf-8")
        else:
            captured = tmp_path / "captured.diff"
            errors = []
            with captured.open("wb") as stream:
                _append_git_output(cmd, repo, stream, allow_rc={0}, errors=errors, diagnostics=[])
            assert errors == []
            output = captured.read_text(encoding="utf-8")
    elif reader == "subject":
        from ouroboros.tools.review_subject import _git_bytes
        output = _git_bytes(repo, ["diff", "--stat"])[1].decode("utf-8")
    elif reader == "pr":
        from ouroboros.tools.git_pr import _g
        output = _g(["status", "--porcelain"], repo).stdout
    elif reader in {"vcs_names", "vcs_diff"}:
        from ouroboros.tools.registry import ToolContext
        output = vcs_read._vcs_read(ToolContext(repo_dir=repo, drive_root=tmp_path / "data"),
                                    action="diff", root="system_repo", name_only=reader == "vcs_names")
        assert "VCS target:" in output and "ERROR" not in output, output
    else:
        assert reader == "selection"
        from ouroboros.test_selection import changed_paths
        output = "".join(changed_paths(repo, "HEAD")[1])
    assert ("seed.txt" in output) is changed
    assert _index(repo) == before
    assert not (repo / ".git" / "index.lock").exists()
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert not [row for row in rows if row.get("label") == "do_write_index"]
    # The ordinary tool command seam shares the same convention.
    assert bool(utils.run_cmd(["git", "diff", "--stat"], cwd=repo)) is changed
    assert _index(repo) == before


@pytest.mark.parametrize("changed", [False, True], ids=["stat-only", "content"])
@pytest.mark.parametrize("operation", ["cherry_pick", "stage_merge"])
@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
@pytest.mark.parametrize("tight_budget", [False, True], ids=["one-batch", "chunked"])
def test_pr_integration_checks_content_before_writing(tmp_path, monkeypatch, changed, operation, binary, tight_budget):
    from ouroboros import argv_budget
    from ouroboros.git_observation import host_git_env
    from ouroboros.tools import git_pr
    from ouroboros.tools.registry import ToolContext

    repo = _repo(tmp_path)
    if binary:
        (repo / "seed.txt").write_bytes(b"\0original\n")
    # Put unconfirmed rows before a text edit, after a binary edit.
    others = [repo / f"{'z' if binary else 'a'}-other-{i:03}.dat" for i in range(12)]
    for path in others:
        path.write_bytes(b"\0unchanged")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "binary fixtures")
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", branch_dev="ouroboros")
    _git(repo, "checkout", "-qb", "integrate/pr-1")
    (repo / "feature.txt").write_text("incoming work\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    _git(repo, "commit", "-qm", "feature")
    feature = _git(repo, "rev-parse", "HEAD")
    if operation == "cherry_pick":
        _git(repo, "reset", "--hard", "HEAD~1")
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    if tight_budget:
        limit = (argv_budget.argv_env_bytes([], host_git_env())
                 + argv_budget.DEFAULT_HEADROOM_BYTES + 300)
        monkeypatch.setattr(argv_budget, "system_argv_limit_bytes", lambda: limit)

    def dirty_stat():
        seed = repo / "seed.txt"
        if changed:
            seed.write_bytes(b"\0owner work\n" if binary else b"owner work\n")
        for path in [seed, *others]:
            info = path.stat()
            os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))

    observed = []
    original = git_pr._g

    def capture(args, cwd, **kwargs):
        before = _index(repo)
        result = original(args, cwd, **kwargs)
        if args[0] in {"status", "diff"}:
            observed.append(args)
            assert _index(repo) == before, args
            assert not (repo / ".git" / "index.lock").exists()
        if operation == "stage_merge" and args == ["checkout", "ouroboros"]:
            # Checkout may refresh stat data; exercise the target-tree reader itself.
            assert result.returncode == 0
            dirty_stat()
        return result

    monkeypatch.setattr(git_pr, "_g", capture)
    if operation == "cherry_pick":
        dirty_stat()
        result = git_pr._cherry_pick_pr_commits(ctx, [feature])
    else:
        # The initial integration-branch status reader also sees the stat-only case.
        if not changed:
            dirty_stat()
        result = git_pr._stage_pr_merge(ctx, "integrate/pr-1")
    assert observed
    probes = [args for args in observed if "--patch" in args]
    if operation == "stage_merge":
        if changed and not binary:
            assert probes == [], "a text row already proves the tree changed"
        elif changed or not tight_budget:
            assert len(probes) == 1, "stop after the first confirmed binary batch"
        else:
            assert len(probes) > 1, "an unchanged tree must examine every argv chunk"
    if changed:
        assert "Working tree" in result and "changes" in result, result
        assert (repo / "seed.txt").read_bytes() == (b"\0owner work\n" if binary else b"owner work\n")
        assert _git(repo, "rev-parse", "--abbrev-ref", "HEAD") == "integrate/pr-1"
    else:
        assert result.startswith("✅"), result
        assert (repo / "feature.txt").read_text(encoding="utf-8") == "incoming work\n"
        if operation == "stage_merge":
            assert _git(repo, "rev-parse", "MERGE_HEAD") == feature
        else:
            assert _git(repo, "log", "-1", "--format=%s") == "feature"


@pytest.mark.parametrize(("setting", "fate"), [
    pytest.param((), "merged", id="no-setting"),
    pytest.param(("diff.external", "echo"), "merged", id="own-diff-program"),
    pytest.param(("color.ui", "always"), "merged", id="colour-always"),
    pytest.param(("apply.whitespace", "fix"), "merged", id="whitespace-fixed-on-apply"),
    pytest.param((), "renamed", id="a-rename-follows-the-target"),
    pytest.param(("diff.external", "echo"), "conflict", id="own-diff-program-and-a-conflict"),
    pytest.param(("diff.external", "echo"), "seed.txt", id="a-person-saves-the-adapted-file"),
    pytest.param(("color.ui", "always"), "feature.txt", id="a-person-saves-a-file-of-the-branch"),
    pytest.param((), "image.bin", id="a-program-makes-the-ignored-file-again"),
])
def test_a_staged_adaptation_reaches_the_merge_or_comes_back_whole(tmp_path, monkeypatch, setting, fate):
    """The adaptation leaves the folder while the branches change. It ends staged on the merge, or staged again on the
    integration branch, or the answer says that it is not back and names the command that shows it."""
    from ouroboros.tools import git_pr
    from ouroboros.tools.registry import ToolContext

    repo = _repo(tmp_path)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", branch_dev="ouroboros")
    seed = repo / "seed.txt"
    (repo / ".gitignore").write_text("*.bin\n", encoding="utf-8")  # the adaptation takes image.bin out of this rule
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-qm", "ignore")
    _git(repo, "checkout", "-qb", "integrate/pr-1")
    (repo / "feature.txt").write_text("incoming work\n", encoding="utf-8")
    _git(repo, "add", "feature.txt")
    _git(repo, "commit", "-qm", "feature")
    if fate in {"conflict", "renamed"}:  # the merge itself is clean; the target changed the file the adaptation touches
        _git(repo, "checkout", "-q", "ouroboros")
        seed.write_text("the target's own seed\n", encoding="utf-8")
        _git(repo, "commit", "-qam", "target")
        _git(repo, "checkout", "-q", "integrate/pr-1")
    if setting:
        _git(repo, "config", *setting)
    if fate == "renamed":
        seed.rename(repo / "moved.txt")
    else:
        seed.write_text("adapted seed, two spaces kept  \n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.bin\n!image.bin\n", encoding="utf-8")
    (repo / "image.bin").write_bytes(b"\0a picture")
    assert git_pr._stage_adaptations(ctx).startswith("✅")
    adapted, rows = _git(repo, "write-tree"), _git(repo, "ls-files", "-s", "--", "seed.txt", "image.bin")
    original = git_pr._g

    def saved_meanwhile(args, cwd, **kwargs):
        result = original(args, cwd, **kwargs)
        if args == ["checkout", "ouroboros"] and "." in fate:
            (repo / fate).write_text("saved by a person\n", encoding="utf-8")
        return result

    monkeypatch.setattr(git_pr, "_g", saved_meanwhile)

    result = git_pr._stage_pr_merge(ctx, "integrate/pr-1")

    branch, staged = _git(repo, "rev-parse", "--abbrev-ref", "HEAD"), _git(repo, "write-tree")
    if fate in {"merged", "renamed"}:
        assert result.startswith("✅"), result
        assert _git(repo, "ls-files", "-s", "--", "seed.txt", "image.bin") == rows
        assert _git(repo, "rev-parse", "MERGE_HEAD") == _git(repo, "rev-parse", "integrate/pr-1")
        if fate == "renamed":
            assert (repo / "moved.txt").read_text(encoding="utf-8") == "the target's own seed\n"
    elif fate == "conflict":
        assert "re-apply failed" in result and result.endswith("Back on 'integrate/pr-1' with the staged adaptation."), result
        assert (branch, staged) == ("integrate/pr-1", adapted)
    else:  # what the person saved stays, nothing is staged beside it, and the command of the answer shows the adaptation
        assert (repo / fate).read_text(encoding="utf-8") == "saved by a person\n"
        there = "ouroboros" if fate == "feature.txt" else "integrate/pr-1"
        said = "Not back on 'integrate/pr-1': " if fate == "feature.txt" else "Back on 'integrate/pr-1' without the staged adaptation: "
        assert branch == there and f"\n{said}error: " in result, result
        assert staged == _git(repo, "rev-parse", "HEAD^{tree}")
        hint = result.partition("whole: git ")[2].removesuffix(" shows it.").split()
        assert hint[-1] == adapted and "+adapted seed" in _git(repo, *hint), result
    assert _git(repo, "diff", "--name-only") == ("seed.txt" if fate == "seed.txt" else "")  # the folder holds what is staged


@pytest.mark.parametrize(("rename", "binary_metadata", "comparison"), [
    pytest.param("renamed file.txt", False, "worktree", id='portable-name-text-metadata-worktree'),  # binary, mode and rename changes on every host
    pytest.param("renamed file.txt", False, "tree", id='portable-name-text-metadata-tree'),  # binary, mode and rename changes on every host
    pytest.param('renamed\t"file.txt', True, "staged", id='quoted-name-binary-metadata-staged', marks=pytest.mark.skipif(os.name == "nt", reason="a POSIX-only file name")),  # The quoting case: a tab and a double quote reach the output quoted, but Windows refuses such a name.
])
def test_vcs_names_keep_binary_mode_and_rename_changes(tmp_path, monkeypatch, comparison, binary_metadata, rename):
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.vcs_read import _vcs_read

    repo = _repo(tmp_path)
    binary = repo / "binary.dat"
    binary.write_bytes(b"\0before")
    (repo / "mode.sh").write_text("exit 0\n", encoding="utf-8")
    if binary_metadata:
        (repo / "mode.sh").write_bytes(b"\0mode only")
        (repo / "seed.txt").write_bytes(b"\0rename only")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fixtures")
    binary.write_bytes(b"\0after")
    _git(repo, "mv", "seed.txt", rename)
    _git(repo, "update-index", "--chmod=+x", "mode.sh")
    _git(repo, "add", "binary.dat")
    # Preserve filename quoting and rename destinations, including zero-line changes.
    if comparison == "worktree":
        options, refs = {"base": "HEAD"}, ["HEAD"]
    elif comparison == "staged":
        options, refs = {"staged": True}, ["--cached"]
    else:
        _git(repo, "commit", "-qm", "changes")
        options, refs = {"base": "HEAD~1", "head": "HEAD"}, ["HEAD~1", "HEAD"]
    expected = _git(repo, "diff", "--name-only", *refs)
    assert "binary.dat" in expected and "renamed" in expected
    if comparison != "worktree":
        assert "mode.sh" in expected
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    before = _index(repo)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data")
    output = _vcs_read(ctx, action="diff", root="system_repo", name_only=True, **options)
    assert output.split("\n\nVCS target:", 1)[0] == expected
    assert _index(repo) == before


def test_the_shell_reads_git_names_as_the_files_are_named(tmp_path):
    """Git's line formats C-quote a non-ASCII, quote or space name and print a rename as one ``old -> new`` field; the
    shell's changed-files list and its scratch check read Git's NUL-delimited records, so each name is the file's own:
    a changed file is recognized, a tracked one is refused as scratch and an untracked one is admitted."""
    from ouroboros.tools import shell_effects
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.shell_outputs import _changed_path_covers

    repo = _repo(tmp_path)
    report = "отчёт.txt"
    names = [report, "my report.txt", *(['quote"name.txt'] if os.name != "nt" else [])]  # Windows refuses the quote
    for name in [*names, "old name.txt"]:
        (repo / name).write_text("committed\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "names")
    for name in names:
        (repo / name).write_text("changed\n", encoding="utf-8")
    _git(repo, "mv", "old name.txt", "новое имя.txt")
    (repo / "черновик.txt").write_text("untracked\n", encoding="utf-8")

    changed = shell_effects._get_changed_files(repo)
    assert sorted(changed) == sorted([*names, "новое имя.txt", "old name.txt", "черновик.txt"]), changed
    assert _changed_path_covers(report, set(changed))
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", task_id="git-names")

    def scratch(name):
        return shell_effects._scratch_safety_reason(ctx, shell_effects._resolve_scratch_abs([name], repo), repo, repo)

    assert "git-tracked" in scratch(report) and scratch("черновик.txt") == ""


def test_the_shell_names_each_status_record_field(tmp_path):
    """With ``status.renames=copies`` Git pairs a copy with its source and also lists the source's own change: the
    changed-files list keeps one name per record field, so a staged copy that later becomes an addition changes the
    list the before/after comparison reads, even though the distinct names stay the same."""
    from ouroboros.tools import shell_effects

    repo = _repo(tmp_path)
    _git(repo, "config", "status.renames", "copies")
    (repo / "copy.txt").write_bytes((repo / "seed.txt").read_bytes())
    (repo / "seed.txt").write_text("the source changed too\n", encoding="utf-8")
    _git(repo, "add", "-A")
    records = _git(repo, "status", "--porcelain=v1", "-z").split("\0")
    assert records[:3] == ["C  copy.txt", "seed.txt", "M  seed.txt"], records  # the case really ran

    assert shell_effects._get_changed_files(repo) == ["copy.txt", "seed.txt", "seed.txt"]


@pytest.mark.parametrize("command", [("reset", "--hard", "HEAD"), ("commit", "--allow-empty", "-qm", "writer"),
                                   ("merge", "--no-edit", "other")])
def test_writer_locks_remain_mandatory(tmp_path, monkeypatch, command):
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    if command[0] == "merge":
        _git(repo, "checkout", "-b", "other")
        (repo / "other.txt").write_text("merge me\n", encoding="utf-8")
        _git(repo, "add", "other.txt")
        _git(repo, "commit", "-qm", "other")
        _git(repo, "checkout", "ouroboros")
    lock = repo / ".git" / "index.lock"
    lock.write_bytes(b"external writer")
    inode = lock.stat().st_ino
    rc, _, error = git_ops.git_capture(["git", *command])
    assert rc != 0 and "index.lock" in error
    assert (lock.read_bytes(), lock.stat().st_ino) == (b"external writer", inode)
    lock.unlink()  # fixture owner releases it
    assert git_ops.git_capture(["git", *command])[0] == 0


def test_observation_does_not_repair_corruption_but_a_writer_can(tmp_path, monkeypatch):
    repo = _repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    index = repo / ".git" / "index"
    index.write_bytes(b"broken")
    before = _index(repo)
    assert git_ops.git_capture(["git", "status", "--porcelain"])[0] != 0
    assert _index(repo) == before and not list(index.parent.glob("index.corrupt.*"))
    assert git_ops.git_capture(["git", "reset", "--mixed", "HEAD"], repair_index=True)[0] == 0
    assert _git(repo, "ls-files") == "seed.txt"


def test_read_policy_beats_inherited_config_without_losing_it(tmp_path, monkeypatch):
    from ouroboros.git_observation import host_git_env

    assert git_ops.host_git_env is host_git_env
    repo = _repo(tmp_path)
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    env = git_ops.host_git_env()
    for key in ("core.autocrlf", "diff.autoRefreshIndex"):
        result = subprocess.run(["git", "config", "--get", key], cwd=repo, env=env,
                                capture_output=True, text=True, check=True)
        assert result.stdout.strip() == "false"


@pytest.mark.parametrize("count,valid", [
    ("not-a-number", False), ("-1", False), ("1_0", False), ("１", False), ("1 ", False),
    ("", True),
])
def test_inherited_config_count_keeps_gits_own_result(tmp_path, monkeypatch, count, valid):
    """Bad configuration returns Git's diagnostic, while valid counts still work."""
    repo = _repo(tmp_path)
    _git(repo, "config", "core.autocrlf", "false")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setenv("GIT_CONFIG_COUNT", count)
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "core.autocrlf")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "false")
    command = ["git", "config", "--get", "core.autocrlf"]
    expected = subprocess.run(command, cwd=repo, capture_output=True, text=True,
                              env={**os.environ, "LC_ALL": "C", "LANG": "C"})
    assert (expected.returncode == 0) is valid
    assert git_ops.git_capture(command) == (
        expected.returncode, expected.stdout.strip(), expected.stderr.strip())


@pytest.mark.parametrize("changed", [False, True], ids=["stat-only", "content"])
@pytest.mark.parametrize("file_reference", [False, True], ids=["patch", "file-reference"])
@pytest.mark.parametrize("binary", [False, True], ids=["text", "binary"])
@pytest.mark.parametrize("count", [1, 30])
def test_workspace_capture_lists_only_real_tracked_changes(tmp_path, monkeypatch, changed, file_reference, binary, count):
    from ouroboros import workspace_patch_capture as capture

    repo = _repo(tmp_path)
    others = [repo / f"unchanged-{i:03}.dat" for i in range(count - 1)]
    if binary:
        (repo / "seed.txt").write_bytes(b"\0original payload\n")
    for path in others:
        path.write_bytes(b"\0original payload\n" if binary else b"original payload\n")
    _git(repo, "add", ".")
    _git(repo, "commit", "--allow-empty", "-qm", "fixtures")
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    trace = tmp_path / "git-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    if file_reference:
        monkeypatch.setattr(capture, "_PATCH_FILE_REFERENCE_BYTES", 8)
    seed = repo / "seed.txt"
    if changed:
        seed.write_bytes(b"\0changed payload!\n" if binary else b"changed payload\n")
    for path in [seed, *others]:
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))
    before = _index(repo)
    artifacts, manifest = capture.write_workspace_patch_artifacts(repo, tmp_path / "artifacts", task={})
    assert manifest["errors"] == []
    assert manifest["status"] == ("ready_with_changes" if changed else "ready_no_changes")
    assert manifest["tracked_changed"] == (["seed.txt"] if changed else [])
    assert manifest["counts"]["tracked_changed"] == int(changed)
    assert bool(manifest["file_output_changes"]) is (changed and file_reference)
    assert any(row["kind"] == "workspace_file_outputs" for row in artifacts) is (changed and file_reference)
    assert any(row["kind"] == "workspace_patch" for row in artifacts) is (changed and not file_reference)
    assert _index(repo) == before
    assert not (repo / ".git" / "index.lock").exists()
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    probes = [row["argv"] for row in rows if row.get("event") == "start" and "--patch" in row["argv"]]
    assert len(probes) == int(binary), probes
    assert not [row for row in rows if row.get("label") == "do_write_index"]


@pytest.mark.parametrize("changed", [False, True], ids=["stat-only", "content"])
@pytest.mark.parametrize("reader", ["vcs_names", "selection"])
@pytest.mark.parametrize("name", ["binary.dat", "binary[1].dat"])
@pytest.mark.parametrize("count", [1, 30, 100])
def test_binary_path_observers_compare_content(tmp_path, monkeypatch, changed, reader, name, count):
    """Binary numstat rows alone prove neither edits nor an unchanged tree."""
    from ouroboros.git_observation import host_git_env

    repo = _repo(tmp_path)
    seed = repo / name
    seed.write_bytes(b"\0before")
    others = [repo / f"unchanged-{i:03}.dat" for i in range(count - 1)]
    for path in others:
        path.write_bytes(b"\0before")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "binary seed")
    trace = tmp_path / "git-trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    monkeypatch.setenv("GIT_OPTIONAL_LOCKS", "1")
    if changed:
        seed.write_bytes(b"\0after!")  # same size, different content
    for path in [seed, *others]:
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))
    before = _index(repo)
    if reader == "selection":
        from ouroboros.test_selection import changed_paths
        paths = list(changed_paths(repo, "HEAD")[1])
    else:
        from ouroboros.tools.registry import ToolContext
        from ouroboros.tools.vcs_read import _vcs_read
        ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data")
        output = _vcs_read(ctx, action="diff", root="system_repo", name_only=True)
        assert "VCS target:" in output and "ERROR" not in output, output
        names = output.split("VCS target:", 1)[0].rstrip("\n")
        paths = [json.loads(path) if path.startswith('"') else path for path in names.splitlines()]
    assert paths == ([name] if changed else [])
    assert _index(repo) == before
    assert not (repo / ".git" / "index.lock").exists()
    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines()]
    assert not [row for row in rows if row.get("label") == "do_write_index"]
    starts = [row["argv"] for row in rows if row.get("event") == "start"]
    probes = [args for args in starts if "--patch" in args]
    assert len(probes) == 1, probes
    assert len(starts) == {"selection": 4, "vcs_names": 2}[reader], starts
    # The content oracle also reads without refreshing the index.
    result = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=repo, env=host_git_env())
    assert result.returncode == int(changed)
    assert _index(repo) == before


@pytest.mark.parametrize(("text_reader", "quoted", "changed"), [
    pytest.param(False, False, True, id='bytes-False-content'),
    pytest.param(True, True, False, id='text-True-stat-only'),
])
def test_binary_batches_keep_literal_and_git_quoted_paths(tmp_path, monkeypatch, changed, quoted, text_reader):
    from ouroboros import argv_budget
    from ouroboros.git_observation import host_git_env, numstat_paths

    repo = _repo(tmp_path)
    names = ["space file.dat", "binary[1].dat", "binary1.dat", "é猫.dat"]
    if os.name != "nt":
        names += ['quote".dat', "tab\t.dat", "line\n.dat", "slash\\.dat", ":(glob)*.dat"]
    for name in names:
        (repo / name).write_bytes(b"\0before")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "literal fixtures")
    _git(repo, "config", "core.quotePath", str(quoted).lower())
    _git(repo, "config", "diff.mnemonicPrefix", "true")
    _git(repo, "config", "color.ui", "always")
    for i, name in enumerate(names):
        path = repo / name
        if changed and i % 2 == 0:
            path.write_bytes(b"\0after!")
        info = path.stat()
        os.utime(path, ns=(info.st_atime_ns, info.st_mtime_ns - 10_000_000_000))
    env = host_git_env()
    limit = argv_budget.argv_env_bytes([], env) + argv_budget.DEFAULT_HEADROOM_BYTES + 300
    monkeypatch.setattr(argv_budget, "system_argv_limit_bytes", lambda: limit)
    calls = []

    def read(args):
        calls.append(args)
        output = subprocess.run(args, cwd=repo, env=env, capture_output=True, check=True).stdout
        return output.decode("utf-8", "surrogateescape") if text_reader else output

    command = ["git", "diff", "--numstat", "-z", "HEAD", "--"]
    before = _index(repo)
    paths = numstat_paths(read(command), command, read)
    assert set(paths) == (set(names[::2]) if changed else set())
    assert len(calls) > 2, "exercise multiple transport chunks"
    for args in calls[1:]:
        assert argv_budget.argv_budget_excess(args, env=env) == ""
        assert all(spec.startswith(":(literal)") for spec in args[args.index("--") + 1:])
    assert _index(repo) == before
    assert not (repo / ".git" / "index.lock").exists()


def _build_target(repo):
    world_git(repo, "init", "-q", "--template=")
    (repo / "dir").mkdir()
    (repo / "dir" / "empty").write_bytes(b"")
    (repo / "dir" / "a[1]").write_bytes(b"\0\n\xff\n")
    (repo / "dir" / "a1").write_bytes(b"different")
    (repo / "--help").write_bytes(b"flag")
    if os.name != "nt":
        (repo / ":(glob)*\n\t").write_bytes(b"literal")
    world_git(repo, "add", ".")
    world_git(repo, "update-index", "--chmod=+x", "--", "--help")
    world_git(repo, "-c", FIXTURE_AUTHOR[0], "-c", FIXTURE_AUTHOR[1], "commit", "-qm", "files")


@pytest.fixture
def target(tmp_path):
    repo = clone(world("git-target-files", _build_target), tmp_path / "target")
    return repo, git(repo, "rev-parse", "HEAD").decode().strip()


@pytest.mark.parametrize(("key", "value"), [("core.fsyncObjectFiles", "true"), ("core.fsync", "bogus")])
def test_restart_finalization_reads_literal_files_with_git_config_warnings(target, monkeypatch, key, value):
    from ouroboros.tools import shell_process

    repo, sha = target
    (repo / "dir" / "empty").write_bytes(b"uncommitted")
    expected = {"--help": b"flag", "dir/empty": b"", "dir/a[1]": b"\0\n\xff\n",
                "dir/*": None, "dir/EMPTY": None, "absent/file": None}
    if os.name != "nt":
        expected[":(glob)*\n\t"] = b"literal"
    monkeypatch.setattr(shell_process, "stop_begun", lambda: True)
    monkeypatch.setenv("GIT_LITERAL_PATHSPECS", "0")
    monkeypatch.setenv("GIT_GLOB_PATHSPECS", "1")
    monkeypatch.setenv("GIT_ICASE_PATHSPECS", "1")
    monkeypatch.setenv("GIT_TRACE", "1")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", key)
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", value)
    with shell_process.exit_finalization():
        assert read_target_files(repo, sha, iter([*expected, "dir/empty"])) == expected
        assert read_target_files(repo, sha, ["missing"]) == {"missing": None}
    assert os.environ["GIT_LITERAL_PATHSPECS"] == "0"


def test_target_read_respects_stop_and_panic_before_launch(tmp_path, monkeypatch):
    from ouroboros.tools import shell_process

    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("started Git after admission closed"))
    monkeypatch.setattr(shell_process, "stop_begun", lambda: True)
    with pytest.raises(TargetReadError, match="admission is closed"):
        read_target_files(tmp_path, "a" * 40, ["file"])
    monkeypatch.setattr(shell_process, "panic_termination_requested", lambda: True)
    with shell_process.exit_finalization(), pytest.raises(TargetReadError, match="Emergency Stop"):
        read_target_files(tmp_path, "a" * 40, ["file"])


def test_only_a_full_commit_id_identifies_the_tree(target):
    repo, sha = target
    git(repo, "-c", FIXTURE_AUTHOR[0], "-c", FIXTURE_AUTHOR[1], "tag", "-am", "tag", "release")
    for rev in ("release", "HEAD^{tree}", "HEAD:dir/empty"):
        oid = git(repo, "rev-parse", rev).decode().strip()
        with pytest.raises(TargetReadError):
            read_target_files(repo, oid, ["dir/empty"])
    with pytest.raises(TargetReadError):
        read_target_files(repo, sha, ["dir"])


def test_a_sha256_commit_is_not_its_40_character_prefix(tmp_path):
    init = subprocess.run(["git", "init", "-q", "--object-format=sha256"], cwd=tmp_path, capture_output=True)
    if init.returncode:
        pytest.skip(f"Git without SHA-256 support: {init.stderr!r}")
    (tmp_path / "file").write_bytes(b"bytes")
    sha = commit(tmp_path)
    assert len(sha) == 64 and read_target_files(tmp_path, sha, ["file"]) == {"file": b"bytes"}
    with pytest.raises(TargetReadError):
        read_target_files(tmp_path, sha[:40], ["file"])


def test_reject_bad_addresses_before_git(tmp_path, monkeypatch):
    (tmp_path / ".git").mkdir()
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda *a, **k: pytest.fail("started Git"))
    for bad in ["HEAD", "a" * 39, "a" * 41, "a" * 63, "g" * 64, "a" * 40 + "\n", "--help"]:
        with pytest.raises(TargetReadError):
            read_target_files(tmp_path, bad, ["file"])
    for bad in ["", ".", "..", "/file", "dir/", "dir//file", "a/./b", "a/../b", "C:/file", "a\\b", "a\0b"]:
        with pytest.raises(TargetReadError):
            read_target_files(tmp_path, "a" * 40, ["file", bad])


@pytest.mark.parametrize("rev", ["HEAD", "HEAD^{tree}", "HEAD:dir", "HEAD:dir/a1"])
def test_lost_object_invalidates_the_whole_answer(target, rev):
    repo, sha = target
    oid = git(repo, "rev-parse", rev).decode().strip()
    loose = repo / ".git" / "objects" / oid[:2] / oid[2:]
    loose.chmod(0o600)  # Windows will not unlink Git's read-only file.
    loose.unlink()
    with pytest.raises(TargetReadError):
        read_target_files(repo, sha, ["--help", "dir/a1", "dir/absent"])


def test_linked_worktree_has_its_own_checkout_binding(target, tmp_path):
    repo, sha = target
    linked = tmp_path / "linked"
    git(repo, "worktree", "add", "-q", "--no-checkout", "--detach", str(linked), sha)
    assert read_target_files(linked, sha, ["dir/a1"]) == {"dir/a1": b"different"}


def test_no_ancestor_ambient_repository_or_replaced_object(target, monkeypatch):
    repo, sha = target
    with pytest.raises(TargetReadError):
        read_target_files(repo / "dir", sha, ["dir/empty"])
    for key in ("GIT_DIR", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_REPLACE_REF_BASE"):
        with monkeypatch.context() as mp:
            mp.setenv(key, str(repo / ".git"))
            with pytest.raises(TargetReadError):
                read_target_files(repo, sha, ["dir/empty"])
    git(repo, "replace", "HEAD:dir/empty", "HEAD:dir/a1")
    with pytest.raises(TargetReadError, match="replacement"):
        read_target_files(repo, sha, ["dir/empty"])


def test_promised_blob_stays_missing_even_with_a_reachable_local_source(target, tmp_path, monkeypatch):
    source, sha = target
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    git(source, "config", "uploadpack.allowFilter", "true")
    git(source, "config", "uploadpack.allowAnySHA1InWant", "true")
    repo = tmp_path / "partial"
    git(tmp_path, "clone", "-q", "--no-checkout", "--filter=blob:none", source.as_uri(), str(repo))

    def missing():
        return {row for row in git(repo, "rev-list", "--objects", "--missing=print", sha).splitlines()
                if row.startswith(b"?")}

    before = missing()
    assert b"?" + git(source, "rev-parse", "HEAD:dir/a1").strip() in before
    assert read_target_files(repo, sha, ["dir/absent"]) == {"dir/absent": None}
    with pytest.raises(TargetReadError):
        read_target_files(repo, sha, ["dir/absent", "dir/a1"])
    assert missing() == before
    assert os.environ["GIT_ALLOW_PROTOCOL"] == "file"
    assert git(repo, "cat-file", "blob", "HEAD:dir/a1") == b"different"  # control: the local source answers


def test_unreliable_git_output_never_proves_absence(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from ouroboros.tools import shell_process
    from tests._tracked_process_fixtures import fake_tree_read

    (tmp_path / ".git").mkdir()
    bounded = git_ops._run_git_process_bounded
    sha, oid = "a" * 40, b"b" * 40
    entry = b"100644 blob " + oid + b"\tfile\0"
    batch = oid + b" blob 1\nx\n"
    startup = b"warning: ignoring an unsupported setting\n"

    def run(argv, **kwargs):
        if argv[-1] in {"--show-toplevel", "--absolute-git-dir"}:
            out = os.fsencode(tmp_path if argv[-1] == "--show-toplevel" else tmp_path / ".git") + b"\n"
        elif "for-each-ref" in argv:
            return 0, b"", startup + ref_error
        elif argv[-1].startswith("--batch-check"):
            out = sha.encode() + b" commit\n"
        elif "ls-tree" in argv:
            if isinstance(tree, Exception):
                raise tree
            return code, tree, startup + err
        else:
            assert argv[-2:] == ["cat-file", "--batch"] and kwargs["input_data"] == oid + b"\n"
            out = body
        return 0, out, startup

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", run)
    code, tree, body = 0, entry, batch
    err = ref_error = b""
    assert read_target_files(tmp_path, sha, ["file"]) == {"file": b"x"}
    for body in [b"", batch[:-1], batch[:-2], batch + b"\n", batch + batch, oid + b" missing\n",
                 batch.replace(oid, b"c" * 40), batch.replace(b"blob", b"tree"), batch.replace(b"1", b"+1")]:
        with pytest.raises(TargetReadError):
            read_target_files(tmp_path, sha, ["file"])
    body = batch
    for tree in [entry[:-1], entry + entry, entry.replace(b"file", b"other"), entry.replace(oid, b"abc"),
                 entry.replace(b"100644", b"120000"), entry.replace(b"100644 blob", b"160000 commit"),
                 OSError("no Git"), subprocess.TimeoutExpired(["git"], 30)]:
        with pytest.raises(TargetReadError):
            read_target_files(tmp_path, sha, ["file"])
    tree = InterruptedError("stop")
    with pytest.raises(InterruptedError):
        read_target_files(tmp_path, sha, ["file"])
    tree = b""
    assert read_target_files(tmp_path, sha, ["file"]) == {"file": None}
    # A child reaped elsewhere can report the same zero and empty streams without a known exit.
    with monkeypatch.context() as mp:
        mp.setattr(git_ops, "_run_git_process_bounded",
                   lambda argv, **kw: (bounded if "ls-tree" in argv else run)(argv, **kw))
        child = Mock(returncode=0, stdin=None, stdout=None, stderr=None)
        child.poll.return_value = 0
        child.communicate.return_value = (b"", b"")
        mp.setattr(shell_process, "_active_subprocesses", set())
        mp.setattr(shell_process, "contained_popen", Mock(return_value=child))
        fake_tree_read(mp, child, remains=None)
        with pytest.raises(TargetReadError) as refused:
            read_target_files(tmp_path, sha, ["file"])
        assert refused.value.__cause__.tree_ended is False
    for code, err, reason in [
        (0, startup, "unsupported setting"),  # even a repeated line is extra
        (128, b"", "exit 128"),
        (0, b"cannot read tree", "cannot read tree"),
        (128, b"cannot read tree", "cannot read tree"),
        (git_ops.FETCH_TIMEOUT_RC, b"", f"exit {git_ops.FETCH_TIMEOUT_RC}"),
        (0, b"warning: unable to read tree\n", "unable to read tree"),
    ]:
        with pytest.raises(TargetReadError, match=reason):
            read_target_files(tmp_path, sha, ["file"])
    code, err, ref_error = 0, b"", b"warning: ignoring broken ref refs/replace/abc\n"
    with pytest.raises(TargetReadError, match="broken ref"):
        read_target_files(tmp_path, sha, ["file"])


def test_target_reads_share_one_deadline(target, monkeypatch):
    repo, sha = target
    real, limits = git_ops._run_git_process_bounded, []

    def slow_git(argv, **kwargs):
        limits.append(kwargs["timeout"])
        return real(argv, **kwargs)

    monkeypatch.setattr(git_observation, "time", SimpleNamespace(monotonic=lambda: len(limits) * 12.0))
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", slow_git)
    with pytest.raises(TargetReadError, match="timed out"):
        read_target_files(repo, sha, ["dir/empty"])
    assert limits == [30.0, 18.0, 6.0]

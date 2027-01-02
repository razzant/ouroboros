"""Retired action restrictions, bounded history, and configured comparisons."""
import subprocess

import pytest
from tests.test_vcs_read_slice import world as _world, git

world = _world


@pytest.mark.parametrize("retired,action,other", [("vcs_status", "status", "diff"), ("vcs_diff", "diff", "status")])
def test_retired_names_are_unknown_and_saved_disables_withhold_only_their_action(world, retired, action, other):
    registry, ctx, _, _project = world
    assert registry.get_schema_by_name(retired) is None
    assert "Unknown tool" in registry.execute(retired, {})
    ctx.task_contract = {"disabled_tools": [retired]}
    blocked = registry.execute_result("vcs_read", {"action": action})
    assert blocked.code == "RESOURCE_CONSTRAINT_BLOCKED"
    assert registry.execute_result("vcs_read", {"action": other}).status == "ok"
    ctx.task_contract = {"disabled_tools": ["vcs_read"]}
    assert registry.execute_result("vcs_read", {"action": other}).code == "RESOURCE_CONSTRAINT_BLOCKED"
    ctx.task_contract = {}
    assert registry.execute_result("vcs_read", {"action": action}).status == "ok"
    from tests.test_preflight_recovery_authority import _presence_contract
    ctx.task_contract = _presence_contract(retired)
    assert registry.get_schema_by_name("vcs_read") is None


@pytest.mark.parametrize("repository", [None, "."])
def test_status_diff_keep_clean_filter_comparison(world, repository):
    registry, _, _, project = world
    (project / ".gitattributes").write_text("note.txt filter=normalize\n")
    git(project, "config", "filter.normalize.clean", "sed s/WORKTREE/CANONICAL/g")
    (project / "note.txt").write_text("WORKTREE\n")
    git(project, "add", ".gitattributes", "note.txt")
    git(project, "commit", "-qm", "normalized")
    # Force Git to compare bytes, rather than trusting a cached stat.
    (project / "note.txt").write_text("WORKTREE\n")
    args = {} if repository is None else {"repository": repository}
    for action in ("status", "diff"):
        result = registry.execute_result("vcs_read", {"action": action, "path": "note.txt", **args})
        assert result.status == "ok", result.text
        assert result.text.startswith("VCS target:"), result.text
    (project / "note.txt").write_text("changed WORKTREE\n")
    difference = registry.execute_result("vcs_read", {"action": "diff", "path": "note.txt", **args})
    assert "+changed CANONICAL" in difference.text
    # A required filter's failure is Git's own nonzero exit, and its stderr is bytes as well.
    git(project, "config", "filter.normalize.clean", "printf 'bad \\377 byte\\n' >&2; exit 3")
    git(project, "config", "filter.normalize.required", "true")
    failed = registry.execute_result("vcs_read", {"action": "diff", "path": "note.txt", **args})
    assert failed.code == "GIT_ERROR" and "clean filter 'normalize' failed" in failed.text, failed.text
    assert "bad \\xff byte" in failed.text and "can't decode" not in failed.text
    assert "OUTPUT_NOT_UTF8:" in failed.text


def test_conflict_diff_reads_when_git_cuts_a_character_of_valid_utf8(world):
    """Git 2.53 tears this combined header inside the arrow; a Git that repairs its header must also
    work. Compare with actual Git bytes, independently of whether this Git version tears them."""
    registry, _, _, project = world
    rows = [f"| D{i:02d} | domain {i} |" for i in range(1, 12)]

    def write(row):
        lines = ["# Domain map", "", "The manifest is the SSOT of the module→domain assignment.", "",
                 "| id | name |", "|---|---|", *rows[:4], row, *rows[5:]]
        (project / "map.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    write(rows[4])
    git(project, "add", "map.md")
    git(project, "commit", "-qm", "base")
    git(project, "checkout", "-qb", "side")
    write("| D05 | theirs |")
    git(project, "commit", "-qam", "theirs")
    git(project, "checkout", "-q", "-")
    write("| D05 | ours |")
    git(project, "commit", "-qam", "ours")
    assert subprocess.run(["git", "merge", "-q", "side"], cwd=project, capture_output=True).returncode == 1
    raw = subprocess.run(["git", "diff", "--", "map.md"], cwd=project, capture_output=True).stdout
    for stage in (1, 2, 3):
        subprocess.run(["git", "show", f":{stage}:map.md"], cwd=project, check=True,
                       capture_output=True).stdout.decode("utf-8")
    (project / "map.md").read_bytes().decode("utf-8")
    try:
        shown, escaped = raw.decode("utf-8").strip(), False
    except UnicodeDecodeError:
        shown, escaped = raw.decode("utf-8", "backslashreplace").strip(), True
    index = project / ".git" / "index"
    unmerged = index.read_bytes()
    result = registry.execute_result("vcs_read", {"action": "diff", "path": "map.md", "max_chars": 22000})
    assert result.status == "ok" and result.code == "OK", result.text
    assert result.text.startswith(shown) and "+ | D05 | theirs |" in result.text, result.text
    assert "\ufffd" not in result.text
    assert ("⚠️ OUTPUT_NOT_UTF8:" in result.text) == escaped
    clipped = registry.execute_result("vcs_read", {"action": "diff", "path": "map.md", "max_chars": 50})
    assert clipped.text.startswith(shown[:50] + "\n⚠️ OUTPUT_TRUNCATED:"), clipped.text
    assert ("⚠️ OUTPUT_NOT_UTF8:" in clipped.text) == escaped
    assert index.read_bytes() == unmerged


def test_diff_text_keeps_utf8_and_escapes_only_the_bytes_that_are_not(world):
    registry, _, _, project = world
    (project / "unicode.md").write_text("first\n", encoding="utf-8", newline="\n")
    (project / "latin1.txt").write_bytes(b"first\n")
    git(project, "add", "unicode.md", "latin1.txt")
    git(project, "commit", "-qm", "texts")
    # Valid output reads as text mode read it, CRLF included: only the last CR would fall to strip().
    (project / "unicode.md").write_bytes("Привет → 🤖\r\nдо встречи\r\n".encode())
    (project / "latin1.txt").write_bytes(b"caf\xe9\n")  # NUL-free, so Git diffs it as text
    added = "+Привет → 🤖\n+до встречи\n"
    plain = registry.execute_result("vcs_read", {"action": "diff", "path": "unicode.md"})
    assert plain.status == "ok" and added in plain.text, plain.text
    assert "OUTPUT_NOT_UTF8" not in plain.text
    for path in ("latin1.txt", ""):
        mixed = registry.execute_result("vcs_read", {"action": "diff", "path": path})
        assert mixed.status == "ok" and "+caf\\xe9\n" in mixed.text and "\ufffd" not in mixed.text, mixed.text
        assert "⚠️ OUTPUT_NOT_UTF8:" in mixed.text
    assert added in mixed.text  # valid characters stay characters beside escaped bytes
    clipped = registry.execute_result("vcs_read", {"action": "diff", "path": "latin1.txt", "max_chars": 10})
    assert "OUTPUT_TRUNCATED:" in clipped.text and "OUTPUT_NOT_UTF8:" in clipped.text
    summary = registry.execute_result("vcs_read", {"action": "diff", "stat": True})
    assert "2 files changed" in summary.text and "OUTPUT_NOT_UTF8" not in summary.text, summary.text


def test_status_diff_paths_normalize_like_the_retired_tools(world):
    registry, _, _, project = world
    (project / "note.txt").write_text("changed\n")
    for action in ("status", "diff"):
        for path in (str(project / "note.txt"), f"{project.name}/note.txt", "*.txt", "./"):
            result = registry.execute_result("vcs_read", {"action": action, "path": path, "max_chars": "4000"})
            assert result.status == "ok" and "note.txt" in result.text.split("VCS target:")[0], (action, path, result.text)
        assert registry.execute_result("vcs_read", {"action": action, "path": "*.md"}).text.startswith("VCS target:")


def test_history_names_entries_as_given_while_status_and_diff_take_worktree_spellings(world):
    registry, _, _, project = world
    # A package that moved from <repository name>/ to src/<repository name>/ (a src-layout migration).
    (project / project.name).mkdir()
    (project / project.name / "cli.py").write_text("old layout\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "old layout")
    old = git(project, "rev-parse", "HEAD")
    (project / "src").mkdir()
    git(project, "mv", project.name, f"src/{project.name}")
    git(project, "commit", "-qm", "src layout")
    entry = f"{project.name}/cli.py"
    assert "old layout" in registry.execute_result("vcs_read", {"action": "log", "path": entry}).text
    assert registry.execute_result("vcs_read", {"action": "file", "path": entry, "ref": old}).text.startswith("old layout")
    (project / "note.txt").write_text("changed\n")
    status = registry.execute_result("vcs_read", {"action": "status", "path": f"{project.name}/note.txt"})
    assert "note.txt" in status.text.split("VCS target:")[0], status.text


def test_file_reads_the_same_bytes_at_a_commit_a_tag_and_a_tree(world):
    """The program itself hands out tree ids (a staged candidate, a review's receipt): a file reads at one as at a commit.
    A blob holds no paths, history still needs a commit, and the path policy answers before any of them is read."""
    registry, ctx, _, project = world
    git(project, "tag", "-a", "v1", "-m", "release")
    commit, tree = git(project, "rev-parse", "HEAD"), git(project, "rev-parse", "HEAD^{tree}")
    (project / "note.txt").write_text("staged\n", encoding="utf-8", newline="\n")
    git(project, "add", "note.txt")
    staged = git(project, "write-tree")  # no commit holds it

    def read(ref, action="file"):
        return registry.execute_result("vcs_read", {"action": action, "path": "note.txt", "ref": ref})

    assert len({read(ref).text for ref in (commit, "v1", tree)}) == 1
    assert read(tree).status == "ok" and read(tree).text.startswith("first\n")
    assert read(staged).status == "ok" and read(staged).text.startswith("staged\n")
    for refused in (read(git(project, "rev-parse", "HEAD:note.txt")), read(tree, "blame"), read(tree, "log")):
        assert refused.code == "GIT_ERROR" and "did not resolve to a " in refused.text, refused.text
    ctx.task_metadata = {"task_contract": {"resource_policy": {"protected_artifacts": [
        {"id": "note", "role": "black_box_reference", "paths": ["./note.txt"], "allow": ["execute"]}]}}}
    for ref in (commit, tree):
        blocked = read(ref)
        assert blocked.code == "RESOURCE_POLICY_BLOCKED" and "first" not in blocked.text, blocked.text


def test_a_protected_folder_is_not_read_through_its_own_tree(world, monkeypatch):
    """Under the folder's own tree ``legacy.txt`` names no protected path. So a task that protects paths reads a file at a
    commit only, and any other revision is refused before a byte is read; where none are protected any tree id reads."""
    from ouroboros.tools import vcs_read

    registry, ctx, _, project = world
    (project / "private").mkdir()
    (project / "private" / "legacy.txt").write_text("PROTECTED HISTORY\n", encoding="utf-8", newline="\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "history")
    git(project, "tag", "-a", "v1", "-m", "release")
    folder, root = git(project, "rev-parse", "HEAD:private"), git(project, "rev-parse", "HEAD^{tree}")
    opened, run = [], vcs_read._run_read_git
    monkeypatch.setattr(vcs_read, "_run_read_git", lambda repo, args, **kw: opened.append(args[0]) or run(repo, args, **kw))

    def read(ref, path):
        return registry.execute_result("vcs_read", {"action": "file", "path": path, "ref": ref})

    assert read(folder, "legacy.txt").text.startswith("PROTECTED HISTORY\n") and read(root, "note.txt").status == "ok"
    ctx.task_metadata = {"task_contract": {"resource_policy": {"protected_artifacts": [
        {"id": "private", "role": "black_box_reference", "paths": ["./private"], "allow": ["execute"]}]}}}
    opened.clear()
    assert read("HEAD", "private/legacy.txt").code == "RESOURCE_POLICY_BLOCKED"
    for ref, path in ((folder, "legacy.txt"), ("HEAD:private", "legacy.txt"), (root, "note.txt")):
        refused = read(ref, path)
        assert refused.code == "GIT_ERROR" and "did not resolve to a commit" in refused.text, (ref, refused.text)
    assert "cat-file" not in opened
    for ref in ("HEAD", "v1", git(project, "rev-parse", "HEAD")):
        assert read(ref, "note.txt").text.startswith("first\n")


def test_a_protected_folder_is_not_diffed_through_its_own_tree(world):
    """Under the folder's own tree ``legacy.txt`` names no protected path, so ``base=<empty tree>`` /
    ``head=<private tree>`` passed the literal ``path`` check and showed the protected file. As with
    ``action=file``, a task that protects a path diffs commits only; unprotected tasks still diff trees."""
    registry, ctx, _, project = world
    first = git(project, "rev-parse", "HEAD")
    (project / "private").mkdir()
    (project / "private" / "legacy.txt").write_text("PROTECTED HISTORY\n", encoding="utf-8", newline="\n")
    (project / "note.txt").write_text("second\n", encoding="utf-8", newline="\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "history")
    git(project, "tag", "-a", "v1", "-m", "release")
    head = git(project, "rev-parse", "HEAD")
    folder, root = git(project, "rev-parse", "HEAD:private"), git(project, "rev-parse", "HEAD^{tree}")
    empty = subprocess.check_output(["git", "mktree"], cwd=project, input=b"", text=True).strip()

    def diff(base, head, path="legacy.txt"):
        return registry.execute_result("vcs_read", {"action": "diff", "base": base, "head": head, "path": path})

    # Unprotected: any tree id diffs, including a folder's own tree under another path.
    assert diff(empty, folder).status == "ok" and "PROTECTED HISTORY" in diff(empty, folder).text
    assert diff(empty, root, "note.txt").status == "ok" and "+second" in diff(empty, root, "note.txt").text
    ctx.task_metadata = {"task_contract": {"resource_policy": {"protected_artifacts": [
        {"id": "private", "role": "black_box_reference", "paths": ["./private"], "allow": ["execute"]}]}}}
    for base, head_ref, path in ((empty, folder, "legacy.txt"), (empty, "HEAD:private", "legacy.txt"),
                                 (root, folder, "legacy.txt"), (first, folder, "legacy.txt"),
                                 (folder, head, "legacy.txt"), (empty, root, "note.txt")):
        refused = diff(base, head_ref, path)
        assert refused.code == "GIT_ERROR" and "did not resolve to a commit" in refused.text, (base, head_ref, refused.text)
        assert "PROTECTED HISTORY" not in refused.text
    # A bare tree as the lone base is refused the same way; a commit base is not.
    lone = registry.execute_result("vcs_read", {"action": "diff", "base": folder, "path": "legacy.txt"})
    assert lone.code == "GIT_ERROR" and "did not resolve to a commit" in lone.text, lone.text
    # Commit revisions still diff: a plain commit, an annotated tag peeling to one, and the
    # comparison metadata still names their trees.
    for head_ref in (head, "v1", "HEAD"):
        shown = diff(first, head_ref, "note.txt")
        assert shown.status == "ok" and "+second" in shown.text and "PROTECTED HISTORY" not in shown.text, shown.text
        assert shown.meta["comparison"]["base_tree"] == git(project, "rev-parse", f"{first}^{{tree}}")
        assert shown.meta["comparison"]["head_tree"] == git(project, "rev-parse", f"{head}^{{tree}}")
    # The literal protected path stays blocked at a commit, as before.
    blocked = diff(first, head, "private/legacy.txt")
    assert blocked.code == "RESOURCE_POLICY_BLOCKED" and "PROTECTED HISTORY" not in blocked.text, blocked.text


def test_docker_backend_paths_map_to_the_workspace_for_every_action(world):
    registry, ctx, _, project = world
    (project / "note.txt").write_text("changed\n")
    assert registry.execute_result("vcs_read", {"action": "status", "path": "/app/note.txt"}).code == "TOOL_ARG_ERROR"
    ctx.task_metadata = {"executor_ref": {"type": "docker_exec", "container_name": "probe",
                                          "workspace_host_path": str(project), "workspace_backend_path": "/app"}}
    registry.set_context(ctx)
    for action in ("status", "diff"):
        result = registry.execute_result("vcs_read", {"action": action, "path": "/app/note.txt"})
        assert "note.txt" in result.text.split("VCS target:")[0], (action, result.text)
    assert registry.execute_result("vcs_read", {"action": "file", "path": "/app/note.txt"}).text.startswith("first")


def test_a_root_refusal_names_vcs_reads_own_roots_and_the_readers_of_a_delegated_copy(world):
    """A refusal listed the profile's vcs roots, which vcs_read never takes, and nothing that reads a
    delegated run's private copy; the readers now ride the refusal, never a working read."""
    registry, _ctx, _, project = world
    refused = registry.execute_result("vcs_read", {"action": "status", "repository": str(project.parent / "dlg_copy")})
    assert (refused.status, refused.code) == ("error", "TOOL_ARG_ERROR") and "outside selected root" in refused.text, refused.text
    assert "root='active_workspace' or 'system_repo' only" in refused.text and "patch_read/manifest_read" in refused.text
    (project / "note.txt").write_text("changed\n")
    working = registry.execute_result("vcs_read", {"action": "status"})
    assert working.status == "ok" and "note.txt" in working.text and "patch_read" not in working.text


def test_a_wrong_repository_or_path_says_where_it_was_looked_for_and_what_it_lacks(world):
    """Two run-together sentences named neither the folder that was asked, nor where it was looked for, nor its lack."""
    registry, _ctx, _, project = world
    root = project.resolve()
    (project / "plain").mkdir()
    (project / "plain" / "new.txt").write_text("new\n", encoding="utf-8")
    for name, seen in (("product", "there is no such folder"), ("note.txt", "that is not a folder"),
                       ("plain", "that folder holds no .git of its own; status, diff, log and show take such a folder as path")):
        refused = registry.execute_result("vcs_read", {"action": "identity", "repository": name})
        assert (refused.status, refused.code) == ("error", "TOOL_ARG_ERROR")
        assert f"a repository was looked for at {root / name}, and {seen}. repository names a Git worktree root" in refused.text
        assert "Nothing was read. vcs_read itself takes root='active_workspace' or 'system_repo' only." in refused.text
    # what the refusal names is served: the root itself without repository, and the plain folder as path
    assert registry.execute_result("vcs_read", {"action": "identity"}).status == "ok"
    assert "plain/" in registry.execute_result("vcs_read", {"action": "status", "path": "plain"}).text
    literal, beyond = f"is not a literal path inside {root}: ", f"resolves outside {root}. Nothing was read."
    elsewhere = str(root.parent / "elsewhere.txt")  # on Windows it starts with a drive letter, not "/": the last check refuses it
    for path, said in (("../note.txt", literal), (elsewhere, literal if elsewhere.startswith("/") else beyond),
                       (":(glob)*", literal), (" ", literal)):
        refused = registry.execute_result("vcs_read", {"action": "log", "path": path})
        assert refused.code == "TOOL_ARG_ERROR" and f"path={path!r} {said}" in refused.text, refused.text
    try:
        (project / "out").symlink_to(root.parent)
    except OSError:
        return  # this host cannot create symlinks
    refused = registry.execute_result("vcs_read", {"action": "log", "path": "out"})
    assert f"path='out' {beyond}" in refused.text, refused.text


def test_protected_history_is_judged_on_the_entry_git_reads_not_a_symlinks_target(world):
    registry, ctx, _, project = world
    (project / "private").mkdir()
    (project / "src").mkdir()
    (project / "src" / "current.txt").write_text("PUBLIC BODY\n")
    (project / "private" / "legacy.txt").write_text("PROTECTED HISTORY\n")
    git(project, "add", ".")
    git(project, "commit", "-qm", "history")
    old = git(project, "rev-parse", "HEAD")
    (project / "private" / "legacy.txt").unlink()
    try:
        (project / "private" / "legacy.txt").symlink_to("../src/current.txt")
    except OSError:
        pytest.skip("host cannot create symlinks")
    git(project, "add", "-A")
    git(project, "commit", "-qm", "compatibility link")
    ctx.task_metadata = {"task_contract": {"resource_policy": {"protected_artifacts": [
        {"id": "private", "role": "black_box_reference", "paths": ["./private"], "allow": ["execute"]}]}}}
    for spelling in ("private/legacy.txt", str(project / "private" / "legacy.txt")):
        blocked = registry.execute_result("vcs_read", {"action": "file", "path": spelling, "ref": old})
        assert blocked.code == "RESOURCE_POLICY_BLOCKED" and "PROTECTED HISTORY" not in blocked.text, (spelling, blocked.text)
    allowed = registry.execute_result("vcs_read", {"action": "file", "path": "src/current.txt", "ref": old})
    assert allowed.status == "ok" and allowed.text.startswith("PUBLIC BODY")


def test_diff_pattern_that_can_reach_a_protected_file_is_blocked_like_a_bare_diff(world):
    registry, ctx, _, project = world
    (project / "secret.txt").write_text("PROTECTED-BYTES\n")
    git(project, "add", "secret.txt")
    git(project, "commit", "-qm", "secret")
    (project / "secret.txt").write_text("PROTECTED-BYTES-CHANGED\n")
    (project / "note.txt").write_text("note changed\n")
    ctx.task_metadata = {"task_contract": {"resource_policy": {"protected_artifacts": [
        {"id": "ref", "role": "black_box_reference", "paths": ["./secret.txt"], "allow": ["execute"]}]}}}
    for path in ("*.txt", "*", "secre?.txt"):
        result = registry.execute_result("vcs_read", {"action": "diff", "path": path})
        assert result.code == "RESOURCE_POLICY_BLOCKED" and "PROTECTED-BYTES" not in result.text, (path, result.text)
    named = registry.execute_result("vcs_read", {"action": "diff", "path": "note.txt"})
    assert named.status == "ok" and "+note changed" in named.text and "PROTECTED-BYTES" not in named.text


def test_history_capture_is_physically_bounded_and_discloses_narrowing(world, monkeypatch):
    from ouroboros.tools import vcs_read
    registry, _, _, project = world
    (project / "large.txt").write_text("x" * 4096)
    git(project, "add", "large.txt")
    git(project, "commit", "-qm", "large")
    monkeypatch.setattr(vcs_read, "_CAPTURE_BYTES", 256)
    captured = vcs_read._capture_read_git(project, ["show", "HEAD:large.txt"])
    assert len(captured.stdout) == 256 and captured.stdout_omitted == 3840
    result = registry.execute_result("vcs_read", {"action": "file", "path": "large.txt"})
    assert result.status == "ok" and "3840 bytes omitted" in result.text
    assert "max_count (log), ref, or path" in result.text


@pytest.mark.parametrize("size,eol", [(40, b"\n"), (64, b"\r\n")], ids=["lf", "crlf"])
def test_exact_object_capture_accepts_one_git_record(tmp_path, monkeypatch, size, eol):
    from ouroboros.tools import vcs_read

    oid = b"a" * size
    name, seen = oid.decode(), []
    done = subprocess.CompletedProcess([], 0, oid + eol, "warning: legacy option — use the new one".encode() + eol)
    typed = subprocess.CompletedProcess([], 0, oid + eol, b"")  # the lookup that names only the full id
    monkeypatch.setattr(vcs_read, "_capture_read_git",
                        lambda _repo, args: seen.append(args) or (typed if args[-1].startswith(name) else done))
    assert vcs_read._object(tmp_path, "HEAD~1", "commit", reject_warnings=True) == name
    # The revision is observed once as written, with Git's ambiguity warning on; only its full id is typed.
    assert [args[-1] for args in seen] == ["HEAD~1", f"{name}^{{commit}}"] and "core.warnAmbiguousRefs=true" in seen[0]
    done.stderr = b"warning: refname 'sample' is ambiguous." + eol
    with pytest.raises(RuntimeError, match="refname 'sample' is ambiguous"):
        vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True)
    assert vcs_read._object(tmp_path, "sample", "commit") == name

    # A Unicode line separator is text inside one Git record, never the end of it: a name that holds one
    # is still the ambiguous refname, and a notice that merely continues past one is not a warning record.
    for separator in ("\N{LINE SEPARATOR}", "\N{PARAGRAPH SEPARATOR}", "\x85"):
        mark = separator.encode()
        done.stderr = b"warning: refname 'sa" + mark + b"mple' is ambiguous." + eol
        with pytest.raises(RuntimeError, match="is ambiguous"):
            vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True)
        done.stderr = b"note: unrelated" + mark + b"warning: refname 'sample' is ambiguous." + eol
        assert vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True) == name

    done.stderr = b""
    for malformed in (oid, oid + eol + oid + eol, oid + b" " + eol, oid + "\N{LINE SEPARATOR}".encode() + eol):
        for record in (done, typed):  # the typing of the id reads the same exact bytes as the lookup
            record.stdout = malformed
            with pytest.raises(ValueError, match="one exact object"):
                vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True)
            record.stdout = oid + eol


@pytest.mark.parametrize("work", [False, True], ids=["local-pipes", "work-domain-spool"])
def test_exact_object_capture_refuses_truncated_diagnostics(tmp_path, monkeypatch, work):
    from io import BytesIO
    from unittest.mock import MagicMock
    from ouroboros import work_domain
    from ouroboros.tools import vcs_read

    oid, notes = b"a" * 40 + b"\n", b"note: ordinary diagnostic\n"
    monkeypatch.setattr(work_domain, "is_work", lambda _: work)
    if work:
        def run(cmd, *, stdout, stderr, **_):
            stdout.write(oid)
            stderr.write(notes)
            return subprocess.CompletedProcess(cmd, 0)
        monkeypatch.setattr(work_domain, "run", run)
    else:
        def popen(*_, **_kw):
            process = MagicMock(returncode=0, stdout=BytesIO(oid), stderr=BytesIO(notes))
            process.__enter__.return_value = process
            return process
        monkeypatch.setattr(vcs_read.subprocess, "Popen", popen)

    monkeypatch.setattr(vcs_read, "_CAPTURE_STDERR_BYTES", len(notes))
    assert vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True) == oid.strip().decode()
    monkeypatch.setattr(vcs_read, "_CAPTURE_STDERR_BYTES", len(notes) - 1)
    with pytest.raises(RuntimeError, match="diagnostics were truncated"):
        vcs_read._object(tmp_path, "sample", "commit", reject_warnings=True)


def test_history_timeout_reaps_child_and_closes_pipe_readers(tmp_path, monkeypatch):
    import subprocess
    import sys
    from ouroboros.tools import vcs_read

    popen = subprocess.Popen
    children = []
    def spawn(_argv, **kwargs):
        process = popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
        children.append(process)
        wait = process.wait
        def expire(timeout=None):
            if timeout == vcs_read.GIT_READ_CAPTURE_TIMEOUT_SEC:
                raise subprocess.TimeoutExpired("git", timeout)
            return wait(timeout=timeout)
        process.wait = expire
        return process
    monkeypatch.setattr(vcs_read.subprocess, "Popen", spawn)
    try:
        with pytest.raises(subprocess.TimeoutExpired):
            vcs_read._capture_read_git(tmp_path, ["log"])
        assert len(children) == 1 and children[0].poll() is not None
        assert children[0].stdout.closed and children[0].stderr.closed
    finally:
        for process in children:
            if process.poll() is None:
                process.kill()
                process.wait()


def test_a_binding_argument_fault_is_typed_as_one_while_a_binding_failure_stays_a_git_terminal():
    """11 root/path refusals of 05–08.11 were recorded as successful calls: the call's own argument fault
    (a ValueError of the binding) is an argument error with the roots hint; the machinery's own failure
    keeps the Git terminal, so the pinned RuntimeError rows of test_registry_core stay as they are."""
    from ouroboros.tools import tool_resolution

    fault = tool_resolution._binding_error_text(
        "vcs_read", "system_repo", ValueError("absolute path '/x' is outside selected root=system_repo"))
    assert (fault.status, fault.code) == ("error", "TOOL_ARG_ERROR")
    assert fault.text.startswith("⚠️ TOOL_ARG_ERROR (vcs_read): absolute path '/x' is outside selected root=system_repo")
    assert "root='active_workspace' or 'system_repo' only" in fault.text
    failure = tool_resolution._binding_error_text("vcs_read", "system_repo", RuntimeError("binding failed"))
    assert (failure.status, failure.code) == ("ok", "GIT_ERROR")
    assert failure.text.startswith("⚠️ GIT_ERROR: RuntimeError: binding failed")

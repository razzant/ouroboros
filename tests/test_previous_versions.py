"""What a person's file held before a file tool changed it stays readable (``ouroboros/previous_versions.py``)."""
from __future__ import annotations

import os
import pathlib
import re
import sys

import pytest

from ouroboros import artifacts
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.desktop_files import open_copy
from ouroboros.tools import shell_outputs
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._workspace_git import git_repository, world_git

WRITERS = ("write_file", "edit_text", "edit_batch", "apply_patch")
KEPT = re.compile(r"^Previous version of (.+) kept at (.+) \((\d+) bytes\); copying it over the file puts it back$", re.M)


@pytest.fixture
def place(tmp_path, monkeypatch):
    """``registry(task, workspace=None)`` over one installation with a person's home beside it."""
    tmp_path = tmp_path.resolve()
    (tmp_path / "data").mkdir()
    (tmp_path / "home").mkdir()
    repo = git_repository(tmp_path / "repo")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path / "home"))
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path / "data")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *args, **kwargs: (True, ""))

    def registry(task, workspace=None, **extra):
        made = ToolRegistry(repo_dir=repo, drive_root=tmp_path / "data")
        made.set_context(ToolContext(
            repo_dir=repo, system_repo_dir=repo, drive_root=tmp_path / "data", task_id=task,
            **({"workspace_root": workspace, "workspace_mode": "external"} if workspace else {}), **extra))
        return made

    return tmp_path, registry


def _change(tool, path, old, new, root):
    """One call that turns the line ``old`` of ``path`` into ``new`` and leaves the file longer, never cut."""
    return {"write_file": {"root": root, "path": path, "content": f"first\n{new}\n"},
            "edit_text": {"root": root, "path": path, "old_str": old, "new_str": new},
            "edit_batch": {"root": root, "edits": [{"path": path, "old_str": old, "new_str": new}]},
            "apply_patch": {"root": root, "patch": f"*** Update File: {path}\n-{old}\n+{new}\n"}}[tool]


@pytest.mark.parametrize("tool", WRITERS)
def test_a_persons_document_survives_the_first_change_of_a_work(place, monkeypatch, tool):
    """The task kept only the new version of a document outside Git; what the person had was nowhere."""
    base, registry = place
    document = base / "home" / "Letters" / "договор.txt"
    document.parent.mkdir()
    original = b"\xef\xbb\xbffirst\r\nsecond\r\n"  # a mark and line ends no text tool gives back
    document.write_bytes(original)
    if os.name != "nt":
        document.chmod(0o600)
    work = registry("monday")

    def change(old, new):
        result = work.execute_result(tool, _change(tool, "Letters/договор.txt", old, new, "user_files"))
        assert result.status == "ok" and result.meta["artifact_registered"] is True, result.text
        return [(pathlib.Path(kept), int(size)) for _path, kept, size in KEPT.findall(result.text)]

    [(kept, size)] = change("second", "second changed")
    assert kept.read_bytes() == original and size == len(original)
    assert kept.is_relative_to(base / "data" / "task_results" / "artifacts" / "monday" / "source_handles" / "previous_versions")
    if os.name != "nt":
        assert kept.stat().st_mode & 0o777 == 0o600  # a private letter stays private
    assert change("second changed", "second changed again") == []  # its own version, already the work's result
    document.write_text("first\nthe person wrote here\n", encoding="utf-8")
    [(between, _size)] = change("the person wrote here", "the person wrote here, and we added")
    assert between.read_text(encoding="utf-8") == "first\nthe person wrote here\n"
    shown = artifacts.collect_task_artifact_records(base / "data", "monday")
    assert [row["name"] for row in shown] == ["договор.txt"], "a kept version is no result of the task"

    # The next message of a chat is another task: the address still opens, and in Light too a command puts the document
    # back to the byte.
    assert "the person wrote here" in registry("tuesday").execute("read_file", {"path": str(between)})
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "light")
    back = registry("tuesday").execute_result("run_command", {"cwd": str(base / "home"), "cmd": [
        sys.executable, "-c", f"import shutil; shutil.copyfile({str(kept)!r}, {str(document)!r})"]})
    assert back.status == "ok" and document.read_bytes() == original, back.text


def test_the_same_text_written_once_more_leaves_the_file_the_persons(place):
    """A work that first wrote the very text the file held took it for its own, and its first real change kept nothing."""
    base, registry = place
    note = base / "home" / "note.txt"
    note.write_bytes(b"first\nsecond\n")  # ``write_text`` gives Windows its own line ends, and that is another file
    work = registry("again")

    def write(text):
        result = work.execute_result("write_file", {"root": "user_files", "path": "note.txt", "content": text})
        assert result.status == "ok" and result.meta["artifact_registered"] is True, result.text
        return [pathlib.Path(kept).read_text(encoding="utf-8") for _path, kept, _size in KEPT.findall(result.text)]

    assert write("first\nsecond\n") == write("first\nsecond\n") == []
    assert write("first\nsecond changed\n") == ["first\nsecond\n"]
    assert write("first\nsecond changed\n") == write("first\nsecond changed twice\n") == []  # its own by now


def test_only_what_git_has_committed_needs_no_copy(place):
    """Asked by content: an empty ``git status`` is no proof when untracked files are hidden by a setting or an edit
    by ``skip-worktree``, and an outer repository says nothing of an inner one."""
    base, registry = place
    project = git_repository(base / "project")
    for name in ("committed.txt", "changed.txt", "hidden.txt"):
        (project / name).write_text("first\nsecond\n", encoding="utf-8")
    (project / ".gitignore").write_text("ignored.txt\n", encoding="utf-8")
    world_git(project, "add", "-A")
    world_git(project, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "-m", "seed")
    world_git(project, "config", "status.showUntrackedFiles", "no")
    world_git(project, "update-index", "--skip-worktree", "hidden.txt")
    git_repository(project / "inner")
    for name in ("changed.txt", "hidden.txt"):
        (project / name).write_text("first\nsecond\nnot committed\n", encoding="utf-8")
    for name in ("ignored.txt", "untracked.txt", "inner/mine.txt"):
        (project / name).write_text("first\nsecond\n", encoding="utf-8")
    plain = base / "plain"
    plain.mkdir()
    (plain / "note.txt").write_text("first\nsecond\n", encoding="utf-8")

    kept = {}
    for folder, names in ((project, ("committed.txt", "changed.txt", "hidden.txt", "ignored.txt", "untracked.txt",
                                     "inner/mine.txt")), (plain, ("note.txt",))):
        result = registry("work-" + folder.name, folder).execute("edit_batch", {"edits": [
            {"path": name, "old_str": "second", "new_str": "second changed"} for name in names]})
        assert result.startswith("✅"), result
        kept.update({pathlib.Path(path).name: pathlib.Path(copy).read_text(encoding="utf-8")
                     for path, copy, _size in KEPT.findall(result)})
    assert kept == {"changed.txt": "first\nsecond\nnot committed\n", "hidden.txt": "first\nsecond\nnot committed\n",
                    "ignored.txt": "first\nsecond\n", "untracked.txt": "first\nsecond\n",
                    "mine.txt": "first\nsecond\n", "note.txt": "first\nsecond\n"}


def test_nothing_is_kept_where_nothing_of_a_persons_is_lost(place, monkeypatch):
    base, registry = place
    project = base / "plain"
    project.mkdir()
    (project / "log.txt").write_text("first\n", encoding="utf-8")
    work = registry("quiet", project)
    results = [work.execute("write_file", {"path": "log.txt", "content": "second\n", "mode": "append"}),
               work.execute("write_file", {"path": "new.txt", "content": "first\n"}),
               # Its own file, made chunk by chunk, stays its own; the person's words in it would not.
               work.execute("write_file", {"path": "new.txt", "content": "second\n", "mode": "append"}),
               work.execute("edit_text", {"path": "new.txt", "old_str": "second", "new_str": "second changed"}),
               work.execute("write_file", {"path": "chunks.txt", "content": "first\n", "mode": "append"}),
               work.execute("edit_text", {"path": "chunks.txt", "old_str": "first", "new_str": "first changed"}),
               work.execute("write_file", {"root": "task_drive", "path": "draft.txt", "content": "first\n"}),
               work.execute("edit_text", {"root": "task_drive", "path": "draft.txt", "old_str": "first", "new_str": "last"})]
    # An isolated copy: the original stands untouched in the project's own folder.
    helper = registry("helper", project, task_constraint=TaskConstraint(
        mode="acting", surface="self_worktree", write_root=str(project)))
    (project / "log.txt").write_text("first\nsecond\n", encoding="utf-8")
    results.append(helper.execute("edit_text", {"path": "log.txt", "old_str": "second", "new_str": "second changed"}))
    # Ouroboros's own record, reached on Cyber Pro as a user file.
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    (base / "data" / "memory").mkdir()
    (base / "data" / "memory" / "WORLD.md").write_text("first\nsecond\n", encoding="utf-8")
    results.append(registry("own").execute("edit_text", {
        "root": "user_files", "path": str(base / "data" / "memory" / "WORLD.md"), "old_str": "second", "new_str": "third one"}))
    # A settings file kept outside the data folder: its keys are copied nowhere.
    elsewhere = base / "home" / "settings.json"
    elsewhere.write_text("first\nsecond\n", encoding="utf-8")
    monkeypatch.setattr("ouroboros.config.SETTINGS_PATH", elsewhere)
    results.append(registry("keys").execute("edit_text", {
        "root": "user_files", "path": str(elsewhere), "old_str": "second", "new_str": "second changed"}))
    for result in results:
        assert result.startswith(("✅", "OK")) and "revious version" not in result, result
    assert not list((base / "data").glob("task_results/artifacts/*/source_handles/previous_versions"))


@pytest.mark.parametrize("mode, cap", [("light", ""), ("advanced", ""), ("cyber_pro", ""), ("cyber_pro", "light")])
def test_a_document_opened_from_chat_is_the_persons_and_the_data_beside_it_is_not(place, monkeypatch, mode, cap):
    """Open hands another program a copy that stands in the data folder, where a person corrects it. "I corrected the
    report, finish it there" then changed it without keeping or saying anything, for all of that folder counted as
    Ouroboros's own; a command that declared it was refused, and Light refused every change of it."""
    base, registry = place
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(base))  # an installation lies in its owner's home folder
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    data, capped = base / "data", {"task_metadata": {"runtime_mode_cap": cap}} if cap else {}
    report = pathlib.Path(open_copy(data, "report.md", lambda handle: handle.write(b"as delivered\n"))["path"])

    def corrected(name, tool, call, target=report):
        """The answer of a call on a file that holds the person's words, and what it says it kept of them."""
        target.write_bytes(b"first\nsecond\n")
        result = registry(name, **capped).execute_result(tool, call)
        return result, [pathlib.Path(copy).read_bytes() for _path, copy, _size in KEPT.findall(result.text)]

    def copied_over(target, **extra):
        code = f"import shutil; shutil.copyfile({str(base / 'home' / 'new.md')!r}, {str(target)!r})"
        return {"cmd": [sys.executable, "-c", code], "cwd": "task_drive", "outputs": [str(target)], **extra}

    (base / "home" / "new.md").write_bytes(b"finished\n")
    for tool in WRITERS:
        result, kept = corrected(tool, tool, {key: value for key, value in _change(
            tool, str(report), "second", "second changed", "").items() if key != "root"})
        assert (result.status, kept, result.meta.get("artifact_registered")) == ("ok", [b"first\nsecond\n"], True), result.text
        assert b"second changed" in report.read_bytes()
    if mode == "advanced":  # named as a place of the data folder, as a listing of it spells the address
        result, kept = corrected("spelled", "edit_text", _change(
            "edit_text", report.relative_to(data).as_posix(), "second", "second changed", "runtime_data"))
        assert (result.status, kept) == ("ok", [b"first\nsecond\n"]), result.text
    for name, extra in (("beside", {}), ("inside", {"cwd": str(report.parent), "outputs": [report.name]})):
        result, kept = corrected(name, "run_command", copied_over(report, **extra))
        assert (result.status, kept, report.read_bytes()) == ("ok", [b"first\nsecond\n"], b"finished\n"), result.text
    result, kept = corrected("undeclared", "run_command", {**copied_over(report), "outputs": [], "cmd": [
        sys.executable, "-c", f"open({str(report)!r}, 'w').write('finished')"]})
    assert "ARTIFACT_OUTPUT_UNDECLARED" in result.text and report.name in result.text, result.text

    # Its memory and state stay its own: beside that folder, under a like name, and behind a link that leads out of it.
    (data / "memory").mkdir()
    way_out = report.parent / "way out.md"
    (data / "memory" / "WORLD.md").write_bytes(b"")
    try:
        way_out.symlink_to(data / "memory" / "WORLD.md")
    except OSError:  # Windows without the right to make links
        way_out = data / "memory" / "WORLD.md"
    for number, own in enumerate((data / "memory" / "WORLD.md", data / "opened_files.md", way_out)):
        edit = _change("edit_text", str(own), "second", "third one", "user_files")
        result, kept = corrected(f"own{number}", "edit_text", edit, own)
        assert (result.status == "ok") == (mode == "cyber_pro" and not cap) and not kept, result.text
        result, kept = corrected(f"told{number}", "run_command", copied_over(own), own)
        assert (result.status == "ok") == (mode == "cyber_pro") and not kept, result.text
        result, kept = corrected(f"bare{number}", "edit_text", {key: edit[key] for key in edit if key != "root"}, own)
        assert (result.status == "ok") == (mode != "light" and not cap) and not kept, result.text
    if way_out.is_symlink():  # nor does a link put in that folder's stead make theirs what it leads to
        (data / "opened_files").rename(base / "moved")
        (data / "opened_files").symlink_to(data, target_is_directory=True)
        own = data / "memory" / "WORLD.md"
        result, kept = corrected("stead", "edit_text", _change("edit_text", str(own), "second", "third one", "user_files"), own)
        assert (result.status == "ok") == (mode == "cyber_pro" and not cap) and not kept, result.text


@pytest.mark.parametrize("mode, cap", [("advanced", ""), ("cyber_pro", ""), ("cyber_pro", "light")])
@pytest.mark.parametrize("tool", WRITERS)
def test_a_version_that_cannot_be_kept_stops_the_change_or_is_said(place, monkeypatch, tool, mode, cap):
    """``cap`` is the mode a work acts under when the consciousness may not change Ouroboros: it decides, not the install's."""
    base, registry = place
    (base / "home" / "note.txt").write_text("first\nsecond\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", mode)
    real = artifacts.copy_artifact_file

    def full(source, destination, **kwargs):
        if "previous_versions" in str(destination):
            raise OSError(28, "No space left on device")
        return real(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", full)
    work = registry("full", **({"task_metadata": {"runtime_mode_cap": cap}} if cap else {}))
    call = _change(tool, "note.txt", "second", "second changed", "user_files")
    result = work.execute(tool, call)
    present = (base / "home" / "note.txt").read_text(encoding="utf-8")
    assert "could not be kept (OSError: [Errno 28] No space left on device)" in result, result
    if mode == "advanced" or cap:  # as a deletion that cannot keep the file: nothing is lost
        assert present == "first\nsecond\n" and result.startswith("⚠️ PREVIOUS_VERSION_ERROR: "), result
        assert work.execute_result(tool, call).status == "error", "a fault, no refusal of the call"
        assert result.lower().count("nothing was written") == 1, result
        assert f"Free space on the disk of {base / 'data'} (Dashboard → Storage → Free shows what can go)" in result, "what to free, and where"
        if tool == "write_file":  # the whole call stops, before its first file
            both = work.execute(tool, {"root": "user_files", "files": [
                {"path": "fresh.txt", "content": "new\n"}, {"path": "note.txt", "content": call["content"]}]})
            assert both.startswith("⚠️ PREVIOUS_VERSION_ERROR: ") and not (base / "home" / "fresh.txt").exists(), both
            (base / "home" / "first.txt").write_text("first\nsecond\n", encoding="utf-8")
            monkeypatch.setattr(artifacts, "copy_artifact_file", lambda source, destination, **kwargs: (
                full if "note-" in str(destination) else real)(source, destination, **kwargs))
            both = work.execute(tool, {"root": "user_files", "files": [
                {"path": name, "content": call["content"]} for name in ("first.txt", "note.txt")]})
            store = base / "data" / "task_results" / "artifacts" / "full" / "source_handles" / "previous_versions"
            assert both.startswith("⚠️ PREVIOUS_VERSION_ERROR: ") and not list(store.iterdir()), "a copy no answer names stayed"

            def no_place(source, destination, **kwargs):
                raise PermissionError(13, "Permission denied", str(destination))

            monkeypatch.setattr(artifacts, "copy_artifact_file", no_place)
            closed = work.execute(tool, call)  # nothing is wrong with the person's file
            assert f"written under {base / 'data' / 'task_results' / 'artifacts'}" in closed and "aside" not in closed, closed
    else:  # there the work decides for itself, and reads what it did not keep
        assert present == "first\nsecond changed\n" and "PREVIOUS_VERSION_NOT_KEPT" in result, result


@pytest.mark.parametrize("tool", WRITERS)
def test_a_change_whose_registration_failed_still_names_the_kept_version(place, monkeypatch, tool):
    base, registry = place
    (base / "home" / "note.txt").write_text("first\nsecond\n", encoding="utf-8")

    def refuses(*args, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(artifacts, "copy_file_to_task_artifacts", refuses)
    result = registry("full").execute(tool, _change(tool, "note.txt", "second", "second changed", "user_files"))
    assert "WAS written but its user artifact registration failed" in result, result
    [(_path, kept, _size)] = KEPT.findall(result)
    assert pathlib.Path(kept).read_text(encoding="utf-8") == "first\nsecond\n"


@pytest.mark.skipif(sys.platform != "darwin", reason="the lock is a file flag of macOS")
def test_a_document_locked_in_finder_hands_no_lock_to_its_copy(place):
    base, registry = place
    note = base / "home" / "note.txt"
    note.write_text("first\nsecond\n", encoding="utf-8")
    os.chflags(note, 0x2)  # UF_IMMUTABLE, "Locked"
    try:
        result = registry("locked").execute("edit_text", _change("edit_text", "note.txt", "second", "second changed", "user_files"))
        store = base / "data" / "task_results" / "artifacts" / "locked" / "source_handles" / "previous_versions"
        [copy] = store.iterdir()  # no temporary that nothing can remove
        assert "Operation not permitted" in result and "previous_versions" not in result.splitlines()[0], result
        assert note.read_text(encoding="utf-8") == copy.read_text(encoding="utf-8") == "first\nsecond\n"
        copy.unlink()
    finally:
        os.chflags(note, 0)


@pytest.mark.parametrize("root", ["user_files", "active_workspace"])
@pytest.mark.parametrize("tool", WRITERS)
def test_a_write_that_failed_halfway_still_names_the_kept_version(place, monkeypatch, tool, root):
    base, registry = place
    folder = base / ("home" if root == "user_files" else "plain")
    folder.mkdir(exist_ok=True)
    (folder / "note.txt").write_text("first\nsecond\n", encoding="utf-8")

    def breaks(path, content, *args, **kwargs):
        pathlib.Path(path).write_text(content[:7], encoding="utf-8")
        raise OSError(5, "Input/output error")

    monkeypatch.setattr("ouroboros.tools.git_repo_edit.write_text_atomic", breaks)
    work = registry("half", None if root == "user_files" else folder)
    result = work.execute_result(tool, _change(tool, "note.txt", "second", "second changed", root))
    assert result.status == "error" and "Input/output error" in result.text, result.text
    [(_path, kept, _size)] = KEPT.findall(result.text)
    assert pathlib.Path(kept).read_text(encoding="utf-8") == "first\nsecond\n"


def test_a_patch_that_could_not_keep_a_version_leaves_no_result_behind(place, monkeypatch):
    """The copy of a deleted file is a result of the task; it was registered before the patch was refused as a call
    without effect."""
    base, registry = place
    for name in ("old.txt", "note.txt"):
        (base / "home" / name).write_text("first\nsecond\n", encoding="utf-8")
    real = artifacts.copy_artifact_file

    def full(source, destination, **kwargs):
        if "previous_versions" in str(destination):
            raise OSError(28, "No space left on device")
        return real(source, destination, **kwargs)

    monkeypatch.setattr(artifacts, "copy_artifact_file", full)
    result = registry("patch").execute("apply_patch", {"root": "user_files", "force": True, "patch": (
        "*** Delete File: old.txt\n*** Update File: note.txt\n-second\n+second changed\n")})
    assert result.startswith("⚠️ PREVIOUS_VERSION_ERROR: ") and (base / "home" / "old.txt").exists(), result
    assert artifacts.collect_task_artifact_records(base / "data", "patch") == []


def test_a_document_a_command_changes_is_kept_before_it_runs(place, monkeypatch):
    """A spreadsheet or a PDF is changed by a script that declares it as its result; the original was nowhere."""
    base, registry = place
    folder = base / "home" / "Reports"
    folder.mkdir()
    report = folder / "q3.bin"
    report.write_bytes(b"\x00as the person left it")

    def run(work, data, tail="", cwd=folder):
        code = f"open('q3.bin', 'wb').write({data!r}){tail}"
        return work.execute_result("run_command", {"cmd": [sys.executable, "-c", code], "cwd": str(cwd), "outputs": ["q3.bin"]})

    def kept(result):
        return [pathlib.Path(copy).read_bytes() for _path, copy, _size in KEPT.findall(result.text)]

    work = registry("monday")
    changed = run(work, b"\x00first")
    assert changed.status == "ok" and kept(changed) == [b"\x00as the person left it"], changed.text
    assert kept(run(work, b"\x00second")) == []  # its own version by now
    report.write_bytes(b"\x00the person again")
    failed = run(work, b"\x00half", "; raise SystemExit(3)")
    assert failed.code == "SHELL_EXIT_ERROR" and kept(failed) == [b"\x00the person again"], failed.text

    # Put back and left alone by a later command: that command deletes nothing an earlier answer named.
    named = pathlib.Path(KEPT.findall(changed.text)[0][1])
    report.write_bytes(b"\x00as the person left it")
    look = {"cmd": [sys.executable, "-c", "print(1)"], "cwd": str(folder), "outputs": ["q3.bin"]}
    assert kept(work.execute_result("run_command", look)) == [] and named.read_bytes() == b"\x00as the person left it"

    # A command that leaves the document as it was needs no copy of it, and its answer speaks of none.
    report.write_bytes(b"\x00nobody changes this")
    folder_of_kept = base / "data" / "task_results" / "artifacts" / "monday" / "source_handles" / "previous_versions"
    held = sorted(folder_of_kept.iterdir())
    looked = work.execute_result("run_command", look)
    assert looked.status == "ok" and "revious version" not in looked.text and sorted(folder_of_kept.iterdir()) == held, looked.text

    # Equal files of one name share a copy, on a Mac of "Index" and "index" too: it stays while the line of the changed
    # one names it, in either order.
    for number, order in enumerate((("en/index", "ru/index"), ("ru/index", "en/index"), ("en/Index", "ru/index"),
                                    ("ru/index", "en/Index"), ("en/letter", "ru/index"))):
        names, held = [f"{number}{name}.html" for name in order], set(folder_of_kept.iterdir())
        for name in names:
            (folder / name).parent.mkdir()
            (folder / name).write_bytes(b"<p>draft %d</p>" % number)
        changed_one = f"{number}ru/index.html"
        result = work.execute_result("run_command", {
            "cmd": [sys.executable, "-c", f"open({changed_one!r}, 'wb').write(b'<p>final</p>')"], "cwd": str(folder),
            "outputs": names})
        [(path, copy, _size)] = KEPT.findall(result.text)
        assert pathlib.Path(path) == folder / changed_one, result.text
        assert pathlib.Path(copy).read_bytes() == b"<p>draft %d</p>" % number, result.text
        [stayed] = {*folder_of_kept.iterdir()} - held  # no copy of the one it left as it was
        assert stayed.samefile(copy)

    # A copy that cannot be removed again (a read-only file on Windows) costs the finished command nothing of its answer.
    report.write_bytes(b"\x00nobody changes this either")
    remove = pathlib.Path.unlink

    def held_fast(path, *args, **kwargs):
        if "previous_versions" in str(path):
            raise PermissionError(13, "Access is denied", str(path))
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(pathlib.Path, "unlink", held_fast)
        looked = work.execute_result("run_command", {"cmd": [sys.executable, "-c", "print('its own output')"],
                                                     "cwd": str(folder), "outputs": ["q3.bin"]})
    assert looked.status == "ok" and "its own output" in looked.text and "revious version" not in looked.text, looked.text

    # A command is never refused over a copy that could not be made; its result says so.
    measure = shell_outputs._fingerprint_output

    def locked(source, *, strict=False, **kwargs):
        if strict:
            raise PermissionError("locked by another program")
        return measure(source, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(shell_outputs, "_fingerprint_output", locked)
        said = run(work, b"\x00after a locked look")
    assert said.status == "ok" and "PREVIOUS_VERSION_NOT_KEPT" in said.text and "locked by another program" in said.text, said.text

    # One output that another program holds costs the readable ones nothing, whichever is named first.
    (folder / "held.bin").write_bytes(b"\x00open in another program")

    def one_held(source, *, strict=False, **kwargs):
        if strict and source.name == "held.bin":
            raise PermissionError("busy")  # an error that names no file
        return measure(source, strict=strict, **kwargs)

    for number, names in enumerate((["held.bin", "q3.bin"], ["q3.bin", "held.bin"])):
        report.write_bytes(b"\x00the person's %d" % number)
        with monkeypatch.context() as broken:
            broken.setattr(shell_outputs, "_fingerprint_output", one_held)
            said = work.execute_result("run_command", {"cwd": str(folder), "outputs": names, "cmd": [
                sys.executable, "-c", f"open('q3.bin', 'wb').write(b'made {number}')"]})
        assert said.status == "ok" and kept(said) == [b"\x00the person's %d" % number], said.text
        [gap] = [line for line in said.text.splitlines() if "PREVIOUS_VERSION_NOT_KEPT" in line]
        assert "held.bin" in gap and "q3.bin" not in gap, gap
    real = artifacts.copy_artifact_file

    def full(source, destination, **kwargs):
        if "previous_versions" in str(destination):
            raise OSError(28, "No space left on device")
        return real(source, destination, **kwargs)

    with monkeypatch.context() as broken:
        broken.setattr(artifacts, "copy_artifact_file", full)
        said = run(registry("tuesday"), b"\x00third")
    assert said.status == "ok" and "PREVIOUS_VERSION_NOT_KEPT" in said.text and report.read_bytes() == b"\x00third", said.text

    # Inside a project under Git a build makes its products again; a plain folder has nobody else to keep them.
    for name, expected in (("under-git", []), ("plain", [b"\x00built before"])):
        project = git_repository(base / name) if name == "under-git" else base / name
        project.mkdir(exist_ok=True)
        (project / "q3.bin").write_bytes(b"\x00built before")
        built = run(registry(name, project), b"\x00built again", cwd=project)
        assert built.status == "ok" and kept(built) == expected, built.text


def test_a_failed_replacement_tried_again_evicts_no_distinct_version(place, monkeypatch):
    """Each try archived the present result under a fresh stamp and trimmed the history to five, so five failures left
    six copies of one version and none of the others."""
    base, registry = place
    ctx = registry("report")._ctx
    source = base / "home" / "report.txt"
    for number in range(1, 8):
        source.write_text(f"version {number}\n", encoding="utf-8")
        artifacts.copy_file_to_task_artifacts(ctx, source)
    history = base / "data" / "task_results" / "artifact_versions" / "report" / "report.txt"
    held = lambda: [path.read_text(encoding="utf-8") for path in sorted(history.iterdir())]  # noqa: E731
    assert held() == [f"version {number}\n" for number in range(2, 7)]

    real, served = artifacts.copy_artifact_file, artifacts.task_artifact_dir_path(base / "data", "report")
    source.write_text("version 8\n", encoding="utf-8")
    with monkeypatch.context() as broken:
        broken.setattr(artifacts, "copy_artifact_file", lambda origin, target, **kwargs: (
            real(origin, target, **kwargs) if pathlib.Path(target).parent != served else (_ for _ in ()).throw(OSError("full"))))
        for _try in range(5):
            with pytest.raises(OSError):
                artifacts.copy_file_to_task_artifacts(ctx, source)
    assert held() == [f"version {number}\n" for number in range(3, 8)]
    artifacts.copy_file_to_task_artifacts(ctx, source)
    source.write_text("version 7\n", encoding="utf-8")  # an earlier text again is history, not a repeat
    artifacts.copy_file_to_task_artifacts(ctx, source)
    assert held() == ["version 4\n", "version 5\n", "version 6\n", "version 7\n", "version 8\n"]

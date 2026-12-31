"""A project chat never waits for one file nobody can read, and never credits it to the task.

The case: somebody asks for the edit of one slide, and Git waits minutes for an old recording that is not on the disk,
before the first model request and again before the answer. A clean filter that never answers stands for such a file:
whatever holds it (the cloud, a dead disk, a filter), a read of it does not come back. Everything here runs on a real
repository, and every look at it must end by its budget with no process left and the index as it was.
"""
from __future__ import annotations

import errno
import hashlib
import json
import os
import pathlib
import stat
import subprocess
import sys
import threading
import time
from functools import partial
from types import SimpleNamespace

import pytest

from ouroboros import mutation_attribution as attribution
from ouroboros import tree_reading as reading
from ouroboros.task_results import load_task_result, write_task_result
from tests import _contributor_packet_shared as shared
from tests._unread_files_shared import BOUND, _host, _start, _terminal, _within_bound
from tests._workspace_git import git_repository

_needs_closed_folders = pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a folder it may not open")
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stalled filter is a POSIX shell script")

RECORDING = "a-old-recording.m4a"  # sorts before the slide, so a sequential reader meets it first
SECOND = "b-photo.raw"  # answers at the start and stops answering during the work


def _git(root: pathlib.Path, *args: str) -> str:
    """The human's own Git: it reads the recording, so that a commit's refresh of the index does not stall the test."""
    return subprocess.run(["git", "-c", "filter.stalled.clean=cat", *args], cwd=root, check=True, capture_output=True,
                          text=True).stdout


def _move_date(path: pathlib.Path, seconds: int = 60) -> None:
    """Stat data drifts, the bytes stay: only reading the file can tell that nothing changed."""
    moved = path.stat().st_mtime - seconds
    os.utime(path, (moved, moved))


class _Project:
    """A recording whose filter stalls, a slide whose date drifted, and the human's staged, unstaged and new files.
    The index is dated after all of them; one from the same second makes Git open files whose stat data stands."""

    def __init__(self, tmp_path: pathlib.Path, *, linked: bool = False) -> None:
        self.root = git_repository(tmp_path / "project", unborn=True, identity=True)
        self.gate, self.pids = tmp_path / "second-is-silent", tmp_path / "filter-pids"
        (self.root / ".gitattributes").write_text("*.m4a filter=stalled\n*.raw filter=later\n", encoding="utf-8")
        for name in (RECORDING, SECOND, "slide.md", "staged.md", "unstaged.md"):
            (self.root / name).write_text(f"{name} as committed\n", encoding="utf-8")
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-qm", "base")
        stall = f'echo $$ >> "{self.pids}"\nexec sleep 300\n'
        for name, body in (("stalled", stall), ("later", f'[ -e "{self.gate}" ] || exec cat\n{stall}')):
            script = tmp_path / f"{name}.sh"
            script.write_text(f"#!/bin/sh\n{body}", encoding="utf-8")
            script.chmod(0o755)
            _git(self.root, "config", f"filter.{name}.clean", str(script))
        if linked:
            _git(self.root, "worktree", "add", "-q", "--detach", str(tmp_path / "linked"), "HEAD")
            self.root = tmp_path / "linked"
        self.index_path = pathlib.Path(_git(self.root, "rev-parse", "--path-format=absolute", "--git-path", "index").strip())
        for name in (RECORDING, "slide.md"):
            _move_date(self.root / name)
        for name in ("staged.md", "unstaged.md", "new-by-human.md"):
            (self.root / name).write_text(f"{name} by the human\n", encoding="utf-8")
        _git(self.root, "add", "staged.md")
        self.date_index(after="new-by-human.md", seconds=5)

    HUMAN = ["new-by-human.md", "staged.md", "unstaged.md"]

    def date_index(self, *, after: str, seconds: int) -> None:
        moment = int((self.root / after).stat().st_mtime) + seconds
        os.utime(self.index_path, (moment, moment))
        self.index = self.index_state()

    def index_state(self) -> tuple[bytes, int]:
        return self.index_path.read_bytes(), self.index_path.stat().st_mtime_ns

    def silence_second(self) -> None:
        self.gate.write_text("", encoding="utf-8")
        _move_date(self.root / SECOND)

    def assert_untouched_and_nothing_left(self) -> None:
        from ouroboros.platform_layer import pid_is_alive

        # On an overloaded computer a question can end before Git has started the filter: then nothing was started.
        started = [int(line) for line in self.pids.read_text(encoding="utf-8").split()] if self.pids.exists() else []
        until = time.monotonic() + 5
        while any(map(pid_is_alive, started)) and time.monotonic() < until:
            time.sleep(0.05)
        assert not [pid for pid in started if pid_is_alive(pid)], "no filter outlives the Git that started it"
        assert self.index_state() == self.index and not self.index_path.with_name("index.lock").exists()


def _continued(data: pathlib.Path, project: _Project) -> dict:
    """The ended task is continued by another: what of its changes that one finds to be its own."""
    write_task_result(data, "chat", "completed", reason_code="final_message")
    source = {"kind": "task_result", "task_id": "chat", "tool": "get_task_result",
              "arguments": {"task_id": "chat", "include_authority": True}}
    _start(data, project, "continued", predecessor_authority={"source": source})
    return attribution.attributed_git_candidates(data, "continued", project.root)


def _clean_verdict(request, slot, actor, **_kwargs):
    actor.raw_text = "[]"
    return actor


def test_one_slide_edit_from_the_start_to_delivery_and_after(tmp_path, monkeypatch):
    from ouroboros import review_checking, safety
    from ouroboros.agent import OuroborosAgent
    from ouroboros.result_material import produced_material
    from ouroboros.review_substrate import ReviewCoordinator
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.review_result import result_review_at_delivery
    from ouroboros.tools.shell_effects import _get_changed_files

    project = _Project(tmp_path)
    root = project.root
    ctx = _host(tmp_path / "host", monkeypatch, root)
    data = pathlib.Path(ctx.drive_root)
    host = SimpleNamespace(env=SimpleNamespace(repo_dir=ctx.repo_dir, budget_drive_root=None, drive_root=data))

    _within_bound(OuroborosAgent._capture_mutation_baseline, host, {"id": ctx.task_id, "_is_direct_chat": True}, {}, ctx)
    baseline = load_task_result(data, ctx.task_id)["mutation_evidence"]["baseline"]
    [row] = baseline["surfaces"]
    git = row["git"]
    assert git["dirty_paths"] == sorted([RECORDING, *project.HUMAN])
    unread = {path for path, fact in git["dirty_fingerprints"].items() if fact.get("unread")}
    assert unread == {RECORDING}, "named as unread, not as clean and not as the human's change"
    assert "sha256" in git["dirty_fingerprints"]["unstaged.md"], "readable edits keep their exact fingerprint"

    # A script edits the slide and declares nothing. The command's two looks do not wait for the recording again.
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=data)
    registry.set_context(ctx)
    before = _within_bound(_get_changed_files, root)
    text = str(registry.execute("run_command", {"cmd": [
        sys.executable, "-c", "open('slide.md', 'w').write('the new title\\n')"]}))
    assert "CHANGED_FILES_UNKNOWN" not in text
    after = _within_bound(_get_changed_files, root)
    assert set(after) - set(before) == {"slide.md"} and RECORDING in before

    project.silence_second()
    exact = hashlib.sha256(b"the new title\n").hexdigest()
    produced = _within_bound(produced_material, ctx)
    assert [(pathlib.Path(item["path"]).name, item["sha256"]) for item in produced["files"]] == [("slide.md", exact)]
    [gap] = [issue for issue in produced["issues"] if "unread" in issue]
    assert RECORDING in gap and SECOND in gap and not any(name in gap for name in project.HUMAN)

    # The Required review before delivery: seats that may write get a frozen copy, and one freeze is tried, not two.
    freezes, freeze = [], review_checking.wave_checking_source
    monkeypatch.setattr(review_checking, "wave_checking_source", lambda *args, **kwargs: (
        freezes.append(_within_bound(freeze, *args, **kwargs)) or freezes[-1]))
    monkeypatch.setattr(ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sends := [], answer=_clean_verdict))
    assert result_review_at_delivery(ctx, "The slide has its new title.", {"tool_calls": []}, [].append) is True
    assert sends, "the reviewers of the retained slide are asked all the same"
    [source] = filter(None, freezes)  # {} is a seat's that cannot write: nothing is frozen for it
    assert set(source) == {"unavailable"} and RECORDING in source["unavailable"]

    snapshot = _terminal(data, ctx.task_id)
    assert snapshot["candidates"] == ["slide.md"] and snapshot["candidate_fingerprints"]["slide.md"]["sha256"] == exact
    assert sorted(snapshot["unread"]) == [RECORDING, SECOND]
    assert snapshot["excluded_preexisting_dirty"] == sorted([RECORDING, *project.HUMAN])
    assert snapshot["blockers"] == ["unread_files"], "the human's unchanged edits block nothing"
    project.assert_untouched_and_nothing_left()


def test_an_unread_file_stays_nobodys_after_it_reappears_on_resume_and_on_continue(tmp_path):
    project, data = _Project(tmp_path), tmp_path / "data"
    first = _start(data, project)["baseline"]["baseline_hash"]
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    project.silence_second()
    assert sorted(_terminal(data)["unread"]) == [RECORDING, SECOND]

    # Both answer again, with other bytes: from another computer, by the human or by this task, nobody can say.
    _git(project.root, "config", "filter.stalled.clean", "cat")
    project.gate.unlink()
    for name in (RECORDING, SECOND):
        (project.root / name).write_text("another version\n", encoding="utf-8")
    assert _start(data, project)["baseline"]["baseline_hash"] == first, "Resume keeps the start it had"
    for found in (attribution.attributed_git_candidates(data, "chat", project.root), _terminal(data), _terminal(data)):
        assert found["candidates"] == ["slide.md"]
        assert sorted(found["unread"]) == [RECORDING, SECOND] and "unread_files" in found["blockers"]

    found = _continued(data, project)
    assert found["candidates"] == ["slide.md"], "the slide is handed on by its exact bytes, the other two are not"
    assert found["excluded_preexisting_dirty"] == sorted([RECORDING, SECOND, *project.HUMAN])


@pytest.mark.parametrize("look", ["result", "commit", "own commit"])
def test_one_silent_look_before_the_first_end_marks_a_file_for_good(tmp_path, look):
    """The file is silent while the result is gathered, a commit chooses its files or the baseline moves on, and it is
    back with somebody's bytes before the task first ends. Only a record made by that look itself can still tell."""
    from ouroboros.result_material import produced_material

    project, data = _Project(tmp_path), tmp_path / "data"
    root = project.root
    _git(root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    (root / "slide.md").write_text("the new title\n", encoding="utf-8")
    if look == "own commit":
        _git(root, "commit", "-qm", "own", "--", "slide.md")
        (root / "slide.md").write_text("the newer title\n", encoding="utf-8")
    project.silence_second()
    if look == "result":
        produced = _within_bound(produced_material, SimpleNamespace(drive_root=data, task_id="chat", repo_dir=root))
        assert SECOND in str(produced["issues"])
    elif look == "commit":
        paths, _, error = _within_bound(attribution.resolve_attributed_git_paths, data, "chat", root, None)
        assert not paths and "GIT_ATTRIBUTION_BLOCKED" in error and SECOND in error
    else:
        _within_bound(attribution.advance_mutation_baseline, data, "chat", root)

    project.gate.unlink()
    (root / SECOND).write_text("another version\n", encoding="utf-8")
    for found in (attribution.attributed_git_candidates(data, "chat", root), _terminal(data)):
        assert found["candidates"] == ["slide.md"] and list(found["unread"]) == [SECOND]
        assert found["blockers"] == ["unread_files"]
    assert _continued(data, project)["candidates"] == ["slide.md"]


def test_a_mark_that_a_look_beside_the_end_made_is_not_handed_on(tmp_path):
    """The end had read the file and credits it; another look, a moment later, found it silent."""
    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    for name in ("slide.md", SECOND):
        (project.root / name).write_text("new\n", encoding="utf-8")
    assert _terminal(data)["candidates"] == [SECOND, "slide.md"]
    attribution._save_unread(data, "chat", project.root, {SECOND: {"unread": "no answer in time"}})
    assert _continued(data, project)["candidates"] == ["slide.md"]


def test_a_look_writes_only_what_it_found_unread_and_loses_nothing_beside_it(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    root = project.root
    _git(root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    (root / "slide.md").write_text("the new title\n", encoding="utf-8")
    before = load_task_result(data, "chat")
    with monkeypatch.context() as patch:
        patch.setattr(attribution, "patch_document", lambda *_a, **_k: pytest.fail("a clean look wrote"))
        assert attribution.attributed_git_candidates(data, "chat", root)["blockers"] == []
        attribution.resolve_attributed_git_paths(data, "chat", root, None)
    assert load_task_result(data, "chat") == before

    # Somebody writes the same row, and another look marks another file, while this operation is still reading.
    real, marks = attribution.changed_tree, []

    def meanwhile(*args, **kwargs):
        seen = real(*args, **kwargs)
        marks.append(f"other-{len(marks)}.md")
        attribution._save_unread(data, "chat", root, {marks[-1]: {"unread": "no answer in time"}})
        write_task_result(data, "chat", "running", note=marks[-1])
        return seen

    project.silence_second()
    monkeypatch.setattr(attribution, "changed_tree", meanwhile)
    for operation in (lambda: attribution.attributed_git_candidates(data, "chat", root), lambda: _terminal(data),
                      lambda: attribution.advance_mutation_baseline(data, "chat", root)):
        operation()
        row = load_task_result(data, "chat")
        assert set(row["mutation_evidence"]["unread_paths"][str(root)]) == {SECOND, *marks} and row["note"] == marks[-1]


def test_the_limit_counts_the_changed_and_the_unread_together(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    monkeypatch.setattr(attribution, "_BASELINE_DIRTY_PATHS_MAX", 3)  # three human changes and one unread file
    [row] = _start(data, project)["baseline"]["surfaces"]
    assert row["git"]["dirty_overflow"] == 4 and "dirty_paths" not in row["git"]


def test_an_unread_file_is_not_reported_as_a_changed_one_and_every_name_is_said(tmp_path):
    project, data = _Project(tmp_path), tmp_path / "data"
    _start(data, project)
    _terminal(data)
    evidence = load_task_result(data, "chat")["mutation_evidence"]
    [row] = evidence["terminal_candidate_snapshot"]["surfaces"]
    blockers = attribution.mutation_evidence_projection({**evidence, "terminal_candidate_snapshot": {
        **evidence["terminal_candidate_snapshot"], "surfaces": [{**row, "excluded_preexisting_dirty": [RECORDING]}]}})["blockers"]
    assert "unread_files" in blockers and "preexisting_dirty_changed" not in blockers
    assert row["excluded_preexisting_dirty"] == [RECORDING, *project.HUMAN]
    assert "preexisting_dirty_changed" not in attribution.mutation_evidence_projection(evidence)["blockers"], "nobody touched them"
    legacy = {**evidence, "terminal_candidate_snapshot": {**evidence["terminal_candidate_snapshot"], "surfaces": [
        {key: value for key, value in row.items() if key != "blockers"}]}}
    assert "preexisting_dirty_changed" in attribution.mutation_evidence_projection(legacy)["blockers"], "it cannot tell"
    (project.root / "unstaged.md").write_text("changed once more\n", encoding="utf-8")
    _terminal(data)
    changed = attribution.load_mutation_evidence_projection(data, "chat")["blockers"]
    assert {"preexisting_dirty_changed", "unread_files"} <= set(changed)

    reasons = {f"photo-{number:02}.raw": "no answer in time" for number in range(1, 30)}
    reasons['photo, "draft"\n(second).raw'] = reading._RULES_UNREAD
    attribution._save_unread(data, "chat", project.root, {name: {"unread": why} for name, why in reasons.items()})
    for name in reasons:
        (project.root / name).write_text("somebody's\n", encoding="utf-8")
    selected, found, error = attribution.resolve_attributed_git_paths(data, "chat", project.root, None)
    assert not selected and "GIT_ATTRIBUTION_BLOCKED" in error
    reported, _ = json.JSONDecoder().raw_decode(error, error.index("{"))
    unread = found["unread"]
    assert reported == unread == {RECORDING: "no answer in time", **reasons}

    # The result's own line names the first ones, counts the others and says which call names every one.
    from ouroboros.tools.control_task_results import _get_task_result
    from ouroboros.tools.registry import ToolContext

    line = attribution.unread_names({"unread": unread}, "chat")
    assert len(unread) == 31 and " and 11 more" in line and "photo-29.raw" not in line
    assert "get_task_result(task_id='chat', authority_fields=['mutation_evidence'])" in line
    told = _get_task_result(ToolContext(repo_dir=project.root, drive_root=data, task_id="reader"), "chat",
                            authority_fields=["mutation_evidence"])
    saved = json.loads(told)["authority"]["mutation_evidence"]
    start = saved["baseline"]["surfaces"][0]["git"]
    assert set(attribution._unread_rows(saved, project.root, start)) == set(unread)
    assert "more" not in attribution.unread_names({"unread": {SECOND: "no answer in time"}}, "chat")


def test_the_digests_have_time_left_when_the_list_took_all_of_its_own(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    real = attribution.changed_tree

    def to_its_last_moment(root, *, deadline, **kwargs):
        seen = real(root, deadline=deadline, **kwargs)
        time.sleep(max(0.0, deadline - time.monotonic()))
        return seen

    monkeypatch.setattr(attribution, "changed_tree", to_its_last_moment)
    snapshot = _terminal(data)
    assert snapshot["candidates"] == ["slide.md"] and not snapshot.get("unread")
    assert snapshot["candidate_fingerprints"]["slide.md"]["sha256"] == hashlib.sha256(b"the new title\n").hexdigest()


@pytest.mark.parametrize("held", ["metadata", "bytes", "copy"])
def test_large_files_that_stop_answering_cost_the_result_neither_its_time_nor_its_slide(tmp_path, monkeypatch, held):
    """Over the hashing limit the first block was enough for the look at the folder, and the result reads the rest. More
    of them than are read side by side stay silent; the slide keeps its exact copy, and each of them is a named gap. What
    comes after all when nobody waits any more is not published."""
    from ouroboros import artifacts, result_material, work_domain

    project, ended, holding, held_now = _Project(tmp_path), threading.Event(), threading.Event(), []
    _git(project.root, "config", "filter.stalled.clean", "cat")
    ctx = _host(tmp_path / "host", monkeypatch, project.root)
    data = pathlib.Path(ctx.drive_root)
    _start(data, project)
    monkeypatch.setattr(reading, "_FINGERPRINT_MAX_BYTES", 40)
    films = [f"a-film-{number}.html" for number in range(attribution._READS_AT_ONCE + 1)]
    for name in films:
        (project.root / name).write_text("<p>a scene</p>\n" * 40, encoding="utf-8")
    (project.root / "page.html").write_text("<h1>the page's heading</h1>\n", encoding="utf-8")
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")

    def hold(owner, name):
        real = getattr(owner, name)

        def call(source, *args, **kwargs):
            if holding.is_set() and isinstance(source, pathlib.Path) and source.name in films:
                held_now.append(source.name)
                ended.wait(300)
            return real(source, *args, **kwargs)

        monkeypatch.setattr(owner, name, call)

    hold(*{"metadata": (work_domain, "lstat"), "bytes": (artifacts, "stream_artifact_file"),
           "copy": (artifacts, "copy_artifact_file")}[held])
    real_look = attribution.attributed_git_candidates

    def look(*args, **kwargs):
        found = real_look(*args, **kwargs)
        assert found["candidates"] == sorted([*films, "page.html", "slide.md"]) and found["blockers"] == []
        holding.set()
        return found

    monkeypatch.setattr(attribution, "attributed_git_candidates", look)
    monkeypatch.setattr(result_material, "LiveReads", partial(attribution.LiveReads, 8.0))
    try:
        produced = _within_bound(result_material.produced_material, ctx)
        assert held_now, "a film was asked"
        rows = {pathlib.Path(item["path"]).name: item for item in produced["files"]}
        assert set(rows) == {*films, "page.html", "slide.md"}
        assert pathlib.Path(rows["slide.md"]["retained"]).read_bytes() == b"the new title\n"
        for name in films:
            assert "in time" in rows[name]["retained_gap"] and "retained" not in rows[name]
            assert rows[name]["sha256"] == "unreadable (not read in time)"
        assert "the page's heading" in produced["words_section"] and "a scene" not in produced["words_section"]
        assert "in time" in result_material.answer_text(reply="Done.", produced=produced, verification="")
    finally:
        ended.set()
    until = time.monotonic() + 30
    while any(thread.name == "result-read" for thread in threading.enumerate()) and time.monotonic() < until:
        time.sleep(0.05)
    kept = {pathlib.Path(rows[name]["retained"]) for name in ("page.html", "slide.md")}
    assert set(next(iter(kept)).parent.iterdir()) == kept

    # They answer again, small now and with somebody's bytes: no later look, end or continuation takes these for the task's.
    monkeypatch.setattr(attribution, "attributed_git_candidates", real_look)
    for name in films:
        (project.root / name).write_text("somebody's\n", encoding="utf-8")
    for found in (real_look(data, "chat", project.root), _terminal(data)):
        assert found["candidates"] == ["page.html", "slide.md"]
        assert found["blockers"] == ["unread_files"] and set(found["unread"]) == set(films)
    assert _continued(data, project)["candidates"] == ["page.html", "slide.md"]


@pytest.mark.parametrize("work", [False, True], ids=["local", "work_domain"])
def test_only_what_did_not_come_in_time_is_unread_and_any_other_answer_is_not(tmp_path, monkeypatch, work):
    """A folder, a file written during the read or a disk that reports an error did answer. The task has no record here
    to save the late ones in: that is said with the result, which still leaves them out."""
    from ouroboros import artifacts, result_material, work_domain

    answers = {"late": TimeoutError("no bytes"), "not-regular": OSError(errno.EINVAL, "not a regular file"),
               "folder": IsADirectoryError("a folder"), "written": OSError("changed during read"),
               "broken": OSError(errno.EIO, "disk"), "gone": FileNotFoundError("gone")}

    def read(source, *_args):
        raise answers[source.name]

    monkeypatch.setattr(work_domain, "is_work", lambda path: work)
    monkeypatch.setattr(work_domain, "kind", lambda path: "file")
    monkeypatch.setattr(*((work_domain, "measure") if work else (artifacts, "stream_artifact_file")), read)
    reads, issues = attribution.LiveReads(), []
    reads.places[pathlib.Path("/p/covered")] = {**attribution.NOT_READ_ITEM, "path": "/p/covered"}
    items = [{"path": f"/p/{name}", **result_material._file_identity(pathlib.Path("/p", name))} for name in answers]
    items += [{"path": "/p/half-copied", "sha256": "ab" * 32, "retained_gap": attribution.NOT_READ_ITEM["retained_gap"]},
              {"path": "/p/whole", "sha256": "cd" * 32, "retained": "/copy"}]
    live = {name: f"/p/{name}" for name in (*answers, "half-copied", "whole", "covered")}
    assert list(reads.keep_unread(tmp_path, "chat", "/p", live, items, issues)) == ["late", "half-copied", "covered"]
    assert len(issues) == 1 and "could not be recorded" in issues[0], issues


@pytest.mark.parametrize("change", ["nested_repository", "gitlink", "written_during_the_read"])
def test_a_change_the_result_cannot_copy_stays_the_tasks(tmp_path, monkeypatch, change):
    """The result keeps no copy of a repository in the folder, of a moved submodule or of a file somebody writes just
    then. None of them was silent, so building the result changes nobody's candidates and stops no commit."""
    from ouroboros import artifacts, result_material

    project = _Project(tmp_path)
    _git(project.root, "config", "filter.stalled.clean", "cat")
    inner, name = project.root / "inner", "inner/" if change == "nested_repository" else "inner"
    if change == "gitlink":
        git_repository(inner, identity=True)
        _git(project.root, "add", "inner")
        _git(project.root, "commit", "-qm", "link")
    ctx = _host(tmp_path / "host", monkeypatch, project.root)
    data = pathlib.Path(ctx.drive_root)
    _start(data, project)
    if change == "nested_repository":
        git_repository(inner)
    elif change == "gitlink":
        _git(inner, "commit", "-q", "--allow-empty", "-m", "moved")
    else:
        inner.write_text("one line\n", encoding="utf-8")
        real = artifacts.stream_artifact_file

        def stream(source, sink=None, **kwargs):
            def write(chunk):
                with inner.open("ab") as handle:
                    handle.write(b"one more\n")
            return real(source, SimpleNamespace(write=write) if source == inner.resolve() else sink, **kwargs)

        monkeypatch.setattr(artifacts, "stream_artifact_file", stream)
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")

    before = attribution.attributed_git_candidates(data, "chat", project.root)
    produced = result_material.produced_material(ctx)
    [row] = [item for item in produced["files"] if pathlib.Path(item["path"]).name == "inner"]
    assert "retained" not in row and row["sha256"].startswith("unreadable"), row
    for found in (before, attribution.attributed_git_candidates(data, "chat", project.root), _terminal(data)):
        assert (found["candidates"], found["blockers"]) == ([name, "slide.md"], [])
    assert not load_task_result(data, "chat")["mutation_evidence"].get("unread_paths")


@pytest.mark.parametrize("original_is", ["silent", "endless"])
def test_a_registered_copy_and_the_slide_outlive_their_silent_or_endless_neighbour(tmp_path, monkeypatch, original_is):
    """The original of a listed copy is only compared with it. Neither its silence nor bytes that keep coming take the
    time in which the slide is read last."""
    from ouroboros import artifacts, result_material

    project = _Project(tmp_path)
    _git(project.root, "config", "filter.stalled.clean", "cat")
    ctx = _host(tmp_path / "host", monkeypatch, project.root)
    _start(pathlib.Path(ctx.drive_root), project)
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    original = tmp_path / "host" / "report.md"
    original.write_text("the report\n", encoding="utf-8")
    assert artifacts.copy_file_to_task_artifacts(ctx, original, kind="user_file")
    real, ended = artifacts.stream_artifact_file, threading.Event()

    def stream(source, sink=None, **kwargs):
        if str(source) == str(original.resolve()):
            while original_is == "endless" and not ended.wait(0.02):
                sink.write(bytes(8 * 1024 * 1024))  # four times as fast as the time it earns; ends once nobody waits
            ended.wait(300)
        return real(source, sink, **kwargs)

    monkeypatch.setattr(artifacts, "stream_artifact_file", stream)
    monkeypatch.setattr(result_material, "LiveReads", partial(attribution.LiveReads, {"silent": 8.0, "endless": 3.0}[original_is]))
    try:
        produced = _within_bound(result_material.produced_material, ctx)
    finally:
        ended.set()
    rows = {pathlib.Path(item["path"]).name: item for item in produced["files"]}
    assert set(rows) == {"report.md", "slide.md"} and not any("retained_gap" in item for item in rows.values()), rows
    assert {name: pathlib.Path(item["retained"]).read_bytes() for name, item in rows.items()} == {
        "report.md": b"the report\n", "slide.md": b"the new title\n"}
    assert any("report.md" in issue and "was not read in time" in issue for issue in produced["issues"])


def _writes(ctx, folder: pathlib.Path, names, *, root: str = "active_workspace", version: str = "") -> None:
    """Receipts of native writes as their producer records them, one call for each name."""
    trace = ctx._execution_trace = getattr(ctx, "_execution_trace", None) or {"tool_calls": []}
    trace["tool_calls"] += [{
        "tool": "write_file", "args": {"root": root}, "is_error": False, "status": "ok", "result": "OK",
        "tool_result_meta": {"resolved_root": str(folder), "logical_root": root, "changed_paths": [name],
                             "changed_versions": [version]}} for name in names]


def test_many_writes_whose_files_answer_slowly_leave_no_gap(tmp_path, monkeypatch):
    """An answer ends a silence and costs nothing, however many of them a long task needs."""
    from ouroboros import result_material, work_domain

    ctx = _host(tmp_path / "host", monkeypatch, _Project(tmp_path).root)
    folder = tmp_path / "notes"
    folder.mkdir()
    names = [f"note-{number}.md" for number in range(60)]
    for name in names:
        (folder / name).write_text(f"{name}\n", encoding="utf-8")
    _writes(ctx, folder, names)
    real = work_domain.lstat
    monkeypatch.setattr(work_domain, "lstat", lambda path, **kwargs: time.sleep(
        0.1 if pathlib.Path(path).parent.name == "notes" else 0) or real(path, **kwargs))
    monkeypatch.setattr(result_material, "LiveReads", partial(attribution.LiveReads, 6.0))
    produced = result_material.produced_material(ctx)
    rows = {pathlib.Path(item["path"]).name: item for item in produced["files"]}
    assert set(names) <= set(rows) and not [name for name, item in rows.items() if "retained" not in item]
    assert not [issue for issue in produced["issues"] if "in time" in issue]


def test_a_file_that_gave_no_answer_is_touched_by_no_other_step_of_the_result(tmp_path, monkeypatch):
    """Its folder answers and it does not, whichever system call asks. The thread that builds the result never meets
    it: a write, a deletion and a folder that spells a result store each become a named gap, and a late answer changes
    nothing in the finished result."""
    import copy

    from ouroboros import payload_release_state, result_material

    project, ended, held, met, released = _Project(tmp_path), threading.Event(), set(), [], []
    _git(project.root, "config", "filter.stalled.clean", "cat")
    ctx = _host(tmp_path / "host", monkeypatch, project.root)
    _start(pathlib.Path(ctx.drive_root), project)
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    store = tmp_path / "host" / "task_results" / "artifacts" / "another"
    store.mkdir(parents=True)
    films = {name: folder / name for folder, name in (
        (tmp_path, "written.html"), (tmp_path, "deleted.html"), (store, "stored.html"), (tmp_path / "host", "own.html"))}
    for path in films.values():
        path.write_text("<p>a scene</p>\n", encoding="utf-8")
    _writes(ctx, tmp_path, ["written.html"])
    _writes(ctx, tmp_path, ["deleted.html"], version="deleted")
    _writes(ctx, store, ["stored.html"])
    _writes(ctx, tmp_path / "host", ["gone.html", "own.html"], root="user_files", version="deleted")
    builder = threading.current_thread()

    def hold(name):
        real = getattr(os, name)

        def call(path, *args, **kwargs):
            if held and isinstance(path, (str, os.PathLike)) and os.path.basename(path) in held:
                if threading.current_thread() is builder:
                    met.append((name, os.fspath(path)))
                else:
                    ended.wait(300)
            return real(path, *args, **kwargs)

        monkeypatch.setattr(os, name, call)

    for name in ("lstat", "stat", "readlink", "open"):
        hold(name)
    real_gap = payload_release_state.file_release_gap
    monkeypatch.setattr(payload_release_state, "file_release_gap", lambda path, **kwargs: released.append(
        pathlib.Path(path).name) or real_gap(path, **kwargs))
    monkeypatch.setattr(result_material, "LiveReads", partial(attribution.LiveReads, 6.0))
    held.update(films)
    try:
        produced = _within_bound(result_material.produced_material, ctx)
        before = copy.deepcopy(produced)
        assert not met and not {*films} & {*released}, (met, released)
    finally:
        ended.set()
    rows = {pathlib.Path(item["path"]).name: item for item in produced["files"]}
    assert set(rows) == {"slide.md", "gone.html", "written.html", "deleted.html", "stored.html"}
    assert pathlib.Path(rows["slide.md"]["retained"]).read_bytes() == b"the new title\n"
    assert rows["gone.html"]["kind"] == "deleted file"
    assert all(rows[name]["sha256"] == "unreadable (not read in time)" for name in ("written.html", "deleted.html", "stored.html"))
    assert any("own.html" in issue and "not read in time" in issue for issue in produced["issues"])
    until = time.monotonic() + 30
    while any(thread.name == "result-read" for thread in threading.enumerate()) and time.monotonic() < until:
        time.sleep(0.05)
    assert produced == before


def test_bytes_that_arrive_earn_time_and_silence_does_not(monkeypatch):
    monkeypatch.setattr(attribution, "_READ_BYTES_PER_SEC", 10)
    ended = threading.Event()

    def question(item, read):
        for _ in range(8):  # two seconds, twice what all reads have
            (time.sleep(0.25) if item == "flowing" else ended.wait(60))
            read.write(b"12345")
        return item

    assert attribution.LiveReads(1.0).ask(question, ["flowing"], last=True) == {"flowing": "flowing"}
    began = time.monotonic()
    assert attribution.LiveReads(1.0).ask(question, ["silent"], last=True) == {} and time.monotonic() - began < 30
    ended.set()


def test_a_later_epoch_does_not_turn_an_unread_start_into_a_clean_one(tmp_path):
    project, data = _Project(tmp_path), tmp_path / "data"
    _start(data, project)
    _git(project.root, "config", "filter.stalled.clean", "cat")
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    _git(project.root, "commit", "-qm", "own", "--", "slide.md")
    [row] = attribution.advance_mutation_baseline(data, "chat", project.root)["baseline"]["surfaces"]
    assert row["git"]["dirty_fingerprints"][RECORDING]["unread"], "it reads clean now, which says nothing about then"
    (project.root / RECORDING).write_text("another version\n", encoding="utf-8")
    assert attribution.attributed_git_candidates(data, "chat", project.root)["candidates"] == []


@pytest.mark.parametrize("name", ["unstaged.md", "new-by-human.md"])
@pytest.mark.parametrize("moment", ["after the suspects are listed", "after they were asked about"])
def test_a_git_add_between_two_questions_hides_no_human_edit(tmp_path, monkeypatch, name, moment):
    """Asked one after the other, the questions could each miss an edit that moves into the index between two of them:
    an index written meanwhile makes all their answers void."""
    project, data = _Project(tmp_path), tmp_path / "data"
    after = "_suspects" if "listed" in moment else "_ask_about"
    real, added = getattr(reading, after), []

    def then_add(*args, **kwargs):
        answer = real(*args, **kwargs)
        if not added:
            added.append(_git(project.root, "add", name))
        return answer

    monkeypatch.setattr(reading, after, then_add)
    [row] = _start(data, project)["baseline"]["surfaces"]
    assert added and row["git"]["dirty_paths"] == sorted([RECORDING, *project.HUMAN])
    assert attribution.attributed_git_candidates(data, "chat", project.root)["candidates"] == []


@pytest.mark.parametrize("linked", [False, True])
def test_a_file_unstaged_between_two_questions_stays_the_humans(tmp_path, monkeypatch, linked):
    """The reverse: a new file, staged and edited further, is a suspect of the first question. Unstaged before the second,
    it is a new file there and was already left out of the list. A linked worktree has an index of its own."""
    project, data = _Project(tmp_path, linked=linked), tmp_path / "data"
    root = project.root
    (root / "added.md").write_text("staged\n", encoding="utf-8")
    _git(root, "add", "added.md")
    (root / "added.md").write_text("staged, then edited\n", encoding="utf-8")
    real, unstaged = reading._suspects, []

    def then_unstage(*args, **kwargs):
        found = real(*args, **kwargs)
        if not unstaged:
            assert "added.md" in found[0]
            unstaged.append(_git(root, "restore", "--staged", "--", "added.md"))
        return found

    monkeypatch.setattr(reading, "_suspects", then_unstage)
    [row] = _start(data, project)["baseline"]["surfaces"]
    assert unstaged and "added.md" in row["git"]["dirty_paths"]
    assert attribution.attributed_git_candidates(data, "chat", root)["candidates"] == []


def test_an_index_that_never_stands_still_gives_no_list(tmp_path, monkeypatch):
    project = _Project(tmp_path)
    real, looks = reading._look, []

    def then_write_the_index(*args):
        seen = real(*args)
        looks.append(_git(project.root, *(("add",) if len(looks) % 2 else ("reset", "-q")), "--", "staged.md"))
        return seen

    monkeypatch.setattr(reading, "_look", then_write_the_index)
    with pytest.raises(reading.TreeUnlisted):
        reading.changed_tree(project.root, deadline=time.monotonic() + reading.OBSERVE_SEC)
    assert len(looks) > 1, "it was looked at again while there was time"


def test_the_threads_work_as_their_caller(tmp_path):
    """The owner of a running operation is told through a context variable (``work_domain_commands``); a new thread
    starts without its caller's."""
    from ouroboros.work_domain_commands import CommandOwner, command_owner, own_commands

    project, ran = _Project(tmp_path), []
    _git(project.root, "config", "filter.stalled.clean", "cat")

    def run_local(cmd, **kwargs):
        ran.append(cmd[1])
        return subprocess.run(cmd, **kwargs)

    owner = CommandOwner(lambda: None, lambda: False, run_local, run_local)
    owners, digest = [], reading._digest
    with own_commands(owner), pytest.MonkeyPatch.context() as patch:
        patch.setattr(reading, "_digest", lambda *args: owners.append(command_owner()) or digest(*args))
        seen = reading.changed_tree(project.root, deadline=time.monotonic() + reading.OBSERVE_SEC)
        reading.git_path_fingerprints(project.root, seen.names)
    assert ran.count("status") > 2, "the questions asked side by side among them"
    assert len(owners) == len(project.HUMAN) and set(owners) == {owner}


def test_a_commit_between_two_reads_is_observed_again_from_its_own_head(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    real, moved = attribution.changed_tree, []

    def then_commit(*args, **kwargs):
        reading = real(*args, **kwargs)
        if not moved:
            moved.append(_git(project.root, "commit", "-qm", "the human's commit"))
        return reading

    monkeypatch.setattr(attribution, "changed_tree", then_commit)
    [row] = _start(data, project)["baseline"]["surfaces"]
    assert row["git"]["base_commit"] == _git(project.root, "rev-parse", "HEAD").strip()
    assert attribution.attributed_git_candidates(data, "chat", project.root)["candidates"] == []


@pytest.mark.parametrize("linked", [False, True])
@pytest.mark.parametrize("seconds", [0, -5])
def test_a_silent_file_as_new_as_the_index_is_only_unread(tmp_path, linked, seconds):
    """Its stat data stands, yet Git opens it, since an edit in the second it was added in would look the same: so after
    a clone, in a new worktree, or under an index with an earlier date. The healthy files keep their answers."""
    project, data = _Project(tmp_path, linked=linked), tmp_path / "data"
    _git(project.root, "update-index", "-q", "--refresh", RECORDING, "slide.md")
    project.date_index(after=RECORDING, seconds=seconds)

    git = _within_bound(_start, data, project)["baseline"]["surfaces"][0]["git"]
    assert git["dirty_paths"] == sorted([RECORDING, *project.HUMAN])
    assert [path for path, fact in git["dirty_fingerprints"].items() if fact.get("unread")] == [RECORDING]
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    assert attribution.attributed_git_candidates(data, "chat", project.root)["candidates"] == ["slide.md"]
    delivered = _terminal(data)
    assert delivered["candidates"] == ["slide.md"] and sorted(delivered["unread"]) == [RECORDING]
    assert delivered["excluded_preexisting_dirty"] == sorted([RECORDING, *project.HUMAN])
    project.assert_untouched_and_nothing_left()


@pytest.mark.parametrize("listing", ["known", "of another Git"])
def test_an_ordinary_look_asks_for_no_metadata_of_unsuspicious_files(tmp_path, monkeypatch, listing):
    """Every command looks twice, and in a container each question descends the folders anew. Git's listing of the index
    tells which files may be as new as it; only when that listing cannot be read are all of them looked at."""
    from ouroboros import work_domain

    project, asked, real = _Project(tmp_path), [], work_domain.lstat
    if listing != "known":
        monkeypatch.setattr(reading, "_INDEX_ROW", reading.re.compile(rb"([^\0]+)\0  ctime: (\d+)"))
    monkeypatch.setattr(work_domain, "lstat", lambda path, **kwargs: asked.append(pathlib.Path(path).name) or real(path, **kwargs))
    look = reading.changed_tree(project.root, deadline=time.monotonic() + BOUND)
    assert set(look.names) == set(project.HUMAN) and set(look.unread) == {RECORDING}
    moved = {RECORDING, "slide.md", "unstaged.md", "index"}
    assert set(asked) == (moved if listing == "known" else moved | {".gitattributes", SECOND, "staged.md"})


def _questions(monkeypatch, silent) -> list[tuple[str, float]]:
    """Every Git call of the looks from now on, ``(name, its deadline)``: the file for a question about one alone, else
    the subcommand. ``silent(name, how often it was asked about)`` says which question stays without an answer."""
    calls, real = [], reading.bounded_git

    def bounded_git(root, *args, deadline, **kwargs):
        alone = args[0] == "status" and args[-2] == "--" and args[-1].startswith(":(literal)")
        name = args[-1].removeprefix(":(literal)") if alone else args[0]
        calls.append((name, deadline))
        if alone and silent(name, [call for call, _ in calls].count(name)):
            raise reading.TreeUnlisted("no answer in time")
        answer = real(root, *args, deadline=deadline, **kwargs)
        if args == ("ls-files", "-z"):
            time.sleep(0.6)  # the computer is slow just now
            calls.append(("answered", time.monotonic()))
        return answer

    monkeypatch.setattr(reading, "bounded_git", bounded_git)
    return calls


def test_a_file_that_misses_one_short_limit_is_asked_about_again(tmp_path, monkeypatch):
    """An overloaded computer stands still for seconds. A healthy file named unread for that would keep the task from
    choosing its files for a commit to its very end."""
    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    monkeypatch.setattr(attribution, "OBSERVE_SEC", BOUND)
    with monkeypatch.context() as patch:
        calls = _questions(patch, lambda name, times: name == "unstaged.md" and times == 1)
        git = _start(data, project)["baseline"]["surfaces"][0]["git"]
    assert git["dirty_paths"] == project.HUMAN and "sha256" in git["dirty_fingerprints"]["unstaged.md"]
    assert not [path for path, fact in git["dirty_fingerprints"].items() if fact.get("unread")]
    names = [name for name, _ in calls]
    assert (names.count("unstaged.md"), names.count("slide.md"), names.count(RECORDING)) == (2, 1, 1)
    [answered] = [moment for name, moment in calls if name == "answered"]
    [_, limit] = [moment for name, moment in calls if name == "unstaged.md"]
    assert limit - answered >= 0.6 * reading._ASK_PACES > reading._ASK_SEC, "a slower Git gets more time"
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    found = attribution.attributed_git_candidates(data, "chat", project.root)
    assert (found["candidates"], found["blockers"]) == (["slide.md"], [])
    assert found["excluded_preexisting_dirty"] == project.HUMAN

    calls = _questions(monkeypatch, lambda name, times: False)
    reading.changed_tree(project.root, deadline=time.monotonic() + BOUND)
    # Git that can name its global config files reads them as includes (-c), older Git uses config --global.
    assert sorted("config" if name == "-c" else name for name, _ in calls) == sorted(
        ["var", "config", "rev-parse", "ls-files", "diff-files", RECORDING, "slide.md", "unstaged.md", "status"]), "no call more"


def test_files_silent_twice_are_unread_and_leave_time_for_the_rest(tmp_path, monkeypatch):
    project, together = _Project(tmp_path), threading.Barrier(2)
    project.silence_second()
    monkeypatch.setattr(reading, "_ASK_SEC", 1000.0)  # only the time of the whole look ends a question
    until = time.monotonic() + BOUND
    calls = _questions(monkeypatch, lambda name, times: name in (RECORDING, SECOND) and (
        times == 1 or together.wait(30) >= 0))  # alone, the second question about either would not come back
    look = reading.changed_tree(project.root, deadline=until)
    assert set(look.names) == set(project.HUMAN) and set(look.unread) == {RECORDING, SECOND}
    names = [name for name, _ in calls]
    assert (names.count(RECORDING), names.count(SECOND), names.count("slide.md")) == (2, 2, 1)
    limits = {moment for name, moment in calls if name in (RECORDING, SECOND)}
    assert len(limits) == 1 and max(limits) < until, "the repeated question takes nothing from the list and the reads"
    del calls[:]
    assert set(reading.changed_tree(project.root, deadline=until, known=look.unread).unread) == {RECORDING, SECOND}
    assert not {RECORDING, SECOND, "answered"} & {name for name, _ in calls}, "what is known is not asked about at all"


def test_metadata_that_does_not_come_ends_the_look_in_time(tmp_path, monkeypatch):
    """On a dead disk even the question for a file's date can stay without an answer."""
    from ouroboros import work_domain

    project, ended, real = _Project(tmp_path), threading.Event(), work_domain.lstat
    monkeypatch.setattr(work_domain, "lstat", lambda path, **kwargs: (
        pathlib.Path(path).name == RECORDING and ended.wait(300)) or real(path, **kwargs))
    try:
        with pytest.raises(reading.TreeUnlisted):
            _within_bound(reading.changed_tree, project.root, deadline=time.monotonic() + 5)
    finally:
        ended.set()


def test_the_question_about_stat_data_opens_no_file(tmp_path, monkeypatch):
    """Neither over a copy of the index nor, where the folder's Git runs elsewhere and cannot see one, by name."""
    from ouroboros import work_domain

    project = _Project(tmp_path)
    _git(project.root, "update-index", "-q", "--refresh", RECORDING)
    project.date_index(after=RECORDING, seconds=0)
    deadline = time.monotonic() + BOUND
    here = reading._suspects(project.root, project.index_path, str(tmp_path), deadline)[0]
    monkeypatch.setattr(work_domain, "is_work", lambda path: path == project.root)
    elsewhere = reading._suspects(project.root, project.index_path, str(tmp_path), deadline)[0]
    assert set(here) == set(elsewhere) >= {RECORDING, SECOND, "slide.md", "unstaged.md"}
    assert not project.pids.exists()


@pytest.mark.parametrize("why", ["every date moved", "all as new as the index"])
def test_the_slide_is_found_among_hundreds_that_git_would_open(tmp_path, monkeypatch, why):
    """The silent file sorts first, and Git has to open every file, as in a copied folder or after a fresh clone: the
    healthy ones must have their answer before the time is spent on the silent one, and they are no overflow."""
    monkeypatch.setattr(attribution, "_BASELINE_DIRTY_PATHS_MAX", 40)
    monkeypatch.setattr(reading, "_LEFT_OUT", 40)  # the list reads the other answered files again
    project, data = _Project(tmp_path), tmp_path / "data"
    names = [f"part-{number:03}.md" for number in range(300)]
    for name in names:
        (project.root / name).write_text(f"{name}\n", encoding="utf-8")
    _git(project.root, "add", *names)
    _git(project.root, "commit", "-qm", "parts", "--", *names)
    if why == "every date moved":
        for name in [RECORDING, *names]:  # the commit refreshed the recording's entry too
            _move_date(project.root / name)
    else:
        project.date_index(after=RECORDING, seconds=-5)
    git = _within_bound(_start, data, project)["baseline"]["surfaces"][0]["git"]
    assert git["dirty_paths"] == sorted([RECORDING, *project.HUMAN])
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    assert _terminal(data)["candidates"] == ["slide.md"]


def test_a_reviewed_file_nobody_can_read_is_not_taken_for_landed(tmp_path):
    """A second commit without ``paths`` leaves out the reviewed files that no longer differ from HEAD: an unread one stays."""
    from ouroboros.tools.review_collection import _unchanged_now

    assert _unchanged_now(_Project(tmp_path).root, [RECORDING, "slide.md", "unstaged.md"]) == ["slide.md"]


@_needs_closed_folders
def test_a_reviewed_file_in_a_folder_nobody_can_open_is_not_taken_for_landed(tmp_path):
    from ouroboros.tools.review_collection import _unchanged_now

    root = _Project(tmp_path).root
    (root / "sealed").mkdir()
    (root / "sealed" / "plan.md").write_text("reviewed\n", encoding="utf-8")
    (root / "sealed").chmod(0)
    try:
        assert _unchanged_now(root, ["sealed/plan.md", "slide.md"]) == ["slide.md"]
    finally:
        (root / "sealed").chmod(0o755)


def test_a_start_that_could_not_be_listed_is_written_down_and_never_filled_in(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    with monkeypatch.context() as patch:
        patch.setattr(attribution, "OBSERVE_SEC", 0.0)
        [row] = _start(data, project)["baseline"]["surfaces"]
    assert row["git"]["unlisted"] and "dirty_paths" not in row["git"]
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    [kept] = _start(data, project)["baseline"]["surfaces"]
    assert kept == row, "a Resume takes no start after work was done"
    found = attribution.attributed_git_candidates(data, "chat", project.root)
    assert (found["candidates"], found["blockers"]) == ([], ["baseline_unlisted"])
    assert (_terminal(data)["candidates"], _terminal(data)["blockers"]) == ([], ["baseline_unlisted"])
    [advanced] = attribution.advance_mutation_baseline(data, "chat", project.root)["baseline"]["surfaces"]
    assert advanced["git"]["unlisted"], "a commit makes no usable start of it either"


def _refusing_git(monkeypatch, word: str, times: int = 1) -> list:
    """The system starts no process for the first ``times`` questions that carry ``word``."""
    from ouroboros import work_domain

    real, asked = work_domain.run, []

    def run(cmd, *args, **kwargs):
        if word in cmd:
            asked.append(cmd)
            if len(asked) <= times:
                raise BlockingIOError(35, "Resource temporarily unavailable")
        return real(cmd, *args, **kwargs)

    monkeypatch.setattr(work_domain, "run", run)
    return asked


@pytest.mark.parametrize("surface", ["folder", "body"])
def test_a_git_that_could_not_be_started_costs_no_folder_its_record(tmp_path, monkeypatch, surface):
    project, data = _Project(tmp_path), tmp_path / "data"
    write_task_result(data, "chat", "running")

    def start():
        return _start(data, project) if surface == "folder" else attribution.capture_root_baseline(
            data, {"id": "chat"}, system_repo=project.root, workspace="", conversation=False)

    with monkeypatch.context() as patch:
        assert not _refusing_git(patch, "--is-inside-work-tree")
        [row] = start()["baseline"]["surfaces"]
    assert "BlockingIOError" in row["git"]["unlisted"] and "dirty_paths" not in row["git"]
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    assert start()["baseline"]["surfaces"] == [row], "a Resume takes no start after work was done"
    selected, found, error = attribution.resolve_attributed_git_paths(data, "chat", project.root, None)
    assert selected == [] and found["blockers"] == ["baseline_unlisted"] and "GIT_ATTRIBUTION_BLOCKED" in error


def test_a_folder_without_git_has_no_record_whether_or_not_git_can_be_started(tmp_path, monkeypatch):
    data, plain = tmp_path / "data", SimpleNamespace(root=tmp_path / "plain")
    plain.root.mkdir()
    assert _start(data, plain) is None
    _refusing_git(monkeypatch, "--is-inside-work-tree", times=9)
    assert _start(data, plain) is None


def test_a_head_that_did_not_answer_is_asked_once_more_while_time_is_left(tmp_path, monkeypatch):
    project, data = _Project(tmp_path), tmp_path / "data"
    with monkeypatch.context() as patch:
        _refusing_git(patch, "HEAD^{commit}")
        [row] = _start(data, project)["baseline"]["surfaces"]
    assert row["git"]["base_commit"] == _git(project.root, "rev-parse", "HEAD").strip() and "unlisted" not in row["git"]
    for deadline, times in ((time.monotonic() + 60, 2), (time.monotonic() - 1, 1)):
        with monkeypatch.context() as patch:
            asked = _refusing_git(patch, "HEAD^{commit}", times=9)
            with pytest.raises(RuntimeError, match="neither a readable commit"):
                attribution._current_head(project.root, deadline)
            assert len(asked) == times


def test_a_record_that_cannot_be_read_is_not_a_task_without_one(tmp_path, monkeypatch):
    """Without a baseline a commit that names no files takes every changed one, the human's too."""
    from ouroboros.store_connections import StoreBusy
    from ouroboros.tools.git import _task_attributed_commit_paths
    from ouroboros.tools.registry import ToolContext

    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    ctx = ToolContext(repo_dir=project.root, drive_root=data, task_id="chat")

    def busy(*_args, **_kwargs):
        raise StoreBusy("the store is busy")

    with monkeypatch.context() as patch:
        patch.setattr(attribution, "load_task_result", busy)
        with pytest.raises(RuntimeError, match="task chat could not be read.*StoreBusy"):
            _task_attributed_commit_paths(ctx, None)
    assert _task_attributed_commit_paths(ctx, None)[0] == ["slide.md"], "the next call finds it"
    ctx.task_id = "without-a-record"
    assert _task_attributed_commit_paths(ctx, None) == (None, None, "", None)


def test_too_many_changes_at_the_end_are_counted_and_credited_to_nobody(tmp_path, monkeypatch):
    """A build or an install in the folder: neither a start without a record nor files that did not answer."""
    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    project.silence_second()
    for number in range(4):
        (project.root / f"made-{number}.tmp").write_text("x\n", encoding="utf-8")
    with monkeypatch.context() as patch:
        patch.setattr(attribution, "_BASELINE_DIRTY_PATHS_MAX", 7)
        patch.setattr(attribution, "git_path_fingerprints", lambda *_a, **_k: pytest.fail("read them all"))
        row = _terminal(data)
    assert (row["candidates"], row["blockers"], row["changed_count"]) == ([], ["terminal_changes_overflow"], 8)
    assert attribution.load_mutation_evidence_projection(data, "chat")["blockers"] == ["terminal_changes_overflow"]
    assert set(load_task_result(data, "chat")["mutation_evidence"]["unread_paths"][str(project.root)]) == {SECOND}
    assert _continued(data, project)["candidates"] == [], "what the record does not name is handed on to nobody"


def test_a_silent_read_of_the_host_itself_is_named_too(tmp_path, monkeypatch):
    """Git answers, but the bytes of a changed file do not come: neither equal stubs nor a later answer prove anything."""
    project, data = _Project(tmp_path), tmp_path / "data"
    real, held = reading._digest, {"unstaged.md"}
    ended = threading.Event()

    def digest(path, *rest):
        if path.name in held:
            ended.wait(60)
        return real(path, *rest)

    monkeypatch.setattr(reading, "_digest", digest)
    try:
        git = _within_bound(_start, data, project)["baseline"]["surfaces"][0]["git"]
        assert git["dirty_fingerprints"]["unstaged.md"]["unread"] and "sha256" in git["dirty_fingerprints"]["staged.md"]
        found = _within_bound(attribution.attributed_git_candidates, data, "chat", project.root)
        assert "unstaged.md" in found["unread"] and found["blockers"] == ["unread_files"]
        # One over the hashing limit is not hashed, but it must have answered: the result's own copy would wait for it.
        monkeypatch.setattr(reading, "_FINGERPRINT_MAX_BYTES", 8)
        held.add("slide.md")
        (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
        assert _terminal(data)["candidates"] == [] and "slide.md" in _terminal(data)["unread"]
    finally:
        ended.set()


def test_an_evicted_file_is_never_opened(tmp_path, monkeypatch):
    from ouroboros import work_domain

    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", f'sh -c "echo opened >> {project.pids}; cat"')
    real = work_domain.lstat

    def lstat(path, **kwargs):
        info = real(path, **kwargs)
        if pathlib.Path(path).name not in (RECORDING, "new-by-human.md"):
            return info
        return SimpleNamespace(st_flags=reading.SF_DATALESS, **{
            name: getattr(info, name) for name in ("st_mode", "st_size", "st_mtime_ns")})

    monkeypatch.setattr(work_domain, "lstat", lstat)
    monkeypatch.setattr(reading, "_digest", lambda path, *rest, read=reading._digest: (
        pytest.fail("opened") if path.name == "new-by-human.md" else read(path, *rest)))
    facts = _start(data, project)["baseline"]["surfaces"][0]["git"]["dirty_fingerprints"]
    assert {path: fact.get("unread") for path, fact in facts.items()} == {
        RECORDING: "not on this disk", "new-by-human.md": "not on this disk", "staged.md": None, "unstaged.md": None}
    assert not project.pids.exists(), "opening an evicted file would download it"


def test_a_command_says_when_the_changed_files_are_unknown(tmp_path, monkeypatch):
    from ouroboros import safety
    from ouroboros.tools import shell_effects
    from ouroboros.tools.registry import ToolRegistry

    project = _Project(tmp_path)
    monkeypatch.setattr(shell_effects, "_COMMAND_LOOK_SEC", 0.0)
    assert shell_effects._get_changed_files(project.root) is None, "no list is not an empty list"
    assert shell_effects._tree_may_have_changed(None, None) and shell_effects._tree_may_have_changed([], None)
    assert not shell_effects._user_files_run_had_effect(None, [], None, project.root), "nor a claim that it changed one"

    ctx = _host(tmp_path / "host", monkeypatch, project.root)
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    registry = ToolRegistry(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root)
    registry.set_context(ctx)
    result = registry.execute_result("run_command", {"cmd": [sys.executable, "-c", "print('done')"]})
    assert (result.status, result.code, result.meta["exit_code"]) == ("ok", "OK", 0), result
    assert "done" in result.text and shell_effects.UNLISTED_NOTE in result.text


def test_the_look_lists_what_git_status_lists(tmp_path):
    """Staged, unstaged, a rename, a mode, a deletion, a conflict, CRLF, new files below folders and a nested repository;
    a touched clean file is left out."""
    root = git_repository(tmp_path / "repo", unborn=True, identity=True)
    (root / ".gitattributes").write_text("crlf.txt text eol=crlf\n", encoding="utf-8")
    (root / "crlf.txt").write_bytes(b"one\r\ntwo\r\n")
    for name in ("touched.txt", "edited.txt", "staged.txt", "both.txt", "old имя.txt", "gone.txt", "script.sh", "fight.txt"):
        (root / name).write_text(f"{name}\n", encoding="utf-8")
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    _git(root, "checkout", "-qb", "other")
    (root / "fight.txt").write_text("theirs\n", encoding="utf-8")
    _git(root, "commit", "-qam", "theirs")
    _git(root, "checkout", "-q", "master")
    (root / "fight.txt").write_text("ours\n", encoding="utf-8")
    _git(root, "commit", "-qam", "ours")
    subprocess.run(["git", "merge", "other"], cwd=root, capture_output=True)
    for name in ("touched.txt", "crlf.txt"):
        _move_date(root / name)
    for name in ("staged.txt", "both.txt"):
        (root / name).write_text("staged\n", encoding="utf-8")
    _git(root, "add", "staged.txt", "both.txt")
    for name in ("both.txt", "edited.txt"):
        (root / name).write_text("edited\n", encoding="utf-8")
    _git(root, "mv", "old имя.txt", "новое.txt")
    (root / "gone.txt").unlink()
    (root / "script.sh").chmod(0o755)
    (root / "new" / "deep").mkdir(parents=True)
    (root / "new" / "deep" / "file.txt").write_text("new\n", encoding="utf-8")
    git_repository(root / "nested", unborn=True)
    options = ("--untracked-files=all", "--ignore-submodules=dirty", "--no-renames")
    listed = subprocess.run(["git", "status", "--porcelain=v1", "-z", *options], cwd=root, check=True,
                            capture_output=True).stdout.decode("utf-8").split("\0")
    seen = reading.changed_tree(root, deadline=time.monotonic() + BOUND)
    assert seen.unread == {} and sorted(seen.names) == sorted(row[3:] for row in listed if row)
    assert {"новое.txt", "old имя.txt", "fight.txt", "nested/"} <= set(seen.names)
    assert not {"touched.txt", "crlf.txt"} & set(seen.names)


@_needs_closed_folders
@pytest.mark.parametrize("sealed,named", [
    ("sealed", "sealed/"), ("two\nlines", "two\nlines/"), ("закрыто", "закрыто/"), ("deep/bell\a", "deep/"),
    ("bell\a", "")])  # Git writes "bell?": no folder above it is known by name
def test_what_lies_in_a_folder_git_could_not_open_is_nobodys(tmp_path, monkeypatch, sealed, named):
    monkeypatch.setenv("LANGUAGE", "ru")  # the human's own language, in which the message would be another
    monkeypatch.setenv("LC_ALL", "ru_RU.UTF-8")
    project, data = _Project(tmp_path), tmp_path / "data"
    folder = project.root / sealed
    folder.mkdir(parents=True)
    (folder / "by-human.md").write_text("earlier\n", encoding="utf-8")
    folder.chmod(0)
    try:
        git = _start(data, project)["baseline"]["surfaces"][0]["git"]
        assert named in git["dirty_paths"] if named else "bell?" in git["unlisted"]
    finally:
        folder.chmod(0o755)
    found = attribution.attributed_git_candidates(data, "chat", project.root)
    assert found["candidates"] == [], "it was there before the start, only unseen"


def test_a_container_is_told_the_locale_the_service_has_too(tmp_path, monkeypatch):
    """What equals the service's own environment does not cross (``work_domain``), and the container would then write
    the message in a language of its own."""
    from ouroboros import work_domain

    crossed = []
    monkeypatch.setattr(work_domain, "run", lambda cmd, **kwargs: crossed.append(
        work_domain._forwarded(kwargs["env"]).get("LC_ALL")) or subprocess.CompletedProcess(cmd, 0, b"", b""))
    for service in ("C", "POSIX", "ru_RU.UTF-8"):
        monkeypatch.setenv("LC_ALL", service)
        reading.bounded_git(tmp_path, "status", deadline=time.monotonic() + BOUND)
    assert crossed == ["POSIX", "C", "C"]


@_needs_closed_folders
@pytest.mark.parametrize("name", ["plan.md", "two\nlines.md"])
def test_a_tracked_file_whose_metadata_is_refused_is_nobodys(tmp_path, name):
    """A folder that may be listed but not entered: Git skips its tracked files and does not list them as changed."""
    project, data = _Project(tmp_path), tmp_path / "data"
    folder = project.root / "listed"
    folder.mkdir()
    (folder / name).write_text("as committed\n", encoding="utf-8")
    _git(project.root, "add", "listed")
    _git(project.root, "commit", "-qm", "listed", "--", "listed")
    (folder / name).write_text("edited by the human\n", encoding="utf-8")
    folder.chmod(0o600)
    try:
        facts = _start(data, project)["baseline"]["surfaces"][0]["git"]["dirty_fingerprints"]
        assert facts[f"listed/{name}"]["unread"]
    finally:
        folder.chmod(0o755)
    found = attribution.attributed_git_candidates(data, "chat", project.root)
    assert found["candidates"] == [] and f"listed/{name}" in found["unread"]


def test_new_files_below_a_tracked_name_that_became_a_folder_are_the_humans(tmp_path, monkeypatch):
    """It happens between the two questions; the list then leaves that name out with all it holds."""
    project, data = _Project(tmp_path), tmp_path / "data"
    real, swapped = reading._suspects, []

    def then_a_folder(*args, **kwargs):
        found = real(*args, **kwargs)
        if not swapped:
            assert "slide.md" in found[0]
            (project.root / "slide.md").unlink()
            (project.root / "slide.md" / "deep").mkdir(parents=True)
            (project.root / "slide.md" / "deep" / "by-human.md").write_text("earlier\n", encoding="utf-8")
            swapped.append(True)
        return found

    monkeypatch.setattr(reading, "_suspects", then_a_folder)
    [row] = _start(data, project)["baseline"]["surfaces"]
    assert swapped and {"slide.md", "slide.md/deep/by-human.md"} <= set(row["git"]["dirty_paths"])
    assert attribution.attributed_git_candidates(data, "chat", project.root)["candidates"] == []


def test_the_result_reviewers_copy_is_exact_or_refused_in_time(tmp_path, monkeypatch):
    """The exact tree needs every file, a stat-clean one too, so one that gives no answer leaves none. The wave says so
    in time instead of waiting, freezing a tree without that file or freezing again (``review_substrate``)."""
    from ouroboros import review_checking, work_domain
    from supervisor.update_candidate import worktree_snapshot_tree

    project = _Project(tmp_path)
    seat = SimpleNamespace(route="agent_session", session_access="full")

    def freeze(seconds=30.0):
        return _within_bound(review_checking.wave_checking_source, project.root, [seat], data_root=tmp_path / "data",
                             within=seconds)

    refused = freeze()
    assert set(refused) == {"unavailable"} and f"not read in time: {RECORDING}" in refused["unavailable"]
    project.assert_untouched_and_nothing_left()

    # Its date is what its index entry knows: Git reports no change, and only the freeze would open it.
    _git(project.root, "update-index", "-q", "--refresh", RECORDING)
    project.index = project.index_state()
    refused = freeze(10.0)
    assert set(refused) == {"unavailable"} and "timed out" in refused["unavailable"]
    project.assert_untouched_and_nothing_left()

    with monkeypatch.context() as patch:  # evicted: known at once, without opening and so downloading it
        real = work_domain.lstat
        patch.setattr(work_domain, "lstat", lambda path, **kwargs: real(path, **kwargs) if pathlib.Path(path).name != RECORDING
                      else SimpleNamespace(st_flags=reading.SF_DATALESS, st_mode=stat.S_IFREG, st_size=0, st_mtime_ns=0))
        patch.setattr("supervisor.update_candidate.worktree_snapshot_tree", lambda *_a, **_k: pytest.fail("opened"))
        assert f"not read in time: {RECORDING}" in freeze()["unavailable"]

    _git(project.root, "config", "filter.stalled.clean", "cat")
    whole, _ = worktree_snapshot_tree("HEAD", cwd=str(project.root))
    source = freeze()
    assert (source["kind"], source["tree"]) == ("git_tree", whole)


@pytest.mark.parametrize("rule", ["uncommitted", "committed", "info/attributes", "configuration"])
def test_the_reviewers_copy_holds_what_git_would_store_now(tmp_path, rule):
    """A new conversion rule changes what Git stores for a file whose own size and date stand still, and ``git status``
    need not say so. Only reading the file tells, so the bounded freeze reads every one, as the unbounded does."""
    from ouroboros import review_checking
    from supervisor.update_candidate import worktree_snapshot_tree

    root = git_repository(tmp_path / "repo", unborn=True, identity=True)
    (root / "lines.txt").write_bytes(b"one\r\ntwo\r\n")
    _move_date(root / "lines.txt")  # Git opens a file as new as its index in any case
    _git(root, "add", "-A")
    _git(root, "commit", "-qm", "base")
    if rule == "configuration":
        (tmp_path / "attributes").write_text("*.txt text\n", encoding="utf-8")
        _git(root, "config", "core.attributesFile", str(tmp_path / "attributes"))
    else:
        rules = root / (".git/info/attributes" if rule == "info/attributes" else ".gitattributes")
        rules.parent.mkdir(exist_ok=True)
        rules.write_text("*.txt text\n", encoding="utf-8")
    if rule == "committed":
        _git(root, "add", ".gitattributes")
        _git(root, "commit", "-qm", "rule")
    if rule != "uncommitted":
        assert _git(root, "status", "--porcelain") == "", "Git itself reports no change here"
    whole, _ = worktree_snapshot_tree("HEAD", cwd=str(root))
    assert _git(root, "cat-file", "blob", f"{whole}:lines.txt") == "one\ntwo\n"
    source = review_checking.freeze_checking_source(root, data_root=tmp_path / "data", within=30.0)
    assert source["tree"] == whole


def _late_for_the_result(data: pathlib.Path, root: pathlib.Path) -> list[str]:
    """The result could not read ``SECOND`` in time and records that; the gaps it reports."""
    issues, item = [], {**attribution.NOT_READ_ITEM, "path": str(root / SECOND)}
    late = attribution.LiveReads().keep_unread(data, "chat", str(root), {SECOND: item["path"]}, [item], issues)
    assert list(late) == [SECOND]
    return issues


@pytest.mark.parametrize("refusal", ["busy", "full disk", "answer lost"])
def test_a_store_that_refuses_for_a_moment_loses_no_late_file(tmp_path, monkeypatch, refusal):
    from ouroboros.store_connections import StoreBusy, StoreError

    project, data = _Project(tmp_path), tmp_path / "data"
    _git(project.root, "config", "filter.stalled.clean", "cat")
    _start(data, project)
    real, tries = attribution.patch_document, []

    def refusing(*args, **kwargs):
        tries.append(refusal)
        if len(tries) > 2:
            return real(*args, **kwargs)
        if refusal == "answer lost":  # the first write landed, and another look's mark is there before the next try
            real(*args, **kwargs)
            real(data, "chat", lambda row: {**row, "mutation_evidence": {**row["mutation_evidence"], "unread_paths": {
                str(project.root): {**row["mutation_evidence"]["unread_paths"][str(project.root)],
                                    "other.md": {"unread": "no answer in time"}}}}})
            raise OSError(errno.EIO, "the answer to the write was lost")
        raise StoreBusy("the store is busy") if refusal == "busy" else StoreError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(attribution, "patch_document", refusing)
        patch.setattr(attribution, "_SAVE_UNREAD_PAUSE_SEC", 0.01)
        assert _late_for_the_result(data, project.root) == [] and len(tries) == 3
    kept = load_task_result(data, "chat")["mutation_evidence"]["unread_paths"][str(project.root)]
    assert set(kept) == {SECOND, *(["other.md"] if refusal == "answer lost" else [])}
    for name in ("slide.md", SECOND):  # it answers again, with bytes nobody can assign
        (project.root / name).write_text("new\n", encoding="utf-8")
    assert _terminal(data)["candidates"] == ["slide.md"]


def test_a_store_that_never_recovers_is_said_in_time(tmp_path, monkeypatch):
    from ouroboros.store_connections import StoreBusy

    project, data = _Project(tmp_path), tmp_path / "data"
    _start(data, project)
    project.silence_second()

    def busy(*_args, **_kwargs):
        raise StoreBusy("the store is busy")

    monkeypatch.setattr(attribution, "patch_document", busy)
    monkeypatch.setattr(attribution, "_SAVE_UNREAD_SEC", 0.1)
    [issue] = _within_bound(_late_for_the_result, data, project.root)
    assert "could not be recorded" in issue and SECOND in issue and "StoreBusy" in issue
    with pytest.raises(StoreBusy):  # a commit's look hands over no selection without its record
        _within_bound(attribution.attributed_git_candidates, data, "chat", project.root)


@pytest.mark.parametrize("marked", [True, False, "domain"])
def test_an_executors_refusal_before_git_started_is_not_gits_own_no(tmp_path, monkeypatch, marked):
    from ouroboros import work_domain

    project, data, plain = _Project(tmp_path), tmp_path / "data", SimpleNamespace(root=tmp_path / "plain")
    plain.root.mkdir()

    def refused(*_args, **_kwargs):
        if marked == "domain":
            raise work_domain.WorkDomainRefused("folder unavailable; nothing was started")
        exc = RuntimeError("the network of the container could not be checked; nothing was started")
        if marked:
            exc.process_not_started = True
        raise exc

    with monkeypatch.context() as patch:
        patch.setattr(work_domain, "run", refused)
        assert _start(data, plain, "plain") is None, "there is no .git to ask about"
        started = _start(data, project)
    if not marked:
        assert started is None
        return
    [row] = started["baseline"]["surfaces"]
    assert "nothing was started" in row["git"]["unlisted"] and "dirty_paths" not in row["git"]
    (project.root / "slide.md").write_text("the new title\n", encoding="utf-8")
    assert _start(data, project)["baseline"]["surfaces"] == [row], "a Resume takes no start after work was done"

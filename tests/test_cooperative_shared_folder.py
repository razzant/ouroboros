"""A work's cooperative helpers build in ONE folder, and its address is kept on the work's first record.

It used to live in the memory of the process that planned the first wave: a second wave planned by another worker
(after a cold sleep, a restart, or under a Continue) silently went into a new empty folder beside the first one's files.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from ouroboros.task_results import write_task_result
from ouroboros.task_store import read_document
from ouroboros.tools.control_delegation import COOPERATIVE_WORKSPACE, ensure_cooperative_shared_root as shared_root
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._shared import configure_test_subagent

FIRST = "5f0c1d2e3a4b"  # the work's first root
OLD = Path(__file__).parent / "fixtures" / "cooperative_wave_before_kept_address.json"


@pytest.fixture
def place(tmp_path, monkeypatch):
    import ouroboros.safety as safety

    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    for name, value in (("PROJECTS_ROOT", "projects"), ("WORKTREE_ROOT", "copies")):
        monkeypatch.setenv(f"OUROBOROS_SUBAGENT_{name}", str(tmp_path / value))
    monkeypatch.setenv("OUROBOROS_ALLOW_MUTATIVE_SUBAGENTS", "true")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    for name in ("repo", "data"):
        (tmp_path / name).mkdir()
    write_task_result(tmp_path / "data", FIRST, "running", root_task_id=FIRST)
    return tmp_path


def _worker(place, root_id, task_id=""):
    """A worker's own context for this root (or for a flat helper of it): nothing of another worker's memory."""
    return ToolContext(repo_dir=place / "repo", drive_root=place / "data", task_id=task_id or root_id,
                       task_metadata={"root_task_id": root_id})


def _continue(place, root_id, predecessor=FIRST):
    """The two rows an admitted Continue leaves: the claim on the episode that ended, the new root that names it."""
    from ouroboros.owner_continue import binding_sha

    binding = {"predecessor_task_id": predecessor, "successor_task_id": root_id}
    write_task_result(place / "data", predecessor, "failed", root_task_id=predecessor, continued_by={
        "binding": binding, "binding_sha256": binding_sha(binding), "successor_task_id": root_id, "state": "admitted"})
    write_task_result(place / "data", root_id, "running", root_task_id=root_id,
                      metadata={"continuation": {"predecessor_task_id": predecessor, "work_id": FIRST}})


def _folders(place):
    return sorted(path.name for path in (place / "projects").glob("*"))


def test_a_later_wave_finds_the_first_waves_files_through_the_published_tool(place, monkeypatch):
    actor = configure_test_subagent(monkeypatch)

    def wave(root_id):
        registry = ToolRegistry(repo_dir=place / "repo", drive_root=place / "data")
        registry.set_context(_worker(place, root_id))
        result = registry.execute_result("schedule_subagent", {
            "subagent_id": actor, "objective": "Build the page", "expected_output": "The page",
            "write_surface": "external_workspace"})
        assert result.status == "ok", result.text
        return Path(registry._ctx.pending_events[-1]["task_constraint"]["write_root"])

    built = wave(FIRST)
    (built / "index.html").write_text("first wave", encoding="utf-8")
    assert (wave(FIRST) / "index.html").read_text(encoding="utf-8") == "first wave"
    _continue(place, "continued-root")
    assert wave("continued-root") == built and _folders(place) == [built.name]
    write_task_result(place / "data", FIRST + "-other", "running", root_task_id=FIRST + "-other")
    assert wave(FIRST + "-other") != built, "another work with the same first letters builds in its own folder"


def test_helpers_of_one_response_share_the_first_ones_folder(place, monkeypatch):
    """``schedule_subagent`` calls of one response run at once: one folder is made, none is made to be removed."""
    from concurrent.futures import ThreadPoolExecutor

    from ouroboros import genesis_project
    from ouroboros.tools.control_delegation import resolve_cooperative_write_root

    mint, minted = genesis_project.provision_genesis_project, []
    monkeypatch.setattr(genesis_project, "provision_genesis_project", lambda **kwargs: minted.append(1) or mint(**kwargs))
    with ThreadPoolExecutor(4) as pool:
        answers = {pool.submit(resolve_cooperative_write_root, _worker(place, FIRST), "external_workspace", "", "",
                               {"root_task_id": FIRST}) for _ in range(4)}
    [root] = {answer.result()[0] for answer in answers}
    assert _folders(place) == [Path(root).name] and len(minted) == 1


def test_two_workers_at_once_keep_one_folder_and_remove_the_unused_one(place, monkeypatch):
    from ouroboros import genesis_project

    mint, rival = genesis_project.provision_genesis_project, []

    def overtaken(**kwargs):
        ours = mint(**kwargs)
        if not rival:  # while ours is not kept yet, a flat helper of the same work schedules its own
            rival.append("")
            rival[0] = shared_root(_worker(place, FIRST, "helper"), FIRST)
        return ours

    monkeypatch.setattr(genesis_project, "provision_genesis_project", overtaken)
    assert shared_root(_worker(place, FIRST), FIRST) == rival[0]
    assert _folders(place) == [Path(rival[0]).name]


def test_a_missing_folder_is_named_and_nothing_empty_takes_its_place(place):
    built = shared_root(_worker(place, FIRST), FIRST)
    shutil.move(built, place / "moved")
    refused = shared_root(_worker(place, FIRST), FIRST)
    assert refused.startswith("⚠️ COOP_WORKSPACE_ERROR") and built in refused and "write_root" in refused
    assert _folders(place) == []
    shutil.move(place / "moved", built)
    assert shared_root(_worker(place, FIRST), FIRST) == built


def test_an_unreadable_record_mints_no_second_folder(place, monkeypatch):
    from ouroboros import task_store

    built = shared_root(_worker(place, FIRST), FIRST)

    def broken(*_args):
        raise OSError("fixture: the store cannot be read")

    with monkeypatch.context() as failing:
        failing.setattr(task_store, "read_document", broken)
        refused = shared_root(_worker(place, FIRST), FIRST)
    assert refused.startswith("⚠️ COOP_WORKSPACE_ERROR") and "cannot be read" in refused
    assert "ask again" in refused  # the folder stands: naming another one is the split itself
    assert _folders(place) == [Path(built).name]


def test_an_episode_that_cannot_be_read_mints_no_second_folder(place):
    """A work begun before addresses were kept: the lost episode may be the one whose helpers had the folder."""
    write_task_result(place / "data", "third-root", "running", root_task_id="third-root",
                      metadata={"continuation": {"predecessor_task_id": "lost-root", "work_id": FIRST}})
    refused = shared_root(_worker(place, "third-root"), "third-root")
    assert refused.startswith("⚠️ COOP_WORKSPACE_ERROR") and "write_root" in refused and _folders(place) == []


@pytest.mark.parametrize("episode,found", [(FIRST, 1), (FIRST, 2), ("middle-root", 1), ("release-123-candidate", 1)])
def test_a_work_begun_before_addresses_were_kept_keeps_its_folder(place, monkeypatch, episode, found):
    """The two rows as the version before this one stored them: only the helper's own grant names the folder,
    whichever episode of the work had scheduled it. A folder's name drops the hyphen a cut id ends with."""
    from ouroboros.project_facts import project_folder_basename
    from supervisor import continuation_admission

    saved = json.loads(OLD.read_text(encoding="utf-8"))
    old = json.loads(json.dumps(saved).replace(saved["tmp"], place.as_posix()).replace(FIRST, episode))
    helper, folder = old["helper"], place / "projects" / project_folder_basename(f"coop_{episode[:12]}")
    if episode != FIRST:
        _continue(place, episode)
    write_task_result(place / "data", episode, "running", **{k: v for k, v in old["root"].items()
                                                           if k not in ("task_id", "status")})
    second = folder.with_name(folder.name + "_1")
    for number, root in enumerate([folder, second][:found]):
        root.mkdir(parents=True)
        for args in (["init", "--quiet"], ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit",
                                           "--quiet", "--allow-empty", "-m", "genesis: empty project"]):
            subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)
        row = {**helper, "task_constraint": {**helper["task_constraint"], "write_root": str(root)}}
        write_task_result(place / "data", f"helper-{number}", "completed",
                          **{k: v for k, v in row.items() if k not in ("task_id", "status")})
    assert COOPERATIVE_WORKSPACE not in read_document(place / "data", FIRST)
    _continue(place, "continued-root", episode)

    def broken(*_args):
        raise OSError("fixture: the store is busy")

    if (episode, found) == (FIRST, 1):  # an episode nobody could read may name another folder: used, not kept for good
        with monkeypatch.context() as failing:
            failing.setattr(continuation_admission, "_stored_result", broken)
            assert shared_root(_worker(place, "continued-root"), "continued-root") == str(folder)
        assert COOPERATIVE_WORKSPACE not in read_document(place / "data", FIRST)
    answer = shared_root(_worker(place, "continued-root"), "continued-root")
    if found == 1:
        assert answer == str(folder) == read_document(place / "data", FIRST)[COOPERATIVE_WORKSPACE]
    else:  # the bug had already split this work: which folder goes on is the mind's choice
        assert answer.startswith("⚠️ COOP_WORKSPACE_ERROR") and str(folder) in answer and str(second) in answer
    assert _folders(place) == [folder.name, second.name][:found]

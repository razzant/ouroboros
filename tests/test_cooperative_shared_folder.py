"""A work's cooperative helpers build in ONE folder, and its address is kept on the work's first record.

It used to live in the memory of the process that planned the first wave: a second wave planned by another worker
(after a cold sleep, a restart, or under a Continue) silently went into a new empty folder beside the first one's files.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from ouroboros.task_results import write_task_result
from ouroboros.tools.control_delegation import ensure_cooperative_shared_root as shared_root
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests._shared import configure_test_subagent

FIRST = "5f0c1d2e3a4b"  # the work's first root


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

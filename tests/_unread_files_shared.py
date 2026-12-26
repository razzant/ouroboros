"""The host's start and end of a task over a work tree, within the time bound, as the unread-file tests drive them."""
from __future__ import annotations

import pathlib
import time

from ouroboros import mutation_attribution as attribution
from ouroboros import tree_reading as reading
from ouroboros.task_results import load_task_result, write_task_result
from tests import _contributor_packet_shared as shared
from tests.review_pool_rosters import set_review_pool

# One or two whole budgets and an overloaded computer: far below the 300 s that waiting for the filter would take.
BOUND = 3 * reading.OBSERVE_SEC


def _start(data: pathlib.Path, project, task_id: str = "chat", **task) -> dict:
    """The host's own start of a conversation in a Project room, as at a Resume too. ``project`` has a ``root``."""
    system = data.parent / "system"
    system.mkdir(exist_ok=True)
    if not load_task_result(data, task_id):
        write_task_result(data, task_id, "running")
    return attribution.capture_root_baseline(data, {"id": task_id, **task}, system_repo=system, workspace=project.root,
                                             conversation=True)


def _within_bound(call, *args, **kwargs):
    began = time.monotonic()
    result = call(*args, **kwargs)
    took = time.monotonic() - began
    assert took < BOUND, f"{getattr(call, '__name__', call)} took {took:.1f}s"
    return result


def _terminal(data: pathlib.Path, task_id: str = "chat") -> dict:
    [row] = _within_bound(attribution.record_terminal_mutation_candidates, data, task_id)[
        "terminal_candidate_snapshot"]["surfaces"]
    return row


def _host(tmp_path: pathlib.Path, monkeypatch, root: pathlib.Path, task_id: str = "chat"):
    """The installed body and its data beside a Project, with a review pool and Required result reviews."""
    from ouroboros.tools.registry import ToolContext

    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path))
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "required")
    set_review_pool(monkeypatch, shared.golden_pool())
    system, data = pathlib.Path(shared.init_installed_body(tmp_path / "ouroboros")["repo"]), tmp_path / "ouroboros" / "data"
    for name in ("logs", "locks", "state"):
        (data / name).mkdir(parents=True)
    return ToolContext(repo_dir=system, system_repo_dir=system, drive_root=data, workspace_root=root,
                       workspace_mode="external", task_id=task_id)

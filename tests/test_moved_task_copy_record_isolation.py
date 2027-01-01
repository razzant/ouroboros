"""#7037: An unreadable private-copy record must not queue an unrelated moved task after Resume.

The per-copy registry documents that an unreadable record affects only the copy it names
(``subagent_worktrees.SubagentWorktreeRegistryCorrupt``: "One file per copy: every other copy is unaffected").
The moved-task dispatch path broke that isolation: the chooser establishes a moved row's own resource with the
candidate lookup's strict scan of the WHOLE registry (``project_placement.keeps_own_resource`` ->
``body_candidate.find(..., strict=True)``), so a parse error in one helper's record raised for every moved task —
the chooser deferred the row ("Own resource of moved … unreadable; it waits until it reads") and repeating Resume
could never fix the lookup. The strict lookup now reads every record: a readable match for the owner answers
regardless of other copies' damage, and only the owner's own unknown answer (no readable match, damage present)
raises — the chooser holds that row with a said reason instead of switching it to the Project folder.
"""

from __future__ import annotations

import json
import logging

import pytest

from ouroboros import body_candidate, subagent_worktrees as sw
from ouroboros.project_placement import move_task_to_project, placement_basis
from ouroboros.projects_registry import create_project
from supervisor import workers

from tests._project_conversion_shared import admit_main
from tests.test_swarm_host_admission import host  # noqa: F401  (pytest fixture export)
from tests.worker_pool_support import worker

ORIGIN = {"absent": "mid_task_no_origin"}
MALFORMED = b"{not json"


def _events(data):
    path = data / "logs" / "events.jsonl"
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reported(data, record):
    return [row for row in _events(data) if row.get("type") == "private_copy_record_unreadable"
            and row.get("record") == str(record)]


def _said(caplog, task_id):
    return [record.levelno for record in caplog.records if f"Own resource of moved {task_id}" in record.getMessage()]


def test_a_strict_candidate_lookup_answers_when_only_another_copy_is_unreadable(tmp_path):
    """The registry half: the strict scan reads every record. A readable match answers regardless of another copy's
    damage (of any kind); only the owner's own unknown answer raises, and a registry without damage answers "none"
    again."""
    data = tmp_path / "data"
    mine, theirs, helper = (tmp_path / name for name in ("mine", "theirs", "helper-copy"))
    for folder in (mine, theirs, helper):
        folder.mkdir()
    sw._put_record({"kind": body_candidate.KIND, "path": str(mine), "task_id": "one", "branch": "candidate/one"},
                   data_dir=data)
    sw._put_record({"kind": body_candidate.KIND, "path": str(theirs), "task_id": "two",
                    "branch": "candidate/two"}, data_dir=data)
    sw._put_record({"kind": "delegated_exec", "path": str(helper), "task_id": "helper-x"}, data_dir=data)
    broken = sw._record_file(str(theirs), data)
    broken.write_bytes(MALFORMED)
    helper_broken = sw._record_file(str(helper), data)
    helper_broken.write_bytes(MALFORMED)

    assert body_candidate.find("one", data, strict=True)["task_id"] == "one", "the readable match answers anyway"
    assert body_candidate.find("one", data)["task_id"] == "one"
    with pytest.raises(sw.SubagentWorktreeRegistryCorrupt):
        body_candidate.find("two", data, strict=True)  # the unreadable record IS this owner's own
    with pytest.raises(sw.SubagentWorktreeRegistryCorrupt):
        body_candidate.find("nobody", data, strict=True)  # no readable match: ownership stays unknown, never "none"
    assert body_candidate.find("nobody", data) is None, "the soft read skips the damage, as it always did"
    assert (broken.read_bytes(), helper_broken.read_bytes()) == (MALFORMED, MALFORMED)
    assert theirs.is_dir() and helper.is_dir(), "the bytes and the copies they name are kept"
    assert _reported(data, broken) and _reported(data, helper_broken), "each damage is disclosed once per file state"

    broken.write_text(json.dumps({"kind": body_candidate.KIND, "path": str(theirs), "task_id": "two",
                                  "branch": "candidate/two"}), encoding="utf-8")
    assert body_candidate.find("two", data, strict=True)["task_id"] == "two"
    with pytest.raises(sw.SubagentWorktreeRegistryCorrupt):
        body_candidate.find("nobody", data, strict=True)  # the other copy's damage still keeps the answer unknown
    helper_broken.write_text(json.dumps({"kind": "delegated_exec", "path": str(helper), "task_id": "helper-x"}),
                             encoding="utf-8")
    assert body_candidate.find("nobody", data, strict=True) is None, "no damage and no match: none"


def test_an_unreadable_unrelated_record_never_leaves_the_moved_task_queued(host, tmp_path, monkeypatch):
    """#7037's dispatch half, as reported: a moved task with a valid body candidate — queued after its accepted
    Resume — must launch exactly once on its own candidate when a KNOWN UNRELATED helper's record is unreadable.
    The unreadable file, its worktree and the damage report all stay, and the task's own record is never touched."""
    data, room_folder = host.root, tmp_path / "destination"
    room_folder.mkdir()
    candidate, helper = tmp_path / "candidate", tmp_path / "helper-copy"
    candidate.mkdir()
    helper.mkdir()
    create_project(data, "room", working_dir=str(room_folder))
    task = admit_main(host, tid="one")
    before = dict(task)
    sw._put_record({"kind": body_candidate.KIND, "path": str(candidate), "task_id": "one",
                    "branch": "candidate/one"}, data_dir=data)  # the moved work's own valid candidate
    sw._put_record({"kind": "delegated_exec", "path": str(helper), "task_id": "helper-x"}, data_dir=data)
    broken = sw._record_file(str(helper), data)
    broken.write_bytes(MALFORMED)  # an unrelated helper's record, unreadable before dispatch
    move_task_to_project(data, "one", "room", origin=ORIGIN, basis=placement_basis(data, "one", "room"),
                         running=workers.RUNNING, pending=host.pending)
    sent = worker(host, monkeypatch)
    for _ in range(3):  # more than one pass: the first look refreshes the row, the next dispatches it, none re-sends
        workers.assign_tasks()
    assert [row["id"] for row in sent] == ["one"], "exactly one launch, on its own candidate, across the passes"
    assert sent[0].get("workspace_root", "") == before.get("workspace_root", ""), "it keeps its own resource"
    assert sent[0].get("workspace_root", "") != str(room_folder), "never switched to the Project folder"
    assert sent[0]["project_id"] == "room"
    assert broken.read_bytes() == MALFORMED and helper.is_dir(), "the unreadable record and its worktree are kept"
    assert candidate.is_dir() and sw._record_at(str(candidate), data)["task_id"] == "one", "its own record is intact"
    assert _reported(data, broken), "the damage is reported"


def test_an_unreadable_record_of_the_moves_own_candidate_holds_the_row_said(host, tmp_path, monkeypatch, caplog):
    """The task's OWN candidate record unreadable: ownership cannot be established, so the row holds with a said
    reason — it never launches on an unknown candidate, and never silently waits nor switches to the Project folder."""
    data, room_folder = host.root, tmp_path / "destination"
    room_folder.mkdir()
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    create_project(data, "room", working_dir=str(room_folder))
    task = admit_main(host, tid="one")
    before = dict(task)
    sw._put_record({"kind": body_candidate.KIND, "path": str(candidate), "task_id": "one",
                    "branch": "candidate/one"}, data_dir=data)
    broken = sw._record_file(str(candidate), data)
    broken.write_bytes(MALFORMED)
    move_task_to_project(data, "one", "room", origin=ORIGIN, basis=placement_basis(data, "one", "room"),
                         running=workers.RUNNING, pending=host.pending)
    sent = worker(host, monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="supervisor.dispatch_choice"):
        workers.assign_tasks()
        workers.assign_tasks()
    assert sent == [], "the row holds instead of launching on a candidate it cannot read"
    assert any(row is task for row in host.pending), "it keeps its place in the queue"
    assert task.get("workspace_root", "") == before.get("workspace_root", ""), "and never moves to the Project folder"
    said = _said(caplog, "one")
    assert said and said[0] == logging.WARNING and said.count(logging.WARNING) == 1, \
        "the hold says why once a move at warning level, as the chooser has always said it"
    assert broken.read_bytes() == MALFORMED and candidate.is_dir() and _reported(data, broken)


@pytest.mark.parametrize("transferred", ["unreadable", "readable"], ids=["unreadable", "readable"])
def test_a_transferred_candidate_holds_its_successor_only_while_its_record_is_unreadable(host, tmp_path, monkeypatch,
                                                                                         caplog, transferred):
    """A candidate transferred to a successor keeps binding the successor (its record names the successor now):
    readable, the successor launches on it; unreadable, ownership cannot be established and the row holds said,
    never switching to the Project folder."""
    data, room_folder = host.root, tmp_path / "destination"
    room_folder.mkdir()
    candidate = tmp_path / "candidate"
    candidate.mkdir()
    create_project(data, "room", working_dir=str(room_folder))
    task = admit_main(host, tid="succ-1")
    task["predecessor_authority_source"] = {"kind": "task_result", "task_id": "pred-1", "tool": "get_task_result",
                                            "arguments": {"task_id": "pred-1"}}
    sw._put_record({"kind": body_candidate.KIND, "path": str(candidate), "task_id": "succ-1",
                    "owners": ["pred-1", "succ-1"], "branch": "candidate/succ-1"}, data_dir=data)
    broken = sw._record_file(str(candidate), data)
    if transferred == "unreadable":
        broken.write_bytes(MALFORMED)
    move_task_to_project(data, "succ-1", "room", origin=ORIGIN, basis=placement_basis(data, "succ-1", "room"),
                         running=workers.RUNNING, pending=host.pending)
    sent = worker(host, monkeypatch)
    with caplog.at_level(logging.DEBUG, logger="supervisor.dispatch_choice"):
        workers.assign_tasks()
        workers.assign_tasks()
    if transferred == "unreadable":
        assert sent == [] and any(row is task for row in host.pending), "the row holds, it does not launch blind"
        assert task.get("workspace_root", "") != str(room_folder), "and never switches to the Project folder"
        said = _said(caplog, "succ-1")
        assert said and said[0] == logging.WARNING and said.count(logging.WARNING) == 1
        assert broken.read_bytes() == MALFORMED and _reported(data, broken)
    else:
        assert [row["id"] for row in sent] == ["succ-1"], "the transfer itself never breaks the binding"
        assert sent[0].get("workspace_root", "") != str(room_folder), "it launches on the candidate it inherited"
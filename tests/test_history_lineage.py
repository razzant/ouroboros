"""The newest page knows every helper of its tasks, also one whose rows all lie below it.

The page keeps the newest 300 rows about helpers, so a few talkative ones pushed the silent and the ended ones out: after
a reload a task with 53 helpers showed 5. ``gateway/history_lineage.py`` gives each of the others one evidence row from
the stored lineage and ``window.teams`` names every team whole.
"""

from __future__ import annotations

import json
from pathlib import Path

from ouroboros import store, task_reads, task_store
from ouroboros.gateway import history
from ouroboros.gateway.contracts import ChatOutbound
from ouroboros.gateway.history_contracts import ChatHistoryMessage
from ouroboros.task_results import write_task_result
from ouroboros.task_store import patch_document
from tests._store_shared import seed_result
from tests.test_chat_history_paging import isolated_runtime, request, write  # noqa: F401

FIXTURE = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "outcome_phase_parity.json"
CHATTY = 5


def _at(second, minute=0):
    return f"2026-12-25T10:{minute:02d}:{second:02d}Z"


def _said(task_id, text, second=0, **extra):
    return {"ts": _at(second % 60, 1 + second // 60), "chat_id": 1, "task_id": task_id, "content": text, "narration": True, **extra}


def _helper(root, task_id, *, parent="work", tree="work", status="running", own_store=False, **fields):
    """A helper's stored row in the main store; ``own_store``: the store of its own drive too, as every scheduled one has."""
    stored = {"task_id": task_id, "status": status, "chat_id": 1, "delegation_role": "subagent", "parent_task_id": parent,
              "root_task_id": tree, "subagent_role": f"Check {task_id}", "model": "claude-test",
              "executor_route": "claude", "task_attempt": 1, **fields}
    if own_store:
        drive = root / "drives" / task_id
        seed_result(drive, task_id, stored)
        stored["child_drive_root"] = str(drive)
    seed_result(root, task_id, stored)
    return task_id


def _team(root, quiet, own_store=False, **fields):
    """A working task whose first helpers fill the page's rows about helpers while ``quiet`` others said nothing there."""
    seed_result(root, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    names = [_helper(root, f"kid-{index:03d}", own_store=own_store, created_at=_at(index % 60, index // 60),
                     **(fields if index >= CHATTY else {})) for index in range(CHATTY + quiet)]
    lineage = {"delegation_role": "subagent", "parent_task_id": "work", "root_task_id": "work", "subagent_event": "progress"}
    write(root / "logs" / "progress.jsonl",
          [_said(names[index % CHATTY], f"Run {index}", index, **lineage) for index in range(320)] + [_said("work", "Waiting", 330)])
    return names


def _by_helper(page):
    """Each helper's rows on the page, by its id."""
    rows = {}
    for row in page["messages"]:
        if row.get("delegation_role") == "subagent":
            rows.setdefault(row["task_id"], []).append(row)
    return rows


def _opens(monkeypatch, root, **params):
    """How many store transactions one newest page takes, with every memo of the process warm."""
    request(root, **params)
    count, made = [], store.Txn.__init__
    with monkeypatch.context() as patch:
        patch.setattr(store.Txn, "__init__", lambda self, *args, **kwargs: count.append(1) or made(self, *args, **kwargs))
        assert request(root, **params)[0] == 200
    return len(count)


def _without_the_quiet(patch):
    patch.setattr(history, "quiet_helpers", lambda *_args: ([], {}))


def test_after_a_reload_every_helper_is_on_the_page_and_its_team_whole(tmp_path):
    names = _team(tmp_path, 48, last_line="Reading the queue", last_line_at=_at(30, 5))
    status, page = request(tmp_path)
    rows = _by_helper(page)
    assert status == 200 and set(rows) == set(names), "48 of 53 helpers had no row at all"
    assert page["window"]["teams"] == {"work": names}
    quiet = {task_id: found for task_id, found in rows.items() if task_id in names[CHATTY:]}
    assert all(len(found) == 1 for found in quiet.values()), "one row each"
    assert quiet[names[-1]][0] == {
        "task_id": names[-1], "ts": "", "role": "system", "system_type": "task_evidence", "text": "", "is_progress": False,
        "narration": False, "delegation_role": "subagent", "subagent_task_id": names[-1], "parent_task_id": "work",
        "root_task_id": "work", "subagent_role": f"Check {names[-1]}", "model": "claude-test", "executor_route": "claude",
        "task_attempt": 1, "last_line": "Reading the queue", "last_line_at": _at(30, 5), "task_phase": "unfinished"}


def test_a_helper_whose_only_row_is_its_skill_review_still_has_a_card(tmp_path):
    """The review stands on the card of the task it was asked for: it names the helper and draws nothing of it."""
    names = _team(tmp_path, 1)
    write(tmp_path / "logs" / "chat.jsonl", [{"ts": _at(30, 6), "chat_id": 1, "direction": "system", "type": "skill_review", "text": "review",
          "task_id": names[-1], "root_task_id": "work", "presentation_owner_task_id": "work", "group_id": "task:work:alpha", "skill": "alpha", "job_id": "job-1"}])
    page = request(tmp_path)[1]
    [review] = [row for row in page["messages"] if row.get("review_group")]
    assert (review["task_id"], review["presentation_owner_task_id"]) == (names[-1], "work")
    assert set(_by_helper(page)) == set(names) == set(page["window"]["teams"]["work"])


def test_the_missing_helpers_cost_two_reads_however_many_they_are(tmp_path, monkeypatch):
    """Each has a store of its own, and the page opens none of them."""
    monkeypatch.setattr(task_reads, "_STAMP_GRAIN_SEC", 0)  # a child store written this moment counts as settled
    costs = {}
    for quiet in (2, 48):
        root = tmp_path / str(quiet)
        names = _team(root, quiet, own_store=True)
        with monkeypatch.context() as patch:
            _without_the_quiet(patch)
            before = _opens(monkeypatch, root)
        costs[quiet] = _opens(monkeypatch, root) - before
        assert set(_by_helper(request(root)[1])) == set(names)
    assert costs == {2: 2, 48: 2}, "the typed lineage and one batch of views"


def test_the_added_rows_stay_out_of_the_cursor_and_of_what_arrives_after(tmp_path, monkeypatch):
    """A quiet helper named in the cursor would refuse the next read when it ends, and send the whole page again."""
    names = _team(tmp_path, 48)
    status, page = request(tmp_path)
    assert status == 200 and set(_by_helper(page)) == set(names)
    with monkeypatch.context() as patch:
        _without_the_quiet(patch)
        assert request(tmp_path)[1]["after_cursor"] == page["after_cursor"], "byte for byte the same"
    write_task_result(tmp_path, names[-1], "completed", result="Three requests can be closed.")
    status, arrived = request(tmp_path, cursor=page["after_cursor"])
    assert status == 200 and arrived["messages"] == [] and "teams" not in arrived["window"], arrived
    [ended] = _by_helper(request(tmp_path)[1])[names[-1]]
    assert (ended["task_terminal_status"], ended["outcome_phase"], ended["outcome_final"]) == ("completed", "done", True)


def test_only_the_newest_page_brings_them(tmp_path):
    """An older page and one read around a row hold the rows that were written there, and say nothing of teams."""
    names = _team(tmp_path, 3)
    write(tmp_path / "logs" / "chat.jsonl", [{"ts": _at(index), "chat_id": 1, "direction": "in", "text": f"Message {index}"}
                                             for index in range(5)])
    page = request(tmp_path, n_human="2")[1]
    assert set(_by_helper(page)) == set(names) and page["window"]["teams"] == {"work": names} and page["next_cursor"]
    [message] = [row for row in page["messages"] if row["text"] == "Message 4"]
    for params in ({"cursor": page["next_cursor"]}, {"around": message["row_address"]}):
        status, other = request(tmp_path, **params)
        assert status == 200 and any(row["text"].startswith("Message") for row in other["messages"])
        assert "teams" not in other["window"] and not set(_by_helper(other)) & set(names[CHATTY:])


def test_a_working_task_whose_rows_all_lie_below_the_page_brings_its_helpers(tmp_path, monkeypatch):
    from supervisor import queue

    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    _helper(tmp_path, "kid")
    monkeypatch.setattr(queue, "RUNNING", {"work": {"attempt": 1, "started_at": 100.0, "task": {
        "id": "work", "root_task_id": "work", "chat_id": 1, "type": "task", "delegation_role": "root"}}})
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Handed out one check")])
    write(tmp_path / "logs" / "chat.jsonl", [{"ts": _at(1, 30), "chat_id": 1, "direction": "in", "text": "How is it going?"}])
    page = request(tmp_path, n_progress="0")[1]
    assert not [row for row in page["messages"] if row["text"] == "Handed out one check"]
    assert set(_by_helper(page)) == {"kid"} and page["window"]["teams"] == {"work": ["kid"]}


def _endings():
    from ouroboros.project_dialogue import outcome_phase
    from ouroboros.task_status import FINAL_STATUSES

    for index, case in enumerate(json.loads(FIXTURE.read_text(encoding="utf-8"))["cases"]):
        record = {key: value for key, value in case["record"].items() if key != "task_id"}
        if record.get("status") in FINAL_STATUSES - {"rejected_duplicate"} and outcome_phase(record, {}) != "working":
            yield index, case["name"], {**record, "delegation_admission": {"status": "accepted"}}


def test_a_quiet_ending_wears_the_word_a_full_row_gives(tmp_path):
    """The page reads the word of a card from the row's facts, so for anything but a plain Done the short row carries the
    ones that decide it: without them a result its reviewers refused read Done after a reload. The last words of one that
    stopped or failed tell where; of one that is done they are not the report, which can say the opposite."""
    cases, spoken = list(_endings()), []
    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    for index, _name, record in cases:
        for voice in ("quiet", "heard"):
            _helper(tmp_path, f"{voice}-{index}", **{"last_line": "I already sent it.", "last_line_at": _at(30, 5), **record})
        spoken.append(_said(f"heard-{index}", "Working", index, delegation_role="subagent", parent_task_id="work",
                            root_task_id="work", subagent_event="progress"))
    write(tmp_path / "logs" / "progress.jsonl", [*spoken, _said("work", "Waiting", len(cases))])
    rows = _by_helper(request(tmp_path)[1])
    assert len(cases) > 200 and {"error", "cancelled", "warn", "done"} == {
        rows[f"quiet-{index}"][0]["outcome_phase"] for index, *_rest in cases}
    for index, name, _record in cases:
        [quiet], [heard] = rows[f"quiet-{index}"], rows[f"heard-{index}"]
        plain = (heard["task_terminal_status"], heard["outcome_phase"]) == ("completed", "done")
        facts = ("task_terminal_status", "outcome_phase", "outcome_final", "reason_code", "cancel_origin",
                 *(() if plain else ("outcome_axes", "terminal_origin", "finalization_recovery", "delegated_runs_unreconciled")))
        assert {key: quiet.get(key) or None for key in facts} == {key: heard.get(key) or None for key in facts}, name
        assert not plain or "outcome_axes" not in quiet, "a plain Done needs no more than its status"
        assert ("last_line" in quiet) == (quiet["outcome_phase"] in ("error", "cancelled")), name
        assert quiet.keys() <= ChatHistoryMessage.__annotations__.keys() | ChatOutbound.__annotations__.keys(), "a client was told of each"


def test_an_ending_the_main_store_does_not_hold_is_never_done(tmp_path, monkeypatch):
    _team(tmp_path, 0)
    _helper(tmp_path, "waiting", status="scheduled", created_at=_at(1, 9))
    _helper(tmp_path, "copied-late", own_store=True, created_at=_at(2, 9))  # it ended in its own store alone
    patch_document(tmp_path / "drives" / "copied-late", "copied-late", lambda held: {**held, "status": "completed", "result": "Done"})
    _helper(tmp_path, "damaged", status="completed", created_at=_at(3, 9))
    fetch = task_store.display_documents
    monkeypatch.setattr(task_store, "display_documents", lambda root, ids, versions=None: {
        task_id: "{" if task_id == "damaged" else text for task_id, text in fetch(root, ids, versions).items()})
    status, page = request(tmp_path)
    rows = _by_helper(page)
    assert status == 200 and set(rows) >= {"waiting", "copied-late", "damaged"}
    for task_id in ("waiting", "copied-late", "damaged"):
        [row] = rows[task_id]
        assert row["task_phase"] == "unfinished" and not {"task_terminal_status", "outcome_phase", "outcome_final"} & row.keys()
        assert row["parent_task_id"] == "work", "it still stands on its task's card"


def test_a_read_that_fails_leaves_a_partial_page_never_an_error(tmp_path, monkeypatch, caplog):
    """A busy store passes by itself; any other failure would leave every newest page partial, so the log says it."""
    from ouroboros.gateway import history_lineage

    _team(tmp_path, 3)
    whole = request(tmp_path)[1]
    for name, failure, warned in (("task_facts", store.StoreBusy("not now"), False), ("_row", ValueError("a row no rule reads"), True)):
        def fail(*_args, _failure=failure, **_kwargs):
            raise _failure

        caplog.clear()
        with monkeypatch.context() as patch:
            patch.setattr(history_lineage, name, fail)
            status, page = request(tmp_path)
        assert status == 200 and "teams" not in page["window"], "no list of teams rather than an empty one"
        assert "progress_projection_failed" in page["window"]["truncated_by"] and "after_cursor" not in page
        assert page["messages"] == whole["messages"][:len(page["messages"])] and page["messages"]
        assert any(entry.name == history_lineage.__name__ and entry.levelname == "WARNING" for entry in caplog.records) is warned


def test_quiet_helpers_of_a_legacy_tree_do_not_join_its_prefix(tmp_path):
    tree = "tree\x00old"
    seed_result(tmp_path, "lead", {"task_id": "lead", "status": "running", "chat_id": 1, "root_task_id": tree})
    _helper(tmp_path, "helper", parent="lead", tree=tree)
    _helper(tmp_path, "prefix", parent="lead", tree="tree")
    write(tmp_path / "logs" / "progress.jsonl", [_said("lead", "Looking")])
    status, page = request(tmp_path)
    assert status == 200 and page["window"]["teams"] == {"lead": ["helper"]}, page


def test_a_team_stands_in_the_order_it_was_created_whatever_started_or_ended_since(tmp_path):
    """A start copies the helper's own row time over the first one, so by the stored time those still waiting came first."""
    lineage = {"delegation_role": "subagent", "parent_task_id": "work", "root_task_id": "work", "chat_id": 1}
    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Handed out three checks")])
    for index, name in enumerate(("zebra", "mole", "ant")):
        write_task_result(tmp_path, name, "requested", created_at=_at(index), **lineage)
        write_task_result(tmp_path, name, "scheduled", delegation_admission={"status": "accepted"}, **lineage)
    for name, start in (("zebra", "2100-01-01T00:00:00+00:00"), ("mole", "2100-01-01T00:00:01+00:00")):
        write_task_result(tmp_path, name, "running", ts=start, started_at=start, task_attempt=1)
    write_task_result(tmp_path, "zebra", "completed", result="Closed two.")
    stored = task_store.task_facts(tmp_path)
    assert stored["ant"]["ts"] < stored["zebra"]["ts"] < stored["mole"]["ts"], "by its time the last one created stood first"
    status, page = request(tmp_path)
    assert status == 200 and page["window"]["teams"] == {"work": ["zebra", "mole", "ant"]}
    assert [row["task_id"] for row in page["messages"] if row.get("system_type") == "task_evidence"] == ["zebra", "mole", "ant"]


def test_only_an_admitted_helper_stands_on_the_card(tmp_path):
    """A refusal is a line of its parent's card, a request the supervisor has not taken is nothing yet, and a duplicate
    is an answer about another helper."""
    _team(tmp_path, 0)
    refused = {"status": "failed", "task_attempt": None}
    _helper(tmp_path, "refused", delegation_admission={"status": "rejected"}, **refused)
    _helper(tmp_path, "malformed", reason_code="invalid_request", **refused)
    _helper(tmp_path, "asked", status="requested", task_attempt=None)
    _helper(tmp_path, "twin", status="rejected_duplicate")
    _helper(tmp_path, "never-ran", delegation_admission={"status": "accepted"}, reason_code="workspace_unavailable", **refused)
    _helper(tmp_path, "older", status="failed", reason_code="provider_unavailable")  # ran before admissions were recorded
    rows = _by_helper(request(tmp_path)[1])
    assert set(rows) - {f"kid-{index:03d}" for index in range(CHATTY)} == {"never-ran", "older"}
    assert {rows[name][0]["outcome_phase"] for name in ("never-ran", "older")} == {"cancelled"}, "Stopped with its cause"


def test_a_helper_comes_only_under_a_card_the_page_holds(tmp_path):
    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    seed_result(tmp_path, "second", {"task_id": "second", "status": "completed", "chat_id": 1, "root_task_id": "second"})
    seed_result(tmp_path, "below", {"task_id": "below", "status": "running", "chat_id": 1, "root_task_id": "below"})
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Handed out"), _said("second", "Handed out too", 1)])
    write(tmp_path / "logs" / "chat.jsonl", [  # it names its task, and is no row of that task's card
        {"ts": _at(2, 1), "chat_id": 1, "direction": "system", "type": "cancel_receipt", "task_id": "below", "text": "Stopped"}])
    _helper(tmp_path, "lead", created_at=_at(1))
    _helper(tmp_path, "under-lead", parent="lead", created_at=_at(2))
    _helper(tmp_path, "lost-lead-kid", parent="gone")  # its lead left no record
    _helper(tmp_path, "of-second", parent="second", tree="second", status="completed")
    _helper(tmp_path, "of-below", parent="below", tree="below")
    page = request(tmp_path)[1]
    assert [row["task_id"] for row in page["messages"] if row["system_type"] == "cancel_receipt"] == ["below"]
    assert page["window"]["teams"] == {"work": ["lead"], "lead": ["under-lead"], "second": ["of-second"]}
    assert set(_by_helper(page)) == {"lead", "under-lead", "of-second"}


def test_a_projects_helpers_stand_in_its_room_and_never_in_main(tmp_path):
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "queue", name="Queue")
    seed_result(tmp_path, "moved", {"task_id": "moved", "status": "running", "chat_id": 1, "root_task_id": "moved"})
    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    for task_id in ("moved", "own-room"):
        bind_task_to_project(tmp_path, task_id, project["id"], origin={"absent": "system"})
    _helper(tmp_path, "of-moved", parent="moved", tree="moved")
    _helper(tmp_path, "of-work")
    _helper(tmp_path, "own-room")  # a helper of Main's work that became a Project of its own
    write(tmp_path / "logs" / "chat.jsonl", [
        {"ts": _at(1), "chat_id": 1, "direction": "system", "type": "project_started", "text": "Queue started",
         "task_id": "moved", "project_id": project["id"], "project_name": "Queue"}])
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Handed out"), _said("moved", "Handed out too", 1)])
    main, room = request(tmp_path)[1], request(tmp_path, chat_id=str(project["chat_id"]))[1]
    assert any(row.get("task_id") == "moved" for row in main["messages"]), "Main shows the Project's start"
    assert set(_by_helper(main)) == {"of-work"} and main["window"]["teams"] == {"work": ["of-work"]}
    assert set(_by_helper(room)) == {"of-moved"} and room["window"]["teams"] == {"moved": ["of-moved"]}


def test_past_the_limit_the_unfinished_and_the_newest_have_a_row_and_the_team_stays_whole(tmp_path, monkeypatch):
    _team(tmp_path, 0)
    names = [_helper(tmp_path, f"more-{index:03d}", created_at=_at(index % 60, 9 + index // 60), ts=_at(index % 60, 9 + index // 60),
                     status="completed" if 0 < index < 200 else "running") for index in range(301)]
    page = request(tmp_path)[1]
    assert set(names) - set(_by_helper(page)) == {names[1]}, "300 rows: the oldest that ended is counted, the oldest that works has one"
    assert page["window"]["teams"]["work"] == [f"kid-{index:03d}" for index in range(CHATTY)] + names
    # A helper of a quiet lead never comes without the lead.
    _helper(tmp_path, "lead", status="completed", created_at=_at(1, 59), ts=_at(1, 59))
    _helper(tmp_path, "under-lead", parent="lead", created_at=_at(2, 59), ts=_at(2, 59))
    monkeypatch.setattr(history, "_LINEAGE_CAP", 2)
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Waiting", 700)])
    rows = _by_helper(request(tmp_path)[1])
    assert {name for name, found in rows.items() if found[0]["system_type"] == "task_evidence"} == {"lead", "under-lead"}


def test_a_retried_helper_is_one_card_and_does_not_repeat_its_earlier_runs_words(tmp_path):
    """The saved line has a time and no attempt: said before this attempt began, it is the earlier run's."""
    from ouroboros.task_activity_facts import record_narration

    _team(tmp_path, 0)
    _helper(tmp_path, "again", task_attempt=2, started_at=_at(20, 2), created_at=_at(1, 9))
    _helper(tmp_path, "went-on", started_at=_at(5, 2), created_at=_at(2, 9))
    _helper(tmp_path, "replaced", status="failed", superseded_by="replacement", retry_task_id="replacement",
            created_at=_at(3, 9))  # an older retry took an id of its own: both cards stood, both stand again
    _helper(tmp_path, "replacement", original_task_id="replaced", timeout_retry_from="replaced", created_at=_at(4, 9))
    for name in ("again", "went-on", "replaced"):
        record_narration(tmp_path, {"task_id": name, "narration": True, "text": "💬 Reading the old log", "ts": _at(10, 2)})
    page = request(tmp_path)[1]
    rows = _by_helper(page)
    assert page["window"]["teams"]["work"][CHATTY:] == ["again", "went-on", "replaced", "replacement"]
    assert (rows["again"][0]["task_attempt"], rows["again"][0].get("last_line")) == (2, None)
    assert rows["went-on"][0]["last_line"] == rows["replaced"][0]["last_line"] == "Reading the old log"
    assert rows["replaced"][0]["task_terminal_status"] == "failed" and rows["replacement"][0]["task_phase"] == "unfinished"


def test_a_page_without_helpers_says_it_knows_no_team_and_adds_nothing(tmp_path):
    seed_result(tmp_path, "work", {"task_id": "work", "status": "running", "chat_id": 1, "root_task_id": "work"})
    write(tmp_path / "logs" / "progress.jsonl", [_said("work", "Reading")])
    page = request(tmp_path)[1]
    assert [row["text"] for row in page["messages"]] == ["Reading"] and page["window"]["teams"] == {}

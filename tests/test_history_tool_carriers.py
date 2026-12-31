"""Tool evidence survives pages and absent narration without becoming speech."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from ouroboros.gateway import history
from ouroboros.gateway.state import _chat_activities_snapshot_safe as _real_census  # before the autouse stub
from ouroboros.store_import import ensure_current_store
from ouroboros.tool_call_log import replay_evidence_for_tasks
from tests._dialogue import healthy_main_fixture as healthy_main_fixture  # noqa: F401

TS = "2026-10-04T09:00:00Z"


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _tool(task, fact="tool_call", **extra):
    return {"task_id": task, "ts": TS, "type": fact, "tool": "read_file",
            "invocation_id": f"{task}-call", "is_error": False, **extra}


def _read(root, **kwargs):
    return json.loads(history._assemble_history_response(root, 1, 1, 1, **kwargs))


def _room_read(root, chat_id):
    response = asyncio.run(history.make_chat_history_endpoint(root)(
        SimpleNamespace(query_params={"chat_id": str(chat_id)})))
    assert response.status_code == 200
    return json.loads(response.body)


@pytest.fixture(autouse=True)
def _no_live_activity(monkeypatch):
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: [])


@pytest.mark.parametrize("role", ["in", "out"])
def test_plain_speech_and_user_rows_keep_authorship_beside_host_evidence(tmp_path, role):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": role, "task_id": "root", "ts": TS,
                                           "text": "Actual words", "chat_id": 1}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    _write(tmp_path / "task_results/root.json", [{"_schema_version": 1, "task_id": "root", "status": "completed"}])
    ensure_current_store(tmp_path)  # Boot publishes legacy facts; display reads never import.
    result = _read(tmp_path)
    speech, carrier = result["messages"]
    assert speech["text"] == "Actual words" and speech["role"] == ("user" if role == "in" else "assistant")
    assert speech["history_id"] and "tool_evidence" not in speech
    assert carrier["system_type"] == "task_evidence" and carrier["role"] == "system"
    assert carrier["text"] == "" and carrier["narration"] is False
    assert "history_id" not in carrier and "history_position" not in carrier
    assert carrier["task_terminal_status"] == "completed"
    assert carrier["tool_evidence"]["observations"][0]["key"] == "tool:root:root-call"
    assert result["window"]["complete"] is True, "an evidence carrier consumes no physical-page quota"


def test_child_only_window_recovers_parent_tools_without_parent_speech(tmp_path):
    _write(tmp_path / "logs/progress.jsonl", [{"task_id": "child", "parent_task_id": "root",
        "root_task_id": "root", "delegation_role": "subagent", "subagent_event": "completed",
        "ts": TS, "content": "The child finished", "chat_id": 1}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    _write(tmp_path / "task_results/root.json", [{"_schema_version": 1, "task_id": "root", "status": "completed", "chat_id": 1}])
    ensure_current_store(tmp_path)
    carriers = [row for row in _read(tmp_path)["messages"] if row.get("system_type") == "task_evidence"]
    assert [row["task_id"] for row in carriers] == ["root"]
    assert carriers[0]["task_terminal_status"] == "completed"


@pytest.mark.parametrize("published", [False, True, "progress_only", "before_success"])
def test_child_history_keeps_counted_wait_without_its_journal_row(tmp_path, published):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.terminal_projection import append_terminal_projection

    room = create_project(tmp_path, "wait-room", name="Wait room")
    task = {"id": "child", "type": "task", "chat_id": room["chat_id"], "project_id": room["id"],
            "parent_task_id": "parent", "root_task_id": "parent", "delegation_role": "subagent", "_attempt": 2}
    write_task_result(tmp_path, "child", "running", **{key: value for key, value in task.items() if key != "id"})
    calls = [{"tool": "read_file", "is_error": True, "status": "timeout", "wait_ended_invocation_id": "child-call"}]
    if published == "progress_only":
        calls.append({"tool": "read_file", "is_error": True, "status": "error"})
    _store_task_result(SimpleNamespace(drive_root=tmp_path), task, "Child finished.", {"rounds": 1}, {"tool_calls": calls})
    assert load_task_result(tmp_path, "child")["status"] == "completed"
    if published is True:
        assert append_terminal_projection(tmp_path, "child", task, {"chat_id": room["chat_id"]})
    progress_only = published in ("progress_only", "before_success")
    progress = {"task_id": "child", "ts": TS, "chat_id": room["chat_id"], "parent_task_id": "parent",
                "root_task_id": "parent", "delegation_role": "subagent", "content": "Still working"}
    if not progress_only:
        progress.update(task_attempt=2, subagent_event="completed", content="Child finished.")
    _write(tmp_path / "logs/progress.jsonl", [progress])
    if published != "before_success":
        _write(tmp_path / "logs/tools.jsonl", [_tool("child", status="ok", task_attempt=1)])
    rows = [row for row in _room_read(tmp_path, room["chat_id"])["messages"] if row["task_id"] == "child"]
    [carrier] = [row for row in rows if "tool_evidence" in row]
    if progress_only:
        [physical] = [row for row in rows if row.get("is_progress")]
        assert physical["text"] == "Still working" and "task_attempt" not in physical and "tool_errors" not in physical
        assert carrier["system_type"] == "task_evidence" and "history_id" not in carrier
    assert carrier["task_attempt"] == 2
    assert carrier["tool_calls"] == carrier["tool_errors"] == len(calls)
    assert carrier["tool_call_counts"] == {"read_file": len(calls)}
    assert carrier["wait_ended_invocation_ids"] == ["child-call"]
    expected = [] if published == "before_success" else [("tool:child:child-call", "settled", "ok")]
    assert [(seen["key"], seen["fact"], seen["status"]) for seen in carrier["tool_evidence"]["observations"]] == expected


@pytest.mark.parametrize("witness, attempt, carrier_type", [
    ("measured", "no-progress", "task_evidence"),
    ("measured", "unnumbered", "task_evidence"),
    ("measured", 1, "task_evidence"),
    ("measured", 2, "progress"),
    ("unavailable", 1, "progress"),
    ("older-bundle", 1, "progress"),
    ("legacy-zero", "no-progress", None),
])
def test_child_history_projects_only_measured_zero_on_its_own_attempt(tmp_path, witness, attempt, carrier_type):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.projects_registry import create_project
    from ouroboros.task_results import load_task_result, write_task_result

    room = create_project(tmp_path, "zero-room", name="Zero room")
    lineage = {"chat_id": room["chat_id"], "project_id": room["id"], "parent_task_id": "parent",
               "root_task_id": "parent", "delegation_role": "subagent"}
    if witness in {"measured", "unavailable"}:
        task = {"id": "child", "type": "task", "_attempt": 2, **lineage}
        write_task_result(tmp_path, "child", "running", type="task", _attempt=2, **lineage)
        _store_task_result(SimpleNamespace(drive_root=tmp_path), task, "Only words.", {"rounds": 1},
                           {"tool_calls": [], "loop_evidence_unavailable": witness == "unavailable"})
        stored = load_task_result(tmp_path, "child")["completion_observations"]["tool_metrics"]
        assert stored["task_attempt"] == 2 and stored["tool_calls"] == (None if witness == "unavailable" else 0)
    else:
        observations = {"tool_metrics": {"task_attempt": 1, "tool_calls": 0, "tool_errors": 0,
                                         "routing_tool_calls": 0, "completion_tool_calls": 0}}
        write_task_result(tmp_path, "child", "completed", task_attempt=2, tool_calls=0, **lineage,
                          **({"completion_observations": observations} if witness == "older-bundle" else {}))
    # Read after result storage but before its own task_summary (or with that summary outside this page).
    _write(tmp_path / "logs/chat.jsonl", [{"task_id": "child", "direction": "out", "text": "Only words.",
                                           "ts": "2026-10-04T09:01:00Z", **lineage}])
    if attempt != "no-progress":
        _write(tmp_path / "logs/progress.jsonl", [{"task_id": "child", "ts": TS, "content": "Thinking",
                                                   **lineage, **({"task_attempt": attempt} if type(attempt) is int else {})}])
    rows = [row for row in _room_read(tmp_path, room["chat_id"])["messages"] if row["task_id"] == "child"]
    metrics = {"tool_calls", "tool_errors", "routing_tool_calls", "completion_tool_calls"}
    assert all(not metrics & row.keys() for row in rows if row["text"] == "Only words.")
    carriers = [row for row in rows if "tool_evidence" in row]
    if carrier_type is None:
        assert carriers == []
        return
    [carrier] = carriers
    if carrier_type == "progress":
        assert carrier["is_progress"] and carrier["task_attempt"] == attempt
    else:
        assert carrier["system_type"] == carrier_type and "history_id" not in carrier
        assert all(not metrics & row.keys() for row in rows if row.get("is_progress"))
    if witness == "measured":
        assert carrier["task_attempt"] == 2 and carrier["task_terminal_status"] == "completed"
        assert {key: carrier[key] for key in metrics} == dict.fromkeys(metrics, 0)
        assert carrier["tool_evidence"]["observations"] == []
    else:
        assert not metrics & carrier.keys()


def test_speechless_current_root_is_addressed_without_importing_other_rooms(tmp_path, monkeypatch):
    from ouroboros.projects_registry import create_project

    project = create_project(tmp_path, "other", name="Other room")
    rows = [{"activity_id": task, "chat_id": chat, "kind": "direct_chat", "phase": "thinking"}
            for task, chat in (("root", 1), ("foreign", project["chat_id"]), ("hidden", 0))]
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: rows)
    _write(tmp_path / "logs/tools.jsonl", [_tool(row["activity_id"]) for row in rows])
    assert [row["task_id"] for row in _read(tmp_path)["messages"]] == ["root"]


def test_current_root_with_original_zero_address_follows_its_project_binding(tmp_path, monkeypatch):
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "bound", name="Bound room")
    bind_task_to_project(tmp_path, "root", project["id"], origin={"absent": "system"})
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: [
        {"activity_id": "root", "chat_id": 0, "kind": "direct_chat", "phase": "thinking"}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    [carrier] = _room_read(tmp_path, project["chat_id"])["messages"]
    assert carrier["task_id"] == "root" and carrier["system_type"] == "task_evidence"
    assert carrier["tool_evidence"]["observations"][0]["key"] == "tool:root:root-call"
    assert _room_read(tmp_path, 1)["messages"] == []
    assert _room_read(tmp_path, 0)["messages"] == [], "hidden chat is not a new browser room"


@pytest.mark.parametrize("route", ["bound_foreign", "unknown", "bound_same"])
def test_child_cannot_address_parent_tool_evidence_to_its_own_room(tmp_path, monkeypatch, route):
    from ouroboros import tool_call_log
    from ouroboros.projects_registry import bind_task_to_project, create_project

    current = create_project(tmp_path, "child-room", name="Child room")
    foreign = create_project(tmp_path, "parent-room", name="Parent room")
    result = {"_schema_version": 1, "task_id": "parent", "status": "completed"}
    if route != "unknown":
        result["chat_id"] = (foreign if route in {"stored_foreign", "bound_same"} else current)["chat_id"]
    _write(tmp_path / "task_results/parent.json", [result])
    ensure_current_store(tmp_path)  # the store a bind writes into is the one the boot imported
    bind_task_to_project(tmp_path, "child", current["id"], origin={"absent": "system"})
    if route.startswith("bound_"):
        bind_task_to_project(tmp_path, "parent", (foreign if route == "bound_foreign" else current)["id"],
                             origin={"absent": "system"})
    _write(tmp_path / "logs/progress.jsonl", [{"task_id": "child", "parent_task_id": "parent",
        "root_task_id": "parent", "delegation_role": "subagent", "subagent_event": "completed",
        "content": "Child complete", "chat_id": current["chat_id"], "ts": TS}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("parent"), _tool("child")])
    selected = []
    replay = tool_call_log.replay_evidence_for_tasks

    def observe(root, task_ids):
        selected.extend(task_ids)
        return replay(root, task_ids)

    monkeypatch.setattr(tool_call_log, "replay_evidence_for_tasks", observe)
    messages = _room_read(tmp_path, current["chat_id"])["messages"]
    assert messages[0]["task_id"] == "child" and messages[0]["parent_task_id"] == "parent"
    allowed = route in {"same_room", "bound_same"}
    assert ("parent" in selected) is allowed, "lineage alone does not select a parent's tools"
    carriers = [row for row in messages if row.get("system_type") == "task_evidence"]
    assert [row["task_id"] for row in carriers] == (["parent"] if allowed else [])
    if allowed:
        assert carriers[0]["task_terminal_status"] == "completed"


def test_current_root_narration_outside_page_keeps_evidence_without_fake_cursor(tmp_path, monkeypatch, healthy_main):
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: [
        {"activity_id": "root", "chat_id": 1, "phase": "working", "kind": "managed_task"}])
    _write(tmp_path / "logs/chat.jsonl", [
        {"direction": "out", "task_id": "root", "text": "Earlier speech", "ts": TS, "chat_id": 1},
        {"direction": "in", "text": "Latest question", "ts": "2026-10-04T10:00:00Z", "chat_id": 1}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    first = _read(tmp_path)
    assert first["has_more"] is True
    assert [row["text"] for row in first["messages"]] == ["Latest question", ""]
    older = _read(tmp_path, cursor=first["next_cursor"])
    assert older["messages"][0]["text"] == "Earlier speech"
    assert older["messages"][0]["history_id"] != first["messages"][0]["history_id"]
    assert all("history_id" not in row for row in older["messages"] if row.get("system_type") == "task_evidence")


@pytest.mark.parametrize("witness", ["summary", "result", "parent_delivery"])
def test_empty_known_missing_replay_is_carried_as_incomplete(tmp_path, witness, healthy_main):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "task_id": "root", "text": "Saved speech", "ts": TS}])
    if witness == "summary":
        _write(tmp_path / "logs/chat.jsonl", [{"direction": "system", "type": "task_summary", "task_id": "root",
                                               "text": "", "tool_calls": 1, "ts": TS}])
    else:
        fields = {"tool_calls": 1} if witness == "result" else {
            "completion_observations": {"delivery_counts": {"send_message": {"calls": 1}}}}
        _write(tmp_path / "task_results/root.json", [{"_schema_version": 1, "task_id": "root", "status": "completed", "chat_id": 1, **fields}])
        ensure_current_store(tmp_path)
        if witness == "parent_delivery":
            _write(tmp_path / "logs/chat.jsonl", [])
            _write(tmp_path / "logs/progress.jsonl", [{"task_id": "child", "parent_task_id": "root",
                "delegation_role": "subagent", "subagent_event": "completed", "content": "Child finished", "ts": TS}])
    for index in range(4):
        _write(tmp_path / "archive" / f"tools_{index}.jsonl", [_tool("root" if index == 0 else "other")])
    carrier = _read(tmp_path)["messages"][-1]
    assert carrier["system_type"] == ("task_summary" if witness == "summary" else "task_evidence")
    assert carrier["tool_calls"] == 1
    assert carrier["tool_evidence"]["observations"] == []
    assert carrier["tool_evidence"]["coverage"]["archives_bounded"] is True


@pytest.mark.parametrize("archive_count", [0, 3, 12])
def test_unrelated_archive_bound_does_not_invent_tool_work(tmp_path, archive_count, healthy_main):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "task_id": "greeting", "text": "Hello", "ts": TS}])
    for index in range(archive_count):
        _write(tmp_path / "archive" / f"tools_{index:02}.jsonl", [_tool("other")])
    [reply] = _read(tmp_path)["messages"]
    assert reply["text"] == "Hello" and reply["role"] == "assistant"
    assert "tool_calls" not in reply, "absence of a task witness is never a zero count"
    evidence = replay_evidence_for_tasks(tmp_path, ["greeting"])["greeting"]
    assert evidence["coverage"]["archives_bounded"] is (archive_count > 3), "raw read bounds remain honest"


def test_empty_reader_gap_still_has_an_inert_carrier(tmp_path, monkeypatch, healthy_main):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "task_id": "root", "text": "Saved speech", "ts": TS}])
    monkeypatch.setattr("ouroboros.tool_call_log.replay_evidence_for_tasks", lambda _root, _ids: {
        "root": {"observations": [], "legacy": {"calls": 0}, "coverage": {
            "source": "logs/tools.jsonl", "gaps": ["read_failed"], "shown": 0, "matched": 0}}})
    carrier = _read(tmp_path)["messages"][-1]
    assert carrier["system_type"] == "task_evidence"
    assert carrier["tool_evidence"]["coverage"]["gaps"] == ["read_failed"]
    assert "tool_calls" not in carrier and "history_id" not in carrier


def test_shared_noisy_log_windows_are_decoded_once_per_request(tmp_path, monkeypatch):
    from ouroboros import utils

    rows = [_tool("root"), _tool("second")]
    rows += [_tool("noisy", invocation_id=str(index), result_preview="x" * 1100) for index in range(6000)]
    path = tmp_path / "logs/tools.jsonl"
    _write(path, rows)
    parser = utils.iter_jsonl_objects
    decoded = []

    def observed(source, **kwargs):
        # The replay hands each window over as one read (no buffered 4 KiB line walk).
        decoded.append((source, kwargs["_handle"].getbuffer().nbytes))
        yield from parser(source, **kwargs)

    monkeypatch.setattr(utils, "iter_jsonl_objects", observed)
    result = replay_evidence_for_tasks(tmp_path, ["root", "second"])
    assert all(len(evidence["observations"]) == 1 for evidence in result.values())
    assert len(decoded) == len(set(decoded)), "selected tasks share the same physical parse"
    assert sum(window for _, window in decoded) < 3 * path.stat().st_size
    before = len(decoded)
    replay_evidence_for_tasks(tmp_path, ["root"])
    assert len(decoded) > before, "no cross-request memo can hide new settlements"


def test_known_unfinished_speech_does_not_claim_completion(tmp_path, monkeypatch, healthy_main):
    monkeypatch.setattr("ouroboros.task_status.load_effective_task_result", lambda *_args, **_kwargs: {"status": "running"})
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "task_id": "root", "text": "Still investigating", "ts": TS}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    rows = _read(tmp_path)["messages"]
    assert all(row.get("task_phase") == "unfinished" for row in rows)
    assert all("task_terminal_status" not in row for row in rows)


def test_shared_replay_rereads_a_source_that_changes_inside_the_request(tmp_path, monkeypatch):
    from ouroboros import utils

    path = tmp_path / "logs/tools.jsonl"
    _write(path, [_tool("first")])
    parser = utils.iter_jsonl_objects

    def changing(source, **kwargs):
        yield from parser(source, **kwargs)
        if source == path:
            _write(path, [_tool("first"), _tool("second")])

    monkeypatch.setattr(utils, "iter_jsonl_objects", changing)
    evidence = replay_evidence_for_tasks(tmp_path, ["first", "second"])
    assert list(evidence) == ["first", "second"]
    assert evidence["second"]["observations"][0]["key"] == "tool:second:second-call"


def _read_wide(root):
    return json.loads(history._assemble_history_response(root, 1, 10, 10, None))


def _archived_tools_for(root, tasks):
    """Speech for every task while its tool rows live only in archives: each task needs backfill."""
    _write(root / "logs/chat.jsonl", [{"direction": "out", "task_id": task, "text": f"{task} spoke", "ts": TS, "chat_id": 1}
                                      for task in tasks])
    _write(root / "logs/tools.jsonl", [_tool("other")])
    _write(root / "archive/tools_01.jsonl", [_tool(task) for task in tasks])
    _write(root / "archive/tools_00.jsonl", [_tool("older")])


def _counting_listing(monkeypatch, redirect=None):
    """Count real ``archive/`` enumerations per prefix; ``redirect`` swaps the directory the tools prefix lists."""
    from ouroboros import jsonl_tail

    listed = []
    real = jsonl_tail.archive_segments

    def counted(archive_dir, archive_prefix, gaps=None):
        listed.append(archive_prefix)
        return real(redirect if redirect is not None and archive_prefix == "tools" else archive_dir, archive_prefix, gaps)

    monkeypatch.setattr(jsonl_tail, "archive_segments", counted)
    return listed


def test_one_history_request_lists_the_archive_directory_once(tmp_path, monkeypatch, healthy_main):
    _archived_tools_for(tmp_path, ["a", "b"])
    listed = _counting_listing(monkeypatch)
    carriers = {row["task_id"]: row for row in _read_wide(tmp_path)["messages"] if row.get("system_type") == "task_evidence"}
    assert set(carriers) == {"a", "b"}
    coverage = {task: row["tool_evidence"]["coverage"] for task, row in carriers.items()}
    assert all(facts["archives"] == 2 and facts["archives_available"] == 2 for facts in coverage.values()), "both backfilled"
    assert {row["tool_evidence"]["observations"][0]["key"] for row in carriers.values()} == {"tool:a:a-call", "tool:b:b-call"}
    assert listed.count("tools") == 1, "one request enumerates archive/ once for the tools prefix, not once per task"


def test_shared_archive_listing_keeps_the_history_body_byte_identical(tmp_path, monkeypatch):
    from ouroboros import tool_call_log
    from ouroboros.tool_call_log import replay_evidence

    _archived_tools_for(tmp_path, ["a", "b", "c"])
    _write(tmp_path / "task_results/a.json", [{"_schema_version": 1, "task_id": "a", "status": "completed", "chat_id": 1}])
    ensure_current_store(tmp_path)
    shared = history._assemble_history_response(tmp_path, 1, 10, 10, None)
    # The per-task reader: every task lists and parses on its own (the pre-sharing shape).
    monkeypatch.setattr(tool_call_log, "replay_evidence_for_tasks", lambda root, task_ids: {
        task: replay_evidence(root, task) for task in dict.fromkeys(task_ids)})
    assert shared == history._assemble_history_response(tmp_path, 1, 10, 10, None)
    assert json.loads(shared)["messages"][-1]["tool_evidence"]["coverage"]["archives"] == 2


def test_unreadable_archive_directory_reports_the_same_gap_on_every_carrier(tmp_path, monkeypatch, healthy_main):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "task_id": task, "text": f"{task} spoke", "ts": TS, "chat_id": 1}
                                          for task in ("a", "b")])
    _write(tmp_path / "logs/tools.jsonl", [_tool("a"), _tool("b")])
    # Listing a regular file fails with an OSError that is not FileNotFoundError: the enumeration gap.
    listed = _counting_listing(monkeypatch, redirect=tmp_path / "logs/tools.jsonl")
    carriers = {row["task_id"]: row for row in _read_wide(tmp_path)["messages"] if row.get("system_type") == "task_evidence"}
    assert set(carriers) == {"a", "b"}
    for task, row in carriers.items():
        coverage = row["tool_evidence"]["coverage"]
        assert coverage["gaps"] == ["unreadable_source"] and coverage["archives_available"] == 0
        assert row["tool_evidence"]["observations"][0]["key"] == f"tool:{task}:{task}-call"
    assert listed.count("tools") == 1, "the one enumeration's gap is replayed to every task"


def test_a_carrier_that_is_the_tasks_only_terminal_row_keeps_the_whole_terminal_truth(tmp_path):
    # web/modules/chat.js settles a reloaded card from the LAST row carrying task_terminal_status; for a speech-plus-tools
    # task with no summary or progress row in the window that row is the carrier, so it must carry what the summary path
    # reads (axes, review projection, reason, cancel origin, cost), or the card replays as a plain Done.
    truth = {"_schema_version": 1, "status": "completed", "chat_id": 1, "reason_code": "finished",
             "accounted_upper_bound_usd": 1.25, "cost_final": True, "metadata": {"initiator": "consciousness"},
             "review_projection": {"panels": []}, "model_execution": {"model": "m"}, "cancel_origin": {"by": "owner"}}
    _write(tmp_path / "logs/chat.jsonl", [
        {"direction": "out", "task_id": "bare", "text": "Speech only", "ts": TS, "chat_id": 1},
        {"direction": "system", "type": "task_summary", "task_id": "summarized", "text": "", "ts": TS, "chat_id": 1}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("bare"), _tool("summarized")])
    for task in ("bare", "summarized"):
        _write(tmp_path / f"task_results/{task}.json", [{**truth, "task_id": task}])
    ensure_current_store(tmp_path)
    rows = {row["task_id"]: row for row in _read_wide(tmp_path)["messages"]
            if row.get("system_type") in {"task_evidence", "task_summary"}}
    carrier, summary = rows["bare"], rows["summarized"]
    assert carrier["system_type"] == "task_evidence" and summary["system_type"] == "task_summary"
    assert carrier["task_terminal_status"] == "completed"
    for key in ("review_projection", "outcome_axes", "reason_code", "cancel_origin", "model_execution"):
        assert key in carrier and carrier[key] == summary[key], key


@pytest.mark.parametrize("direction,row_type", [("out", "main_notice"), ("system", "project_handoff")])
def test_a_row_main_pins_for_a_project_task_does_not_mint_its_card_in_main(tmp_path, direction, row_type):
    # Main shows a Project root's notice and lifecycle rows by a pinning exemption; the task
    # lives in its Project room, so its tool evidence (and the card it mints) stays there (#1505).
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "room", name="Project room")
    bind_task_to_project(tmp_path, "root", project["id"], origin={"absent": "system"})
    _write(tmp_path / "logs/chat.jsonl", [
        {"direction": direction, "type": row_type, "task_id": "root", "text": "Pinned", "ts": TS, "chat_id": 1},
        {"direction": "out", "task_id": "root", "text": "Project answer", "ts": TS, "chat_id": project["chat_id"]}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    _write(tmp_path / "task_results/root.json", [{"_schema_version": 1, "task_id": "root", "status": "completed",
                                                  "chat_id": project["chat_id"]}])
    ensure_current_store(tmp_path)
    main = _room_read(tmp_path, 1)["messages"]
    assert [(row["task_id"], row["system_type"]) for row in main] == [("root", row_type)], main
    room = _room_read(tmp_path, project["chat_id"])["messages"]
    carriers = [row for row in room if row.get("system_type") == "task_evidence"]
    assert [row["task_id"] for row in carriers] == ["root"], "the Project room keeps its task's tools"
    assert carriers[0]["tool_evidence"]["observations"][0]["key"] == "tool:root:root-call"


def test_a_main_rooted_tasks_own_main_notice_still_carries_its_tools(tmp_path, healthy_main):
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "out", "type": "main_notice", "task_id": "root",
                                           "text": "Owner action", "ts": TS, "chat_id": 1}])
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    rows = _room_read(tmp_path, 1)["messages"]
    assert [(row["task_id"], row["system_type"]) for row in rows] == [("root", "main_notice"), ("root", "task_evidence")]


# --- A4 read seam and A5 G2: the room rule in history, and the in-room parent's carrier ------------

def _converted_root_with_child(root, *, child_status="cancelled", parent_status="completed", row_chat=1, lineage=False):
    """A root converted by «Turn into project», its child, and the child's progress row as the
    supervisor recorded it (Main, task id only) unless ``lineage``/``row_chat`` say otherwise."""
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    project = create_project(root, "room", name="Project room")
    write_task_result(root, "par", parent_status, root_task_id="par", chat_id=1)
    bind_task_to_project(root, "par", project["id"], origin={"absent": "system"})
    write_task_result(root, "kid", child_status, delegation_role="subagent", parent_task_id="par",
                      root_task_id="par", chat_id=1)
    row = {"ts": "2026-10-14T12:10:20Z", "type": "send_message", "task_id": "kid", "is_progress": True,
           "direction": "out", "chat_id": row_chat, "text": "Stopped", "content": "Stopped", "role": "system",
           "system_type": "subagent_terminal_notice", "subagent_event": child_status, "narration": False,
           **({"delegation_role": "subagent", "parent_task_id": "par", "root_task_id": "par"} if lineage else {})}
    _write(root / "logs/progress.jsonl", [row])
    return project


def test_a_recorded_phantom_row_leaves_main_and_appears_in_its_project(tmp_path):
    project = _converted_root_with_child(tmp_path)
    assert [row["task_id"] for row in _room_read(tmp_path, 1)["messages"]] == [], "Main keeps no Project child"
    rows = _room_read(tmp_path, project["chat_id"])["messages"]
    child = next(row for row in rows if row["task_id"] == "kid")
    assert (child["parent_task_id"], child["delegation_role"]) == ("par", "subagent"), "replay recovers the lineage"


@pytest.mark.parametrize("parent_status, terminal", [("completed", "completed"), ("cancelled", "cancelled"), ("scheduled", None)])
def test_a_zero_tool_in_room_parent_is_carried_at_its_childs_row_with_only_a_real_terminal(tmp_path, parent_status, terminal):
    project = _converted_root_with_child(tmp_path, parent_status=parent_status)
    rows = _room_read(tmp_path, project["chat_id"])["messages"]
    [carrier] = [row for row in rows if row["task_id"] == "par"]
    assert carrier["system_type"] == "task_evidence" and carrier["ts"] == "2026-10-14T12:10:20Z"
    assert carrier["tool_evidence"]["observations"] == [] and "tool_calls" not in carrier
    assert carrier.get("task_terminal_status") == terminal, "a scheduled parent is never finished as Done"
    if terminal:
        assert carrier["outcome_phase"] == ("cancelled" if terminal == "cancelled" else "done")
    else:
        assert carrier["task_phase"] == "unfinished"


def test_a_main_parent_with_zero_tools_is_carried_for_its_child_in_main(tmp_path):
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "mpar", "completed", root_task_id="mpar", chat_id=1)
    write_task_result(tmp_path, "mkid", "completed", delegation_role="subagent", parent_task_id="mpar",
                      root_task_id="mpar", chat_id=1)
    _write(tmp_path / "logs/progress.jsonl", [{"ts": TS, "type": "send_message", "task_id": "mkid", "is_progress": True,
        "chat_id": 1, "content": "Child finished", "role": "system", "system_type": "subagent_terminal_notice",
        "subagent_event": "completed", "delegation_role": "subagent", "parent_task_id": "mpar", "root_task_id": "mpar"}])
    [carrier] = [row for row in _room_read(tmp_path, 1)["messages"] if row["task_id"] == "mpar"]
    assert (carrier["system_type"], carrier["ts"], carrier["task_terminal_status"]) == ("task_evidence", TS, "completed")


@pytest.mark.parametrize("kind", ["photo", "video", "document", "links", "quiz", "card"])
def test_a_parents_delivery_is_no_row_of_its_card_and_takes_no_carrier_away(tmp_path, healthy_main, kind):
    """A delivery stands alone (#496): beside it, as without it, a settled in-room parent is carried at its child's row,
    after an owner row between them, never at the delivery's own earlier time."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "mpar", "completed", root_task_id="mpar", chat_id=1)
    write_task_result(tmp_path, "mkid", "completed", delegation_role="subagent", parent_task_id="mpar",
                      root_task_id="mpar", chat_id=1)
    extra = {"quiz": {"quiz": {"quiz_id": "q", "question": "?", "options": []}}, "card": {"card": {"card_id": "c"}}}.get(kind, {})
    delivered, owner, reported = "2026-10-04T09:00:00Z", "2026-10-04T09:30:00Z", "2026-10-04T10:00:00Z"
    _write(tmp_path / "logs/chat.jsonl", [
        {"direction": "out", "type": kind, "task_id": "mpar", "text": "shown", "caption": "shown", "ts": delivered, "chat_id": 1,
         **extra},
        {"direction": "in", "text": "Owner words between", "ts": owner, "chat_id": 1},
        {"direction": "out", "task_id": "mkid", "text": "Report", "ts": reported, "chat_id": 1, "delegation_role": "subagent",
         "parent_task_id": "mpar", "root_task_id": "mpar", "subagent_task_id": "mkid"}])
    messages = _room_read(tmp_path, 1)["messages"]
    rows = [row for row in messages if row["task_id"] == "mpar"]
    assert [(row["system_type"], row.get("task_terminal_status"), row["ts"]) for row in rows] == [
        (kind, None, delivered), ("task_evidence", "completed", reported)]
    words = [row["text"] for row in messages if row["text"] in ("Owner words between", "Report")]
    assert words == ["Owner words between", "Report"] and messages.index(rows[1]) > messages.index(
        next(row for row in messages if row["text"] == "Owner words between")), "the parent's card comes after the owner row"


_SPAR = {"delegation_role": "subagent", "parent_task_id": "spar", "root_task_id": "spar", "subagent_task_id": "skid"}
_REPORT = {"direction": "out", "task_id": "skid", "text": "Child report", "ts": TS, "chat_id": 1, **_SPAR}
_STOP = {"direction": "system", "type": "cancel_receipt", "text": "Stop receipt for the reader", "ts": "2026-10-04T09:01:00Z",
         "chat_id": 1}


@pytest.mark.parametrize("rows, carried", [
    pytest.param([_REPORT], True, id="the-childs-report"),
    pytest.param([_REPORT, {**_STOP, "task_id": "spar"}], True, id="the-childs-report-and-the-parents-stop-receipt"),
    pytest.param([{**_STOP, "task_id": "skid", **_SPAR}], False, id="a-stop-receipt-for-the-child-lineage-lent"),
    pytest.param([{**_STOP, "task_id": "skid"}], False, id="a-stop-receipt-for-the-child"),
    pytest.param([{"direction": "out", "type": "photo", "task_id": "skid", "text": "shown", "caption": "shown", "ts": TS,
                   "chat_id": 1, **_SPAR}], False, id="a-childs-photo"),
])
def test_only_a_childs_own_row_carries_its_in_room_parent(tmp_path, healthy_main, rows, carried):
    """CLIENT_CONTRACT §5 (#4549): a child's report places its settled in-room parent (``task_evidence``, zero calls), its
    parent's own Stop receipt beside it masking nothing; a Stop's receipt only names its task and a delivery stands alone,
    so neither represents a task nor anchors its parent: no parent card is made up for either."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "spar", "cancelled", root_task_id="spar", chat_id=1)
    write_task_result(tmp_path, "skid", "completed", delegation_role="subagent", parent_task_id="spar",
                      root_task_id="spar", chat_id=1)
    _write(tmp_path / "logs/chat.jsonl", rows)
    messages = _room_read(tmp_path, 1)["messages"]
    carriers = [(row["task_id"], row.get("task_terminal_status")) for row in messages if row["system_type"] == "task_evidence"]
    assert carriers == ([("spar", "cancelled")] if carried else [])
    receipts = [row for row in messages if row["system_type"] == "cancel_receipt"]
    assert all("task_terminal_status" not in row and "current_outcome" not in row for row in receipts), \
        "a receipt concludes nothing: no task truth is stamped on it"


@pytest.mark.parametrize("task, lineage", [("spar", {}), ("skid", {}), ("skid", _SPAR)],
                         ids=["a-root", "a-child", "a-child-its-lineage-lent"])
def test_a_stop_receipt_hides_no_tool_evidence_of_its_own_task(tmp_path, healthy_main, task, lineage):
    """#4549: a stopped task whose only row on the page is its own Stop receipt keeps the card its recorded tools
    evidence (``task_evidence``: its outcome, journal and Continue facts), once. The receipt stays a standalone row,
    stamped with no truth, the room's newest message; a child's still places no card of its settled in-room parent, while
    a root's card brings the helper it had."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result, write_task_result

    write_task_result(tmp_path, "spar", "cancelled", root_task_id="spar", chat_id=1, cancel_origin={"source": "owner"})
    write_task_result(tmp_path, "skid", "cancelled", delegation_role="subagent", parent_task_id="spar",
                      root_task_id="spar", chat_id=1)
    _write(tmp_path / "logs/chat.jsonl", [{**_STOP, "task_id": task, **lineage}])
    _write(tmp_path / "logs/tools.jsonl", [_tool(task)])
    page = _room_read(tmp_path, 1)
    (receipt,) = [row for row in page["messages"] if row["system_type"] == "cancel_receipt"]
    (carrier, *helpers) = [row for row in page["messages"] if row is not receipt]
    assert (carrier["system_type"], carrier["task_id"], carrier["ts"], carrier["task_terminal_status"]) == (
        "task_evidence", task, _STOP["ts"], "cancelled"), "its own evidence alone: no parent is made up"
    assert [(row["task_id"], row["parent_task_id"], row["task_terminal_status"]) for row in helpers] == (
        [("skid", "spar", "cancelled")] if task == "spar" else [])
    assert [call["key"] for call in carrier["tool_evidence"]["observations"]] == [f"tool:{task}:{task}-call"]
    assert carrier["continuation_offer"] == continuation_offer(load_task_result(tmp_path, task), task)
    assert not {"task_terminal_status", "current_outcome", "tool_evidence", "outcome_phase"} & receipt.keys()
    assert page["window"]["latest_message"] == {"history_id": receipt["history_id"], "out_of_order": False}


@pytest.mark.parametrize("kind", ["cancel_receipt", "steer_not_delivered"])
def test_a_row_that_names_a_child_is_the_newest_message_and_found(tmp_path, healthy_main, kind):
    """A Stop's receipt names the child it stopped as a routing refusal does: the conversation shows it alone, so it is
    the room's newest message (``window.latest_message``) and a search finds it, its lineage lent or not (#4549)."""
    from ouroboros.gateway.chat_search import search_room
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "spar", "cancelled", root_task_id="spar", chat_id=1)
    write_task_result(tmp_path, "skid", "cancelled", delegation_role="subagent", parent_task_id="spar",
                      root_task_id="spar", chat_id=1)
    _write(tmp_path / "logs/chat.jsonl", [_REPORT, {**_STOP, "type": kind, "task_id": "skid", **_SPAR}])
    page = _room_read(tmp_path, 1)
    (row,) = [row for row in page["messages"] if row["system_type"] == kind]
    assert page["window"]["latest_message"] == {"history_id": row["history_id"], "out_of_order": False}
    assert [found["history_id"] for found in search_room(tmp_path, 1, "Stop receipt")["candidates"]] == [row["history_id"]]


# (report's attempt, result's attempt, the report saved with its own end) -> per shape: the report's status and phase as the
# page shows them, and the row the result's ending rides apart (``current_outcome``), if any.
_REPORT_CASES = [
    pytest.param(1, None, True, {True: ("completed", None, "summary"), False: ("completed", None, "report")},
                 id="a-numbered-report-beside-an-unnumbered-result"),
    pytest.param(None, 2, True, {True: ("completed", None, "summary"), False: ("completed", None, "report")},
                 id="an-unnumbered-report-beside-a-numbered-result"),
    pytest.param(1, 2, True, {True: ("completed", None, "summary"), False: ("completed", None, "report")},
                 id="two-numbered-attempts"),
    pytest.param(1, 1, True, {True: ("completed", "cancelled", None), False: ("failed", "cancelled", None)}, id="one-attempt"),
    pytest.param(None, None, True, {True: ("completed", "cancelled", None), False: ("failed", "cancelled", None)},
                 id="no-ordinal-anywhere"),
    # Words saved without an end of their own keep the result's legacy reading, whichever attempt it names.
    pytest.param(None, 2, False, {True: (None, None, "summary"), False: ("failed", "cancelled", None)},
                 id="unmarked-words-beside-a-numbered-result"),
]


@pytest.mark.parametrize("publication, stored, marked, expected", _REPORT_CASES)
@pytest.mark.parametrize("summary", [True, False], ids=["with-its-summary", "alone"])
def test_a_childs_saved_report_keeps_its_own_end_beside_another_attempts_result(tmp_path, healthy_main, publication,
                                                                                 stored, marked, expected, summary):
    """CLIENT_CONTRACT §5 (#4549): a child's report saved with its own end publishes one attempt, numbered or not. Beside
    a result of another attempt (one side numbered, or two different ordinals) it keeps its words, status, ordinal and
    lineage, and the result's ending travels apart as ``current_outcome`` (on its summary, else on the report). One
    attempt, or a wholly unnumbered pair, is revised by its result, and words saved without an end keep its legacy reading."""
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "skid", "failed", delegation_role="subagent", parent_task_id="spar", root_task_id="spar",
                      chat_id=1, **({} if stored is None else {"task_attempt": stored}))
    number = {} if publication is None else {"task_attempt": publication}
    rows = [{**_REPORT, **({"task_terminal_status": "completed"} if marked else {}), **number}]
    if summary:
        rows.append({**_SPAR, "direction": "system", "type": "task_summary", "task_id": "skid", "text": "",
                     "ts": "2026-10-04T09:00:01Z", "chat_id": 1, "task_terminal_status": "completed", "outcome_final": True,
                     **number})
    _write(tmp_path / "logs/chat.jsonl", rows)
    messages = [row for row in _room_read(tmp_path, 1)["messages"] if row["task_id"] == "skid"]
    (report,) = [row for row in messages if row["text"] == "Child report"]
    status, phase, apart = expected[summary]
    assert (report["delegation_role"], report["parent_task_id"], report.get("task_attempt")) == ("subagent", "spar", publication)
    assert (report.get("task_terminal_status"), report.get("outcome_phase")) == (status, phase)
    if phase is None:
        assert not {"outcome_final", "outcome_axes"} & report.keys(), "none of another attempt's facts"
    assert report.get("outcome_attempt", "unsaid") == (stored if not marked and not summary else "unsaid"), \
        "only words saved without an end show the result's, under its ordinal"
    holders = [row for row in messages if "current_outcome" in row]
    assert [row["system_type"] or "report" for row in holders] == {"summary": ["task_summary"], "report": ["report"],
                                                                     None: []}[apart], "the ending stands apart, once"
    for row in holders:
        assert (row["current_outcome"]["status"], row["current_outcome"].get("task_attempt")) == ("failed", stored)


_OWNER = {"execution_owner": {"task_id": "skid", "task_attempt": 1, "kind": "pooled"}}


@pytest.mark.parametrize("role", ["assistant", "system"], ids=["the-childs-words", "the-hosts-notice"])
@pytest.mark.parametrize("result, observed, attempt", [
    pytest.param({"task_attempt": 1}, False, 1, id="numbered-clock-unknown"),
    pytest.param({"task_attempt": 1}, True, 1, id="numbered-clock-observed"),
    pytest.param(_OWNER, True, 1, id="owner-only-clock-observed"),
    pytest.param(_OWNER, False, 1, id="owner-only-clock-unknown"),
    pytest.param({}, False, None, id="no-ordinal-anywhere"),
])
def test_words_saved_without_an_end_name_the_attempt_whose_ending_they_show(tmp_path, healthy_main, role, result, observed,
                                                                             attempt):
    """CLIENT_CONTRACT §5 (#4549): the final agent_task_pipeline.py writes for a child carries its lineage alone. Shown with
    its result's ending it names that result's attempt beside it (``outcome_attempt``, null where none is recorded),
    whatever the clock knows and wherever the ordinal is recorded; the row's own identity, time and ordinal stand as saved,
    and an unknown end is never shown as one."""
    from ouroboros.task_results import write_task_result

    stored = write_task_result(tmp_path, "skid", "completed", delegation_role="subagent", parent_task_id="spar",
                               root_task_id="spar", chat_id=1, _terminal_observed=observed, **result)
    assert (stored["terminal_time"]["source"] != "unknown") is observed
    _write(tmp_path / "logs/chat.jsonl", [{**_REPORT, "direction": "out" if role == "assistant" else "system"}])
    (report,) = [row for row in _room_read(tmp_path, 1)["messages"] if row["task_id"] == "skid"]
    assert (report["role"], report["text"], report["ts"], report["history_id"]) == (role, "Child report", TS, "chat:0")
    assert "task_attempt" not in report, "another attempt's ordinal is never written into the row"
    assert (report["task_terminal_status"], report["outcome_final"], report["outcome_attempt"]) == ("completed", True, attempt)
    assert report.get("terminal_time", {}).get("source") == ("executor_terminal" if observed else None)


def test_a_notice_naming_a_child_anchors_no_parent(tmp_path, healthy_main):
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "npar", "completed", root_task_id="npar", chat_id=1)
    write_task_result(tmp_path, "nkid", "running", delegation_role="subagent", parent_task_id="npar",
                      root_task_id="npar", chat_id=1)
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "system", "type": "steer_not_delivered", "task_id": "nkid",
                                           "text": "Not delivered", "ts": TS, "chat_id": 1}])
    assert [row["task_id"] for row in _room_read(tmp_path, 1)["messages"]] == ["nkid"]


def test_an_empty_ts_census_anchor_with_zero_tools_gets_no_carrier(tmp_path, monkeypatch, healthy_main):
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "live", "running", root_task_id="live", chat_id=1)
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: [
        {"activity_id": "live", "chat_id": 1, "kind": "managed_task", "phase": "working"}])
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "in", "text": "Latest question", "ts": TS, "chat_id": 1}])
    assert [row["text"] for row in _read(tmp_path)["messages"]] == ["Latest question"]


def test_the_history_cursor_survives_child_admission_and_changes_on_conversion(tmp_path):
    from ouroboros.gateway.history_paging import room_view_fingerprint
    from ouroboros.projects_registry import all_task_bindings, bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    project = create_project(tmp_path, "room", name="Project room")
    write_task_result(tmp_path, "root", "running", root_task_id="root", chat_id=1)
    bind_task_to_project(tmp_path, "root", project["id"], origin={"absent": "system"})
    view = lambda: room_view_fingerprint(1, {project["chat_id"]}, [], all_task_bindings(tmp_path))  # noqa: E731
    before = view()
    write_task_result(tmp_path, "kid", "running", delegation_role="subagent", parent_task_id="root",
                      root_task_id="root", chat_id=1)
    assert view() == before, "a child's admission keeps every open Main cursor"
    other = create_project(tmp_path, "other", name="Other room")
    bind_task_to_project(tmp_path, "kid", other["id"], origin={"absent": "system"})
    assert view() != before, "a conversion changes what Main shows"


def test_a_project_rooms_cursor_changes_when_a_conversion_moves_its_rows_away(tmp_path):
    """A task's resolved room outranks the room its rows were written to, so binding a
    task of room A to room B changes what A shows: A's open cursor must not survive."""
    from ouroboros.gateway.history_paging import room_view_fingerprint
    from ouroboros.projects_registry import all_task_bindings, bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    room_a = create_project(tmp_path, "room-a", name="Room A")
    write_task_result(tmp_path, "root-a", "running", root_task_id="root-a", chat_id=room_a["chat_id"])
    write_task_result(tmp_path, "kid-a", "running", delegation_role="subagent", parent_task_id="root-a",
                      root_task_id="root-a", chat_id=room_a["chat_id"])
    view = lambda: room_view_fingerprint(  # noqa: E731
        room_a["chat_id"], {room_a["chat_id"]}, [], all_task_bindings(tmp_path))
    before = view()
    write_task_result(tmp_path, "kid-a2", "running", delegation_role="subagent", parent_task_id="root-a",
                      root_task_id="root-a", chat_id=room_a["chat_id"])
    assert view() == before, "a child's admission keeps room A's open cursor"
    room_b = create_project(tmp_path, "room-b", name="Room B")
    bind_task_to_project(tmp_path, "kid-a", room_b["id"], origin={"absent": "system"})
    assert view() != before, "moving kid-a's rows to room B changes what room A shows"


def test_census_rows_carry_started_at_and_never_ts(tmp_path, monkeypatch):
    """The carrier rule tells a parent anchor (its child's ts) from a census anchor by the ts alone:
    the real census producer stamps ``started_at`` on every row and never a ``ts``."""
    from supervisor import queue

    monkeypatch.setattr(queue, "PENDING", [{"id": "queued-root", "chat_id": 1, "root_task_id": "queued-root",
                                            "ts": TS, "queued_at": TS}])
    monkeypatch.setattr(queue, "RUNNING", {"running-root": {"task": {"id": "running-root", "chat_id": 1,
                                                                     "root_task_id": "running-root", "ts": TS},
                                                            "started_at": 1_700_000_000.0}})
    rows = _real_census(tmp_path, {}, direct_turns=[])
    assert {row["activity_id"] for row in rows} == {"queued-root", "running-root"}
    assert all("ts" not in row and "started_at" in row for row in rows), rows


@pytest.mark.parametrize("status", ["completed", "failed"])
def test_answered_root_with_open_late_work_is_not_readdressed_at_the_page_end(tmp_path, monkeypatch, status, healthy_main):
    # The answer was delivered; only its late work remains, here upkeep the owner's Pause is
    # ending. Its own rows left the page, so a census anchor would mint a timestamp-free card
    # below the newest message (14.10 phantom "Done/Failed · Paused · owner pause" cards).
    _write(tmp_path / "task_results/root.json", [{"_schema_version": 1, "task_id": "root", "status": status,
        "chat_id": 1, "_is_direct_chat": True, "root_phase_checkpoint": {"post_task_synthesis": "running"},
        "completion_observations": {"delivery_counts": {"send_user_message": {"calls": 2}}}}])
    ensure_current_store(tmp_path)
    _write(tmp_path / "logs/chat.jsonl", [{"direction": "in", "text": "Latest question", "ts": TS, "chat_id": 1}])
    pausing = {"activity_id": "root", "chat_id": 1, "kind": "direct_chat", "phase": "budget_pausing", "pause_cause": "owner",
               "status": status, "root_phase_checkpoint": {"post_task_synthesis": "running"}}
    census = [pausing]
    monkeypatch.setattr("ouroboros.gateway.state._chat_activities_snapshot_safe", lambda *_, **__: census)
    assert [row["text"] for row in _read(tmp_path)["messages"]] == ["Latest question"]
    # Positive control: unanswered current work of the room keeps its evidence at the page end,
    # including a turn whose checkpoint holds only the pre-answer cost "refresh" pseudo-status.
    # The answered test reads the task's own stored checkpoint, never a census display copy.
    from ouroboros.store import update_task

    update_task(tmp_path, "root", lambda doc: {**doc, "root_phase_checkpoint": {"post_task_synthesis": "refresh"}})
    census[:] = [{"activity_id": "root", "chat_id": 1, "kind": "direct_chat", "phase": "working"}]
    _write(tmp_path / "logs/tools.jsonl", [_tool("root")])
    carrier = _read(tmp_path)["messages"][-1]
    assert carrier["system_type"] == "task_evidence" and carrier["task_id"] == "root" and carrier["ts"] == ""


def test_rotated_out_calls_reach_the_card_as_host_totals_on_reload_and_reconnect(tmp_path, healthy_main):
    """#2400 end to end: a finished run's rows rotated past the archives one history read opens,
    so the response carries its host totals with no per-call rows; the Chat card rebuilt from
    that response (``chat_activity_block.test.js``) counts them without inventing unknown outcomes,
    while a run whose start alone was read still says outcome unknown."""
    import os
    import pathlib
    import shutil

    from tests.group_run import run_in_group

    summary = {"direction": "system", "type": "task_summary", "chat_id": 1, "ts": TS}
    _write(tmp_path / "logs/chat.jsonl", [
        {"direction": "out", "task_id": "archived-run", "text": "Health check done.", "chat_id": 1, "ts": TS},
        {**summary, "task_id": "archived-run", "text": "Checked.", "tool_calls": 14, "tool_errors": 0,
         "tool_call_counts": {"read_file": 10, "run_command": 4}},
        {**summary, "task_id": "started-run", "text": "Stopped.", "tool_calls": 1, "tool_errors": 0},
    ])
    calls = [_tool("archived-run", fact, invocation_id=f"archived-{n}", tool="read_file" if n < 10 else "run_command")
             for n in range(14) for fact in ("tool_call_started", "tool_call")]
    _write(tmp_path / "archive/tools_20261028T063749.jsonl", calls)  # the oldest of five: never opened
    for stamp in ("064239", "070101", "073012", "080455"):
        _write(tmp_path / f"archive/tools_20261028T{stamp}.jsonl", [_tool(f"other-{stamp}")])
    _write(tmp_path / "logs/tools.jsonl", [_tool("started-run", "tool_call_started", invocation_id="s1")])
    response = history._assemble_history_response(tmp_path, 1, 50, 50)
    carriers = {row["task_id"]: row for row in json.loads(response)["messages"] if row.get("tool_evidence")}
    archived, started = carriers["archived-run"], carriers["started-run"]
    assert archived["tool_calls"] == 14 and archived["tool_evidence"]["observations"] == []
    coverage = archived["tool_evidence"]["coverage"]
    assert (coverage["archives_bounded"], coverage["archives"], coverage["archives_available"], coverage["gaps"]) == (
        True, 3, 5, [])
    assert [row["fact"] for row in started["tool_evidence"]["observations"]] == ["started"]
    produced = tmp_path / "history.json"
    produced.write_bytes(response)
    node = shutil.which("node")
    assert node, "Node is required for the real Chat consumer proof"
    result = run_in_group([node, "--test", "--test-reporter=tap", "--test-name-pattern=reload and reconnect keep a bounded card",
                           "web/tests/chat_activity_block.test.js"], cwd=pathlib.Path(__file__).resolve().parents[1],
                          env={**os.environ, "OURO_TEST_BOUNDED_TOOL_HISTORY": str(produced)}, timeout=60)
    assert result.returncode == 0 and "# pass 1" in result.stdout + result.stderr, result.stdout + result.stderr


def test_around_absent_anchor_preserves_profile_scope(tmp_path):
    """Non-found exact row anchors keep the serving profile_scope so scoped browsers see the typed anchor state."""
    stale_addr = "row:1@2026-10-12T12:00:09+00:00#deadbeef0000"
    payload = json.loads(history._assemble_history_response(
        tmp_path, 1, 10, 10, None, around=stale_addr, profile_scope="0123456789abcdef",
    ))
    assert payload["anchor"] == {"state": "absent", "row_address": stale_addr}
    assert payload["messages"] == []
    assert payload["profile_scope"] == "0123456789abcdef"

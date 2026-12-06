"""Bounded history retains typed lifecycle observations without reviving results."""
import asyncio
import json
from types import SimpleNamespace


from ouroboros import dialogue_store
from ouroboros.gateway.history import make_chat_history_endpoint, _load_terminal_result
from ouroboros.project_dialogue import append_terminal_task_projection
from ouroboros.task_results import write_task_result
from tests import _dialogue as dialogue_test
from tests._store_shared import delete_result, read_result, result_exists, unreadable_result


def test_retained_terminal_is_history_only_until_client_checks_current_activity(tmp_path):
    task = {"id": "past-root", "chat_id": 1, "root_task_id": "past-root", "delegation_role": "root"}
    model_execution = {
        "source": "usable_solve_response", "used_model": "fallback-model",
        "requested_model": "initial-model", "used_local": False,
    }
    result = write_task_result(
        tmp_path, task["id"], "cancelled", result="Preserved work",
        model_execution=model_execution, **{k: v for k, v in task.items() if k != "id"},
    )
    dialogue_store.append(tmp_path, "progress", {
        "task_id": task["id"], "chat_id": 1, "content": "Inspecting the source",
        "ts": "2026-09-06T00:00:00Z",
    })
    assert append_terminal_task_projection(tmp_path, task["id"], task, result, {"chat_id": 1})
    delete_result(tmp_path, "past-root")  # the row is gone; the history alone carries the evidence
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    rows = json.loads(response.body)["messages"]
    assert len(rows) == 1  # synthetic summary text stays hidden
    assert rows[0]["is_progress"] is True and rows[0]["history_id"].startswith("progress:")
    assert "summary_kind" not in rows[0]  # no redundant hidden evidence beside its annotation
    assert rows[0]["historical_terminal"]["status"] == "cancelled"
    assert rows[0]["historical_terminal"]["model_execution"] == model_execution
    assert "task_terminal_status" not in rows[0]
    assert "outcome_axes" not in rows[0]
    assert not result_exists(tmp_path, "past-root")  # the read recreated nothing


def test_terminal_evidence_survives_when_its_narration_is_on_an_older_page(tmp_path):
    task = {"id": "archived-root", "chat_id": 1, "root_task_id": "archived-root", "delegation_role": "root"}
    result = write_task_result(tmp_path, task["id"], "cancelled", result="Preserved work",
                               **{key: value for key, value in task.items() if key != "id"})
    archives = {}
    for index in range(5):
        archives[f"progress_2026090{index + 1}T000000.jsonl"] = [{
            "task_id": task["id"] if index == 0 else f"newer-{index}", "chat_id": 1,
            "content": "First saved narration" if index == 0 else f"Later work {index}",
            "ts": f"2026-09-0{index + 1}T00:00:00Z",
        }]
        # Older pages follow the conversation, so the room has older dialogue to page
        # through while its narration pages alongside (owner decision 2026-10-05).
        archives[f"chat_2026090{index + 1}T000000.jsonl"] = [{
            "direction": "in", "chat_id": 1, "text": f"Older dialogue {index}",
            "ts": f"2026-09-0{index + 1}T00:00:00Z",
        }]
    dialogue_test.seed(tmp_path, archives=archives)
    dialogue_test.import_all(tmp_path)
    assert append_terminal_task_projection(tmp_path, task["id"], task, result, {"chat_id": 1})
    delete_result(tmp_path, "archived-root")
    endpoint = make_chat_history_endpoint(tmp_path)

    def read(cursor=None):
        response = asyncio.run(endpoint(SimpleNamespace(query_params={
            "chat_id": "1", "n_human": "1", "n_progress": "1", **({"cursor": cursor} if cursor else {}),
        })))
        assert response.status_code == 200
        return json.loads(response.body)

    first = read()
    [evidence] = [row for row in first["messages"] if row.get("task_id") == task["id"]]
    assert evidence["text"] == "" and evidence["summary_kind"] == "terminal_root_projection"
    assert evidence["historical_terminal"]["status"] == "cancelled"
    assert not {"task_terminal_status", "outcome_axes", "review_projection"} & evidence.keys()
    later = []
    page = first
    while page["has_more"]:
        page = read(page["next_cursor"])
        later.extend(page["messages"])
    [narration] = [row for row in later if row.get("task_id") == task["id"]]
    assert narration["text"] == "First saved narration"
    assert narration["history_id"] != evidence["history_id"]
    assert "historical_terminal" not in narration  # replay joins the earlier evidence
    assert "task_terminal_status" not in narration


def test_unreadable_effective_result_is_not_proven_absent(tmp_path, monkeypatch):
    from ouroboros import task_status
    write_task_result(tmp_path, "unreadable", "completed", result="kept")
    unreadable_result(monkeypatch, "unreadable")  # the store cannot answer for this row
    monkeypatch.setattr(task_status, "load_effective_task_result", lambda *_a, **_k: None)
    assert _load_terminal_result(tmp_path, "unreadable", {}) == {}
    assert _load_terminal_result(tmp_path, "absent", {}) == {"_history_result_absent": True}


def test_partial_activity_keeps_other_positive_source(tmp_path, monkeypatch):
    from ouroboros.gateway import state
    from supervisor import queue, active_activity

    monkeypatch.setattr(queue, "PENDING", [{"id": "queued", "chat_id": 1}])
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "BUDGET_ROOT_FENCES", {})
    monkeypatch.setattr(active_activity, "get_direct_activity_registry", lambda: (_ for _ in ()).throw(OSError("unavailable")))
    availability = {"complete": True}
    direct = state._direct_turns_snapshot_safe(availability=availability)
    rows = state._chat_activities_snapshot_safe(tmp_path, {}, direct_turns=direct, availability=availability)
    assert availability["complete"] is False
    assert any(row["activity_id"] == "queued" for row in rows)


def test_routing_destination_address_survives_annotation_live_and_history(tmp_path, monkeypatch):
    from ouroboros.projects_registry import create_project, bind_task_to_project, project_chat_id
    from ouroboros.project_dialogue import scoped_chat_annotations
    from supervisor import message_bus
    from supervisor.events_project_routing import _emit_routing_receipt

    source_chat = project_chat_id("seed-table")
    originals = [{"direction": "in", "chat_id": room, "user_id": 1, "text": "Check the seed table",
                  "client_message_id": "owner-row", "ts": f"2024-04-08T13:45:0{i}Z"}
                 for i, room in enumerate((1, source_chat, source_chat))]
    dialogue_test.seed(tmp_path, live={"chat": originals})
    dialogue_test.import_all(tmp_path)
    project = create_project(tmp_path, "destination", name="Destination")
    source = create_project(tmp_path, "seed-table", name="Seed table")
    bind_task_to_project(tmp_path, "destination-task", project["id"], project["chat_id"], origin={"absent": "system"})
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    from ouroboros.owner_relay import owner_row_address, owner_row_source
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros import chat_annotations
    from ouroboros.routing_wait import message_routing_acts
    monkeypatch.setattr(chat_annotations, "_COMPACT_AT_BYTES", 1)
    entry = originals[-1]
    append_chat_annotation(tmp_path, "owner-row", action="steer_task", target="old", status="read")
    event = {"client_message_id": "owner-row", "routing_token": "token", "chat_id": 1,
             "source_ref": owner_row_source(entry)[0], "owner_source": owner_row_address(entry)}
    receipt = _emit_routing_receipt(SimpleNamespace(DRIVE_ROOT=tmp_path, bridge=bridge), event,
                                    action="promote_chat_to_task", target="destination-task", status="scheduled")
    assert receipt["persisted"] is True
    annotation = scoped_chat_annotations(tmp_path)[source["chat_id"], "owner-row"]
    frame = next(row for row in frames if row.get("type") == "message_annotation")
    assert frame["chat_id"] == source["chat_id"]
    endpoint = make_chat_history_endpoint(tmp_path)
    main = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"})))
    assert "chat_annotation" not in next(row for row in json.loads(main.body)["messages"] if row.get("client_message_id") == "owner-row")
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": str(source["chat_id"])})))
    shown = [row for row in json.loads(response.body)["messages"] if row.get("client_message_id") == "owner-row"]
    address = owner_row_address(entry)
    [replay] = [row for row in shown if row["row_address"] == address]
    [other] = [row for row in shown if row["row_address"] != address]
    assert "chat_annotation" not in other
    assert annotation["source_row_address"] == frame["source_row_address"] == replay["chat_annotation"]["source_row_address"] == address
    key = (source["chat_id"], "owner-row")
    assert not message_routing_acts(tmp_path, [key, (*key, other["row_address"])])
    [act] = message_routing_acts(tmp_path, [(*key, address)])
    assert act["target"] == "destination-task"
    assert chat_annotations.chat_annotation_receipt(tmp_path, "owner-row", "token") == annotation
    for row in (annotation, frame, replay["chat_annotation"]):
        assert row["project_id"] == "destination"
        assert row["project_chat_id"] == project["chat_id"]
        assert row["target"] == "destination-task"
    # Even a reused legacy token cannot merge the two addressed rows during compaction.
    assert append_chat_annotation(tmp_path, "owner-row", action="steer_task", target="other-task", status="delivered",
                                  routing_token="token", source_chat_id=source_chat,
                                  source_row_address=other["row_address"])
    [other_act] = message_routing_acts(tmp_path, [(*key, other["row_address"])])
    assert other_act["target"] == "other-task"
    [selected_act] = message_routing_acts(tmp_path, [(*key, address)])
    assert selected_act["target"] == "destination-task"
    assert not chat_annotations.chat_annotation_receipt(tmp_path, "owner-row", "token")


def test_unreadable_bindings_keep_activity_coverage_unknown(tmp_path):
    from ouroboros.gateway.state import _task_bindings_safe
    from tests._bindings import break_bindings, heal_bindings

    break_bindings(tmp_path)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)))
    availability = {"complete": True}
    assert _task_bindings_safe(request, availability=availability) == {}
    assert availability["complete"] is False
    heal_bindings(tmp_path)  # readable and empty: no binding, and the coverage stays complete
    availability = {"complete": True}
    assert _task_bindings_safe(request, availability=availability) == {}
    assert availability["complete"] is True


def test_task_get_distinguishes_unreadable_result_from_absence(tmp_path, monkeypatch):
    from ouroboros.gateway import tasks

    write_task_result(tmp_path, "unreadable", "completed", result="preserved")
    switch = unreadable_result(monkeypatch, "unreadable")
    monkeypatch.setattr(tasks, "load_effective_task_result", lambda *_a, **_k: None)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)),
                              path_params={"task_id": "unreadable"})
    assert asyncio.run(tasks.api_task_get(request)).status_code == 503
    request.path_params["task_id"] = "missing"
    assert asyncio.run(tasks.api_task_get(request)).status_code == 404
    switch["on"] = False
    assert read_result(tmp_path, "unreadable")["result"] == "preserved"  # the row was never touched


def test_history_conversion_does_not_need_or_recreate_a_task_result(tmp_path, monkeypatch):
    from ouroboros.gateway.projects import api_project_from_task
    from ouroboros.projects_registry import project_binding_for_task
    from supervisor import queue

    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "PENDING", [])
    async def body():
        return {"task_id": "historical-only", "name": "Retained history"}
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(drive_root=tmp_path)), json=body)
    response = asyncio.run(api_project_from_task(request))
    assert response.status_code == 200
    assert project_binding_for_task(tmp_path, "historical-only")
    assert not result_exists(tmp_path, "historical-only")
    assert queue.RUNNING == {} and queue.PENDING == []

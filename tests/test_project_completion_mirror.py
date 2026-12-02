"""Main mirrors a Project root's final answer as an ordinary Ouroboros message.

The completion row keeps its plain ``text`` byte-identical (Telegram, the
model's own Main context and older clients read only that) and carries ONE
additive typed key, ``completion_answer``, only for a model-authored final
answer of a settled task. These tests pin the gate in both directions, the
unchanged text, and the key's survival live -> durable row -> history replay.
"""

from __future__ import annotations

from tests import _dialogue as dialogue_test

import asyncio
import json
import types
from types import SimpleNamespace

import pytest

import supervisor.message_bus as message_bus
from ouroboros.projects_registry import MIRRORED_ANSWER_MAX_CHARS, mirrored_answer
from tests.test_place_conversation_work import host as host

ANSWER = "**Done: PR #7 merged.**\n\n## What changed\n\n- one\n- two\n"


def _result(**overrides):
    row = {"result": ANSWER, "terminal_origin": "model_final"}
    row.update(overrides)
    return row


@pytest.mark.parametrize("phase", ["done", "error", "cancelled"])
def test_model_final_answer_is_mirrored_whole_for_every_terminal_phase(phase):
    # The mind's own words ride the row uncut, whatever word the host folded:
    # a Failed task that explains itself is still Ouroboros speaking.
    assert mirrored_answer(_result(), phase) == {"completion_answer": ANSWER.strip()}


@pytest.mark.parametrize("result, phase", [
    (_result(terminal_origin="host_salvage"), "error"),   # preserved bytes are not a final answer
    (_result(terminal_origin="host_notice"), "error"),    # the host's own notice is not his voice
    (_result(terminal_origin=""), "done"),                # unknown authorship is never assumed
    (_result(), ""),
    (None, "done"),
])
def test_everything_else_keeps_the_row_a_pointer(result, phase):
    assert mirrored_answer(result, phase) == {}


def test_the_ceiling_is_inclusive_and_nothing_is_ever_cut():
    exact = "y" * MIRRORED_ANSWER_MAX_CHARS
    assert mirrored_answer(_result(result=exact), "done") == {"completion_answer": exact}


def _enqueue_row(tmp_path, monkeypatch, result, title="Ship release"):
    from ouroboros.project_dialogue import enqueue_project_completion_summary
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "launch", name="Launch")
    bind_task_to_project(tmp_path, "root-project", project["id"], project["chat_id"],
                         origin={"absent": "system"})
    queued = []
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery",
                        lambda _root, event, **_kw: queued.append(dict(event)) or True)
    ctx = types.SimpleNamespace(DRIVE_ROOT=tmp_path)
    root = {"id": "root-project", "project_id": "launch", "title": title,
            "chat_id": project["chat_id"]}
    row = {"task_id": "root-project", "status": "completed", "project_id": "launch",
           "title": title, **result}
    done = {"status": "completed", "outcome_axes": {"execution": {"status": "ok"}}}
    assert enqueue_project_completion_summary(
        ctx.DRIVE_ROOT, {"status": "completed"}, "root-project", root, row, done) is True
    return queued[0]


def test_the_row_carries_the_answer_and_its_text_does_not_change(tmp_path, monkeypatch):
    mirrored = _enqueue_row(tmp_path / "a", monkeypatch, _result())
    pointer = _enqueue_row(tmp_path / "b", monkeypatch, _result(terminal_origin="host_salvage"))

    assert mirrored["progress_meta"]["completion_answer"] == ANSWER.strip()
    assert mirrored["progress_meta"]["outcome_axes"]["execution"]["status"] == "ok"
    assert "reply_to" not in mirrored["progress_meta"]  # system-origin work has no invented owner quote
    assert mirrored["role"] == "system"
    assert mirrored["system_type"] == "project_completion_summary"
    # Telegram, the model's own context and older clients read `text` alone: the answer never leaks into it,
    # and it invites nothing, since the row's Project reference is its door (owner 17.10, Q2 C).
    assert mirrored["text"] == "Launch › Ship release · Done"
    assert "PR #7" not in mirrored["text"]
    # Without a model-authored answer the key is ABSENT, not empty; so is the origin of work no place started.
    assert "completion_answer" not in pointer["progress_meta"]
    assert "place_origin" not in mirrored["progress_meta"]


def test_the_answer_survives_live_frame_durable_row_and_history_replay(monkeypatch, tmp_path):
    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.project_dialogue import build_owner_message_ref
    # The request itself can quote an older message. The answer quotes this request.
    origin = message_bus.log_chat("in", 1, 7, "Ship the release", client_message_id="owner-request",
                                  message_meta={"reply_to": {"address": "task:older", "kind": "work_card"}})
    origin_ref = build_owner_message_ref(chat_id=1, client_message_id="owner-request",
                                         text=origin["text"], ts=origin["ts"])
    event = _enqueue_row(tmp_path, monkeypatch, _result(origin_message_ref=origin_ref,
        outcome_axes={"objective": {"status": "pass", "source": "author_acceptance"}}))
    facts = {key: event["progress_meta"][key] for key in ("outcome_axes", "reply_to")}
    assert facts["reply_to"]["address"] == format_address(row_address(origin))
    assert facts["reply_to"]["snippet"] == "Ship the release"
    message_bus.send_with_budget(
        1, "Launch › Ship release · Done",
        task_id="root-project", role="system", system_type="project_completion_summary",
        progress_meta={**facts, "project_id": "launch", "project_name": "Launch",
                       "target_label": "Launch › Ship release", "status": "completed",
                       "completion_answer": ANSWER,
                       "completion_notice": {"neutral": True, "detail": "", "phase": "warn", "salvage": "",
                                             "cause": "The recorded reason has no description yet.",
                                             "undescribed": ["future_reason"]},
                       "terminal_time": {"v": 1, "source": "executor_terminal", "occurred_at": "2026-09-24T18:18:27Z"}},
    )

    live = next(frame for frame in frames if frame.get("type") == "chat")
    assert live["terminal_time"]["occurred_at"] == "2026-09-24T18:18:27Z"
    assert live["completion_answer"] == ANSWER
    assert live["role"] == "system"   # the wire voice is unchanged: one ending, one ring

    durable = dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
    stored = next(row for row in durable if row.get("type") == "project_completion_summary")
    assert stored["completion_answer"] == ANSWER
    assert stored["text"] == "Launch › Ship release · Done"

    from ouroboros.gateway.history import make_chat_history_endpoint

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1", "limit": "20"})))
    replayed = next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                    if row.get("system_type") == "project_completion_summary")
    # Markdown in the answer is NOT normalised away: the read-side plain
    # normalisation of lifecycle rows applies to `text` only.
    assert replayed["completion_answer"] == ANSWER
    assert replayed["text"] == stored["text"]
    assert replayed["terminal_time"] == stored["terminal_time"] == live["terminal_time"]
    for key in ("outcome_axes", "reply_to"):
        assert replayed[key] == stored[key] == live[key] == facts[key]
    assert replayed["completion_notice"] == stored["completion_notice"] == live["completion_notice"] == {
        "neutral": True, "detail": "", "phase": "warn", "salvage": "",
        "cause": "The recorded reason has no description yet.", "undescribed": ["future_reason"]}


_EMPTY = "Empty tables now export as a header-only CSV."


@pytest.mark.parametrize("sentence", [_EMPTY, _EMPTY + "\n\n42 rows at /tmp/export.csv. The owner checks next.",
                                      "Empty tables export, e.g. CSV and JSON. Done.", "   ", None])
def test_the_roots_closing_sentence_rides_its_row_live_durable_and_replayed(monkeypatch, tmp_path, sentence):
    """The portal of a work that moved into a Project settles from this row, not from the task record, so the
    root's own closing sentence (``wake_summary``) rides it whole or not at all (DESIGN "Work portal")."""
    event = _enqueue_row(tmp_path / "queued", monkeypatch,
                         _result(**({"wake_summary": sentence} if sentence is not None else {})))
    meta = event["progress_meta"]
    if not (sentence or "").strip():
        assert "wake_summary" not in meta  # no sentence recorded: ABSENT, never empty or invented
        return
    assert meta["wake_summary"] == sentence
    assert event["text"] == "Launch › Ship release · Done"  # the row's own text does not change
    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    dialogue_test.confirm_first_use(tmp_path)  # Main's first use is confirmed before its first saved row
    message_bus.send_with_budget(1, event["text"], task_id="root-project", role="system",
                                 system_type="project_completion_summary", progress_meta=meta)
    live = next(frame for frame in frames if frame.get("type") == "chat")
    stored = next(row for row in dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
                  if row.get("type") == "project_completion_summary")
    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    replayed = next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                    if row.get("system_type") == "project_completion_summary")
    assert live["wake_summary"] == stored["wake_summary"] == sentence
    from ouroboros.gateway.ws import _encode
    # Main's real insertion and decode keep only the whole gist; each read projects its sentence and longer line anew.
    shown = [(row["wake_summary"], row.get("wake_line")) for row in (json.loads(_encode(live)), replayed)]
    line = "Empty tables export, e.g. CSV and JSON." if "e.g." in sentence else None
    assert shown == [(_EMPTY if line is None else "Empty tables export, e.g.", line)] * 2
    assert "wake_line" not in stored


_SCHEDULED = {"schedule_occurrence": {"schedule_id": "weekly", "token": "t1"}}  # a run its sentence names
_HEADING = "Итог\n\n**Готово**, в т. ч. таблицы. Ошибок нет."
_APART = ["Ready!", "Ready! also checked the tables."]


@pytest.mark.parametrize("title, metadata, gist, name, task_name, mark, kept, head", [
    # The producer cut the name (task_finalization: heading and Markdown included): one plain line.
    ("", _SCHEDULED, _HEADING, "Итог\n\n**Готово**, в т.", "Итог Готово, в т.", True, True, ["Итог Готово, в т. ч. таблицы.", ""]),
    # The same row stored before the mark existed: the name, its line apart.
    ("", _SCHEDULED, _HEADING, "Итог\n\n**Готово**, в т.", "Итог Готово, в т.", True, False,
     ["Итог Готово, в т.", "Итог\n\n**Готово**, в т. ч. таблицы."]),
    # An authored title, or an ordinary root's coined name, of the sentence's own words; a name sharing 79 characters.
    ("Ready!", _SCHEDULED, "Ready! also checked the tables. Next.", "Ready!", "Ready!", None, True, _APART),
    ("", {}, "Ready! also checked the tables. Next.", "Ready!", "Ready!", None, True, _APART),
    ("", _SCHEDULED, "a" * 90 + ". and on. Next.", "a" * 90 + " other", "a" * 79 + "…", None, True,
     ["a" * 79 + "…", "a" * 90 + ". and on."]),
    # One whole sentence past the presented name's 80 characters: said whole, once.
    ("", _SCHEDULED, "a" * 90 + ".", "a" * 90 + ".", "a" * 79 + "…", True, True, ["a" * 90 + ".", ""]),
])
def test_a_portal_says_its_closing_line_once_only_on_its_producers_word_on_the_real_mirror_path(
        monkeypatch, tmp_path, title, metadata, gist, name, task_name, mark, kept, head):
    """Keep the words after an abbreviation (#4054). The real Main path: publication, the bus's insertion, the
    stored row, a history read with no result to read and again after a later name of the same attempt, then a raw
    task_named and an older room row of the work before and after them, or a reopened Main's start row alone. The portal
    reads only its row's own frozen facts, so its head is one plain line or its name; the stored row keeps the whole gist."""
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.ws import _encode
    from ouroboros.task_results import write_task_result
    from tests.test_gateway_history import _browser

    event = _enqueue_row(tmp_path / "queued", monkeypatch, _result(wake_summary=gist, suggested_name=name, metadata=metadata),
                         title=title)
    meta = event["progress_meta"]
    assert (meta["task_name"], meta.get("named_by_summary")) == (task_name, mark)
    if not kept:
        del meta["named_by_summary"]
    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    dialogue_test.confirm_first_use(tmp_path)
    message_bus.send_with_budget(1, event["text"], task_id="root-project", role="system",
                                 system_type="project_completion_summary", progress_meta=meta)
    live = json.loads(_encode(next(frame for frame in frames if frame.get("type") == "chat")))

    def replayed():
        response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
        return next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                    if row.get("system_type") == "project_completion_summary")

    unread = replayed()
    write_task_result(tmp_path, "root-project", "completed", suggested_name="A later name", title="A later name",
                      wake_summary=gist)  # the same attempt renamed after its row was published
    later = replayed()
    portal = [live, unread, later]
    assert all(row.get("named_by_summary") == meta.get("named_by_summary") and "title" not in row
               and row["task_name"] == task_name for row in portal), "no later result gives the frozen row an origin"
    # The raw name before and after the row where it is the row's own (a task_named, an older room row); a reopened Main
    # has only its start row's name, or none.
    for told in ({"name": name if mark or len(name) < 80 else "", "late_name": True, "start": "Таблицы"},
                 {"start": "Таблицы"}, {}):
        shown = _browser(portal, portal=True, **told)
        assert shown["heads"] == [head] * 3, (told, shown["heads"])
    assert "**" not in head[0] and "\n" not in head[0]
    stored = next(row for row in dialogue_test.log_rows(tmp_path / "logs" / "chat.jsonl")
                  if row.get("type") == "project_completion_summary")
    assert (stored["wake_summary"], stored.get("named_by_summary"), "wake_line" in stored) == (
        gist, meta.get("named_by_summary"), False)


@pytest.mark.usefixtures("provider_catalog_offline")
def test_a_place_born_roots_origin_rides_its_completion_row_and_detail_as_its_census_says(host, monkeypatch):
    """A place-born Project root's Main portal reads ``place_origin`` from the census while it runs, then from this
    row and its task detail. Real path: the owed unit, the real enqueue, the supervisor's bus consumer and sender."""
    import time
    from collections import deque
    from starlette.requests import Request
    from ouroboros import server_liveness
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.gateway.tasks import _task_get_response
    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_activity_facts import card_facts
    from ouroboros.task_results import STATUS_COMPLETED, write_task_result
    from ouroboros.terminal_projection import SETTLEMENT_DEFERRED, main_delivery_recorded, settle_terminal_projection
    from ouroboros.utils import append_jsonl
    from supervisor import events_chat_delivery as delivery, terminal_delivery
    from supervisor.event_observation import ObservedEventQueue
    from tests.test_dialogue_retry import bridge
    from tests.test_place_conversation_work import promote

    def detail(task_id):
        return json.loads(_task_get_response(Request({
            "type": "http", "method": "GET", "path": f"/api/tasks/{task_id}", "path_params": {"task_id": task_id},
            "query_string": b"", "headers": [], "app": SimpleNamespace(state=SimpleNamespace(drive_root=world.data))})).body)

    world = host()
    task = promote(world)  # the real producer: a place focus's start_task through promote_chat_to_task
    origin = card_facts(task).get("place_origin")  # the live census's own carrier while the work runs
    assert origin and origin["place_id"] == world.place.place_id, origin
    project = create_project(world.data, "launch", name="Launch")
    bind_task_to_project(world.data, task["id"], project["id"], project["chat_id"], origin={"absent": "system"})
    root = {**task, "project_id": project["id"], "chat_id": project["chat_id"], "root_task_id": task["id"]}
    stored = write_task_result(world.data, task["id"], STATUS_COMPLETED, root_task_id=task["id"],
                               project_id=project["id"], metadata=task["metadata"], **_result())
    frames, bus = bridge(world.data, monkeypatch), ObservedEventQueue()  # only the transport is the test's own sink
    for name, value in (("_DELIVERED_MESSAGE_IDS", deque(maxlen=256)), ("_ACTIVE_DELIVERIES", set()),
                        ("_DEFERRED_DELIVERIES", set())):
        monkeypatch.setattr(delivery, name, value)
    monkeypatch.setattr("supervisor.workers.get_event_q", lambda **_kw: bus)
    ctx = SimpleNamespace(DRIVE_ROOT=world.data, RUNNING={}, EVENT_Q=bus, append_jsonl=append_jsonl,
                          send_with_budget=message_bus.send_with_budget)
    done = {"chat_id": 1, "status": "completed", "outcome_axes": {"execution": {"status": "ok"}}}
    assert append_terminal_task_projection(world.data, task["id"], root, stored, done)  # the owed unit, durable first
    assert settle_terminal_projection(world.data, task["id"], task=root, event_queue=bus) == SETTLEMENT_DEFERRED
    did = f"project-completion:{task['id']}"
    owed = next(row for row in terminal_delivery.pending_deliveries(world.data) if row.get("delivery_id") == did)
    server_liveness.drain_worker_events(bus, ctx, [time.monotonic(), {}, time.thread_time(), None],
                                       on_restart=lambda *_: pytest.fail("no restart event"))
    assert main_delivery_recorded(world.data, did, task_id=task["id"]), "the sender's own receipt settles the debt"
    assert all(row.get("delivery_id") != did for row in terminal_delivery.pending_deliveries(world.data))
    response = asyncio.run(make_chat_history_endpoint(world.data)(SimpleNamespace(query_params={"chat_id": "1"})))
    carriers = {
        "owed event": owed["progress_meta"],
        "live frame": next(frame for frame in frames if frame.get("system_type") == "project_completion_summary"),
        "durable row": next(row for row in dialogue_test.log_rows(world.data / "logs" / "chat.jsonl")
                            if row.get("type") == "project_completion_summary"),
        "history reload": next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                               if row.get("system_type") == "project_completion_summary"),
        "task detail": detail(task["id"]),
    }
    assert {name: row.get("place_origin") for name, row in carriers.items()} == dict.fromkeys(carriers, origin)
    write_task_result(world.data, "plain-root", STATUS_COMPLETED, root_task_id="plain-root", result="Done.")
    assert "place_origin" not in detail("plain-root"), "work no place started: absent, never empty"


def test_a_row_without_the_key_replays_without_it(monkeypatch, tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir(parents=True)
    dialogue_test.confirm_first_use(tmp_path)  # Main's first use is confirmed before its first saved row
    (logs / "chat.jsonl").write_text(json.dumps({
        "ts": "2026-08-21T00:00:03Z", "direction": "system", "chat_id": 1,
        "type": "project_completion_summary", "task_id": "root-project", "project_id": "launch",
        "project_name": "Launch", "target_label": "Launch › Ship release", "status": "completed",
        "text": "Launch › Ship release · Completed",
    }) + "\n", encoding="utf-8")

    from ouroboros.gateway.history import make_chat_history_endpoint

    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1"})))
    row = json.loads(response.body.decode("utf-8"))["messages"][0]
    assert "completion_answer" not in row and "place_origin" not in row


def test_moved_direct_completion_uses_bound_main_request_without_a_result_origin(tmp_path, monkeypatch):
    from ouroboros.chat_references import reference_from_row
    from ouroboros.project_dialogue import build_owner_message_ref, enqueue_project_completion_summary
    from ouroboros.projects_registry import create_project, bind_task_to_project
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})
    origin = message_bus.log_chat("in", 1, 7, "Move this work", client_message_id="request")
    ref = build_owner_message_ref(chat_id=1, client_message_id="request", text=origin["text"], ts=origin["ts"])
    project = create_project(tmp_path, "room", name="Room")
    bind_task_to_project(tmp_path, "moved", "room", project["chat_id"], origin={"ref": ref, "text": origin["text"]})
    queued = []
    monkeypatch.setattr("supervisor.terminal_delivery.enqueue_terminal_delivery",
                        lambda root, event, **kwargs: queued.append(event) or True)
    assert enqueue_project_completion_summary(tmp_path, {}, "moved",
        {"id": "moved", "_is_direct_chat": True, "project_id": "room", "chat_id": 1},
        {"status": "failed", "project_id": "room", "result": "Explanation", "terminal_origin": "model_final",
         "outcome_axes": {"execution": {"status": "infra_failed"}}}, {})
    assert queued[0]["progress_meta"]["reply_to"] == reference_from_row(origin)
    assert queued[0]["progress_meta"]["outcome_axes"]["execution"]["status"] == "infra_failed"


@pytest.mark.parametrize("reason, salvaged", [("worker_crash_signal", False), ("example_new_reason", True)])
def test_a_no_answer_ending_carries_its_web_facts_beside_its_unchanged_text(tmp_path, monkeypatch, reason, salvaged):
    """Owner 1A/2A (21.10): Main's row for an ending with no authored answer carries the work's own name and a cause
    the web row can say (a typed code with no sentence yet reads neutrally, the exact code beside it for details);
    its text, Telegram's notice detail and the answered-row limitation keep the canonical words and the exact code."""
    from ouroboros import outcomes
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    result = {"status": "failed", "reason_code": reason, "outcome_axes": outcomes.terminal_outcome_axes(
        lifecycle="failed", execution=outcomes.EXECUTION_INFRA_FAILED, reason_code=reason, review_trigger="worker_terminal")}
    result.update({"terminal_origin": "host_salvage", "result": "Two update scenarios remain unchecked."} if salvaged
                  else {"result": "❌ worker process crashed (signal 9)."})
    event = _enqueue_row(tmp_path, monkeypatch, result)
    meta, known = event["progress_meta"], reason in TASK_CAUSE_PHRASES
    canonical = f"{TASK_CAUSE_PHRASES[reason]}." if known else f"{reason}."
    salvage = ("Preserved intermediate output (not a final answer): Two update scenarios remain unchecked."
               if salvaged else "")
    assert event["text"] == "Launch › Ship release · Failed\n" + " ".join(p for p in (canonical, salvage) if p)
    assert (meta["task_name"], meta["project_name"]) == ("Ship release", "Launch")
    assert "completion_answer" not in meta and meta["completion_reason"] == canonical
    notice = meta["completion_notice"]
    assert (notice["phase"], notice["detail"], notice["salvage"]) == ("error", canonical, salvage)
    assert notice["cause"] == (canonical if known else TASK_CAUSE_PHRASES["reason_undescribed"])
    assert notice["undescribed"] == ([] if known else [reason])

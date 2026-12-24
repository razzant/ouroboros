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
    # a Failed or cut-off task that explains itself is still Ouroboros speaking.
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


def _enqueue_row(tmp_path, monkeypatch, result, title="Ship release", *, before=None):
    from ouroboros.project_dialogue import enqueue_project_completion_summary
    from ouroboros.projects_registry import bind_task_to_project, create_project

    project = create_project(tmp_path, "launch", name="Launch")
    bind_task_to_project(tmp_path, "root-project", project["id"], project["chat_id"],
                         origin={"absent": "system"})
    if before:
        before(project)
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
    assert event["text"] == "Launch › Ship release · Stopped\n" + " ".join(p for p in (canonical, salvage) if p)
    assert (meta["task_name"], meta["project_name"]) == ("Ship release", "Launch")
    assert "completion_answer" not in meta and meta["completion_reason"] == canonical
    notice = meta["completion_notice"]
    assert (notice["phase"], notice["detail"], notice["salvage"]) == ("cancelled", canonical, salvage)
    assert notice["cause"] == (canonical if known else TASK_CAUSE_PHRASES["reason_undescribed"])
    assert notice["undescribed"] == ([] if known else [reason])


@pytest.mark.parametrize("artifacts, phase", [("missing", "warn"), ("not_applicable", "done")])
def test_a_delivered_answer_cut_in_its_packaging_reaches_main_with_the_hosts_own_reading(tmp_path, monkeypatch, artifacts, phase):
    """The copy names no recovery, so its axes alone would read as a work that gave nothing: it states the phase and the
    cause the host read from the whole record, and the open portal takes them (``web/tests/work_portal.test.js``)."""
    reason = "finalization_incomplete"
    meta = _enqueue_row(tmp_path, monkeypatch, {
        "status": "failed", "reason_code": reason, "result": "The audit is complete.", "terminal_origin": "model_final",
        "finalization_recovery": {"cause": "app_stop", "answer": "delivered", "delivery_bound": True, "attempt": 1},
        "outcome_axes": {"lifecycle": {"status": "failed"}, "execution": {"status": "infra_failed", "reason_code": reason},
                         "artifacts": {"status": artifacts}}})["progress_meta"]
    assert "finalization_recovery" not in meta and meta["completion_answer"] == "The audit is complete."
    assert meta["completion_notice"]["phase"] == phase
    assert meta["completion_notice"]["cause"].startswith("The answer was delivered. The task stopped before")


def _main_ending(root):
    """Main's saved ending row as a page reads it now."""
    from ouroboros.gateway.history import make_chat_history_endpoint

    response = asyncio.run(make_chat_history_endpoint(root)(SimpleNamespace(query_params={"chat_id": "1"})))
    return next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                if row.get("system_type") == "project_completion_summary")


def _cut_off(**overrides):
    from ouroboros import outcomes

    reason = "provider_unavailable"
    return {"status": "failed", "reason_code": reason, "result": "", "task_attempt": 0, **overrides,
            "outcome_axes": outcomes.terminal_outcome_axes(lifecycle="failed", execution=outcomes.EXECUTION_INFRA_FAILED,
                                                           reason_code=reason, review_trigger="worker_terminal")}


_STOP = {"action": "stop", "rationale": "Two checks remain."}


@pytest.mark.parametrize("ended, cause", [(_cut_off(), "provider_unavailable"), ({
    "status": "completed", "reason_code": "final_message", "result": "I stopped here.", "terminal_origin": "model_final",
    "task_attempt": 0, "task_completion": _STOP, "outcome_axes": {
        "lifecycle": {"status": "completed"},
        "execution": {"status": "ok", "reason_code": "final_message", "task_completion": _STOP},
        "objective": {"status": "fail", "source": "task_completion", "reason": "author_stop"}}}, "author_stop")])
def test_an_unfinished_works_row_carries_its_cards_offer_live_and_afresh_on_every_read(tmp_path, monkeypatch, ended, cause):
    """The person who reads a cut-off work's ending in Main continues it from there (DESIGN "Project completion
    mirror"): the row is sent with the offer its card has, and a later read states what became of it, from the work's
    own record, never from the row's saved copy. The row of a work that stopped itself with an answer draws no button
    (``work_portal.test.js``), yet it says what continued it: the row above it follows that chain to its last link."""
    from ouroboros.owner_continue import continuation_offer
    from ouroboros.task_results import load_task_result, write_task_result

    dialogue_test.confirm_first_use(tmp_path)
    event = _enqueue_row(tmp_path, monkeypatch, ended)
    write_task_result(tmp_path, "root-project", ended["status"], project_id="launch", chat_id=2, title="Ship release",
                      **{key: value for key, value in ended.items() if key != "status"})
    sent = event["progress_meta"]["continuation_offer"]
    assert (sent["eligible"], sent["cause"]) == (True, cause)
    assert ("completion_answer" in event["progress_meta"]) == (cause == "author_stop")
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    bridge, frames = message_bus.LocalChatBridge({}), []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    message_bus.send_with_budget(1, event["text"], task_id="root-project", role="system",
                                 system_type="project_completion_summary", progress_meta=event["progress_meta"])
    live = next(frame for frame in frames if frame.get("type") == "chat")
    row = _main_ending(tmp_path)
    stored = load_task_result(tmp_path, "root-project")
    assert live["continuation_offer"] == sent
    assert row["continuation_offer"] == continuation_offer(stored, "root-project") and row["continuation_offer"]["eligible"]

    write_task_result(tmp_path, "root-project", ended["status"],
                      continued_by={"successor_task_id": "root-project-c1", "action_nonce": "n1", "state": "admitted"})
    went_on = _main_ending(tmp_path)
    assert went_on["continuation_offer"] == {"eligible": False, "refusal": "already_continued",
                                             "successor_task_id": "root-project-c1", "state": "admitted"}
    assert [went_on[key] for key in ("text", "completion_notice", "terminal_time")] == \
        [row[key] for key in ("text", "completion_notice", "terminal_time")], "the attempt keeps its word, cause and time"


def test_an_authored_ending_offers_nothing_in_main_and_a_refused_one_no_button(tmp_path, monkeypatch):
    from ouroboros.owner_continue import continuation_offer

    answered = _enqueue_row(tmp_path / "a", monkeypatch, _result())["progress_meta"]
    refused = _cut_off(deadline_at="2020-01-01T00:00:00+00:00")
    assert continuation_offer(refused, "root-project")["refusal"] == "hard_limit_reached"
    ended = _enqueue_row(tmp_path / "b", monkeypatch, refused)["progress_meta"]
    assert "continuation_offer" not in answered and "continuation_offer" not in ended


@pytest.mark.parametrize("facts, phase", [
    (_cut_off(), "cancelled"),
    ({"status": "completed", "outcome_axes": {"execution": {"status": "ok"}, "artifacts": {"status": "missing"}}}, "warn"),
    ({"status": "completed", "outcome_axes": {"execution": {"status": "ok"}, "review": {"status": "fail"}}}, "error"),
    ({}, "error"),  # its facts cannot say: the published word stays
])
def test_a_red_ending_row_saved_before_reads_by_todays_rule_everywhere_it_is_drawn(tmp_path, facts, phase):
    """Before, ``error`` also named cut-off work and a delivered answer whose files were lost. The feed and the search
    results read such a row by the one rule of today, from the row's own facts; its published text is never rewritten."""
    from ouroboros.gateway.chat_search import search_room

    dialogue_test.confirm_first_use(tmp_path)
    saved = {"ts": "2026-12-16T00:00:03Z", "direction": "system", "chat_id": 1, "type": "project_completion_summary",
             "task_id": "root-project", "project_id": "launch", "project_name": "Launch", "task_name": "Ship release",
             "text": "Launch › Ship release · Failed", **facts,
             "completion_notice": {"neutral": False, "detail": "", "phase": "error", "cause": "What happened."}}
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "chat.jsonl").write_text(json.dumps(saved) + "\n", encoding="utf-8")
    row = _main_ending(tmp_path)
    assert (row["completion_notice"]["phase"], row["completion_notice"]["cause"]) == (phase, "What happened.")
    assert row["text"] == saved["text"]
    [found] = search_room(tmp_path, 1, "ship release")["candidates"]
    assert found["completion_notice"] == row["completion_notice"]


@pytest.mark.parametrize("facts, notice, cause", [
    (_cut_off(), {"phase": "error", "cause": ""}, "The task was cut off before it could finish, and no cause was recorded."),
    (_cut_off(), {"phase": "error"}, None),  # older than the stated cause: its own text carries it
    ({"status": "cancelled", "cancel_origin": {"source": "http_single", "stop_policy": "immediate"}},
     {"phase": "cancelled", "cause": ""}, ""),  # a person's Stop may stand alone
    ({"status": "completed", "outcome_axes": {"review": {"status": "fail"}}}, {"phase": "error", "cause": ""}, ""),
])
def test_a_saved_cut_off_row_that_stated_no_cause_says_so(facts, notice, cause):
    from ouroboros.outcome_ending import recorded_notice

    assert recorded_notice({**facts, "completion_notice": notice}).get("cause") == cause


def _deliver(root, monkeypatch, chat_id, text, *, ts, task_id="root-project", delivery_id=""):
    """A saved row of ``chat_id`` delivering ``text``, named as an answer's delivery names it: by the id of its
    bytes (``delivery_id_for``), or ``delivery_id`` (a Stop receipt's). Returns its address."""
    from ouroboros.chat_chain import format_address, row_address
    from supervisor.terminal_delivery import delivery_id_for

    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = lambda _frame: None
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    did = delivery_id or delivery_id_for(task_id, text)
    message_bus.send_with_budget(chat_id, text, task_id=task_id, ts=ts, progress_meta={"delivery_id": did})
    return format_address(row_address(next(row for row in dialogue_test.chat_rows(root) if row.get("ts") == ts)))


def test_a_done_row_leaves_what_asks_nothing_of_its_reader_to_the_works_card(tmp_path, monkeypatch):
    """A red check, a result nothing examined, undecided helpers and leftover files keep a work Done (owner, 9 Nov
    2026), yet a person read them under 116 of 293 Done rows of one week. The canonical text and the card keep them;
    a real limitation and a scan that failed still reach Main."""
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES, _completion_verdict

    quiet, limited, unknown = tmp_path / "quiet", tmp_path / "limited", tmp_path / "unknown"
    for root in (quiet, limited, unknown):
        root.mkdir()
        dialogue_test.confirm_first_use(root)
    axes = {"lifecycle": {"status": "completed"},
            "execution": {"status": "ok", "mutation_attribution": {"uncommitted_remainder": {"state": "known", "count": 2}}},
            "objective": {"status": "pass", "warnings": ["verification_red_unreconciled", "receipt_absent", "children_undecided"]}}
    result = _result(outcome_axes=axes)
    event = _enqueue_row(quiet, monkeypatch, result)
    notice = event["progress_meta"]["completion_notice"]
    assert (notice["cause"], notice["detail"], notice["neutral"]) == ("", "", True)
    assert "completion_reason" not in event["progress_meta"], "a row without a cause falls back to its reason"
    card = _completion_verdict(result, {})
    assert "2 uncommitted files" in card and TASK_CAUSE_PHRASES["receipt_absent"].rstrip(".") in card
    assert event["text"] == f"Launch › Ship release · Done\n{card}", "my own history reads the whole record"

    axes["execution"]["plan_review"] = "awaiting"
    said = TASK_CAUSE_PHRASES["plan_review_awaiting"].rstrip(".")
    meta = _enqueue_row(limited, monkeypatch, _result(outcome_axes=axes))["progress_meta"]
    assert meta["completion_notice"]["cause"].rstrip(".") == meta["completion_reason"].rstrip(".") == said

    del axes["execution"]["plan_review"]
    axes["execution"]["mutation_attribution"]["uncommitted_remainder"] = {"state": "unknown"}
    meta = _enqueue_row(unknown, monkeypatch, _result(outcome_axes=axes))["progress_meta"]
    assert meta["completion_notice"]["cause"] == "Uncommitted files in the saved candidate could not be checked."


@pytest.mark.parametrize("deliveries", [1, 0, 2])
def test_the_copy_names_the_one_row_that_delivered_its_answer(tmp_path, monkeypatch, deliveries):
    """Its Project reference lands on the answer's own row (DESIGN "Project completion mirror"): the row whose delivery
    id is this answer's, found by identity alone. None, or two, leave it unknown, and the key is ABSENT."""
    dialogue_test.confirm_first_use(tmp_path)
    delivered = []

    def deliver(project):
        # The same work's other words, delivered just before, are never taken for its answer.
        _deliver(tmp_path, monkeypatch, project["chat_id"], "Merging now.", ts="2025-01-02T03:04:05.000000+00:00")
        delivered.extend(_deliver(tmp_path, monkeypatch, project["chat_id"], ANSWER,
                                  ts=f"2025-01-02T03:04:0{6 + n}.000000+00:00") for n in range(deliveries))

    event = _enqueue_row(tmp_path, monkeypatch, _result(), before=deliver)
    assert event["progress_meta"].get("project_row_address") == (delivered[0] if deliveries == 1 else None)
    assert event["text"] == "Launch › Ship release · Done"  # what Telegram and Main's own context read is unchanged


@pytest.mark.parametrize("ending", ["stop", "host_salvage", "host_notice", "recovered"])
def test_only_an_authored_answer_names_its_row(tmp_path, monkeypatch, ending):
    """A Stop receipt or host-written text is no answer to open, so the copy's door lands on its work (DESIGN "Project
    completion mirror") even where the room holds the row that delivered that receipt or text. An authored answer the
    host recovered keeps its row, whatever status the ending folded."""
    from ouroboros.project_completion_facts import answer_row
    from ouroboros.projects_registry import create_project
    from supervisor.terminal_delivery import delivery_id_for

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    ts = "2025-01-02T03:04:05.000000+00:00"
    if ending == "stop":
        receipt = "cancel:root-project:episode-1"
        _deliver(tmp_path, monkeypatch, project["chat_id"], "Stopped.", ts=ts, delivery_id=receipt)
        row = _result(status="cancelled", cancel_receipt={"settled_status": "cancelled", "delivery_id": receipt},
                      cancel_origin={"request_id": "episode-1"})
    elif ending == "recovered":
        address = _deliver(tmp_path, monkeypatch, project["chat_id"], ANSWER, ts=ts)
        row = _result(status="failed", reason_code="finalization_incomplete",
                      finalization_recovery={"delivery_id": delivery_id_for("root-project", ANSWER)})
    else:
        _deliver(tmp_path, monkeypatch, project["chat_id"], ANSWER, ts=ts)
        row = _result(status="completed", terminal_origin=ending)
    expected = {"project_row_address": address} if ending == "recovered" else {}
    assert answer_row(tmp_path, {**row, "task_id": "root-project"}) == expected


@pytest.mark.parametrize("kept", [False, True], ids=["current", "kept_copy"])
def test_an_answer_delivered_with_its_custody_rows_still_names_its_own_row(tmp_path, monkeypatch, kept):
    """An authored final that leaves work open is delivered with its custody notice and retained work as rows of their
    own, whose ids extend the answer's (``bundled_rows``): no second delivery of it. The copy's door still opens the
    answer's own row, by the current answer's id and from the whole answer an older copy kept."""
    from ouroboros.owner_stop_receipt import EVENT_FIELD
    from ouroboros.project_completion_facts import answer_row, copied_answer_row
    from ouroboros.projects_registry import create_project
    from supervisor.events_chat_delivery import bundled_rows
    from supervisor.terminal_delivery import delivery_id_for

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    words, did = "Done: PR #7 merged.", delivery_id_for("root-project", "Done: PR #7 merged.")
    _answer, rows = bundled_rows({"task_id": "root-project", "text": words, "delivery_id": did,
                                  "terminal_custody_notice": "Delegated work is still open.",
                                  EVENT_FIELD: {"text": "Kept: the open run's files."}})
    assert [row["delivery_id"] for row in rows] == [f"{did}:custody_notice", f"{did}:retained_work"]
    address = _deliver(tmp_path, monkeypatch, project["chat_id"], words, ts="2025-01-02T03:04:05.000000+00:00")
    for n, row in enumerate(rows):
        _deliver(tmp_path, monkeypatch, project["chat_id"], row["text"], ts=f"2025-01-02T03:04:0{6 + n}.000000+00:00",
                 delivery_id=row["delivery_id"])
    copy = {"type": "project_completion_summary", "task_id": "root-project", "completion_answer": words}
    found = copied_answer_row(tmp_path, copy) if kept else answer_row(tmp_path, {**_result(result=words), "task_id": "root-project"})
    assert found == {"project_row_address": address}


def test_an_older_copy_of_one_of_two_finals_trimmed_alike_names_neither(tmp_path, monkeypatch):
    """Two attempts delivered words that differ only at their edges, which the copy trimmed (``mirrored_answer``): it
    could be either's, so its door lands on the work, never on the other attempt's row."""
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.projects_registry import create_project

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    for n, words in enumerate(("Done: PR #7 merged.", "Done: PR #7 merged.\n")):
        _deliver(tmp_path, monkeypatch, project["chat_id"], words, ts=f"2025-01-02T03:04:0{5 + n}.000000+00:00")
    message_bus.send_with_budget(1, "Launch › Ship release · Done", task_id="root-project", role="system",
                                 system_type="project_completion_summary",
                                 progress_meta={"project_id": "launch", "project_name": "Launch", "status": "completed",
                                                "completion_answer": "Done: PR #7 merged."})
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    copy = next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                if row.get("system_type") == "project_completion_summary")
    assert "project_row_address" not in copy


def test_an_answer_names_its_row_only_once_nothing_older_still_imports(tmp_path, monkeypatch):
    """The tail's one final 'Done' may be another attempt's while an older segment, still pending, holds the final
    'Done\\n' this copy trimmed, and the current answer's own id may have a second delivery there: neither names its
    row, and its door lands on its work, until the import ends. Two rows saved already are unknown at once."""
    from ouroboros import dialogue_store
    from ouroboros.project_completion_facts import answer_row, copied_answer_row, delivered_answer_address
    from ouroboros.projects_registry import create_project

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    done = _deliver(tmp_path, monkeypatch, project["chat_id"], "Done", ts="2025-01-02T03:04:05.000000+00:00")
    answer = _deliver(tmp_path, monkeypatch, project["chat_id"], ANSWER, ts="2025-01-02T03:04:06.000000+00:00",
                      task_id="later-root")
    for n in range(2):
        _deliver(tmp_path, monkeypatch, project["chat_id"], ANSWER, ts=f"2025-01-02T03:04:0{7 + n}.000000+00:00",
                 task_id="twice-root")
    copy = {"type": "project_completion_summary", "task_id": "root-project", "completion_answer": "Done"}
    exact, twice = {**_result(), "task_id": "later-root"}, {**_result(), "task_id": "twice-root"}
    assert copied_answer_row(tmp_path, copy) == {"project_row_address": done}
    assert answer_row(tmp_path, exact) == {"project_row_address": answer}
    with dialogue_store.transaction(tmp_path, write=True) as conn:
        conn.execute("INSERT INTO import_ledger (stream, name, base, size, state) "
                     "VALUES ('chat', 'chat_old.jsonl', 0, 1, 'pending')")
    assert copied_answer_row(tmp_path, copy) == {} and answer_row(tmp_path, exact) == {}
    with pytest.raises(dialogue_store.StoreMigrating):
        delivered_answer_address(tmp_path, exact)
    assert delivered_answer_address(tmp_path, twice) == ""
    with dialogue_store.transaction(tmp_path, write=True) as conn:
        conn.execute("UPDATE import_ledger SET state='done' WHERE name='chat_old.jsonl'")
    assert copied_answer_row(tmp_path, copy) == {"project_row_address": done}
    assert answer_row(tmp_path, exact) == {"project_row_address": answer}


def test_a_queued_copy_that_named_no_row_is_sent_naming_it_and_its_event_keeps_its_bytes(tmp_path, monkeypatch):
    """A Main copy queued before it named its answer's row, already carrying its typed notice (so no older view is
    added), is sent naming the row a history read derives (``copied_answer_row``): its door opens that answer at once,
    with no reload. The queued event itself is not rewritten."""
    from collections import deque

    from ouroboros.projects_registry import create_project
    from supervisor import events_chat_delivery as delivery

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    address = _deliver(tmp_path, monkeypatch, project["chat_id"], "Done: PR #7 merged.",
                       ts="2025-01-02T03:04:05.000000+00:00")
    frames, errors = [], []
    message_bus.get_bridge()._broadcast_fn = frames.append
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=1000))
    event = {"type": "send_message", "chat_id": 1, "task_id": "root-project", "text": "Launch › Ship release · Done",
             "role": "system", "system_type": "project_completion_summary",
             "progress_meta": {"project_id": "launch", "project_name": "Launch", "status": "completed",
                               "completion_answer": "Done: PR #7 merged.",
                               "completion_notice": {"neutral": True, "phase": "ok", "detail": "", "salvage": "",
                                                     "cause": ""}}}
    frozen = json.dumps(event, sort_keys=True)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, task_registry={}, send_with_budget=message_bus.send_with_budget,
                          append_jsonl=lambda *a: errors.append(a))
    delivery._handle_send_message(event, ctx)
    assert not errors
    live = next(frame for frame in frames if frame.get("system_type") == "project_completion_summary")
    assert live["project_row_address"] == address
    assert json.dumps(event, sort_keys=True) == frozen


@pytest.mark.parametrize("kept, delivered, rows, derived", [
    ("Done: PR #7 merged.", "Done: PR #7 merged.", 1, True),  # the copy kept the answer's exact bytes
    (ANSWER.strip(), ANSWER, 1, False),  # its edges were trimmed: another id, so the place stays unknown
    ("Done: PR #7 merged.", "Done: PR #7 merged.", 2, False),  # two rows delivered it: unknown, never the nearer
])
def test_an_older_copy_finds_its_answers_row_from_the_whole_answer_it_kept(tmp_path, monkeypatch, kept, delivered,
                                                                           rows, derived):
    """A Main copy saved before it named its answer's row derives the row when shown, from the whole answer it kept
    (``completion_answer``) by that text's delivery id; it is never written back."""
    from ouroboros.gateway.history import make_chat_history_endpoint
    from ouroboros.projects_registry import create_project

    dialogue_test.confirm_first_use(tmp_path)
    project = create_project(tmp_path, "launch", name="Launch")
    [address, *_] = [_deliver(tmp_path, monkeypatch, project["chat_id"], delivered,
                              ts=f"2025-01-02T03:04:0{5 + n}.000000+00:00") for n in range(rows)]
    message_bus.send_with_budget(1, "Launch › Ship release · Done", task_id="root-project", role="system",
                                 system_type="project_completion_summary",
                                 progress_meta={"project_id": "launch", "project_name": "Launch", "status": "completed",
                                                "completion_answer": kept})
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    copy = next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                if row.get("system_type") == "project_completion_summary")
    assert copy.get("project_row_address") == (address if derived else None)
    stored = next(row for row in dialogue_test.chat_rows(tmp_path) if row.get("type") == "project_completion_summary")
    assert "project_row_address" not in stored


def test_a_copy_that_names_its_answers_row_keeps_it_live_durable_and_replayed(tmp_path, monkeypatch):
    from ouroboros.gateway.history import make_chat_history_endpoint

    frames = []
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    dialogue_test.confirm_first_use(tmp_path)
    address = "row:7@2025-01-02T03:04:05+00:00#0123456789ab"
    message_bus.send_with_budget(1, "Launch › Ship release · Done", task_id="root-project", role="system",
                                 system_type="project_completion_summary",
                                 progress_meta={"project_id": "launch", "project_name": "Launch", "status": "completed",
                                                "completion_answer": ANSWER, "project_row_address": address})
    live = next(frame for frame in frames if frame.get("type") == "chat")
    stored = next(row for row in dialogue_test.chat_rows(tmp_path) if row.get("type") == "project_completion_summary")
    response = asyncio.run(make_chat_history_endpoint(tmp_path)(SimpleNamespace(query_params={"chat_id": "1"})))
    replayed = next(row for row in json.loads(response.body.decode("utf-8"))["messages"]
                    if row.get("system_type") == "project_completion_summary")
    assert live["project_row_address"] == stored["project_row_address"] == replayed["project_row_address"] == address

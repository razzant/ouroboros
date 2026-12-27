"""Owner media coverage follows the exact answer through live and saved delivery.

All inputs, settings, transports and chat stores are local fixtures. No model or Telegram service is contacted.
"""
from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from queue import Queue
from types import SimpleNamespace

import pytest

from ouroboros import attachment_access
from ouroboros.tools import vision_media_recipient
from ouroboros.chat_chain import format_address, row_address
from ouroboros.tools.tool_context import ToolContext
from supervisor import message_bus
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401
from tests._vision_media_fixtures import MP4


ACCESS = {"n": 1, "name": "clip.mp4", "kind": "video", "access": "original"}
ANSWER = "A **blue circle** appeared."


def _ctx(root, task_id="media-work", *, chat_id=1):
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id=task_id, current_chat_id=chat_id)
    ctx.messages = [{"role": "user", "content": "Which shape?"}]
    ctx._owner_directives = [{"source": "initial_user", "content": "Which shape?"}]
    ctx.event_queue = Queue()
    ctx._accumulated_usage = {}
    return ctx


def _files(ctx, source="opening", *, name="clip.mp4", occ="video-occurrence"):
    attachment_access.note_files(ctx, {"_files": [{"n": 1, "name": name, "kind": "video", "occ": occ,
                                                   "staged": name, "path": str(ctx.drive_root / name)}]}, source)


def _names(event):
    return [row["name"] for row in event.get("progress_meta", {}).get("attachment_access", [])]


def test_live_owner_answer_owns_its_receipt_without_lending_it_to_a_notice_or_second_answer(tmp_path, monkeypatch):
    from ouroboros.tools import vision_media
    from ouroboros.tools.control_runtime import _send_user_message
    from ouroboros.tools.owner_delivery import stamp_final_attachment_receipt
    from ouroboros.projects_registry import create_project

    root = tmp_path
    project = create_project(root, "media-project")
    ctx = _ctx(root, chat_id=project["chat_id"])
    ctx.project_id = project["id"]
    _files(ctx)
    marked = []
    monkeypatch.setattr(vision_media, "mark_media_answered", lambda usage, *, occurrences: marked.append(occurrences))
    # A separate Main update can answer dialogue, but it must not gain the file receipt or advance its watermark.
    _send_user_message(ctx, "I'm looking at the recording", destination="main")
    status = ctx.event_queue.get_nowait()
    assert status["system_type"] == "main_notice" and not _names(status) and not marked
    _send_user_message(ctx, ANSWER)
    live = ctx.event_queue.get_nowait()
    assert live["chat_id"] == project["chat_id"] and _names(live) == ["clip.mp4"]
    assert marked == [None]  # ordinary answer retires the input, including non-owner tool media
    _send_user_message(ctx, "One more thought")
    assert not _names(ctx.event_queue.get_nowait())
    final = {"chat_id": project["chat_id"], "terminal_origin": "model_final", "delivery_id": "final:example"}
    stamp_final_attachment_receipt({}, ctx._accumulated_usage, {}, ctx, final)
    assert not _names(final)


def test_deferred_owner_answer_does_not_retire_an_original(tmp_path, monkeypatch):
    from ouroboros.tools import vision_media
    from ouroboros.tools.control_runtime import _send_user_message

    ctx = _ctx(tmp_path)
    _files(ctx)
    ctx.event_queue = None
    monkeypatch.setattr(vision_media, "mark_media_answered", lambda *_a, **_k: pytest.fail("no live answer"))
    _send_user_message(ctx, ANSWER)
    assert _names(ctx.pending_events[0]) == ["clip.mp4"]
    assert not ctx._accumulated_usage.get(attachment_access.KEY)


def test_addressed_work_reply_files_survive_drain_and_appear_only_on_its_own_answer(isolated_runtime, monkeypatch):  # noqa: F811 -- pytest fixture
    from ouroboros import config, work_reply
    from ouroboros.chat_uploads import store_upload
    from ouroboros.gateway.ws import _accept_with_attachments
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_held_state import quote_content
    from ouroboros.tools.control_runtime import _send_user_message
    from supervisor import queue
    from tests._store_shared import seed_result
    from tests._web_chat import _web_bridge

    root, tid = isolated_runtime, "media-work"
    ctx = _ctx(root, tid)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    model = "openrouter::google/gemini-fixture"
    monkeypatch.setattr(vision_media_recipient, "addressed_media_route", lambda *_a: {"none": "not sent", "task_id": tid})
    task = {"id": tid, "task_id": tid, "type": "task", "chat_id": 1, "root_task_id": tid, "status": "pending",
            "metadata": {"lead": {"source": "room", "model": model, "use_local": False}}}
    pending, running = [task], {}
    monkeypatch.setattr(queue, "PENDING", pending)
    monkeypatch.setattr(queue, "RUNNING", running)
    seed_result(root, tid, task)
    bridge, _ = _web_bridge(root, monkeypatch)
    path, _ = store_upload(MP4, "clip.mp4", data_dir=root)
    _accept_with_attachments(bridge, "Reply with recording", {"chat_id": 1, "client_message_id": "addressed",
        "task_metadata": {"reply_to": f"task:{tid}"}},
        [{"filename": path.name, "display_name": "clip.mp4", "mime": "video/mp4"}])
    [update] = bridge.get_updates(0, timeout=0)
    incoming = update["message"]
    row = incoming["accepted_source_row"]
    reply = work_reply.route_work_reply(SimpleNamespace(DRIVE_ROOT=root, PENDING=pending, RUNNING=running),
                                       row["reply_to"], incoming["accepted_source_ref"], row)
    assert reply.outcome == "delivered"
    _drain_incoming_messages(ctx.messages, Queue(), root, tid, ctx.event_queue, set(), ctx)
    assert ctx._open_relays, "only the work's addressed mailbox drain should earn this return"
    [rid] = list(ctx._open_relays)
    address = format_address(row_address(row))
    assert any(fact.get("source", fact["message"]) == address for fact in ctx._attachment_files.values())
    observer = _ctx(root, "observer")
    quote_content(observer, {"relay_canonical_root": str(root)}, row, row["text"])
    assert not getattr(observer, "_attachment_files", None)
    _files(ctx, name="opening-other.mp4", occ="other-occurrence")
    assert "owed to" in _send_user_message(ctx, ANSWER, reply_to_relay=rid)
    sent = [event for event in list(ctx.event_queue.queue) if event.get("system_type") == "relay_reply"][0]
    assert _names(sent) == ["clip.mp4"]
    assert sent["progress_meta"]["answers_owner_rows"] == [address]
    from supervisor.terminal_delivery import _read_registry

    owed = _read_registry(root)["pending"][sent["delivery_id"]]
    assert _names(owed) == ["clip.mp4"] and owed["progress_meta"]["answers_owner_rows"] == [address]


@pytest.mark.parametrize("identity", [{"task_id": "media-work", "delivery_id": "final:example"}, {}],
                         ids=["ordinary", "keyless"])
def test_split_system_rows_never_carry_the_answers_receipt(identity):
    from supervisor.events_chat_delivery import RETAINED_WORK_FIELD, bundled_rows

    event = {"type": "send_message", "chat_id": 1, "text": ANSWER, **identity,
             "progress_meta": {"attachment_access": [dict(ACCESS)], "logical_room_chat_id": 1},
             "terminal_custody_notice": "A delegated run may be live.", RETAINED_WORK_FIELD: {"text": "Work was kept."}}
    source = deepcopy(event)
    answer, rows = bundled_rows(event)
    assert event == source
    assert (answer["text"], answer.get("delivery_id")) == (ANSWER, identity.get("delivery_id"))
    assert answer["progress_meta"] == source["progress_meta"]
    assert [(row["role"], row["text"]) for row in rows] == [("system", "A delegated run may be live."),
                                                           ("system", "Work was kept.")]
    assert [row.get("delivery_id") for row in rows] == (
        ["final:example:custody_notice", "final:example:retained_work"] if identity else [None, None])
    for row in rows:
        assert "attachment_access" not in row["progress_meta"]
        assert row["progress_meta"]["logical_room_chat_id"] == 1


def _terminal(root, task_id="root-project", *, task_attempt=2, result=ANSWER):
    from ouroboros.task_finalization import terminal_result_fields
    from ouroboros.terminal_outbox import attachment_answer_record
    from supervisor.terminal_delivery import delivery_id_for

    receipt = attachment_answer_record({"delivery_id": delivery_id_for(task_id, ANSWER), "task_attempt": 2,
                                       "progress_meta": {"attachment_access": [{**ACCESS, "path": "/private/example"}]}})
    fields = terminal_result_fields({"terminal_origin": "model_final", "_terminal_attachment_access": receipt})
    return {"task_id": task_id, "status": "completed", "chat_id": 1, "task_attempt": task_attempt, "result": result, **fields}


@pytest.mark.parametrize("kept", [False, True], ids=["the_runs_record", "the_answers_own"])
def test_receipt_is_frozen_by_final_producer_and_restored_without_registration(tmp_path, kept):
    from ouroboros.task_finalization import terminal_result_fields
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.owner_delivery import stamp_final_attachment_receipt
    from supervisor.terminal_delivery import build_completed_result_event, delivery_id_for
    from tests._store_shared import seed_result

    ctx = _ctx(tmp_path)
    _files(ctx)
    if kept:  # what the request that wrote the released answer received, whatever the run learned since
        (address,) = ctx._attachment_files
        ctx._answer_file_receipt = {address: {**ACCESS, "by": "writer"}}
    usage = {"terminal_origin": "model_final"}
    event = {"chat_id": 1, "terminal_origin": "model_final", "task_attempt": 2,
             "delivery_id": delivery_id_for(ctx.task_id, ANSWER)}
    stamp_final_attachment_receipt({}, usage, {}, ctx, event)
    seed_result(tmp_path, ctx.task_id, {"task_id": ctx.task_id, "chat_id": 1, "task_attempt": 2,
        "status": "completed", "result": ANSWER, **terminal_result_fields(usage)})
    retained = load_task_result(tmp_path, ctx.task_id)
    rebuilt = build_completed_result_event(tmp_path, {"chat_id": 1}, ctx.task_id, retained)
    assert _names(event) == _names(rebuilt) == ["clip.mp4"]
    assert event["progress_meta"]["attachment_access"] == rebuilt["progress_meta"]["attachment_access"] == [
        {**ACCESS, "by": "writer"} if kept else {**ACCESS, "access": "unknown"}]


@pytest.mark.parametrize("attempt, words, origin, covered", [(2, ANSWER, "model_final", True),
    (3, ANSWER, "model_final", False), (2, "Different answer", "model_final", False),
    (2, ANSWER, "host_notice", False), (2, ANSWER, "host_salvage", False)])
def test_terminal_recovery_reuses_the_exact_selected_result_receipt_only(tmp_path, attempt, words, origin, covered):
    from tests._store_shared import seed_result
    from ouroboros.task_results import load_task_result
    from supervisor.terminal_delivery import build_completed_result_event, delivery_id_for

    row = {**_terminal(tmp_path, task_attempt=attempt, result=words), "terminal_origin": origin}
    seed_result(tmp_path, row["task_id"], row)
    stored = load_task_result(tmp_path, row["task_id"])
    event = build_completed_result_event(tmp_path, {"chat_id": 1}, row["task_id"], stored)
    assert event["delivery_id"] == delivery_id_for(row["task_id"], words)
    assert event.get("progress_meta", {}).get("attachment_access") == ([ACCESS] if covered else None)


@pytest.mark.parametrize("authored", [True, False])
def test_main_mirror_keeps_the_exact_answer_receipt_live_and_on_history_replay(tmp_path, monkeypatch, authored):
    from ouroboros.gateway.history import make_chat_history_endpoint
    from supervisor.terminal_delivery import delivery_id_for
    from tests.test_project_completion_mirror import _enqueue_row

    bridge = message_bus.LocalChatBridge({})
    frames = []
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "s", "owner_id": 7})
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_kw: None)
    row = _terminal(tmp_path)
    if not authored:
        row["wake_silent"] = True

    def delivered(project):
        message_bus.send_with_budget(project["chat_id"], ANSWER, task_id=row["task_id"], fmt="markdown",
            progress_meta={"delivery_id": delivery_id_for(row["task_id"], ANSWER), "attachment_access": [ACCESS]})

    event = _enqueue_row(tmp_path, monkeypatch, row, before=delivered if authored else None)
    message_bus.send_with_budget(event["chat_id"], event["text"], task_id=event["task_id"], role=event["role"],
                                  system_type=event["system_type"], progress_meta=event["progress_meta"])
    live = next(frame for frame in frames if frame.get("system_type") == "project_completion_summary")
    endpoint = make_chat_history_endpoint(tmp_path)
    response = asyncio.run(endpoint(SimpleNamespace(query_params={"chat_id": "1", "limit": "20"})))
    saved = next(frame for frame in json.loads(response.body)["messages"]
                 if frame.get("system_type") == "project_completion_summary")
    for frame in (live, saved):
        assert frame.get("completion_answer") == (ANSWER if authored else None)
        assert frame.get("attachment_access") == ([ACCESS] if authored else None)


@pytest.mark.parametrize("identity", ["owner", "other bot", "other user", "group", "fork", "lost Reply", "refused token"])
def test_telegram_recipient_gate_is_exercised_not_just_returned(isolated_runtime, monkeypatch, identity):  # noqa: F811 -- pytest fixture
    from ouroboros import chat_uploads, skill_builtin
    from ouroboros.telegram_owner_bot import accepted_private_attachment_route
    from ouroboros.utils import atomic_write_json

    root = isolated_runtime
    save_owner({"OUROBOROS_MODEL": "claudexor::codex=fixture", "TELEGRAM_BOT_TOKEN": "123:synthetic"})
    atomic_write_json(root / "state/skills/telegram/settings.json", {"TELEGRAM_CHAT_ID": "42"})
    ref = chat_uploads.store_upload(MP4, "clip.mp4", data_dir=root)[1]
    proved = SimpleNamespace(location="native", skill_dir=root / "fake-skill", content_hash="fixture-hash")
    monkeypatch.setattr(skill_builtin, "app_release", lambda skill, payload: skill == "telegram" and identity != "fork")
    cid, bot = (-42 if identity == "group" else 42), ("999" if identity == "other bot" else "123")
    payload = {"chat_id": cid, "user_id": 43 if identity == "other user" else cid,
               "client_message_id": f"tg:{bot}:{cid}:77",
               "transport": {"kind": "telegram", "bot_id": bot, "conversation_id": str(cid)}}
    pin = accepted_private_attachment_route(
        root, "telegram", payload, [ref], lambda: None if identity == "refused token" else proved,
        {"telegram_room_chat_id": None} if identity == "lost Reply" else {})
    if identity == "owner":
        assert pin["model"] == "claudexor::codex=fixture" and pin["key"]
    else:
        assert pin is None


@pytest.mark.parametrize("system_type, progress", [("", False), ("", True),
    ("project_completion_summary", False), ("terminal_incident", False)])
def test_telegram_shows_media_coverage_under_authored_words_only(tmp_path, monkeypatch, system_type, progress):
    from tests.test_telegram_subagent_cards import _Rec, _setup

    plugin, api = _setup(tmp_path, monkeypatch, TELEGRAM_MIRROR_PROGRESS="on")
    event = {"text": ANSWER, "role": "system" if system_type else "assistant", "system_type": system_type,
             "attachment_access": [ACCESS], "is_progress": progress}
    asyncio.run(plugin._make_outbound(api)(event))
    [sent] = _Rec.sent
    assert ("clip.mp4" in sent[1]) == (not system_type and not progress)

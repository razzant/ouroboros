"""Owner acceptance, the conversation worker, and the ordinary HTTP send on synthetic media."""
from __future__ import annotations

import json

import pytest

from tests._openrouter_wire import isolated as isolated  # noqa: F401
from tests._vision_media_fixtures import (
    GEMINI, MP4, OGG, OTHER, PDF, PNG, _ALL, _catalog, _media_parts, accepted_message, originals, prepared_turn)
from tests._vision_media_fixtures import chat as chat


@pytest.fixture(autouse=True)
def _wire_pause_authority(chat):
    """The recording wire opens on the same test installation that owns its task."""
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._store_shared import seed_result

    seed_result(chat.data, "media-task", {"status": "running", "root_task_id": "media-task"})
    with usage_scope(UsageScope(drive_root=chat.data, task_id="media-task", root_task_id="media-task")):
        yield


@pytest.mark.parametrize("changed", ["none", "model", "account"])
def test_send_pins_the_accepted_recipient_before_the_carrier_prepares_it(chat, monkeypatch, changed):
    from ouroboros.context import build_user_content
    from ouroboros.tools.vision_media import ADMITTED_ROUTE_KEY

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    files = [("pixel.png", PNG), ("clip.mp4", MP4), ("voice.ogg", OGG), ("scan.pdf", PDF)]
    message = accepted_message(chat.data, monkeypatch, "media-task", files)
    if changed == "model":
        monkeypatch.setenv("OUROBOROS_MODEL", OTHER)
    elif changed == "account":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account-key")
    task = prepared_turn(chat.data, "media-task", message)
    model = OTHER if changed == "model" else GEMINI
    request, body = chat.wire(chat.send(build_user_content(task), model=model), model=model)
    assert originals(body) == ([MP4, OGG, PDF] if changed == "none" else [])
    assert json.dumps(body).count('"type": "image_url"') == 1 and "Files?" in json.dumps(body)
    assert task["metadata"][ADMITTED_ROUTE_KEY] == message["accepted_source_row"][ADMITTED_ROUTE_KEY]
    assert not any(k in request.content for k in (b"_media_send_recipient", b"_attachment_route"))


def test_another_named_connection_with_the_same_model_endpoint_and_key_gets_no_original(chat, monkeypatch):
    from ouroboros.context import build_user_content
    from ouroboros.provider_models import CONNECTIONS_KEY

    a, b = [f"openrouter@{name}::google/gemini-fixture" for name in ("first", "second")]
    monkeypatch.setenv(CONNECTIONS_KEY, json.dumps([
        {"kind": "openrouter", "name": name, "api_key": "same-fixture-key"} for name in ("first", "second")]))
    monkeypatch.setenv("OUROBOROS_MODEL", a)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    content = build_user_content(prepared_turn(chat.data, "media-task", message))
    _, displaced = chat.wire(chat.send(content, model=b), model=b)
    _, same = chat.wire(chat.send(content, model=a), model=a)
    assert not originals(displaced) and originals(same) == [MP4]


def test_opening_an_old_attachment_without_an_accepted_recipient_does_not_grant_one(chat, monkeypatch):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    message["task_metadata"].pop("_attachment_route", None)
    task = prepared_turn(chat.data, "media-task", message)
    _, body = chat.wire(chat.send(build_user_content(task)))
    assert not originals(body) and "no route was confirmed" in json.dumps(body)


def test_manifest_media_after_the_image_limit_still_reaches_the_chosen_model(chat, monkeypatch):
    from ouroboros.context import build_user_content
    from ouroboros import context_budget

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    monkeypatch.setattr(context_budget, "MAX_LIVE_IMAGE_BLOCKS", 1)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("p1.png", PNG), ("p2.png", PNG), ("scan.pdf", PDF)])
    task = prepared_turn(chat.data, "media-task", message)
    _, body = chat.wire(chat.send(build_user_content(task)))
    assert originals(body) == [PDF] and len(_media_parts(body)) == 2


def test_the_wire_withholds_an_original_if_the_connection_changed_after_projection(chat, monkeypatch):
    from ouroboros.context import build_user_content

    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    message = accepted_message(chat.data, monkeypatch, "media-task", [("clip.mp4", MP4)])
    task = prepared_turn(chat.data, "media-task", message)
    prepared = chat.send(build_user_content(task))
    assert originals({"messages": prepared}) == [MP4]
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-new-account-key")
    _, body = chat.wire(prepared)
    assert not originals(body) and "connection changed" in json.dumps(body)


@pytest.mark.parametrize("presentation", ["current", "legacy", "changed"])
def test_terminal_send_and_legacy_frame_use_the_same_server_recipient_check(chat, monkeypatch, presentation):
    import asyncio
    from types import SimpleNamespace

    from starlette.applications import Starlette
    from starlette.routing import WebSocketRoute
    from starlette.testclient import TestClient

    from ouroboros import cli_interactive as cli, config
    from ouroboros.chat_uploads import store_upload
    from ouroboros.context import build_user_content
    from ouroboros.gateway import ws
    from supervisor import message_bus
    from tests._web_chat import _web_bridge
    from tests._vision_media_fixtures import shown_route

    monkeypatch.setattr(config, "SETTINGS_PATH", chat.data / "settings.json")
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL)
    bridge, _ = _web_bridge(chat.data, monkeypatch)
    monkeypatch.setattr(message_bus, "try_get_bridge", lambda: bridge)
    path, _ref = store_upload(MP4, "clip.mp4", data_dir=chat.data)
    monkeypatch.setattr(cli, "Terminal", lambda *_: SimpleNamespace(ending=False))
    frames = []
    monkeypatch.setattr(cli.cli_receipts, "transmit", lambda _s, _v, item: frames.append(dict(item.frame)))

    async def compose():
        session = cli.Session(SimpleNamespace(), "")
        session.ready = True
        session.view = cli.RoomView(cli.Room())
        session.view.staged = [{"filename": path.name, "display_name": "clip.mp4", "mime": "video/mp4"}]
        if presentation != "legacy":
            session.state = {"main_chat": {"model_choice": {"kind": "main"}}, "main_route": {"model": GEMINI},
                             "media_recipients": {f"{GEMINI}|0": shown_route(GEMINI)["witness"]}}
        session.new_send("Which shape?")

    asyncio.run(compose())
    if presentation == "changed":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-later-key")
    with TestClient(Starlette(routes=[WebSocketRoute("/ws", ws.ws_endpoint)])).websocket_connect("/ws") as socket:
        socket.send_json(frames[0])
    [update] = bridge.get_updates(0, timeout=0)
    message = update["message"]
    _, body = chat.wire(chat.send(build_user_content(prepared_turn(chat.data, "media-task", message))))
    assert "Which shape?" in json.dumps(body) and "clip.mp4" in json.dumps(body)
    assert originals(body) == ([MP4] if presentation == "current" else [])
    assert ("attachment_recipient" in frames[0]) == (presentation != "legacy")


def _owner_bridge(chat, monkeypatch, *, seeded=True):
    """The bundled Telegram bridge as the application installs it (else a same-named extension of the same bytes) with
    its owner's saved chat 42 on bot 123: ``(client, bridge, clip)``, the Host Service client it posts through, the
    chat bridge behind that and the video it parked in its own state."""
    import shutil
    from pathlib import Path

    from starlette.testclient import TestClient

    from ouroboros import config, skill_builtin
    from ouroboros.gateway.host_service import AUTH_TOKEN_FILENAME, create_host_service_app
    from ouroboros.skill_loader import (SkillReviewState, find_skill, requested_skill_permissions,
                                        save_enabled, save_review_state, save_skill_grants)
    from ouroboros.utils import atomic_write_json
    from supervisor import message_bus

    root = chat.data
    seeds = Path(__file__).resolve().parents[1] / "skills"
    monkeypatch.setattr(skill_builtin, "bundled_skills_dir", lambda: seeds)
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.setattr(message_bus, "DATA_DIR", root)
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    atomic_write_json(root / "settings.json", {"TELEGRAM_BOT_TOKEN": "123:synthetic"})
    skill = "telegram"
    installed = root / "skills" / ("native" if seeded else "external") / skill
    shutil.copytree(seeds / skill, installed, ignore=skill_builtin.SHIPPED_IGNORE)
    if seeded:
        (installed / ".seed-origin").write_text("source=builtin\n", encoding="utf-8")
    loaded = find_skill(root, skill)
    digest = loaded.content_hash
    save_enabled(root, skill, True)
    save_review_state(root, skill, SkillReviewState(status="pass", content_hash=digest))
    save_skill_grants(root, skill, [], content_hash=digest, requested_keys=[],
                      granted_permissions=["inject_chat"],
                      requested_permissions=requested_skill_permissions(loaded.manifest.permissions, loaded.manifest.subscribe_events))
    state = root / "state" / "skills" / skill
    atomic_write_json(state / AUTH_TOKEN_FILENAME, {"token": "synthetic-host", "content_hash": digest})
    atomic_write_json(state / "settings.json", {"TELEGRAM_CHAT_ID": "42"})
    path = state / "clip.mp4"
    path.write_bytes(MP4)
    bridge = message_bus.LocalChatBridge()
    return TestClient(create_host_service_app(root, bridge_getter=lambda: bridge),
                      headers={"X-Skill-Token": "synthetic-host"}), bridge, path


@pytest.mark.parametrize("identity", ["owner", "other chat", "replaced bot", "same-name extension", "recovered", "project reply"])
def test_only_the_bundled_telegram_owner_chat_gets_its_accepted_original(chat, monkeypatch, identity):
    from ouroboros.context import build_user_content
    from supervisor import message_ingress

    root = chat.data
    client, bridge, path = _owner_bridge(chat, monkeypatch, seeded=identity != "same-name extension")
    cid = 43 if identity == "other chat" else 42
    bot = "456" if identity == "replaced bot" else "123"
    cmid = f"tg:{bot}:{cid}:88"
    payload = {"chat_id": cid, "user_id": cid, "client_message_id": cmid, "text": "Telegram caption",
               "transport": {"kind": "telegram", "bot_id": bot, "conversation_id": str(cid)},
               "attachments": [{"path": str(path), "name": path.name}]}
    if identity == "project reply":
        from ouroboros.composer_cognition import update_project_model_choice
        from ouroboros.projects_registry import bind_task_to_project, create_project
        from tests._store_shared import seed_result

        room = create_project(root, "media-project")
        update_project_model_choice(root, room["id"], {"kind": "model", "model": OTHER, "use_local": False})
        seed_result(root, "quoted-work", {"status": "completed", "root_task_id": "quoted-work", "chat_id": 1})
        bind_task_to_project(root, "quoted-work", room["id"], origin={"absent": "system"})
        payload["reply_to"] = "task:quoted-work"
    if identity == "recovered":
        with monkeypatch.context() as crash_window:
            crash_window.setattr(message_ingress, "hand_over", lambda *_a, **_kw: False)
            assert client.post("/chat/inject", json=payload).status_code == 202
        assert not bridge.get_updates(0, timeout=0)
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-later-key")
    res = client.post("/chat/inject", json=payload)
    assert res.status_code == 202, res.json()
    [update] = bridge.get_updates(0, timeout=0)
    msg = update["message"]
    canonical = msg["accepted_source_row"]
    has_original = identity in {"owner", "project reply"}
    assert bool(canonical.get("_attachment_route")) == (has_original or identity == "recovered")
    message_ingress.record_inbound_message(bridge, msg, chat_id=cid, user_id=cid, client_message_id=cmid,
                                           text=msg["text"], ts=canonical["ts"])
    model = OTHER if identity == "project reply" else GEMINI
    if identity == "project reply":
        assert canonical["reply_to"]["telegram_room_chat_id"] == room["chat_id"]
        assert canonical["_attachment_route"]["model"] == OTHER
    _, body = chat.wire(chat.send(build_user_content(prepared_turn(root, "media-task", msg)), model=model), model=model)
    assert "Telegram caption" in json.dumps(body) and "clip.mp4" in json.dumps(body)
    assert originals(body) == ([MP4] if has_original else [])


def _question(chat, monkeypatch, bridge, *, living, room=1):
    """Work ``asker``, on a model of its own, asked ``q`` in ``room``; it still reads its mail (``living``) or ended."""
    from ouroboros.owner_quiz import record_asked, record_publication
    from supervisor import message_bus, queue, workers
    from tests._store_shared import seed_result

    task = {"id": "asker", "task_id": "asker", "type": "task", "chat_id": room, "root_task_id": "asker",
            "status": "running" if living else "completed",
            "metadata": {"lead": {"source": "room", "model": OTHER, "use_local": False}}}
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(workers, "DRIVE_ROOT", chat.data)
    for name, value in {"DRIVE_ROOT": chat.data, "RUNNING": {"asker": {"task": task}} if living else {}, "PENDING": [],
                        "BUDGET_ROOT_FENCES": {}}.items():
        monkeypatch.setattr(queue, name, value)
    seed_result(chat.data, "asker", task)
    record_asked(chat.data, "asker", quiz_id="q", question="Which shape?", options=["A", "B"], assumption="A",
                 chat_id=room)
    record_publication(chat.data, "asker", "q", room)


def _file_reply(path, chat_id="42"):
    """What the bridge posts for a Reply to that question's card with the parked clip."""
    return {"request_id": f"tg:123:m:{chat_id}:7", "decision_id": "quiz:asker:q", "comment": "As in this clip",
            "surface": {"kind": "telegram", "conversation_id": chat_id, "bot_id": "123"},
            "attachments": [{"path": str(path), "name": path.name}]}


@pytest.mark.parametrize("case", ["same", "changed connection", "other chat", "refused token"])
def test_a_telegram_file_answering_a_question_goes_to_the_asking_works_own_recipient(chat, monkeypatch, case):
    """The winning answer records it once; a retry resolves no other, and a door that proves none keeps the words and
    the staged file."""
    import queue as queue_mod
    from types import SimpleNamespace

    from ouroboros.gateway import host_service
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.skill_loader import save_enabled

    client, bridge, path = _owner_bridge(chat, monkeypatch)
    _question(chat, monkeypatch, bridge, living=True)
    if case == "refused token":
        copy = host_service._inject_attachment_uploads

        def then_disabled(*args, **kwargs):
            stored = copy(*args, **kwargs)
            save_enabled(chat.data, "telegram", False)  # the owner turns the bridge off while its file is copied
            return stored

        monkeypatch.setattr(host_service, "_inject_attachment_uploads", then_disabled)
    body = _file_reply(path, "43" if case == "other chat" else "42")
    res = client.post("/chat/decision", json=body)
    assert res.status_code == 200 and "_attachment_route" not in res.text, res.text
    pin = quiz_states(chat.data, "asker")["q"].get("_attachment_route")
    confirmed = case in {"same", "changed connection"}
    assert (pin and (pin["model"], pin["task_id"])) == ((OTHER, "asker") if confirmed else None)
    if case == "changed connection":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-later-key")
        monkeypatch.setattr("ouroboros.tools.vision_media_recipient.addressed_media_route",
                            lambda *_: pytest.fail("the recorded answer resolved a new recipient"))
        assert client.post("/chat/decision", json=body).json()["duplicate"] is True
        assert quiz_states(chat.data, "asker")["q"]["_attachment_route"] == pin
    messages = [{"role": "user", "content": "Initial requirement"}]
    _drain_incoming_messages(messages, queue_mod.Queue(), chat.data, "asker", None, set(), owner_ctx=SimpleNamespace())
    [content] = [row["content"] for row in messages[1:] if isinstance(row["content"], list)]
    _, wire = chat.wire(chat.send(content, model=OTHER), model=OTHER)
    assert "As in this clip" in json.dumps(wire) and "clip.mp4" in json.dumps(wire)
    assert originals(wire) == ([MP4] if case == "same" else [])


@pytest.mark.parametrize("room", ["Main", "Project"])
def test_a_late_telegram_file_answer_keeps_the_recipient_its_acceptance_recorded(chat, monkeypatch, room):
    """The asking work had ended: a fresh head of the card's room reads the answer, on the choice that room had when the
    answer won. Its delivery failed first and is retried after the room chose another model."""
    from ouroboros.composer_cognition import update_project_model_choice
    from ouroboros.context import build_user_content
    from ouroboros.owner_quiz import quiz_states
    from ouroboros.projects_registry import create_project
    from supervisor import message_bus, message_ingress

    def choose(model):
        if room == "Main":
            monkeypatch.setenv("OUROBOROS_MODEL", model)
        else:
            update_project_model_choice(root, "media-project", {"kind": "model", "model": model, "use_local": False})

    def down(*_args, **_kwargs):
        raise OSError("the chat store is down")

    root = chat.data
    client, bridge, path = _owner_bridge(chat, monkeypatch)
    cid = 1 if room == "Main" else create_project(root, "media-project")["chat_id"]
    chosen, later = (GEMINI, OTHER) if room == "Main" else (OTHER, GEMINI)
    choose(chosen)
    _question(chat, monkeypatch, bridge, living=False, room=cid)
    with monkeypatch.context() as outage:
        outage.setattr(message_bus, "accept_local_message", down)
        assert client.post("/chat/decision", json=_file_reply(path)).status_code == 503
    pin = quiz_states(root, "asker")["q"]["_attachment_route"]
    assert pin["model"] == chosen and "task_id" not in pin and not bridge.get_updates(0, timeout=0)
    choose(later)
    res = client.post("/chat/decision", json=_file_reply(path))
    assert res.status_code == 200 and res.json()["forwarded"] is True and "_attachment_route" not in res.text, res.text
    [update] = bridge.get_updates(0, timeout=0)
    msg = update["message"]
    row = msg["accepted_source_row"]
    assert row["_attachment_route"] == pin
    message_ingress.record_inbound_message(bridge, msg, chat_id=cid, user_id=1, text=msg["text"], ts=row["ts"],
                                           client_message_id=row["client_message_id"])
    content = build_user_content(prepared_turn(root, "media-task", msg))
    for model, received in ((later, []), (chosen, [MP4])):
        _, wire = chat.wire(chat.send(content, model=model), model=model)
        assert "As in this clip" in json.dumps(wire) and "clip.mp4" in json.dumps(wire)
        assert originals(wire) == received


@pytest.mark.parametrize("program", ["note", "late report"])
def test_program_ingress_never_resolves_an_owner_recipient(chat, program):
    from types import SimpleNamespace

    from ouroboros.chat_uploads import store_upload
    from supervisor import message_ingress

    _path, ref = store_upload(MP4, "clip.mp4", data_dir=chat.data)
    bridge = SimpleNamespace(enqueue_local_message=lambda *_a, **_kw: None)
    row, _ = message_ingress.accept_local_message(
        bridge, chat.data, "Program's words", chat_id=1, user_id=0, source="web", client_message_id="program",
        task_metadata={"chat_attachments": [ref]}, recipient=lambda _reply: pytest.fail("program received owner admission"),
        author={"kind": "agent", "label": "test author"}, report_digest="retained-report" if program == "late report" else "",
    )
    assert "_attachment_route" not in row


@pytest.mark.parametrize("after_acceptance", ["same", "changed connection", "ended work"])
def test_addressed_reply_keeps_receiving_work_and_recipient_from_acceptance(chat, monkeypatch, after_acceptance):
    from types import SimpleNamespace

    from ouroboros import config, work_reply
    from ouroboros.chat_uploads import store_upload
    from ouroboros.gateway.ws import _accept_with_attachments
    from ouroboros.owner_mailbox import drain_owner_entries
    from ouroboros.owner_relay import quote_content
    from supervisor import message_ingress, queue
    from tests._store_shared import seed_result
    from tests._web_chat import _web_bridge

    root, tid = chat.data, "target-work"
    monkeypatch.setattr(config, "SETTINGS_PATH", root / "settings.json")
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    task = {"id": tid, "task_id": tid, "type": "task", "chat_id": 1, "root_task_id": tid, "status": "pending",
            "metadata": {"lead": {"source": "room", "model": OTHER, "use_local": False}}}
    pending, running = [task], {}
    monkeypatch.setattr(queue, "PENDING", pending)
    monkeypatch.setattr(queue, "RUNNING", running)
    seed_result(root, tid, task)
    bridge, _echoes = _web_bridge(root, monkeypatch)
    path, _ref = store_upload(MP4, "clip.mp4", data_dir=root)
    _accept_with_attachments(bridge, "Reply with recording", {"chat_id": 1, "client_message_id": "addressed",
        "task_metadata": {"reply_to": f"task:{tid}"}},
        [{"filename": path.name, "display_name": "clip.mp4", "mime": "video/mp4"}])
    [update] = bridge.get_updates(0, timeout=0)
    message = update["message"]
    row = message["accepted_source_row"]
    assert row["_attachment_route"]["task_id"] == tid and row["_attachment_route"]["model"] == OTHER
    assert not message["task_metadata"].get("_attachment_route"), "the fallback room is not its recipient"
    if after_acceptance == "changed connection":
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-later-key")
    if after_acceptance == "ended work":
        pending.clear()
        seed_result(root, tid, {**task, "status": "completed"})
    result = work_reply.route_work_reply(SimpleNamespace(DRIVE_ROOT=root, PENDING=pending, RUNNING=running),
                                        row["reply_to"], message["accepted_source_ref"], row)
    if after_acceptance == "ended work":
        assert result.outcome == "fallback" and not drain_owner_entries(root, tid)
        # The room takes the words with a copy of the file, never its original.
        message_ingress.record_inbound_message(bridge, message, chat_id=1, user_id=row["user_id"], text=message["text"],
                                               ts=row["ts"], client_message_id="addressed")
        [spec] = message["task_metadata"]["chat_attachment_uploads"]
        assert "_attachment_route" not in message["task_metadata"]
        assert spec["admitted_to"] == "none"
        return
    assert result.outcome == "delivered"
    [entry] = drain_owner_entries(root, tid)
    assert entry["_attachment_route"] == row["_attachment_route"]
    content = quote_content(SimpleNamespace(task_id=tid, drive_root=root), entry, row, row["text"])
    _, body = chat.wire(chat.send(content, model=OTHER), model=OTHER)
    assert originals(body) == ([MP4] if after_acceptance == "same" else [])

"""Which recipient an attached original is accepted for, at every door that accepts one (review of 2026-12-21).

A page or a terminal returns the host's word for the room's recipient at Send (``/api/state`` ``media_recipients``,
looked up by the shown choice's kind); the Send's own acceptance (``composer_cognition.accepted_web_choices``) compares
it with the room's choice as it stands then. One model name that is both Main's pinned route and a chat's own model
(its lead on Auto) is two recipients. An AVI or Matroska upload keeps a ``file`` view, yet its stored bytes prove an
original, so each door pins the recipient its later local cuts are read for. Synthetic and offline: an isolated
settings install, invented model names, no engine or provider."""
import json
from types import SimpleNamespace

import pytest

from ouroboros import chat_uploads
from ouroboros.tools import vision_media_recipient
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from tests._task_settings_helpers import isolated_runtime, save_owner  # noqa: F401 -- the shared isolated root
from tests._vision_media_fixtures import MP4

MODEL = "claudexor::codex=fictional-main"
OWN = {"kind": "model", "model": MODEL, "use_local": False}
AVI = b"RIFF\x24\x00\x00\x00AVI LIST" + bytes(range(64))
MKV = b"\x1aE\xdf\xa3\x9fB\x86\x81\x01B\xf7\x81\x01B\x82\x88matroska" + bytes(range(64))
CHAT = SimpleNamespace(project_id="", chat_id=1)  # the Main chat, as a terminal room names it


@pytest.fixture
def owner(isolated_runtime):  # noqa: F811 -- the imported fixture, used by name
    save_owner({"OUROBOROS_MODEL": MODEL, MODEL_ACCOUNTS_KEY: json.dumps({"main": "acc-main"})})  # Main pins an account
    return isolated_runtime


def _main_chat(choice):
    """The owner's pick for the Main chat, as its writer saves it (another window's, for a page that read before)."""
    from ouroboros import config
    from ouroboros.composer_cognition import main_chat_route_setting

    save_owner({**json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")),
                "OUROBOROS_MAIN_CHAT_MODEL": main_chat_route_setting(choice)})


def _state():
    """The fields of ``/api/state`` a composer reads, as the host publishes them now (``gateway.state``)."""
    from ouroboros.composer_cognition import main_chat_choice
    from ouroboros.gateway.state import _media_recipients
    from ouroboros.route_choice import configured_references

    main_route, main_chat = configured_references()["main"], main_chat_choice()
    return {"main_route": main_route, "main_chat": main_chat, "projects": [],
            **_media_recipients(main_route, main_chat, [])}


def _shown(state):
    from ouroboros.cli_interactive_wire import room_attachment_recipient

    return room_attachment_recipient(state, CHAT)


def _sent(root, refs, shown, chat_id=1):
    """The recipient the Send's acceptance pins its original to, the reason none goes, or None (no original)."""
    from ouroboros.composer_cognition import accepted_web_choices

    return accepted_web_choices(root, chat_id, "What is on screen?", None, None, refs, shown)[1]


def test_one_name_is_two_recipients_each_send_takes_its_own_and_a_kind_changed_since_the_read_sends_text(owner):
    clip = [chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]]
    followed = _state()  # the Main chat follows Main: Main's account
    shown = _shown(followed)
    assert shown["witness"] == followed["media_recipients"][f"{MODEL}|0|main"] == followed["media_recipients"][f"{MODEL}|0"]
    main = _sent(owner, clip, shown)
    assert main["model"] == MODEL and main["key"], main
    _main_chat(OWN)  # another window: the Main chat's own model, the same name, its lead on Auto
    assert "another" in _sent(owner, clip, shown)["none"]  # the page read Main's recipient: text without the file
    own_state = _state()
    assert f"{MODEL}|0" not in own_state["media_recipients"]  # two recipients: no word without a kind
    own = _sent(owner, clip, _shown(own_state))
    assert own["model"] == MODEL and own["key"] and own["key"] != main["key"]
    older = {"model": MODEL, "use_local": False, "witness": own_state["media_recipients"].get(f"{MODEL}|0", "")}
    assert "not confirmed" in _sent(owner, clip, older)["none"]  # a client that names no kind finds no word
    _main_chat({"kind": "main"})  # and back: the word read for the chat's own model is not Main's recipient
    assert "another" in _sent(owner, clip, _shown(own_state))["none"]
    assert _sent(owner, clip, _shown(_state())) == main


def test_the_account_a_window_names_and_the_recipient_it_returns_come_from_one_reading(owner, monkeypatch):
    """Another window moves Main's pin while the state body is being made: it tells of the one account or the other."""
    from ouroboros.tools import vision_media_recipient

    clip = [chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]]
    real = vision_media_recipient.chosen_media_route

    def moved(*args, **kwargs):  # between the word's reading and the name's
        found = real(*args, **kwargs)
        save_owner({"OUROBOROS_MODEL": MODEL, MODEL_ACCOUNTS_KEY: json.dumps({"main": "acc-other"})})
        return found

    with monkeypatch.context() as patch:
        patch.setattr(vision_media_recipient, "chosen_media_route", moved)
        before = _state()
    assert before["main_account"] == "acc-main"
    assert "another" in _sent(owner, clip, _shown(before))["none"]  # the shown account is the one the file asks for
    after = _state()
    assert after["main_account"] == "acc-other" and _sent(owner, clip, _shown(after))["key"]


def test_a_room_the_state_does_not_list_names_its_recipient_in_its_own_read_and_its_model_save(owner):
    """Such a room is opened by its address. It began on Main's model, so ``/api/state`` holds that name's word, and that
    word is Main's recipient. No list computes one."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import projects_registry
    from ouroboros.gateway.owner_effort import api_owner_chat_model
    from ouroboros.gateway.projects import api_projects_list

    room = projects_registry.create_project(owner, "studio", origin="owner_ui")
    clip = [chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]]
    app = Starlette(routes=[Route("/api/projects", api_projects_list),
                            Route("/api/owner/chat-model", api_owner_chat_model, methods=["POST"])])
    app.state.drive_root = owner
    client = TestClient(app)

    def read(**query):
        return client.get("/api/projects", params=query).json()

    def save(choice):
        return client.post("/api/owner/chat-model", json={**choice, "project_id": "studio"}).json()

    named = read(id="studio")["media_recipients"]
    assert read(chat_id=room["chat_id"])["media_recipients"] == save(OWN)["media_recipients"] == named
    [(label, word)] = named.items()
    assert label == f"{MODEL}|0|model"
    assert _sent(owner, clip, {"model": MODEL, "use_local": False, "witness": word}, room["chat_id"])["key"]
    assert "another" in _sent(owner, clip, _shown(_state()), room["chat_id"])["none"]
    for listed in (read(), read(all="1")):
        assert [row["id"] for row in listed["projects"]] == ["studio"] and "media_recipients" not in listed
    followed = save({"kind": "main"})
    assert followed["model_choice"] == {"kind": "main"} and "media_recipients" not in {**followed, **read(id="studio")}


def test_a_terminal_takes_a_names_one_word_only_from_a_host_that_names_no_kind(owner):
    followed = _state()
    assert followed["media_recipients"][f"{MODEL}|0"]  # one recipient is listed for the name: Main's
    assert _shown({**followed, "main_chat": {"model_choice": OWN}}) == {}  # the chat's own model has no word here
    assert _shown({**followed, "media_recipients": {f"{MODEL}|0": "older-host"}})["witness"] == "older-host"


def test_a_send_that_named_nobody_records_no_refusal_and_a_window_showing_another_recipient_does(owner):
    """The original stays home either way, with its reason, and its copy keeps that no recipient was confirmed
    (``admitted_to``). A room on the owner's rules or on our own lane has no model to compare."""
    from ouroboros import config
    from ouroboros.composer_cognition import _as_shown

    clip = [chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]]
    shown, kept = _shown(_state()), vision_media_recipient.admitted_to
    refusal = {"admitted_to": "none"}
    for window, said in ((None, "showed no model"), ({}, "showed no model"),
                         ({**shown, "witness": ""}, "was not confirmed"), ({**shown, "model": "openrouter::fictional/other"}, "showed openrouter::fictional/other"),
                         ({**shown, "use_local": True}, "showed a local model"),
                         ({**shown, "witness": "0" * 24}, "was another")):
        pin = _sent(owner, clip, window)
        assert set(pin) == {"none"} and said in pin["none"] and kept(pin) == refusal, window

    def saved(**values):
        save_owner({**json.loads(config.SETTINGS_PATH.read_text(encoding="utf-8")), **values})

    saved(OUROBOROS_MAIN_CHAT_RULES=True)  # the page on the owner's rules shows nobody; a stale one still shows a model
    for window in (None, shown, {**shown, "witness": ""}):
        pin = _sent(owner, clip, window)
        assert "pick one to send the original" in pin["none"] and "key" not in pin and kept(pin) == refusal, window
    lane = "gigachat::fictional-lane"
    saved(OUROBOROS_MAIN_CHAT_RULES=False, OUROBOROS_MODEL=lane)
    for window in (None, {"model": lane, "use_local": False, "witness": ""}, shown):
        pin = _sent(owner, clip, window)
        assert "does not carry an original" in pin["none"] and "key" not in pin and kept(pin) == refusal, window
    # A route nobody could confirm is no refusal, unless the window had the host's word for somebody.
    assert _as_shown(None, None) is None and _as_shown(None, {**shown, "witness": ""}) is None
    pin = _as_shown(None, shown)
    assert "could not be confirmed" in pin["none"] and kept(pin) == refusal


def test_a_staged_copy_s_word_says_whom_its_send_named():
    kept, row_kept = vision_media_recipient.admitted_to, vision_media_recipient.row_admitted_to
    pin, word = {"model": MODEL, "key": "k"}, vision_media_recipient.media_recipient_witness({"key": "k"})
    refused = {"none": "another recipient"}
    for accepted, said in ((pin, word), ({**pin, "task_id": "work-a"}, "none"), (refused, "none"),
                           ({**refused, "task_id": "work-a"}, "none")):
        assert kept(accepted) == row_kept({"_attachment_route": accepted}) == {"admitted_to": said}, accepted
    for nobody in (None, {}):
        assert kept(nobody) == row_kept({"_attachment_route": nobody}) == {}, nobody
    # A late answer's row recorded without a recipient of its own keeps its winner's.
    winner = {"quiz_id": "q", "state": "answered", "answered_after_terminal": True, "_attachment_route": pin}
    late = {"task_id": "asker", "quiz_id": "q", "answer_snapshot": {"task_id": "asker", "quiz": winner}}
    assert row_kept({"late_answer": late}) == {"admitted_to": word}


@pytest.mark.parametrize("state", ["confirmed", "unresolved", "unreadable"])
def test_task_api_staging_keeps_only_the_hosts_admission_word(owner, monkeypatch, tmp_path, state):
    from ouroboros import config
    from ouroboros.gateway._helpers import stage_initial_task_attachments
    from ouroboros.gateway.tasks import _normalize_attachments

    clip = tmp_path / "clip.mp4"
    clip.write_bytes(MP4)
    word = vision_media_recipient.media_recipient_witness({"key": vision_media_recipient.media_route_key(MODEL)})
    assert word
    if state == "unresolved":
        monkeypatch.setattr(vision_media_recipient, "media_route_key", lambda *_a, **_kw: "")
    elif state == "unreadable":
        config.SETTINGS_PATH.write_text("{", encoding="utf-8")
    # The public task ingress normalizes before staging. An absent host word cannot preserve caller metadata.
    [spec] = _normalize_attachments([{"path": str(clip), "label": "Test clip", "admitted_to": "untrusted metadata"}])
    assert spec == {"path": str(clip), "label": "Test clip"}
    manifest, refusal = stage_initial_task_attachments(owner, "api", [spec], allow_partial=False, room=(owner, 1))
    assert refusal is None
    [row] = manifest
    assert row["status"] == "staged" and row["label"] == "Test clip"
    assert row.get("admitted_to") == (word if state == "confirmed" else None)


def test_a_reply_cannot_pin_the_work_from_an_unreadable_settings_snapshot(owner, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.task_results import write_task_result

    ref = chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]
    work = {"id": "work-a", "metadata": {"lead": {"source": "room", "model": MODEL, "use_local": False}}}
    write_task_result(owner, work["id"], "running", metadata=work["metadata"])
    accept = vision_media_recipient.addressed_media_route
    assert accept(work, work["id"], [ref], owner)["key"]
    original = route_choice._route_view_reading

    def unreadable():
        _view, stamp = original()
        return None, stamp

    monkeypatch.setattr(route_choice, "_route_view_reading", unreadable)
    withheld = accept(work, work["id"], [ref], owner)
    assert withheld["task_id"] == work["id"] and "none" in withheld and "key" not in withheld


@pytest.mark.parametrize("work", ["follows Main", "inherited pin"])
def test_a_works_account_pinned_on_another_source_or_engine_is_a_refusal_its_original_keeps(owner, monkeypatch, work):
    """The pin is read against the route the work sends on now, as that send reads it. A route nobody could read
    names nobody instead."""
    from ouroboros import usage_admission

    recipient = vision_media_recipient
    clip = chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]
    metadata = {"lead": {"source": "main"}} if work == "follows Main" else {
        "configured_subagent": {"selected_subagent_id": "leaf", "route": {"kind": "agent_session"}},
        "parent_cognitive_route": {"schema": 2, "model": MODEL, "use_local_model": False, "effort": "high",
                                   "source_role": "main", "follows_role": "main", "chosen_by": "inherited",
                                   "credential_profile_id": "historical-account", "processing_preference": ""}}

    def accepted(model):
        monkeypatch.setattr(usage_admission, "task_route", lambda _task: (model, False, "", False))
        return recipient.addressed_media_route({"id": "work-a", "metadata": metadata}, "work-a", [clip], owner)

    for model in (MODEL, "claudexor::codex=fictional-other"):  # another model of the pinned source keeps the pin
        pin = accepted(model)
        assert pin == {"model": model, "key": recipient.media_route_key(model, account="acc-main"), "task_id": "work-a"}
        assert pin["key"] and pin["key"] != recipient.media_route_key(model, account="")
    for model in ("claudexor::claude=fictional-other", "claudexor@other::codex=fictional-main"):
        refused = accepted(model)
        assert set(refused) == {"task_id", "none"} and "pinned account" in refused["none"], model
        assert recipient.admitted_to(refused) == {"admitted_to": "none"}, model
    nobody = accepted("claudexor::no-source")
    assert nobody["none"] and "key" not in nobody and recipient.admitted_to(nobody) == {"admitted_to": "none"}


def test_words_that_begin_with_a_slash_keep_their_recipient_and_a_whole_command_reads_nothing(owner, monkeypatch):
    """One grammar (``owner_commands``): a path or a sentence after ``/`` is the owner's words, in a Reply too. A
    command chooses neither a model nor a recipient."""
    from ouroboros import composer_cognition, work_reply

    refs = [chat_uploads.store_upload(MP4, "clip.mp4", data_dir=owner)[1]]
    _main_chat(OWN)
    token, shown = composer_cognition.saved_choice(owner)["choice_token"], _shown(_state())

    def sent(words, reply=None):
        return composer_cognition.accepted_web_choices(owner, 1, words, reply, token, refs, shown)

    plain, reply = sent("What is said here?"), {"work_task_id": "work-a"}
    assert plain[0]["model_choice"] == OWN and plain[1]["model"] == MODEL and plain[1]["key"]
    addressed = {"model": MODEL, "key": "the work's own", "task_id": "work-a"}
    monkeypatch.setattr(work_reply, "accepted_reply_attachment_route", lambda *_a, **_kw: addressed)
    for words in ("/tmp/clip.mp4 what is said here?", "/status endpoint returns 500"):
        assert sent(words) == plain and sent(words, reply) == (None, addressed), words

    def unread(*_a, **_kw):
        pytest.fail("a host command waited for a read")

    for module, name in ((vision_media_recipient, "media_uploads"), (work_reply, "letter_author_reads"),
                         (work_reply, "accepted_reply_attachment_route"), (composer_cognition, "_room_saved_choice")):
        monkeypatch.setattr(module, name, unread)
    for words in ("/status", "/panic now", "/evolve on Faster tests"):
        assert sent(words) == sent(words, reply) == (None, None), words


@pytest.mark.parametrize("name, raw", [("clip.avi", AVI), ("clip.mkv", MKV)])
def test_an_avi_or_matroska_upload_keeps_its_file_view_and_every_door_pins_its_recipient(owner, monkeypatch, name, raw):
    from ouroboros import telegram_owner_bot, usage_admission
    from ouroboros.tools import vision_media

    path, ref = chat_uploads.store_upload(raw, name, data_dir=owner)
    assert ref["kind"] == "file" and chat_uploads.attachment_view(ref)["kind"] == "file"  # its public view
    note = chat_uploads.store_upload(b"just words", "note.txt", data_dir=owner)[1]
    shown = _shown(_state())
    # Browser and terminal Sends (``message_ingress``): the stored bytes prove a container, so the Send pins a recipient.
    pin = _sent(owner, [ref], shown)
    assert pin["model"] == MODEL and pin["key"], pin
    assert _sent(owner, [note], shown) is None
    # The bundled Telegram owner's DM (``telegram_owner_bot``): the same measurement opens its room's acceptance.
    monkeypatch.setattr(telegram_owner_bot, "_owns_private_ingress", lambda *_a, **_kw: True)
    private = telegram_owner_bot.accepted_private_attachment_route
    assert private(owner, "telegram", {"text": "What happens?"}, [ref], lambda: {}, None) == pin
    assert private(owner, "telegram", {"text": "What happens?"}, [note], lambda: {}, None) is None
    assert private(owner, "telegram", {"image_caption": "/tmp/clip.mp4 what happens?"}, [ref], lambda: {}, None) == pin
    assert private(owner, "telegram", {"text": "/panic now"}, [ref], lambda: {}, None) is None
    forwarded = {"message": {"forward_origin": {"type": "hidden_user", "sender_user_name": "Quiet Writer"}}}  # words, not a command
    for transport, route in ((forwarded, pin), ({}, None)):
        assert private(owner, "telegram", {"text": "/status", "transport": transport}, [ref], lambda: {}, None) == route
    # An addressed Reply (``work_reply``): the addressed work's own recipient.
    monkeypatch.setattr(usage_admission, "task_route", lambda task: (MODEL, False, "", False))
    work = {"id": "work-a", "metadata": {"lead": {"source": "main"}}}
    assert vision_media_recipient.addressed_media_route(work, "work-a", [ref], owner) == {**pin, "task_id": "work-a"}
    # Staging names the recipient on its reference, so a local cut of it is read for that one (``view_media``).
    staged = vision_media.attachment_reference(path, name, ref["sha256"], pin, ref["size"])
    assert staged[vision_media.MEDIA_REF_KEY]["unsent"] == vision_media.UNSENT_CONTAINER
    assert staged[vision_media.MEDIA_REF_KEY]["route"] == pin
    path.write_bytes(raw + b"changed")  # the stored file changed after its ref measured it: nothing is pinned
    assert _sent(owner, [ref], shown) is None
    assert vision_media_recipient.addressed_media_route(work, "work-a", [ref], owner) is None


def test_the_api_answers_without_the_hosts_admission_word_and_its_record_keeps_it(owner, monkeypatch, tmp_path):
    """A created, a refused and a read task. The word stays where a later send of the same work reads it."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros import config
    from ouroboros.gateway.tasks import api_task_get, api_tasks_create
    from supervisor import queue, workers
    from tests._store_shared import read_result

    monkeypatch.setattr(workers, "WORKERS", {0: SimpleNamespace(busy_task_id=None, reaping=False)})
    monkeypatch.setattr(workers, "_WORKER_POOL_DISABLED_REASON", "")
    monkeypatch.setattr(queue, "enqueue_task", lambda task: task)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": True)
    monkeypatch.setattr("ouroboros.workspace_admission.bootstrap_process_path", lambda: [])
    app = Starlette(routes=[Route("/api/tasks", api_tasks_create, methods=["POST"]),
                            Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root, app.state.repo_dir = owner, config.REPO_DIR
    client = TestClient(app)
    (clip := tmp_path / "clip.mp4").write_bytes(MP4)
    body = {"description": "What is on screen?", "metadata": {"admitted_to": "the caller's own"},
            "attachments": [{"path": str(clip), "label": "Test clip"}]}
    created = client.post("/api/tasks", json={**body, "task_id": "film"})
    assert created.status_code == 200, created.text
    kept = read_result(owner, "film")
    [row] = kept["attachment_manifest"]
    assert row["admitted_to"] and kept["task_contract"]["attachment_manifest"] == [row]
    shown = {key: value for key, value in row.items() if key != "admitted_to"}
    page = client.get("/api/tasks/film").json()
    assert (created.json()["attachment_manifest"] == page["attachment_manifest"]
            == page["task_contract"]["attachment_manifest"] == [shown])
    assert page["metadata"]["admitted_to"] == "the caller's own"
    again = read_result(owner, "film")  # reading it took nothing from the record
    assert again["attachment_manifest"] == again["task_contract"]["attachment_manifest"] == [row]
    body["attachments"].append({"path": str(tmp_path / "gone.mp4")})
    refused = client.post("/api/tasks", json={**body, "task_id": "refused", "allow_partial_attachments": False})
    assert refused.status_code == 422 and "admitted_to" not in refused.text
    assert [item["status"] for item in refused.json()["attachment_manifest"]] == ["staged", "rejected"]


def test_a_public_task_loses_the_word_only_where_the_host_writes_it():
    from copy import deepcopy

    from ouroboros.outcomes import public_task_result

    def record(word):
        rows, own = [{"relpath": "attachments/clip.mp4", "status": "staged", **word}], {"admitted_to": "their own"}
        return {"task_id": "film", "status": "completed", "result": "A blue circle.", "attachment_manifest": rows,
                "task_contract": {"attachment_manifest": deepcopy(rows), "notes": dict(own)},
                "metadata": {**own, "chat_attachment_uploads": [{"upload": "clip.mp4", **word}],
                             "origin_message_snapshot": {"source": "web", **word}},
                "structured_result": {**own, "answers": [{"shape": "circle", **own}]}}

    kept = record({"admitted_to": "host-word"})
    before = deepcopy(kept)
    public = public_task_result(kept, include_outcome_axes=False)
    assert public == public_task_result(record({}), include_outcome_axes=False)
    assert "host-word" not in json.dumps(public) and json.dumps(public).count("their own") == 4
    assert kept == before

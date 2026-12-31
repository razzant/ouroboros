"""An attached video, audio or PDF reaches the conversation's own model in its ordinary Send (owner, 2026-12-10).

The Send cases keep the real upload store, staging, ``context.build_user_content``, the accepted input's recipient, Main's send projection
(``loop_llm_call._prepare_main_messages``), the route-scoped catalog record, ``LLMClient.chat`` and the OpenAI SDK;
only the HTTP receiver is an in-memory double (no sockets) and the catalog rows are synthetic. One case runs the whole
``run_llm_loop``. The transcript and the request record hold a path and a digest, never the bytes; only the route an
original was attached for receives it, and any other route keeps the conversation as text.
"""
from __future__ import annotations

import base64
import hashlib
import json
from types import SimpleNamespace

import pytest

from tests._openrouter_wire import _keepalive_wire
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import (
    CLAUDE, GEMINI, GPT, MP4, OGG, PDF, PNG, STATED, VOICE, _ALL, _GATEWAY, _OR, _carried, _catalog,
    _fixture_route, _media_parts, _public, _turn, _wav, accepted_message, no_form, official, prepared_turn)
from tests._vision_media_fixtures import chat as chat


def _texts(content):
    return [block["text"] for block in content if isinstance(block, dict) and block.get("type") == "text"]


def _staged_original(chat):
    from ouroboros.artifacts import task_artifact_dir_path

    [staged] = (task_artifact_dir_path(chat.data, "media-task") / "attachments").iterdir()
    return staged.resolve(strict=True)


@pytest.mark.parametrize("name,raw,wire_type", [
    ("clip.mp4", MP4, "video_url"), ("voice.ogg", OGG, "input_audio"), ("voice.wav", _wav(), "input_audio"),
    ("scan.pdf", PDF, "file")], ids=["mp4", "ogg", "wav", "pdf"])
def test_the_lead_receives_the_original_in_its_ordinary_send(chat, name, raw, wire_type):
    _catalog(_ALL)
    content = chat.message((name, raw))
    # The transcript names the original, its size and digest; it never holds the bytes.
    digest = hashlib.sha256(raw).hexdigest()
    assert base64.b64encode(raw).decode()[:40] not in json.dumps(content)
    [reference] = [text for text in _texts(content) if digest in text]
    assert f"{len(raw)} bytes" in reference
    # The transcript names the staged file by its native path, not the manifest's relative handle.
    staged = _staged_original(chat)
    assert staged.read_bytes() == raw
    assert reference.endswith(f"original: {staged}]")
    request, body = chat.wire(chat.send(content))
    assert request.url == "https://openrouter.ai/api/v1/chat/completions"
    assert body["model"] == "google/gemini-fixture"
    [part] = _media_parts(body)
    assert part["type"] == wire_type and _carried(part) == raw
    [user] = body["messages"]
    assert user["content"][0] == {"type": "text", "text": "When does the tone start?"}
    assert "_media_send_recipient" not in request.content.decode()
    assert ({"id": "file-parser", "pdf": {"engine": "native"}} in body.get("plugins", [])) is (wire_type == "file")
    assert "_media_original" not in request.content.decode()


@pytest.mark.parametrize("modalities,why", [
    (["text", "image"], "OpenRouter /models, observed"), (None, "no fresh model catalog of this route says")])
def test_a_route_whose_catalog_does_not_list_the_input_keeps_the_conversation(chat, modalities, why):
    if modalities:
        _catalog(modalities)
    content = chat.message(("clip.mp4", MP4))
    request, body = chat.wire(chat.send(content))
    assert _media_parts(body) == [] and body["model"] == "google/gemini-fixture"  # same lead, same payer
    note = json.dumps(body["messages"])
    assert "[original omitted from this request: " in note and why in note and "vlm_query file_path=" in note
    assert len(request.content) < len(MP4) * 4


def test_the_local_lane_keeps_the_question_and_omits_the_original(chat):
    _catalog(_ALL)
    content = chat.message(("voice.ogg", OGG), turn=_turn(GEMINI, use_local=True))
    [prepared] = chat.send(content, model=GEMINI, use_local=True)
    assert all(part["type"] == "text" for part in prepared["content"])
    assert "When does the tone start?" in _texts(prepared["content"])
    assert "lane does not carry" in json.dumps(prepared)


@no_form
def test_main_asks_without_a_file_its_wire_has_no_form_for_and_names_the_formats_it_takes(
        chat, monkeypatch, wire, name, raw, takes):
    from ouroboros.llm import LLMClient

    model, url, sent = official(monkeypatch, wire)
    prepared = chat.send(chat.message((name, raw), turn=_turn(model)), model=model)
    LLMClient().chat(messages=prepared, model=model, max_tokens=16)
    [request] = sent
    words = json.dumps(request.body)
    assert request.url == url and _media_parts(request.body) == [] and "When does the tone start?" in words
    assert f"Ouroboros's adapter for the {wire} wire has no form for it (it takes {takes})" in words


_TALK = {"supports_audio_input": True, "supported_endpoints": ["/v1/chat/completions", "/v1/responses"]}


@pytest.mark.parametrize("model,kind,row,surface,verdict", [
    (CLAUDE, "file", {}, "", True),
    (CLAUDE, "file", {"supports_vision": False, "supports_pdf_input": True}, "", True),
    (GPT, "file", {}, "", True),
    (GPT, "file", {}, "responses", True),
    (GPT, "audio", _TALK, "responses", None),  # general audio and endpoint flags do not prove Responses audio
    (VOICE, "audio", {}, "", True),
    (GPT, "audio", _TALK, "", None),
    (VOICE, "audio", _TALK, "responses", None),  # a speaking model is documented for Chat Completions
    (GPT, "audio", {**_TALK, "supported_endpoints": ["/v1/chat/completions"]}, "responses", None),
    (CLAUDE, "audio", {"supports_audio_input": True}, "", None),
    (GPT, "video", {"supports_video_input": True}, "responses", None),  # no documented form: no verdict either
    (GPT, "file", {"supports_vision": "true"}, "", None),  # a word is no statement
    (GPT, "file", {"supports_vision": False}, "", None),  # a third party's "no" is not the provider's
    (GPT, "file", {"mode": "realtime"}, "", None),
    (GPT, "file", {"litellm_provider": "azure"}, "", None),  # another seller of the same name
], ids=lambda value: value if isinstance(value, str) else "")
def test_what_an_official_model_takes_is_its_api_s_documented_rule_for_its_exact_public_entry(
        chat, monkeypatch, model, kind, row, surface, verdict):
    from ouroboros.vision_routing import route_media_input

    monkeypatch.setenv("OPENAI_API_SURFACE", surface)
    _public(monkeypatch, **{model: {**STATED[model], **row}})
    route = f"{'anthropic' if model == CLAUDE else 'openai'}::{model}"
    fact = route_media_input(route, kind)
    assert fact.verdict is verdict
    if verdict:
        assert fact.source == "the public model catalog" and fact.observed_at
    assert route_media_input(route + "-mini", kind).verdict is None  # an unlisted sibling inherits nothing
    _public(monkeypatch)
    assert route_media_input(route, kind).verdict is None  # an unreadable catalog is no answer


def test_first_party_docs_keep_exact_pdf_and_audio_routes_available_without_a_public_catalog(chat, monkeypatch):
    from ouroboros import pricing_catalog
    from ouroboros.vision_routing import route_media_input

    monkeypatch.setattr(pricing_catalog, "_fetch_catalog", lambda: pytest.fail("no public catalog is read"))
    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")
    for model in ("claude-opus-5-6", "claude-opus-5-5"):
        assert route_media_input(f"anthropic::{model}", "file").verdict is True
    monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    assert route_media_input("openai::gpt-6.3-astra", "file").verdict is True
    assert route_media_input("openai::gpt-6.3-astra", "audio").verdict is True
    assert route_media_input("openai::gpt-6.3-astra-healthcare", "audio").verdict is None
    monkeypatch.setenv("OPENAI_API_SURFACE", "")
    assert route_media_input("openai::gpt-6.3-astra", "file").verdict is True
    assert "Responses" in route_media_input("openai::gpt-6.3-astra", "audio").source
    assert route_media_input("openai::gpt-audio-1.5", "audio").verdict is True


def test_a_relay_or_the_account_s_own_catalog_never_waits_for_the_public_one(chat, monkeypatch):
    """The official rule speaks for the official address alone; there, what the account's own list states wins."""
    from ouroboros import pricing_catalog
    from ouroboros.vision_routing import record_catalog_image_input, route_media_input

    monkeypatch.setattr(pricing_catalog, "_fetch_catalog", lambda: pytest.fail("no public catalog is read"))
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", _GATEWAY)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "dummy-gateway-key")
    assert route_media_input(f"openai-compatible::{GPT}", "file").verdict is None
    assert route_media_input(GEMINI, "file").verdict is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "dummy-anthropic-key")
    for stated in (False, True):
        rows = [{"id": CLAUDE, "capabilities": {"image_input": {"supported": True}, "pdf_input": {"supported": stated}}}]
        record_catalog_image_input("anthropic", "https://api.anthropic.com/v1", rows, api_key="dummy-anthropic-key",
                                   source="Anthropic /models")
        fact = route_media_input(f"anthropic::{CLAUDE}", "file")
        assert (fact.verdict, fact.source) == (stated, "Anthropic /models")


def test_the_newest_originals_fill_one_request_s_budget(chat, monkeypatch):
    from ouroboros.tools import vision_media

    _catalog(_ALL)
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) + len(OGG) - 1)
    content = chat.message(("old.mp4", MP4), ("new.ogg", OGG))
    _request, body = chat.wire(chat.send(content))
    [part] = _media_parts(body)
    assert part["type"] == "input_audio" and _carried(part) == OGG
    assert "newer originals already fill" in json.dumps(body["messages"])


def test_an_original_changed_after_it_was_attached_is_not_sent(chat):
    _catalog(_ALL)
    content = chat.message(("clip.mp4", MP4))
    [path] = [block["_media_original"]["path"] for block in content if "_media_original" in block]
    with open(path, "r+b") as handle:
        handle.seek(len(MP4) - 1)
        handle.write(b"\x00")
    _request, body = chat.wire(chat.send(content))
    assert _media_parts(body) == [] and "could not be read as attached" in json.dumps(body["messages"])


def test_photos_and_plain_files_beside_an_original_keep_their_paths(chat):
    _catalog(_ALL)
    content = chat.message(("pixel.png", PNG), ("notes.pdf", b"not a pdf at all"), ("clip.mp4", MP4))
    _request, body = chat.wire(chat.send(content))
    types = [part["type"] for part in body["messages"][0]["content"]]
    assert types.count("image_url") == 1 and types.count("video_url") == 1 and "file" not in types
    assert chat.message(words="plain words") == "plain words"


def test_the_fit_estimate_bounds_an_original_instead_of_counting_its_base64(chat):
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    _catalog(_ALL)
    big = MP4[:32] + bytes(200 * 1024)
    prepared = chat.send(chat.message(("clip.mp4", big)))
    estimate = estimate_context_prompt_tokens(prepared)
    assert 16 * 200 <= estimate < len(base64.b64encode(big)) // 4


def test_the_note_s_path_asks_the_chosen_vision_model_through_vlm_query(chat, monkeypatch):
    import ouroboros.safety as safety
    from ouroboros.tools import vision
    from ouroboros.tools.registry import ToolRegistry

    _catalog(["text", "image"])
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "openrouter::google/gemini-vision-fixture")
    content = chat.message(("clip.mp4", MP4))
    prepared = chat.send(content)
    [note] = [text for row in prepared for text in _texts(row["content"]) if "vlm_query file_path=" in text]
    path = str(_staged_original(chat))
    assert f"vlm_query file_path={path} asks the Vision model" in note
    registry = ToolRegistry(repo_dir=chat.data / "repo", drive_root=chat.data)
    registry._ctx.task_id = "media-task"
    registry._ctx.active_model = GEMINI
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    calls: list = []
    monkeypatch.setattr(vision, "_vision_query_with_timeout", lambda _client, **kwargs: (
        calls.append(kwargs) or ("the tone starts at 4.5 s", {"prompt_tokens": 1, "completion_tokens": 1,
                                                              "_vision_query_receipt": {"model": kwargs["model"]}})))
    text = vision._vlm_query(registry._ctx, "When does the tone start?", file_path=path)
    [call] = calls
    assert call["model"] == "openrouter::google/gemini-vision-fixture" and _carried(call["media"][0]) == MP4
    assert "the Vision model chosen in Settings" in text and text.endswith("the tone starts at 4.5 s")


def test_a_catalog_states_media_inputs_only_from_a_complete_list():
    from ouroboros.vision_routing import media_input_from_row

    assert media_input_from_row({"architecture": {"input_modalities": _ALL}}) == ["audio", "file", "video"]
    assert media_input_from_row({"input_modalities": ["text", "image"]}) == []
    assert media_input_from_row({"input_modalities": ["text", 3]}) is None
    assert media_input_from_row({"input_modalities": ["text", "video"],
                                 "architecture": {"input_modalities": ["text"]}}) is None
    assert media_input_from_row({"id": "x"}) is None
    # Anthropic's own list states one kind, a PDF; it says nothing about the others.
    for said, kinds in (({"supported": True}, {"file": True}), ({"supported": False}, {"file": False}),
                        ({"supported": "yes"}, None), ({}, None)):
        assert media_input_from_row({"id": "x", "capabilities": {"pdf_input": said}}) == kinds


@pytest.mark.parametrize("case", ["openrouter fallback", "same model, another connection",
                                  "a turn the owner did not route", "input no opening pinned"])
def test_only_the_route_an_original_was_attached_for_receives_it(chat, monkeypatch, case):
    """A→compatible B: every B lists the input in its own fresh catalog, so only the pinned route withholds it."""
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", _GATEWAY)
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "dummy-gateway-key")
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    _catalog(_ALL, provider="openai-compatible", base_url=_GATEWAY, api_key="dummy-gateway-key")
    send_model, turn, url, why = {
        "openrouter fallback": ("openrouter::google/gemini-fallback-fixture", "owner's", _OR, "not the route it was"),
        "same model, another connection": ("openai-compatible::google/gemini-fixture", "owner's", _GATEWAY,
                                           "not the route it was"),
        "a turn the owner did not route": (GEMINI, _turn(source="switch_model"), _OR, "no route was confirmed for it"),
        "input no opening pinned": (GEMINI, None, _OR, "no route was confirmed for it"),  # a resume, a retry, old format
    }[case]
    content = chat.message(("clip.mp4", MP4), turn=turn)
    request, body = chat.wire(chat.send(content, model=send_model), model=send_model)
    assert str(request.url) == f"{url}/chat/completions"  # the ordinary text send still goes out
    assert _media_parts(body) == [] and base64.b64encode(MP4).decode()[8:48] not in request.content.decode()
    note = json.dumps(body["messages"])
    assert "[original omitted from this request: " in note and why in note
    if turn == "owner's":  # control: attached on B, B receives it
        content = chat.message(("clip.mp4", MP4), turn=_turn(send_model))
        _request, body = chat.wire(chat.send(content, model=send_model), model=send_model)
        assert [_carried(part) for part in _media_parts(body)] == [MP4]


def test_an_owner_s_wait_choice_and_a_room_lead_pin_the_route(chat):
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    other = "openrouter::google/gemini-fallback-fixture"
    content = chat.message(("voice.ogg", OGG), turn=_turn(waited={"main": {"model": other, "use_local": False}}))
    _request, body = chat.wire(chat.send(content, model=other), model=other)
    assert [_carried(part) for part in _media_parts(body)] == [OGG]
    _request, body = chat.wire(chat.send(content))  # the wait choice replaced the primary when it was attached
    assert _media_parts(body) == []
    content = chat.message(("voice.ogg", OGG), turn=_turn(role="lead", source="room"))
    _request, body = chat.wire(chat.send(content))
    assert [_carried(part) for part in _media_parts(body)] == [OGG]


def test_a_later_settings_choice_or_resume_moves_no_pinned_original(chat, monkeypatch, tmp_path):
    """A pinned at the opening; Main saved as B; then the owner's new attachment, taken into the running turn."""
    import queue

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.route_choice import explicit, following

    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    other = "openrouter::google/gemini-fallback-fixture"
    follows_main = _turn(choice=following("main"))
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)  # Main when the opening is accepted
    content = chat.message(("clip.mp4", MP4), turn=follows_main)
    monkeypatch.setenv("OUROBOROS_MODEL", other)  # the owner saves another Main while the turn follows Main
    _request, body = chat.wire(chat.send(content, model=other), model=other)
    assert _media_parts(body) == [] and "not the route it was attached for (" + GEMINI in json.dumps(body)
    _request, body = chat.wire(chat.send(content))  # its own route continues as usual
    assert [_carried(part) for part in _media_parts(body)] == [MP4]
    # A resumed or retried start pins nothing: a reference still pending stays unsent.
    pending = chat.message(("voice.ogg", OGG), turn=None)
    _request, body = chat.wire(chat.send(pending, model=other), model=other)
    assert _media_parts(body) == []
    # New owner input with a file, drained into the running turn: pinned to the route the owner chooses now.
    new = OGG + b"new"
    refs = [store_upload(new, "new.ogg", data_dir=chat.data)[1]]
    manifest = stage_task_attachments(chat.data, "media-task", staging_specs(refs, chat.data))
    assert write_owner_message(chat.data, "and this one?", "media-task", msg_id="m2", attachment_manifest=manifest,
                               attachment_route=_fixture_route(follows_main))
    messages, owner = [], SimpleNamespace(**vars(follows_main), task_attempt=1)
    _drain_incoming_messages(messages, queue.Queue(), chat.data, "media-task", None, set(), owner)
    _request, body = chat.wire(_prepared_all(chat, [{"role": "user", "content": content}, *messages], other), model=other)
    assert [_carried(part) for part in _media_parts(body)] == [new]
    adopted = _turn(choice=explicit("fallback"))  # an adopted fallback is the turn's own, not the owner's choice
    _request, body = chat.wire(chat.send(chat.message(("clip.mp4", MP4), turn=adopted), model=other), model=other)
    assert _media_parts(body) == []


def _prepared_all(chat, messages, model):
    from ouroboros.llm import LLMClient
    from ouroboros.loop_llm_call import _prepare_main_messages

    return _prepare_main_messages(messages, model=model, llm=LLMClient(), accumulated_usage={}, drive_root=chat.data,
                                  task_id="media-task", event_queue=None, use_local=False)


def test_the_request_record_keeps_the_reference_not_the_bytes(chat):
    from ouroboros.llm_observability import record_main_request
    from ouroboros.observability import read_call_payload

    _catalog(_ALL)
    content = chat.message(("scan.pdf", PDF))
    canonical = [{"role": "user", "content": content}]
    prepared = chat.send(content)
    assert [_carried(part) for part in _media_parts({"messages": prepared})] == [PDF]
    ref = record_main_request(chat.data, task_id="media-task", llm_call_id="llm_fixture", messages=canonical,
                              send_messages=prepared, tools=[], model=GEMINI, effort="low", max_tokens=16,
                              use_local=False, allow_server_web_search=False, response_cache_bypass_requested=False,
                              accumulated_usage={}, call_ids={}, context_fit_event_fields={})
    assert ref
    _manifest, payload, _ref = read_call_payload(chat.data, task_id="media-task", call_id="llm_fixture_request")
    record = json.dumps(payload)
    assert "original omitted from this record" in record and hashlib.sha256(PDF).hexdigest() in record
    on_disk = "".join(path.read_bytes().decode("latin-1") for path in chat.data.rglob("*") if path.is_file())
    assert base64.b64encode(PDF).decode()[8:48] not in record + on_disk
    assert _media_parts({"messages": prepared})[0]["file"]["file_data"].startswith("data:application/pdf;base64,")



def test_a_running_loop_keeps_its_originals_on_a_and_a_new_attachment_reaches_b(chat, monkeypatch):
    """A→B→a new attachment through ``run_llm_loop``: A answers the opening (its originals sent) with a tool call while
    the owner saves Main as B; the same loop's next send goes to B without them, and a new attachment on B reaches B."""
    import queue
    import socket
    from pathlib import Path

    from tests._openai_sse import streamed_reply
    from tests._openrouter_wire import _socket_wire
    from ouroboros import usage_accounting as ua
    from ouroboros.context import build_llm_messages
    from ouroboros.llm import LLMClient
    from ouroboros.loop import run_llm_loop
    from ouroboros.memory import Memory
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry

    other = "openrouter::google/gemini-fallback-fixture"
    for key, value in {"OUROBOROS_MODEL": GEMINI, "USE_LOCAL_MAIN": "false", "USE_LOCAL_FALLBACK": "false",
                       "OUROBOROS_MODEL_FALLBACKS": "", "OUROBOROS_TASK_REVIEW_MODE": "off",
                       "OUROBOROS_WEB_SEARCH_MODE": "off", "OUROBOROS_MAX_ROUNDS": "2"}.items():
        monkeypatch.setenv(key, value)
    _catalog(_ALL, "google/gemini-fixture", "google/gemini-fallback-fixture")
    bodies: list = []

    def peer(request):
        bodies.append(json.loads(request.content))
        if len(bodies) == 1:  # the owner saves Main = B while A answers with a tool call
            monkeypatch.setenv("OUROBOROS_MODEL", other)
            return streamed_reply(tool_call={"id": "fixture-read", "type": "function", "function": {
                "name": "read_file", "arguments": '{"path":"VERSION","max_lines":1}'}})
        return streamed_reply()

    _keepalive_wire(monkeypatch, peer)
    _socket_wire(monkeypatch, peer)
    def refused(*_a, **_k):  # the context fit's capability lookup is refused, as the network is absent
        raise OSError("no network in this test")

    monkeypatch.setattr(socket.socket, "connect", refused)
    monkeypatch.setattr(socket.socket, "connect_ex", refused)

    def run(task, raw, name, *, switch_before_opening=False):
        """One owner message with a file through the lane's own task shape. ``switch_before_opening`` saves Main as B
        after the lane admitted the input on A and before the turn opens on it."""
        message = accepted_message(chat.data, monkeypatch, task, [(name, raw)])
        if switch_before_opening:
            monkeypatch.setenv("OUROBOROS_MODEL", other)
        stamped = prepared_turn(chat.data, task, message)
        repo, data = Path.cwd(), chat.data
        tools = ToolRegistry(repo_dir=repo, drive_root=data)
        tools._ctx.is_direct_chat, tools._ctx.current_chat_id = True, 1
        tools._ctx.task_id, tools._ctx.budget_drive_root = task, data
        tools._ctx.task_metadata = {"_is_direct_chat": True}
        write_task_result(data, task, "running", root_task_id=task, _attempt=1)
        env = SimpleNamespace(repo_dir=repo, drive_root=data, drive_path=lambda p: data / p, repo_path=lambda p: repo / p)
        messages, _info = build_llm_messages(env, Memory(drive_root=data, repo_dir=repo), {
            **stamped, "origin_message_ref": message["accepted_source_ref"]}, ctx=tools._ctx, tool_registry=tools)
        offset = len(bodies)
        with ua.usage_scope(ua.UsageScope(drive_root=data, task_id=task, root_task_id=task, source="agent.task")):
            run_llm_loop(messages, tools, LLMClient(), data / "logs", lambda *_a, **_k: None, queue.Queue(),
                         task_type="chat", task_id=task, drive_root=data)
        return bodies[offset:]

    first = run("media-a", MP4, "clip.mp4")
    assert first[0]["model"] == "google/gemini-fixture" and [_carried(p) for p in _media_parts(first[0])] == [MP4]
    on_b = [body for body in first[1:] if body["model"] == "google/gemini-fallback-fixture"]
    assert on_b and len(on_b) == len(first) - 1 and not any(_media_parts(body) for body in on_b)
    assert all("not the route it was attached for" in json.dumps(body["messages"]) for body in on_b)
    new = MP4 + b"\nnew explicit attachment on B\n"
    second = run("media-b", new, "new.mp4")
    assert second and all(body["model"] == "google/gemini-fallback-fixture" for body in second)
    assert [_carried(p) for p in _media_parts(second[0])] == [new]
    monkeypatch.setenv("OUROBOROS_MODEL", GEMINI)  # the owner attaches once more while Main is A again
    third = run("media-c", MP4, "again.mp4", switch_before_opening=True)
    assert third and all(body["model"] == "google/gemini-fallback-fixture" for body in third)
    assert not any(_media_parts(body) for body in third)
    assert all("not the route it was attached for" in json.dumps(body["messages"]) for body in third)

"""A video, audio or PDF the owner attached reaches the one chosen route as its original bytes (owner, 2026-12-10).

The end-to-end case keeps the staged attachment, the path the model is shown, the real file roots, the tool body,
its tracked child, the real ``LLMClient.vision_query`` and the OpenAI SDK; only the child's HTTP receiver (in memory,
answering with the digest of what it received; sockets refused) and its price lookup are fixtures. The wire cases
read the OpenRouter body and those of the official OpenAI and Anthropic APIs as sent, from Main and from Vision
alike; the route cases record the one call the tool makes.
"""
from __future__ import annotations

import base64
from ouroboros.tools import vision_media_recipient
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from tests._native_model_testing import live_wait as live_wait, setup as setup
from tests._openrouter_wire import _keepalive_wire, _peer
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import (
    FIXTURE, GEMINI, M4A, MP3, MP4, OGG, PDF, PNG, SUBSCRIPTION, _carried, _media_parts, _turn, _wav, no_form, official)
from tests._vision_media_fixtures import chat as chat


# --- The wire: the part goes as given; a public OpenRouter PDF asks for the model's own file input ---------------

@pytest.mark.parametrize("name,raw,kind,wire_type", [
    ("clip.mp4", MP4, "video", "video_url"), ("voice.ogg", OGG, "audio", "input_audio"),
    ("voice.wav", _wav(), "audio", "input_audio"), ("scan.pdf", PDF, "file", "file")], ids=["mp4", "ogg", "wav", "pdf"])
@pytest.mark.parametrize("base,public", [("https://openrouter.ai/api/v1", True),
                                         ("https://openrouter.ai/other/v1", False)], ids=["public", "custom"])
def test_the_original_goes_on_the_wire_unchanged(isolated, monkeypatch, name, raw, kind, wire_type, base, public):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_kind, media_part
    from ouroboros.transport_custody import carries_add_on_charge, carries_nontext_input

    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", base)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-key")
    sent: list = []
    _keepalive_wire(monkeypatch, _peer(sent))
    mime, detected = media_kind(raw[:64], name)
    assert detected == kind
    text, usage = LLMClient().vision_query("What happens?", [], model="openrouter::vendor/model",
                                           media=[media_part(raw, mime, kind, name)])
    [request] = sent
    wire = json.loads(request.content)
    assert text == "ok" and usage["provider"] == "openrouter"
    [message] = wire["messages"]
    assert message["content"][0] == {"type": "text", "text": "What happens?"}
    [part] = message["content"][1:]
    assert part["type"] == wire_type and _carried(part) == raw
    plugins = wire.get("plugins", [])
    native = {"id": "file-parser", "pdf": {"engine": "native"}}
    assert (native in plugins) is (public and kind == "file")
    # Money: non-text input, and any plugin beyond the compression opt-out, leave the price unknown.
    assert carries_nontext_input(wire) and carries_add_on_charge(wire) is (public and kind == "file")


def _b64(raw):
    return base64.b64encode(raw).decode("ascii")


def _url(mime, raw):
    return f"data:{mime};base64,{_b64(raw)}"


@pytest.mark.parametrize("wire,name,raw,block", [
    ("Anthropic Messages", "scan.pdf", PDF, {"type": "document", "title": "scan.pdf", "source": {
        "type": "base64", "media_type": "application/pdf", "data": _b64(PDF)}}),
    ("OpenAI Responses", "scan.pdf", PDF, {"type": "input_file", "filename": "scan.pdf", "detail": "high",
                                           "file_data": _url("application/pdf", PDF)}),
    ("OpenAI Responses", "a.wav", _wav(), {"type": "input_audio", "audio_url": _url("audio/wav", _wav())}),
    ("OpenAI Responses", "a.mp3", MP3, {"type": "input_audio", "audio_url": _url("audio/mpeg", MP3)}),
    ("OpenAI Responses", "a.m4a", M4A, {"type": "input_audio", "audio_url": _url("audio/mp4", M4A)}),
    ("OpenAI Responses", "a.ogg", OGG, {"type": "input_audio", "audio_url": _url("audio/ogg", OGG)}),
    ("OpenAI Chat Completions", "scan.pdf", PDF, {"type": "file", "file": {
        "filename": "scan.pdf", "file_data": _url("application/pdf", PDF)}}),
    ("OpenAI Chat Completions", "a.wav", _wav(), {"type": "input_audio", "input_audio": {"data": _b64(_wav()), "format": "wav"}}),
    ("OpenAI Chat Completions", "a.mp3", MP3, {"type": "input_audio", "input_audio": {"data": _b64(MP3), "format": "mp3"}}),
], ids=lambda value: value if isinstance(value, str) else "")
def test_an_official_api_receives_the_original_in_its_documented_form_from_main_and_from_vision(
        chat, monkeypatch, wire, name, raw, block):
    """The conversation's own Send and a separate Vision call put one block on the wire: the exact bytes, nothing of
    ours beside them. A Vision model chosen elsewhere does not take the original from Main."""
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_kind, media_part, media_token_proxy, pin_required_original

    model, url, sent = official(monkeypatch, wire)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    prepared = chat.send(chat.message((name, raw), turn=_turn(model)), model=model)
    LLMClient().chat(messages=prepared, model=model, max_tokens=16)
    mime, kind = media_kind(raw[:64], name)
    part = media_part(raw, mime, kind, name)
    text, _usage = LLMClient().vision_query("What is in it?", [], model=model, media=[pin_required_original(part, model)])
    assert text == "ok" and [request.url for request in sent] == [url, url] and chat.sent == []
    assert [_media_parts(request.body) for request in sent] == [[block], [block]] and _carried(block) == raw
    assert not any(b"_media" in request.content or b"_original" in request.content for request in sent)
    # The window's allowance follows the bytes, whatever form the wire gives them.
    assert media_token_proxy(block) == media_token_proxy(part) > 0
    kept = "".join(path.read_text(errors="replace") for path in chat.data.parent.rglob("*") if path.is_file())
    assert _b64(raw)[8:48] not in kept and "dummy-openai-key" not in kept and "dummy-anthropic-key" not in kept


def test_a_route_our_lane_cannot_carry_refuses_before_any_send(monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.tools.vision_media import media_part

    monkeypatch.setattr(LLMClient, "chat", lambda *_a, **_k: pytest.fail("nothing may be sent"))
    for model in (SUBSCRIPTION, "anthropic::claude-fixture"):
        with pytest.raises(ValueError, match="VLM_NO_MEDIA_ROUTE"):
            LLMClient().vision_query("q", [], model=model, media=[media_part(MP4, "video/mp4", "video", "c.mp4")])


# --- The route: chosen, never walked to ---------------------------------------------------------------------------

@pytest.fixture
def route(tmp_path, monkeypatch):
    import ouroboros.safety as safety
    from ouroboros.tools import vision
    from ouroboros.tools.registry import ToolRegistry

    uploads = tmp_path / "uploads"
    uploads.mkdir()
    for key, value in {"OUROBOROS_DATA_DIR": str(tmp_path / "data"), "OUROBOROS_MODEL_VISION": "",
                       "OUROBOROS_MODEL_LIGHT": SUBSCRIPTION, "OUROBOROS_MODEL": SUBSCRIPTION,
                       "OUROBOROS_MODEL_FALLBACKS": GEMINI, "OPENROUTER_API_KEY": "k"}.items():
        monkeypatch.setenv(key, value)
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    monkeypatch.setattr(vision, "_allowed_file_roots", lambda *_a, **_k: [uploads])
    calls: list = []

    def query(_client, **kwargs):
        calls.append(kwargs)  # the receipt ``LLMClient.vision_query`` returns for the request it dispatched
        return "a red flash, then a tone", {"prompt_tokens": 1, "completion_tokens": 1,
                                            "_vision_query_receipt": {"model": kwargs["model"]}}

    monkeypatch.setattr(vision, "_vision_query_with_timeout", query)

    def ask(name, raw, *, acting=SUBSCRIPTION, **arguments):
        (uploads / name).write_bytes(raw)
        registry._ctx.active_model = acting
        return vision._vlm_query(registry._ctx, "When does the sound start?", file_path=str(uploads / name),
                                 **arguments)

    return SimpleNamespace(ask=ask, calls=calls, uploads=uploads, ctx=registry._ctx)


def test_the_vision_model_takes_the_original_and_the_reply_says_where_it_went(route, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    text = route.ask("clip.mp4", MP4)
    [call] = route.calls
    assert call["model"] == GEMINI
    assert call["images"] == [] and _carried(call["media"][0]) == MP4
    assert call["prompt"].startswith("When does the sound start?") and "did not reach you" in call["prompt"]
    assert "the Vision model chosen in Settings" in text and hashlib.sha256(MP4).hexdigest() in text
    assert "received only the reply below, not the file" in text and text.endswith("a red flash, then a tone")


def test_without_the_owner_s_vision_choice_nothing_is_sent_even_to_a_capable_own_route(route):
    text = route.ask("voice.ogg", OGG, acting=GEMINI)  # the conversation's own model could take it: no choice, no call
    assert route.calls == []
    assert text.startswith("⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent: no Vision model is chosen in Settings")


def test_a_vision_model_on_our_subscription_lane_gets_the_original_and_claims_no_unproven_recipient(route, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", SUBSCRIPTION)
    text = route.ask("scan.bin", PDF, acting=GEMINI)  # a PDF by its first bytes, whatever its name
    [call] = route.calls  # the owner's Claudexor Vision is its route; its engine's declarations judge the file there
    assert call["model"] == SUBSCRIPTION and _carried(call["media"][0]) == PDF
    # A Claudexor receipt without the reply's own proof of who took it (``accepted_recipient``) names nobody.
    assert "no receipt names the model that took it" in text and SUBSCRIPTION not in text


def test_a_model_the_conversation_names_is_no_choice_of_the_owner_s(route, monkeypatch):
    assert route.ask("clip.mp4", MP4, acting=GEMINI, model=GEMINI).startswith("⚠️ VLM_NO_MEDIA_ROUTE")
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    text = route.ask("clip.mp4", MP4, model="openrouter::google/gemini-other-fixture")
    assert route.calls == [] and "but the owner chose " + GEMINI in text
    route.ask("clip.mp4", MP4, model=GEMINI)  # naming the owner's own choice is that choice
    [call] = route.calls
    assert call["model"] == GEMINI


@pytest.mark.parametrize("name,raw", [("pixel.png", PNG), ("clip.mp4", MP4), ("voice.ogg", OGG),
                                      ("scan.bin", PDF)], ids=["image", "video", "audio", "pdf"])
def test_local_only_work_needs_its_own_vision_choice_to_send_media(route, monkeypatch, name, raw):
    from ouroboros import model_wait, route_rules
    from ouroboros.tools import vision, vision_media

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    route.ctx.task_metadata[route_rules.INTENT_KEY] = {"revision": "fixture", "room": "", "local_only": True}
    wait = SimpleNamespace(overrides={})
    monkeypatch.setattr(model_wait, "current_model_wait", lambda: wait)
    monkeypatch.setattr(vision, "current_model_wait", lambda: wait)
    with monkeypatch.context() as blocked:
        blocked.setattr(vision_media, "target_wire_without_media",
                        lambda *_a, **_k: pytest.fail("denied wire must not be probed"))
        blocked.setattr(vision_media, "media_part", lambda *_a: pytest.fail("denied original must not be encoded"))
        for requested in ("", GEMINI):
            text = route.ask(name, raw, model=requested)
            assert "this work's routing rules keep it on this computer" in text
        assert route.calls == []  # no handoff to the inference child, even when the model names the shared slot

    switched = "openrouter::vendor/explicit-vision-fixture"
    wait.overrides["vision"] = {"model": switched, "use_local": False}
    text = route.ask(name, raw)
    [call] = route.calls
    assert call["model"] == switched and text.endswith("a red flash, then a tone")
    if name == "pixel.png":
        assert len(call["images"]) == 1 and "media" not in call
    else:
        [part] = call["media"]
        assert _carried(part) == raw
        assert part["_media_send_recipient"] == vision_media.media_route_key(switched)
        assert f"unchanged to {switched}, the vision route the owner chose while this call waited" in text


def test_the_destination_read_before_the_file_is_the_one_pinned_for_the_child(route, monkeypatch):
    from ouroboros.tools import vision_media

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    chosen = vision_media_recipient.media_route_key(GEMINI)
    encode = vision_media.media_part

    def encode_while_settings_move(*args):  # a save lands after the route was read, while the file is encoded
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-moved-account-key")
        return encode(*args)

    monkeypatch.setattr(vision_media, "media_part", encode_while_settings_move)
    route.ask("clip.mp4", MP4)
    [call] = route.calls
    [part] = call["media"]
    assert chosen and part["_media_send_recipient"] == chosen != vision_media_recipient.media_route_key(GEMINI)
    # The dispatch then reads the moved key and refuses (test_vision_media_recipient, "account").


@pytest.mark.parametrize("action,name", [("retry", "voice.wav"), ("switch", "scan.pdf")])
def test_registered_original_keeps_live_task_controls_across_a_quota_wait(live_wait, monkeypatch, action, name):
    from ouroboros import usage_accounting as ua
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
    from ouroboros.tools import vision, vision_process
    from tests._native_model_testing import ANOTHER_MODEL, MODEL
    from tests.test_model_wait import _action_for
    from tests.test_vision import _vision_registry

    root, _, client, waiter, events, decide = live_wait
    registry, uploads = _vision_registry(root, monkeypatch)
    ctx = waiter.tool_context = registry._ctx
    ctx.task_id, ctx.model_wait_context = waiter.task_id, waiter
    ctx.deadline_ts = time.time() + 1800
    path, original = uploads / name, PDF if name.endswith(".pdf") else _wav()
    path.write_bytes(original)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    monkeypatch.setattr(vision, "_get_llm_client", lambda: client)
    choice = dict(model=ANOTHER_MODEL, credential_profile_id="account-b", use_local=False,
                  persist_role=False) if action == "switch" else {}
    calls = []

    def answer(*_args, **_kwargs):
        path.write_bytes(b"changed while waiting")
        ctx.deadline_ts -= 300
        response = decide(_action_for(list(events.queue)[-1], action, **choice))
        assert response.status_code == 202, response.body
        raise ClaudexorUnavailable("subscription_window_exhausted", "still waiting")

    def child(**values):
        calls.append(values)
        if len(calls) == 1:
            refused = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted"}, model_role="vision")
            refused.physical_attempt_capture = ua.PhysicalAttemptCapture("first", MODEL, "claudexor", "released", "opaque")
            raise refused
        return "read", {"_vision_query_receipt": {"model": values["model"], "recipient": "fixture"}}

    monkeypatch.setattr(client, "claudexor_model_catalog", answer)
    monkeypatch.setattr(vision_process, "run_vision_child", child)
    result = registry.execute_result("vlm_query", {"prompt": "Describe", "file_path": str(path)})
    model, account = choice.get("model", MODEL), choice.get("credential_profile_id", "")
    assert result.status == "ok" and result.meta["attachment_delivered"]["by"] == model, result.text
    first, resumed = calls
    assert (resumed["model"], resumed.get("model_account_override") or "") == (model, account)
    assert resumed["media"][0]["_media_send_recipient"] == vision_media_recipient.media_route_key(
        model, role="vision", account=account)
    assert _carried(first["media"][0]) == _carried(resumed["media"][0]) == original
    assert resumed["caller_dispatch_deadline_ts"] == first["caller_dispatch_deadline_ts"] - 300
    waiter.owner_control = lambda: "cancelled"
    assert resumed["model_poll_control"]() == "cancelled"


def test_a_reply_without_a_dispatch_receipt_names_no_model(route, monkeypatch):
    from ouroboros.tools import vision

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    monkeypatch.setattr(vision, "_vision_query_with_timeout", lambda _client, **_k: ("a tone", {"prompt_tokens": 1}))
    text = route.ask("clip.mp4", MP4)
    assert "no receipt names the model that took it" in text and GEMINI not in text


@no_form
def test_a_vision_model_whose_wire_has_no_form_for_a_file_is_declined_before_it_is_encoded(
        route, monkeypatch, wire, name, raw, takes):
    from ouroboros.tools import vision_media

    model, _address, sent = official(monkeypatch, wire)  # the connection's own API, not its provider's name
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", model)
    monkeypatch.setattr(vision_media, "media_part", lambda *_a: pytest.fail("declined before encoding"))
    text = route.ask(name, raw)
    assert route.calls == sent == [] and text.startswith("⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent")
    assert f"goes out on the {wire} wire, and Ouroboros's adapter for it has no form for this original (it takes {takes})" in text


@pytest.mark.parametrize("arguments", [{}, {"model": "anthropic::claude-fixture"}])
def test_no_route_that_carries_it_means_nothing_is_sent_and_no_fallback_is_tried(route, arguments):
    text = route.ask("clip.mp4", MP4, **arguments)  # the fallback chain names a capable route: it is never tried
    assert route.calls == []
    assert text.startswith("⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent") and "Vision model" in text


def test_an_original_over_the_host_budget_is_refused_whole(route, monkeypatch):
    from ouroboros.tools import vision_media

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) - 1)
    text = route.ask("clip.mp4", MP4)
    assert route.calls == [] and "VLM_MEDIA_TOO_LARGE: nothing was sent" in text


def test_images_and_unproven_files_keep_the_image_path(route, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    assert "supported image" in route.ask("notes.pdf", b"not a pdf at all").lower()  # a name proves nothing
    route.ask("pixel.png", PNG)
    [call] = route.calls
    assert "media" not in call and len(call["images"]) == 1


# --- End to end through the tracked child: an ordinary chat attachment's staged path -----------------------------

def _install_child(spec_path):
    """Runs in the tracked child: an in-memory HTTP receiver that answers with what it received."""
    import socket

    import httpx

    from ouroboros import net_transport, pricing
    from ouroboros import usage_accounting as ua
    from ouroboros.llm import LLMClient

    spec = json.loads(Path(spec_path).read_text(encoding="utf-8"))

    def receive(request):
        body = json.loads(request.content)
        parts = _media_parts(body)
        received = [{"type": part["type"], "sha256": hashlib.sha256(_carried(part)).hexdigest()} for part in parts]
        Path(spec["events"]).write_text(json.dumps({"path": request.url.path, "received": received}), encoding="utf-8")
        answer = "; ".join(f"received {row['type']} {row['sha256']}" for row in received) or "received nothing"
        return httpx.Response(200, json={
            "id": "r", "object": "chat.completion", "created": 1, "model": "vision-fixture",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}],
            "usage": {"prompt_tokens": 40, "completion_tokens": 9}})

    net_transport.remote_httpx_transport = lambda *a, **k: httpx.MockTransport(receive)
    pricing.estimate_cost_optional = lambda *a, **k: None
    ua._reservation_cost = lambda request: 1.0
    LLMClient._get_supported_parameters = lambda *a, **k: None

    def offline(*_args, **_kwargs):
        raise OSError("the fixture child has no network")

    socket.socket.connect = offline


def test_an_attached_video_reaches_the_receiver_through_the_child_and_its_answer_returns(tmp_path, monkeypatch):
    import ouroboros.safety as safety
    from ouroboros import usage_accounting as ua
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.tools import shell, vision
    from ouroboros.tools.registry import ToolRegistry
    from tests._usage_store_testing import ledger_rows

    data, events, spec = tmp_path / "data", tmp_path / "events.json", tmp_path / "child.json"
    data.mkdir()
    spec.write_text(json.dumps({"events": str(events)}), encoding="utf-8")
    for key, value in {"OUROBOROS_DATA_DIR": str(data), "OUROBOROS_SETTINGS_PATH": str(data / "settings.json"),
                       "TOTAL_BUDGET": "100", "OUROBOROS_PER_TASK_COST_USD": "100",
                       "OUROBOROS_MODEL_VISION": FIXTURE, "OPENAI_COMPATIBLE_BASE_URL": "https://vision.invalid/v1",
                       "OPENAI_COMPATIBLE_API_KEY": "fixture"}.items():
        monkeypatch.setenv(key, value)
    original = shell._tracked_subprocess_run

    def run(argv, **kwargs):
        assert kwargs["timeout"] is None
        assert json.loads(Path(argv[-1]).read_text(encoding="utf-8"))["timeout"] == 900
        child = list(argv)
        child[2] = f"import runpy; runpy.run_path({__file__!r})['_install_child']({str(spec)!r}); " + argv[2]
        return original(child, **kwargs)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
    monkeypatch.setenv("OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC", "900")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_k: (True, ""))
    source = tmp_path / "clip.mp4"
    source.write_bytes(MP4)
    [row] = stage_task_attachments(data, "media-task", [{"path": str(source)}])
    assert (row["status"], row["relpath"], row["is_image"]) == ("staged", "attachments/clip.mp4", False)
    registry = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=data)
    registry._ctx.task_id = "media-task"
    with ua.usage_scope(ua.UsageScope(drive_root=data, task_id="media-task", root_task_id="media-task")):
        # The path the attachment manifest shows the model, through the real file roots.
        text = vision._vlm_query(registry._ctx, "When does the sound start?", file_path=row["relpath"])
    digest = hashlib.sha256(MP4).hexdigest()
    assert json.loads(events.read_text(encoding="utf-8")) == {
        "path": "/v1/chat/completions", "received": [{"type": "video_url", "sha256": digest}]}
    assert text.endswith(f"received video_url {digest}"), text
    assert f"unchanged to {FIXTURE}, the Vision model chosen in Settings" in text, text
    assert [entry["state"] for entry in ledger_rows(data)] == ["settled"]

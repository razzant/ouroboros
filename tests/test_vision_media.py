"""A video, audio or PDF the owner attached reaches the one chosen route as its original bytes (owner, 2026-12-10).

The end-to-end case keeps the staged attachment, the path the model is shown, the real file roots, the tool body,
its tracked child, the real ``LLMClient.vision_query`` and the OpenAI SDK; only the child's HTTP receiver (in memory,
answering with the digest of what it received; sockets refused) and its price lookup are fixtures. The wire cases
read the public OpenRouter body as sent; the route cases record the one call the tool makes.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests._openrouter_wire import _keepalive_wire, _peer
from tests._openrouter_wire import isolated as isolated  # noqa: F401 - fixture
from tests._vision_media_fixtures import FIXTURE, GEMINI, MP4, OGG, PDF, PNG, SUBSCRIPTION, _carried, _media_parts, _wav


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


def test_a_vision_model_on_our_subscription_lane_refuses_and_no_other_route_answers(route, monkeypatch):
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", SUBSCRIPTION)
    text = route.ask("scan.bin", PDF, acting=GEMINI)  # a PDF by its first bytes, whatever its name
    assert route.calls == [] and "runs on our Claudexor lane" in text and "nothing was sent" in text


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
        blocked.setattr(vision_media, "_target_wire", lambda *_a, **_k: pytest.fail("denied wire must not be probed"))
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
    chosen = vision_media.media_route_key(GEMINI)
    encode = vision_media.media_part

    def encode_while_settings_move(*args):  # a save lands after the route was read, while the file is encoded
        monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-moved-account-key")
        return encode(*args)

    monkeypatch.setattr(vision_media, "media_part", encode_while_settings_move)
    route.ask("clip.mp4", MP4)
    [call] = route.calls
    [part] = call["media"]
    assert chosen and part["_media_send_recipient"] == chosen != vision_media.media_route_key(GEMINI)
    # The dispatch then reads the moved key and refuses (test_vision_media_recipient, "account").


def test_a_reply_without_a_dispatch_receipt_names_no_model(route, monkeypatch):
    from ouroboros.tools import vision

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    monkeypatch.setattr(vision, "_vision_query_with_timeout", lambda _client, **_k: ("a tone", {"prompt_tokens": 1}))
    text = route.ask("clip.mp4", MP4)
    assert "no receipt names the model that took it" in text and GEMINI not in text


def test_a_vision_model_whose_wire_has_no_form_for_it_is_declined_before_the_file_is_encoded(route, monkeypatch):
    from ouroboros.tools import vision_media

    monkeypatch.setenv("OPENAI_API_KEY", "dummy-openai-key")
    monkeypatch.setenv("OPENAI_API_SURFACE", "responses")  # the connection's own API, not its provider's name
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "openai::gpt-fixture")
    monkeypatch.setattr(vision_media, "media_part", lambda *_a: pytest.fail("declined before encoding"))
    text = route.ask("scan.pdf", PDF)
    assert route.calls == [] and text.startswith("⚠️ VLM_NO_MEDIA_ROUTE: nothing was sent")
    assert "goes out on the OpenAI Responses wire" in text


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
        child = list(argv)
        child[2] = f"import runpy; runpy.run_path({__file__!r})['_install_child']({str(spec)!r}); " + argv[2]
        return original(child, **kwargs)

    monkeypatch.setattr(shell, "_tracked_subprocess_run", run)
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

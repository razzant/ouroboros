"""One video read per Vision call, from the tool to the bytes uploaded to the serving engine."""
import base64
import io
import json
import wave

import pytest

from ouroboros.gateways.claudexor import ClaudexorGateway
from ouroboros.tools import vision
from ouroboros.tools.registry import ToolRegistry
from tests._native_model_testing import MODEL, setup as setup
from tests._usage_store_testing import ledger_rows
from tests._vision_media_fixtures import GEMINI, MP4, PNG, _carried


AUDIO = dict(format="wav", encoding="pcm_s16le", sampleRateHz=16000, channels=1, maxSeconds=600, maxBlocks=1)
OP = {"method": "GET", "path": "/v2/model-sources", "parameters": [
    {"name": "view", "location": "query", "enum": ["accounts"]},
    {"name": "includeAudioInput", "location": "query", "enum": ["true", "false"]}]}


def _clip():
    out = io.BytesIO()
    with wave.open(out, "wb") as audio:
        audio.setparams((1, 2, 16000, 0, "NONE", ""))
        audio.writeframes(b"\x00\x01" * 1600)
    return out.getvalue()


@pytest.fixture
def ask(setup, tmp_path, monkeypatch):
    from ouroboros.tools import video_window, vision_process

    root, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", MODEL)
    gateway.results[0]["message"] = {"role": "assistant", "content": "fixture answer"}
    gateway.operation_catalog = [OP]
    gateway.list_model_sources = lambda **kw: ClaudexorGateway.list_model_sources(gateway, **kw)
    gateway.queries = []

    def sources(method, path, *, timeout_sec):
        assert method == "GET" and timeout_sec > 0
        gateway.queries.append(path)
        return {"sources": [{"id": "codex", "audioInput": AUDIO}]}

    gateway._request = sources
    ctx = ToolRegistry(repo_dir=tmp_path, drive_root=root)._ctx
    ctx.task_id = "task-one"
    source = tmp_path / "private-title.mp4"
    source.write_bytes(MP4)

    def decode(path, selection):
        assert path.read_bytes() == MP4
        return "PTS 0.125 s", [PNG], _clip() if selection[2] else None

    def in_process(*, child_timeout, subscription, **kw):
        assert subscription
        return client.vision_query(**json.loads(json.dumps(kw)))

    monkeypatch.setattr(vision_process, "run_vision_child", in_process)
    monkeypatch.setattr(video_window, "decode_window", decode)
    return lambda window, **kw: vision._vlm_query(ctx, "When?", file_path=str(source), video_window=window, **kw)


@pytest.mark.parametrize("sound", [False, True])
def test_sampled_call_is_one_user_message_no_path_no_container(ask, setup, sound):
    root, gateway, _ = setup
    reply = ask({"audio": sound})
    assert "PTS 0.125 s" in reply and MODEL in reply and reply.endswith("fixture answer"), reply
    assert gateway.queries == (["/v2/model-sources?view=accounts&includeAudioInput=true"] if sound else [])
    [payload] = gateway.uploaded_bytes
    assert b"private-title" not in payload and base64.b64encode(MP4) not in payload
    request = json.loads(payload)
    assert request["account"] == {"mode": "auto"}
    [message] = request["messages"]
    parts = message["content"]
    assert message["role"] == "user" and "PTS 0.125 s" in parts[0]["text"]
    assert [p["type"] for p in parts] == ["text", "image_url"] + (["input_audio"] if sound else [])
    if sound:
        assert _carried(parts[-1]) == _clip()
    assert [r["state"] for r in ledger_rows(root)] == ["settled"]


@pytest.mark.parametrize("reason", ["legacy", "other_source", "malformed"])
def test_audio_needs_a_matching_declaration_before_upload(ask, setup, reason):
    root, gateway, _ = setup
    if reason == "legacy":
        gateway.operation_catalog = []
    else:
        gateway._request = lambda *_a, **_kw: {"sources": [
            {"id": "elsewhere", "audioInput": AUDIO},
            {"id": "codex", "audioInput": None if reason == "other_source" else dict(AUDIO, channels=True)}]}
    text = ask({"audio": True})
    assert "VLM_NO_MEDIA_ROUTE" in text and "WAV" in text, text
    assert not gateway.uploads and not gateway.creates
    assert [r["state"] for r in ledger_rows(root)] == ["released"]


def test_no_implicit_original_fallback_or_new_recipient(ask, setup, monkeypatch):
    _, gateway, client = setup
    monkeypatch.setattr("ouroboros.tools.video_window.decode_window", lambda *_: pytest.fail("must not decode"))
    assert "TOOL_ARG_ERROR" in ask({}, image_url="https://example.invalid/x.png")
    assert "VLM_NO_MEDIA_ROUTE" in ask({}, model=GEMINI)
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    assert "VLM_NO_MEDIA_ROUTE" in ask({})
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "")
    assert "VLM_NO_MEDIA_ROUTE" in ask({})
    with pytest.raises(ValueError, match="RECIPIENT_CHANGED"):
        vision._vision_query_with_timeout(client, model=MODEL, video_binding=(MODEL, "a"), model_account_override="b")
    with pytest.raises(ValueError, match="RECIPIENT_CHANGED"):
        client.vision_query("q", [], model=MODEL, video_binding=[MODEL, "a"], model_account_override="")
    assert not gateway.uploads


def test_window_timeout_ignores_the_image_fallback_chain(ask, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import vision_routing

    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setenv("OUROBOROS_MODEL_LIGHT", GEMINI)
    monkeypatch.setenv("USE_LOCAL_LIGHT", "false")
    ctx = SimpleNamespace(active_model=MODEL, active_use_local=False)
    monkeypatch.setattr(vision_routing, "_image_input_verdict", lambda m, **kw: True if m == GEMINI else None)
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: None)
    assert vision._resolve_vlm_model(None, ctx=ctx) == GEMINI
    assert vision._vision_tool_timeout(ctx, {}) == 0
    assert vision._vision_tool_timeout(ctx, {"video_window": {}}) is None
    monkeypatch.setattr(vision, "_vision_execution_window", lambda: 900)
    assert vision._vision_tool_timeout(ctx, {"video_window": {}}) == 900 + 2 * vision.NESTED_SETTLEMENT_MARGIN_SEC


def test_invalid_window_rejected_before_copy(ask, monkeypatch):
    monkeypatch.setattr("tempfile.TemporaryDirectory", lambda **kw: pytest.fail("unexpected copy"))
    assert "requires numeric" in ask({"fps": 4})


@pytest.mark.parametrize("filename, raw, large", [
    ("demo.mp4", MP4, False), ("demo.mp4", MP4, True), ("demo.avi", b"RIFF1234AVI LIST", False),
    ("demo.mkv", b"\x1aE\xdf\xa3\x42\x82\x88matroska", False), ("demo.ogv", b"OggS0000", False),
])
def test_ordinary_attachment_to_sample_tool_with_blank_vision(ask, setup, monkeypatch, tmp_path, filename, raw, large):
    from ouroboros import loop, safety
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.context import build_user_content
    from ouroboros.loop_llm_call import _prepare_main_messages
    from ouroboros.tools import vision_media

    root, gateway, client = setup
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", "")
    monkeypatch.setenv("OUROBOROS_MODEL", MODEL)
    monkeypatch.setenv("USE_LOCAL_MAIN", "false")
    monkeypatch.setattr(safety, "check_safety", lambda *_a, **_kw: (True, ""))
    if large:
        monkeypatch.setattr(vision_media, "MEDIA_MAX_BYTES", len(MP4) - 1)
    ref = store_upload(raw, filename, data_dir=root)[1]
    staged = stage_task_attachments(root, "task-one", staging_specs([ref], root))
    content = build_user_content({"text": "What happens?", "id": "task-one", "drive_root": root,
                                  "attachment_images": staged})
    [row] = _prepare_main_messages([{"role": "user", "content": content}], model=MODEL, llm=client,
                                   accumulated_usage={}, drive_root=root, task_id="task-one",
                                   event_queue=None, use_local=False)
    notes = [p["text"] for p in row["content"] if "video_window={}" in p["text"]]
    if filename.endswith(".ogv"):
        assert not notes
        return
    [note] = notes
    path = note.split("original: ")[1].split("]")[0]
    if raw != MP4:
        assert all(vision_media.MEDIA_REF_KEY not in p for p in content)
        assert path.endswith(filename)
        return
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=root)
    registry._ctx.task_id = "task-one"
    registry._ctx.active_model = MODEL
    registry._ctx.active_use_local = False
    loop._setup_dynamic_tools(registry, initial_tool_schemas(registry, context_mode="max"), [],
                              context_mode="max", gateway=True)

    def read(window):
        return registry.execute_result("call_tool", {"name": "vlm_query", "arguments": {
            "prompt": "What happens?", "file_path": path, "video_window": window}})

    reply = read({})
    assert "Vision following Main" in reply.text and "fixture answer" in reply.text, reply
    assert len(gateway.uploads) == 1
    registry._ctx.active_model = GEMINI
    assert "VLM_NO_MEDIA_ROUTE" in read({}).text
    monkeypatch.setenv("OUROBOROS_MODEL_VISION", GEMINI)
    assert read(None).status != "ok"
    assert len(gateway.uploads) == 1
